#!/usr/bin/env python3
"""Weight ablations of the echo foundation models (configs/ablations.yaml): change a trained encoder's weights,
re-embed the probe clips with EchoVision's own embedder, refit the same linear probes, and compare AUROC with the
unablated encoder run through the same path.

    python scripts/ablate_weights.py manifest                  # clips to embed (test sets + subsampled pools)
    python scripts/ablate_weights.py submit [--models ...]     # one SLURM GPU job per model (runs `run`)
    python scripts/ablate_weights.py run --model echojepa      # inside the job: embed every variant, then probe
    python scripts/ablate_weights.py probe --model echojepa    # refit probes on stored features only
    python scripts/ablate_weights.py report                    # results/ablations/summary.csv
"""
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from wsp import slurm
from wsp.ablation import apply_variant, weight_stats
from wsp.config import load_yaml
from wsp.evalsets.manifest import read_manifest
from wsp.jsonio import write_json
from wsp.paths import (ABLATION_CONFIG, ABLATION_EMBEDDINGS, ABLATION_RESULTS, EVAL_CONFIG, PROBE_CONFIG,
                       ROOT)
from wsp.probe.features import load_features, vectors
from wsp.probe.run import run_task
from wsp.probe.sets import EMBED_COLUMNS, cap_each_class, embed_manifest, read_pool, tasks
from wsp.scoring.metrics import bootstrap_ci

MANIFEST = ABLATION_EMBEDDINGS / "manifest.csv"


def configs():
    return load_yaml(ABLATION_CONFIG), load_yaml(PROBE_CONFIG), load_yaml(EVAL_CONFIG)


def task_by_name(eval_cfg):
    return {t.name: t for s in eval_cfg["sets"] for t in tasks(s, eval_cfg)}


def features_path(model, variant):
    return ABLATION_EMBEDDINGS / model / f"{variant}.npz"


# ---- manifest --------------------------------------------------------------------------------------------------

def build_manifest(cfg, eval_cfg):
    """Every test clip of the configured tasks, plus each set's probe pool capped per class and split."""
    frames = []
    by_name = task_by_name(eval_cfg)
    for name in cfg["tasks"]:
        t = by_name[name]
        test, _ = read_manifest(t.set_name)
        frames.append(test)
        pool = read_pool(t.set_name)
        pool = pool[pool[t.label_col].isin(t.classes)]
        for split, cap in (("train", cfg["pool"]["train_per_class"]), ("val", cfg["pool"]["val_per_class"])):
            frames.append(cap_each_class(pool[pool["split"] == split], t.label_col, cap, cfg["seed"]))
    df = embed_manifest([f[EMBED_COLUMNS] for f in frames])
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(MANIFEST, index=False, lineterminator="\n")
    return df


# ---- embedding (inside the GPU job) ----------------------------------------------------------------------------

def echovision_embedder(model, probe_cfg):
    """EchoVision's embedder for `model`, built with the same arguments its scripts/embed.py would use."""
    root = Path(probe_cfg["echovision"]["root"])
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location("echovision_embed", root / "scripts" / "embed.py")
    embed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(embed)
    argv, sys.argv = sys.argv, ["embed.py", "--method", model, "--manifest", str(MANIFEST), "--out", "unused.npz",
                                "--weights", str(root / probe_cfg["echovision"]["weights"])]
    try:
        kwargs = embed.model_kwargs(embed.parse_args())
    finally:
        sys.argv = argv
    if "weights_path" in kwargs:                 # create_embeddings passes EchoAlign's file on as `weights`
        kwargs["weights"] = kwargs.pop("weights_path")
    from eval.embed import build
    return build(model, **kwargs)


class ClipLevel:
    """The embedder without study pooling, so create_embeddings returns one row per clip."""

    def __init__(self, embedder):
        self.preprocess, self.encode = embedder.preprocess, embedder.encode


def resolve(obj, path):
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def load_ancestor(mcfg):
    import torch
    return torch.load(mcfg["ancestor"], map_location="cpu", weights_only=True) if "ancestor" in mcfg else None


def embed_variants(model, cfg, probe_cfg, redo=False):
    import torch
    import eval.embed.run as ev_run

    mcfg = cfg["models"][model]
    ev = probe_cfg["echovision"]
    embedder = echovision_embedder(model, probe_cfg)
    module = resolve(embedder, mcfg["module"])
    clean = {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}
    ancestor = load_ancestor(mcfg)
    ev_run.build = lambda name, **kw: ClipLevel(embedder)      # reuse the loaded (and edited) model
    manifest = pd.read_csv(MANIFEST, dtype=str)
    weights = Path(ev["root"]) / ev["weights"]
    for variant, ops in mcfg["variants"].items():
        out = features_path(model, variant)
        if out.exists() and not redo:
            print(f"{model}/{variant}: features exist", flush=True)
            continue
        sd = {k: v.clone() for k, v in clean.items()}
        record = apply_variant(sd, ops, ancestor)
        module.load_state_dict(sd, strict=True)
        print(f"{model}/{variant}: embedding {len(manifest)} clips", flush=True)
        emb = ev_run.create_embeddings(manifest=manifest, method=model, batch_size=ev["batch_size"],
                                       num_workers=ev["workers"], save_clips=False)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, clip_id=emb["clip_id"], features=vectors(model, emb, weights).astype(np.float32),
                 skipped=emb["skipped"])
        write_json(out.with_suffix(".json"), {"model": model, "variant": variant, "ops": ops, "applied": record})
        del emb
        torch.cuda.empty_cache()
    module.load_state_dict(clean, strict=True)
    stats = weight_stats(clean, mcfg.get("stats", []), ancestor)
    write_json(ABLATION_EMBEDDINGS / model / "weight_stats.json", stats)


# ---- probes and metrics ----------------------------------------------------------------------------------------

def stored_features(model, variant):
    with np.load(features_path(model, variant), allow_pickle=False) as z:
        return pd.DataFrame(z["features"].astype(np.float64), index=pd.Index(z["clip_id"].astype(str), name="clip_id"))


def auroc(y, probs, classes):
    """Binary AUROC (classes[1] positive) or macro one-vs-rest AUROC."""
    from sklearn.metrics import roc_auc_score
    cols = [1] if len(classes) == 2 else range(len(classes))
    return float(np.mean([roc_auc_score(y == classes[j], probs[:, j]) for j in cols]))


def compare(y, base, abl, groups, classes, n, seed):
    k = len(classes)

    def fn(yt, _yp, pr):
        a, b = auroc(yt, pr[:, :k], classes), auroc(yt, pr[:, k:], classes)
        return {"baseline": a, "ablated": b, "delta": b - a}

    point = fn(y, None, np.hstack([base, abl]))
    ci = bootstrap_ci(fn, y, y, groups, n, seed, probs=np.hstack([base, abl]))
    return {"auroc_baseline": point["baseline"], "auroc": point["ablated"], "delta": point["delta"],
            "ci_baseline": ci["baseline"], "ci": ci["ablated"], "delta_ci": ci["delta"]}


def baseline_check(model, feats, probe_cfg):
    """The baseline features against the stored probe embeddings on the shared EchoNet clips."""
    ev = probe_cfg["echovision"]
    try:
        old = load_features("echonet", model, echoalign_weights=Path(ev["root"]) / ev["weights"])
    except FileNotFoundError:
        return None
    ids = feats.index.intersection(old.index)
    a, b = feats.loc[ids].to_numpy(), old.loc[ids].to_numpy()
    cos = (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-30)
    return {"n_clips": int(len(ids)), "max_abs_diff": float(np.abs(a - b).max()), "min_cosine": float(cos.min()),
            "mean_cosine": float(cos.mean())}


def probe_model(model, cfg, probe_cfg, eval_cfg):
    by_name = task_by_name(eval_cfg)
    mcfg = cfg["models"][model]
    preds = {}
    for variant in mcfg["variants"]:
        if not features_path(model, variant).exists():
            print(f"{model}/{variant}: no features, skipped", flush=True)
            continue
        feats = stored_features(model, variant)
        for name in cfg["tasks"]:
            t = by_name[name]
            p, info = run_task(model, t, feats, probe_cfg["sets"][t.set_name], probe_cfg["probe"])
            out = ABLATION_RESULTS / model / variant / f"{name}_preds.csv"
            out.parent.mkdir(parents=True, exist_ok=True)
            p.to_csv(out, index=False, lineterminator="\n")
            preds[variant, name] = (p, info)
            print(f"{model}/{variant}/{name}: C={info['C']} n_train={info['n_train']}", flush=True)
    result = {"model": model, "tasks": cfg["tasks"], "pool": cfg["pool"], "bootstrap": cfg["bootstrap"],
              "baseline_check": baseline_check(model, stored_features(model, "baseline"), probe_cfg),
              "weight_stats": json.loads((ABLATION_EMBEDDINGS / model / "weight_stats.json").read_text()),
              "variants": {}}
    for variant in mcfg["variants"]:
        if (variant, cfg["tasks"][0]) not in preds:
            continue
        rec_path = features_path(model, variant).with_suffix(".json")
        entry = {"applied": json.loads(rec_path.read_text())["applied"], "tasks": {}}
        for name in cfg["tasks"]:
            t = by_name[name]
            test, _ = read_manifest(t.set_name)
            test = test if t.subset is None else test[test["subset"] == t.subset].reset_index(drop=True)
            keep = test[t.label_col].isin(t.classes).to_numpy()
            cols = [f"prob_{c}" for c in t.classes]
            base_p, abl_p = preds["baseline", name][0], preds[variant, name][0]
            info = preds[variant, name][1]
            m = compare(test.loc[keep, t.label_col].to_numpy(object), base_p.loc[keep, cols].to_numpy(),
                        abl_p.loc[keep, cols].to_numpy(), test.loc[keep, "study_id"].to_numpy(object),
                        list(t.classes), cfg["bootstrap"], cfg["seed"])
            entry["tasks"][name] = {**m, "n_test": int(keep.sum()), "n_train": info["n_train"], "C": info["C"],
                                    "n_test_without_features": info["n_test_without_features"]}
        result["variants"][variant] = entry
    ABLATION_RESULTS.mkdir(parents=True, exist_ok=True)
    write_json(ABLATION_RESULTS / f"{model}.json", result)
    return result


def report():
    rows = []
    for f in sorted(ABLATION_RESULTS.glob("*.json")):
        r = json.loads(f.read_text())
        for variant, e in r["variants"].items():
            for task, m in e["tasks"].items():
                rows.append({"model": r["model"], "variant": variant, "task": task,
                             "auroc_baseline": m["auroc_baseline"], "auroc": m["auroc"], "delta": m["delta"],
                             "delta_lo": m["delta_ci"][0], "delta_hi": m["delta_ci"][1], "n_test": m["n_test"]})
    df = pd.DataFrame(rows)
    df.to_csv(ABLATION_RESULTS / "summary.csv", index=False, lineterminator="\n", float_format="%.4f")
    return df


# ---- SLURM -----------------------------------------------------------------------------------------------------

def submit(models, probe_cfg):
    ev = probe_cfg["echovision"]
    # EchoVision's env decodes the clips with its own ffmpeg (GPU nodes have none) and is a ROCm torch build.
    path = os.pathsep.join([str(Path(ev["python"]).parent), os.environ.get("PATH", "")])
    for m in models:
        cmd = ["env", f"PATH={path}", f"PYTHONPATH={ROOT}{os.pathsep}{ev['root']}", "HF_HUB_OFFLINE=1",
               ev["python"], str(ROOT / "scripts" / "ablate_weights.py"), "run", "--model", m]
        print(m, slurm.submit(f"ablate-{m}", cmd), flush=True)


def main():
    cfg, probe_cfg, eval_cfg = configs()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["manifest", "submit", "run", "probe", "report"])
    ap.add_argument("--model")
    ap.add_argument("--models", nargs="+", default=list(cfg["models"]))
    ap.add_argument("--redo", action="store_true", help="re-embed variants whose features exist")
    a = ap.parse_args()
    if a.action == "manifest":
        df = build_manifest(cfg, eval_cfg)
        print(f"{MANIFEST}: {len(df)} clips")
    elif a.action == "submit":
        if not MANIFEST.exists():
            raise SystemExit("run `manifest` first")
        submit(a.models, probe_cfg)
    elif a.action in ("run", "probe"):
        if a.model not in cfg["models"]:
            raise SystemExit(f"--model must be one of {list(cfg['models'])}")
        if a.action == "run":
            embed_variants(a.model, cfg, probe_cfg, redo=a.redo)
        probe_model(a.model, cfg, probe_cfg, eval_cfg)
    else:
        print(report().to_string(index=False))


if __name__ == "__main__":
    main()
