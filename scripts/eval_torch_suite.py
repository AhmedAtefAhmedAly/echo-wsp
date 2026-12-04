#!/usr/bin/env python3
"""Single-decode multi-model SLURM evaluator for the `open_torch` 32-frame benchmark suite.

Decodes each evaluation set ONCE (`t_frames=32, img_size=224`) and runs all matching checkpoints (`fable`, `astra`,
and their `seed=0` random baselines, including specialist models and unified `all_in_one` models) on GPU in one pass.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from wsp import runs
from wsp.config import load_yaml
from wsp.evalsets.manifest import read_manifest
from wsp.evalsets.sources import read_echonet_dynamic
from wsp.hashing import sha256_file
from wsp.jsonio import write_json
from wsp.paths import EVAL_CONFIG, META_JSON, RESULTS, WRITE_RUNS
from wsp.scoring.metrics import bootstrap_ci
from wsp.scoring.predict import clip_batches, device, prediction_rows, write_preds
from wsp.scoring.score import score_run

T_FRAMES, IMG_SIZE = 32, 224    # the open_torch suite's input

# Maps each eval set -> list of (task_name_in_meta, head_key_in_model, score_task_type, subset, result_suffix)
DATASET_BINDINGS = {
    "views_private": [
        ("views32_5", "views", "multi", "5", "views_priv_sub5"),
        ("all_in_one", "views", "multi", "5", "aio_views_priv_sub5"),
    ],
    "views_cardiobench": [
        ("views32_5", "views", "multi", None, "views_cb"),
        ("all_in_one", "views", "multi", None, "aio_views_cb"),
    ],
    "quality_private": [
        ("quality_bin", "quality", "binary", None, "qbin_priv"),
        ("all_in_one", "quality_bin", "binary", None, "aio_qbin_priv"),
    ],
    "quality_camus": [
        ("quality_bin", "quality", "binary", None, "qbin_camus"),
        ("quality_multi", "quality", "multi", None, "qmul_camus"),
        ("all_in_one", "quality_bin", "binary", None, "aio_qbin_camus"),
        ("all_in_one", "quality_multi", "multi", None, "aio_qmul_camus"),
    ],
    "severity_as": [
        ("severity_bin", "as", "binary", None, "sev_as_bin"),
        ("severity_multi", "as", "multi", None, "sev_as_mul"),
        ("all_in_one", "as_bin", "binary", None, "aio_sev_as_bin"),
        ("all_in_one", "as_multi", "multi", None, "aio_sev_as_mul"),
    ],
    "severity_mr": [
        ("severity_bin", "mr", "binary", None, "sev_mr_bin"),
        ("severity_multi", "mr", "multi", None, "sev_mr_mul"),
        ("all_in_one", "mr_bin", "binary", None, "aio_sev_mr_bin"),
        ("all_in_one", "mr_multi", "multi", None, "aio_sev_mr_mul"),
    ],
    "severity_tr": [
        ("severity_bin", "tr", "binary", None, "sev_tr_bin"),
        ("severity_multi", "tr", "multi", None, "sev_tr_mul"),
        ("all_in_one", "tr_bin", "binary", None, "aio_sev_tr_bin"),
        ("all_in_one", "tr_multi", "multi", None, "aio_sev_tr_mul"),
    ],
    "ef_echonet": [
        ("ef_bin", "ef", "binary", None, "ef_bin_echonet"),
        ("ef_reg", "ef", "regression", None, "ef_reg_echonet"),
        ("all_in_one", "ef_bin", "binary", None, "aio_ef_bin_echonet"),
        ("all_in_one", "ef_reg", "regression", None, "aio_ef_reg_echonet"),
    ],
}


def score_ef_regression(pred_csv: Path, run_name: str, eval_cfg: dict, results_dir: Path = RESULTS) -> dict:
    """Score continuous LVEF (%) predictions against EchoNet-Dynamic test ground truth (`EF` in FileList.csv)."""
    manifest, manifest_meta = read_manifest("ef_echonet")
    src_df = read_echonet_dynamic(eval_cfg["sources"]["echonet_dynamic"])
    gt_map = dict(zip(src_df["clip_id"], src_df["label"].astype(float)))

    preds = pd.read_csv(pred_csv, dtype=str, keep_default_na=False)
    merged = manifest.merge(preds, on="clip_id", how="inner")
    y_true = np.array([gt_map[cid] for cid in merged["clip_id"]], dtype=np.float64)
    y_pred = merged["pred"].astype(float).to_numpy(dtype=np.float64)
    groups = merged["study_id"].to_numpy(dtype=object)

    def _reg_fn(yt, yp, _=None):
        yt_f = yt.astype(np.float64)
        yp_f = yp.astype(np.float64)
        err = yp_f - yt_f
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        ss_tot = float(np.sum((yt_f - yt_f.mean()) ** 2))
        r2 = float(1.0 - np.sum(err ** 2) / max(ss_tot, 1e-12))
        std_p = float(np.std(yp_f))
        std_t = float(np.std(yt_f))
        pearson = float(np.corrcoef(yt_f, yp_f)[0, 1]) if std_p > 1e-9 and std_t > 1e-9 else 0.0
        # Also evaluate implied binary accuracy at clinical 50% threshold
        t_red = yt_f < 50.0
        p_red = yp_f < 50.0
        imp_acc = float(np.mean(t_red == p_red))
        sens = float(np.mean(p_red[t_red])) if np.any(t_red) else 0.0
        spec = float(np.mean(~p_red[~t_red])) if np.any(~t_red) else 0.0
        return {
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "pearson_r": pearson,
            "implied_binary_acc": imp_acc,
            "implied_binary_bal_acc": 0.5 * (sens + spec),
        }

    metrics = _reg_fn(y_true, y_pred)
    boot_cfg = eval_cfg.get("bootstrap", {"n": 1000, "seed": 42})
    metrics["ci"] = bootstrap_ci(_reg_fn, y_true, y_pred, groups, n=int(boot_cfg["n"]), seed=int(boot_cfg["seed"]))
    metrics["n"] = int(len(merged))
    metrics["pred_mean"] = float(np.mean(y_pred))
    metrics["pred_std"] = float(np.std(y_pred))
    metrics["true_mean"] = float(np.mean(y_true))
    metrics["inputs"] = {
        "set": "ef_echonet",
        "task": "regression",
        "pred_csv": str(pred_csv),
        "pred_sha256": sha256_file(pred_csv),
        "manifest_sha256": manifest_meta.get("sha256"),
    }

    out_dir = Path(results_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "metrics.json", metrics)
    pd.DataFrame({
        "clip_id": merged["clip_id"],
        "study_id": merged["study_id"],
        "ef_true": y_true,
        "ef_pred": y_pred,
        "abs_error": np.abs(y_pred - y_true),
    }).to_csv(out_dir / "per_clip.csv", index=False, lineterminator="\n")
    return metrics


def discover_latest_torch_runs(write_root: Path = WRITE_RUNS, include_random: bool = True) -> dict[tuple[str, str, str], Path]:
    """Return `{(arm, reader, task_name): round0_dir}` selecting the latest timestamped run for each pair."""
    found: dict[tuple[str, str, str], tuple[str, Path]] = {}
    for meta_path in sorted(write_root.glob(f"open_torch_*/independent/*/round0/{META_JSON}")):
        meta = json.loads(meta_path.read_text())
        if meta.get("arch") != "open_torch":
            continue
        r0_dir = meta_path.parent
        key = ("independent", meta["reader"], meta["task_name"])
        stamp = r0_dir.parent.name
        if key not in found or stamp > found[key][0]:
            found[key] = (stamp, r0_dir)
            if include_random:
                rand_cand = write_root / meta["exp"] / "random" / f"{stamp}_seed0" / "round0"
                if rand_cand.is_dir():
                    found[("random", meta["reader"], meta["task_name"])] = (stamp, rand_cand)
    return {k: v[1] for k, v in found.items()}


def evaluate_set(
    set_name: str,
    runs_map: dict[tuple[str, str, str], Path],
    eval_cfg: dict,
    device: torch.device,
    batch_size: int = 32,
    skip_existing: bool = True,
    results_dir: Path = RESULTS,
) -> list[dict]:
    bindings = DATASET_BINDINGS[set_name]
    active_specs = []
    loaded_models: dict[Path, tuple[torch.nn.Module, dict]] = {}

    for (arm, reader, task_name), r0_dir in sorted(runs_map.items()):
        heads = runs.read_meta(r0_dir)["heads"]
        for b_task, head_key, score_type, subset, res_suffix in bindings:
            if b_task != task_name or head_key not in heads:   # a model may implement a subset of a task's heads
                continue
            prefix = f"torch_{reader}" if arm == "independent" else f"torch_rand_{reader}"
            run_name = f"{prefix}_{res_suffix}"
            if skip_existing and (Path(results_dir) / run_name / "metrics.json").is_file():
                print(f"[SKIP-DONE] {run_name}", flush=True)
                continue
            if r0_dir not in loaded_models:
                meta = runs.read_meta(r0_dir)
                mdl = runs.load_net(r0_dir).to(device).eval()
                loaded_models[r0_dir] = (mdl, meta)
            active_specs.append((r0_dir, head_key, score_type, subset, run_name))

    if not active_specs:
        return []

    df_full, _ = read_manifest(set_name)
    # Determine whether we only need subset=="5" (e.g. views_private when only 5-view heads are active)
    subsets_needed = {s[3] for s in active_specs}
    if subsets_needed == {"5"}:
        df = df_full[df_full["subset"] == "5"].reset_index(drop=True)
    else:
        df = df_full

    rows_by_spec: dict[str, list[dict]] = {s[4]: [] for s in active_specs}
    unique_rdirs = sorted({s[0] for s in active_specs})

    print(f"=== Evaluating {set_name} ({len(df)} clips) across {len(unique_rdirs)} models ({len(active_specs)} heads) ===", flush=True)
    with torch.no_grad():
        for batch_df, x in clip_batches(df, T_FRAMES, IMG_SIZE, batch_size, device, log=set_name):
            outs = {rdir: loaded_models[rdir][0](x) for rdir in unique_rdirs}     # one forward per network
            for rdir, head_key, score_type, subset, run_name in active_specs:
                meta = loaded_models[rdir][1]
                rows_by_spec[run_name] += prediction_rows(
                    batch_df["clip_id"], runs.select_head(outs[rdir], head_key), list(meta["heads"][head_key]),
                    regression=score_type == "regression")

    summaries = []
    for rdir, head_key, score_type, subset, run_name in active_specs:
        pred_csv = write_preds(rows_by_spec[run_name], rdir / f"preds_{run_name}.csv", df, T_FRAMES, IMG_SIZE)
        if score_type == "regression":
            m = score_ef_regression(pred_csv, run_name, eval_cfg, results_dir=results_dir)
            print(f"RESULT {run_name:40s}: MAE={m['mae']:.2f} RMSE={m['rmse']:.2f} r={m['pearson_r']:+.3f} "
                  f"imp_acc={m['implied_binary_acc']:.4f}", flush=True)
        else:
            m = score_run(pred_csv, set_name, score_type, subset, run_name, eval_cfg, results_dir=results_dir)
            auroc_s = f" auroc={m['auroc']:.4f}" if m.get("auroc") is not None else ""
            print(f"RESULT {run_name:40s}: acc={m['accuracy']:.4f} bal_acc={m['balanced_accuracy']:.4f} "
                  f"f1={m['macro_f1']:.4f}{auroc_s}", flush=True)
        summaries.append({"run": run_name, "metrics": m})
    return summaries


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=list(DATASET_BINDINGS), help="eval sets to score")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--no-random", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-run even if metrics.json exists")
    args = ap.parse_args()

    dev = device()
    eval_cfg = load_yaml(EVAL_CONFIG)
    runs_map = discover_latest_torch_runs(include_random=not args.no_random)
    print(f"Discovered {len(runs_map)} open_torch checkpoints on device={dev}", flush=True)
    for s in args.sets:
        evaluate_set(s, runs_map, eval_cfg, dev, batch_size=args.batch_size, skip_existing=not args.force)


if __name__ == "__main__":
    main()
