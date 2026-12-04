#!/usr/bin/env python3
"""Recompute every saved prediction file as AUROC (read-only on experiments; CPU only).

Labels are loaded exactly as wsp.scoring.score.score_run does (manifest, subset filter, pred_map, label column).
Binary: AUROC of prob_<positive> (EF regression files: -pred).  Multi-class: macro one-vs-rest AUROC over the classes
that have a prob column and both positives and negatives.  Existing accuracy / balanced accuracy are recomputed only
to validate the label loading against results/*/metrics.json (written to validation.csv, never reported).
Writes results/auroc/auroc_all.csv and results/auroc/validation.csv.

    python scripts/recompute_auroc.py
"""
import glob, json, os, re
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

from wsp.config import load_yaml
from wsp.evalsets.manifest import read_manifest
from wsp.hashing import sha256_file
from wsp.paths import EVAL_CONFIG, ROOT
from wsp.scoring.metrics import classification_metrics

OUT = ROOT / "results" / "auroc"
CFG = load_yaml(EVAL_CONFIG)
SETS = sorted(CFG["sets"], key=len, reverse=True)
MANIFESTS = {}


def manifest(name):
    if name not in MANIFESTS:
        MANIFESTS[name] = read_manifest(name)[0]
    return MANIFESTS[name]


# ---------- which file is which (results/*/metrics.json first, filename + columns as fallback) ----------
def known_inputs():
    m, by_sha = {}, {}
    for f in glob.glob(str(ROOT / "results/*/metrics.json")):
        j = json.load(open(f)); i = j.get("inputs")
        if not i:
            continue
        rec = dict(set=i["set"], task=i["task"], subset=i.get("subset"), results_run=Path(f).parent.name, metrics=j)
        m[i["pred_csv"]] = rec
        by_sha.setdefault(i.get("pred_sha256"), rec)
    return m, by_sha


def infer(path, cols):
    name = Path(path).name
    s = next((s for s in SETS if name.startswith(f"preds_{s}_")), None)
    if s is None:
        return None
    subset = "5" if "_sub5" in name else None
    if s.startswith("views"):
        task = "multi"
    elif s == "quality_camus":
        task = "multi" if "prob_Good" in cols else "binary"
    elif s.startswith("severity"):
        task = "multi" if "prob_Normal" in cols else "binary"
    else:
        task = "binary"
    return dict(set=s, task=task, subset=subset, results_run="", metrics=None)


# ---------- metadata from the path ----------
WRITERS = ["opus55hand10m", "opus55hand", "opus55geom", "antigravity", "fable", "astra", "opus", "k2"]


def writer_of(name):
    toks = re.split(r"_", name)
    for w in WRITERS:
        if w in toks:
            return w
    return "random" if "seed" in name else "?"


def meta(p):
    rel = Path(p).relative_to(ROOT).parts
    ts = re.compile(r"_\d{8}T\d{6}Z_[0-9a-f]+")
    d = dict(experiment="", writer="", container="", arm="", run="", round=np.nan)
    if rel[0] == "results":
        mdl = rel[1].split("_")[1]
        d.update(experiment="probe", writer=mdl, container="linear-probe", arm="foundation-model probe", run=rel[1])
        return d
    exp = rel[1]
    d["experiment"] = exp
    rd = [x for x in rel if re.fullmatch(r"(round|iter)\d+", x)]
    d["round"] = int(re.sub(r"\D", "", rd[0])) if rd else np.nan
    if exp.startswith(("loop_fixed_", "loop_own_")):
        d["container"] = "fixed" if exp.startswith("loop_fixed_") else "own"
        d["writer"] = rel[2].split("_")[0]; d["run"] = f"{exp}/{rel[2]}"; d["arm"] = "loop"
    elif exp == "loop_exp1_views":
        d.update(container="fixed", writer=writer_of(rel[2]), run=f"{exp}/{rel[2]}", arm="loop (first views loop)")
    else:
        d["container"] = "one-shot"
        idx = list(rel).index(rd[0]) if rd else len(rel) - 1
        d["arm"] = "/".join(rel[2:idx - 1]) if idx - 1 > 2 else rel[2]
        runname = rel[idx - 1]
        d["writer"] = writer_of(ts.sub("", runname)); d["run"] = f"{exp}/{'/'.join(rel[2:idx])}"
        if d["writer"] == "random":
            of = writer_of(ts.sub("", runname))
        if "random" in rel and re.search(r"(opus|fable|astra)", runname):
            d["writer"] = "random(" + writer_of(runname.replace("seed0", "")) + ")"
    # open torch: views_valves etc keep writer token
    return d


# ---------- scoring ----------
def score_file(p, rec):
    entry = CFG["sets"][rec["set"]]
    man = manifest(rec["set"])
    if rec["subset"] is not None:
        man = man[man["subset"] == rec["subset"]].reset_index(drop=True)
    preds = pd.read_csv(p, dtype=str, keep_default_na=False)
    missing = [c for c in man["clip_id"] if c not in set(preds["clip_id"])]
    if missing:
        return dict(n=0, auroc=np.nan, note=f"missing {len(missing)} clips"), None
    merged = man.merge(preds, on="clip_id", how="inner")
    pred_map = entry.get("pred_map") or {}
    rev = {v: k for k, v in pred_map.items()}
    if pred_map:
        merged["pred"] = merged["pred"].map(lambda x: pred_map.get(x, x))
    task = rec["task"]
    if task in ("binary", "regression"):
        bc = entry.get("binary") or entry.get("binary_only")
        classes = list(bc["names"]); lab = "label_binary"
    else:
        classes = list(entry["classes"])
        if rec["subset"] is None and "new_class" in entry:
            classes += [entry["new_class"]]
        lab = "label_multi"
    y = merged[lab].to_numpy(dtype=object)
    info = dict(n=int(len(merged)), note="")
    if task in ("binary", "regression"):
        col = f"prob_{classes[1]}"
        if col in merged.columns:
            s = merged[col].astype(float).to_numpy()
            if not np.isfinite(s).all():
                return dict(info, auroc=np.nan, note="non-finite scores (NaN network output)"), merged
        elif task == "regression":
            s = -merged["pred"].astype(float).to_numpy()      # lower predicted EF -> more likely reduced
            info["note"] = "regression: score = -predicted EF"
        else:
            return dict(info, auroc=np.nan, note="no probability column"), merged
        pos = y == classes[1]
        info["auroc"] = float(roc_auc_score(pos.astype(int), s)) if pos.any() and (~pos).any() else np.nan
    else:
        aucs, used = [], []
        for c in classes:
            col = next((k for k in (f"prob_{c}", f"prob_{rev.get(c)}") if k in merged.columns), None)
            pos = y == c
            if col is None or not pos.any() or pos.all():
                continue
            sc_ = merged[col].astype(float).to_numpy()
            if not np.isfinite(sc_).all():
                return dict(info, auroc=np.nan, note="non-finite scores (NaN network output)"), merged
            aucs.append(roc_auc_score(pos.astype(int), sc_)); used.append(c)
        info["auroc"] = float(np.mean(aucs)) if aucs else np.nan
        if len(used) < len(classes):
            info["note"] = f"classes scored: {len(used)}/{len(classes)}"
    # validation values (never reported): accuracy / balanced accuracy as score_run computes them
    if task != "regression" and rec["metrics"] is not None:
        m = classification_metrics(y, merged["pred"].to_numpy(dtype=object), classes)
        info["_acc"], info["_bal"] = m["accuracy"], m["balanced_accuracy"]
    return info, merged


def main():
    known, by_sha = known_inputs()
    files = sorted(glob.glob(str(ROOT / "write_runs/**/preds*.csv"), recursive=True)
                   + glob.glob(str(ROOT / "results/**/preds*.csv"), recursive=True))
    rows, val = [], []
    for p in files:
        cols = list(pd.read_csv(p, nrows=0).columns)
        rec = known.get(p)
        how = "metrics.json"
        if rec is None:
            rec = by_sha.get(sha256_file(Path(p)))
            how = "sha256 match" if rec else "filename"
            if rec is None:
                rec = infer(p, cols)
        if rec is None:
            rows.append(dict(file=os.path.relpath(p, ROOT), note="could not resolve label set")); continue
        info, _ = score_file(p, rec)
        d = meta(Path(p))
        task_name = rec["set"].split("_")[0]
        pp = "pp2" if Path(p).stem.endswith("_pp2") else "v1"
        split = "val" if (rec["set"].endswith("_loopval") or rec["set"] == "views_private_val") else "test"
        rows.append(dict(run=d["run"], experiment=d["experiment"], writer=d["writer"], container=d["container"],
                         arm=d["arm"], task=task_name, set=rec["set"], subset=rec["subset"] or "", split=split,
                         round=d["round"], preproc=pp, n=info["n"], auroc=info["auroc"], label_task=rec["task"],
                         note=info["note"], label_src=how, results_run=rec["results_run"],
                         file=os.path.relpath(p, ROOT)))
        if rec["metrics"] is not None and "_acc" in info:
            mm = rec["metrics"]
            val.append(dict(file=os.path.relpath(p, ROOT), acc_diff=abs(info["_acc"] - mm["accuracy"]),
                            bal_diff=abs(info["_bal"] - mm["balanced_accuracy"]),
                            auroc_old=mm.get("auroc"), auroc_new=info["auroc"]))
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "auroc_all.csv", index=False, lineterminator="\n")
    v = pd.DataFrame(val)
    v["auroc_diff"] = (v["auroc_old"].astype(float) - v["auroc_new"]).abs()
    v.to_csv(OUT / "validation.csv", index=False, lineterminator="\n")
    print(len(df), "rows;", df["auroc"].isna().sum(), "without AUROC")
    print("label-loading check on", len(v), "files: max |acc diff|", v.acc_diff.max(), " max |bal diff|", v.bal_diff.max(),
          " max |auroc diff| (binary, n=%d)" % v.auroc_diff.notna().sum(), v.auroc_diff.max())


if __name__ == "__main__":
    main()
