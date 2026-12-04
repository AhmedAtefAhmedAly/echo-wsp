#!/usr/bin/env python3
"""How much of a written network's failure on a two-class task is only its cutoff?

For every scored run under results/ whose task is binary (or an EF regression, read as reduced = LVEF < 50%), joins
the network's saved scores (write_runs/**/preds_<run>.csv: prob of the positive class, or the predicted LVEF) with
the labels in results/<run>/per_clip.csv and reports:
  as_written       balanced accuracy at the network's own decision (argmax, or 50% for EF regression)
  auroc            how well its score ranks the two classes, whatever the cutoff
  best_cutoff      balanced accuracy at the single best cutoff on the TEST set itself: an upper-bound diagnostic of
                   what one number set from data would give, never a result of the network
Writes results/cutoff_diagnostic.csv. Reads saved files only (no clips), so it can run anywhere:
    python scripts/cutoff_diagnostic.py --runs 'torch_*'
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from wsp.config import load_yaml
from wsp.paths import EVAL_CONFIG, RESULTS, WRITE_RUNS

EF_CUT = 50.0


def best_cutoff_bal_acc(y: np.ndarray, s: np.ndarray) -> float:
    """Best balanced accuracy over all cutoffs `s >= t` -> positive (y is 0/1)."""
    order = np.argsort(-s, kind="mergesort")
    ys, ss = y[order], s[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    last = np.r_[ss[1:] != ss[:-1], True]           # only cut between distinct scores
    tpr = tp[last] / max(ys.sum(), 1)
    tnr = 1 - fp[last] / max((1 - ys).sum(), 1)
    return float(max(0.5, ((tpr + tnr) / 2).max()))


def positive_class(set_name: str, eval_cfg: dict) -> str:
    entry = eval_cfg["sets"][set_name]
    names = (entry.get("binary") or entry.get("binary_only"))["names"]
    return names[1]


def score_run(run_dir: Path, eval_cfg: dict) -> dict | None:
    import json
    m = json.loads((run_dir / "metrics.json").read_text())
    inp = m.get("inputs", {})
    task, set_name = inp.get("task"), inp.get("set")
    preds = sorted(WRITE_RUNS.glob(f"**/preds_{run_dir.name}.csv"))
    if task not in ("binary", "regression") or not preds or not (run_dir / "per_clip.csv").exists():
        return None
    p = pd.read_csv(preds[-1])
    lab = pd.read_csv(run_dir / "per_clip.csv")
    if task == "regression":
        df = lab[["clip_id", "ef_true", "ef_pred"]].dropna()
        y = (df["ef_true"] < EF_CUT).astype(int).to_numpy()
        s = -df["ef_pred"].to_numpy(float)                       # lower predicted EF = more likely reduced
        as_written = balanced_accuracy_score(y, (df["ef_pred"] < EF_CUT).astype(int))
        pos = "reduced (EF < 50%)"
    else:
        pos = positive_class(set_name, eval_cfg)
        df = lab[["clip_id", "label", "pred"]].merge(p[["clip_id", f"prob_{pos}"]], on="clip_id")
        y = (df["label"] == pos).astype(int).to_numpy()
        s = df[f"prob_{pos}"].to_numpy(float)
        as_written = balanced_accuracy_score(df["label"], df["pred"])
    auroc = float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")
    return {"run": run_dir.name, "set": set_name, "task": task, "positive": pos, "n": int(len(y)),
            "as_written": round(float(as_written), 4), "auroc": round(auroc, 4),
            "best_cutoff": round(best_cutoff_bal_acc(y, s), 4)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="torch_*", help="glob of run folders under results/")
    ap.add_argument("--out", default="cutoff_diagnostic.csv")
    a = ap.parse_args()
    eval_cfg = load_yaml(EVAL_CONFIG)
    rows = [r for d in sorted(RESULTS.glob(a.runs)) if (d / "metrics.json").exists()
            for r in [score_run(d, eval_cfg)] if r]
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / a.out, index=False, lineterminator="\n")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
