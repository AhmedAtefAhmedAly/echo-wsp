#!/usr/bin/env python3
"""Fit and score a linear probe for every model x eval-set task (configs/probe.yaml). Each run writes
results/probe_<model>_<task>/ (preds.csv, probe.json, and the scorer's metrics.json, confusion.csv, per_clip.csv);
the summary goes to results/probe_summary.csv. Run as a SLURM job:
    python scripts/submit.py probes -- python scripts/run_probes.py
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from wsp.config import load_yaml
from wsp.jsonio import write_json
from wsp.paths import EVAL_CONFIG, PROBE_CONFIG, RESULTS
from wsp.probe.features import load_features
from wsp.probe.run import run_task
from wsp.probe.sets import tasks
from wsp.scoring.score import score_run


def summary_row(run_dir):
    """One summary row from a finished probe run's own files."""
    info = json.loads((run_dir / "probe.json").read_text())
    m = json.loads((run_dir / "metrics.json").read_text())
    inp = m["inputs"]
    return {"model": info["model"], "set": inp["set"], "task": inp["task"], "subset": inp["subset"] or "",
            "n": m["n"], "accuracy": m["accuracy"], "balanced_accuracy": m["balanced_accuracy"],
            "macro_f1": m["macro_f1"], "auroc": m.get("auroc"),
            "n_without_features": info["n_test_without_features"]}


def write_summary():
    """results/probe_summary.csv, rebuilt from every finished run (so an interrupted job loses nothing)."""
    rows = [summary_row(d) for d in sorted(RESULTS.glob("probe_*")) if (d / "metrics.json").exists()]
    df = pd.DataFrame(rows).sort_values(["set", "task", "subset", "model"])
    df.to_csv(RESULTS / "probe_summary.csv", index=False, lineterminator="\n")
    return df


def main():
    cfg = load_yaml(PROBE_CONFIG)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=cfg["models"])
    ap.add_argument("--sets", nargs="+", default=list(cfg["sets"]))
    ap.add_argument("--redo", action="store_true", help="refit runs that already have results")
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    if a.summary_only:
        print(write_summary().to_string(index=False))
        return
    eval_cfg = load_yaml(EVAL_CONFIG)
    weights = Path(cfg["echovision"]["root"]) / cfg["echovision"]["weights"]
    cohort_of = {s: c for c, names in cfg["cohorts"].items() for s in names}
    for model in a.models:
        cache = {}
        for set_name in a.sets:
            for task in tasks(set_name, eval_cfg):
                run = f"probe_{model}_{task.name}"
                out = RESULTS / run
                if (out / "metrics.json").exists() and not a.redo:
                    print(f"done already: {run}", flush=True)
                    continue
                cohort = cohort_of[set_name]
                if cohort not in cache:
                    cache[cohort] = load_features(cohort, model, echoalign_weights=weights)
                preds, info = run_task(model, task, cache[cohort], cfg["sets"][set_name], cfg["probe"])
                out.mkdir(parents=True, exist_ok=True)
                preds.to_csv(out / "preds.csv", index=False, lineterminator="\n")
                write_json(out / "probe.json", {"model": model, "task": task.name, **info})
                score_run(out / "preds.csv", set_name, task.task, task.subset, run, eval_cfg)
                print(json.dumps(summary_row(out)), flush=True)
    write_summary()


if __name__ == "__main__":
    main()
