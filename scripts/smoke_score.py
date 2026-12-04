#!/usr/bin/env python3
"""Smoke-check scoring on real manifests with an oracle and a constant-first-class predictor:
    python scripts/smoke_score.py views_private severity_tr quality_camus
"""
import argparse

import pandas as pd

from wsp.config import load_yaml
from wsp.evalsets.manifest import read_manifest
from wsp.paths import EVAL_CONFIG, RESULTS
from wsp.scoring.score import score_run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sets", nargs="+")
    args = ap.parse_args()
    cfg = load_yaml(EVAL_CONFIG)
    smoke_dir = RESULTS / "_smoke_preds"
    smoke_dir.mkdir(parents=True, exist_ok=True)

    for name in args.sets:
        entry = cfg["sets"][name]
        df, _ = read_manifest(name)
        task = "binary" if "binary_only" in entry else "multi"
        lcol = "label_binary" if task == "binary" else "label_multi"
        first_cls = entry["binary_only"]["names"][0] if task == "binary" else entry["classes"][0]

        oracle_csv = smoke_dir / f"{name}_oracle.csv"
        const_csv = smoke_dir / f"{name}_const.csv"
        pd.DataFrame({"clip_id": df["clip_id"], "pred": df[lcol]}).to_csv(oracle_csv, index=False)
        pd.DataFrame({"clip_id": df["clip_id"], "pred": first_cls}).to_csv(const_csv, index=False)

        mo = score_run(oracle_csv, name, task, None, f"_smoke_{name}_oracle", cfg)
        mc = score_run(const_csv, name, task, None, f"_smoke_{name}_const", cfg)
        print(f"{name} ({task}): oracle acc={mo['accuracy']:.4f} bal={mo['balanced_accuracy']:.4f} | "
              f"const({first_cls}) acc={mc['accuracy']:.4f} bal={mc['balanced_accuracy']:.4f}")


if __name__ == "__main__":
    main()
