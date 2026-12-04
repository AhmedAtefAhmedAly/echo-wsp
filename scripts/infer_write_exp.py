#!/usr/bin/env python3
"""Run GPU inference for a written network (any family) on a frozen eval manifest, then score it.
Always submit real-dataset inference via SLURM (never run on the login node):
    python scripts/submit.py infer-exp1 -- python scripts/infer_write_exp.py \\
        --run-dir write_runs/.../round0 --set views_private --task multi --subset 5 --run exp1_v5_r0
"""
import argparse
from pathlib import Path

from wsp.config import load_yaml
from wsp.paths import EVAL_CONFIG
from wsp.scoring.predict import predict_run
from wsp.scoring.score import score_run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--set", dest="set_name", required=True)
    ap.add_argument("--head", default=None, help="head name (default: first head in meta.json)")
    ap.add_argument("--task", choices=["multi", "binary", "regression"], required=True)
    ap.add_argument("--subset", default=None)
    ap.add_argument("--run", required=True, help="output folder name under results/")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--tag-suffix", default="", help="appended to the preds file name, so a rerun keeps earlier files")
    args = ap.parse_args()

    pred_csv = predict_run(args.run_dir, args.set_name, head=args.head, subset=args.subset,
                           batch_size=args.batch_size, tag_suffix=args.tag_suffix)
    if args.task == "regression":
        print(f"Wrote regression predictions: {pred_csv}")
        return
    metrics = score_run(pred_csv, args.set_name, args.task, args.subset, args.run, load_yaml(EVAL_CONFIG))
    print(f"Scored {args.run}: acc={metrics['accuracy']:.4f} bal_acc={metrics['balanced_accuracy']:.4f} "
          f"macro_f1={metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
