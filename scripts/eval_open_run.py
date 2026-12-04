#!/usr/bin/env python3
"""Score an open-architecture run (`round0`, `round1` if revised, and its matched `seed=0` random baseline)
on `views_private` (subset 5) and `views_cardiobench`. Submit via SLURM (ROCm env):
    ${WSP_GPU_PYTHON} scripts/submit.py eval-open-tag -- \\
        python scripts/eval_open_run.py --tag opus --run-root write_runs/open_exp1_views/independent/views_5_...
"""
import argparse
import json
from pathlib import Path

from wsp import runs
from wsp.config import load_yaml
from wsp.paths import EVAL_CONFIG, SUMMARY_JSON, WRITE_RUNS
from wsp.scoring.predict import predict_run
from wsp.scoring.score import score_run


def _eval_one(round_dir: Path, run_prefix: str, eval_cfg: dict, batch_size: int):
    for set_name, sub, short in (("views_private", "5", "priv"), ("views_cardiobench", None, "cb")):
        run_name = f"{run_prefix}_{short}_pp2"
        pred_csv = predict_run(round_dir, set_name, head="views", subset=sub,
                               batch_size=batch_size, tag_suffix="_pp2")
        m = score_run(pred_csv, set_name, "multi", sub, run_name, eval_cfg)
        print(f"RESULT {run_name:36s}: acc={m['accuracy']:.4f} bal_acc={m['balanced_accuracy']:.4f} "
              f"macro_f1={m['macro_f1']:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="short model tag for results/ folder names (e.g. opus, astra)")
    ap.add_argument("--run-root", required=True, type=Path, help="run root folder containing round0/, summary.json, etc.")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    eval_cfg = load_yaml(EVAL_CONFIG)
    run_root = Path(args.run_root)
    summary = json.loads((run_root / SUMMARY_JSON).read_text())

    # 1. Score round0 (pure blind one-shot)
    _eval_one(run_root / "round0", f"open_{args.tag}_v5_r0", eval_cfg, args.batch_size)

    # 2. Score final round if revised after zero-data diagnostic
    fin = int(summary["final_round"])
    if fin > 0 and (run_root / f"round{fin}").is_dir():
        _eval_one(run_root / f"round{fin}", f"open_{args.tag}_v5_r{fin}", eval_cfg, args.batch_size)

    # 3. Score matched random-weight baseline (seed=0)
    exp_name = runs.read_meta(run_root / "round0").get("exp", "open_exp1_views")
    target_round = f"round{fin}"
    candidates = [
        WRITE_RUNS / exp_name / "random" / f"{run_root.name}_seed0" / "round0",
        WRITE_RUNS / exp_name / "random" / f"{run_root.name}_{target_round}_seed0" / "round0",
        WRITE_RUNS / exp_name / "random" / f"{run_root.name}_round0_seed0" / "round0",
    ]
    for rand_dir in candidates:
        if rand_dir.is_dir():
            _eval_one(rand_dir, f"open_rand_{args.tag}_v5", eval_cfg, args.batch_size)
            break


if __name__ == "__main__":
    main()
