#!/usr/bin/env python3
"""Evaluate only the open_torch runs of the given readers (author tags) with scripts/eval_torch_suite.py's bindings,
so scoring one hand-written model does not also score every other unscored checkpoint in write_runs/.
    python scripts/eval_torch_reader.py --readers fable --sets views_private views_cardiobench severity_as
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_torch_suite import DATASET_BINDINGS, discover_latest_torch_runs, evaluate_set  # noqa: E402

from wsp.config import load_yaml  # noqa: E402
from wsp.paths import EVAL_CONFIG  # noqa: E402
from wsp.scoring.predict import device  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--readers", nargs="+", required=True)
    ap.add_argument("--sets", nargs="+", default=list(DATASET_BINDINGS))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--force", action="store_true", help="re-run even if metrics.json exists")
    args = ap.parse_args()
    runs_map = {k: v for k, v in discover_latest_torch_runs(include_random=False).items() if k[1] in args.readers}
    if not runs_map:
        raise SystemExit(f"no open_torch runs for readers {args.readers}")
    dev = device()
    print(f"Evaluating {len(runs_map)} run(s) on device={dev}: " + ", ".join(str(p) for p in runs_map.values()), flush=True)
    eval_cfg = load_yaml(EVAL_CONFIG)
    for s in args.sets:
        evaluate_set(s, runs_map, eval_cfg, dev, batch_size=args.batch_size, skip_existing=not args.force)


if __name__ == "__main__":
    main()
