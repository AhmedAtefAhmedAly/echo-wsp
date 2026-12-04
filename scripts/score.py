#!/usr/bin/env python3
"""Score a predictions CSV against a frozen eval manifest:
    python scripts/score.py --set S --task multi|binary [--subset 5] --pred FILE --run NAME
"""
import argparse
import json
from pathlib import Path

from wsp.config import load_yaml
from wsp.paths import EVAL_CONFIG
from wsp.scoring.score import score_run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", dest="set_name", required=True)
    ap.add_argument("--task", choices=["multi", "binary"], required=True)
    ap.add_argument("--subset", default=None)
    ap.add_argument("--pred", required=True, type=Path)
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    cfg = load_yaml(EVAL_CONFIG)
    metrics = score_run(args.pred, args.set_name, args.task, args.subset, args.run, cfg)
    print(json.dumps({k: v for k, v in metrics.items() if k != "confusion"}, indent=2))


if __name__ == "__main__":
    main()
