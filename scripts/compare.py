#!/usr/bin/env python3
"""Compare two scored runs (small-task vs big-task):
    python scripts/compare.py --set S --small RUN --big RUN --kind add_class|binary_to_multi --out NAME
"""
import argparse
import json

import pandas as pd

from wsp.config import load_yaml
from wsp.jsonio import write_json
from wsp.paths import EVAL_CONFIG, RESULTS
from wsp.scoring.compare import compare_add_class, compare_binary_to_multi


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", dest="set_name", required=True)
    ap.add_argument("--small", required=True)
    ap.add_argument("--big", required=True)
    ap.add_argument("--kind", choices=["add_class", "binary_to_multi"], required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = load_yaml(EVAL_CONFIG)
    entry = cfg["sets"][args.set_name]
    small_df = pd.read_csv(RESULTS / args.small / "per_clip.csv", dtype=str, keep_default_na=False)
    big_df = pd.read_csv(RESULTS / args.big / "per_clip.csv", dtype=str, keep_default_na=False)

    if args.kind == "add_class":
        res = compare_add_class(small_df, big_df, entry["new_class"])
        changed_ids = res["changed_clip_ids"]
    else:
        bcfg = entry["binary"]
        res = compare_binary_to_multi(small_df, big_df, list(bcfg["names"]), list(bcfg["positive"]))
        changed_ids = res["disagree_clip_ids"]

    out_dir = RESULTS / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "compare.json", res)
    pd.DataFrame({"clip_id": changed_ids}).to_csv(out_dir / "changed_clips.csv", index=False, lineterminator="\n")
    print(json.dumps({k: v for k, v in res.items() if not k.endswith("_ids")}, indent=2))


if __name__ == "__main__":
    main()
