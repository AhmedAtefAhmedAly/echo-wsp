#!/usr/bin/env python3
"""Run the TimeSformer-S weight-writing / weight-editing experiments (round0 one-shot + round1 review):
    python scripts/run_write_exp.py --exp all --arm edit --reader opus
    python scripts/run_write_exp.py --exp exp1_views --arm both --reader opus
"""
import argparse
import json

from wsp import runs
from wsp.config import load_yaml
from wsp.paths import WRITE_CONFIG
from wsp.write_harness import run_edit, run_from_scratch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="all", help="experiment key or 'all'")
    ap.add_argument("--arm", choices=["edit", "independent", "both"], default="edit")
    ap.add_argument("--reader", default=None, help="reader key in configs/run.yaml (default: configs/write_exp.yaml)")
    args = ap.parse_args()

    cfg = load_yaml(WRITE_CONFIG)
    exps = list(cfg["experiments"]) if args.exp == "all" else [args.exp]
    for exp in exps:
        if exp not in cfg["experiments"]:
            raise SystemExit(f"unknown exp {exp!r}; known: {list(cfg['experiments'])}")
        print(f"\n=== {exp} ===")
        small_dir = run_from_scratch(exp, "small", reader_name=args.reader, cfg=cfg)
        s_sum = runs.read_summary(small_dir)
        small_final = small_dir / f"round{s_sum['final_round']}"
        print(f"  small (scratch): {small_dir} (final=round{s_sum['final_round']}, revisions={s_sum['n_revisions']})")
        if args.arm in ("edit", "both"):
            edit_dir = run_edit(exp, small_final, reader_name=args.reader, cfg=cfg)
            e_sum = runs.read_summary(edit_dir)
            for rd in sorted(set(["round0", f"round{e_sum['final_round']}"])):
                dfp = edit_dir / rd / "diff.json"
                if dfp.exists():
                    diff = json.loads(dfp.read_text())["by_group"]
                    print(f"  big (edit {rd}): {edit_dir / rd}")
                    print("    where edited :", {g: round(v["frac_changed"], 3) for g, v in diff.items()})
        if args.arm in ("independent", "both"):
            big_dir = run_from_scratch(exp, "big", reader_name=args.reader, cfg=cfg)
            b_sum = runs.read_summary(big_dir)
            print(f"  big (scratch)  : {big_dir} (final=round{b_sum['final_round']}, revisions={b_sum['n_revisions']})")


if __name__ == "__main__":
    main()
