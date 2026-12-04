#!/usr/bin/env python3
"""Run open-architecture weight-space programming (`round0` one-shot + optional zero-data inspection `round1`)
and build its matched random-weight baseline:
    python scripts/run_open_write_exp.py --exp open_exp1_views --reader opus
    python scripts/run_open_write_exp.py --exp open_exp1_views --reader astra
    python scripts/run_open_write_exp.py --exp open_exp1_views --reader openai --revisions 0
"""
import argparse

from wsp import runs
from wsp.config import load_yaml
from wsp.open_arch import make_open_random_baseline, run_open_oneshot
from wsp.paths import OPEN_WRITE_CONFIG


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="open_exp1_views", help="experiment key in configs/open_write_exp.yaml")
    ap.add_argument("--reader", default=None, help="reader key in configs/run.yaml (e.g. opus, fable, openai, o3)")
    ap.add_argument("--model", default=None, help="optional provider model name override for the reader's provider")
    ap.add_argument("--revisions", type=int, default=None, help="override max_revisions (0 = pure blind one-shot)")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0], help="seeds for matched random-weight baseline")
    args = ap.parse_args()

    cfg = load_yaml(OPEN_WRITE_CONFIG)
    if args.exp not in cfg["experiments"]:
        raise SystemExit(f"unknown exp {args.exp!r}; known: {list(cfg['experiments'])}")

    out_dir = run_open_oneshot(
        args.exp, reader_name=args.reader, model_override=args.model, max_revisions=args.revisions, cfg=cfg
    )
    summary = runs.read_summary(out_dir)
    final_dir = out_dir / f"round{summary['final_round']}"
    r0_meta = runs.read_meta(out_dir / "round0")
    fin_meta = runs.read_meta(final_dir)

    print(f"round0 (oneshot): {out_dir / 'round0'} "
          f"(params={r0_meta['total_params']:,}, nonzero={r0_meta['nonzero_params']:,})")
    if summary["final_round"] > 0:
        print(f"final  (round{summary['final_round']}): {final_dir} "
              f"(params={fin_meta['total_params']:,}, nonzero={fin_meta['nonzero_params']:,})")
    else:
        print(f"review outcome  : KEEP (n_revisions={summary['n_revisions']})")

    for seed in args.seeds:
        rand_dir = make_open_random_baseline(final_dir, seed=seed)
        print(f"random (seed={seed}) : {rand_dir}")


if __name__ == "__main__":
    main()
