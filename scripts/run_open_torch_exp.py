#!/usr/bin/env python3
"""Run 1-turn, zero-loop pure-PyTorch weight-writing experiments (`open_torch_v1`):
    python scripts/run_open_torch_exp.py --readers fable astra --tasks quality_bin quality_multi severity_bin severity_multi ef_bin ef_reg all_in_one
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import traceback

from wsp import runs
from wsp.config import load_yaml
from wsp.open_torch import run_open_torch_oneshot
from wsp.paths import OPEN_TORCH_CONFIG


def _run_one(reader: str, task_key: str, model_override: str | None):
    r0_dir, rand_dir = run_open_torch_oneshot(reader, task_key=task_key, model_override=model_override)
    meta = runs.read_meta(r0_dir)
    return {
        "reader": reader,
        "task": task_key,
        "r0_dir": str(r0_dir),
        "rand_dir": str(rand_dir),
        "total_params": meta["total_params"],
        "nonzero_params": meta["nonzero_params"],
    }


def main():
    cfg = load_yaml(OPEN_TORCH_CONFIG)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--readers", nargs="+", required=True, help="reader keys in configs/run.yaml (e.g. fable astra)")
    ap.add_argument("--tasks", nargs="+", default=["views32_5"], help="task keys in configs/open_torch_tasks.yaml or 'all'")
    ap.add_argument("--model", default=None, help="optional model override (when passing 1 reader)")
    ap.add_argument("--workers", type=int, default=4, help="parallel API workers")
    args = ap.parse_args()

    tasks = list(cfg["tasks"]) if args.tasks == ["all"] else args.tasks
    for t in tasks:
        if t not in cfg["tasks"]:
            raise SystemExit(f"unknown task {t!r}; known: {list(cfg['tasks'])}")

    jobs = [(r, t) for t in tasks for r in args.readers]
    failures = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(_run_one, r, t, args.model): (r, t) for r, t in jobs}
        for fut in as_completed(futs):
            r, t = futs[fut]
            try:
                res = fut.result()
                print(
                    f"[OK]   {r:6s} | {t:14s} | params={res['total_params']:9,d} (nz={res['nonzero_params']:9,d}) -> {res['r0_dir']}",
                    flush=True,
                )
            except Exception as e:
                failures.append((r, t, str(e)))
                print(f"[FAIL] {r:6s} | {t:14s} | {type(e).__name__}: {e}", flush=True)
                traceback.print_exc()

    if failures:
        raise SystemExit(f"{len(failures)}/{len(jobs)} task(s) failed: {[(r, t) for r, t, _ in failures]}")


if __name__ == "__main__":
    main()
