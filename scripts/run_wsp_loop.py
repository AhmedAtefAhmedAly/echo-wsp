#!/usr/bin/env python3
"""One results-only feedback loop (configs/loop.yaml): a writer answers, then revises `rounds` times seeing only its
own validation results; every round is scored on the test sets at the end. Needs a GPU and the writer's API, so run
it as a SLURM job, normally through scripts/launch_loops.py:
    python scripts/run_wsp_loop.py --writer opus --container own --task views
"""
import argparse

from wsp.config import load_yaml
from wsp.loop import run_loop
from wsp.paths import LOOP_CONFIG


def main():
    cfg = load_yaml(LOOP_CONFIG)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--writer", required=True, help="reader key in configs/run.yaml (opus, fable, astra, ...)")
    ap.add_argument("--container", required=True, choices=list(cfg["containers"]))
    ap.add_argument("--task", required=True, choices=list(cfg["tasks"]))
    ap.add_argument("--rounds", type=int, default=None, help="override the number of feedback rounds")
    ap.add_argument("--prompt-version", default=None,
                    help="override prompt_version (e.g. loop_v1, to match loops run before loop_v2)")
    a = ap.parse_args()
    if a.rounds is not None:
        cfg["rounds"] = a.rounds
    if a.prompt_version is not None:
        cfg["prompt_version"] = a.prompt_version
    print(f"DONE {run_loop(a.writer, a.container, a.task, cfg=cfg)}", flush=True)


if __name__ == "__main__":
    main()
