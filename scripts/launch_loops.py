#!/usr/bin/env python3
"""Submit one SLURM job per writer x container x task, each running scripts/run_wsp_loop.py:
    python scripts/launch_loops.py --writers opus fable astra --containers own fixed --tasks views
    python scripts/launch_loops.py ... --dry-run
    python scripts/launch_loops.py --writers sol --containers own fixed --tasks views quality severity ef --prompt-version loop_v1
"""
import argparse
import shlex

from wsp import slurm
from wsp.config import load_yaml
from wsp.paths import LOOP_CONFIG, ROOT


def main():
    cfg = load_yaml(LOOP_CONFIG)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--writers", nargs="+", required=True)
    ap.add_argument("--containers", nargs="+", default=list(cfg["containers"]))
    ap.add_argument("--tasks", nargs="+", default=["views"])
    ap.add_argument("--prompt-version", default=None, help="passed to run_wsp_loop.py (default: configs/loop.yaml)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    job = cfg["job"]
    path = f"{ROOT / job['extra_path']}:{ROOT}"
    for task in a.tasks:
        for container in a.containers:
            for writer in a.writers:
                cmd = ["env", f"PYTHONPATH={path}", job["python"], str(ROOT / "scripts" / "run_wsp_loop.py"),
                       "--writer", writer, "--container", container, "--task", task]
                if a.prompt_version:
                    cmd += ["--prompt-version", a.prompt_version]
                name = f"loop-{task}-{container}-{writer}"
                print(name, shlex.join(cmd) if a.dry_run else slurm.submit(name, cmd), flush=True)


if __name__ == "__main__":
    main()
