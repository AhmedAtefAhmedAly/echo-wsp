#!/usr/bin/env python3
"""Submit one SLURM job per arm x base network x replicate of configs/edit_session.yaml (scripts/run_edit_session.py):
    python scripts/launch_edit_sessions.py
    python scripts/launch_edit_sessions.py --arms weights --bases A --dry-run
"""
import argparse
import shlex

from wsp import edit_session, slurm
from wsp.paths import ROOT


def main():
    cfg = edit_session.config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", nargs="+", default=list(cfg["arms"]))
    ap.add_argument("--bases", nargs="+", default=list(cfg["bases"]))
    ap.add_argument("--replicates", type=int, default=int(cfg["replicates"]))
    ap.add_argument("--reader", default=cfg["reader"])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    job = cfg["job"]
    path = f"{ROOT / job['extra_path']}:{ROOT}"
    for arm in a.arms:
        for base in a.bases:
            for rep in range(a.replicates):
                cmd = ["env", f"PYTHONPATH={path}", job["python"], str(ROOT / "scripts" / "run_edit_session.py"),
                       "--arm", arm, "--base", base, "--reader", a.reader]
                name = f"edit-{arm}-{base}-{a.reader}-{rep}"
                print(name, shlex.join(cmd) if a.dry_run else slurm.submit(name, cmd), flush=True)


if __name__ == "__main__":
    main()
