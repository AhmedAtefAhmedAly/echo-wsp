#!/usr/bin/env python3
"""Submit a project command as a SLURM GPU job:
    python scripts/submit.py <job_name> -- <command...>
If the command starts with 'python' or 'python3', it is resolved to the current interpreter (sys.executable).
The cluster's GPUs are AMD (MI210): run this with an interpreter whose torch is a ROCm build (e.g. the echojepav2
env). A CUDA build sees no GPU there and silently runs the whole job on CPU, so it is refused unless --allow-cpu.
"""
import argparse
import sys

from wsp import slurm


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job_name")
    ap.add_argument("--allow-cpu", action="store_true", help="submit even if this torch cannot use the AMD GPUs")
    ap.add_argument("command", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise SystemExit("missing command after '--'")
    if cmd[0] in ("python", "python3"):
        cmd[0] = sys.executable
        try:
            import torch
            if torch.version.hip is None and not args.allow_cpu:
                raise SystemExit(f"{sys.executable}: torch {torch.__version__} is not a ROCm build, so the job would run "
                                 "on CPU on the MI210 nodes. Use a ROCm env (e.g. echojepav2) or pass --allow-cpu.")
        except ImportError:
            pass
    job_id = slurm.submit(args.job_name, cmd)
    print(job_id)


if __name__ == "__main__":
    main()
