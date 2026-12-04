#!/usr/bin/env python3
"""Submit one SLURM job per model and cohort that runs EchoVision's own embedder (in its own env) on the cohort's
embedding manifest:
    python scripts/embed_for_probes.py                       # every model, every cohort
    python scripts/embed_for_probes.py --models echofm --cohorts public
    python scripts/embed_for_probes.py --dry-run             # print the commands only
"""
import argparse
import os
import shlex
from pathlib import Path


from wsp import slurm
from wsp.config import load_yaml
from wsp.paths import PROBE_CONFIG
from wsp.probe.features import embedding_path
from wsp.probe.sets import embed_manifest_path


def command(cfg, model, cohort):
    ev = cfg["echovision"]
    root = Path(ev["root"])
    # The env's bin/ goes first on PATH: its ffmpeg/ffprobe decode the video clips (GPU nodes have none).
    path = os.pathsep.join([str(Path(ev["python"]).parent), os.environ.get("PATH", "")])
    return ["env", f"PATH={path}", ev["python"], str(root / "scripts" / "embed.py"), "--method", model,
            "--manifest", str(embed_manifest_path(cohort)), "--out", str(embedding_path(cohort, model)),
            "--weights", str(root / ev["weights"]),
            "--batch-size", str(ev["batch_size"]), "--workers", str(ev["workers"])]


def main():
    cfg = load_yaml(PROBE_CONFIG)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=cfg["models"])
    ap.add_argument("--cohorts", nargs="+", default=list(cfg["cohorts"]))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    for cohort in a.cohorts:
        if not embed_manifest_path(cohort).exists():
            raise SystemExit(f"missing {embed_manifest_path(cohort)}: run scripts/build_probe_sets.py first")
        for model in a.models:
            cmd = command(cfg, model, cohort)
            if a.dry_run:
                print(shlex.join(cmd))
                continue
            embedding_path(cohort, model).parent.mkdir(parents=True, exist_ok=True)
            print(model, cohort, slurm.submit(f"embed-{model}-{cohort}", cmd))


if __name__ == "__main__":
    main()
