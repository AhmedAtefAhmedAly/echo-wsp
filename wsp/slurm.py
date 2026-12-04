"""Render and submit SLURM batch scripts for WSP jobs. Never touches /tmp."""
import shlex
import subprocess

from wsp.config import load_yaml
from wsp.paths import JOB_TMP, ROOT, SLURM_CONFIG, SLURM_LOGS


def render_sbatch(job_name: str, command: list[str], cfg: dict) -> str:
    full_name = job_name if job_name.startswith("wsp-") else f"wsp-{job_name}"
    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name={full_name}",
        f"#SBATCH --partition={cfg['partition']}",
    ]
    if cfg.get("account"):
        lines.append(f"#SBATCH --account={cfg['account']}")
    if cfg.get("qos"):
        lines.append(f"#SBATCH --qos={cfg['qos']}")
    if cfg.get("gres"):                       # a CPU-only job sets gres to null
        lines.append(f"#SBATCH --gres={cfg['gres']}")
    lines += [
        f"#SBATCH --cpus-per-task={cfg['cpus_per_task']}",
        f"#SBATCH --mem={cfg['mem']}",
        f"#SBATCH --time={cfg['time']}",
        f"#SBATCH --output={SLURM_LOGS}/{full_name}-%j.out",
        "",
        "set -euo pipefail",
        f"mkdir -p {shlex.quote(str(JOB_TMP))}",
        f"export TMPDIR={shlex.quote(str(JOB_TMP))}",
        f"export PYTHONPATH={shlex.quote(str(ROOT))}",
        f"cd {shlex.quote(str(ROOT))}",
        shlex.join(command),
    ]
    return "\n".join(lines) + "\n"


def submit(job_name: str, command: list[str], cfg: dict | None = None) -> str:
    cfg = cfg if cfg is not None else load_yaml(SLURM_CONFIG)
    SLURM_LOGS.mkdir(parents=True, exist_ok=True)
    JOB_TMP.mkdir(parents=True, exist_ok=True)
    full_name = job_name if job_name.startswith("wsp-") else f"wsp-{job_name}"
    script_path = SLURM_LOGS / f"{full_name}.sbatch"
    script_path.write_text(render_sbatch(full_name, command, cfg))
    res = subprocess.run(["sbatch", "--parsable", str(script_path)], check=True, text=True, capture_output=True)
    return res.stdout.strip()
