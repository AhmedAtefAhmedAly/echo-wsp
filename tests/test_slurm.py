"""Tests for wsp.slurm."""
from wsp.paths import JOB_TMP, ROOT, SLURM_LOGS
from wsp.slurm import render_sbatch

CFG = {"partition": "gpu", "account": "my-account", "qos": "normal",
       "gres": "gpu:1", "cpus_per_task": 8, "mem": "64G", "time": "04:00:00"}


def test_render_has_resources_and_command():
    script = render_sbatch("x", ["python", "scripts/build_eval_sets.py", "--flag", "a b"], CFG)
    lines = script.strip().splitlines()
    assert lines[0] == "#!/bin/bash"
    assert "#SBATCH --partition=gpu" in script
    assert "#SBATCH --gres=gpu:1" in script
    assert "#SBATCH --job-name=wsp-x" in script
    assert f"#SBATCH --output={SLURM_LOGS}/wsp-x-%j.out" in script
    assert f"export TMPDIR={JOB_TMP}" in script
    assert lines[-1] == "python scripts/build_eval_sets.py --flag 'a b'"


def test_render_never_mentions_tmp():
    script = render_sbatch("x", ["python", "scripts/build_eval_sets.py"], CFG)
    assert "/tmp" not in script


def test_render_runs_from_project_root():
    script = render_sbatch("x", ["python", "scripts/build_eval_sets.py"], CFG)
    assert f"cd {ROOT}" in script
