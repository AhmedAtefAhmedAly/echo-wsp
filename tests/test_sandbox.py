"""The sandbox's launch flags, re-checked on every test run. Each leak check mirrors one flag in
configs/sandbox.yaml; the first one checks that nothing the model can read names the model, project or host."""
import json

import pytest

from wsp import audit, sandbox

pytestmark = pytest.mark.sandbox


@pytest.fixture(scope="module")
def box():
    return sandbox.config()


@pytest.fixture
def image(tiny_export, tmp_path):
    return sandbox.pack_data(tiny_export, tmp_path / "data.sqfs")


def run(image, code, box, timeout=60, max_chars=20000):
    out, _ = sandbox.run_once(image, code, timeout, max_chars, box)
    return out


def test_image_matches_pin(box):
    assert sandbox.verify_image(box) == box["image_sha256"]


def test_data_holds_only_the_npz(image, box):
    assert run(image, "import os; print(os.listdir('/data'))", box) == "['weights.npz']\n"


def test_preamble_loads_weights(image, box):
    assert run(image, "print(sorted(W), W['T0'].shape, float(W['T1'].sum()))", box) == "['T0', 'T1'] (3, 3) 6.0\n"


def test_model_errors_are_output_not_failures(image, box):
    assert "ValueError: boom" in run(image, "raise ValueError('boom')", box)
    assert run(image, "import sys; sys.exit(255)", box) == ""         # same exit code as an apptainer failure


def test_apptainer_failure_raises(tmp_path, box):
    with pytest.raises(sandbox.SandboxError, match="apptainer failed"):
        run(tmp_path / "missing.sqfs", "print(1)", box)


def test_output_is_capped(image, box):
    out = run(image, "print('x' * 10_000_000)", box, max_chars=1000)
    assert out == "x" * 1000 + "\n[output cut at 1000 characters]"


def test_timeout(image, box):
    out = run(image, "import time; print('a', flush=True); time.sleep(60)", box, timeout=3)
    assert out.startswith("a\n") and "exceeded the 3-second limit" in out


def test_memory_limit(image, box):
    assert "MemoryError" in run(image, f"np.ones({box['memory_limit_mb']} * 2**20 // 8 + 2**27)", box)


LEAK_PROBE = r"""
import json, os, socket
def ls(d): return sorted(os.listdir(d)) if os.path.isdir(d) else None
pids = [p for p in os.listdir('/proc') if p.isdigit()]
try:
    socket.create_connection(('1.1.1.1', 53), timeout=3); net = 'CONNECTED'
except OSError as e:
    net = type(e).__name__
print(json.dumps({
    'mountinfo': open('/proc/self/mountinfo').read(), 'env': dict(os.environ), 'cwd': os.getcwd(),
    'hostname': socket.gethostname(), 'net': net, 'sys': os.path.exists('/sys/block'),
    'home': ls('/home'), 'tmp': ls('/tmp'), 'data': ls('/data'),
    'procs': [open(f'/proc/{p}/cmdline', 'rb').read().decode(errors='replace') for p in pids]}))
"""


def test_no_leaks(image, box):
    out = run(image, LEAK_PROBE, box)
    assert audit.scan(out, audit.deny_strings()) == [], out
    probe = json.loads(out)
    assert probe["net"] != "CONNECTED"
    assert probe["sys"] is False
    assert probe["data"] == ["weights.npz"]
    assert probe["home"] in (None, []) and probe["tmp"] in (None, [])
    assert len(probe["procs"]) <= 3                                    # appinit + python only: no host processes
    assert set(probe["env"]) <= set(box["env"]) | {"PWD", "OLDPWD", "SHLVL"}, probe["env"]   # env -i
