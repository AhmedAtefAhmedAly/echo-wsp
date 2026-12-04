"""The frozen sandbox: checks the image, packs one export as a SquashFS image, and runs code in a fresh container
process per call (Sparks protocol: nothing is kept between runs). Launch settings come from configs/sandbox.yaml."""
import base64
import io
import os
import secrets
import shutil
import signal
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from wsp.config import load_yaml
from wsp.hashing import sha256_file
from wsp.paths import JOB_TMP, SANDBOX_CONFIG, SANDBOX_IMAGE, WEIGHTS_NPZ

# Creating the container's network namespace can fail transiently; the container then never starts, so retrying
# is safe.
STARTUP_FLAKE = "Failed to create network namespace"
STARTUP_RETRIES = 5
# Apptainer prefixes its own fatal errors with this on host stderr. The model's code cannot produce it there:
# inside the container its stderr is merged into stdout. Exit codes cannot tell the two apart (both may be 255).
APPTAINER_FATAL = "FATAL:"

_BUILDER_BEGIN = "__WSP_NPZ_B64_BEGIN__"
_BUILDER_END = "__WSP_NPZ_B64_END__"


class SandboxError(RuntimeError):
    """The sandbox itself failed (not the model's code): the run must stop, not carry on with empty output."""


def config():
    return load_yaml(SANDBOX_CONFIG)


def data_file(cfg, name):
    """Path of an export file as the code inside the sandbox sees it."""
    return f"{cfg['data_mount']}/{name}"


def preamble(cfg):
    """Run before the model's code, as in Sparks: numpy as np, and W = {name: array}."""
    return f"import numpy as np\nW = dict(np.load({data_file(cfg, WEIGHTS_NPZ)!r}, allow_pickle=False))\n"


def verify_image(cfg=None):
    cfg = cfg or config()
    digest = sha256_file(SANDBOX_IMAGE)
    if digest != cfg["image_sha256"]:
        raise SandboxError(f"sandbox image hash {digest} != pinned {cfg['image_sha256']}; refusing to run")
    return digest


def pack_data(export_dir, out_file):
    """SquashFS image holding only the export's weights.npz (the model reads W; weights.txt stays in the repo for
    no-code experiments). An image, because a plain bind mount would show its host path in /proc/self/mountinfo."""
    subprocess.run(["mksquashfs", str(export_dir / WEIGHTS_NPZ), str(out_file), "-quiet", "-noappend", "-all-root",
                    "-no-xattrs", "-mkfs-time", "0", "-all-time", "0"], check=True, stdout=subprocess.DEVNULL)
    return out_file


def _build_apptainer_cmd(cfg, script, data_image=None):
    """Single source of truth for building an isolated Apptainer Python command."""
    env = [f"{k}={v}" for k, v in cfg["env"].items()]
    work = cfg["work_dir"]
    start = (f'ulimit -v {cfg["memory_limit_mb"] * 1024} && mkdir -p {work} && cd {work} '
             f'&& exec python3 -u -c "$0" 2>&1')
    bind_args = ["--bind", f"{data_image}:{cfg['data_mount']}:image-src=/"] if data_image is not None else []
    return ["apptainer", "exec", *cfg["apptainer_flags"], *bind_args, str(SANDBOX_IMAGE),
            "env", "-i", *env, "sh", "-c", start, script]


def command(data_image, code, cfg):
    return _build_apptainer_cmd(cfg, preamble(cfg) + code, data_image=data_image)


def _exec_with_retries(cmd, timeout, max_bytes):
    """Execute an Apptainer command with transient network-namespace retries and fatal-error detection."""
    err = ""
    for attempt in range(STARTUP_RETRIES):
        out, err, timed_out = _exec(cmd, timeout, max_bytes=max_bytes)
        if STARTUP_FLAKE in err:
            time.sleep(2 * (attempt + 1))
            continue
        if any(line.startswith(APPTAINER_FATAL) for line in err.splitlines()):
            raise SandboxError(f"apptainer failed: {err.strip()}")
        return out, err, timed_out
    raise SandboxError(f"sandbox failed to start {STARTUP_RETRIES} times: {err.strip()}")


def run_once(data_image, code, timeout, max_chars, cfg=None):
    """Run preamble + code in a fresh sandbox process. Returns (output, host_stderr): output is the code's
    stdout and stderr merged inside the container, cut at `max_chars`, which is all the model sees; host_stderr
    holds apptainer's own messages (which can contain host paths) and is only logged."""
    cfg = cfg or config()
    cmd = command(data_image, code, cfg)
    out, err, timed_out = _exec_with_retries(cmd, timeout, max_bytes=4 * max_chars + 4)
    if len(out) > max_chars:
        out = out[:max_chars] + f"\n[output cut at {max_chars} characters]"
    if timed_out:
        out += f"\n[run stopped: exceeded the {timeout}-second limit]"
    return out, err


def run_builder(
    code: str,
    fn_name: str,
    timeout: int = 30,
    w_small: dict[str, np.ndarray] | None = None,
    cfg: dict | None = None,
    changed_only: bool = False,
    max_mb: int = 256,
) -> dict[str, np.ndarray]:
    """Execute LLM-written `build_weights()` or `edit_weights(W_small)` inside the frozen Apptainer sandbox.

    With `changed_only` (needs `w_small`), only the returned tensors that differ from `w_small` come back, so a large
    network edited in a few places stays small; a returned name that `w_small` lacks is an error. `max_mb` caps the
    output read back from the sandbox.

    Host env (ANTHROPIC_API_KEY), answer_key/, datasets, and network are isolated. Never writes to /tmp.
    """
    if changed_only and w_small is None:
        raise ValueError("changed_only needs w_small")
    cfg = cfg or config()
    verify_image(cfg)
    data_npz = data_file(cfg, WEIGHTS_NPZ)
    keep = ("w_ref = dict(np.load(_npz, allow_pickle=False))\n"     # reloaded: fn may have edited w_in in place
            "unknown = sorted(set(res) - set(w_ref))\n"
            "if unknown: raise KeyError(f'names that are not weights of this network: {unknown[:10]}')\n"
            "res = {k: v for k, v in res.items() if v.shape != w_ref[k].shape or not np.array_equal(v, w_ref[k])}\n"
            ) if changed_only else ""
    runner = (
        "import base64, io, numpy as np\n"
        f"{code}\n"
        f"fn = locals().get({fn_name!r}) or globals().get({fn_name!r})\n"
        f"if not callable(fn): raise ValueError('missing callable {fn_name}')\n"
        + (f"_npz = {data_npz!r}\nw_in = dict(np.load(_npz, allow_pickle=False))\nres = fn(w_in)\n"
           if w_small is not None else "res = fn()\n")
        + "if not isinstance(res, dict): raise ValueError('builder must return a dict')\n"
        "res = {str(k): np.asarray(v, dtype=np.float32) for k, v in res.items()}\n"
        + keep +
        "buf = io.BytesIO()\n"
        "np.savez_compressed(buf, **res)\n"
        f"print({_BUILDER_BEGIN!r})\n"
        "print(base64.b64encode(buf.getvalue()).decode('ascii'))\n"
        f"print({_BUILDER_END!r})\n"
    )
    with scratch_dir("builder") as tmp_dir:
        sqfs = None
        if w_small is not None:
            np.savez(tmp_dir / WEIGHTS_NPZ, **w_small)
            sqfs = tmp_dir / "data.sqfs"
            pack_data(tmp_dir, sqfs)
        cmd = _build_apptainer_cmd(cfg, runner, data_image=sqfs)
        out, _, timed_out = _exec_with_retries(cmd, timeout, max_bytes=max_mb * 1024 * 1024)
        if timed_out:
            raise SandboxError(f"builder code exceeded {timeout}s timeout")
        if _BUILDER_BEGIN not in out or _BUILDER_END not in out:
            raise ValueError(f"builder failed inside sandbox:\n{out[:2000]}")
        b64 = out.split(_BUILDER_BEGIN, 1)[1].split(_BUILDER_END, 1)[0].strip()
        with np.load(io.BytesIO(base64.b64decode(b64)), allow_pickle=False) as z:
            return {k: z[k].astype(np.float32) for k in z.files}


@contextmanager
def scratch_dir(prefix: str):
    """A fresh host folder under JOB_TMP (never /tmp), removed afterwards."""
    d = JOB_TMP / f"{prefix}_{secrets.token_hex(6)}"
    d.mkdir(parents=True, exist_ok=True)
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


# The open_torch sandbox runs the host env's own PyTorch, mounted read-only, instead of the image's python.
TORCH_THREADS = 4


def run_torch(work_dir: Path, script: str, py_env: Path, timeout: int, max_bytes: int = 16 * 1024 * 1024):
    """Run /work/<script> with the PyTorch of `py_env` (mounted read-only at /opt/py); `work_dir` is /work (rw).
    Same isolation flags as every other sandbox run. Returns (output, host_stderr, timed_out)."""
    cfg = config()
    verify_image(cfg)
    binds = [
        "--bind", "/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu:ro",
        "--bind", "/lib64:/lib64:ro",
        "--bind", f"{py_env}:/opt/py:ro",
        "--bind", f"{work_dir}:/work:rw",
    ]
    env = ["PATH=/opt/py/bin:/usr/bin:/bin", "HOME=/work", "PYTHONDONTWRITEBYTECODE=1",
           *(f"{v}={TORCH_THREADS}" for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"))]
    cmd = ["apptainer", "exec", *cfg["apptainer_flags"], *binds, str(SANDBOX_IMAGE),
           "env", "-i", *env, "sh", "-c", f"cd /work && exec /opt/py/bin/python -u /work/{script} 2>&1"]
    return _exec_with_retries(cmd, timeout, max_bytes=max_bytes)


def _read_capped(stream, sink, max_bytes):
    """Keep the first max_bytes of a stream and discard the rest, so a runaway print cannot fill host memory."""
    while chunk := stream.read(1 << 16):
        room = max_bytes - len(sink)
        if room > 0:
            sink += chunk[:room]


def _exec(cmd, timeout, max_bytes):
    proc = subprocess.Popen(cmd, cwd="/", stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    out, err = bytearray(), bytearray()
    readers = [threading.Thread(target=_read_capped, args=(s, buf, max_bytes), daemon=True)
               for s, buf in ((proc.stdout, out), (proc.stderr, err))]
    for r in readers:
        r.start()
    timed_out = False
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    for r in readers:
        r.join()
    proc.stdout.close()
    proc.stderr.close()
    return out.decode(errors="replace"), err.decode(errors="replace"), timed_out
