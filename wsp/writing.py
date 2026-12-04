"""Pieces shared by the weight-writing harnesses (write_harness, open_arch, loop): how heads are described to the
writer, how written weights are summarised back to it, and how its weight-builder code is run."""
import numpy as np

from wsp import guard, sandbox


def head_dims(task_cfg: dict) -> dict[str, int]:
    return {name: len(classes) for name, classes in task_cfg["heads"].items()}


def format_heads(task_cfg: dict) -> str:
    return "\n".join(f"  heads.{hname}: " + ", ".join(f"{i}={c}" for i, c in enumerate(classes))
                     for hname, classes in task_cfg["heads"].items())


def exec_builder(code: str, fn_name: str, arg=None, timeout: int = 60) -> dict[str, np.ndarray]:
    """Guard-check builder code, then run `fn_name` (build_weights / edit_weights(arg)) in the sandbox."""
    guard.scan(code, guard.BUILDER)
    return sandbox.run_builder(code, fn_name, timeout=timeout, w_small=arg)


def summarize_weights(W: dict[str, np.ndarray]) -> str:
    """Compact per-tensor statistics (scales cleanly to TimeSformer-S ~28M params without 130 MB text dumps)."""
    lines = []
    for k in sorted(W):
        a = np.asarray(W[k], dtype=np.float32)
        nz = float(np.mean(np.abs(a) > 1e-6))
        l2 = float(np.linalg.norm(a))
        lines.append(
            f"  {k:40s} shape={str(list(a.shape)):14s} mean={a.mean():+.4f} std={a.std():.4f} "
            f"min={a.min():+.3f} max={a.max():+.3f} l2={l2:.3f} nz={nz:.2f}"
        )
    return "\n".join(lines)
