"""Written-network run folders: write_runs/<exp>/<arm>/<run>/roundN/.

The one place that knows how a round is laid out on disk (file names come from wsp.paths), how it is written, and how
any of the three network families is loaded back:
  timesformer   weights.npz for the fixed TimeSformer-S (architecture from meta.json's model_cfg and heads)
  open          model.py (an nn.Module, checked by guard.MODEL) + weights.npz
  open_torch    model.py (build_model + set_weights, checked by guard.TORCH) + weights.pt
"""
import datetime as dt
import json
import secrets
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from wsp.hashing import sha256_file
from wsp.jsonio import write_json
from wsp.paths import META_JSON, MODEL_PY, SUMMARY_JSON, WEIGHTS_NPZ, WEIGHTS_PT

NONZERO = 1e-6     # |w| above this counts as a written (non-zero) weight


def stamp() -> str:
    """Run-name suffix: UTC time plus a short random tag, so parallel runs never collide."""
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + secrets.token_hex(3)


def read_meta(round_dir: Path) -> dict:
    return json.loads((Path(round_dir) / META_JSON).read_text())


def load_npz(path: Path, dtype=None) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] if dtype is None else z[k].astype(dtype) for k in z.files}


def weight_stats(weights) -> dict:
    """Parameter counts of a {name: array or tensor} dict."""
    arrays = [np.asarray(v.detach().cpu() if torch.is_tensor(v) else v) for v in weights.values()]
    return {"total_params": int(sum(a.size for a in arrays)),
            "nonzero_params": int(sum(np.count_nonzero(np.abs(a) > NONZERO) for a in arrays)),
            "n_tensors": len(arrays)}


def write_files(round_dir: Path, files: dict) -> None:
    """Write texts (one trailing newline) and, for .json names, objects. None values are skipped."""
    round_dir = Path(round_dir)
    round_dir.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        if content is None:
            continue
        if name.endswith(".json"):
            write_json(round_dir / name, content)
        else:
            (round_dir / name).write_text(content.rstrip() + "\n")


def save_round(round_dir: Path, meta: dict, files: dict | None = None, weights: dict | None = None) -> dict:
    """Write a round: `files` (see write_files), `weights` as weights.npz, then meta.json with the parameter counts
    and the sha256 of the network files present (model.py, weights.npz, weights.pt). Returns the written meta."""
    round_dir = Path(round_dir)
    write_files(round_dir, files or {})
    meta = dict(meta)
    if weights is not None:
        np.savez_compressed(round_dir / WEIGHTS_NPZ, **weights)
        meta.update(weight_stats(weights))
    for name, key in ((MODEL_PY, "model_sha256"), (WEIGHTS_NPZ, "weights_sha256"), (WEIGHTS_PT, "weights_sha256")):
        if (round_dir / name).exists():
            meta[key] = sha256_file(round_dir / name)
    write_json(round_dir / META_JSON, meta)
    return meta


def read_summary(run_dir: Path) -> dict:
    return json.loads((Path(run_dir) / SUMMARY_JSON).read_text())


def write_summary(run_dir: Path, final_round: int, n_revisions: int) -> None:
    write_json(Path(run_dir) / SUMMARY_JSON, {"final_round": final_round, "n_revisions": n_revisions})


def family(round_dir: Path) -> str:
    round_dir = Path(round_dir)
    if (round_dir / WEIGHTS_PT).exists():
        return "open_torch"
    if (round_dir / MODEL_PY).exists():
        return "open"
    return "timesformer"


def load_net(round_dir: Path, model_cfg: dict | None = None) -> nn.Module:
    """The written network of any family, on CPU. `model_cfg` overrides the TimeSformer config in meta.json."""
    round_dir = Path(round_dir)
    kind = family(round_dir)
    if kind == "open_torch":
        from wsp import open_torch
        return open_torch.load_checkpoint(round_dir)
    if kind == "open":
        from wsp import open_arch
        return open_arch.load_checkpoint(round_dir)
    meta = read_meta(round_dir)
    return load_timesformer(round_dir, model_cfg or meta["model_cfg"], meta["heads"])


def load_timesformer(round_dir: Path, model_cfg: dict, heads: dict) -> nn.Module:
    """A TimeSformer from round_dir/weights.npz, given its config and heads ({head: classes}); needs no meta.json."""
    from wsp.models import temporal_vit as tvit
    model = tvit.build_model(model_cfg, heads={h: len(c) for h, c in heads.items()})
    tvit.load_weights_into_model(model, load_npz(Path(round_dir) / WEIGHTS_NPZ))
    return model


def head_logits(model: nn.Module, x: torch.Tensor, head: str) -> torch.Tensor:
    return select_head(model(x), head)


def select_head(out, head: str) -> torch.Tensor:
    """(B, K) output of one head from a forward result of any family: a dict of heads, a single tensor, or (B,) for
    a one-output regression head."""
    if isinstance(out, dict):
        if head not in out:
            raise ValueError(f"model output dict missing head {head!r}; keys={list(out)}")
        out = out[head]
    elif not torch.is_tensor(out):
        raise ValueError(f"model forward must return a Tensor or dict of Tensors, got {type(out).__name__}")
    return out[:, None] if out.ndim == 1 else out


def load_labelled_nets(specs: list[str], head: str, dev) -> tuple[dict[str, nn.Module], list[str], dict]:
    """Networks from `label=round_dir` specs that must share the classes of `head` and the model config.
    Returns ({label: model on dev, eval mode}, classes, model_cfg)."""
    nets, classes, cfg = {}, None, None
    for spec in specs:
        label, path = spec.split("=", 1)
        meta = read_meta(Path(path))
        cls, mcfg = list(meta["heads"][head]), meta["model_cfg"]
        if classes is None:
            classes, cfg = cls, mcfg
        if cls != classes or mcfg != cfg:
            raise SystemExit(f"{label}: classes/model config differ from the first run")
        nets[label] = load_net(Path(path)).to(dev).eval()
    return nets, classes, cfg
