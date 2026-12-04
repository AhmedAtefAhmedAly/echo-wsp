"""Loads a checkpoint and selects tensors by name prefix."""
import torch


def _unwrap(obj, container):
    for key in (container or "").split("."):
        if key:
            obj = obj[key]
    return obj.state_dict() if hasattr(obj, "state_dict") else obj


def _keep(name, include, exclude):
    return (not include or name.startswith(tuple(include))) and not name.startswith(tuple(exclude or ()))


def select(state, include=None, exclude=None, root=""):
    """Keep tensors under `root` (prefix removed), then filter by name prefixes. Keeps storage order."""
    root = root or ""
    out = {}
    for name, t in state.items():
        if not (torch.is_tensor(t) and name.startswith(root)):
            continue
        name = name.removeprefix(root)
        if _keep(name, include, exclude):
            out[name] = t
    if not out:
        raise ValueError("no tensors left after include/exclude")
    return out


def load(path, container=None):
    return _unwrap(torch.load(path, map_location="cpu", weights_only=False), container)
