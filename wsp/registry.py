"""Reads the model registry (configs/models.yaml)."""
from wsp.config import load_yaml
from wsp.paths import REGISTRY, ROOT


def load(path=REGISTRY):
    return load_yaml(path)["models"]


def checkpoint_path(entry):
    return ROOT / entry["checkpoint"]
