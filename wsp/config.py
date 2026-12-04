"""Reads the project's YAML configs. Which file holds which config is wsp.paths' business.

String values may name machine-specific locations as ${WSP_NAME} (see configs/paths.example.yaml); they are
expanded from the environment at load time. An unset variable is left as written, so a missing setting shows up
as an unexpanded path in the error rather than as a silent default.
"""
import os
import re
from pathlib import Path

import yaml

_VAR = re.compile(r"\$\{(WSP_[A-Z0-9_]+)\}")


def expand_env(value):
    if isinstance(value, str):
        return _VAR.sub(lambda m: os.environ.get(m.group(1), m.group(0)), value)
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    return value


def load_yaml(path: Path) -> dict:
    return expand_env(yaml.safe_load(Path(path).read_text()))
