"""Writing JSON files: the one place that formats them (indent, trailing newline, non-JSON values as str)."""
import json
from pathlib import Path


def write_json(path: Path, obj, indent: int = 2, newline: bool = True, **dumps_kw) -> None:
    Path(path).write_text(json.dumps(obj, indent=indent, default=str, **dumps_kw) + ("\n" if newline else ""))
