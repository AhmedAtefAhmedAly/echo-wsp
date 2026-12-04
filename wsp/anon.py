"""Anonymous identities: hex ids for models and neutral names for tensors."""
import json
import secrets
from wsp.jsonio import write_json


def model_id(model, ids_path):
    """Hex id for `model`, created once and stored in `ids_path` so reruns reuse it."""
    ids = json.loads(ids_path.read_text()) if ids_path.exists() else {}
    if model not in ids:
        new = secrets.token_hex(4)
        while new in ids.values():
            new = secrets.token_hex(4)
        ids[model] = new
        ids_path.parent.mkdir(parents=True, exist_ok=True)
        write_json(ids_path, ids, sort_keys=True)
    return ids[model]


def tensor_names(names, keep_original=False):
    """Map original tensor names to export names (T000, T001, ... in storage order)."""
    names = list(names)
    width = len(str(max(len(names) - 1, 0)))
    return {n: (n if keep_original else f"T{i:0{width}d}") for i, n in enumerate(names)}
