"""Exports one part of one registry model: anonymous matrix text + npz in sandbox/<id>/, and the truth in
answer_key/<id>.json. Each (model, part) pair gets its own unrelated id."""

import numpy as np
import torch

from wsp import anon, checkpoint, registry, textfmt
from wsp.hashing import sha256_file
from wsp.jsonio import write_json
from wsp.paths import ANSWER_KEY, SANDBOX, WEIGHTS_NPZ, WEIGHTS_TXT


def export(model, entry, part, decimals=textfmt.DEFAULT_DECIMALS, keep_names=False, state=None):
    """`state` lets the caller load a checkpoint once and export several parts from it."""
    sel = entry["parts"][part]
    if state is None:
        state = checkpoint.load(registry.checkpoint_path(entry), entry.get("container"))
    tensors = checkpoint.select(state, sel.get("include"), sel.get("exclude"), entry.get("root"))

    mid = anon.model_id(f"{model}/{part}", ANSWER_KEY / "ids.json")
    out = SANDBOX / mid
    out.mkdir(parents=True, exist_ok=True)
    names = anon.tensor_names(tensors, keep_original=keep_names)
    arrays = {names[n]: t.detach().to(torch.float32).numpy() for n, t in tensors.items()}

    with open(out / WEIGHTS_TXT, "w") as f:
        textfmt.write(f, arrays, decimals)
    np.savez(out / WEIGHTS_NPZ, **arrays)

    truth = {k: v for k, v in entry.items() if k != "parts"}
    key = {"id": mid, "model": model, "part": part, **truth, "selection": sel,
           "decimals": decimals, "keep_names": keep_names,
           "n_tensors": len(arrays), "n_numbers": int(sum(a.size for a in arrays.values())),
           "weights_txt_sha256": sha256_file(out / WEIGHTS_TXT),
           "tensors": [{"export": names[n], "original": n, "shape": list(t.shape), "dtype": str(t.dtype)}
                       for n, t in tensors.items()]}
    write_json(ANSWER_KEY / f"{mid}.json", key)
    return key
