"""Similarity between EchoAlign's eight learned time-position vectors (time embeddings).

EchoAlign reads 16 frames; the 8 stored vectors are stretched to 16 at run time (nearest
interpolation), so vector k covers frames 2k-1 and 2k.
Writes page/figures/q13-ring.json: cosine similarity of the mean-centred vectors.
    python scripts/echoalign_ring.py
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
z = np.load(ROOT / "answer_key/repair/echoalign_clean.npz")
e = z["enc.backbone.embeddings.time_embeddings"].reshape(8, -1)
e = e - e.mean(0)
n = e / np.linalg.norm(e, axis=1, keepdims=True)
C = n @ n.T
frames = [f"{2*i-1}–{2*i}" for i in range(1, 9)]
fig = {
    "kind": "heat",
    "head": f"In the intact EchoAlign, the vector for frames 15–16 resembles the one for frames 1–2 ({C[0,7]:.2f}) far more than the one for frames 3–4 does ({C[0,1]:.2f}): the time positions loop back.",
    "min": -1, "max": 1, "diverging": True, "minlabel": "opposite", "maxlabel": "identical",
    "groups": [{"t": "Frames covered by each vector (16-frame clip)", "n": 8}],
    "cols": frames,
    "rows": [{"l": f"Frames {frames[i]}", "cells": [{"v": round(float(C[i, j]), 2)} for j in range(8)]} for i in range(8)],
    "key": "Cosine similarity between EchoAlign’s 8 learned time-position vectors (mean-centred); each vector is shared by two consecutive frames",
}
(ROOT / "page/figures/q13-ring.json").write_text(json.dumps(fig, indent=1, ensure_ascii=False))
print(fig["head"])
