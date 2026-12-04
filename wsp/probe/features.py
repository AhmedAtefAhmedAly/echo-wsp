"""One feature vector per clip from EchoVision's embedding files, built the way EchoVision's own probes build
them (scripts/probe.py there), but kept per clip instead of averaged per study:
  echoalign  global vector + 12 structure vectors, each projected on its 64 clip-level PCA components -> 832
  echoclip   frame features summed over frames (padding is zero), L2-normalised
  others     the stored clip features"""
from pathlib import Path

import numpy as np
import pandas as pd

from wsp.paths import EMBEDDINGS


def embedding_path(cohort, model):
    """Where EchoVision's embedder writes this cohort's embeddings (--out)."""
    return EMBEDDINGS / cohort / f"{model}.npz"


def clip_file(cohort, model):
    """Models that also pool studies write their per-clip arrays next to the study file, as <model>_clips.npz."""
    p = embedding_path(cohort, model)
    clips = p.with_name(f"{p.stem}_clips.npz")
    return clips if clips.exists() else p


def _load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def pca832(x, bases):
    """x: (n, 13, d) clip outputs -> (n, 13 * k) projections on per-slot PCA bases {mean (13, d), components (13, k, d)}."""
    x = np.asarray(x, np.float64)
    return np.einsum("nsd,skd->nsk", x - bases["mean"][None], bases["components"]).reshape(len(x), -1)


def echoalign_bases(weights):
    import torch
    blob = torch.load(weights, map_location="cpu", weights_only=True)
    if "pca_clip" not in blob:
        raise KeyError(f"{weights} has no pca_clip bases")
    return {k: v.numpy().astype(np.float64) for k, v in blob["pca_clip"].items()}


def vectors(model, emb, echoalign_weights=None):
    if model == "echoalign":
        clips = np.concatenate([emb["global_vector"][:, None], emb["structures"]], axis=1)
        return pca832(clips, echoalign_bases(echoalign_weights))
    if model == "echoclip":
        v = emb["frame_features"].astype(np.float64).sum(1)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    return emb["features"].astype(np.float64)


def load_features(cohort, model, echoalign_weights=None):
    """DataFrame indexed by clip_id, one row per embedded clip."""
    path = clip_file(cohort, model)
    if not Path(path).exists():
        raise FileNotFoundError(f"no embeddings for {model} on {cohort}: {path}")
    emb = _load(path)
    ids = emb["clip_id"].astype(str)
    df = pd.DataFrame(vectors(model, emb, echoalign_weights), index=pd.Index(ids, name="clip_id"))
    if df.index.duplicated().any():
        raise ValueError(f"{path}: duplicate clip ids")
    return df
