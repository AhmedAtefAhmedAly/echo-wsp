"""Per-tensor and per-module weight diff between two checkpoints (e.g. small -> big edit)."""
import numpy as np


def _module_group(key: str) -> str:
    if key.startswith("patch_embed"):
        return "patch_embed"
    if key.startswith("pos_"):
        return "pos_embed"
    if "attn_spatial" in key or "norm_spatial" in key:
        return "spatial_attn"
    if "attn_temporal" in key or "norm_temporal" in key:
        return "temporal_attn"
    if ".fc1." in key or ".fc2." in key or "norm_mlp" in key:
        return "mlp"
    if key.startswith("norm_final"):
        return "norm_final"
    if key.startswith("heads.") or key.startswith("head"):
        return "head"
    return "other"


def compute_weight_diff(W_small: dict[str, np.ndarray], W_big: dict[str, np.ndarray]) -> dict:
    """Quantify where weights changed (per tensor and aggregated by module group)."""
    per_tensor = {}
    by_group: dict[str, dict] = {}
    for k in sorted(W_big):
        b = np.asarray(W_big[k], dtype=np.float32)
        grp = _module_group(k)
        g = by_group.setdefault(grp, {"n_params": 0, "n_changed": 0, "l2_sq": 0.0, "base_l2_sq": 0.0})
        g["n_params"] += int(b.size)
        if k not in W_small or W_small[k].shape != b.shape:
            if k in W_small and W_small[k].ndim == b.ndim:
                s = np.asarray(W_small[k], dtype=np.float32)
                common = tuple(slice(0, min(a, c)) for a, c in zip(s.shape, b.shape))
                d_common = b[common] - s[common]
                n_new = int(b.size - s[common].size)
                n_chg = int(np.sum(np.abs(d_common) > 1e-6)) + n_new
                l2 = float(np.linalg.norm(d_common))
                per_tensor[k] = {
                    "group": grp, "shape_changed": True, "small_shape": list(s.shape), "big_shape": list(b.shape),
                    "common_l2_diff": l2, "frac_changed": float(n_chg / max(b.size, 1)),
                }
                g["n_changed"] += n_chg
                g["l2_sq"] += float(np.sum(d_common ** 2))
                g["base_l2_sq"] += float(np.sum(s[common] ** 2))
            else:
                per_tensor[k] = {"group": grp, "shape_changed": True, "big_shape": list(b.shape), "frac_changed": 1.0}
                g["n_changed"] += int(b.size)
            continue

        s = np.asarray(W_small[k], dtype=np.float32)
        d = b - s
        n_chg = int(np.sum(np.abs(d) > 1e-6))
        l2 = float(np.linalg.norm(d))
        base_l2 = float(np.linalg.norm(s))
        per_tensor[k] = {
            "group": grp, "shape_changed": False, "shape": list(b.shape),
            "l2_diff": l2, "rel_l2_diff": float(l2 / (base_l2 + 1e-12)),
            "linf_diff": float(np.max(np.abs(d))) if d.size else 0.0,
            "frac_changed": float(n_chg / max(b.size, 1)),
        }
        g["n_changed"] += n_chg
        g["l2_sq"] += float(np.sum(d ** 2))
        g["base_l2_sq"] += float(np.sum(s ** 2))

    summary = {}
    for grp, g in by_group.items():
        l2 = float(np.sqrt(g["l2_sq"]))
        base = float(np.sqrt(g["base_l2_sq"]))
        summary[grp] = {
            "n_params": g["n_params"],
            "n_changed": g["n_changed"],
            "frac_changed": float(g["n_changed"] / max(g["n_params"], 1)),
            "l2_diff": l2,
            "rel_l2_diff": float(l2 / (base + 1e-12)),
        }
    return {"by_group": summary, "per_tensor": per_tensor}
