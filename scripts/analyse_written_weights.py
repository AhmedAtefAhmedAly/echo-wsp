#!/usr/bin/env python3
"""Weight-space anatomy of LLM-written echo networks (no data, no training): what the written weights contain.

Pure weight-tensor analysis: no clips are loaded and nothing is run on a GPU. The only image data used are the
per-view data templates already saved by scripts/probe_written_templates.py (results/templates_exp1_views5/data_*.png:
train-split mean time-averaged frame per view minus the mean over views), and the fixed-architecture template
correlations in results/templates_exp1_views5/report.json, which that SLURM job measured on real clips.

Networks (see REGISTRY below):
  fixed  TimeSformer-S (wsp/models/temporal_vit.py) written by Claude Opus 5.5: Design A (prompt write_v1), Design B
         (write_v2), Design C (feedback loop iter0..iter4), 5->6-view edit rounds, and matched random baselines.
  open   open architecture, 16 frames, model.py + weights.npz (opus, astra), round0/round1 + random baselines.
  torch  open_torch one-turn suite, 32 frames (fable, astra): views, quality, severity, EF, all-in-one + randoms.
  ref    trained echo encoders' first layers (EchoPrime MViT conv stem, EchoFM ViT-L tubelet patch embedding),
         read from models/ and cached in results/weight_analysis/ref_first_layers.npz.

Questions answered (outputs in results/weight_analysis/):
  1 anatomy          per tensor: fraction nonzero, distinct values, "symbolic" fraction (value = p/q with small q),
                     singular-value spectra / effective rank, duplicate rows, constant fills      -> anatomy.json
  2 filters          pixel-facing kernels rendered and classified (DC, edge, ridge, blob, temporal) -> filters.json
  3 readouts         head rank, row norms, biases, row cosines, A5C-as-blend in the edit arm     -> readouts.json
  4 templates        written view templates vs data view templates (Pearson, 5x5)             -> templates.json
  5 task suite       per writer across tasks: size, sparsity, filter reuse, all-in-one head sharing -> suite.json
  6 iterations       per-tensor relative L2 change and support Jaccard between consecutive versions -> iterations.json
  7 fingerprints     per writer summary                                                       -> fingerprints.json
  figures            fig01..fig10 *.png with one-line captions in captions.json

Run (login node, CPU, ~2-4 min; keep it light):
    export PYTHONPATH=.
    OMP_NUM_THREADS=4 python scripts/analyse_written_weights.py
Options: --out DIR (default results/weight_analysis), --refresh-refs (re-extract trained first layers),
         --no-refs (skip trained references).
"""
from __future__ import annotations

import argparse
import json
import warnings
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from PIL import Image  # noqa: E402

from wsp import runs  # noqa: E402
from wsp.anatomy import (  # noqa: E402
    bank_pairing, block_mean, classify_kernel, diff_nets, kernel_key, net_anatomy, reuse_fraction, svd_stats,
    symbolic_mask, tensor_group,
)
from wsp.config import load_yaml  # noqa: E402
from wsp.jsonio import write_json
from wsp.paths import ANALYSIS_CONFIG, MODEL_PY, RESULTS, ROOT, SUMMARY_JSON, WEIGHTS_NPZ, WRITE_CONFIG, WRITE_RUNS  # noqa: E402

warnings.filterwarnings("ignore")
torch.set_num_threads(4)

WR, RES = WRITE_RUNS, RESULTS
VIEWS5 = load_yaml(WRITE_CONFIG)["experiments"]["exp1_views"]["small"]["heads"]["views"]
WRITER_COLOR = {"opus": "#d1495b", "fable": "#2e86ab", "astra": "#edae49", "random": "#8d8d8d", "trained": "#3b3b3b"}

# ----------------------------------------------------------------------------------------------------------------
# Registry
# ----------------------------------------------------------------------------------------------------------------
_SPEC = load_yaml(ANALYSIS_CONFIG)
REGISTRY: list[dict] = [dict(e) for e in _SPEC["nets"]]
for _task, _t in _SPEC["torch_suite"].items():
    _sk = _t["score_key"]
    for _w, _name in _t["runs"].items():
        REGISTRY.append(dict(label=f"torch_{_w}_{_task}", writer=_w, family="torch", task=_task,
                             path=f"{_t['exp']}/independent/{_name}/round0", score=(f"torch_{_w}_{_sk}" if _sk else None)))
        REGISTRY.append(dict(label=f"torch_rand_{_w}_{_task}", writer="random", family="torch", task=_task,
                             path=f"{_t['exp']}/random/{_name}_seed0/round0", score=(f"torch_rand_{_w}_{_sk}" if _sk else None),
                             random_of=f"torch_{_w}_{_task}"))
BY_LABEL = {e["label"]: e for e in REGISTRY}


# ----------------------------------------------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------------------------------------------
def load_net(entry: dict) -> tuple[dict[str, np.ndarray], dict[str, nn.Module], dict]:
    """Return (state dict as float64 numpy, {param prefix: module}, meta)."""
    d = WR / entry["path"]
    meta = runs.read_meta(d)
    if entry["family"] == "fixed":
        sd = runs.load_npz(d / WEIGHTS_NPZ, dtype=np.float64)
        mods = {}  # TimeSformer: every 2-D tensor is an nn.Linear (patch_embed, qkv, proj, fc1, fc2, heads)
        return sd, mods, meta
    model = runs.load_net(d)
    sd = {k: v.detach().double().cpu().numpy() for k, v in model.state_dict().items()}
    mods = {n: m for n, m in model.named_modules() if len(list(m.children())) == 0}
    return sd, mods, meta


def load_scores() -> dict[str, float]:
    out = {}
    for p in RES.glob("*/metrics.json"):
        try:
            m = json.loads(p.read_text())
        except Exception:
            continue
        if "balanced_accuracy" in m:
            out[p.parent.name] = float(m["balanced_accuracy"])
        elif "mae" in m:
            out[p.parent.name] = float(m["mae"])
    return out


def extract_ref_first_layers(cache: Path, refresh: bool) -> dict[str, np.ndarray]:
    """First pixel-facing kernels of trained echo encoders, summed over RGB (inputs here are grayscale)."""
    if cache.exists() and not refresh:
        with np.load(cache) as z:
            return {k: z[k] for k in z.files}
    refs = {}
    specs = {
        "EchoPrime (MViT conv stem, 3x7x7)": (ROOT / "models/echoprime/echo_prime_encoder.pt", "conv_proj.weight"),
        "EchoFM (ViT-L tubelet, 4x16x16)": (ROOT / "models/echofm/echofm_vitl.pth", "patch_embed.proj.weight"),
    }
    for name, (path, key) in specs.items():
        if not path.exists():
            continue
        obj = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
        stack = [("", obj)]
        found = None
        while stack and found is None:
            pre, x = stack.pop()
            if isinstance(x, dict):
                for k, v in x.items():
                    full = f"{pre}{k}"
                    if torch.is_tensor(v) and (full == key or full.endswith("." + key) or str(k) == key):
                        found = v
                        break
                    if isinstance(v, dict):
                        stack.append((full + ".", v))
        if found is not None:
            refs[name] = found.float().sum(dim=1).numpy()  # (out, kt, kh, kw)
        del obj
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **refs)
    return refs


# ----------------------------------------------------------------------------------------------------------------
# Q1 anatomy
# ----------------------------------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------------------------------
# Q2 filters
# ----------------------------------------------------------------------------------------------------------------
SHORT = {"DC / mean": "DC", "delta / identity": "delta", "gradient / edge": "edge", "oriented ridge / bar": "ridge",
         "DoG / blob": "blob", "temporal difference": "temporal", "unstructured / noise": "noise", "large (>=20 px) template": "large"}
FILTER_CLASSES = ["DC / mean", "delta / identity", "gradient / edge", "oriented ridge / bar", "DoG / blob",
                  "temporal difference", "unstructured / noise", "large (>=20 px) template"]


def pixel_filters(entry: dict, sd: dict, mods: dict, meta: dict) -> list[dict]:
    """Kernels that act on (a single channel of) pixel/intensity maps. Returns [{tensor, idx, k (kt,kh,kw)}]."""
    out = []
    if entry["family"] == "fixed":
        W = sd["patch_embed.weight"]
        for i in np.flatnonzero(np.abs(W).sum(1) > 0):
            out.append(dict(tensor="patch_embed.weight", idx=int(i), k=W[i].reshape(1, 16, 16)))
        return out
    t_frames = int(meta.get("model_cfg", {}).get("t_frames", 16)) if isinstance(meta.get("model_cfg"), dict) else 16
    first_conv = True
    for name, m in mods.items():
        if not isinstance(m, (nn.Conv2d, nn.Conv3d)):
            continue
        W = sd[f"{name}.weight"] if name else sd["weight"]
        cin_g = W.shape[1]
        spatial = W.shape[-2:]
        if isinstance(m, nn.Conv3d) and cin_g == 1 and max(spatial) >= 3:
            for i in range(W.shape[0]):
                out.append(dict(tensor=name, idx=i, k=W[i, 0]))
        elif isinstance(m, nn.Conv2d) and cin_g == 1 and max(spatial) >= 3:
            for i in range(W.shape[0]):
                out.append(dict(tensor=name, idx=i, k=W[i, 0][None]))
        elif isinstance(m, nn.Conv2d) and first_conv and cin_g in (16, 32, t_frames) and max(spatial) >= 3:
            for i in range(W.shape[0]):  # frames as input channels: a (T, kh, kw) spatio-temporal kernel
                out.append(dict(tensor=name, idx=i, k=W[i]))
        first_conv = False
    return out


# ----------------------------------------------------------------------------------------------------------------
# Q3 readouts
# ----------------------------------------------------------------------------------------------------------------
def readouts(entry: dict, sd: dict, mods: dict) -> list[dict]:
    heads = []
    if entry["family"] == "fixed":
        names = [k[: -len(".weight")] for k in sd if k.startswith("heads.") and k.endswith(".weight")]
    else:
        names = [n for n, m in mods.items() if isinstance(m, nn.Linear) and m.out_features <= 6 and m.in_features >= 3]
    for n in names:
        W = sd[f"{n}.weight"]
        b = sd.get(f"{n}.bias", np.zeros(W.shape[0]))
        norms = np.linalg.norm(W, axis=1)
        U = W / np.maximum(norms[:, None], 1e-12)
        cos = U @ U.T
        mean_row = W.mean(0)
        sv = np.linalg.svd(W, compute_uv=False) if W.size else np.array([0.0])
        h = dict(name=n, shape=list(W.shape), rank=int((sv > 1e-6 * max(sv[0], 1e-30)).sum()) if sv[0] > 0 else 0,
                 row_norm=norms.tolist(), row_norm_cv=float(norms.std() / max(norms.mean(), 1e-12)),
                 bias=b.tolist(), bias_range=float(b.max() - b.min()) if b.size else 0.0,
                 centering=float(np.linalg.norm(mean_row) / max(norms.mean(), 1e-12)),
                 cos=cos.tolist(), mean_offdiag_cos=float(cos[~np.eye(len(cos), dtype=bool)].mean()) if len(cos) > 1 else None,
                 support_cols=int((np.abs(W).sum(0) > 0).sum()), in_dim=int(W.shape[1]),
                 nnz=int((W != 0).sum()), symbolic_frac=float(symbolic_mask(W[W != 0]).mean()) if (W != 0).any() else 0.0)
        heads.append(h)
    return heads


def blend_fit(W6: np.ndarray, W5_src: np.ndarray | None) -> dict:
    """Edit arm: express the new A5C row (row 5) as a least-squares blend of the five old rows."""
    X = W6[:5].T
    y = W6[5]
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    r2 = 1 - ((y - X @ coef) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12)
    out = dict(coef=dict(zip(VIEWS5, coef.round(4).tolist())), r2=float(r2),
               cos_with=dict(zip(VIEWS5, [float(W6[i] @ y / max(np.linalg.norm(W6[i]) * np.linalg.norm(y), 1e-12)) for i in range(5)])))
    if W5_src is not None:
        out["old_rows_rel_change"] = float(np.linalg.norm(W6[:5] - W5_src) / max(np.linalg.norm(W5_src), 1e-12))
    return out


def prediction_shares(entry: dict) -> dict | None:
    """As-written predicted-class shares on the private test set (from the saved per-clip predictions)."""
    d = WR / entry["path"]
    cands = sorted(d.glob("preds_*priv*sub5*.csv")) + sorted(d.glob("preds_views_private_views*.csv"))
    cands = [c for c in cands if "val" not in c.name]
    if not cands:
        return None
    import csv
    with open(cands[0]) as f:
        preds = [r["pred"] for r in csv.DictReader(f)]
    c = Counter(preds)
    n = sum(c.values())
    return dict(file=cands[0].name, shares={k: v / n for k, v in c.most_common()}, top_share=c.most_common(1)[0][1] / n)


# ----------------------------------------------------------------------------------------------------------------
# Q4 templates
# ----------------------------------------------------------------------------------------------------------------
def data_templates() -> dict[str, np.ndarray] | None:
    tdir = RES / "templates_exp1_views5"
    out = {}
    for i, c in enumerate(VIEWS5):
        p = tdir / f"data_{i}_{c.replace(' ', '_')}.png"
        if not p.exists():
            return None
        out[c] = np.asarray(Image.open(p), np.float64) / 255.0 - 0.5  # signed, scale irrelevant for Pearson
    return out


def written_templates(label: str, sd: dict) -> dict | None:
    """Per-view intensity template (+ = expected bright tissue, - = expected dark blood) on a grid over the frame.

    Returns dict(grid=G, crop=(r0, r1) on that grid, maps={view: (G', G')}, pose_maps={view: (P, G', G')} or None).
    """
    if label == "torch_fable_views":
        W = sd["head.weight"].reshape(5, 6, 14, 14)
        return dict(grid=14, crop=(0, 14), maps={c: W[i, 0] - W[i, 1] for i, c in enumerate(VIEWS5)}, pose_maps=None,
                    how="head rows: bright-channel minus dark-channel weights (14x14 cells)")
    if label.startswith("open_opus"):
        W = sd["head.weight"].reshape(5, 4, 14, 14)
        return dict(grid=14, crop=(0, 14), maps={c: W[i, 1] - W[i, 0] for i, c in enumerate(VIEWS5)}, pose_maps=None,
                    how="head rows: bright-channel minus dark-channel weights (14x14 cells)")
    if label.startswith("open_astra"):
        P = sd["parts.weight"].reshape(5, 60, 3, 4, 28, 28)[:, :, :, 0].sum(2)  # level-contrast channel, parts summed
        return dict(grid=28, crop=(0, 28), maps={c: P[i].mean(0) for i, c in enumerate(VIEWS5)},
                    pose_maps={c: P[i] for i, c in enumerate(VIEWS5)},
                    how="part kernels on the level-contrast channel, summed over 3 parts, mean over 60 poses (28x28 cells)")
    if label == "torch_astra_views":
        K = sd["parts.weight"][:, 0].reshape(5, 24, 3, 24, 24)
        mix = sd["combine.weight"][:, :, 0, 0].reshape(5, 24, 3)
        T = (K * mix[..., None, None]).sum(2)  # (5, 24 poses, 24, 24)
        canon = 9  # morph 0, scale 1.08, rotation 0, reflection +1
        return dict(grid=28, crop=(2, 26), maps={c: T[i, canon] for i, c in enumerate(VIEWS5)},
                    pose_maps={c: T[i] for i, c in enumerate(VIEWS5)},
                    how="part kernels x mixing weights, canonical pose (24x24 window centred on a 28x28 grid)")
    return None


def template_corr(tpl: dict, data: dict[str, np.ndarray]) -> dict:
    r0, r1 = tpl["crop"]
    D = {c: block_mean(data[c], tpl["grid"])[r0:r1, r0:r1] for c in VIEWS5}
    maps = {c: tpl["maps"][c] for c in VIEWS5}
    mean_map = np.mean([maps[c] for c in VIEWS5], 0)
    cen = {c: maps[c] - mean_map for c in VIEWS5}  # data templates are also centred across views

    def r(a, b):
        return float(np.corrcoef(a.ravel(), b.ravel())[0, 1]) if a.std() > 0 and b.std() > 0 else 0.0

    M = np.array([[r(cen[w], D[d]) for d in VIEWS5] for w in VIEWS5])
    off = M[~np.eye(5, dtype=bool)]
    out = dict(how=tpl["how"], diag=dict(zip(VIEWS5, np.diag(M).round(3).tolist())), matrix=M.round(3).tolist(),
               mean_diag=float(np.diag(M).mean()), mean_offdiag=float(off.mean()),
               diag_is_row_max=dict(zip(VIEWS5, [bool(np.argmax(M[i]) == i) for i in range(5)])),
               raw_diag=dict(zip(VIEWS5, [round(r(maps[c], D[c]), 3) for c in VIEWS5])))
    if tpl.get("pose_maps") is not None:
        pm_mean = np.mean([tpl["pose_maps"][c] for c in VIEWS5], 0)
        out["best_pose_diag"] = {c: round(max(r(p - pm_mean[j], D[c]) for j, p in enumerate(tpl["pose_maps"][c])), 3) for c in VIEWS5}
    return out


# ----------------------------------------------------------------------------------------------------------------
# Q6 iterations
# ----------------------------------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------------------------------
# Q5 suite helpers
# ----------------------------------------------------------------------------------------------------------------


def temporal_use(entry: dict, sd: dict, mods: dict, filt_cls: list[dict]) -> str:
    if entry["family"] == "fixed":
        act = any((sd[k] != 0).any() for k in sd if "attn_temporal" in k)
        return "temporal attention (motion)" if act else "none"
    if any(f["cls"] == "temporal difference" for f in filt_cls):
        return "temporal-difference filters"
    t = 32 if entry["family"] == "torch" else 16
    for name, m in mods.items():
        if isinstance(m, (nn.Conv2d,)) and m.in_channels == t * m.groups // max(m.groups, 1) and m.in_channels == t:
            W = sd[f"{name}.weight"].sum((2, 3))
            l1 = np.abs(W).sum(1)
            if ((np.abs(W.sum(1)) < 0.1 * l1) & (l1 > 0)).any():
                return "zero-sum frame mixing (motion)"
    for name, m in mods.items():
        if isinstance(m, nn.Conv3d) and m.kernel_size[0] > 1:
            W = sd[f"{name}.weight"]
            var = ((W - W.mean(2, keepdims=True)) ** 2).sum()
            if var > 0.05 * (W ** 2).sum():
                return "3-D kernels varying in time"
            return "temporal smoothing / pooling only"
    return "frame averaging / pooling only"


# ----------------------------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------------------------
def _style():
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "figure.dpi": 150,
                         "axes.spines.top": False, "axes.spines.right": False})


def _short(label: str) -> str:
    return label.replace("torch_", "").replace("open_", "open ").replace("fx_", "TSF ")


def _show_kernel(ax, k, title=None):
    k = np.asarray(k)
    if k.ndim == 3 and k.shape[0] > 1:
        d = k - k.mean(0, keepdims=True)
        img = d[np.argmax((d ** 2).sum((1, 2)))] if classify_kernel(k)["cls"] == "temporal difference" else k.sum(0)
    else:
        img = k.reshape(k.shape[-2:])
    m = np.abs(img).max() or 1.0
    ax.imshow(img, cmap="RdBu_r", vmin=-m, vmax=m, interpolation="nearest")
    ax.set_xticks([]), ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=6, pad=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(RES / "weight_analysis"))
    ap.add_argument("--refresh-refs", action="store_true")
    ap.add_argument("--no-refs", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    _style()
    scores = load_scores()
    captions = {}

    # ---------------- load everything ----------------
    nets = {}
    for e in REGISTRY:
        sd, mods, meta = load_net(e)
        nets[e["label"]] = (e, sd, mods, meta)
        print(f"loaded {e['label']}", flush=True)
    refs = {} if args.no_refs else extract_ref_first_layers(out / "ref_first_layers.npz", args.refresh_refs)

    # ---------------- Q1 anatomy ----------------
    anatomy = {}
    for lab, (e, sd, mods, meta) in nets.items():
        a = net_anatomy(sd, mods)
        a.update(writer=e["writer"], family=e["family"], task=e["task"], path=e["path"],
                 score_bal_acc=scores.get(e.get("score") or "", None), val_bal_acc=scores.get(e.get("val_score") or "", None))
        anatomy[lab] = a
        print(f"anatomy {lab}: params={a['params']} nz={a['frac_nz']:.4f} uniq={a['n_unique_nz']} sym={a['symbolic_frac']:.2f}", flush=True)
    for name, K in refs.items():
        v = K.ravel()
        vals = np.unique(np.round(v, 6))
        anatomy[f"ref:{name}"] = dict(writer="trained", family="ref", params=int(v.size), nnz=int((v != 0).sum()),
                                      frac_nz=float((v != 0).mean()), n_unique_nz=int(vals.size), unique_per_nz=float(vals.size / v.size),
                                      symbolic_frac=float(symbolic_mask(v[v != 0]).mean()),
                                      svd=svd_stats(K.reshape(K.shape[0], -1)))
    # trimmed copy without the long per-tensor singular-value lists
    anat_json = {}
    for lab, a in anatomy.items():
        b = {k: v for k, v in a.items() if k not in ("rank_frequency",)}
        if "tensors" in b:
            b["tensors"] = [{k: (({kk: vv for kk, vv in v.items() if kk != "sv"}) if k == "svd" else v) for k, v in t.items()} for t in b["tensors"]]
        if "svd" in b and b["svd"]:
            b["svd"] = {k: v for k, v in b["svd"].items() if k != "sv"}
        anat_json[lab] = b
    write_json(out / "anatomy.json", anat_json, indent=1, newline=False)

    # Fig 1: size / sparsity / granularity
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for lab, a in anatomy.items():
        if a["family"] == "ref":
            continue
        w = a["writer"]
        mk = {"fixed": "s", "open": "^", "torch": "o"}[a["family"]]
        kw = dict(color=WRITER_COLOR[w], marker=mk, s=28, alpha=0.85, edgecolors="k", linewidths=0.3)
        axs[0].scatter(a["params"], max(a["frac_nz"], 1e-6), **kw)
        axs[1].scatter(max(a["unique_per_nz"], 1e-5), a["symbolic_frac"], **kw)
    for lab, a in anatomy.items():
        if a["family"] == "ref":
            axs[1].scatter(a["unique_per_nz"], a["symbolic_frac"], color=WRITER_COLOR["trained"], marker="*", s=90)
            axs[1].annotate(lab.split(":")[1].split(" (")[0], (a["unique_per_nz"], a["symbolic_frac"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    axs[0].set_xscale("log"), axs[0].set_yscale("log")
    axs[0].set_xlabel("parameters"), axs[0].set_ylabel("fraction of parameters nonzero")
    axs[0].set_title("Size vs sparsity")
    axs[1].set_xscale("log")
    axs[1].set_xlabel("distinct nonzero values / nonzero count  (1 = every value unique)")
    axs[1].set_ylabel("fraction of nonzeros that are simple fractions p/q")
    axs[1].set_title("Value granularity: symbolic vs continuous")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=WRITER_COLOR[w], marker="o", ls="", label=l) for w, l in
          [("opus", "Opus 5.5"), ("fable", "Fable 5.2"), ("astra", "Astra (GPT-6.2)"), ("random", "random init"), ("trained", "trained echo stem")]]
    hs += [Line2D([], [], color="k", marker=m, ls="", mfc="none", label=l) for m, l in [("s", "TimeSformer-S (fixed)"), ("^", "open arch"), ("o", "open_torch")]]
    axs[0].legend(handles=hs, fontsize=7, loc="lower left", frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig01_size_sparsity_granularity.png")
    plt.close(fig)
    captions["fig01_size_sparsity_granularity.png"] = ('Left: Opus fills only 0.003-0.02% of TimeSformer-S; every other written network is small and mostly dense. Right: Opus-TimeSformer and Fable weights are drawn from few distinct values, most of them simple fractions p/q; Astra and Opus-open weights are computed analytic functions (many distinct values, ~0% simple fractions), like random and trained weights.')

    # Fig 2: rank-frequency of values
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    groups = {
        "Opus TSF Design A": ["fx_A_r0"], "Opus TSF Design B": ["fx_B_r0"], "Opus TSF loop it4": ["fx_C_it4"],
        "Opus open": ["open_opus_r0"], "Astra open": ["open_astra_r0"], "Fable torch (8 nets)": [l for l in nets if l.startswith("torch_fable_")],
        "Astra torch analytic": ["torch_astra_views", "torch_astra_quality_bin", "torch_astra_quality_multi", "torch_astra_ef_bin", "torch_astra_ef_reg"],
        "Astra torch seeded-random": ["torch_astra_severity_bin", "torch_astra_severity_multi", "torch_astra_all_in_one"],
        "random init": ["torch_rand_fable_views", "open_rand_opus"],
    }
    gcol = {"Opus TSF Design A": "#7f0010", "Opus TSF Design B": "#d1495b", "Opus TSF loop it4": "#f08080", "Opus open": "#ff9f9f",
            "Astra open": "#c98d00", "Fable torch (8 nets)": "#2e86ab", "Astra torch analytic": "#edae49", "Astra torch seeded-random": "#8a6d1f",
            "random init": "#8d8d8d"}
    for g, labs in groups.items():
        for i, l in enumerate(labs):
            rf = anatomy[l]["rank_frequency"]
            axs[0].plot(np.arange(1, len(rf) + 1), rf, color=gcol[g], lw=1.2, alpha=0.8, label=g if i == 0 else None,
                        ls="--" if ("random" in g) else "-")
    axs[0].set_xscale("log")
    axs[0].set_xlabel("k most frequent distinct values"), axs[0].set_ylabel("fraction of nonzero weights covered")
    axs[0].set_title("How few values make up the network")
    axs[0].legend(fontsize=6.5, frameon=False, loc="lower right")
    # magnitude histograms (log10 |w| of nonzeros)
    bins = np.linspace(-8, 3, 89)
    for g in ["Opus TSF Design B", "Opus TSF loop it4", "Fable torch (8 nets)", "Astra torch analytic", "Astra torch seeded-random", "random init"]:
        v = np.concatenate([np.concatenate([a.ravel() for a in nets[l][1].values()]) for l in groups[g]])
        v = np.abs(v[v != 0])
        h, _ = np.histogram(np.log10(v), bins=bins)
        axs[1].plot(0.5 * (bins[1:] + bins[:-1]), h / h.sum(), color=gcol[g], label=g, lw=1.2, ls="--" if "random" in g else "-")
    axs[1].set_xlabel("log10 |w| of nonzero weights"), axs[1].set_ylabel("fraction of nonzeros")
    axs[1].set_title("Value distributions")
    axs[1].legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig02_value_granularity.png")
    plt.close(fig)
    captions["fig02_value_granularity.png"] = ("Left: how many distinct values cover the nonzero weights (dashed = random-valued). Right: magnitude distributions; written weights sit on a few discrete magnitudes spread over 1e-3..1e2, Astra's analytic kernels keep untruncated tails down to 1e-8 and below.")

    # ---------------- Q2 filters ----------------
    filters = {}
    bank = {}
    for lab, (e, sd, mods, meta) in nets.items():
        fl = pixel_filters(e, sd, mods, meta)
        cl = [dict(tensor=f["tensor"], idx=f["idx"], key=kernel_key(f["k"]), **classify_kernel(f["k"])) for f in fl]
        cl = [c for c in cl if c["cls"]]
        bank[lab] = fl
        filters[lab] = dict(writer=e["writer"], n=len(cl), classes=dict(Counter(c["cls"] for c in cl)),
                            pairing=bank_pairing([f["k"] for f in fl]),
                            mean_lowfreq=float(np.mean([c["lowfreq"] for c in cl])) if cl else None,
                            mean_mirror_sym=float(np.mean([c["mirror_sym"] for c in cl])) if cl else None,
                            kernels=cl)
    for name, K in refs.items():
        cl = [classify_kernel(K[i]) for i in range(K.shape[0])]
        filters[f"ref:{name}"] = dict(writer="trained", n=len(cl), classes=dict(Counter(c["cls"] for c in cl)),
                                      mean_lowfreq=float(np.mean([c["lowfreq"] for c in cl])),
                                      mean_mirror_sym=float(np.mean([c["mirror_sym"] for c in cl])),
                                      pairing=bank_pairing([K[i] for i in range(min(K.shape[0], 200))]))
    write_json(out / "filters.json", filters, indent=1, newline=False)

    # Fig 4: filter grid
    rows = [("Opus TSF A: patch-embed rows", "fx_A_r0", 8), ("Opus TSF B: patch-embed rows", "fx_B_r0", 12),
            ("Opus TSF loop it4: patch-embed rows", "fx_C_it4", 12), ("Opus open: ridge conv", "open_opus_r0", 4),
            ("Astra open: edge conv 13x13", "open_astra_r0", 12), ("Fable views: 7x7 feature conv", "torch_fable_views", 6),
            ("Fable all-in-one: 3x7x7 stem", "torch_fable_all_in_one", 12), ("Astra quality-bin: banks", "torch_astra_quality_bin", 12),
            ("Astra EF-bin: 9x9 bank", "torch_astra_ef_bin", 12), ("Astra all-in-one: seeded randn stem", "torch_astra_all_in_one", 12),
            ("random init (TSF patch-embed)", "fx_rand5", 12)]
    ref_rows = [(f"trained {n.split(' (')[0]} (RGB-summed, top-norm)", n, 12) for n in refs]
    allrows = rows + ref_rows
    ncol = 12
    fig, axs = plt.subplots(len(allrows), ncol, figsize=(ncol * 0.75, len(allrows) * 0.85))
    for r, (title, lab, n) in enumerate(allrows):
        if lab in refs:
            K = refs[lab]
            order = np.argsort(-(K.reshape(K.shape[0], -1) ** 2).sum(1))  # strongest kernels first
            ks = [K[i] for i in order[:n]]
        else:
            ks = [f["k"] for f in bank[lab] if max(np.asarray(f["k"]).shape[-2:]) < 20][:n]
            if lab == "fx_rand5":
                ks = [nets[lab][1]["patch_embed.weight"][i].reshape(1, 16, 16) for i in range(n)]
        for c in range(ncol):
            ax = axs[r, c]
            if c < len(ks):
                cc = classify_kernel(ks[c])["cls"]
                _show_kernel(ax, ks[c], SHORT.get(cc))
            else:
                ax.axis("off")
        axs[r, 0].set_ylabel(title, rotation=0, ha="right", va="center", fontsize=7)
    fig.subplots_adjust(left=0.27, right=0.99, top=0.97, bottom=0.01, wspace=0.08, hspace=0.45)
    fig.savefig(out / "fig03_pixel_filters.png")
    plt.close(fig)
    captions["fig03_pixel_filters.png"] = ('Pixel-facing kernels (red +, blue -; time-varying kernels shown as their strongest time-varying slice, others summed over time) with their automatic class. Written: box/DC, binary half-plane edges, bars, rings and checkerboards (Opus TimeSformer), derivative-of-Gaussian edges/ridges (all writers), seeded noise (Astra all-in-one). Trained, RGB-summed, 12 largest-norm kernels: EchoFM smooth edges/ridges/blobs; EchoPrime high-frequency.')

    # Fig 5: vocabulary
    voc_groups = {
        "Opus (TSF + open)": [l for l in filters if filters[l]["writer"] == "opus"],
        "Fable (torch suite)": [l for l in filters if filters[l]["writer"] == "fable"],
        "Astra (open + torch)": [l for l in filters if filters[l]["writer"] == "astra"],
        "random init": [l for l in filters if filters[l]["writer"] == "random"],
    }
    for n in refs:
        voc_groups[f"trained {n.split(' (')[0]}"] = [f"ref:{n}"]
    cls_col = dict(zip(FILTER_CLASSES, ["#bdbdbd", "#525252", "#2e86ab", "#6a4c93", "#43aa8b", "#f3722c", "#f9c74f", "#e0e0e0"]))
    voc = {}
    for g, labs in voc_groups.items():
        c = Counter()
        seen = set()
        for l in labs:
            if l.startswith("ref:"):
                c.update(filters[l]["classes"])
                continue
            for k in filters[l]["kernels"]:
                # count each distinct kernel once per writer (identical copies across rounds/iterations/tasks collapse)
                key = k["key"]
                if key in seen:
                    continue
                seen.add(key)
                c[k["cls"]] += 1
        voc[g] = dict(c)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw=dict(width_ratios=[2.2, 1]))
    left = np.zeros(len(voc))
    names = list(voc)
    LARGE = "large (>=20 px) template"
    small_n = {g: sum(v for k, v in voc[g].items() if k != LARGE) for g in names}
    for cls in [c for c in FILTER_CLASSES if c != LARGE]:
        vals = np.array([voc[g].get(cls, 0) / max(small_n[g], 1) for g in names])
        axs[0].barh(names, vals, left=left, color=cls_col[cls], label=cls, edgecolor="white", lw=0.4)
        left += vals
    for i, g in enumerate(names):
        axs[0].text(1.01, i, f"n={small_n[g]}" + (f" (+{voc[g][LARGE]} >=20px)" if voc[g].get(LARGE) else ""), va="center", fontsize=6.5)
    axs[0].invert_yaxis()
    axs[0].set_xlim(0, 1.3)
    axs[0].set_xlabel("share of distinct pixel-facing kernels")
    axs[0].legend(fontsize=6.5, ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    axs[0].set_title("Filter vocabulary")
    for gi, (g, labs) in enumerate(voc_groups.items()):
        lf = [k["lowfreq"] for l in labs if not l.startswith("ref:") for k in filters[l]["kernels"] if k["cls"] != LARGE] if not labs[0].startswith("ref:") else \
            [classify_kernel(refs[labs[0][4:]][i])["lowfreq"] for i in range(min(256, refs[labs[0][4:]].shape[0]))]
        axs[1].boxplot([lf], positions=[gi], widths=0.6, vert=False, showfliers=False)
    axs[1].set_yticks(range(len(voc_groups)))
    axs[1].set_yticklabels([])
    axs[1].invert_yaxis()
    axs[1].set_xlabel("spectral power below 1/8 cycle/px")
    axs[1].set_title("Smoothness of kernels")
    fig.tight_layout()
    fig.savefig(out / "fig04_filter_vocabulary.png")
    plt.close(fig)
    captions["fig04_filter_vocabulary.png"] = ('Distinct pixel-facing kernels per writer by class (copies across rounds and tasks counted once; >=20 px templates excluded from the bars). Right: share of spectral power below 1/8 cycle/px (white noise ~0.05).')
    write_json(out / "filter_vocabulary.json", voc, indent=1, newline=False)

    # ---------------- Q1 cont.: singular spectra figure ----------------
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
    pairs = [("fx_B_r0", "fx_rand5", ["blocks.0.fc1.weight", "blocks.1.attn_spatial.qkv.weight", "heads.views.weight", "patch_embed.weight", "pos_spatial"]),
             ("fx_C_it4", "fx_rand5", ["blocks.1.fc1.weight", "blocks.1.fc2.weight", "blocks.0.attn_spatial.qkv.weight", "patch_embed.weight", "pos_spatial"])]
    for ax, (wl, rl, keys) in zip(axs[:2], pairs):
        for i, k in enumerate(keys):
            t = next(t for t in anatomy[wl]["tensors"] if t["name"] == k)
            tr = next(t for t in anatomy[rl]["tensors"] if t["name"] == k)
            if "svd" in t and t["svd"]["sv"]:
                sv = np.array(t["svd"]["sv"])
                ax.plot(np.arange(1, len(sv) + 1), np.maximum(sv, 1e-8), color=plt.cm.tab10(i), lw=1.3, label=f"{k} (r={t['svd']['num_rank']})")
            if "svd" in tr and tr["svd"]["sv"]:
                sv = np.array(tr["svd"]["sv"])
                ax.plot(np.arange(1, len(sv) + 1), sv, color=plt.cm.tab10(i), lw=0.8, ls=":")
        ax.set_xscale("log"), ax.set_yscale("log"), ax.set_ylim(1e-4, 1.5)
        ax.set_xlabel("singular value index"), ax.set_ylabel("sigma_i / sigma_1")
        ax.set_title(f"{_short(wl)} (solid) vs random init (dotted)")
        ax.legend(fontsize=6, frameon=False, loc="lower left")
    # effective-rank ratio, written vs random, all matrices of open/torch nets
    xs, ys, cs = [], [], []
    for lab, a in anatomy.items():
        e = BY_LABEL.get(lab)
        if not e or e["writer"] == "random" or e["family"] == "fixed":
            continue
        rl = next((r["label"] for r in REGISTRY if r.get("random_of") == lab), None)
        if lab == "open_opus_r0":
            rl = "open_rand_opus"
        if lab == "open_astra_r0":
            rl = "open_rand_astra"
        if not rl or rl not in anatomy:
            continue
        rt = {t["name"]: t for t in anatomy[rl]["tensors"]}
        for t in a["tensors"]:
            if "svd" in t and t["name"] in rt and "svd" in rt[t["name"]] and t["svd"]["min_dim"] >= 3 and rt[t["name"]]["svd"]["eff_rank"] > 0:
                xs.append(rt[t["name"]]["svd"]["eff_rank"] / t["svd"]["min_dim"])
                ys.append(t["svd"]["eff_rank"] / t["svd"]["min_dim"])
                cs.append(WRITER_COLOR[e["writer"]])
    axs[2].scatter(xs, ys, c=cs, s=14, alpha=0.8, edgecolors="k", linewidths=0.2)
    axs[2].plot([0, 1], [0, 1], "k--", lw=0.6)
    axs[2].set_xlabel("effective rank / min dim, random init"), axs[2].set_ylabel("effective rank / min dim, written")
    axs[2].set_title("Every weight matrix (open + torch)")
    fig.tight_layout()
    fig.savefig(out / "fig05_singular_spectra.png")
    plt.close(fig)
    captions["fig05_singular_spectra.png"] = ("Written linear maps are exactly low-rank (spectra fall off a cliff after a few singular values) where random init "
                                              "is flat; right: per-matrix entropy effective rank, written vs matched random (dots below the diagonal = lower rank; red Opus, blue Fable, yellow Astra).")

    # ---------------- Q3 readouts ----------------
    feat = {}
    fp = RES / "featprobe_exp1_views5" / SUMMARY_JSON
    if fp.exists():
        feat = json.loads(fp.read_text()).get("runs", {})
    fmap = {"fx_rand5": "random", "fx_A_r0": "v1_r0", "fx_A_r1": "v1_r1", "fx_B_r0": "v2_r0", "fx_B_r1": "v2_r1",
            **{f"fx_C_it{i}": f"loop_it{i}" for i in range(5)}}
    ro = {}
    for lab, (e, sd, mods, meta) in nets.items():
        hs = readouts(e, sd, mods)
        if not hs:
            continue
        rec = dict(writer=e["writer"], heads=hs, score_bal_acc=anatomy[lab]["score_bal_acc"])
        if lab in fmap and fmap[lab] in feat:
            f = feat[fmap[lab]]
            rec["featprobe"] = {k: f[k] for k in ("as_written_bal_acc", "recalibrated_bal_acc", "linear_probe_bal_acc", "head_sign_agreement") if k in f}
            rec["recal_gap"] = f["recalibrated_bal_acc"] - f["as_written_bal_acc"]
        ps = prediction_shares(e) if e["task"] in ("views", "views6") else None
        if ps:
            rec["pred_shares"] = ps
        ro[lab] = rec
    for lab, src in (("fx_editA_r0", "fx_A_r0"), ("fx_editA_r1", "fx_A_r0"), ("fx_editB_r0", "fx_B_r1"), ("fx_editB_r1", "fx_B_r1")):
        ro[lab]["a5c_blend"] = blend_fit(nets[lab][1]["heads.views.weight"], nets[src][1]["heads.views.weight"])
    write_json(out / "readouts.json", ro, indent=1, newline=False)

    show = [("fx_A_r0", "heads.views"), ("fx_B_r1", "heads.views"), ("fx_C_it4", "heads.views"), ("fx_editA_r0", "heads.views"),
            ("open_opus_r0", "head"), ("open_astra_r0", "heads.views"), ("torch_fable_views", "head"), ("fx_rand5", "heads.views")]
    fig, axs = plt.subplots(2, len(show), figsize=(2.0 * len(show), 4.6), gridspec_kw=dict(height_ratios=[1.15, 1]))
    for j, (lab, hn) in enumerate(show):
        h = next(h for h in ro[lab]["heads"] if h["name"] == hn)
        C = np.array(h["cos"])
        ax = axs[0, j]
        ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
        n = C.shape[0]
        cls = (VIEWS5 + ["A5C"])[:n]
        ab = [c.replace("PSAX Mitral", "PSAX").replace("PLAX Standard", "PLAX") for c in cls]
        ax.set_xticks(range(n)), ax.set_yticks(range(n))
        ax.set_xticklabels(ab, rotation=90, fontsize=6), ax.set_yticklabels(ab if j == 0 else [], fontsize=6)
        for a_ in range(n):
            for b_ in range(n):
                ax.text(b_, a_, f"{C[a_, b_]:.1f}", ha="center", va="center", fontsize=4.5)
        ax.set_title(_short(lab), fontsize=7)
        ax2 = axs[1, j]
        x = np.arange(n)
        rn = np.array(h["row_norm"])
        ax2.bar(x - 0.2, rn / max(rn.max(), 1e-12), 0.4, color="#555", label="row norm (/max)")
        b = np.array(h["bias"])
        ax2.bar(x + 0.2, b / max(np.abs(b).max(), 1e-12) if np.abs(b).max() > 0 else b, 0.4, color="#e07a5f", label="bias (/max|b|)")
        ax2.axhline(0, color="k", lw=0.5)
        ax2.set_xticks(x), ax2.set_xticklabels(ab, rotation=90, fontsize=6)
        ax2.set_ylim(-1.1, 1.1)
        gap = ro[lab].get("recal_gap")
        ps = ro[lab].get("pred_shares")
        txt = f"cent={h['centering']:.2f}"
        if ps:
            txt += f"\ntop pred {ps['top_share']:.0%}"
        if gap is not None:
            txt += f"\nrecal +{gap:.2f}"
        ax2.text(0.02, 0.02, txt, transform=ax2.transAxes, fontsize=5.5, va="bottom")
        if j == 0:
            ax2.legend(fontsize=5.5, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "fig06_readout_heads.png")
    plt.close(fig)
    captions["fig06_readout_heads.png"] = ("Readout heads: top, cosine between class rows; bottom, row norms and biases; cent = norm of the mean row "
                                           "over mean row norm (0 = rows sum to zero), with the as-written top-predicted-class share and the "
                                           "balanced-accuracy gain from recalibration where measured.")

    # ---------------- Q4 templates ----------------
    data = data_templates()
    tpl_out = {}
    tpl_maps = {}
    if data is not None:
        for lab in ["open_opus_r0", "open_opus_r1", "open_astra_r0", "open_astra_r1", "torch_fable_views", "torch_astra_views"]:
            t = written_templates(lab, nets[lab][1])
            if t is None:
                continue
            tpl_out[lab] = template_corr(t, data)
            tpl_maps[lab] = t
        rep = RES / "templates_exp1_views5" / "report.json"
        if rep.exists():
            tpl_out["fixed_arch_gradient_templates (SLURM, real clips; from results/templates_exp1_views5)"] = json.loads(rep.read_text())["corr"]
    write_json(out / "templates.json", tpl_out, indent=1, newline=False)
    if data is not None:
        show_t = ["torch_fable_views", "open_opus_r0", "open_astra_r0", "torch_astra_views"]
        fig, axs = plt.subplots(len(show_t) + 1, 5, figsize=(8.2, 1.75 * (len(show_t) + 1)))
        for j, c in enumerate(VIEWS5):
            D = block_mean(data[c], 28)
            m = np.abs(D).max()
            axs[0, j].imshow(D, cmap="gray", vmin=-m, vmax=m)
            axs[0, j].set_title(c, fontsize=8)
        axs[0, 0].set_ylabel("data mean\n(minus all-view mean)", fontsize=7)
        for i, lab in enumerate(show_t, start=1):
            t = tpl_maps[lab]
            mean_map = np.mean([t["maps"][c] for c in VIEWS5], 0)
            for j, c in enumerate(VIEWS5):
                M = t["maps"][c] - mean_map
                m = np.abs(M).max() or 1
                axs[i, j].imshow(M, cmap="gray", vmin=-m, vmax=m)
                r = tpl_out[lab]["diag"][c]
                ok = tpl_out[lab]["diag_is_row_max"][c]
                axs[i, j].set_title(f"r={r:+.2f}{' *' if ok else ''}", fontsize=7, color=("#1b7f3b" if r > 0.2 else ("#b00020" if r < 0 else "k")))
            axs[i, 0].set_ylabel(_short(lab), fontsize=7)
        for ax in axs.ravel():
            ax.set_xticks([]), ax.set_yticks([])
        fig.tight_layout()
        fig.savefig(out / "fig07_view_templates.png")
        plt.close(fig)
        captions["fig07_view_templates.png"] = ("Written view templates (white = expected bright tissue, black = expected blood; centred across views) vs the "
                                                "data mean frame per view; r = Pearson with the matching data view, * = the matching view is the best-correlated one.")

    # ---------------- Q6 iterations ----------------
    sds = {lab: nets[lab][1] for lab in nets}
    trans = [("fx_C_it0", "fx_C_it1"), ("fx_C_it1", "fx_C_it2"), ("fx_C_it2", "fx_C_it3"), ("fx_C_it3", "fx_C_it4"),
             ("fx_A_r0", "fx_A_r1"), ("fx_B_r0", "fx_B_r1"), ("fx_editA_r0", "fx_editA_r1"), ("fx_editB_r0", "fx_editB_r1"),
             ("fx_A_r0", "fx_editA_r0"), ("fx_B_r1", "fx_editB_r0"), ("open_opus_r0", "open_opus_r1")]
    iters = {}
    for a, b in trans:
        iters[f"{a}->{b}"] = diff_nets(sds[a], sds[b], head_rows=6)
    iters["open_astra_r0->open_astra_r1"] = dict(note="architecture changed between rounds (model.py rewritten); tensor-wise diff not defined",
                                                 shared_tensors_same_shape=[k for k in sds["open_astra_r0"] if k in sds["open_astra_r1"] and sds["open_astra_r0"][k].shape == sds["open_astra_r1"][k].shape])
    # loop: also it0 -> it4 overall
    iters["fx_C_it0->fx_C_it4"] = diff_nets(sds["fx_C_it0"], sds["fx_C_it4"])
    write_json(out / "iterations.json", iters, indent=1, newline=False)

    loop_tr = [f"fx_C_it{i}->fx_C_it{i + 1}" for i in range(4)]
    tnames = sorted({r["tensor"] for t in loop_tr for r in iters[t]["tensors"] if r["abs_l2"] > 0} |
                    {t["name"] for t in anatomy["fx_C_it0"]["tensors"] if t["nnz"] > 0},
                    key=lambda s: (tensor_group(s) != "embed", tensor_group(s) == "head", s))
    M = np.full((len(tnames), 4), np.nan)
    J = np.full((len(tnames), 4), np.nan)
    for j, t in enumerate(loop_tr):
        d = {r["tensor"]: r for r in iters[t]["tensors"]}
        for i, n in enumerate(tnames):
            if n in d:
                M[i, j] = min(d[n]["rel_l2"], 10.0)  # 10 = tensor was all-zero before (newly written)
                J[i, j] = d[n]["support_jaccard"]
            else:
                M[i, j] = 0
    fig, axs = plt.subplots(1, 3, figsize=(12, 0.2 * len(tnames) + 1.5), gridspec_kw=dict(width_ratios=[1.3, 1.3, 1.2]))
    im = axs[0].imshow(np.log10(M + 1e-3), cmap="magma", aspect="auto", vmin=-3, vmax=1)
    axs[0].set_yticks(range(len(tnames))), axs[0].set_yticklabels(tnames, fontsize=6)
    axs[0].set_xticks(range(4)), axs[0].set_xticklabels([f"it{i}->{i + 1}" for i in range(4)], fontsize=7)
    for i in range(len(tnames)):
        for j in range(4):
            if M[i, j] > 0:
                axs[0].text(j, i, "new" if M[i, j] >= 10 else f"{M[i, j]:.2g}", ha="center", va="center", fontsize=5,
                            color="w" if M[i, j] < 0.3 else "k")
    axs[0].set_title("relative L2 change ||dW||/||W|| (log10)")
    plt.colorbar(im, ax=axs[0], fraction=0.04)
    im = axs[1].imshow(J, cmap="viridis", aspect="auto", vmin=0, vmax=1)
    axs[1].set_yticks([]), axs[1].set_xticks(range(4)), axs[1].set_xticklabels([f"it{i}->{i + 1}" for i in range(4)], fontsize=7)
    axs[1].set_title("support Jaccard (nonzero pattern kept)")
    plt.colorbar(im, ax=axs[1], fraction=0.04)
    allg = ["embed", "block0", "block1", "head"]
    bottom = np.zeros(4)
    for g, col in zip(allg, ["#577590", "#43aa8b", "#f9c74f", "#f94144"]):
        v = np.array([iters[t]["change_share_by_group"].get(g, 0) for t in loop_tr])
        axs[2].bar(range(4), v, bottom=bottom, color=col, label=g)
        bottom += v
    vb = [anatomy[f"fx_C_it{i}"]["val_bal_acc"] for i in range(5)]
    axs[2].set_xticks(range(4)), axs[2].set_xticklabels([f"it{i}->{i + 1}\nval\n{vb[i]:.2f}->{vb[i + 1]:.2f}" for i in range(4)], fontsize=6)
    axs[2].set_ylabel("share of squared change")
    axs[2].set_title("where the edit went")
    axs[2].legend(fontsize=7, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "fig08_loop_iterations.png")
    plt.close(fig)
    captions["fig08_loop_iterations.png"] = ("Design C feedback loop: per-tensor relative L2 change and nonzero-pattern overlap between iterations, and the share "
                                             "of total change in embedding / block / head tensors (with validation balanced accuracy).")

    # ---------------- Q5 suite ----------------
    tasks = list(_SPEC["torch_suite"])
    suite = {}
    for w in ("fable", "astra"):
        rows_ = {}
        for t in tasks:
            lab = f"torch_{w}_{t}"
            a = anatomy[lab]
            e, sd, mods, meta = nets[lab]
            rows_[t] = dict(params=a["params"], frac_nz=a["frac_nz"], n_unique_nz=a["n_unique_nz"], symbolic_frac=a["symbolic_frac"],
                            n_active_weight_tensors=a["n_active_weight_tensors"], n_norm_layers=a["n_norm_layers"],
                            filter_classes=filters[lab]["classes"], temporal=temporal_use(e, sd, mods, filters[lab]["kernels"]),
                            seeded_random=bool("randn" in (WR / e["path"] / MODEL_PY).read_text()),
                            score=a["score_bal_acc"], random_score=anatomy[f"torch_rand_{w}_{t}"]["score_bal_acc"])
        R = np.full((len(tasks), len(tasks)), np.nan)
        for i, ta in enumerate(tasks):
            for j, tb in enumerate(tasks):
                if i != j:
                    v = reuse_fraction([f["k"] for f in bank[f"torch_{w}_{ta}"]], [f["k"] for f in bank[f"torch_{w}_{tb}"]])
                    R[i, j] = np.nan if v is None else v
        suite[w] = dict(per_task=rows_, filter_reuse=dict(tasks=tasks, matrix=np.where(np.isnan(R), None, R.round(3)).tolist()))
    # all-in-one head sharing
    aio = {}
    for w in ("fable", "astra"):
        e, sd, mods, meta = nets[f"torch_{w}_all_in_one"]
        hd = {n: sd[f"{n}.weight"] for n, m in mods.items() if isinstance(m, nn.Linear) and m.out_features <= 6}
        names_ = list(hd)
        U = {n: (np.abs(hd[n]).sum(0) > 0) for n in names_}
        Jm = [[float((U[a] & U[b]).sum() / max((U[a] | U[b]).sum(), 1)) for b in names_] for a in names_]
        # cosine between the per-feature usage vectors (sum of |w| per input feature)
        V = np.array([np.abs(hd[n]).sum(0) for n in names_])
        Vn = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
        aio[w] = dict(heads=names_, in_dim=int(V.shape[1]), used_features={n: np.flatnonzero(U[n]).tolist() if U[n].sum() < V.shape[1] else "all" for n in names_},
                      usage_jaccard=Jm, usage_cos=(Vn @ Vn.T).round(3).tolist(),
                      n_features_used_by_any=int(np.any(V > 0, 0).sum()), usage_matrix=V.round(4).tolist())
    suite["all_in_one_heads"] = aio
    write_json(out / "suite.json", suite, indent=1, newline=False)

    fig = plt.figure(figsize=(13, 4.3))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.4, 1, 1, 1.2])
    ax = fig.add_subplot(gs[0])
    x = np.arange(len(tasks))
    for k, (w, off) in enumerate((("fable", -0.2), ("astra", 0.2))):
        p = [suite[w]["per_task"][t]["params"] for t in tasks]
        nz = [suite[w]["per_task"][t]["params"] * suite[w]["per_task"][t]["frac_nz"] for t in tasks]
        ax.bar(x + off, p, 0.38, color=WRITER_COLOR[w], alpha=0.35, label=f"{w} params")
        ax.bar(x + off, nz, 0.38, color=WRITER_COLOR[w], label=f"{w} nonzero")
        for t_i, t in enumerate(tasks):
            if suite[w]["per_task"][t]["seeded_random"]:
                ax.text(t_i + off, p[t_i] * 1.3, "R", ha="center", fontsize=7, color="#8a6d1f", fontweight="bold")
    ax.set_yscale("log"), ax.set_xticks(x), ax.set_xticklabels(tasks, fontsize=6.5, rotation=45, ha="right")
    ax.set_ylabel("count"), ax.set_title("Size per task (R = seeded-random weights)")
    ax.legend(fontsize=6, frameon=False, ncol=2)
    for k, w in enumerate(("fable", "astra")):
        ax = fig.add_subplot(gs[1 + k])
        R = np.array([[np.nan if v is None else v for v in row] for row in suite[w]["filter_reuse"]["matrix"]], float)
        ax.imshow(R, cmap="Blues", vmin=0, vmax=1)
        ab = [t.replace("quality", "q").replace("severity", "sev").replace("all_in_one", "aio") for t in tasks]
        ax.set_xticks(x), ax.set_yticks(x), ax.set_xticklabels(ab, rotation=90, fontsize=6), ax.set_yticklabels(ab, fontsize=6)
        for i in range(len(tasks)):
            for j in range(len(tasks)):
                if not np.isnan(R[i, j]):
                    ax.text(j, i, f"{R[i, j]:.1f}", ha="center", va="center", fontsize=5)
        ax.set_title(f"{w}: kernels of row-task\nre-used in column-task", fontsize=8)
    ax = fig.add_subplot(gs[3])
    V = np.array(aio["fable"]["usage_matrix"])
    ax.imshow(V > 0, cmap="Greys", aspect="auto")
    ax.set_yticks(range(len(aio["fable"]["heads"]))), ax.set_yticklabels(aio["fable"]["heads"], fontsize=6)
    ax.set_xticks(range(V.shape[1])), ax.set_xticklabels(range(V.shape[1]), fontsize=5.5)
    ax.set_xlabel("trunk feature (16 hand-defined descriptors)", fontsize=7)
    ax.set_title("Fable all-in-one: which features\neach head reads", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig09_task_suite.png")
    plt.close(fig)
    captions["fig09_task_suite.png"] = ("open_torch suite: parameters and nonzeros per task (R = writer filled the weights with a seeded random generator); "
                                        "kernel re-use between tasks of the same writer; and the head-by-feature read-out pattern of Fable's all-in-one network.")

    # ---------------- Q7 fingerprints ----------------
    fpr = {}
    FP_GROUPS = {"Opus / TimeSformer-S": ("opus", ("fixed",)), "Opus / open": ("opus", ("open",)),
                 "Fable / open_torch": ("fable", ("torch",)), "Astra / open": ("astra", ("open",)), "Astra / open_torch": ("astra", ("torch",))}
    for w, (wr, fams) in FP_GROUPS.items():
        labs = [l for l, e in BY_LABEL.items() if e["writer"] == wr and e["family"] in fams]
        # one network per (family, task, design): drop identical later rounds by weight hash
        seen, uniq = set(), []
        for l in labs:
            h = hash(tuple((k, nets[l][1][k].tobytes()) for k in sorted(nets[l][1])))
            if h not in seen:
                seen.add(h)
                uniq.append(l)
        A = [anatomy[l] for l in uniq]
        temporal = Counter(temporal_use(BY_LABEL[l], nets[l][1], nets[l][2], filters[l]["kernels"]) for l in uniq)
        fcls = Counter()
        for l in uniq:
            fcls.update(filters[l]["classes"])
        norm_layers = Counter()
        for l in uniq:
            for k, v in anatomy[l]["module_types"].items():
                if "Norm" in k:
                    norm_layers[k] += v
        fpr[w] = dict(n_networks=len(uniq), networks=uniq,
                      params_median=float(np.median([a["params"] for a in A])), params_range=[int(min(a["params"] for a in A)), int(max(a["params"] for a in A))],
                      nnz_median=float(np.median([a["nnz"] for a in A])),
                      frac_nz_median=float(np.median([a["frac_nz"] for a in A])),
                      symbolic_frac_median=float(np.median([a["symbolic_frac"] for a in A])),
                      unique_values_median=float(np.median([a["n_unique_nz"] for a in A])),
                      top10_value_cover_median=float(np.median([a["top10_value_cover"] for a in A])),
                      tiny_frac_median=float(np.median([a["tiny_frac"] for a in A])),
                      active_weight_tensors_median=float(np.median([a["n_active_weight_tensors"] for a in A])),
                      norm_layers=dict(norm_layers), nets_with_norm=int(sum(a["n_norm_layers"] > 0 for a in A)),
                      temporal_use=dict(temporal), filter_classes=dict(fcls),
                      seeded_random_nets=[l for l in uniq if BY_LABEL[l]["family"] == "torch" and "randn" in (WR / BY_LABEL[l]["path"] / MODEL_PY).read_text()])
    write_json(out / "fingerprints.json", fpr, indent=1, newline=False)

    fig, ax = plt.subplots(figsize=(13, 4.0))
    ax.axis("off")
    rows_t = ["networks analysed (distinct)", "params (median, range)", "nonzero params (median)", "fraction nonzero (median)",
              "distinct nonzero values (median)", "top-10 values cover (median)", "simple-fraction share (median)",
              "nonzeros with |w| < 1e-6 (median)",
              "active weight tensors (median)", "nets with a norm layer", "time / motion use", "seeded-random weight files"]

    def fmt(w):
        f = fpr[w]
        abbrev = {"temporal attention (motion)": "temp. attention", "temporal-difference filters": "temporal-diff filters",
                  "zero-sum frame mixing (motion)": "zero-sum frame mix", "3-D kernels varying in time": "3-D time-varying",
                  "temporal smoothing / pooling only": "smooth/pool only", "frame averaging / pooling only": "frame mean only", "none": "none"}
        tu = "\n".join(f"{abbrev.get(k, k)} x{v}" for k, v in f["temporal_use"].items())
        return [str(f["n_networks"]), f"{f['params_median']:.3g} ({f['params_range'][0]:.2g}-{f['params_range'][1]:.2g})", f"{f['nnz_median']:.3g}",
                f"{f['frac_nz_median']:.3g}", f"{f['unique_values_median']:.0f}", f"{f['top10_value_cover_median']:.0%}",
                f"{f['symbolic_frac_median']:.0%}", f"{f['tiny_frac_median']:.0%}", f"{f['active_weight_tensors_median']:.0f}", f"{f['nets_with_norm']}/{f['n_networks']}",
                tu, str(len(f["seeded_random_nets"]))]
    cell = list(zip(*[fmt(w) for w in fpr]))
    tb = ax.table(cellText=[list(c) for c in cell], rowLabels=rows_t, colLabels=list(fpr), loc="center", cellLoc="left")
    tb.auto_set_font_size(False)
    tb.set_fontsize(6.5)
    tb.scale(1, 1.25)
    for (r, c), cl in tb.get_celld().items():
        if r == 0:
            cl.set_facecolor("#eeeeee")
        if r == rows_t.index("time / motion use") + 1:
            cl.set_height(cl.get_height() * 3.2)
    fig.tight_layout()
    fig.savefig(out / "fig10_writer_fingerprints.png")
    plt.close(fig)
    captions["fig10_writer_fingerprints.png"] = "Per-writer fingerprint over all distinct networks each writer produced (identical carried-over rounds counted once)."

    write_json(out / "captions.json", captions, indent=1, newline=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
