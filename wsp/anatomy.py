"""Data-free anatomy of weight tensors: how a network's numbers are written, independent of what it was written for.

Value structure (sparsity, distinct values, "symbolic" values p/q), spectra and duplicate rows, a classifier for
small pixel-facing kernels, bank symmetry, kernel reuse between networks, and per-tensor change between two versions.
Used by scripts/analyse_written_weights.py; everything here takes arrays and returns plain numbers or dicts."""
import hashlib
from collections import Counter, defaultdict

import numpy as np
import torch.nn as nn


_DENOMS = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 20, 25, 32, 50, 64, 100, 128, 256, 512, 1000, 1024, 2048], float)


def symbolic_mask(v: np.ndarray) -> np.ndarray:
    """True where v (nonzero) equals p/q for an integer |p| <= 1000 and a small/power-of-two denominator q."""
    v = np.asarray(v, np.float64).ravel()
    if v.size > 1_000_000:  # large random tensors: a seeded subsample is enough for a fraction
        v = np.random.default_rng(0).choice(v, 1_000_000, replace=False)
    out = np.zeros(v.size, bool)
    for q in _DENOMS:
        p = v * q
        r = np.round(p)
        out |= (np.abs(p - r) <= 2e-6 * np.maximum(1.0, np.abs(p))) & (np.abs(r) <= 1000) & (r != 0)
    return out


def svd_stats(W: np.ndarray) -> dict | None:
    M = W.reshape(W.shape[0], -1)
    if min(M.shape) < 2 or M.size > 6e6:
        return None
    s = np.linalg.svd(M, compute_uv=False)
    if s[0] <= 0:
        return dict(min_dim=int(min(M.shape)), num_rank=0, eff_rank=0.0, stable_rank=0.0, sv=[])
    p = s / s.sum()
    p = p[p > 0]
    return dict(
        min_dim=int(min(M.shape)),
        num_rank=int((s > 1e-6 * s[0]).sum()),
        eff_rank=float(np.exp(-(p * np.log(p)).sum())),
        stable_rank=float((s ** 2).sum() / s[0] ** 2),
        sv=(s / s[0]).astype(np.float32).tolist(),
    )


def dup_row_fraction(W: np.ndarray) -> float | None:
    """Fraction of nonzero rows that are (anti)parallel (|cos| > 0.999) to another row: copies, negations, rescalings."""
    M = W.reshape(W.shape[0], -1)
    nz = np.linalg.norm(M, axis=1) > 0
    M = M[nz]
    if M.shape[0] < 2 or M.shape[0] > 4096:
        return None
    U = M / np.linalg.norm(M, axis=1, keepdims=True)
    C = np.abs(U @ U.T)
    np.fill_diagonal(C, 0)
    return float((C.max(1) > 0.999).mean())


def tensor_stats(name: str, a: np.ndarray, do_svd: bool) -> dict:
    nzv = a[a != 0]
    st = dict(name=name, shape=list(a.shape), size=int(a.size), nnz=int(nzv.size), frac_nz=float(nzv.size / max(a.size, 1)))
    if nzv.size:
        vals, counts = np.unique(np.round(nzv, 6), return_counts=True)
        st.update(n_unique=int(vals.size), unique_per_nz=float(vals.size / nzv.size), mode_frac=float(counts.max() / nzv.size),
                  symbolic_frac=float(symbolic_mask(nzv).mean()), absmax=float(np.abs(nzv).max()), rms=float(np.sqrt((a ** 2).mean())))
    if do_svd and a.ndim >= 2 and nzv.size:
        sv = svd_stats(a)
        if sv:
            st["svd"] = sv
        dr = dup_row_fraction(a)
        if dr is not None:
            st["dup_row_frac"] = dr
    return st


def net_anatomy(sd: dict[str, np.ndarray], mods: dict[str, nn.Module]) -> dict:
    allv = np.concatenate([a.ravel() for a in sd.values()])
    nzv = allv[allv != 0]
    tensors = [tensor_stats(k, a, do_svd=True) for k, a in sd.items()]
    vals, counts = np.unique(np.round(nzv, 6), return_counts=True) if nzv.size else (np.array([]), np.array([]))
    order = np.sort(counts)[::-1]
    cover = np.cumsum(order) / max(order.sum(), 1)
    weight_mats = [t for t in tensors if len(t["shape"]) >= 2]
    active_mats = [t for t in weight_mats if t["nnz"] > 0]
    mod_types = Counter(type(m).__name__ for m in mods.values())
    n_norm = sum(v for k, v in mod_types.items() if "Norm" in k)
    return dict(
        params=int(allv.size), nnz=int(nzv.size), frac_nz=float(nzv.size / max(allv.size, 1)),
        n_unique_nz=int(vals.size), unique_per_nz=float(vals.size / max(nzv.size, 1)),
        symbolic_frac=float(symbolic_mask(nzv).mean()) if nzv.size else 0.0,
        tiny_frac=float((np.abs(nzv) < 1e-6).mean()) if nzv.size else 0.0,  # nonzeros below 1e-6 (untruncated analytic tails)
        top10_value_cover=float(cover[min(9, len(cover) - 1)]) if len(cover) else 0.0,
        n_weight_tensors=len(weight_mats), n_active_weight_tensors=len(active_mats),
        n_norm_layers=int(n_norm), module_types=dict(mod_types),
        rank_frequency=cover[:2000].astype(np.float32).tolist(),
        tensors=tensors,
    )


def kernel_key(k) -> str:
    """Scale-free identity of a kernel (for de-duplicating copies across rounds and tasks)."""
    a = np.asarray(k, np.float64)
    a = np.round(a / max(np.abs(a).max(), 1e-30), 3) + 0.0
    return f"{a.shape}:" + hashlib.sha1(a.tobytes()).hexdigest()[:12]


def _rot180(a):
    return a[::-1, ::-1]


def classify_kernel(k: np.ndarray) -> dict:
    k = np.asarray(k, np.float64)
    if k.ndim == 2:
        k = k[None]
    E = (k ** 2).sum()
    if E == 0:
        return dict(cls=None)
    kt, kh, kw = k.shape
    # temporal difference = kernel is (nearly) zero-sum along time: ||sum_t k||^2 / (kt ||k||^2) is 1 for a kernel that is
    # constant in time, 1/kt for a single-frame impulse, and 0 for a pure temporal derivative.
    zsum = float((k.sum(0) ** 2).sum() / (kt * E)) if kt > 1 else 1.0
    f_t = float(((k - k.mean(0, keepdims=True)) ** 2).sum() / E) if kt > 1 else 0.0
    is_tdiff = kt > 1 and zsum < 0.15
    s = (k - k.mean(0, keepdims=True))[np.argmax(((k - k.mean(0, keepdims=True)) ** 2).sum((1, 2)))] if is_tdiff else k.sum(0)
    Es = (s ** 2).sum() or 1.0
    dc = s.mean()
    f_dc = float(dc ** 2 * s.size / Es)
    z = s - dc
    odd = (z - _rot180(z)) / 2
    even = z - odd
    f_odd, f_even = float((odd ** 2).sum() / Es), float((even ** 2).sum() / Es)
    P = np.abs(np.fft.fftshift(np.fft.fft2(z))) ** 2
    fy, fx = np.meshgrid(np.fft.fftshift(np.fft.fftfreq(kh)), np.fft.fftshift(np.fft.fftfreq(kw)), indexing="ij")
    ang = np.arctan2(fy, fx)
    rad = np.hypot(fy, fx)
    Pm = P * (rad > 0)
    orient = float(np.abs((Pm * np.exp(2j * ang)).sum()) / max(Pm.sum(), 1e-12))
    full = np.abs(np.fft.fft2(s)) ** 2
    rf = np.hypot(*np.meshgrid(np.fft.fftfreq(kh), np.fft.fftfreq(kw), indexing="ij"))
    lowfreq = float(full[rf <= 0.125].sum() / max(full.sum(), 1e-12))
    flips = [s[:, ::-1], s[::-1, :], _rot180(s)] + ([s.T] if kh == kw else [])
    sym = max(abs(float(np.corrcoef(s.ravel(), f.ravel())[0, 1])) if s.std() > 0 else 0.0 for f in flips)
    nnz = int((np.abs(k) > 0).sum())
    Pk = np.sort((np.abs(np.fft.fftn(k)) ** 2).ravel())[::-1]
    conc = float(Pk[:max(2, int(np.ceil(0.1 * Pk.size)))].sum() / max(Pk.sum(), 1e-12))  # white noise: ~0.33 (95th pct ~0.41)
    if max(kh, kw) >= 20:
        cls = "large (>=20 px) template"
    elif not is_tdiff and (s ** 2).max() > 0.9 * Es:
        cls = "delta / identity"
    elif conc < 0.45 and nnz > 0.9 * k.size:
        cls = "unstructured / noise"
    elif is_tdiff:
        cls = "temporal difference"
    elif f_dc > 0.5:
        cls = "DC / mean"
    elif f_odd > 0.5:
        cls = "gradient / edge"
    elif f_even > 0.5:
        cls = "oriented ridge / bar" if orient > 0.3 else "DoG / blob"
    else:
        cls = "unstructured / noise"
    return dict(cls=cls, f_temporal=f_t, time_zero_sum=zsum, f_dc=f_dc, f_odd=f_odd, f_even=f_even, orient=orient, lowfreq=lowfreq,
                mirror_sym=sym, nnz=nnz, size=[kt, kh, kw], concentration=conc)


def bank_pairing(kernels: list[np.ndarray]) -> float | None:
    """Fraction of kernels with a negated or mirrored/rotated twin in the same bank (|corr| > 0.99)."""
    ks = [np.asarray(k, np.float64).mean(0) if np.asarray(k).ndim == 3 else np.asarray(k, np.float64) for k in kernels]
    ks = [k for k in ks if k.std() > 0]
    if len(ks) < 2 or len(ks) > 600:
        return None
    shapes = Counter(k.shape for k in ks)
    hit = 0
    for i, a in enumerate(ks):
        variants = [a, a[:, ::-1], a[::-1, :], _rot180(a)] + ([a.T, np.rot90(a)] if a.shape[0] == a.shape[1] else [])
        found = False
        for j, b in enumerate(ks):
            if j == i or b.shape != a.shape:
                continue
            for v in variants:
                if v.shape == b.shape and abs(np.corrcoef(v.ravel(), b.ravel())[0, 1]) > 0.99:
                    found = True
                    break
            if found:
                break
        hit += found
    return hit / len(ks) if shapes else None


def block_mean(a: np.ndarray, g: int) -> np.ndarray:
    s = a.shape[0] // g
    return a[: g * s, : g * s].reshape(g, s, g, s).mean((1, 3))


def tensor_group(name: str) -> str:
    if name.startswith("heads."):
        return "head"
    if name.startswith(("patch_embed", "pos_")):
        return "embed"
    if name.startswith("blocks."):
        return "block" + name.split(".")[1]
    return "other"


def diff_nets(a: dict, b: dict, head_rows: int | None = None) -> dict:
    rows = []
    tot = defaultdict(float)
    for k in sorted(set(a) & set(b)):
        x, y = a[k], b[k]
        if x.shape != y.shape:
            if head_rows and k.startswith("heads.") and x.shape[1:] == y.shape[1:]:
                n = min(x.shape[0], y.shape[0])
                x, y = x[:n], y[:n]
            else:
                continue
        d = float(np.linalg.norm(y - x))
        if d == 0 and not ((x != 0).any() or (y != 0).any()):
            continue
        nx = float(np.linalg.norm(x))
        sx, sy = x != 0, y != 0
        jac = float((sx & sy).sum() / max((sx | sy).sum(), 1))
        rows.append(dict(tensor=k, group=tensor_group(k), rel_l2=d / max(nx, 1e-12) if nx > 0 else (float("inf") if d > 0 else 0.0),
                         abs_l2=d, support_jaccard=jac, nnz_before=int(sx.sum()), nnz_after=int(sy.sum())))
        tot[tensor_group(k)] += d ** 2
    allsq = sum(tot.values())
    changed = [r for r in rows if r["abs_l2"] > 0]
    return dict(tensors=rows, n_changed=len(changed), changed=[r["tensor"] for r in changed],
                change_share_by_group={g: v / allsq for g, v in tot.items()} if allsq > 0 else {},
                head_only=bool(changed) and all(r["group"] == "head" for r in changed),
                identical=allsq == 0)


def _pad_to(a: np.ndarray, s: int) -> np.ndarray:
    out = np.zeros((s, s))
    h, w = a.shape
    if h > s or w > s:
        a = a[(h - min(h, s)) // 2:(h - min(h, s)) // 2 + min(h, s), (w - min(w, s)) // 2:(w - min(w, s)) // 2 + min(w, s)]
        h, w = a.shape
    out[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = a
    return out


def reuse_fraction(fa: list[np.ndarray], fb: list[np.ndarray], thr: float = 0.98) -> float | None:
    """Fraction of kernels in A that have a same-shape-after-padding near copy (|r| > thr, up to sign/scale) in B."""
    A = [np.asarray(k).mean(0) for k in fa if max(np.asarray(k).shape[-2:]) < 20]
    B = [np.asarray(k).mean(0) for k in fb if max(np.asarray(k).shape[-2:]) < 20]
    if not A or not B:
        return None
    hit = 0
    for a in A:
        ok = False
        for b in B:
            s = max(a.shape[0], b.shape[0])
            x, y = _pad_to(a, s).ravel(), _pad_to(b, s).ravel()
            if x.std() > 0 and y.std() > 0 and abs(np.corrcoef(x, y)[0, 1]) > thr:
                ok = True
                break
            if x.std() == 0 and y.std() == 0 and np.allclose(x / max(abs(x).max(), 1e-12), y / max(abs(y).max(), 1e-12)):
                ok = True
                break
        hit += ok
    return hit / len(A)
