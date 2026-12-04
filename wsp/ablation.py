"""Weight ablations and weight-only measurements on a torch module's parameters (configs/ablations.yaml).

Every op takes the module's state dict (name -> tensor, edited in place) and its op spec, and returns a small
record of what it changed. Nothing here knows about data, embedding or probes."""
import re

import numpy as np
import torch

SEED = 0


def _matching(sd, pattern):
    rx = re.compile(pattern)
    names = [k for k in sd if rx.search(k)]
    if not names:
        raise KeyError(f"no parameter matches {pattern!r}")
    return names


def _key_view(t, spec):
    """(heads, head_dim) view of the key bias inside tensor t (a slice of a fused qkv bias, or the whole k bias)."""
    lo, hi = spec.get("slice", [0, t.shape[0]])
    return t[lo:hi].view(spec["heads"], -1)


# ---- ops -------------------------------------------------------------------------------------------------------

def op_key_bias(sd, spec, ancestor=None):
    rng = np.random.default_rng(SEED)
    done = []
    for name in _matching(sd, spec["params"]):
        kb = _key_view(sd[name], spec)
        before = kb.clone()
        mode = spec["mode"]
        if mode == "zero":
            kb.zero_()
        elif mode == "zero_dims":
            lo, hi = spec["dims"]
            kb[:, lo:hi] = 0
        elif mode == "head_const":
            kb.copy_(kb.mean(1, keepdim=True).expand_as(kb))
        elif mode == "cross_head_mean":
            kb.copy_(kb.mean(0, keepdim=True).expand_as(kb))
        elif mode == "shuffle_heads":
            perm = rng.permutation(kb.shape[0])
            while (perm == np.arange(len(perm))).any():      # a derangement: every head moves
                perm = rng.permutation(kb.shape[0])
            kb.copy_(before[torch.as_tensor(perm)])
        else:
            raise ValueError(f"unknown key_bias mode {mode!r}")
        done.append({"param": name, "rel_change": float((kb - before).norm() / before.norm().clamp_min(1e-30))})
    return done


def op_revert(sd, spec, ancestor):
    if ancestor is None:
        raise ValueError("revert needs the model's ancestor checkpoint")
    names = [k for k in sd if any(k.startswith(p) for p in spec["prefixes"])]
    if not names:
        raise KeyError(f"no parameter under {spec['prefixes']}")
    for k in names:
        if k not in ancestor or ancestor[k].shape != sd[k].shape:
            raise KeyError(f"ancestor has no tensor {k} of shape {tuple(sd[k].shape)}")
        sd[k].copy_(ancestor[k].to(sd[k].dtype))
    return [{"params_reverted": len(names), "numel": int(sum(sd[k].numel() for k in names))}]


def op_copy(sd, spec, ancestor=None):
    done = []
    for dst, src in spec["map"].items():
        names = [k for k in sd if dst in k]
        if not names:
            raise KeyError(f"no parameter contains {dst!r}")
        for k in names:
            s = k.replace(dst, src)
            done.append({"param": k, "from": s,
                         "rel_change": float((sd[k] - sd[s]).norm() / sd[k].norm().clamp_min(1e-30))})
            sd[k].copy_(sd[s])
    return done


def op_zero(sd, spec, ancestor=None):
    names = _matching(sd, spec["params"])
    for k in names:
        sd[k].zero_()
    return [{"params_zeroed": names}]


def _tail_drop_rank(s, frac=0.1):
    n = len(s)
    lo = int(n * (1 - frac))
    r = np.log(s[lo - 1:-1] / np.maximum(s[lo:], 1e-30))
    return lo + int(r.argmax())                 # keep this many singular values


def op_low_rank(sd, spec, ancestor=None):
    done = []
    for k in _matching(sd, spec["params"]):
        w = sd[k]
        m = w.reshape(w.shape[0], -1).double()
        u, s, vh = torch.linalg.svd(m, full_matrices=False)
        r = _tail_drop_rank(s.numpy()) if spec["rank"] == "tail_drop" else int(spec["rank"])
        r = min(r, len(s))
        approx = (u[:, :r] * s[:r]) @ vh[:r]
        energy = float((s[:r] ** 2).sum() / (s ** 2).sum())
        done.append({"param": k, "shape": list(w.shape), "rank": r, "full_rank": len(s), "energy_kept": energy,
                     "rel_change": float((approx - m).norm() / m.norm())})
        w.copy_(approx.reshape(w.shape).to(w.dtype))
    return done


OPS = {"key_bias": op_key_bias, "revert": op_revert, "copy": op_copy, "zero": op_zero, "low_rank": op_low_rank}


def apply_variant(sd, ops, ancestor=None):
    """Apply a variant's ops in order to state dict `sd` (in place). Returns one record per op."""
    return [{"op": o["op"], "changes": OPS[o["op"]](sd, o, ancestor)} for o in ops]


# ---- weight-only measurements ----------------------------------------------------------------------------------

def _block(name):
    m = re.search(r"(?:blocks|layer)\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def stat_key_bias(sd, spec, ancestor=None):
    rows = []
    for name in _matching(sd, spec["params"]):
        kb = _key_view(sd[name], spec).double()
        row = {"block": _block(name), "std": float(kb.std()), "norm": float(kb.norm()),
               "head_norm_mean": float(kb.norm(dim=1).mean()),
               "cross_head_std": float(kb.std(0).mean())}
        if "rotated_dims" in spec:
            r = spec["rotated_dims"]
            row["rotated_norm"] = float(kb[:, :r].norm())
            row["unrotated_norm"] = float(kb[:, r:].norm())
        rows.append(row)
    return rows


def stat_rel_change(sd, spec, ancestor):
    """||W - W_anc|| / ||W_anc|| per group and per block (all of a group's parameters concatenated)."""
    if ancestor is None:
        raise ValueError("rel_change needs the model's ancestor checkpoint")

    def rel(names):
        num = sum(float((sd[k].double() - ancestor[k].double()).norm() ** 2) for k in names)
        den = sum(float(ancestor[k].double().norm() ** 2) for k in names)
        corr = np.corrcoef(torch.cat([sd[k].flatten().double() for k in names]).numpy(),
                           torch.cat([ancestor[k].flatten().double() for k in names]).numpy())[0, 1]
        identical = all(torch.equal(sd[k], ancestor[k].to(sd[k].dtype)) for k in names)
        return {"rel_change": (num / den) ** 0.5, "corr": float(corr), "bit_identical": identical,
                "n_params": len(names)}

    groups = {g: rel([k for k in sd if any(k.startswith(p) for p in prefixes)])
              for g, prefixes in spec["groups"].items()}
    blocks = sorted({_block(k) for k in sd if k.startswith("blocks.")})
    per_block = {str(b): rel([k for k in sd if k.startswith(f"blocks.{b}.")]) for b in blocks}
    return {"groups": groups, "blocks": per_block}


def stat_pair_corr(sd, spec, ancestor=None):
    rows = []
    for dst, src in spec["map"].items():
        for k in [k for k in sd if k.endswith(dst)]:
            s = k[: -len(dst)] + src
            a, b = sd[k].flatten().double().numpy(), sd[s].flatten().double().numpy()
            rows.append({"block": _block(k), "param": dst, "corr": float(np.corrcoef(a, b)[0, 1]),
                         "rel_diff": float(np.linalg.norm(a - b) / np.linalg.norm(b))})
    return rows


def stat_sv_drop(sd, spec, ancestor=None):
    """Per matrix: where the steepest drop between consecutive singular values is, and how steep."""
    rows = []
    for k in _matching(sd, spec["params"]):
        w = sd[k]
        if w.ndim < 2:
            continue
        m = w.reshape(w.shape[0], -1).double()
        if min(m.shape) < spec.get("min_dim", 0):
            continue
        s = torch.linalg.svdvals(m).numpy()
        r = np.log(s[:-1] / np.maximum(s[1:], 1e-30))
        i = int(r.argmax())
        rows.append({"param": k, "shape": list(w.shape), "full_rank": int(len(s)), "steepest_drop_after": i + 1,
                     "drop_ratio": float(np.exp(r[i])), "tail_drop_rank": _tail_drop_rank(s),
                     "s_at_512_over_s0": float(s[min(511, len(s) - 1)] / s[0])})
    return rows


STATS = {"key_bias": stat_key_bias, "rel_change": stat_rel_change, "pair_corr": stat_pair_corr,
         "sv_drop": stat_sv_drop}


def weight_stats(sd, specs, ancestor=None):
    return {s["kind"]: STATS[s["kind"]](sd, s, ancestor) for s in specs}
