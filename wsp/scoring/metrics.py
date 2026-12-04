"""Pure classification metrics, binary metrics, and grouped bootstrap CIs."""
from collections.abc import Callable, Sequence

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

OUTSIDE_COL = "__outside__"


def classification_metrics(y_true: Sequence[str], y_pred: Sequence[str], classes: list[str]) -> dict:
    yt = np.asarray(y_true, dtype=object)
    yp = np.asarray(y_pred, dtype=object)
    n = int(len(yt))
    if n == 0:
        raise ValueError("cannot compute metrics on empty arrays")
    cls_set = set(classes)
    acc = float(np.mean(yt == yp))
    recall: dict[str, float] = {}
    for c in classes:
        mask = yt == c
        if np.any(mask):
            recall[c] = float(np.mean(yp[mask] == c))
    bal_acc = float(np.mean(list(recall.values()))) if recall else float("nan")
    macro_f1 = float(f1_score(yt, yp, labels=classes, average="macro", zero_division=0))

    cols = list(classes) + [OUTSIDE_COL]
    confusion = {tc: {pc: 0 for pc in cols} for tc in classes}
    outside: dict[str, int] = {}
    for t, p in zip(yt, yp):
        if p in cls_set:
            if t in confusion:
                confusion[t][p] += 1
        else:
            outside[str(p)] = outside.get(str(p), 0) + 1
            if t in confusion:
                confusion[t][OUTSIDE_COL] += 1

    return {
        "n": n,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "recall": recall,
        "confusion": confusion,
        "pred_outside_classes": outside,
    }


def binary_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    names: list[str],
    prob_pos: np.ndarray | None = None,
) -> dict:
    neg, pos = names[0], names[1]
    yt = np.asarray(y_true, dtype=object)
    yp = np.asarray(y_pred, dtype=object)
    pos_mask = yt == pos
    neg_mask = yt == neg
    sens = float(np.mean(yp[pos_mask] == pos)) if np.any(pos_mask) else float("nan")
    spec = float(np.mean(yp[neg_mask] == neg)) if np.any(neg_mask) else float("nan")
    out: dict[str, float] = {"sensitivity": sens, "specificity": spec}
    if prob_pos is not None:
        if np.any(pos_mask) and np.any(neg_mask):
            out["auroc"] = float(roc_auc_score((yt == pos).astype(int), np.asarray(prob_pos, dtype=float)))
        else:
            out["auroc"] = float("nan")
    return out


def bootstrap_ci(
    metric_fn: Callable,
    y_true: Sequence[str],
    y_pred: Sequence[str],
    groups: Sequence[str],
    n: int,
    seed: int,
    probs: np.ndarray | None = None,
) -> dict[str, list[float]]:
    """Group-level bootstrap 95% CIs. Resamples unique groups with replacement."""
    yt = np.asarray(y_true, dtype=object)
    yp = np.asarray(y_pred, dtype=object)
    gr = np.asarray(groups, dtype=object)
    pr = np.asarray(probs, dtype=float) if probs is not None else None

    unique_groups = sorted(set(gr.tolist()))
    group_indices = [np.flatnonzero(gr == g) for g in unique_groups]
    k = len(group_indices)
    rng = np.random.default_rng(seed)

    samples: dict[str, list[float]] = {}
    for _ in range(n):
        chosen = rng.integers(0, k, size=k)
        idx = np.concatenate([group_indices[i] for i in chosen])
        res = metric_fn(yt[idx], yp[idx]) if pr is None else metric_fn(yt[idx], yp[idx], pr[idx])
        for mk, mv in res.items():
            if isinstance(mv, (int, float, np.floating, np.integer)):
                samples.setdefault(mk, []).append(float(mv))

    ci: dict[str, list[float]] = {}
    for mk, vals in samples.items():
        arr = np.asarray(vals, dtype=float)
        arr = arr[~np.isnan(arr)]
        if len(arr) > 0:
            lo, hi = np.percentile(arr, [2.5, 97.5])
            ci[mk] = [float(lo), float(hi)]
        else:
            ci[mk] = [float("nan"), float("nan")]
    return ci
