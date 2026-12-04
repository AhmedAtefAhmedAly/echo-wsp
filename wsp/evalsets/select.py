"""Pure selection and labelling rules for evaluation sets."""
from collections.abc import Callable

import numpy as np
import pandas as pd


def worst_label_per_clip(df: pd.DataFrame, scale: list[str]) -> tuple[pd.DataFrame, int]:
    """Collapse duplicate clip_id rows to one row carrying the worst (highest-index) label on `scale`."""
    if df.empty:
        return df.copy(), 0
    rank = {lbl: i for i, lbl in enumerate(scale)}
    unknown = set(df["label"].unique()) - set(rank)
    if unknown:
        raise ValueError(f"unknown labels not in scale {scale}: {sorted(unknown)}")
    work = df.copy()
    work["_rank"] = work["label"].map(rank)
    conflicts = int((work.groupby("clip_id")["label"].nunique() > 1).sum())
    # Sort by clip_id then descending rank so first row per clip_id has the worst label.
    work = work.sort_values(["clip_id", "_rank"], ascending=[True, False], kind="mergesort")
    dedup = work.drop_duplicates(subset=["clip_id"], keep="first").drop(columns=["_rank"]).reset_index(drop=True)
    return dedup, conflicts


def one_clip_per_view_per_study(
    df: pd.DataFrame,
    views: list[str],
    n_studies: int,
    seed: int,
    eligible: Callable[[pd.Series], bool],
) -> pd.DataFrame:
    """Pick up to `n_studies` studies that each have >=1 eligible clip for every view in `views`."""
    if df.empty or n_studies <= 0:
        return df.iloc[0:0].copy()
    view_set = set(views)
    sub = df[df["label"].isin(view_set)].copy()
    if sub.empty:
        return df.iloc[0:0].copy()
    study_views = sub.groupby("study_id")["label"].nunique()
    cand_studies = sorted(study_views[study_views == len(view_set)].index.tolist())
    rng = np.random.default_rng(seed)
    rng.shuffle(cand_studies)

    grouped = {sid: g for sid, g in sub.groupby("study_id", sort=False)}
    picked_rows = []
    studies_kept = 0
    for sid in cand_studies:
        if studies_kept >= n_studies:
            break
        sg = grouped[sid]
        chosen_for_study = []
        ok = True
        for v in views:
            vg = sg[sg["label"] == v].sort_values("clip_id", kind="mergesort")
            idxs = np.arange(len(vg))
            rng.shuffle(idxs)
            found = None
            for idx in idxs:
                row = vg.iloc[int(idx)]
                if eligible(row):
                    found = row
                    break
            if found is None:
                ok = False
                break
            chosen_for_study.append(found)
        if ok:
            picked_rows.extend(chosen_for_study)
            studies_kept += 1

    if not picked_rows:
        return df.iloc[0:0].copy()
    return pd.DataFrame(picked_rows).reset_index(drop=True)


def cap_per_class(df: pd.DataFrame, classes: list[str], per_class: int, seed: int) -> pd.DataFrame:
    """Keep rows in `classes` and sample min(per_class, smallest class count) per class, seeded."""
    sub = df[df["label"].isin(classes)].copy()
    if sub.empty:
        return sub
    counts = [int((sub["label"] == c).sum()) for c in classes]
    cap = min(per_class, min(counts)) if counts else 0
    if cap == 0:
        return sub.iloc[0:0].copy()
    rng = np.random.default_rng(seed)
    parts = []
    for c in classes:
        cg = sub[sub["label"] == c].sort_values("clip_id", kind="mergesort")
        idxs = rng.choice(len(cg), size=cap, replace=False)
        parts.append(cg.iloc[sorted(idxs)])
    return pd.concat(parts, ignore_index=True)


def binary_labels(labels: pd.Series, names: list[str], positive: list[str]) -> pd.Series:
    """Map labels to names[1] if in `positive`, else names[0]."""
    pos = set(positive)
    return labels.map(lambda x: names[1] if x in pos else names[0])
