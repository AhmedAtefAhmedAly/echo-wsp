"""What each probe is trained and tested on.

Tasks come from the eval set's own entry in configs/eval_sets.yaml (its classes, binary names, new_class), so a
probe answers exactly the question its frozen test set is scored on. Training pools use the same source and the
same filters as the test set, on other splits, capped per class, and never share a study with the test set."""
from dataclasses import dataclass

import pandas as pd

from wsp.evalsets.build import build_set
from wsp.evalsets.manifest import MANIFEST_COLUMNS, read_manifest
from wsp.evalsets.sources import read_source
from wsp.paths import EVAL_SETS, PROBE_SETS

EMBED_COLUMNS = ["clip_id", "study_id", "path"]


@dataclass(frozen=True)
class Task:
    set_name: str
    task: str                 # "multi" or "binary", as wsp.scoring.score expects
    classes: tuple[str, ...]
    subset: str | None        # manifest subset the task is scored on (None: all rows)

    @property
    def label_col(self):
        return "label_multi" if self.task == "multi" else "label_binary"

    @property
    def name(self):
        return f"{self.set_name}_{self.task}" + (f"_sub{self.subset}" if self.subset else "")


def tasks(set_name, eval_cfg):
    entry = eval_cfg["sets"][set_name]
    out = []
    if "classes" in entry:
        if "new_class" in entry:     # as in the write experiment: the base classes, then all with the new one
            out.append(Task(set_name, "multi", tuple(entry["classes"]), "5"))
            out.append(Task(set_name, "multi", tuple(entry["classes"]) + (entry["new_class"],), None))
        else:
            out.append(Task(set_name, "multi", tuple(entry["classes"]), None))
    binary = entry.get("binary") or entry.get("binary_only")
    if binary:
        out.append(Task(set_name, "binary", tuple(binary["names"]), None))
    return out


def cap_each_class(df, label_col, cap, seed):
    """At most `cap` rows of each label, sampled with a fixed seed (unlike cap_per_class, classes are not
    equalised to the smallest one)."""
    parts = [g.sample(n=min(cap, len(g)), random_state=seed) if len(g) > cap else g
             for _, g in df.sort_values("clip_id", kind="mergesort").groupby(label_col, sort=True)]
    return pd.concat(parts).sort_values("clip_id", kind="mergesort").reset_index(drop=True) if parts else df


def _split_rows(set_name, split, eval_cfg):
    """All clips of `split` that pass the test set's filters, labelled like its manifest."""
    entry = eval_cfg["sets"][set_name]
    if entry["kind"] == "all":                         # same builder as the test set, on another split
        manifest, _ = build_set(set_name, {**eval_cfg, "sets": {set_name: {**entry, "split": split}}})
        return manifest
    # View sets: the test builders sample one clip per view per study (or equal classes); a pool keeps every clip.
    src = read_source(entry["source"], eval_cfg["sources"][entry["source"]])
    df = src[src["split"] == split]
    if "extra_equals" in entry:
        df = df[df["extra"] == entry["extra_equals"]]
    classes = list(entry["classes"]) + ([entry["new_class"]] if "new_class" in entry else [])
    df = df[df["label"].isin(classes)]
    out = df.assign(label_multi=df["label"], label_binary="", subset="", n_frames="")
    return out[MANIFEST_COLUMNS].fillna("").astype(str).reset_index(drop=True)


def build_pool(set_name, split_cfg, eval_cfg, pool_cfg, seed):
    """Labelled train/val pool for one set, with a `split` column ('train' or 'val')."""
    test, _ = read_manifest(set_name, out_dir=EVAL_SETS)
    test_studies = set(test["study_id"])
    cap_col = "label_multi" if "classes" in eval_cfg["sets"][set_name] else "label_binary"
    parts = []
    for role, cap in (("train", pool_cfg["train_per_class"]), ("val", pool_cfg["val_per_class"])):
        rows = _split_rows(set_name, split_cfg[role], eval_cfg)
        rows = rows[~rows["study_id"].isin(test_studies) & (rows["path"] != "")]
        parts.append(cap_each_class(rows, cap_col, cap, seed).assign(split=role))
    pool = pd.concat(parts, ignore_index=True)
    overlap = set(pool.loc[pool["split"] == "train", "study_id"]) & set(pool.loc[pool["split"] == "val", "study_id"])
    if overlap:
        raise ValueError(f"{set_name}: {len(overlap)} studies are in both the train and val pools")
    return pool


def pool_path(set_name):
    return PROBE_SETS / f"{set_name}.csv"


def embed_manifest_path(cohort):
    return PROBE_SETS / f"embed_{cohort}.csv"


def read_pool(set_name):
    return pd.read_csv(pool_path(set_name), dtype=str, keep_default_na=False)


def embed_manifest(frames):
    """Union of clips to embed; one clip id must name one file."""
    df = pd.concat([f[EMBED_COLUMNS] for f in frames]).drop_duplicates()
    clash = df["clip_id"].duplicated(keep=False)
    if clash.any():
        raise ValueError(f"clip ids with more than one path or study: {df.loc[clash, 'clip_id'].unique()[:5]}")
    return df.sort_values("clip_id", kind="mergesort").reset_index(drop=True)
