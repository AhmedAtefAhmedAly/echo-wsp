#!/usr/bin/env python3
"""Question 2 table: every add-A5C edit, blind (configs/write_exp.yaml) and with access (configs/edit_session.yaml).

Per edit: six-view accuracy on the private view set, A5C recall / precision / clips called A5C, accuracy on the
clips of the five original views, and where the edit changed the network (fraction of each module group changed
relative to the five-view weights it started from). Reads saved files only; writes results/edit_sessions.csv:
    python scripts/summarise_edit_sessions.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from wsp import edit_session, runs
from wsp.paths import RESULTS, ROOT, WEIGHTS_NPZ, WRITE_RUNS
from wsp.weight_diff import compute_weight_diff

NEW = "A5C"
# The blind edits of the first write-up (write_runs/exp1_views/edit/), their base network and score folder.
BLIND = [("A", "exp1_views/edit/views_6_opus_20261125T103812Z_1304c8/round1", "opus_exp1_v6_edit_r1_priv"),
         ("B", "exp1_views/edit/views_6_opus_20261125T111558Z_f33a71/round0", "opus_v2_exp1_v6_edit_priv")]


def clip_metrics(per_clip: Path) -> dict:
    d = pd.read_csv(per_clip)
    new, called = d["label"] == NEW, d["pred"] == NEW
    old = ~new
    return {"n": len(d), "acc6": d["correct"].mean(), "a5c_recall": (called & new).sum() / max(new.sum(), 1),
            "called_a5c": int(called.sum()), "a5c_precision": (called & new).sum() / max(called.sum(), 1),
            "acc_old5": d.loc[old, "correct"].mean(), "old_called_a5c": (called & old).sum() / max(old.sum(), 1)}


def where_edited(round_dir: Path, base_dir: Path) -> dict:
    W = runs.load_npz(round_dir / WEIGHTS_NPZ, dtype=np.float32)
    W0 = runs.load_npz(base_dir / WEIGHTS_NPZ, dtype=np.float32)
    by = compute_weight_diff(W0, W)["by_group"]
    body = {g: round(v["frac_changed"], 4) for g, v in by.items() if g != "head" and v["frac_changed"] > 0}
    return {"body_groups_changed": json.dumps(body), "head_only": not body}


def rows():
    cfg = edit_session.config()
    bases = {k: ROOT / v for k, v in cfg["bases"].items()}
    for base, rel, score in BLIND:
        rd = WRITE_RUNS / rel
        yield {"arm": "blind", "base": base, "run": rd.parent.name, "status": "edited", "code_runs": 0,
               **clip_metrics(RESULTS / score / "per_clip.csv"), **where_edited(rd, bases[base])}
    for rdir in sorted((WRITE_RUNS / cfg["exp"] / "edit_session").glob("*/*")):
        meta = json.loads((rdir / "run.json").read_text()) if (rdir / "run.json").exists() else {"status": "running"}
        row = {"arm": rdir.parent.name, "base": meta.get("base"), "run": rdir.name, "status": meta["status"],
               "code_runs": meta.get("code_runs")}
        score = RESULTS / f"edit_session_{rdir.parent.name}_{rdir.name}" / "per_clip.csv"
        if score.exists():
            row |= clip_metrics(score) | where_edited(rdir / "round0", bases[meta["base"]])
        yield row


def main():
    df = pd.DataFrame(list(rows()))
    df.to_csv(RESULTS / "edit_sessions.csv", index=False, lineterminator="\n", float_format="%.4f")
    with pd.option_context("display.width", 250, "display.max_colwidth", 80):
        print(df.drop(columns=["run"]).to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
