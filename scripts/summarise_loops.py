#!/usr/bin/env python3
"""Collect results-only feedback loops (write_runs/loop_<container>_<task>/<writer>_<stamp>/) into one table.

For each writer x container x task it keeps the LATEST loop that finished all its rounds (loop_summary.json with the
configured number of rounds and a non-empty test_scores.csv); a loop whose round 0 never produced a working network
is listed with status "no_network". Writers no longer under readers: in configs/run.yaml are skipped. Writes results/loop_grid.csv (one row per loop x test set x round) and
results/loop_runs.csv (one row per loop: status, val curve, parameter counts, replies that hit the output cap).
Reads saved files only:
    python scripts/summarise_loops.py
"""
import json
from pathlib import Path

import pandas as pd

from wsp import readers
from wsp.config import load_yaml
from wsp.paths import LOOP_CONFIG, META_JSON, RESULTS, WRITE_RUNS


def loop_record(d: Path, rounds: int) -> dict | None:
    s_path = d / "loop_summary.json"
    if not s_path.exists():
        return None                                    # still running or cancelled
    s = json.loads(s_path.read_text())
    if int(s.get("rounds", -1)) != rounds:
        return None                                    # smoke runs with fewer rounds
    hist = s["history"]
    metas = [json.loads(p.read_text()) for p in sorted(d.glob(f"round*/{META_JSON}"))]
    capped = sum(a.get("stop") == "max_tokens" for m in metas for a in m.get("attempts", []))
    replies = sum(len(m.get("attempts", [])) for m in metas)
    test = d / "test_scores.csv"
    ok = test.exists() and test.stat().st_size > 10
    return {"writer": s["writer"], "container": s["container"], "task": s["task"], "dir": str(d),
            "stamp": d.name.split("_", 1)[1], "status": ("no_network" if "val" not in hist[0] else "ok" if ok else "scoring_test"),
            "rounds_done": sum("val" in h for h in hist),
            "val_curve": [round(next(iter(h["val"].values()))["balanced_accuracy"], 3) for h in hist if "val" in h],
            "params": [h.get("total_params") for h in hist if "val" in h],
            "nonzero": [h.get("nonzero_params") for h in hist if "val" in h],
            "replies": replies, "replies_capped": capped}


def main():
    rounds = int(load_yaml(LOOP_CONFIG)["rounds"])
    writers = set(readers.known())
    recs = [r for d in sorted(WRITE_RUNS.glob("loop_*_*/*_*")) if d.is_dir()
            for r in [loop_record(d, rounds)] if r and r["writer"] in writers]
    runs = (pd.DataFrame(recs).sort_values("stamp").groupby(["writer", "container", "task"]).tail(1)
            .sort_values(["task", "container", "writer"]).reset_index(drop=True))
    runs.to_csv(RESULTS / "loop_runs.csv", index=False, lineterminator="\n")
    grid = []
    for r in runs[runs["status"] == "ok"].itertuples():
        t = pd.read_csv(Path(r.dir) / "test_scores.csv")
        grid.append(t.assign(writer=r.writer, container=r.container, task=r.task))
    grid = pd.concat(grid, ignore_index=True) if grid else pd.DataFrame()
    grid.to_csv(RESULTS / "loop_grid.csv", index=False, lineterminator="\n")
    print(runs[["task", "container", "writer", "status", "val_curve", "replies_capped"]].to_string(index=False))


if __name__ == "__main__":
    main()
