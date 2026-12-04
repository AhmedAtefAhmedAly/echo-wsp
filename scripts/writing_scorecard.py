"""Writer × task scorecard for the hand-programmed networks (the post's Writing part).

For every finished feedback loop (latest loop per writer × network × task, as summarise_loops.py), the round is
chosen on the loop's own validation AUROC (first on ties); the cell reports the test AUROC at that round and the
validation AUROC. The last column is the best of the six trained echo models' linear probes on the same test set.
AUROCs come from the AUROC recomputation table (results/auroc/auroc_all.csv, written by scripts/recompute_auroc.py: binary AUROC, or
macro one-vs-rest for five views; probabilities from the saved predictions).

Also prints the q9 rule (the single loop network with the best validation AUROC per task, its test AUROC) next
to the best per-writer cell, so the two selections can be compared.

    python scripts/writing_scorecard.py [--out page/figures/q9-scorecard.json]
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "results/auroc/auroc_all.csv"
WRITERS = [("opus", "Opus"), ("fable", "Fable"), ("astra", "GPT-6.2-astra"), ("sol", "GPT-6.2-sol")]
CONTAINERS = [("fixed", "fixed"), ("own", "own")]
# (row label, loop task, test set, test subset, validation set)
ROWS = [("Five views", "views", "views_private", "5", "views_private_loopval"),
        ("Reduced EF", "ef", "ef_echonet", "", "ef_echonet_loopval"),
        ("Quality · private", "quality", "quality_private", "", "quality_private_loopval"),
        ("Quality · CAMUS", "quality", "quality_camus", "", "quality_private_loopval"),
        ("Aortic stenosis", "severity", "severity_as", "", "severity_as_loopval"),
        ("Mitral regurgitation", "severity", "severity_mr", "", "severity_mr_loopval"),
        ("Tricuspid regurgitation", "severity", "severity_tr", "", "severity_tr_loopval")]


def finished_loops():
    """latest finished loop (5 rounds, test scores written) per writer × container × task"""
    out = {}
    for d in sorted((ROOT / "write_runs").glob("loop_*_*/*_*")):
        sp = d / "loop_summary.json"
        if d.parent.name == "loop_exp1_views" or not sp.exists():
            continue
        s = json.loads(sp.read_text())
        t = d / "test_scores.csv"
        if int(s.get("rounds", -1)) == 5 and t.exists() and t.stat().st_size > 10 and "val" in s["history"][0]:
            out[(s["writer"], s["container"], s["task"])] = f"{d.parent.name}/{d.name}"  # sorted, so the latest wins
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="page/figures/q9-scorecard.json")
    a = ap.parse_args()
    curves = defaultdict(dict)  # (run, set, subset) -> {round: auroc}
    probe = defaultdict(float)
    for r in csv.DictReader(open(TABLE)):
        if not r["auroc"] or r["preproc"] not in ("v1", ""):
            continue
        sub = r["subset"].replace(".0", "")
        if r["experiment"] == "probe":
            probe[(r["set"], sub)] = max(probe[(r["set"], sub)], float(r["auroc"]))
        elif r["round"] != "":
            curves[(r["run"], r["set"], sub)].setdefault(int(float(r["round"])), float(r["auroc"]))
    loops = finished_loops()
    rows, notes = [], []
    for lab, task, tset, tsub, vset in ROWS:
        cells, cands = [], []
        for w, _ in WRITERS:
            for c, _ in CONTAINERS:
                run = loops.get((w, c, task))
                v, t = curves.get((run, vset, ""), {}), curves.get((run, tset, tsub), {})
                common = sorted(set(v) & set(t))
                if not common:
                    cells.append(None)
                    continue
                rb = max(common, key=lambda k: (v[k], -k))
                cells.append({"v": round(t[rb], 3), "val": round(v[rb], 3), "round": rb})
                cands.append((v[rb], t[rb], f"{w}/{c}"))
        best_val = max(cands)
        best_cell = max(cands, key=lambda x: x[1])
        pb = probe.get((tset, tsub)) or probe.get((tset, ""))
        rows.append({"l": lab, "cells": cells, "ref": round(pb, 3) if pb else None})
        notes.append((lab, round(best_val[1], 3), best_val[2], round(best_cell[1], 3), best_cell[2], round(pb, 3) if pb else None))
    cols = [f"{wn} · {cn}" for _, wn in WRITERS for _, cn in CONTAINERS]
    sev = [r for r in rows if r["l"] in ("Aortic stenosis", "Mitral regurgitation", "Tricuspid regurgitation")]
    sev_max = max(c["v"] for r in sev for c in r["cells"] if c)
    spec = {
        "kind": "heat",
        "head": (f"Every frontier model's networks fell well short of the trained models on every task; for valve severity "
                 f"no network passed {sev_max:.2f} test AUROC (chance 0.50)."),
        "groups": [{"t": wn, "n": 2} for _, wn in WRITERS],
        "cols": [cn for _ in WRITERS for _, cn in CONTAINERS],
        "colnames": cols,
        "refhead": "Best trained model (probe)",
        "min": 0.5, "max": 1.0,
        "cellnote": "validation",
        "key": "Cell: test AUROC at the round chosen on validation AUROC (validation AUROC beneath). Fixed = the given TimeSformer; own = a network of the model's own design. CAMUS quality has no validation set, so its round and validation AUROC are those of private quality. Shade runs from 0.5 (chance) to 1.",
        "rows": rows,
    }
    (ROOT / a.out).write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n")
    print("task | q9 rule: best-val network -> test | best per-writer cell (test) | best probe")
    for n in notes:
        print(" | ".join(map(str, n)))
    for r in rows:
        print(r["l"], [(c["v"], c["val"], c["round"]) if c else None for c in r["cells"]], r["ref"])


if __name__ == "__main__":
    main()
