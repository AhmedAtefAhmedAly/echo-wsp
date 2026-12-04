"""Repair scorecard: what each frontier model achieved on each of the ten repair cases.

Status per cell (fault cases):
  undone   - diagnosis named the damaged tensors and the repair recovered >= 0.4 of the lost performance
  found    - diagnosis named the damaged tensors; recovery < 0.4
  located  - the edit hit the damaged tensors but the diagnosis did not name the cause (GPT-6.2-astra on the
             Kinetics reset: it rescaled blocks 3-7 without recognising the starting-checkpoint weights)
  missed   - diagnosis did not name the damaged tensors
Intact cases: "no edit" (correct) or "edit" (wrong).
Diagnosis comes from page/figures/q11-repair-found.json; recovery is hurt_recovered_mean from the latest scored
'repaired' row per reader × case in results/repair/table.csv.

    python scripts/repair_scorecard.py [--out page/figures/q12-repair-scorecard.json]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
READERS = [("opus", "Opus 5.5"), ("fable", "Fable 5.2"), ("astra", "GPT-6.2-astra"), ("sol", "GPT-6.2-sol")]
# (case id, plain label, row index in q11-repair-found.json, group)
CASES = [("ep_stem_motion", "EchoPrime · input layer's motion response ×0.6", 4, "Values rescaled or noised"),
         ("ep_block0_attn", "EchoPrime · first block's attention output ×0.25", 5, None),
         ("ep_noise_all", "EchoPrime · noise added to every block", 6, None),
         ("ea_temporal_all", "EchoAlign · temporal attention output zeroed, all blocks", 0, "Weights erased"),
         ("ea_temporal_early", "EchoAlign · temporal attention output zeroed, blocks 0–5", 1, None),
         ("ep_relpos_t", "EchoPrime · frame-position tables zeroed", 3, None),
         ("ep_time_collapse", "EchoPrime · time filters collapsed into one step", 2, None),
         ("ep_kinetics_3_7", "EchoPrime · blocks 3–7 reset to Kinetics-400", 7, "Weights swapped for the starting checkpoint"),
         ("ea_control", "Intact EchoAlign", 8, "No fault"),
         ("ep_control", "Intact EchoPrime", 9, None)]
LOCATED = {("ep_kinetics_3_7", "astra")}
UNDONE = 0.4


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="page/figures/q12-repair-scorecard.json")
    a = ap.parse_args()
    q11 = json.loads((ROOT / "page/figures/q11-repair-found.json").read_text())
    cols = [c for c in q11["cols"]]
    assert cols == [n for _, n in READERS], cols
    latest = {}
    for r in csv.DictReader(open(ROOT / "results/repair/table.csv")):
        if r["status"] == "repaired" and r["scored"] == "True":
            k = (r["case"], r["reader"])
            if k not in latest or r["run_id"] > latest[k]["run_id"]:
                latest[k] = r
    rows = []
    for case, label, qi, group in CASES:
        if group:
            rows.append({"group": group})
        diag = q11["rows"][qi]["v"]
        cells = []
        for j, (rd, _) in enumerate(READERS):
            r = latest[(case, rd)]
            if case.endswith("control"):
                cells.append({"s": "noedit" if int(r["n_changed"]) == 0 else "edit"})
                assert (diag[j] == "ok") == (int(r["n_changed"]) == 0), (case, rd)
                continue
            rec = float(r["hurt_recovered_mean"])
            s = ("located" if (case, rd) in LOCATED else "missed" if diag[j] != "ok"
                 else "undone" if rec >= UNDONE else "found")
            cells.append({"s": s, "t": f"{rec:+.2f}".replace("-", "−").replace("+0.00", "0.00").replace("−0.00", "0.00")})
        rows.append({"m": label, "cells": cells})
    n_undone = [sum(1 for r in rows if "cells" in r and r["cells"][j]["s"] == "undone") for j in range(4)]
    spec = {
        "kind": "status",
        "head": "Only GPT-6.2-astra diagnosed all ten cases. Faults that rescaled or noised weights were sometimes undone; erased weights were never recovered.",
        "colhead": "Frontier model", "rowhead": "Fault we hid", "cols": cols,
        "statuses": [
            {"k": "undone", "l": "undone: ≥ 0.4 of the loss recovered", "sym": "✓", "tone": "ok"},
            {"k": "found", "l": "found, not undone", "sym": "✓", "tone": "ok-tint"},
            {"k": "located", "l": "right tensors edited, cause not named", "sym": "~", "tone": "ok-tint"},
            {"k": "missed", "l": "missed", "sym": "✕", "tone": "no-tint"},
            {"k": "noedit", "l": "intact model left unedited (correct)", "sym": "✓", "tone": "ok-outline"},
            {"k": "edit", "l": "intact model edited (wrong)", "sym": "✕", "tone": "no"}],
        "totals": [{"l": "faults undone", "of": ["undone"], "den": 8},
                   {"l": "cases diagnosed", "of": ["undone", "found", "located", "noedit"], "den": 10}],
        "key": "Number: share of the lost performance the repair won back on held-out clips (1 = original model, 0 = no change, negative = worse).",
        "rows": rows,
    }
    (ROOT / a.out).write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n")
    print("undone per reader:", dict(zip([n for _, n in READERS], n_undone)))
    for r in rows:
        print(r.get("group") or (r["m"], [(c["s"], c.get("t")) for c in r["cells"]]))


if __name__ == "__main__":
    main()
