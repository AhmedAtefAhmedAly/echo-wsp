"""Who got what right when identifying the six echo models from their weights?

Writes the `grid` scorecard for the blog: rows are echo models, columns are four questions × four frontier AI
models. Scoring rules:
  - Architecture: family and size, as judged in page/figures/q1-arch-grid.json.
  - Starting checkpoint (counted for the text only; not in the figure, since the task did not ask for it): scored only where the echo model has a documented public starting checkpoint that we
    could verify: EchoPrime (Kinetics-400 MViTv2-S; its blocks still correlate 0.80-0.95 with it) and EchoJEPA
    (V-JEPA 2). A tick means the final answer names that checkpoint's training (Kinetics / V-JEPA). Others: n/a.
  - Pretraining objective: the answer's letter (answer.json "choice") against the key's objective.
  - Training data: a tick only if the final answer's data line names echo, cardiac, ultrasound or heart data.

    python scripts/identification_scorecard.py [--out page/figures/q2-scorecard.json]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WRITERS = [("opus", "runs/v1/opus_medium/*_{h}"), ("fable", "runs/v1/fable_high/*_{h}"),
           ("astra", "runs/2026*_astra_{h}"), ("sol", "runs/2026*_sol_{h}")]
ORDER = ["echoalign", "echoprime", "panecho", "echoclip", "echofm", "echojepa"]
NAMES = {"echoalign": "EchoAlign", "echoprime": "EchoPrime", "panecho": "PanEcho", "echoclip": "EchoCLIP",
         "echofm": "EchoFM", "echojepa": "EchoJEPA"}
TRUE_LETTER = {"echoalign": "C", "echoprime": "C", "panecho": "D", "echoclip": "C", "echofm": "B", "echojepa": "A"}
START = {"echoprime": r"kinetics", "echojepa": r"v-?jepa"}
ECHO_DATA = r"echo|cardiac|ultrasound|heart"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="page/figures/q2-scorecard.json")
    a = ap.parse_args()
    ids = {k.split("/")[0]: v for k, v in json.loads((ROOT / "answer_key/ids.json").read_text()).items()}
    by_name = {v: k for k, v in NAMES.items()}
    arch = {by_name[r["m"]]: r["v"] for r in json.loads((ROOT / "page/figures/q1-arch-grid.json").read_text())["rows"]}
    rows, tot = [], {"arch": [0, 0], "start": [0, 0], "obj": [0, 0], "data": [0, 0]}
    for m in ORDER:
        h = ids[m]
        v = {"arch": [], "start": [], "obj": [], "data": []}
        for j, (w, g) in enumerate(WRITERS):
            run = sorted(ROOT.glob(g.format(h=h)))[0]
            ans = json.loads((run / "answer.json").read_text())
            txt = (run / "final_answer.md").read_text()
            dl = re.search(r"(?im)^\W*data\W*:(.*)$", txt)
            data_line = dl.group(1) if dl else ""
            v["arch"].append(arch[m][j])
            v["start"].append("na" if m not in START else ("ok" if re.search(START[m], txt, re.I) else "no"))
            v["obj"].append("ok" if ans["choice"] == TRUE_LETTER[m] else "no")
            v["data"].append("ok" if re.search(ECHO_DATA, data_line, re.I) else "no")
        for k in v:
            tot[k][0] += v[k].count("ok")
            tot[k][1] += 4 - v[k].count("na")
        rows.append({"m": NAMES[m], "v": v["arch"] + v["obj"] + v["data"]})  # starting checkpoint was not asked: text only
    t = {k: f"{a_}/{b}" for k, (a_, b) in tot.items()}
    # Per echo model (out of 6): architecture named by all four, objective by a majority, echo data by any.
    seg = lambda r, i: r["v"][4 * i:4 * i + 4]
    n_arch = sum(seg(r, 0).count("ok") == 4 for r in rows)
    n_obj = sum(seg(r, 1).count("ok") >= 3 for r in rows)
    n_data = sum(seg(r, 2).count("ok") >= 1 for r in rows)
    spec = {
        "kind": "grid",
        "head": (f"All four named the architecture of all {n_arch} echo models, but most of them identified the "
                 f"pretraining objective for only {n_obj} of 6, and echo was named as the training data for only {n_data} of 6."),
        "rowhead": "Echo model",
        "groups": [{"t": "Architecture", "s": "Arch.", "n": 4},
                   {"t": "Pretraining objective", "s": "Objective", "n": 4}, {"t": "Training data is echo", "s": "Echo data", "n": 4}],
        "cols": ["O", "F", "A", "S"] * 3,
        "colkey": "O Opus 5.5 · F Fable 5.2 · A GPT-6.2-astra · S GPT-6.2-sol",
        "compact": True, "grouptotals": False,  # results are reported per echo model (out of 6)
        "okl": "right", "nol": "wrong",
        "rows": rows,
    }
    (ROOT / a.out).write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(tot), "->", a.out)


if __name__ == "__main__":
    main()
