"""Small blog figures derived directly from result tables (no new computation beyond differences).

  q4-collapse-bar  share of clips predicted A4C per true view (from page/figures/q4-collapse.json, first version)
  q5-gap           each add-a-view session's gap: P(called A5C | real A5C) - P(called A5C | other view)
                   (from results/edit_sessions.csv)
  q19-traces       linear-probe AUROC change, with 95% intervals, for the weight traces the frontier models
                   found while reading, plus a control (from results/ablations/summary.csv)

    python scripts/derived_figures.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "page/figures"


def save(name: str, spec: dict) -> None:
    (FIG / f"{name}.json").write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n")
    print("wrote", name)


def q4_collapse_bar() -> None:
    src = json.loads((FIG / "q4-collapse.json").read_text())
    m = src["frames"][-1]["m"]
    a4c = src["labels"].index("A4C")
    full = {"A2C": "apical 2-chamber", "A3C": "apical 3-chamber", "A4C": "apical 4-chamber",
            "PSAX": "parasternal short axis", "PLAX": "parasternal long axis"}
    items = [{"l": f"true {l} ({full[l]})", "v": round(row[a4c], 3)}
             for l, row in zip(src["labels"], m)]
    lo, hi = min(i["v"] for i in items), max(i["v"] for i in items)
    save("q4-collapse-bar", {
        "kind": "bars",
        "head": (f"Whatever the true view, Opus's first network called most clips A4C: {lo:.0%}–{hi:.0%} per view, "
                 "where a balanced five-view classifier would call 20%."),
        "fmt": "pct", "max": 1, "xlabel": "share of test clips predicted A4C (500 per true view)",
        "refs": [{"v": 0.2, "t": "balanced classifier: 20%"}],
        "items": items})


def q5_gap() -> None:
    """Main text: network A (Opus's first-version view network) only; network B is reported in the appendix."""
    lab = {"blind": "statistics only", "weights": "runs code", "code": "reads its code", "both": "reads and runs code"}
    E = {(r["arm"], r["base"]): r for r in csv.DictReader(open(ROOT / "results/edit_sessions.csv"))}
    rows, gaps = [], []
    for arm in ["blind", "weights", "code", "both"]:
        g = round(float(E[(arm, "A")]["a5c_recall"]) - float(E[(arm, "A")]["old_called_a5c"]), 3)
        gaps.append(g)
        rows.append({"l": lab[arm], "v": [g]})
    save("q5-gap", {
        "kind": "dots",
        "head": (f"None of Opus's four new five-chamber classes was selective: it fired on real five-chamber clips "
                 f"between {abs(min(gaps)):.2f} less and {max(gaps):.2f} more often than on other views."),
        "min": -0.2, "max": 1.0, "from": 0,
        "xlabel": "gap: share of real A5C clips called A5C − share of other views called A5C",
        "refs": [{"v": 0, "t": "fires equally on both"}, {"v": 1, "t": "perfect class", "solid": True}],
        "markers": [{"n": "new five-chamber class", "c": "c2"}],
        "rowhead": "What Opus could access",
        "rows": rows})


def q19_traces() -> None:
    S = {(r["model"], r["variant"], r["task"]): r for r in csv.DictReader(open(ROOT / "results/ablations/summary.csv"))}
    tasks = ["views_private_multi", "quality_private_binary", "ef_echonet_binary"]  # same order as the markers
    spec_rows = [("echoalign", "temporal_from_spatial", "EchoAlign: time part replaced by its within-frame twin", "found by Fable, GPT-6.2-astra and GPT-6.2-sol"),
                 ("echojepa", "kbias_zero", "EchoJEPA: a small set of weights tied to position set to zero", "found by Fable and GPT-6.2-sol"),
                 ("echoclip", "s3_rank512", "EchoCLIP: last stage cut to 512 effective dimensions", "found by Fable"),
                 ("echofm", "kbias_zero", "Control: the same weights zeroed in EchoFM", "no trace: they are already near zero")]
    rows = []
    for m, v, l, sub in spec_rows:
        rows.append({"l": l, "sub": sub, "v": [round(float(S[(m, v, t)]["delta"]), 4) for t in tasks],
                     "ci": [[round(float(S[(m, v, t)]["delta_lo"]), 4), round(float(S[(m, v, t)]["delta_hi"]), 4)] for t in tasks],
                     **({"dim": True} if m == "echofm" else {})})
    small = max(abs(x) for r in rows[1:3] for x in r["v"])
    save("q19-traces", {
        "kind": "dots",
        "head": (f"Of the three traces the frontier models found, only EchoAlign's time part matters "
                 f"(−{abs(rows[0]['v'][2]):.2f} on ejection fraction); EchoJEPA's position-linked weights and the drop in "
                 f"EchoCLIP's effective width change no probe by more than {small:.3f}."),
        "min": -0.14, "max": 0.02, "signed": True, "from": 0, "fmt": "signed",
        "xlabel": "change in linear-probe test AUROC after the edit (95% interval)",
        "refs": [{"v": 0, "t": "unedited model", "solid": True}],
        "markers": [{"n": "views", "c": "c1"}, {"n": "image quality", "c": "faint"}, {"n": "reduced EF", "c": "c2"}],
        "rows": rows})


if __name__ == "__main__":
    q4_collapse_bar()
    q5_gap()
    q19_traces()
