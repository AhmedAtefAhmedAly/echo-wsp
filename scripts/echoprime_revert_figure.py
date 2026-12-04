"""EchoPrime with one group of blocks returned to its Kinetics-400 starting weights: reduced-EF probe AUROC.

Writes page/figures/q18-revert.json from results/ablations/summary.csv.
    python scripts/echoprime_revert_figure.py
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK = "ef_echonet_binary"
S = {r["variant"]: r for r in csv.DictReader(open(ROOT / "results/ablations/summary.csv"))
     if r["model"] == "echoprime" and r["task"] == TASK}
GROUPS = [("k400_stem", "Input layer"), ("k400_stage1", "Block 0"), ("k400_stage2", "Blocks 1–2"),
          ("k400_stage3a", "Blocks 3–8 (the missed fault reset 3–7)"), ("k400_stage3b", "Blocks 9–13"),
          ("k400_stage4", "Blocks 14–15"), ("k400_all_but_head", "All blocks at once")]
base = float(S["baseline"]["auroc"])
items = [{"l": l, "v": round(float(S[v]["auroc"]), 3), **({"c": "c2"} if v == "k400_stage3a" else {})} for v, l in GROUPS]
fig = {
    "kind": "bars",
    "head": (f"Returning blocks 3–8 to their starting weights drops EchoPrime's AUROC for reduced ejection fraction "
             f"from {base:.2f} to {items[3]['v']:.2f}; no other single group drops it below {min(i['v'] for i in items[:3] + items[4:6]):.2f}."),
    "min": 0.5, "max": 1,
    "xlabel": "linear-probe test AUROC for reduced ejection fraction after the reset (1,277 clips)",
    "refs": [{"v": round(base, 3), "t": f"as trained: {base:.2f}", "solid": True}],
    "items": items,
}
(ROOT / "page/figures/q18-revert.json").write_text(json.dumps(fig, indent=1, ensure_ascii=False) + "\n")
print(fig["head"])
