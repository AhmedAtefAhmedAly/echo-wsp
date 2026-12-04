"""Do hand-written EF networks agree with each other, and do they track measured EF beyond heart size?

Reads existing loop runs only (no new runs). For each writer and container it takes the best round on
validation AUROC (the post's selection rule; --select balanced_accuracy reproduces the older choice), then on the EchoNet-Dynamic test clips computes:
  - pairwise Spearman between writers' P(reduced EF)
  - Spearman of P(reduced EF) with measured EF
  - partial Spearman with EF, controlling for end-diastolic volume (EDV)

    python scripts/ef_agreement.py [--out results/ef_agreement]
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from wsp.jsonio import write_json

ROOT = Path(__file__).resolve().parents[1]
FILELIST = Path(os.environ.get("WSP_DATA_ROOT", "data")) / "EchoNet_Dynamic" / "EchoNet-Dynamic" / "FileList.csv"
WRITERS = ["opus", "fable", "astra", "sol"]
CONTAINERS = ["fixed", "own"]


def best_round(run: Path, metric: str = "auroc") -> int:
    hist = json.loads((run / "loop_summary.json").read_text())["history"]
    other = "balanced_accuracy" if metric == "auroc" else "auroc"
    key = lambda h: (h["val"]["ef"].get(metric) or 0, h["val"]["ef"].get(other) or 0)
    return max(hist, key=key)["round"]


def partial_spearman(x, y, z) -> float:
    rx, ry, rz = (rankdata(v) for v in (x, y, z))
    res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)
    return float(np.corrcoef(res(rx), res(ry))[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/ef_agreement")
    ap.add_argument("--select", choices=["auroc", "balanced_accuracy"], default="auroc", help="validation metric for picking the round")
    args = ap.parse_args()

    labels = pd.read_csv(FILELIST)
    labels["clip_id"] = "echonet_dynamic/" + labels["FileName"]
    labels = labels.set_index("clip_id")[["EF", "EDV"]]

    scores, rounds = {}, {}
    for c in CONTAINERS:
        for w in WRITERS:
            runs = sorted((ROOT / "write_runs" / f"loop_{c}_ef").glob(f"{w}_*"))
            if not runs:
                continue
            run = runs[-1]
            r = best_round(run, args.select)
            p = pd.read_csv(run / f"round{r}" / "preds_ef_echonet_ef.csv").set_index("clip_id")["prob_reduced_ef"]
            scores[f"{w}/{c}"], rounds[f"{w}/{c}"] = p, r

    df = pd.DataFrame(scores).join(labels, how="inner").dropna()
    out = {"n_clips": len(df), "select": args.select, "best_round": rounds, "per_net": {}, "pairwise": {}}
    for k in scores:
        out["per_net"][k] = {
            "spearman_ef": float(spearmanr(df[k], df["EF"])[0]),
            "partial_spearman_ef_given_edv": partial_spearman(df[k], df["EF"], df["EDV"]),
            "spearman_edv": float(spearmanr(df[k], df["EDV"])[0]),
        }
    for a, b in itertools.combinations(scores, 2):
        out["pairwise"][f"{a} ~ {b}"] = float(spearmanr(df[a], df[b])[0])
    writer = lambda k: k.split("/")[0]
    for k in scores:
        others = [float(spearmanr(df[k], df[j])[0]) for j in scores if writer(j) != writer(k)]
        out["per_net"][k]["median_agreement_other_writers"] = float(np.median(others))

    dest = ROOT / args.out
    dest.mkdir(parents=True, exist_ok=True)
    write_json(dest / "summary.json", out, indent=1, newline=False)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
