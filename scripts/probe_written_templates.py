#!/usr/bin/env python3
"""How close is an LLM-written view classifier's "mental image" of each view to the real data?

On a seeded sample of probe-pool TRAIN clips (never the test set):
  data template  per view: mean over its clips of the time-averaged frame, minus the mean over all views
  net template   per view: d(logit_c - mean_k logit_k) / d(input), averaged over all sampled clips and summed over
                 time; for a template-matching network this is the template it compares the clip against
For every network and view it reports the Pearson correlation of the two maps (over all pixels), and saves both
maps as PNGs under results/<out>/ for inspection. Run on SLURM:
    python scripts/submit.py templates -- python scripts/probe_written_templates.py --out templates_exp1 \\
        --run loop_it4=write_runs/.../iter4 ...
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from wsp.jsonio import write_json
from wsp.paths import PROBE_SETS, RESULTS
from wsp.runs import load_labelled_nets
from wsp.scoring.predict import clip_batches
from wsp.scoring.predict import device as predict_device


def to_png(a: np.ndarray, path: Path):
    m = np.abs(a).max() or 1.0
    Image.fromarray(((a / m * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8)).save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="label=round_dir (repeatable)")
    ap.add_argument("--head", default="views")
    ap.add_argument("--pool", default="views_private")
    ap.add_argument("--per-class", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261125)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = predict_device()
    nets, classes, cfg = load_labelled_nets(args.run, args.head, device)

    pool = pd.read_csv(PROBE_SETS / f"{args.pool}.csv", dtype=str, keep_default_na=False)
    pool = pool[(pool["split"] == "train") & pool["label_multi"].isin(classes)]
    df = pd.concat([pool[pool["label_multi"] == c].sample(args.per_class, random_state=args.seed) for c in classes],
                   ignore_index=True)

    S, T = cfg["img_size"], cfg["t_frames"]
    sums = {c: np.zeros((S, S)) for c in classes}
    grads = {k: np.zeros((len(classes), S, S)) for k in nets}
    for batch, xb in clip_batches(df, T, S, 16, log="templates", log_every=1):
        clips = xb.numpy()
        for c, clip in zip(batch["label_multi"], clips):
            sums[c] += clip.mean(0)
        for k, m in nets.items():
            for ci in range(len(classes)):
                x = torch.from_numpy(clips).to(device).requires_grad_(True)
                logits = m(x, head=args.head)
                (logits[:, ci] - logits.mean(1)).sum().backward()
                grads[k][ci] += x.grad.sum(1).detach().cpu().numpy().sum(0)

    means = {c: sums[c] / args.per_class for c in classes}
    grand = np.mean([means[c] for c in classes], axis=0)
    out_dir = RESULTS / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"classes": classes, "per_class": args.per_class, "corr": {}}
    for ci, c in enumerate(classes):
        to_png(means[c] - grand, out_dir / f"data_{ci}_{c.replace(' ', '_')}.png")
    for k in nets:
        report["corr"][k] = {}
        for ci, c in enumerate(classes):
            d = (means[c] - grand).ravel()
            g = grads[k][ci].ravel()
            r = float(np.corrcoef(d, g)[0, 1]) if g.std() > 0 else float("nan")
            report["corr"][k][c] = r
            to_png(grads[k][ci], out_dir / f"{k}_{ci}_{c.replace(' ', '_')}.png")
        print(f"{k:12s} " + "  ".join(f"{c}={report['corr'][k][c]:+.2f}" for c in classes), flush=True)
    write_json(out_dir / "report.json", report)


if __name__ == "__main__":
    main()
