#!/usr/bin/env python3
"""Where does an LLM-written view classifier fail: its features or its readout?

For each written network (a round/iter dir with meta.json + weights.npz) the clip representation that feeds the
head (the pooled `norm_final` output) is extracted on a seeded sample of the probe pool's train/val splits and on
the 5-view test set. Then, on the test set:
  as_written     the network's own head
  recalibrated   an affine map fitted on the 5 written logits (fixes scale/bias, keeps the LLM's directions)
  linear_probe   a logistic regression on all pooled features (C chosen on val): what the features can support
Per active feature channel it also reports the one-vs-rest AUROC per class on train, and whether the sign the LLM
gave that channel in each class row agrees with the data ("sign agreement", weighted by |head weight|).
Run on SLURM:
    python scripts/submit.py featprobe -- python scripts/probe_written_features.py --out featprobe_exp1 \\
        --run random=write_runs/.../round0 --run loop_it4=write_runs/.../iter4 ...
"""
import argparse


import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from wsp.evalsets.manifest import read_manifest
from wsp.jsonio import write_json
from wsp.media import PREPROCESSING
from wsp.paths import PROBE_SETS, RESULTS
from wsp.runs import load_labelled_nets
from wsp.scoring.predict import clip_batches
from wsp.scoring.predict import device as predict_device

C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]


def sample(pool: pd.DataFrame, split: str, classes: list[str], n: int, seed: int) -> pd.DataFrame:
    rows = pool[(pool["split"] == split) & pool["label_multi"].isin(classes)]
    picked = [rows[rows["label_multi"] == c].sample(min(n, int((rows["label_multi"] == c).sum())), random_state=seed)
              for c in classes]
    return pd.concat(picked, ignore_index=True)


def extract(nets: dict, head: str, df: pd.DataFrame, t_frames: int, img_size: int, device, bs: int = 32):
    """Pooled features entering `head` (TimeSformer-S) and the head's logits, per network."""
    feats = {k: [] for k in nets}
    logits = {k: [] for k in nets}
    with torch.no_grad():
        for _, x in clip_batches(df, t_frames, img_size, bs, device, log="features", log_every=25):
            for k, m in nets.items():
                cap = {}
                hook = m.heads[head].register_forward_pre_hook(lambda mod, inp: cap.__setitem__("f", inp[0]))
                out = m(x, head=head)
                hook.remove()
                feats[k].append(cap["f"].float().cpu().numpy())
                logits[k].append(out.float().cpu().numpy())
    return {k: np.concatenate(v) for k, v in feats.items()}, {k: np.concatenate(v) for k, v in logits.items()}


def fit_lr(Xtr, ytr, Xva, yva):
    best = None
    for C in C_GRID:
        clf = LogisticRegression(C=C, max_iter=3000).fit(Xtr, ytr)
        s = balanced_accuracy_score(yva, clf.predict(Xva))
        if best is None or s > best[0]:
            best = (s, C, clf)
    return best


def channel_report(F_tr, y_tr, W_head, classes, active):
    rows, agree_num, agree_den = [], 0.0, 0.0
    for j in active:
        aucs = {}
        for ci, c in enumerate(classes):
            yb = (y_tr == c).astype(int)
            aucs[c] = float(roc_auc_score(yb, F_tr[:, j])) if F_tr[:, j].std() > 0 else 0.5
            w = float(W_head[ci, j])
            if abs(w) > 1e-6 and abs(aucs[c] - 0.5) > 0.02:
                agree_num += abs(w) * (np.sign(w) == np.sign(aucs[c] - 0.5))
                agree_den += abs(w)
        rows.append({"channel": int(j), "max_dev_auc": float(max(abs(a - 0.5) for a in aucs.values())), "auc": aucs,
                     "head_w": {c: float(W_head[ci, j]) for ci, c in enumerate(classes)}})
    rows.sort(key=lambda r: -r["max_dev_auc"])
    return rows, (agree_num / agree_den if agree_den else float("nan"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="label=round_dir (repeatable)")
    ap.add_argument("--head", default="views")
    ap.add_argument("--test-set", default="views_private")
    ap.add_argument("--subset", default="5")
    ap.add_argument("--train-per-class", type=int, default=300)
    ap.add_argument("--val-per-class", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261125)
    ap.add_argument("--out", required=True, help="folder name under results/")
    args = ap.parse_args()

    device = predict_device()
    nets, classes, cfg = load_labelled_nets(args.run, args.head, device)

    pool = pd.read_csv(PROBE_SETS / f"{args.test_set}.csv", dtype=str, keep_default_na=False)
    test, _ = read_manifest(args.test_set)
    if args.subset:
        test = test[test["subset"] == args.subset].reset_index(drop=True)
    parts = {"train": sample(pool, "train", classes, args.train_per_class, args.seed),
             "val": sample(pool, "val", classes, args.val_per_class, args.seed),
             "test": test}
    if set(parts["train"]["study_id"]) & set(test["study_id"]):
        raise SystemExit("train pool shares studies with the test set")

    F, L, Y = {}, {}, {}
    for name, df in parts.items():
        print(f"extracting {name} ({len(df)} clips)", flush=True)
        F[name], L[name] = extract(nets, args.head, df, cfg["t_frames"], cfg["img_size"], device)
        Y[name] = df["label_multi"].to_numpy()

    out_dir = RESULTS / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"classes": classes, "n": {k: len(v) for k, v in Y.items()}, "preprocessing": PREPROCESSING, "runs": {}}
    for k, m in nets.items():
        cls_arr = np.array(classes)
        as_written = balanced_accuracy_score(Y["test"], cls_arr[L["test"][k].argmax(1)])
        sc_l = StandardScaler().fit(L["train"][k])
        recal = fit_lr(sc_l.transform(L["train"][k]), Y["train"], sc_l.transform(L["val"][k]), Y["val"])
        recal_test = balanced_accuracy_score(Y["test"], recal[2].predict(sc_l.transform(L["test"][k])))
        active = np.flatnonzero(F["train"][k].std(0) > 1e-6)
        if active.size:
            sc_f = StandardScaler().fit(F["train"][k][:, active])
            tr, va, te = (sc_f.transform(F[s][k][:, active]) for s in ("train", "val", "test"))
            probe = fit_lr(tr, Y["train"], va, Y["val"])
            probe_test = balanced_accuracy_score(Y["test"], probe[2].predict(te))
        else:
            probe, probe_test = (float("nan"), None, None), float("nan")
        W_head = m.heads[args.head].weight.detach().cpu().numpy()
        chans, agree = channel_report(F["train"][k], Y["train"], W_head, classes, active)
        summary["runs"][k] = {"as_written_bal_acc": as_written, "recalibrated_bal_acc": recal_test,
                              "recal_C": recal[1], "linear_probe_bal_acc": probe_test, "probe_C": probe[1],
                              "n_active_channels": int(active.size), "head_sign_agreement": agree}
        write_json(out_dir / f"channels_{k}.json", chans[:40])
        print(f"{k:14s} as_written {as_written:.3f} | recalibrated {recal_test:.3f} | linear probe {probe_test:.3f} "
              f"| active ch {active.size} | head sign agreement {agree:.2f}", flush=True)
    write_json(out_dir / "summary.json", summary)
    np.savez_compressed(out_dir / "features.npz",
                        **{f"{s}__{k}": F[s][k] for s in F for k in nets},
                        **{f"y__{s}": Y[s] for s in Y})


if __name__ == "__main__":
    main()
