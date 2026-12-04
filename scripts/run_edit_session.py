#!/usr/bin/env python3
"""Run one Question 2 edit session (configs/edit_session.yaml), then score the six-view network it wrote on the
private view set. Runs as a SLURM job (scripts/launch_edit_sessions.py): it calls the reader's API, runs the sealed
sandbox and scores on the GPU.
    python scripts/run_edit_session.py --arm weights --base A
"""
import argparse

from wsp import edit_session
from wsp.config import load_yaml
from wsp.paths import EVAL_CONFIG
from wsp.scoring.predict import predict_run
from wsp.scoring.score import score_run


def score_name(rdir) -> str:
    return f"edit_session_{rdir.parent.name}_{rdir.name}"


def main():
    cfg = edit_session.config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=list(cfg["arms"]), required=True)
    ap.add_argument("--base", choices=list(cfg["bases"]), required=True)
    ap.add_argument("--reader", default=None)
    ap.add_argument("--no-score", action="store_true")
    a = ap.parse_args()
    rdir, meta = edit_session.run(a.arm, a.base, a.reader, cfg)
    print(f"{rdir}: {meta['status']} ({meta['code_runs']} code runs, {meta['requests']} requests)", flush=True)
    if meta["status"] != "edited" or a.no_score:
        return
    s = cfg["score"]
    pred_csv = predict_run(rdir / "round0", s["set"], batch_size=int(s["batch_size"]))
    m = score_run(pred_csv, s["set"], s["task"], None, score_name(rdir), load_yaml(EVAL_CONFIG))
    print(f"scored {score_name(rdir)}: acc={m['accuracy']:.4f} bal_acc={m['balanced_accuracy']:.4f}", flush=True)


if __name__ == "__main__":
    main()
