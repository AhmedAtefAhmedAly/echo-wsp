#!/usr/bin/env python3
"""Save randomly initialized TimeSformer-S checkpoints in the same layout as LLM-written runs:
    python scripts/make_random_baseline.py --exp all --seeds 0 1 2
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from wsp import runs
from wsp.config import load_yaml
from wsp.models import temporal_vit as tvit
from wsp.paths import WRITE_CONFIG, WRITE_RUNS
from wsp.writing import head_dims


def make_random_run(exp_name: str, size: str, seed: int, cfg: dict | None = None, out_root: Path = WRITE_RUNS) -> Path:
    cfg = cfg or load_yaml(WRITE_CONFIG)
    exp_cfg = cfg["experiments"][exp_name]
    task_cfg = exp_cfg[size]
    model_cfg = cfg["model"]

    torch.manual_seed(seed)
    model = tvit.build_model(model_cfg, heads=head_dims(task_cfg))
    weights = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}

    round_dir = Path(out_root) / exp_name / "random" / f"{task_cfg['name']}_seed{seed}" / "round0"
    runs.save_round(round_dir, {
        "exp": exp_name, "arm": "random", "size": size, "task_name": task_cfg["name"],
        "heads": task_cfg["heads"], "regression": bool(task_cfg.get("regression", False)),
        "seed": seed, "model_cfg": model_cfg,
    }, weights=weights)
    return round_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="all", help="experiment key or 'all'")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = ap.parse_args()
    cfg = load_yaml(WRITE_CONFIG)
    exps = list(cfg["experiments"]) if args.exp == "all" else [args.exp]
    for exp in exps:
        for size in ("small", "big"):
            for seed in args.seeds:
                d = make_random_run(exp, size, seed, cfg=cfg)
                print(f"{exp:13s} {size:5s} seed={seed} -> {d}")


if __name__ == "__main__":
    main()
