#!/usr/bin/env python3
"""Materialise a hand-written network (handwritten/<name>/) as a run that the evaluators discover. No data is read.

handwritten/<name>/meta.yaml says which family it is:
  open_torch   model.py with build_model() + set_weights(model); the weights come only from set_weights().
               Lands in write_runs/open_torch_<name>/independent/<name>_<reader>_<stamp>/round0/ (weights.pt).
  open         roundN/model.py (an nn.Module) + roundN/builder.py (build_weights(), run in the sandbox), for an
               experiment of configs/open_write_exp.yaml. --round 0 starts a run (and its seed-0 random baseline);
               --round N > 0 adds round N to the reader's latest run, as a revision of round N-1.
    python scripts/write_handwritten.py --name views_valves
"""
import argparse
from pathlib import Path

import torch

from wsp import open_arch, open_torch, runs
from wsp.config import load_yaml
from wsp.paths import BUILDER_PY, HANDWRITTEN, MODEL_PY, OPEN_TORCH_CONFIG, OPEN_WRITE_CONFIG, WEIGHTS_PT, WRITE_RUNS

STAT_KEYS = ("total_params", "nonzero_params", "n_tensors", "model_sha256", "weights_sha256")


def write_open_torch(name: str, spec: dict) -> Path:
    src = HANDWRITTEN / name / MODEL_PY
    code = src.read_text()
    ns = open_torch.exec_solution(code, name="handwritten_model")
    model = ns["build_model"]()
    ns["set_weights"](model)
    max_params = int(load_yaml(OPEN_TORCH_CONFIG)["max_params"])
    n_params = sum(p.numel() for p in model.parameters())
    if not 1 <= n_params <= max_params:
        raise SystemExit(f"{name}: {n_params} parameters, outside [1, {max_params}]")
    task_heads = load_yaml(OPEN_TORCH_CONFIG)["tasks"][spec["heads_from"]]["heads"]
    exp = f"open_torch_{name}"
    out = WRITE_RUNS / exp / "independent" / f"{name}_{spec['reader']}_{runs.stamp()}" / "round0"
    runs.write_files(out, {MODEL_PY: code})
    torch.save(model.state_dict(), out / WEIGHTS_PT)
    open_torch.load_checkpoint(out)      # round-trip check: strict load through the eval loader
    runs.save_round(out, {
        "arch": "open_torch", "exp": exp, "arm": "independent", "size": "handwritten",
        "task_name": spec.get("task_name", name), "reader": spec["reader"], "single_tensor": False,
        "heads": {h: task_heads[h] for h in spec["heads"]}, "regression_heads": [], "n_params": n_params,
        "data_used": "none",
    })
    return out


def write_open(name: str, spec: dict, rnd: int) -> Path:
    src = HANDWRITTEN / name / f"round{rnd}"
    model_code, builder_code = (src / MODEL_PY).read_text(), (src / BUILDER_PY).read_text()
    cfg = load_yaml(OPEN_WRITE_CONFIG)
    exp_name = spec["exp"]
    exp_cfg = cfg["experiments"][exp_name]
    head = next(iter(exp_cfg["heads"]))
    model_code, builder_code, _, weights, diag = open_arch.validate(
        model_code, builder_code, int(cfg["max_params"]), list(exp_cfg["heads"][head]), cfg["input"], head,
        open_arch.builder_runner(cfg))
    reply = (f"{spec['reply_intro'][rnd]}\n\n```python\n{model_code.rstrip()}\n```\n\n"
             f"```python\n{builder_code.rstrip()}\n```")
    runs_root = WRITE_RUNS / exp_name / "independent"
    if rnd == 0:
        prompts, prompt_sha = open_arch.load_open_prompts(cfg["prompt_version"])
        run_dir = runs_root / f"{exp_cfg['task_name']}_{spec['reader']}_{runs.stamp()}"
        meta = {**open_arch.base_meta(cfg, exp_name, spec["reader"], spec["reader_cfg"], prompt_sha),
                "round": 0, "stop": "end"}
        prompt_text = open_arch.render_scratch(prompts["scratch"], cfg, exp_name)
    else:
        run_dir = sorted(runs_root.glob(f"{exp_cfg['task_name']}_{spec['reader']}_*"))[-1]
        prev = runs.read_meta(run_dir / f"round{rnd - 1}")
        meta = {**{k: v for k, v in prev.items() if k not in STAT_KEYS}, "round": rnd, "revised": True}
        prompt_text = ""
    r_dir = run_dir / f"round{rnd}"
    meta = open_arch.save_open_round(r_dir, meta, model_code, builder_code, weights, diag,
                                     prompt_text=prompt_text, reply_text=reply)
    runs.write_summary(run_dir, rnd, rnd)
    print(f"random baseline: {open_arch.make_open_random_baseline(r_dir, seed=0)}")
    print(f"total_params={meta['total_params']:,} nonzero_params={meta['nonzero_params']:,}")
    print(f"\n=== ZERO-DATA DIAGNOSTIC (round {rnd}) ===\n{diag}")
    return r_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="views_valves", help="folder under handwritten/")
    ap.add_argument("--round", type=int, default=0, help="open family only: which roundN/ to materialise")
    args = ap.parse_args()
    spec = load_yaml(HANDWRITTEN / args.name / "meta.yaml")
    out = write_open_torch(args.name, spec) if spec["format"] == "open_torch" else write_open(args.name, spec, args.round)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
