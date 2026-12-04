"""Results-only feedback loops (configs/loop.yaml).

A writer (an LLM from configs/run.yaml) writes a network and all of its weights with no data. Each round its network
is run on a balanced validation set, and the writer sees ONLY the results (balanced accuracy, per-class recall, how
many clips it put in each class, the confusion matrix, AUROC for two-class outputs), never a clip, a label or a
statistic of the data. It then revises, `rounds` times. After the loop, every round is scored on the test sets; test
results are never shown to the writer.

Two containers, same input clips:
  own     the writer designs the PyTorch module and its weights (open_torch prompt, sealed sandbox)
  fixed   the writer fills TimeSformer-S weights with build_weights() (write_exp prompt, sealed sandbox)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from wsp import answer, prompt, readers, runs
from wsp.config import load_yaml
from wsp.evalsets.manifest import read_manifest
from wsp.jsonio import write_json
from wsp.paths import (BUILDER_PY, EVAL_CONFIG, LOOP_CONFIG, META_JSON, OPEN_TORCH_CONFIG, WEIGHTS_NPZ,
                       WEIGHTS_PT, WRITE_CONFIG, WRITE_RUNS)
from wsp.scoring.predict import clip_batches, device, prediction_rows, write_preds
from wsp.scoring.score import score_run

MAX_FIXES = 2          # times a round may send a run error back before the loop stops


class NoNetwork(Exception):
    """The reply could not be turned into a working network."""


# ---------------------------------------------------------------- containers
class OwnContainer:
    """Writer designs the module: build_model() + set_weights(model), run in the open_torch sandbox."""
    kind = "open_torch"

    def __init__(self, task_cfg: dict, inp: dict):
        from wsp import open_torch
        self.ot = open_torch
        allcfg = load_yaml(OPEN_TORCH_CONFIG)
        self.task_key = task_cfg["open_torch_task"]
        self.tcfg = allcfg["tasks"][self.task_key]
        self.cfg = {**allcfg, "t_frames": int(inp["t_frames"]), "img_size": int(inp["img_size"])}
        self.heads = {h: list(c) for h, c in self.tcfg["heads"].items()}
        self.max_tokens = int(allcfg["max_tokens"])
        self.t_frames, self.img_size = self.cfg["t_frames"], self.cfg["img_size"]

    def prompts(self):
        return self.ot.render_torch_prompt(self.task_key, cfg=self.cfg)

    def materialize(self, text: str, rdir: Path) -> dict:
        blocks = answer.code_blocks(text, "python")
        if not blocks:
            raise NoNetwork("the reply has no ```python``` code block")
        rand = rdir / "random"
        try:
            info = self.ot.materialize(blocks[-1], rdir, rand, self.tcfg, int(self.cfg["max_params"]),
                                       self.t_frames, self.img_size)
        except (ValueError, SyntaxError) as e:
            raise NoNetwork(str(e)) from e
        meta = {"arch": "open_torch", "heads": self.heads, "single_tensor": bool(self.tcfg["single_tensor"]),
                "model_cfg": {"t_frames": self.t_frames, "img_size": self.img_size}, **info}
        write_json(rand / META_JSON, {**meta, "arm": "random", "seed": 0})
        return meta

    def load(self, rdir: Path):
        return runs.load_net(rdir)


class FixedContainer:
    """TimeSformer-S with a fixed architecture: the writer returns every weight from build_weights()."""
    kind = "timesformer"

    def __init__(self, task_cfg: dict, inp: dict):
        from wsp import write_harness as wh
        self.wh = wh
        cfg = load_yaml(WRITE_CONFIG)
        exp, size = task_cfg["fixed"]["exp"], task_cfg["fixed"]["size"]
        self.exp_cfg, self.task = cfg["experiments"][exp], cfg["experiments"][exp][size]
        self.model_cfg = {**cfg["model"], "t_frames": int(inp["t_frames"]), "img_size": int(inp["img_size"])}
        self.heads = {h: list(c) for h, c in self.task["heads"].items()}
        self.prompt_texts, self.prompt_sha = wh.load_write_prompts(cfg["prompt_version"])
        self.code_block = cfg.get("code_block", "python")
        self.max_tokens = int(cfg["max_tokens"])
        self.timeout = int(cfg.get("builder_timeout_s", 60))
        self.t_frames, self.img_size = self.model_cfg["t_frames"], self.model_cfg["img_size"]

    def prompts(self):
        user = self.wh.render_scratch(self.prompt_texts["scratch"], self.exp_cfg, self.task, self.model_cfg)
        return self.prompt_texts["system"], user, self.prompt_sha

    def materialize(self, text: str, rdir: Path) -> dict:
        from wsp.models import temporal_vit as tvit
        from wsp.writing import exec_builder, head_dims
        blocks = answer.code_blocks(text, self.code_block)
        if not blocks:
            raise NoNetwork(f"the reply has no ```{self.code_block}``` code block")
        try:
            W = exec_builder(blocks[-1], "build_weights", timeout=self.timeout)
            tvit.load_weights_into_model(tvit.build_model(self.model_cfg, heads=head_dims(self.task)), W)
        except Exception as e:                      # the builder's own errors (shape, key, sandbox exit) go back
            raise NoNetwork(f"{type(e).__name__}: {e}") from e
        runs.write_files(rdir, {BUILDER_PY: blocks[-1]})
        np.savez_compressed(rdir / WEIGHTS_NPZ, **W)
        st = runs.weight_stats(W)
        return {"arch": "timesformer", "heads": self.heads, "model_cfg": self.model_cfg,
                "total_params": st["total_params"], "nonzero_params": st["nonzero_params"]}

    def load(self, rdir: Path):
        return runs.load_timesformer(rdir, self.model_cfg, self.heads)    # meta.json is written after scoring


CONTAINERS = {"open_torch": OwnContainer, "timesformer": FixedContainer}


# ---------------------------------------------------------------- scoring
def predict_and_score(nets: dict, binding: dict, run_prefix: str, out_dirs: dict, eval_cfg: dict,
                      t_frames: int, img_size: int, batch_size: int, device) -> dict:
    """Decode one eval set once and score every net on it. nets: name -> (container, model)."""
    head, set_name, task, subset = binding["head"], binding["set"], binding["task"], binding.get("subset")
    df, _ = read_manifest(set_name)
    if subset is not None:
        df = df[df["subset"] == subset].reset_index(drop=True)
    rows = {k: [] for k in nets}
    with torch.no_grad():
        for batch, x in clip_batches(df, t_frames, img_size, batch_size, device):
            for k, (cont, model) in nets.items():
                rows[k] += prediction_rows(batch["clip_id"], runs.head_logits(model, x, head), cont.heads[head])
    out = {}
    for k in nets:
        tag = f"{set_name}{'_sub' + subset if subset else ''}_{head}"
        pred_csv = write_preds(rows[k], out_dirs[k] / f"preds_{tag}.csv", df, t_frames, img_size)
        out[k] = score_run(pred_csv, set_name, task, subset, f"{run_prefix}_{k}_{tag}", eval_cfg)
    return out


def render_results(scored: list[tuple[str, list[str], str, dict]]) -> tuple[str, int]:
    """The feedback the writer sees: results only, per output head."""
    parts, n = [], 0
    for head, classes, task, m in scored:
        n = max(n, int(m["n"]))
        conf = m["confusion"]
        assigned = {pc: sum(int(conf[tc][pc]) for tc in classes) for pc in classes}
        lines = [f"Output `{head}`: balanced accuracy {m['balanced_accuracy']:.3f} (chance {1 / len(classes):.3f}), "
                 f"accuracy {m['accuracy']:.3f}"]
        if task == "binary" and m.get("auroc") is not None:
            lines.append(f"AUROC of your `{classes[1]}` probability: {m['auroc']:.3f} (0.5 means it does not rank clips)")
        w = max(12, *(len(c) for c in classes)) + 2
        lines.append(f"{'class':{w}s}{'recall':>8s}{'clips you assigned to it':>28s}")
        lines += [f"{c:{w}s}{m['recall'].get(c, 0.0):8.3f}{assigned[c]:28d}" for c in classes]
        lines.append("Confusion matrix (rows: true class, columns: your prediction):")
        lines.append(" " * w + "".join(f"{c[:12]:>14s}" for c in classes))
        lines += [f"{tc:{w}s}" + "".join(f"{int(conf[tc][pc]):14d}" for pc in classes) for tc in classes]
        parts.append("\n".join(lines))
    return "\n\n".join(parts), n


# ---------------------------------------------------------------- the loop
def _respond_until_network(reader, system, messages, cont, rdir: Path, log: list) -> dict | None:
    """Ask, build the network; on a run error send the error back (up to MAX_FIXES times). Returns meta or None."""
    for attempt in range(MAX_FIXES + 1):
        turn = reader.respond(system, messages)
        sfx = "" if attempt == 0 else f"_fix{attempt}"
        (rdir / f"prompt{sfx}.md").write_text(str(messages[-1]["content"]) + "\n")
        (rdir / f"reply{sfx}.md").write_text(turn.text + "\n")
        write_json(rdir / f"raw_response{sfx}.json", turn.raw)
        messages.append(turn.as_message())
        log.append({"attempt": attempt, "stop": turn.stop, "usage": turn.raw.get("usage", {})})
        try:
            return cont.materialize(turn.text, rdir)
        except NoNetwork as e:
            log[-1]["error"] = str(e)[:4000]
            messages.append({"role": "user", "content": (
                f"Your code could not be run:\n\n{str(e)[:3000]}\n\n"
                "Reply with the corrected complete code in a single ```python``` block.")})
    return None


def run_loop(writer: str, container: str, task: str, cfg: dict | None = None, out_root: Path = WRITE_RUNS,
             reader_obj=None, eval_cfg: dict | None = None) -> Path:
    cfg = cfg or load_yaml(LOOP_CONFIG)
    eval_cfg = load_yaml(EVAL_CONFIG) if eval_cfg is None else eval_cfg
    tcfg, inp = cfg["tasks"][task], cfg["input"]
    cont = CONTAINERS[cfg["containers"][container]["kind"]](tcfg, inp)
    reader_obj, rinfo = readers.resolve(writer, cont.max_tokens, reader=reader_obj)
    system, user, prompt_sha = cont.prompts()
    # feedback_last.md: optional wording before the final revision (loop_v1 has none and uses feedback.md throughout)
    fb = prompt.read_set(cfg["prompt_version"], ("feedback", "feedback_last"), optional=True)[0]
    fb_tpl, fb_last = fb["feedback"], fb.get("feedback_last", fb["feedback"])
    rounds, bs, dev = int(cfg["rounds"]), int(cfg["batch_size"]), device()

    tag = f"{writer}_{runs.stamp()}"
    out_dir = Path(out_root) / f"loop_{container}_{task}" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    runs.write_files(out_dir, {"system.md": system})
    base = {"writer": writer, "reader_cfg": rinfo, "container": container, "task": task, "prompt_sha256": prompt_sha,
            "loop_prompt_version": cfg["prompt_version"], "rounds": rounds, "input": inp}
    messages = [{"role": "user", "content": user}]
    history = []
    for k in range(rounds + 1):
        rdir = out_dir / f"round{k}"
        rdir.mkdir(parents=True, exist_ok=True)
        log: list = []
        meta = _respond_until_network(reader_obj, system, messages, cont, rdir, log)
        if meta is None:
            history.append({"round": k, "error": log[-1].get("error", "no network"), "attempts": log})
            print(f"round {k}: no working network after {MAX_FIXES} fixes; stopping", flush=True)
            break
        meta = {**base, **meta, "round": k, "attempts": log}
        model = cont.load(rdir).to(dev).eval()
        scored = []
        for b in tcfg["feedback"]:
            m = predict_and_score({"w": (cont, model)}, b, f"loopval_{container}_{task}_{tag}_r{k}", {"w": rdir},
                                  eval_cfg, cont.t_frames, cont.img_size, bs, dev)["w"]
            scored.append((b["head"], cont.heads[b["head"]], b["task"], m))
        text, n = render_results(scored)
        (rdir / "feedback_results.txt").write_text(text + "\n")
        meta["val"] = {h: {"balanced_accuracy": m["balanced_accuracy"], "auroc": m.get("auroc"),
                           "recall": m["recall"]} for h, _, _, m in scored}
        write_json(rdir / META_JSON, meta)
        history.append({"round": k, "val": meta["val"], "nonzero_params": meta.get("nonzero_params"),
                        "total_params": meta.get("total_params")})
        print(f"round {k}: " + "  ".join(f"{h} bal_acc={v['balanced_accuracy']:.3f}" for h, v in meta["val"].items()),
              flush=True)
        if k < rounds:
            tpl = fb_last if k + 1 == rounds else fb_tpl
            messages.append({"role": "user", "content": tpl.format(round=k, remaining=rounds - k, n=n, results=text,
                                                                  revision=k + 1, rounds=rounds,
                                                                  after=rounds - k - 1)})
        del model
    write_json(out_dir / "loop_summary.json", {**base, "history": history})
    score_rounds_on_test(out_dir, cont, tcfg, eval_cfg, bs, dev)
    return out_dir


def score_rounds_on_test(out_dir: Path, cont, tcfg: dict, eval_cfg: dict, bs: int, device) -> None:
    """After the loop: score every round (and round 0's random-weight twin, for the own container) on the test sets."""
    rdirs = sorted((d for d in out_dir.glob("round*") if (d / META_JSON).exists()), key=lambda d: int(d.name[5:]))
    nets, dirs = {}, {}
    for d in rdirs:
        nets[d.name], dirs[d.name] = (cont, cont.load(d).to(device).eval()), d
    if cont.kind == "open_torch" and rdirs and (rdirs[0] / "random" / WEIGHTS_PT).exists():
        nets["round0_random"], dirs["round0_random"] = (cont, cont.load(rdirs[0] / "random").to(device).eval()), \
            rdirs[0] / "random"
    rows = []
    prefix = f"loop_{out_dir.parent.name.removeprefix('loop_')}_{out_dir.name}"
    for b in tcfg["test"]:
        for k, m in predict_and_score(nets, b, prefix, dirs, eval_cfg, cont.t_frames, cont.img_size, bs, device).items():
            rows.append({"round": k, "head": b["head"], "set": b["set"], "subset": b.get("subset") or "",
                         "balanced_accuracy": m["balanced_accuracy"], "auroc": m.get("auroc"), "n": m["n"]})
    pd.DataFrame(rows).to_csv(out_dir / "test_scores.csv", index=False, lineterminator="\n")
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
