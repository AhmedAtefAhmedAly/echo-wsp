"""Weight-writing and weight-editing harness for the 4 TimeSformer-S echo experiments.

Prompts live in `prompts/<prompt_version>/{system,scratch,edit,review}.md` (never hardcoded here).
Protocol:
- No training data, no fitting/optimization (enforced by prompt + `wsp.guard.BUILDER` + frozen Apptainer sandbox
  with a tight timeout).
- Round 0 (pure one-shot) and Round 1 (after 1 review of the produced weights) are saved separately.
- Edit arm: fresh conversation receives ONLY `W_small` (never the small-task builder code).
"""
import inspect
from pathlib import Path

import numpy as np

from wsp import answer, prompt, readers, runs
from wsp.config import load_yaml
from wsp.jsonio import write_json
from wsp.models import temporal_vit as tvit
from wsp.paths import BUILDER_PY, WEIGHTS_NPZ, WRITE_CONFIG, WRITE_RUNS
from wsp.weight_diff import compute_weight_diff
from wsp.writing import exec_builder, format_heads, head_dims, summarize_weights

PROMPT_FILES = ("system", "scratch", "edit", "review")


def load_write_prompts(version: str) -> tuple[dict[str, str], str]:
    return prompt.read_set(version, PROMPT_FILES)


def _model_source_snippet() -> str:
    return "\n\n".join([
        inspect.getsource(tvit.MultiHeadSelfAttention),
        inspect.getsource(tvit.TimeSformerBlock),
        inspect.getsource(tvit.TimeSformer),
    ])


def _format_spec(spec: dict[str, tuple[int, ...]]) -> str:
    total = sum(int(np.prod(s)) for s in spec.values())
    lines = [f"  {k}: {list(s)}" for k, s in spec.items()]
    return f"Total parameters: {total:,}\n" + "\n".join(lines)


def _ln_note(model_cfg: dict) -> str:
    return "pre-LayerNorm ENABLED" if model_cfg.get("use_layernorm", False) else "LayerNorm DISABLED"


def render_scratch(scratch_tpl: str, exp_cfg: dict, task_cfg: dict, model_cfg: dict) -> str:
    """The from-scratch task prompt for one task of configs/write_exp.yaml on a TimeSformer-S of `model_cfg`."""
    grid = model_cfg["img_size"] // model_cfg["patch_size"]
    return scratch_tpl.format(
        ln_note=_ln_note(model_cfg), exp_description=exp_cfg["description"], prompt_hint=task_cfg["prompt_hint"],
        head_lines=format_heads(task_cfg), t_frames=model_cfg["t_frames"], img_size=model_cfg["img_size"],
        img_size_minus_1=model_cfg["img_size"] - 1, patch_size=model_cfg["patch_size"],
        grid=grid, last_patch=grid * grid - 1, model_source=_model_source_snippet(),
        spec_text=_format_spec(tvit.state_spec(tvit.build_model(model_cfg, heads=head_dims(task_cfg)))),
    )


def summarize_active_structure(W: dict[str, np.ndarray]) -> str:
    """Summarize active channels and head row norms/biases/top channels (purely from weight tensors)."""
    lines = []
    if "patch_embed.weight" in W:
        pe = W["patch_embed.weight"]
        act = np.flatnonzero(np.linalg.norm(pe, axis=1) > 1e-6)
        lines.append(f"  patch_embed active output channels ({len(act)}): {act[:32].tolist()}")
    if "pos_spatial" in W:
        ps = W["pos_spatial"]
        act = np.flatnonzero(np.linalg.norm(ps, axis=0) > 1e-6)
        lines.append(f"  pos_spatial active channels ({len(act)}): {act[:32].tolist()}")
    for k in sorted(W):
        if k.startswith("heads.") and k.endswith(".weight"):
            hname = k[len("heads."):-len(".weight")]
            hw = W[k]
            hb = W.get(f"heads.{hname}.bias", np.zeros(hw.shape[0], dtype=np.float32))
            lines.append(f"  head '{hname}' ({hw.shape[0]} outputs):")
            for i in range(hw.shape[0]):
                row = hw[i]
                pos_s = float(row[row > 0].sum())
                neg_s = float(row[row < 0].sum())
                top_idx = np.argsort(-np.abs(row))[:6]
                top_str = ", ".join(f"ch{int(j)}:{row[j]:+.2f}" for j in top_idx if abs(row[j]) > 1e-6)
                lines.append(
                    f"    row {i}: bias={float(hb[i]):+.3f} l2={float(np.linalg.norm(row)):.3f} "
                    f"pos_sum={pos_s:+.2f} neg_sum={neg_s:+.2f} top=[{top_str}]"
                )
    return "\n".join(lines) if lines else "  (no active channels)"


def _save_round(round_dir: Path, meta: dict, prompt_text: str, turn, code: str | None,
                weights: dict[str, np.ndarray]) -> dict:
    return runs.save_round(round_dir, meta, {"prompt.md": prompt_text, "reply.md": turn.text, BUILDER_PY: code,
                                             "raw_response.json": turn.raw}, weights)


def _write_diffs(round_dir: Path, W_curr, W_base=None, W_prev=None) -> None:
    for name, ref in (("diff.json", W_base), ("diff_vs_prev.json", W_prev)):
        if ref is not None:
            write_json(round_dir / name, compute_weight_diff(ref, W_curr))


def _run_rounds(
    out_dir: Path,
    base_meta: dict,
    prompts: dict[str, str],
    prompt0: str,
    fn_name: str,
    heads: dict[str, int],
    cfg: dict,
    reader_obj,
    W_base: dict[str, np.ndarray] | None = None,
    executor=None,
) -> Path:
    model_cfg = cfg["model"]
    code_lang = cfg.get("code_block", "python")
    timeout = int(cfg.get("builder_timeout_s", 60))
    max_rev = int(cfg.get("max_revisions", 1))
    run_fn = executor or (lambda c, f, a: exec_builder(c, f, arg=a, timeout=timeout))

    def _build(code_str: str) -> dict[str, np.ndarray]:
        arg = {k: v.copy() for k, v in W_base.items()} if W_base is not None else None
        w = run_fn(code_str, fn_name, arg)
        tvit.load_weights_into_model(tvit.build_model(model_cfg, heads=heads), w)
        return w

    def _meta(turn, rnd, **extra):
        return {**base_meta, "round": rnd, **extra, "stop": turn.stop, "usage": turn.raw.get("usage", {})}

    messages = [{"role": "user", "content": prompt0}]
    turn = reader_obj.respond(prompts["system"], messages)
    blocks = answer.code_blocks(turn.text, code_lang)
    if not blocks:
        raise RuntimeError(f"LLM round0 reply contained no ```{code_lang} block (stop={turn.stop})")
    W_curr = _build(blocks[0])
    r0_dir = out_dir / "round0"
    _save_round(r0_dir, _meta(turn, 0), prompt0, turn, blocks[0], W_curr)
    _write_diffs(r0_dir, W_curr, W_base=W_base)

    sig = ("build_weights() -> dict[str, np.ndarray]" if fn_name == "build_weights"
           else "edit_weights(W_small: dict[str, np.ndarray]) -> dict[str, np.ndarray]")
    final_round, n_revisions = 0, 0
    for rev in range(1, max_rev + 1):
        messages.append(turn.as_message())
        r_prompt = prompts["review"].format(
            fn_signature=sig,
            weights_summary=summarize_weights(W_curr),
            active_summary=summarize_active_structure(W_curr),
        )
        messages.append({"role": "user", "content": r_prompt})
        turn = reader_obj.respond(prompts["system"], messages)
        blocks = answer.code_blocks(turn.text, code_lang)
        r_dir = out_dir / f"round{rev}"
        if not blocks:
            _save_round(r_dir, _meta(turn, rev, revised=False), r_prompt, turn, None, W_curr)
            _write_diffs(r_dir, W_curr, W_base=W_base)
            break
        W_prev = W_curr
        W_curr = _build(blocks[0])
        n_revisions += 1
        final_round = rev
        _save_round(r_dir, _meta(turn, rev, revised=True), r_prompt, turn, blocks[0], W_curr)
        _write_diffs(r_dir, W_curr, W_base=W_base, W_prev=W_prev)

    runs.write_summary(out_dir, final_round, n_revisions)
    return out_dir


def _init_context(cfg, reader_name, reader_obj):
    prompts, prompt_sha = load_write_prompts(cfg["prompt_version"])
    reader_name = reader_name or cfg["reader"]
    reader_obj, rinfo = readers.resolve(reader_name, cfg["max_tokens"], reader=reader_obj)
    return prompts, prompt_sha, reader_name, reader_obj, rinfo


def _base_meta(cfg, exp_name, arm, size, task_cfg, reader_name, rinfo, prompt_sha, **extra) -> dict:
    return {
        "exp": exp_name, "arm": arm, "size": size, "task_name": task_cfg["name"], **extra,
        "heads": task_cfg["heads"], "regression": bool(task_cfg.get("regression", False)),
        "reader": reader_name, "reader_cfg": rinfo, "model_cfg": cfg["model"],
        "prompt_version": cfg["prompt_version"], "prompt_sha256": prompt_sha,
    }


def run_from_scratch(
    exp_name: str,
    size: str,
    reader_name: str | None = None,
    cfg: dict | None = None,
    out_root: Path = WRITE_RUNS,
    reader_obj=None,
    executor=None,
) -> Path:
    cfg = cfg or load_yaml(WRITE_CONFIG)
    exp_cfg = cfg["experiments"][exp_name]
    task_cfg = exp_cfg[size]
    prompts, prompt_sha, reader_name, reader_obj, rinfo = _init_context(cfg, reader_name, reader_obj)
    prompt0 = render_scratch(prompts["scratch"], exp_cfg, task_cfg, cfg["model"])
    out_dir = Path(out_root) / exp_name / "independent" / f"{task_cfg['name']}_{reader_name}_{runs.stamp()}"
    base_meta = _base_meta(cfg, exp_name, "independent", size, task_cfg, reader_name, rinfo, prompt_sha)
    return _run_rounds(out_dir, base_meta, prompts, prompt0, "build_weights", head_dims(task_cfg), cfg, reader_obj,
                       executor=executor)


def run_edit(
    exp_name: str,
    small_round_dir: Path,
    reader_name: str | None = None,
    cfg: dict | None = None,
    out_root: Path = WRITE_RUNS,
    reader_obj=None,
    executor=None,
) -> Path:
    cfg = cfg or load_yaml(WRITE_CONFIG)
    exp_cfg, model_cfg = cfg["experiments"][exp_name], cfg["model"]
    small_cfg, big_cfg = exp_cfg["small"], exp_cfg["big"]
    big_heads = head_dims(big_cfg)
    prompts, prompt_sha, reader_name, reader_obj, rinfo = _init_context(cfg, reader_name, reader_obj)
    small_round_dir = Path(small_round_dir)
    W_small = runs.load_npz(small_round_dir / WEIGHTS_NPZ, dtype=np.float32)
    prompt0 = prompts["edit"].format(
        ln_note=_ln_note(model_cfg), exp_description=exp_cfg["description"],
        small_name=small_cfg["name"], small_hint=small_cfg["prompt_hint"], small_head_lines=format_heads(small_cfg),
        big_name=big_cfg["name"], big_hint=big_cfg["prompt_hint"], big_head_lines=format_heads(big_cfg),
        model_source=_model_source_snippet(), weights_summary=summarize_weights(W_small),
        active_summary=summarize_active_structure(W_small),
        big_spec_text=_format_spec(tvit.state_spec(tvit.build_model(model_cfg, heads=big_heads))),
    )
    out_dir = Path(out_root) / exp_name / "edit" / f"{big_cfg['name']}_{reader_name}_{runs.stamp()}"
    base_meta = _base_meta(cfg, exp_name, "edit", "big", big_cfg, reader_name, rinfo, prompt_sha,
                           small_round_dir=str(small_round_dir))
    return _run_rounds(out_dir, base_meta, prompts, prompt0, "edit_weights", big_heads, cfg, reader_obj,
                       W_base=W_small, executor=executor)
