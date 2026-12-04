"""Open-architecture weight-space programming harness, runtime model loader and checkpoint loader. The static model guard is
wsp.guard.MODEL and the zero-data inspector is wsp.inspect_net.

Protocol:
  - The LLM supplies two code blocks:
      1. `model.py` defining `build_model() -> torch.nn.Module` (pure neural network, zero buffers, <= max_params).
      2. `builder.py` defining `build_weights() -> dict[str, np.ndarray]` (executed inside the frozen Apptainer sandbox).
  - Automated validation errors (AST guard, key/shape mismatch, sandbox runtime error, batch-dependence) are fed back
    for up to `max_error_retries` bug-fix turns so minor mistakes never abort a run.
  - `round0` saves the first valid one-shot network & weights.
  - If `max_revisions >= 1`, the LLM receives a zero-data circuit diagnostic (`inspect_open_network`: parameter stats,
    analytic gain/sector/motion logit table, random-noise win shares, and `7x7` input-Jacobian spatial maps per class)
    so it can see what its programmed network actually computes and optionally revise (`round1`, ...) or reply `KEEP`.
"""
import ast
import builtins
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from wsp import answer, guard, prompt, readers, runs
from wsp.config import load_yaml
from wsp.guard import MODEL_IMPORTS
from wsp.inspect_net import inspect_open_network, verify_open_forward
from wsp.jsonio import write_json
from wsp.models import temporal_vit as tvit
from wsp.paths import BUILDER_PY, MODEL_PY, OPEN_WRITE_CONFIG, WEIGHTS_NPZ, WRITE_RUNS
from wsp.runs import head_logits
from wsp.writing import exec_builder, format_heads

PROMPT_FILES = ("system", "scratch", "review")
_SAFE_BUILTINS = {
    name: getattr(builtins, name)
    for name in (
        "abs", "all", "any", "bool", "callable", "classmethod", "dict", "divmod", "enumerate",
        "Exception", "AssertionError", "RuntimeError", "TypeError", "ValueError", "filter",
        "float", "int", "isinstance", "issubclass", "iter", "len", "list", "map", "max", "min",
        "next", "object", "pow", "property", "range", "reversed", "round", "set", "slice",
        "sorted", "staticmethod", "str", "sum", "super", "tuple", "zip", "__build_class__",
    )
}


def load_open_prompts(version: str) -> tuple[dict[str, str], str]:
    return prompt.read_set(version, PROMPT_FILES, optional=True)


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0 or name not in MODEL_IMPORTS:
        raise ImportError(f"import {name!r} is not allowed in model.py")
    return builtins.__import__(name, globals, locals, fromlist, level)


def instantiate_open_model(model_code: str, max_params: int = 10_000_000) -> nn.Module:
    """Validate and execute `model.py`, returning a verified `build_model()` instance."""
    guard.scan(model_code, guard.MODEL)
    ns = {"__builtins__": {**_SAFE_BUILTINS, "__import__": _safe_import}, "__name__": "open_model"}
    exec(compile(model_code, f"<{MODEL_PY}>", "exec"), ns, ns)
    fn = ns.get("build_model")
    if not callable(fn):
        raise ValueError("model.py must define a callable build_model()")
    model = fn()
    if not isinstance(model, nn.Module):
        raise ValueError(f"build_model() must return an nn.Module, got {type(model).__name__}")
    buffers = dict(model.named_buffers())
    if buffers:
        raise ValueError(f"model must not register buffers (found {list(buffers)[:5]})")
    total_params = sum(p.numel() for p in model.parameters())
    if total_params < 1 or total_params > max_params:
        raise ValueError(f"model parameter count {total_params:,} outside allowed [1, {max_params:,}]")
    return model


def _top_level_defs(code: str) -> set[str]:
    tree = ast.parse(code)
    return {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}


def extract_open_blocks(text: str, lang: str = "python", prev_model_code: str | None = None) -> tuple[str, str]:
    """Extract (`model.py`, `builder.py`) blocks; on review turns, allows a single `build_weights` block reusing `prev_model_code`."""
    blocks = answer.code_blocks(text, lang)
    parsed = []
    for b in blocks:
        parsed.append((b, _top_level_defs(b)))
    model_blocks = [b for b, defs in parsed if "build_model" in defs]
    builder_blocks = [b for b, defs in parsed if "build_weights" in defs]
    if prev_model_code is not None and len(model_blocks) == 0 and len(builder_blocks) == 1:
        return prev_model_code, builder_blocks[0]
    if len(model_blocks) != 1 or len(builder_blocks) != 1:
        raise ValueError(
            f"expected 1 build_model block and 1 build_weights block, found "
            f"{len(model_blocks)} and {len(builder_blocks)} across {len(blocks)} code blocks"
        )
    if model_blocks[0] is builder_blocks[0]:
        raise ValueError("build_model and build_weights must be in two separate python code blocks")
    return model_blocks[0], builder_blocks[0]


def load_checkpoint(run_dir: Path) -> nn.Module:
    """Load `model.py` + `weights.npz` from an open-architecture run directory."""
    run_dir = Path(run_dir)
    meta = runs.read_meta(run_dir)
    model = instantiate_open_model((run_dir / MODEL_PY).read_text(), max_params=int(meta.get("max_params", 10_000_000)))
    tvit.load_weights_into_model(model, runs.load_npz(run_dir / WEIGHTS_NPZ))
    return model


def save_open_round(
    round_dir: Path,
    base_meta: dict,
    model_code: str,
    builder_code: str | None,
    weights: dict[str, np.ndarray],
    diagnostic: str,
    prompt_text: str = "",
    reply_text: str = "",
    raw_response: dict | None = None,
) -> dict:
    return runs.save_round(round_dir, base_meta, {
        "prompt.md": prompt_text or None, "reply.md": reply_text or None, "raw_response.json": raw_response,
        MODEL_PY: model_code, BUILDER_PY: builder_code, "diagnostic.txt": diagnostic,
    }, weights)


def render_scratch(scratch_tpl: str, cfg: dict, exp_name: str) -> str:
    """The one-shot task prompt for one experiment of configs/open_write_exp.yaml."""
    exp_cfg, in_cfg, max_params = cfg["experiments"][exp_name], cfg["input"], int(cfg["max_params"])
    classes = list(next(iter(exp_cfg["heads"].values())))
    return scratch_tpl.format(
        exp_description=exp_cfg["description"],
        prompt_hint=exp_cfg["prompt_hint"],
        head_lines=format_heads(exp_cfg),
        n_classes=len(classes),
        last_class=len(classes) - 1,
        t_frames=in_cfg["t_frames"],
        last_frame=in_cfg["t_frames"] - 1,
        img_size=in_cfg["img_size"],
        img_size_minus_1=in_cfg["img_size"] - 1,
        max_params=max_params,
        max_params_str=f"{max_params:,}",
    )


def validate(model_code: str, builder_code: str, max_params: int, classes: list[str], in_cfg: dict, head_name: str,
             run_fn):
    """Build the network from `model_code`, fill it with the weights of `builder_code` (run by `run_fn`), check its
    forward pass and inspect it. Returns (model_code, builder_code, model, weights, diagnostic)."""
    model = instantiate_open_model(model_code, max_params=max_params)
    weights = run_fn(builder_code, "build_weights", None)
    tvit.load_weights_into_model(model, weights)
    verify_open_forward(model, len(classes), in_cfg["t_frames"], in_cfg["img_size"], head_name=head_name)
    diag = inspect_open_network(model, weights, classes, in_cfg["t_frames"], in_cfg["img_size"], head_name=head_name)
    return model_code, builder_code, model, weights, diag


def builder_runner(cfg: dict, executor=None):
    """(code, fn_name, arg) -> weights: the sandboxed builder with the config's timeout, unless `executor` is given."""
    timeout = int(cfg.get("builder_timeout_s", 60))
    return executor or (lambda c, f, a: exec_builder(c, f, arg=a, timeout=timeout))


def base_meta(cfg: dict, exp_name: str, reader_name: str, rinfo: dict, prompt_sha: str) -> dict:
    exp_cfg, in_cfg = cfg["experiments"][exp_name], cfg["input"]
    return {
        "arch": "open", "exp": exp_name, "arm": "independent", "size": "oneshot",
        "task_name": exp_cfg["task_name"], "heads": exp_cfg["heads"],
        "regression": bool(exp_cfg.get("regression", False)),
        "reader": reader_name, "reader_cfg": rinfo,
        "model_cfg": {"t_frames": in_cfg["t_frames"], "img_size": in_cfg["img_size"]},
        "max_params": int(cfg["max_params"]),
        "prompt_version": cfg["prompt_version"], "prompt_sha256": prompt_sha,
    }


def _query_with_bug_retries(
    reader_obj,
    system_prompt: str,
    messages: list[dict],
    code_lang: str,
    max_params: int,
    classes: list[str],
    in_cfg: dict,
    head_name: str,
    run_fn,
    max_error_retries: int,
    allow_keep: bool = False,
    prev_model_code: str | None = None,
    events: list[dict] | None = None,
):
    for attempt in range(max_error_retries + 1):
        turn = reader_obj.respond(system_prompt, messages)
        if events is not None:
            events.append({"attempt": attempt, "stop": turn.stop, "text_len": len(turn.text)})
        if allow_keep and not answer.code_blocks(turn.text, code_lang):
            return turn, None
        try:
            if turn.stop == "max_tokens":
                raise ValueError("response hit max_tokens and was cut off; write more concise code within max_tokens")
            model_code, builder_code = extract_open_blocks(turn.text, code_lang, prev_model_code=prev_model_code)
            validated = validate(model_code, builder_code, max_params, classes, in_cfg, head_name, run_fn)
            return turn, validated
        except (SyntaxError, ValueError, TypeError, AssertionError, ImportError) as e:
            if attempt >= max_error_retries:
                raise
            messages.append(turn.as_message())
            err_msg = (
                f"Your code failed automated validation (attempt {attempt + 1}/{max_error_retries + 1}):\n\n"
                f"{type(e).__name__}: {e}\n\n"
                "Fix the bug and reply with complete self-contained ```python``` code blocks (`build_model` and "
                "`build_weights`), obeying every neural-network, parameter-shape, and no-optimization rule."
            )
            messages.append({"role": "user", "content": err_msg})
            if events is not None:
                events.append({"validation_error": f"{type(e).__name__}: {e}"})
    raise RuntimeError("exhausted error retries")


def run_open_oneshot(
    exp_name: str = "open_exp1_views",
    reader_name: str | None = None,
    model_override: str | None = None,
    max_revisions: int | None = None,
    cfg: dict | None = None,
    out_root: Path = WRITE_RUNS,
    reader_obj=None,
    executor=None,
) -> Path:
    """Run open-architecture weight-space programming (`round0` one-shot + optional zero-data self-inspection `round1`)."""
    cfg = cfg or load_yaml(OPEN_WRITE_CONFIG)
    exp_cfg = cfg["experiments"][exp_name]
    in_cfg = cfg["input"]
    max_params = int(cfg["max_params"])
    max_err = int(cfg.get("max_error_retries", 3))
    max_rev = int(cfg.get("max_revisions", 1) if max_revisions is None else max_revisions)
    code_lang = cfg.get("code_block", "python")
    head_name = next(iter(exp_cfg["heads"]))
    classes = list(exp_cfg["heads"][head_name])

    prompts, prompt_sha = load_open_prompts(cfg["prompt_version"])
    reader_name = reader_name or cfg["reader"]
    reader_obj, rinfo = readers.resolve(reader_name, int(cfg["max_tokens"]), model=model_override, reader=reader_obj)
    prompt0 = render_scratch(prompts["scratch"], cfg, exp_name)
    run_fn = builder_runner(cfg, executor)
    messages = [{"role": "user", "content": prompt0}]
    events: list[dict] = []

    def ask(allow_keep: bool, prev_model_code: str | None = None):
        return _query_with_bug_retries(
            reader_obj, prompts["system"], messages, code_lang, max_params, classes, in_cfg, head_name, run_fn,
            max_error_retries=max_err, allow_keep=allow_keep, prev_model_code=prev_model_code, events=events,
        )

    def save(r_dir, turn, rnd, p_text, model_code, builder_code, weights, diag, **extra):
        save_open_round(r_dir, {**meta, "round": rnd, **extra, "stop": turn.stop, "usage": turn.raw.get("usage", {})},
                        model_code, builder_code, weights, diag, prompt_text=p_text, reply_text=turn.text,
                        raw_response=turn.raw)

    turn0, (model_code, builder_code, _, weights, diag) = ask(allow_keep=False)
    out_dir = Path(out_root) / exp_name / "independent" / f"{exp_cfg['task_name']}_{reader_name}_{runs.stamp()}"
    meta = base_meta(cfg, exp_name, reader_name, rinfo, prompt_sha)
    save(out_dir / "round0", turn0, 0, prompt0, model_code, builder_code, weights, diag)

    final_round, n_revisions = 0, 0
    curr_turn = turn0
    for rev in range(1, max_rev + 1):
        if "review" not in prompts:
            break
        messages.append(curr_turn.as_message())
        r_prompt = prompts["review"].format(diagnostic_report=diag, n_classes=len(classes))
        messages.append({"role": "user", "content": r_prompt})
        curr_turn, val_rev = ask(allow_keep=True, prev_model_code=model_code)
        r_dir = out_dir / f"round{rev}"
        if val_rev is None:
            save(r_dir, curr_turn, rev, r_prompt, model_code, None, weights, diag, revised=False)
            break
        model_code, builder_code, _, weights, diag = val_rev
        n_revisions += 1
        final_round = rev
        save(r_dir, curr_turn, rev, r_prompt, model_code, builder_code, weights, diag, revised=True)

    write_json(out_dir / "events.json", events)
    runs.write_summary(out_dir, final_round, n_revisions)
    return out_dir


def make_open_random_baseline(source_round_dir: Path, seed: int = 0, out_root: Path = WRITE_RUNS) -> Path:
    """Build a matched random-weight baseline using the exact `model.py` architecture from `source_round_dir`."""
    source_round_dir = Path(source_round_dir)
    src_meta = runs.read_meta(source_round_dir)
    model_code = (source_round_dir / MODEL_PY).read_text()
    head_name = next(iter(src_meta["heads"]))
    classes = list(src_meta["heads"][head_name])
    t_frames = src_meta["model_cfg"]["t_frames"]
    img_size = src_meta["model_cfg"]["img_size"]

    torch.manual_seed(seed)
    model = instantiate_open_model(model_code, max_params=int(src_meta["max_params"]))
    model.eval()
    g = torch.Generator().manual_seed(999)
    x_probe = torch.rand((2, t_frames, img_size, img_size), generator=g, dtype=torch.float32)
    with torch.no_grad():
        probe_out = head_logits(model, x_probe, head_name)

    fallback_inited = []
    if torch.allclose(probe_out[0], probe_out[1], atol=1e-7):
        torch.manual_seed(seed)
        with torch.no_grad():
            for pname, p in model.named_parameters():
                if p.ndim >= 2 and torch.all(p == 0):
                    nn.init.kaiming_uniform_(p, a=math.sqrt(5))
                    fallback_inited.append(pname)

    verify_open_forward(model, len(classes), t_frames, img_size, head_name=head_name)
    weights = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    diag = inspect_open_network(model, weights, classes, t_frames, img_size, head_name=head_name)

    src_run_name = f"{source_round_dir.parent.name}_{source_round_dir.name}"
    round_dir = Path(out_root) / src_meta["exp"] / "random" / f"{src_run_name}_seed{seed}" / "round0"
    save_open_round(
        round_dir,
        {
            "arch": "open",
            "exp": src_meta["exp"],
            "arm": "random",
            "size": "oneshot",
            "task_name": src_meta["task_name"],
            "heads": src_meta["heads"],
            "regression": bool(src_meta.get("regression", False)),
            "seed": seed,
            "source_round_dir": str(source_round_dir),
            "fallback_kaiming_params": fallback_inited,
            "model_cfg": src_meta["model_cfg"],
            "max_params": src_meta["max_params"],
        },
        model_code,
        None,
        weights,
        diag,
    )
    return round_dir
