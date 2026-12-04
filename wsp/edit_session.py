"""One edit session (configs/edit_session.yaml): one reader turns a five-view TimeSformer-S into a six-view one, with
the access its arm gives (code runs on W_small, the code that built W_small, or both). The investigation is
wsp.harness.converse; the session ends with one ```edit block whose `edit_weights(W_small)` is run once in the sandbox.

Writes write_runs/<exp>/edit_session/<arm>/<big task>_<reader>_<stamp>/: events.jsonl, task.md, final_answer.md,
audit.json, sandbox_stderr.log, summary.json, and round0/ (builder.py = the edit, weights.npz, meta.json) in the
layout every scorer of written networks reads."""
import numpy as np
import yaml

from wsp import answer, audit, prompt, readers, runs, sandbox
from wsp.config import load_yaml
from wsp.harness import Conversation, Log, converse, write_audit
from wsp.jsonio import write_json
from wsp.models import temporal_vit as tvit
from wsp.paths import BUILDER_PY, EDIT_SESSION_CONFIG, ROOT, WEIGHTS_NPZ, WRITE_CONFIG, WRITE_RUNS
from wsp.write_harness import _format_spec, _ln_note, _model_source_snippet, summarize_active_structure
from wsp.writing import exec_builder, format_heads, head_dims, summarize_weights

PROMPT_PARTS = ("system", "task", "builder", "access_run", "access_none")


def config() -> dict:
    return load_yaml(EDIT_SESSION_CONFIG)


def load_prompt(version: str):
    """(texts by part, protocol, sha256 of every part and the protocol as stored)."""
    texts, _ = prompt.read_set(version, PROMPT_PARTS)
    protocol_text = prompt.read(version, "protocol.yaml")
    return texts, yaml.safe_load(protocol_text), prompt.digest(*texts.values(), protocol_text)


def render_task(texts: dict, arm: dict, budget: dict, exp_cfg: dict, model_cfg: dict, W_small: dict,
                builder_code: str | None) -> str:
    small, big = exp_cfg["small"], exp_cfg["big"]
    runs_allowed = int(arm["max_code_runs"]) > 0
    access = texts["access_run" if runs_allowed else "access_none"].format(max_code_runs=arm["max_code_runs"],
                                                                           **budget)
    builder = texts["builder"].format(builder_code=builder_code.strip()) if arm["show_builder"] else ""
    return texts["task"].format(
        ln_note=_ln_note(model_cfg), exp_description=exp_cfg["description"],
        small_name=small["name"], small_hint=small["prompt_hint"], small_head_lines=format_heads(small),
        big_name=big["name"], big_hint=big["prompt_hint"], big_head_lines=format_heads(big),
        t_frames=model_cfg["t_frames"], img_size=model_cfg["img_size"], model_source=_model_source_snippet(),
        weights_summary=summarize_weights(W_small), active_summary=summarize_active_structure(W_small),
        big_spec_text=_format_spec(tvit.state_spec(tvit.build_model(model_cfg, heads=head_dims(big)))),
        builder_section=builder, access_section=access,
    ).strip()


def apply_edit(code: str, W_small: dict, big_heads: dict, model_cfg: dict, timeout: int) -> dict:
    """Run edit_weights(W_small) once in the sandbox and check the result loads into the six-view network."""
    W = exec_builder(code, "edit_weights", arg={k: v.copy() for k, v in W_small.items()}, timeout=timeout)
    tvit.load_weights_into_model(tvit.build_model(model_cfg, heads=big_heads), W)
    if not all(np.isfinite(v).all() for v in W.values()):
        raise ValueError("edit returned non-finite values")
    return W


def run(arm_name: str, base: str, reader_key: str | None = None, cfg: dict | None = None, reader=None,
        out_root=WRITE_RUNS):
    cfg = cfg or config()
    wcfg = load_yaml(WRITE_CONFIG)
    exp_cfg, model_cfg = wcfg["experiments"][cfg["exp"]], wcfg["model"]
    arm, budget = cfg["arms"][arm_name], cfg["budget"]
    base_dir = ROOT / cfg["bases"][base]
    big = exp_cfg["big"]
    big_heads = head_dims(big)
    reader_key = reader_key or cfg["reader"]
    texts, protocol, prompt_sha = load_prompt(cfg["prompt_version"])
    reader, rinfo = readers.resolve(reader_key, int(budget["max_tokens"]), reader=reader)
    box = sandbox.config()
    image_sha = sandbox.verify_image(box)
    deny = audit.deny_strings(model_names=False)
    W_small = runs.load_npz(base_dir / WEIGHTS_NPZ, dtype=np.float32)
    builder_code = (base_dir / BUILDER_PY).read_text() if arm["show_builder"] else None
    task = render_task(texts, arm, budget, exp_cfg, model_cfg, W_small, builder_code)
    conv_budget = {**budget, "max_code_runs": int(arm["max_code_runs"])}

    rdir = out_root / cfg["exp"] / "edit_session" / arm_name / f"{big['name']}_{reader_key}_{runs.stamp()}"
    rdir.mkdir(parents=True)
    (rdir / "task.md").write_text(task + "\n")
    meta = {"exp": cfg["exp"], "arm": f"edit_session_{arm_name}", "edit_arm": arm_name, "base": base,
            "size": "big", "task_name": big["name"], "small_round_dir": str(base_dir), "heads": big["heads"],
            "regression": False, "reader": reader_key, "reader_cfg": rinfo, "model_cfg": model_cfg,
            "prompt_version": cfg["prompt_version"], "prompt_sha256": prompt_sha, "image_sha256": image_sha,
            "access": arm, "budget": conv_budget, "round": 0, "status": "running"}
    conv, data_image = Conversation(), rdir / "data.sqfs"
    with Log(rdir / "events.jsonl") as log:
        try:
            sandbox.pack_data(base_dir, data_image)
            converse(reader, texts["system"], task, data_image, protocol, conv_budget, deny, log, box, conv)
            meta["status"] = conv.status
            if conv.final is not None:
                (rdir / "final_answer.md").write_text(conv.final)
                code = answer.code_blocks(conv.final, protocol["final_block"])[0]
                try:
                    W = apply_edit(code, W_small, big_heads, model_cfg, int(budget["edit_timeout_s"]))
                    meta["status"] = "edited"
                    runs.save_round(rdir / "round0", meta, {BUILDER_PY: code, "reply.md": conv.final}, W)
                    runs.write_summary(rdir, 0, 0)
                except (ValueError, SyntaxError, KeyError, RuntimeError, sandbox.SandboxError) as e:
                    meta["status"] = "edit failed"
                    meta["edit_error"] = f"{type(e).__name__}: {str(e)[:2000]}"
                    (rdir / "edit_failed.py").write_text(code)
        except BaseException as e:  # record any failure (or Ctrl-C), then re-raise
            meta["status"] = f"error: {type(e).__name__}: {e}"
            raise
        finally:
            meta["requests"], meta["code_runs"] = conv.requests, conv.code_runs
            data_image.unlink(missing_ok=True)
            (rdir / "sandbox_stderr.log").write_text("\n".join(conv.host_stderr))
            write_audit(rdir / "audit.json", conv, deny)
            write_json(rdir / "run.json", meta)
    return rdir, meta
