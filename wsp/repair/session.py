"""One repair session: one reader, one case. The reader investigates the faulty weights with code for as long as it
needs (wsp.harness.converse, with only a hidden runaway guard), then ends with one ```repair block. Its
`repair_weights(W)` is run once in the sandbox on the faulty weights; the reader never sees what it returns.

Writes runs/repair/<case>/<run id>/: events.jsonl, task.md (the prompt as sent), final_answer.md, repair.py,
repair_delta.npz (the tensors the repair changed), run.json (settings, hashes, status, what changed), audit.json and
sandbox_stderr.log."""
import json
from pathlib import Path

import numpy as np
import yaml

from wsp import answer, audit, harness, prompt, readers, runs, sandbox
from wsp.harness import Conversation, Log, converse, new_run_id, write_audit
from wsp.repair import cases
from wsp.repair.cases import DELTA_NPZ

PROMPT_PARTS = ("system", "task")


def summary_table(W: dict) -> str:
    """One line per tensor: name, shape, mean, std, min, max, L2 norm."""
    width = max(len(k) for k in W)
    rows = [f"{'name':{width}s}  {'shape':18s} {'mean':>11s} {'std':>10s} {'min':>11s} {'max':>11s} {'norm':>10s}"]
    for k, a in W.items():
        a = np.asarray(a, dtype=np.float64)
        rows.append(f"{k:{width}s}  {str(tuple(a.shape)):18s} {a.mean():11.4g} {a.std():10.4g} {a.min():11.4g} "
                    f"{a.max():11.4g} {np.linalg.norm(a):10.4g}")
    return "\n".join(rows)


def load_prompt(version: str):
    """(system, task template, protocol, sha256 of the three as stored)."""
    texts, _ = prompt.read_set(version, PROMPT_PARTS)
    protocol_text = prompt.read(version, "protocol.yaml")
    return texts["system"], texts["task"], yaml.safe_load(protocol_text), \
        prompt.digest(texts["system"], texts["task"], protocol_text)


def render_task(template: str, cfg: dict, case: cases.Case, W: dict) -> str:
    m = cfg["models"][case.model]
    return template.format(model_name=m["name"], arch_line=m["arch_line"], model_hint=m["hint"].strip(),
                           hurt_tasks=cases.hurt_text(cfg, case),
                           architecture=cases.architecture_txt(case.model).read_text().strip(),
                           weights_summary=summary_table(W), **cfg["budget"])


def check_delta(delta: dict, W: dict) -> None:
    for k, v in delta.items():
        if v.shape != W[k].shape:
            raise ValueError(f"{k}: shape {v.shape} != {W[k].shape}")
        if not np.isfinite(v).all():
            raise ValueError(f"{k}: non-finite values")


def apply_repair(code: str, W: dict, budget: dict) -> dict:
    """Run repair_weights(W) once in the sandbox; the tensors it changed, checked."""
    delta = sandbox.run_builder(code, "repair_weights", timeout=int(budget["repair_timeout_s"]), w_small=W,
                                changed_only=True, max_mb=int(budget["repair_max_mb"]))
    check_delta(delta, W)
    return delta


def run(reader_key: str, case_key: str, reader=None, resume=None, parse=None, max_code_runs=None, last_turn=False):
    """One session, or with `resume` (a run folder whose session stopped part-way, e.g. on an API error) the
    same session continued: its logged conversation is rebuilt exactly and carried on; with `last_turn` it gets
    one more request only, told the investigation is over (wsp.harness.converse). `parse` rebuilds a logged
    response (default: the reader's provider parser; a test double passes its own)."""
    cfg = cases.config()
    case = cases.cases(cfg)[case_key]
    budget = cfg["budget"] if max_code_runs is None else {**cfg["budget"], "max_code_runs": int(max_code_runs)}
    system, template, protocol, prompt_sha = load_prompt(cfg["prompt_version"])
    reader, rinfo = readers.resolve(reader_key, int(budget["max_tokens"]), reader=reader)
    box = sandbox.config()
    image_sha = sandbox.verify_image(box)
    deny = audit.deny_strings(model_names=False)
    W = cases.load_npz(case.faulty_npz)

    replay = None
    if resume is None:
        task = render_task(template, cfg, case, W)
        run_id = new_run_id(reader_key, case.export_id)
        rdir = cases.session_root(case) / run_id
        rdir.mkdir(parents=True)
        (rdir / "task.md").write_text(task + "\n")
        meta = {"run_id": run_id, "reader": reader_key, "reader_cfg": rinfo, "case": case.key, "model": case.model,
                "export_id": case.export_id, "prompt_version": cfg["prompt_version"], "prompt_sha256": prompt_sha,
                "image_sha256": image_sha, "budget": budget, "status": "running"}
    else:
        rdir = Path(resume).resolve()                               # apptainer needs absolute paths
        meta = json.loads((rdir / "run.json").read_text())
        if (meta["reader"], meta["case"]) != (reader_key, case_key):
            raise ValueError(f"{rdir} is {meta['reader']} on {meta['case']}, not {reader_key} on {case_key}")
        if meta["status"] in ("repaired", "repair failed", "refused"):
            raise ValueError(f"{rdir} already finished ({meta['status']}): nothing to resume")
        old = meta["reader_cfg"]
        if any(old.get(k) != rinfo.get(k) for k in ("provider", "model", "effort")) and rinfo["provider"] != "custom":
            raise ValueError(f"reader settings changed since {rdir} ran: {old} vs {rinfo}")
        task = (rdir / "task.md").read_text()[:-1]                  # exactly the task it was sent
        replay = harness.replay_from_log(rdir / "events.jsonl",
                                         parse or (lambda raw: readers.turn_from_raw(rinfo["provider"], raw)))
        if last_turn and hasattr(reader, "cache"):
            reader.cache = False
        meta.setdefault("resumes", []).append({"t": runs.stamp(), "after_requests": len(replay), "last_turn": last_turn,
                                               "after_status": meta["status"], "prompt_sha256": prompt_sha,
                                               "budget": budget})
        meta["status"] = "running"
    conv, data_image = Conversation(), rdir / "data.sqfs"
    with Log(rdir / "events.jsonl") as log:
        try:
            sandbox.pack_data(case.export_dir, data_image)
            converse(reader, system, task, data_image, protocol, budget, deny, log, box, conv, replay=replay,
                     last_turn=last_turn)
            meta["status"] = conv.status
            if conv.final is not None:
                (rdir / "final_answer.md").write_text(conv.final)
                code = answer.code_blocks(conv.final, protocol["final_block"])[0]
                (rdir / "repair.py").write_text(code)
                try:
                    delta = apply_repair(code, W, budget)
                except (ValueError, KeyError, sandbox.SandboxError) as e:     # the repair's own failure: no change
                    delta = {}
                    meta["repair_error"] = f"{type(e).__name__}: {str(e)[:2000]}"
                np.savez(rdir / DELTA_NPZ, **delta)
                meta["status"] = "repair failed" if "repair_error" in meta else "repaired"
                meta["changed"] = {k: int(np.count_nonzero(v != W[k])) for k, v in delta.items()}
        except BaseException as e:  # record any failure (or Ctrl-C) in run.json, then re-raise
            meta["status"] = f"error: {type(e).__name__}: {e}"
            raise
        finally:
            meta["requests"], meta["code_runs"] = conv.requests, conv.code_runs
            meta["usd"] = round(conv.usd, 4)                     # API cost, for readers with a price
            data_image.unlink(missing_ok=True)
            (rdir / "sandbox_stderr.log").write_text("\n".join(conv.host_stderr))
            write_audit(rdir / "audit.json", conv, deny)
            (rdir / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    return rdir, meta
