"""One run: one reader model reads one export, following the Sparks protocol. The model replies with exactly one
code block per turn; we run it in a fresh sandbox process and reply with its printed output. A reply without
a code block is its final answer. What the model is told and how its answer is read come from the prompt version
(prompts/<version>/); which LLM API is called comes from the reader's provider (wsp.readers).

`converse` is that loop on its own (reader <-> sandbox, with leak control), shared by every experiment that lets a
model run code on weights; `run` is the reading experiment built on it.

Writes runs/<run id>/: events.jsonl (every response, every code run and output), final_answer.md, answer.json
(the parsed choice and probabilities, plus any parse problems), run.json (settings, versions, hashes, status),
audit.json (leak scan of everything sent to the API, and of what was redacted before sending), and
sandbox_stderr.log (apptainer's own messages, host side only)."""
import datetime
import json
import re
from dataclasses import dataclass, field

from wsp import answer, audit, prompt, readers, runs, sandbox
from wsp.config import load_yaml
from wsp.jsonio import write_json
from wsp.paths import ANSWER_KEY, RUN_CONFIG, RUNS, SANDBOX

EXTRA_REQUESTS = 5      # requests allowed beyond max_code_runs (cut-off replies, the final answer)
TOOL_SYNTAX = re.compile(r"<invoke\b|<function_calls>|<parameter name=\"code\">")   # tool-call markup in plain text
TOOL_SYNTAX_REPLY = ("[nothing was run: there are no tools here, so tool-call markup such as <invoke> does nothing, and "
                     "a final block sent alongside it is ignored. To run code, reply with exactly one ```python block; "
                     "send your final answer in a reply of its own.]")
FINAL_WITH_CODE = ("[your final block was ignored: a reply that runs code cannot also end the session. Only your "
                   "first code block was run; its real output is below. Send your final answer in a reply of its own.]")


class Log:
    def __init__(self, path):
        self.f = open(path, "a")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.f.close()

    def __call__(self, kind, **data):
        self.f.write(json.dumps({"t": datetime.datetime.now(datetime.UTC).isoformat(), "kind": kind, **data},
                                default=str) + "\n")
        self.f.flush()


def new_run_id(reader_key, export_id):
    return f"{runs.stamp()}_{reader_key}_{export_id}"


@dataclass
class Conversation:
    """What one `converse` call produced. `final` is the final reply's text (None if the model never gave one)."""
    final: str | None = None
    status: str = "running"
    requests: int = 0
    code_runs: int = 0
    sent: list = field(default_factory=list)          # everything sent to the API, for the audit
    raw_outputs: list = field(default_factory=list)   # sandbox outputs before redaction, for the audit
    host_stderr: list = field(default_factory=list)   # apptainer's own messages: host side only
    usd: float = 0.0                                  # what the session cost, when the reader has a price


class ResumeError(RuntimeError):
    """A logged session cannot be rebuilt exactly, so it is not resumed."""


def replay_from_log(events_path, parse) -> list[dict]:
    """The responses of a logged session, in order, each with the reply it was given (None if none was logged:
    the session stopped before it, or the log predates logged replies). `parse(raw)` rebuilds a Turn."""
    items = []
    for line in open(events_path):
        e = json.loads(line)
        if e["kind"] == "response":
            items.append({"turn": parse(e["response"]), "reply": None})
        elif e["kind"] in ("code", "reply") and items:
            items[-1]["reply"] = e["output"] if e["kind"] == "code" else e["content"]
    return items


def converse(reader, system, task, data_image, protocol, budget, deny, log, box, conv=None, replay=None,
             last_turn=False):
    """Talk to `reader` until it gives its final reply. Each reply's first ```<code_block>``` block runs in a fresh
    sandbox process over `data_image`, and its (redacted) output is the next user message.

    The final reply is a reply without a code block, or, when the protocol names a `final_block`, the first reply
    that contains a ```<final_block>``` block and no code block (a reply with neither kind of block then gets
    `replies.no_block`). A reply with both kinds runs its code and its final block is ignored
    (`replies.final_with_code`): otherwise a reader could write its own "outputs" and end the session without
    running anything. Likewise a reply with tool-call markup (<invoke>, which runs nothing here) and no code block
    gets `replies.tool_syntax` and cannot end the session. Once the code runs are used up, a final block is
    accepted even next to code.
    `conv.usd` adds up what the session cost (readers with a `price`).

    `replay` (from `replay_from_log`) resumes a session that stopped: its logged responses and replies are fed
    through this same loop without calling the API or the sandbox, rebuilding the exact conversation, which then
    continues live. Every reply is logged (`code` or `reply` events), so a session can always be rebuilt exactly;
    logs from before replies were logged are rebuilt by recomputing them, which `ResumeError`s where a recomputed
    reply could differ from what was sent.
    `conv` may be passed in so the caller keeps the counts even if this raises.
    `last_turn` (with `replay`): after the replayed turns, ONE live request, whose last message ends with the
    `out_of_runs` reply; a ```repair block in the answer is the final answer, anything else stops the session."""
    conv = conv or Conversation()
    replies = {k: v.format(**budget) for k, v in protocol["replies"].items()}
    final_block = protocol.get("final_block")
    price = getattr(reader, "price", None)
    replay = list(replay or [])
    conv.sent += [system, task]
    messages = [{"role": "user", "content": task}]

    def spent_out():   # replayed turns keep the outcome they had: a cap applies from the first live turn on
        return item is None and conv.code_runs >= budget["max_code_runs"]

    max_requests = budget["max_code_runs"] + EXTRA_REQUESTS + len(replay)   # live requests after any replay
    if last_turn:
        if not replay:
            raise ValueError("last_turn needs a replayed session")
        max_requests = len(replay) + 1
    while conv.requests < max_requests:
        item = replay.pop(0) if replay else None
        if item is None:
            if last_turn:
                budget = {**budget, "max_code_runs": conv.code_runs}      # no code runs: a repair block is final
                notice = replies["out_of_runs"]
                messages[-1] = {**messages[-1], "content": f"{messages[-1]['content']}\n\n{notice}"}
                log("reply", n=conv.requests, content=notice, appended=True)
            turn = reader.respond(system, messages)
            log("response", response=turn.raw)
        else:
            turn = item["turn"]
        conv.requests += 1
        conv.usd += readers.usd(turn.raw, price)
        messages.append(turn.message)
        if turn.stop == "refusal":
            conv.status = "refused"
            return conv
        blocks = answer.code_blocks(turn.text, protocol["code_block"])
        has_final = bool(final_block and answer.code_blocks(turn.text, final_block))
        ran = False
        if turn.stop == "max_tokens":
            reply = replies["cut_off"]
        elif not blocks and TOOL_SYNTAX.search(turn.text) and not spent_out():
            reply = replies.get("tool_syntax", TOOL_SYNTAX_REPLY)          # it meant to run code: never a final reply
            if item is not None and item["reply"] is None:
                raise ResumeError("the log predates logged replies and this turn's reply rule has changed since")
        elif has_final and (not blocks or spent_out()):
            if item is not None:
                raise ResumeError("the logged session already gave its final answer: nothing to resume")
            conv.final = turn.text
            return conv
        elif not blocks and not final_block:
            if item is not None:
                raise ResumeError("the logged session already gave its final answer: nothing to resume")
            conv.final = turn.text
            return conv
        elif not blocks:
            reply = replies["no_block"]
        elif spent_out():
            reply = replies["out_of_runs"]
        else:
            conv.code_runs += 1
            ran = True
            if item is not None and item["reply"] is not None:   # replayed: the output it was given
                reply = item["reply"]
            else:
                out, err = sandbox.run_once(data_image, blocks[0], budget["cell_timeout_s"], budget["output_chars"],
                                            box)
                conv.host_stderr.append(err)
                conv.raw_outputs.append(out)
                reply = audit.clean(out, deny) or replies["no_output"]
                if len(blocks) > 1:
                    reply = replies["extra_blocks"] + "\n" + reply
                if has_final:
                    reply = replies.get("final_with_code", FINAL_WITH_CODE) + "\n" + reply
                log("code", n=conv.code_runs, code=blocks[0], output=reply)
        if not ran:
            if item is not None and item["reply"] is not None and item["reply"] != reply:
                raise ResumeError(f"request {conv.requests}: the logged reply differs from the one rebuilt")
            if item is None:                                     # live turns only: the log stays in order
                log("reply", n=conv.requests, content=reply)
        messages.append({"role": "user", "content": reply})
        conv.sent.append(reply)
    conv.status = "stopped"
    return conv


def write_audit(path, conv, deny):
    """audit.json: what reached the API (a hit voids the run) and what the sandbox leaked but was redacted."""
    hits = audit.scan("\n".join(conv.sent), deny)
    redacted = audit.scan("\n".join(conv.raw_outputs), deny)
    write_json(path, {"deny_list_size": len(deny), "hits": hits, "void": bool(hits), "redacted": redacted})


def run(reader_key, target):
    cfg = load_yaml(RUN_CONFIG)
    reader_cfg, budget, part = cfg["readers"][reader_key], cfg["budget"], cfg["part"]
    export_id = json.loads((ANSWER_KEY / "ids.json").read_text())[f"{target}/{part}"]
    box = sandbox.config()
    p = prompt.load(cfg["prompt_version"], part, budget)
    deny = audit.deny_strings()
    image_sha = sandbox.verify_image(box)
    reader = readers.make(reader_cfg, budget["max_tokens"])

    run_id = new_run_id(reader_key, export_id)
    rdir = RUNS / run_id
    rdir.mkdir(parents=True)
    meta = {"run_id": run_id, "reader": reader_key, **reader_cfg, "export_id": export_id, "part": part,
            "prompt_version": cfg["prompt_version"], "prompt_sha256": p.sha256, "image_sha256": image_sha,
            "budget": budget, "status": "running", "requests": 0, "code_runs": 0}
    conv, data_image = Conversation(), rdir / "data.sqfs"
    with Log(rdir / "events.jsonl") as log:
        try:
            sandbox.pack_data(SANDBOX / export_id, data_image)
            converse(reader, p.system, p.task, data_image, p.protocol, budget, deny, log, box, conv)
            meta["status"] = conv.status
        except BaseException as e:  # record any failure (or Ctrl-C) in run.json, then re-raise
            meta["status"] = f"error: {type(e).__name__}: {e}"
            raise
        finally:
            meta["requests"], meta["code_runs"] = conv.requests, conv.code_runs
            data_image.unlink(missing_ok=True)
            (rdir / "sandbox_stderr.log").write_text("\n".join(conv.host_stderr))
            if conv.final is not None:
                meta["status"] = "answered"
                parsed = answer.parse(conv.final, p.protocol["answer"])
                (rdir / "final_answer.md").write_text(conv.final)
                write_json(rdir / "answer.json", parsed)
                if parsed["problems"]:
                    meta["status"] = "answered, unparsed: " + "; ".join(parsed["problems"])
            elif meta["status"] == "running":
                meta["status"] = "stopped"
            write_audit(rdir / "audit.json", conv, deny)
            write_json(rdir / "run.json", meta)
    return rdir, meta
