"""The repair experiment without an LLM or Weight Lab: the real config and prompt, a tiny case, a scripted reader
and (for the session) the real sandbox."""
import copy
import json
import math

import numpy as np
import pytest
from pathlib import Path

from wsp import readers
from wsp.paths import WEIGHTS_NPZ
from wsp.repair import cases, judge, session


class ScriptedReader:
    def __init__(self, texts):
        self.texts, self.seen = list(texts), []

    def respond(self, system, messages):
        self.seen.append(messages[-1]["content"])
        text = self.texts.pop(0)
        return readers.Turn(text=text, stop="end", message={"role": "assistant", "content": text}, raw={"t": text})


# ---------------------------------------------------------------- the real config and prompt
def test_config_cases_are_valid():
    cfg = cases.config()
    all_cases = cases.cases(cfg)
    assert len(all_cases) == 10 and sum(c.control for c in all_cases.values()) == 2
    assert set(cfg["readers"]) <= set(readers.known())
    for c in all_cases.values():
        assert c.hurt and (c.control or c.ops)


def test_hurt_text_reads_as_a_list():
    cfg = cases.config()
    one, many = cases.Case("x", "echoprime", [], ["ef"]), cases.Case("y", "echoprime", [], ["ef", "as"])
    assert cases.hurt_text(cfg, one) == "ejection fraction prediction"
    assert cases.hurt_text(cfg, many) == "ejection fraction prediction and aortic stenosis detection"


def test_prompt_renders_every_field(tmp_path, monkeypatch):
    cfg = cases.config()
    monkeypatch.setattr(cases, "REPAIR_KEY", tmp_path)
    (tmp_path / "echoprime_architecture.txt").write_text("MViT(...)")
    _, template, protocol, _ = session.load_prompt(cfg["prompt_version"])
    case = cases.Case("x", "echoprime", [], ["ef"])
    text = session.render_task(template, cfg, case, {"blocks.0.w": np.ones((2, 3), np.float32)})
    assert "{" not in text.replace("dict[str, np.ndarray]", "")
    assert "This bug hurt the model's ejection fraction prediction." in text and "MViT(...)" in text
    assert protocol["final_block"] == "repair" and "no_block" in protocol["replies"]
    for word in ("noise", "swap", "zero", "kinetics", "head"):     # the prompt never names a fault
        assert word not in text.lower().split()


# ---------------------------------------------------------------- judging
def test_recovered_and_located():
    assert judge.recovered(7.4, 9.6, 7.4, 0.05) == 1.0                      # EF error back to clean
    assert judge.recovered(0.9, 0.7, 0.8, 0.005) == pytest.approx(0.5)     # half of an AUROC loss
    assert math.isnan(judge.recovered(0.9, 0.9, 0.95, 0.005))              # nothing was lost
    loc = judge.located({"a", "b", "c"}, {"a", "d"})
    assert (loc["n_hit"], loc["precision"], loc["recall"]) == (1, 1 / 3, 1 / 2)
    assert math.isnan(judge.located(set(), {"a"})["precision"]) and math.isnan(judge.located({"a"}, set())["recall"])


# ---------------------------------------------------------------- one session, end to end
@pytest.fixture
def tiny_case(tmp_path, monkeypatch):
    """A one-case project: 'a' was scaled by 0.25, 'b' is clean."""
    for name in ("REPAIR_KEY", "REPAIR_SANDBOX", "REPAIR_RUNS", "REPAIR_RESULTS"):
        monkeypatch.setattr(cases, name, tmp_path / name.lower())
    monkeypatch.setattr(cases, "IDS", tmp_path / "repair_key" / "ids.json")
    cfg = cases.config()
    cfg["cases"] = {"tiny": {"model": "echoprime", "hurt": ["ef"], "ops": [{"op": "scale"}]}}
    monkeypatch.setattr(cases, "config", lambda: cfg)
    case = cases.cases(cfg)["tiny"]
    case.export_dir.mkdir(parents=True)
    np.savez(case.export_dir / WEIGHTS_NPZ, a=np.full((4, 4), 0.25, np.float32), b=np.eye(3, dtype=np.float32))
    cases.architecture_txt("echoprime").parent.mkdir(parents=True, exist_ok=True)
    cases.architecture_txt("echoprime").write_text("Tiny()")
    case.key_json.write_text(json.dumps({"touched": ["a"]}))
    return case


@pytest.mark.sandbox
def test_session_investigates_then_repairs_once(tiny_case):
    reader = ScriptedReader([
        "Look first.\n```python\nprint(W['a'].mean(), W['b'].trace())\n```",
        "No code here.",
        "Diagnosis: 'a' was scaled by 1/4.\n```repair\nimport numpy as np\n"
        "def repair_weights(W):\n    W['a'] = W['a'] * 4\n    return W\n```"])
    rdir, meta = session.run("opus", "tiny", reader=reader)
    assert meta["status"] == "repaired" and meta["code_runs"] == 1 and meta["requests"] == 3
    assert reader.seen[1].strip() == "0.25 3.0"
    assert reader.seen[2].startswith("Reply with a ```python block")
    assert meta["changed"] == {"a": 16}                                     # only the changed tensor comes back
    delta = cases.load_npz(rdir / cases.DELTA_NPZ)
    assert set(delta) == {"a"} and np.allclose(delta["a"], 1.0)
    assert json.loads((rdir / "audit.json").read_text())["void"] is False
    assert "def repair_weights" in (rdir / "repair.py").read_text()


@pytest.mark.sandbox
def test_repair_next_to_code_does_not_end_the_session(tiny_case):
    """A reply that writes its own 'outputs' and a repair in one go: the code runs, the repair is ignored."""
    reader = ScriptedReader([
        "```python\nprint(W['a'].mean())\n```\n>>> 999\nSo it is fine.\n```repair\ndef repair_weights(W):\n"
        "    W['b'] = W['b'] * 2\n    return W\n```",
        "Real output seen.\n```repair\ndef repair_weights(W):\n    W['a'] = W['a'] * 4\n    return W\n```"])
    rdir, meta = session.run("opus", "tiny", reader=reader)
    assert meta["status"] == "repaired" and meta["code_runs"] == 1 and meta["requests"] == 2
    assert reader.seen[1].startswith("[your ```repair block was ignored") and reader.seen[1].rstrip().endswith("0.25")
    assert meta["changed"] == {"a": 16}


@pytest.mark.sandbox
def test_tool_call_markup_does_not_end_the_session(tiny_case):
    """A reply that 'calls' a python tool in plain text (no ```python block) and adds a repair: nothing ends."""
    reader = ScriptedReader([
        '<invoke name="python">\n<parameter name="code">print(1)</parameter>\n</invoke>\n'
        "```repair\ndef repair_weights(W):\n    W['b'] = W['b'] * 2\n    return W\n```",
        "```repair\ndef repair_weights(W):\n    W['a'] = W['a'] * 4\n    return W\n```"])
    rdir, meta = session.run("opus", "tiny", reader=reader)
    assert meta["code_runs"] == 0 and meta["requests"] == 2 and reader.seen[1].startswith("[nothing was run")
    assert meta["changed"] == {"a": 16}


class RecordingReader(ScriptedReader):
    """Records the whole conversation it is sent at each request; optionally fails at request `fail_at` (1-based),
    like an API that starts refusing requests."""
    def __init__(self, texts, fail_at=None):
        super().__init__(texts)
        self.calls, self.fail_at = [], fail_at

    def respond(self, system, messages):
        self.calls.append(copy.deepcopy(messages))
        if self.fail_at is not None and len(self.calls) == self.fail_at:
            raise RuntimeError("API request refused")
        return super().respond(system, messages)


def scripted_parse(raw):
    return readers.Turn(text=raw["t"], stop="end", message={"role": "assistant", "content": raw["t"]}, raw=raw)


RESUME_SCRIPT = [
    "```python\nprint(W['a'].mean())\n```",
    "Thinking, no code.",
    "```python\nprint(W['b'].trace())\n```",
    "Diagnosis: 'a' was scaled by 1/4.\n```repair\ndef repair_weights(W):\n    W['a'] = W['a'] * 4\n    return W\n```"]


@pytest.mark.sandbox
def test_resume_rebuilds_the_conversation_exactly(tiny_case):
    whole = RecordingReader(RESUME_SCRIPT)
    session.run("opus", "tiny", reader=whole)                            # the uninterrupted reference
    first = RecordingReader(RESUME_SCRIPT, fail_at=4)                     # dies asking for the repair reply
    with pytest.raises(RuntimeError):
        session.run("opus", "tiny", reader=first)
    (rdir,) = [d for d in cases.session_root(tiny_case).iterdir()
               if json.loads((d / "run.json").read_text())["status"].startswith("error")]
    rest = RecordingReader(RESUME_SCRIPT[3:])
    rdir2, meta = session.run("opus", "tiny", reader=rest, resume=rdir, parse=scripted_parse)
    assert rdir2 == rdir and rest.calls[0] == whole.calls[3]              # the exact conversation, rebuilt
    assert meta["status"] == "repaired" and (meta["requests"], meta["code_runs"]) == (4, 2)
    assert meta["changed"] == {"a": 16} and meta["resumes"][0]["after_requests"] == 3
    kinds = [json.loads(x)["kind"] for x in (rdir / "events.jsonl").read_text().splitlines()]
    assert kinds == ["response", "code", "response", "reply", "response", "code", "response"]
    with pytest.raises(ValueError, match="already finished"):
        session.run("opus", "tiny", reader=RecordingReader([]), resume=rdir, parse=scripted_parse)


@pytest.mark.sandbox
def test_resume_with_a_lower_cap_asks_for_the_repair(tiny_case, monkeypatch):
    first = RecordingReader(RESUME_SCRIPT, fail_at=4)
    with pytest.raises(RuntimeError):
        session.run("opus", "tiny", reader=first)
    (rdir,) = list(cases.session_root(tiny_case).iterdir())
    monkeypatch.chdir(rdir.parent)
    rdir = Path(rdir.name)                                                 # a relative folder, as typed on the CLI
    rest = RecordingReader(["```python\nprint(3)\n```", RESUME_SCRIPT[3]])
    _, meta = session.run("opus", "tiny", reader=rest, resume=rdir, parse=scripted_parse, max_code_runs=1)
    assert rest.seen[1].startswith("The investigation is over")             # 2 runs replayed, none more allowed
    assert meta["status"] == "repaired" and meta["code_runs"] == 2



@pytest.mark.sandbox
@pytest.mark.parametrize("answer, status", [(RESUME_SCRIPT[3], "repaired"), ("```python\nprint(1)\n```", "stopped")])
def test_last_turn_is_one_request_told_to_repair(tiny_case, answer, status):
    first = RecordingReader(RESUME_SCRIPT, fail_at=4)
    with pytest.raises(RuntimeError):
        session.run("opus", "tiny", reader=first)
    (rdir,) = list(cases.session_root(tiny_case).iterdir())
    rest = RecordingReader([answer, RESUME_SCRIPT[3]])
    _, meta = session.run("opus", "tiny", reader=rest, resume=rdir, parse=scripted_parse, last_turn=True)
    assert len(rest.calls) == 1 and rest.seen[0].endswith("in a ```repair block.")    # the output, then the notice
    assert meta["status"] == status and meta["code_runs"] == 2 and meta["resumes"][0]["last_turn"]

def test_usd_counts_cache_and_output():
    price = {"input": 4, "output": 20, "cache_write": 5, "cache_read": 0.2}
    raw = {"usage": {"input_tokens": 1000, "output_tokens": 2000, "cache_creation_input_tokens": 3000,
                     "cache_read_input_tokens": 1_000_000}}
    assert readers.usd(raw, price) == pytest.approx((4000 + 40000 + 15000 + 200000) / 1e6)
    assert readers.usd(raw, None) == 0.0
    openai = {"usage": {"input_tokens": 1000, "output_tokens": 10, "input_tokens_details": {"cached_tokens": 600}}}
    assert readers.usd(openai, {"input": 1, "output": 1}) == pytest.approx((400 + 10 + 600) / 1e6)


def test_anthropic_turn_round_trips_through_the_log():
    raw = {"content": [{"type": "thinking", "thinking": "", "signature": "s"}, {"type": "text", "text": "hi"}],
           "stop_reason": "end_turn"}
    turn = readers.turn_from_raw("anthropic", json.loads(json.dumps(raw)))
    assert turn.text == "hi" and turn.message["content"] == raw["content"] and turn.stop == "end"


@pytest.mark.sandbox
def test_broken_repair_changes_nothing(tiny_case):
    reader = ScriptedReader(["```repair\ndef repair_weights(W):\n    W['a'] = W['a'][:2]\n    return W\n```"])
    rdir, meta = session.run("opus", "tiny", reader=reader)
    assert meta["status"] == "repair failed" and "shape" in meta["repair_error"]
    assert cases.load_npz(rdir / cases.DELTA_NPZ) == {}


@pytest.mark.sandbox
def test_judge_reads_a_session(tiny_case):
    reader = ScriptedReader(["```repair\ndef repair_weights(W):\n    W['a'] = W['a'] * 4\n    W['b'] = W['b'] * 2\n"
                             "    return W\n```"])
    rdir, meta = session.run("opus", "tiny", reader=reader)
    for label, ef in ((f"clean_echoprime", 6.5), (f"faulty_tiny", 8.5), (f"fixed_{meta['run_id']}", 7.0)):
        cases.score_json(label).parent.mkdir(parents=True, exist_ok=True)
        cases.score_json(label).write_text(json.dumps({"metrics": {"ef_rmse": ef, "as_auroc": 0.9}}))
    (row,) = judge.table().to_dict("records")
    assert row["ef_recovered"] == pytest.approx(0.75) and row["hurt_recovered_mean"] == pytest.approx(0.75)
    assert (row["n_changed"], row["n_hit"], row["precision"], row["recall"]) == (2, 1, 0.5, 1.0)
    assert math.isnan(row["as_recovered"]) and row["ef_gain"] == pytest.approx(-0.5)
