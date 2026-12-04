"""The whole run loop with a scripted reader instead of an LLM API, and the real sandbox."""
import json

import pytest

from wsp import harness, readers

pytestmark = pytest.mark.sandbox


class ScriptedReader:
    def __init__(self, texts):
        self.texts, self.seen = list(texts), []

    def respond(self, system, messages):
        self.seen.append(messages[-1]["content"])
        text = self.texts.pop(0)
        return readers.Turn(text=text, stop="end", message={"role": "assistant", "content": text}, raw={"t": text})


@pytest.fixture
def project(tmp_path, tiny_export, monkeypatch):
    key = tmp_path / "answer_key"
    key.mkdir()
    (key / "ids.json").write_text(json.dumps({"echoprime/core_layers": "abcd0123"}))
    box = tmp_path / "sandbox"
    box.mkdir()
    tiny_export.rename(box / "abcd0123")
    monkeypatch.setattr(harness, "ANSWER_KEY", key)
    monkeypatch.setattr(harness, "SANDBOX", box)
    monkeypatch.setattr(harness, "RUNS", tmp_path / "runs")
    return tmp_path


def run_with(monkeypatch, texts):
    reader = ScriptedReader(texts)
    monkeypatch.setattr(readers, "make", lambda cfg, max_tokens: reader)
    rdir, meta = harness.run("opus", "echoprime")
    return reader, rdir, meta


def test_code_then_answer(project, monkeypatch):
    reader, rdir, meta = run_with(monkeypatch, [
        "Let me look.\n```python\nprint(W['T0'].trace(), 'EchoPrime')\n```",
        "pretraining: C\nprobabilities: A=0.1 B=0.1 C=0.7 D=0.1"])
    assert meta["status"] == "answered" and meta["code_runs"] == 1
    assert reader.seen[1] == "3.0 [redacted]\n"
    assert json.loads((rdir / "answer.json").read_text())["choice"] == "C"
    audit = json.loads((rdir / "audit.json").read_text())
    assert audit["void"] is False and audit["redacted"] == ["EchoPrime"]
    assert not (rdir / "data.sqfs").exists()
    assert json.loads((rdir / "run.json").read_text())["status"] == "answered"


def test_unparsable_answer_is_flagged(project, monkeypatch):
    _, _, meta = run_with(monkeypatch, ["It is contrastive."])
    assert meta["status"].startswith("answered, unparsed")


def test_sandbox_failure_is_recorded_and_raised(project, monkeypatch):
    monkeypatch.setattr(harness.sandbox, "SANDBOX_IMAGE", project / "nope.sif")
    monkeypatch.setattr(harness.sandbox, "verify_image", lambda cfg: "x")
    with pytest.raises(harness.sandbox.SandboxError):
        run_with(monkeypatch, ["```python\nprint(1)\n```"])
    (rdir,) = (project / "runs").iterdir()
    assert json.loads((rdir / "run.json").read_text())["status"].startswith("error: SandboxError")


def test_chat_completions_parse_text_and_length_stop():
    from wsp.readers import _parse_chat_response
    t = _parse_chat_response({"choices": [{"message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}]})
    assert (t.text, t.stop, t.message) == ("hi", "end", {"role": "assistant", "content": "hi"})
    t = _parse_chat_response({"choices": [{"message": {"content": "par"}, "finish_reason": "length"}]})
    assert t.stop == "max_tokens"


def test_chat_completions_payload_puts_system_first_and_flattens_blocks(monkeypatch):
    from wsp.readers import ChatCompletionsReader
    monkeypatch.setenv("FAKE_KEY", "k")
    r = ChatCompletionsReader(model="m", base_url="https://x/v1/", api_key_env="FAKE_KEY", effort="high")
    p = r._payload("sys", [{"role": "user", "content": "q"},
                           {"role": "assistant", "content": [{"type": "text", "text": "a"}]}], with_effort=True)
    assert p["messages"] == [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"},
                             {"role": "assistant", "content": "a"}]
    assert p["reasoning_effort"] == "high" and "reasoning_effort" not in r._payload("s", [], with_effort=False)


def test_chat_completions_keeps_reasoning_for_multi_turn(monkeypatch):
    from wsp.readers import ChatCompletionsReader, _parse_chat_response
    t = _parse_chat_response({"choices": [{"message": {"content": "3", "reasoning": "pick 3"}, "finish_reason": "stop"}]})
    assert t.message == {"role": "assistant", "content": "3", "reasoning": "pick 3"}
    monkeypatch.setenv("FAKE_KEY", "k")
    r = ChatCompletionsReader(model="m", base_url="https://x/v1", api_key_env="FAKE_KEY")
    p = r._payload("", [{"role": "user", "content": "q"}, t.message], with_effort=False)
    assert p["messages"][1] == {"role": "assistant", "content": "3", "reasoning": "pick 3"}


def test_reader_config_can_raise_its_own_max_tokens(monkeypatch):
    from wsp import readers
    monkeypatch.setenv("FAKE_KEY", "k")
    cfg = {"provider": "openai_chat", "model": "m", "base_url": "https://x/v1", "api_key_env": "FAKE_KEY",
           "max_tokens": 131072}
    assert readers.make(cfg, max_tokens=32000).max_tokens == 131072
    assert readers.make({k: v for k, v in cfg.items() if k != "max_tokens"}, max_tokens=32000).max_tokens == 32000
