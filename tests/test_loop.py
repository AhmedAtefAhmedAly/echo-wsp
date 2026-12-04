"""Tests for wsp.loop: the feedback shows results only, and the loop feeds each round's results back."""
import json

from wsp import loop
from wsp.readers import Turn


def _metrics(classes, conf, bal=0.4):
    return {"n": sum(sum(r.values()) for r in conf.values()), "balanced_accuracy": bal, "accuracy": bal,
            "recall": {c: conf[c][c] / sum(conf[c].values()) for c in classes}, "confusion": conf, "auroc": 0.71}


def test_render_results_shows_counts_recall_and_auroc_only():
    classes = ["good", "bad"]
    conf = {"good": {"good": 9, "bad": 1}, "bad": {"good": 8, "bad": 2}}
    text, n = loop.render_results([("quality", classes, "binary", _metrics(classes, conf))])
    assert n == 20 and "AUROC of your `bad` probability: 0.710" in text
    assert "17" in text and "3" in text                      # clips assigned to good / bad
    assert "clip_id" not in text and "path" not in text


class FakeContainer:
    kind = "fake"
    heads = {"views": ["A", "B"]}
    t_frames = img_size = 4
    max_tokens = 10

    def __init__(self):
        self.built = []

    def prompts(self):
        return "sys", "write it", "sha"

    def materialize(self, text, rdir):
        if "broken" in text:
            raise loop.NoNetwork("NameError: x")
        self.built.append(text)
        return {"arch": "fake", "total_params": 1, "nonzero_params": 1}

    def load(self, rdir):
        import torch
        return torch.nn.Identity()


class FakeWriter:
    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def respond(self, system, messages):
        self.seen.append([m["content"] for m in messages])
        t = self.replies.pop(0)
        return Turn(text=t, stop="end", message={"role": "assistant", "content": t}, raw={})


def test_loop_feeds_back_results_and_fixes_errors(tmp_path, monkeypatch):
    cont = FakeContainer()
    monkeypatch.setitem(loop.CONTAINERS, "fake", lambda tcfg, inp: cont)
    conf = {"A": {"A": 3, "B": 1}, "B": {"A": 2, "B": 2}}
    monkeypatch.setattr(loop, "predict_and_score",
                        lambda nets, b, *a, **k: {name: _metrics(["A", "B"], conf) for name in nets})
    monkeypatch.setattr(loop, "score_rounds_on_test", lambda *a, **k: None)
    cfg = {"rounds": 2, "prompt_version": "loop_v1", "input": {"t_frames": 4, "img_size": 4}, "batch_size": 2,
           "containers": {"c": {"kind": "fake"}},
           "tasks": {"t": {"feedback": [{"head": "views", "set": "s", "task": "multi"}], "test": []}}}
    w = FakeWriter(["v0", "broken", "v1 fixed", "v2"])
    out = loop.run_loop("w", "c", "t", cfg=cfg, out_root=tmp_path, reader_obj=w, eval_cfg={})
    assert cont.built == ["v0", "v1 fixed", "v2"]
    assert "Results of round 0" in w.seen[1][-1] and "balanced accuracy 0.400" in w.seen[1][-1]
    assert w.seen[2][-1].startswith("Your code could not be run")
    hist = json.loads((out / "loop_summary.json").read_text())["history"]
    assert [h["round"] for h in hist] == [0, 1, 2]
    assert (out / "round1" / "reply_fix1.md").exists()


def test_loop_v2_feedback_says_which_revision_is_last(tmp_path, monkeypatch):
    """loop_v1 said "1 more revision(s) after this one" before the LAST revision, which writers read as one more round to come."""
    cont = FakeContainer()
    monkeypatch.setitem(loop.CONTAINERS, "fake", lambda tcfg, inp: cont)
    conf = {"A": {"A": 3, "B": 1}, "B": {"A": 2, "B": 2}}
    monkeypatch.setattr(loop, "predict_and_score",
                        lambda nets, b, *a, **k: {name: _metrics(["A", "B"], conf) for name in nets})
    monkeypatch.setattr(loop, "score_rounds_on_test", lambda *a, **k: None)
    cfg = {"rounds": 2, "prompt_version": "loop_v2", "input": {"t_frames": 4, "img_size": 4}, "batch_size": 2,
           "containers": {"c": {"kind": "fake"}},
           "tasks": {"t": {"feedback": [{"head": "views", "set": "s", "task": "multi"}], "test": []}}}
    w = FakeWriter(["v0", "v1", "v2"])
    loop.run_loop("w", "c", "t", cfg=cfg, out_root=tmp_path, reader_obj=w, eval_cfg={})
    first, last = w.seen[1][-1], w.seen[2][-1]
    assert "revision 1 of 2" in first and "1 more will follow it" in first
    assert "revision 2 of 2" in last and "your final revision" in last and "more will follow" not in last
