"""Tests for wsp.edit_session: each arm sends the access it names, and the session's ```edit block becomes round0."""
import json

import numpy as np
import pytest

from wsp import edit_session as es
from wsp import runs
from wsp.paths import ROOT, WEIGHTS_NPZ
from wsp.readers import Turn

pytestmark = pytest.mark.skipif(
    not all((ROOT / p / WEIGHTS_NPZ).exists() for p in es.config()["bases"].values()),
    reason="needs the two five-view base networks of configs/edit_session.yaml (weight files are not distributed)")


class FakeReader:
    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def respond(self, system, messages):
        self.seen.append([m["content"] for m in messages])
        t = self.replies.pop(0)
        return Turn(text=t, stop="end", message={"role": "assistant", "content": t}, raw={})


def _edit(W_small):
    W = dict(W_small)
    W["heads.views.weight"] = np.vstack([W_small["heads.views.weight"], W_small["heads.views.weight"][2:3]])
    W["heads.views.bias"] = np.append(W_small["heads.views.bias"], -1.0).astype(np.float32)
    return W


@pytest.fixture
def no_sandbox(monkeypatch):
    ran = []
    monkeypatch.setattr(es.sandbox, "verify_image", lambda cfg=None: "sha")
    monkeypatch.setattr(es.sandbox, "pack_data", lambda src, out: out.write_bytes(b"x"))
    monkeypatch.setattr(es.sandbox, "run_once", lambda img, code, *a, **k: (ran.append(code) or "printed", ""))
    monkeypatch.setattr(es, "exec_builder", lambda code, fn, arg, timeout: _edit(arg))
    return ran


@pytest.mark.parametrize("arm,runs_code,builder", [("weights", True, False), ("code", False, True),
                                                    ("both", True, True)])
def test_arm_access_and_round0(tmp_path, no_sandbox, arm, runs_code, builder):
    reader = FakeReader(["look\n```python\nprint(W.keys())\n```", "done\n```edit\ndef edit_weights(W_small): ...\n```"])
    rdir, meta = es.run(arm, "A", "opus", reader=reader, out_root=tmp_path)
    task = reader.seen[0][0]
    assert ("HOW YOU INVESTIGATE" in task) == runs_code and ("THE CODE THAT BUILT" in task) == builder
    assert meta["status"] == "edited" and meta["code_runs"] == (1 if runs_code else 0)
    assert len(no_sandbox) == meta["code_runs"]
    if not runs_code:                                   # the python block is refused, not run
        assert "No more code runs" in reader.seen[1][-1]
    W = runs.load_npz(rdir / "round0" / "weights.npz", dtype=np.float32)
    assert W["heads.views.weight"].shape[0] == 6
    m = json.loads((rdir / "round0" / "meta.json").read_text())
    assert m["heads"]["views"][-1] == "A5C" and m["edit_arm"] == arm
    assert not (rdir / "data.sqfs").exists()


def test_failed_edit_is_recorded(tmp_path, no_sandbox, monkeypatch):
    monkeypatch.setattr(es, "exec_builder", lambda *a, **k: (_ for _ in ()).throw(ValueError("bad shape")))
    reader = FakeReader(["```edit\ndef edit_weights(W_small): ...\n```"])
    rdir, meta = es.run("code", "B", "opus", reader=reader, out_root=tmp_path)
    assert meta["status"] == "edit failed" and "bad shape" in meta["edit_error"]
    assert (rdir / "edit_failed.py").exists() and not (rdir / "round0").exists()
