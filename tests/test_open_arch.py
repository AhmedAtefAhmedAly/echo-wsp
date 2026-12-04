"""Tests for wsp.open_arch (AST/runtime neural-network guards, one-shot harness, random baseline, and inference)."""
import json

import numpy as np
import pandas as pd
import pytest

from wsp import guard
from wsp.config import load_yaml
from wsp.inspect_net import verify_open_forward
from wsp.open_arch import (
    extract_open_blocks,
    instantiate_open_model,
    load_checkpoint,
    make_open_random_baseline,
    run_open_oneshot,
)
from wsp.paths import OPEN_WRITE_CONFIG
from wsp.readers import OpenAIReader, Turn, _parse_openai_response, load_dotenv, make as make_reader
from wsp.scoring import predict
from wsp.scoring.predict import predict_run

VALID_MODEL_CODE = """
import torch
import torch.nn as nn
import torch.nn.functional as F

class TinyEchoNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 8, kernel_size=3, stride=2, padding=1, bias=True)
        self.norm = nn.GroupNorm(2, 8)
        self.spatial_gate = nn.Parameter(torch.zeros(1, 8, 16, 16))
        self.temp_conv = nn.Conv1d(8, 8, kernel_size=3, padding=1, groups=8, bias=False)
        self.head = nn.Linear(8, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, H, W = x.shape
        h = F.gelu(self.norm(self.conv(x.reshape(B * T, 1, H, W))))
        h = (h * self.spatial_gate).mean(dim=(2, 3)).reshape(B, T, 8).permute(0, 2, 1)
        t_feat = self.temp_conv(h).mean(dim=2)
        return self.head(F.normalize(t_feat, dim=-1))

def build_model() -> nn.Module:
    return TinyEchoNet()
"""

VALID_BUILDER_CODE = """
import math

def build_weights():
    rng = np.zeros
    W = {}
    conv_w = np.zeros((8, 1, 3, 3), dtype=np.float32)
    for c in range(8):
        conv_w[c, 0, 1, 1] = (c + 1) * 0.1
        conv_w[c, 0, 0, 1] = -(c + 1) * 0.05
    W["conv.weight"] = conv_w
    W["conv.bias"] = np.zeros((8,), dtype=np.float32)
    W["norm.weight"] = np.ones((8,), dtype=np.float32)
    W["norm.bias"] = np.zeros((8,), dtype=np.float32)
    W["spatial_gate"] = np.ones((1, 8, 16, 16), dtype=np.float32) / 16.0
    tc = np.zeros((8, 1, 3), dtype=np.float32)
    tc[:, 0, 1] = 1.0
    W["temp_conv.weight"] = tc
    head_w = np.zeros((5, 8), dtype=np.float32)
    for i in range(5):
        head_w[i, i] = math.sqrt(2.0)
    W["head.weight"] = head_w
    W["head.bias"] = np.linspace(-0.02, 0.02, 5).astype(np.float32)
    return W
"""


def _inproc_exec(code, fn_name, arg):
    guard.scan(code, guard.BUILDER)
    ns = {"np": np}
    exec(code, ns, ns)
    out = ns[fn_name]() if arg is None else ns[fn_name](arg)
    return {k: np.asarray(v, dtype=np.float32) for k, v in out.items()}


def test_model_guard_accepts_valid_and_rejects_shortcuts():
    guard.scan(VALID_MODEL_CODE, guard.MODEL)
    bad_snippets = [
        "import os\nimport torch.nn as nn\ndef build_model(): return nn.Linear(4, 5)",
        "import numpy as np\nimport torch.nn as nn\ndef build_model(): return nn.Linear(4, 5)",
        # register_buffer banned
        "import torch, torch.nn as nn\nclass M(nn.Module):\n  def __init__(self):\n    super().__init__()\n    self.register_buffer('m', torch.ones(2))\ndef build_model(): return M()",
        # ROI spatial slice in forward banned
        "import torch, torch.nn as nn\nclass M(nn.Module):\n  def __init__(self):\n    super().__init__()\n    self.fc = nn.Linear(1, 5)\n  def forward(self, x):\n    return self.fc(x[:, :, 10:20, 10:20].mean(dim=(1,2,3), keepdim=False)[:, None])\ndef build_model(): return M()",
        # Direct pixel coordinate subscript in forward banned
        "import torch, torch.nn as nn\nclass M(nn.Module):\n  def __init__(self):\n    super().__init__()\n    self.fc = nn.Linear(1, 5)\n  def forward(self, x):\n    return self.fc(x[:, 0, 16, 16][:, None])\ndef build_model(): return M()",
        # Inline tensor constructor in forward banned
        "import torch, torch.nn as nn\nclass M(nn.Module):\n  def __init__(self):\n    super().__init__()\n    self.fc = nn.Linear(1, 5)\n  def forward(self, x):\n    m = torch.ones(32, 32)\n    return self.fc((x * m).mean(dim=(1,2,3))[:, None])\ndef build_model(): return M()",
        # Dunder traversal banned
        "import torch.nn as nn\ndef build_model():\n  x = ().__class__\n  return nn.Linear(4, 5)",
    ]
    for bad in bad_snippets:
        with pytest.raises(ValueError):
            guard.scan(bad, guard.MODEL)


def test_instantiate_rejects_buffers_and_param_overflow():
    bn_code = """
import torch.nn as nn
class BNNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = nn.BatchNorm2d(4)
        self.fc = nn.Linear(4, 5)
    def forward(self, x):
        return self.fc(self.bn(x.mean(dim=1, keepdim=True).repeat(1, 4, 1, 1)).mean(dim=(2, 3)))
def build_model():
    return BNNet()
"""
    with pytest.raises(ValueError, match="buffers"):
        instantiate_open_model(bn_code, max_params=10_000_000)

    with pytest.raises(ValueError, match="parameter count"):
        instantiate_open_model(VALID_MODEL_CODE, max_params=100)


def test_batch_dependence_rejected():
    bad_batch_code = """
import torch
import torch.nn as nn
class BadBatchNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(1, 5)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        centered = x.mean(dim=(1, 2, 3), keepdim=False) - x.mean()
        return self.fc(centered[:, None])
def build_model():
    return BadBatchNet()
"""
    m = instantiate_open_model(bad_batch_code, max_params=1000)
    with pytest.raises(ValueError, match="batch-independent"):
        verify_open_forward(m, n_classes=5, t_frames=8, img_size=32)


def test_oneshot_random_baseline_and_inference(tmp_path, monkeypatch):
    cfg = {
        **load_yaml(OPEN_WRITE_CONFIG),
        "input": {"t_frames": 8, "img_size": 32},
        "max_params": 10_000,
    }
    reply_text = f"Design notes.\n```python\n{VALID_MODEL_CODE}\n```\n\n```python\n{VALID_BUILDER_CODE}\n```"
    m_blk, b_blk = extract_open_blocks(reply_text)
    assert "def build_model" in m_blk and "def build_weights" in b_blk

    class OneShotReader:
        def respond(self, system, messages):
            return Turn(text=reply_text, stop="end", message={"role": "assistant", "content": reply_text}, raw={"usage": {}})

    out_dir = run_open_oneshot("open_exp1_views", reader_name="fake", max_revisions=0, cfg=cfg, out_root=tmp_path,
                               reader_obj=OneShotReader(), executor=_inproc_exec)
    r0_dir = out_dir / "round0"
    meta = json.loads((r0_dir / "meta.json").read_text())
    assert meta["arch"] == "open" and meta["total_params"] <= 10_000
    assert "EFFECTIVE 7x7 SPATIAL SENSITIVITY MAPS" in (r0_dir / "diagnostic.txt").read_text()
    loaded = load_checkpoint(r0_dir)
    verify_open_forward(loaded, n_classes=5, t_frames=8, img_size=32)

    rand_dir = make_open_random_baseline(r0_dir, seed=0, out_root=tmp_path)
    rand_loaded = load_checkpoint(rand_dir)
    verify_open_forward(rand_loaded, n_classes=5, t_frames=8, img_size=32)

    # End-to-end check through wsp.scoring.predict.predict_run
    clip_path = tmp_path / "c0.frames.npz"
    np.savez(clip_path, frames=np.full((12, 32, 32, 3), 120, dtype=np.uint8))
    fake_df = pd.DataFrame([{"clip_id": "c0", "study_id": "s0", "path": str(clip_path),
                             "n_frames": 12, "label_multi": "A4C", "label_binary": "", "subset": "5", "source": "priv"}])
    monkeypatch.setattr(predict, "read_manifest", lambda name: (fake_df.copy(), {}))
    pred_csv = predict_run(r0_dir, "views_private", subset="5", batch_size=2, tag_suffix="_test")
    preds = pd.read_csv(pred_csv)
    assert len(preds) == 1 and preds.loc[0, "pred"] in cfg["experiments"]["open_exp1_views"]["heads"]["views"]


@pytest.mark.sandbox
def test_open_oneshot_inside_frozen_apptainer_sandbox(tmp_path):
    cfg = {
        **load_yaml(OPEN_WRITE_CONFIG),
        "input": {"t_frames": 8, "img_size": 32},
        "max_params": 10_000,
    }
    reply_text = f"```python\n{VALID_MODEL_CODE}\n```\n```python\n{VALID_BUILDER_CODE}\n```"

    class OneShotReader:
        def respond(self, system, messages):
            return Turn(text=reply_text, stop="end", message={"role": "assistant", "content": reply_text}, raw={"usage": {}})

    out_dir = run_open_oneshot("open_exp1_views", reader_name="fake", max_revisions=0, cfg=cfg, out_root=tmp_path,
                               reader_obj=OneShotReader())
    loaded = load_checkpoint(out_dir / "round0")
    verify_open_forward(loaded, n_classes=5, t_frames=8, img_size=32)


def test_bug_retry_and_inspection_revision(tmp_path):
    cfg = {
        **load_yaml(OPEN_WRITE_CONFIG),
        "input": {"t_frames": 8, "img_size": 32},
        "max_params": 10_000,
        "max_error_retries": 2,
        "max_revisions": 1,
    }
    broken_builder = VALID_BUILDER_CODE.replace('W["head.bias"] = np.linspace(-0.02, 0.02, 5).astype(np.float32)', "")
    bad_reply = f"```python\n{VALID_MODEL_CODE}\n```\n```python\n{broken_builder}\n```"
    good_reply = f"```python\n{VALID_MODEL_CODE}\n```\n```python\n{VALID_BUILDER_CODE}\n```"
    revised_builder = VALID_BUILDER_CODE.replace("np.linspace(-0.02, 0.02, 5)", "np.zeros(5)")
    rev_reply = f"Revising only weights after seeing diagnostic.\n```python\n{revised_builder}\n```"

    class ScriptedReader:
        def __init__(self, replies):
            self.replies = list(replies)
            self.seen_user = []
        def respond(self, system, messages):
            self.seen_user.append(messages[-1]["content"])
            t = self.replies.pop(0)
            return Turn(text=t, stop="end", message={"role": "assistant", "content": t}, raw={"usage": {}})

    reader = ScriptedReader([bad_reply, good_reply, rev_reply])
    out_dir = run_open_oneshot("open_exp1_views", reader_name="fake", cfg=cfg, out_root=tmp_path,
                               reader_obj=reader, executor=_inproc_exec)
    assert "failed automated validation" in reader.seen_user[1]
    assert "EFFECTIVE 7x7 SPATIAL SENSITIVITY MAPS" in reader.seen_user[2]
    summary = json.loads((out_dir / "summary.json").read_text())
    assert summary == {"final_round": 1, "n_revisions": 1}
    with np.load(out_dir / "round1" / "weights.npz", allow_pickle=False) as z:
        assert np.allclose(z["head.bias"], 0.0)


def test_openai_reader_and_dotenv(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("# comment\nexport TEST_OPENAI_KEY='fake-test-key-12345'\n")
    monkeypatch.delenv("TEST_OPENAI_KEY", raising=False)
    load_dotenv(env_file)
    assert "fake-test-key-12345" == __import__("os").environ["TEST_OPENAI_KEY"]

    reader = make_reader({"provider": "openai", "model": "gpt-5.4", "effort": "high",
                          "api_key_env": "TEST_OPENAI_KEY"}, max_tokens=4096)
    assert isinstance(reader, OpenAIReader)

    calls = []
    def fake_call(payload):
        calls.append(payload)
        if "reasoning" in payload:
            raise ValueError("unsupported_reasoning: model does not support reasoning")
        return {
            "id": "resp_1",
            "status": "completed",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "hello world"}]}],
        }

    monkeypatch.setattr(reader, "_call_raw", fake_call)
    turn = reader.respond("sys", [{"role": "user", "content": "hi"}])
    assert turn.text == "hello world" and turn.stop == "end"
    assert len(calls) == 2 and "reasoning" in calls[0] and "reasoning" not in calls[1]

    t_cut = _parse_openai_response({"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"},
                                    "output": [{"type": "message", "content": [{"type": "output_text", "text": "part"}]}]})
    assert t_cut.stop == "max_tokens" and t_cut.text == "part"
    t_ref = _parse_openai_response({"status": "completed",
                                    "output": [{"type": "message", "content": [{"type": "refusal", "refusal": "no"}]}]})
    assert t_ref.stop == "refusal"
