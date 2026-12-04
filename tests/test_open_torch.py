"""Tests for wsp.open_torch (single-head, multi-head, regression, all-in-one, and single-decode suite eval)."""
import pytest
import torch

from wsp import guard
from wsp.open_torch import load_checkpoint, render_torch_prompt, run_open_torch_oneshot
from wsp.readers import Turn

VALID_TORCH_SOL = """
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class Simple3DEchoNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv3d(1, 8, kernel_size=(3, 5, 5), stride=(2, 4, 4), padding=(1, 2, 2))
        self.norm = nn.GroupNorm(2, 8)
        self.fc = nn.Linear(8, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm(self.conv(x[:, None])))
        return self.fc(h.mean(dim=(2, 3, 4)))

def build_model() -> nn.Module:
    return Simple3DEchoNet()

def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        model.conv.weight.zero_()
        for c in range(8):
            model.conv.weight[c, 0, 1, 2, 2] = 0.2 * (c + 1)
        model.conv.bias.zero_()
        model.norm.weight.fill_(1.0)
        model.norm.bias.zero_()
        model.fc.weight.zero_()
        for i in range(5):
            model.fc.weight[i, i] = math.sqrt(2.0)
        model.fc.bias.zero_()
"""

VALID_ALL_IN_ONE_SOL = """
import torch
import torch.nn as nn

HEAD_SIZES = {
    "views": 5, "quality_bin": 2, "quality_multi": 3,
    "as_bin": 2, "mr_bin": 2, "tr_bin": 2,
    "as_multi": 4, "mr_multi": 5, "tr_multi": 5,
    "ef_bin": 2, "ef_reg": 1,
}

class UnifiedEchoNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv3d(1, 8, kernel_size=3, stride=4, padding=1)
        self.heads = nn.ModuleDict({k: nn.Linear(8, d) for k, d in HEAD_SIZES.items()})

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feat = torch.tanh(self.stem(x[:, None])).mean(dim=(2, 3, 4))
        out = {k: h(feat) for k, h in self.heads.items()}
        out["ef_reg"] = 55.0 + 15.0 * torch.tanh(out["ef_reg"])
        return out

def build_model() -> nn.Module:
    m = UnifiedEchoNet()
    set_weights(m)
    return m

def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        model.stem.weight.fill_(0.05)
        model.stem.bias.zero_()
        for name, h in model.heads.items():
            h.weight.fill_(0.1)
            h.bias.zero_()
"""


def test_scan_and_render_all_tasks():
    guard.scan(VALID_TORCH_SOL, guard.TORCH)
    guard.scan(VALID_ALL_IN_ONE_SOL, guard.TORCH)
    for t in ("views32_5", "quality_bin", "quality_multi", "severity_bin", "severity_multi", "ef_bin", "ef_reg", "all_in_one"):
        sys_p, usr_p, sha = render_torch_prompt(t)
        assert "32 frames" in usr_p and "10_000_000" in usr_p and len(sha) == 64


@pytest.mark.sandbox
def test_open_torch_views_and_all_in_one_in_apptainer(tmp_path, monkeypatch):
    class FixedReader:
        def __init__(self, code):
            self.reply = f"```python\n{code}\n```"
        def respond(self, sys_p, msgs):
            return Turn(text=self.reply, stop="end", message={"role": "assistant", "content": self.reply}, raw={"usage": {}})

    r0_v, _ = run_open_torch_oneshot(
        "fake", task_key="views32_5", t_frames=8, img_size=32, max_params=50_000,
        out_root=tmp_path, reader_obj=FixedReader(VALID_TORCH_SOL),
    )
    m_v = load_checkpoint(r0_v)
    assert m_v.eval()(torch.rand(2, 8, 32, 32)).shape == (2, 5)

    r0_aio, rand_aio = run_open_torch_oneshot(
        "fake", task_key="all_in_one", t_frames=8, img_size=32, max_params=50_000,
        out_root=tmp_path, reader_obj=FixedReader(VALID_ALL_IN_ONE_SOL),
    )
    m_aio = load_checkpoint(r0_aio)
    m_rand = load_checkpoint(rand_aio)
    # Verify reset_parameters() gave random weights distinct from programmed weights even though build_model() called set_weights()
    assert not torch.allclose(m_aio.stem.weight, m_rand.stem.weight)
    out_aio = m_aio.eval()(torch.rand(2, 8, 32, 32))
    assert set(out_aio) >= {"views", "quality_bin", "as_multi", "ef_reg"} and out_aio["ef_reg"].shape == (2, 1)
