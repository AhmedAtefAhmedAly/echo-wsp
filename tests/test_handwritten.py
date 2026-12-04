"""Sanity checks for handwritten/views_valves/model.py on synthetic phantoms (no real data).

Phantoms are drawn independently of the model's templates: ellipse chambers (dark) in a speckled tissue fan.
They only check wiring, signs and orientation, not real-world accuracy.
"""
import functools
import math
from pathlib import Path

import pytest
import torch

from wsp.open_torch import exec_solution

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "handwritten" / "views_valves" / "model.py"


@functools.lru_cache(maxsize=1)
def _load():
    ns = exec_solution(SRC.read_text(), name="hw")
    m = ns["build_model"]()
    ns["set_weights"](m)
    return m, ns


def _phantom(view: str, shift: float = 0.0, gain: float = 1.0, seed: int = 0, disease: str = "") -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    n = 224
    c = (torch.arange(n, dtype=torch.float32) + 0.5) / n
    v, u = torch.meshgrid(c, c, indexing="ij")
    v0, L = 0.08 + shift, 0.75
    r = torch.sqrt((u - 0.5) ** 2 + (v - v0) ** 2)
    ang = torch.atan2((u - 0.5).abs(), (v - v0).clamp(min=1e-6)) * 180 / math.pi
    fan = ((r < L) & (v > v0) & (ang < 40)).float()
    img = 0.30 * torch.ones(n, n)

    def ell(a, d, ra, rd, val, rot=0.0):
        uu, dd = (u - 0.5) * 1.0 + 0.5, (v - v0) / L
        x, y = uu - a, dd - d
        cr, sr = math.cos(rot), math.sin(rot)
        xr, yr = cr * x + sr * y, -sr * x + cr * y
        img[(xr / ra) ** 2 + (yr / rd) ** 2 < 1] = val

    B, W = 0.07, 0.55
    if view == "A4C":
        big_r = 1.5 if disease == "right" else 1.0
        big_l = 1.4 if disease == "la" else 1.0
        for a, d, ra, rd in ((0.41, 0.36, 0.07 * big_r, 0.20), (0.59, 0.36, 0.07, 0.20),
                             (0.37, 0.78, 0.09 * big_r, 0.11 * big_r), (0.63, 0.78, 0.09 * big_l, 0.11 * big_l)):
            ell(a, d, ra, rd, B)
        ell(0.50, 0.40, 0.012, 0.30, W)
    elif view == "A2C":
        ell(0.50, 0.38, 0.11, 0.24, B)
        ell(0.50, 0.80, 0.11, 0.10, B)
    elif view == "A3C":
        ell(0.50, 0.36, 0.10, 0.22, B)
        ell(0.42, 0.81, 0.09, 0.09, B)
        ell(0.65, 0.70, 0.05, 0.10, B)
    elif view == "PLAX Standard":
        ell(0.55, 0.21, 0.20, 0.05, B)
        ell(0.41, 0.50, 0.21, 0.08, B, rot=-0.08)
        ell(0.74, 0.40, 0.06, 0.06, B)
        ell(0.73, 0.64, 0.08, 0.08, B)
        ell(0.41, 0.68, 0.22, 0.025, 0.85)
        if disease == "avc":
            ell(0.72, 0.44, 0.04, 0.03, 1.0)
    elif view == "PSAX Mitral":
        ell(0.50, 0.55, 0.18, 0.18, W)
        ell(0.50, 0.55, 0.11, 0.11, B)
        ell(0.46, 0.26, 0.17, 0.04, B)
    speckle = 0.6 + 0.8 * torch.rand(n, n, generator=g)
    frame = (img * speckle * gain).clamp(0, 1) * fan
    return frame.expand(32, n, n).clone()


VIEWS = ["A2C", "A3C", "A4C", "PSAX Mitral", "PLAX Standard"]


def test_shapes_and_param_budget():
    m, _ = _load()
    out = m(torch.rand(2, 32, 224, 224))
    assert out["views"].shape == (2, 5)
    assert out["as_multi"].shape == (2, 4) and out["mr_multi"].shape == (2, 5) and out["tr_multi"].shape == (2, 5)
    for k in ("as_bin", "mr_bin", "tr_bin"):
        assert out[k].shape == (2, 2)
    assert sum(p.numel() for p in m.parameters()) <= 10_000_000


@pytest.mark.parametrize("shift,gain", [(0.0, 1.0), (0.06, 1.0), (0.0, 1.3), (0.10, 0.8), (0.0, 0.5), (0.04, 2.0)])
def test_phantom_views(shift, gain):
    m, _ = _load()
    x = torch.stack([_phantom(v, shift, gain, seed=i) for i, v in enumerate(VIEWS)])
    with torch.no_grad():
        pred = m(x)["views"].argmax(1).tolist()
    assert pred == list(range(5)), [VIEWS[p] for p in pred]


def test_ordinal_heads_agree_with_binary():
    m, _ = _load()
    s = torch.linspace(-4, 4, 81)[:, None]
    for name, mod_idx in (("as", 2), ("mr", 3), ("tr", 3)):
        grade = getattr(m, f"grade_{name}")(s).argmax(1)
        assert torch.equal(grade >= mod_idx, s[:, 0] > 0)


@pytest.mark.parametrize("view,disease,valve", [
    ("A4C", "la", "mr"), ("A4C", "right", "tr"), ("PLAX Standard", "avc", "as"),
])
def test_valve_scores_move_with_disease(view, disease, valve):
    m, _ = _load()
    x = torch.stack([_phantom(view, seed=7), _phantom(view, seed=7, disease=disease)])
    with torch.no_grad():
        s = m(x)[f"{valve}_bin"][:, 1]
    assert s[1] > s[0] + 0.3, s.tolist()
