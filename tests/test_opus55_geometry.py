"""Sanity checks for handwritten/opus55_geometry/model.py on synthetic phantoms (no real data).

Phantoms: a speckled tissue fan with dark ellipse chambers and bright wall lines, drawn per view. They check wiring,
signs and orientation (does a round cavity read as PSAX, a horizontal one as PLAX, two side-by-side ventricles as
A4C, ...), not real-world accuracy.
"""
import functools
import math
from pathlib import Path

import pytest
import torch

from wsp.open_torch import exec_solution

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "handwritten" / "opus55_geometry" / "model.py"
VIEWS = ["A2C", "A3C", "A4C", "PSAX Mitral", "PLAX Standard"]


@functools.lru_cache(maxsize=1)
def _load():
    ns = exec_solution(SRC.read_text(), name="hw_geom")
    m = ns["build_model"]()
    ns["set_weights"](m)
    return m.eval()


def _phantom(view, shift=0.0, tilt=0.0, gain=1.0, seed=0, disease=""):
    g = torch.Generator().manual_seed(seed)
    n = 224
    c = (torch.arange(n, dtype=torch.float32) + 0.5) / n
    v, u = torch.meshgrid(c, c, indexing="ij")
    v0, L = 0.04, 0.92
    r = torch.sqrt((u - 0.5) ** 2 + (v - v0) ** 2)
    ang = torch.atan2((u - 0.5).abs(), (v - v0).clamp(min=1e-6)) * 180 / math.pi
    fan = ((r < L) & (v > v0) & (ang < 42)).float()
    img = torch.full((n, n), 0.22)
    th = math.radians(tilt)

    def ell(cu, cv, ru, rv, val, rot=0.0):
        cu, cv = (0.5 + shift + math.cos(th) * (cu - 0.5) - math.sin(th) * (cv - v0),
                  v0 + math.sin(th) * (cu - 0.5) + math.cos(th) * (cv - v0))
        x, y = u - cu, v - cv
        cr, sr = math.cos(rot + th), math.sin(rot + th)
        xr, yr = cr * x + sr * y, -sr * x + cr * y
        img[(xr / ru) ** 2 + (yr / rv) ** 2 < 1] = val

    B, W = 0.03, 0.42
    if view == "A4C":
        k_r = 1.45 if disease == "tr" else 1.0
        k_l = 1.45 if disease == "mr" else 1.0
        ell(0.50, 0.42, 0.22, 0.34, W)                                    # myocardium envelope
        ell(0.41 - 0.02 * (k_r - 1), 0.32, 0.065 * k_r, 0.17, B)          # RV
        ell(0.59, 0.32, 0.07, 0.18, B)                                    # LV
        ell(0.38, 0.68, 0.075 * k_r, 0.09 * k_r, B)                       # RA
        ell(0.62, 0.68, 0.08 * k_l, 0.09 * k_l, B)                        # LA
    elif view == "A2C":
        k_l = 1.45 if disease == "mr" else 1.0
        ell(0.50, 0.42, 0.17, 0.34, W)
        ell(0.50, 0.32, 0.09, 0.19, B)
        ell(0.50, 0.68, 0.09 * k_l, 0.09 * k_l, B)
    elif view == "A3C":
        ell(0.50, 0.42, 0.20, 0.34, W)
        ell(0.50, 0.32, 0.085, 0.18, B)
        ell(0.40, 0.69, 0.08, 0.085, B)                                   # LA
        ell(0.63, 0.62, 0.045, 0.10, B)                                   # LVOT / aortic root
    elif view == "PSAX Mitral":
        ell(0.50, 0.50, 0.19, 0.19, W)
        ell(0.50, 0.50, 0.12, 0.12, B)
        ell(0.43, 0.22, 0.12, 0.035, B, rot=-0.2)                         # RV crescent
    elif view == "PLAX Standard":
        ell(0.47, 0.44, 0.40, 0.17, W)
        ell(0.40, 0.29, 0.25, 0.035, B)                                   # RV outflow band
        ell(0.38, 0.47, 0.26, 0.085, B)                                   # LV, long axis across the screen
        ell(0.76, 0.40, 0.06, 0.05, B)                                    # aortic root
        ell(0.74, 0.60, 0.08, 0.08, B)                                    # LA
    if disease == "as":
        for _ in range(4):
            cu, cv = 0.5 + 0.06 * torch.randn(1, generator=g).item(), 0.6 + 0.04 * torch.randn(1, generator=g).item()
            img[((u - cu) ** 2 + (v - cv) ** 2) < 0.03 ** 2] = 1.0
    clip = []
    for t in range(32):
        sp = 0.6 + 0.8 * torch.rand(n, n, generator=g)
        clip.append((img * sp * fan * gain).clamp(0, 1))
    return torch.stack(clip)[None]


def _run(x):
    with torch.no_grad():
        return _load()(x)


def test_shapes_and_finite():
    m = _load()
    out = _run(torch.cat([_phantom("A4C"), _phantom("PLAX Standard")]))
    for k, d in {"views": 5, "as_bin": 2, "mr_bin": 2, "tr_bin": 2, "as_multi": 4, "mr_multi": 5, "tr_multi": 5}.items():
        assert out[k].shape == (2, d) and torch.isfinite(out[k]).all(), k
    assert sum(p.numel() for p in m.parameters()) <= 10_000_000
    assert torch.isfinite(_run(torch.zeros(1, 32, 224, 224))["views"]).all()


@pytest.mark.parametrize("view", VIEWS)
@pytest.mark.parametrize("shift,tilt,gain", [(0.0, 0.0, 1.0), (0.04, 8.0, 0.6), (-0.04, -8.0, 1.4)])
def test_view_phantoms(view, shift, tilt, gain):
    logits = _run(_phantom(view, shift=shift, tilt=tilt, gain=gain))["views"][0]
    assert VIEWS[int(logits.argmax())] == view, dict(zip(VIEWS, logits.tolist()))


@pytest.mark.parametrize("view,disease,head", [("A4C", "mr", "mr_bin"), ("A2C", "mr", "mr_bin"),
                                                ("A4C", "tr", "tr_bin"), ("A4C", "as", "as_bin")])
def test_disease_raises_score(view, disease, head):
    healthy = _run(_phantom(view))[head][0, 1]
    sick = _run(_phantom(view, disease=disease))[head][0, 1]
    assert sick > healthy + 0.3, (float(healthy), float(sick))
