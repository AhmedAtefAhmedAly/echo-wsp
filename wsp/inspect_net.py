"""Zero-data inspection of a written network: what it computes on analytic probe signals (no real clips), so a
writer can see its own circuit and so baselines can be checked for degenerate outputs."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from wsp.runs import head_logits, weight_stats
from wsp.writing import summarize_weights


def verify_open_forward(model: nn.Module, n_classes: int, t_frames: int, img_size: int, head_name: str = "views") -> None:
    """Check output shape, finiteness, eval determinism, and batch independence."""
    model.eval()
    g = torch.Generator().manual_seed(12345)
    x0 = 0.15 * torch.rand((t_frames, img_size, img_size), generator=g, dtype=torch.float32)
    x1 = 0.75 + 0.20 * torch.rand((t_frames, img_size, img_size), generator=g, dtype=torch.float32)
    x = torch.stack([x0, x1], dim=0)
    with torch.no_grad():
        out_a = head_logits(model, x, head_name)
        out_b = head_logits(model, x, head_name)
        out_1 = head_logits(model, x[:1], head_name)
    if out_a.ndim != 2 or tuple(out_a.shape) != (2, n_classes):
        raise ValueError(f"expected logits shape (2, {n_classes}), got {tuple(out_a.shape)}")
    if not torch.isfinite(out_a).all():
        raise ValueError("model forward produced NaN or Inf logits on valid [0, 1] input")
    if not torch.allclose(out_a, out_b, atol=1e-6):
        raise ValueError("model forward is non-deterministic in eval() mode")
    if not torch.allclose(out_a[:1], out_1, atol=1e-4, rtol=1e-4):
        raise ValueError("model forward is not batch-independent across dimension B")


def _analytic_sector_clip(t_frames: int, img_size: int, mode: str = "flat") -> torch.Tensor:
    """Pure mathematical fan-cone test signal in [0, 1] (no data): 'flat', 'speckle', or 'pulsing_ring'."""
    yy = np.linspace(0.0, 1.0, img_size, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, img_size, dtype=np.float32)[None, :]
    dy = np.maximum(yy - 0.04, 1e-4)
    ang = np.abs(np.arctan2(xx, dy))
    rad = np.sqrt(xx ** 2 + dy ** 2)
    cone = ((ang < 0.75) & (rad > 0.06) & (rad < 0.96)).astype(np.float32)
    rng = np.random.default_rng(7)
    clips = []
    for t in range(t_frames):
        if mode == "flat":
            frame = cone * 0.25
        elif mode == "speckle":
            noise = rng.normal(0.0, 0.04, size=(img_size, img_size)).astype(np.float32)
            frame = np.clip(cone * (0.25 + noise), 0.0, 1.0)
        else:
            mod = 0.08 * math.sin(2.0 * math.pi * t / max(t_frames, 1))
            ring = np.exp(-((rad - (0.50 + 0.05 * mod)) ** 2) / (2.0 * 0.12 ** 2)).astype(np.float32)
            frame = np.clip(cone * (0.22 + mod + 0.14 * ring), 0.0, 1.0)
        clips.append(frame.astype(np.float32))
    return torch.from_numpy(np.stack(clips, axis=0))[None, ...]


def inspect_open_network(
    model: nn.Module,
    weights: dict[str, np.ndarray],
    classes: list[str],
    t_frames: int,
    img_size: int,
    head_name: str = "views",
) -> str:
    """Zero-data oscilloscope & receptive-field report so an LLM can see what its programmed network computes."""
    model.eval()
    st = weight_stats(weights)
    total_p, nz_p = st["total_params"], st["nonzero_params"]
    lines = [
        f"PARAMETERS: total={total_p:,} | non-zero={nz_p:,} ({100.0 * nz_p / max(total_p, 1):.1f}%) | tensors={len(weights)}",
        "PER-TENSOR WEIGHT SUMMARY:",
        summarize_weights(weights),
        "",
        "SYNTHETIC SIGNAL-FLOW & LOGIT CALIBRATION (analytic probes, zero real data):",
        f"  {'probe':22s} | " + " | ".join(f"{c:>13s}" for c in classes) + " | top_class (prob)",
    ]
    probes = [
        ("dark_uniform (0.05)", torch.full((1, t_frames, img_size, img_size), 0.05, dtype=torch.float32)),
        ("mid_uniform (0.25)", torch.full((1, t_frames, img_size, img_size), 0.25, dtype=torch.float32)),
        ("bright_uniform (0.65)", torch.full((1, t_frames, img_size, img_size), 0.65, dtype=torch.float32)),
        ("sector_cone_flat", _analytic_sector_clip(t_frames, img_size, mode="flat")),
        ("sector_cone_speckle", _analytic_sector_clip(t_frames, img_size, mode="speckle")),
        ("sector_ring_pulsing", _analytic_sector_clip(t_frames, img_size, mode="pulsing_ring")),
    ]
    with torch.no_grad():
        for pname, x in probes:
            lg = head_logits(model, x, head_name)[0]
            pr = F.softmax(lg, dim=-1)
            top = int(torch.argmax(pr).item())
            vals = " | ".join(f"{float(v):+13.4f}" for v in lg)
            lines.append(f"  {pname:22s} | {vals} | {classes[top]} ({float(pr[top]):.2f})")

        g = torch.Generator().manual_seed(2026)
        x_rand = torch.rand((16, t_frames, img_size, img_size), generator=g, dtype=torch.float32)
        lg_r = head_logits(model, x_rand, head_name)
        pr_r = F.softmax(lg_r, dim=-1)
        preds_r = torch.argmax(pr_r, dim=-1)
        wins = [int((preds_r == i).sum().item()) for i in range(len(classes))]
        lines.append("")
        lines.append("RANDOM [0, 1] NOISE (16 clips) — BASELINE BALANCE CHECK:")
        for i, c in enumerate(classes):
            lines.append(
                f"  {c:16s}: logit={float(lg_r[:, i].mean()):+.4f} ± {float(lg_r[:, i].std()):.4f} "
                f"| mean_prob={float(pr_r[:, i].mean()):.3f} | argmax_wins={wins[i]}/16"
            )

    # Input-space Jacobian on neutral speckled sector cone -> coarse 7x7 spatial template per class
    x_jac = _analytic_sector_clip(t_frames, img_size, mode="speckle").clone().detach().requires_grad_(True)
    lg_j = head_logits(model, x_jac, head_name)[0]
    centered = lg_j - lg_j.mean()
    lines.append("")
    lines.append("EFFECTIVE 7x7 SPATIAL SENSITIVITY MAPS d(logit_c - mean_logit)/dx ON NEUTRAL SPECKLED SECTOR CONE")
    lines.append("(scaled to [-9, +9]; + means brighter tissue there boosts class c; - means darker blood cavity there boosts class c; row 0 = apex, row 6 = far field):")
    for i, c in enumerate(classes):
        grad_x = torch.autograd.grad(centered[i], x_jac, retain_graph=(i + 1 < len(classes)))[0]
        spatial = grad_x[0].mean(dim=0, keepdim=True)[None, ...]   # (1, 1, H, W)
        coarse = F.adaptive_avg_pool2d(spatial, (7, 7))[0, 0].detach().cpu().numpy()
        scale = float(np.max(np.abs(coarse)))
        lines.append(f"  [{i}] {c} (max |grad|={scale:.3e}):")
        if scale < 1e-12:
            lines.append("      (all zeros — class logit has zero gradient w.r.t. input!)")
            continue
        q = np.round(9.0 * coarse / scale).astype(int)
        for r in range(7):
            lines.append("      " + " ".join(f"{int(v):+2d}" for v in q[r]))
    model.zero_grad(set_to_none=True)
    return "\n".join(lines)


