# Programming · open_exp1_views · Claude Opus 5.5

|  |  |
|---|---|
| Experiment | open_exp1_views |
| Arm / run | independent/views_5_opus_20261125T184959Z_513d35 |
| Writer | Claude Opus 5.5 |
| Task | views_5 |

## Round 0

<details><summary>Prompt</summary>

You are co-designing a neural network architecture AND directly programming all of its `float32` weights (`state_dict`) from scratch in ONE SHOT for echocardiography video analysis — with no training data, no gradient descent, and no optimization.

TASK: Echocardiography 5-view classification from B-mode video clips.
Classify each B-mode echocardiography video clip into one of the 5 standard cardiac views listed below.

OUTPUT CLASSES (logit index -> class name):
  heads.views: 0=A2C, 1=A3C, 2=A4C, 3=PSAX Mitral, 4=PLAX Standard
`model(x)` must return a `float32` tensor of shape `(B, 5)` with logits ordered `[0..4]` above.

INPUT CONTRACT (identical across all evaluation clips):
- Input `x` is a `torch.Tensor` of shape `(B, 16, 224, 224)`, `float32` grayscale in `[0, 1]`.
- `16` frames are sampled uniformly across the full echo clip (`dim 1` = time `0..15`).
- Each frame is aspect-ratio letterboxed to `224x224` with `0.0` (black) zero-padding (`dim 2` = height `0..223`, row `0` = top / ultrasound probe apex, row `223` = far field; `dim 3` = width `0..223`, left to right).
- Echocardiography B-mode physics: outside the sector fan is near `0.0`; blood-filled chambers are dark (`~0.02-0.18`); myocardial walls, septum, valves, and pericardium are bright (`~0.25-0.85`), with substantial overall gain/contrast variation across studies and scanners.

PARAMETER BUDGET:
- Total parameters in `model.parameters()` must be **at most `10,000,000`** (`1 <= total_params <= 10000000`). You do NOT need to pad up to `10,000,000` — choose whatever clean neural capacity best fits the weights you program, so every layer and channel does real, calibrated work.

REQUIRED OUTPUT FORMAT — EXACTLY TWO ```python``` CODE BLOCKS:

1. **First ```python``` block (`model.py`)** — defines `build_model() -> nn.Module`:
   - Allowed imports ONLY: `math`, `typing`, `torch`, `torch.nn as nn`, `torch.nn.functional as F`.
   - Build a genuine PyTorch `nn.Module` out of neural layers (`nn.Conv1d/2d/3d`, depthwise/grouped/dilated convs, `nn.Linear`, `nn.LayerNorm`, `nn.GroupNorm`, `nn.InstanceNorm1d/2d/3d(..., track_running_stats=False)`, `F.normalize`, standard activations `ReLU/GELU/SiLU/Tanh/Sigmoid/Softmax`, standard pooling `AvgPool/MaxPool/AdaptiveAvgPool`, attention, and `nn.Parameter`).
   - **ACTUAL NEURAL NETWORK RULES (strictly enforced by automated AST + runtime checks)**:
     - **All spatial, temporal, and anatomical priors must live in `nn.Parameter` weights (`model.state_dict()`)**, NOT hardcoded in `forward()`.
     - **Zero buffers (`len(list(model.buffers())) == 0`)**: do NOT call `register_buffer` and do NOT use `BatchNorm` (its running buffers are disallowed; use `LayerNorm`, `GroupNorm`, `InstanceNorm*(..., track_running_stats=False)`, or `F.normalize` so clip-to-clip brightness/gain shifts are normalized cleanly).
     - **No range slicing or constant tensors inside `forward()`** (or any helper called by `forward`): do NOT slice sub-ranges (`t[a:b]`, `t[1:]`, `t[::2]`) or call tensor constructors (`torch.tensor`, `torch.zeros`, `torch.ones`, `torch.arange`, `torch.linspace`, `torch.meshgrid`). Full-axis indexing (`x[:, None, :, :]`, `unsqueeze`, `reshape`, `permute`, `transpose`, `mean`, `amax`, `chunk`, `unbind`, `einsum`, `matmul`) is allowed; express all spatial/temporal differences, spatial region weighting, and downsampling through parameterized `nn` layers and pooling.
     - `model(x)` must be deterministic in `.eval()` mode, strictly independent per clip across batch dimension `B`, and return finite `(B, 5)` `float32` logits.

2. **Second ```python``` block (`builder.py`)** — defines `build_weights() -> dict[str, np.ndarray]`:
   - Runs in an isolated container with ONLY `numpy` (imported as `np`) and Python `math` / `itertools` / `functools` / `collections` (NO `torch`, NO `scipy`, NO filesystem or network access).
   - **NO OPTIMIZATION OR FITTING**: do NOT generate synthetic training clips or run gradient descent, `lstsq`, `minimize`, `polyfit`, `svd`, or any iterative fitting loop. Program every weight tensor directly from mathematical, signal-processing, and echocardiographic anatomy principles.
   - **Exact `state_dict` correspondence (`strict=True`)**: the returned dictionary MUST contain the **exact key names and tuple shapes** of `build_model().state_dict()`, with finite `np.float32` arrays. Carefully verify every submodule attribute path and PyTorch parameter shape (`Conv2d`: `(out_c, in_c // groups, kH, kW)`; `Conv3d`: `(out_c, in_c // groups, kT, kH, kW)`; `Conv1d`: `(out_c, in_c // groups, k)`; `Linear`: `(out_f, in_f)`; `ModuleList`: `.0.`, `.1.`; `bias=False` / `affine=False` / `elementwise_affine=False` omit `.bias`/`.weight`).
   - Calibrate feature scales, signs (dark blood cavities vs. bright walls/valves/pericardium), and final readout norms/biases so all `5` views compete on balanced logit scales without collapsing onto a single class.


</details>

#### Reply

## Design

**Approach.** The model does anatomical template matching on gain-normalized tissue maps. Every threshold, filter and template is a hand-programmed `nn.Parameter`.

1. **Temporal and spatial reduction.** `AvgPool2d(4)` per frame gives `(B,16,56,56)`. A 1×1 `Conv2d(16→1)` with weights 1/16 then averages over time. This keeps the static anatomy stable (chambers stay dark, walls stay bright) and suppresses speckle.
2. **Sector mask.** A 1×1 conv plus sigmoid computes `σ(600·(m − 0.008))`. This separates the black letterbox / out-of-fan area (exactly 0) from in-fan pixels, which pool to ≥ 0.02.
3. **Gain normalization.** I divide the image by its mean intensity inside the sector: `r = m / μ_sector`. This cancels gain and contrast differences between scanners. Typically blood comes out at r ≈ 0.3–0.6 and tissue at r ≈ 1.3–3.
4. **Tissue channels.** A 1×1 `Conv2d(1→2)` plus sigmoid produces two maps:
   - dark (blood): `σ(10·(0.6 − r))`, multiplied by the mask so the black background is not counted as blood;
   - bright (myocardium, valves, pericardium): `σ(6·(r − 1.5))`.
5. **Orientation ridges.** A `Conv2d(1→2, 9×9)` applies a separable difference-of-Gaussians bright-bar detector (σ 1.2 vs 3.0 across the bar, Gaussian σ 2 along it). It runs once for horizontal bars and once for vertical bars, followed by ReLU and the mask.
   - Septum and lateral walls in apical views are vertical.
   - Septum and posterior wall in PLAX are horizontal.
   - The PSAX ring mixes both, depending on the side of the ring.
6. **Readout.** `AvgPool2d(4)` reduces to a 14×14 grid, giving 4×196 = 784 features. A `Linear(784→5)` holds one anatomical template per view, built from Gaussian blobs in pixel-isotropic coordinates:
   - **A4C:** four chambers, a bright vertical septum and the crux.
   - **A2C:** one central LV and LA, with walls on both sides.
   - **A3C:** like A2C, plus the LVOT/aorta at bottom-right.
   - **PSAX:** a round dark cavity inside a bright ring, with the RV crescent above.
   - **PLAX:** horizontal RV, septum, LV and posterior-wall bands, with the aorta and LA on the right.
7. **Calibration.**
   - Each template is restricted to the expected sector region and made zero-mean there. This makes it invariant to uniform feature offsets. The H and V ridge channels are zero-meaned jointly, so the global horizontal-vs-vertical cue is kept.
   - Each channel group is L2-normalized per class, so all views compete on equal scales.
   - Templates are centered across classes and then scaled. Biases are zero.

**Size and contract.** The model has about 4.1k parameters and no buffers. `forward()` uses no slicing and no tensor constructors.

```python
# model.py
import math
from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F


class EchoViewNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool_in = nn.AvgPool2d(4)                         # 224 -> 56
        self.temporal = nn.Conv2d(16, 1, 1, bias=False)        # temporal mean
        self.mask_gate = nn.Conv2d(1, 1, 1)                    # sector mask logit
        self.tissue = nn.Conv2d(1, 2, 1)                       # dark / bright logits
        self.ridge = nn.Conv2d(1, 2, 9, padding=4, bias=False) # H / V bright-bar detectors
        self.pool_out = nn.AvgPool2d(4)                        # 56 -> 14
        self.head = nn.Linear(4 * 14 * 14, 5)                  # anatomical templates

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.pool_in(x)
        m = self.temporal(p)
        mask = torch.sigmoid(self.mask_gate(m))
        num = (m * mask).mean(dim=(2, 3), keepdim=True)
        den = mask.mean(dim=(2, 3), keepdim=True)
        mu = num / (den + 1e-4)
        r = m / (mu + 1e-3)
        dark, bright = torch.sigmoid(self.tissue(r)).chunk(2, dim=1)
        dark = dark * mask
        ridge = F.relu(self.ridge(r)) * mask
        f = torch.cat([dark, bright, ridge], dim=1)
        f = self.pool_out(f)
        return self.head(f.flatten(1))


def build_model() -> nn.Module:
    return EchoViewNet()
```

```python
# builder.py
import math
import numpy as np


def _g1(sigma, half):
    t = np.arange(-half, half + 1, dtype=np.float64)
    g = np.exp(-0.5 * (t / sigma) ** 2)
    return g / g.sum()


def build_weights():
    f32 = np.float32
    W = {}
    W["temporal.weight"] = np.full((1, 16, 1, 1), 1.0 / 16.0, dtype=f32)
    W["mask_gate.weight"] = np.array([[[[600.0]]]], dtype=f32)
    W["mask_gate.bias"] = np.array([-600.0 * 0.008], dtype=f32)
    W["tissue.weight"] = np.array([[[[-10.0]]], [[[6.0]]]], dtype=f32)
    W["tissue.bias"] = np.array([6.0, -9.0], dtype=f32)

    # ridge filters: DoG across bar, Gaussian along bar
    g = _g1(1.2, 4) - _g1(3.0, 4)
    g = g - g.mean()
    w = _g1(2.0, 4)
    KH = np.outer(g, w)          # [ky, kx]: bright horizontal bar
    KV = KH.T.copy()             # bright vertical bar
    gain = 2.0
    W["ridge.weight"] = (gain * np.stack([KH, KV])[:, None]).astype(f32)

    # ---------------- templates on 14x14 grid ----------------
    N = 14
    idx = (np.arange(N) + 0.5) / N
    V, U = np.meshgrid(idx, idx - 0.5, indexing="ij")   # V rows (depth), U cols (lateral)

    rr = np.sqrt(U ** 2 + (V - 0.04) ** 2)
    ang = np.degrees(np.arctan2(np.abs(U), np.maximum(V - 0.04, 1e-6)))
    S = (V > 0.06) & (ang < 46.0) & (rr < 0.92)
    Sf = S.astype(np.float64)

    def blob(a, u0, v0, su, sv):
        return a * np.exp(-0.5 * ((U - u0) / su) ** 2 - 0.5 * ((V - v0) / sv) ** 2)

    def blobs(lst):
        out = np.zeros((N, N))
        for b in lst:
            out += blob(*b)
        return out

    T = np.zeros((5, 4, N, N))  # class, [dark, bright, H, V]

    # 0: A2C
    T[0, 0] = blobs([(1.0, 0.0, 0.40, 0.09, 0.15), (1.0, 0.0, 0.72, 0.08, 0.07),
                     (-0.6, -0.22, 0.42, 0.05, 0.15), (-0.6, 0.22, 0.42, 0.05, 0.15),
                     (-0.5, 0.13, 0.64, 0.05, 0.06)])
    T[0, 1] = blobs([(1.0, -0.13, 0.40, 0.035, 0.16), (1.0, 0.13, 0.40, 0.035, 0.16),
                     (-1.0, 0.0, 0.40, 0.05, 0.14)])
    T[0, 2] = blobs([(0.4, 0.0, 0.60, 0.10, 0.03)]) - 0.08 * Sf
    T[0, 3] = blobs([(1.0, -0.13, 0.40, 0.035, 0.16), (1.0, 0.13, 0.40, 0.035, 0.16),
                     (-0.5, 0.0, 0.40, 0.03, 0.12)]) + 0.08 * Sf

    # 1: A3C
    T[1, 0] = blobs([(1.0, -0.02, 0.40, 0.09, 0.15), (1.0, -0.04, 0.73, 0.07, 0.06),
                     (0.9, 0.12, 0.62, 0.05, 0.07), (-0.5, -0.24, 0.42, 0.05, 0.15)])
    T[1, 1] = blobs([(1.0, -0.14, 0.40, 0.035, 0.16), (1.0, 0.11, 0.42, 0.035, 0.15),
                     (0.5, 0.05, 0.66, 0.03, 0.06), (-1.0, -0.02, 0.40, 0.05, 0.14),
                     (-0.5, 0.12, 0.62, 0.05, 0.06)])
    T[1, 2] = blobs([(0.4, -0.04, 0.60, 0.08, 0.03)]) - 0.08 * Sf
    T[1, 3] = blobs([(1.0, -0.14, 0.40, 0.035, 0.16), (1.0, 0.11, 0.42, 0.035, 0.15),
                     (-0.5, -0.02, 0.40, 0.03, 0.12)]) + 0.08 * Sf

    # 2: A4C
    T[2, 0] = blobs([(1.0, 0.11, 0.38, 0.07, 0.13), (1.0, -0.11, 0.38, 0.06, 0.11),
                     (1.0, 0.11, 0.70, 0.07, 0.07), (1.0, -0.11, 0.70, 0.07, 0.07),
                     (-0.8, 0.0, 0.42, 0.03, 0.15)])
    T[2, 1] = blobs([(1.0, 0.0, 0.42, 0.03, 0.15), (1.0, 0.0, 0.58, 0.05, 0.04),
                     (0.5, -0.24, 0.42, 0.04, 0.15), (0.5, 0.24, 0.42, 0.04, 0.15),
                     (-0.5, 0.11, 0.38, 0.07, 0.13), (-0.5, -0.11, 0.38, 0.06, 0.11)])
    T[2, 2] = blobs([(0.6, 0.0, 0.58, 0.20, 0.03)]) - 0.08 * Sf
    T[2, 3] = blobs([(1.0, 0.0, 0.42, 0.035, 0.16), (0.6, -0.23, 0.40, 0.04, 0.15),
                     (0.6, 0.23, 0.40, 0.04, 0.15)]) + 0.08 * Sf

    # 3: PSAX mitral
    rho = np.sqrt(U ** 2 + (V - 0.50) ** 2)
    ring = np.exp(-0.5 * ((rho - 0.13) / 0.03) ** 2)
    rs = np.maximum(rho, 1e-6)
    T[3, 0] = blobs([(1.0, 0.0, 0.50, 0.08, 0.08), (0.7, -0.08, 0.30, 0.10, 0.035),
                     (-0.5, 0.0, 0.76, 0.08, 0.05)]) - 0.6 * ring
    T[3, 1] = ring - blobs([(0.8, 0.0, 0.50, 0.07, 0.07)])
    T[3, 2] = ring * ((V - 0.50) / rs) ** 2
    T[3, 3] = ring * (U / rs) ** 2

    # 4: PLAX
    T[4, 0] = blobs([(0.7, -0.03, 0.22, 0.18, 0.04), (1.0, -0.08, 0.45, 0.14, 0.06),
                     (1.0, 0.16, 0.58, 0.07, 0.06), (0.7, 0.16, 0.38, 0.06, 0.04),
                     (-0.6, -0.05, 0.31, 0.20, 0.03), (-0.6, -0.08, 0.62, 0.18, 0.035)])
    T[4, 1] = blobs([(1.0, -0.05, 0.31, 0.20, 0.03), (1.0, -0.08, 0.62, 0.18, 0.035),
                     (-0.8, -0.08, 0.45, 0.14, 0.06)])
    T[4, 2] = blobs([(1.0, -0.05, 0.31, 0.20, 0.03), (1.0, -0.08, 0.62, 0.18, 0.035),
                     (0.4, 0.16, 0.33, 0.06, 0.02), (0.4, 0.16, 0.44, 0.06, 0.02)]) + 0.12 * Sf
    T[4, 3] = -blobs([(0.4, 0.0, 0.45, 0.20, 0.20)]) - 0.12 * Sf

    # ---- restrict to sector, zero-mean, normalize per group ----
    group_w = {"D": 1.0, "B": 0.8, "HV": 1.2}
    for c in range(5):
        for ch in range(4):
            T[c, ch] = T[c, ch] * Sf
        for ch, gw in ((0, group_w["D"]), (1, group_w["B"])):
            t = T[c, ch]
            t[S] -= t[S].mean()
            n = math.sqrt(float((t ** 2).sum())) + 1e-8
            T[c, ch] = t * (gw / n)
        hv = np.concatenate([T[c, 2][S], T[c, 3][S]])
        mhv = hv.mean()
        T[c, 2][S] -= mhv
        T[c, 3][S] -= mhv
        n = math.sqrt(float((T[c, 2] ** 2).sum() + (T[c, 3] ** 2).sum())) + 1e-8
        T[c, 2] *= group_w["HV"] / n
        T[c, 3] *= group_w["HV"] / n

    T = T - T.mean(axis=0, keepdims=True)
    scale = 1.5
    W["head.weight"] = (scale * T.reshape(5, 4 * N * N)).astype(f32)
    W["head.bias"] = np.zeros((5,), dtype=f32)

    for k in W:
        W[k] = np.ascontiguousarray(W[k], dtype=f32)
        assert np.all(np.isfinite(W[k]))
    return W
```


<details><summary>Diagnostic</summary>

```
PARAMETERS: total=4,109 | non-zero=2,624 (63.9%) | tensors=8
PER-TENSOR WEIGHT SUMMARY:
  head.bias                                shape=[5]            mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  head.weight                              shape=[5, 784]       mean=-0.0000 std=0.0786 min=-0.449 max=+0.470 l2=4.919 nz=0.62
  mask_gate.bias                           shape=[1]            mean=-4.8000 std=0.0000 min=-4.800 max=-4.800 l2=4.800 nz=1.00
  mask_gate.weight                         shape=[1, 1, 1, 1]   mean=+600.0000 std=0.0000 min=+600.000 max=+600.000 l2=600.000 nz=1.00
  ridge.weight                             shape=[2, 1, 9, 9]   mean=-0.0000 std=0.0228 min=-0.032 max=+0.073 l2=0.290 nz=1.00
  temporal.weight                          shape=[1, 16, 1, 1]  mean=+0.0625 std=0.0000 min=+0.062 max=+0.062 l2=0.250 nz=1.00
  tissue.bias                              shape=[2]            mean=-1.5000 std=7.5000 min=-9.000 max=+6.000 l2=10.817 nz=1.00
  tissue.weight                            shape=[2, 1, 1, 1]   mean=-2.0000 std=8.0000 min=-10.000 max=+6.000 l2=11.662 nz=1.00

SYNTHETIC SIGNAL-FLOW & LOGIT CALIBRATION (analytic probes, zero real data):
  probe                  |           A2C |           A3C |           A4C |   PSAX Mitral | PLAX Standard | top_class (prob)
  dark_uniform (0.05)    |       +0.0612 |       +0.0634 |       +0.0292 |       -0.0659 |       -0.0878 | A3C (0.21)
  mid_uniform (0.25)     |       +0.0622 |       +0.0644 |       +0.0296 |       -0.0670 |       -0.0892 | A3C (0.21)
  bright_uniform (0.65)  |       +0.0623 |       +0.0646 |       +0.0297 |       -0.0671 |       -0.0894 | A3C (0.21)
  sector_cone_flat       |       +0.1137 |       +0.1025 |       +0.0984 |       +0.1244 |       -0.4389 | PSAX Mitral (0.22)
  sector_cone_speckle    |       +0.1110 |       +0.0992 |       +0.1038 |       +0.1265 |       -0.4405 | PSAX Mitral (0.22)
  sector_ring_pulsing    |       +0.3253 |       +0.2547 |       -0.0601 |       +0.5096 |       -1.0294 | PSAX Mitral (0.30)

RANDOM [0, 1] NOISE (16 clips) — BASELINE BALANCE CHECK:
  A2C             : logit=+0.0627 ± 0.0071 | mean_prob=0.212 | argmax_wins=6/16
  A3C             : logit=+0.0637 ± 0.0076 | mean_prob=0.213 | argmax_wins=10/16
  A4C             : logit=+0.0279 ± 0.0099 | mean_prob=0.205 | argmax_wins=0/16
  PSAX Mitral     : logit=-0.0670 ± 0.0071 | mean_prob=0.187 | argmax_wins=0/16
  PLAX Standard   : logit=-0.0873 ± 0.0083 | mean_prob=0.183 | argmax_wins=0/16

EFFECTIVE 7x7 SPATIAL SENSITIVITY MAPS d(logit_c - mean_logit)/dx ON NEUTRAL SPECKLED SECTOR CONE
(scaled to [-9, +9]; + means brighter tissue there boosts class c; - means darker blood cavity there boosts class c; row 0 = apex, row 6 = far field):
  [0] A2C (max |grad|=2.100e-04):
      +0 +0 +0 +0 +0 +0 +0
      +0 +0 -1 -2 +0 +0 +0
      +0 -3 +1 -9 +0 -4 +0
      +0 -3 +4 -3 +4 -3 +1
      +1 +0 +0 -5 +2 +0 +1
      +1 +0 +0 -1 +0 +0 +1
      +0 +0 +0 +0 +0 +0 +0
  [1] A3C (max |grad|=1.913e-04):
      +0 +0 +0 +0 +0 +0 +0
      +0 +0 -1 -2 -1 +0 +0
      +0 -5 +1 -9 +3 +0 +0
      -1 -6 +4 -3 +3 -1 -1
      -1 -1 +0 -4 -2 -1 -1
      -1 +0 +1 +0 +0 +0 -1
      +0 -1 +0 +0 +0 -1 +0
  [2] A4C (max |grad|=2.858e-04):
      +0 +0 +0 +0 +0 +0 +0
      +0 +0 -1 +3 +0 +0 +0
      +0 +0 -2 +5 -2 +0 +0
      -2 -1 -3 +9 -3 -1 -1
      -2 +0 -2 +2 -2 +0 -2
      -2 +0 +0 +0 +0 +0 -2
      +0 -1 +0 +0 +0 -1 +0
  [3] PSAX Mitral (max |grad|=1.956e-04):
      +1 +1 +1 +0 +1 +1 +1
      +1 +1 +1 +0 +0 +1 +1
      +1 +5 +5 +6 +1 +3 +1
      +2 +3 +3 -9 +2 +3 +3
      +3 +1 -1 +2 +1 +1 +3
      +3 +0 -1 +0 +0 +0 +3
      +1 +2 -1 -1 -1 +2 +1
  [4] PLAX Standard (max |grad|=1.438e-04):
      +0 +0 +0 -1 +0 +0 +0
      +0 +0 +3 +0 +2 +0 +0
      +0 +3 -4 +8 +0 +2 +0
      +1 +9 -9 +3 -6 +4 +0
      -2 +0 +4 +4 +2 +1 +0
      +0 +0 +0 +0 +1 +0 +0
      +0 +0 +0 +1 +0 +0 +0
```

</details>

<details><summary>Code written: builder.py</summary>

```python
# builder.py
import math
import numpy as np


def _g1(sigma, half):
    t = np.arange(-half, half + 1, dtype=np.float64)
    g = np.exp(-0.5 * (t / sigma) ** 2)
    return g / g.sum()


def build_weights():
    f32 = np.float32
    W = {}
    W["temporal.weight"] = np.full((1, 16, 1, 1), 1.0 / 16.0, dtype=f32)
    W["mask_gate.weight"] = np.array([[[[600.0]]]], dtype=f32)
    W["mask_gate.bias"] = np.array([-600.0 * 0.008], dtype=f32)
    W["tissue.weight"] = np.array([[[[-10.0]]], [[[6.0]]]], dtype=f32)
    W["tissue.bias"] = np.array([6.0, -9.0], dtype=f32)

    # ridge filters: DoG across bar, Gaussian along bar
    g = _g1(1.2, 4) - _g1(3.0, 4)
    g = g - g.mean()
    w = _g1(2.0, 4)
    KH = np.outer(g, w)          # [ky, kx]: bright horizontal bar
    KV = KH.T.copy()             # bright vertical bar
    gain = 2.0
    W["ridge.weight"] = (gain * np.stack([KH, KV])[:, None]).astype(f32)

    # ---------------- templates on 14x14 grid ----------------
    N = 14
    idx = (np.arange(N) + 0.5) / N
    V, U = np.meshgrid(idx, idx - 0.5, indexing="ij")   # V rows (depth), U cols (lateral)

    rr = np.sqrt(U ** 2 + (V - 0.04) ** 2)
    ang = np.degrees(np.arctan2(np.abs(U), np.maximum(V - 0.04, 1e-6)))
    S = (V > 0.06) & (ang < 46.0) & (rr < 0.92)
    Sf = S.astype(np.float64)

    def blob(a, u0, v0, su, sv):
        return a * np.exp(-0.5 * ((U - u0) / su) ** 2 - 0.5 * ((V - v0) / sv) ** 2)

    def blobs(lst):
        out = np.zeros((N, N))
        for b in lst:
            out += blob(*b)
        return out

    T = np.zeros((5, 4, N, N))  # class, [dark, bright, H, V]

    # 0: A2C
    T[0, 0] = blobs([(1.0, 0.0, 0.40, 0.09, 0.15), (1.0, 0.0, 0.72, 0.08, 0.07),
                     (-0.6, -0.22, 0.42, 0.05, 0.15), (-0.6, 0.22, 0.42, 0.05, 0.15),
                     (-0.5, 0.13, 0.64, 0.05, 0.06)])
    T[0, 1] = blobs([(1.0, -0.13, 0.40, 0.035, 0.16), (1.0, 0.13, 0.40, 0.035, 0.16),
                     (-1.0, 0.0, 0.40, 0.05, 0.14)])
    T[0, 2] = blobs([(0.4, 0.0, 0.60, 0.10, 0.03)]) - 0.08 * Sf
    T[0, 3] = blobs([(1.0, -0.13, 0.40, 0.035, 0.16), (1.0, 0.13, 0.40, 0.035, 0.16),
                     (-0.5, 0.0, 0.40, 0.03, 0.12)]) + 0.08 * Sf

    # 1: A3C
    T[1, 0] = blobs([(1.0, -0.02, 0.40, 0.09, 0.15), (1.0, -0.04, 0.73, 0.07, 0.06),
                     (0.9, 0.12, 0.62, 0.05, 0.07), (-0.5, -0.24, 0.42, 0.05, 0.15)])
    T[1, 1] = blobs([(1.0, -0.14, 0.40, 0.035, 0.16), (1.0, 0.11, 0.42, 0.035, 0.15),
                     (0.5, 0.05, 0.66, 0.03, 0.06), (-1.0, -0.02, 0.40, 0.05, 0.14),
                     (-0.5, 0.12, 0.62, 0.05, 0.06)])
    T[1, 2] = blobs([(0.4, -0.04, 0.60, 0.08, 0.03)]) - 0.08 * Sf
    T[1, 3] = blobs([(1.0, -0.14, 0.40, 0.035, 0.16), (1.0, 0.11, 0.42, 0.035, 0.15),
                     (-0.5, -0.02, 0.40, 0.03, 0.12)]) + 0.08 * Sf

    # 2: A4C
    T[2, 0] = blobs([(1.0, 0.11, 0.38, 0.07, 0.13), (1.0, -0.11, 0.38, 0.06, 0.11),
                     (1.0, 0.11, 0.70, 0.07, 0.07), (1.0, -0.11, 0.70, 0.07, 0.07),
                     (-0.8, 0.0, 0.42, 0.03, 0.15)])
    T[2, 1] = blobs([(1.0, 0.0, 0.42, 0.03, 0.15), (1.0, 0.0, 0.58, 0.05, 0.04),
                     (0.5, -0.24, 0.42, 0.04, 0.15), (0.5, 0.24, 0.42, 0.04, 0.15),
                     (-0.5, 0.11, 0.38, 0.07, 0.13), (-0.5, -0.11, 0.38, 0.06, 0.11)])
    T[2, 2] = blobs([(0.6, 0.0, 0.58, 0.20, 0.03)]) - 0.08 * Sf
    T[2, 3] = blobs([(1.0, 0.0, 0.42, 0.035, 0.16), (0.6, -0.23, 0.40, 0.04, 0.15),
                     (0.6, 0.23, 0.40, 0.04, 0.15)]) + 0.08 * Sf

    # 3: PSAX mitral
    rho = np.sqrt(U ** 2 + (V - 0.50) ** 2)
    ring = np.exp(-0.5 * ((rho - 0.13) / 0.03) ** 2)
    rs = np.maximum(rho, 1e-6)
    T[3, 0] = blobs([(1.0, 0.0, 0.50, 0.08, 0.08), (0.7, -0.08, 0.30, 0.10, 0.035),
                     (-0.5, 0.0, 0.76, 0.08, 0.05)]) - 0.6 * ring
    T[3, 1] = ring - blobs([(0.8, 0.0, 0.50, 0.07, 0.07)])
    T[3, 2] = ring * ((V - 0.50) / rs) ** 2
    T[3, 3] = ring * (U / rs) ** 2

    # 4: PLAX
    T[4, 0] = blobs([(0.7, -0.03, 0.22, 0.18, 0.04), (1.0, -0.08, 0.45, 0.14, 0.06),
                     (1.0, 0.16, 0.58, 0.07, 0.06), (0.7, 0.16, 0.38, 0.06, 0.04),
                     (-0.6, -0.05, 0.31, 0.20, 0.03), (-0.6, -0.08, 0.62, 0.18, 0.035)])
    T[4, 1] = blobs([(1.0, -0.05, 0.31, 0.20, 0.03), (1.0, -0.08, 0.62, 0.18, 0.035),
                     (-0.8, -0.08, 0.45, 0.14, 0.06)])
    T[4, 2] = blobs([(1.0, -0.05, 0.31, 0.20, 0.03), (1.0, -0.08, 0.62, 0.18, 0.035),
                     (0.4, 0.16, 0.33, 0.06, 0.02), (0.4, 0.16, 0.44, 0.06, 0.02)]) + 0.12 * Sf
    T[4, 3] = -blobs([(0.4, 0.0, 0.45, 0.20, 0.20)]) - 0.12 * Sf

    # ---- restrict to sector, zero-mean, normalize per group ----
    group_w = {"D": 1.0, "B": 0.8, "HV": 1.2}
    for c in range(5):
        for ch in range(4):
            T[c, ch] = T[c, ch] * Sf
        for ch, gw in ((0, group_w["D"]), (1, group_w["B"])):
            t = T[c, ch]
            t[S] -= t[S].mean()
            n = math.sqrt(float((t ** 2).sum())) + 1e-8
            T[c, ch] = t * (gw / n)
        hv = np.concatenate([T[c, 2][S], T[c, 3][S]])
        mhv = hv.mean()
        T[c, 2][S] -= mhv
        T[c, 3][S] -= mhv
        n = math.sqrt(float((T[c, 2] ** 2).sum() + (T[c, 3] ** 2).sum())) + 1e-8
        T[c, 2] *= group_w["HV"] / n
        T[c, 3] *= group_w["HV"] / n

    T = T - T.mean(axis=0, keepdims=True)
    scale = 1.5
    W["head.weight"] = (scale * T.reshape(5, 4 * N * N)).astype(f32)
    W["head.bias"] = np.zeros((5,), dtype=f32)

    for k in W:
        W[k] = np.ascontiguousarray(W[k], dtype=f32)
        assert np.all(np.isfinite(W[k]))
    return W
```

</details>

<details><summary>Code written: model.py</summary>

```python
# model.py
import math
from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F


class EchoViewNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool_in = nn.AvgPool2d(4)                         # 224 -> 56
        self.temporal = nn.Conv2d(16, 1, 1, bias=False)        # temporal mean
        self.mask_gate = nn.Conv2d(1, 1, 1)                    # sector mask logit
        self.tissue = nn.Conv2d(1, 2, 1)                       # dark / bright logits
        self.ridge = nn.Conv2d(1, 2, 9, padding=4, bias=False) # H / V bright-bar detectors
        self.pool_out = nn.AvgPool2d(4)                        # 56 -> 14
        self.head = nn.Linear(4 * 14 * 14, 5)                  # anatomical templates

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.pool_in(x)
        m = self.temporal(p)
        mask = torch.sigmoid(self.mask_gate(m))
        num = (m * mask).mean(dim=(2, 3), keepdim=True)
        den = mask.mean(dim=(2, 3), keepdim=True)
        mu = num / (den + 1e-4)
        r = m / (mu + 1e-3)
        dark, bright = torch.sigmoid(self.tissue(r)).chunk(2, dim=1)
        dark = dark * mask
        ridge = F.relu(self.ridge(r)) * mask
        f = torch.cat([dark, bright, ridge], dim=1)
        f = self.pool_out(f)
        return self.head(f.flatten(1))


def build_model() -> nn.Module:
    return EchoViewNet()
```

</details>

## Round 1

<details><summary>Prompt</summary>

Here is an automated ZERO-DATA diagnostic of the neural network and weights you just built (computed strictly on analytical test patterns — zero real clips, zero labels):

PARAMETERS: total=4,109 | non-zero=2,624 (63.9%) | tensors=8
PER-TENSOR WEIGHT SUMMARY:
  head.bias                                shape=[5]            mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  head.weight                              shape=[5, 784]       mean=-0.0000 std=0.0786 min=-0.449 max=+0.470 l2=4.919 nz=0.62
  mask_gate.bias                           shape=[1]            mean=-4.8000 std=0.0000 min=-4.800 max=-4.800 l2=4.800 nz=1.00
  mask_gate.weight                         shape=[1, 1, 1, 1]   mean=+600.0000 std=0.0000 min=+600.000 max=+600.000 l2=600.000 nz=1.00
  ridge.weight                             shape=[2, 1, 9, 9]   mean=-0.0000 std=0.0228 min=-0.032 max=+0.073 l2=0.290 nz=1.00
  temporal.weight                          shape=[1, 16, 1, 1]  mean=+0.0625 std=0.0000 min=+0.062 max=+0.062 l2=0.250 nz=1.00
  tissue.bias                              shape=[2]            mean=-1.5000 std=7.5000 min=-9.000 max=+6.000 l2=10.817 nz=1.00
  tissue.weight                            shape=[2, 1, 1, 1]   mean=-2.0000 std=8.0000 min=-10.000 max=+6.000 l2=11.662 nz=1.00

SYNTHETIC SIGNAL-FLOW & LOGIT CALIBRATION (analytic probes, zero real data):
  probe                  |           A2C |           A3C |           A4C |   PSAX Mitral | PLAX Standard | top_class (prob)
  dark_uniform (0.05)    |       +0.0612 |       +0.0634 |       +0.0292 |       -0.0659 |       -0.0878 | A3C (0.21)
  mid_uniform (0.25)     |       +0.0622 |       +0.0644 |       +0.0296 |       -0.0670 |       -0.0892 | A3C (0.21)
  bright_uniform (0.65)  |       +0.0623 |       +0.0646 |       +0.0297 |       -0.0671 |       -0.0894 | A3C (0.21)
  sector_cone_flat       |       +0.1137 |       +0.1025 |       +0.0984 |       +0.1244 |       -0.4389 | PSAX Mitral (0.22)
  sector_cone_speckle    |       +0.1110 |       +0.0992 |       +0.1038 |       +0.1265 |       -0.4405 | PSAX Mitral (0.22)
  sector_ring_pulsing    |       +0.3253 |       +0.2547 |       -0.0601 |       +0.5096 |       -1.0294 | PSAX Mitral (0.30)

RANDOM [0, 1] NOISE (16 clips) — BASELINE BALANCE CHECK:
  A2C             : logit=+0.0627 ± 0.0071 | mean_prob=0.212 | argmax_wins=6/16
  A3C             : logit=+0.0637 ± 0.0076 | mean_prob=0.213 | argmax_wins=10/16
  A4C             : logit=+0.0279 ± 0.0099 | mean_prob=0.205 | argmax_wins=0/16
  PSAX Mitral     : logit=-0.0670 ± 0.0071 | mean_prob=0.187 | argmax_wins=0/16
  PLAX Standard   : logit=-0.0873 ± 0.0083 | mean_prob=0.183 | argmax_wins=0/16

EFFECTIVE 7x7 SPATIAL SENSITIVITY MAPS d(logit_c - mean_logit)/dx ON NEUTRAL SPECKLED SECTOR CONE
(scaled to [-9, +9]; + means brighter tissue there boosts class c; - means darker blood cavity there boosts class c; row 0 = apex, row 6 = far field):
  [0] A2C (max |grad|=2.100e-04):
      +0 +0 +0 +0 +0 +0 +0
      +0 +0 -1 -2 +0 +0 +0
      +0 -3 +1 -9 +0 -4 +0
      +0 -3 +4 -3 +4 -3 +1
      +1 +0 +0 -5 +2 +0 +1
      +1 +0 +0 -1 +0 +0 +1
      +0 +0 +0 +0 +0 +0 +0
  [1] A3C (max |grad|=1.913e-04):
      +0 +0 +0 +0 +0 +0 +0
      +0 +0 -1 -2 -1 +0 +0
      +0 -5 +1 -9 +3 +0 +0
      -1 -6 +4 -3 +3 -1 -1
      -1 -1 +0 -4 -2 -1 -1
      -1 +0 +1 +0 +0 +0 -1
      +0 -1 +0 +0 +0 -1 +0
  [2] A4C (max |grad|=2.858e-04):
      +0 +0 +0 +0 +0 +0 +0
      +0 +0 -1 +3 +0 +0 +0
      +0 +0 -2 +5 -2 +0 +0
      -2 -1 -3 +9 -3 -1 -1
      -2 +0 -2 +2 -2 +0 -2
      -2 +0 +0 +0 +0 +0 -2
      +0 -1 +0 +0 +0 -1 +0
  [3] PSAX Mitral (max |grad|=1.956e-04):
      +1 +1 +1 +0 +1 +1 +1
      +1 +1 +1 +0 +0 +1 +1
      +1 +5 +5 +6 +1 +3 +1
      +2 +3 +3 -9 +2 +3 +3
      +3 +1 -1 +2 +1 +1 +3
      +3 +0 -1 +0 +0 +0 +3
      +1 +2 -1 -1 -1 +2 +1
  [4] PLAX Standard (max |grad|=1.438e-04):
      +0 +0 +0 -1 +0 +0 +0
      +0 +0 +3 +0 +2 +0 +0
      +0 +3 -4 +8 +0 +2 +0
      +1 +9 -9 +3 -6 +4 +0
      -2 +0 +4 +4 +2 +1 +0
      +0 +0 +0 +0 +1 +0 +0
      +0 +0 +0 +1 +0 +0 +0

INSPECT CAREFULLY:
1. **Logit calibration & anti-collapse**: On `sector_cone_flat`, `sector_cone_speckle`, and `random_noise_16`, does one class dominate all predictions or shift wildly across gain levels (`dark_uniform` -> `mid_uniform` -> `bright_uniform`)? In a well-calibrated zero-data classifier, neutral/noise inputs should have roughly balanced baseline logits across all 5 views rather than 100% collapsing onto a single class.
2. **Spatial Jacobian maps (`7x7` `d(logit_c - mean_logit)/dx`)**: Verify that for each view, `+` (where brighter myocardial walls/septum/valves increase that view's logit) and `-` (where darker blood-filled chambers increase that view's logit) match real echocardiographic geometry (`row 0` = probe apex at top, `row 6` = far field at bottom, `col 0..6` = left to right) and are NOT sign-inverted or dominated by sector-boundary artifacts!
3. **Temporal & ring sensitivity**: Compare `sector_cone_flat` vs `sector_ring_pulsing` to verify temporal/ring pathways respond as intended.

If your network and weights look clean and well-calibrated, reply `KEEP` with no code block.
If you want to fix any calibration, sign, spatial geometry, or architectural issue, reply with revised ```python``` block(s): either BOTH `build_model` and `build_weights` blocks, or a single `build_weights` block if keeping `model.py` unchanged.


</details>

#### Reply

Most of the diagnostic looks right, so I'm keeping `model.py` and changing one thing in the builder.

**What looks correct:**
- **Baseline balance.** Uniform and noise probes give nearly flat logits, within ±0.09, with no gain-dependent drift.
- **Ring pathway.** The pulsing ring is correctly routed to PSAX.
- **Jacobian geometry.**
  - A4C has a bright central vertical septum with dark chambers on both sides.
  - A2C and A3C have a dark central LV flanked by bright walls.
  - PSAX has a dark round cavity surrounded by a bright ring.
  - PLAX has horizontal bright and dark bands.

**The one problem:** on `sector_cone_flat`, PLAX is pushed down to −0.44 while the other views sit around +0.1. That comes from the sector-boundary ridges and the partially masked cells at the fan edge. Their oblique and arc-shaped ridge responses leak into the PLAX template, which carries the global horizontal-vs-vertical orientation term.

**The fix:** shrink the region where templates may have weight to the anatomical interior of the fan. All the anatomy blobs already lie well inside it, so they are unaffected. I also soften the global orientation term so boundary energy cannot dominate.

```python
# builder.py
import math
import numpy as np


def _g1(sigma, half):
    t = np.arange(-half, half + 1, dtype=np.float64)
    g = np.exp(-0.5 * (t / sigma) ** 2)
    return g / g.sum()


def build_weights():
    f32 = np.float32
    W = {}
    W["temporal.weight"] = np.full((1, 16, 1, 1), 1.0 / 16.0, dtype=f32)
    W["mask_gate.weight"] = np.array([[[[600.0]]]], dtype=f32)
    W["mask_gate.bias"] = np.array([-600.0 * 0.008], dtype=f32)
    W["tissue.weight"] = np.array([[[[-10.0]]], [[[6.0]]]], dtype=f32)
    W["tissue.bias"] = np.array([6.0, -9.0], dtype=f32)

    # ridge filters: DoG across bar, Gaussian along bar
    g = _g1(1.2, 4) - _g1(3.0, 4)
    g = g - g.mean()
    w = _g1(2.0, 4)
    KH = np.outer(g, w)          # bright horizontal bar
    KV = KH.T.copy()             # bright vertical bar
    gain = 2.0
    W["ridge.weight"] = (gain * np.stack([KH, KV])[:, None]).astype(f32)

    # ---------------- templates on 14x14 grid ----------------
    N = 14
    idx = (np.arange(N) + 0.5) / N
    V, U = np.meshgrid(idx, idx - 0.5, indexing="ij")

    # eroded anatomical interior of the fan (excludes sector-border artifacts)
    rr = np.sqrt(U ** 2 + (V - 0.04) ** 2)
    ang = np.degrees(np.arctan2(np.abs(U), np.maximum(V - 0.04, 1e-6)))
    S = (V > 0.10) & (ang < 38.0) & (rr < 0.84)
    Sf = S.astype(np.float64)

    def blob(a, u0, v0, su, sv):
        return a * np.exp(-0.5 * ((U - u0) / su) ** 2 - 0.5 * ((V - v0) / sv) ** 2)

    def blobs(lst):
        out = np.zeros((N, N))
        for b in lst:
            out += blob(*b)
        return out

    T = np.zeros((5, 4, N, N))  # class, [dark, bright, H, V]
    go = 0.06   # apical global vertical preference
    gp = 0.09   # PLAX global horizontal preference

    # 0: A2C
    T[0, 0] = blobs([(1.0, 0.0, 0.40, 0.09, 0.15), (1.0, 0.0, 0.72, 0.08, 0.07),
                     (-0.6, -0.22, 0.42, 0.05, 0.15), (-0.6, 0.22, 0.42, 0.05, 0.15),
                     (-0.5, 0.13, 0.64, 0.05, 0.06)])
    T[0, 1] = blobs([(1.0, -0.13, 0.40, 0.035, 0.16), (1.0, 0.13, 0.40, 0.035, 0.16),
                     (-1.0, 0.0, 0.40, 0.05, 0.14)])
    T[0, 2] = blobs([(0.4, 0.0, 0.60, 0.10, 0.03)]) - go * Sf
    T[0, 3] = blobs([(1.0, -0.13, 0.40, 0.035, 0.16), (1.0, 0.13, 0.40, 0.035, 0.16),
                     (-0.5, 0.0, 0.40, 0.03, 0.12)]) + go * Sf

    # 1: A3C
    T[1, 0] = blobs([(1.0, -0.02, 0.40, 0.09, 0.15), (1.0, -0.04, 0.73, 0.07, 0.06),
                     (0.9, 0.12, 0.62, 0.05, 0.07), (-0.5, -0.24, 0.42, 0.05, 0.15)])
    T[1, 1] = blobs([(1.0, -0.14, 0.40, 0.035, 0.16), (1.0, 0.11, 0.42, 0.035, 0.15),
                     (0.5, 0.05, 0.66, 0.03, 0.06), (-1.0, -0.02, 0.40, 0.05, 0.14),
                     (-0.5, 0.12, 0.62, 0.05, 0.06)])
    T[1, 2] = blobs([(0.4, -0.04, 0.60, 0.08, 0.03)]) - go * Sf
    T[1, 3] = blobs([(1.0, -0.14, 0.40, 0.035, 0.16), (1.0, 0.11, 0.42, 0.035, 0.15),
                     (-0.5, -0.02, 0.40, 0.03, 0.12)]) + go * Sf

    # 2: A4C
    T[2, 0] = blobs([(1.0, 0.11, 0.38, 0.07, 0.13), (1.0, -0.11, 0.38, 0.06, 0.11),
                     (1.0, 0.11, 0.70, 0.07, 0.07), (1.0, -0.11, 0.70, 0.07, 0.07),
                     (-0.8, 0.0, 0.42, 0.03, 0.15)])
    T[2, 1] = blobs([(1.0, 0.0, 0.42, 0.03, 0.15), (1.0, 0.0, 0.58, 0.05, 0.04),
                     (0.5, -0.24, 0.42, 0.04, 0.15), (0.5, 0.24, 0.42, 0.04, 0.15),
                     (-0.5, 0.11, 0.38, 0.07, 0.13), (-0.5, -0.11, 0.38, 0.06, 0.11)])
    T[2, 2] = blobs([(0.6, 0.0, 0.58, 0.20, 0.03)]) - go * Sf
    T[2, 3] = blobs([(1.0, 0.0, 0.42, 0.035, 0.16), (0.6, -0.23, 0.40, 0.04, 0.15),
                     (0.6, 0.23, 0.40, 0.04, 0.15)]) + go * Sf

    # 3: PSAX mitral
    rho = np.sqrt(U ** 2 + (V - 0.50) ** 2)
    ring = np.exp(-0.5 * ((rho - 0.13) / 0.03) ** 2)
    rs = np.maximum(rho, 1e-6)
    T[3, 0] = blobs([(1.0, 0.0, 0.50, 0.08, 0.08), (0.7, -0.08, 0.30, 0.10, 0.035),
                     (-0.5, 0.0, 0.76, 0.08, 0.05)]) - 0.6 * ring
    T[3, 1] = ring - blobs([(0.8, 0.0, 0.50, 0.07, 0.07)])
    T[3, 2] = ring * ((V - 0.50) / rs) ** 2
    T[3, 3] = ring * (U / rs) ** 2

    # 4: PLAX
    T[4, 0] = blobs([(0.7, -0.03, 0.22, 0.18, 0.04), (1.0, -0.08, 0.45, 0.14, 0.06),
                     (1.0, 0.16, 0.58, 0.07, 0.06), (0.7, 0.16, 0.38, 0.06, 0.04),
                     (-0.6, -0.05, 0.31, 0.20, 0.03), (-0.6, -0.08, 0.62, 0.18, 0.035)])
    T[4, 1] = blobs([(1.0, -0.05, 0.31, 0.20, 0.03), (1.0, -0.08, 0.62, 0.18, 0.035),
                     (-0.8, -0.08, 0.45, 0.14, 0.06)])
    T[4, 2] = blobs([(1.0, -0.05, 0.31, 0.20, 0.03), (1.0, -0.08, 0.62, 0.18, 0.035),
                     (0.4, 0.16, 0.33, 0.06, 0.02), (0.4, 0.16, 0.44, 0.06, 0.02)]) + gp * Sf
    T[4, 3] = -blobs([(0.4, 0.0, 0.45, 0.20, 0.20)]) - gp * Sf

    # ---- restrict to interior, zero-mean, normalize per group ----
    group_w = {"D": 1.0, "B": 0.8, "HV": 1.2}
    for c in range(5):
        for ch in range(4):
            T[c, ch] = T[c, ch] * Sf
        for ch, gw in ((0, group_w["D"]), (1, group_w["B"])):
            t = T[c, ch]
            t[S] -= t[S].mean()
            n = math.sqrt(float((t ** 2).sum())) + 1e-8
            T[c, ch] = t * (gw / n)
        hv = np.concatenate([T[c, 2][S], T[c, 3][S]])
        mhv = hv.mean()
        T[c, 2][S] -= mhv
        T[c, 3][S] -= mhv
        n = math.sqrt(float((T[c, 2] ** 2).sum() + (T[c, 3] ** 2).sum())) + 1e-8
        T[c, 2] *= group_w["HV"] / n
        T[c, 3] *= group_w["HV"] / n

    T = T - T.mean(axis=0, keepdims=True)
    scale = 1.5
    W["head.weight"] = (scale * T.reshape(5, 4 * N * N)).astype(f32)
    W["head.bias"] = np.zeros((5,), dtype=f32)

    for k in W:
        W[k] = np.ascontiguousarray(W[k], dtype=f32)
        assert np.all(np.isfinite(W[k]))
    return W
```


<details><summary>Diagnostic</summary>

```
PARAMETERS: total=4,109 | non-zero=1,984 (48.3%) | tensors=8
PER-TENSOR WEIGHT SUMMARY:
  head.bias                                shape=[5]            mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  head.weight                              shape=[5, 784]       mean=+0.0000 std=0.0791 min=-0.461 max=+0.473 l2=4.953 nz=0.46
  mask_gate.bias                           shape=[1]            mean=-4.8000 std=0.0000 min=-4.800 max=-4.800 l2=4.800 nz=1.00
  mask_gate.weight                         shape=[1, 1, 1, 1]   mean=+600.0000 std=0.0000 min=+600.000 max=+600.000 l2=600.000 nz=1.00
  ridge.weight                             shape=[2, 1, 9, 9]   mean=-0.0000 std=0.0228 min=-0.032 max=+0.073 l2=0.290 nz=1.00
  temporal.weight                          shape=[1, 16, 1, 1]  mean=+0.0625 std=0.0000 min=+0.062 max=+0.062 l2=0.250 nz=1.00
  tissue.bias                              shape=[2]            mean=-1.5000 std=7.5000 min=-9.000 max=+6.000 l2=10.817 nz=1.00
  tissue.weight                            shape=[2, 1, 1, 1]   mean=-2.0000 std=8.0000 min=-10.000 max=+6.000 l2=11.662 nz=1.00

SYNTHETIC SIGNAL-FLOW & LOGIT CALIBRATION (analytic probes, zero real data):
  probe                  |           A2C |           A3C |           A4C |   PSAX Mitral | PLAX Standard | top_class (prob)
  dark_uniform (0.05)    |       +0.0096 |       +0.0105 |       -0.0000 |       -0.0128 |       -0.0073 | A3C (0.20)
  mid_uniform (0.25)     |       +0.0097 |       +0.0107 |       -0.0000 |       -0.0130 |       -0.0074 | A3C (0.20)
  bright_uniform (0.65)  |       +0.0098 |       +0.0107 |       -0.0000 |       -0.0130 |       -0.0074 | A3C (0.20)
  sector_cone_flat       |       +0.1203 |       +0.0753 |       +0.0641 |       +0.1429 |       -0.4026 | PSAX Mitral (0.23)
  sector_cone_speckle    |       +0.1172 |       +0.0718 |       +0.0703 |       +0.1448 |       -0.4040 | PSAX Mitral (0.23)
  sector_ring_pulsing    |       +0.3455 |       +0.2469 |       -0.0987 |       +0.5029 |       -0.9966 | PSAX Mitral (0.29)

RANDOM [0, 1] NOISE (16 clips) — BASELINE BALANCE CHECK:
  A2C             : logit=+0.0111 ± 0.0075 | mean_prob=0.202 | argmax_wins=7/16
  A3C             : logit=+0.0109 ± 0.0081 | mean_prob=0.202 | argmax_wins=6/16
  A4C             : logit=-0.0011 ± 0.0101 | mean_prob=0.200 | argmax_wins=3/16
  PSAX Mitral     : logit=-0.0141 ± 0.0073 | mean_prob=0.197 | argmax_wins=0/16
  PLAX Standard   : logit=-0.0069 ± 0.0083 | mean_prob=0.199 | argmax_wins=0/16

EFFECTIVE 7x7 SPATIAL SENSITIVITY MAPS d(logit_c - mean_logit)/dx ON NEUTRAL SPECKLED SECTOR CONE
(scaled to [-9, +9]; + means brighter tissue there boosts class c; - means darker blood cavity there boosts class c; row 0 = apex, row 6 = far field):
  [0] A2C (max |grad|=2.220e-04):
      +0 +0 +0 +0 +0 +0 +0
      +0 +0 +1 -2 +1 +0 +0
      +0 -2 +1 -9 +0 -2 +0
      +0 -3 +4 -3 +4 -3 +0
      +1 +0 +0 -4 +2 +0 +1
      +0 +0 +0 -1 +0 +0 +0
      +0 +0 +0 +0 +0 +0 +0
  [1] A3C (max |grad|=2.020e-04):
      +0 +0 +0 +0 +0 +0 +0
      +0 +0 +0 -2 +0 +0 +0
      +0 -3 +1 -9 +2 +0 +0
      +0 -6 +4 -3 +3 -1 +0
      -1 -2 +0 -4 -2 -1 -1
      +0 +0 +0 +0 +0 +0 +0
      +0 +0 +0 +0 +0 +0 +0
  [2] A4C (max |grad|=3.015e-04):
      +0 +0 +0 +0 +0 +0 +0
      +0 +0 -1 +3 -1 +0 +0
      +0 +0 -3 +5 -3 +0 +0
      +0 -1 -3 +9 -3 -1 +0
      -2 +0 -2 +2 -2 +0 -2
      -1 +0 +0 +0 -1 +0 -1
      +0 +0 +0 +0 +0 +0 +0
  [3] PSAX Mitral (max |grad|=1.975e-04):
      +0 +0 +0 +0 +0 +0 +0
      +0 +0 +0 +0 +0 +0 +0
      +0 +2 +5 +6 +2 +1 +0
      +0 +5 +3 -9 +2 +4 +0
      +4 +2 -1 +2 +1 +1 +3
      +1 +0 -1 +0 +0 +0 +1
      +0 +0 +0 +0 +0 +0 +0
  [4] PLAX Standard (max |grad|=1.488e-04):
      +0 +0 +0 -1 +0 +0 +0
      +0 +0 +1 +0 +0 +0 +0
      +0 +3 -4 +8 +0 +2 +0
      +0 +9 -9 +3 -6 +5 +0
      -1 +1 +4 +4 +2 +1 +0
      +0 +0 +1 +1 +1 +0 +0
      +0 -1 +0 +0 +0 -1 +0
```

</details>

<details><summary>Code written: builder.py</summary>

```python
# builder.py
import math
import numpy as np


def _g1(sigma, half):
    t = np.arange(-half, half + 1, dtype=np.float64)
    g = np.exp(-0.5 * (t / sigma) ** 2)
    return g / g.sum()


def build_weights():
    f32 = np.float32
    W = {}
    W["temporal.weight"] = np.full((1, 16, 1, 1), 1.0 / 16.0, dtype=f32)
    W["mask_gate.weight"] = np.array([[[[600.0]]]], dtype=f32)
    W["mask_gate.bias"] = np.array([-600.0 * 0.008], dtype=f32)
    W["tissue.weight"] = np.array([[[[-10.0]]], [[[6.0]]]], dtype=f32)
    W["tissue.bias"] = np.array([6.0, -9.0], dtype=f32)

    # ridge filters: DoG across bar, Gaussian along bar
    g = _g1(1.2, 4) - _g1(3.0, 4)
    g = g - g.mean()
    w = _g1(2.0, 4)
    KH = np.outer(g, w)          # bright horizontal bar
    KV = KH.T.copy()             # bright vertical bar
    gain = 2.0
    W["ridge.weight"] = (gain * np.stack([KH, KV])[:, None]).astype(f32)

    # ---------------- templates on 14x14 grid ----------------
    N = 14
    idx = (np.arange(N) + 0.5) / N
    V, U = np.meshgrid(idx, idx - 0.5, indexing="ij")

    # eroded anatomical interior of the fan (excludes sector-border artifacts)
    rr = np.sqrt(U ** 2 + (V - 0.04) ** 2)
    ang = np.degrees(np.arctan2(np.abs(U), np.maximum(V - 0.04, 1e-6)))
    S = (V > 0.10) & (ang < 38.0) & (rr < 0.84)
    Sf = S.astype(np.float64)

    def blob(a, u0, v0, su, sv):
        return a * np.exp(-0.5 * ((U - u0) / su) ** 2 - 0.5 * ((V - v0) / sv) ** 2)

    def blobs(lst):
        out = np.zeros((N, N))
        for b in lst:
            out += blob(*b)
        return out

    T = np.zeros((5, 4, N, N))  # class, [dark, bright, H, V]
    go = 0.06   # apical global vertical preference
    gp = 0.09   # PLAX global horizontal preference

    # 0: A2C
    T[0, 0] = blobs([(1.0, 0.0, 0.40, 0.09, 0.15), (1.0, 0.0, 0.72, 0.08, 0.07),
                     (-0.6, -0.22, 0.42, 0.05, 0.15), (-0.6, 0.22, 0.42, 0.05, 0.15),
                     (-0.5, 0.13, 0.64, 0.05, 0.06)])
    T[0, 1] = blobs([(1.0, -0.13, 0.40, 0.035, 0.16), (1.0, 0.13, 0.40, 0.035, 0.16),
                     (-1.0, 0.0, 0.40, 0.05, 0.14)])
    T[0, 2] = blobs([(0.4, 0.0, 0.60, 0.10, 0.03)]) - go * Sf
    T[0, 3] = blobs([(1.0, -0.13, 0.40, 0.035, 0.16), (1.0, 0.13, 0.40, 0.035, 0.16),
                     (-0.5, 0.0, 0.40, 0.03, 0.12)]) + go * Sf

    # 1: A3C
    T[1, 0] = blobs([(1.0, -0.02, 0.40, 0.09, 0.15), (1.0, -0.04, 0.73, 0.07, 0.06),
                     (0.9, 0.12, 0.62, 0.05, 0.07), (-0.5, -0.24, 0.42, 0.05, 0.15)])
    T[1, 1] = blobs([(1.0, -0.14, 0.40, 0.035, 0.16), (1.0, 0.11, 0.42, 0.035, 0.15),
                     (0.5, 0.05, 0.66, 0.03, 0.06), (-1.0, -0.02, 0.40, 0.05, 0.14),
                     (-0.5, 0.12, 0.62, 0.05, 0.06)])
    T[1, 2] = blobs([(0.4, -0.04, 0.60, 0.08, 0.03)]) - go * Sf
    T[1, 3] = blobs([(1.0, -0.14, 0.40, 0.035, 0.16), (1.0, 0.11, 0.42, 0.035, 0.15),
                     (-0.5, -0.02, 0.40, 0.03, 0.12)]) + go * Sf

    # 2: A4C
    T[2, 0] = blobs([(1.0, 0.11, 0.38, 0.07, 0.13), (1.0, -0.11, 0.38, 0.06, 0.11),
                     (1.0, 0.11, 0.70, 0.07, 0.07), (1.0, -0.11, 0.70, 0.07, 0.07),
                     (-0.8, 0.0, 0.42, 0.03, 0.15)])
    T[2, 1] = blobs([(1.0, 0.0, 0.42, 0.03, 0.15), (1.0, 0.0, 0.58, 0.05, 0.04),
                     (0.5, -0.24, 0.42, 0.04, 0.15), (0.5, 0.24, 0.42, 0.04, 0.15),
                     (-0.5, 0.11, 0.38, 0.07, 0.13), (-0.5, -0.11, 0.38, 0.06, 0.11)])
    T[2, 2] = blobs([(0.6, 0.0, 0.58, 0.20, 0.03)]) - go * Sf
    T[2, 3] = blobs([(1.0, 0.0, 0.42, 0.035, 0.16), (0.6, -0.23, 0.40, 0.04, 0.15),
                     (0.6, 0.23, 0.40, 0.04, 0.15)]) + go * Sf

    # 3: PSAX mitral
    rho = np.sqrt(U ** 2 + (V - 0.50) ** 2)
    ring = np.exp(-0.5 * ((rho - 0.13) / 0.03) ** 2)
    rs = np.maximum(rho, 1e-6)
    T[3, 0] = blobs([(1.0, 0.0, 0.50, 0.08, 0.08), (0.7, -0.08, 0.30, 0.10, 0.035),
                     (-0.5, 0.0, 0.76, 0.08, 0.05)]) - 0.6 * ring
    T[3, 1] = ring - blobs([(0.8, 0.0, 0.50, 0.07, 0.07)])
    T[3, 2] = ring * ((V - 0.50) / rs) ** 2
    T[3, 3] = ring * (U / rs) ** 2

    # 4: PLAX
    T[4, 0] = blobs([(0.7, -0.03, 0.22, 0.18, 0.04), (1.0, -0.08, 0.45, 0.14, 0.06),
                     (1.0, 0.16, 0.58, 0.07, 0.06), (0.7, 0.16, 0.38, 0.06, 0.04),
                     (-0.6, -0.05, 0.31, 0.20, 0.03), (-0.6, -0.08, 0.62, 0.18, 0.035)])
    T[4, 1] = blobs([(1.0, -0.05, 0.31, 0.20, 0.03), (1.0, -0.08, 0.62, 0.18, 0.035),
                     (-0.8, -0.08, 0.45, 0.14, 0.06)])
    T[4, 2] = blobs([(1.0, -0.05, 0.31, 0.20, 0.03), (1.0, -0.08, 0.62, 0.18, 0.035),
                     (0.4, 0.16, 0.33, 0.06, 0.02), (0.4, 0.16, 0.44, 0.06, 0.02)]) + gp * Sf
    T[4, 3] = -blobs([(0.4, 0.0, 0.45, 0.20, 0.20)]) - gp * Sf

    # ---- restrict to interior, zero-mean, normalize per group ----
    group_w = {"D": 1.0, "B": 0.8, "HV": 1.2}
    for c in range(5):
        for ch in range(4):
            T[c, ch] = T[c, ch] * Sf
        for ch, gw in ((0, group_w["D"]), (1, group_w["B"])):
            t = T[c, ch]
            t[S] -= t[S].mean()
            n = math.sqrt(float((t ** 2).sum())) + 1e-8
            T[c, ch] = t * (gw / n)
        hv = np.concatenate([T[c, 2][S], T[c, 3][S]])
        mhv = hv.mean()
        T[c, 2][S] -= mhv
        T[c, 3][S] -= mhv
        n = math.sqrt(float((T[c, 2] ** 2).sum() + (T[c, 3] ** 2).sum())) + 1e-8
        T[c, 2] *= group_w["HV"] / n
        T[c, 3] *= group_w["HV"] / n

    T = T - T.mean(axis=0, keepdims=True)
    scale = 1.5
    W["head.weight"] = (scale * T.reshape(5, 4 * N * N)).astype(f32)
    W["head.bias"] = np.zeros((5,), dtype=f32)

    for k in W:
        W[k] = np.ascontiguousarray(W[k], dtype=f32)
        assert np.all(np.isfinite(W[k]))
    return W
```

</details>

<details><summary>Code written: model.py</summary>

```python
# model.py
import math
from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F


class EchoViewNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool_in = nn.AvgPool2d(4)                         # 224 -> 56
        self.temporal = nn.Conv2d(16, 1, 1, bias=False)        # temporal mean
        self.mask_gate = nn.Conv2d(1, 1, 1)                    # sector mask logit
        self.tissue = nn.Conv2d(1, 2, 1)                       # dark / bright logits
        self.ridge = nn.Conv2d(1, 2, 9, padding=4, bias=False) # H / V bright-bar detectors
        self.pool_out = nn.AvgPool2d(4)                        # 56 -> 14
        self.head = nn.Linear(4 * 14 * 14, 5)                  # anatomical templates

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.pool_in(x)
        m = self.temporal(p)
        mask = torch.sigmoid(self.mask_gate(m))
        num = (m * mask).mean(dim=(2, 3), keepdim=True)
        den = mask.mean(dim=(2, 3), keepdim=True)
        mu = num / (den + 1e-4)
        r = m / (mu + 1e-3)
        dark, bright = torch.sigmoid(self.tissue(r)).chunk(2, dim=1)
        dark = dark * mask
        ridge = F.relu(self.ridge(r)) * mask
        f = torch.cat([dark, bright, ridge], dim=1)
        f = self.pool_out(f)
        return self.head(f.flatten(1))


def build_model() -> nn.Module:
    return EchoViewNet()
```

</details>
