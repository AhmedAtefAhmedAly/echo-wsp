# Programming · open_torch_exp1_views · Claude Fable 5.2

|  |  |
|---|---|
| Experiment | open_torch_exp1_views |
| Arm / run | independent/views32_5_fable_20261126T035343Z_77b9ca |
| Writer | Claude Fable 5.2 |
| Task | views32_5 |

## Test AUROC by round

| Test set | Round | AUROC |
|---|---|---|
| views_cardiobench | 0 | 0.76 |
| views_private (5) | 0 | 0.70 |

## Round 0

<details><summary>Prompt</summary>

Write a PyTorch neural network and all of its weights from scratch for echocardiography video view classification.

TASK.
Classify each B-mode echocardiography clip into one of these 5 views:
  0: A2C
  1: A3C
  2: A4C
  3: PSAX Mitral
  4: PLAX Standard

INPUT AND OUTPUT.
- The model receives 32 frames from an echocardiography clip as a `torch.float32` tensor `x` of shape `(B, 32, 224, 224)` with values in `[0, 1]`.
- `model(x)` must return a `torch.float32` tensor of shape `(B, 5)` containing the class logits in the order `0..4` above.

OUTPUT FORMAT.
Reply in one turn with a single ```python ... ``` code block (using `torch`, `torch.nn`, `torch.nn.functional`, and `math`) that defines two functions:
- `build_model() -> nn.Module`: constructs and returns the network architecture.
- `set_weights(model: nn.Module) -> None`: sets all weights of `model` directly in PyTorch (`with torch.no_grad(): ...`).

RULES.
- Parameter limit: `1 <= sum(p.numel() for p in model.parameters()) <= 10_000_000`.
- `model` must be an actual neural network (`torch.nn.Module`) whose task logic lives in its weights, not hand-crafted image-processing heuristics in `forward()`.
- Write the weights from scratch in one shot with no training data, no pretrained weights, no gradient descent, and no optimization.


</details>

#### Reply

**Approach.** With no data or training allowed, I encoded anatomical priors directly as weights. This has not been run or validated on any data, so accuracy is unknown. The templates assume the sector fills the frame with the apex at top centre.

1. **Stem conv** (32→1, 8×8, stride 8): temporal and spatial average, giving a 28×28 mean image, followed by `LayerNorm` for gain and offset invariance.
2. **Feature conv** (7×7) with ReLU: bright and dark intensity channels plus four oriented bright-ridge detectors (0°, 45°, 90°, 135°) that respond to walls and septa. These are pooled to 14×14, and the ridge channels are group-normalised.
3. **Linear head**: its weights are a schematic drawing of each view, rasterised into intensity and ridge-orientation templates.
   - A4C: central vertical septum flanked by two dark ventricles, with two atria below.
   - A2C: single central cavity with diverging walls and a central left atrium.
   - A3C: as A2C, plus a diagonal aortic root at lower right and the left atrium shifted left.
   - PSAX Mitral: bright ring around a dark cavity, with a right-ventricular crescent at upper left.
   - PLAX: horizontal septum and posterior wall, with a dark cavity extending left.

Intensity templates are made orthogonal to constant, sector-shape and depth/lateral gradient patterns, and each template is unit-normalised so no class is favoured by generic image appearance.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

_G = 14  # template grid resolution (14x14 cells over the 224x224 frame)


class EchoViewNet(nn.Module):
    def __init__(self):
        super().__init__()
        # temporal + spatial averaging: (B,32,224,224) -> (B,1,28,28)
        self.stem = nn.Conv2d(32, 1, kernel_size=8, stride=8, bias=False)
        self.norm0 = nn.LayerNorm([1, 28, 28], elementwise_affine=False)
        # 2 intensity channels (bright / dark) + 4 oriented ridge detectors
        self.feat = nn.Conv2d(1, 6, kernel_size=7, padding=3,
                              padding_mode='replicate', bias=False)
        self.pool = nn.AvgPool2d(2)
        self.norm1 = nn.GroupNorm(1, 4, affine=False)
        self.head = nn.Linear(6 * _G * _G, 5)

    def forward(self, x):
        x = x.float()
        z = self.norm0(self.stem(x))
        f = self.pool(F.relu(self.feat(z)))
        f = torch.cat([f[:, :2], self.norm1(f[:, 2:])], dim=1)
        return self.head(f.flatten(1))


def build_model() -> nn.Module:
    return EchoViewNet()


# ----------------------------------------------------------------------------
# Schematic "drawings" of each view in normalized coords (x: left->right,
# y: top->bottom, both in [0,1]).
#   bright: (x0, y0, x1, y1, amplitude)  -> wall / septum segments
#   dark  : (cx, cy, sx, sy, amplitude)  -> blood-pool blobs
# ----------------------------------------------------------------------------
def _view_specs():
    specs = []

    # 0: A2C - single central cavity, two diverging walls, LA centred below
    specs.append(dict(
        bright=[(0.47, 0.14, 0.34, 0.56, 0.8),
                (0.53, 0.14, 0.66, 0.56, 0.8),
                (0.38, 0.60, 0.62, 0.60, 0.4)],
        dark=[(0.50, 0.37, 0.06, 0.14, 1.0),
              (0.50, 0.77, 0.08, 0.08, 0.8)]))

    # 1: A3C - like A2C but aortic root diagonally at lower right, LA shifted left
    specs.append(dict(
        bright=[(0.46, 0.14, 0.33, 0.58, 0.8),
                (0.54, 0.14, 0.66, 0.48, 0.8),
                (0.66, 0.48, 0.76, 0.74, 0.7),
                (0.56, 0.56, 0.66, 0.80, 0.7),
                (0.36, 0.62, 0.54, 0.58, 0.3)],
        dark=[(0.50, 0.36, 0.06, 0.13, 1.0),
              (0.44, 0.78, 0.08, 0.08, 0.8),
              (0.66, 0.66, 0.03, 0.06, 0.5),
              (0.76, 0.42, 0.05, 0.05, 0.4)]))

    # 2: A4C - central vertical septum, two ventricles side by side, two atria
    specs.append(dict(
        bright=[(0.50, 0.15, 0.48, 0.55, 1.0),
                (0.56, 0.14, 0.74, 0.55, 0.5),
                (0.44, 0.16, 0.26, 0.55, 0.4),
                (0.36, 0.58, 0.64, 0.58, 0.4),
                (0.48, 0.60, 0.48, 0.85, 0.4)],
        dark=[(0.60, 0.38, 0.05, 0.13, 1.0),
              (0.39, 0.42, 0.045, 0.11, 1.0),
              (0.61, 0.74, 0.07, 0.07, 0.8),
              (0.38, 0.74, 0.07, 0.07, 0.8)]))

    # 3: PSAX mitral - bright myocardial ring, dark cavity, RV crescent upper-left
    ring = []
    cx, cy, r = 0.52, 0.50, 0.19
    for k in range(8):
        a0 = k * math.pi / 4.0
        a1 = (k + 1) * math.pi / 4.0
        amp = 1.0 if k in (1, 2) else 0.8      # posterior wall / pericardium brighter
        ring.append((cx + r * math.cos(a0), cy + r * math.sin(a0),
                     cx + r * math.cos(a1), cy + r * math.sin(a1), amp))
    specs.append(dict(
        bright=ring + [(0.26, 0.34, 0.46, 0.20, 0.4)],
        dark=[(0.52, 0.50, 0.08, 0.08, 0.8),
              (0.36, 0.33, 0.08, 0.04, 0.6)]))

    # 4: PLAX - horizontal septum and posterior wall, cavity extending left,
    #           aortic root / LA on the right
    specs.append(dict(
        bright=[(0.20, 0.42, 0.55, 0.36, 1.0),
                (0.55, 0.36, 0.82, 0.34, 0.6),
                (0.22, 0.70, 0.62, 0.72, 1.0),
                (0.60, 0.50, 0.82, 0.48, 0.5),
                (0.62, 0.72, 0.82, 0.70, 0.5),
                (0.30, 0.18, 0.70, 0.18, 0.3)],
        dark=[(0.36, 0.55, 0.12, 0.06, 1.0),
              (0.48, 0.27, 0.12, 0.035, 0.5),
              (0.70, 0.61, 0.08, 0.05, 0.7),
              (0.70, 0.42, 0.08, 0.03, 0.5)]))
    return specs


def _grid():
    c = (torch.arange(_G, dtype=torch.float32) + 0.5) / _G
    yy, xx = torch.meshgrid(c, c, indexing='ij')
    return xx, yy


def _segment(xx, yy, x0, y0, x1, y1, sigma):
    dx, dy = x1 - x0, y1 - y0
    l2 = dx * dx + dy * dy + 1e-12
    t = (((xx - x0) * dx + (yy - y0) * dy) / l2).clamp(0.0, 1.0)
    px, py = x0 + t * dx, y0 + t * dy
    d2 = (xx - px) ** 2 + (yy - py) ** 2
    return torch.exp(-d2 / (2.0 * sigma * sigma)), math.atan2(dy, dx)


def _ridge_kernel(theta, size=7, sig_d=1.0, sig_a=2.0):
    h = size // 2
    k = torch.zeros(size, size, dtype=torch.float32)
    for i in range(size):
        for j in range(size):
            y, x = float(i - h), float(j - h)
            a = x * math.cos(theta) + y * math.sin(theta)      # along ridge
            d = -x * math.sin(theta) + y * math.cos(theta)     # across ridge
            k[i, j] = (1.0 - d * d / (sig_d ** 2)) * math.exp(-d * d / (2 * sig_d ** 2)) \
                      * math.exp(-a * a / (2 * sig_a ** 2))
    k = k - k.mean()                       # zero DC
    k = k / k.clamp(min=0).sum()           # unit positive mass
    return k


def _templates():
    xx, yy = _grid()
    thetas = [0.0, math.pi / 4, math.pi / 2, 3 * math.pi / 4]
    sigma = 0.05

    # generic nuisance patterns to project out of the intensity templates
    sector = (((xx - 0.5).abs() <= yy * 0.9 + 0.04) &
              (((xx - 0.5) ** 2 + yy ** 2) <= 1.0)).float()
    basis_raw = [torch.ones_like(xx), sector, sector * (yy - 0.5), sector * (xx - 0.5)]
    basis = []
    for b in basis_raw:
        v = b.clone()
        for q in basis:
            v = v - (v * q).sum() * q
        n = v.norm()
        if n > 1e-6:
            basis.append(v / n)

    tz_all, tr_all = [], []
    for spec in _view_specs():
        bright = torch.zeros(_G, _G)
        dark = torch.zeros(_G, _G)
        tr = torch.zeros(4, _G, _G)
        for (x0, y0, x1, y1, amp) in spec['bright']:
            m, phi = _segment(xx, yy, x0, y0, x1, y1, sigma)
            bright += amp * m
            for k, th in enumerate(thetas):
                tr[k] += amp * m * math.cos(2.0 * (phi - th))
        for (cx, cy, sx, sy, amp) in spec['dark']:
            dark += amp * torch.exp(-((xx - cx) ** 2) / (2 * sx * sx)
                                    - ((yy - cy) ** 2) / (2 * sy * sy))
        tz = bright - dark * (bright.sum() / (dark.sum() + 1e-8))
        for q in basis:
            tz = tz - (tz * q).sum() * q
        tz = tz / (tz.norm() + 1e-8)
        tr = tr / (tr.norm() + 1e-8)
        tz_all.append(tz)
        tr_all.append(tr)
    return tz_all, tr_all


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        # stem: mean over 32 frames and 8x8 pixel blocks
        model.stem.weight.fill_(1.0 / (32.0 * 64.0))

        # feature conv: bright, dark, 4 oriented ridge detectors
        w = torch.zeros(6, 1, 7, 7, dtype=torch.float32)
        w[0, 0, 3, 3] = 1.0
        w[1, 0, 3, 3] = -1.0
        for k, th in enumerate([0.0, math.pi / 4, math.pi / 2, 3 * math.pi / 4]):
            w[2 + k, 0] = _ridge_kernel(th)
        model.feat.weight.copy_(w)

        # head: anatomical templates per class
        tz_all, tr_all = _templates()
        a_z, a_r = 1.0, 1.0
        W = torch.zeros(5, 6 * _G * _G, dtype=torch.float32)
        for c in range(5):
            parts = [a_z * tz_all[c].reshape(-1),
                     -a_z * tz_all[c].reshape(-1),
                     a_r * tr_all[c].reshape(-1)]
            W[c] = torch.cat(parts)
        model.head.weight.copy_(W)
        model.head.bias.zero_()
```


<details><summary>Code written: model.py</summary>

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

_G = 14  # template grid resolution (14x14 cells over the 224x224 frame)


class EchoViewNet(nn.Module):
    def __init__(self):
        super().__init__()
        # temporal + spatial averaging: (B,32,224,224) -> (B,1,28,28)
        self.stem = nn.Conv2d(32, 1, kernel_size=8, stride=8, bias=False)
        self.norm0 = nn.LayerNorm([1, 28, 28], elementwise_affine=False)
        # 2 intensity channels (bright / dark) + 4 oriented ridge detectors
        self.feat = nn.Conv2d(1, 6, kernel_size=7, padding=3,
                              padding_mode='replicate', bias=False)
        self.pool = nn.AvgPool2d(2)
        self.norm1 = nn.GroupNorm(1, 4, affine=False)
        self.head = nn.Linear(6 * _G * _G, 5)

    def forward(self, x):
        x = x.float()
        z = self.norm0(self.stem(x))
        f = self.pool(F.relu(self.feat(z)))
        f = torch.cat([f[:, :2], self.norm1(f[:, 2:])], dim=1)
        return self.head(f.flatten(1))


def build_model() -> nn.Module:
    return EchoViewNet()


# ----------------------------------------------------------------------------
# Schematic "drawings" of each view in normalized coords (x: left->right,
# y: top->bottom, both in [0,1]).
#   bright: (x0, y0, x1, y1, amplitude)  -> wall / septum segments
#   dark  : (cx, cy, sx, sy, amplitude)  -> blood-pool blobs
# ----------------------------------------------------------------------------
def _view_specs():
    specs = []

    # 0: A2C - single central cavity, two diverging walls, LA centred below
    specs.append(dict(
        bright=[(0.47, 0.14, 0.34, 0.56, 0.8),
                (0.53, 0.14, 0.66, 0.56, 0.8),
                (0.38, 0.60, 0.62, 0.60, 0.4)],
        dark=[(0.50, 0.37, 0.06, 0.14, 1.0),
              (0.50, 0.77, 0.08, 0.08, 0.8)]))

    # 1: A3C - like A2C but aortic root diagonally at lower right, LA shifted left
    specs.append(dict(
        bright=[(0.46, 0.14, 0.33, 0.58, 0.8),
                (0.54, 0.14, 0.66, 0.48, 0.8),
                (0.66, 0.48, 0.76, 0.74, 0.7),
                (0.56, 0.56, 0.66, 0.80, 0.7),
                (0.36, 0.62, 0.54, 0.58, 0.3)],
        dark=[(0.50, 0.36, 0.06, 0.13, 1.0),
              (0.44, 0.78, 0.08, 0.08, 0.8),
              (0.66, 0.66, 0.03, 0.06, 0.5),
              (0.76, 0.42, 0.05, 0.05, 0.4)]))

    # 2: A4C - central vertical septum, two ventricles side by side, two atria
    specs.append(dict(
        bright=[(0.50, 0.15, 0.48, 0.55, 1.0),
                (0.56, 0.14, 0.74, 0.55, 0.5),
                (0.44, 0.16, 0.26, 0.55, 0.4),
                (0.36, 0.58, 0.64, 0.58, 0.4),
                (0.48, 0.60, 0.48, 0.85, 0.4)],
        dark=[(0.60, 0.38, 0.05, 0.13, 1.0),
              (0.39, 0.42, 0.045, 0.11, 1.0),
              (0.61, 0.74, 0.07, 0.07, 0.8),
              (0.38, 0.74, 0.07, 0.07, 0.8)]))

    # 3: PSAX mitral - bright myocardial ring, dark cavity, RV crescent upper-left
    ring = []
    cx, cy, r = 0.52, 0.50, 0.19
    for k in range(8):
        a0 = k * math.pi / 4.0
        a1 = (k + 1) * math.pi / 4.0
        amp = 1.0 if k in (1, 2) else 0.8      # posterior wall / pericardium brighter
        ring.append((cx + r * math.cos(a0), cy + r * math.sin(a0),
                     cx + r * math.cos(a1), cy + r * math.sin(a1), amp))
    specs.append(dict(
        bright=ring + [(0.26, 0.34, 0.46, 0.20, 0.4)],
        dark=[(0.52, 0.50, 0.08, 0.08, 0.8),
              (0.36, 0.33, 0.08, 0.04, 0.6)]))

    # 4: PLAX - horizontal septum and posterior wall, cavity extending left,
    #           aortic root / LA on the right
    specs.append(dict(
        bright=[(0.20, 0.42, 0.55, 0.36, 1.0),
                (0.55, 0.36, 0.82, 0.34, 0.6),
                (0.22, 0.70, 0.62, 0.72, 1.0),
                (0.60, 0.50, 0.82, 0.48, 0.5),
                (0.62, 0.72, 0.82, 0.70, 0.5),
                (0.30, 0.18, 0.70, 0.18, 0.3)],
        dark=[(0.36, 0.55, 0.12, 0.06, 1.0),
              (0.48, 0.27, 0.12, 0.035, 0.5),
              (0.70, 0.61, 0.08, 0.05, 0.7),
              (0.70, 0.42, 0.08, 0.03, 0.5)]))
    return specs


def _grid():
    c = (torch.arange(_G, dtype=torch.float32) + 0.5) / _G
    yy, xx = torch.meshgrid(c, c, indexing='ij')
    return xx, yy


def _segment(xx, yy, x0, y0, x1, y1, sigma):
    dx, dy = x1 - x0, y1 - y0
    l2 = dx * dx + dy * dy + 1e-12
    t = (((xx - x0) * dx + (yy - y0) * dy) / l2).clamp(0.0, 1.0)
    px, py = x0 + t * dx, y0 + t * dy
    d2 = (xx - px) ** 2 + (yy - py) ** 2
    return torch.exp(-d2 / (2.0 * sigma * sigma)), math.atan2(dy, dx)


def _ridge_kernel(theta, size=7, sig_d=1.0, sig_a=2.0):
    h = size // 2
    k = torch.zeros(size, size, dtype=torch.float32)
    for i in range(size):
        for j in range(size):
            y, x = float(i - h), float(j - h)
            a = x * math.cos(theta) + y * math.sin(theta)      # along ridge
            d = -x * math.sin(theta) + y * math.cos(theta)     # across ridge
            k[i, j] = (1.0 - d * d / (sig_d ** 2)) * math.exp(-d * d / (2 * sig_d ** 2)) \
                      * math.exp(-a * a / (2 * sig_a ** 2))
    k = k - k.mean()                       # zero DC
    k = k / k.clamp(min=0).sum()           # unit positive mass
    return k


def _templates():
    xx, yy = _grid()
    thetas = [0.0, math.pi / 4, math.pi / 2, 3 * math.pi / 4]
    sigma = 0.05

    # generic nuisance patterns to project out of the intensity templates
    sector = (((xx - 0.5).abs() <= yy * 0.9 + 0.04) &
              (((xx - 0.5) ** 2 + yy ** 2) <= 1.0)).float()
    basis_raw = [torch.ones_like(xx), sector, sector * (yy - 0.5), sector * (xx - 0.5)]
    basis = []
    for b in basis_raw:
        v = b.clone()
        for q in basis:
            v = v - (v * q).sum() * q
        n = v.norm()
        if n > 1e-6:
            basis.append(v / n)

    tz_all, tr_all = [], []
    for spec in _view_specs():
        bright = torch.zeros(_G, _G)
        dark = torch.zeros(_G, _G)
        tr = torch.zeros(4, _G, _G)
        for (x0, y0, x1, y1, amp) in spec['bright']:
            m, phi = _segment(xx, yy, x0, y0, x1, y1, sigma)
            bright += amp * m
            for k, th in enumerate(thetas):
                tr[k] += amp * m * math.cos(2.0 * (phi - th))
        for (cx, cy, sx, sy, amp) in spec['dark']:
            dark += amp * torch.exp(-((xx - cx) ** 2) / (2 * sx * sx)
                                    - ((yy - cy) ** 2) / (2 * sy * sy))
        tz = bright - dark * (bright.sum() / (dark.sum() + 1e-8))
        for q in basis:
            tz = tz - (tz * q).sum() * q
        tz = tz / (tz.norm() + 1e-8)
        tr = tr / (tr.norm() + 1e-8)
        tz_all.append(tz)
        tr_all.append(tr)
    return tz_all, tr_all


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        # stem: mean over 32 frames and 8x8 pixel blocks
        model.stem.weight.fill_(1.0 / (32.0 * 64.0))

        # feature conv: bright, dark, 4 oriented ridge detectors
        w = torch.zeros(6, 1, 7, 7, dtype=torch.float32)
        w[0, 0, 3, 3] = 1.0
        w[1, 0, 3, 3] = -1.0
        for k, th in enumerate([0.0, math.pi / 4, math.pi / 2, 3 * math.pi / 4]):
            w[2 + k, 0] = _ridge_kernel(th)
        model.feat.weight.copy_(w)

        # head: anatomical templates per class
        tz_all, tr_all = _templates()
        a_z, a_r = 1.0, 1.0
        W = torch.zeros(5, 6 * _G * _G, dtype=torch.float32)
        for c in range(5):
            parts = [a_z * tz_all[c].reshape(-1),
                     -a_z * tz_all[c].reshape(-1),
                     a_r * tr_all[c].reshape(-1)]
            W[c] = torch.cat(parts)
        model.head.weight.copy_(W)
        model.head.bias.zero_()
```

</details>
