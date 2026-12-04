# Programming · loop_own_views · Claude Fable 5.2

|  |  |
|---|---|
| Experiment | loop_own_views |
| Arm / run | fable_20261126T060808Z_b1fa95 |
| Writer | Claude Fable 5.2 |
| Task | views |

## Test AUROC by round

The round marked * had the best validation AUROC.

| Test set | Round | AUROC |
|---|---|---|
| views_cardiobench | 0 | 0.60 |
| views_cardiobench | 0 | 0.36 |
| views_cardiobench | 1 | 0.77 |
| views_cardiobench | 2 | 0.73 |
| views_cardiobench | 3 | 0.75 |
| views_cardiobench | 4 | 0.74 |
| views_cardiobench | 5 * | 0.74 |
| views_private (5) | 0 | 0.69 |
| views_private (5) | 0 | 0.48 |
| views_private (5) | 1 | 0.75 |
| views_private (5) | 2 | 0.78 |
| views_private (5) | 3 | 0.78 |
| views_private (5) | 4 | 0.79 |
| views_private (5) | 5 * | 0.79 |

<details><summary>System prompt</summary>

Answer the user's request with brief reasoning followed by a single self-contained Python code block.


</details>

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
- The model receives 16 frames from an echocardiography clip as a `torch.float32` tensor `x` of shape `(B, 16, 224, 224)` with values in `[0, 1]`.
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

**Approach.** With no data or training allowed, I encode textbook anatomy of the five views directly into the weights. This is untested on real clips, so accuracy is unknown; A2C vs A3C in particular is close to a guess, and everything assumes a sector roughly centred with its apex at the top.

- **Temporal layer (1×1 convs + ReLU):** turns the 16 frames into a temporal-mean image and a motion map (mean absolute deviation).
- **Edge layer (9×9 conv + ReLU + 1×1 conv):** oriented derivative-of-Gaussian filters give edge energy at 4 orientations (vertical, "/", horizontal, "\").
- **Pooling and GroupNorm:** features are pooled to a 14×14 grid and normalised, so the logits do not depend on gain or brightness.
- **Linear read-out:** each class's weights are a template rendered from a small anatomical sketch of that view: bright wall "strokes", dark cavities and valve motion spots.
  - A4C: central vertical septum with four chambers.
  - A2C: central LV with LA below.
  - A3C: like A2C plus the aortic outflow at lower right.
  - PLAX: horizontal septum and posterior wall, aortic root and LA on the right.
  - PSAX Mitral: circular ring.

The model has about 8k parameters.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

_G = 14   # feature grid
_R = 56   # working resolution (224 / 4)


class EchoViewNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool_in = nn.AvgPool2d(4)                       # 224 -> 56 (speckle smoothing)
        self.temporal1 = nn.Conv2d(16, 33, 1)                # mean, +dev_t, -dev_t
        self.temporal2 = nn.Conv2d(33, 2, 1)                 # [mean image, motion map]
        self.edge = nn.Conv2d(2, 8, 9, padding=4, padding_mode='replicate')  # oriented +/- edges
        self.edge_mix = nn.Conv2d(8, 4, 1)                   # 4 orientation energies
        self.pool_feat = nn.AvgPool2d(4)                     # 56 -> 14
        self.norm_i = nn.GroupNorm(1, 1)
        self.norm_m = nn.GroupNorm(1, 1)
        self.norm_e = nn.GroupNorm(1, 4)
        self.fc = nn.Linear(6 * _G * _G, 5)

    def forward(self, x):
        x = self.pool_in(x)
        h = F.relu(self.temporal1(x))
        h = self.temporal2(h)                                # (B,2,56,56)
        e = F.relu(self.edge(h))
        e = self.edge_mix(e)                                 # (B,4,56,56)
        f_i = self.norm_i(self.pool_feat(h[:, 0:1]))
        f_m = self.norm_m(self.pool_feat(h[:, 1:2]))
        f_e = self.norm_e(self.pool_feat(e))
        f = torch.cat([f_i, f_m, f_e], dim=1).flatten(1)
        return self.fc(f)


def build_model() -> nn.Module:
    return EchoViewNet()


# ----------------------------------------------------------------------------
# helpers to render anatomical templates (weights of the final linear layer)
# ----------------------------------------------------------------------------
def _grid():
    c = (torch.arange(_R, dtype=torch.float32) + 0.5) / _R
    Y, X = torch.meshgrid(c, c, indexing='ij')
    return X, Y


def _blob(X, Y, cx, cy, s_long, s_short, alpha):
    a = math.radians(alpha)
    dx, dy = X - cx, Y - cy
    u = dx * math.cos(a) + dy * math.sin(a)
    v = -dx * math.sin(a) + dy * math.cos(a)
    return torch.exp(-(u * u) / (2 * s_long ** 2) - (v * v) / (2 * s_short ** 2))


def _pool(t):
    if t.dim() == 2:
        return F.avg_pool2d(t[None, None], _R // _G)[0, 0]
    return F.avg_pool2d(t[None], _R // _G)[0]


def _anatomy():
    # strokes (bright walls): (cx, cy, sigma_long, sigma_thick, line_angle_deg, weight)
    # cavities (dark):        (cx, cy, sigma_long, sigma_short, angle_deg, weight)
    # motion:                 (cx, cy, sx, sy, weight)
    # x: left->right, y: top->bottom, both in [0,1]; angle 0 = horizontal line, 90 = vertical.
    apex = (0.50, 0.13, 0.08, 0.03, 0, 0.5)

    a2c = dict(
        strokes=[
            (0.37, 0.38, 0.15, 0.03, 105, 1.0),   # inferior wall
            (0.63, 0.38, 0.15, 0.03, 75, 1.0),    # anterior wall
            (0.50, 0.59, 0.09, 0.025, 0, 0.5),    # mitral annulus / leaflets
            (0.36, 0.74, 0.07, 0.02, 90, 0.3),    # LA walls
            (0.64, 0.74, 0.07, 0.02, 90, 0.3),
            (0.50, 0.87, 0.08, 0.02, 0, 0.3),     # LA roof
            apex,
        ],
        cavities=[
            (0.50, 0.36, 0.14, 0.075, 90, 1.0),   # LV
            (0.50, 0.74, 0.08, 0.075, 0, 0.9),    # LA
        ],
        motion=[(0.50, 0.57, 0.08, 0.05, 1.0)],
        prior=(0.15, -0.15),
    )

    a3c = dict(
        strokes=[
            (0.36, 0.38, 0.15, 0.03, 105, 1.0),   # inferolateral wall
            (0.62, 0.34, 0.13, 0.03, 75, 1.0),    # anteroseptum
            (0.70, 0.62, 0.07, 0.02, 70, 0.6),    # anterior aortic wall
            (0.58, 0.63, 0.06, 0.02, 70, 0.7),    # aorto-mitral curtain / posterior aortic wall
            (0.44, 0.59, 0.07, 0.025, 10, 0.5),   # mitral valve
            apex,
        ],
        cavities=[
            (0.49, 0.35, 0.14, 0.07, 90, 1.0),    # LV
            (0.45, 0.75, 0.08, 0.075, 0, 0.9),    # LA
            (0.64, 0.63, 0.06, 0.025, 70, 0.6),   # aortic root lumen
        ],
        motion=[(0.45, 0.57, 0.07, 0.05, 1.0), (0.61, 0.57, 0.05, 0.04, 0.7)],
        prior=(0.15, -0.15),
    )

    a4c = dict(
        strokes=[
            (0.50, 0.38, 0.16, 0.03, 90, 1.0),    # interventricular septum
            (0.50, 0.72, 0.08, 0.02, 90, 0.4),    # interatrial septum
            (0.71, 0.40, 0.15, 0.03, 70, 0.7),    # LV lateral wall
            (0.31, 0.40, 0.15, 0.03, 110, 0.6),   # RV free wall
            (0.61, 0.57, 0.06, 0.025, 0, 0.5),    # mitral
            (0.39, 0.58, 0.06, 0.025, 0, 0.5),    # tricuspid
            apex,
        ],
        cavities=[
            (0.61, 0.36, 0.13, 0.05, 90, 1.0),    # LV
            (0.40, 0.40, 0.11, 0.045, 90, 0.9),   # RV
            (0.61, 0.73, 0.08, 0.065, 90, 0.9),   # LA
            (0.39, 0.73, 0.08, 0.065, 90, 0.9),   # RA
        ],
        motion=[(0.61, 0.55, 0.07, 0.05, 1.0), (0.39, 0.56, 0.07, 0.05, 0.8)],
        prior=(0.15, -0.15),
    )

    ring = []
    for i in range(12):
        phi = math.radians(30 * i)
        ring.append((0.50 + 0.19 * math.cos(phi), 0.48 + 0.19 * math.sin(phi),
                     0.05, 0.03, 30 * i + 90, 1.0 + 0.3 * math.sin(phi)))
    psax = dict(
        strokes=ring + [(0.50, 0.50, 0.07, 0.025, 0, 0.5)],   # LV ring + fish-mouth leaflets
        cavities=[
            (0.50, 0.48, 0.11, 0.11, 0, 0.8),     # LV cavity
            (0.26, 0.40, 0.09, 0.035, 110, 0.6),  # RV crescent
        ],
        motion=[(0.50, 0.50, 0.09, 0.07, 1.0)],
        prior=(0.0, 0.0),
    )

    plax = dict(
        strokes=[
            (0.50, 0.14, 0.18, 0.03, 0, 0.6),     # chest wall / RV anterior wall
            (0.38, 0.36, 0.13, 0.03, 0, 1.0),     # septum
            (0.68, 0.33, 0.08, 0.02, 0, 0.6),     # anterior aortic wall
            (0.66, 0.47, 0.08, 0.02, 0, 0.6),     # posterior aortic wall / anterior mitral leaflet
            (0.42, 0.68, 0.18, 0.035, 0, 1.2),    # posterior wall + pericardium
            (0.72, 0.70, 0.08, 0.025, 0, 0.5),    # LA posterior wall
        ],
        cavities=[
            (0.50, 0.24, 0.13, 0.04, 0, 0.7),     # RVOT
            (0.36, 0.52, 0.13, 0.07, 0, 1.0),     # LV
            (0.68, 0.40, 0.07, 0.035, 0, 0.7),    # aortic root
            (0.70, 0.59, 0.08, 0.055, 0, 0.9),    # LA
        ],
        motion=[(0.52, 0.53, 0.07, 0.06, 1.0), (0.64, 0.40, 0.05, 0.04, 0.6)],
        prior=(-0.35, 0.35),
    )
    # class order: 0 A2C, 1 A3C, 2 A4C, 3 PSAX Mitral, 4 PLAX
    return [a2c, a3c, a4c, psax, plax]


def _render_class(spec, X, Y):
    I = torch.zeros(_R, _R)
    M = torch.zeros(_R, _R)
    O = torch.zeros(4, _R, _R)
    for (cx, cy, L, th, al, w) in spec['strokes']:
        I += w * _blob(X, Y, cx, cy, L, th, al)
        b = _blob(X, Y, cx, cy, L, th * 1.6, al)
        for k in range(4):
            ow = max(0.0, math.cos(2.0 * math.radians(al + 90.0 - 45.0 * k)))
            O[k] += w * ow * b
    for (cx, cy, L, s, al, w) in spec['cavities']:
        I -= w * _blob(X, Y, cx, cy, L, s, al)
    for (cx, cy, sx, sy, w) in spec['motion']:
        M += w * _blob(X, Y, cx, cy, sx, sy, 0)
    env = _blob(X, Y, 0.5, 0.5, 0.25, 0.25, 0)
    pv, ph = spec['prior']
    O[0] += pv * env      # channel 0: vertical edges (x-gradient)
    O[2] += ph * env      # channel 2: horizontal edges (y-gradient)

    I, M, O = _pool(I), _pool(M), _pool(O)
    env14 = _pool(env)
    # balance (zero net sum, support stays inside the sector) and normalise
    I = I - env14 * (I.sum() / env14.sum())
    M = M - env14 * (M.sum() / env14.sum())
    env4 = env14[None].repeat(4, 1, 1)
    O = O - env4 * (O.sum() / env4.sum())
    I = I / (I.norm() + 1e-8)
    M = M / (M.norm() + 1e-8)
    O = O / (O.norm() + 1e-8)
    return I, M, O


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()

        # ---- temporal layer: mean and +/- deviations from the mean ----
        w1 = torch.zeros(33, 16, 1, 1)
        w1[0, :, 0, 0] = 1.0 / 16.0
        for t in range(16):
            dev = torch.full((16,), -1.0 / 16.0)
            dev[t] += 1.0
            w1[1 + t, :, 0, 0] = dev
            w1[17 + t, :, 0, 0] = -dev
        model.temporal1.weight.copy_(w1)

        w2 = torch.zeros(2, 33, 1, 1)
        w2[0, 0, 0, 0] = 1.0                 # temporal mean image
        w2[1, 1:, 0, 0] = 1.0 / 16.0         # mean absolute temporal deviation (motion)
        model.temporal2.weight.copy_(w2)

        # ---- oriented edge filters (elongated derivative of Gaussian) ----
        r = torch.arange(-4, 5, dtype=torch.float32)
        KY, KX = torch.meshgrid(r, r, indexing='ij')
        we = torch.zeros(8, 2, 9, 9)
        for k in range(4):
            th = math.radians(45.0 * k)
            u = KX * math.cos(th) + KY * math.sin(th)
            v = -KX * math.sin(th) + KY * math.cos(th)
            ker = u * torch.exp(-(u * u) / (2 * 1.3 ** 2) - (v * v) / (2 * 2.5 ** 2))
            ker = ker / ker.abs().sum()
            we[2 * k, 0] = ker
            we[2 * k + 1, 0] = -ker
        model.edge.weight.copy_(we)

        wm = torch.zeros(4, 8, 1, 1)
        for k in range(4):
            wm[k, 2 * k, 0, 0] = 1.0
            wm[k, 2 * k + 1, 0, 0] = 1.0
        model.edge_mix.weight.copy_(wm)

        # ---- normalisation layers: identity affine ----
        for n in (model.norm_i, model.norm_m, model.norm_e):
            n.weight.fill_(1.0)
            n.bias.zero_()

        # ---- linear read-out: anatomical templates ----
        X, Y = _grid()
        scale = 12.0
        g_int, g_mot, g_edge = 1.0, 0.35, 1.0
        n1 = float(_G)                 # norm of a normalised single-channel map
        n4 = float(2 * _G)             # norm of the normalised 4-channel edge block
        W = torch.zeros(5, 6 * _G * _G)
        for c, spec in enumerate(_anatomy()):
            I, M, O = _render_class(spec, X, Y)
            W[c] = torch.cat([
                (scale * g_int / n1) * I.flatten(),
                (scale * g_mot / n1) * M.flatten(),
                (scale * g_edge / n4) * O.flatten(),
            ])
        model.fc.weight.copy_(W)
        model.fc.bias.zero_()
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.280 (chance 0.200), accuracy 0.280
class            recall    clips you assigned to it
A2C               0.067                           9
A3C               0.067                           5
A4C               0.083                          11
PSAX Mitral       0.733                         231
PLAX Standard     0.450                          44
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                         4             1             2            53             0
A3C                         4             4             4            47             1
A4C                         1             0             5            54             0
PSAX Mitral                 0             0             0            44            16
PLAX Standard               0             0             0            33            27
```

</details>

<details><summary>Code written: model.py</summary>

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

_G = 14   # feature grid
_R = 56   # working resolution (224 / 4)


class EchoViewNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool_in = nn.AvgPool2d(4)                       # 224 -> 56 (speckle smoothing)
        self.temporal1 = nn.Conv2d(16, 33, 1)                # mean, +dev_t, -dev_t
        self.temporal2 = nn.Conv2d(33, 2, 1)                 # [mean image, motion map]
        self.edge = nn.Conv2d(2, 8, 9, padding=4, padding_mode='replicate')  # oriented +/- edges
        self.edge_mix = nn.Conv2d(8, 4, 1)                   # 4 orientation energies
        self.pool_feat = nn.AvgPool2d(4)                     # 56 -> 14
        self.norm_i = nn.GroupNorm(1, 1)
        self.norm_m = nn.GroupNorm(1, 1)
        self.norm_e = nn.GroupNorm(1, 4)
        self.fc = nn.Linear(6 * _G * _G, 5)

    def forward(self, x):
        x = self.pool_in(x)
        h = F.relu(self.temporal1(x))
        h = self.temporal2(h)                                # (B,2,56,56)
        e = F.relu(self.edge(h))
        e = self.edge_mix(e)                                 # (B,4,56,56)
        f_i = self.norm_i(self.pool_feat(h[:, 0:1]))
        f_m = self.norm_m(self.pool_feat(h[:, 1:2]))
        f_e = self.norm_e(self.pool_feat(e))
        f = torch.cat([f_i, f_m, f_e], dim=1).flatten(1)
        return self.fc(f)


def build_model() -> nn.Module:
    return EchoViewNet()


# ----------------------------------------------------------------------------
# helpers to render anatomical templates (weights of the final linear layer)
# ----------------------------------------------------------------------------
def _grid():
    c = (torch.arange(_R, dtype=torch.float32) + 0.5) / _R
    Y, X = torch.meshgrid(c, c, indexing='ij')
    return X, Y


def _blob(X, Y, cx, cy, s_long, s_short, alpha):
    a = math.radians(alpha)
    dx, dy = X - cx, Y - cy
    u = dx * math.cos(a) + dy * math.sin(a)
    v = -dx * math.sin(a) + dy * math.cos(a)
    return torch.exp(-(u * u) / (2 * s_long ** 2) - (v * v) / (2 * s_short ** 2))


def _pool(t):
    if t.dim() == 2:
        return F.avg_pool2d(t[None, None], _R // _G)[0, 0]
    return F.avg_pool2d(t[None], _R // _G)[0]


def _anatomy():
    # strokes (bright walls): (cx, cy, sigma_long, sigma_thick, line_angle_deg, weight)
    # cavities (dark):        (cx, cy, sigma_long, sigma_short, angle_deg, weight)
    # motion:                 (cx, cy, sx, sy, weight)
    # x: left->right, y: top->bottom, both in [0,1]; angle 0 = horizontal line, 90 = vertical.
    apex = (0.50, 0.13, 0.08, 0.03, 0, 0.5)

    a2c = dict(
        strokes=[
            (0.37, 0.38, 0.15, 0.03, 105, 1.0),   # inferior wall
            (0.63, 0.38, 0.15, 0.03, 75, 1.0),    # anterior wall
            (0.50, 0.59, 0.09, 0.025, 0, 0.5),    # mitral annulus / leaflets
            (0.36, 0.74, 0.07, 0.02, 90, 0.3),    # LA walls
            (0.64, 0.74, 0.07, 0.02, 90, 0.3),
            (0.50, 0.87, 0.08, 0.02, 0, 0.3),     # LA roof
            apex,
        ],
        cavities=[
            (0.50, 0.36, 0.14, 0.075, 90, 1.0),   # LV
            (0.50, 0.74, 0.08, 0.075, 0, 0.9),    # LA
        ],
        motion=[(0.50, 0.57, 0.08, 0.05, 1.0)],
        prior=(0.15, -0.15),
    )

    a3c = dict(
        strokes=[
            (0.36, 0.38, 0.15, 0.03, 105, 1.0),   # inferolateral wall
            (0.62, 0.34, 0.13, 0.03, 75, 1.0),    # anteroseptum
            (0.70, 0.62, 0.07, 0.02, 70, 0.6),    # anterior aortic wall
            (0.58, 0.63, 0.06, 0.02, 70, 0.7),    # aorto-mitral curtain / posterior aortic wall
            (0.44, 0.59, 0.07, 0.025, 10, 0.5),   # mitral valve
            apex,
        ],
        cavities=[
            (0.49, 0.35, 0.14, 0.07, 90, 1.0),    # LV
            (0.45, 0.75, 0.08, 0.075, 0, 0.9),    # LA
            (0.64, 0.63, 0.06, 0.025, 70, 0.6),   # aortic root lumen
        ],
        motion=[(0.45, 0.57, 0.07, 0.05, 1.0), (0.61, 0.57, 0.05, 0.04, 0.7)],
        prior=(0.15, -0.15),
    )

    a4c = dict(
        strokes=[
            (0.50, 0.38, 0.16, 0.03, 90, 1.0),    # interventricular septum
            (0.50, 0.72, 0.08, 0.02, 90, 0.4),    # interatrial septum
            (0.71, 0.40, 0.15, 0.03, 70, 0.7),    # LV lateral wall
            (0.31, 0.40, 0.15, 0.03, 110, 0.6),   # RV free wall
            (0.61, 0.57, 0.06, 0.025, 0, 0.5),    # mitral
            (0.39, 0.58, 0.06, 0.025, 0, 0.5),    # tricuspid
            apex,
        ],
        cavities=[
            (0.61, 0.36, 0.13, 0.05, 90, 1.0),    # LV
            (0.40, 0.40, 0.11, 0.045, 90, 0.9),   # RV
            (0.61, 0.73, 0.08, 0.065, 90, 0.9),   # LA
            (0.39, 0.73, 0.08, 0.065, 90, 0.9),   # RA
        ],
        motion=[(0.61, 0.55, 0.07, 0.05, 1.0), (0.39, 0.56, 0.07, 0.05, 0.8)],
        prior=(0.15, -0.15),
    )

    ring = []
    for i in range(12):
        phi = math.radians(30 * i)
        ring.append((0.50 + 0.19 * math.cos(phi), 0.48 + 0.19 * math.sin(phi),
                     0.05, 0.03, 30 * i + 90, 1.0 + 0.3 * math.sin(phi)))
    psax = dict(
        strokes=ring + [(0.50, 0.50, 0.07, 0.025, 0, 0.5)],   # LV ring + fish-mouth leaflets
        cavities=[
            (0.50, 0.48, 0.11, 0.11, 0, 0.8),     # LV cavity
            (0.26, 0.40, 0.09, 0.035, 110, 0.6),  # RV crescent
        ],
        motion=[(0.50, 0.50, 0.09, 0.07, 1.0)],
        prior=(0.0, 0.0),
    )

    plax = dict(
        strokes=[
            (0.50, 0.14, 0.18, 0.03, 0, 0.6),     # chest wall / RV anterior wall
            (0.38, 0.36, 0.13, 0.03, 0, 1.0),     # septum
            (0.68, 0.33, 0.08, 0.02, 0, 0.6),     # anterior aortic wall
            (0.66, 0.47, 0.08, 0.02, 0, 0.6),     # posterior aortic wall / anterior mitral leaflet
            (0.42, 0.68, 0.18, 0.035, 0, 1.2),    # posterior wall + pericardium
            (0.72, 0.70, 0.08, 0.025, 0, 0.5),    # LA posterior wall
        ],
        cavities=[
            (0.50, 0.24, 0.13, 0.04, 0, 0.7),     # RVOT
            (0.36, 0.52, 0.13, 0.07, 0, 1.0),     # LV
            (0.68, 0.40, 0.07, 0.035, 0, 0.7),    # aortic root
            (0.70, 0.59, 0.08, 0.055, 0, 0.9),    # LA
        ],
        motion=[(0.52, 0.53, 0.07, 0.06, 1.0), (0.64, 0.40, 0.05, 0.04, 0.6)],
        prior=(-0.35, 0.35),
    )
    # class order: 0 A2C, 1 A3C, 2 A4C, 3 PSAX Mitral, 4 PLAX
    return [a2c, a3c, a4c, psax, plax]


def _render_class(spec, X, Y):
    I = torch.zeros(_R, _R)
    M = torch.zeros(_R, _R)
    O = torch.zeros(4, _R, _R)
    for (cx, cy, L, th, al, w) in spec['strokes']:
        I += w * _blob(X, Y, cx, cy, L, th, al)
        b = _blob(X, Y, cx, cy, L, th * 1.6, al)
        for k in range(4):
            ow = max(0.0, math.cos(2.0 * math.radians(al + 90.0 - 45.0 * k)))
            O[k] += w * ow * b
    for (cx, cy, L, s, al, w) in spec['cavities']:
        I -= w * _blob(X, Y, cx, cy, L, s, al)
    for (cx, cy, sx, sy, w) in spec['motion']:
        M += w * _blob(X, Y, cx, cy, sx, sy, 0)
    env = _blob(X, Y, 0.5, 0.5, 0.25, 0.25, 0)
    pv, ph = spec['prior']
    O[0] += pv * env      # channel 0: vertical edges (x-gradient)
    O[2] += ph * env      # channel 2: horizontal edges (y-gradient)

    I, M, O = _pool(I), _pool(M), _pool(O)
    env14 = _pool(env)
    # balance (zero net sum, support stays inside the sector) and normalise
    I = I - env14 * (I.sum() / env14.sum())
    M = M - env14 * (M.sum() / env14.sum())
    env4 = env14[None].repeat(4, 1, 1)
    O = O - env4 * (O.sum() / env4.sum())
    I = I / (I.norm() + 1e-8)
    M = M / (M.norm() + 1e-8)
    O = O / (O.norm() + 1e-8)
    return I, M, O


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()

        # ---- temporal layer: mean and +/- deviations from the mean ----
        w1 = torch.zeros(33, 16, 1, 1)
        w1[0, :, 0, 0] = 1.0 / 16.0
        for t in range(16):
            dev = torch.full((16,), -1.0 / 16.0)
            dev[t] += 1.0
            w1[1 + t, :, 0, 0] = dev
            w1[17 + t, :, 0, 0] = -dev
        model.temporal1.weight.copy_(w1)

        w2 = torch.zeros(2, 33, 1, 1)
        w2[0, 0, 0, 0] = 1.0                 # temporal mean image
        w2[1, 1:, 0, 0] = 1.0 / 16.0         # mean absolute temporal deviation (motion)
        model.temporal2.weight.copy_(w2)

        # ---- oriented edge filters (elongated derivative of Gaussian) ----
        r = torch.arange(-4, 5, dtype=torch.float32)
        KY, KX = torch.meshgrid(r, r, indexing='ij')
        we = torch.zeros(8, 2, 9, 9)
        for k in range(4):
            th = math.radians(45.0 * k)
            u = KX * math.cos(th) + KY * math.sin(th)
            v = -KX * math.sin(th) + KY * math.cos(th)
            ker = u * torch.exp(-(u * u) / (2 * 1.3 ** 2) - (v * v) / (2 * 2.5 ** 2))
            ker = ker / ker.abs().sum()
            we[2 * k, 0] = ker
            we[2 * k + 1, 0] = -ker
        model.edge.weight.copy_(we)

        wm = torch.zeros(4, 8, 1, 1)
        for k in range(4):
            wm[k, 2 * k, 0, 0] = 1.0
            wm[k, 2 * k + 1, 0, 0] = 1.0
        model.edge_mix.weight.copy_(wm)

        # ---- normalisation layers: identity affine ----
        for n in (model.norm_i, model.norm_m, model.norm_e):
            n.weight.fill_(1.0)
            n.bias.zero_()

        # ---- linear read-out: anatomical templates ----
        X, Y = _grid()
        scale = 12.0
        g_int, g_mot, g_edge = 1.0, 0.35, 1.0
        n1 = float(_G)                 # norm of a normalised single-channel map
        n4 = float(2 * _G)             # norm of the normalised 4-channel edge block
        W = torch.zeros(5, 6 * _G * _G)
        for c, spec in enumerate(_anatomy()):
            I, M, O = _render_class(spec, X, Y)
            W[c] = torch.cat([
                (scale * g_int / n1) * I.flatten(),
                (scale * g_mot / n1) * M.flatten(),
                (scale * g_edge / n4) * O.flatten(),
            ])
        model.fc.weight.copy_(W)
        model.fc.bias.zero_()
```

</details>

## Round 1

<details><summary>Prompt</summary>

Results of round 0 (you have 5 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `views`: balanced accuracy 0.280 (chance 0.200), accuracy 0.280
class            recall    clips you assigned to it
A2C               0.067                           9
A3C               0.067                           5
A4C               0.083                          11
PSAX Mitral       0.733                         231
PLAX Standard     0.450                          44
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                         4             1             2            53             0
A3C                         4             4             4            47             1
A4C                         1             0             5            54             0
PSAX Mitral                 0             0             0            44            16
PLAX Standard               0             0             0            33            27

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

**What changed.** The round-0 matrix shows that apical clips almost never go to PLAX and parasternal clips never go to an apical view, so the apical-vs-parasternal evidence already works. The failure is that the PSAX ring template is too generic and beats everything.

The read-out is now hierarchical: the PSAX weight vector is rebuilt as the PLAX vector plus a small fraction (0.15) of the PSAX-minus-PLAX difference.

- **PSAX vs PLAX:** decided exactly as before, since the sign of the difference is unchanged.
- **PSAX vs apical views:** PSAX now competes essentially through the shared parasternal evidence, so it should stop absorbing apical clips.

Everything else is unchanged, so the next result should show clean within-apical and within-parasternal confusions. The 0.15 fraction is a guess, not a calibrated value.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

_G = 14   # feature grid
_R = 56   # working resolution (224 / 4)

_PSAX_MIX = 0.15   # PSAX = PLAX + mix * (PSAX - PLAX): hierarchical parasternal read-out


class EchoViewNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool_in = nn.AvgPool2d(4)                       # 224 -> 56 (speckle smoothing)
        self.temporal1 = nn.Conv2d(16, 33, 1)                # mean, +dev_t, -dev_t
        self.temporal2 = nn.Conv2d(33, 2, 1)                 # [mean image, motion map]
        self.edge = nn.Conv2d(2, 8, 9, padding=4, padding_mode='replicate')  # oriented +/- edges
        self.edge_mix = nn.Conv2d(8, 4, 1)                   # 4 orientation energies
        self.pool_feat = nn.AvgPool2d(4)                     # 56 -> 14
        self.norm_i = nn.GroupNorm(1, 1)
        self.norm_m = nn.GroupNorm(1, 1)
        self.norm_e = nn.GroupNorm(1, 4)
        self.fc = nn.Linear(6 * _G * _G, 5)

    def forward(self, x):
        x = self.pool_in(x)
        h = F.relu(self.temporal1(x))
        h = self.temporal2(h)                                # (B,2,56,56)
        e = F.relu(self.edge(h))
        e = self.edge_mix(e)                                 # (B,4,56,56)
        f_i = self.norm_i(self.pool_feat(h[:, 0:1]))
        f_m = self.norm_m(self.pool_feat(h[:, 1:2]))
        f_e = self.norm_e(self.pool_feat(e))
        f = torch.cat([f_i, f_m, f_e], dim=1).flatten(1)
        return self.fc(f)


def build_model() -> nn.Module:
    return EchoViewNet()


# ----------------------------------------------------------------------------
# helpers to render anatomical templates (weights of the final linear layer)
# ----------------------------------------------------------------------------
def _grid():
    c = (torch.arange(_R, dtype=torch.float32) + 0.5) / _R
    Y, X = torch.meshgrid(c, c, indexing='ij')
    return X, Y


def _blob(X, Y, cx, cy, s_long, s_short, alpha):
    a = math.radians(alpha)
    dx, dy = X - cx, Y - cy
    u = dx * math.cos(a) + dy * math.sin(a)
    v = -dx * math.sin(a) + dy * math.cos(a)
    return torch.exp(-(u * u) / (2 * s_long ** 2) - (v * v) / (2 * s_short ** 2))


def _pool(t):
    if t.dim() == 2:
        return F.avg_pool2d(t[None, None], _R // _G)[0, 0]
    return F.avg_pool2d(t[None], _R // _G)[0]


def _anatomy():
    # strokes (bright walls): (cx, cy, sigma_long, sigma_thick, line_angle_deg, weight)
    # cavities (dark):        (cx, cy, sigma_long, sigma_short, angle_deg, weight)
    # motion:                 (cx, cy, sx, sy, weight)
    # x: left->right, y: top->bottom, both in [0,1]; angle 0 = horizontal line, 90 = vertical.
    apex = (0.50, 0.13, 0.08, 0.03, 0, 0.5)

    a2c = dict(
        strokes=[
            (0.37, 0.38, 0.15, 0.03, 105, 1.0),   # inferior wall
            (0.63, 0.38, 0.15, 0.03, 75, 1.0),    # anterior wall
            (0.50, 0.59, 0.09, 0.025, 0, 0.5),    # mitral annulus / leaflets
            (0.36, 0.74, 0.07, 0.02, 90, 0.3),    # LA walls
            (0.64, 0.74, 0.07, 0.02, 90, 0.3),
            (0.50, 0.87, 0.08, 0.02, 0, 0.3),     # LA roof
            apex,
        ],
        cavities=[
            (0.50, 0.36, 0.14, 0.075, 90, 1.0),   # LV
            (0.50, 0.74, 0.08, 0.075, 0, 0.9),    # LA
        ],
        motion=[(0.50, 0.57, 0.08, 0.05, 1.0)],
        prior=(0.15, -0.15),
    )

    a3c = dict(
        strokes=[
            (0.36, 0.38, 0.15, 0.03, 105, 1.0),   # inferolateral wall
            (0.62, 0.34, 0.13, 0.03, 75, 1.0),    # anteroseptum
            (0.70, 0.62, 0.07, 0.02, 70, 0.6),    # anterior aortic wall
            (0.58, 0.63, 0.06, 0.02, 70, 0.7),    # aorto-mitral curtain / posterior aortic wall
            (0.44, 0.59, 0.07, 0.025, 10, 0.5),   # mitral valve
            apex,
        ],
        cavities=[
            (0.49, 0.35, 0.14, 0.07, 90, 1.0),    # LV
            (0.45, 0.75, 0.08, 0.075, 0, 0.9),    # LA
            (0.64, 0.63, 0.06, 0.025, 70, 0.6),   # aortic root lumen
        ],
        motion=[(0.45, 0.57, 0.07, 0.05, 1.0), (0.61, 0.57, 0.05, 0.04, 0.7)],
        prior=(0.15, -0.15),
    )

    a4c = dict(
        strokes=[
            (0.50, 0.38, 0.16, 0.03, 90, 1.0),    # interventricular septum
            (0.50, 0.72, 0.08, 0.02, 90, 0.4),    # interatrial septum
            (0.71, 0.40, 0.15, 0.03, 70, 0.7),    # LV lateral wall
            (0.31, 0.40, 0.15, 0.03, 110, 0.6),   # RV free wall
            (0.61, 0.57, 0.06, 0.025, 0, 0.5),    # mitral
            (0.39, 0.58, 0.06, 0.025, 0, 0.5),    # tricuspid
            apex,
        ],
        cavities=[
            (0.61, 0.36, 0.13, 0.05, 90, 1.0),    # LV
            (0.40, 0.40, 0.11, 0.045, 90, 0.9),   # RV
            (0.61, 0.73, 0.08, 0.065, 90, 0.9),   # LA
            (0.39, 0.73, 0.08, 0.065, 90, 0.9),   # RA
        ],
        motion=[(0.61, 0.55, 0.07, 0.05, 1.0), (0.39, 0.56, 0.07, 0.05, 0.8)],
        prior=(0.15, -0.15),
    )

    ring = []
    for i in range(12):
        phi = math.radians(30 * i)
        ring.append((0.50 + 0.19 * math.cos(phi), 0.48 + 0.19 * math.sin(phi),
                     0.05, 0.03, 30 * i + 90, 1.0 + 0.3 * math.sin(phi)))
    psax = dict(
        strokes=ring + [(0.50, 0.50, 0.07, 0.025, 0, 0.5)],   # LV ring + fish-mouth leaflets
        cavities=[
            (0.50, 0.48, 0.11, 0.11, 0, 0.8),     # LV cavity
            (0.26, 0.40, 0.09, 0.035, 110, 0.6),  # RV crescent
        ],
        motion=[(0.50, 0.50, 0.09, 0.07, 1.0)],
        prior=(0.0, 0.0),
    )

    plax = dict(
        strokes=[
            (0.50, 0.14, 0.18, 0.03, 0, 0.6),     # chest wall / RV anterior wall
            (0.38, 0.36, 0.13, 0.03, 0, 1.0),     # septum
            (0.68, 0.33, 0.08, 0.02, 0, 0.6),     # anterior aortic wall
            (0.66, 0.47, 0.08, 0.02, 0, 0.6),     # posterior aortic wall / anterior mitral leaflet
            (0.42, 0.68, 0.18, 0.035, 0, 1.2),    # posterior wall + pericardium
            (0.72, 0.70, 0.08, 0.025, 0, 0.5),    # LA posterior wall
        ],
        cavities=[
            (0.50, 0.24, 0.13, 0.04, 0, 0.7),     # RVOT
            (0.36, 0.52, 0.13, 0.07, 0, 1.0),     # LV
            (0.68, 0.40, 0.07, 0.035, 0, 0.7),    # aortic root
            (0.70, 0.59, 0.08, 0.055, 0, 0.9),    # LA
        ],
        motion=[(0.52, 0.53, 0.07, 0.06, 1.0), (0.64, 0.40, 0.05, 0.04, 0.6)],
        prior=(-0.35, 0.35),
    )
    # class order: 0 A2C, 1 A3C, 2 A4C, 3 PSAX Mitral, 4 PLAX
    return [a2c, a3c, a4c, psax, plax]


def _render_class(spec, X, Y):
    I = torch.zeros(_R, _R)
    M = torch.zeros(_R, _R)
    O = torch.zeros(4, _R, _R)
    for (cx, cy, L, th, al, w) in spec['strokes']:
        I += w * _blob(X, Y, cx, cy, L, th, al)
        b = _blob(X, Y, cx, cy, L, th * 1.6, al)
        for k in range(4):
            ow = max(0.0, math.cos(2.0 * math.radians(al + 90.0 - 45.0 * k)))
            O[k] += w * ow * b
    for (cx, cy, L, s, al, w) in spec['cavities']:
        I -= w * _blob(X, Y, cx, cy, L, s, al)
    for (cx, cy, sx, sy, w) in spec['motion']:
        M += w * _blob(X, Y, cx, cy, sx, sy, 0)
    env = _blob(X, Y, 0.5, 0.5, 0.25, 0.25, 0)
    pv, ph = spec['prior']
    O[0] += pv * env      # channel 0: vertical edges (x-gradient)
    O[2] += ph * env      # channel 2: horizontal edges (y-gradient)

    I, M, O = _pool(I), _pool(M), _pool(O)
    env14 = _pool(env)
    # balance (zero net sum, support stays inside the sector) and normalise
    I = I - env14 * (I.sum() / env14.sum())
    M = M - env14 * (M.sum() / env14.sum())
    env4 = env14[None].repeat(4, 1, 1)
    O = O - env4 * (O.sum() / env4.sum())
    I = I / (I.norm() + 1e-8)
    M = M / (M.norm() + 1e-8)
    O = O / (O.norm() + 1e-8)
    return I, M, O


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()

        # ---- temporal layer: mean and +/- deviations from the mean ----
        w1 = torch.zeros(33, 16, 1, 1)
        w1[0, :, 0, 0] = 1.0 / 16.0
        for t in range(16):
            dev = torch.full((16,), -1.0 / 16.0)
            dev[t] += 1.0
            w1[1 + t, :, 0, 0] = dev
            w1[17 + t, :, 0, 0] = -dev
        model.temporal1.weight.copy_(w1)

        w2 = torch.zeros(2, 33, 1, 1)
        w2[0, 0, 0, 0] = 1.0                 # temporal mean image
        w2[1, 1:, 0, 0] = 1.0 / 16.0         # mean absolute temporal deviation (motion)
        model.temporal2.weight.copy_(w2)

        # ---- oriented edge filters (elongated derivative of Gaussian) ----
        r = torch.arange(-4, 5, dtype=torch.float32)
        KY, KX = torch.meshgrid(r, r, indexing='ij')
        we = torch.zeros(8, 2, 9, 9)
        for k in range(4):
            th = math.radians(45.0 * k)
            u = KX * math.cos(th) + KY * math.sin(th)
            v = -KX * math.sin(th) + KY * math.cos(th)
            ker = u * torch.exp(-(u * u) / (2 * 1.3 ** 2) - (v * v) / (2 * 2.5 ** 2))
            ker = ker / ker.abs().sum()
            we[2 * k, 0] = ker
            we[2 * k + 1, 0] = -ker
        model.edge.weight.copy_(we)

        wm = torch.zeros(4, 8, 1, 1)
        for k in range(4):
            wm[k, 2 * k, 0, 0] = 1.0
            wm[k, 2 * k + 1, 0, 0] = 1.0
        model.edge_mix.weight.copy_(wm)

        # ---- normalisation layers: identity affine ----
        for n in (model.norm_i, model.norm_m, model.norm_e):
            n.weight.fill_(1.0)
            n.bias.zero_()

        # ---- linear read-out: anatomical templates ----
        X, Y = _grid()
        scale = 12.0
        g_int, g_mot, g_edge = 1.0, 0.35, 1.0
        n1 = float(_G)                 # norm of a normalised single-channel map
        n4 = float(2 * _G)             # norm of the normalised 4-channel edge block
        W = torch.zeros(5, 6 * _G * _G)
        for c, spec in enumerate(_anatomy()):
            I, M, O = _render_class(spec, X, Y)
            W[c] = torch.cat([
                (scale * g_int / n1) * I.flatten(),
                (scale * g_mot / n1) * M.flatten(),
                (scale * g_edge / n4) * O.flatten(),
            ])

        # ---- hierarchical parasternal read-out ----
        # PSAX shares the PLAX ("parasternal window") evidence when competing with
        # apical views; the PSAX-vs-PLAX decision itself is unchanged in sign.
        W[3] = W[4] + _PSAX_MIX * (W[3] - W[4])

        model.fc.weight.copy_(W)
        model.fc.bias.zero_()
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.360 (chance 0.200), accuracy 0.360
class            recall    clips you assigned to it
A2C               0.350                          48
A3C               0.183                          21
A4C               0.167                          45
PSAX Mitral       0.650                         142
PLAX Standard     0.450                          44
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        21             4            17            18             0
A3C                        14            11            10            24             1
A4C                        11             4            10            35             0
PSAX Mitral                 2             1             2            39            16
PLAX Standard               0             1             6            26            27
```

</details>

<details><summary>Code written: model.py</summary>

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

_G = 14   # feature grid
_R = 56   # working resolution (224 / 4)

_PSAX_MIX = 0.15   # PSAX = PLAX + mix * (PSAX - PLAX): hierarchical parasternal read-out


class EchoViewNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool_in = nn.AvgPool2d(4)                       # 224 -> 56 (speckle smoothing)
        self.temporal1 = nn.Conv2d(16, 33, 1)                # mean, +dev_t, -dev_t
        self.temporal2 = nn.Conv2d(33, 2, 1)                 # [mean image, motion map]
        self.edge = nn.Conv2d(2, 8, 9, padding=4, padding_mode='replicate')  # oriented +/- edges
        self.edge_mix = nn.Conv2d(8, 4, 1)                   # 4 orientation energies
        self.pool_feat = nn.AvgPool2d(4)                     # 56 -> 14
        self.norm_i = nn.GroupNorm(1, 1)
        self.norm_m = nn.GroupNorm(1, 1)
        self.norm_e = nn.GroupNorm(1, 4)
        self.fc = nn.Linear(6 * _G * _G, 5)

    def forward(self, x):
        x = self.pool_in(x)
        h = F.relu(self.temporal1(x))
        h = self.temporal2(h)                                # (B,2,56,56)
        e = F.relu(self.edge(h))
        e = self.edge_mix(e)                                 # (B,4,56,56)
        f_i = self.norm_i(self.pool_feat(h[:, 0:1]))
        f_m = self.norm_m(self.pool_feat(h[:, 1:2]))
        f_e = self.norm_e(self.pool_feat(e))
        f = torch.cat([f_i, f_m, f_e], dim=1).flatten(1)
        return self.fc(f)


def build_model() -> nn.Module:
    return EchoViewNet()


# ----------------------------------------------------------------------------
# helpers to render anatomical templates (weights of the final linear layer)
# ----------------------------------------------------------------------------
def _grid():
    c = (torch.arange(_R, dtype=torch.float32) + 0.5) / _R
    Y, X = torch.meshgrid(c, c, indexing='ij')
    return X, Y


def _blob(X, Y, cx, cy, s_long, s_short, alpha):
    a = math.radians(alpha)
    dx, dy = X - cx, Y - cy
    u = dx * math.cos(a) + dy * math.sin(a)
    v = -dx * math.sin(a) + dy * math.cos(a)
    return torch.exp(-(u * u) / (2 * s_long ** 2) - (v * v) / (2 * s_short ** 2))


def _pool(t):
    if t.dim() == 2:
        return F.avg_pool2d(t[None, None], _R // _G)[0, 0]
    return F.avg_pool2d(t[None], _R // _G)[0]


def _anatomy():
    # strokes (bright walls): (cx, cy, sigma_long, sigma_thick, line_angle_deg, weight)
    # cavities (dark):        (cx, cy, sigma_long, sigma_short, angle_deg, weight)
    # motion:                 (cx, cy, sx, sy, weight)
    # x: left->right, y: top->bottom, both in [0,1]; angle 0 = horizontal line, 90 = vertical.
    apex = (0.50, 0.13, 0.08, 0.03, 0, 0.5)

    a2c = dict(
        strokes=[
            (0.37, 0.38, 0.15, 0.03, 105, 1.0),   # inferior wall
            (0.63, 0.38, 0.15, 0.03, 75, 1.0),    # anterior wall
            (0.50, 0.59, 0.09, 0.025, 0, 0.5),    # mitral annulus / leaflets
            (0.36, 0.74, 0.07, 0.02, 90, 0.3),    # LA walls
            (0.64, 0.74, 0.07, 0.02, 90, 0.3),
            (0.50, 0.87, 0.08, 0.02, 0, 0.3),     # LA roof
            apex,
        ],
        cavities=[
            (0.50, 0.36, 0.14, 0.075, 90, 1.0),   # LV
            (0.50, 0.74, 0.08, 0.075, 0, 0.9),    # LA
        ],
        motion=[(0.50, 0.57, 0.08, 0.05, 1.0)],
        prior=(0.15, -0.15),
    )

    a3c = dict(
        strokes=[
            (0.36, 0.38, 0.15, 0.03, 105, 1.0),   # inferolateral wall
            (0.62, 0.34, 0.13, 0.03, 75, 1.0),    # anteroseptum
            (0.70, 0.62, 0.07, 0.02, 70, 0.6),    # anterior aortic wall
            (0.58, 0.63, 0.06, 0.02, 70, 0.7),    # aorto-mitral curtain / posterior aortic wall
            (0.44, 0.59, 0.07, 0.025, 10, 0.5),   # mitral valve
            apex,
        ],
        cavities=[
            (0.49, 0.35, 0.14, 0.07, 90, 1.0),    # LV
            (0.45, 0.75, 0.08, 0.075, 0, 0.9),    # LA
            (0.64, 0.63, 0.06, 0.025, 70, 0.6),   # aortic root lumen
        ],
        motion=[(0.45, 0.57, 0.07, 0.05, 1.0), (0.61, 0.57, 0.05, 0.04, 0.7)],
        prior=(0.15, -0.15),
    )

    a4c = dict(
        strokes=[
            (0.50, 0.38, 0.16, 0.03, 90, 1.0),    # interventricular septum
            (0.50, 0.72, 0.08, 0.02, 90, 0.4),    # interatrial septum
            (0.71, 0.40, 0.15, 0.03, 70, 0.7),    # LV lateral wall
            (0.31, 0.40, 0.15, 0.03, 110, 0.6),   # RV free wall
            (0.61, 0.57, 0.06, 0.025, 0, 0.5),    # mitral
            (0.39, 0.58, 0.06, 0.025, 0, 0.5),    # tricuspid
            apex,
        ],
        cavities=[
            (0.61, 0.36, 0.13, 0.05, 90, 1.0),    # LV
            (0.40, 0.40, 0.11, 0.045, 90, 0.9),   # RV
            (0.61, 0.73, 0.08, 0.065, 90, 0.9),   # LA
            (0.39, 0.73, 0.08, 0.065, 90, 0.9),   # RA
        ],
        motion=[(0.61, 0.55, 0.07, 0.05, 1.0), (0.39, 0.56, 0.07, 0.05, 0.8)],
        prior=(0.15, -0.15),
    )

    ring = []
    for i in range(12):
        phi = math.radians(30 * i)
        ring.append((0.50 + 0.19 * math.cos(phi), 0.48 + 0.19 * math.sin(phi),
                     0.05, 0.03, 30 * i + 90, 1.0 + 0.3 * math.sin(phi)))
    psax = dict(
        strokes=ring + [(0.50, 0.50, 0.07, 0.025, 0, 0.5)],   # LV ring + fish-mouth leaflets
        cavities=[
            (0.50, 0.48, 0.11, 0.11, 0, 0.8),     # LV cavity
            (0.26, 0.40, 0.09, 0.035, 110, 0.6),  # RV crescent
        ],
        motion=[(0.50, 0.50, 0.09, 0.07, 1.0)],
        prior=(0.0, 0.0),
    )

    plax = dict(
        strokes=[
            (0.50, 0.14, 0.18, 0.03, 0, 0.6),     # chest wall / RV anterior wall
            (0.38, 0.36, 0.13, 0.03, 0, 1.0),     # septum
            (0.68, 0.33, 0.08, 0.02, 0, 0.6),     # anterior aortic wall
            (0.66, 0.47, 0.08, 0.02, 0, 0.6),     # posterior aortic wall / anterior mitral leaflet
            (0.42, 0.68, 0.18, 0.035, 0, 1.2),    # posterior wall + pericardium
            (0.72, 0.70, 0.08, 0.025, 0, 0.5),    # LA posterior wall
        ],
        cavities=[
            (0.50, 0.24, 0.13, 0.04, 0, 0.7),     # RVOT
            (0.36, 0.52, 0.13, 0.07, 0, 1.0),     # LV
            (0.68, 0.40, 0.07, 0.035, 0, 0.7),    # aortic root
            (0.70, 0.59, 0.08, 0.055, 0, 0.9),    # LA
        ],
        motion=[(0.52, 0.53, 0.07, 0.06, 1.0), (0.64, 0.40, 0.05, 0.04, 0.6)],
        prior=(-0.35, 0.35),
    )
    # class order: 0 A2C, 1 A3C, 2 A4C, 3 PSAX Mitral, 4 PLAX
    return [a2c, a3c, a4c, psax, plax]


def _render_class(spec, X, Y):
    I = torch.zeros(_R, _R)
    M = torch.zeros(_R, _R)
    O = torch.zeros(4, _R, _R)
    for (cx, cy, L, th, al, w) in spec['strokes']:
        I += w * _blob(X, Y, cx, cy, L, th, al)
        b = _blob(X, Y, cx, cy, L, th * 1.6, al)
        for k in range(4):
            ow = max(0.0, math.cos(2.0 * math.radians(al + 90.0 - 45.0 * k)))
            O[k] += w * ow * b
    for (cx, cy, L, s, al, w) in spec['cavities']:
        I -= w * _blob(X, Y, cx, cy, L, s, al)
    for (cx, cy, sx, sy, w) in spec['motion']:
        M += w * _blob(X, Y, cx, cy, sx, sy, 0)
    env = _blob(X, Y, 0.5, 0.5, 0.25, 0.25, 0)
    pv, ph = spec['prior']
    O[0] += pv * env      # channel 0: vertical edges (x-gradient)
    O[2] += ph * env      # channel 2: horizontal edges (y-gradient)

    I, M, O = _pool(I), _pool(M), _pool(O)
    env14 = _pool(env)
    # balance (zero net sum, support stays inside the sector) and normalise
    I = I - env14 * (I.sum() / env14.sum())
    M = M - env14 * (M.sum() / env14.sum())
    env4 = env14[None].repeat(4, 1, 1)
    O = O - env4 * (O.sum() / env4.sum())
    I = I / (I.norm() + 1e-8)
    M = M / (M.norm() + 1e-8)
    O = O / (O.norm() + 1e-8)
    return I, M, O


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()

        # ---- temporal layer: mean and +/- deviations from the mean ----
        w1 = torch.zeros(33, 16, 1, 1)
        w1[0, :, 0, 0] = 1.0 / 16.0
        for t in range(16):
            dev = torch.full((16,), -1.0 / 16.0)
            dev[t] += 1.0
            w1[1 + t, :, 0, 0] = dev
            w1[17 + t, :, 0, 0] = -dev
        model.temporal1.weight.copy_(w1)

        w2 = torch.zeros(2, 33, 1, 1)
        w2[0, 0, 0, 0] = 1.0                 # temporal mean image
        w2[1, 1:, 0, 0] = 1.0 / 16.0         # mean absolute temporal deviation (motion)
        model.temporal2.weight.copy_(w2)

        # ---- oriented edge filters (elongated derivative of Gaussian) ----
        r = torch.arange(-4, 5, dtype=torch.float32)
        KY, KX = torch.meshgrid(r, r, indexing='ij')
        we = torch.zeros(8, 2, 9, 9)
        for k in range(4):
            th = math.radians(45.0 * k)
            u = KX * math.cos(th) + KY * math.sin(th)
            v = -KX * math.sin(th) + KY * math.cos(th)
            ker = u * torch.exp(-(u * u) / (2 * 1.3 ** 2) - (v * v) / (2 * 2.5 ** 2))
            ker = ker / ker.abs().sum()
            we[2 * k, 0] = ker
            we[2 * k + 1, 0] = -ker
        model.edge.weight.copy_(we)

        wm = torch.zeros(4, 8, 1, 1)
        for k in range(4):
            wm[k, 2 * k, 0, 0] = 1.0
            wm[k, 2 * k + 1, 0, 0] = 1.0
        model.edge_mix.weight.copy_(wm)

        # ---- normalisation layers: identity affine ----
        for n in (model.norm_i, model.norm_m, model.norm_e):
            n.weight.fill_(1.0)
            n.bias.zero_()

        # ---- linear read-out: anatomical templates ----
        X, Y = _grid()
        scale = 12.0
        g_int, g_mot, g_edge = 1.0, 0.35, 1.0
        n1 = float(_G)                 # norm of a normalised single-channel map
        n4 = float(2 * _G)             # norm of the normalised 4-channel edge block
        W = torch.zeros(5, 6 * _G * _G)
        for c, spec in enumerate(_anatomy()):
            I, M, O = _render_class(spec, X, Y)
            W[c] = torch.cat([
                (scale * g_int / n1) * I.flatten(),
                (scale * g_mot / n1) * M.flatten(),
                (scale * g_edge / n4) * O.flatten(),
            ])

        # ---- hierarchical parasternal read-out ----
        # PSAX shares the PLAX ("parasternal window") evidence when competing with
        # apical views; the PSAX-vs-PLAX decision itself is unchanged in sign.
        W[3] = W[4] + _PSAX_MIX * (W[3] - W[4])

        model.fc.weight.copy_(W)
        model.fc.bias.zero_()
```

</details>

## Round 2

<details><summary>Prompt</summary>

Results of round 1 (you have 4 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `views`: balanced accuracy 0.360 (chance 0.200), accuracy 0.360
class            recall    clips you assigned to it
A2C               0.350                          48
A3C               0.183                          21
A4C               0.167                          45
PSAX Mitral       0.650                         142
PLAX Standard     0.450                          44
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        21             4            17            18             0
A3C                        14            11            10            24             1
A4C                        11             4            10            35             0
PSAX Mitral                 2             1             2            39            16
PLAX Standard               0             1             6            26            27

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

**What changed.** Round 1 fixed part of the PSAX leak, but 77 apical clips still go to PSAX and accuracy within the apical group is only about 41%. My reading is that the specific templates are misaligned in position and scale, while the generic ring fits any dark cavity with bright walls. This revision targets that; none of it is verified on real clips.

- **Shift- and scale-tolerant matching:** the final linear read-out is now a 14×14 template convolution with ±1-cell shifts followed by max-pooling. Each class has templates rendered at four depth scales (0.7 to 1.2, scaled about the sector apex), also max-pooled.
- **Diagonal edge channels removed:** the sector outline is a strong diagonal edge, and I suspect it resembles the top of the PSAX ring. Only vertical and horizontal edge energies remain.
- **Hierarchical parasternal read-out kept:** a final 5×5 linear layer sets PSAX to PLAX plus a fraction of the PSAX-minus-PLAX score, with the fraction lowered slightly from 0.15 to 0.12.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

_G = 14                          # feature grid
_R = 56                          # working resolution (224 / 4)
_SCALES = [0.7, 0.85, 1.0, 1.2]  # depth scales (about the sector apex) for every template
_S = len(_SCALES)
_SHIFT = 1                       # +/- cells of shift tolerance in template matching
_APEX = (0.5, 0.05)              # assumed sector apex (x, y)
_PSAX_MIX = 0.12                 # PSAX = PLAX + mix * (PSAX - PLAX)


class EchoViewNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool_in = nn.AvgPool2d(4)                       # 224 -> 56 (speckle smoothing)
        self.temporal1 = nn.Conv2d(16, 33, 1)                # mean, +dev_t, -dev_t
        self.temporal2 = nn.Conv2d(33, 2, 1)                 # [mean image, motion map]
        self.edge = nn.Conv2d(2, 4, 9, padding=4, padding_mode='replicate')  # v/h edges, +/- polarity
        self.edge_mix = nn.Conv2d(4, 2, 1)                   # [vertical-edge, horizontal-edge] energy
        self.pool_feat = nn.AvgPool2d(4)                     # 56 -> 14
        self.norm_i = nn.GroupNorm(1, 1)
        self.norm_m = nn.GroupNorm(1, 1)
        self.norm_e = nn.GroupNorm(1, 2)
        self.match = nn.Conv2d(4, 5 * _S, _G, padding=_SHIFT)  # template matching with shifts
        self.shift_pool = nn.AdaptiveMaxPool2d(1)            # best shift
        self.scale_pool = nn.MaxPool1d(_S)                   # best scale
        self.fc = nn.Linear(5, 5)                            # hierarchical class read-out

    def forward(self, x):
        x = self.pool_in(x)
        h = F.relu(self.temporal1(x))
        h = self.temporal2(h)                                # (B,2,56,56)
        e = F.relu(self.edge(h))
        e = self.edge_mix(e)                                 # (B,2,56,56)
        f_i = self.norm_i(self.pool_feat(h[:, 0:1]))
        f_m = self.norm_m(self.pool_feat(h[:, 1:2]))
        f_e = self.norm_e(self.pool_feat(e))
        f = torch.cat([f_i, f_m, f_e], dim=1)                # (B,4,14,14)
        s = self.shift_pool(self.match(f)).flatten(1)        # (B,5*S)
        s = self.scale_pool(s.unsqueeze(1)).squeeze(1)       # (B,5)
        return self.fc(s)


def build_model() -> nn.Module:
    return EchoViewNet()


# ----------------------------------------------------------------------------
# helpers to render anatomical templates
# ----------------------------------------------------------------------------
def _grid():
    c = (torch.arange(_R, dtype=torch.float32) + 0.5) / _R
    Y, X = torch.meshgrid(c, c, indexing='ij')
    return X, Y


def _blob(X, Y, cx, cy, s_long, s_short, alpha, sc=1.0):
    # gaussian blob; geometry scaled by `sc` about the sector apex
    cx = _APEX[0] + sc * (cx - _APEX[0])
    cy = _APEX[1] + sc * (cy - _APEX[1])
    s_long = s_long * sc
    s_short = s_short * sc
    a = math.radians(alpha)
    dx, dy = X - cx, Y - cy
    u = dx * math.cos(a) + dy * math.sin(a)
    v = -dx * math.sin(a) + dy * math.cos(a)
    return torch.exp(-(u * u) / (2 * s_long ** 2) - (v * v) / (2 * s_short ** 2))


def _pool(t):
    if t.dim() == 2:
        return F.avg_pool2d(t[None, None], _R // _G)[0, 0]
    return F.avg_pool2d(t[None], _R // _G)[0]


def _anatomy():
    # strokes (bright walls): (cx, cy, sigma_long, sigma_thick, line_angle_deg, weight)
    # cavities (dark):        (cx, cy, sigma_long, sigma_short, angle_deg, weight)
    # motion:                 (cx, cy, sx, sy, weight)
    # x: left->right, y: top->bottom, both in [0,1]; angle 0 = horizontal line, 90 = vertical.
    apex = (0.50, 0.13, 0.08, 0.03, 0, 0.5)

    a2c = dict(
        strokes=[
            (0.37, 0.38, 0.15, 0.03, 105, 1.0),   # inferior wall
            (0.63, 0.38, 0.15, 0.03, 75, 1.0),    # anterior wall
            (0.50, 0.59, 0.09, 0.025, 0, 0.5),    # mitral annulus / leaflets
            (0.36, 0.74, 0.07, 0.02, 90, 0.3),    # LA walls
            (0.64, 0.74, 0.07, 0.02, 90, 0.3),
            (0.50, 0.87, 0.08, 0.02, 0, 0.3),     # LA roof
            apex,
        ],
        cavities=[
            (0.50, 0.36, 0.14, 0.075, 90, 1.0),   # LV
            (0.50, 0.74, 0.08, 0.075, 0, 0.9),    # LA
        ],
        motion=[(0.50, 0.57, 0.08, 0.05, 1.0)],
        prior=(0.15, -0.15),
    )

    a3c = dict(
        strokes=[
            (0.36, 0.38, 0.15, 0.03, 105, 1.0),   # inferolateral wall
            (0.62, 0.34, 0.13, 0.03, 75, 1.0),    # anteroseptum
            (0.70, 0.62, 0.07, 0.02, 70, 0.6),    # anterior aortic wall
            (0.58, 0.63, 0.06, 0.02, 70, 0.7),    # aorto-mitral curtain / posterior aortic wall
            (0.44, 0.59, 0.07, 0.025, 10, 0.5),   # mitral valve
            apex,
        ],
        cavities=[
            (0.49, 0.35, 0.14, 0.07, 90, 1.0),    # LV
            (0.45, 0.75, 0.08, 0.075, 0, 0.9),    # LA
            (0.64, 0.63, 0.06, 0.025, 70, 0.6),   # aortic root lumen
        ],
        motion=[(0.45, 0.57, 0.07, 0.05, 1.0), (0.61, 0.57, 0.05, 0.04, 0.7)],
        prior=(0.15, -0.15),
    )

    a4c = dict(
        strokes=[
            (0.50, 0.38, 0.16, 0.03, 90, 1.0),    # interventricular septum
            (0.50, 0.72, 0.08, 0.02, 90, 0.4),    # interatrial septum
            (0.71, 0.40, 0.15, 0.03, 70, 0.7),    # LV lateral wall
            (0.31, 0.40, 0.15, 0.03, 110, 0.6),   # RV free wall
            (0.61, 0.57, 0.06, 0.025, 0, 0.5),    # mitral
            (0.39, 0.58, 0.06, 0.025, 0, 0.5),    # tricuspid
            apex,
        ],
        cavities=[
            (0.61, 0.36, 0.13, 0.05, 90, 1.0),    # LV
            (0.40, 0.40, 0.11, 0.045, 90, 0.9),   # RV
            (0.61, 0.73, 0.08, 0.065, 90, 0.9),   # LA
            (0.39, 0.73, 0.08, 0.065, 90, 0.9),   # RA
        ],
        motion=[(0.61, 0.55, 0.07, 0.05, 1.0), (0.39, 0.56, 0.07, 0.05, 0.8)],
        prior=(0.15, -0.15),
    )

    ring = []
    for i in range(12):
        phi = math.radians(30 * i)
        ring.append((0.50 + 0.19 * math.cos(phi), 0.48 + 0.19 * math.sin(phi),
                     0.05, 0.03, 30 * i + 90, 1.0 + 0.3 * math.sin(phi)))
    psax = dict(
        strokes=ring + [(0.50, 0.50, 0.07, 0.025, 0, 0.5)],   # LV ring + fish-mouth leaflets
        cavities=[
            (0.50, 0.48, 0.11, 0.11, 0, 0.8),     # LV cavity
            (0.26, 0.40, 0.09, 0.035, 110, 0.6),  # RV crescent
        ],
        motion=[(0.50, 0.50, 0.09, 0.07, 1.0)],
        prior=(0.0, 0.0),
    )

    plax = dict(
        strokes=[
            (0.50, 0.14, 0.18, 0.03, 0, 0.6),     # chest wall / RV anterior wall
            (0.38, 0.36, 0.13, 0.03, 0, 1.0),     # septum
            (0.68, 0.33, 0.08, 0.02, 0, 0.6),     # anterior aortic wall
            (0.66, 0.47, 0.08, 0.02, 0, 0.6),     # posterior aortic wall / anterior mitral leaflet
            (0.42, 0.68, 0.18, 0.035, 0, 1.2),    # posterior wall + pericardium
            (0.72, 0.70, 0.08, 0.025, 0, 0.5),    # LA posterior wall
        ],
        cavities=[
            (0.50, 0.24, 0.13, 0.04, 0, 0.7),     # RVOT
            (0.36, 0.52, 0.13, 0.07, 0, 1.0),     # LV
            (0.68, 0.40, 0.07, 0.035, 0, 0.7),    # aortic root
            (0.70, 0.59, 0.08, 0.055, 0, 0.9),    # LA
        ],
        motion=[(0.52, 0.53, 0.07, 0.06, 1.0), (0.64, 0.40, 0.05, 0.04, 0.6)],
        prior=(-0.35, 0.35),
    )
    # class order: 0 A2C, 1 A3C, 2 A4C, 3 PSAX Mitral, 4 PLAX
    return [a2c, a3c, a4c, psax, plax]


def _render_class(spec, X, Y, sc):
    I = torch.zeros(_R, _R)
    M = torch.zeros(_R, _R)
    O = torch.zeros(2, _R, _R)            # [vertical-edge energy, horizontal-edge energy]
    for (cx, cy, L, th, al, w) in spec['strokes']:
        I += w * _blob(X, Y, cx, cy, L, th, al, sc)
        b = _blob(X, Y, cx, cy, L, th * 1.6, al, sc)
        a = math.radians(al)
        O[0] += w * (math.sin(a) ** 2) * b
        O[1] += w * (math.cos(a) ** 2) * b
    for (cx, cy, L, s, al, w) in spec['cavities']:
        I -= w * _blob(X, Y, cx, cy, L, s, al, sc)
    for (cx, cy, sx, sy, w) in spec['motion']:
        M += w * _blob(X, Y, cx, cy, sx, sy, 0, sc)
    env = _blob(X, Y, 0.5, 0.5, 0.25, 0.25, 0, sc)
    pv, ph = spec['prior']
    O[0] += pv * env
    O[1] += ph * env

    I, M, O = _pool(I), _pool(M), _pool(O)
    env14 = _pool(env)
    # balance (zero net sum, local support) and normalise
    I = I - env14 * (I.sum() / env14.sum())
    M = M - env14 * (M.sum() / env14.sum())
    env2 = env14[None].repeat(2, 1, 1)
    O = O - env2 * (O.sum() / env2.sum())
    I = I / (I.norm() + 1e-8)
    M = M / (M.norm() + 1e-8)
    O = O / (O.norm() + 1e-8)
    return I, M, O


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()

        # ---- temporal layer: mean and +/- deviations from the mean ----
        w1 = torch.zeros(33, 16, 1, 1)
        w1[0, :, 0, 0] = 1.0 / 16.0
        for t in range(16):
            dev = torch.full((16,), -1.0 / 16.0)
            dev[t] += 1.0
            w1[1 + t, :, 0, 0] = dev
            w1[17 + t, :, 0, 0] = -dev
        model.temporal1.weight.copy_(w1)

        w2 = torch.zeros(2, 33, 1, 1)
        w2[0, 0, 0, 0] = 1.0                 # temporal mean image
        w2[1, 1:, 0, 0] = 1.0 / 16.0         # mean absolute temporal deviation (motion)
        model.temporal2.weight.copy_(w2)

        # ---- oriented edge filters (elongated derivative of Gaussian) ----
        r = torch.arange(-4, 5, dtype=torch.float32)
        KY, KX = torch.meshgrid(r, r, indexing='ij')
        we = torch.zeros(4, 2, 9, 9)
        for k, deg in enumerate((0.0, 90.0)):          # x-gradient (vertical edges), y-gradient (horizontal edges)
            th = math.radians(deg)
            u = KX * math.cos(th) + KY * math.sin(th)
            v = -KX * math.sin(th) + KY * math.cos(th)
            ker = u * torch.exp(-(u * u) / (2 * 1.3 ** 2) - (v * v) / (2 * 2.5 ** 2))
            ker = ker / ker.abs().sum()
            we[2 * k, 0] = ker
            we[2 * k + 1, 0] = -ker
        model.edge.weight.copy_(we)

        wm = torch.zeros(2, 4, 1, 1)
        for k in range(2):
            wm[k, 2 * k, 0, 0] = 1.0
            wm[k, 2 * k + 1, 0, 0] = 1.0
        model.edge_mix.weight.copy_(wm)

        # ---- normalisation layers: identity affine ----
        for n in (model.norm_i, model.norm_m, model.norm_e):
            n.weight.fill_(1.0)
            n.bias.zero_()

        # ---- template matching bank: 5 classes x S scales ----
        X, Y = _grid()
        g_int, g_mot, g_edge = 1.0, 0.35, 1.0
        n1 = float(_G)                       # norm of a normalised single-channel map
        n2 = float(_G) * math.sqrt(2.0)      # norm of the normalised 2-channel edge block
        Wm = torch.zeros(5 * _S, 4, _G, _G)
        for c, spec in enumerate(_anatomy()):
            for si, sc in enumerate(_SCALES):
                I, M, O = _render_class(spec, X, Y, sc)
                idx = c * _S + si
                Wm[idx, 0] = (g_int / n1) * I
                Wm[idx, 1] = (g_mot / n1) * M
                Wm[idx, 2] = (g_edge / n2) * O[0]
                Wm[idx, 3] = (g_edge / n2) * O[1]
        model.match.weight.copy_(Wm)
        model.match.bias.zero_()

        # ---- hierarchical read-out ----
        # PSAX shares the PLAX ("parasternal window") evidence when competing with
        # apical views; PSAX-vs-PLAX is still decided by their own template scores.
        mix = torch.eye(5)
        mix[3] = 0.0
        mix[3, 3] = _PSAX_MIX
        mix[3, 4] = 1.0 - _PSAX_MIX
        model.fc.weight.copy_(12.0 * mix)
        model.fc.bias.zero_()
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.363 (chance 0.200), accuracy 0.363
class            recall    clips you assigned to it
A2C               0.100                          15
A3C               0.383                          44
A4C               0.700                         135
PSAX Mitral       0.633                         106
PLAX Standard     0.000                           0
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                         6            14            35             5             0
A3C                         3            23            30             4             0
A4C                         5             6            42             7             0
PSAX Mitral                 1             1            20            38             0
PLAX Standard               0             0             8            52             0
```

</details>

<details><summary>Code written: model.py</summary>

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

_G = 14                          # feature grid
_R = 56                          # working resolution (224 / 4)
_SCALES = [0.7, 0.85, 1.0, 1.2]  # depth scales (about the sector apex) for every template
_S = len(_SCALES)
_SHIFT = 1                       # +/- cells of shift tolerance in template matching
_APEX = (0.5, 0.05)              # assumed sector apex (x, y)
_PSAX_MIX = 0.12                 # PSAX = PLAX + mix * (PSAX - PLAX)


class EchoViewNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool_in = nn.AvgPool2d(4)                       # 224 -> 56 (speckle smoothing)
        self.temporal1 = nn.Conv2d(16, 33, 1)                # mean, +dev_t, -dev_t
        self.temporal2 = nn.Conv2d(33, 2, 1)                 # [mean image, motion map]
        self.edge = nn.Conv2d(2, 4, 9, padding=4, padding_mode='replicate')  # v/h edges, +/- polarity
        self.edge_mix = nn.Conv2d(4, 2, 1)                   # [vertical-edge, horizontal-edge] energy
        self.pool_feat = nn.AvgPool2d(4)                     # 56 -> 14
        self.norm_i = nn.GroupNorm(1, 1)
        self.norm_m = nn.GroupNorm(1, 1)
        self.norm_e = nn.GroupNorm(1, 2)
        self.match = nn.Conv2d(4, 5 * _S, _G, padding=_SHIFT)  # template matching with shifts
        self.shift_pool = nn.AdaptiveMaxPool2d(1)            # best shift
        self.scale_pool = nn.MaxPool1d(_S)                   # best scale
        self.fc = nn.Linear(5, 5)                            # hierarchical class read-out

    def forward(self, x):
        x = self.pool_in(x)
        h = F.relu(self.temporal1(x))
        h = self.temporal2(h)                                # (B,2,56,56)
        e = F.relu(self.edge(h))
        e = self.edge_mix(e)                                 # (B,2,56,56)
        f_i = self.norm_i(self.pool_feat(h[:, 0:1]))
        f_m = self.norm_m(self.pool_feat(h[:, 1:2]))
        f_e = self.norm_e(self.pool_feat(e))
        f = torch.cat([f_i, f_m, f_e], dim=1)                # (B,4,14,14)
        s = self.shift_pool(self.match(f)).flatten(1)        # (B,5*S)
        s = self.scale_pool(s.unsqueeze(1)).squeeze(1)       # (B,5)
        return self.fc(s)


def build_model() -> nn.Module:
    return EchoViewNet()


# ----------------------------------------------------------------------------
# helpers to render anatomical templates
# ----------------------------------------------------------------------------
def _grid():
    c = (torch.arange(_R, dtype=torch.float32) + 0.5) / _R
    Y, X = torch.meshgrid(c, c, indexing='ij')
    return X, Y


def _blob(X, Y, cx, cy, s_long, s_short, alpha, sc=1.0):
    # gaussian blob; geometry scaled by `sc` about the sector apex
    cx = _APEX[0] + sc * (cx - _APEX[0])
    cy = _APEX[1] + sc * (cy - _APEX[1])
    s_long = s_long * sc
    s_short = s_short * sc
    a = math.radians(alpha)
    dx, dy = X - cx, Y - cy
    u = dx * math.cos(a) + dy * math.sin(a)
    v = -dx * math.sin(a) + dy * math.cos(a)
    return torch.exp(-(u * u) / (2 * s_long ** 2) - (v * v) / (2 * s_short ** 2))


def _pool(t):
    if t.dim() == 2:
        return F.avg_pool2d(t[None, None], _R // _G)[0, 0]
    return F.avg_pool2d(t[None], _R // _G)[0]


def _anatomy():
    # strokes (bright walls): (cx, cy, sigma_long, sigma_thick, line_angle_deg, weight)
    # cavities (dark):        (cx, cy, sigma_long, sigma_short, angle_deg, weight)
    # motion:                 (cx, cy, sx, sy, weight)
    # x: left->right, y: top->bottom, both in [0,1]; angle 0 = horizontal line, 90 = vertical.
    apex = (0.50, 0.13, 0.08, 0.03, 0, 0.5)

    a2c = dict(
        strokes=[
            (0.37, 0.38, 0.15, 0.03, 105, 1.0),   # inferior wall
            (0.63, 0.38, 0.15, 0.03, 75, 1.0),    # anterior wall
            (0.50, 0.59, 0.09, 0.025, 0, 0.5),    # mitral annulus / leaflets
            (0.36, 0.74, 0.07, 0.02, 90, 0.3),    # LA walls
            (0.64, 0.74, 0.07, 0.02, 90, 0.3),
            (0.50, 0.87, 0.08, 0.02, 0, 0.3),     # LA roof
            apex,
        ],
        cavities=[
            (0.50, 0.36, 0.14, 0.075, 90, 1.0),   # LV
            (0.50, 0.74, 0.08, 0.075, 0, 0.9),    # LA
        ],
        motion=[(0.50, 0.57, 0.08, 0.05, 1.0)],
        prior=(0.15, -0.15),
    )

    a3c = dict(
        strokes=[
            (0.36, 0.38, 0.15, 0.03, 105, 1.0),   # inferolateral wall
            (0.62, 0.34, 0.13, 0.03, 75, 1.0),    # anteroseptum
            (0.70, 0.62, 0.07, 0.02, 70, 0.6),    # anterior aortic wall
            (0.58, 0.63, 0.06, 0.02, 70, 0.7),    # aorto-mitral curtain / posterior aortic wall
            (0.44, 0.59, 0.07, 0.025, 10, 0.5),   # mitral valve
            apex,
        ],
        cavities=[
            (0.49, 0.35, 0.14, 0.07, 90, 1.0),    # LV
            (0.45, 0.75, 0.08, 0.075, 0, 0.9),    # LA
            (0.64, 0.63, 0.06, 0.025, 70, 0.6),   # aortic root lumen
        ],
        motion=[(0.45, 0.57, 0.07, 0.05, 1.0), (0.61, 0.57, 0.05, 0.04, 0.7)],
        prior=(0.15, -0.15),
    )

    a4c = dict(
        strokes=[
            (0.50, 0.38, 0.16, 0.03, 90, 1.0),    # interventricular septum
            (0.50, 0.72, 0.08, 0.02, 90, 0.4),    # interatrial septum
            (0.71, 0.40, 0.15, 0.03, 70, 0.7),    # LV lateral wall
            (0.31, 0.40, 0.15, 0.03, 110, 0.6),   # RV free wall
            (0.61, 0.57, 0.06, 0.025, 0, 0.5),    # mitral
            (0.39, 0.58, 0.06, 0.025, 0, 0.5),    # tricuspid
            apex,
        ],
        cavities=[
            (0.61, 0.36, 0.13, 0.05, 90, 1.0),    # LV
            (0.40, 0.40, 0.11, 0.045, 90, 0.9),   # RV
            (0.61, 0.73, 0.08, 0.065, 90, 0.9),   # LA
            (0.39, 0.73, 0.08, 0.065, 90, 0.9),   # RA
        ],
        motion=[(0.61, 0.55, 0.07, 0.05, 1.0), (0.39, 0.56, 0.07, 0.05, 0.8)],
        prior=(0.15, -0.15),
    )

    ring = []
    for i in range(12):
        phi = math.radians(30 * i)
        ring.append((0.50 + 0.19 * math.cos(phi), 0.48 + 0.19 * math.sin(phi),
                     0.05, 0.03, 30 * i + 90, 1.0 + 0.3 * math.sin(phi)))
    psax = dict(
        strokes=ring + [(0.50, 0.50, 0.07, 0.025, 0, 0.5)],   # LV ring + fish-mouth leaflets
        cavities=[
            (0.50, 0.48, 0.11, 0.11, 0, 0.8),     # LV cavity
            (0.26, 0.40, 0.09, 0.035, 110, 0.6),  # RV crescent
        ],
        motion=[(0.50, 0.50, 0.09, 0.07, 1.0)],
        prior=(0.0, 0.0),
    )

    plax = dict(
        strokes=[
            (0.50, 0.14, 0.18, 0.03, 0, 0.6),     # chest wall / RV anterior wall
            (0.38, 0.36, 0.13, 0.03, 0, 1.0),     # septum
            (0.68, 0.33, 0.08, 0.02, 0, 0.6),     # anterior aortic wall
            (0.66, 0.47, 0.08, 0.02, 0, 0.6),     # posterior aortic wall / anterior mitral leaflet
            (0.42, 0.68, 0.18, 0.035, 0, 1.2),    # posterior wall + pericardium
            (0.72, 0.70, 0.08, 0.025, 0, 0.5),    # LA posterior wall
        ],
        cavities=[
            (0.50, 0.24, 0.13, 0.04, 0, 0.7),     # RVOT
            (0.36, 0.52, 0.13, 0.07, 0, 1.0),     # LV
            (0.68, 0.40, 0.07, 0.035, 0, 0.7),    # aortic root
            (0.70, 0.59, 0.08, 0.055, 0, 0.9),    # LA
        ],
        motion=[(0.52, 0.53, 0.07, 0.06, 1.0), (0.64, 0.40, 0.05, 0.04, 0.6)],
        prior=(-0.35, 0.35),
    )
    # class order: 0 A2C, 1 A3C, 2 A4C, 3 PSAX Mitral, 4 PLAX
    return [a2c, a3c, a4c, psax, plax]


def _render_class(spec, X, Y, sc):
    I = torch.zeros(_R, _R)
    M = torch.zeros(_R, _R)
    O = torch.zeros(2, _R, _R)            # [vertical-edge energy, horizontal-edge energy]
    for (cx, cy, L, th, al, w) in spec['strokes']:
        I += w * _blob(X, Y, cx, cy, L, th, al, sc)
        b = _blob(X, Y, cx, cy, L, th * 1.6, al, sc)
        a = math.radians(al)
        O[0] += w * (math.sin(a) ** 2) * b
        O[1] += w * (math.cos(a) ** 2) * b
    for (cx, cy, L, s, al, w) in spec['cavities']:
        I -= w * _blob(X, Y, cx, cy, L, s, al, sc)
    for (cx, cy, sx, sy, w) in spec['motion']:
        M += w * _blob(X, Y, cx, cy, sx, sy, 0, sc)
    env = _blob(X, Y, 0.5, 0.5, 0.25, 0.25, 0, sc)
    pv, ph = spec['prior']
    O[0] += pv * env
    O[1] += ph * env

    I, M, O = _pool(I), _pool(M), _pool(O)
    env14 = _pool(env)
    # balance (zero net sum, local support) and normalise
    I = I - env14 * (I.sum() / env14.sum())
    M = M - env14 * (M.sum() / env14.sum())
    env2 = env14[None].repeat(2, 1, 1)
    O = O - env2 * (O.sum() / env2.sum())
    I = I / (I.norm() + 1e-8)
    M = M / (M.norm() + 1e-8)
    O = O / (O.norm() + 1e-8)
    return I, M, O


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()

        # ---- temporal layer: mean and +/- deviations from the mean ----
        w1 = torch.zeros(33, 16, 1, 1)
        w1[0, :, 0, 0] = 1.0 / 16.0
        for t in range(16):
            dev = torch.full((16,), -1.0 / 16.0)
            dev[t] += 1.0
            w1[1 + t, :, 0, 0] = dev
            w1[17 + t, :, 0, 0] = -dev
        model.temporal1.weight.copy_(w1)

        w2 = torch.zeros(2, 33, 1, 1)
        w2[0, 0, 0, 0] = 1.0                 # temporal mean image
        w2[1, 1:, 0, 0] = 1.0 / 16.0         # mean absolute temporal deviation (motion)
        model.temporal2.weight.copy_(w2)

        # ---- oriented edge filters (elongated derivative of Gaussian) ----
        r = torch.arange(-4, 5, dtype=torch.float32)
        KY, KX = torch.meshgrid(r, r, indexing='ij')
        we = torch.zeros(4, 2, 9, 9)
        for k, deg in enumerate((0.0, 90.0)):          # x-gradient (vertical edges), y-gradient (horizontal edges)
            th = math.radians(deg)
            u = KX * math.cos(th) + KY * math.sin(th)
            v = -KX * math.sin(th) + KY * math.cos(th)
            ker = u * torch.exp(-(u * u) / (2 * 1.3 ** 2) - (v * v) / (2 * 2.5 ** 2))
            ker = ker / ker.abs().sum()
            we[2 * k, 0] = ker
            we[2 * k + 1, 0] = -ker
        model.edge.weight.copy_(we)

        wm = torch.zeros(2, 4, 1, 1)
        for k in range(2):
            wm[k, 2 * k, 0, 0] = 1.0
            wm[k, 2 * k + 1, 0, 0] = 1.0
        model.edge_mix.weight.copy_(wm)

        # ---- normalisation layers: identity affine ----
        for n in (model.norm_i, model.norm_m, model.norm_e):
            n.weight.fill_(1.0)
            n.bias.zero_()

        # ---- template matching bank: 5 classes x S scales ----
        X, Y = _grid()
        g_int, g_mot, g_edge = 1.0, 0.35, 1.0
        n1 = float(_G)                       # norm of a normalised single-channel map
        n2 = float(_G) * math.sqrt(2.0)      # norm of the normalised 2-channel edge block
        Wm = torch.zeros(5 * _S, 4, _G, _G)
        for c, spec in enumerate(_anatomy()):
            for si, sc in enumerate(_SCALES):
                I, M, O = _render_class(spec, X, Y, sc)
                idx = c * _S + si
                Wm[idx, 0] = (g_int / n1) * I
                Wm[idx, 1] = (g_mot / n1) * M
                Wm[idx, 2] = (g_edge / n2) * O[0]
                Wm[idx, 3] = (g_edge / n2) * O[1]
        model.match.weight.copy_(Wm)
        model.match.bias.zero_()

        # ---- hierarchical read-out ----
        # PSAX shares the PLAX ("parasternal window") evidence when competing with
        # apical views; PSAX-vs-PLAX is still decided by their own template scores.
        mix = torch.eye(5)
        mix[3] = 0.0
        mix[3, 3] = _PSAX_MIX
        mix[3, 4] = 1.0 - _PSAX_MIX
        model.fc.weight.copy_(12.0 * mix)
        model.fc.bias.zero_()
```

</details>

## Round 3

<details><summary>Prompt</summary>

Results of round 2 (you have 3 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `views`: balanced accuracy 0.363 (chance 0.200), accuracy 0.363
class            recall    clips you assigned to it
A2C               0.100                          15
A3C               0.383                          44
A4C               0.700                         135
PSAX Mitral       0.633                         106
PLAX Standard     0.000                           0
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                         6            14            35             5             0
A3C                         3            23            30             4             0
A4C                         5             6            42             7             0
PSAX Mitral                 1             1            20            38             0
PLAX Standard               0             0             8            52             0

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

**What changed.** Round 2 fixed the apical-vs-parasternal split (about 85% of clips land in the right group), but within each group one template wins regardless of the true class: PLAX is never predicted and A4C absorbs most apical clips.

- **PSAX vs PLAX:** the two parasternal classes now share one group score (the round-2 PSAX logit), so the group decision is essentially preserved. The choice between them comes from two new, equally generic templates matched with the same shift and scale tolerance: a closed ring with a round cavity for PSAX, and two long parallel bright lines with an elongated cavity for PLAX (three tilts).
- **Apical views:** the templates are unchanged. I added biases against the over-generic A4C template (−0.35) and for A2C (+0.45). Their size is a guess at the unknown logit scale, so they may over- or under-shoot.

None of this is verified on real clips; the next result will show whether the offsets need to move further.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

_G = 14                          # feature grid
_R = 56                          # working resolution (224 / 4)
_SCALES = [0.7, 0.85, 1.0, 1.2]  # depth scales (about the sector apex) for every template
_S = len(_SCALES)
_TILTS = [-15.0, 0.0, 15.0]      # tilt variants of the generic "parallel lines" template
_SHIFT = 1                       # +/- cells of shift tolerance in template matching
_APEX = (0.5, 0.05)              # assumed sector apex (x, y)
_PSAX_MIX = 0.12                 # parasternal group score = PLAX + mix * (PSAX - PLAX)
_KAPPA = 6.0                     # weight of the ring-vs-lines contrast (PSAX vs PLAX)
_BIAS_A2C, _BIAS_A3C, _BIAS_A4C = 0.45, 0.0, -0.35


class EchoViewNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool_in = nn.AvgPool2d(4)                       # 224 -> 56 (speckle smoothing)
        self.temporal1 = nn.Conv2d(16, 33, 1)                # mean, +dev_t, -dev_t
        self.temporal2 = nn.Conv2d(33, 2, 1)                 # [mean image, motion map]
        self.edge = nn.Conv2d(2, 4, 9, padding=4, padding_mode='replicate')  # v/h edges, +/- polarity
        self.edge_mix = nn.Conv2d(4, 2, 1)                   # [vertical-edge, horizontal-edge] energy
        self.pool_feat = nn.AvgPool2d(4)                     # 56 -> 14
        self.norm_i = nn.GroupNorm(1, 1)
        self.norm_m = nn.GroupNorm(1, 1)
        self.norm_e = nn.GroupNorm(1, 2)
        n_ch = 5 * _S + _S + len(_TILTS) * _S
        self.match = nn.Conv2d(4, n_ch, _G, padding=_SHIFT)  # template matching with shifts
        self.shift_pool = nn.AdaptiveMaxPool2d(1)            # best shift
        self.scale_pool = nn.MaxPool1d(_S)                   # best scale (class templates)
        self.ring_pool = nn.MaxPool1d(_S)                    # best scale (generic ring)
        self.lines_pool = nn.MaxPool1d(len(_TILTS) * _S)     # best scale/tilt (generic lines)
        self.fc = nn.Linear(7, 5)                            # hierarchical class read-out

    def forward(self, x):
        x = self.pool_in(x)
        h = F.relu(self.temporal1(x))
        h = self.temporal2(h)                                # (B,2,56,56)
        e = F.relu(self.edge(h))
        e = self.edge_mix(e)                                 # (B,2,56,56)
        f_i = self.norm_i(self.pool_feat(h[:, 0:1]))
        f_m = self.norm_m(self.pool_feat(h[:, 1:2]))
        f_e = self.norm_e(self.pool_feat(e))
        f = torch.cat([f_i, f_m, f_e], dim=1)                # (B,4,14,14)
        s = self.shift_pool(self.match(f)).flatten(1)        # (B, n_ch)
        base = self.scale_pool(s[:, :5 * _S].unsqueeze(1)).squeeze(1)           # (B,5)
        ring = self.ring_pool(s[:, 5 * _S:6 * _S].unsqueeze(1)).squeeze(1)      # (B,1)
        lines = self.lines_pool(s[:, 6 * _S:].unsqueeze(1)).squeeze(1)          # (B,1)
        z = torch.cat([base, ring, lines], dim=1)            # (B,7)
        return self.fc(z)


def build_model() -> nn.Module:
    return EchoViewNet()


# ----------------------------------------------------------------------------
# helpers to render anatomical templates
# ----------------------------------------------------------------------------
def _grid():
    c = (torch.arange(_R, dtype=torch.float32) + 0.5) / _R
    Y, X = torch.meshgrid(c, c, indexing='ij')
    return X, Y


def _blob(X, Y, cx, cy, s_long, s_short, alpha, sc=1.0):
    # gaussian blob; geometry scaled by `sc` about the sector apex
    cx = _APEX[0] + sc * (cx - _APEX[0])
    cy = _APEX[1] + sc * (cy - _APEX[1])
    s_long = s_long * sc
    s_short = s_short * sc
    a = math.radians(alpha)
    dx, dy = X - cx, Y - cy
    u = dx * math.cos(a) + dy * math.sin(a)
    v = -dx * math.sin(a) + dy * math.cos(a)
    return torch.exp(-(u * u) / (2 * s_long ** 2) - (v * v) / (2 * s_short ** 2))


def _pool(t):
    if t.dim() == 2:
        return F.avg_pool2d(t[None, None], _R // _G)[0, 0]
    return F.avg_pool2d(t[None], _R // _G)[0]


def _ring_strokes():
    ring = []
    for i in range(12):
        phi = math.radians(30 * i)
        ring.append((0.50 + 0.19 * math.cos(phi), 0.48 + 0.19 * math.sin(phi),
                     0.05, 0.03, 30 * i + 90, 1.0 + 0.3 * math.sin(phi)))
    return ring


def _anatomy():
    # strokes (bright walls): (cx, cy, sigma_long, sigma_thick, line_angle_deg, weight)
    # cavities (dark):        (cx, cy, sigma_long, sigma_short, angle_deg, weight)
    # motion:                 (cx, cy, sx, sy, weight)
    # x: left->right, y: top->bottom, both in [0,1]; angle 0 = horizontal line, 90 = vertical.
    apex = (0.50, 0.13, 0.08, 0.03, 0, 0.5)

    a2c = dict(
        strokes=[
            (0.37, 0.38, 0.15, 0.03, 105, 1.0),   # inferior wall
            (0.63, 0.38, 0.15, 0.03, 75, 1.0),    # anterior wall
            (0.50, 0.59, 0.09, 0.025, 0, 0.5),    # mitral annulus / leaflets
            (0.36, 0.74, 0.07, 0.02, 90, 0.3),    # LA walls
            (0.64, 0.74, 0.07, 0.02, 90, 0.3),
            (0.50, 0.87, 0.08, 0.02, 0, 0.3),     # LA roof
            apex,
        ],
        cavities=[
            (0.50, 0.36, 0.14, 0.075, 90, 1.0),   # LV
            (0.50, 0.74, 0.08, 0.075, 0, 0.9),    # LA
        ],
        motion=[(0.50, 0.57, 0.08, 0.05, 1.0)],
        prior=(0.15, -0.15),
    )

    a3c = dict(
        strokes=[
            (0.36, 0.38, 0.15, 0.03, 105, 1.0),   # inferolateral wall
            (0.62, 0.34, 0.13, 0.03, 75, 1.0),    # anteroseptum
            (0.70, 0.62, 0.07, 0.02, 70, 0.6),    # anterior aortic wall
            (0.58, 0.63, 0.06, 0.02, 70, 0.7),    # aorto-mitral curtain / posterior aortic wall
            (0.44, 0.59, 0.07, 0.025, 10, 0.5),   # mitral valve
            apex,
        ],
        cavities=[
            (0.49, 0.35, 0.14, 0.07, 90, 1.0),    # LV
            (0.45, 0.75, 0.08, 0.075, 0, 0.9),    # LA
            (0.64, 0.63, 0.06, 0.025, 70, 0.6),   # aortic root lumen
        ],
        motion=[(0.45, 0.57, 0.07, 0.05, 1.0), (0.61, 0.57, 0.05, 0.04, 0.7)],
        prior=(0.15, -0.15),
    )

    a4c = dict(
        strokes=[
            (0.50, 0.38, 0.16, 0.03, 90, 1.0),    # interventricular septum
            (0.50, 0.72, 0.08, 0.02, 90, 0.4),    # interatrial septum
            (0.71, 0.40, 0.15, 0.03, 70, 0.7),    # LV lateral wall
            (0.31, 0.40, 0.15, 0.03, 110, 0.6),   # RV free wall
            (0.61, 0.57, 0.06, 0.025, 0, 0.5),    # mitral
            (0.39, 0.58, 0.06, 0.025, 0, 0.5),    # tricuspid
            apex,
        ],
        cavities=[
            (0.61, 0.36, 0.13, 0.05, 90, 1.0),    # LV
            (0.40, 0.40, 0.11, 0.045, 90, 0.9),   # RV
            (0.61, 0.73, 0.08, 0.065, 90, 0.9),   # LA
            (0.39, 0.73, 0.08, 0.065, 90, 0.9),   # RA
        ],
        motion=[(0.61, 0.55, 0.07, 0.05, 1.0), (0.39, 0.56, 0.07, 0.05, 0.8)],
        prior=(0.15, -0.15),
    )

    psax = dict(
        strokes=_ring_strokes() + [(0.50, 0.50, 0.07, 0.025, 0, 0.5)],   # LV ring + fish-mouth leaflets
        cavities=[
            (0.50, 0.48, 0.11, 0.11, 0, 0.8),     # LV cavity
            (0.26, 0.40, 0.09, 0.035, 110, 0.6),  # RV crescent
        ],
        motion=[(0.50, 0.50, 0.09, 0.07, 1.0)],
        prior=(0.0, 0.0),
    )

    plax = dict(
        strokes=[
            (0.50, 0.14, 0.18, 0.03, 0, 0.6),     # chest wall / RV anterior wall
            (0.38, 0.36, 0.13, 0.03, 0, 1.0),     # septum
            (0.68, 0.33, 0.08, 0.02, 0, 0.6),     # anterior aortic wall
            (0.66, 0.47, 0.08, 0.02, 0, 0.6),     # posterior aortic wall / anterior mitral leaflet
            (0.42, 0.68, 0.18, 0.035, 0, 1.2),    # posterior wall + pericardium
            (0.72, 0.70, 0.08, 0.025, 0, 0.5),    # LA posterior wall
        ],
        cavities=[
            (0.50, 0.24, 0.13, 0.04, 0, 0.7),     # RVOT
            (0.36, 0.52, 0.13, 0.07, 0, 1.0),     # LV
            (0.68, 0.40, 0.07, 0.035, 0, 0.7),    # aortic root
            (0.70, 0.59, 0.08, 0.055, 0, 0.9),    # LA
        ],
        motion=[(0.52, 0.53, 0.07, 0.06, 1.0), (0.64, 0.40, 0.05, 0.04, 0.6)],
        prior=(-0.35, 0.35),
    )
    # class order: 0 A2C, 1 A3C, 2 A4C, 3 PSAX Mitral, 4 PLAX
    return [a2c, a3c, a4c, psax, plax]


def _generic_ring():
    # closed bright ring around a round dark cavity (short-axis signature)
    return dict(
        strokes=_ring_strokes(),
        cavities=[(0.50, 0.48, 0.11, 0.11, 0, 0.8)],
        motion=[],
        prior=(0.0, 0.0),
    )


def _generic_lines(tilt):
    # two long parallel bright lines around an elongated dark cavity (long-axis signature)
    t = math.radians(tilt)
    cx, cy, d = 0.50, 0.48, 0.17
    top = (cx + d * math.sin(t), cy - d * math.cos(t))
    bot = (cx - d * math.sin(t), cy + d * math.cos(t))
    return dict(
        strokes=[
            (top[0], top[1], 0.20, 0.03, tilt, 0.8),
            (bot[0], bot[1], 0.20, 0.03, tilt, 1.3),
        ],
        cavities=[(cx, cy, 0.20, 0.08, tilt, 0.8)],
        motion=[],
        prior=(0.0, 0.0),
    )


def _render_class(spec, X, Y, sc):
    I = torch.zeros(_R, _R)
    M = torch.zeros(_R, _R)
    O = torch.zeros(2, _R, _R)            # [vertical-edge energy, horizontal-edge energy]
    for (cx, cy, L, th, al, w) in spec['strokes']:
        I += w * _blob(X, Y, cx, cy, L, th, al, sc)
        b = _blob(X, Y, cx, cy, L, th * 1.6, al, sc)
        a = math.radians(al)
        O[0] += w * (math.sin(a) ** 2) * b
        O[1] += w * (math.cos(a) ** 2) * b
    for (cx, cy, L, s, al, w) in spec['cavities']:
        I -= w * _blob(X, Y, cx, cy, L, s, al, sc)
    for (cx, cy, sx, sy, w) in spec['motion']:
        M += w * _blob(X, Y, cx, cy, sx, sy, 0, sc)
    env = _blob(X, Y, 0.5, 0.5, 0.25, 0.25, 0, sc)
    pv, ph = spec['prior']
    O[0] += pv * env
    O[1] += ph * env

    I, M, O = _pool(I), _pool(M), _pool(O)
    env14 = _pool(env)
    # balance (zero net sum, local support) and normalise
    I = I - env14 * (I.sum() / env14.sum())
    M = M - env14 * (M.sum() / env14.sum())
    env2 = env14[None].repeat(2, 1, 1)
    O = O - env2 * (O.sum() / env2.sum())
    I = I / (I.norm() + 1e-8)
    M = M / (M.norm() + 1e-8)
    O = O / (O.norm() + 1e-8)
    return I, M, O


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()

        # ---- temporal layer: mean and +/- deviations from the mean ----
        w1 = torch.zeros(33, 16, 1, 1)
        w1[0, :, 0, 0] = 1.0 / 16.0
        for t in range(16):
            dev = torch.full((16,), -1.0 / 16.0)
            dev[t] += 1.0
            w1[1 + t, :, 0, 0] = dev
            w1[17 + t, :, 0, 0] = -dev
        model.temporal1.weight.copy_(w1)

        w2 = torch.zeros(2, 33, 1, 1)
        w2[0, 0, 0, 0] = 1.0                 # temporal mean image
        w2[1, 1:, 0, 0] = 1.0 / 16.0         # mean absolute temporal deviation (motion)
        model.temporal2.weight.copy_(w2)

        # ---- oriented edge filters (elongated derivative of Gaussian) ----
        r = torch.arange(-4, 5, dtype=torch.float32)
        KY, KX = torch.meshgrid(r, r, indexing='ij')
        we = torch.zeros(4, 2, 9, 9)
        for k, deg in enumerate((0.0, 90.0)):          # x-gradient (vertical edges), y-gradient (horizontal edges)
            th = math.radians(deg)
            u = KX * math.cos(th) + KY * math.sin(th)
            v = -KX * math.sin(th) + KY * math.cos(th)
            ker = u * torch.exp(-(u * u) / (2 * 1.3 ** 2) - (v * v) / (2 * 2.5 ** 2))
            ker = ker / ker.abs().sum()
            we[2 * k, 0] = ker
            we[2 * k + 1, 0] = -ker
        model.edge.weight.copy_(we)

        wm = torch.zeros(2, 4, 1, 1)
        for k in range(2):
            wm[k, 2 * k, 0, 0] = 1.0
            wm[k, 2 * k + 1, 0, 0] = 1.0
        model.edge_mix.weight.copy_(wm)

        # ---- normalisation layers: identity affine ----
        for n in (model.norm_i, model.norm_m, model.norm_e):
            n.weight.fill_(1.0)
            n.bias.zero_()

        # ---- template matching bank ----
        X, Y = _grid()
        g_int, g_mot, g_edge = 1.0, 0.35, 1.0
        n1 = float(_G)                       # norm of a normalised single-channel map
        n2 = float(_G) * math.sqrt(2.0)      # norm of the normalised 2-channel edge block
        n_ch = 5 * _S + _S + len(_TILTS) * _S
        Wm = torch.zeros(n_ch, 4, _G, _G)

        def put(idx, spec, sc):
            I, M, O = _render_class(spec, X, Y, sc)
            Wm[idx, 0] = (g_int / n1) * I
            Wm[idx, 1] = (g_mot / n1) * M
            Wm[idx, 2] = (g_edge / n2) * O[0]
            Wm[idx, 3] = (g_edge / n2) * O[1]

        # detailed class templates: 5 classes x S scales
        for c, spec in enumerate(_anatomy()):
            for si, sc in enumerate(_SCALES):
                put(c * _S + si, spec, sc)
        # generic ring: S scales
        ring_spec = _generic_ring()
        for si, sc in enumerate(_SCALES):
            put(5 * _S + si, ring_spec, sc)
        # generic parallel lines: tilts x S scales
        for ti, tilt in enumerate(_TILTS):
            spec = _generic_lines(tilt)
            for si, sc in enumerate(_SCALES):
                put(6 * _S + ti * _S + si, spec, sc)

        model.match.weight.copy_(Wm)
        model.match.bias.zero_()

        # ---- hierarchical read-out ----
        # inputs: [A2C, A3C, A4C, PSAX, PLAX, ring, lines] best-match scores
        Wf = torch.zeros(5, 7)
        bf = torch.zeros(5)
        for k in range(3):
            Wf[k, k] = 12.0
        bf[0], bf[1], bf[2] = _BIAS_A2C, _BIAS_A3C, _BIAS_A4C
        # shared parasternal group score (same as the previous PSAX logit) ...
        for row in (3, 4):
            Wf[row, 3] = 12.0 * _PSAX_MIX
            Wf[row, 4] = 12.0 * (1.0 - _PSAX_MIX)
        # ... split by the ring-vs-parallel-lines contrast
        Wf[3, 5] = 0.5 * _KAPPA
        Wf[3, 6] = -0.5 * _KAPPA
        Wf[4, 5] = -0.5 * _KAPPA
        Wf[4, 6] = 0.5 * _KAPPA
        model.fc.weight.copy_(Wf)
        model.fc.bias.copy_(bf)
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.440 (chance 0.200), accuracy 0.440
class            recall    clips you assigned to it
A2C               0.300                          49
A3C               0.317                          29
A4C               0.550                         104
PSAX Mitral       0.533                          76
PLAX Standard     0.500                          42
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        18             7            29             6             0
A3C                        16            19            22             2             1
A4C                        12             2            33            12             1
PSAX Mitral                 3             1            14            32            10
PLAX Standard               0             0             6            24            30
```

</details>

<details><summary>Code written: model.py</summary>

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

_G = 14                          # feature grid
_R = 56                          # working resolution (224 / 4)
_SCALES = [0.7, 0.85, 1.0, 1.2]  # depth scales (about the sector apex) for every template
_S = len(_SCALES)
_TILTS = [-15.0, 0.0, 15.0]      # tilt variants of the generic "parallel lines" template
_SHIFT = 1                       # +/- cells of shift tolerance in template matching
_APEX = (0.5, 0.05)              # assumed sector apex (x, y)
_PSAX_MIX = 0.12                 # parasternal group score = PLAX + mix * (PSAX - PLAX)
_KAPPA = 6.0                     # weight of the ring-vs-lines contrast (PSAX vs PLAX)
_BIAS_A2C, _BIAS_A3C, _BIAS_A4C = 0.45, 0.0, -0.35


class EchoViewNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool_in = nn.AvgPool2d(4)                       # 224 -> 56 (speckle smoothing)
        self.temporal1 = nn.Conv2d(16, 33, 1)                # mean, +dev_t, -dev_t
        self.temporal2 = nn.Conv2d(33, 2, 1)                 # [mean image, motion map]
        self.edge = nn.Conv2d(2, 4, 9, padding=4, padding_mode='replicate')  # v/h edges, +/- polarity
        self.edge_mix = nn.Conv2d(4, 2, 1)                   # [vertical-edge, horizontal-edge] energy
        self.pool_feat = nn.AvgPool2d(4)                     # 56 -> 14
        self.norm_i = nn.GroupNorm(1, 1)
        self.norm_m = nn.GroupNorm(1, 1)
        self.norm_e = nn.GroupNorm(1, 2)
        n_ch = 5 * _S + _S + len(_TILTS) * _S
        self.match = nn.Conv2d(4, n_ch, _G, padding=_SHIFT)  # template matching with shifts
        self.shift_pool = nn.AdaptiveMaxPool2d(1)            # best shift
        self.scale_pool = nn.MaxPool1d(_S)                   # best scale (class templates)
        self.ring_pool = nn.MaxPool1d(_S)                    # best scale (generic ring)
        self.lines_pool = nn.MaxPool1d(len(_TILTS) * _S)     # best scale/tilt (generic lines)
        self.fc = nn.Linear(7, 5)                            # hierarchical class read-out

    def forward(self, x):
        x = self.pool_in(x)
        h = F.relu(self.temporal1(x))
        h = self.temporal2(h)                                # (B,2,56,56)
        e = F.relu(self.edge(h))
        e = self.edge_mix(e)                                 # (B,2,56,56)
        f_i = self.norm_i(self.pool_feat(h[:, 0:1]))
        f_m = self.norm_m(self.pool_feat(h[:, 1:2]))
        f_e = self.norm_e(self.pool_feat(e))
        f = torch.cat([f_i, f_m, f_e], dim=1)                # (B,4,14,14)
        s = self.shift_pool(self.match(f)).flatten(1)        # (B, n_ch)
        base = self.scale_pool(s[:, :5 * _S].unsqueeze(1)).squeeze(1)           # (B,5)
        ring = self.ring_pool(s[:, 5 * _S:6 * _S].unsqueeze(1)).squeeze(1)      # (B,1)
        lines = self.lines_pool(s[:, 6 * _S:].unsqueeze(1)).squeeze(1)          # (B,1)
        z = torch.cat([base, ring, lines], dim=1)            # (B,7)
        return self.fc(z)


def build_model() -> nn.Module:
    return EchoViewNet()


# ----------------------------------------------------------------------------
# helpers to render anatomical templates
# ----------------------------------------------------------------------------
def _grid():
    c = (torch.arange(_R, dtype=torch.float32) + 0.5) / _R
    Y, X = torch.meshgrid(c, c, indexing='ij')
    return X, Y


def _blob(X, Y, cx, cy, s_long, s_short, alpha, sc=1.0):
    # gaussian blob; geometry scaled by `sc` about the sector apex
    cx = _APEX[0] + sc * (cx - _APEX[0])
    cy = _APEX[1] + sc * (cy - _APEX[1])
    s_long = s_long * sc
    s_short = s_short * sc
    a = math.radians(alpha)
    dx, dy = X - cx, Y - cy
    u = dx * math.cos(a) + dy * math.sin(a)
    v = -dx * math.sin(a) + dy * math.cos(a)
    return torch.exp(-(u * u) / (2 * s_long ** 2) - (v * v) / (2 * s_short ** 2))


def _pool(t):
    if t.dim() == 2:
        return F.avg_pool2d(t[None, None], _R // _G)[0, 0]
    return F.avg_pool2d(t[None], _R // _G)[0]


def _ring_strokes():
    ring = []
    for i in range(12):
        phi = math.radians(30 * i)
        ring.append((0.50 + 0.19 * math.cos(phi), 0.48 + 0.19 * math.sin(phi),
                     0.05, 0.03, 30 * i + 90, 1.0 + 0.3 * math.sin(phi)))
    return ring


def _anatomy():
    # strokes (bright walls): (cx, cy, sigma_long, sigma_thick, line_angle_deg, weight)
    # cavities (dark):        (cx, cy, sigma_long, sigma_short, angle_deg, weight)
    # motion:                 (cx, cy, sx, sy, weight)
    # x: left->right, y: top->bottom, both in [0,1]; angle 0 = horizontal line, 90 = vertical.
    apex = (0.50, 0.13, 0.08, 0.03, 0, 0.5)

    a2c = dict(
        strokes=[
            (0.37, 0.38, 0.15, 0.03, 105, 1.0),   # inferior wall
            (0.63, 0.38, 0.15, 0.03, 75, 1.0),    # anterior wall
            (0.50, 0.59, 0.09, 0.025, 0, 0.5),    # mitral annulus / leaflets
            (0.36, 0.74, 0.07, 0.02, 90, 0.3),    # LA walls
            (0.64, 0.74, 0.07, 0.02, 90, 0.3),
            (0.50, 0.87, 0.08, 0.02, 0, 0.3),     # LA roof
            apex,
        ],
        cavities=[
            (0.50, 0.36, 0.14, 0.075, 90, 1.0),   # LV
            (0.50, 0.74, 0.08, 0.075, 0, 0.9),    # LA
        ],
        motion=[(0.50, 0.57, 0.08, 0.05, 1.0)],
        prior=(0.15, -0.15),
    )

    a3c = dict(
        strokes=[
            (0.36, 0.38, 0.15, 0.03, 105, 1.0),   # inferolateral wall
            (0.62, 0.34, 0.13, 0.03, 75, 1.0),    # anteroseptum
            (0.70, 0.62, 0.07, 0.02, 70, 0.6),    # anterior aortic wall
            (0.58, 0.63, 0.06, 0.02, 70, 0.7),    # aorto-mitral curtain / posterior aortic wall
            (0.44, 0.59, 0.07, 0.025, 10, 0.5),   # mitral valve
            apex,
        ],
        cavities=[
            (0.49, 0.35, 0.14, 0.07, 90, 1.0),    # LV
            (0.45, 0.75, 0.08, 0.075, 0, 0.9),    # LA
            (0.64, 0.63, 0.06, 0.025, 70, 0.6),   # aortic root lumen
        ],
        motion=[(0.45, 0.57, 0.07, 0.05, 1.0), (0.61, 0.57, 0.05, 0.04, 0.7)],
        prior=(0.15, -0.15),
    )

    a4c = dict(
        strokes=[
            (0.50, 0.38, 0.16, 0.03, 90, 1.0),    # interventricular septum
            (0.50, 0.72, 0.08, 0.02, 90, 0.4),    # interatrial septum
            (0.71, 0.40, 0.15, 0.03, 70, 0.7),    # LV lateral wall
            (0.31, 0.40, 0.15, 0.03, 110, 0.6),   # RV free wall
            (0.61, 0.57, 0.06, 0.025, 0, 0.5),    # mitral
            (0.39, 0.58, 0.06, 0.025, 0, 0.5),    # tricuspid
            apex,
        ],
        cavities=[
            (0.61, 0.36, 0.13, 0.05, 90, 1.0),    # LV
            (0.40, 0.40, 0.11, 0.045, 90, 0.9),   # RV
            (0.61, 0.73, 0.08, 0.065, 90, 0.9),   # LA
            (0.39, 0.73, 0.08, 0.065, 90, 0.9),   # RA
        ],
        motion=[(0.61, 0.55, 0.07, 0.05, 1.0), (0.39, 0.56, 0.07, 0.05, 0.8)],
        prior=(0.15, -0.15),
    )

    psax = dict(
        strokes=_ring_strokes() + [(0.50, 0.50, 0.07, 0.025, 0, 0.5)],   # LV ring + fish-mouth leaflets
        cavities=[
            (0.50, 0.48, 0.11, 0.11, 0, 0.8),     # LV cavity
            (0.26, 0.40, 0.09, 0.035, 110, 0.6),  # RV crescent
        ],
        motion=[(0.50, 0.50, 0.09, 0.07, 1.0)],
        prior=(0.0, 0.0),
    )

    plax = dict(
        strokes=[
            (0.50, 0.14, 0.18, 0.03, 0, 0.6),     # chest wall / RV anterior wall
            (0.38, 0.36, 0.13, 0.03, 0, 1.0),     # septum
            (0.68, 0.33, 0.08, 0.02, 0, 0.6),     # anterior aortic wall
            (0.66, 0.47, 0.08, 0.02, 0, 0.6),     # posterior aortic wall / anterior mitral leaflet
            (0.42, 0.68, 0.18, 0.035, 0, 1.2),    # posterior wall + pericardium
            (0.72, 0.70, 0.08, 0.025, 0, 0.5),    # LA posterior wall
        ],
        cavities=[
            (0.50, 0.24, 0.13, 0.04, 0, 0.7),     # RVOT
            (0.36, 0.52, 0.13, 0.07, 0, 1.0),     # LV
            (0.68, 0.40, 0.07, 0.035, 0, 0.7),    # aortic root
            (0.70, 0.59, 0.08, 0.055, 0, 0.9),    # LA
        ],
        motion=[(0.52, 0.53, 0.07, 0.06, 1.0), (0.64, 0.40, 0.05, 0.04, 0.6)],
        prior=(-0.35, 0.35),
    )
    # class order: 0 A2C, 1 A3C, 2 A4C, 3 PSAX Mitral, 4 PLAX
    return [a2c, a3c, a4c, psax, plax]


def _generic_ring():
    # closed bright ring around a round dark cavity (short-axis signature)
    return dict(
        strokes=_ring_strokes(),
        cavities=[(0.50, 0.48, 0.11, 0.11, 0, 0.8)],
        motion=[],
        prior=(0.0, 0.0),
    )


def _generic_lines(tilt):
    # two long parallel bright lines around an elongated dark cavity (long-axis signature)
    t = math.radians(tilt)
    cx, cy, d = 0.50, 0.48, 0.17
    top = (cx + d * math.sin(t), cy - d * math.cos(t))
    bot = (cx - d * math.sin(t), cy + d * math.cos(t))
    return dict(
        strokes=[
            (top[0], top[1], 0.20, 0.03, tilt, 0.8),
            (bot[0], bot[1], 0.20, 0.03, tilt, 1.3),
        ],
        cavities=[(cx, cy, 0.20, 0.08, tilt, 0.8)],
        motion=[],
        prior=(0.0, 0.0),
    )


def _render_class(spec, X, Y, sc):
    I = torch.zeros(_R, _R)
    M = torch.zeros(_R, _R)
    O = torch.zeros(2, _R, _R)            # [vertical-edge energy, horizontal-edge energy]
    for (cx, cy, L, th, al, w) in spec['strokes']:
        I += w * _blob(X, Y, cx, cy, L, th, al, sc)
        b = _blob(X, Y, cx, cy, L, th * 1.6, al, sc)
        a = math.radians(al)
        O[0] += w * (math.sin(a) ** 2) * b
        O[1] += w * (math.cos(a) ** 2) * b
    for (cx, cy, L, s, al, w) in spec['cavities']:
        I -= w * _blob(X, Y, cx, cy, L, s, al, sc)
    for (cx, cy, sx, sy, w) in spec['motion']:
        M += w * _blob(X, Y, cx, cy, sx, sy, 0, sc)
    env = _blob(X, Y, 0.5, 0.5, 0.25, 0.25, 0, sc)
    pv, ph = spec['prior']
    O[0] += pv * env
    O[1] += ph * env

    I, M, O = _pool(I), _pool(M), _pool(O)
    env14 = _pool(env)
    # balance (zero net sum, local support) and normalise
    I = I - env14 * (I.sum() / env14.sum())
    M = M - env14 * (M.sum() / env14.sum())
    env2 = env14[None].repeat(2, 1, 1)
    O = O - env2 * (O.sum() / env2.sum())
    I = I / (I.norm() + 1e-8)
    M = M / (M.norm() + 1e-8)
    O = O / (O.norm() + 1e-8)
    return I, M, O


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()

        # ---- temporal layer: mean and +/- deviations from the mean ----
        w1 = torch.zeros(33, 16, 1, 1)
        w1[0, :, 0, 0] = 1.0 / 16.0
        for t in range(16):
            dev = torch.full((16,), -1.0 / 16.0)
            dev[t] += 1.0
            w1[1 + t, :, 0, 0] = dev
            w1[17 + t, :, 0, 0] = -dev
        model.temporal1.weight.copy_(w1)

        w2 = torch.zeros(2, 33, 1, 1)
        w2[0, 0, 0, 0] = 1.0                 # temporal mean image
        w2[1, 1:, 0, 0] = 1.0 / 16.0         # mean absolute temporal deviation (motion)
        model.temporal2.weight.copy_(w2)

        # ---- oriented edge filters (elongated derivative of Gaussian) ----
        r = torch.arange(-4, 5, dtype=torch.float32)
        KY, KX = torch.meshgrid(r, r, indexing='ij')
        we = torch.zeros(4, 2, 9, 9)
        for k, deg in enumerate((0.0, 90.0)):          # x-gradient (vertical edges), y-gradient (horizontal edges)
            th = math.radians(deg)
            u = KX * math.cos(th) + KY * math.sin(th)
            v = -KX * math.sin(th) + KY * math.cos(th)
            ker = u * torch.exp(-(u * u) / (2 * 1.3 ** 2) - (v * v) / (2 * 2.5 ** 2))
            ker = ker / ker.abs().sum()
            we[2 * k, 0] = ker
            we[2 * k + 1, 0] = -ker
        model.edge.weight.copy_(we)

        wm = torch.zeros(2, 4, 1, 1)
        for k in range(2):
            wm[k, 2 * k, 0, 0] = 1.0
            wm[k, 2 * k + 1, 0, 0] = 1.0
        model.edge_mix.weight.copy_(wm)

        # ---- normalisation layers: identity affine ----
        for n in (model.norm_i, model.norm_m, model.norm_e):
            n.weight.fill_(1.0)
            n.bias.zero_()

        # ---- template matching bank ----
        X, Y = _grid()
        g_int, g_mot, g_edge = 1.0, 0.35, 1.0
        n1 = float(_G)                       # norm of a normalised single-channel map
        n2 = float(_G) * math.sqrt(2.0)      # norm of the normalised 2-channel edge block
        n_ch = 5 * _S + _S + len(_TILTS) * _S
        Wm = torch.zeros(n_ch, 4, _G, _G)

        def put(idx, spec, sc):
            I, M, O = _render_class(spec, X, Y, sc)
            Wm[idx, 0] = (g_int / n1) * I
            Wm[idx, 1] = (g_mot / n1) * M
            Wm[idx, 2] = (g_edge / n2) * O[0]
            Wm[idx, 3] = (g_edge / n2) * O[1]

        # detailed class templates: 5 classes x S scales
        for c, spec in enumerate(_anatomy()):
            for si, sc in enumerate(_SCALES):
                put(c * _S + si, spec, sc)
        # generic ring: S scales
        ring_spec = _generic_ring()
        for si, sc in enumerate(_SCALES):
            put(5 * _S + si, ring_spec, sc)
        # generic parallel lines: tilts x S scales
        for ti, tilt in enumerate(_TILTS):
            spec = _generic_lines(tilt)
            for si, sc in enumerate(_SCALES):
                put(6 * _S + ti * _S + si, spec, sc)

        model.match.weight.copy_(Wm)
        model.match.bias.zero_()

        # ---- hierarchical read-out ----
        # inputs: [A2C, A3C, A4C, PSAX, PLAX, ring, lines] best-match scores
        Wf = torch.zeros(5, 7)
        bf = torch.zeros(5)
        for k in range(3):
            Wf[k, k] = 12.0
        bf[0], bf[1], bf[2] = _BIAS_A2C, _BIAS_A3C, _BIAS_A4C
        # shared parasternal group score (same as the previous PSAX logit) ...
        for row in (3, 4):
            Wf[row, 3] = 12.0 * _PSAX_MIX
            Wf[row, 4] = 12.0 * (1.0 - _PSAX_MIX)
        # ... split by the ring-vs-parallel-lines contrast
        Wf[3, 5] = 0.5 * _KAPPA
        Wf[3, 6] = -0.5 * _KAPPA
        Wf[4, 5] = -0.5 * _KAPPA
        Wf[4, 6] = 0.5 * _KAPPA
        model.fc.weight.copy_(Wf)
        model.fc.bias.copy_(bf)
```

</details>

## Round 4

<details><summary>Prompt</summary>

Results of round 3 (you have 2 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `views`: balanced accuracy 0.440 (chance 0.200), accuracy 0.440
class            recall    clips you assigned to it
A2C               0.300                          49
A3C               0.317                          29
A4C               0.550                         104
PSAX Mitral       0.533                          76
PLAX Standard     0.500                          42
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        18             7            29             6             0
A3C                        16            19            22             2             1
A4C                        12             2            33            12             1
PSAX Mitral                 3             1            14            32            10
PLAX Standard               0             0             6            24            30

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

**What changed.** Round 3 reached 0.44. The remaining errors are mostly inside the apical group (A4C still over-predicted, 104 clips) and PLAX clips that look ring-like (24 of 60 go to PSAX). This revision keeps the round-3 network and makes three changes:

- **Apical biases re-tuned:** from the round-2 to round-3 shifts I estimated the logit scale of the apical score differences, which gives A4C −0.70 (was −0.35) and A2C +0.40 (was +0.45). On its own this should be worth only a point or so.
- **New motion cue for A4C (experimental):** a pair of motion-only templates compares a wide moving band at valve level (two AV valves side by side) with a narrow band with quiet flanks (one valve). The contrast is added to A4C and subtracted from A2C/A3C at moderate weight. It is unverified whether the motion maps actually look like this; if it hurts, I will remove it next round.
- **More tilts for the PLAX lines template:** ±30° added to ±15° and 0°, since the long-axis lines are often tilted.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

_G = 14                          # feature grid
_R = 56                          # working resolution (224 / 4)
_SCALES = [0.7, 0.85, 1.0, 1.2]  # depth scales (about the sector apex) for every template
_S = len(_SCALES)
_TILTS = [-30.0, -15.0, 0.0, 15.0, 30.0]   # tilt variants of the generic "parallel lines" template
_MSCALES = [0.85, 1.0, 1.2]      # scales of the motion-band templates
_SHIFT = 1                       # +/- cells of shift tolerance in template matching
_APEX = (0.5, 0.05)              # assumed sector apex (x, y)
_PSAX_MIX = 0.12                 # parasternal group score = PLAX + mix * (PSAX - PLAX)
_KAPPA = 6.0                     # weight of the ring-vs-lines contrast (PSAX vs PLAX)
_KAPPA_M = 6.0                   # weight of the wide-vs-narrow valve-motion contrast (A4C vs A2C/A3C)
_BIAS_A2C, _BIAS_A3C, _BIAS_A4C = 0.40, 0.0, -0.70


class EchoViewNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool_in = nn.AvgPool2d(4)                       # 224 -> 56 (speckle smoothing)
        self.temporal1 = nn.Conv2d(16, 33, 1)                # mean, +dev_t, -dev_t
        self.temporal2 = nn.Conv2d(33, 2, 1)                 # [mean image, motion map]
        self.edge = nn.Conv2d(2, 4, 9, padding=4, padding_mode='replicate')  # v/h edges, +/- polarity
        self.edge_mix = nn.Conv2d(4, 2, 1)                   # [vertical-edge, horizontal-edge] energy
        self.pool_feat = nn.AvgPool2d(4)                     # 56 -> 14
        self.norm_i = nn.GroupNorm(1, 1)
        self.norm_m = nn.GroupNorm(1, 1)
        self.norm_e = nn.GroupNorm(1, 2)
        n_ch = 5 * _S + _S + len(_TILTS) * _S
        self.match = nn.Conv2d(4, n_ch, _G, padding=_SHIFT)  # template matching with shifts
        self.match_m = nn.Conv2d(1, 2 * len(_MSCALES), _G, padding=(2, 1))   # motion-band templates
        self.shift_pool = nn.AdaptiveMaxPool2d(1)            # best shift
        self.scale_pool = nn.MaxPool1d(_S)                   # best scale (class templates)
        self.ring_pool = nn.MaxPool1d(_S)                    # best scale (generic ring)
        self.lines_pool = nn.MaxPool1d(len(_TILTS) * _S)     # best scale/tilt (generic lines)
        self.m_pool = nn.MaxPool1d(len(_MSCALES))            # best scale (motion bands)
        self.fc = nn.Linear(9, 5)                            # hierarchical class read-out

    def forward(self, x):
        x = self.pool_in(x)
        h = F.relu(self.temporal1(x))
        h = self.temporal2(h)                                # (B,2,56,56)
        e = F.relu(self.edge(h))
        e = self.edge_mix(e)                                 # (B,2,56,56)
        f_i = self.norm_i(self.pool_feat(h[:, 0:1]))
        f_m = self.norm_m(self.pool_feat(h[:, 1:2]))
        f_e = self.norm_e(self.pool_feat(e))
        f = torch.cat([f_i, f_m, f_e], dim=1)                # (B,4,14,14)
        s = self.shift_pool(self.match(f)).flatten(1)        # (B, n_ch)
        base = self.scale_pool(s[:, :5 * _S].unsqueeze(1)).squeeze(1)           # (B,5)
        ring = self.ring_pool(s[:, 5 * _S:6 * _S].unsqueeze(1)).squeeze(1)      # (B,1)
        lines = self.lines_pool(s[:, 6 * _S:].unsqueeze(1)).squeeze(1)          # (B,1)
        mm = self.shift_pool(self.match_m(f_m)).flatten(1)   # (B, 2*len(_MSCALES))
        mm = self.m_pool(mm.unsqueeze(1)).squeeze(1)         # (B,2) [wide, narrow]
        z = torch.cat([base, ring, lines, mm], dim=1)        # (B,9)
        return self.fc(z)


def build_model() -> nn.Module:
    return EchoViewNet()


# ----------------------------------------------------------------------------
# helpers to render anatomical templates
# ----------------------------------------------------------------------------
def _grid():
    c = (torch.arange(_R, dtype=torch.float32) + 0.5) / _R
    Y, X = torch.meshgrid(c, c, indexing='ij')
    return X, Y


def _blob(X, Y, cx, cy, s_long, s_short, alpha, sc=1.0):
    # gaussian blob; geometry scaled by `sc` about the sector apex
    cx = _APEX[0] + sc * (cx - _APEX[0])
    cy = _APEX[1] + sc * (cy - _APEX[1])
    s_long = s_long * sc
    s_short = s_short * sc
    a = math.radians(alpha)
    dx, dy = X - cx, Y - cy
    u = dx * math.cos(a) + dy * math.sin(a)
    v = -dx * math.sin(a) + dy * math.cos(a)
    return torch.exp(-(u * u) / (2 * s_long ** 2) - (v * v) / (2 * s_short ** 2))


def _pool(t):
    if t.dim() == 2:
        return F.avg_pool2d(t[None, None], _R // _G)[0, 0]
    return F.avg_pool2d(t[None], _R // _G)[0]


def _ring_strokes():
    ring = []
    for i in range(12):
        phi = math.radians(30 * i)
        ring.append((0.50 + 0.19 * math.cos(phi), 0.48 + 0.19 * math.sin(phi),
                     0.05, 0.03, 30 * i + 90, 1.0 + 0.3 * math.sin(phi)))
    return ring


def _anatomy():
    # strokes (bright walls): (cx, cy, sigma_long, sigma_thick, line_angle_deg, weight)
    # cavities (dark):        (cx, cy, sigma_long, sigma_short, angle_deg, weight)
    # motion:                 (cx, cy, sx, sy, weight)
    # x: left->right, y: top->bottom, both in [0,1]; angle 0 = horizontal line, 90 = vertical.
    apex = (0.50, 0.13, 0.08, 0.03, 0, 0.5)

    a2c = dict(
        strokes=[
            (0.37, 0.38, 0.15, 0.03, 105, 1.0),   # inferior wall
            (0.63, 0.38, 0.15, 0.03, 75, 1.0),    # anterior wall
            (0.50, 0.59, 0.09, 0.025, 0, 0.5),    # mitral annulus / leaflets
            (0.36, 0.74, 0.07, 0.02, 90, 0.3),    # LA walls
            (0.64, 0.74, 0.07, 0.02, 90, 0.3),
            (0.50, 0.87, 0.08, 0.02, 0, 0.3),     # LA roof
            apex,
        ],
        cavities=[
            (0.50, 0.36, 0.14, 0.075, 90, 1.0),   # LV
            (0.50, 0.74, 0.08, 0.075, 0, 0.9),    # LA
        ],
        motion=[(0.50, 0.57, 0.08, 0.05, 1.0)],
        prior=(0.15, -0.15),
    )

    a3c = dict(
        strokes=[
            (0.36, 0.38, 0.15, 0.03, 105, 1.0),   # inferolateral wall
            (0.62, 0.34, 0.13, 0.03, 75, 1.0),    # anteroseptum
            (0.70, 0.62, 0.07, 0.02, 70, 0.6),    # anterior aortic wall
            (0.58, 0.63, 0.06, 0.02, 70, 0.7),    # aorto-mitral curtain / posterior aortic wall
            (0.44, 0.59, 0.07, 0.025, 10, 0.5),   # mitral valve
            apex,
        ],
        cavities=[
            (0.49, 0.35, 0.14, 0.07, 90, 1.0),    # LV
            (0.45, 0.75, 0.08, 0.075, 0, 0.9),    # LA
            (0.64, 0.63, 0.06, 0.025, 70, 0.6),   # aortic root lumen
        ],
        motion=[(0.45, 0.57, 0.07, 0.05, 1.0), (0.61, 0.57, 0.05, 0.04, 0.7)],
        prior=(0.15, -0.15),
    )

    a4c = dict(
        strokes=[
            (0.50, 0.38, 0.16, 0.03, 90, 1.0),    # interventricular septum
            (0.50, 0.72, 0.08, 0.02, 90, 0.4),    # interatrial septum
            (0.71, 0.40, 0.15, 0.03, 70, 0.7),    # LV lateral wall
            (0.31, 0.40, 0.15, 0.03, 110, 0.6),   # RV free wall
            (0.61, 0.57, 0.06, 0.025, 0, 0.5),    # mitral
            (0.39, 0.58, 0.06, 0.025, 0, 0.5),    # tricuspid
            apex,
        ],
        cavities=[
            (0.61, 0.36, 0.13, 0.05, 90, 1.0),    # LV
            (0.40, 0.40, 0.11, 0.045, 90, 0.9),   # RV
            (0.61, 0.73, 0.08, 0.065, 90, 0.9),   # LA
            (0.39, 0.73, 0.08, 0.065, 90, 0.9),   # RA
        ],
        motion=[(0.61, 0.55, 0.07, 0.05, 1.0), (0.39, 0.56, 0.07, 0.05, 0.8)],
        prior=(0.15, -0.15),
    )

    psax = dict(
        strokes=_ring_strokes() + [(0.50, 0.50, 0.07, 0.025, 0, 0.5)],   # LV ring + fish-mouth leaflets
        cavities=[
            (0.50, 0.48, 0.11, 0.11, 0, 0.8),     # LV cavity
            (0.26, 0.40, 0.09, 0.035, 110, 0.6),  # RV crescent
        ],
        motion=[(0.50, 0.50, 0.09, 0.07, 1.0)],
        prior=(0.0, 0.0),
    )

    plax = dict(
        strokes=[
            (0.50, 0.14, 0.18, 0.03, 0, 0.6),     # chest wall / RV anterior wall
            (0.38, 0.36, 0.13, 0.03, 0, 1.0),     # septum
            (0.68, 0.33, 0.08, 0.02, 0, 0.6),     # anterior aortic wall
            (0.66, 0.47, 0.08, 0.02, 0, 0.6),     # posterior aortic wall / anterior mitral leaflet
            (0.42, 0.68, 0.18, 0.035, 0, 1.2),    # posterior wall + pericardium
            (0.72, 0.70, 0.08, 0.025, 0, 0.5),    # LA posterior wall
        ],
        cavities=[
            (0.50, 0.24, 0.13, 0.04, 0, 0.7),     # RVOT
            (0.36, 0.52, 0.13, 0.07, 0, 1.0),     # LV
            (0.68, 0.40, 0.07, 0.035, 0, 0.7),    # aortic root
            (0.70, 0.59, 0.08, 0.055, 0, 0.9),    # LA
        ],
        motion=[(0.52, 0.53, 0.07, 0.06, 1.0), (0.64, 0.40, 0.05, 0.04, 0.6)],
        prior=(-0.35, 0.35),
    )
    # class order: 0 A2C, 1 A3C, 2 A4C, 3 PSAX Mitral, 4 PLAX
    return [a2c, a3c, a4c, psax, plax]


def _generic_ring():
    # closed bright ring around a round dark cavity (short-axis signature)
    return dict(
        strokes=_ring_strokes(),
        cavities=[(0.50, 0.48, 0.11, 0.11, 0, 0.8)],
        motion=[],
        prior=(0.0, 0.0),
    )


def _generic_lines(tilt):
    # two long parallel bright lines around an elongated dark cavity (long-axis signature)
    t = math.radians(tilt)
    cx, cy, d = 0.50, 0.48, 0.17
    top = (cx + d * math.sin(t), cy - d * math.cos(t))
    bot = (cx - d * math.sin(t), cy + d * math.cos(t))
    return dict(
        strokes=[
            (top[0], top[1], 0.20, 0.03, tilt, 0.8),
            (bot[0], bot[1], 0.20, 0.03, tilt, 1.3),
        ],
        cavities=[(cx, cy, 0.20, 0.08, tilt, 0.8)],
        motion=[],
        prior=(0.0, 0.0),
    )


def _render_class(spec, X, Y, sc):
    I = torch.zeros(_R, _R)
    M = torch.zeros(_R, _R)
    O = torch.zeros(2, _R, _R)            # [vertical-edge energy, horizontal-edge energy]
    for (cx, cy, L, th, al, w) in spec['strokes']:
        I += w * _blob(X, Y, cx, cy, L, th, al, sc)
        b = _blob(X, Y, cx, cy, L, th * 1.6, al, sc)
        a = math.radians(al)
        O[0] += w * (math.sin(a) ** 2) * b
        O[1] += w * (math.cos(a) ** 2) * b
    for (cx, cy, L, s, al, w) in spec['cavities']:
        I -= w * _blob(X, Y, cx, cy, L, s, al, sc)
    for (cx, cy, sx, sy, w) in spec['motion']:
        M += w * _blob(X, Y, cx, cy, sx, sy, 0, sc)
    env = _blob(X, Y, 0.5, 0.5, 0.25, 0.25, 0, sc)
    pv, ph = spec['prior']
    O[0] += pv * env
    O[1] += ph * env

    I, M, O = _pool(I), _pool(M), _pool(O)
    env14 = _pool(env)
    # balance (zero net sum, local support) and normalise
    I = I - env14 * (I.sum() / env14.sum())
    M = M - env14 * (M.sum() / env14.sum())
    env2 = env14[None].repeat(2, 1, 1)
    O = O - env2 * (O.sum() / env2.sum())
    I = I / (I.norm() + 1e-8)
    M = M / (M.norm() + 1e-8)
    O = O / (O.norm() + 1e-8)
    return I, M, O


def _motion_band(X, Y, kind, sc):
    # horizontal band of motion at atrio-ventricular valve level.
    # 'wide'  : one long band (two AV valves side by side -> four-chamber view)
    # 'narrow': compact band with quiet flanks (single valve -> two/three-chamber view)
    cx = 0.5
    cy = _APEX[1] + sc * (0.57 - _APEX[1])
    sy = 0.05 * sc
    gy = torch.exp(-((Y - cy) ** 2) / (2 * sy ** 2))

    def gx(c, s):
        return torch.exp(-((X - c) ** 2) / (2 * (s * sc) ** 2))

    if kind == 'wide':
        prof = gx(cx, 0.20)
    else:
        prof = gx(cx, 0.085) - 0.5 * gx(cx - 0.24 * sc, 0.07) - 0.5 * gx(cx + 0.24 * sc, 0.07)
    T = _pool(gy * prof)
    strip = _pool(gy)
    T = T - strip * (T.sum() / strip.sum())      # zero net sum inside the strip
    T = T / (T.norm() + 1e-8)
    return T


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()

        # ---- temporal layer: mean and +/- deviations from the mean ----
        w1 = torch.zeros(33, 16, 1, 1)
        w1[0, :, 0, 0] = 1.0 / 16.0
        for t in range(16):
            dev = torch.full((16,), -1.0 / 16.0)
            dev[t] += 1.0
            w1[1 + t, :, 0, 0] = dev
            w1[17 + t, :, 0, 0] = -dev
        model.temporal1.weight.copy_(w1)

        w2 = torch.zeros(2, 33, 1, 1)
        w2[0, 0, 0, 0] = 1.0                 # temporal mean image
        w2[1, 1:, 0, 0] = 1.0 / 16.0         # mean absolute temporal deviation (motion)
        model.temporal2.weight.copy_(w2)

        # ---- oriented edge filters (elongated derivative of Gaussian) ----
        r = torch.arange(-4, 5, dtype=torch.float32)
        KY, KX = torch.meshgrid(r, r, indexing='ij')
        we = torch.zeros(4, 2, 9, 9)
        for k, deg in enumerate((0.0, 90.0)):          # x-gradient (vertical edges), y-gradient (horizontal edges)
            th = math.radians(deg)
            u = KX * math.cos(th) + KY * math.sin(th)
            v = -KX * math.sin(th) + KY * math.cos(th)
            ker = u * torch.exp(-(u * u) / (2 * 1.3 ** 2) - (v * v) / (2 * 2.5 ** 2))
            ker = ker / ker.abs().sum()
            we[2 * k, 0] = ker
            we[2 * k + 1, 0] = -ker
        model.edge.weight.copy_(we)

        wm = torch.zeros(2, 4, 1, 1)
        for k in range(2):
            wm[k, 2 * k, 0, 0] = 1.0
            wm[k, 2 * k + 1, 0, 0] = 1.0
        model.edge_mix.weight.copy_(wm)

        # ---- normalisation layers: identity affine ----
        for n in (model.norm_i, model.norm_m, model.norm_e):
            n.weight.fill_(1.0)
            n.bias.zero_()

        # ---- template matching bank ----
        X, Y = _grid()
        g_int, g_mot, g_edge = 1.0, 0.35, 1.0
        n1 = float(_G)                       # norm of a normalised single-channel map
        n2 = float(_G) * math.sqrt(2.0)      # norm of the normalised 2-channel edge block
        n_ch = 5 * _S + _S + len(_TILTS) * _S
        Wm = torch.zeros(n_ch, 4, _G, _G)

        def put(idx, spec, sc):
            I, M, O = _render_class(spec, X, Y, sc)
            Wm[idx, 0] = (g_int / n1) * I
            Wm[idx, 1] = (g_mot / n1) * M
            Wm[idx, 2] = (g_edge / n2) * O[0]
            Wm[idx, 3] = (g_edge / n2) * O[1]

        # detailed class templates: 5 classes x S scales
        for c, spec in enumerate(_anatomy()):
            for si, sc in enumerate(_SCALES):
                put(c * _S + si, spec, sc)
        # generic ring: S scales
        ring_spec = _generic_ring()
        for si, sc in enumerate(_SCALES):
            put(5 * _S + si, ring_spec, sc)
        # generic parallel lines: tilts x S scales
        for ti, tilt in enumerate(_TILTS):
            spec = _generic_lines(tilt)
            for si, sc in enumerate(_SCALES):
                put(6 * _S + ti * _S + si, spec, sc)

        model.match.weight.copy_(Wm)
        model.match.bias.zero_()

        # ---- motion-band templates (on the normalised motion map only) ----
        nm = len(_MSCALES)
        Wmm = torch.zeros(2 * nm, 1, _G, _G)
        for si, sc in enumerate(_MSCALES):
            Wmm[si, 0] = _motion_band(X, Y, 'wide', sc) / n1
            Wmm[nm + si, 0] = _motion_band(X, Y, 'narrow', sc) / n1
        model.match_m.weight.copy_(Wmm)
        model.match_m.bias.zero_()

        # ---- hierarchical read-out ----
        # inputs: [A2C, A3C, A4C, PSAX, PLAX, ring, lines, motion_wide, motion_narrow]
        Wf = torch.zeros(5, 9)
        bf = torch.zeros(5)
        for k in range(3):
            Wf[k, k] = 12.0
        bf[0], bf[1], bf[2] = _BIAS_A2C, _BIAS_A3C, _BIAS_A4C
        # wide-vs-narrow valve-level motion: four-chamber vs two/three-chamber
        Wf[2, 7] = 2.0 * _KAPPA_M / 3.0
        Wf[2, 8] = -2.0 * _KAPPA_M / 3.0
        for k in (0, 1):
            Wf[k, 7] = -_KAPPA_M / 3.0
            Wf[k, 8] = _KAPPA_M / 3.0
        # shared parasternal group score ...
        for row in (3, 4):
            Wf[row, 3] = 12.0 * _PSAX_MIX
            Wf[row, 4] = 12.0 * (1.0 - _PSAX_MIX)
        # ... split by the ring-vs-parallel-lines contrast
        Wf[3, 5] = 0.5 * _KAPPA
        Wf[3, 6] = -0.5 * _KAPPA
        Wf[4, 5] = -0.5 * _KAPPA
        Wf[4, 6] = 0.5 * _KAPPA
        model.fc.weight.copy_(Wf)
        model.fc.bias.copy_(bf)
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.463 (chance 0.200), accuracy 0.463
class            recall    clips you assigned to it
A2C               0.383                          54
A3C               0.317                          34
A4C               0.500                          92
PSAX Mitral       0.533                          71
PLAX Standard     0.583                          49
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        23            10            22             4             1
A3C                        16            19            20             3             2
A4C                        12             4            30            13             1
PSAX Mitral                 3             1            14            32            10
PLAX Standard               0             0             6            19            35
```

</details>

<details><summary>Code written: model.py</summary>

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

_G = 14                          # feature grid
_R = 56                          # working resolution (224 / 4)
_SCALES = [0.7, 0.85, 1.0, 1.2]  # depth scales (about the sector apex) for every template
_S = len(_SCALES)
_TILTS = [-30.0, -15.0, 0.0, 15.0, 30.0]   # tilt variants of the generic "parallel lines" template
_MSCALES = [0.85, 1.0, 1.2]      # scales of the motion-band templates
_SHIFT = 1                       # +/- cells of shift tolerance in template matching
_APEX = (0.5, 0.05)              # assumed sector apex (x, y)
_PSAX_MIX = 0.12                 # parasternal group score = PLAX + mix * (PSAX - PLAX)
_KAPPA = 6.0                     # weight of the ring-vs-lines contrast (PSAX vs PLAX)
_KAPPA_M = 6.0                   # weight of the wide-vs-narrow valve-motion contrast (A4C vs A2C/A3C)
_BIAS_A2C, _BIAS_A3C, _BIAS_A4C = 0.40, 0.0, -0.70


class EchoViewNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool_in = nn.AvgPool2d(4)                       # 224 -> 56 (speckle smoothing)
        self.temporal1 = nn.Conv2d(16, 33, 1)                # mean, +dev_t, -dev_t
        self.temporal2 = nn.Conv2d(33, 2, 1)                 # [mean image, motion map]
        self.edge = nn.Conv2d(2, 4, 9, padding=4, padding_mode='replicate')  # v/h edges, +/- polarity
        self.edge_mix = nn.Conv2d(4, 2, 1)                   # [vertical-edge, horizontal-edge] energy
        self.pool_feat = nn.AvgPool2d(4)                     # 56 -> 14
        self.norm_i = nn.GroupNorm(1, 1)
        self.norm_m = nn.GroupNorm(1, 1)
        self.norm_e = nn.GroupNorm(1, 2)
        n_ch = 5 * _S + _S + len(_TILTS) * _S
        self.match = nn.Conv2d(4, n_ch, _G, padding=_SHIFT)  # template matching with shifts
        self.match_m = nn.Conv2d(1, 2 * len(_MSCALES), _G, padding=(2, 1))   # motion-band templates
        self.shift_pool = nn.AdaptiveMaxPool2d(1)            # best shift
        self.scale_pool = nn.MaxPool1d(_S)                   # best scale (class templates)
        self.ring_pool = nn.MaxPool1d(_S)                    # best scale (generic ring)
        self.lines_pool = nn.MaxPool1d(len(_TILTS) * _S)     # best scale/tilt (generic lines)
        self.m_pool = nn.MaxPool1d(len(_MSCALES))            # best scale (motion bands)
        self.fc = nn.Linear(9, 5)                            # hierarchical class read-out

    def forward(self, x):
        x = self.pool_in(x)
        h = F.relu(self.temporal1(x))
        h = self.temporal2(h)                                # (B,2,56,56)
        e = F.relu(self.edge(h))
        e = self.edge_mix(e)                                 # (B,2,56,56)
        f_i = self.norm_i(self.pool_feat(h[:, 0:1]))
        f_m = self.norm_m(self.pool_feat(h[:, 1:2]))
        f_e = self.norm_e(self.pool_feat(e))
        f = torch.cat([f_i, f_m, f_e], dim=1)                # (B,4,14,14)
        s = self.shift_pool(self.match(f)).flatten(1)        # (B, n_ch)
        base = self.scale_pool(s[:, :5 * _S].unsqueeze(1)).squeeze(1)           # (B,5)
        ring = self.ring_pool(s[:, 5 * _S:6 * _S].unsqueeze(1)).squeeze(1)      # (B,1)
        lines = self.lines_pool(s[:, 6 * _S:].unsqueeze(1)).squeeze(1)          # (B,1)
        mm = self.shift_pool(self.match_m(f_m)).flatten(1)   # (B, 2*len(_MSCALES))
        mm = self.m_pool(mm.unsqueeze(1)).squeeze(1)         # (B,2) [wide, narrow]
        z = torch.cat([base, ring, lines, mm], dim=1)        # (B,9)
        return self.fc(z)


def build_model() -> nn.Module:
    return EchoViewNet()


# ----------------------------------------------------------------------------
# helpers to render anatomical templates
# ----------------------------------------------------------------------------
def _grid():
    c = (torch.arange(_R, dtype=torch.float32) + 0.5) / _R
    Y, X = torch.meshgrid(c, c, indexing='ij')
    return X, Y


def _blob(X, Y, cx, cy, s_long, s_short, alpha, sc=1.0):
    # gaussian blob; geometry scaled by `sc` about the sector apex
    cx = _APEX[0] + sc * (cx - _APEX[0])
    cy = _APEX[1] + sc * (cy - _APEX[1])
    s_long = s_long * sc
    s_short = s_short * sc
    a = math.radians(alpha)
    dx, dy = X - cx, Y - cy
    u = dx * math.cos(a) + dy * math.sin(a)
    v = -dx * math.sin(a) + dy * math.cos(a)
    return torch.exp(-(u * u) / (2 * s_long ** 2) - (v * v) / (2 * s_short ** 2))


def _pool(t):
    if t.dim() == 2:
        return F.avg_pool2d(t[None, None], _R // _G)[0, 0]
    return F.avg_pool2d(t[None], _R // _G)[0]


def _ring_strokes():
    ring = []
    for i in range(12):
        phi = math.radians(30 * i)
        ring.append((0.50 + 0.19 * math.cos(phi), 0.48 + 0.19 * math.sin(phi),
                     0.05, 0.03, 30 * i + 90, 1.0 + 0.3 * math.sin(phi)))
    return ring


def _anatomy():
    # strokes (bright walls): (cx, cy, sigma_long, sigma_thick, line_angle_deg, weight)
    # cavities (dark):        (cx, cy, sigma_long, sigma_short, angle_deg, weight)
    # motion:                 (cx, cy, sx, sy, weight)
    # x: left->right, y: top->bottom, both in [0,1]; angle 0 = horizontal line, 90 = vertical.
    apex = (0.50, 0.13, 0.08, 0.03, 0, 0.5)

    a2c = dict(
        strokes=[
            (0.37, 0.38, 0.15, 0.03, 105, 1.0),   # inferior wall
            (0.63, 0.38, 0.15, 0.03, 75, 1.0),    # anterior wall
            (0.50, 0.59, 0.09, 0.025, 0, 0.5),    # mitral annulus / leaflets
            (0.36, 0.74, 0.07, 0.02, 90, 0.3),    # LA walls
            (0.64, 0.74, 0.07, 0.02, 90, 0.3),
            (0.50, 0.87, 0.08, 0.02, 0, 0.3),     # LA roof
            apex,
        ],
        cavities=[
            (0.50, 0.36, 0.14, 0.075, 90, 1.0),   # LV
            (0.50, 0.74, 0.08, 0.075, 0, 0.9),    # LA
        ],
        motion=[(0.50, 0.57, 0.08, 0.05, 1.0)],
        prior=(0.15, -0.15),
    )

    a3c = dict(
        strokes=[
            (0.36, 0.38, 0.15, 0.03, 105, 1.0),   # inferolateral wall
            (0.62, 0.34, 0.13, 0.03, 75, 1.0),    # anteroseptum
            (0.70, 0.62, 0.07, 0.02, 70, 0.6),    # anterior aortic wall
            (0.58, 0.63, 0.06, 0.02, 70, 0.7),    # aorto-mitral curtain / posterior aortic wall
            (0.44, 0.59, 0.07, 0.025, 10, 0.5),   # mitral valve
            apex,
        ],
        cavities=[
            (0.49, 0.35, 0.14, 0.07, 90, 1.0),    # LV
            (0.45, 0.75, 0.08, 0.075, 0, 0.9),    # LA
            (0.64, 0.63, 0.06, 0.025, 70, 0.6),   # aortic root lumen
        ],
        motion=[(0.45, 0.57, 0.07, 0.05, 1.0), (0.61, 0.57, 0.05, 0.04, 0.7)],
        prior=(0.15, -0.15),
    )

    a4c = dict(
        strokes=[
            (0.50, 0.38, 0.16, 0.03, 90, 1.0),    # interventricular septum
            (0.50, 0.72, 0.08, 0.02, 90, 0.4),    # interatrial septum
            (0.71, 0.40, 0.15, 0.03, 70, 0.7),    # LV lateral wall
            (0.31, 0.40, 0.15, 0.03, 110, 0.6),   # RV free wall
            (0.61, 0.57, 0.06, 0.025, 0, 0.5),    # mitral
            (0.39, 0.58, 0.06, 0.025, 0, 0.5),    # tricuspid
            apex,
        ],
        cavities=[
            (0.61, 0.36, 0.13, 0.05, 90, 1.0),    # LV
            (0.40, 0.40, 0.11, 0.045, 90, 0.9),   # RV
            (0.61, 0.73, 0.08, 0.065, 90, 0.9),   # LA
            (0.39, 0.73, 0.08, 0.065, 90, 0.9),   # RA
        ],
        motion=[(0.61, 0.55, 0.07, 0.05, 1.0), (0.39, 0.56, 0.07, 0.05, 0.8)],
        prior=(0.15, -0.15),
    )

    psax = dict(
        strokes=_ring_strokes() + [(0.50, 0.50, 0.07, 0.025, 0, 0.5)],   # LV ring + fish-mouth leaflets
        cavities=[
            (0.50, 0.48, 0.11, 0.11, 0, 0.8),     # LV cavity
            (0.26, 0.40, 0.09, 0.035, 110, 0.6),  # RV crescent
        ],
        motion=[(0.50, 0.50, 0.09, 0.07, 1.0)],
        prior=(0.0, 0.0),
    )

    plax = dict(
        strokes=[
            (0.50, 0.14, 0.18, 0.03, 0, 0.6),     # chest wall / RV anterior wall
            (0.38, 0.36, 0.13, 0.03, 0, 1.0),     # septum
            (0.68, 0.33, 0.08, 0.02, 0, 0.6),     # anterior aortic wall
            (0.66, 0.47, 0.08, 0.02, 0, 0.6),     # posterior aortic wall / anterior mitral leaflet
            (0.42, 0.68, 0.18, 0.035, 0, 1.2),    # posterior wall + pericardium
            (0.72, 0.70, 0.08, 0.025, 0, 0.5),    # LA posterior wall
        ],
        cavities=[
            (0.50, 0.24, 0.13, 0.04, 0, 0.7),     # RVOT
            (0.36, 0.52, 0.13, 0.07, 0, 1.0),     # LV
            (0.68, 0.40, 0.07, 0.035, 0, 0.7),    # aortic root
            (0.70, 0.59, 0.08, 0.055, 0, 0.9),    # LA
        ],
        motion=[(0.52, 0.53, 0.07, 0.06, 1.0), (0.64, 0.40, 0.05, 0.04, 0.6)],
        prior=(-0.35, 0.35),
    )
    # class order: 0 A2C, 1 A3C, 2 A4C, 3 PSAX Mitral, 4 PLAX
    return [a2c, a3c, a4c, psax, plax]


def _generic_ring():
    # closed bright ring around a round dark cavity (short-axis signature)
    return dict(
        strokes=_ring_strokes(),
        cavities=[(0.50, 0.48, 0.11, 0.11, 0, 0.8)],
        motion=[],
        prior=(0.0, 0.0),
    )


def _generic_lines(tilt):
    # two long parallel bright lines around an elongated dark cavity (long-axis signature)
    t = math.radians(tilt)
    cx, cy, d = 0.50, 0.48, 0.17
    top = (cx + d * math.sin(t), cy - d * math.cos(t))
    bot = (cx - d * math.sin(t), cy + d * math.cos(t))
    return dict(
        strokes=[
            (top[0], top[1], 0.20, 0.03, tilt, 0.8),
            (bot[0], bot[1], 0.20, 0.03, tilt, 1.3),
        ],
        cavities=[(cx, cy, 0.20, 0.08, tilt, 0.8)],
        motion=[],
        prior=(0.0, 0.0),
    )


def _render_class(spec, X, Y, sc):
    I = torch.zeros(_R, _R)
    M = torch.zeros(_R, _R)
    O = torch.zeros(2, _R, _R)            # [vertical-edge energy, horizontal-edge energy]
    for (cx, cy, L, th, al, w) in spec['strokes']:
        I += w * _blob(X, Y, cx, cy, L, th, al, sc)
        b = _blob(X, Y, cx, cy, L, th * 1.6, al, sc)
        a = math.radians(al)
        O[0] += w * (math.sin(a) ** 2) * b
        O[1] += w * (math.cos(a) ** 2) * b
    for (cx, cy, L, s, al, w) in spec['cavities']:
        I -= w * _blob(X, Y, cx, cy, L, s, al, sc)
    for (cx, cy, sx, sy, w) in spec['motion']:
        M += w * _blob(X, Y, cx, cy, sx, sy, 0, sc)
    env = _blob(X, Y, 0.5, 0.5, 0.25, 0.25, 0, sc)
    pv, ph = spec['prior']
    O[0] += pv * env
    O[1] += ph * env

    I, M, O = _pool(I), _pool(M), _pool(O)
    env14 = _pool(env)
    # balance (zero net sum, local support) and normalise
    I = I - env14 * (I.sum() / env14.sum())
    M = M - env14 * (M.sum() / env14.sum())
    env2 = env14[None].repeat(2, 1, 1)
    O = O - env2 * (O.sum() / env2.sum())
    I = I / (I.norm() + 1e-8)
    M = M / (M.norm() + 1e-8)
    O = O / (O.norm() + 1e-8)
    return I, M, O


def _motion_band(X, Y, kind, sc):
    # horizontal band of motion at atrio-ventricular valve level.
    # 'wide'  : one long band (two AV valves side by side -> four-chamber view)
    # 'narrow': compact band with quiet flanks (single valve -> two/three-chamber view)
    cx = 0.5
    cy = _APEX[1] + sc * (0.57 - _APEX[1])
    sy = 0.05 * sc
    gy = torch.exp(-((Y - cy) ** 2) / (2 * sy ** 2))

    def gx(c, s):
        return torch.exp(-((X - c) ** 2) / (2 * (s * sc) ** 2))

    if kind == 'wide':
        prof = gx(cx, 0.20)
    else:
        prof = gx(cx, 0.085) - 0.5 * gx(cx - 0.24 * sc, 0.07) - 0.5 * gx(cx + 0.24 * sc, 0.07)
    T = _pool(gy * prof)
    strip = _pool(gy)
    T = T - strip * (T.sum() / strip.sum())      # zero net sum inside the strip
    T = T / (T.norm() + 1e-8)
    return T


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()

        # ---- temporal layer: mean and +/- deviations from the mean ----
        w1 = torch.zeros(33, 16, 1, 1)
        w1[0, :, 0, 0] = 1.0 / 16.0
        for t in range(16):
            dev = torch.full((16,), -1.0 / 16.0)
            dev[t] += 1.0
            w1[1 + t, :, 0, 0] = dev
            w1[17 + t, :, 0, 0] = -dev
        model.temporal1.weight.copy_(w1)

        w2 = torch.zeros(2, 33, 1, 1)
        w2[0, 0, 0, 0] = 1.0                 # temporal mean image
        w2[1, 1:, 0, 0] = 1.0 / 16.0         # mean absolute temporal deviation (motion)
        model.temporal2.weight.copy_(w2)

        # ---- oriented edge filters (elongated derivative of Gaussian) ----
        r = torch.arange(-4, 5, dtype=torch.float32)
        KY, KX = torch.meshgrid(r, r, indexing='ij')
        we = torch.zeros(4, 2, 9, 9)
        for k, deg in enumerate((0.0, 90.0)):          # x-gradient (vertical edges), y-gradient (horizontal edges)
            th = math.radians(deg)
            u = KX * math.cos(th) + KY * math.sin(th)
            v = -KX * math.sin(th) + KY * math.cos(th)
            ker = u * torch.exp(-(u * u) / (2 * 1.3 ** 2) - (v * v) / (2 * 2.5 ** 2))
            ker = ker / ker.abs().sum()
            we[2 * k, 0] = ker
            we[2 * k + 1, 0] = -ker
        model.edge.weight.copy_(we)

        wm = torch.zeros(2, 4, 1, 1)
        for k in range(2):
            wm[k, 2 * k, 0, 0] = 1.0
            wm[k, 2 * k + 1, 0, 0] = 1.0
        model.edge_mix.weight.copy_(wm)

        # ---- normalisation layers: identity affine ----
        for n in (model.norm_i, model.norm_m, model.norm_e):
            n.weight.fill_(1.0)
            n.bias.zero_()

        # ---- template matching bank ----
        X, Y = _grid()
        g_int, g_mot, g_edge = 1.0, 0.35, 1.0
        n1 = float(_G)                       # norm of a normalised single-channel map
        n2 = float(_G) * math.sqrt(2.0)      # norm of the normalised 2-channel edge block
        n_ch = 5 * _S + _S + len(_TILTS) * _S
        Wm = torch.zeros(n_ch, 4, _G, _G)

        def put(idx, spec, sc):
            I, M, O = _render_class(spec, X, Y, sc)
            Wm[idx, 0] = (g_int / n1) * I
            Wm[idx, 1] = (g_mot / n1) * M
            Wm[idx, 2] = (g_edge / n2) * O[0]
            Wm[idx, 3] = (g_edge / n2) * O[1]

        # detailed class templates: 5 classes x S scales
        for c, spec in enumerate(_anatomy()):
            for si, sc in enumerate(_SCALES):
                put(c * _S + si, spec, sc)
        # generic ring: S scales
        ring_spec = _generic_ring()
        for si, sc in enumerate(_SCALES):
            put(5 * _S + si, ring_spec, sc)
        # generic parallel lines: tilts x S scales
        for ti, tilt in enumerate(_TILTS):
            spec = _generic_lines(tilt)
            for si, sc in enumerate(_SCALES):
                put(6 * _S + ti * _S + si, spec, sc)

        model.match.weight.copy_(Wm)
        model.match.bias.zero_()

        # ---- motion-band templates (on the normalised motion map only) ----
        nm = len(_MSCALES)
        Wmm = torch.zeros(2 * nm, 1, _G, _G)
        for si, sc in enumerate(_MSCALES):
            Wmm[si, 0] = _motion_band(X, Y, 'wide', sc) / n1
            Wmm[nm + si, 0] = _motion_band(X, Y, 'narrow', sc) / n1
        model.match_m.weight.copy_(Wmm)
        model.match_m.bias.zero_()

        # ---- hierarchical read-out ----
        # inputs: [A2C, A3C, A4C, PSAX, PLAX, ring, lines, motion_wide, motion_narrow]
        Wf = torch.zeros(5, 9)
        bf = torch.zeros(5)
        for k in range(3):
            Wf[k, k] = 12.0
        bf[0], bf[1], bf[2] = _BIAS_A2C, _BIAS_A3C, _BIAS_A4C
        # wide-vs-narrow valve-level motion: four-chamber vs two/three-chamber
        Wf[2, 7] = 2.0 * _KAPPA_M / 3.0
        Wf[2, 8] = -2.0 * _KAPPA_M / 3.0
        for k in (0, 1):
            Wf[k, 7] = -_KAPPA_M / 3.0
            Wf[k, 8] = _KAPPA_M / 3.0
        # shared parasternal group score ...
        for row in (3, 4):
            Wf[row, 3] = 12.0 * _PSAX_MIX
            Wf[row, 4] = 12.0 * (1.0 - _PSAX_MIX)
        # ... split by the ring-vs-parallel-lines contrast
        Wf[3, 5] = 0.5 * _KAPPA
        Wf[3, 6] = -0.5 * _KAPPA
        Wf[4, 5] = -0.5 * _KAPPA
        Wf[4, 6] = 0.5 * _KAPPA
        model.fc.weight.copy_(Wf)
        model.fc.bias.copy_(bf)
```

</details>

## Round 5

<details><summary>Prompt</summary>

Results of round 4 (you have 1 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `views`: balanced accuracy 0.463 (chance 0.200), accuracy 0.463
class            recall    clips you assigned to it
A2C               0.383                          54
A3C               0.317                          34
A4C               0.500                          92
PSAX Mitral       0.533                          71
PLAX Standard     0.583                          49
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        23            10            22             4             1
A3C                        16            19            20             3             2
A4C                        12             4            30            13             1
PSAX Mitral                 3             1            14            32            10
PLAX Standard               0             0             6            19            35

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

**What changed.** Round 4 reached 0.463, and this last revision keeps that network with one small change to how the motion cue is used. The round-3 to round-4 shifts suggest the wide-vs-narrow valve-motion contrast points the right way for A2C and A4C, but A3C behaves like a wide view (mitral plus aortic valve in plane). That evidence is only a few clips per class, so this is a modest bet rather than a confirmed effect.

- **Motion cue re-weighted:** it now mainly separates A2C (narrow band) from A3C and A4C (wide band), and is weakened between A3C and A4C, where it appeared to add noise. The weights sum to about zero across the three apical classes, so the apical-vs-parasternal balance is essentially unchanged.
- **Everything else is as in round 4:** the thresholds I can estimate from the confusion matrices (A4C vs rest, A2C vs A3C, ring vs lines) already sit close to their balance points, so the biases stay.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

_G = 14                          # feature grid
_R = 56                          # working resolution (224 / 4)
_SCALES = [0.7, 0.85, 1.0, 1.2]  # depth scales (about the sector apex) for every template
_S = len(_SCALES)
_TILTS = [-30.0, -15.0, 0.0, 15.0, 30.0]   # tilt variants of the generic "parallel lines" template
_MSCALES = [0.85, 1.0, 1.2]      # scales of the motion-band templates
_SHIFT = 1                       # +/- cells of shift tolerance in template matching
_APEX = (0.5, 0.05)              # assumed sector apex (x, y)
_PSAX_MIX = 0.12                 # parasternal group score = PLAX + mix * (PSAX - PLAX)
_KAPPA = 6.0                     # weight of the ring-vs-lines contrast (PSAX vs PLAX)
# weights of the wide-vs-narrow valve-motion contrast per apical class
_MOT_A2C, _MOT_A3C, _MOT_A4C = -3.5, 0.5, 3.5
_BIAS_A2C, _BIAS_A3C, _BIAS_A4C = 0.40, 0.0, -0.70


class EchoViewNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool_in = nn.AvgPool2d(4)                       # 224 -> 56 (speckle smoothing)
        self.temporal1 = nn.Conv2d(16, 33, 1)                # mean, +dev_t, -dev_t
        self.temporal2 = nn.Conv2d(33, 2, 1)                 # [mean image, motion map]
        self.edge = nn.Conv2d(2, 4, 9, padding=4, padding_mode='replicate')  # v/h edges, +/- polarity
        self.edge_mix = nn.Conv2d(4, 2, 1)                   # [vertical-edge, horizontal-edge] energy
        self.pool_feat = nn.AvgPool2d(4)                     # 56 -> 14
        self.norm_i = nn.GroupNorm(1, 1)
        self.norm_m = nn.GroupNorm(1, 1)
        self.norm_e = nn.GroupNorm(1, 2)
        n_ch = 5 * _S + _S + len(_TILTS) * _S
        self.match = nn.Conv2d(4, n_ch, _G, padding=_SHIFT)  # template matching with shifts
        self.match_m = nn.Conv2d(1, 2 * len(_MSCALES), _G, padding=(2, 1))   # motion-band templates
        self.shift_pool = nn.AdaptiveMaxPool2d(1)            # best shift
        self.scale_pool = nn.MaxPool1d(_S)                   # best scale (class templates)
        self.ring_pool = nn.MaxPool1d(_S)                    # best scale (generic ring)
        self.lines_pool = nn.MaxPool1d(len(_TILTS) * _S)     # best scale/tilt (generic lines)
        self.m_pool = nn.MaxPool1d(len(_MSCALES))            # best scale (motion bands)
        self.fc = nn.Linear(9, 5)                            # hierarchical class read-out

    def forward(self, x):
        x = self.pool_in(x)
        h = F.relu(self.temporal1(x))
        h = self.temporal2(h)                                # (B,2,56,56)
        e = F.relu(self.edge(h))
        e = self.edge_mix(e)                                 # (B,2,56,56)
        f_i = self.norm_i(self.pool_feat(h[:, 0:1]))
        f_m = self.norm_m(self.pool_feat(h[:, 1:2]))
        f_e = self.norm_e(self.pool_feat(e))
        f = torch.cat([f_i, f_m, f_e], dim=1)                # (B,4,14,14)
        s = self.shift_pool(self.match(f)).flatten(1)        # (B, n_ch)
        base = self.scale_pool(s[:, :5 * _S].unsqueeze(1)).squeeze(1)           # (B,5)
        ring = self.ring_pool(s[:, 5 * _S:6 * _S].unsqueeze(1)).squeeze(1)      # (B,1)
        lines = self.lines_pool(s[:, 6 * _S:].unsqueeze(1)).squeeze(1)          # (B,1)
        mm = self.shift_pool(self.match_m(f_m)).flatten(1)   # (B, 2*len(_MSCALES))
        mm = self.m_pool(mm.unsqueeze(1)).squeeze(1)         # (B,2) [wide, narrow]
        z = torch.cat([base, ring, lines, mm], dim=1)        # (B,9)
        return self.fc(z)


def build_model() -> nn.Module:
    return EchoViewNet()


# ----------------------------------------------------------------------------
# helpers to render anatomical templates
# ----------------------------------------------------------------------------
def _grid():
    c = (torch.arange(_R, dtype=torch.float32) + 0.5) / _R
    Y, X = torch.meshgrid(c, c, indexing='ij')
    return X, Y


def _blob(X, Y, cx, cy, s_long, s_short, alpha, sc=1.0):
    # gaussian blob; geometry scaled by `sc` about the sector apex
    cx = _APEX[0] + sc * (cx - _APEX[0])
    cy = _APEX[1] + sc * (cy - _APEX[1])
    s_long = s_long * sc
    s_short = s_short * sc
    a = math.radians(alpha)
    dx, dy = X - cx, Y - cy
    u = dx * math.cos(a) + dy * math.sin(a)
    v = -dx * math.sin(a) + dy * math.cos(a)
    return torch.exp(-(u * u) / (2 * s_long ** 2) - (v * v) / (2 * s_short ** 2))


def _pool(t):
    if t.dim() == 2:
        return F.avg_pool2d(t[None, None], _R // _G)[0, 0]
    return F.avg_pool2d(t[None], _R // _G)[0]


def _ring_strokes():
    ring = []
    for i in range(12):
        phi = math.radians(30 * i)
        ring.append((0.50 + 0.19 * math.cos(phi), 0.48 + 0.19 * math.sin(phi),
                     0.05, 0.03, 30 * i + 90, 1.0 + 0.3 * math.sin(phi)))
    return ring


def _anatomy():
    # strokes (bright walls): (cx, cy, sigma_long, sigma_thick, line_angle_deg, weight)
    # cavities (dark):        (cx, cy, sigma_long, sigma_short, angle_deg, weight)
    # motion:                 (cx, cy, sx, sy, weight)
    # x: left->right, y: top->bottom, both in [0,1]; angle 0 = horizontal line, 90 = vertical.
    apex = (0.50, 0.13, 0.08, 0.03, 0, 0.5)

    a2c = dict(
        strokes=[
            (0.37, 0.38, 0.15, 0.03, 105, 1.0),   # inferior wall
            (0.63, 0.38, 0.15, 0.03, 75, 1.0),    # anterior wall
            (0.50, 0.59, 0.09, 0.025, 0, 0.5),    # mitral annulus / leaflets
            (0.36, 0.74, 0.07, 0.02, 90, 0.3),    # LA walls
            (0.64, 0.74, 0.07, 0.02, 90, 0.3),
            (0.50, 0.87, 0.08, 0.02, 0, 0.3),     # LA roof
            apex,
        ],
        cavities=[
            (0.50, 0.36, 0.14, 0.075, 90, 1.0),   # LV
            (0.50, 0.74, 0.08, 0.075, 0, 0.9),    # LA
        ],
        motion=[(0.50, 0.57, 0.08, 0.05, 1.0)],
        prior=(0.15, -0.15),
    )

    a3c = dict(
        strokes=[
            (0.36, 0.38, 0.15, 0.03, 105, 1.0),   # inferolateral wall
            (0.62, 0.34, 0.13, 0.03, 75, 1.0),    # anteroseptum
            (0.70, 0.62, 0.07, 0.02, 70, 0.6),    # anterior aortic wall
            (0.58, 0.63, 0.06, 0.02, 70, 0.7),    # aorto-mitral curtain / posterior aortic wall
            (0.44, 0.59, 0.07, 0.025, 10, 0.5),   # mitral valve
            apex,
        ],
        cavities=[
            (0.49, 0.35, 0.14, 0.07, 90, 1.0),    # LV
            (0.45, 0.75, 0.08, 0.075, 0, 0.9),    # LA
            (0.64, 0.63, 0.06, 0.025, 70, 0.6),   # aortic root lumen
        ],
        motion=[(0.45, 0.57, 0.07, 0.05, 1.0), (0.61, 0.57, 0.05, 0.04, 0.7)],
        prior=(0.15, -0.15),
    )

    a4c = dict(
        strokes=[
            (0.50, 0.38, 0.16, 0.03, 90, 1.0),    # interventricular septum
            (0.50, 0.72, 0.08, 0.02, 90, 0.4),    # interatrial septum
            (0.71, 0.40, 0.15, 0.03, 70, 0.7),    # LV lateral wall
            (0.31, 0.40, 0.15, 0.03, 110, 0.6),   # RV free wall
            (0.61, 0.57, 0.06, 0.025, 0, 0.5),    # mitral
            (0.39, 0.58, 0.06, 0.025, 0, 0.5),    # tricuspid
            apex,
        ],
        cavities=[
            (0.61, 0.36, 0.13, 0.05, 90, 1.0),    # LV
            (0.40, 0.40, 0.11, 0.045, 90, 0.9),   # RV
            (0.61, 0.73, 0.08, 0.065, 90, 0.9),   # LA
            (0.39, 0.73, 0.08, 0.065, 90, 0.9),   # RA
        ],
        motion=[(0.61, 0.55, 0.07, 0.05, 1.0), (0.39, 0.56, 0.07, 0.05, 0.8)],
        prior=(0.15, -0.15),
    )

    psax = dict(
        strokes=_ring_strokes() + [(0.50, 0.50, 0.07, 0.025, 0, 0.5)],   # LV ring + fish-mouth leaflets
        cavities=[
            (0.50, 0.48, 0.11, 0.11, 0, 0.8),     # LV cavity
            (0.26, 0.40, 0.09, 0.035, 110, 0.6),  # RV crescent
        ],
        motion=[(0.50, 0.50, 0.09, 0.07, 1.0)],
        prior=(0.0, 0.0),
    )

    plax = dict(
        strokes=[
            (0.50, 0.14, 0.18, 0.03, 0, 0.6),     # chest wall / RV anterior wall
            (0.38, 0.36, 0.13, 0.03, 0, 1.0),     # septum
            (0.68, 0.33, 0.08, 0.02, 0, 0.6),     # anterior aortic wall
            (0.66, 0.47, 0.08, 0.02, 0, 0.6),     # posterior aortic wall / anterior mitral leaflet
            (0.42, 0.68, 0.18, 0.035, 0, 1.2),    # posterior wall + pericardium
            (0.72, 0.70, 0.08, 0.025, 0, 0.5),    # LA posterior wall
        ],
        cavities=[
            (0.50, 0.24, 0.13, 0.04, 0, 0.7),     # RVOT
            (0.36, 0.52, 0.13, 0.07, 0, 1.0),     # LV
            (0.68, 0.40, 0.07, 0.035, 0, 0.7),    # aortic root
            (0.70, 0.59, 0.08, 0.055, 0, 0.9),    # LA
        ],
        motion=[(0.52, 0.53, 0.07, 0.06, 1.0), (0.64, 0.40, 0.05, 0.04, 0.6)],
        prior=(-0.35, 0.35),
    )
    # class order: 0 A2C, 1 A3C, 2 A4C, 3 PSAX Mitral, 4 PLAX
    return [a2c, a3c, a4c, psax, plax]


def _generic_ring():
    # closed bright ring around a round dark cavity (short-axis signature)
    return dict(
        strokes=_ring_strokes(),
        cavities=[(0.50, 0.48, 0.11, 0.11, 0, 0.8)],
        motion=[],
        prior=(0.0, 0.0),
    )


def _generic_lines(tilt):
    # two long parallel bright lines around an elongated dark cavity (long-axis signature)
    t = math.radians(tilt)
    cx, cy, d = 0.50, 0.48, 0.17
    top = (cx + d * math.sin(t), cy - d * math.cos(t))
    bot = (cx - d * math.sin(t), cy + d * math.cos(t))
    return dict(
        strokes=[
            (top[0], top[1], 0.20, 0.03, tilt, 0.8),
            (bot[0], bot[1], 0.20, 0.03, tilt, 1.3),
        ],
        cavities=[(cx, cy, 0.20, 0.08, tilt, 0.8)],
        motion=[],
        prior=(0.0, 0.0),
    )


def _render_class(spec, X, Y, sc):
    I = torch.zeros(_R, _R)
    M = torch.zeros(_R, _R)
    O = torch.zeros(2, _R, _R)            # [vertical-edge energy, horizontal-edge energy]
    for (cx, cy, L, th, al, w) in spec['strokes']:
        I += w * _blob(X, Y, cx, cy, L, th, al, sc)
        b = _blob(X, Y, cx, cy, L, th * 1.6, al, sc)
        a = math.radians(al)
        O[0] += w * (math.sin(a) ** 2) * b
        O[1] += w * (math.cos(a) ** 2) * b
    for (cx, cy, L, s, al, w) in spec['cavities']:
        I -= w * _blob(X, Y, cx, cy, L, s, al, sc)
    for (cx, cy, sx, sy, w) in spec['motion']:
        M += w * _blob(X, Y, cx, cy, sx, sy, 0, sc)
    env = _blob(X, Y, 0.5, 0.5, 0.25, 0.25, 0, sc)
    pv, ph = spec['prior']
    O[0] += pv * env
    O[1] += ph * env

    I, M, O = _pool(I), _pool(M), _pool(O)
    env14 = _pool(env)
    # balance (zero net sum, local support) and normalise
    I = I - env14 * (I.sum() / env14.sum())
    M = M - env14 * (M.sum() / env14.sum())
    env2 = env14[None].repeat(2, 1, 1)
    O = O - env2 * (O.sum() / env2.sum())
    I = I / (I.norm() + 1e-8)
    M = M / (M.norm() + 1e-8)
    O = O / (O.norm() + 1e-8)
    return I, M, O


def _motion_band(X, Y, kind, sc):
    # horizontal band of motion at valve level.
    # 'wide'  : one long band (two valves side by side: A4C, or mitral + aortic in A3C)
    # 'narrow': compact band with quiet flanks (single mitral valve: A2C)
    cx = 0.5
    cy = _APEX[1] + sc * (0.57 - _APEX[1])
    sy = 0.05 * sc
    gy = torch.exp(-((Y - cy) ** 2) / (2 * sy ** 2))

    def gx(c, s):
        return torch.exp(-((X - c) ** 2) / (2 * (s * sc) ** 2))

    if kind == 'wide':
        prof = gx(cx, 0.20)
    else:
        prof = gx(cx, 0.085) - 0.5 * gx(cx - 0.24 * sc, 0.07) - 0.5 * gx(cx + 0.24 * sc, 0.07)
    T = _pool(gy * prof)
    strip = _pool(gy)
    T = T - strip * (T.sum() / strip.sum())      # zero net sum inside the strip
    T = T / (T.norm() + 1e-8)
    return T


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()

        # ---- temporal layer: mean and +/- deviations from the mean ----
        w1 = torch.zeros(33, 16, 1, 1)
        w1[0, :, 0, 0] = 1.0 / 16.0
        for t in range(16):
            dev = torch.full((16,), -1.0 / 16.0)
            dev[t] += 1.0
            w1[1 + t, :, 0, 0] = dev
            w1[17 + t, :, 0, 0] = -dev
        model.temporal1.weight.copy_(w1)

        w2 = torch.zeros(2, 33, 1, 1)
        w2[0, 0, 0, 0] = 1.0                 # temporal mean image
        w2[1, 1:, 0, 0] = 1.0 / 16.0         # mean absolute temporal deviation (motion)
        model.temporal2.weight.copy_(w2)

        # ---- oriented edge filters (elongated derivative of Gaussian) ----
        r = torch.arange(-4, 5, dtype=torch.float32)
        KY, KX = torch.meshgrid(r, r, indexing='ij')
        we = torch.zeros(4, 2, 9, 9)
        for k, deg in enumerate((0.0, 90.0)):          # x-gradient (vertical edges), y-gradient (horizontal edges)
            th = math.radians(deg)
            u = KX * math.cos(th) + KY * math.sin(th)
            v = -KX * math.sin(th) + KY * math.cos(th)
            ker = u * torch.exp(-(u * u) / (2 * 1.3 ** 2) - (v * v) / (2 * 2.5 ** 2))
            ker = ker / ker.abs().sum()
            we[2 * k, 0] = ker
            we[2 * k + 1, 0] = -ker
        model.edge.weight.copy_(we)

        wm = torch.zeros(2, 4, 1, 1)
        for k in range(2):
            wm[k, 2 * k, 0, 0] = 1.0
            wm[k, 2 * k + 1, 0, 0] = 1.0
        model.edge_mix.weight.copy_(wm)

        # ---- normalisation layers: identity affine ----
        for n in (model.norm_i, model.norm_m, model.norm_e):
            n.weight.fill_(1.0)
            n.bias.zero_()

        # ---- template matching bank ----
        X, Y = _grid()
        g_int, g_mot, g_edge = 1.0, 0.35, 1.0
        n1 = float(_G)                       # norm of a normalised single-channel map
        n2 = float(_G) * math.sqrt(2.0)      # norm of the normalised 2-channel edge block
        n_ch = 5 * _S + _S + len(_TILTS) * _S
        Wm = torch.zeros(n_ch, 4, _G, _G)

        def put(idx, spec, sc):
            I, M, O = _render_class(spec, X, Y, sc)
            Wm[idx, 0] = (g_int / n1) * I
            Wm[idx, 1] = (g_mot / n1) * M
            Wm[idx, 2] = (g_edge / n2) * O[0]
            Wm[idx, 3] = (g_edge / n2) * O[1]

        # detailed class templates: 5 classes x S scales
        for c, spec in enumerate(_anatomy()):
            for si, sc in enumerate(_SCALES):
                put(c * _S + si, spec, sc)
        # generic ring: S scales
        ring_spec = _generic_ring()
        for si, sc in enumerate(_SCALES):
            put(5 * _S + si, ring_spec, sc)
        # generic parallel lines: tilts x S scales
        for ti, tilt in enumerate(_TILTS):
            spec = _generic_lines(tilt)
            for si, sc in enumerate(_SCALES):
                put(6 * _S + ti * _S + si, spec, sc)

        model.match.weight.copy_(Wm)
        model.match.bias.zero_()

        # ---- motion-band templates (on the normalised motion map only) ----
        nm = len(_MSCALES)
        Wmm = torch.zeros(2 * nm, 1, _G, _G)
        for si, sc in enumerate(_MSCALES):
            Wmm[si, 0] = _motion_band(X, Y, 'wide', sc) / n1
            Wmm[nm + si, 0] = _motion_band(X, Y, 'narrow', sc) / n1
        model.match_m.weight.copy_(Wmm)
        model.match_m.bias.zero_()

        # ---- hierarchical read-out ----
        # inputs: [A2C, A3C, A4C, PSAX, PLAX, ring, lines, motion_wide, motion_narrow]
        Wf = torch.zeros(5, 9)
        bf = torch.zeros(5)
        for k in range(3):
            Wf[k, k] = 12.0
        bf[0], bf[1], bf[2] = _BIAS_A2C, _BIAS_A3C, _BIAS_A4C
        # wide-vs-narrow valve-level motion:
        #   narrow band (single mitral valve)            -> A2C
        #   wide band (two AV valves / mitral + aortic)  -> A4C, and mildly A3C
        for k, wk in enumerate((_MOT_A2C, _MOT_A3C, _MOT_A4C)):
            Wf[k, 7] = wk
            Wf[k, 8] = -wk
        # shared parasternal group score ...
        for row in (3, 4):
            Wf[row, 3] = 12.0 * _PSAX_MIX
            Wf[row, 4] = 12.0 * (1.0 - _PSAX_MIX)
        # ... split by the ring-vs-parallel-lines contrast
        Wf[3, 5] = 0.5 * _KAPPA
        Wf[3, 6] = -0.5 * _KAPPA
        Wf[4, 5] = -0.5 * _KAPPA
        Wf[4, 6] = 0.5 * _KAPPA
        model.fc.weight.copy_(Wf)
        model.fc.bias.copy_(bf)
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.477 (chance 0.200), accuracy 0.477
class            recall    clips you assigned to it
A2C               0.367                          44
A3C               0.417                          46
A4C               0.483                          89
PSAX Mitral       0.533                          72
PLAX Standard     0.583                          49
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        22            10            22             5             1
A3C                        12            25            18             3             2
A4C                         7            10            29            13             1
PSAX Mitral                 3             1            14            32            10
PLAX Standard               0             0             6            19            35
```

</details>

<details><summary>Code written: model.py</summary>

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

_G = 14                          # feature grid
_R = 56                          # working resolution (224 / 4)
_SCALES = [0.7, 0.85, 1.0, 1.2]  # depth scales (about the sector apex) for every template
_S = len(_SCALES)
_TILTS = [-30.0, -15.0, 0.0, 15.0, 30.0]   # tilt variants of the generic "parallel lines" template
_MSCALES = [0.85, 1.0, 1.2]      # scales of the motion-band templates
_SHIFT = 1                       # +/- cells of shift tolerance in template matching
_APEX = (0.5, 0.05)              # assumed sector apex (x, y)
_PSAX_MIX = 0.12                 # parasternal group score = PLAX + mix * (PSAX - PLAX)
_KAPPA = 6.0                     # weight of the ring-vs-lines contrast (PSAX vs PLAX)
# weights of the wide-vs-narrow valve-motion contrast per apical class
_MOT_A2C, _MOT_A3C, _MOT_A4C = -3.5, 0.5, 3.5
_BIAS_A2C, _BIAS_A3C, _BIAS_A4C = 0.40, 0.0, -0.70


class EchoViewNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool_in = nn.AvgPool2d(4)                       # 224 -> 56 (speckle smoothing)
        self.temporal1 = nn.Conv2d(16, 33, 1)                # mean, +dev_t, -dev_t
        self.temporal2 = nn.Conv2d(33, 2, 1)                 # [mean image, motion map]
        self.edge = nn.Conv2d(2, 4, 9, padding=4, padding_mode='replicate')  # v/h edges, +/- polarity
        self.edge_mix = nn.Conv2d(4, 2, 1)                   # [vertical-edge, horizontal-edge] energy
        self.pool_feat = nn.AvgPool2d(4)                     # 56 -> 14
        self.norm_i = nn.GroupNorm(1, 1)
        self.norm_m = nn.GroupNorm(1, 1)
        self.norm_e = nn.GroupNorm(1, 2)
        n_ch = 5 * _S + _S + len(_TILTS) * _S
        self.match = nn.Conv2d(4, n_ch, _G, padding=_SHIFT)  # template matching with shifts
        self.match_m = nn.Conv2d(1, 2 * len(_MSCALES), _G, padding=(2, 1))   # motion-band templates
        self.shift_pool = nn.AdaptiveMaxPool2d(1)            # best shift
        self.scale_pool = nn.MaxPool1d(_S)                   # best scale (class templates)
        self.ring_pool = nn.MaxPool1d(_S)                    # best scale (generic ring)
        self.lines_pool = nn.MaxPool1d(len(_TILTS) * _S)     # best scale/tilt (generic lines)
        self.m_pool = nn.MaxPool1d(len(_MSCALES))            # best scale (motion bands)
        self.fc = nn.Linear(9, 5)                            # hierarchical class read-out

    def forward(self, x):
        x = self.pool_in(x)
        h = F.relu(self.temporal1(x))
        h = self.temporal2(h)                                # (B,2,56,56)
        e = F.relu(self.edge(h))
        e = self.edge_mix(e)                                 # (B,2,56,56)
        f_i = self.norm_i(self.pool_feat(h[:, 0:1]))
        f_m = self.norm_m(self.pool_feat(h[:, 1:2]))
        f_e = self.norm_e(self.pool_feat(e))
        f = torch.cat([f_i, f_m, f_e], dim=1)                # (B,4,14,14)
        s = self.shift_pool(self.match(f)).flatten(1)        # (B, n_ch)
        base = self.scale_pool(s[:, :5 * _S].unsqueeze(1)).squeeze(1)           # (B,5)
        ring = self.ring_pool(s[:, 5 * _S:6 * _S].unsqueeze(1)).squeeze(1)      # (B,1)
        lines = self.lines_pool(s[:, 6 * _S:].unsqueeze(1)).squeeze(1)          # (B,1)
        mm = self.shift_pool(self.match_m(f_m)).flatten(1)   # (B, 2*len(_MSCALES))
        mm = self.m_pool(mm.unsqueeze(1)).squeeze(1)         # (B,2) [wide, narrow]
        z = torch.cat([base, ring, lines, mm], dim=1)        # (B,9)
        return self.fc(z)


def build_model() -> nn.Module:
    return EchoViewNet()


# ----------------------------------------------------------------------------
# helpers to render anatomical templates
# ----------------------------------------------------------------------------
def _grid():
    c = (torch.arange(_R, dtype=torch.float32) + 0.5) / _R
    Y, X = torch.meshgrid(c, c, indexing='ij')
    return X, Y


def _blob(X, Y, cx, cy, s_long, s_short, alpha, sc=1.0):
    # gaussian blob; geometry scaled by `sc` about the sector apex
    cx = _APEX[0] + sc * (cx - _APEX[0])
    cy = _APEX[1] + sc * (cy - _APEX[1])
    s_long = s_long * sc
    s_short = s_short * sc
    a = math.radians(alpha)
    dx, dy = X - cx, Y - cy
    u = dx * math.cos(a) + dy * math.sin(a)
    v = -dx * math.sin(a) + dy * math.cos(a)
    return torch.exp(-(u * u) / (2 * s_long ** 2) - (v * v) / (2 * s_short ** 2))


def _pool(t):
    if t.dim() == 2:
        return F.avg_pool2d(t[None, None], _R // _G)[0, 0]
    return F.avg_pool2d(t[None], _R // _G)[0]


def _ring_strokes():
    ring = []
    for i in range(12):
        phi = math.radians(30 * i)
        ring.append((0.50 + 0.19 * math.cos(phi), 0.48 + 0.19 * math.sin(phi),
                     0.05, 0.03, 30 * i + 90, 1.0 + 0.3 * math.sin(phi)))
    return ring


def _anatomy():
    # strokes (bright walls): (cx, cy, sigma_long, sigma_thick, line_angle_deg, weight)
    # cavities (dark):        (cx, cy, sigma_long, sigma_short, angle_deg, weight)
    # motion:                 (cx, cy, sx, sy, weight)
    # x: left->right, y: top->bottom, both in [0,1]; angle 0 = horizontal line, 90 = vertical.
    apex = (0.50, 0.13, 0.08, 0.03, 0, 0.5)

    a2c = dict(
        strokes=[
            (0.37, 0.38, 0.15, 0.03, 105, 1.0),   # inferior wall
            (0.63, 0.38, 0.15, 0.03, 75, 1.0),    # anterior wall
            (0.50, 0.59, 0.09, 0.025, 0, 0.5),    # mitral annulus / leaflets
            (0.36, 0.74, 0.07, 0.02, 90, 0.3),    # LA walls
            (0.64, 0.74, 0.07, 0.02, 90, 0.3),
            (0.50, 0.87, 0.08, 0.02, 0, 0.3),     # LA roof
            apex,
        ],
        cavities=[
            (0.50, 0.36, 0.14, 0.075, 90, 1.0),   # LV
            (0.50, 0.74, 0.08, 0.075, 0, 0.9),    # LA
        ],
        motion=[(0.50, 0.57, 0.08, 0.05, 1.0)],
        prior=(0.15, -0.15),
    )

    a3c = dict(
        strokes=[
            (0.36, 0.38, 0.15, 0.03, 105, 1.0),   # inferolateral wall
            (0.62, 0.34, 0.13, 0.03, 75, 1.0),    # anteroseptum
            (0.70, 0.62, 0.07, 0.02, 70, 0.6),    # anterior aortic wall
            (0.58, 0.63, 0.06, 0.02, 70, 0.7),    # aorto-mitral curtain / posterior aortic wall
            (0.44, 0.59, 0.07, 0.025, 10, 0.5),   # mitral valve
            apex,
        ],
        cavities=[
            (0.49, 0.35, 0.14, 0.07, 90, 1.0),    # LV
            (0.45, 0.75, 0.08, 0.075, 0, 0.9),    # LA
            (0.64, 0.63, 0.06, 0.025, 70, 0.6),   # aortic root lumen
        ],
        motion=[(0.45, 0.57, 0.07, 0.05, 1.0), (0.61, 0.57, 0.05, 0.04, 0.7)],
        prior=(0.15, -0.15),
    )

    a4c = dict(
        strokes=[
            (0.50, 0.38, 0.16, 0.03, 90, 1.0),    # interventricular septum
            (0.50, 0.72, 0.08, 0.02, 90, 0.4),    # interatrial septum
            (0.71, 0.40, 0.15, 0.03, 70, 0.7),    # LV lateral wall
            (0.31, 0.40, 0.15, 0.03, 110, 0.6),   # RV free wall
            (0.61, 0.57, 0.06, 0.025, 0, 0.5),    # mitral
            (0.39, 0.58, 0.06, 0.025, 0, 0.5),    # tricuspid
            apex,
        ],
        cavities=[
            (0.61, 0.36, 0.13, 0.05, 90, 1.0),    # LV
            (0.40, 0.40, 0.11, 0.045, 90, 0.9),   # RV
            (0.61, 0.73, 0.08, 0.065, 90, 0.9),   # LA
            (0.39, 0.73, 0.08, 0.065, 90, 0.9),   # RA
        ],
        motion=[(0.61, 0.55, 0.07, 0.05, 1.0), (0.39, 0.56, 0.07, 0.05, 0.8)],
        prior=(0.15, -0.15),
    )

    psax = dict(
        strokes=_ring_strokes() + [(0.50, 0.50, 0.07, 0.025, 0, 0.5)],   # LV ring + fish-mouth leaflets
        cavities=[
            (0.50, 0.48, 0.11, 0.11, 0, 0.8),     # LV cavity
            (0.26, 0.40, 0.09, 0.035, 110, 0.6),  # RV crescent
        ],
        motion=[(0.50, 0.50, 0.09, 0.07, 1.0)],
        prior=(0.0, 0.0),
    )

    plax = dict(
        strokes=[
            (0.50, 0.14, 0.18, 0.03, 0, 0.6),     # chest wall / RV anterior wall
            (0.38, 0.36, 0.13, 0.03, 0, 1.0),     # septum
            (0.68, 0.33, 0.08, 0.02, 0, 0.6),     # anterior aortic wall
            (0.66, 0.47, 0.08, 0.02, 0, 0.6),     # posterior aortic wall / anterior mitral leaflet
            (0.42, 0.68, 0.18, 0.035, 0, 1.2),    # posterior wall + pericardium
            (0.72, 0.70, 0.08, 0.025, 0, 0.5),    # LA posterior wall
        ],
        cavities=[
            (0.50, 0.24, 0.13, 0.04, 0, 0.7),     # RVOT
            (0.36, 0.52, 0.13, 0.07, 0, 1.0),     # LV
            (0.68, 0.40, 0.07, 0.035, 0, 0.7),    # aortic root
            (0.70, 0.59, 0.08, 0.055, 0, 0.9),    # LA
        ],
        motion=[(0.52, 0.53, 0.07, 0.06, 1.0), (0.64, 0.40, 0.05, 0.04, 0.6)],
        prior=(-0.35, 0.35),
    )
    # class order: 0 A2C, 1 A3C, 2 A4C, 3 PSAX Mitral, 4 PLAX
    return [a2c, a3c, a4c, psax, plax]


def _generic_ring():
    # closed bright ring around a round dark cavity (short-axis signature)
    return dict(
        strokes=_ring_strokes(),
        cavities=[(0.50, 0.48, 0.11, 0.11, 0, 0.8)],
        motion=[],
        prior=(0.0, 0.0),
    )


def _generic_lines(tilt):
    # two long parallel bright lines around an elongated dark cavity (long-axis signature)
    t = math.radians(tilt)
    cx, cy, d = 0.50, 0.48, 0.17
    top = (cx + d * math.sin(t), cy - d * math.cos(t))
    bot = (cx - d * math.sin(t), cy + d * math.cos(t))
    return dict(
        strokes=[
            (top[0], top[1], 0.20, 0.03, tilt, 0.8),
            (bot[0], bot[1], 0.20, 0.03, tilt, 1.3),
        ],
        cavities=[(cx, cy, 0.20, 0.08, tilt, 0.8)],
        motion=[],
        prior=(0.0, 0.0),
    )


def _render_class(spec, X, Y, sc):
    I = torch.zeros(_R, _R)
    M = torch.zeros(_R, _R)
    O = torch.zeros(2, _R, _R)            # [vertical-edge energy, horizontal-edge energy]
    for (cx, cy, L, th, al, w) in spec['strokes']:
        I += w * _blob(X, Y, cx, cy, L, th, al, sc)
        b = _blob(X, Y, cx, cy, L, th * 1.6, al, sc)
        a = math.radians(al)
        O[0] += w * (math.sin(a) ** 2) * b
        O[1] += w * (math.cos(a) ** 2) * b
    for (cx, cy, L, s, al, w) in spec['cavities']:
        I -= w * _blob(X, Y, cx, cy, L, s, al, sc)
    for (cx, cy, sx, sy, w) in spec['motion']:
        M += w * _blob(X, Y, cx, cy, sx, sy, 0, sc)
    env = _blob(X, Y, 0.5, 0.5, 0.25, 0.25, 0, sc)
    pv, ph = spec['prior']
    O[0] += pv * env
    O[1] += ph * env

    I, M, O = _pool(I), _pool(M), _pool(O)
    env14 = _pool(env)
    # balance (zero net sum, local support) and normalise
    I = I - env14 * (I.sum() / env14.sum())
    M = M - env14 * (M.sum() / env14.sum())
    env2 = env14[None].repeat(2, 1, 1)
    O = O - env2 * (O.sum() / env2.sum())
    I = I / (I.norm() + 1e-8)
    M = M / (M.norm() + 1e-8)
    O = O / (O.norm() + 1e-8)
    return I, M, O


def _motion_band(X, Y, kind, sc):
    # horizontal band of motion at valve level.
    # 'wide'  : one long band (two valves side by side: A4C, or mitral + aortic in A3C)
    # 'narrow': compact band with quiet flanks (single mitral valve: A2C)
    cx = 0.5
    cy = _APEX[1] + sc * (0.57 - _APEX[1])
    sy = 0.05 * sc
    gy = torch.exp(-((Y - cy) ** 2) / (2 * sy ** 2))

    def gx(c, s):
        return torch.exp(-((X - c) ** 2) / (2 * (s * sc) ** 2))

    if kind == 'wide':
        prof = gx(cx, 0.20)
    else:
        prof = gx(cx, 0.085) - 0.5 * gx(cx - 0.24 * sc, 0.07) - 0.5 * gx(cx + 0.24 * sc, 0.07)
    T = _pool(gy * prof)
    strip = _pool(gy)
    T = T - strip * (T.sum() / strip.sum())      # zero net sum inside the strip
    T = T / (T.norm() + 1e-8)
    return T


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()

        # ---- temporal layer: mean and +/- deviations from the mean ----
        w1 = torch.zeros(33, 16, 1, 1)
        w1[0, :, 0, 0] = 1.0 / 16.0
        for t in range(16):
            dev = torch.full((16,), -1.0 / 16.0)
            dev[t] += 1.0
            w1[1 + t, :, 0, 0] = dev
            w1[17 + t, :, 0, 0] = -dev
        model.temporal1.weight.copy_(w1)

        w2 = torch.zeros(2, 33, 1, 1)
        w2[0, 0, 0, 0] = 1.0                 # temporal mean image
        w2[1, 1:, 0, 0] = 1.0 / 16.0         # mean absolute temporal deviation (motion)
        model.temporal2.weight.copy_(w2)

        # ---- oriented edge filters (elongated derivative of Gaussian) ----
        r = torch.arange(-4, 5, dtype=torch.float32)
        KY, KX = torch.meshgrid(r, r, indexing='ij')
        we = torch.zeros(4, 2, 9, 9)
        for k, deg in enumerate((0.0, 90.0)):          # x-gradient (vertical edges), y-gradient (horizontal edges)
            th = math.radians(deg)
            u = KX * math.cos(th) + KY * math.sin(th)
            v = -KX * math.sin(th) + KY * math.cos(th)
            ker = u * torch.exp(-(u * u) / (2 * 1.3 ** 2) - (v * v) / (2 * 2.5 ** 2))
            ker = ker / ker.abs().sum()
            we[2 * k, 0] = ker
            we[2 * k + 1, 0] = -ker
        model.edge.weight.copy_(we)

        wm = torch.zeros(2, 4, 1, 1)
        for k in range(2):
            wm[k, 2 * k, 0, 0] = 1.0
            wm[k, 2 * k + 1, 0, 0] = 1.0
        model.edge_mix.weight.copy_(wm)

        # ---- normalisation layers: identity affine ----
        for n in (model.norm_i, model.norm_m, model.norm_e):
            n.weight.fill_(1.0)
            n.bias.zero_()

        # ---- template matching bank ----
        X, Y = _grid()
        g_int, g_mot, g_edge = 1.0, 0.35, 1.0
        n1 = float(_G)                       # norm of a normalised single-channel map
        n2 = float(_G) * math.sqrt(2.0)      # norm of the normalised 2-channel edge block
        n_ch = 5 * _S + _S + len(_TILTS) * _S
        Wm = torch.zeros(n_ch, 4, _G, _G)

        def put(idx, spec, sc):
            I, M, O = _render_class(spec, X, Y, sc)
            Wm[idx, 0] = (g_int / n1) * I
            Wm[idx, 1] = (g_mot / n1) * M
            Wm[idx, 2] = (g_edge / n2) * O[0]
            Wm[idx, 3] = (g_edge / n2) * O[1]

        # detailed class templates: 5 classes x S scales
        for c, spec in enumerate(_anatomy()):
            for si, sc in enumerate(_SCALES):
                put(c * _S + si, spec, sc)
        # generic ring: S scales
        ring_spec = _generic_ring()
        for si, sc in enumerate(_SCALES):
            put(5 * _S + si, ring_spec, sc)
        # generic parallel lines: tilts x S scales
        for ti, tilt in enumerate(_TILTS):
            spec = _generic_lines(tilt)
            for si, sc in enumerate(_SCALES):
                put(6 * _S + ti * _S + si, spec, sc)

        model.match.weight.copy_(Wm)
        model.match.bias.zero_()

        # ---- motion-band templates (on the normalised motion map only) ----
        nm = len(_MSCALES)
        Wmm = torch.zeros(2 * nm, 1, _G, _G)
        for si, sc in enumerate(_MSCALES):
            Wmm[si, 0] = _motion_band(X, Y, 'wide', sc) / n1
            Wmm[nm + si, 0] = _motion_band(X, Y, 'narrow', sc) / n1
        model.match_m.weight.copy_(Wmm)
        model.match_m.bias.zero_()

        # ---- hierarchical read-out ----
        # inputs: [A2C, A3C, A4C, PSAX, PLAX, ring, lines, motion_wide, motion_narrow]
        Wf = torch.zeros(5, 9)
        bf = torch.zeros(5)
        for k in range(3):
            Wf[k, k] = 12.0
        bf[0], bf[1], bf[2] = _BIAS_A2C, _BIAS_A3C, _BIAS_A4C
        # wide-vs-narrow valve-level motion:
        #   narrow band (single mitral valve)            -> A2C
        #   wide band (two AV valves / mitral + aortic)  -> A4C, and mildly A3C
        for k, wk in enumerate((_MOT_A2C, _MOT_A3C, _MOT_A4C)):
            Wf[k, 7] = wk
            Wf[k, 8] = -wk
        # shared parasternal group score ...
        for row in (3, 4):
            Wf[row, 3] = 12.0 * _PSAX_MIX
            Wf[row, 4] = 12.0 * (1.0 - _PSAX_MIX)
        # ... split by the ring-vs-parallel-lines contrast
        Wf[3, 5] = 0.5 * _KAPPA
        Wf[3, 6] = -0.5 * _KAPPA
        Wf[4, 5] = -0.5 * _KAPPA
        Wf[4, 6] = 0.5 * _KAPPA
        model.fc.weight.copy_(Wf)
        model.fc.bias.copy_(bf)
```

</details>
