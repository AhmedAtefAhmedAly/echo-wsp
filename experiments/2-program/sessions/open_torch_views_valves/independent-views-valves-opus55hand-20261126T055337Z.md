# Programming · open_torch_views_valves · opus55hand

|  |  |
|---|---|
| Experiment | open_torch_views_valves |
| Arm / run | independent/views_valves_opus55hand_20261126T055337Z |
| Writer | opus55hand |
| Task | all_in_one |

## Test AUROC by round

| Test set | Round | AUROC |
|---|---|---|
| severity_as | 0 | 0.48 |
| severity_as | 0 | 0.48 |
| severity_mr | 0 | 0.41 |
| severity_mr | 0 | 0.47 |
| severity_tr | 0 | 0.47 |
| severity_tr | 0 | 0.51 |
| views_cardiobench | 0 | 0.72 |
| views_private (5) | 0 | 0.61 |

## Round 0

<details><summary>Code written: model.py</summary>

```python
"""Hand-written echo network for view classification and AS / MR / TR severity, with every weight written by hand.

No training data, no pretrained weights, no gradient descent and no fitting were used. Every number below comes from
textbook echocardiographic anatomy and physics. Image coordinates: u = column / 224 (0 = screen left), v = row / 224
(0 = top, where the transducer is).

Network (generic layers only; the task knowledge lives in the weights):
  frame  Conv2d(32 -> 95, 1x1) + ReLU   per-pixel temporal features: mean frame, +/- frame differences, bright excess
  mix    Conv2d(95 -> 3, 1x1)           mean intensity m, motion |dI/dt|, calcium-bright fraction c
  pool   AvgPool2d(8)                   224 -> 28 x 28 grid
  tone   Conv2d(3 -> 8, 1x1) + ReLU     intensity ramps (piecewise-linear transfer functions)
  maps   Conv2d(8 -> 5, 1x1)            D = blood - tissue, blood, tissue, motion, calcium
  view   Linear(5*28*28 -> 5*S)         anatomical template matching at S placements, max over placements
  region Linear(5*28*28 -> R)           global and regional fractions (chamber size, calcium, motion)
  valve  Linear(R -> 3)                 one severity score per valve (AS, MR, TR)
  grade_* Linear(1 -> K)                ordinal grade logits from the score (cumulative thresholds)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

T = 32          # frames
G = 28          # grid side after pooling
POOL = 8
VIEWS = ["A2C", "A3C", "A4C", "PSAX Mitral", "PLAX Standard"]
# Sector placements: (apex row v0, sector depth L). Letterboxing and depth settings move the heart vertically.
PLACEMENTS = [(v0, L) for v0 in (0.02, 0.08, 0.14, 0.20) for L in (0.62, 0.78)]
S = len(PLACEMENTS)
REGIONS = ["calc", "blood", "tissue", "motion", "sector", "blood_left", "blood_deep", "tissue_mid"]
R = len(REGIONS)
GRADES = {"as": 4, "mr": 5, "tr": 5}

# Intensity transfer (on 8x8-averaged mean intensity m in [0, 1]).
SECTOR_ON = 0.012      # above this, a cell is inside the ultrasound sector
BLOOD_FULL = 0.040     # blood pools: low but non-zero speckle
BLOOD_END = 0.140
BLOOD_OFF = 0.220
TISSUE_ON = 0.180      # myocardium / valves / pericardium
TISSUE_FULL = 0.400
CALC_LEVEL = 0.70      # per-frame pixel brightness of calcified valve / annulus (near saturation)


class HandWrittenEcho(nn.Module):
    def __init__(self):
        super().__init__()
        self.frame = nn.Conv2d(T, 1 + 2 * (T - 1) + T, 1)
        self.mix = nn.Conv2d(1 + 2 * (T - 1) + T, 3, 1)
        self.pool = nn.AvgPool2d(POOL)
        self.tone = nn.Conv2d(3, 8, 1)
        self.maps = nn.Conv2d(8, 5, 1)
        self.view = nn.Linear(5 * G * G, len(VIEWS) * S)
        self.region = nn.Linear(5 * G * G, R)
        self.valve = nn.Linear(R, 3)
        self.grade_as = nn.Linear(1, GRADES["as"])
        self.grade_mr = nn.Linear(1, GRADES["mr"])
        self.grade_tr = nn.Linear(1, GRADES["tr"])

    def forward(self, x):
        h = F.relu(self.frame(x))
        h = self.pool(self.mix(h))
        h = self.maps(F.relu(self.tone(h)))
        flat = h.flatten(1)
        views = self.view(flat).view(-1, S, len(VIEWS)).amax(dim=1)
        sev = self.valve(self.region(flat))
        out = {"views": views}
        for i, (name, head) in enumerate((("as", self.grade_as), ("mr", self.grade_mr), ("tr", self.grade_tr))):
            s = sev[:, i : i + 1]
            out[f"{name}_bin"] = torch.cat([torch.zeros_like(s), s], dim=1)
            out[f"{name}_multi"] = head(s)
        return out


def build_model() -> nn.Module:
    return HandWrittenEcho()


# ----------------------------------------------------------------------------------------------- template drawing
def _grid():
    c = (torch.arange(G, dtype=torch.float32) + 0.5) / G
    v, u = torch.meshgrid(c, c, indexing="ij")
    return u, v


def _sector(u, v, v0, L, half_deg=40.0):
    """Canonical ultrasound fan: apex at (0.5, v0), radius L (in v units), half-angle 40 degrees."""
    du, dv = u - 0.5, v - v0
    r = torch.sqrt(du ** 2 + dv ** 2)
    ang = torch.atan2(du.abs(), dv.clamp(min=1e-6)) * 180.0 / math.pi
    return ((r <= L) & (dv > 0) & (ang <= half_deg)).float()


class _Canvas:
    """Draw signed blobs and lines in heart-relative coords (a, d): a = across (0..1 screen), d = depth (0 apex..1)."""

    def __init__(self, v0, L):
        self.u, self.v = _grid()
        self.v0, self.L = v0, L
        self.d = (self.v - v0) / L
        self.a = 0.5 + (self.u - 0.5) / (L / 0.78)   # lateral extent scales with depth setting
        self.img = torch.zeros(G, G)

    def blob(self, a, d, sa, sd, w):
        self.img += w * torch.exp(-0.5 * (((self.a - a) / sa) ** 2 + ((self.d - d) / sd) ** 2))

    def line(self, a0, d0, a1, d1, s, w, n=12):
        for k in range(n):
            t = k / (n - 1)
            self.blob(a0 + t * (a1 - a0), d0 + t * (d1 - d0), s, s, w / n * 4)

    def ring(self, a, d, rad, s, w, n=16):
        for k in range(n):
            th = 2 * math.pi * k / n
            self.blob(a + rad * math.cos(th), d + rad * math.sin(th), s, s, w / n * 4)

    def finish(self):
        mask = _sector(self.u, self.v, self.v0, self.L)
        t = self.img * mask
        t = (t - (t.sum() / mask.sum()) * mask)       # zero mean inside the fan: overall gain cancels
        return t / t.norm().clamp(min=1e-6)


# Positive = blood (dark) expected, negative = tissue (bright) expected.
def _a4c(c):
    c.blob(0.41, 0.36, 0.06, 0.14, 1.0)    # RV (screen left)
    c.blob(0.59, 0.36, 0.06, 0.14, 1.0)    # LV (screen right)
    c.blob(0.37, 0.78, 0.08, 0.09, 1.0)    # RA
    c.blob(0.63, 0.78, 0.08, 0.09, 1.0)    # LA
    c.line(0.50, 0.10, 0.50, 0.66, 0.025, -1.4)   # interventricular + interatrial septum (crux)
    c.line(0.30, 0.62, 0.70, 0.62, 0.025, -0.6)   # AV valve plane
    c.line(0.50, 0.06, 0.29, 0.58, 0.03, -0.8)    # RV free wall
    c.line(0.50, 0.06, 0.71, 0.58, 0.03, -0.8)    # LV lateral wall


def _a2c(c):
    c.blob(0.50, 0.38, 0.08, 0.15, 1.3)    # LV: one central chamber, no septum down the middle
    c.blob(0.50, 0.80, 0.09, 0.08, 1.0)    # LA
    c.line(0.50, 0.06, 0.33, 0.62, 0.03, -0.9)    # inferior wall
    c.line(0.50, 0.06, 0.67, 0.62, 0.03, -0.9)    # anterior wall
    c.blob(0.18, 0.75, 0.06, 0.10, -0.4)          # no right heart: lateral far field is tissue / lung
    c.blob(0.82, 0.75, 0.06, 0.10, -0.4)


def _a3c(c):
    c.blob(0.50, 0.36, 0.075, 0.14, 1.2)   # LV
    c.blob(0.42, 0.80, 0.08, 0.08, 1.0)    # LA (posterior, screen left)
    c.blob(0.65, 0.70, 0.05, 0.08, 1.0)    # LVOT / aortic root (screen right)
    c.line(0.50, 0.06, 0.33, 0.62, 0.03, -0.9)    # inferolateral wall
    c.line(0.50, 0.06, 0.64, 0.52, 0.03, -0.9)    # anteroseptal wall
    c.blob(0.54, 0.68, 0.03, 0.04, -0.6)          # aorto-mitral continuity / anterior leaflet
    c.blob(0.78, 0.66, 0.04, 0.08, -0.5)          # anterior aortic wall / RVOT tissue


def _plax(c):
    # Heart lies across the screen: apex to the left, aorta and LA to the right.
    c.line(0.20, 0.06, 0.80, 0.06, 0.04, -0.8)    # chest wall / near field
    c.line(0.35, 0.21, 0.75, 0.21, 0.05, 0.8)     # RV (outflow) band
    c.line(0.22, 0.38, 0.66, 0.31, 0.03, -1.3)    # interventricular septum
    c.line(0.20, 0.52, 0.62, 0.48, 0.06, 1.4)     # LV cavity, long axis horizontal
    c.blob(0.74, 0.40, 0.06, 0.05, 0.9)           # aortic root
    c.blob(0.73, 0.64, 0.08, 0.08, 0.9)           # left atrium
    c.line(0.20, 0.69, 0.62, 0.66, 0.03, -1.5)    # posterior wall + pericardium (brightest echo)
    c.line(0.66, 0.52, 0.82, 0.52, 0.025, -0.5)   # posterior aortic wall / aortic valve plane


def _psax(c):
    c.blob(0.50, 0.55, 0.09, 0.10, 1.4)           # round LV cavity (mitral orifice level)
    c.ring(0.50, 0.55, 0.17, 0.035, -1.4)         # circular myocardium all around
    c.line(0.30, 0.27, 0.62, 0.25, 0.04, 0.8)     # RV crescent above / left
    c.line(0.30, 0.86, 0.70, 0.86, 0.04, -0.8)    # posterior pericardium


DRAW = [_a2c, _a3c, _a4c, _psax, _plax]

# Logit scale per view template (template is unit-norm; D in [-1, 1], a perfect match gives ~sqrt(cells) ~ 10).
VIEW_SCALE = 0.3


def _view_weight():
    W = torch.zeros(S, len(VIEWS), 5, G, G)
    for p, (v0, L) in enumerate(PLACEMENTS):
        for k, draw in enumerate(DRAW):
            c = _Canvas(v0, L)
            draw(c)
            W[p, k, 0] = c.finish() * VIEW_SCALE   # reads the D map channel
    return W.reshape(S * len(VIEWS), 5 * G * G)


def _region_weight():
    """Region-averaging weights over the (D, blood, tissue, motion, calc) maps."""
    u, v = _grid()
    n = G * G
    W = torch.zeros(R, 5, G, G)
    W[0, 4] = 1.0 / n                      # calc: mean calcium-bright excess
    W[1, 1] = 1.0 / n                      # blood: fraction of canvas that is blood pool
    W[2, 2] = 1.0 / n                      # tissue fraction
    W[3, 3] = 1.0 / n                      # motion
    W[4, 1] = W[4, 2] = 1.0 / n            # sector proxy (blood + tissue)
    W[5, 1] = (u < 0.5).float() / n        # blood on screen left (right heart in apical views)
    W[6, 1] = (v > 0.55).float() / n       # deep blood (atria in apical views)
    W[7, 2] = ((v > 0.25) & (v < 0.65)).float() / n   # mid-depth tissue (wall thickness)
    return W.reshape(R, 5 * G * G)


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()

        # frame: ch0 mean frame; ch1..31 = I[t+1]-I[t]; ch32..62 = I[t]-I[t+1]; ch63..94 = I[t] - CALC_LEVEL.
        fw = model.frame.weight[:, :, 0, 0]
        fw[0, :] = 1.0 / T
        for t in range(T - 1):
            fw[1 + t, t + 1], fw[1 + t, t] = 1.0, -1.0
            fw[T + t, t + 1], fw[T + t, t] = -1.0, 1.0
        for t in range(T):
            fw[2 * T - 1 + t, t] = 1.0
        model.frame.bias[2 * T - 1 :] = -CALC_LEVEL

        # mix: m = mean; motion = mean |diff|; calc = mean over frames of ReLU(I - 0.70) (scaled to ~[0, 1]).
        mw = model.mix.weight[:, :, 0, 0]
        mw[0, 0] = 1.0
        mw[1, 1 : 2 * T - 1] = 1.0 / (T - 1)
        mw[2, 2 * T - 1 :] = 1.0 / (T * (1.0 - CALC_LEVEL))

        # tone: ReLU ramps on m (ch0..5), pass-through of motion (6) and calc (7).
        tw, tb = model.tone.weight[:, :, 0, 0], model.tone.bias
        for i, a in enumerate((SECTOR_ON, BLOOD_FULL, BLOOD_END, BLOOD_OFF, TISSUE_ON, TISSUE_FULL)):
            tw[i, 0], tb[i] = 1.0, -a
        tw[6, 1] = 1.0
        tw[7, 2] = 1.0

        # maps: blood = trapezoid(m), tissue = clipped ramp(m), D = blood - tissue.
        qw = model.maps.weight[:, :, 0, 0]
        up, down = 1.0 / (BLOOD_FULL - SECTOR_ON), 1.0 / (BLOOD_OFF - BLOOD_END)
        blood = torch.tensor([up, -up, -down, down, 0, 0, 0, 0])
        tissue = torch.tensor([0, 0, 0, 0, 1.0, -1.0, 0, 0]) / (TISSUE_FULL - TISSUE_ON)
        qw[0] = blood - tissue
        qw[1] = blood
        qw[2] = tissue
        qw[3, 6] = 1.0
        qw[4, 7] = 1.0

        model.view.weight.copy_(_view_weight())
        model.region.weight.copy_(_region_weight())

        # Valve scores (positive => moderate-or-worse), from B-mode surrogates only (no Doppler in the input):
        #   AS: calcified, bright aortic valve/annulus (calc) and concentric LV hypertrophy (mid-depth tissue).
        #   MR: dilated left heart (more blood pool, especially deep = LA) and a hypokinetic LV (less motion).
        #   TR: dilated right heart (blood on screen left in apical views) and dilated RA (deep blood).
        # Units: calc ~ 0.002..0.02, blood/tissue fractions ~ 0.05..0.3, motion ~ 0.01..0.06 (canvas averages).
        vw, vb = model.valve.weight, model.valve.bias
        ix = {n: i for i, n in enumerate(REGIONS)}
        vw[0, ix["calc"]], vw[0, ix["tissue_mid"]] = 150.0, 6.0
        vb[0] = -150.0 * 0.006 - 6.0 * 0.08 - 0.8
        vw[1, ix["blood"]], vw[1, ix["blood_deep"]], vw[1, ix["motion"]] = 6.0, 10.0, -25.0
        vb[1] = -6.0 * 0.15 - 10.0 * 0.07 + 25.0 * 0.03 - 0.6
        vw[2, ix["blood_left"]], vw[2, ix["blood_deep"]] = 12.0, 6.0
        vb[2] = -12.0 * 0.08 - 6.0 * 0.07 - 1.2

        # Ordinal grades: logit_k = k*s - sum_{j<k} t_j, so grade k wins where t_{k-1} < s < t_k.
        # The Moderate threshold equals 0 so the graded head agrees with the binary head.
        _ordinal(model.grade_as, [-1.6, 0.0, 1.0])            # Normal | Mild | Moderate | Severe
        _ordinal(model.grade_mr, [-2.4, -1.2, 0.0, 1.0])      # Normal | Trace | Mild | Moderate | Severe
        _ordinal(model.grade_tr, [-2.4, -1.2, 0.0, 1.0])


def _ordinal(head: nn.Linear, thresholds):
    cum = 0.0
    for k in range(len(thresholds) + 1):
        head.weight[k, 0] = float(k)
        head.bias[k] = -cum
        if k < len(thresholds):
            cum += thresholds[k]
```

</details>
