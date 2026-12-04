# Programming · open_torch_views_valves · opus55hand10m

|  |  |
|---|---|
| Experiment | open_torch_views_valves |
| Arm / run | independent/views_valves_opus55hand10m_20261127T041714Z_d444ae |
| Writer | opus55hand10m |
| Task | all_in_one |

## Test AUROC by round

| Test set | Round | AUROC |
|---|---|---|
| severity_as | 0 | 0.51 |
| severity_as | 0 | 0.50 |
| severity_mr | 0 | 0.47 |
| severity_mr | 0 | 0.49 |
| severity_tr | 0 | 0.52 |
| severity_tr | 0 | 0.47 |
| views_cardiobench | 0 | 0.69 |
| views_private (5) | 0 | 0.62 |

## Round 0

<details><summary>Code written: model.py</summary>

```python
"""Hand-written echo network for view classification and AS / MR / TR severity, every weight written by hand.

No training data, no pretrained weights, no gradient descent and no fitting were used. Every number below comes from
textbook echocardiographic anatomy and ultrasound physics. Image coordinates: u = column / 224 (0 = screen left),
v = row / 224 (0 = top, where the transducer is).

Network (generic layers; the task knowledge lives in the weights):
  stats  Conv2d(32 -> 3, 1x1) + ReLU    mean frame m and two ramps that mark the ultrasound sector
  norm   SectorNorm                     divides the clip by its mean in-sector brightness g (gain invariance)
  frame  Conv2d(32 -> 95, 1x1) + ReLU   on x / g: mean frame, +/- frame differences, per-frame bright excess
  mix    Conv2d(95 -> 3, 1x1)           relative intensity m', motion |dI/dt|, calcium-bright excess c
  pool   AvgPool2d(4)                   224 -> 56 x 56 grid
  tone   Conv2d(4 -> 7, 1x1) + ReLU     intensity ramps on m', sector, motion, calcium
  comb   Conv2d(7 -> 6, 1x1) + ReLU     blood = sector AND dark (min via ReLU)
  maps   Conv2d(6 -> 5, 1x1)            D = blood - tissue, blood, tissue, motion, calcium
  view   Linear(56*56 -> 5*S)           anatomical templates on D at S = 600 placements; max over placements
  region Linear(5*56*56 -> F)           per-view chamber / wall / valve region averages
  valve  Linear(F -> 5*3)               a severity score per (view, valve)
  gate   Linear(5 -> 5)                 view logits -> softmax weights; valve score = sum_view p(view) * score
  grade_* Linear(1 -> K)                ordinal grade logits from each valve score (cumulative thresholds)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

T = 32
IMG = 224
POOL = 4
G = IMG // POOL                     # 56
VIEWS = ["A2C", "A3C", "A4C", "PSAX Mitral", "PLAX Standard"]
NV = len(VIEWS)
VALVES = ["as", "mr", "tr"]
GRADES = {"as": 4, "mr": 5, "tr": 5}

# Placements of the heart inside the image: apex row, sector depth, heart tilt about the apex, sideways offset.
APEX_ROWS = (0.00, 0.05, 0.10, 0.15, 0.20, 0.25)
DEPTHS = (0.60, 0.70, 0.80, 0.90, 1.00)
TILTS_DEG = (-12.0, -6.0, 0.0, 6.0, 12.0)
SHIFTS = (-0.06, -0.02, 0.02, 0.06)
PLACEMENTS = [(v0, L, th, sh) for v0 in APEX_ROWS for L in DEPTHS for th in TILTS_DEG for sh in SHIFTS]
S = len(PLACEMENTS)                 # 600

# Intensities. Absolute (raw [0,1]) for the sector edge; everything else relative to g, the mean in-sector brightness.
SECTOR_LO, SECTOR_HI = 0.008, 0.025
BLOOD_FULL, BLOOD_OFF = 0.35, 0.80      # blood pool: below ~1/3 of the sector mean
TISSUE_ON, TISSUE_FULL = 0.80, 1.80     # myocardium / valves / pericardium: brighter than the sector mean
CALC_ON, CALC_SPAN = 2.5, 2.0           # calcium: per-frame pixels above 2.5x the sector mean
VIEW_SCALE = 0.15
GATE_SHARPNESS = 3.0


class SectorNorm(nn.Module):
    """x / g, with g = sum(m) / sum(sector) per clip: a masked mean normalisation (like LayerNorm without centring)."""

    def forward(self, x, m, sector):
        g = m.sum(dim=(1, 2, 3)) / (sector.sum(dim=(1, 2, 3)) + 1.0)
        return x / g.clamp(min=0.02).view(-1, 1, 1, 1)


class HandWrittenEcho(nn.Module):
    def __init__(self):
        super().__init__()
        self.stats = nn.Conv2d(T, 3, 1)
        self.norm = SectorNorm()
        self.frame = nn.Conv2d(T, 1 + 2 * (T - 1) + T, 1)
        self.mix = nn.Conv2d(1 + 2 * (T - 1) + T, 3, 1)
        self.pool = nn.AvgPool2d(POOL)
        self.tone = nn.Conv2d(4, 7, 1)
        self.comb = nn.Conv2d(7, 6, 1)
        self.maps = nn.Conv2d(6, 5, 1)
        self.view = nn.Linear(G * G, NV * S)
        self.region = nn.Linear(5 * G * G, len(FEATURES))
        self.valve = nn.Linear(len(FEATURES), NV * len(VALVES))
        self.gate = nn.Linear(NV, NV)
        self.grade_as = nn.Linear(1, GRADES["as"])
        self.grade_mr = nn.Linear(1, GRADES["mr"])
        self.grade_tr = nn.Linear(1, GRADES["tr"])

    def forward(self, x):
        st = F.relu(self.stats(x))
        sector = st[:, 1:2] - st[:, 2:3]                      # 0 outside the fan, 1 inside (scaled below)
        h = F.relu(self.frame(self.norm(x, st[:, 0:1], sector)))
        h = torch.cat([self.mix(h), sector], dim=1)
        h = self.maps(F.relu(self.comb(F.relu(self.tone(self.pool(h))))))
        views = self.view(h[:, 0].flatten(1)).view(-1, S, NV).amax(dim=1)
        per_view = self.valve(self.region(h.flatten(1))).view(-1, NV, len(VALVES))
        p = torch.softmax(self.gate(views), dim=1).unsqueeze(2)
        sev = (p * per_view).sum(dim=1)
        out = {"views": views}
        for i, (name, head) in enumerate((("as", self.grade_as), ("mr", self.grade_mr), ("tr", self.grade_tr))):
            s = sev[:, i : i + 1]
            out[f"{name}_bin"] = torch.cat([torch.zeros_like(s), s], dim=1)
            out[f"{name}_multi"] = head(s)
        return out


def build_model() -> nn.Module:
    return HandWrittenEcho()


# ----------------------------------------------------------------------------------------------- drawing helpers
def _grid():
    c = (torch.arange(G, dtype=torch.float32) + 0.5) / G
    v, u = torch.meshgrid(c, c, indexing="ij")
    return u, v


U, V = _grid()


def _fan(v0, L, half_deg=40.0):
    du, dv = U - 0.5, V - v0
    r = torch.sqrt(du ** 2 + dv ** 2)
    ang = torch.atan2(du.abs(), dv.clamp(min=1e-6)) * 180.0 / math.pi
    return ((r <= L) & (dv > 0) & (ang <= half_deg)).float()


class _Canvas:
    """Signed drawing in heart coordinates (a, d): a = across (0..1, 0.5 = apex line), d = depth (0 apex .. 1).

    The heart frame is placed at apex (0.5 + shift, v0), scaled by sector depth L and tilted by `tilt` degrees.
    """

    def __init__(self, v0=0.10, L=0.78, tilt=0.0, shift=0.0):
        th = math.radians(tilt)
        du, dv = U - (0.5 + shift), V - v0
        ru = math.cos(th) * du - math.sin(th) * dv
        rv = math.sin(th) * du + math.cos(th) * dv
        self.a = 0.5 + ru / (L / 0.78)
        self.d = rv / L
        self.v0, self.L = v0, L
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

    def template(self):
        mask = _fan(self.v0, self.L)
        t = self.img * mask
        t = t - (t.sum() / mask.sum()) * mask          # zero mean inside the fan: overall darkness cancels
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

# Region features: (name, map channel, view, a, d, sigma_a, sigma_d). Channels: 1 blood, 2 tissue, 4 calcium.
B, TI, CA = 1, 2, 4
FEATURES = [
    ("a4c_lv", B, "A4C", 0.59, 0.36, 0.05, 0.12), ("a4c_rv", B, "A4C", 0.41, 0.36, 0.05, 0.12),
    ("a4c_la", B, "A4C", 0.63, 0.78, 0.07, 0.08), ("a4c_ra", B, "A4C", 0.37, 0.78, 0.07, 0.08),
    ("a2c_lv", B, "A2C", 0.50, 0.38, 0.07, 0.13), ("a2c_la", B, "A2C", 0.50, 0.80, 0.08, 0.07),
    ("a3c_lv", B, "A3C", 0.50, 0.36, 0.07, 0.12), ("a3c_la", B, "A3C", 0.42, 0.80, 0.07, 0.07),
    ("a3c_avc", CA, "A3C", 0.60, 0.64, 0.05, 0.05), ("a3c_ivs", TI, "A3C", 0.62, 0.35, 0.03, 0.12),
    ("plax_lv", B, "PLAX Standard", 0.42, 0.50, 0.15, 0.05), ("plax_rv", B, "PLAX Standard", 0.55, 0.21, 0.15, 0.04),
    ("plax_la", B, "PLAX Standard", 0.73, 0.64, 0.06, 0.06), ("plax_ao", B, "PLAX Standard", 0.74, 0.40, 0.05, 0.04),
    ("plax_avc", CA, "PLAX Standard", 0.72, 0.44, 0.06, 0.06), ("plax_ivs", TI, "PLAX Standard", 0.44, 0.345, 0.15, 0.025),
    ("plax_pw", TI, "PLAX Standard", 0.41, 0.675, 0.15, 0.025),
    ("psax_lv", B, "PSAX Mitral", 0.50, 0.55, 0.08, 0.08), ("psax_rv", B, "PSAX Mitral", 0.46, 0.26, 0.12, 0.04),
    ("calc_all", CA, None, None, None, None, None),
]
FIX = {name: i for i, (name, *_) in enumerate(FEATURES)}

# Valve scores per view: {(view, valve): (bias, {feature: weight})}. Positive => Moderate or worse.
# Unlisted (view, valve) pairs fall back to PRIOR: that valve cannot be judged in that view.
PRIOR = -1.0
SCORES = {
    # Biases sit halfway between a normal heart and a diseased one, both drawn as synthetic anatomy (no patient data),
    # so a normal heart scores about -1 and a clearly diseased one about +1.
    # MR: a dilated left atrium (as large as the LV in the same view) is the B-mode footprint of significant MR.
    ("A4C", "mr"): (10.0 * 0.08, {"a4c_la": 10.0, "a4c_lv": -10.0}),
    ("A2C", "mr"): (10.0 * 0.17, {"a2c_la": 10.0, "a2c_lv": -10.0}),
    ("A3C", "mr"): (10.0 * 0.16, {"a3c_la": 10.0, "a3c_lv": -10.0}),
    ("PLAX Standard", "mr"): (-10.0 * 0.47, {"plax_la": 10.0}),
    # TR: right heart (RV, RA) as large as the left heart (RV/LV > 1, RA > LA), or a large RV in PSAX / PLAX.
    ("A4C", "tr"): (-5.0 * 0.20, {"a4c_rv": 5.0, "a4c_lv": -5.0, "a4c_ra": 5.0, "a4c_la": -5.0}),
    ("PSAX Mitral", "tr"): (-10.0 * 0.31, {"psax_rv": 10.0}),
    ("PLAX Standard", "tr"): (-10.0 * 0.31, {"plax_rv": 10.0}),
    # AS: a bright, calcified aortic valve, plus septal hypertrophy; elsewhere only global calcium (MAC, annulus).
    ("PLAX Standard", "as"): (-60.0 * 0.017 - 2.0 * 0.16, {"plax_avc": 60.0, "plax_ivs": 2.0}),
    ("A3C", "as"): (-60.0 * 0.017 - 2.0 * 0.24, {"a3c_avc": 60.0, "a3c_ivs": 2.0}),
    ("A4C", "as"): (-1.2, {"calc_all": 40.0}),
    ("A2C", "as"): (-1.2, {"calc_all": 40.0}),
    ("PSAX Mitral", "as"): (-1.2, {"calc_all": 40.0}),
}


def _view_weight():
    W = torch.zeros(S, NV, G * G)
    for p, (v0, L, th, sh) in enumerate(PLACEMENTS):
        for k, draw in enumerate(DRAW):
            c = _Canvas(v0, L, th, sh)
            draw(c)
            W[p, k] = c.template().flatten() * VIEW_SCALE
    return W.reshape(S * NV, G * G)


def _region_weight():
    """Each feature is the weighted average of one map over its region (weights sum to 1), averaged over apex rows."""
    W = torch.zeros(len(FEATURES), 5, G, G)
    for i, (_, ch, view, a, d, sa, sd) in enumerate(FEATURES):
        if view is None:
            W[i, ch] = _fan(0.10, 0.85) / _fan(0.10, 0.85).sum()
            continue
        acc = torch.zeros(G, G)
        for v0 in (0.04, 0.10, 0.16):
            c = _Canvas(v0, 0.78)
            c.blob(a, d, sa, sd, 1.0)
            acc += c.img
        W[i, ch] = acc / acc.sum()
    return W.reshape(len(FEATURES), 5 * G * G)


def _ordinal(head: nn.Linear, thresholds):
    """logit_k = k*s - sum_{j<k} t_j: grade k wins where t_{k-1} < s < t_k."""
    cum = 0.0
    for k in range(len(thresholds) + 1):
        head.weight[k, 0] = float(k)
        head.bias[k] = -cum
        if k < len(thresholds):
            cum += thresholds[k]


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()

        # stats: m = mean frame; ramps relu(m - 0.008), relu(m - 0.025) -> sector = (r1 - r2) / 0.017 in [0, 1].
        sw, sb = model.stats.weight[:, :, 0, 0], model.stats.bias
        scale = 1.0 / (SECTOR_HI - SECTOR_LO)
        sw[0, :] = 1.0 / T
        sw[1, :], sb[1] = scale / T, -scale * SECTOR_LO
        sw[2, :], sb[2] = scale / T, -scale * SECTOR_HI

        # frame (on x / g): ch0 mean; ch1..31 I[t+1]-I[t]; ch32..62 I[t]-I[t+1]; ch63..94 I[t] - CALC_ON.
        fw, fb = model.frame.weight[:, :, 0, 0], model.frame.bias
        fw[0, :] = 1.0 / T
        for t in range(T - 1):
            fw[1 + t, t + 1], fw[1 + t, t] = 1.0, -1.0
            fw[T + t, t + 1], fw[T + t, t] = -1.0, 1.0
        for t in range(T):
            fw[2 * T - 1 + t, t] = 1.0
        fb[2 * T - 1 :] = -CALC_ON

        # mix: m' = relative mean; motion = mean |diff|; calc = mean over frames of ReLU(I/g - 3) / 2.
        mw = model.mix.weight[:, :, 0, 0]
        mw[0, 0] = 1.0
        mw[1, 1 : 2 * T - 1] = 1.0 / (T - 1)
        mw[2, 2 * T - 1 :] = 1.0 / (T * CALC_SPAN)

        # tone (inputs m', motion, calc, sector): r1 = relu(m'-0.35), r2 = relu(m'-0.80), r3 = relu(m'-0.80),
        # r4 = relu(m'-1.80), sector, motion, calc.
        tw, tb = model.tone.weight[:, :, 0, 0], model.tone.bias
        for i, a in enumerate((BLOOD_FULL, BLOOD_OFF, TISSUE_ON, TISSUE_FULL)):
            tw[i, 0], tb[i] = 1.0, -a
        tw[4, 3] = 1.0
        tw[5, 1] = 1.0
        tw[6, 2] = 1.0

        # comb: k = relu(sector - dark), dark = 1 - (r1 - r2) / 0.45; then pass sector, r3, r4, motion, calc.
        # blood = sector - k = min(sector, dark).
        cw, cb = model.comb.weight[:, :, 0, 0], model.comb.bias
        span = BLOOD_OFF - BLOOD_FULL
        cw[0, 4], cw[0, 0], cw[0, 1], cb[0] = 1.0, 1.0 / span, -1.0 / span, -1.0
        cw[1, 4] = 1.0
        cw[2, 2] = 1.0
        cw[3, 3] = 1.0
        cw[4, 5] = 1.0
        cw[5, 6] = 1.0

        # maps: blood = sector - k; tissue = (r3 - r4) / 1.0; D = blood - tissue; motion; calcium.
        qw = model.maps.weight[:, :, 0, 0]
        tspan = TISSUE_FULL - TISSUE_ON
        blood = torch.tensor([-1.0, 1.0, 0, 0, 0, 0])
        tissue = torch.tensor([0, 0, 1.0, -1.0, 0, 0]) / tspan
        qw[0], qw[1], qw[2] = blood - tissue, blood, tissue
        qw[3, 4] = 1.0
        qw[4, 5] = 1.0

        model.view.weight.copy_(_view_weight())
        model.region.weight.copy_(_region_weight())

        vw, vb = model.valve.weight, model.valve.bias
        for k, view in enumerate(VIEWS):
            for j, valve in enumerate(VALVES):
                row = k * len(VALVES) + j
                bias, ws = SCORES.get((view, valve), (PRIOR, {}))
                vb[row] = bias
                for name, w in ws.items():
                    vw[row, FIX[name]] = w

        model.gate.weight.copy_(torch.eye(NV) * GATE_SHARPNESS)

        _ordinal(model.grade_as, [-1.6, 0.0, 1.0])            # Normal | Mild | Moderate | Severe
        _ordinal(model.grade_mr, [-2.4, -1.2, 0.0, 1.0])      # Normal | Trace | Mild | Moderate | Severe
        _ordinal(model.grade_tr, [-2.4, -1.2, 0.0, 1.0])
```

</details>
