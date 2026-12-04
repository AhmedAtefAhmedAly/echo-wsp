# Programming · open_torch_opus55_geometry · opus55geom

|  |  |
|---|---|
| Experiment | open_torch_opus55_geometry |
| Arm / run | independent/opus55_geometry_opus55geom_20261127T050522Z_00a062 |
| Writer | opus55geom |
| Task | all_in_one |

## Test AUROC by round

| Test set | Round | AUROC |
|---|---|---|
| severity_as | 0 | 0.46 |
| severity_as | 0 | 0.51 |
| severity_mr | 0 | 0.54 |
| severity_mr | 0 | 0.53 |
| severity_tr | 0 | 0.59 |
| severity_tr | 0 | 0.53 |
| views_cardiobench | 0 | 0.73 |
| views_private (5) | 0 | 0.68 |

## Round 0

<details><summary>Code written: model.py</summary>

```python
"""Hand-written echo network that reads view and valve disease from the *geometry* of the dark blood pools.

No training data, no pretrained weights, no gradient descent and no fitting. Every weight is drawn below from
echocardiographic anatomy: what shape the blood pool takes in each standard view, and which chamber grows when a
valve fails. Image coordinates: u = column / 224 (0 = screen left), v = row / 224 (0 = top, the transducer).

Where the views differ, as cavity shape:
  PSAX Mitral    one ROUND dark cavity inside a bright ring of myocardium
  PLAX Standard  a HORIZONTAL dark cavity between two bright horizontal bands (septum above, posterior wall below);
                 edges in the image run mostly horizontally
  apical views   VERTICAL dark cavities hanging from the apex at the top; edges run mostly vertically (walls, septum)
    A4C          two dark chambers side by side at ventricle level (RV | septum | LV), and again at atrial level
    A3C          one dark ventricle, but two dark pools side by side at the base (LA and the LV outflow / aortic root)
    A2C          one dark ventricle and one dark atrium below it, no second chamber at either level

Where the valve disease shows on B-mode (no Doppler):
  MR  volume overload -> the left atrium dilates: more of the blood sits at atrial depth than at ventricle depth
  TR  volume overload -> the right heart dilates: in A4C the screen-left chambers (RV, RA) catch up with the left ones
  AS  a calcified aortic valve and annulus: persistent, very bright echoes (several times the mean tissue brightness)
  Elsewhere a valve is judged from overall chamber dilation (MR, TR) or global calcium (AS), with less weight.

Network:
  pool    AvgPool2d(4) on the mean, max and motion frames            224 -> 56 x 56
  sector  where the fan ever shows signal, closed over the dark pools   ultrasound field mask, then eroded
  maps    blood = dark within the sector, tissue = bright, relative to the clip's mean in-sector brightness
  smooth  Conv2d(1 -> 1, 7x7) Gaussian; grad Conv2d(1 -> 2, 3x3) Sobel  -> edge orientation (horizontal vs vertical)
  shape   Conv2d(1 -> 23, 41x41) centre-surround kernels on the blood map: dark core, bright surround;
          3 round disks + ellipses elongated at 10 angles x 2 sizes; max over positions inside the fan
  band    row weights for ventricle depth and atrial depth -> 1-D across-screen blood profiles
  pair    Conv1d(1 -> 9, 21) left lobe / centre / right lobe at 3 separations: "two dark pools with tissue between"
  region  weight maps for upper / lower / screen-left / screen-right / whole sector
  family  Linear(8 -> 3)       apical / PSAX / PLAX logits from cavity shape and edge orientation
  apical  Linear(8 -> 3)       A2C / A3C / A4C given apical, from the pair scores (log-softmax, added to apical)
  valve   Linear(6 -> 5*3)     a severity score per (view, valve); mixed by the view softmax
  grade_* Linear(1 -> K)       ordinal grade logits from each valve score (cumulative thresholds)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

T = 32
IMG = 224
POOL = 4
G = IMG // POOL                         # 56: working grid
VIEWS = ["A2C", "A3C", "A4C", "PSAX Mitral", "PLAX Standard"]
NV = len(VIEWS)
VALVES = ["as", "mr", "tr"]
GRADES = {"as": 4, "mr": 5, "tr": 5}

# ------------------------------------------------------------------ constants written into `const` (one vector)
CONST = {
    "sector_on": 0.030,     # a pixel belongs to the fan if its brightest frame exceeds ~3% of full scale
    "sector_w": 0.008,
    "blood_mid": 0.50,      # blood pool: below half of the mean in-sector brightness
    "blood_w": 0.10,
    "tissue_mid": 1.30,     # myocardium, valves, pericardium: brighter than the mean
    "tissue_w": 0.20,
    "calc_mid": 3.20,       # calcium: persistently above ~3x the mean (brighter than any normal myocardium)
    "calc_w": 0.25,
}
CNAMES = list(CONST)
CI = {n: i for i, n in enumerate(CNAMES)}

# Centre-surround shape kernels on the 56 grid (pixels). Core = dark blood, surround ring (1..1.6x) = not blood.
DISK_R = (5.0, 7.0, 9.0)                # PSAX LV at the mitral level: ~1/4 to 1/3 of the image across
ELL_AB = ((4.5, 10.0), (6.0, 13.0))     # apical LV / PLAX LV: about 2.2 : 1 long : short
ANG_VERT = (-30.0, -15.0, 0.0, 15.0, 30.0)      # long axis measured from vertical (apical: apex up, heart tilts)
ANG_HORZ = (60.0, 75.0, 90.0, 105.0, 120.0)      # long axis near horizontal (PLAX, LV runs across the screen)
SURROUND = 1.35
# Where each family's cavity centre may sit: (v range, u range) as fractions of the image.
WHERE = {"vert": ((0.15, 0.55), (0.25, 0.75)), "disk": ((0.25, 0.65), (0.25, 0.75)),
         "horz": ((0.25, 0.65), (0.15, 0.75))}
WHERE_OFF = -2.0
KS = 41
SHAPES = ([("disk", r, r, 0.0) for r in DISK_R]
          + [("vert", a, b, th) for a, b in ELL_AB for th in ANG_VERT]
          + [("horz", a, b, th) for a, b in ELL_AB for th in ANG_HORZ])
NK = len(SHAPES)

# Depth bands (fractions of the image height) for apical views with the apex at the top.
BAND_UP = (0.18, 0.48)                  # ventricles
BAND_LO = (0.56, 0.86)                  # atria (and, in A3C, the LV outflow / aortic root)
PAIR_SEPS = (4, 6, 8)                   # half-distance between the two dark lobes, pixels (septum to chamber centre)
PAIR_K = 21
PAIR_CENTRE = (0.30, 0.70)              # the dividing wall must sit in the middle of the screen

# View logits in two stages: p(view) = p(family) * p(view | apical). Family logits from cavity shape and edge
# orientation; the apical sub-logits from the pair scores. Rows: weights on FEATS (the last column is a bias).
FEATS = ["vert", "disk", "horz", "edge_h", "pair_up", "pair_lo", "shape_any", "one"]
FAMILIES = ["apical", "PSAX Mitral", "PLAX Standard"]
FAMILY_W = {
    "apical":        {"vert": 8.0, "edge_h": -5.0},     # vertical cavity, vertical walls
    "PSAX Mitral":   {"disk": 8.0},                     # round cavity, no preferred edge direction
    "PLAX Standard": {"horz": 8.0, "edge_h": 5.0},      # horizontal cavity, horizontal walls
}
PAIR_UP_ON, PAIR_LO_ON = 0.7, 0.1                       # a clear second ventricle; a second pool at the base
APICAL_W = {
    "A2C": {},                                          # the reference: one ventricle, one atrium
    "A3C": {"pair_lo": 5.0, "pair_up": -3.0, "one": -5.0 * PAIR_LO_ON + 3.0 * PAIR_UP_ON},
    "A4C": {"pair_up": 5.0, "one": -5.0 * PAIR_UP_ON},
}

# Valve scores per view from region features; positive = Moderate or worse, about +-1 for clear cases.
VFEATS = ["la_frac", "rv_frac", "blood_frac", "calc", "one", "spare"]
PRIOR = -1.0
SCORES = {
    # MR: atrial-depth blood share. Normal apical heart ~0.35 (atria smaller than ventricles); dilated LA >= ~0.5.
    ("A4C", "mr"): {"la_frac": 12.0, "one": -12.0 * 0.44},
    ("A2C", "mr"): {"la_frac": 12.0, "one": -12.0 * 0.44},
    ("A3C", "mr"): {"la_frac": 12.0, "one": -12.0 * 0.48},          # LVOT / aorta also sits at atrial depth
    ("PLAX Standard", "mr"): {"blood_frac": 6.0, "one": -6.0 * 0.40},   # a big, round-bellied left heart
    ("PSAX Mitral", "mr"): {"blood_frac": 5.0, "one": -5.0 * 0.30},
    # TR: in A4C the screen-left (right-heart) share of the blood. Normal RV+RA ~0.40 of the four chambers.
    ("A4C", "tr"): {"rv_frac": 14.0, "one": -14.0 * 0.47},
    ("PSAX Mitral", "tr"): {"blood_frac": 4.0, "one": -4.0 * 0.32},     # a dilated RV crescent adds blood
    ("PLAX Standard", "tr"): {"blood_frac": 4.0, "one": -4.0 * 0.42},
    ("A2C", "tr"): {"blood_frac": 3.0, "one": -1.0 - 3.0 * 0.40},
    ("A3C", "tr"): {"blood_frac": 3.0, "one": -1.0 - 3.0 * 0.40},
    # AS: fraction of the fan that is persistently calcium-bright. Normal hearts: only the pericardium line, ~1%.
    ("PLAX Standard", "as"): {"calc": 60.0, "one": -60.0 * 0.025},
    ("A3C", "as"): {"calc": 60.0, "one": -60.0 * 0.025},
    ("A4C", "as"): {"calc": 45.0, "one": -45.0 * 0.030},
    ("A2C", "as"): {"calc": 45.0, "one": -45.0 * 0.030},
    ("PSAX Mitral", "as"): {"calc": 45.0, "one": -45.0 * 0.030},
}
GATE_SHARPNESS = 1.0


class GeometryEcho(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = nn.AvgPool2d(POOL)
        self.const = nn.Parameter(torch.zeros(len(CNAMES)))
        self.smooth = nn.Conv2d(1, 1, 7, padding=3, bias=False)
        self.grad = nn.Conv2d(1, 2, 3, padding=1, bias=False)
        self.shape = nn.Conv2d(1, NK, KS, padding=KS // 2, bias=False)
        self.where = nn.Parameter(torch.zeros(NK, G, G))            # additive: 0 where a kernel's cavity may sit
        self.band = nn.Parameter(torch.zeros(2, G))                  # row weights: ventricle depth, atrial depth
        self.centre = nn.Parameter(torch.zeros(G))                  # additive mask: where a dividing wall may sit
        self.pair = nn.Conv1d(1, 3 * len(PAIR_SEPS), PAIR_K, padding=PAIR_K // 2, bias=False)
        self.region = nn.Parameter(torch.zeros(5, G, G))            # up, lo, left, right, all
        self.family = nn.Linear(len(FEATS), len(FAMILIES), bias=False)
        self.apical = nn.Linear(len(FEATS), 3, bias=False)
        self.valve = nn.Linear(len(VFEATS), NV * len(VALVES), bias=False)
        self.gate = nn.Linear(NV, NV, bias=False)
        self.grade_as = nn.Linear(1, GRADES["as"])
        self.grade_mr = nn.Linear(1, GRADES["mr"])
        self.grade_tr = nn.Linear(1, GRADES["tr"])

    def c(self, name):
        return self.const[CI[name]]

    def forward(self, x):
        eps = 1e-4
        mean = self.pool(x.mean(dim=1, keepdim=True))               # (B, 1, 56, 56)
        peak = self.pool(x.amax(dim=1, keepdim=True))
        frames = self.pool(x)                                       # (B, T, 56, 56)

        lit = torch.sigmoid((peak - self.c("sector_on")) / self.c("sector_w"))
        # closing (dilate, then erode) fills the near-black blood pools, which belong to the fan too
        # (erosion treats everything beyond the image border as outside the fan)
        sector = _erode(F.max_pool2d(lit, 15, stride=1, padding=7), 15)
        inner = _erode(sector, 11)                                  # away from the fan edges
        g = (mean * sector).sum(dim=(2, 3), keepdim=True) / (sector.sum(dim=(2, 3), keepdim=True) + 1.0)
        rel = mean / g.clamp(min=0.01)                              # gain-invariant brightness, 1 = fan mean
        blood = sector * torch.sigmoid((self.c("blood_mid") - rel) / self.c("blood_w"))
        tissue = sector * torch.sigmoid((rel - self.c("tissue_mid")) / self.c("tissue_w"))
        signed = blood - tissue                                     # +1 blood, -1 bright tissue
        bright = (frames / g.clamp(min=0.01) - self.c("calc_mid")) / self.c("calc_w")
        calc = inner * torch.sigmoid(bright).mean(dim=1, keepdim=True)     # bright in (nearly) every frame

        # Edge orientation: energy of vertical intensity change (horizontal edges) vs horizontal change.
        gr = self.grad(self.smooth(rel))
        e = (gr ** 2 * inner).sum(dim=(2, 3))
        edge_h = (e[:, 1] - e[:, 0]) / (e[:, 0] + e[:, 1] + eps)    # +1 all horizontal edges, -1 all vertical

        # Cavity shape: best centre-surround response of each kernel inside the fan; strongest per family.
        # Each family looks only where its cavity sits: apical LV high and central, PSAX / PLAX LV mid-depth.
        resp = (self.shape(blood) + self.where) * inner - 2.0 * (1.0 - inner)
        r = resp.flatten(2).amax(dim=2)                             # (B, NK)
        fam = [r[:, [k for k, s in enumerate(SHAPES) if s[0] == f]].amax(dim=1) for f in ("vert", "disk", "horz")]
        best = torch.stack(fam, dim=1)                              # (B, 3)
        top = best.amax(dim=1, keepdim=True)
        rel_shape = best - top                                      # 0 for the winning family, < 0 for the others

        # Pairs of dark pools side by side, at ventricle depth and at atrial depth.
        wsum = torch.einsum("bchw,kh->bkw", signed, self.band)      # (B, 2, 56) band-weighted column sums
        ssum = torch.einsum("bchw,kh->bkw", sector, self.band)
        prof = (wsum / (ssum + 0.05)).reshape(-1, 1, G)
        lobes = self.pair(prof).view(-1, 2, len(PAIR_SEPS), 3, G)
        left, mid, right = lobes.unbind(dim=3)
        # both lobes must be blood: a cavity next to plain tissue or the fan edge is not a pair
        both = torch.minimum(left, right)
        pair = (torch.minimum(both - mid, 2.0 * both) + self.centre).amax(dim=3).amax(dim=2)     # (B, 2)

        feats = torch.cat([rel_shape, edge_h[:, None], pair, top, torch.ones_like(top)], dim=1)
        fam = self.family(feats)
        views = torch.cat([fam[:, 0:1] + F.log_softmax(self.apical(feats), dim=1), fam[:, 1:3]], dim=1)

        # Region features for the valves.
        bsum = torch.einsum("bchw,khw->bk", blood, self.region)
        ssum2 = torch.einsum("bchw,khw->bk", sector, self.region)
        up, lo, left_b, right_b, all_b = bsum.unbind(dim=1)
        la_frac = lo / (up + lo + eps)
        rv_frac = left_b / (left_b + right_b + eps)
        blood_frac = all_b / (ssum2[:, 4] + eps)
        calc_frac = calc.sum(dim=(1, 2, 3)) / (inner.sum(dim=(1, 2, 3)) + eps)
        vf = torch.stack([la_frac, rv_frac, blood_frac, calc_frac, torch.ones_like(la_frac),
                          torch.zeros_like(la_frac)], dim=1)
        per_view = self.valve(vf).view(-1, NV, len(VALVES))
        p = torch.softmax(self.gate(views), dim=1).unsqueeze(2)
        sev = (p * per_view).sum(dim=1)                            # (B, 3)

        out = {"views": views}
        for i, (name, head) in enumerate((("as", self.grade_as), ("mr", self.grade_mr), ("tr", self.grade_tr))):
            s = sev[:, i : i + 1]
            out[f"{name}_bin"] = torch.cat([torch.zeros_like(s), s], dim=1)
            out[f"{name}_multi"] = head(s)
        return out


def _erode(m, k):
    """Min-filter of a [0, 1] mask, padding with 0 (outside the image is outside the fan)."""
    return 1.0 - F.max_pool2d(F.pad(1.0 - m, (k // 2,) * 4, value=1.0), k, stride=1)


def build_model() -> nn.Module:
    return GeometryEcho()


# ----------------------------------------------------------------------------------------------- drawing helpers
def _centre_surround(a, b, theta_deg):
    """Dark-core kernel: +1/|core| inside the ellipse (semi-axes a across, b along an axis at theta from vertical),
    -1/|ring| in the surround ring out to SURROUND x. Zero mean, so a uniform field scores 0; range [-1, 1]."""
    h = KS // 2
    yy = torch.arange(-h, h + 1, dtype=torch.float32)[:, None].expand(KS, KS)
    xx = torch.arange(-h, h + 1, dtype=torch.float32)[None, :].expand(KS, KS)
    th = math.radians(theta_deg)
    along = math.cos(th) * yy + math.sin(th) * xx          # theta = 0: long axis vertical (down the screen)
    across = -math.sin(th) * yy + math.cos(th) * xx
    q = torch.sqrt((across / a) ** 2 + (along / b) ** 2)
    core = (q <= 1.0).float()
    ring = ((q > 1.0) & (q <= SURROUND)).float()
    return core / core.sum() - ring / ring.sum()


def _rows(lo, hi):
    """Smooth row weights over the band [lo, hi] (fractions of height), normalised to sum 1."""
    v = (torch.arange(G, dtype=torch.float32) + 0.5) / G
    w = torch.sigmoid((v - lo) * 40.0) * torch.sigmoid((hi - v) * 40.0)
    return w / w.sum()


def _lobe(offset, width):
    """1-D box of `width` pixels centred at `offset`, normalised to mean (sum 1)."""
    k = torch.zeros(PAIR_K)
    h = PAIR_K // 2
    for d in range(-(width // 2), width - width // 2):
        k[h + offset + d] = 1.0
    return k / k.sum()


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        for n, v in CONST.items():
            model.const[CI[n]] = v

        # Gaussian smoothing (sigma 1.5 px = 6 px at full size) to look past speckle; Sobel derivatives.
        d = torch.arange(-3, 4, dtype=torch.float32)
        g1 = torch.exp(-0.5 * (d / 1.5) ** 2)
        g2 = g1[:, None] * g1[None, :]
        model.smooth.weight[0, 0] = g2 / g2.sum()
        sob = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
        model.grad.weight[0, 0] = sob            # d/du: change across the screen (vertical edges)
        model.grad.weight[1, 0] = sob.t()        # d/dv: change down the screen (horizontal edges)

        u = v = (torch.arange(G, dtype=torch.float32) + 0.5) / G       # column and row centres, as fractions
        for k, (fam, a, b, th) in enumerate(SHAPES):
            model.shape.weight[k, 0] = _centre_surround(a, b, th)
            (v_lo, v_hi), (u_lo, u_hi) = WHERE[fam]
            ok = ((u >= u_lo) & (u <= u_hi))[None, :] & ((v >= v_lo) & (v <= v_hi))[:, None]
            model.where[k] = torch.where(ok, 0.0, WHERE_OFF)

        model.band[0] = _rows(*BAND_UP)
        model.band[1] = _rows(*BAND_LO)
        u = (torch.arange(G, dtype=torch.float32) + 0.5) / G
        model.centre.copy_(torch.where((u >= PAIR_CENTRE[0]) & (u <= PAIR_CENTRE[1]), 0.0, -5.0))
        # pair kernels: for separation s, [left lobe at -s, centre wall, right lobe at +s]; conv1d is correlation.
        for i, s in enumerate(PAIR_SEPS):
            model.pair.weight[3 * i + 0, 0] = _lobe(-s, 3)
            model.pair.weight[3 * i + 1, 0] = _lobe(0, 3)
            model.pair.weight[3 * i + 2, 0] = _lobe(s, 3)

        # region maps: ventricle depth, atrial depth, screen-left half, screen-right half, everything.
        v = (torch.arange(G, dtype=torch.float32) + 0.5) / G
        rows_up = (v >= 0.10) & (v < 0.52)
        rows_lo = (v >= 0.52) & (v < 0.92)
        model.region[0] = rows_up[:, None].float().expand(G, G)
        model.region[1] = rows_lo[:, None].float().expand(G, G)
        model.region[2] = (u < 0.5)[None, :].float().expand(G, G) * (rows_up | rows_lo)[:, None].float()
        model.region[3] = (u >= 0.5)[None, :].float().expand(G, G) * (rows_up | rows_lo)[:, None].float()
        model.region[4] = 1.0

        fi = {n: i for i, n in enumerate(FEATS)}
        for k, fam in enumerate(FAMILIES):
            for name, w in FAMILY_W[fam].items():
                model.family.weight[k, fi[name]] = w
        for k, view in enumerate(VIEWS[:3]):
            for name, w in APICAL_W[view].items():
                model.apical.weight[k, fi[name]] = w

        vi = {n: i for i, n in enumerate(VFEATS)}
        for k, view in enumerate(VIEWS):
            for j, valve in enumerate(VALVES):
                row = k * len(VALVES) + j
                ws = SCORES.get((view, valve), {"one": PRIOR})
                for name, w in ws.items():
                    model.valve.weight[row, vi[name]] = w

        model.gate.weight.copy_(torch.eye(NV) * GATE_SHARPNESS)

        _ordinal(model.grade_as, [-1.6, 0.0, 1.0])            # Normal | Mild | Moderate | Severe
        _ordinal(model.grade_mr, [-2.4, -1.2, 0.0, 1.0])      # Normal | Trace | Mild | Moderate | Severe
        _ordinal(model.grade_tr, [-2.4, -1.2, 0.0, 1.0])


def _ordinal(head: nn.Linear, thresholds):
    """logit_k = k*s - sum_{j<k} t_j: grade k wins where t_{k-1} < s < t_k."""
    cum = 0.0
    for k in range(len(thresholds) + 1):
        head.weight[k, 0] = float(k)
        head.bias[k] = -cum
        if k < len(thresholds):
            cum += thresholds[k]
```

</details>
