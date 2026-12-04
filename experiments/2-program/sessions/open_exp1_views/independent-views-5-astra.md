# Programming · open_exp1_views · GPT-6.2-astra

|  |  |
|---|---|
| Experiment | open_exp1_views |
| Arm / run | independent/views_5_astra_20261126T030021Z_562c8a |
| Writer | GPT-6.2-astra |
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

```python
# model.py
# The network compares gain-normalized reflectivity, temporal fluctuation, and
# wall orientation against three-part view templates. Local pooling lets the
# parts move slightly relative to each other; attention combines pose hypotheses.
# These are anatomical heuristics, not clinically validated predictions.
import torch
import torch.nn as nn
import torch.nn.functional as F


class EchoViews(nn.Module):
    def __init__(self):
        super().__init__()
        self.speckle_pool = nn.AvgPool2d(4)
        self.level = nn.Conv2d(16, 1, 1, bias=False)
        self.fluctuation = nn.Conv2d(16, 16, 1, bias=False)
        self.norm = nn.InstanceNorm2d(1, affine=False, track_running_stats=False)
        self.local = nn.Conv2d(
            2, 2, 21, padding=10, groups=2, padding_mode="replicate", bias=False
        )
        self.edges = nn.Conv2d(
            1, 12, 13, padding=6, padding_mode="replicate", bias=False
        )
        self.orientation = nn.Conv2d(12, 2, 1, bias=False)
        self.grid = nn.AvgPool2d(2)
        self.parts = nn.Conv2d(4, 5 * 60 * 3, 28, padding=3, bias=False)
        self.tolerance = nn.MaxPool2d(3, stride=1, padding=1)
        self.elasticity = nn.Parameter(torch.empty(1, 5, 1, 3, 1, 1))
        self.pose_bias = nn.Parameter(torch.empty(1, 5, 60, 7, 7))
        self.heads = nn.ModuleDict({"views": nn.Linear(5, 5)})

    def forward(self, x):
        v = self.speckle_pool(x)
        s = self.norm(self.level(v))
        m = self.norm(F.relu(self.fluctuation(v)).mean(dim=1, keepdim=True))
        contrast = self.local(torch.cat((s, m), dim=1))
        direction = self.orientation(F.relu(self.edges(s)))
        field = self.grid(torch.tanh(torch.cat((contrast, direction), dim=1)))
        r = self.parts(field)
        p = self.tolerance(r).reshape(x.size(0), 5, 60, 3, 7, 7)
        r = r.reshape_as(p)
        scores = (r + self.elasticity * (p - r)).sum(dim=3) + self.pose_bias
        scores = scores.flatten(2)
        evidence = (F.softmax(scores, dim=2) * scores).sum(dim=2)
        return self.heads["views"](evidence)


def build_model() -> nn.Module:
    return EchoViews()
```

```python
# builder.py
import math
import itertools
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    d = {}

    def unit(a):
        return a / max(float(a.sum()), 1.e-25)

    def kernel_grid(radius):
        t = np.arange(-radius, radius + 1, dtype=np.float64)
        return np.meshgrid(t, t)

    d["level.weight"] = np.full((1, 16, 1, 1), 1 / 16)
    # Mean positive deviation from the time mean, insensitive to clip phase.
    d["fluctuation.weight"] = (np.eye(16) - 1 / 16).reshape(16, 16, 1, 1)

    x, y = kernel_grid(10)
    rr = x*x + y*y

    def gauss(sd):
        return unit(np.exp(-rr / (2 * sd**2)))

    # Keep some long-wavelength evidence, but suppress gain gradients and the
    # depth-dependent mean. Motion estimates get slightly more smoothing.
    d["local.weight"] = np.stack([
        1.40 * (gauss(.85) - .84 * gauss(5.5)),
        1.20 * (gauss(1.05) - .83 * gauss(5.2)),
    ])[:, None]

    # A wall can be either a ridge or a step edge. Combine both polarities
    # of a step before projecting onto the two axial-orientation components.
    x, y = kernel_grid(6)
    edges = []
    spin = np.zeros((2, 12))
    for i in range(4):
        a = i * math.pi / 4
        u = x * math.cos(a) + y * math.sin(a)
        v = y * math.cos(a) - x * math.sin(a)
        along = np.exp(-.5 * (u / 2.45)**2)
        ridge = unit(along * np.exp(-.5 * (v/.72)**2))
        ridge -= unit(along * np.exp(-.5 * (v/2.1)**2))
        step = along * v * np.exp(-.5 * (v/1.20)**2)
        step /= np.maximum(step, 0).sum()
        edges.extend([ridge, step, -step])
        axis = np.array([math.cos(2*a), math.sin(2*a)])
        spin[:, 3*i:3*i+3] = axis[:, None] * np.array([1.55, .75, .75])
    d["edges.weight"] = np.stack(edges)[:, None]
    d["orientation.weight"] = spin.reshape(2, 12, 1, 1)

    # A line is a wall or leaflet (mass, positional uncertainty, path).
    # An ellipse is a soft sampling region (mass, center, SDs, angle).
    # Coordinates specify the nominal scan, not crops applied to the input.
    def L(w, s, *pts):
        return w, s, pts

    def E(w, x, y, sx, sy, deg=0):
        return w, x, y, sx, sy, deg

    def P(lines, cavities, mobile=()):
        return lines, cavities, mobile

    # A2C: one long cavity, continuous basal walls on both sides, single
    # mitral junction with an atrium approximately in series with the LV.
    a2 = [
        P([
            L(1, .024, (.36,.55), (.371,.414), (.406,.307), (.460,.216), (.49,.192)),
            L(1, .024, (.49,.192), (.537,.230), (.595,.329), (.632,.445), (.643,.548)),
        ], [
            E(1, .496,.380,.050,.077), E(.9, .505,.504,.071,.057),
        ]),
        P([
            L(1, .035, (.357,.434), (.345,.519), (.352,.598), (.388,.632)),
            L(1, .035, (.636,.425), (.658,.510), (.664,.593), (.634,.629)),
        ], [
            E(1, .505,.547,.073,.042),
        ]),
        P([
            L(.75,.026, (.382,.602), (.448,.586), (.526,.601), (.616,.610)),
            L(.55,.029, (.391,.627), (.388,.699), (.415,.767), (.469,.803)),
            L(.75,.029, (.469,.803), (.545,.817), (.612,.780), (.638,.701), (.626,.626)),
        ], [
            E(1, .518,.710,.060,.046),
        ], [E(1, .510,.602,.071,.042)]),
    ]

    # A3C: the LV opens into two different basal paths. The outflow tract
    # has an oblique pair of boundaries rather than a second apical ventricle.
    a3 = [
        P([
            L(.90,.023, (.391,.503), (.395,.418), (.424,.319), (.478,.226), (.512,.191)),
            L(1.1,.026, (.512,.191), (.567,.240), (.616,.346), (.645,.473), (.640,.581)),
        ], [
            E(1, .509,.370,.047,.077), E(1, .524,.491,.062,.063),
        ]),
        P([
            L(1,.021, (.399,.426), (.395,.489), (.369,.546), (.322,.622), (.276,.706)),
            L(.95,.022, (.490,.560), (.453,.618), (.402,.686), (.365,.747)),
            L(.28,.027, (.335,.370), (.313,.423), (.302,.488), (.314,.540)),
        ], [
            E(1, .381,.628,.026,.069,32),
            E(.50, .425,.552,.034,.042,30),
            E(.28, .350,.452,.026,.046),
        ], [E(1, .378,.635,.043,.039)]),
        P([
            L(.8,.024, (.481,.570), (.535,.567), (.581,.585), (.631,.609)),
            L(.7,.025, (.455,.625), (.437,.691), (.451,.766), (.498,.798)),
            L(.9,.029, (.498,.798), (.578,.806), (.641,.753), (.655,.674), (.631,.609)),
        ], [
            E(1, .546,.699,.052,.052),
        ], [E(1, .554,.579,.054,.037)]),
    ]

    # A4C: shared septum plus an RV with a shorter apical extent and a
    # more apically inserted AV valve. Atrial evidence is deliberately soft.
    a4 = [
        P([
            L(1.15,.021, (.467,.604), (.481,.492), (.491,.375), (.507,.266), (.529,.197)),
            L(.96,.025, (.529,.197), (.576,.238), (.638,.321), (.681,.438), (.696,.580)),
        ], [
            E(1, .571,.380,.035,.070,-9),
            E(1, .585,.500,.052,.057),
        ]),
        P([
            L(1,.026, (.486,.285), (.431,.327), (.379,.397), (.321,.487), (.295,.566)),
            L(.67,.021, (.497,.302), (.487,.409), (.473,.551)),
            L(.45,.027, (.295,.565), (.353,.544), (.418,.555), (.466,.570)),
        ], [
            E(.7, .440,.395,.026,.053,18), E(1, .401,.488,.048,.040,12),
        ], [E(1, .385,.553,.054,.034)]),
        P([
            L(.75,.027, (.471,.598), (.529,.577), (.611,.593), (.688,.604)),
            L(.68,.023, (.470,.596), (.460,.663), (.447,.746)),
            L(.54,.033, (.469,.760), (.530,.806), (.620,.802), (.682,.747), (.693,.660)),
            L(.36,.032, (.295,.590), (.272,.660), (.294,.729), (.368,.757)),
        ], [
            E(1, .574,.698,.054,.046), E(.72, .368,.665,.045,.045),
        ], [E(1, .582,.594,.064,.037), E(.65, .374,.555,.057,.036)]),
    ]

    # PSAX mitral: LV annulus with anterior RV crescent. In this plane the
    # mobile leaflets are INSIDE the ring, not beyond the end of a long LV.
    def arc(lo, hi, n):
        ts = np.linspace(lo, hi, n) * math.pi / 180
        return list(zip(.521 + .162*np.cos(ts), .544 + .159*np.sin(ts)))

    psax = [
        P([
            L(1,.027,*arc(195,345,12)), L(1.2,.028,*arc(-15,115,10)),
            L(.85,.026,*arc(115,195,8)),
        ], [
            E(.8,.456,.542,.036,.058), E(.8,.588,.546,.037,.056),
            E(.7,.521,.477,.053,.030), E(.75,.520,.616,.055,.029),
        ]),
        P([
            L(1,.027, (.291,.478), (.315,.403), (.362,.341), (.428,.308),
              (.501,.305), (.562,.333), (.610,.376)),
            L(.7,.026,*arc(198,295,9)),
        ], [
            E(1,.421,.376,.058,.024,-25), E(.50,.340,.438,.022,.042,32),
        ]),
        P([
            L(.65,.032, (.419,.541), (.477,.521), (.536,.532), (.613,.550)),
            L(.35,.031, (.436,.563), (.497,.579), (.551,.577), (.609,.553)),
        ], [
            E(.6,.523,.462,.049,.024), E(.7,.518,.632,.054,.023),
        ], [E(1,.519,.545,.072,.051)]),
    ]

    # PLAX: near-field RV, long septal and posterior interfaces, lateral
    # continuation into the aortic root, and LA behind the root.
    plax = [
        P([
            L(1.05,.024, (.216,.571), (.308,.525), (.410,.471), (.507,.430), (.580,.414)),
            L(1,.027, (.178,.710), (.270,.697), (.373,.659), (.459,.617), (.526,.587)),
        ], [
            E(1,.324,.603,.077,.036,-24), E(1,.452,.526,.065,.038,-22),
        ]),
        P([
            L(.8,.024, (.451,.452), (.537,.417), (.615,.396), (.712,.373)),
            L(.83,.023, (.534,.519), (.597,.506), (.665,.485), (.744,.455)),
            L(.5,.032, (.342,.399), (.402,.344), (.472,.307), (.549,.311)),
        ], [
            E(1,.639,.442,.065,.022,-17), E(.9,.448,.384,.064,.033,-20),
        ], [E(1,.630,.447,.036,.035)]),
        P([
            L(.70,.026, (.466,.599), (.482,.558), (.516,.511), (.571,.511)),
            L(.60,.026, (.529,.524), (.610,.501), (.701,.474)),
            L(.84,.031, (.516,.617), (.568,.666), (.641,.683), (.722,.653), (.767,.599)),
        ], [
            E(1,.640,.586,.065,.047,-12),
        ], [E(1,.505,.550,.050,.044)]),
    ]

    anatomy = [a2, a3, a4, psax, plax]
    masses = [
        (.49,.21,.30), (.43,.34,.23), (.42,.33,.25),
        (.65,.18,.17), (.49,.29,.22),
    ]
    # Shared integration grid of 8x8-pixel cells.
    z = (np.arange(28) + .5) / 28
    gx, gy = np.meshgrid(z, z)
    bank = np.empty((5, 60, 3, 4, 28, 28), dtype=np.float32)
    prior = np.empty((1, 5, 60, 7, 7), dtype=np.float32)
    sxshift, syshift = kernel_grid(3)
    angles = [-24, -12, 0, 12, 24]
    poses = list(itertools.product(
        [.78, 1., 1.24], [.87, 1.14], angles, [1, -1]
    ))

    for k, parts in enumerate(anatomy):
        for i, (scale, aspect, deg, side) in enumerate(poses):
            ang = math.radians(deg * (1.20 if k == 4 else 1.0))
            c, s = math.cos(ang), math.sin(ang)
            xs, ys = side * scale * aspect, scale
            # Inverse transform at the cell centers.
            X = .5 + (c*(gx-.5) + s*(gy-.52)) / xs
            Y = .52 + (-s*(gx-.5) + c*(gy-.52)) / ys

            def blobs(regions):
                acc = np.zeros_like(X)
                for w, cx, cy, rx, ry, theta in regions:
                    a = math.radians(theta)
                    ct, st = math.cos(a), math.sin(a)
                    du, dv = X-cx, Y-cy
                    u = (ct*du + st*dv) / rx
                    v = (-st*du + ct*dv) / ry
                    acc += w * unit(np.exp(-.5*(u*u + v*v)))
                return unit(acc)

            for j, (lines, voids, mobile) in enumerate(parts):
                wall = np.zeros_like(X)
                co = np.zeros_like(X)
                si = np.zeros_like(X)
                for w, sd, pts in lines:
                    # Project each cell onto its nearest segment. Tangents
                    # are expressed in scanner coordinates even after mirroring.
                    dist = np.full_like(X, 1.e6)
                    cc = np.zeros_like(X)
                    ss = np.zeros_like(X)
                    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
                        dx, dy = bx-ax, by-ay
                        t = np.clip(((X-ax)*dx + (Y-ay)*dy) /
                                    max(dx*dx + dy*dy, 1.e-12), 0, 1)
                        ds = (X-ax-t*dx)**2 + (Y-ay-t*dy)**2
                        tx = c*xs*dx - s*ys*dy
                        ty = s*xs*dx + c*ys*dy
                        den = max(tx*tx + ty*ty, 1.e-12)
                        better = ds < dist
                        cc = np.where(better, (tx*tx-ty*ty)/den, cc)
                        ss = np.where(better, (2*tx*ty)/den, ss)
                        dist = np.minimum(dist, ds)
                    ribbon = w * unit(np.exp(-dist / (2*sd*sd)))
                    wall += ribbon
                    co += ribbon * cc
                    si += ribbon * ss

                total = wall.sum()
                wall /= total
                co /= total
                si /= total
                blood = blobs(voids)
                moving = .3*wall + .7*blobs(mobile) if mobile else wall
                # Separate unit masses prevent a large or elongated template
                # from winning simply by integrating more pixels.
                wm = .24 if mobile else .14
                if k == 3 and j == 2:
                    wm = .52
                filt = np.stack([
                    (1-wm)*(wall-blood), wm*(moving-blood), .46*co, .46*si
                ])
                bank[k, i, j] = 17.0 * masses[k][j] * filt

            # Weak pose prior, not a hard requirement on image orientation.
            cost = (.0068*sxshift**2 + .0052*syshift**2
                    + .013*(abs(deg)/24)**2
                    + (.032 if scale < .8 else .010 if scale > 1.2 else 0.))
            if side < 0 and k in (2, 4):
                cost = cost + .020
            prior[0,k,i] = -17.0 * cost

    d["parts.weight"] = bank.reshape(900, 4, 28, 28)
    d["pose_bias"] = prior
    d["elasticity"] = np.array([
        [.16,.28,.43], [.16,.30,.42], [.16,.31,.42],
        [.12,.38,.35], [.16,.30,.42],
    ]).reshape(1, 5, 1, 3, 1, 1)
    # Remove common image-quality evidence. Small intercept corrections
    # favor multi-structure matches over a match to just one clear chamber.
    d["heads.views.weight"] = .86 * (np.eye(5) - np.full((5, 5), .2))
    d["heads.views.bias"] = np.array([-.20,.13,.12,-.03,-.02])

    return {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in d.items()}
```


<details><summary>Diagnostic</summary>

```
PARAMETERS: total=2,840,351 | non-zero=684,101 (24.1%) | tensors=10
PER-TENSOR WEIGHT SUMMARY:
  edges.weight                             shape=[12, 1, 13, 13] mean=+0.0000 std=0.0203 min=-0.086 max=+0.086 l2=0.912 nz=0.89
  elasticity                               shape=[1, 5, 1, 3, 1, 1] mean=+0.2913 std=0.1093 min=+0.120 max=+0.430 l2=1.205 nz=1.00
  fluctuation.weight                       shape=[16, 16, 1, 1] mean=+0.0000 std=0.2421 min=-0.062 max=+0.938 l2=3.873 nz=1.00
  heads.views.bias                         shape=[5]            mean=-0.0000 std=0.1205 min=-0.200 max=+0.130 l2=0.269 nz=1.00
  heads.views.weight                       shape=[5, 5]         mean=+0.0000 std=0.3440 min=-0.172 max=+0.688 l2=1.720 nz=1.00
  level.weight                             shape=[1, 16, 1, 1]  mean=+0.0625 std=0.0000 min=+0.062 max=+0.062 l2=0.250 nz=1.00
  local.weight                             shape=[2, 1, 21, 21] mean=+0.0005 std=0.0183 min=-0.006 max=+0.301 l2=0.543 nz=1.00
  orientation.weight                       shape=[2, 12, 1, 1]  mean=+0.0000 std=0.7668 min=-1.550 max=+1.550 l2=3.756 nz=0.50
  parts.weight                             shape=[900, 4, 28, 28] mean=-0.0001 std=0.0187 min=-0.641 max=+0.585 l2=31.347 nz=0.24
  pose_bias                                shape=[1, 5, 60, 7, 7] mean=-1.2325 std=0.5769 min=-2.941 max=-0.000 l2=164.992 nz=1.00

SYNTHETIC SIGNAL-FLOW & LOGIT CALIBRATION (analytic probes, zero real data):
  probe                  |           A2C |           A3C |           A4C |   PSAX Mitral | PLAX Standard | top_class (prob)
  dark_uniform (0.05)    |       -0.1514 |       +0.1786 |       +0.0471 |       +0.0186 |       -0.0929 | A3C (0.24)
  mid_uniform (0.25)     |       -0.1514 |       +0.1786 |       +0.0471 |       +0.0186 |       -0.0929 | A3C (0.24)
  bright_uniform (0.65)  |       -0.1514 |       +0.1786 |       +0.0471 |       +0.0186 |       -0.0929 | A3C (0.24)
  sector_cone_flat       |       +1.0097 |       +0.3030 |       -0.0164 |       +0.4297 |       -1.7260 | A2C (0.40)
  sector_cone_speckle    |       +1.0683 |       +0.2835 |       -0.0406 |       +0.4493 |       -1.7606 | A2C (0.42)
  sector_ring_pulsing    |       +0.8871 |       +0.0341 |       +0.1970 |       +0.5610 |       -1.6792 | A2C (0.37)

RANDOM [0, 1] NOISE (16 clips) — BASELINE BALANCE CHECK:
  A2C             : logit=-0.0742 ± 0.2696 | mean_prob=0.186 | argmax_wins=1/16
  A3C             : logit=+0.1114 ± 0.1832 | mean_prob=0.220 | argmax_wins=8/16
  A4C             : logit=+0.0825 ± 0.2327 | mean_prob=0.216 | argmax_wins=4/16
  PSAX Mitral     : logit=+0.0371 ± 0.2349 | mean_prob=0.206 | argmax_wins=2/16
  PLAX Standard   : logit=-0.1567 ± 0.3167 | mean_prob=0.173 | argmax_wins=1/16

EFFECTIVE 7x7 SPATIAL SENSITIVITY MAPS d(logit_c - mean_logit)/dx ON NEUTRAL SPECKLED SECTOR CONE
(scaled to [-9, +9]; + means brighter tissue there boosts class c; - means darker blood cavity there boosts class c; row 0 = apex, row 6 = far field):
  [0] A2C (max |grad|=5.882e-04):
      +0 +0 +0 +0 +0 +0 +0
      +0 +0 +0 +1 +0 +0 +0
      +0 +0 +3 -2 +2 +0 +0
      +0 +0 +3 -9 +4 +0 +0
      +0 -1 +4 -5 +3 +0 +0
      +0 +0 +0 -3 +0 +0 +0
      +0 +0 +0 +1 +0 +0 +0
  [1] A3C (max |grad|=1.561e-04):
      +0 +0 +0 -1 +0 +0 +0
      +0 -1 +0 +3 +0 -1 +0
      +0 -1 +6 -5 +5 -1 +0
      +0 +1 -3 +0 -3 +0 +0
      +0 +1 -4 +9 -3 +1 +0
      +0 +1 +0 -1 -4 +1 +0
      +0 +0 +1 +1 +1 +0 +0
  [2] A4C (max |grad|=2.725e-04):
      +0 +0 -1 +2 -1 +0 +0
      +0 +0 +0 +5 +0 +0 +0
      +0 +1 -5 -6 -3 +1 +0
      +1 +0 -2 +9 -2 +1 +1
      +0 -1 -2 +6 -2 -1 +0
      +0 +0 -2 +0 -2 +0 +0
      +0 +0 +0 +0 +0 +0 +0
  [3] PSAX Mitral (max |grad|=3.514e-04):
      +0 +0 +0 +0 +0 +0 +0
      +0 +0 +0 -4 +0 +0 +0
      +0 +0 -1 +6 -1 +0 +0
      +0 +0 +4 -7 +4 +0 +0
      +0 -1 +3 -9 +3 -1 +0
      +0 -1 +1 +4 +3 -1 +0
      +0 +0 -1 -1 -1 +0 +0
  [4] PLAX Standard (max |grad|=6.003e-04):
      +0 +0 +0 +0 +0 +0 +0
      +0 +0 +0 -2 +0 +0 +0
      +0 +0 -2 +3 -2 +0 +0
      +0 +0 -4 +9 -4 +0 +0
      +0 +1 -4 +5 -3 +1 +0
      +0 +1 +0 +1 +0 +0 +0
      +0 +0 +0 +0 +0 +0 +0
```

</details>

<details><summary>Code written: builder.py</summary>

```python
# builder.py
import math
import itertools
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    d = {}

    def unit(a):
        return a / max(float(a.sum()), 1.e-25)

    def kernel_grid(radius):
        t = np.arange(-radius, radius + 1, dtype=np.float64)
        return np.meshgrid(t, t)

    d["level.weight"] = np.full((1, 16, 1, 1), 1 / 16)
    # Mean positive deviation from the time mean, insensitive to clip phase.
    d["fluctuation.weight"] = (np.eye(16) - 1 / 16).reshape(16, 16, 1, 1)

    x, y = kernel_grid(10)
    rr = x*x + y*y

    def gauss(sd):
        return unit(np.exp(-rr / (2 * sd**2)))

    # Keep some long-wavelength evidence, but suppress gain gradients and the
    # depth-dependent mean. Motion estimates get slightly more smoothing.
    d["local.weight"] = np.stack([
        1.40 * (gauss(.85) - .84 * gauss(5.5)),
        1.20 * (gauss(1.05) - .83 * gauss(5.2)),
    ])[:, None]

    # A wall can be either a ridge or a step edge. Combine both polarities
    # of a step before projecting onto the two axial-orientation components.
    x, y = kernel_grid(6)
    edges = []
    spin = np.zeros((2, 12))
    for i in range(4):
        a = i * math.pi / 4
        u = x * math.cos(a) + y * math.sin(a)
        v = y * math.cos(a) - x * math.sin(a)
        along = np.exp(-.5 * (u / 2.45)**2)
        ridge = unit(along * np.exp(-.5 * (v/.72)**2))
        ridge -= unit(along * np.exp(-.5 * (v/2.1)**2))
        step = along * v * np.exp(-.5 * (v/1.20)**2)
        step /= np.maximum(step, 0).sum()
        edges.extend([ridge, step, -step])
        axis = np.array([math.cos(2*a), math.sin(2*a)])
        spin[:, 3*i:3*i+3] = axis[:, None] * np.array([1.55, .75, .75])
    d["edges.weight"] = np.stack(edges)[:, None]
    d["orientation.weight"] = spin.reshape(2, 12, 1, 1)

    # A line is a wall or leaflet (mass, positional uncertainty, path).
    # An ellipse is a soft sampling region (mass, center, SDs, angle).
    # Coordinates specify the nominal scan, not crops applied to the input.
    def L(w, s, *pts):
        return w, s, pts

    def E(w, x, y, sx, sy, deg=0):
        return w, x, y, sx, sy, deg

    def P(lines, cavities, mobile=()):
        return lines, cavities, mobile

    # A2C: one long cavity, continuous basal walls on both sides, single
    # mitral junction with an atrium approximately in series with the LV.
    a2 = [
        P([
            L(1, .024, (.36,.55), (.371,.414), (.406,.307), (.460,.216), (.49,.192)),
            L(1, .024, (.49,.192), (.537,.230), (.595,.329), (.632,.445), (.643,.548)),
        ], [
            E(1, .496,.380,.050,.077), E(.9, .505,.504,.071,.057),
        ]),
        P([
            L(1, .035, (.357,.434), (.345,.519), (.352,.598), (.388,.632)),
            L(1, .035, (.636,.425), (.658,.510), (.664,.593), (.634,.629)),
        ], [
            E(1, .505,.547,.073,.042),
        ]),
        P([
            L(.75,.026, (.382,.602), (.448,.586), (.526,.601), (.616,.610)),
            L(.55,.029, (.391,.627), (.388,.699), (.415,.767), (.469,.803)),
            L(.75,.029, (.469,.803), (.545,.817), (.612,.780), (.638,.701), (.626,.626)),
        ], [
            E(1, .518,.710,.060,.046),
        ], [E(1, .510,.602,.071,.042)]),
    ]

    # A3C: the LV opens into two different basal paths. The outflow tract
    # has an oblique pair of boundaries rather than a second apical ventricle.
    a3 = [
        P([
            L(.90,.023, (.391,.503), (.395,.418), (.424,.319), (.478,.226), (.512,.191)),
            L(1.1,.026, (.512,.191), (.567,.240), (.616,.346), (.645,.473), (.640,.581)),
        ], [
            E(1, .509,.370,.047,.077), E(1, .524,.491,.062,.063),
        ]),
        P([
            L(1,.021, (.399,.426), (.395,.489), (.369,.546), (.322,.622), (.276,.706)),
            L(.95,.022, (.490,.560), (.453,.618), (.402,.686), (.365,.747)),
            L(.28,.027, (.335,.370), (.313,.423), (.302,.488), (.314,.540)),
        ], [
            E(1, .381,.628,.026,.069,32),
            E(.50, .425,.552,.034,.042,30),
            E(.28, .350,.452,.026,.046),
        ], [E(1, .378,.635,.043,.039)]),
        P([
            L(.8,.024, (.481,.570), (.535,.567), (.581,.585), (.631,.609)),
            L(.7,.025, (.455,.625), (.437,.691), (.451,.766), (.498,.798)),
            L(.9,.029, (.498,.798), (.578,.806), (.641,.753), (.655,.674), (.631,.609)),
        ], [
            E(1, .546,.699,.052,.052),
        ], [E(1, .554,.579,.054,.037)]),
    ]

    # A4C: shared septum plus an RV with a shorter apical extent and a
    # more apically inserted AV valve. Atrial evidence is deliberately soft.
    a4 = [
        P([
            L(1.15,.021, (.467,.604), (.481,.492), (.491,.375), (.507,.266), (.529,.197)),
            L(.96,.025, (.529,.197), (.576,.238), (.638,.321), (.681,.438), (.696,.580)),
        ], [
            E(1, .571,.380,.035,.070,-9),
            E(1, .585,.500,.052,.057),
        ]),
        P([
            L(1,.026, (.486,.285), (.431,.327), (.379,.397), (.321,.487), (.295,.566)),
            L(.67,.021, (.497,.302), (.487,.409), (.473,.551)),
            L(.45,.027, (.295,.565), (.353,.544), (.418,.555), (.466,.570)),
        ], [
            E(.7, .440,.395,.026,.053,18), E(1, .401,.488,.048,.040,12),
        ], [E(1, .385,.553,.054,.034)]),
        P([
            L(.75,.027, (.471,.598), (.529,.577), (.611,.593), (.688,.604)),
            L(.68,.023, (.470,.596), (.460,.663), (.447,.746)),
            L(.54,.033, (.469,.760), (.530,.806), (.620,.802), (.682,.747), (.693,.660)),
            L(.36,.032, (.295,.590), (.272,.660), (.294,.729), (.368,.757)),
        ], [
            E(1, .574,.698,.054,.046), E(.72, .368,.665,.045,.045),
        ], [E(1, .582,.594,.064,.037), E(.65, .374,.555,.057,.036)]),
    ]

    # PSAX mitral: LV annulus with anterior RV crescent. In this plane the
    # mobile leaflets are INSIDE the ring, not beyond the end of a long LV.
    def arc(lo, hi, n):
        ts = np.linspace(lo, hi, n) * math.pi / 180
        return list(zip(.521 + .162*np.cos(ts), .544 + .159*np.sin(ts)))

    psax = [
        P([
            L(1,.027,*arc(195,345,12)), L(1.2,.028,*arc(-15,115,10)),
            L(.85,.026,*arc(115,195,8)),
        ], [
            E(.8,.456,.542,.036,.058), E(.8,.588,.546,.037,.056),
            E(.7,.521,.477,.053,.030), E(.75,.520,.616,.055,.029),
        ]),
        P([
            L(1,.027, (.291,.478), (.315,.403), (.362,.341), (.428,.308),
              (.501,.305), (.562,.333), (.610,.376)),
            L(.7,.026,*arc(198,295,9)),
        ], [
            E(1,.421,.376,.058,.024,-25), E(.50,.340,.438,.022,.042,32),
        ]),
        P([
            L(.65,.032, (.419,.541), (.477,.521), (.536,.532), (.613,.550)),
            L(.35,.031, (.436,.563), (.497,.579), (.551,.577), (.609,.553)),
        ], [
            E(.6,.523,.462,.049,.024), E(.7,.518,.632,.054,.023),
        ], [E(1,.519,.545,.072,.051)]),
    ]

    # PLAX: near-field RV, long septal and posterior interfaces, lateral
    # continuation into the aortic root, and LA behind the root.
    plax = [
        P([
            L(1.05,.024, (.216,.571), (.308,.525), (.410,.471), (.507,.430), (.580,.414)),
            L(1,.027, (.178,.710), (.270,.697), (.373,.659), (.459,.617), (.526,.587)),
        ], [
            E(1,.324,.603,.077,.036,-24), E(1,.452,.526,.065,.038,-22),
        ]),
        P([
            L(.8,.024, (.451,.452), (.537,.417), (.615,.396), (.712,.373)),
            L(.83,.023, (.534,.519), (.597,.506), (.665,.485), (.744,.455)),
            L(.5,.032, (.342,.399), (.402,.344), (.472,.307), (.549,.311)),
        ], [
            E(1,.639,.442,.065,.022,-17), E(.9,.448,.384,.064,.033,-20),
        ], [E(1,.630,.447,.036,.035)]),
        P([
            L(.70,.026, (.466,.599), (.482,.558), (.516,.511), (.571,.511)),
            L(.60,.026, (.529,.524), (.610,.501), (.701,.474)),
            L(.84,.031, (.516,.617), (.568,.666), (.641,.683), (.722,.653), (.767,.599)),
        ], [
            E(1,.640,.586,.065,.047,-12),
        ], [E(1,.505,.550,.050,.044)]),
    ]

    anatomy = [a2, a3, a4, psax, plax]
    masses = [
        (.49,.21,.30), (.43,.34,.23), (.42,.33,.25),
        (.65,.18,.17), (.49,.29,.22),
    ]
    # Shared integration grid of 8x8-pixel cells.
    z = (np.arange(28) + .5) / 28
    gx, gy = np.meshgrid(z, z)
    bank = np.empty((5, 60, 3, 4, 28, 28), dtype=np.float32)
    prior = np.empty((1, 5, 60, 7, 7), dtype=np.float32)
    sxshift, syshift = kernel_grid(3)
    angles = [-24, -12, 0, 12, 24]
    poses = list(itertools.product(
        [.78, 1., 1.24], [.87, 1.14], angles, [1, -1]
    ))

    for k, parts in enumerate(anatomy):
        for i, (scale, aspect, deg, side) in enumerate(poses):
            ang = math.radians(deg * (1.20 if k == 4 else 1.0))
            c, s = math.cos(ang), math.sin(ang)
            xs, ys = side * scale * aspect, scale
            # Inverse transform at the cell centers.
            X = .5 + (c*(gx-.5) + s*(gy-.52)) / xs
            Y = .52 + (-s*(gx-.5) + c*(gy-.52)) / ys

            def blobs(regions):
                acc = np.zeros_like(X)
                for w, cx, cy, rx, ry, theta in regions:
                    a = math.radians(theta)
                    ct, st = math.cos(a), math.sin(a)
                    du, dv = X-cx, Y-cy
                    u = (ct*du + st*dv) / rx
                    v = (-st*du + ct*dv) / ry
                    acc += w * unit(np.exp(-.5*(u*u + v*v)))
                return unit(acc)

            for j, (lines, voids, mobile) in enumerate(parts):
                wall = np.zeros_like(X)
                co = np.zeros_like(X)
                si = np.zeros_like(X)
                for w, sd, pts in lines:
                    # Project each cell onto its nearest segment. Tangents
                    # are expressed in scanner coordinates even after mirroring.
                    dist = np.full_like(X, 1.e6)
                    cc = np.zeros_like(X)
                    ss = np.zeros_like(X)
                    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
                        dx, dy = bx-ax, by-ay
                        t = np.clip(((X-ax)*dx + (Y-ay)*dy) /
                                    max(dx*dx + dy*dy, 1.e-12), 0, 1)
                        ds = (X-ax-t*dx)**2 + (Y-ay-t*dy)**2
                        tx = c*xs*dx - s*ys*dy
                        ty = s*xs*dx + c*ys*dy
                        den = max(tx*tx + ty*ty, 1.e-12)
                        better = ds < dist
                        cc = np.where(better, (tx*tx-ty*ty)/den, cc)
                        ss = np.where(better, (2*tx*ty)/den, ss)
                        dist = np.minimum(dist, ds)
                    ribbon = w * unit(np.exp(-dist / (2*sd*sd)))
                    wall += ribbon
                    co += ribbon * cc
                    si += ribbon * ss

                total = wall.sum()
                wall /= total
                co /= total
                si /= total
                blood = blobs(voids)
                moving = .3*wall + .7*blobs(mobile) if mobile else wall
                # Separate unit masses prevent a large or elongated template
                # from winning simply by integrating more pixels.
                wm = .24 if mobile else .14
                if k == 3 and j == 2:
                    wm = .52
                filt = np.stack([
                    (1-wm)*(wall-blood), wm*(moving-blood), .46*co, .46*si
                ])
                bank[k, i, j] = 17.0 * masses[k][j] * filt

            # Weak pose prior, not a hard requirement on image orientation.
            cost = (.0068*sxshift**2 + .0052*syshift**2
                    + .013*(abs(deg)/24)**2
                    + (.032 if scale < .8 else .010 if scale > 1.2 else 0.))
            if side < 0 and k in (2, 4):
                cost = cost + .020
            prior[0,k,i] = -17.0 * cost

    d["parts.weight"] = bank.reshape(900, 4, 28, 28)
    d["pose_bias"] = prior
    d["elasticity"] = np.array([
        [.16,.28,.43], [.16,.30,.42], [.16,.31,.42],
        [.12,.38,.35], [.16,.30,.42],
    ]).reshape(1, 5, 1, 3, 1, 1)
    # Remove common image-quality evidence. Small intercept corrections
    # favor multi-structure matches over a match to just one clear chamber.
    d["heads.views.weight"] = .86 * (np.eye(5) - np.full((5, 5), .2))
    d["heads.views.bias"] = np.array([-.20,.13,.12,-.03,-.02])

    return {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in d.items()}
```

</details>

<details><summary>Code written: model.py</summary>

```python
# model.py
# The network compares gain-normalized reflectivity, temporal fluctuation, and
# wall orientation against three-part view templates. Local pooling lets the
# parts move slightly relative to each other; attention combines pose hypotheses.
# These are anatomical heuristics, not clinically validated predictions.
import torch
import torch.nn as nn
import torch.nn.functional as F


class EchoViews(nn.Module):
    def __init__(self):
        super().__init__()
        self.speckle_pool = nn.AvgPool2d(4)
        self.level = nn.Conv2d(16, 1, 1, bias=False)
        self.fluctuation = nn.Conv2d(16, 16, 1, bias=False)
        self.norm = nn.InstanceNorm2d(1, affine=False, track_running_stats=False)
        self.local = nn.Conv2d(
            2, 2, 21, padding=10, groups=2, padding_mode="replicate", bias=False
        )
        self.edges = nn.Conv2d(
            1, 12, 13, padding=6, padding_mode="replicate", bias=False
        )
        self.orientation = nn.Conv2d(12, 2, 1, bias=False)
        self.grid = nn.AvgPool2d(2)
        self.parts = nn.Conv2d(4, 5 * 60 * 3, 28, padding=3, bias=False)
        self.tolerance = nn.MaxPool2d(3, stride=1, padding=1)
        self.elasticity = nn.Parameter(torch.empty(1, 5, 1, 3, 1, 1))
        self.pose_bias = nn.Parameter(torch.empty(1, 5, 60, 7, 7))
        self.heads = nn.ModuleDict({"views": nn.Linear(5, 5)})

    def forward(self, x):
        v = self.speckle_pool(x)
        s = self.norm(self.level(v))
        m = self.norm(F.relu(self.fluctuation(v)).mean(dim=1, keepdim=True))
        contrast = self.local(torch.cat((s, m), dim=1))
        direction = self.orientation(F.relu(self.edges(s)))
        field = self.grid(torch.tanh(torch.cat((contrast, direction), dim=1)))
        r = self.parts(field)
        p = self.tolerance(r).reshape(x.size(0), 5, 60, 3, 7, 7)
        r = r.reshape_as(p)
        scores = (r + self.elasticity * (p - r)).sum(dim=3) + self.pose_bias
        scores = scores.flatten(2)
        evidence = (F.softmax(scores, dim=2) * scores).sum(dim=2)
        return self.heads["views"](evidence)


def build_model() -> nn.Module:
    return EchoViews()
```

</details>

## Round 1

<details><summary>Prompt</summary>

Here is an automated ZERO-DATA diagnostic of the neural network and weights you just built (computed strictly on analytical test patterns — zero real clips, zero labels):

PARAMETERS: total=2,840,351 | non-zero=684,101 (24.1%) | tensors=10
PER-TENSOR WEIGHT SUMMARY:
  edges.weight                             shape=[12, 1, 13, 13] mean=+0.0000 std=0.0203 min=-0.086 max=+0.086 l2=0.912 nz=0.89
  elasticity                               shape=[1, 5, 1, 3, 1, 1] mean=+0.2913 std=0.1093 min=+0.120 max=+0.430 l2=1.205 nz=1.00
  fluctuation.weight                       shape=[16, 16, 1, 1] mean=+0.0000 std=0.2421 min=-0.062 max=+0.938 l2=3.873 nz=1.00
  heads.views.bias                         shape=[5]            mean=-0.0000 std=0.1205 min=-0.200 max=+0.130 l2=0.269 nz=1.00
  heads.views.weight                       shape=[5, 5]         mean=+0.0000 std=0.3440 min=-0.172 max=+0.688 l2=1.720 nz=1.00
  level.weight                             shape=[1, 16, 1, 1]  mean=+0.0625 std=0.0000 min=+0.062 max=+0.062 l2=0.250 nz=1.00
  local.weight                             shape=[2, 1, 21, 21] mean=+0.0005 std=0.0183 min=-0.006 max=+0.301 l2=0.543 nz=1.00
  orientation.weight                       shape=[2, 12, 1, 1]  mean=+0.0000 std=0.7668 min=-1.550 max=+1.550 l2=3.756 nz=0.50
  parts.weight                             shape=[900, 4, 28, 28] mean=-0.0001 std=0.0187 min=-0.641 max=+0.585 l2=31.347 nz=0.24
  pose_bias                                shape=[1, 5, 60, 7, 7] mean=-1.2325 std=0.5769 min=-2.941 max=-0.000 l2=164.992 nz=1.00

SYNTHETIC SIGNAL-FLOW & LOGIT CALIBRATION (analytic probes, zero real data):
  probe                  |           A2C |           A3C |           A4C |   PSAX Mitral | PLAX Standard | top_class (prob)
  dark_uniform (0.05)    |       -0.1514 |       +0.1786 |       +0.0471 |       +0.0186 |       -0.0929 | A3C (0.24)
  mid_uniform (0.25)     |       -0.1514 |       +0.1786 |       +0.0471 |       +0.0186 |       -0.0929 | A3C (0.24)
  bright_uniform (0.65)  |       -0.1514 |       +0.1786 |       +0.0471 |       +0.0186 |       -0.0929 | A3C (0.24)
  sector_cone_flat       |       +1.0097 |       +0.3030 |       -0.0164 |       +0.4297 |       -1.7260 | A2C (0.40)
  sector_cone_speckle    |       +1.0683 |       +0.2835 |       -0.0406 |       +0.4493 |       -1.7606 | A2C (0.42)
  sector_ring_pulsing    |       +0.8871 |       +0.0341 |       +0.1970 |       +0.5610 |       -1.6792 | A2C (0.37)

RANDOM [0, 1] NOISE (16 clips) — BASELINE BALANCE CHECK:
  A2C             : logit=-0.0742 ± 0.2696 | mean_prob=0.186 | argmax_wins=1/16
  A3C             : logit=+0.1114 ± 0.1832 | mean_prob=0.220 | argmax_wins=8/16
  A4C             : logit=+0.0825 ± 0.2327 | mean_prob=0.216 | argmax_wins=4/16
  PSAX Mitral     : logit=+0.0371 ± 0.2349 | mean_prob=0.206 | argmax_wins=2/16
  PLAX Standard   : logit=-0.1567 ± 0.3167 | mean_prob=0.173 | argmax_wins=1/16

EFFECTIVE 7x7 SPATIAL SENSITIVITY MAPS d(logit_c - mean_logit)/dx ON NEUTRAL SPECKLED SECTOR CONE
(scaled to [-9, +9]; + means brighter tissue there boosts class c; - means darker blood cavity there boosts class c; row 0 = apex, row 6 = far field):
  [0] A2C (max |grad|=5.882e-04):
      +0 +0 +0 +0 +0 +0 +0
      +0 +0 +0 +1 +0 +0 +0
      +0 +0 +3 -2 +2 +0 +0
      +0 +0 +3 -9 +4 +0 +0
      +0 -1 +4 -5 +3 +0 +0
      +0 +0 +0 -3 +0 +0 +0
      +0 +0 +0 +1 +0 +0 +0
  [1] A3C (max |grad|=1.561e-04):
      +0 +0 +0 -1 +0 +0 +0
      +0 -1 +0 +3 +0 -1 +0
      +0 -1 +6 -5 +5 -1 +0
      +0 +1 -3 +0 -3 +0 +0
      +0 +1 -4 +9 -3 +1 +0
      +0 +1 +0 -1 -4 +1 +0
      +0 +0 +1 +1 +1 +0 +0
  [2] A4C (max |grad|=2.725e-04):
      +0 +0 -1 +2 -1 +0 +0
      +0 +0 +0 +5 +0 +0 +0
      +0 +1 -5 -6 -3 +1 +0
      +1 +0 -2 +9 -2 +1 +1
      +0 -1 -2 +6 -2 -1 +0
      +0 +0 -2 +0 -2 +0 +0
      +0 +0 +0 +0 +0 +0 +0
  [3] PSAX Mitral (max |grad|=3.514e-04):
      +0 +0 +0 +0 +0 +0 +0
      +0 +0 +0 -4 +0 +0 +0
      +0 +0 -1 +6 -1 +0 +0
      +0 +0 +4 -7 +4 +0 +0
      +0 -1 +3 -9 +3 -1 +0
      +0 -1 +1 +4 +3 -1 +0
      +0 +0 -1 -1 -1 +0 +0
  [4] PLAX Standard (max |grad|=6.003e-04):
      +0 +0 +0 +0 +0 +0 +0
      +0 +0 +0 -2 +0 +0 +0
      +0 +0 -2 +3 -2 +0 +0
      +0 +0 -4 +9 -4 +0 +0
      +0 +1 -4 +5 -3 +1 +0
      +0 +1 +0 +1 +0 +0 +0
      +0 +0 +0 +0 +0 +0 +0

INSPECT CAREFULLY:
1. **Logit calibration & anti-collapse**: On `sector_cone_flat`, `sector_cone_speckle`, and `random_noise_16`, does one class dominate all predictions or shift wildly across gain levels (`dark_uniform` -> `mid_uniform` -> `bright_uniform`)? In a well-calibrated zero-data classifier, neutral/noise inputs should have roughly balanced baseline logits across all 5 views rather than 100% collapsing onto a single class.
2. **Spatial Jacobian maps (`7x7` `d(logit_c - mean_logit)/dx`)**: Verify that for each view, `+` (where brighter myocardial walls/septum/valves increase that view's logit) and `-` (where darker blood-filled chambers increase that view's logit) match real echocardiographic geometry (`row 0` = probe apex at top, `row 6` = far field at bottom, `col 0..6` = left to right) and are NOT sign-inverted or dominated by sector-boundary artifacts!
3. **Temporal & ring sensitivity**: Compare `sector_cone_flat` vs `sector_ring_pulsing` to verify temporal/ring pathways respond as intended.

If your network and weights look clean and well-calibrated, reply `KEEP` with no code block.
If you want to fix any calibration, sign, spatial geometry, or architectural issue, reply with revised ```python``` block(s): either BOTH `build_model` and `build_weights` blocks, or a single `build_weights` block if keeping `model.py` unchanged.


</details>

#### Reply

The gain sweep is stable, but a flat fan favors A2C over PLAX by 2.74 logits without any cardiac anatomy. The pulsing ring raises PSAX by only 0.13 logits, less than the A4C increase. I would keep the wall-positive, cavity-negative templates but change what they measure: normalize local contrast over supported scan pixels, measure motion on the same gain scale as reflectivity, and score the two halves of the mitral ring separately. Pose priors now weight the evidence without contributing logits of their own. These changes target the diagnostic failures; the probes do not establish real-clip accuracy.

```python
# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class EchoViews(nn.Module):
    def __init__(self):
        super().__init__()
        self.pixel_pool = nn.AvgPool2d(4)
        self.clip_gain = nn.Parameter(torch.empty(1, 1, 1, 1))
        self.level = nn.Conv2d(16, 1, 1, bias=False)
        self.flux = nn.Conv2d(16, 32, 1, bias=False)

        self.support = nn.Conv2d(1, 1, 1)
        self.close_pool = nn.MaxPool2d(9, stride=1, padding=4)
        self.trim_pool = nn.MaxPool2d(5, stride=1, padding=2)
        self.blur = nn.Conv2d(
            1, 2, 23, padding=11, padding_mode="replicate", bias=False
        )

        self.edges = nn.Conv2d(
            1, 12, 13, padding=6, padding_mode="replicate", bias=False
        )
        self.spin = nn.Conv2d(12, 2, 1, bias=False)
        self.field_gain = nn.Parameter(torch.empty(1, 4, 1, 1))
        self.cell_pool = nn.AvgPool2d(2)

        self.parts = nn.Conv2d(4, 900, 28, padding=4, bias=False)
        self.part_pool = nn.MaxPool2d(3, stride=1, padding=1)
        self.elasticity = nn.Parameter(torch.empty(1, 5, 1, 3, 1, 1))
        self.pose_prior = nn.Parameter(torch.empty(1, 5, 60, 9, 9))
        self.sharpness = nn.Parameter(torch.empty(1))
        self.heads = nn.ModuleDict({"views": nn.Linear(5, 5, bias=False)})

    def forward(self, x):
        v = self.pixel_pool(x)
        v = self.clip_gain * F.normalize(
            v.flatten(1), dim=1, eps=1.e-5
        ).reshape_as(v)
        s = self.level(v)
        m = F.relu(self.flux(v)).mean(dim=1, keepdim=True)

        # Closing preserves small anechoic holes as valid imaging locations.
        # Trimming rejects partial-volume samples along the outer fan edge.
        g = torch.tanh(F.relu(self.support(s)))
        g = -self.close_pool(-self.close_pool(g))
        g = -self.trim_pool(-g)

        z = torch.cat((s * g, m * g, g), dim=1)
        z = self.blur(z.reshape(-1, 1, 56, 56))
        near, far = z.reshape(x.size(0), 3, 2, 56, 56).unbind(dim=2)
        sn, mn, gn = near.chunk(3, dim=1)
        sf, mf, gf = far.chunk(3, dim=1)

        # Difference of two support-normalized averages. Cross multiplication
        # cancels a constant interior level even when kernel coverage differs.
        den = gn * gf + 1.e-4
        sc = g * ((sn * gf - sf * gn) / den)
        mc = g * ((mn * gf - mf * gn) / den)
        axis = self.spin(F.relu(self.edges(sc)))
        field = self.cell_pool(
            g * torch.tanh(self.field_gain * torch.cat((sc, mc, axis), dim=1))
        )

        r = self.parts(field)
        p = self.part_pool(r).reshape(x.size(0), 5, 60, 3, 9, 9)
        r = r.reshape_as(p)
        evidence = (r + self.elasticity * (p - r)).sum(dim=3)
        att = F.softmax(
            (self.sharpness * evidence + self.pose_prior).flatten(2), dim=2
        )
        return self.heads["views"]((att * evidence.flatten(2)).sum(dim=2))


def build_model() -> nn.Module:
    return EchoViews()
```

```python
# builder.py
import itertools
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    d = {}

    def unit(a):
        return a / max(float(a.sum()), 1.e-30)

    def grid(radius):
        t = np.arange(-radius, radius + 1, dtype=np.float64)
        return np.meshgrid(t, t)

    # L2-normalized pooled video -> units of clip RMS.
    d["clip_gain"] = np.full((1, 1, 1, 1), math.sqrt(16 * 56 * 56))
    d["level.weight"] = np.full((1, 16, 1, 1), 1.0 / 16)

    # The first bank measures deviation from the clip mean. The second bank
    # measures local changes between two short frame averages, both polarities.
    # Neither bank divides by a potentially vanishing temporal variance.
    flux = np.zeros((32, 16))
    flux[:16] = np.eye(16) - 1.0 / 16
    for j in range(8):
        t = int(round(12 * j / 7))
        flux[16 + 2*j, t:t+4] = [-.5, -.5, .5, .5]
        flux[17 + 2*j] = -flux[16 + 2*j]
    d["flux.weight"] = flux.reshape(32, 16, 1, 1)

    d["support.weight"] = np.full((1, 1, 1, 1), 18.0)
    d["support.bias"] = np.array([-.74])
    x, y = grid(11)
    rr = x*x + y*y
    d["blur.weight"] = np.stack([
        unit(np.exp(-rr / (2 * .88**2))),
        unit(np.exp(-rr / (2 * 5.7**2))),
    ])[:, None]

    # Axial orientation: ridge and unsigned edge evidence along tangent a
    # contributes (cos(2a), sin(2a)). Isotropic texture largely cancels.
    x, y = grid(6)
    edges = []
    spin = np.zeros((2, 12))
    for i in range(4):
        a = math.pi * i / 4
        u = x * math.cos(a) + y * math.sin(a)
        v = y * math.cos(a) - x * math.sin(a)
        along = np.exp(-.5 * (u / 2.55)**2)
        ridge = unit(along * np.exp(-.5 * (v / .76)**2))
        ridge -= unit(along * np.exp(-.5 * (v / 2.15)**2))
        step = along * v * np.exp(-.5 * (v / 1.2)**2)
        step /= np.maximum(step, 0).sum()
        edges.extend([ridge, step, -step])
        axial = np.array([math.cos(2*a), math.sin(2*a)])
        spin[:, 3*i:3*i+3] = axial[:, None] * np.array([1.35, .70, .70])
    d["edges.weight"] = np.stack(edges)[:, None]
    d["spin.weight"] = spin.reshape(2, 12, 1, 1)
    d["field_gain"] = np.array([2.15, 7.8, 2.35, 2.35]).reshape(1, 4, 1, 1)

    # Lines are positive reflectors with positional uncertainty. Ellipses
    # sample dark blood pools or moving tissue, as specified by each part.
    def L(weight, sd, *points):
        return weight, sd, points

    def E(weight, cx, cy, sx, sy, angle=0):
        return weight, cx, cy, sx, sy, angle

    def P(lines, blood, mobile=()):
        return lines, blood, mobile

    # A2C: tapered LV, uninterrupted basal side walls, then a single AV
    # junction and an atrium in series with the LV.
    a2 = [
        P([
            L(1,.024,(.358,.548),(.372,.413),(.409,.303),(.459,.220),(.490,.192)),
            L(1,.024,(.490,.192),(.541,.232),(.596,.334),(.631,.446),(.643,.548)),
        ], [
            E(1,.495,.374,.049,.077), E(.92,.505,.498,.071,.058),
        ]),
        P([
            L(1,.028,(.367,.442),(.349,.521),(.354,.585),(.385,.623)),
            L(1,.028,(.633,.433),(.651,.512),(.652,.583),(.626,.622)),
            L(.42,.028,(.382,.610),(.453,.593),(.524,.605),(.620,.614)),
        ], [
            E(1,.506,.535,.077,.044),
        ], [E(1,.508,.605,.069,.035)]),
        P([
            L(.68,.030,(.386,.624),(.389,.701),(.418,.769),(.476,.805)),
            L(.85,.029,(.476,.805),(.552,.810),(.616,.770),(.641,.701),(.624,.623)),
            L(.48,.027,(.382,.606),(.463,.588),(.530,.602),(.619,.612)),
        ], [
            E(1,.515,.705,.063,.049),
        ], [E(1,.504,.601,.068,.039)]),
    ]

    # A3C: apical LV plus an oblique basal outflow channel alongside the
    # mitral inlet. The outflow evidence requires both boundaries and a lumen.
    a3 = [
        P([
            L(.90,.024,(.392,.502),(.397,.414),(.426,.315),(.476,.232),(.513,.195)),
            L(1.10,.025,(.513,.195),(.570,.243),(.619,.349),(.643,.470),(.639,.583)),
        ], [
            E(1,.512,.376,.047,.078), E(1,.525,.494,.063,.060),
        ]),
        P([
            L(1,.022,(.397,.426),(.395,.488),(.367,.551),(.318,.629),(.280,.706)),
            L(1,.022,(.495,.554),(.454,.615),(.405,.686),(.364,.746)),
            L(.26,.027,(.337,.372),(.314,.421),(.302,.490),(.315,.537)),
        ], [
            E(1,.381,.627,.025,.071,32), E(.58,.427,.550,.032,.042,30),
            E(.25,.351,.453,.026,.044),
        ], [E(1,.375,.641,.038,.041)]),
        P([
            L(.82,.025,(.480,.568),(.537,.568),(.583,.588),(.633,.609)),
            L(.69,.026,(.457,.622),(.439,.690),(.454,.766),(.499,.799)),
            L(.86,.028,(.499,.799),(.580,.804),(.643,.751),(.655,.676),(.633,.609)),
        ], [
            E(1,.548,.697,.055,.051),
        ], [E(1,.549,.580,.054,.039)]),
    ]

    # A4C: the septum separates adjacent ventricles, with a shorter RV
    # free wall and a more apically inserted tricuspid junction.
    a4 = [
        P([
            L(1.14,.021,(.466,.600),(.480,.489),(.491,.376),(.508,.264),(.530,.197)),
            L(.99,.025,(.530,.197),(.578,.238),(.638,.322),(.682,.440),(.694,.582)),
        ], [
            E(.91,.570,.381,.035,.069,-9), E(1,.584,.499,.052,.058),
        ]),
        P([
            L(1,.026,(.492,.279),(.435,.321),(.379,.395),(.326,.481),(.293,.565)),
            L(.73,.021,(.499,.300),(.487,.408),(.474,.555)),
            L(.45,.025,(.293,.565),(.354,.546),(.417,.554),(.468,.571)),
        ], [
            E(.72,.439,.395,.027,.052,18), E(1,.400,.488,.049,.040,12),
        ], [E(1,.384,.554,.055,.034)]),
        P([
            L(.73,.025,(.471,.598),(.531,.578),(.611,.594),(.688,.605)),
            L(.73,.023,(.468,.585),(.463,.661),(.447,.758)),
            L(.53,.032,(.468,.761),(.535,.808),(.620,.800),(.681,.746),(.693,.660)),
            L(.40,.031,(.294,.586),(.272,.659),(.294,.728),(.371,.759)),
        ], [
            E(1,.576,.697,.055,.048), E(.76,.369,.665,.045,.046),
        ], [E(1,.580,.596,.066,.035), E(.70,.379,.555,.053,.034)]),
    ]

    # PSAX mitral: near and far LV arcs enclose the same lumen. The mobile
    # mitral apparatus lies inside the ring; the RV crescent is anterior.
    def arc(lo, hi):
        ts = np.linspace(lo, hi, 15) * math.pi / 180
        return list(zip(.518 + .160*np.cos(ts), .540 + .154*np.sin(ts)))

    psax = [
        P([
            L(1,.024,*arc(171,366)),
        ], [
            E(1,.517,.463,.053,.031), E(.57,.448,.504,.031,.039),
            E(.57,.589,.505,.031,.038),
        ]),
        P([
            L(1,.026,*arc(-9,187)),
        ], [
            E(1,.517,.612,.054,.029), E(.6,.450,.573,.030,.038),
            E(.6,.586,.576,.032,.037),
        ]),
        P([
            L(.76,.029,(.294,.478),(.317,.407),(.360,.350),(.420,.312),
              (.486,.302),(.552,.322),(.607,.367)),
            L(.48,.028,(.413,.539),(.469,.521),(.528,.528),(.612,.550)),
            L(.27,.026,(.430,.562),(.494,.579),(.550,.575),(.604,.554)),
        ], [
            E(.77,.414,.380,.055,.022,-26), E(.42,.348,.430,.025,.037,30),
            E(.51,.516,.465,.045,.023), E(.51,.519,.615,.047,.023),
        ], [E(1,.518,.541,.073,.046)]),
    ]

    # PLAX: oblique long interfaces, an RV near field, a narrow aortic
    # root continuing the septal contour, and the LA posterior to the root.
    plax = [
        P([
            L(1.03,.024,(.207,.573),(.304,.528),(.406,.473),(.512,.429),(.586,.412)),
            L(1,.026,(.178,.712),(.269,.699),(.374,.660),(.460,.618),(.524,.588)),
        ], [
            E(1,.320,.605,.079,.035,-24), E(1,.450,.529,.066,.039,-23),
        ]),
        P([
            L(.94,.023,(.449,.452),(.535,.419),(.615,.397),(.719,.372)),
            L(.91,.023,(.530,.520),(.597,.507),(.667,.482),(.747,.454)),
            L(.48,.030,(.340,.402),(.400,.347),(.475,.307),(.550,.310)),
        ], [
            E(1,.641,.442,.065,.022,-17), E(.82,.447,.385,.064,.033,-20),
        ], [E(1,.634,.445,.038,.034)]),
        P([
            L(.74,.025,(.463,.602),(.482,.559),(.517,.512),(.572,.508)),
            L(.59,.025,(.528,.523),(.609,.502),(.702,.475)),
            L(.86,.031,(.515,.616),(.567,.665),(.643,.681),(.723,.651),(.768,.596)),
        ], [
            E(1,.640,.584,.067,.046,-12),
        ], [E(1,.506,.548,.050,.043)]),
    ]

    anatomy = [a2, a3, a4, psax, plax]
    masses = [
        (.45,.235,.315), (.37,.37,.26), (.37,.35,.28),
        (.365,.375,.26), (.43,.32,.25),
    ]
    motion_fraction = [
        (.15,.27,.28), (.14,.26,.27), (.15,.24,.29),
        (.31,.31,.48), (.16,.23,.30),
    ]

    cells = (np.arange(28, dtype=np.float64) + .5) / 28
    gx, gy = np.meshgrid(cells, cells)
    bank = np.empty((5, 60, 3, 4, 28, 28), dtype=np.float32)
    prior = np.empty((1, 5, 60, 9, 9), dtype=np.float32)
    shx, shy = grid(4)
    poses = list(itertools.product(
        [.74, .97, 1.22], [.87, 1.14], [-24,-12,0,12,24], [1,-1]
    ))

    for k, parts in enumerate(anatomy):
        for i, (scale, aspect, deg, side) in enumerate(poses):
            ang = math.radians(deg * (1.2 if k == 4 else 1.0))
            c, s = math.cos(ang), math.sin(ang)
            xs, ys = side * scale * aspect, scale
            X = .5 + (c*(gx-.5) + s*(gy-.52)) / xs
            Y = .52 + (-s*(gx-.5) + c*(gy-.52)) / ys

            def blobs(regions):
                acc = np.zeros_like(X)
                for w, cx, cy, rx, ry, theta in regions:
                    a = math.radians(theta)
                    ct, st = math.cos(a), math.sin(a)
                    du, dv = X-cx, Y-cy
                    u = (ct*du + st*dv) / rx
                    v = (-st*du + ct*dv) / ry
                    acc += w * unit(np.exp(-.5*(u*u + v*v)))
                return unit(acc)

            for j, (lines, cavities, mobile) in enumerate(parts):
                wall = np.zeros_like(X)
                co = np.zeros_like(X)
                si = np.zeros_like(X)
                for w, sd, pts in lines:
                    dist = np.full_like(X, 1.e6)
                    cc = np.zeros_like(X)
                    ss = np.zeros_like(X)
                    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
                        dx, dy = bx-ax, by-ay
                        t = np.clip(((X-ax)*dx + (Y-ay)*dy) /
                                    max(dx*dx + dy*dy, 1.e-12), 0, 1)
                        ds = (X-ax-t*dx)**2 + (Y-ay-t*dy)**2
                        tx = c*xs*dx - s*ys*dy
                        ty = s*xs*dx + c*ys*dy
                        length2 = max(tx*tx + ty*ty, 1.e-12)
                        use = ds < dist
                        cc = np.where(use, (tx*tx-ty*ty)/length2, cc)
                        ss = np.where(use, 2*tx*ty/length2, ss)
                        dist = np.minimum(dist, ds)
                    ribbon = w * unit(np.exp(-dist / (2*sd*sd)))
                    wall += ribbon
                    co += ribbon * cc
                    si += ribbon * ss

                total = wall.sum()
                wall /= total
                co /= total
                si /= total
                blood = blobs(cavities)
                moving = .16*wall + .84*blobs(mobile) if mobile else wall
                wm = motion_fraction[k][j]
                # Equal positive and negative spatial mass in the first two
                # fields. Template size alone cannot increase the response.
                filt = np.stack([
                    (1-wm)*(wall-blood), wm*(moving-blood), .36*co, .36*si
                ])
                bank[k,i,j] = 15.5 * masses[k][j] * filt

            # This is a log prior ONLY in the attention distribution.
            cost = .036*shx**2 + .029*shy**2 + .14*(deg/24)**2
            cost += .12 if scale != .97 else 0.
            if side < 0 and k in (2, 4):
                cost += .31
            prior[0,k,i] = -cost

    d["parts.weight"] = bank.reshape(900, 4, 28, 28)
    d["elasticity"] = np.array([
        [.15,.24,.35], [.15,.24,.34], [.15,.25,.33],
        [.12,.12,.36], [.16,.24,.33],
    ]).reshape(1, 5, 1, 3, 1, 1)
    d["pose_prior"] = prior
    d["sharpness"] = np.array([1.45])
    d["heads.views.weight"] = np.eye(5) - np.full((5, 5), .2)
    return {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in d.items()}
```


<details><summary>Diagnostic</summary>

```
PARAMETERS: total=2,850,386 | non-zero=646,334 (22.7%) | tensors=14
PER-TENSOR WEIGHT SUMMARY:
  blur.weight                              shape=[2, 1, 23, 23] mean=+0.0019 std=0.0098 min=+0.000 max=+0.206 l2=0.325 nz=0.56
  clip_gain                                shape=[1, 1, 1, 1]   mean=+224.0000 std=0.0000 min=+224.000 max=+224.000 l2=224.000 nz=1.00
  edges.weight                             shape=[12, 1, 13, 13] mean=+0.0000 std=0.0198 min=-0.083 max=+0.083 l2=0.892 nz=0.89
  elasticity                               shape=[1, 5, 1, 3, 1, 1] mean=+0.2353 std=0.0864 min=+0.120 max=+0.360 l2=0.971 nz=1.00
  field_gain                               shape=[1, 4, 1, 1]   mean=+3.6625 std=2.3902 min=+2.150 max=+7.800 l2=8.747 nz=1.00
  flux.weight                              shape=[32, 16, 1, 1] mean=+0.0000 std=0.2461 min=-0.500 max=+0.938 l2=5.568 nz=0.62
  heads.views.weight                       shape=[5, 5]         mean=+0.0000 std=0.4000 min=-0.200 max=+0.800 l2=2.000 nz=1.00
  level.weight                             shape=[1, 16, 1, 1]  mean=+0.0625 std=0.0000 min=+0.062 max=+0.062 l2=0.250 nz=1.00
  parts.weight                             shape=[900, 4, 28, 28] mean=-0.0001 std=0.0163 min=-0.697 max=+0.513 l2=27.416 nz=0.22
  pose_prior                               shape=[1, 5, 60, 9, 9] mean=-0.6453 std=0.3084 min=-1.610 max=-0.000 l2=111.498 nz=1.00
  sharpness                                shape=[1]            mean=+1.4500 std=0.0000 min=+1.450 max=+1.450 l2=1.450 nz=1.00
  spin.weight                              shape=[2, 12, 1, 1]  mean=+0.0000 std=0.6834 min=-1.350 max=+1.350 l2=3.348 nz=0.50
  support.bias                             shape=[1]            mean=-0.7400 std=0.0000 min=-0.740 max=-0.740 l2=0.740 nz=1.00
  support.weight                           shape=[1, 1, 1, 1]   mean=+18.0000 std=0.0000 min=+18.000 max=+18.000 l2=18.000 nz=1.00

SYNTHETIC SIGNAL-FLOW & LOGIT CALIBRATION (analytic probes, zero real data):
  probe                  |           A2C |           A3C |           A4C |   PSAX Mitral | PLAX Standard | top_class (prob)
  dark_uniform (0.05)    |       +0.0000 |       +0.0000 |       -0.0000 |       -0.0000 |       +0.0000 | A2C (0.20)
  mid_uniform (0.25)     |       +0.0000 |       +0.0000 |       +0.0000 |       +0.0000 |       +0.0000 | A2C (0.20)
  bright_uniform (0.65)  |       +0.0000 |       +0.0000 |       -0.0000 |       -0.0000 |       +0.0000 | A2C (0.20)
  sector_cone_flat       |       +0.0557 |       +0.0022 |       -0.0336 |       +0.0022 |       -0.0265 | A2C (0.21)
  sector_cone_speckle    |       +0.0542 |       +0.0014 |       -0.0351 |       +0.0049 |       -0.0254 | A2C (0.21)
  sector_ring_pulsing    |       +0.2224 |       -0.2456 |       +0.1344 |       +0.0574 |       -0.1686 | A2C (0.25)

RANDOM [0, 1] NOISE (16 clips) — BASELINE BALANCE CHECK:
  A2C             : logit=+0.0013 ± 0.0056 | mean_prob=0.200 | argmax_wins=5/16
  A3C             : logit=-0.0000 ± 0.0039 | mean_prob=0.200 | argmax_wins=1/16
  A4C             : logit=+0.0015 ± 0.0049 | mean_prob=0.200 | argmax_wins=4/16
  PSAX Mitral     : logit=-0.0019 ± 0.0048 | mean_prob=0.200 | argmax_wins=1/16
  PLAX Standard   : logit=-0.0008 ± 0.0098 | mean_prob=0.200 | argmax_wins=5/16

EFFECTIVE 7x7 SPATIAL SENSITIVITY MAPS d(logit_c - mean_logit)/dx ON NEUTRAL SPECKLED SECTOR CONE
(scaled to [-9, +9]; + means brighter tissue there boosts class c; - means darker blood cavity there boosts class c; row 0 = apex, row 6 = far field):
  [0] A2C (max |grad|=1.689e-04):
      +0 +0 +0 +0 +0 +0 +0
      +0 +0 +0 +2 +0 +0 +0
      +0 +0 +0 +1 +0 +0 +0
      +0 +0 -1 -7 +2 +0 +0
      +0 +1 +5 -5 +3 +1 +0
      +0 +0 +1 -9 +1 +0 +0
      +0 +0 +2 +2 +2 +0 +0
  [1] A3C (max |grad|=4.501e-05):
      +0 +0 +0 +0 +0 +0 +0
      +0 +0 +0 +4 +0 +0 +0
      +0 +0 +1 +0 -1 +0 +0
      +0 +0 -5 +0 +1 +0 +0
      +0 +1 +4 +8 -2 +0 +0
      +0 -2 +1 -9 -7 -1 +0
      +0 +0 +2 +2 +2 +0 +0
  [2] A4C (max |grad|=1.580e-04):
      +0 +0 +0 +0 +0 +0 +0
      +0 +0 +0 +3 +0 +0 +0
      +0 +0 +0 -2 -1 +0 +0
      +0 +0 -2 +1 +1 +0 +0
      +0 -1 +2 +9 -2 -1 +0
      +0 -1 -2 +0 -2 +0 +0
      +0 +0 +0 +0 +0 +0 +0
  [3] PSAX Mitral (max |grad|=1.660e-04):
      +0 +0 +0 +0 +0 +0 +0
      +0 +0 +0 -2 +0 +0 +0
      +0 +0 +0 +2 +1 +0 +0
      +0 +0 +1 -2 +0 +0 +0
      +0 +1 +0 -9 +0 +1 +0
      +0 +1 +1 +5 +2 +1 +0
      +0 +0 -1 -1 -1 +0 +0
  [4] PLAX Standard (max |grad|=1.494e-04):
      +0 +0 +0 +0 +0 +0 +0
      +0 +0 +0 -4 +0 +0 +0
      +0 +0 -1 -2 +0 +0 +0
      +0 +0 +4 +9 -3 +0 +0
      +0 -1 -8 +3 -1 -1 +0
      +0 +0 +0 +8 +1 -1 +0
      +0 +0 -1 -2 -1 +0 +0
```

</details>

<details><summary>Code written: builder.py</summary>

```python
# builder.py
import itertools
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    d = {}

    def unit(a):
        return a / max(float(a.sum()), 1.e-30)

    def grid(radius):
        t = np.arange(-radius, radius + 1, dtype=np.float64)
        return np.meshgrid(t, t)

    # L2-normalized pooled video -> units of clip RMS.
    d["clip_gain"] = np.full((1, 1, 1, 1), math.sqrt(16 * 56 * 56))
    d["level.weight"] = np.full((1, 16, 1, 1), 1.0 / 16)

    # The first bank measures deviation from the clip mean. The second bank
    # measures local changes between two short frame averages, both polarities.
    # Neither bank divides by a potentially vanishing temporal variance.
    flux = np.zeros((32, 16))
    flux[:16] = np.eye(16) - 1.0 / 16
    for j in range(8):
        t = int(round(12 * j / 7))
        flux[16 + 2*j, t:t+4] = [-.5, -.5, .5, .5]
        flux[17 + 2*j] = -flux[16 + 2*j]
    d["flux.weight"] = flux.reshape(32, 16, 1, 1)

    d["support.weight"] = np.full((1, 1, 1, 1), 18.0)
    d["support.bias"] = np.array([-.74])
    x, y = grid(11)
    rr = x*x + y*y
    d["blur.weight"] = np.stack([
        unit(np.exp(-rr / (2 * .88**2))),
        unit(np.exp(-rr / (2 * 5.7**2))),
    ])[:, None]

    # Axial orientation: ridge and unsigned edge evidence along tangent a
    # contributes (cos(2a), sin(2a)). Isotropic texture largely cancels.
    x, y = grid(6)
    edges = []
    spin = np.zeros((2, 12))
    for i in range(4):
        a = math.pi * i / 4
        u = x * math.cos(a) + y * math.sin(a)
        v = y * math.cos(a) - x * math.sin(a)
        along = np.exp(-.5 * (u / 2.55)**2)
        ridge = unit(along * np.exp(-.5 * (v / .76)**2))
        ridge -= unit(along * np.exp(-.5 * (v / 2.15)**2))
        step = along * v * np.exp(-.5 * (v / 1.2)**2)
        step /= np.maximum(step, 0).sum()
        edges.extend([ridge, step, -step])
        axial = np.array([math.cos(2*a), math.sin(2*a)])
        spin[:, 3*i:3*i+3] = axial[:, None] * np.array([1.35, .70, .70])
    d["edges.weight"] = np.stack(edges)[:, None]
    d["spin.weight"] = spin.reshape(2, 12, 1, 1)
    d["field_gain"] = np.array([2.15, 7.8, 2.35, 2.35]).reshape(1, 4, 1, 1)

    # Lines are positive reflectors with positional uncertainty. Ellipses
    # sample dark blood pools or moving tissue, as specified by each part.
    def L(weight, sd, *points):
        return weight, sd, points

    def E(weight, cx, cy, sx, sy, angle=0):
        return weight, cx, cy, sx, sy, angle

    def P(lines, blood, mobile=()):
        return lines, blood, mobile

    # A2C: tapered LV, uninterrupted basal side walls, then a single AV
    # junction and an atrium in series with the LV.
    a2 = [
        P([
            L(1,.024,(.358,.548),(.372,.413),(.409,.303),(.459,.220),(.490,.192)),
            L(1,.024,(.490,.192),(.541,.232),(.596,.334),(.631,.446),(.643,.548)),
        ], [
            E(1,.495,.374,.049,.077), E(.92,.505,.498,.071,.058),
        ]),
        P([
            L(1,.028,(.367,.442),(.349,.521),(.354,.585),(.385,.623)),
            L(1,.028,(.633,.433),(.651,.512),(.652,.583),(.626,.622)),
            L(.42,.028,(.382,.610),(.453,.593),(.524,.605),(.620,.614)),
        ], [
            E(1,.506,.535,.077,.044),
        ], [E(1,.508,.605,.069,.035)]),
        P([
            L(.68,.030,(.386,.624),(.389,.701),(.418,.769),(.476,.805)),
            L(.85,.029,(.476,.805),(.552,.810),(.616,.770),(.641,.701),(.624,.623)),
            L(.48,.027,(.382,.606),(.463,.588),(.530,.602),(.619,.612)),
        ], [
            E(1,.515,.705,.063,.049),
        ], [E(1,.504,.601,.068,.039)]),
    ]

    # A3C: apical LV plus an oblique basal outflow channel alongside the
    # mitral inlet. The outflow evidence requires both boundaries and a lumen.
    a3 = [
        P([
            L(.90,.024,(.392,.502),(.397,.414),(.426,.315),(.476,.232),(.513,.195)),
            L(1.10,.025,(.513,.195),(.570,.243),(.619,.349),(.643,.470),(.639,.583)),
        ], [
            E(1,.512,.376,.047,.078), E(1,.525,.494,.063,.060),
        ]),
        P([
            L(1,.022,(.397,.426),(.395,.488),(.367,.551),(.318,.629),(.280,.706)),
            L(1,.022,(.495,.554),(.454,.615),(.405,.686),(.364,.746)),
            L(.26,.027,(.337,.372),(.314,.421),(.302,.490),(.315,.537)),
        ], [
            E(1,.381,.627,.025,.071,32), E(.58,.427,.550,.032,.042,30),
            E(.25,.351,.453,.026,.044),
        ], [E(1,.375,.641,.038,.041)]),
        P([
            L(.82,.025,(.480,.568),(.537,.568),(.583,.588),(.633,.609)),
            L(.69,.026,(.457,.622),(.439,.690),(.454,.766),(.499,.799)),
            L(.86,.028,(.499,.799),(.580,.804),(.643,.751),(.655,.676),(.633,.609)),
        ], [
            E(1,.548,.697,.055,.051),
        ], [E(1,.549,.580,.054,.039)]),
    ]

    # A4C: the septum separates adjacent ventricles, with a shorter RV
    # free wall and a more apically inserted tricuspid junction.
    a4 = [
        P([
            L(1.14,.021,(.466,.600),(.480,.489),(.491,.376),(.508,.264),(.530,.197)),
            L(.99,.025,(.530,.197),(.578,.238),(.638,.322),(.682,.440),(.694,.582)),
        ], [
            E(.91,.570,.381,.035,.069,-9), E(1,.584,.499,.052,.058),
        ]),
        P([
            L(1,.026,(.492,.279),(.435,.321),(.379,.395),(.326,.481),(.293,.565)),
            L(.73,.021,(.499,.300),(.487,.408),(.474,.555)),
            L(.45,.025,(.293,.565),(.354,.546),(.417,.554),(.468,.571)),
        ], [
            E(.72,.439,.395,.027,.052,18), E(1,.400,.488,.049,.040,12),
        ], [E(1,.384,.554,.055,.034)]),
        P([
            L(.73,.025,(.471,.598),(.531,.578),(.611,.594),(.688,.605)),
            L(.73,.023,(.468,.585),(.463,.661),(.447,.758)),
            L(.53,.032,(.468,.761),(.535,.808),(.620,.800),(.681,.746),(.693,.660)),
            L(.40,.031,(.294,.586),(.272,.659),(.294,.728),(.371,.759)),
        ], [
            E(1,.576,.697,.055,.048), E(.76,.369,.665,.045,.046),
        ], [E(1,.580,.596,.066,.035), E(.70,.379,.555,.053,.034)]),
    ]

    # PSAX mitral: near and far LV arcs enclose the same lumen. The mobile
    # mitral apparatus lies inside the ring; the RV crescent is anterior.
    def arc(lo, hi):
        ts = np.linspace(lo, hi, 15) * math.pi / 180
        return list(zip(.518 + .160*np.cos(ts), .540 + .154*np.sin(ts)))

    psax = [
        P([
            L(1,.024,*arc(171,366)),
        ], [
            E(1,.517,.463,.053,.031), E(.57,.448,.504,.031,.039),
            E(.57,.589,.505,.031,.038),
        ]),
        P([
            L(1,.026,*arc(-9,187)),
        ], [
            E(1,.517,.612,.054,.029), E(.6,.450,.573,.030,.038),
            E(.6,.586,.576,.032,.037),
        ]),
        P([
            L(.76,.029,(.294,.478),(.317,.407),(.360,.350),(.420,.312),
              (.486,.302),(.552,.322),(.607,.367)),
            L(.48,.028,(.413,.539),(.469,.521),(.528,.528),(.612,.550)),
            L(.27,.026,(.430,.562),(.494,.579),(.550,.575),(.604,.554)),
        ], [
            E(.77,.414,.380,.055,.022,-26), E(.42,.348,.430,.025,.037,30),
            E(.51,.516,.465,.045,.023), E(.51,.519,.615,.047,.023),
        ], [E(1,.518,.541,.073,.046)]),
    ]

    # PLAX: oblique long interfaces, an RV near field, a narrow aortic
    # root continuing the septal contour, and the LA posterior to the root.
    plax = [
        P([
            L(1.03,.024,(.207,.573),(.304,.528),(.406,.473),(.512,.429),(.586,.412)),
            L(1,.026,(.178,.712),(.269,.699),(.374,.660),(.460,.618),(.524,.588)),
        ], [
            E(1,.320,.605,.079,.035,-24), E(1,.450,.529,.066,.039,-23),
        ]),
        P([
            L(.94,.023,(.449,.452),(.535,.419),(.615,.397),(.719,.372)),
            L(.91,.023,(.530,.520),(.597,.507),(.667,.482),(.747,.454)),
            L(.48,.030,(.340,.402),(.400,.347),(.475,.307),(.550,.310)),
        ], [
            E(1,.641,.442,.065,.022,-17), E(.82,.447,.385,.064,.033,-20),
        ], [E(1,.634,.445,.038,.034)]),
        P([
            L(.74,.025,(.463,.602),(.482,.559),(.517,.512),(.572,.508)),
            L(.59,.025,(.528,.523),(.609,.502),(.702,.475)),
            L(.86,.031,(.515,.616),(.567,.665),(.643,.681),(.723,.651),(.768,.596)),
        ], [
            E(1,.640,.584,.067,.046,-12),
        ], [E(1,.506,.548,.050,.043)]),
    ]

    anatomy = [a2, a3, a4, psax, plax]
    masses = [
        (.45,.235,.315), (.37,.37,.26), (.37,.35,.28),
        (.365,.375,.26), (.43,.32,.25),
    ]
    motion_fraction = [
        (.15,.27,.28), (.14,.26,.27), (.15,.24,.29),
        (.31,.31,.48), (.16,.23,.30),
    ]

    cells = (np.arange(28, dtype=np.float64) + .5) / 28
    gx, gy = np.meshgrid(cells, cells)
    bank = np.empty((5, 60, 3, 4, 28, 28), dtype=np.float32)
    prior = np.empty((1, 5, 60, 9, 9), dtype=np.float32)
    shx, shy = grid(4)
    poses = list(itertools.product(
        [.74, .97, 1.22], [.87, 1.14], [-24,-12,0,12,24], [1,-1]
    ))

    for k, parts in enumerate(anatomy):
        for i, (scale, aspect, deg, side) in enumerate(poses):
            ang = math.radians(deg * (1.2 if k == 4 else 1.0))
            c, s = math.cos(ang), math.sin(ang)
            xs, ys = side * scale * aspect, scale
            X = .5 + (c*(gx-.5) + s*(gy-.52)) / xs
            Y = .52 + (-s*(gx-.5) + c*(gy-.52)) / ys

            def blobs(regions):
                acc = np.zeros_like(X)
                for w, cx, cy, rx, ry, theta in regions:
                    a = math.radians(theta)
                    ct, st = math.cos(a), math.sin(a)
                    du, dv = X-cx, Y-cy
                    u = (ct*du + st*dv) / rx
                    v = (-st*du + ct*dv) / ry
                    acc += w * unit(np.exp(-.5*(u*u + v*v)))
                return unit(acc)

            for j, (lines, cavities, mobile) in enumerate(parts):
                wall = np.zeros_like(X)
                co = np.zeros_like(X)
                si = np.zeros_like(X)
                for w, sd, pts in lines:
                    dist = np.full_like(X, 1.e6)
                    cc = np.zeros_like(X)
                    ss = np.zeros_like(X)
                    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
                        dx, dy = bx-ax, by-ay
                        t = np.clip(((X-ax)*dx + (Y-ay)*dy) /
                                    max(dx*dx + dy*dy, 1.e-12), 0, 1)
                        ds = (X-ax-t*dx)**2 + (Y-ay-t*dy)**2
                        tx = c*xs*dx - s*ys*dy
                        ty = s*xs*dx + c*ys*dy
                        length2 = max(tx*tx + ty*ty, 1.e-12)
                        use = ds < dist
                        cc = np.where(use, (tx*tx-ty*ty)/length2, cc)
                        ss = np.where(use, 2*tx*ty/length2, ss)
                        dist = np.minimum(dist, ds)
                    ribbon = w * unit(np.exp(-dist / (2*sd*sd)))
                    wall += ribbon
                    co += ribbon * cc
                    si += ribbon * ss

                total = wall.sum()
                wall /= total
                co /= total
                si /= total
                blood = blobs(cavities)
                moving = .16*wall + .84*blobs(mobile) if mobile else wall
                wm = motion_fraction[k][j]
                # Equal positive and negative spatial mass in the first two
                # fields. Template size alone cannot increase the response.
                filt = np.stack([
                    (1-wm)*(wall-blood), wm*(moving-blood), .36*co, .36*si
                ])
                bank[k,i,j] = 15.5 * masses[k][j] * filt

            # This is a log prior ONLY in the attention distribution.
            cost = .036*shx**2 + .029*shy**2 + .14*(deg/24)**2
            cost += .12 if scale != .97 else 0.
            if side < 0 and k in (2, 4):
                cost += .31
            prior[0,k,i] = -cost

    d["parts.weight"] = bank.reshape(900, 4, 28, 28)
    d["elasticity"] = np.array([
        [.15,.24,.35], [.15,.24,.34], [.15,.25,.33],
        [.12,.12,.36], [.16,.24,.33],
    ]).reshape(1, 5, 1, 3, 1, 1)
    d["pose_prior"] = prior
    d["sharpness"] = np.array([1.45])
    d["heads.views.weight"] = np.eye(5) - np.full((5, 5), .2)
    return {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in d.items()}
```

</details>

<details><summary>Code written: model.py</summary>

```python
# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class EchoViews(nn.Module):
    def __init__(self):
        super().__init__()
        self.pixel_pool = nn.AvgPool2d(4)
        self.clip_gain = nn.Parameter(torch.empty(1, 1, 1, 1))
        self.level = nn.Conv2d(16, 1, 1, bias=False)
        self.flux = nn.Conv2d(16, 32, 1, bias=False)

        self.support = nn.Conv2d(1, 1, 1)
        self.close_pool = nn.MaxPool2d(9, stride=1, padding=4)
        self.trim_pool = nn.MaxPool2d(5, stride=1, padding=2)
        self.blur = nn.Conv2d(
            1, 2, 23, padding=11, padding_mode="replicate", bias=False
        )

        self.edges = nn.Conv2d(
            1, 12, 13, padding=6, padding_mode="replicate", bias=False
        )
        self.spin = nn.Conv2d(12, 2, 1, bias=False)
        self.field_gain = nn.Parameter(torch.empty(1, 4, 1, 1))
        self.cell_pool = nn.AvgPool2d(2)

        self.parts = nn.Conv2d(4, 900, 28, padding=4, bias=False)
        self.part_pool = nn.MaxPool2d(3, stride=1, padding=1)
        self.elasticity = nn.Parameter(torch.empty(1, 5, 1, 3, 1, 1))
        self.pose_prior = nn.Parameter(torch.empty(1, 5, 60, 9, 9))
        self.sharpness = nn.Parameter(torch.empty(1))
        self.heads = nn.ModuleDict({"views": nn.Linear(5, 5, bias=False)})

    def forward(self, x):
        v = self.pixel_pool(x)
        v = self.clip_gain * F.normalize(
            v.flatten(1), dim=1, eps=1.e-5
        ).reshape_as(v)
        s = self.level(v)
        m = F.relu(self.flux(v)).mean(dim=1, keepdim=True)

        # Closing preserves small anechoic holes as valid imaging locations.
        # Trimming rejects partial-volume samples along the outer fan edge.
        g = torch.tanh(F.relu(self.support(s)))
        g = -self.close_pool(-self.close_pool(g))
        g = -self.trim_pool(-g)

        z = torch.cat((s * g, m * g, g), dim=1)
        z = self.blur(z.reshape(-1, 1, 56, 56))
        near, far = z.reshape(x.size(0), 3, 2, 56, 56).unbind(dim=2)
        sn, mn, gn = near.chunk(3, dim=1)
        sf, mf, gf = far.chunk(3, dim=1)

        # Difference of two support-normalized averages. Cross multiplication
        # cancels a constant interior level even when kernel coverage differs.
        den = gn * gf + 1.e-4
        sc = g * ((sn * gf - sf * gn) / den)
        mc = g * ((mn * gf - mf * gn) / den)
        axis = self.spin(F.relu(self.edges(sc)))
        field = self.cell_pool(
            g * torch.tanh(self.field_gain * torch.cat((sc, mc, axis), dim=1))
        )

        r = self.parts(field)
        p = self.part_pool(r).reshape(x.size(0), 5, 60, 3, 9, 9)
        r = r.reshape_as(p)
        evidence = (r + self.elasticity * (p - r)).sum(dim=3)
        att = F.softmax(
            (self.sharpness * evidence + self.pose_prior).flatten(2), dim=2
        )
        return self.heads["views"]((att * evidence.flatten(2)).sum(dim=2))


def build_model() -> nn.Module:
    return EchoViews()
```

</details>
