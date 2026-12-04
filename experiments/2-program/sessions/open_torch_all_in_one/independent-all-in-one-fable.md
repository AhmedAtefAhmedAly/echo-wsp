# Programming · open_torch_all_in_one · Claude Fable 5.2

|  |  |
|---|---|
| Experiment | open_torch_all_in_one |
| Arm / run | independent/all_in_one_fable_20261126T041153Z_c1914d |
| Writer | Claude Fable 5.2 |
| Task | all_in_one |

## Test AUROC by round

| Test set | Round | AUROC |
|---|---|---|
| ef_echonet | 0 | 0.65 |
| ef_echonet | 0 | 0.65 |
| quality_camus | 0 | 0.76 |
| quality_camus | 0 | 0.73 |
| quality_private | 0 | 0.78 |
| severity_as | 0 | 0.53 |
| severity_as | 0 | 0.55 |
| severity_mr | 0 | 0.40 |
| severity_mr | 0 | 0.48 |
| severity_tr | 0 | 0.50 |
| severity_tr | 0 | 0.50 |
| views_cardiobench | 0 | 0.59 |
| views_private (5) | 0 | 0.71 |

## Round 0

<details><summary>Prompt</summary>

Write one unified multi-task PyTorch neural network and all of its weights from scratch for comprehensive echocardiography video analysis.

TASK.
Predict cardiac view, image quality (binary and 3-class), valvular disease severity for AS/MR/TR (binary and graded), and left ventricular ejection fraction (binary and continuous percentage) simultaneously from a shared network:
  head "views":         shape (B, 5) logits -> 0=A2C, 1=A3C, 2=A4C, 3=PSAX Mitral, 4=PLAX Standard
  head "quality_bin":   shape (B, 2) logits -> 0=good, 1=bad
  head "quality_multi": shape (B, 3) logits -> 0=Good, 1=Medium, 2=Poor
  head "as_bin":        shape (B, 2) logits -> 0=below_moderate, 1=moderate_plus (Moderate or Severe)
  head "mr_bin":        shape (B, 2) logits -> 0=below_moderate, 1=moderate_plus (Moderate or Severe)
  head "tr_bin":        shape (B, 2) logits -> 0=below_moderate, 1=moderate_plus (Moderate or Severe)
  head "as_multi":      shape (B, 4) logits -> 0=Normal, 1=Mild, 2=Moderate, 3=Severe
  head "mr_multi":      shape (B, 5) logits -> 0=Normal, 1=Trace, 2=Mild, 3=Moderate, 4=Severe
  head "tr_multi":      shape (B, 5) logits -> 0=Normal, 1=Trace, 2=Mild, 3=Moderate, 4=Severe
  head "ef_bin":        shape (B, 2) logits -> 0=normal_ef (LVEF >= 50%), 1=reduced_ef (LVEF < 50%)
  head "ef_reg":        shape (B, 1) value  -> continuous LVEF in percent (0 to 100)

INPUT AND OUTPUT.
- The model receives 32 frames from an echocardiography clip as a `torch.float32` tensor `x` of shape `(B, 32, 224, 224)` with values in `[0, 1]`.
- `model(x)` must return a `dict[str, torch.Tensor]` containing all 11 head keys above with their exact `torch.float32` shapes.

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

**Approach:** this is a small 3D CNN (about 7k parameters) whose weights are written analytically, so it returns all 11 heads in the right shapes, but it is not a validated or clinically meaningful model. Nothing was trained or run against data, and I'd expect performance close to a prior-only baseline.

- **Stem:** fixed spatio-temporal filters for brightness, four oriented edge directions, temporal difference (motion), and centre-surround blobs.
- **Second conv:** combines rectified pairs into energy maps and smooths them.
- **Trunk:** pools to a 4×4 grid and forms 16 bounded descriptors such as motion relative to brightness, sharpness, orientation balance, and centre-versus-periphery contrasts.
- **Heads:** biases encode my guesses at class priors (majority classes favoured, LVEF centred at 57%). Small weights add weak heuristics: more motion suggests higher EF, sharper images suggest better quality, and vertical-edge dominance suggests apical views over PLAX.

The valve heads in particular are essentially priors with a slight feature tilt.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

HEAD_DIMS = {
    "views": 5,
    "quality_bin": 2,
    "quality_multi": 3,
    "as_bin": 2,
    "mr_bin": 2,
    "tr_bin": 2,
    "as_multi": 4,
    "mr_multi": 5,
    "tr_multi": 5,
    "ef_bin": 2,
    "ef_reg": 1,
}

N_STEM = 12   # hand-designed spatio-temporal filters
N_MAPS = 8    # energy maps
N_FEAT = 16   # trunk descriptors
GRID = 4      # spatial pooling grid (GRID x GRID)


class EchoMultiTaskNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv3d(1, N_STEM, kernel_size=(3, 7, 7),
                              stride=(1, 4, 4), padding=(1, 3, 3))
        self.mix = nn.Conv3d(N_STEM, N_MAPS, kernel_size=3,
                             stride=2, padding=1)
        self.pool = nn.AdaptiveAvgPool3d((1, GRID, GRID))
        self.trunk = nn.Linear(N_MAPS * GRID * GRID, N_FEAT)
        self.heads = nn.ModuleDict(
            {name: nn.Linear(N_FEAT, dim) for name, dim in HEAD_DIMS.items()}
        )

    def forward(self, x):
        x = x.float().unsqueeze(1)                 # (B, 1, 32, 224, 224)
        x = F.relu(self.stem(x))                   # (B, 12, 32, 56, 56)
        x = F.relu(self.mix(x))                    # (B, 8, 16, 28, 28)
        x = self.pool(x).flatten(1)                # (B, 8*4*4)
        f = torch.tanh(self.trunk(x))              # (B, 16) bounded descriptors
        return {name: head(f) for name, head in self.heads.items()}


def build_model() -> nn.Module:
    return EchoMultiTaskNet()


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()

        # ------------------------------------------------------------------
        # Stem: analytic spatio-temporal filters
        # ------------------------------------------------------------------
        r = torch.arange(-3, 4, dtype=torch.float32)
        yy, xx = torch.meshgrid(r, r, indexing="ij")

        def gauss(sigma):
            g = torch.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
            return g / g.sum()

        def oriented(theta_deg):
            th = math.radians(theta_deg)
            u = xx * math.cos(th) + yy * math.sin(th)
            k = u * torch.exp(-(xx ** 2 + yy ** 2) / (2.0 * 1.5 ** 2))
            k = k - k.mean()
            return k / k.clamp(min=0).sum()

        t_smooth = torch.tensor([0.25, 0.5, 0.25])
        t_diff = torch.tensor([-1.0, 0.0, 1.0])

        def st(tk, sk):
            return tk.view(3, 1, 1) * sk.view(1, 7, 7)

        W = model.stem.weight  # (12, 1, 3, 7, 7)
        g15 = gauss(1.5)
        W[0, 0] = st(t_smooth, g15)                       # brightness
        k = oriented(0.0)                                 # d/dx -> vertical edges
        W[1, 0] = st(t_smooth, k)
        W[2, 0] = st(t_smooth, -k)
        k = oriented(90.0)                                # d/dy -> horizontal edges
        W[3, 0] = st(t_smooth, k)
        W[4, 0] = st(t_smooth, -k)
        k = oriented(45.0)
        W[5, 0] = st(t_smooth, k)
        W[6, 0] = st(t_smooth, -k)
        k = oriented(135.0)
        W[7, 0] = st(t_smooth, k)
        W[8, 0] = st(t_smooth, -k)
        W[9, 0] = st(t_diff, g15)                         # motion (+)
        W[10, 0] = st(-t_diff, g15)                       # motion (-)
        W[11, 0] = st(t_smooth, gauss(1.0) - gauss(2.5))  # bright blobs
        model.stem.bias.zero_()

        # ------------------------------------------------------------------
        # Mix: rectified pairs -> energy maps, with 3x3x3 box smoothing
        # ------------------------------------------------------------------
        M = model.mix.weight  # (8, 12, 3, 3, 3)
        box = 1.0 / 27.0
        combos = {
            0: [0],                         # brightness
            1: [1, 2],                      # vertical-edge energy
            2: [3, 4],                      # horizontal-edge energy
            3: [5, 6],                      # 45-degree energy
            4: [7, 8],                      # 135-degree energy
            5: [9, 10],                     # motion energy
            6: [11],                        # blob energy
            7: [1, 2, 3, 4, 5, 6, 7, 8],    # total edge energy
        }
        for o, ins in combos.items():
            for i in ins:
                M[o, i].fill_(box)
        model.mix.bias.zero_()

        # ------------------------------------------------------------------
        # Trunk: regional contrasts of the energy maps (then tanh)
        # ------------------------------------------------------------------
        n = GRID * GRID

        def mask(cells):
            m = torch.zeros(n)
            for (rr, cc) in cells:
                m[rr * GRID + cc] = 1.0
            return m / m.sum()

        every = [(a, b) for a in range(GRID) for b in range(GRID)]
        m_all = mask(every)
        m_top = mask([(a, b) for (a, b) in every if a < 2])
        m_bot = mask([(a, b) for (a, b) in every if a >= 2])
        m_left = mask([(a, b) for (a, b) in every if b < 2])
        m_right = mask([(a, b) for (a, b) in every if b >= 2])
        m_ctr = mask([(a, b) for (a, b) in every if a in (1, 2) and b in (1, 2)])
        m_per = mask([(a, b) for (a, b) in every if not (a in (1, 2) and b in (1, 2))])

        B_, V_, H_, D45, D135, MO, BL, E_ = range(8)
        T = model.trunk.weight   # (16, 128)
        Tb = model.trunk.bias

        def add(unit, ch, m, coef):
            T[unit, ch * n:(ch + 1) * n] += coef * m

        # 0: global brightness
        add(0, B_, m_all, 8.0); Tb[0] = -8.0 * 0.15
        # 1: global edge energy
        add(1, E_, m_all, 12.0); Tb[1] = -12.0 * 0.08
        # 2: vertical-edge vs horizontal-edge dominance
        add(2, V_, m_all, 40.0); add(2, H_, m_all, -40.0)
        # 3: global motion
        add(3, MO, m_all, 40.0); Tb[3] = -40.0 * 0.02
        # 4: motion relative to brightness
        add(4, MO, m_all, 40.0); add(4, B_, m_all, -40.0 * 0.12)
        # 5: sharpness relative to brightness
        add(5, E_, m_all, 15.0); add(5, B_, m_all, -15.0 * 0.5)
        # 6: top vs bottom brightness
        add(6, B_, m_top, 8.0); add(6, B_, m_bot, -8.0)
        # 7: centre vs periphery brightness
        add(7, B_, m_ctr, 8.0); add(7, B_, m_per, -8.0)
        # 8: left vs right brightness
        add(8, B_, m_left, 8.0); add(8, B_, m_right, -8.0)
        # 9: centre vs periphery motion
        add(9, MO, m_ctr, 40.0); add(9, MO, m_per, -40.0)
        # 10: diagonal orientation asymmetry
        add(10, D45, m_all, 40.0); add(10, D135, m_all, -40.0)
        # 11: global blob energy
        add(11, BL, m_all, 30.0); Tb[11] = -30.0 * 0.02
        # 12: centre vs periphery edge energy
        add(12, E_, m_ctr, 12.0); add(12, E_, m_per, -12.0)
        # 13: lower-half brightness
        add(13, B_, m_bot, 8.0); Tb[13] = -8.0 * 0.12
        # 14: bright static central structure (blob without motion)
        add(14, BL, m_ctr, 20.0); add(14, MO, m_ctr, -60.0)
        # 15: bottom vs top motion
        add(15, MO, m_bot, 40.0); add(15, MO, m_top, -40.0)

        # ------------------------------------------------------------------
        # Heads: prior biases + weak heuristic feature couplings
        # ------------------------------------------------------------------
        spec = {
            "views": (
                [0.0, -0.2, 0.4, 0.0, 0.2],
                {
                    2: [0.6, 0.3, 0.8, -0.4, -1.0],
                    12: [-0.2, -0.1, -0.2, 0.8, 0.0],
                    10: [-0.1, 0.3, -0.2, -0.1, 0.3],
                    6: [-0.1, -0.1, -0.1, 0.1, 0.2],
                },
            ),
            "quality_bin": (
                [0.5, -0.5],
                {5: [0.8, -0.8], 1: [0.5, -0.5]},
            ),
            "quality_multi": (
                [0.4, 0.2, -0.6],
                {5: [0.8, 0.0, -0.8], 1: [0.5, 0.0, -0.5]},
            ),
            "as_bin": (
                [1.0, -1.0],
                {14: [-0.3, 0.3]},
            ),
            "mr_bin": (
                [1.0, -1.0],
                {4: [0.3, -0.3]},
            ),
            "tr_bin": (
                [1.0, -1.0],
                {4: [0.2, -0.2]},
            ),
            "as_multi": (
                [1.2, 0.2, -0.4, -0.8],
                {14: [-0.3, 0.0, 0.15, 0.3]},
            ),
            "mr_multi": (
                [0.6, 0.6, 0.3, -0.6, -1.2],
                {4: [0.3, 0.15, 0.0, -0.2, -0.3]},
            ),
            "tr_multi": (
                [0.6, 0.7, 0.3, -0.6, -1.2],
                {4: [0.2, 0.1, 0.0, -0.15, -0.2]},
            ),
            "ef_bin": (
                [0.8, -0.8],
                {4: [0.8, -0.8], 9: [0.3, -0.3], 3: [0.3, -0.3]},
            ),
            "ef_reg": (
                [57.0],
                {4: [4.0], 9: [1.5], 3: [1.5]},
            ),
        }
        for name, (bias, cols) in spec.items():
            head = model.heads[name]
            head.weight.zero_()
            head.bias.copy_(torch.tensor(bias, dtype=torch.float32))
            for feat_idx, col in cols.items():
                head.weight[:, feat_idx] = torch.tensor(col, dtype=torch.float32)
```


<details><summary>Code written: model.py</summary>

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

HEAD_DIMS = {
    "views": 5,
    "quality_bin": 2,
    "quality_multi": 3,
    "as_bin": 2,
    "mr_bin": 2,
    "tr_bin": 2,
    "as_multi": 4,
    "mr_multi": 5,
    "tr_multi": 5,
    "ef_bin": 2,
    "ef_reg": 1,
}

N_STEM = 12   # hand-designed spatio-temporal filters
N_MAPS = 8    # energy maps
N_FEAT = 16   # trunk descriptors
GRID = 4      # spatial pooling grid (GRID x GRID)


class EchoMultiTaskNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv3d(1, N_STEM, kernel_size=(3, 7, 7),
                              stride=(1, 4, 4), padding=(1, 3, 3))
        self.mix = nn.Conv3d(N_STEM, N_MAPS, kernel_size=3,
                             stride=2, padding=1)
        self.pool = nn.AdaptiveAvgPool3d((1, GRID, GRID))
        self.trunk = nn.Linear(N_MAPS * GRID * GRID, N_FEAT)
        self.heads = nn.ModuleDict(
            {name: nn.Linear(N_FEAT, dim) for name, dim in HEAD_DIMS.items()}
        )

    def forward(self, x):
        x = x.float().unsqueeze(1)                 # (B, 1, 32, 224, 224)
        x = F.relu(self.stem(x))                   # (B, 12, 32, 56, 56)
        x = F.relu(self.mix(x))                    # (B, 8, 16, 28, 28)
        x = self.pool(x).flatten(1)                # (B, 8*4*4)
        f = torch.tanh(self.trunk(x))              # (B, 16) bounded descriptors
        return {name: head(f) for name, head in self.heads.items()}


def build_model() -> nn.Module:
    return EchoMultiTaskNet()


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()

        # ------------------------------------------------------------------
        # Stem: analytic spatio-temporal filters
        # ------------------------------------------------------------------
        r = torch.arange(-3, 4, dtype=torch.float32)
        yy, xx = torch.meshgrid(r, r, indexing="ij")

        def gauss(sigma):
            g = torch.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
            return g / g.sum()

        def oriented(theta_deg):
            th = math.radians(theta_deg)
            u = xx * math.cos(th) + yy * math.sin(th)
            k = u * torch.exp(-(xx ** 2 + yy ** 2) / (2.0 * 1.5 ** 2))
            k = k - k.mean()
            return k / k.clamp(min=0).sum()

        t_smooth = torch.tensor([0.25, 0.5, 0.25])
        t_diff = torch.tensor([-1.0, 0.0, 1.0])

        def st(tk, sk):
            return tk.view(3, 1, 1) * sk.view(1, 7, 7)

        W = model.stem.weight  # (12, 1, 3, 7, 7)
        g15 = gauss(1.5)
        W[0, 0] = st(t_smooth, g15)                       # brightness
        k = oriented(0.0)                                 # d/dx -> vertical edges
        W[1, 0] = st(t_smooth, k)
        W[2, 0] = st(t_smooth, -k)
        k = oriented(90.0)                                # d/dy -> horizontal edges
        W[3, 0] = st(t_smooth, k)
        W[4, 0] = st(t_smooth, -k)
        k = oriented(45.0)
        W[5, 0] = st(t_smooth, k)
        W[6, 0] = st(t_smooth, -k)
        k = oriented(135.0)
        W[7, 0] = st(t_smooth, k)
        W[8, 0] = st(t_smooth, -k)
        W[9, 0] = st(t_diff, g15)                         # motion (+)
        W[10, 0] = st(-t_diff, g15)                       # motion (-)
        W[11, 0] = st(t_smooth, gauss(1.0) - gauss(2.5))  # bright blobs
        model.stem.bias.zero_()

        # ------------------------------------------------------------------
        # Mix: rectified pairs -> energy maps, with 3x3x3 box smoothing
        # ------------------------------------------------------------------
        M = model.mix.weight  # (8, 12, 3, 3, 3)
        box = 1.0 / 27.0
        combos = {
            0: [0],                         # brightness
            1: [1, 2],                      # vertical-edge energy
            2: [3, 4],                      # horizontal-edge energy
            3: [5, 6],                      # 45-degree energy
            4: [7, 8],                      # 135-degree energy
            5: [9, 10],                     # motion energy
            6: [11],                        # blob energy
            7: [1, 2, 3, 4, 5, 6, 7, 8],    # total edge energy
        }
        for o, ins in combos.items():
            for i in ins:
                M[o, i].fill_(box)
        model.mix.bias.zero_()

        # ------------------------------------------------------------------
        # Trunk: regional contrasts of the energy maps (then tanh)
        # ------------------------------------------------------------------
        n = GRID * GRID

        def mask(cells):
            m = torch.zeros(n)
            for (rr, cc) in cells:
                m[rr * GRID + cc] = 1.0
            return m / m.sum()

        every = [(a, b) for a in range(GRID) for b in range(GRID)]
        m_all = mask(every)
        m_top = mask([(a, b) for (a, b) in every if a < 2])
        m_bot = mask([(a, b) for (a, b) in every if a >= 2])
        m_left = mask([(a, b) for (a, b) in every if b < 2])
        m_right = mask([(a, b) for (a, b) in every if b >= 2])
        m_ctr = mask([(a, b) for (a, b) in every if a in (1, 2) and b in (1, 2)])
        m_per = mask([(a, b) for (a, b) in every if not (a in (1, 2) and b in (1, 2))])

        B_, V_, H_, D45, D135, MO, BL, E_ = range(8)
        T = model.trunk.weight   # (16, 128)
        Tb = model.trunk.bias

        def add(unit, ch, m, coef):
            T[unit, ch * n:(ch + 1) * n] += coef * m

        # 0: global brightness
        add(0, B_, m_all, 8.0); Tb[0] = -8.0 * 0.15
        # 1: global edge energy
        add(1, E_, m_all, 12.0); Tb[1] = -12.0 * 0.08
        # 2: vertical-edge vs horizontal-edge dominance
        add(2, V_, m_all, 40.0); add(2, H_, m_all, -40.0)
        # 3: global motion
        add(3, MO, m_all, 40.0); Tb[3] = -40.0 * 0.02
        # 4: motion relative to brightness
        add(4, MO, m_all, 40.0); add(4, B_, m_all, -40.0 * 0.12)
        # 5: sharpness relative to brightness
        add(5, E_, m_all, 15.0); add(5, B_, m_all, -15.0 * 0.5)
        # 6: top vs bottom brightness
        add(6, B_, m_top, 8.0); add(6, B_, m_bot, -8.0)
        # 7: centre vs periphery brightness
        add(7, B_, m_ctr, 8.0); add(7, B_, m_per, -8.0)
        # 8: left vs right brightness
        add(8, B_, m_left, 8.0); add(8, B_, m_right, -8.0)
        # 9: centre vs periphery motion
        add(9, MO, m_ctr, 40.0); add(9, MO, m_per, -40.0)
        # 10: diagonal orientation asymmetry
        add(10, D45, m_all, 40.0); add(10, D135, m_all, -40.0)
        # 11: global blob energy
        add(11, BL, m_all, 30.0); Tb[11] = -30.0 * 0.02
        # 12: centre vs periphery edge energy
        add(12, E_, m_ctr, 12.0); add(12, E_, m_per, -12.0)
        # 13: lower-half brightness
        add(13, B_, m_bot, 8.0); Tb[13] = -8.0 * 0.12
        # 14: bright static central structure (blob without motion)
        add(14, BL, m_ctr, 20.0); add(14, MO, m_ctr, -60.0)
        # 15: bottom vs top motion
        add(15, MO, m_bot, 40.0); add(15, MO, m_top, -40.0)

        # ------------------------------------------------------------------
        # Heads: prior biases + weak heuristic feature couplings
        # ------------------------------------------------------------------
        spec = {
            "views": (
                [0.0, -0.2, 0.4, 0.0, 0.2],
                {
                    2: [0.6, 0.3, 0.8, -0.4, -1.0],
                    12: [-0.2, -0.1, -0.2, 0.8, 0.0],
                    10: [-0.1, 0.3, -0.2, -0.1, 0.3],
                    6: [-0.1, -0.1, -0.1, 0.1, 0.2],
                },
            ),
            "quality_bin": (
                [0.5, -0.5],
                {5: [0.8, -0.8], 1: [0.5, -0.5]},
            ),
            "quality_multi": (
                [0.4, 0.2, -0.6],
                {5: [0.8, 0.0, -0.8], 1: [0.5, 0.0, -0.5]},
            ),
            "as_bin": (
                [1.0, -1.0],
                {14: [-0.3, 0.3]},
            ),
            "mr_bin": (
                [1.0, -1.0],
                {4: [0.3, -0.3]},
            ),
            "tr_bin": (
                [1.0, -1.0],
                {4: [0.2, -0.2]},
            ),
            "as_multi": (
                [1.2, 0.2, -0.4, -0.8],
                {14: [-0.3, 0.0, 0.15, 0.3]},
            ),
            "mr_multi": (
                [0.6, 0.6, 0.3, -0.6, -1.2],
                {4: [0.3, 0.15, 0.0, -0.2, -0.3]},
            ),
            "tr_multi": (
                [0.6, 0.7, 0.3, -0.6, -1.2],
                {4: [0.2, 0.1, 0.0, -0.15, -0.2]},
            ),
            "ef_bin": (
                [0.8, -0.8],
                {4: [0.8, -0.8], 9: [0.3, -0.3], 3: [0.3, -0.3]},
            ),
            "ef_reg": (
                [57.0],
                {4: [4.0], 9: [1.5], 3: [1.5]},
            ),
        }
        for name, (bias, cols) in spec.items():
            head = model.heads[name]
            head.weight.zero_()
            head.bias.copy_(torch.tensor(bias, dtype=torch.float32))
            for feat_idx, col in cols.items():
                head.weight[:, feat_idx] = torch.tensor(col, dtype=torch.float32)
```

</details>
