# Programming · loop_own_views · GPT-6.2-astra

|  |  |
|---|---|
| Experiment | loop_own_views |
| Arm / run | astra_20261126T050436Z_fa71f8 |
| Writer | GPT-6.2-astra |
| Task | views |

## Test AUROC by round

The round marked * had the best validation AUROC.

| Test set | Round | AUROC |
|---|---|---|
| views_cardiobench | 0 | 0.65 |
| views_cardiobench | 0 | 0.43 |
| views_cardiobench | 1 | 0.57 |
| views_cardiobench | 2 | 0.60 |
| views_cardiobench | 3 | 0.62 |
| views_cardiobench | 4 | 0.63 |
| views_cardiobench | 5 * | 0.62 |
| views_private (5) | 0 | 0.64 |
| views_private (5) | 0 | 0.51 |
| views_private (5) | 1 | 0.71 |
| views_private (5) | 2 | 0.74 |
| views_private (5) | 3 | 0.69 |
| views_private (5) | 4 | 0.73 |
| views_private (5) | 5 * | 0.74 |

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

The network scores coarse chamber arrangements at several poses and averages the evidence across four temporal windows. Its weights encode anatomical priors rather than learned features; without validation on labeled clips, its accuracy is unknown.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_model() -> nn.Module:
    side = 28
    # Two chamber configurations, two reflections, three rotations,
    # three scales, and a 3-by-3 grid of translations per view.
    n = 2 * 2 * 3 * 3 * 3 * 3

    model = nn.Sequential(
        nn.Unflatten(1, (4, 4)),                 # B, window, frame, H, W
        nn.AvgPool3d((4, 8, 8)),                 # B, 4, 1, 28, 28
        nn.Flatten(2),                           # B, 4, 784
        nn.LayerNorm(side * side, elementwise_affine=False),
        nn.Linear(side * side, 5 * n, bias=False),
        nn.Unflatten(-1, (5, n)),                # B, 4, view, pose
        nn.MaxPool2d((1, n)),                    # best pose within each view
        nn.Flatten(2),                           # B, 4, 5
        nn.Conv1d(4, 1, kernel_size=1, bias=False),
        nn.Flatten(1),                           # B, 5
    ).float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        side = 28
        t = (torch.arange(side, dtype=torch.float32) + 0.5) / side
        y, x = torch.meshgrid(t, t, indexing="ij")

        # Each entry specifies one part of a view-selective neuron's
        # receptive field: center, two radii, angle, gain, compartment.
        layouts = (
            (  # 0: A2C -- a long LV opening into a single atrium
                (.505, .421, .119, .214,   5, 1.00, "V"),
                (.470, .726, .108, .112,  -6,  .72, "A"),
            ),
            (  # 1: A3C -- LV and LA next to an oblique outflow tract
                (.462, .423, .106, .205,  12, 1.00, "V"),
                (.396, .715, .102, .105,  -5,  .65, "A"),
                (.585, .593, .049, .142, -34,  .75, "O"),
            ),
            (  # 2: A4C -- paired ventricles and paired atria
                (.575, .432, .098, .202, -11, 1.00, "V"),
                (.390, .473, .080, .154,  14,  .70, "V"),
                (.618, .724, .098, .107, -10,  .66, "A"),
                (.370, .717, .095, .103,   9,  .60, "A"),
            ),
            (  # 3: PSAX Mitral -- short-axis LV and anterior RV
                (.515, .541, .144, .151,   0, 1.00, "S"),
                (.425, .355, .118, .050, -16,  .42, "O"),
            ),
            (  # 4: PLAX Standard -- long-axis LV, aortic root, LA, RVOT
                (.401, .517, .222, .100, -13, 1.00, "L"),
                (.691, .635, .118, .099,  -7,  .69, "A"),
                (.680, .408, .138, .053, -12,  .66, "O"),
                (.400, .308, .128, .054, -10,  .36, "O"),
            ),
        )

        transforms = []
        for reflect in (1.0, -1.0):
            for degrees in (-16.0, 0.0, 16.0):
                a = math.radians(degrees)
                for scale in (.83, 1.0, 1.19):
                    c = math.cos(a) / scale
                    s = math.sin(a) / scale
                    for dx in (-.13, 0.0, .13):
                        for dy in (-.14, 0.0, .14):
                            transforms.append([
                                [reflect * c, reflect * s,
                                 -reflect * (c * dx + s * dy)],
                                [-s, c, s * dx - c * dy],
                            ])
        theta = torch.tensor(transforms, dtype=torch.float32)
        m = theta.shape[0]
        grid = F.affine_grid(theta, (m, 1, side, side), align_corners=False)

        bank = model[4].weight.view(5, 2, m, side * side)
        for label, layout in enumerate(layouts):
            for config in range(2):
                field = torch.zeros_like(x)
                for cx, cy, rx, ry, angle, gain, kind in layout:
                    if config:
                        if kind == "V":
                            rx, ry, cy = .83 * rx, .93 * ry, cy - .012
                        elif kind == "L":
                            ry *= .78
                        elif kind == "S":
                            rx, ry = .85 * rx, .85 * ry
                        elif kind == "A":
                            rx, ry = 1.09 * rx, 1.06 * ry

                    a = math.radians(angle)
                    c, s = math.cos(a), math.sin(a)
                    u = (c * (x - cx) + s * (y - cy)) / rx
                    v = (-s * (x - cx) + c * (y - cy)) / ry
                    r = torch.sqrt(u.square() + v.square())

                    # Positive weights on the boundary, negative in the
                    # lumen. Balance their masses so brightness alone
                    # cannot activate a chamber receptive field.
                    wall = torch.exp(-0.5 * ((r - 1.04) / .18).square())
                    lumen = torch.sigmoid(11.0 * (.80 - r))
                    part = wall / wall.sum() - lumen / lumen.sum()
                    field.add_(gain * part / part.norm().clamp_min(1e-8))

                    if kind == "S":
                        # Mitral leaflet echoes within the short-axis LV.
                        offset = .23 if config == 0 else .07
                        leaflet = torch.exp(
                            -0.5 * (u / .55).square()
                            -0.5 * ((v.abs() - offset) / .13).square()
                        )
                        detail = leaflet / leaflet.sum() - lumen / lumen.sum()
                        field.add_(.32 * detail / detail.norm().clamp_min(1e-8))

                poses = F.grid_sample(
                    field.view(1, 1, side, side).expand(m, -1, -1, -1),
                    grid, mode="bilinear", padding_mode="zeros",
                    align_corners=False,
                ).reshape(m, side * side)
                poses = poses - poses.mean(dim=1, keepdim=True)
                bank[label, config].copy_(F.normalize(poses, dim=1))

        model[8].weight.fill_(0.25)
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.330 (chance 0.200), accuracy 0.330
class            recall    clips you assigned to it
A2C               0.467                          85
A3C               0.133                          38
A4C               0.333                          69
PSAX Mitral       0.683                         101
PLAX Standard     0.033                           7
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        28             6            12            13             1
A3C                        31             8             8            12             1
A4C                        17            10            20            10             3
PSAX Mitral                 4             4            11            41             0
PLAX Standard               5            10            18            25             2
```

</details>

<details><summary>Code written: model.py</summary>

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_model() -> nn.Module:
    side = 28
    # Two chamber configurations, two reflections, three rotations,
    # three scales, and a 3-by-3 grid of translations per view.
    n = 2 * 2 * 3 * 3 * 3 * 3

    model = nn.Sequential(
        nn.Unflatten(1, (4, 4)),                 # B, window, frame, H, W
        nn.AvgPool3d((4, 8, 8)),                 # B, 4, 1, 28, 28
        nn.Flatten(2),                           # B, 4, 784
        nn.LayerNorm(side * side, elementwise_affine=False),
        nn.Linear(side * side, 5 * n, bias=False),
        nn.Unflatten(-1, (5, n)),                # B, 4, view, pose
        nn.MaxPool2d((1, n)),                    # best pose within each view
        nn.Flatten(2),                           # B, 4, 5
        nn.Conv1d(4, 1, kernel_size=1, bias=False),
        nn.Flatten(1),                           # B, 5
    ).float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        side = 28
        t = (torch.arange(side, dtype=torch.float32) + 0.5) / side
        y, x = torch.meshgrid(t, t, indexing="ij")

        # Each entry specifies one part of a view-selective neuron's
        # receptive field: center, two radii, angle, gain, compartment.
        layouts = (
            (  # 0: A2C -- a long LV opening into a single atrium
                (.505, .421, .119, .214,   5, 1.00, "V"),
                (.470, .726, .108, .112,  -6,  .72, "A"),
            ),
            (  # 1: A3C -- LV and LA next to an oblique outflow tract
                (.462, .423, .106, .205,  12, 1.00, "V"),
                (.396, .715, .102, .105,  -5,  .65, "A"),
                (.585, .593, .049, .142, -34,  .75, "O"),
            ),
            (  # 2: A4C -- paired ventricles and paired atria
                (.575, .432, .098, .202, -11, 1.00, "V"),
                (.390, .473, .080, .154,  14,  .70, "V"),
                (.618, .724, .098, .107, -10,  .66, "A"),
                (.370, .717, .095, .103,   9,  .60, "A"),
            ),
            (  # 3: PSAX Mitral -- short-axis LV and anterior RV
                (.515, .541, .144, .151,   0, 1.00, "S"),
                (.425, .355, .118, .050, -16,  .42, "O"),
            ),
            (  # 4: PLAX Standard -- long-axis LV, aortic root, LA, RVOT
                (.401, .517, .222, .100, -13, 1.00, "L"),
                (.691, .635, .118, .099,  -7,  .69, "A"),
                (.680, .408, .138, .053, -12,  .66, "O"),
                (.400, .308, .128, .054, -10,  .36, "O"),
            ),
        )

        transforms = []
        for reflect in (1.0, -1.0):
            for degrees in (-16.0, 0.0, 16.0):
                a = math.radians(degrees)
                for scale in (.83, 1.0, 1.19):
                    c = math.cos(a) / scale
                    s = math.sin(a) / scale
                    for dx in (-.13, 0.0, .13):
                        for dy in (-.14, 0.0, .14):
                            transforms.append([
                                [reflect * c, reflect * s,
                                 -reflect * (c * dx + s * dy)],
                                [-s, c, s * dx - c * dy],
                            ])
        theta = torch.tensor(transforms, dtype=torch.float32)
        m = theta.shape[0]
        grid = F.affine_grid(theta, (m, 1, side, side), align_corners=False)

        bank = model[4].weight.view(5, 2, m, side * side)
        for label, layout in enumerate(layouts):
            for config in range(2):
                field = torch.zeros_like(x)
                for cx, cy, rx, ry, angle, gain, kind in layout:
                    if config:
                        if kind == "V":
                            rx, ry, cy = .83 * rx, .93 * ry, cy - .012
                        elif kind == "L":
                            ry *= .78
                        elif kind == "S":
                            rx, ry = .85 * rx, .85 * ry
                        elif kind == "A":
                            rx, ry = 1.09 * rx, 1.06 * ry

                    a = math.radians(angle)
                    c, s = math.cos(a), math.sin(a)
                    u = (c * (x - cx) + s * (y - cy)) / rx
                    v = (-s * (x - cx) + c * (y - cy)) / ry
                    r = torch.sqrt(u.square() + v.square())

                    # Positive weights on the boundary, negative in the
                    # lumen. Balance their masses so brightness alone
                    # cannot activate a chamber receptive field.
                    wall = torch.exp(-0.5 * ((r - 1.04) / .18).square())
                    lumen = torch.sigmoid(11.0 * (.80 - r))
                    part = wall / wall.sum() - lumen / lumen.sum()
                    field.add_(gain * part / part.norm().clamp_min(1e-8))

                    if kind == "S":
                        # Mitral leaflet echoes within the short-axis LV.
                        offset = .23 if config == 0 else .07
                        leaflet = torch.exp(
                            -0.5 * (u / .55).square()
                            -0.5 * ((v.abs() - offset) / .13).square()
                        )
                        detail = leaflet / leaflet.sum() - lumen / lumen.sum()
                        field.add_(.32 * detail / detail.norm().clamp_min(1e-8))

                poses = F.grid_sample(
                    field.view(1, 1, side, side).expand(m, -1, -1, -1),
                    grid, mode="bilinear", padding_mode="zeros",
                    align_corners=False,
                ).reshape(m, side * side)
                poses = poses - poses.mean(dim=1, keepdim=True)
                bank[label, config].copy_(F.normalize(poses, dim=1))

        model[8].weight.fill_(0.25)
```

</details>

## Round 1

<details><summary>Prompt</summary>

Results of round 0 (you have 5 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `views`: balanced accuracy 0.330 (chance 0.200), accuracy 0.330
class            recall    clips you assigned to it
A2C               0.467                          85
A3C               0.133                          38
A4C               0.333                          69
PSAX Mitral       0.683                         101
PLAX Standard     0.033                           7
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        28             6            12            13             1
A3C                        31             8             8            12             1
A4C                        17            10            20            10             3
PSAX Mitral                 4             4            11            41             0
PLAX Standard               5            10            18            25             2

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

The revision models the PLAX ventricle as an open-ended long-axis cavity and gives A3C a separate outflow-tract detector. Chamber detectors can shift slightly relative to one another, while the PSAX ring detectors stay aligned so that a single bright arc is less likely to dominate the score.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_model() -> nn.Module:
    class ViewNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.variants = 3
            self.poses = 2 * 5 * 4  # reflection, rotation, scale
            self.groups = 5 * self.variants * self.poses

            self.temporal = nn.Conv2d(8, 9, 1, bias=False)
            self.combine = nn.Conv2d(2, 1, 1, bias=False)
            self.parts = nn.Conv2d(
                1, self.groups * 4, 32, stride=2, padding=6, bias=False
            )
            self.fixed = nn.Conv2d(
                4 * self.groups, self.groups, 1, groups=self.groups
            )
            self.mobile = nn.Conv2d(
                4 * self.groups, self.groups, 1, groups=self.groups, bias=False
            )

        def forward(self, x):
            b = x.shape[0]
            x = F.avg_pool2d(x, 7).reshape(2 * b, 8, 32, 32)
            h = F.relu(self.temporal(x))
            h = torch.cat((h[:, :1], h[:, 1:].mean(1, keepdim=True)), dim=1)
            h = F.instance_norm(h, eps=0.00004)
            h = self.combine(torch.tanh(0.74 * h))

            evidence = F.hardtanh(self.parts(h), -0.24, 0.85)
            fits = self.fixed(evidence) + self.mobile(
                F.max_pool2d(evidence, 3, stride=1, padding=1)
            )
            fits = fits.flatten(2).amax(-1)
            fits = fits.reshape(b, 2, 5, self.variants * self.poses)
            return fits.topk(4, dim=-1).values.mean(dim=(1, 3))

    model = ViewNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        model.temporal.weight.zero_()
        model.temporal.weight[0].fill_(1.0 / 8.0)
        for k in range(4):
            for t in range(2):
                i = 2 * k + t
                j = (i + 4) % 8
                model.temporal.weight[1 + 2 * k, i, 0, 0] += 0.5
                model.temporal.weight[1 + 2 * k, j, 0, 0] -= 0.5
            model.temporal.weight[2 + 2 * k].copy_(
                -model.temporal.weight[1 + 2 * k]
            )
        model.combine.weight[0, 0].fill_(0.83)
        model.combine.weight[0, 1].fill_(0.17)

        # Construct continuous receptive fields on a finer grid, then
        # sample them at each neuron's scale and orientation.
        q = (torch.arange(64, dtype=torch.float32) + 0.5) / 64
        y, x = torch.meshgrid(q, q, indexing="ij")

        def contrast(light, dark):
            return (light / light.sum().clamp_min(1e-10)
                    - dark / dark.sum().clamp_min(1e-10))

        def coords(cx, cy, rx, ry, deg):
            a = math.radians(deg)
            c, s = math.cos(a), math.sin(a)
            return ((c * (x - cx) + s * (y - cy)) / rx,
                    (-s * (x - cx) + c * (y - cy)) / ry)

        def blob(cx, cy, rx, ry, deg=0):
            u, v = coords(cx, cy, rx, ry, deg)
            return torch.exp(-0.5 * (u.square() + v.square()))

        def chamber(cx, cy, rx, ry, deg=0, taper=0.0, face="all"):
            u, v = coords(cx, cy, rx, ry, deg)
            u = u / (1.0 + taper * torch.tanh(1.6 * v))
            r = (u.abs().pow(2.2) + v.abs().pow(2.2)).pow(1 / 2.2)
            wall = torch.exp(-0.5 * ((r - 1.055) / 0.205).square())
            lumen = torch.sigmoid(10.0 * (0.77 - r))
            if face == "sides":
                wall = wall * (0.16 + 0.84 * u.abs().clamp(max=1))
            elif face == "top":
                wall = wall * torch.sigmoid(-6 * (v + 0.28))
                lumen = lumen * torch.sigmoid(-4 * v)
            elif face == "bottom":
                wall = wall * torch.sigmoid(6 * (v - 0.28))
                lumen = lumen * torch.sigmoid(4 * v)
            elif face == "lateral":
                wall = wall * torch.sigmoid(7 * (u.abs() - 0.55))
            return contrast(wall, lumen)

        def tube(cx, cy, length, radius, deg, side=0):
            u, v = coords(cx, cy, length, radius, deg)
            along = torch.exp(-0.85 * u.pow(4))
            dist = v.abs() if side == 0 else side * v
            wall = along * torch.exp(-0.5 * ((dist - 1.04) / 0.24).square())
            lumen = along * torch.exp(-0.5 * (v / 0.55).pow(4))
            return contrast(wall, lumen)

        # The four fields per hypothesis are compared independently before
        # the grouped readout combines their bounded contrast responses.
        def anatomy(label, variant):
            k = variant
            w = (1.0, 0.83, 1.14)[k]
            h = (1.0, 1.06, 0.89)[k]
            aw = (1.0, 1.12, 0.94)[k]
            by = (0.716, 0.728, 0.680)[k]

            if label == 0:
                a = (3, -4, 8)[k]
                lv = chamber(.500, .430, .120*w, .202*h, a, .17, "sides")
                cap = chamber(.500, .430, .120*w, .202*h, a, .17, "top")
                la = chamber((.486, .524, .451)[k], by,
                             .110*aw, .100*aw, -4)
                flanks = (blob(.500-.164*w, .485, .040, .085, a)
                          + blob(.500+.164*w, .485, .040, .085, a))
                muscle = contrast(flanks, blob(.500, .465, .064*w, .090))
                return [lv, cap, la, muscle]

            if label == 1:
                lv = chamber(.519, .423, .108*w, .200*h, -7, .14, "sides")
                la = chamber((.557, .587, .543)[k], by, .107*aw, .100, 8)
                # The proximal aorta diverges from the inflow chamber
                # on the basal side of the ventricle.
                ao = tube((.392, .408, .381)[k], (.641, .659, .614)[k],
                          (.121, .107, .100)[k], (.047, .039, .054)[k],
                          (-54, -72, -39)[k])
                rv = chamber(.354, .456, .064*w, .098*h, 15, .20, "sides")
                return [lv, la, ao, rv]

            if label == 2:
                delta = (0, -.014, .015)[k]
                lx, rx = .590 + delta, .396 - delta
                lv = chamber(lx, .431, .105*w, .199*h, -10, .15, "sides")
                rv = chamber(rx, .465, .096*w, .151*h, 12, .32, "sides")
                la = chamber(lx+.027, by, .103*aw, .100*aw, -7)
                ra = chamber(rx-.025, by-.012, .101*aw, .101*aw, 7)
                ias = contrast(
                    blob(.492, by-.004, .018, .061),
                    blob(lx+.026, by, .063, .065)
                    + blob(rx-.024, by, .060, .065)
                )
                return [lv, rv, la, 0.65*ra + 0.35*ias]

            if label == 3:
                cx, cy = .510, .540
                rx = (.137, .120, .156)[k]
                ry = (.142, .138, .131)[k]
                lat = chamber(cx, cy, rx, ry, 0, 0, "lateral")
                top = chamber(cx, cy, rx, ry, 0, 0, "top")
                bot = chamber(cx, cy, rx, ry, 0, 0, "bottom")
                rv = chamber(cx-.066, cy-ry-.042, .111, .044, -14)
                mv = contrast(
                    blob(cx, cy+.013, .066, .015, -8),
                    blob(cx, cy-.042, .061, .021)
                    + blob(cx, cy+.057, .060, .022)
                )
                return [lat, top, bot, .72*rv + .28*mv]

            # PLAX: long septal and posterior walls with no requirement
            # for a visible apical cap. LA and root fit independently.
            tilt = (-11, -19, -4)[k]
            vy = (.526, .543, .512)[k]
            lv = tube(.402, vy, (.194, .220, .168)[k], .092*w, tilt)
            ao = tube((.694, .655, .701)[k], (.416, .398, .448)[k],
                      .120, (.046, .041, .056)[k], (-10, -21, 1)[k])
            la = chamber((.680, .654, .687)[k], (.622, .598, .658)[k],
                         .120*aw, .090*aw, -8)
            rv = tube(.418, vy-.168*w, .117, .057, tilt-2)
            return [lv, ao, la, rv]

        weights = (
            (.38, .14, .33, .15),
            (.38, .24, .28, .10),
            (.32, .26, .20, .22),
            (.33, .23, .28, .16),
            (.42, .22, .25, .11),
        )
        # Only a fraction of the evidence may come from an offset
        # position. In particular, a short-axis ring cannot be built
        # by searching independently for its three visible arcs.
        flexibility = (
            (.00, .04, .52, .06),
            (.00, .48, .40, .44),
            (.00, .32, .54, .48),
            (.00, .02, .02, .42),
            (.00, .54, .50, .50),
        )
        bias = (-.008, .039, .014, -.026, .052)
        scales = (.74, .94, 1.15, 1.38)
        n = model.poses
        dest = model.parts.weight.view(5, 3, n, 4, 32, 32)
        wf = model.fixed.weight.view(5, 3, n, 4)
        wm = model.mobile.weight.view(5, 3, n, 4)
        bs = model.fixed.bias.view(5, 3, n)

        for label in range(5):
            matrices, priors = [], []
            angles = (-32, -16, 0, 16, 32) if label == 4 else (-24, -12, 0, 12, 24)
            for mirror in (1, -1):
                for deg in angles:
                    a = math.radians(deg)
                    for scale in scales:
                        c, s = math.cos(a)/scale, math.sin(a)/scale
                        matrices.append([[mirror*c, mirror*s, 0],
                                         [-s, c, 0]])
                        priors.append(
                            bias[label] - .006*abs(deg)/angles[-1]
                            - .007*abs(math.log(scale))
                            - (.010 if mirror < 0 and label in (2, 4) else 0)
                        )

            grid = F.affine_grid(
                torch.tensor(matrices, dtype=torch.float32),
                (n, 4, 32, 32), align_corners=False
            )
            for k in range(3):
                fields = torch.stack(anatomy(label, k), dim=0)
                sampled = F.grid_sample(
                    fields.unsqueeze(0).expand(n, -1, -1, -1), grid,
                    mode="bilinear", padding_mode="zeros", align_corners=False
                )
                pos = sampled.clamp_min(0)
                neg = (-sampled).clamp_min(0)
                pos /= pos.sum((-1, -2), keepdim=True).clamp_min(.008)
                neg /= neg.sum((-1, -2), keepdim=True).clamp_min(.008)
                dest[label, k].copy_(pos - neg)
                for j in range(4):
                    gain = weights[label][j]
                    flex = flexibility[label][j]
                    wf[label, k, :, j].fill_(gain * (1 - flex))
                    wm[label, k, :, j].fill_(gain * flex)
                bs[label, k].copy_(torch.tensor(priors, dtype=torch.float32))
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.367 (chance 0.200), accuracy 0.367
class            recall    clips you assigned to it
A2C               0.450                          69
A3C               0.050                           8
A4C               0.117                          16
PSAX Mitral       0.667                         153
PLAX Standard     0.550                          54
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        27             0             3            28             2
A3C                        21             3             5            27             4
A4C                        16             1             7            33             3
PSAX Mitral                 5             2             1            40            12
PLAX Standard               0             2             0            25            33
```

</details>

<details><summary>Code written: model.py</summary>

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_model() -> nn.Module:
    class ViewNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.variants = 3
            self.poses = 2 * 5 * 4  # reflection, rotation, scale
            self.groups = 5 * self.variants * self.poses

            self.temporal = nn.Conv2d(8, 9, 1, bias=False)
            self.combine = nn.Conv2d(2, 1, 1, bias=False)
            self.parts = nn.Conv2d(
                1, self.groups * 4, 32, stride=2, padding=6, bias=False
            )
            self.fixed = nn.Conv2d(
                4 * self.groups, self.groups, 1, groups=self.groups
            )
            self.mobile = nn.Conv2d(
                4 * self.groups, self.groups, 1, groups=self.groups, bias=False
            )

        def forward(self, x):
            b = x.shape[0]
            x = F.avg_pool2d(x, 7).reshape(2 * b, 8, 32, 32)
            h = F.relu(self.temporal(x))
            h = torch.cat((h[:, :1], h[:, 1:].mean(1, keepdim=True)), dim=1)
            h = F.instance_norm(h, eps=0.00004)
            h = self.combine(torch.tanh(0.74 * h))

            evidence = F.hardtanh(self.parts(h), -0.24, 0.85)
            fits = self.fixed(evidence) + self.mobile(
                F.max_pool2d(evidence, 3, stride=1, padding=1)
            )
            fits = fits.flatten(2).amax(-1)
            fits = fits.reshape(b, 2, 5, self.variants * self.poses)
            return fits.topk(4, dim=-1).values.mean(dim=(1, 3))

    model = ViewNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        model.temporal.weight.zero_()
        model.temporal.weight[0].fill_(1.0 / 8.0)
        for k in range(4):
            for t in range(2):
                i = 2 * k + t
                j = (i + 4) % 8
                model.temporal.weight[1 + 2 * k, i, 0, 0] += 0.5
                model.temporal.weight[1 + 2 * k, j, 0, 0] -= 0.5
            model.temporal.weight[2 + 2 * k].copy_(
                -model.temporal.weight[1 + 2 * k]
            )
        model.combine.weight[0, 0].fill_(0.83)
        model.combine.weight[0, 1].fill_(0.17)

        # Construct continuous receptive fields on a finer grid, then
        # sample them at each neuron's scale and orientation.
        q = (torch.arange(64, dtype=torch.float32) + 0.5) / 64
        y, x = torch.meshgrid(q, q, indexing="ij")

        def contrast(light, dark):
            return (light / light.sum().clamp_min(1e-10)
                    - dark / dark.sum().clamp_min(1e-10))

        def coords(cx, cy, rx, ry, deg):
            a = math.radians(deg)
            c, s = math.cos(a), math.sin(a)
            return ((c * (x - cx) + s * (y - cy)) / rx,
                    (-s * (x - cx) + c * (y - cy)) / ry)

        def blob(cx, cy, rx, ry, deg=0):
            u, v = coords(cx, cy, rx, ry, deg)
            return torch.exp(-0.5 * (u.square() + v.square()))

        def chamber(cx, cy, rx, ry, deg=0, taper=0.0, face="all"):
            u, v = coords(cx, cy, rx, ry, deg)
            u = u / (1.0 + taper * torch.tanh(1.6 * v))
            r = (u.abs().pow(2.2) + v.abs().pow(2.2)).pow(1 / 2.2)
            wall = torch.exp(-0.5 * ((r - 1.055) / 0.205).square())
            lumen = torch.sigmoid(10.0 * (0.77 - r))
            if face == "sides":
                wall = wall * (0.16 + 0.84 * u.abs().clamp(max=1))
            elif face == "top":
                wall = wall * torch.sigmoid(-6 * (v + 0.28))
                lumen = lumen * torch.sigmoid(-4 * v)
            elif face == "bottom":
                wall = wall * torch.sigmoid(6 * (v - 0.28))
                lumen = lumen * torch.sigmoid(4 * v)
            elif face == "lateral":
                wall = wall * torch.sigmoid(7 * (u.abs() - 0.55))
            return contrast(wall, lumen)

        def tube(cx, cy, length, radius, deg, side=0):
            u, v = coords(cx, cy, length, radius, deg)
            along = torch.exp(-0.85 * u.pow(4))
            dist = v.abs() if side == 0 else side * v
            wall = along * torch.exp(-0.5 * ((dist - 1.04) / 0.24).square())
            lumen = along * torch.exp(-0.5 * (v / 0.55).pow(4))
            return contrast(wall, lumen)

        # The four fields per hypothesis are compared independently before
        # the grouped readout combines their bounded contrast responses.
        def anatomy(label, variant):
            k = variant
            w = (1.0, 0.83, 1.14)[k]
            h = (1.0, 1.06, 0.89)[k]
            aw = (1.0, 1.12, 0.94)[k]
            by = (0.716, 0.728, 0.680)[k]

            if label == 0:
                a = (3, -4, 8)[k]
                lv = chamber(.500, .430, .120*w, .202*h, a, .17, "sides")
                cap = chamber(.500, .430, .120*w, .202*h, a, .17, "top")
                la = chamber((.486, .524, .451)[k], by,
                             .110*aw, .100*aw, -4)
                flanks = (blob(.500-.164*w, .485, .040, .085, a)
                          + blob(.500+.164*w, .485, .040, .085, a))
                muscle = contrast(flanks, blob(.500, .465, .064*w, .090))
                return [lv, cap, la, muscle]

            if label == 1:
                lv = chamber(.519, .423, .108*w, .200*h, -7, .14, "sides")
                la = chamber((.557, .587, .543)[k], by, .107*aw, .100, 8)
                # The proximal aorta diverges from the inflow chamber
                # on the basal side of the ventricle.
                ao = tube((.392, .408, .381)[k], (.641, .659, .614)[k],
                          (.121, .107, .100)[k], (.047, .039, .054)[k],
                          (-54, -72, -39)[k])
                rv = chamber(.354, .456, .064*w, .098*h, 15, .20, "sides")
                return [lv, la, ao, rv]

            if label == 2:
                delta = (0, -.014, .015)[k]
                lx, rx = .590 + delta, .396 - delta
                lv = chamber(lx, .431, .105*w, .199*h, -10, .15, "sides")
                rv = chamber(rx, .465, .096*w, .151*h, 12, .32, "sides")
                la = chamber(lx+.027, by, .103*aw, .100*aw, -7)
                ra = chamber(rx-.025, by-.012, .101*aw, .101*aw, 7)
                ias = contrast(
                    blob(.492, by-.004, .018, .061),
                    blob(lx+.026, by, .063, .065)
                    + blob(rx-.024, by, .060, .065)
                )
                return [lv, rv, la, 0.65*ra + 0.35*ias]

            if label == 3:
                cx, cy = .510, .540
                rx = (.137, .120, .156)[k]
                ry = (.142, .138, .131)[k]
                lat = chamber(cx, cy, rx, ry, 0, 0, "lateral")
                top = chamber(cx, cy, rx, ry, 0, 0, "top")
                bot = chamber(cx, cy, rx, ry, 0, 0, "bottom")
                rv = chamber(cx-.066, cy-ry-.042, .111, .044, -14)
                mv = contrast(
                    blob(cx, cy+.013, .066, .015, -8),
                    blob(cx, cy-.042, .061, .021)
                    + blob(cx, cy+.057, .060, .022)
                )
                return [lat, top, bot, .72*rv + .28*mv]

            # PLAX: long septal and posterior walls with no requirement
            # for a visible apical cap. LA and root fit independently.
            tilt = (-11, -19, -4)[k]
            vy = (.526, .543, .512)[k]
            lv = tube(.402, vy, (.194, .220, .168)[k], .092*w, tilt)
            ao = tube((.694, .655, .701)[k], (.416, .398, .448)[k],
                      .120, (.046, .041, .056)[k], (-10, -21, 1)[k])
            la = chamber((.680, .654, .687)[k], (.622, .598, .658)[k],
                         .120*aw, .090*aw, -8)
            rv = tube(.418, vy-.168*w, .117, .057, tilt-2)
            return [lv, ao, la, rv]

        weights = (
            (.38, .14, .33, .15),
            (.38, .24, .28, .10),
            (.32, .26, .20, .22),
            (.33, .23, .28, .16),
            (.42, .22, .25, .11),
        )
        # Only a fraction of the evidence may come from an offset
        # position. In particular, a short-axis ring cannot be built
        # by searching independently for its three visible arcs.
        flexibility = (
            (.00, .04, .52, .06),
            (.00, .48, .40, .44),
            (.00, .32, .54, .48),
            (.00, .02, .02, .42),
            (.00, .54, .50, .50),
        )
        bias = (-.008, .039, .014, -.026, .052)
        scales = (.74, .94, 1.15, 1.38)
        n = model.poses
        dest = model.parts.weight.view(5, 3, n, 4, 32, 32)
        wf = model.fixed.weight.view(5, 3, n, 4)
        wm = model.mobile.weight.view(5, 3, n, 4)
        bs = model.fixed.bias.view(5, 3, n)

        for label in range(5):
            matrices, priors = [], []
            angles = (-32, -16, 0, 16, 32) if label == 4 else (-24, -12, 0, 12, 24)
            for mirror in (1, -1):
                for deg in angles:
                    a = math.radians(deg)
                    for scale in scales:
                        c, s = math.cos(a)/scale, math.sin(a)/scale
                        matrices.append([[mirror*c, mirror*s, 0],
                                         [-s, c, 0]])
                        priors.append(
                            bias[label] - .006*abs(deg)/angles[-1]
                            - .007*abs(math.log(scale))
                            - (.010 if mirror < 0 and label in (2, 4) else 0)
                        )

            grid = F.affine_grid(
                torch.tensor(matrices, dtype=torch.float32),
                (n, 4, 32, 32), align_corners=False
            )
            for k in range(3):
                fields = torch.stack(anatomy(label, k), dim=0)
                sampled = F.grid_sample(
                    fields.unsqueeze(0).expand(n, -1, -1, -1), grid,
                    mode="bilinear", padding_mode="zeros", align_corners=False
                )
                pos = sampled.clamp_min(0)
                neg = (-sampled).clamp_min(0)
                pos /= pos.sum((-1, -2), keepdim=True).clamp_min(.008)
                neg /= neg.sum((-1, -2), keepdim=True).clamp_min(.008)
                dest[label, k].copy_(pos - neg)
                for j in range(4):
                    gain = weights[label][j]
                    flex = flexibility[label][j]
                    wf[label, k, :, j].fill_(gain * (1 - flex))
                    wm[label, k, :, j].fill_(gain * flex)
                bs[label, k].copy_(torch.tensor(priors, dtype=torch.float32))
```

</details>

## Round 2

<details><summary>Prompt</summary>

Results of round 1 (you have 4 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `views`: balanced accuracy 0.367 (chance 0.200), accuracy 0.367
class            recall    clips you assigned to it
A2C               0.450                          69
A3C               0.050                           8
A4C               0.117                          16
PSAX Mitral       0.667                         153
PLAX Standard     0.550                          54
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        27             0             3            28             2
A3C                        21             3             5            27             4
A4C                        16             1             7            33             3
PSAX Mitral                 5             2             1            40            12
PLAX Standard               0             2             0            25            33

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

The revision keeps the chamber-template bank but adds evidence from wall orientation, motion near expected valve locations, and tissue outside the candidate chambers. It also lowers the PSAX prior and raises the A3C and A4C priors to address the largest assignment imbalances from round 1.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_model() -> nn.Module:
    class EchoViewNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.variants = 3
            self.poses = 2 * 5 * 4
            self.groups = 5 * self.variants * self.poses
            g = self.groups

            self.temporal = nn.Conv2d(8, 9, 1, bias=False)
            self.combine = nn.Conv2d(2, 1, 1, bias=False)
            self.edges = nn.Conv2d(1, 8, 5, padding=2, bias=False)
            self.orientation = nn.Conv2d(8, 2, 1, bias=False)

            self.parts = nn.Conv2d(1, 4 * g, 32, stride=2, padding=6,
                                   bias=False)
            self.context = nn.Conv2d(4, g, 32, stride=2, padding=6,
                                     bias=False)
            self.fixed = nn.Conv2d(4 * g, g, 1, groups=g)
            self.mobile = nn.Conv2d(4 * g, g, 1, groups=g, bias=False)

        def forward(self, x):
            b = x.shape[0]
            x = F.avg_pool2d(x, 7).reshape(2 * b, 8, 32, 32)
            h = F.relu(self.temporal(x))
            h = torch.cat((h[:, :1], h[:, 1:].mean(1, keepdim=True)), 1)
            h = torch.tanh(0.74 * F.instance_norm(h, eps=0.00004))
            image = self.combine(h)
            direction = torch.tanh(self.orientation(F.relu(self.edges(h[:, :1]))))
            context = self.context(torch.cat((image, h[:, 1:2], direction), 1))

            p = F.hardtanh(self.parts(image), -0.24, 0.85)
            score = (self.fixed(p)
                     + self.mobile(F.max_pool2d(p, 3, stride=1, padding=1))
                     + context)
            score = score.flatten(2).amax(-1)
            score = score.reshape(b, 2, 5, self.variants * self.poses)
            return score.topk(4, dim=-1).values.mean(dim=(1, 3))

    model = EchoViewNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        tw = model.temporal.weight
        tw.zero_()
        tw[0].fill_(1.0 / 8)
        for k in range(4):
            for t in range(2):
                i = 2 * k + t
                tw[1 + 2*k, i, 0, 0] += 0.5
                tw[1 + 2*k, (i + 4) % 8, 0, 0] -= 0.5
            tw[2 + 2*k].copy_(-tw[1 + 2*k])
        model.combine.weight[0, 0].fill_(0.83)
        model.combine.weight[0, 1].fill_(0.17)

        d = torch.arange(-2, 3, dtype=torch.float32)
        ey, ex = torch.meshgrid(d, d, indexing="ij")
        env = torch.exp(-(ex.square() + ey.square()) / 2.5)
        ow = model.orientation.weight
        ow.zero_()
        for j in range(4):
            a = j * math.pi / 4
            f = env * (math.cos(a)*ex + math.sin(a)*ey)
            f = f / f.clamp_min(0).sum()
            model.edges.weight[2*j, 0].copy_(f)
            model.edges.weight[2*j+1, 0].copy_(-f)
            ow[j % 2, 2*j:2*j+2, 0, 0].fill_(2.1 if j < 2 else -2.1)

        q = (torch.arange(64, dtype=torch.float32) + 0.5) / 64
        y, x = torch.meshgrid(q, q, indexing="ij")

        def unit(a):
            return a / a.sum().clamp_min(1e-12)

        def contrast(a, b):
            return unit(a) - unit(b)

        def axes(cx, cy, rx, ry, deg):
            a = deg * math.pi / 180
            c, s = math.cos(a), math.sin(a)
            return (((x-cx)*c + (y-cy)*s)/rx,
                    ((y-cy)*c - (x-cx)*s)/ry)

        def blob(cx, cy, rx, ry, deg=0):
            u, v = axes(cx, cy, rx, ry, deg)
            return unit(torch.exp(-0.5*(u.square() + v.square())))

        def chamber(cx, cy, rx, ry, deg=0, taper=0.0, face="all"):
            u, v = axes(cx, cy, rx, ry, deg)
            u = u / (1 + taper*torch.tanh(1.6*v))
            r = (u.abs().pow(2.2) + v.abs().pow(2.2)).pow(1/2.2)
            wall = torch.exp(-0.5*((r-1.055)/0.205).square())
            lumen = torch.sigmoid(10*(0.77-r))
            if face == "sides":
                wall = wall * (0.16 + 0.84*u.abs().clamp(max=1))
            elif face == "top":
                wall = wall * torch.sigmoid(-6*(v+0.28))
                lumen = lumen * torch.sigmoid(-4*v)
            elif face == "bottom":
                wall = wall * torch.sigmoid(6*(v-0.28))
                lumen = lumen * torch.sigmoid(4*v)
            elif face == "lateral":
                wall = wall * torch.sigmoid(7*(u.abs()-0.55))
            return contrast(wall, lumen)

        def tube(cx, cy, length, radius, deg):
            u, v = axes(cx, cy, length, radius, deg)
            along = torch.exp(-0.85*u.pow(4))
            wall = along*torch.exp(-0.5*((v.abs()-1.04)/0.24).square())
            lumen = along*torch.exp(-0.5*(v/0.55).pow(4))
            return contrast(wall, lumen)

        def anatomy(label, k):
            w = (1.0, .83, 1.14)[k]
            h = (1.0, 1.06, .89)[k]
            aw = (1.0, 1.12, .94)[k]
            by = (.716, .728, .680)[k]

            if label == 0:
                a = (3, -4, 8)[k]
                ax = (.486, .524, .451)[k]
                lv = chamber(.500, .430, .120*w, .202*h, a, .17, "sides")
                cap = chamber(.500, .430, .120*w, .202*h, a, .17, "top")
                la = chamber(ax, by, .110*aw, .100*aw, -4)
                fl = blob(.500-.152*w, .485, .032, .082, a)
                fr = blob(.500+.152*w, .485, .032, .082, a)
                mid = blob(.500, .445, .054*w, .080, a)
                flank = contrast(fl + fr, mid)
                tissue = contrast(
                    fl + fr + .48*blob(ax-.135*aw, by, .025, .064)
                    + .48*blob(ax+.135*aw, by, .025, .064),
                    mid + blob(ax, by, .060*aw, .056))
                motion = contrast(
                    blob(.500, .566, .077, .068, a),
                    blob(.504, .342, .061, .056) +
                    blob(ax, by+.019, .065, .049))
                return [lv, cap, la, flank], tissue, motion

            if label == 1:
                ax = (.561, .589, .547)[k]
                ox = (.389, .414, .367)[k]
                oy = (.655, .694, .626)[k]
                oa = (-54, -74, -40)[k]
                a = (-7, -12, 2)[k]
                lv = chamber(.519, .423, .108*w, .200*h, a, .14, "sides")
                la = chamber(ax, by, .107*aw, .100, 8)
                ao = tube(ox, oy, (.125, .128, .105)[k],
                          (.047, .041, .054)[k], oa)
                rv = chamber(.354, .456, .062*w, .095*h, 15, .20, "sides")
                curtain = blob((ox+ax)/2, (oy+by)/2, .021, .068, oa+90)
                tissue = contrast(
                    curtain + .7*blob(.524+.130*w, .473, .027, .093, a)
                    + .5*blob(ox-.057, oy-.017, .023, .059, oa+90),
                    .95*blob(ox, oy, .074, .024, oa)
                    + .72*blob(ax, by, .059, .059)
                    + .66*blob(.519, .434, .057, .080, a))
                motion = contrast(
                    blob(.544, .560, .073, .061) +
                    .65*blob(ox+.022, oy-.025, .048, .053),
                    blob(ax, by+.024, .060, .042)
                    + blob(.514, .341, .058, .051))
                return [lv, la, ao, rv], tissue, motion

            if label == 2:
                dt = (0, -.014, .015)[k]
                lx, rx = .590+dt, .396-dt
                lv = chamber(lx, .431, .105*w, .199*h, -10, .15, "sides")
                rv = chamber(rx, .465, .096*w, .151*h, 12, .32, "sides")
                la = chamber(lx+.027, by, .103*aw, .100*aw, -7)
                ra = chamber(rx-.025, by-.012, .101*aw, .101*aw, 7)
                ventricles = (blob(lx, .448, .057*w, .091, -10)
                              + blob(rx, .476, .056*w, .074, 12))
                atria = (blob(lx+.026, by, .060, .057)
                         + blob(rx-.024, by-.010, .059, .055))
                ias = blob(.491, by-.004, .018, .061)
                septum = blob(.493, .460, .021, .109, -2)
                tissue = contrast(1.2*septum + .8*ias,
                                  ventricles + atria)
                motion = contrast(
                    blob(lx+.010, .564, .066, .059)
                    + .84*blob(rx-.010, .586, .061, .053),
                    atria + blob(lx-.012, .333, .052, .047))
                return [lv, rv, la, .65*ra+.35*contrast(ias, atria)], tissue, motion

            if label == 3:
                cx, cy = .510, .540
                rx = (.137, .120, .156)[k]
                ry = (.142, .138, .131)[k]
                lat = chamber(cx, cy, rx, ry, 0, 0, "lateral")
                top = chamber(cx, cy, rx, ry, 0, 0, "top")
                bot = chamber(cx, cy, rx, ry, 0, 0, "bottom")
                rv = chamber(cx-.066, cy-ry-.042, .111, .044, -14)
                mv = contrast(blob(cx, cy+.013, .066, .015, -8),
                              blob(cx, cy-.042, .061, .021)
                              + blob(cx, cy+.057, .060, .022))
                muscle = (blob(cx, cy+1.21*ry, .088, .034)
                          + .7*blob(cx-1.17*rx, cy+.018, .035, .074)
                          + .7*blob(cx+1.17*rx, cy+.018, .035, .074))
                tissue = contrast(muscle, blob(cx, cy, .072, .064)
                                  + .60*blob(cx-.063, cy-ry-.043, .073, .030))
                motion = contrast(
                    blob(cx, cy, .105, .098),
                    blob(cx, cy+1.75*ry, .098, .049)
                    + blob(cx+1.75*rx, cy, .052, .082))
                return [lat, top, bot, .72*rv+.28*mv], tissue, motion

            a = (-11, -19, -4)[k]
            vy = (.526, .543, .512)[k]
            ox, oy = (.694, .655, .701)[k], (.416, .398, .448)[k]
            ax, ay = (.680, .654, .687)[k], (.622, .598, .658)[k]
            lv = tube(.402, vy, (.194, .220, .168)[k], .092*w, a)
            ao = tube(ox, oy, .120, (.046, .041, .056)[k], (-10, -21, 1)[k])
            la = chamber(ax, ay, .120*aw, .090*aw, -8)
            rv = tube(.418, vy-.168*w, .117, .057, a-2)
            tissue = contrast(
                blob(.400, vy+.104*w, .127, .025, a)
                + blob(.408, vy-.104*w, .127, .025, a)
                + blob((ax+ox)/2, oy+.058, .086, .021, -8),
                blob(.404, vy, .128, .050, a)
                + blob(ox, oy, .077, .023, -9)
                + blob(ax, ay, .065, .046))
            motion = contrast(
                blob(.524, vy+.004, .075, .064, a)
                + .6*blob(ox-.037, oy, .054, .039, -8),
                blob(ax+.020, ay+.020, .069, .046)
                + blob(.270, vy, .065, .049, a))
            return [lv, ao, la, rv], tissue, motion

        gains = (
            (.38, .14, .33, .15),
            (.38, .24, .29, .09),
            (.32, .26, .20, .22),
            (.33, .23, .28, .16),
            (.42, .22, .25, .11),
        )
        flex = (
            (.00, .04, .52, .06),
            (.00, .48, .46, .46),
            (.00, .37, .54, .49),
            (.00, .02, .02, .42),
            (.00, .54, .50, .50),
        )
        bias = (-.024, .094, .078, -.095, .051)

        n = model.poses
        dest = model.parts.weight.view(5, 3, n, 4, 32, 32)
        cb = model.context.weight.view(5, 3, n, 4, 32, 32)
        wf = model.fixed.weight.view(5, 3, n, 4)
        wm = model.mobile.weight.view(5, 3, n, 4)
        bs = model.fixed.bias.view(5, 3, n)

        for label in range(5):
            matrices, priors = [], []
            angles = (-32, -16, 0, 16, 32) if label == 4 else (-24, -12, 0, 12, 24)
            for mirror in (1, -1):
                for deg in angles:
                    a = math.radians(deg)
                    for scale in (.74, .94, 1.15, 1.38):
                        c, s = math.cos(a)/scale, math.sin(a)/scale
                        matrices.append([[mirror*c, mirror*s, 0], [-s, c, 0]])
                        priors.append(bias[label] - .006*abs(deg)/angles[-1]
                                      - .007*abs(math.log(scale))
                                      - (.010 if mirror < 0 and label in (2, 4) else 0))
            grid = F.affine_grid(
                torch.tensor(matrices, dtype=torch.float32),
                (n, 6, 32, 32), align_corners=False)
            g = torch.tensor(gains[label], dtype=torch.float32)
            f = torch.tensor(flex[label], dtype=torch.float32)

            for k in range(3):
                parts, tissue, motion = anatomy(label, k)
                base = torch.stack(parts + [tissue, motion])[None]
                raw = F.grid_sample(base.expand(n, -1, -1, -1), grid,
                                    mode="bilinear", padding_mode="zeros",
                                    align_corners=False)
                pos, neg = raw.clamp_min(0), (-raw).clamp_min(0)
                balanced = (
                    pos / pos.sum((-2, -1), keepdim=True).clamp_min(.008)
                    - neg / neg.sum((-2, -1), keepdim=True).clamp_min(.008)
                )
                fields = balanced[:, :4]
                dest[label, k].copy_(fields)
                cb[label, k, :, 0].copy_(.115 * balanced[:, 4])
                cb[label, k, :, 1].copy_(.085 * balanced[:, 5])

                # A wall has the same orientation regardless of which side
                # is brighter. Encode that symmetry with double-angle weights.
                padded = F.pad(fields, (1, 1, 1, 1), mode="replicate")
                dx = padded[:, :, 1:-1, 2:] - padded[:, :, 1:-1, :-2]
                dy = padded[:, :, 2:, 1:-1] - padded[:, :, :-2, 1:-1]
                mag = (dx.square() + dy.square()).sqrt()
                denom = (mag.clamp_min(1e-8) *
                         mag.sum((-2, -1), keepdim=True).clamp_min(1e-8))
                qfield = (dx.square() - dy.square()) / denom
                ufield = 2*dx*dy / denom
                for j, field in enumerate((qfield, ufield), start=2):
                    field = (field*g.view(1, 4, 1, 1)).sum(1, keepdim=True)
                    field = F.avg_pool2d(field, 3, stride=1, padding=1)
                    cb[label, k, :, j].copy_(.19 * field[:, 0])

                wf[label, k].copy_((g*(1-f)).expand(n, 4))
                wm[label, k].copy_((g*f).expand(n, 4))
                bs[label, k].copy_(torch.tensor(priors, dtype=torch.float32))
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.400 (chance 0.200), accuracy 0.400
class            recall    clips you assigned to it
A2C               0.317                          41
A3C               0.133                          40
A4C               0.683                         142
PSAX Mitral       0.150                          18
PLAX Standard     0.717                          59
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        19             4            34             1             2
A3C                        12             8            39             1             0
A4C                         6             8            41             4             1
PSAX Mitral                 3            11            24             9            13
PLAX Standard               1             9             4             3            43
```

</details>

<details><summary>Code written: model.py</summary>

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_model() -> nn.Module:
    class EchoViewNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.variants = 3
            self.poses = 2 * 5 * 4
            self.groups = 5 * self.variants * self.poses
            g = self.groups

            self.temporal = nn.Conv2d(8, 9, 1, bias=False)
            self.combine = nn.Conv2d(2, 1, 1, bias=False)
            self.edges = nn.Conv2d(1, 8, 5, padding=2, bias=False)
            self.orientation = nn.Conv2d(8, 2, 1, bias=False)

            self.parts = nn.Conv2d(1, 4 * g, 32, stride=2, padding=6,
                                   bias=False)
            self.context = nn.Conv2d(4, g, 32, stride=2, padding=6,
                                     bias=False)
            self.fixed = nn.Conv2d(4 * g, g, 1, groups=g)
            self.mobile = nn.Conv2d(4 * g, g, 1, groups=g, bias=False)

        def forward(self, x):
            b = x.shape[0]
            x = F.avg_pool2d(x, 7).reshape(2 * b, 8, 32, 32)
            h = F.relu(self.temporal(x))
            h = torch.cat((h[:, :1], h[:, 1:].mean(1, keepdim=True)), 1)
            h = torch.tanh(0.74 * F.instance_norm(h, eps=0.00004))
            image = self.combine(h)
            direction = torch.tanh(self.orientation(F.relu(self.edges(h[:, :1]))))
            context = self.context(torch.cat((image, h[:, 1:2], direction), 1))

            p = F.hardtanh(self.parts(image), -0.24, 0.85)
            score = (self.fixed(p)
                     + self.mobile(F.max_pool2d(p, 3, stride=1, padding=1))
                     + context)
            score = score.flatten(2).amax(-1)
            score = score.reshape(b, 2, 5, self.variants * self.poses)
            return score.topk(4, dim=-1).values.mean(dim=(1, 3))

    model = EchoViewNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        tw = model.temporal.weight
        tw.zero_()
        tw[0].fill_(1.0 / 8)
        for k in range(4):
            for t in range(2):
                i = 2 * k + t
                tw[1 + 2*k, i, 0, 0] += 0.5
                tw[1 + 2*k, (i + 4) % 8, 0, 0] -= 0.5
            tw[2 + 2*k].copy_(-tw[1 + 2*k])
        model.combine.weight[0, 0].fill_(0.83)
        model.combine.weight[0, 1].fill_(0.17)

        d = torch.arange(-2, 3, dtype=torch.float32)
        ey, ex = torch.meshgrid(d, d, indexing="ij")
        env = torch.exp(-(ex.square() + ey.square()) / 2.5)
        ow = model.orientation.weight
        ow.zero_()
        for j in range(4):
            a = j * math.pi / 4
            f = env * (math.cos(a)*ex + math.sin(a)*ey)
            f = f / f.clamp_min(0).sum()
            model.edges.weight[2*j, 0].copy_(f)
            model.edges.weight[2*j+1, 0].copy_(-f)
            ow[j % 2, 2*j:2*j+2, 0, 0].fill_(2.1 if j < 2 else -2.1)

        q = (torch.arange(64, dtype=torch.float32) + 0.5) / 64
        y, x = torch.meshgrid(q, q, indexing="ij")

        def unit(a):
            return a / a.sum().clamp_min(1e-12)

        def contrast(a, b):
            return unit(a) - unit(b)

        def axes(cx, cy, rx, ry, deg):
            a = deg * math.pi / 180
            c, s = math.cos(a), math.sin(a)
            return (((x-cx)*c + (y-cy)*s)/rx,
                    ((y-cy)*c - (x-cx)*s)/ry)

        def blob(cx, cy, rx, ry, deg=0):
            u, v = axes(cx, cy, rx, ry, deg)
            return unit(torch.exp(-0.5*(u.square() + v.square())))

        def chamber(cx, cy, rx, ry, deg=0, taper=0.0, face="all"):
            u, v = axes(cx, cy, rx, ry, deg)
            u = u / (1 + taper*torch.tanh(1.6*v))
            r = (u.abs().pow(2.2) + v.abs().pow(2.2)).pow(1/2.2)
            wall = torch.exp(-0.5*((r-1.055)/0.205).square())
            lumen = torch.sigmoid(10*(0.77-r))
            if face == "sides":
                wall = wall * (0.16 + 0.84*u.abs().clamp(max=1))
            elif face == "top":
                wall = wall * torch.sigmoid(-6*(v+0.28))
                lumen = lumen * torch.sigmoid(-4*v)
            elif face == "bottom":
                wall = wall * torch.sigmoid(6*(v-0.28))
                lumen = lumen * torch.sigmoid(4*v)
            elif face == "lateral":
                wall = wall * torch.sigmoid(7*(u.abs()-0.55))
            return contrast(wall, lumen)

        def tube(cx, cy, length, radius, deg):
            u, v = axes(cx, cy, length, radius, deg)
            along = torch.exp(-0.85*u.pow(4))
            wall = along*torch.exp(-0.5*((v.abs()-1.04)/0.24).square())
            lumen = along*torch.exp(-0.5*(v/0.55).pow(4))
            return contrast(wall, lumen)

        def anatomy(label, k):
            w = (1.0, .83, 1.14)[k]
            h = (1.0, 1.06, .89)[k]
            aw = (1.0, 1.12, .94)[k]
            by = (.716, .728, .680)[k]

            if label == 0:
                a = (3, -4, 8)[k]
                ax = (.486, .524, .451)[k]
                lv = chamber(.500, .430, .120*w, .202*h, a, .17, "sides")
                cap = chamber(.500, .430, .120*w, .202*h, a, .17, "top")
                la = chamber(ax, by, .110*aw, .100*aw, -4)
                fl = blob(.500-.152*w, .485, .032, .082, a)
                fr = blob(.500+.152*w, .485, .032, .082, a)
                mid = blob(.500, .445, .054*w, .080, a)
                flank = contrast(fl + fr, mid)
                tissue = contrast(
                    fl + fr + .48*blob(ax-.135*aw, by, .025, .064)
                    + .48*blob(ax+.135*aw, by, .025, .064),
                    mid + blob(ax, by, .060*aw, .056))
                motion = contrast(
                    blob(.500, .566, .077, .068, a),
                    blob(.504, .342, .061, .056) +
                    blob(ax, by+.019, .065, .049))
                return [lv, cap, la, flank], tissue, motion

            if label == 1:
                ax = (.561, .589, .547)[k]
                ox = (.389, .414, .367)[k]
                oy = (.655, .694, .626)[k]
                oa = (-54, -74, -40)[k]
                a = (-7, -12, 2)[k]
                lv = chamber(.519, .423, .108*w, .200*h, a, .14, "sides")
                la = chamber(ax, by, .107*aw, .100, 8)
                ao = tube(ox, oy, (.125, .128, .105)[k],
                          (.047, .041, .054)[k], oa)
                rv = chamber(.354, .456, .062*w, .095*h, 15, .20, "sides")
                curtain = blob((ox+ax)/2, (oy+by)/2, .021, .068, oa+90)
                tissue = contrast(
                    curtain + .7*blob(.524+.130*w, .473, .027, .093, a)
                    + .5*blob(ox-.057, oy-.017, .023, .059, oa+90),
                    .95*blob(ox, oy, .074, .024, oa)
                    + .72*blob(ax, by, .059, .059)
                    + .66*blob(.519, .434, .057, .080, a))
                motion = contrast(
                    blob(.544, .560, .073, .061) +
                    .65*blob(ox+.022, oy-.025, .048, .053),
                    blob(ax, by+.024, .060, .042)
                    + blob(.514, .341, .058, .051))
                return [lv, la, ao, rv], tissue, motion

            if label == 2:
                dt = (0, -.014, .015)[k]
                lx, rx = .590+dt, .396-dt
                lv = chamber(lx, .431, .105*w, .199*h, -10, .15, "sides")
                rv = chamber(rx, .465, .096*w, .151*h, 12, .32, "sides")
                la = chamber(lx+.027, by, .103*aw, .100*aw, -7)
                ra = chamber(rx-.025, by-.012, .101*aw, .101*aw, 7)
                ventricles = (blob(lx, .448, .057*w, .091, -10)
                              + blob(rx, .476, .056*w, .074, 12))
                atria = (blob(lx+.026, by, .060, .057)
                         + blob(rx-.024, by-.010, .059, .055))
                ias = blob(.491, by-.004, .018, .061)
                septum = blob(.493, .460, .021, .109, -2)
                tissue = contrast(1.2*septum + .8*ias,
                                  ventricles + atria)
                motion = contrast(
                    blob(lx+.010, .564, .066, .059)
                    + .84*blob(rx-.010, .586, .061, .053),
                    atria + blob(lx-.012, .333, .052, .047))
                return [lv, rv, la, .65*ra+.35*contrast(ias, atria)], tissue, motion

            if label == 3:
                cx, cy = .510, .540
                rx = (.137, .120, .156)[k]
                ry = (.142, .138, .131)[k]
                lat = chamber(cx, cy, rx, ry, 0, 0, "lateral")
                top = chamber(cx, cy, rx, ry, 0, 0, "top")
                bot = chamber(cx, cy, rx, ry, 0, 0, "bottom")
                rv = chamber(cx-.066, cy-ry-.042, .111, .044, -14)
                mv = contrast(blob(cx, cy+.013, .066, .015, -8),
                              blob(cx, cy-.042, .061, .021)
                              + blob(cx, cy+.057, .060, .022))
                muscle = (blob(cx, cy+1.21*ry, .088, .034)
                          + .7*blob(cx-1.17*rx, cy+.018, .035, .074)
                          + .7*blob(cx+1.17*rx, cy+.018, .035, .074))
                tissue = contrast(muscle, blob(cx, cy, .072, .064)
                                  + .60*blob(cx-.063, cy-ry-.043, .073, .030))
                motion = contrast(
                    blob(cx, cy, .105, .098),
                    blob(cx, cy+1.75*ry, .098, .049)
                    + blob(cx+1.75*rx, cy, .052, .082))
                return [lat, top, bot, .72*rv+.28*mv], tissue, motion

            a = (-11, -19, -4)[k]
            vy = (.526, .543, .512)[k]
            ox, oy = (.694, .655, .701)[k], (.416, .398, .448)[k]
            ax, ay = (.680, .654, .687)[k], (.622, .598, .658)[k]
            lv = tube(.402, vy, (.194, .220, .168)[k], .092*w, a)
            ao = tube(ox, oy, .120, (.046, .041, .056)[k], (-10, -21, 1)[k])
            la = chamber(ax, ay, .120*aw, .090*aw, -8)
            rv = tube(.418, vy-.168*w, .117, .057, a-2)
            tissue = contrast(
                blob(.400, vy+.104*w, .127, .025, a)
                + blob(.408, vy-.104*w, .127, .025, a)
                + blob((ax+ox)/2, oy+.058, .086, .021, -8),
                blob(.404, vy, .128, .050, a)
                + blob(ox, oy, .077, .023, -9)
                + blob(ax, ay, .065, .046))
            motion = contrast(
                blob(.524, vy+.004, .075, .064, a)
                + .6*blob(ox-.037, oy, .054, .039, -8),
                blob(ax+.020, ay+.020, .069, .046)
                + blob(.270, vy, .065, .049, a))
            return [lv, ao, la, rv], tissue, motion

        gains = (
            (.38, .14, .33, .15),
            (.38, .24, .29, .09),
            (.32, .26, .20, .22),
            (.33, .23, .28, .16),
            (.42, .22, .25, .11),
        )
        flex = (
            (.00, .04, .52, .06),
            (.00, .48, .46, .46),
            (.00, .37, .54, .49),
            (.00, .02, .02, .42),
            (.00, .54, .50, .50),
        )
        bias = (-.024, .094, .078, -.095, .051)

        n = model.poses
        dest = model.parts.weight.view(5, 3, n, 4, 32, 32)
        cb = model.context.weight.view(5, 3, n, 4, 32, 32)
        wf = model.fixed.weight.view(5, 3, n, 4)
        wm = model.mobile.weight.view(5, 3, n, 4)
        bs = model.fixed.bias.view(5, 3, n)

        for label in range(5):
            matrices, priors = [], []
            angles = (-32, -16, 0, 16, 32) if label == 4 else (-24, -12, 0, 12, 24)
            for mirror in (1, -1):
                for deg in angles:
                    a = math.radians(deg)
                    for scale in (.74, .94, 1.15, 1.38):
                        c, s = math.cos(a)/scale, math.sin(a)/scale
                        matrices.append([[mirror*c, mirror*s, 0], [-s, c, 0]])
                        priors.append(bias[label] - .006*abs(deg)/angles[-1]
                                      - .007*abs(math.log(scale))
                                      - (.010 if mirror < 0 and label in (2, 4) else 0))
            grid = F.affine_grid(
                torch.tensor(matrices, dtype=torch.float32),
                (n, 6, 32, 32), align_corners=False)
            g = torch.tensor(gains[label], dtype=torch.float32)
            f = torch.tensor(flex[label], dtype=torch.float32)

            for k in range(3):
                parts, tissue, motion = anatomy(label, k)
                base = torch.stack(parts + [tissue, motion])[None]
                raw = F.grid_sample(base.expand(n, -1, -1, -1), grid,
                                    mode="bilinear", padding_mode="zeros",
                                    align_corners=False)
                pos, neg = raw.clamp_min(0), (-raw).clamp_min(0)
                balanced = (
                    pos / pos.sum((-2, -1), keepdim=True).clamp_min(.008)
                    - neg / neg.sum((-2, -1), keepdim=True).clamp_min(.008)
                )
                fields = balanced[:, :4]
                dest[label, k].copy_(fields)
                cb[label, k, :, 0].copy_(.115 * balanced[:, 4])
                cb[label, k, :, 1].copy_(.085 * balanced[:, 5])

                # A wall has the same orientation regardless of which side
                # is brighter. Encode that symmetry with double-angle weights.
                padded = F.pad(fields, (1, 1, 1, 1), mode="replicate")
                dx = padded[:, :, 1:-1, 2:] - padded[:, :, 1:-1, :-2]
                dy = padded[:, :, 2:, 1:-1] - padded[:, :, :-2, 1:-1]
                mag = (dx.square() + dy.square()).sqrt()
                denom = (mag.clamp_min(1e-8) *
                         mag.sum((-2, -1), keepdim=True).clamp_min(1e-8))
                qfield = (dx.square() - dy.square()) / denom
                ufield = 2*dx*dy / denom
                for j, field in enumerate((qfield, ufield), start=2):
                    field = (field*g.view(1, 4, 1, 1)).sum(1, keepdim=True)
                    field = F.avg_pool2d(field, 3, stride=1, padding=1)
                    cb[label, k, :, j].copy_(.19 * field[:, 0])

                wf[label, k].copy_((g*(1-f)).expand(n, 4))
                wm[label, k].copy_((g*f).expand(n, 4))
                bs[label, k].copy_(torch.tensor(priors, dtype=torch.float32))
```

</details>

## Round 3

<details><summary>Prompt</summary>

Results of round 2 (you have 3 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `views`: balanced accuracy 0.400 (chance 0.200), accuracy 0.400
class            recall    clips you assigned to it
A2C               0.317                          41
A3C               0.133                          40
A4C               0.683                         142
PSAX Mitral       0.150                          18
PLAX Standard     0.717                          59
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        19             4            34             1             2
A3C                        12             8            39             1             0
A4C                         6             8            41             4             1
PSAX Mitral                 3            11            24             9            13
PLAX Standard               1             9             4             3            43

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

Round 2 favored A4C too often and rarely selected PSAX. This revision moderates those biases and adds a blood-pool branch that tests whether multiple cavities—or multiple sides of a PSAX ring—support the same pose. It also adds a fourth anatomical configuration per view, including an A3C configuration with a more oblique outflow tract.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_model() -> nn.Module:
    class EchoViewNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.variants = 4
            self.poses = 40
            g = 5 * self.variants * self.poses
            self.groups = g

            self.temporal = nn.Conv2d(8, 9, 1, bias=False)
            self.combine = nn.Conv2d(2, 1, 1, bias=False)
            self.edges = nn.Conv2d(1, 8, 5, padding=2, bias=False)
            self.orientation = nn.Conv2d(8, 2, 1, bias=False)
            self.blood = nn.Conv2d(2, 1, 17, padding=8, bias=False)

            self.parts = nn.Conv2d(1, 4*g, 32, stride=2, padding=6,
                                   bias=False)
            self.cavities = nn.Conv2d(1, 4*g, 32, stride=2, padding=6,
                                      bias=False)
            self.context = nn.Conv2d(4, g, 32, stride=2, padding=6,
                                     bias=False)
            self.fixed = nn.Conv2d(4*g, g, 1, groups=g)
            self.mobile = nn.Conv2d(4*g, g, 1, groups=g, bias=False)
            self.readout = nn.Conv2d(3*g, g, 1, groups=g, bias=False)

        def forward(self, x):
            b = x.shape[0]
            x = F.avg_pool2d(x, 7).reshape(2*b, 8, 32, 32)
            h = F.relu(self.temporal(x))
            h = torch.cat((h[:, :1], h[:, 1:].mean(1, keepdim=True)), 1)
            h = torch.tanh(.74 * F.instance_norm(h, eps=.00004))

            image = self.combine(h)
            orient = torch.tanh(self.orientation(F.relu(self.edges(h[:, :1]))))
            scene = self.context(torch.cat((image, h[:, 1:], orient), 1))
            p = F.hardtanh(self.parts(image), -.24, .85)
            fit = self.fixed(p) + self.mobile(F.max_pool2d(p, 3, 1, 1)) + scene

            c = self.cavities(torch.tanh(self.blood(h)))
            c = .84*c + .16*F.max_pool2d(c, 3, 1, 1)
            c = F.hardtanh(c, -.55, .95).unflatten(1, (self.groups, 4))
            agreement = torch.stack((fit, c.mean(2), c.amin(2)), 2)
            score = self.readout(agreement.flatten(1, 2))
            score = score.flatten(2).amax(-1)
            score = score.reshape(b, 2, 5, self.variants*self.poses)
            return score.topk(4, dim=-1).values.mean(dim=(1, 3))

    model = EchoViewNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        tw = model.temporal.weight
        tw.zero_()
        tw[0].fill_(1/8)
        for k, (a, b) in enumerate(((0, 4), (2, 6), (0, 6), (2, 4))):
            for t in range(2):
                tw[1+2*k, a+t, 0, 0] = .5
                tw[1+2*k, b+t, 0, 0] = -.5
            tw[2+2*k].copy_(-tw[1+2*k])
        model.combine.weight[0, 0].fill_(.83)
        model.combine.weight[0, 1].fill_(.17)

        def grid(radius):
            d = torch.arange(-radius, radius+1, dtype=torch.float32)
            yy, xx = torch.meshgrid(d, d, indexing="ij")
            return xx, yy

        def unit(a):
            return a/a.sum().clamp_min(1e-12)

        ex, ey = grid(2)
        env = torch.exp(-(ex.square()+ey.square())/2.5)
        ow = model.orientation.weight
        ow.zero_()
        for j in range(4):
            a = j*math.pi/4
            f = env*(math.cos(a)*ex + math.sin(a)*ey)
            f = f/f.clamp_min(0).sum()
            model.edges.weight[2*j, 0].copy_(f)
            model.edges.weight[2*j+1, 0].copy_(-f)
            ow[j % 2, 2*j:2*j+2, 0, 0].fill_(2.1 if j < 2 else -2.1)

        ex, ey = grid(8)
        r2 = ex.square()+ey.square()
        surround = unit(torch.exp(-r2/(2*4.2**2)))
        center = unit(torch.exp(-r2/(2*.78**2)))
        bw = model.blood.weight
        bw[0, 0].copy_(2.3*(surround-center))
        bw[0, 1].copy_(.18*(surround-center))

        q = (torch.arange(64, dtype=torch.float32)+.5)/64
        y, x = torch.meshgrid(q, q, indexing="ij")

        def contrast(a, b):
            return unit(a)-unit(b)

        def axes(cx, cy, rx, ry, deg):
            a = math.radians(deg)
            c, s = math.cos(a), math.sin(a)
            return (((x-cx)*c+(y-cy)*s)/rx, ((y-cy)*c-(x-cx)*s)/ry)

        def blob(cx, cy, rx, ry, deg=0):
            u, v = axes(cx, cy, rx, ry, deg)
            return unit(torch.exp(-.5*(u.square()+v.square())))

        def chamber(cx, cy, rx, ry, deg=0, taper=0., face="all"):
            u, v = axes(cx, cy, rx, ry, deg)
            u = u/(1+taper*torch.tanh(1.6*v))
            r = (u.abs().pow(2.2)+v.abs().pow(2.2)).pow(1/2.2)
            wall = torch.exp(-.5*((r-1.055)/.205).square())
            lumen = torch.sigmoid(10*(.77-r))
            if face == "sides":
                wall = wall*(.16+.84*u.abs().clamp(max=1))
            elif face == "top":
                wall = wall*torch.sigmoid(-6*(v+.28))
                lumen = lumen*torch.sigmoid(-4*v)
            elif face == "bottom":
                wall = wall*torch.sigmoid(6*(v-.28))
                lumen = lumen*torch.sigmoid(4*v)
            elif face == "lateral":
                wall = wall*torch.sigmoid(7*(u.abs()-.55))
            return contrast(wall, lumen)

        def tube(cx, cy, length, radius, deg):
            u, v = axes(cx, cy, length, radius, deg)
            along = torch.exp(-.85*u.pow(4))
            wall = along*torch.exp(-.5*((v.abs()-1.04)/.24).square())
            lumen = along*torch.exp(-.5*(v/.55).pow(4))
            return contrast(wall, lumen)

        def anatomy(label, k):
            w = (1., .83, 1.14, 1.02)[k]
            h = (1., 1.06, .89, .80)[k]
            aw = (1., 1.12, .94, 1.12)[k]
            by = (.716, .728, .680, .663)[k]

            if label == 0:
                a = (3, -4, 8, -10)[k]
                ax = (.486, .524, .451, .553)[k]
                lv = chamber(.500, .430, .120*w, .202*h, a, .17, "sides")
                cap = chamber(.500, .430, .120*w, .202*h, a, .17, "top")
                la = chamber(ax, by, .110*aw, .100*aw, -4)
                fl = blob(.500-.152*w, .485, .032, .082, a)
                fr = blob(.500+.152*w, .485, .032, .082, a)
                mid = blob(.500, .445, .054*w, .080, a)
                atr = blob(ax, by, .060*aw, .056)
                al = blob(ax-.131*aw, by, .031, .060)
                ar = blob(ax+.131*aw, by, .031, .060)
                flank = contrast(fl+fr, mid)
                tissue = contrast(fl+fr+.48*(al+ar), mid+atr)
                motion = contrast(blob(.500, .430+.136*h, .077, .068, a),
                                  blob(.504, .342, .061, .056)
                                  + blob(ax, by+.019, .065, .049))
                pools = [contrast(mid, fl), contrast(mid, fr),
                         contrast(atr, al), contrast(atr, ar)]
                return [lv, cap, la, flank], tissue, motion, pools

            if label == 1:
                ax = (.561, .589, .547, .548)[k]
                ox = (.389, .414, .367, .328)[k]
                oy = (.655, .694, .626, .570)[k]
                oa = (-54, -74, -40, -28)[k]
                olen = (.125, .128, .105, .115)[k]
                rad = (.047, .041, .054, .052)[k]
                a = (-7, -12, 2, -16)[k]
                lv = chamber(.519, .423, .108*w, .200*h, a, .14, "sides")
                la = chamber(ax, by, .107*aw, .100, 8)
                ao = tube(ox, oy, olen, rad, oa)
                rv = chamber(.354, .456, .062*w, .095*h, 15, .20, "sides")
                curtain = blob((ox+ax)/2, (oy+by)/2, .021, .067, oa+90)
                lat = blob(.524+.130*w, .473, .027, .091, a)
                mid = blob(.519, .434, .057, .080, a)
                atr = blob(ax, by, .057, .054)
                root = blob(ox, oy, .066, .023, oa)
                tx, ty = math.cos(math.radians(oa)), math.sin(math.radians(oa))
                outer = blob(ox+ty*1.20*rad, oy-tx*1.20*rad,
                             .064, .019, oa)
                tissue = contrast(curtain+.7*lat+.5*outer,
                                  .95*root+.72*atr+.66*mid)
                motion = contrast(blob(.544, .423+.137*h, .073, .061)
                                  + .65*blob(ox+.022, oy-.025, .048, .053),
                                  blob(ax, by+.024, .060, .042)
                                  + blob(.514, .341, .058, .051))
                prox = blob(ox+.055*tx, oy+.055*ty, .048, .025, oa)
                pools = [contrast(mid, lat), contrast(atr, curtain),
                         contrast(root, outer+curtain),
                         contrast(prox+root, curtain+outer)]
                return [lv, la, ao, rv], tissue, motion, pools

            if label == 2:
                dt = (0, -.014, .015, .027)[k]
                lx, rx = .590+dt, .396-dt
                lv = chamber(lx, .431, .105*w, .199*h, -10, .15, "sides")
                rv = chamber(rx, .465, .096*w, .151*h, 12, .32, "sides")
                la = chamber(lx+.027, by, .103*aw, .100*aw, -7)
                ra = chamber(rx-.025, by-.012, .101*aw, .101*aw, 7)
                lvc = blob(lx, .448, .057*w, .091*h, -10)
                rvc = blob(rx, .476, .056*w, .074*h, 12)
                lac = blob(lx+.026, by, .060, .057)
                rac = blob(rx-.024, by-.010, .059, .055)
                ias = blob(.491, by-.004, .018, .061)
                ivs = blob(.493, .460, .021, .109*h, -2)
                tissue = contrast(1.2*ivs+.8*ias, lvc+rvc+lac+rac)
                motion = contrast(blob(lx+.010, .431+.133*h, .066, .059)
                                  + .84*blob(rx-.010, .465+.121*h, .061, .053),
                                  lac+rac+blob(lx-.012, .333, .052, .047))
                pools = [
                    contrast(lvc, ivs+.55*blob(lx+.116*w, .448, .026, .070, -10)),
                    contrast(rvc, ivs+.55*blob(rx-.103*w, .481, .025, .061, 12)),
                    contrast(lac, ias+.55*blob(lx+.034, by+.101*aw, .060, .024)),
                    contrast(rac, ias+.55*blob(rx-.025, by+.087*aw, .060, .025)),
                ]
                return [lv, rv, la, .65*ra+.35*contrast(ias, lac+rac)], tissue, motion, pools

            if label == 3:
                cx, cy = .510, .540
                rx = (.137, .120, .156, .168)[k]
                ry = (.142, .138, .131, .161)[k]
                lat = chamber(cx, cy, rx, ry, 0, 0, "lateral")
                top = chamber(cx, cy, rx, ry, 0, 0, "top")
                bot = chamber(cx, cy, rx, ry, 0, 0, "bottom")
                rv = chamber(cx-.066, cy-ry-.042, .111, .044, -14)
                mv = contrast(blob(cx, cy+.013, .066, .015, -8),
                              blob(cx, cy-.042, .061, .021)
                              + blob(cx, cy+.057, .060, .022))
                muscle = (blob(cx, cy+1.21*ry, .088, .034)
                          + .7*blob(cx-1.17*rx, cy+.018, .035, .074)
                          + .7*blob(cx+1.17*rx, cy+.018, .035, .074))
                tissue = contrast(muscle, blob(cx, cy, .072, .064)
                                  + .60*blob(cx-.063, cy-ry-.043, .073, .030))
                motion = contrast(blob(cx, cy, .105, .098),
                                  blob(cx, cy+1.75*ry, .098, .049)
                                  + blob(cx+1.75*rx, cy, .052, .082))
                pools = []
                for angle in (25, 115, 205, 295):
                    a = math.radians(angle)
                    dx, dy = rx*math.cos(a), ry*math.sin(a)
                    pools.append(contrast(
                        blob(cx+.43*dx, cy+.43*dy, .34*rx, .36*ry),
                        blob(cx+1.13*dx, cy+1.13*dy, .025, .060, angle)))
                return [lat, top, bot, .72*rv+.28*mv], tissue, motion, pools

            a = (-11, -19, -4, 1)[k]
            vy = (.526, .543, .512, .538)[k]
            ox, oy = (.694, .655, .701, .660)[k], (.416, .398, .448, .450)[k]
            ax, ay = (.680, .654, .687, .678)[k], (.622, .598, .658, .689)[k]
            lv = tube(.402, vy, (.194, .220, .168, .182)[k], .092*w, a)
            ao = tube(ox, oy, .120, (.046, .041, .056, .051)[k],
                      (-10, -21, 1, -4)[k])
            la = chamber(ax, ay, .120*aw, .090*aw, -8)
            rv = tube(.418, vy-.168*w, .117, .057, a-2)
            post = blob(.400, vy+.104*w, .127, .025, a)
            ant = blob(.408, vy-.104*w, .127, .025, a)
            sep = blob((ax+ox)/2, oy+.058, .086, .021, -8)
            lvc = blob(.404, vy, .128, .050, a)
            root = blob(ox, oy, .077, .023, -9)
            atr = blob(ax, ay, .065, .046)
            tissue = contrast(post+ant+sep, lvc+root+atr)
            motion = contrast(blob(.524, vy+.004, .075, .064, a)
                              + .6*blob(ox-.037, oy, .054, .039, -8),
                              blob(ax+.020, ay+.020, .069, .046)
                              + blob(.270, vy, .065, .049, a))
            pools = [contrast(lvc, ant), contrast(lvc, post),
                     contrast(root, sep), contrast(atr, sep)]
            return [lv, ao, la, rv], tissue, motion, pools

        gains = ((.38, .14, .33, .15), (.38, .24, .29, .09),
                 (.32, .26, .20, .22), (.33, .23, .28, .16),
                 (.42, .22, .25, .11))
        flexibility = ((0, .04, .52, .06), (0, .48, .46, .46),
                       (0, .37, .54, .49), (0, .02, .02, .42),
                       (0, .54, .50, .50))
        bias = (-.017, .105, .042, -.053, .050)
        n, v = model.poses, model.variants
        dest = model.parts.weight.view(5, v, n, 4, 32, 32)
        cb = model.context.weight.view_as(dest)
        cav = model.cavities.weight.view_as(dest)
        wf = model.fixed.weight.view(5, v, n, 4)
        wm = model.mobile.weight.view_as(wf)
        bs = model.fixed.bias.view(5, v, n)
        read = model.readout.weight.view(5, v, n, 3)
        read[..., 0].fill_(1.)
        read[..., 1].fill_(.105)
        read[..., 2].fill_(.090)

        for label in range(5):
            matrices, priors = [], []
            angles = (-32, -16, 0, 16, 32) if label == 4 else (-24, -12, 0, 12, 24)
            for mirror in (1, -1):
                for deg in angles:
                    a = math.radians(deg)
                    for scale in (.74, .94, 1.15, 1.38):
                        c, s = math.cos(a)/scale, math.sin(a)/scale
                        matrices.append([[mirror*c, mirror*s, 0], [-s, c, 0]])
                        priors.append(bias[label] - .008*abs(deg)/angles[-1]
                                      - .009*abs(math.log(scale))
                                      - (.014 if mirror < 0 and label in (2, 4) else 0))
            sampling_grid = F.affine_grid(
                torch.tensor(matrices, dtype=torch.float32),
                (n, 10, 32, 32), align_corners=False)
            g = torch.tensor(gains[label], dtype=torch.float32)
            f = torch.tensor(flexibility[label], dtype=torch.float32)

            for k in range(v):
                parts, tissue, motion, pools = anatomy(label, k)
                base = torch.stack(parts+[tissue, motion]+pools)[None]
                raw = F.grid_sample(base.expand(n, -1, -1, -1), sampling_grid,
                                    mode="bilinear", padding_mode="zeros",
                                    align_corners=False)
                pos, neg = raw.clamp_min(0), (-raw).clamp_min(0)
                bank = (pos/pos.sum((-2, -1), keepdim=True).clamp_min(.008)
                        - neg/neg.sum((-2, -1), keepdim=True).clamp_min(.008))
                fields = bank[:, :4]
                dest[label, k].copy_(fields)
                cav[label, k].copy_(bank[:, 6:])
                cb[label, k, :, 0].copy_(.115*bank[:, 4])
                cb[label, k, :, 1].copy_(.085*bank[:, 5])

                padded = F.pad(fields, (1, 1, 1, 1), mode="replicate")
                dx = padded[:, :, 1:-1, 2:] - padded[:, :, 1:-1, :-2]
                dy = padded[:, :, 2:, 1:-1] - padded[:, :, :-2, 1:-1]
                mag = (dx.square()+dy.square()).sqrt()
                denom = (mag.clamp_min(1e-8) *
                         mag.sum((-2, -1), keepdim=True).clamp_min(1e-8))
                for j, field in enumerate(((dx.square()-dy.square())/denom,
                                           2*dx*dy/denom), start=2):
                    field = (field*g.view(1, 4, 1, 1)).sum(1, keepdim=True)
                    field = F.avg_pool2d(field, 3, stride=1, padding=1)
                    cb[label, k, :, j].copy_(.19*field[:, 0])

                wf[label, k].copy_((g*(1-f)).expand(n, 4))
                wm[label, k].copy_((g*f).expand(n, 4))
                bs[label, k].copy_(torch.tensor(priors, dtype=torch.float32))
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.320 (chance 0.200), accuracy 0.320
class            recall    clips you assigned to it
A2C               0.367                          49
A3C               0.100                          60
A4C               0.250                          77
PSAX Mitral       0.550                          87
PLAX Standard     0.333                          27
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        22             5            23             9             1
A3C                        15             6            27            12             0
A4C                        10            15            15            20             0
PSAX Mitral                 0            12             9            33             6
PLAX Standard               2            22             3            13            20
```

</details>

<details><summary>Code written: model.py</summary>

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_model() -> nn.Module:
    class EchoViewNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.variants = 4
            self.poses = 40
            g = 5 * self.variants * self.poses
            self.groups = g

            self.temporal = nn.Conv2d(8, 9, 1, bias=False)
            self.combine = nn.Conv2d(2, 1, 1, bias=False)
            self.edges = nn.Conv2d(1, 8, 5, padding=2, bias=False)
            self.orientation = nn.Conv2d(8, 2, 1, bias=False)
            self.blood = nn.Conv2d(2, 1, 17, padding=8, bias=False)

            self.parts = nn.Conv2d(1, 4*g, 32, stride=2, padding=6,
                                   bias=False)
            self.cavities = nn.Conv2d(1, 4*g, 32, stride=2, padding=6,
                                      bias=False)
            self.context = nn.Conv2d(4, g, 32, stride=2, padding=6,
                                     bias=False)
            self.fixed = nn.Conv2d(4*g, g, 1, groups=g)
            self.mobile = nn.Conv2d(4*g, g, 1, groups=g, bias=False)
            self.readout = nn.Conv2d(3*g, g, 1, groups=g, bias=False)

        def forward(self, x):
            b = x.shape[0]
            x = F.avg_pool2d(x, 7).reshape(2*b, 8, 32, 32)
            h = F.relu(self.temporal(x))
            h = torch.cat((h[:, :1], h[:, 1:].mean(1, keepdim=True)), 1)
            h = torch.tanh(.74 * F.instance_norm(h, eps=.00004))

            image = self.combine(h)
            orient = torch.tanh(self.orientation(F.relu(self.edges(h[:, :1]))))
            scene = self.context(torch.cat((image, h[:, 1:], orient), 1))
            p = F.hardtanh(self.parts(image), -.24, .85)
            fit = self.fixed(p) + self.mobile(F.max_pool2d(p, 3, 1, 1)) + scene

            c = self.cavities(torch.tanh(self.blood(h)))
            c = .84*c + .16*F.max_pool2d(c, 3, 1, 1)
            c = F.hardtanh(c, -.55, .95).unflatten(1, (self.groups, 4))
            agreement = torch.stack((fit, c.mean(2), c.amin(2)), 2)
            score = self.readout(agreement.flatten(1, 2))
            score = score.flatten(2).amax(-1)
            score = score.reshape(b, 2, 5, self.variants*self.poses)
            return score.topk(4, dim=-1).values.mean(dim=(1, 3))

    model = EchoViewNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        tw = model.temporal.weight
        tw.zero_()
        tw[0].fill_(1/8)
        for k, (a, b) in enumerate(((0, 4), (2, 6), (0, 6), (2, 4))):
            for t in range(2):
                tw[1+2*k, a+t, 0, 0] = .5
                tw[1+2*k, b+t, 0, 0] = -.5
            tw[2+2*k].copy_(-tw[1+2*k])
        model.combine.weight[0, 0].fill_(.83)
        model.combine.weight[0, 1].fill_(.17)

        def grid(radius):
            d = torch.arange(-radius, radius+1, dtype=torch.float32)
            yy, xx = torch.meshgrid(d, d, indexing="ij")
            return xx, yy

        def unit(a):
            return a/a.sum().clamp_min(1e-12)

        ex, ey = grid(2)
        env = torch.exp(-(ex.square()+ey.square())/2.5)
        ow = model.orientation.weight
        ow.zero_()
        for j in range(4):
            a = j*math.pi/4
            f = env*(math.cos(a)*ex + math.sin(a)*ey)
            f = f/f.clamp_min(0).sum()
            model.edges.weight[2*j, 0].copy_(f)
            model.edges.weight[2*j+1, 0].copy_(-f)
            ow[j % 2, 2*j:2*j+2, 0, 0].fill_(2.1 if j < 2 else -2.1)

        ex, ey = grid(8)
        r2 = ex.square()+ey.square()
        surround = unit(torch.exp(-r2/(2*4.2**2)))
        center = unit(torch.exp(-r2/(2*.78**2)))
        bw = model.blood.weight
        bw[0, 0].copy_(2.3*(surround-center))
        bw[0, 1].copy_(.18*(surround-center))

        q = (torch.arange(64, dtype=torch.float32)+.5)/64
        y, x = torch.meshgrid(q, q, indexing="ij")

        def contrast(a, b):
            return unit(a)-unit(b)

        def axes(cx, cy, rx, ry, deg):
            a = math.radians(deg)
            c, s = math.cos(a), math.sin(a)
            return (((x-cx)*c+(y-cy)*s)/rx, ((y-cy)*c-(x-cx)*s)/ry)

        def blob(cx, cy, rx, ry, deg=0):
            u, v = axes(cx, cy, rx, ry, deg)
            return unit(torch.exp(-.5*(u.square()+v.square())))

        def chamber(cx, cy, rx, ry, deg=0, taper=0., face="all"):
            u, v = axes(cx, cy, rx, ry, deg)
            u = u/(1+taper*torch.tanh(1.6*v))
            r = (u.abs().pow(2.2)+v.abs().pow(2.2)).pow(1/2.2)
            wall = torch.exp(-.5*((r-1.055)/.205).square())
            lumen = torch.sigmoid(10*(.77-r))
            if face == "sides":
                wall = wall*(.16+.84*u.abs().clamp(max=1))
            elif face == "top":
                wall = wall*torch.sigmoid(-6*(v+.28))
                lumen = lumen*torch.sigmoid(-4*v)
            elif face == "bottom":
                wall = wall*torch.sigmoid(6*(v-.28))
                lumen = lumen*torch.sigmoid(4*v)
            elif face == "lateral":
                wall = wall*torch.sigmoid(7*(u.abs()-.55))
            return contrast(wall, lumen)

        def tube(cx, cy, length, radius, deg):
            u, v = axes(cx, cy, length, radius, deg)
            along = torch.exp(-.85*u.pow(4))
            wall = along*torch.exp(-.5*((v.abs()-1.04)/.24).square())
            lumen = along*torch.exp(-.5*(v/.55).pow(4))
            return contrast(wall, lumen)

        def anatomy(label, k):
            w = (1., .83, 1.14, 1.02)[k]
            h = (1., 1.06, .89, .80)[k]
            aw = (1., 1.12, .94, 1.12)[k]
            by = (.716, .728, .680, .663)[k]

            if label == 0:
                a = (3, -4, 8, -10)[k]
                ax = (.486, .524, .451, .553)[k]
                lv = chamber(.500, .430, .120*w, .202*h, a, .17, "sides")
                cap = chamber(.500, .430, .120*w, .202*h, a, .17, "top")
                la = chamber(ax, by, .110*aw, .100*aw, -4)
                fl = blob(.500-.152*w, .485, .032, .082, a)
                fr = blob(.500+.152*w, .485, .032, .082, a)
                mid = blob(.500, .445, .054*w, .080, a)
                atr = blob(ax, by, .060*aw, .056)
                al = blob(ax-.131*aw, by, .031, .060)
                ar = blob(ax+.131*aw, by, .031, .060)
                flank = contrast(fl+fr, mid)
                tissue = contrast(fl+fr+.48*(al+ar), mid+atr)
                motion = contrast(blob(.500, .430+.136*h, .077, .068, a),
                                  blob(.504, .342, .061, .056)
                                  + blob(ax, by+.019, .065, .049))
                pools = [contrast(mid, fl), contrast(mid, fr),
                         contrast(atr, al), contrast(atr, ar)]
                return [lv, cap, la, flank], tissue, motion, pools

            if label == 1:
                ax = (.561, .589, .547, .548)[k]
                ox = (.389, .414, .367, .328)[k]
                oy = (.655, .694, .626, .570)[k]
                oa = (-54, -74, -40, -28)[k]
                olen = (.125, .128, .105, .115)[k]
                rad = (.047, .041, .054, .052)[k]
                a = (-7, -12, 2, -16)[k]
                lv = chamber(.519, .423, .108*w, .200*h, a, .14, "sides")
                la = chamber(ax, by, .107*aw, .100, 8)
                ao = tube(ox, oy, olen, rad, oa)
                rv = chamber(.354, .456, .062*w, .095*h, 15, .20, "sides")
                curtain = blob((ox+ax)/2, (oy+by)/2, .021, .067, oa+90)
                lat = blob(.524+.130*w, .473, .027, .091, a)
                mid = blob(.519, .434, .057, .080, a)
                atr = blob(ax, by, .057, .054)
                root = blob(ox, oy, .066, .023, oa)
                tx, ty = math.cos(math.radians(oa)), math.sin(math.radians(oa))
                outer = blob(ox+ty*1.20*rad, oy-tx*1.20*rad,
                             .064, .019, oa)
                tissue = contrast(curtain+.7*lat+.5*outer,
                                  .95*root+.72*atr+.66*mid)
                motion = contrast(blob(.544, .423+.137*h, .073, .061)
                                  + .65*blob(ox+.022, oy-.025, .048, .053),
                                  blob(ax, by+.024, .060, .042)
                                  + blob(.514, .341, .058, .051))
                prox = blob(ox+.055*tx, oy+.055*ty, .048, .025, oa)
                pools = [contrast(mid, lat), contrast(atr, curtain),
                         contrast(root, outer+curtain),
                         contrast(prox+root, curtain+outer)]
                return [lv, la, ao, rv], tissue, motion, pools

            if label == 2:
                dt = (0, -.014, .015, .027)[k]
                lx, rx = .590+dt, .396-dt
                lv = chamber(lx, .431, .105*w, .199*h, -10, .15, "sides")
                rv = chamber(rx, .465, .096*w, .151*h, 12, .32, "sides")
                la = chamber(lx+.027, by, .103*aw, .100*aw, -7)
                ra = chamber(rx-.025, by-.012, .101*aw, .101*aw, 7)
                lvc = blob(lx, .448, .057*w, .091*h, -10)
                rvc = blob(rx, .476, .056*w, .074*h, 12)
                lac = blob(lx+.026, by, .060, .057)
                rac = blob(rx-.024, by-.010, .059, .055)
                ias = blob(.491, by-.004, .018, .061)
                ivs = blob(.493, .460, .021, .109*h, -2)
                tissue = contrast(1.2*ivs+.8*ias, lvc+rvc+lac+rac)
                motion = contrast(blob(lx+.010, .431+.133*h, .066, .059)
                                  + .84*blob(rx-.010, .465+.121*h, .061, .053),
                                  lac+rac+blob(lx-.012, .333, .052, .047))
                pools = [
                    contrast(lvc, ivs+.55*blob(lx+.116*w, .448, .026, .070, -10)),
                    contrast(rvc, ivs+.55*blob(rx-.103*w, .481, .025, .061, 12)),
                    contrast(lac, ias+.55*blob(lx+.034, by+.101*aw, .060, .024)),
                    contrast(rac, ias+.55*blob(rx-.025, by+.087*aw, .060, .025)),
                ]
                return [lv, rv, la, .65*ra+.35*contrast(ias, lac+rac)], tissue, motion, pools

            if label == 3:
                cx, cy = .510, .540
                rx = (.137, .120, .156, .168)[k]
                ry = (.142, .138, .131, .161)[k]
                lat = chamber(cx, cy, rx, ry, 0, 0, "lateral")
                top = chamber(cx, cy, rx, ry, 0, 0, "top")
                bot = chamber(cx, cy, rx, ry, 0, 0, "bottom")
                rv = chamber(cx-.066, cy-ry-.042, .111, .044, -14)
                mv = contrast(blob(cx, cy+.013, .066, .015, -8),
                              blob(cx, cy-.042, .061, .021)
                              + blob(cx, cy+.057, .060, .022))
                muscle = (blob(cx, cy+1.21*ry, .088, .034)
                          + .7*blob(cx-1.17*rx, cy+.018, .035, .074)
                          + .7*blob(cx+1.17*rx, cy+.018, .035, .074))
                tissue = contrast(muscle, blob(cx, cy, .072, .064)
                                  + .60*blob(cx-.063, cy-ry-.043, .073, .030))
                motion = contrast(blob(cx, cy, .105, .098),
                                  blob(cx, cy+1.75*ry, .098, .049)
                                  + blob(cx+1.75*rx, cy, .052, .082))
                pools = []
                for angle in (25, 115, 205, 295):
                    a = math.radians(angle)
                    dx, dy = rx*math.cos(a), ry*math.sin(a)
                    pools.append(contrast(
                        blob(cx+.43*dx, cy+.43*dy, .34*rx, .36*ry),
                        blob(cx+1.13*dx, cy+1.13*dy, .025, .060, angle)))
                return [lat, top, bot, .72*rv+.28*mv], tissue, motion, pools

            a = (-11, -19, -4, 1)[k]
            vy = (.526, .543, .512, .538)[k]
            ox, oy = (.694, .655, .701, .660)[k], (.416, .398, .448, .450)[k]
            ax, ay = (.680, .654, .687, .678)[k], (.622, .598, .658, .689)[k]
            lv = tube(.402, vy, (.194, .220, .168, .182)[k], .092*w, a)
            ao = tube(ox, oy, .120, (.046, .041, .056, .051)[k],
                      (-10, -21, 1, -4)[k])
            la = chamber(ax, ay, .120*aw, .090*aw, -8)
            rv = tube(.418, vy-.168*w, .117, .057, a-2)
            post = blob(.400, vy+.104*w, .127, .025, a)
            ant = blob(.408, vy-.104*w, .127, .025, a)
            sep = blob((ax+ox)/2, oy+.058, .086, .021, -8)
            lvc = blob(.404, vy, .128, .050, a)
            root = blob(ox, oy, .077, .023, -9)
            atr = blob(ax, ay, .065, .046)
            tissue = contrast(post+ant+sep, lvc+root+atr)
            motion = contrast(blob(.524, vy+.004, .075, .064, a)
                              + .6*blob(ox-.037, oy, .054, .039, -8),
                              blob(ax+.020, ay+.020, .069, .046)
                              + blob(.270, vy, .065, .049, a))
            pools = [contrast(lvc, ant), contrast(lvc, post),
                     contrast(root, sep), contrast(atr, sep)]
            return [lv, ao, la, rv], tissue, motion, pools

        gains = ((.38, .14, .33, .15), (.38, .24, .29, .09),
                 (.32, .26, .20, .22), (.33, .23, .28, .16),
                 (.42, .22, .25, .11))
        flexibility = ((0, .04, .52, .06), (0, .48, .46, .46),
                       (0, .37, .54, .49), (0, .02, .02, .42),
                       (0, .54, .50, .50))
        bias = (-.017, .105, .042, -.053, .050)
        n, v = model.poses, model.variants
        dest = model.parts.weight.view(5, v, n, 4, 32, 32)
        cb = model.context.weight.view_as(dest)
        cav = model.cavities.weight.view_as(dest)
        wf = model.fixed.weight.view(5, v, n, 4)
        wm = model.mobile.weight.view_as(wf)
        bs = model.fixed.bias.view(5, v, n)
        read = model.readout.weight.view(5, v, n, 3)
        read[..., 0].fill_(1.)
        read[..., 1].fill_(.105)
        read[..., 2].fill_(.090)

        for label in range(5):
            matrices, priors = [], []
            angles = (-32, -16, 0, 16, 32) if label == 4 else (-24, -12, 0, 12, 24)
            for mirror in (1, -1):
                for deg in angles:
                    a = math.radians(deg)
                    for scale in (.74, .94, 1.15, 1.38):
                        c, s = math.cos(a)/scale, math.sin(a)/scale
                        matrices.append([[mirror*c, mirror*s, 0], [-s, c, 0]])
                        priors.append(bias[label] - .008*abs(deg)/angles[-1]
                                      - .009*abs(math.log(scale))
                                      - (.014 if mirror < 0 and label in (2, 4) else 0))
            sampling_grid = F.affine_grid(
                torch.tensor(matrices, dtype=torch.float32),
                (n, 10, 32, 32), align_corners=False)
            g = torch.tensor(gains[label], dtype=torch.float32)
            f = torch.tensor(flexibility[label], dtype=torch.float32)

            for k in range(v):
                parts, tissue, motion, pools = anatomy(label, k)
                base = torch.stack(parts+[tissue, motion]+pools)[None]
                raw = F.grid_sample(base.expand(n, -1, -1, -1), sampling_grid,
                                    mode="bilinear", padding_mode="zeros",
                                    align_corners=False)
                pos, neg = raw.clamp_min(0), (-raw).clamp_min(0)
                bank = (pos/pos.sum((-2, -1), keepdim=True).clamp_min(.008)
                        - neg/neg.sum((-2, -1), keepdim=True).clamp_min(.008))
                fields = bank[:, :4]
                dest[label, k].copy_(fields)
                cav[label, k].copy_(bank[:, 6:])
                cb[label, k, :, 0].copy_(.115*bank[:, 4])
                cb[label, k, :, 1].copy_(.085*bank[:, 5])

                padded = F.pad(fields, (1, 1, 1, 1), mode="replicate")
                dx = padded[:, :, 1:-1, 2:] - padded[:, :, 1:-1, :-2]
                dy = padded[:, :, 2:, 1:-1] - padded[:, :, :-2, 1:-1]
                mag = (dx.square()+dy.square()).sqrt()
                denom = (mag.clamp_min(1e-8) *
                         mag.sum((-2, -1), keepdim=True).clamp_min(1e-8))
                for j, field in enumerate(((dx.square()-dy.square())/denom,
                                           2*dx*dy/denom), start=2):
                    field = (field*g.view(1, 4, 1, 1)).sum(1, keepdim=True)
                    field = F.avg_pool2d(field, 3, stride=1, padding=1)
                    cb[label, k, :, j].copy_(.19*field[:, 0])

                wf[label, k].copy_((g*(1-f)).expand(n, 4))
                wm[label, k].copy_((g*f).expand(n, 4))
                bs[label, k].copy_(torch.tensor(priors, dtype=torch.float32))
```

</details>

## Round 4

<details><summary>Prompt</summary>

Results of round 3 (you have 2 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `views`: balanced accuracy 0.320 (chance 0.200), accuracy 0.320
class            recall    clips you assigned to it
A2C               0.367                          49
A3C               0.100                          60
A4C               0.250                          77
PSAX Mitral       0.550                          87
PLAX Standard     0.333                          27
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        22             5            23             9             1
A3C                        15             6            27            12             0
A4C                        10            15            15            20             0
PSAX Mitral                 0            12             9            33             6
PLAX Standard               2            22             3            13            20

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

I’m returning to the round‑2 model as the baseline: the extra cavity branch in round 3 reduced accuracy, especially for PLAX. The new branch addresses a narrower question: given a candidate LV and left atrium, does the adjacent anatomy better support an outflow tract, a second ventricle–atrium pair, or neither? It refines only the three apical logits, without changing the baseline’s best apical score relative to PSAX or PLAX.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_model() -> nn.Module:
    class EchoNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.poses = 40
            self.variants = 3
            self.anchors = 4 * 5 * 4
            g = 5 * self.variants * self.poses

            self.temporal = nn.Conv2d(8, 9, 1, bias=False)
            self.combine = nn.Conv2d(2, 1, 1, bias=False)
            self.edges = nn.Conv2d(1, 8, 5, padding=2, bias=False)
            self.orientation = nn.Conv2d(8, 2, 1, bias=False)

            self.parts = nn.Conv2d(1, 4*g, 32, stride=2, padding=6,
                                   bias=False)
            self.context = nn.Conv2d(4, g, 32, stride=2, padding=6,
                                     bias=False)
            self.fixed = nn.Conv2d(4*g, g, 1, groups=g)
            self.mobile = nn.Conv2d(4*g, g, 1, groups=g, bias=False)

            # One common LV/LA anchor and four accessory fields on each side.
            self.anchorbank = nn.Conv2d(
                1, 9*self.anchors, 32, stride=2, padding=6, bias=False
            )
            self.accessory = nn.Linear(2, 3)
            self.refine = nn.Linear(3, 3, bias=False)

        def forward(self, x):
            b = x.shape[0]
            x = F.avg_pool2d(x, 7).reshape(2*b, 8, 32, 32)
            h = F.relu(self.temporal(x))
            h = torch.cat((h[:, :1], h[:, 1:].mean(1, keepdim=True)), 1)
            h = torch.tanh(.74 * F.instance_norm(h, eps=.00004))
            image = self.combine(h)

            direction = torch.tanh(self.orientation(F.relu(self.edges(h[:, :1]))))
            context = self.context(torch.cat((image, h[:, 1:], direction), 1))
            p = F.hardtanh(self.parts(image), -.24, .85)
            score = self.fixed(p) + self.mobile(F.max_pool2d(p, 3, 1, 1)) + context
            score = score.flatten(2).amax(-1)
            score = score.reshape(b, 2, 5, self.variants*self.poses)
            base = score.topk(4, dim=-1).values.mean(dim=(1, 3))

            z = self.anchorbank(image)
            n, _, ny, nx = z.shape
            z = z.reshape(n, self.anchors, 9, ny*nx)
            attention = F.softmax((28*z[:, :, 0]).flatten(1), dim=1)
            sides = z[:, :, 1:].reshape(n, self.anchors, 2, 4, ny*nx)
            sides = F.hardtanh(sides, -.35, .85)
            ao, continuation, rv, ra = sides.unbind(3)
            root_fit = .52*ao + .28*continuation + .20*torch.minimum(ao, continuation)
            pair_fit = .39*rv + .39*ra + .22*torch.minimum(rv, ra)
            fits = torch.stack((root_fit.amax(2), pair_fit.amax(2)), dim=-1)
            fits = (fits.reshape(n, -1, 2) * attention.unsqueeze(-1)).sum(1)
            subtype = self.accessory(fits).reshape(b, 2, 3).mean(1)
            apical = base[:, :3] + self.refine(subtype)
            apical = apical - apical.amax(1, keepdim=True) + base[:, :3].amax(1, keepdim=True)
            return torch.cat((apical, base[:, 3:]), dim=1)

    model = EchoNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        tw = model.temporal.weight
        tw.zero_()
        tw[0].fill_(1/8)
        for k in range(4):
            for t in range(2):
                i = 2*k + t
                tw[1+2*k, i, 0, 0] += .5
                tw[1+2*k, (i+4) % 8, 0, 0] -= .5
            tw[2+2*k].copy_(-tw[1+2*k])
        model.combine.weight[0, 0].fill_(.83)
        model.combine.weight[0, 1].fill_(.17)

        d = torch.arange(-2, 3, dtype=torch.float32)
        ey, ex = torch.meshgrid(d, d, indexing="ij")
        env = torch.exp(-(ex.square()+ey.square())/2.5)
        ow = model.orientation.weight
        ow.zero_()
        for j in range(4):
            a = j*math.pi/4
            f = env*(math.cos(a)*ex + math.sin(a)*ey)
            f = f/f.clamp_min(0).sum()
            model.edges.weight[2*j, 0].copy_(f)
            model.edges.weight[2*j+1, 0].copy_(-f)
            ow[j % 2, 2*j:2*j+2, 0, 0].fill_(2.1 if j < 2 else -2.1)

        q = (torch.arange(64, dtype=torch.float32)+.5)/64
        y, x = torch.meshgrid(q, q, indexing="ij")

        def unit(a):
            return a/a.sum().clamp_min(1e-12)

        def contrast(a, b):
            return unit(a)-unit(b)

        def axes(cx, cy, rx, ry, deg):
            a = math.radians(deg)
            c, s = math.cos(a), math.sin(a)
            return (((x-cx)*c+(y-cy)*s)/rx, ((y-cy)*c-(x-cx)*s)/ry)

        def blob(cx, cy, rx, ry, deg=0):
            u, v = axes(cx, cy, rx, ry, deg)
            return unit(torch.exp(-.5*(u.square()+v.square())))

        def chamber(cx, cy, rx, ry, deg=0, taper=0., face="all"):
            u, v = axes(cx, cy, rx, ry, deg)
            u = u/(1+taper*torch.tanh(1.6*v))
            r = (u.abs().pow(2.2)+v.abs().pow(2.2)).pow(1/2.2)
            wall = torch.exp(-.5*((r-1.055)/.205).square())
            lumen = torch.sigmoid(10*(.77-r))
            if face == "sides":
                wall = wall*(.16+.84*u.abs().clamp(max=1))
            elif face == "top":
                wall = wall*torch.sigmoid(-6*(v+.28))
                lumen = lumen*torch.sigmoid(-4*v)
            elif face == "bottom":
                wall = wall*torch.sigmoid(6*(v-.28))
                lumen = lumen*torch.sigmoid(4*v)
            elif face == "lateral":
                wall = wall*torch.sigmoid(7*(u.abs()-.55))
            return contrast(wall, lumen)

        def tube(cx, cy, length, radius, deg):
            u, v = axes(cx, cy, length, radius, deg)
            along = torch.exp(-.85*u.pow(4))
            wall = along*torch.exp(-.5*((v.abs()-1.04)/.24).square())
            lumen = along*torch.exp(-.5*(v/.55).pow(4))
            return contrast(wall, lumen)

        def anatomy(label, k):
            w = (1., .83, 1.14)[k]
            h = (1., 1.06, .89)[k]
            aw = (1., 1.12, .94)[k]
            by = (.716, .728, .680)[k]

            if label == 0:
                a = (3, -4, 8)[k]
                ax = (.486, .524, .451)[k]
                lv = chamber(.500, .430, .120*w, .202*h, a, .17, "sides")
                cap = chamber(.500, .430, .120*w, .202*h, a, .17, "top")
                la = chamber(ax, by, .110*aw, .100*aw, -4)
                fl = blob(.500-.152*w, .485, .032, .082, a)
                fr = blob(.500+.152*w, .485, .032, .082, a)
                mid = blob(.500, .445, .054*w, .080, a)
                flank = contrast(fl+fr, mid)
                tissue = contrast(fl+fr+.48*blob(ax-.135*aw, by, .025, .064)
                                  +.48*blob(ax+.135*aw, by, .025, .064),
                                  mid+blob(ax, by, .060*aw, .056))
                motion = contrast(blob(.500, .566, .077, .068, a),
                                  blob(.504, .342, .061, .056)
                                  + blob(ax, by+.019, .065, .049))
                return [lv, cap, la, flank], tissue, motion

            if label == 1:
                ax = (.561, .589, .547)[k]
                ox = (.389, .414, .367)[k]
                oy = (.655, .694, .626)[k]
                oa = (-54, -74, -40)[k]
                a = (-7, -12, 2)[k]
                lv = chamber(.519, .423, .108*w, .200*h, a, .14, "sides")
                la = chamber(ax, by, .107*aw, .100, 8)
                ao = tube(ox, oy, (.125, .128, .105)[k],
                          (.047, .041, .054)[k], oa)
                rv = chamber(.354, .456, .062*w, .095*h, 15, .20, "sides")
                curtain = blob((ox+ax)/2, (oy+by)/2, .021, .068, oa+90)
                tissue = contrast(
                    curtain+.7*blob(.524+.130*w, .473, .027, .093, a)
                    +.5*blob(ox-.057, oy-.017, .023, .059, oa+90),
                    .95*blob(ox, oy, .074, .024, oa)
                    +.72*blob(ax, by, .059, .059)
                    +.66*blob(.519, .434, .057, .080, a))
                motion = contrast(blob(.544, .560, .073, .061)
                                  +.65*blob(ox+.022, oy-.025, .048, .053),
                                  blob(ax, by+.024, .060, .042)
                                  +blob(.514, .341, .058, .051))
                return [lv, la, ao, rv], tissue, motion

            if label == 2:
                dt = (0, -.014, .015)[k]
                lx, rx = .590+dt, .396-dt
                lv = chamber(lx, .431, .105*w, .199*h, -10, .15, "sides")
                rv = chamber(rx, .465, .096*w, .151*h, 12, .32, "sides")
                la = chamber(lx+.027, by, .103*aw, .100*aw, -7)
                ra = chamber(rx-.025, by-.012, .101*aw, .101*aw, 7)
                ventricles = (blob(lx, .448, .057*w, .091, -10)
                              +blob(rx, .476, .056*w, .074, 12))
                atria = (blob(lx+.026, by, .060, .057)
                         +blob(rx-.024, by-.010, .059, .055))
                ias = blob(.492, by-.004, .018, .061)
                septum = blob(.493, .460, .021, .109, -2)
                tissue = contrast(1.2*septum+.8*ias, ventricles+atria)
                motion = contrast(blob(lx+.010, .564, .066, .059)
                                  +.84*blob(rx-.010, .586, .061, .053),
                                  atria+blob(lx-.012, .333, .052, .047))
                return [lv, rv, la, .65*ra+.35*contrast(ias, atria)], tissue, motion

            if label == 3:
                cx, cy = .510, .540
                rx = (.137, .120, .156)[k]
                ry = (.142, .138, .131)[k]
                lat = chamber(cx, cy, rx, ry, 0, 0, "lateral")
                top = chamber(cx, cy, rx, ry, 0, 0, "top")
                bot = chamber(cx, cy, rx, ry, 0, 0, "bottom")
                rv = chamber(cx-.066, cy-ry-.042, .111, .044, -14)
                mv = contrast(blob(cx, cy+.013, .066, .015, -8),
                              blob(cx, cy-.042, .061, .021)
                              +blob(cx, cy+.057, .060, .022))
                muscle = (blob(cx, cy+1.21*ry, .088, .034)
                          +.7*blob(cx-1.17*rx, cy+.018, .035, .074)
                          +.7*blob(cx+1.17*rx, cy+.018, .035, .074))
                tissue = contrast(muscle, blob(cx, cy, .072, .064)
                                  +.60*blob(cx-.063, cy-ry-.043, .073, .030))
                motion = contrast(blob(cx, cy, .105, .098),
                                  blob(cx, cy+1.75*ry, .098, .049)
                                  +blob(cx+1.75*rx, cy, .052, .082))
                return [lat, top, bot, .72*rv+.28*mv], tissue, motion

            a = (-11, -19, -4)[k]
            vy = (.526, .543, .512)[k]
            ox, oy = (.694, .655, .701)[k], (.416, .398, .448)[k]
            ax, ay = (.680, .654, .687)[k], (.622, .598, .658)[k]
            lv = tube(.402, vy, (.194, .220, .168)[k], .092*w, a)
            ao = tube(ox, oy, .120, (.046, .041, .056)[k], (-10, -21, 1)[k])
            la = chamber(ax, ay, .120*aw, .090*aw, -8)
            rv = tube(.418, vy-.168*w, .117, .057, a-2)
            tissue = contrast(blob(.400, vy+.104*w, .127, .025, a)
                              +blob(.408, vy-.104*w, .127, .025, a)
                              +blob((ax+ox)/2, oy+.058, .086, .021, -8),
                              blob(.404, vy, .128, .050, a)
                              +blob(ox, oy, .077, .023, -9)
                              +blob(ax, ay, .065, .046))
            motion = contrast(blob(.524, vy+.004, .075, .064, a)
                              +.6*blob(ox-.037, oy, .054, .039, -8),
                              blob(ax+.020, ay+.020, .069, .046)
                              +blob(.270, vy, .065, .049, a))
            return [lv, ao, la, rv], tissue, motion

        def make_grid(angles, scales, mirrors):
            mats = []
            for mirror in mirrors:
                for deg in angles:
                    a = math.radians(deg)
                    for scale in scales:
                        c, s = math.cos(a)/scale, math.sin(a)/scale
                        mats.append([[mirror*c, mirror*s, 0], [-s, c, 0]])
            return F.affine_grid(torch.tensor(mats, dtype=torch.float32),
                                 (len(mats), 1, 32, 32), align_corners=False)

        def warp(fields, grid):
            stack = torch.stack(fields)[None]
            raw = F.grid_sample(stack.expand(grid.size(0), -1, -1, -1),
                                grid, align_corners=False)
            pos, neg = raw.clamp_min(0), (-raw).clamp_min(0)
            return (pos/pos.sum((-2, -1), keepdim=True).clamp_min(.008)
                    -neg/neg.sum((-2, -1), keepdim=True).clamp_min(.008))

        gains = ((.38, .14, .33, .15), (.38, .24, .29, .09),
                 (.32, .26, .20, .22), (.33, .23, .28, .16),
                 (.42, .22, .25, .11))
        flex = ((0, .04, .52, .06), (0, .48, .46, .46),
                (0, .37, .54, .49), (0, .02, .02, .42),
                (0, .54, .50, .50))
        bias = (-.016, .100, .042, -.058, .059)
        scales = (.74, .94, 1.15, 1.38)
        n = model.poses
        dest = model.parts.weight.view(5, 3, n, 4, 32, 32)
        cb = model.context.weight.view_as(dest)
        wf = model.fixed.weight.view(5, 3, n, 4)
        wm = model.mobile.weight.view_as(wf)
        bs = model.fixed.bias.view(5, 3, n)

        for label in range(5):
            angles = (-32, -16, 0, 16, 32) if label == 4 else (-24, -12, 0, 12, 24)
            grid = make_grid(angles, scales, (1, -1))
            priors = [bias[label] - .006*abs(deg)/angles[-1]
                      - .007*abs(math.log(scale))
                      - (.010 if mirror < 0 and label in (2, 4) else 0)
                      for mirror in (1, -1) for deg in angles for scale in scales]
            g = torch.tensor(gains[label], dtype=torch.float32)
            f = torch.tensor(flex[label], dtype=torch.float32)
            for k in range(3):
                parts, tissue, motion = anatomy(label, k)
                bank = warp(parts+[tissue, motion], grid)
                fields = bank[:, :4]
                dest[label, k].copy_(fields)
                cb[label, k, :, 0].copy_(.115*bank[:, 4])
                cb[label, k, :, 1].copy_(.085*bank[:, 5])

                pad = F.pad(fields, (1, 1, 1, 1), mode="replicate")
                dx = pad[:, :, 1:-1, 2:]-pad[:, :, 1:-1, :-2]
                dy = pad[:, :, 2:, 1:-1]-pad[:, :, :-2, 1:-1]
                mag = (dx.square()+dy.square()).sqrt()
                denom = (mag.clamp_min(1e-8) *
                         mag.sum((-2, -1), keepdim=True).clamp_min(1e-8))
                for j, field in enumerate(((dx.square()-dy.square())/denom,
                                           2*dx*dy/denom), start=2):
                    field = (field*g.view(1, 4, 1, 1)).sum(1, keepdim=True)
                    field = F.avg_pool2d(field, 3, 1, 1)
                    cb[label, k, :, j].copy_(.19*field[:, 0])

                wf[label, k].copy_((g*(1-f)).expand(n, 4))
                wm[label, k].copy_((g*f).expand(n, 4))
                bs[label, k].copy_(torch.tensor(priors, dtype=torch.float32))

        ag = make_grid((-30, -15, 0, 15, 30), (.76, .95, 1.16, 1.38), (1,))
        ab = model.anchorbank.weight.view(4, 20, 9, 32, 32)
        for k in range(4):
            rw = (.112, .098, .125, .110)[k]
            rh = (.197, .218, .165, .184)[k]
            ay = .435 + rh + (.091, .099, .102, .106)[k]
            lv = chamber(.5, .435, rw, rh, 0, .23, "sides")
            apex = chamber(.5, .435, rw, rh, 0, .23, "top")
            la = chamber(.5, ay, 1.01*rw, .102, 0)
            fields = [.51*lv + .15*apex + .34*la]

            for sign in (-1, 1):
                # Relative to the LV, the outflow tract diverges from
                # the inflow axis; the RA is wider and generally deeper.
                oa = sign*(54, 68, 36, 48)[k]
                ox = .5 + sign*(.135, .123, .155, .167)[k]
                oy = ay - (.086, .051, .106, .063)[k]
                radius = (.048, .040, .054, .058)[k]
                ao = tube(ox, oy, .115, radius, oa)
                tx = sign*math.cos(math.radians(oa))
                ty = abs(math.sin(math.radians(oa)))
                distal = tube(ox+.063*tx, oy+.063*ty, .078, radius*1.02, oa)

                rx = .5 + sign*(.195, .176, .218, .239)[k]
                ax = rx + sign*(.052, .038, .057, .043)[k]
                ra = chamber(ax, ay-.015, (.097, .088, .110, .119)[k],
                             .103, -sign*10)
                rv = chamber(rx, .472, (.094, .081, .107, .102)[k],
                             (.158, .161, .135, .150)[k], -sign*17,
                             .36, "sides")
                fields.extend((ao, distal, rv, ra))
            ab[k].copy_(warp(fields, ag))

        model.accessory.weight.copy_(torch.tensor(
            [[-.42, -.48], [.95, -.48], [-.35, .98]], dtype=torch.float32))
        center = torch.tensor([.155, .145], dtype=torch.float32)
        model.accessory.bias.copy_(-(
            torch.tensor([[-.42, -.48], [.95, -.48], [-.35, .98]],
                         dtype=torch.float32) @ center))
        model.refine.weight.copy_(.32*torch.eye(3, dtype=torch.float32))
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.440 (chance 0.200), accuracy 0.440
class            recall    clips you assigned to it
A2C               0.733                         121
A3C               0.167                          37
A4C               0.200                          25
PSAX Mitral       0.400                          56
PLAX Standard     0.700                          61
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        44             3             3             8             2
A3C                        36            10             7             5             2
A4C                        28             9            12            10             1
PSAX Mitral                 8            11             3            24            14
PLAX Standard               5             4             0             9            42
```

</details>

<details><summary>Code written: model.py</summary>

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_model() -> nn.Module:
    class EchoNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.poses = 40
            self.variants = 3
            self.anchors = 4 * 5 * 4
            g = 5 * self.variants * self.poses

            self.temporal = nn.Conv2d(8, 9, 1, bias=False)
            self.combine = nn.Conv2d(2, 1, 1, bias=False)
            self.edges = nn.Conv2d(1, 8, 5, padding=2, bias=False)
            self.orientation = nn.Conv2d(8, 2, 1, bias=False)

            self.parts = nn.Conv2d(1, 4*g, 32, stride=2, padding=6,
                                   bias=False)
            self.context = nn.Conv2d(4, g, 32, stride=2, padding=6,
                                     bias=False)
            self.fixed = nn.Conv2d(4*g, g, 1, groups=g)
            self.mobile = nn.Conv2d(4*g, g, 1, groups=g, bias=False)

            # One common LV/LA anchor and four accessory fields on each side.
            self.anchorbank = nn.Conv2d(
                1, 9*self.anchors, 32, stride=2, padding=6, bias=False
            )
            self.accessory = nn.Linear(2, 3)
            self.refine = nn.Linear(3, 3, bias=False)

        def forward(self, x):
            b = x.shape[0]
            x = F.avg_pool2d(x, 7).reshape(2*b, 8, 32, 32)
            h = F.relu(self.temporal(x))
            h = torch.cat((h[:, :1], h[:, 1:].mean(1, keepdim=True)), 1)
            h = torch.tanh(.74 * F.instance_norm(h, eps=.00004))
            image = self.combine(h)

            direction = torch.tanh(self.orientation(F.relu(self.edges(h[:, :1]))))
            context = self.context(torch.cat((image, h[:, 1:], direction), 1))
            p = F.hardtanh(self.parts(image), -.24, .85)
            score = self.fixed(p) + self.mobile(F.max_pool2d(p, 3, 1, 1)) + context
            score = score.flatten(2).amax(-1)
            score = score.reshape(b, 2, 5, self.variants*self.poses)
            base = score.topk(4, dim=-1).values.mean(dim=(1, 3))

            z = self.anchorbank(image)
            n, _, ny, nx = z.shape
            z = z.reshape(n, self.anchors, 9, ny*nx)
            attention = F.softmax((28*z[:, :, 0]).flatten(1), dim=1)
            sides = z[:, :, 1:].reshape(n, self.anchors, 2, 4, ny*nx)
            sides = F.hardtanh(sides, -.35, .85)
            ao, continuation, rv, ra = sides.unbind(3)
            root_fit = .52*ao + .28*continuation + .20*torch.minimum(ao, continuation)
            pair_fit = .39*rv + .39*ra + .22*torch.minimum(rv, ra)
            fits = torch.stack((root_fit.amax(2), pair_fit.amax(2)), dim=-1)
            fits = (fits.reshape(n, -1, 2) * attention.unsqueeze(-1)).sum(1)
            subtype = self.accessory(fits).reshape(b, 2, 3).mean(1)
            apical = base[:, :3] + self.refine(subtype)
            apical = apical - apical.amax(1, keepdim=True) + base[:, :3].amax(1, keepdim=True)
            return torch.cat((apical, base[:, 3:]), dim=1)

    model = EchoNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        tw = model.temporal.weight
        tw.zero_()
        tw[0].fill_(1/8)
        for k in range(4):
            for t in range(2):
                i = 2*k + t
                tw[1+2*k, i, 0, 0] += .5
                tw[1+2*k, (i+4) % 8, 0, 0] -= .5
            tw[2+2*k].copy_(-tw[1+2*k])
        model.combine.weight[0, 0].fill_(.83)
        model.combine.weight[0, 1].fill_(.17)

        d = torch.arange(-2, 3, dtype=torch.float32)
        ey, ex = torch.meshgrid(d, d, indexing="ij")
        env = torch.exp(-(ex.square()+ey.square())/2.5)
        ow = model.orientation.weight
        ow.zero_()
        for j in range(4):
            a = j*math.pi/4
            f = env*(math.cos(a)*ex + math.sin(a)*ey)
            f = f/f.clamp_min(0).sum()
            model.edges.weight[2*j, 0].copy_(f)
            model.edges.weight[2*j+1, 0].copy_(-f)
            ow[j % 2, 2*j:2*j+2, 0, 0].fill_(2.1 if j < 2 else -2.1)

        q = (torch.arange(64, dtype=torch.float32)+.5)/64
        y, x = torch.meshgrid(q, q, indexing="ij")

        def unit(a):
            return a/a.sum().clamp_min(1e-12)

        def contrast(a, b):
            return unit(a)-unit(b)

        def axes(cx, cy, rx, ry, deg):
            a = math.radians(deg)
            c, s = math.cos(a), math.sin(a)
            return (((x-cx)*c+(y-cy)*s)/rx, ((y-cy)*c-(x-cx)*s)/ry)

        def blob(cx, cy, rx, ry, deg=0):
            u, v = axes(cx, cy, rx, ry, deg)
            return unit(torch.exp(-.5*(u.square()+v.square())))

        def chamber(cx, cy, rx, ry, deg=0, taper=0., face="all"):
            u, v = axes(cx, cy, rx, ry, deg)
            u = u/(1+taper*torch.tanh(1.6*v))
            r = (u.abs().pow(2.2)+v.abs().pow(2.2)).pow(1/2.2)
            wall = torch.exp(-.5*((r-1.055)/.205).square())
            lumen = torch.sigmoid(10*(.77-r))
            if face == "sides":
                wall = wall*(.16+.84*u.abs().clamp(max=1))
            elif face == "top":
                wall = wall*torch.sigmoid(-6*(v+.28))
                lumen = lumen*torch.sigmoid(-4*v)
            elif face == "bottom":
                wall = wall*torch.sigmoid(6*(v-.28))
                lumen = lumen*torch.sigmoid(4*v)
            elif face == "lateral":
                wall = wall*torch.sigmoid(7*(u.abs()-.55))
            return contrast(wall, lumen)

        def tube(cx, cy, length, radius, deg):
            u, v = axes(cx, cy, length, radius, deg)
            along = torch.exp(-.85*u.pow(4))
            wall = along*torch.exp(-.5*((v.abs()-1.04)/.24).square())
            lumen = along*torch.exp(-.5*(v/.55).pow(4))
            return contrast(wall, lumen)

        def anatomy(label, k):
            w = (1., .83, 1.14)[k]
            h = (1., 1.06, .89)[k]
            aw = (1., 1.12, .94)[k]
            by = (.716, .728, .680)[k]

            if label == 0:
                a = (3, -4, 8)[k]
                ax = (.486, .524, .451)[k]
                lv = chamber(.500, .430, .120*w, .202*h, a, .17, "sides")
                cap = chamber(.500, .430, .120*w, .202*h, a, .17, "top")
                la = chamber(ax, by, .110*aw, .100*aw, -4)
                fl = blob(.500-.152*w, .485, .032, .082, a)
                fr = blob(.500+.152*w, .485, .032, .082, a)
                mid = blob(.500, .445, .054*w, .080, a)
                flank = contrast(fl+fr, mid)
                tissue = contrast(fl+fr+.48*blob(ax-.135*aw, by, .025, .064)
                                  +.48*blob(ax+.135*aw, by, .025, .064),
                                  mid+blob(ax, by, .060*aw, .056))
                motion = contrast(blob(.500, .566, .077, .068, a),
                                  blob(.504, .342, .061, .056)
                                  + blob(ax, by+.019, .065, .049))
                return [lv, cap, la, flank], tissue, motion

            if label == 1:
                ax = (.561, .589, .547)[k]
                ox = (.389, .414, .367)[k]
                oy = (.655, .694, .626)[k]
                oa = (-54, -74, -40)[k]
                a = (-7, -12, 2)[k]
                lv = chamber(.519, .423, .108*w, .200*h, a, .14, "sides")
                la = chamber(ax, by, .107*aw, .100, 8)
                ao = tube(ox, oy, (.125, .128, .105)[k],
                          (.047, .041, .054)[k], oa)
                rv = chamber(.354, .456, .062*w, .095*h, 15, .20, "sides")
                curtain = blob((ox+ax)/2, (oy+by)/2, .021, .068, oa+90)
                tissue = contrast(
                    curtain+.7*blob(.524+.130*w, .473, .027, .093, a)
                    +.5*blob(ox-.057, oy-.017, .023, .059, oa+90),
                    .95*blob(ox, oy, .074, .024, oa)
                    +.72*blob(ax, by, .059, .059)
                    +.66*blob(.519, .434, .057, .080, a))
                motion = contrast(blob(.544, .560, .073, .061)
                                  +.65*blob(ox+.022, oy-.025, .048, .053),
                                  blob(ax, by+.024, .060, .042)
                                  +blob(.514, .341, .058, .051))
                return [lv, la, ao, rv], tissue, motion

            if label == 2:
                dt = (0, -.014, .015)[k]
                lx, rx = .590+dt, .396-dt
                lv = chamber(lx, .431, .105*w, .199*h, -10, .15, "sides")
                rv = chamber(rx, .465, .096*w, .151*h, 12, .32, "sides")
                la = chamber(lx+.027, by, .103*aw, .100*aw, -7)
                ra = chamber(rx-.025, by-.012, .101*aw, .101*aw, 7)
                ventricles = (blob(lx, .448, .057*w, .091, -10)
                              +blob(rx, .476, .056*w, .074, 12))
                atria = (blob(lx+.026, by, .060, .057)
                         +blob(rx-.024, by-.010, .059, .055))
                ias = blob(.492, by-.004, .018, .061)
                septum = blob(.493, .460, .021, .109, -2)
                tissue = contrast(1.2*septum+.8*ias, ventricles+atria)
                motion = contrast(blob(lx+.010, .564, .066, .059)
                                  +.84*blob(rx-.010, .586, .061, .053),
                                  atria+blob(lx-.012, .333, .052, .047))
                return [lv, rv, la, .65*ra+.35*contrast(ias, atria)], tissue, motion

            if label == 3:
                cx, cy = .510, .540
                rx = (.137, .120, .156)[k]
                ry = (.142, .138, .131)[k]
                lat = chamber(cx, cy, rx, ry, 0, 0, "lateral")
                top = chamber(cx, cy, rx, ry, 0, 0, "top")
                bot = chamber(cx, cy, rx, ry, 0, 0, "bottom")
                rv = chamber(cx-.066, cy-ry-.042, .111, .044, -14)
                mv = contrast(blob(cx, cy+.013, .066, .015, -8),
                              blob(cx, cy-.042, .061, .021)
                              +blob(cx, cy+.057, .060, .022))
                muscle = (blob(cx, cy+1.21*ry, .088, .034)
                          +.7*blob(cx-1.17*rx, cy+.018, .035, .074)
                          +.7*blob(cx+1.17*rx, cy+.018, .035, .074))
                tissue = contrast(muscle, blob(cx, cy, .072, .064)
                                  +.60*blob(cx-.063, cy-ry-.043, .073, .030))
                motion = contrast(blob(cx, cy, .105, .098),
                                  blob(cx, cy+1.75*ry, .098, .049)
                                  +blob(cx+1.75*rx, cy, .052, .082))
                return [lat, top, bot, .72*rv+.28*mv], tissue, motion

            a = (-11, -19, -4)[k]
            vy = (.526, .543, .512)[k]
            ox, oy = (.694, .655, .701)[k], (.416, .398, .448)[k]
            ax, ay = (.680, .654, .687)[k], (.622, .598, .658)[k]
            lv = tube(.402, vy, (.194, .220, .168)[k], .092*w, a)
            ao = tube(ox, oy, .120, (.046, .041, .056)[k], (-10, -21, 1)[k])
            la = chamber(ax, ay, .120*aw, .090*aw, -8)
            rv = tube(.418, vy-.168*w, .117, .057, a-2)
            tissue = contrast(blob(.400, vy+.104*w, .127, .025, a)
                              +blob(.408, vy-.104*w, .127, .025, a)
                              +blob((ax+ox)/2, oy+.058, .086, .021, -8),
                              blob(.404, vy, .128, .050, a)
                              +blob(ox, oy, .077, .023, -9)
                              +blob(ax, ay, .065, .046))
            motion = contrast(blob(.524, vy+.004, .075, .064, a)
                              +.6*blob(ox-.037, oy, .054, .039, -8),
                              blob(ax+.020, ay+.020, .069, .046)
                              +blob(.270, vy, .065, .049, a))
            return [lv, ao, la, rv], tissue, motion

        def make_grid(angles, scales, mirrors):
            mats = []
            for mirror in mirrors:
                for deg in angles:
                    a = math.radians(deg)
                    for scale in scales:
                        c, s = math.cos(a)/scale, math.sin(a)/scale
                        mats.append([[mirror*c, mirror*s, 0], [-s, c, 0]])
            return F.affine_grid(torch.tensor(mats, dtype=torch.float32),
                                 (len(mats), 1, 32, 32), align_corners=False)

        def warp(fields, grid):
            stack = torch.stack(fields)[None]
            raw = F.grid_sample(stack.expand(grid.size(0), -1, -1, -1),
                                grid, align_corners=False)
            pos, neg = raw.clamp_min(0), (-raw).clamp_min(0)
            return (pos/pos.sum((-2, -1), keepdim=True).clamp_min(.008)
                    -neg/neg.sum((-2, -1), keepdim=True).clamp_min(.008))

        gains = ((.38, .14, .33, .15), (.38, .24, .29, .09),
                 (.32, .26, .20, .22), (.33, .23, .28, .16),
                 (.42, .22, .25, .11))
        flex = ((0, .04, .52, .06), (0, .48, .46, .46),
                (0, .37, .54, .49), (0, .02, .02, .42),
                (0, .54, .50, .50))
        bias = (-.016, .100, .042, -.058, .059)
        scales = (.74, .94, 1.15, 1.38)
        n = model.poses
        dest = model.parts.weight.view(5, 3, n, 4, 32, 32)
        cb = model.context.weight.view_as(dest)
        wf = model.fixed.weight.view(5, 3, n, 4)
        wm = model.mobile.weight.view_as(wf)
        bs = model.fixed.bias.view(5, 3, n)

        for label in range(5):
            angles = (-32, -16, 0, 16, 32) if label == 4 else (-24, -12, 0, 12, 24)
            grid = make_grid(angles, scales, (1, -1))
            priors = [bias[label] - .006*abs(deg)/angles[-1]
                      - .007*abs(math.log(scale))
                      - (.010 if mirror < 0 and label in (2, 4) else 0)
                      for mirror in (1, -1) for deg in angles for scale in scales]
            g = torch.tensor(gains[label], dtype=torch.float32)
            f = torch.tensor(flex[label], dtype=torch.float32)
            for k in range(3):
                parts, tissue, motion = anatomy(label, k)
                bank = warp(parts+[tissue, motion], grid)
                fields = bank[:, :4]
                dest[label, k].copy_(fields)
                cb[label, k, :, 0].copy_(.115*bank[:, 4])
                cb[label, k, :, 1].copy_(.085*bank[:, 5])

                pad = F.pad(fields, (1, 1, 1, 1), mode="replicate")
                dx = pad[:, :, 1:-1, 2:]-pad[:, :, 1:-1, :-2]
                dy = pad[:, :, 2:, 1:-1]-pad[:, :, :-2, 1:-1]
                mag = (dx.square()+dy.square()).sqrt()
                denom = (mag.clamp_min(1e-8) *
                         mag.sum((-2, -1), keepdim=True).clamp_min(1e-8))
                for j, field in enumerate(((dx.square()-dy.square())/denom,
                                           2*dx*dy/denom), start=2):
                    field = (field*g.view(1, 4, 1, 1)).sum(1, keepdim=True)
                    field = F.avg_pool2d(field, 3, 1, 1)
                    cb[label, k, :, j].copy_(.19*field[:, 0])

                wf[label, k].copy_((g*(1-f)).expand(n, 4))
                wm[label, k].copy_((g*f).expand(n, 4))
                bs[label, k].copy_(torch.tensor(priors, dtype=torch.float32))

        ag = make_grid((-30, -15, 0, 15, 30), (.76, .95, 1.16, 1.38), (1,))
        ab = model.anchorbank.weight.view(4, 20, 9, 32, 32)
        for k in range(4):
            rw = (.112, .098, .125, .110)[k]
            rh = (.197, .218, .165, .184)[k]
            ay = .435 + rh + (.091, .099, .102, .106)[k]
            lv = chamber(.5, .435, rw, rh, 0, .23, "sides")
            apex = chamber(.5, .435, rw, rh, 0, .23, "top")
            la = chamber(.5, ay, 1.01*rw, .102, 0)
            fields = [.51*lv + .15*apex + .34*la]

            for sign in (-1, 1):
                # Relative to the LV, the outflow tract diverges from
                # the inflow axis; the RA is wider and generally deeper.
                oa = sign*(54, 68, 36, 48)[k]
                ox = .5 + sign*(.135, .123, .155, .167)[k]
                oy = ay - (.086, .051, .106, .063)[k]
                radius = (.048, .040, .054, .058)[k]
                ao = tube(ox, oy, .115, radius, oa)
                tx = sign*math.cos(math.radians(oa))
                ty = abs(math.sin(math.radians(oa)))
                distal = tube(ox+.063*tx, oy+.063*ty, .078, radius*1.02, oa)

                rx = .5 + sign*(.195, .176, .218, .239)[k]
                ax = rx + sign*(.052, .038, .057, .043)[k]
                ra = chamber(ax, ay-.015, (.097, .088, .110, .119)[k],
                             .103, -sign*10)
                rv = chamber(rx, .472, (.094, .081, .107, .102)[k],
                             (.158, .161, .135, .150)[k], -sign*17,
                             .36, "sides")
                fields.extend((ao, distal, rv, ra))
            ab[k].copy_(warp(fields, ag))

        model.accessory.weight.copy_(torch.tensor(
            [[-.42, -.48], [.95, -.48], [-.35, .98]], dtype=torch.float32))
        center = torch.tensor([.155, .145], dtype=torch.float32)
        model.accessory.bias.copy_(-(
            torch.tensor([[-.42, -.48], [.95, -.48], [-.35, .98]],
                         dtype=torch.float32) @ center))
        model.refine.weight.copy_(.32*torch.eye(3, dtype=torch.float32))
```

</details>

## Round 5

<details><summary>Prompt</summary>

Results of round 4 (you have 1 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `views`: balanced accuracy 0.440 (chance 0.200), accuracy 0.440
class            recall    clips you assigned to it
A2C               0.733                         121
A3C               0.167                          37
A4C               0.200                          25
PSAX Mitral       0.400                          56
PLAX Standard     0.700                          61
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        44             3             3             8             2
A3C                        36            10             7             5             2
A4C                        28             9            12            10             1
PSAX Mitral                 8            11             3            24            14
PLAX Standard               5             4             0             9            42

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

Round 4 assigned 121 clips to A2C but only 25 to A4C. This revision reduces that A2C preference and tests two more specific distinctions: whether the LV opens into a continuous outflow tract, and whether a candidate second ventricle moves in phase with the LV. These tests refine the apical subtype without changing the best apical score relative to PSAX and PLAX. Their effect on accuracy remains unverified.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_model() -> nn.Module:
    class EchoNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.poses = 40
            self.variants = 3
            self.anchors = 80
            g = 5 * self.variants * self.poses

            self.temporal = nn.Conv2d(8, 9, 1, bias=False)
            self.combine = nn.Conv2d(2, 1, 1, bias=False)
            self.edges = nn.Conv2d(1, 8, 5, padding=2, bias=False)
            self.orientation = nn.Conv2d(8, 2, 1, bias=False)
            self.parts = nn.Conv2d(1, 4*g, 32, stride=2, padding=6,
                                   bias=False)
            self.context = nn.Conv2d(4, g, 32, stride=2, padding=6,
                                     bias=False)
            self.fixed = nn.Conv2d(4*g, g, 1, groups=g)
            self.mobile = nn.Conv2d(4*g, g, 1, groups=g, bias=False)

            self.anchorbank = nn.Conv2d(1, 13*self.anchors, 32, stride=2,
                                        padding=6, bias=False)
            self.pulses = nn.Conv2d(8, 3, 1, bias=False)
            self.dynamic = nn.Conv2d(1, 5*self.anchors, 32, stride=2,
                                     padding=6, bias=False)
            self.phase_mix = nn.Linear(3, 4, bias=False)
            self.side_fit = nn.Linear(12, 2, bias=False)
            self.accessory = nn.Linear(2, 3)

        def forward(self, x):
            b = x.shape[0]
            n = 2*b
            x = F.avg_pool2d(x, 7).reshape(n, 8, 32, 32)
            h = F.relu(self.temporal(x))
            h = torch.cat((h[:, :1], h[:, 1:].mean(1, keepdim=True)), 1)
            h = torch.tanh(.74 * F.instance_norm(h, eps=.00004))
            image = self.combine(h)
            orient = torch.tanh(self.orientation(F.relu(self.edges(h[:, :1]))))
            scene = self.context(torch.cat((image, h[:, 1:], orient), 1))

            p = F.hardtanh(self.parts(image), -.24, .85)
            s = self.fixed(p) + self.mobile(F.max_pool2d(p, 3, 1, 1)) + scene
            s = s.flatten(2).amax(-1).reshape(b, 2, 5, -1)
            base = s.topk(4, dim=-1).values.mean(dim=(1, 3))

            z = self.anchorbank(image).reshape(n, self.anchors, 13, -1)
            attn = F.softmax((28*z[:, :, 0]).flatten(1), dim=1)
            side = z[:, :, 1:].reshape(n, self.anchors, 2, 6, -1)
            side = F.hardtanh(side.transpose(-1, -2), -.35, .85)
            joint = torch.stack((torch.minimum(side[..., 0], side[..., 1]),
                                 torch.minimum(side[..., 3], side[..., 4])), -1)

            d = torch.tanh(.9 * F.instance_norm(self.pulses(x), eps=.00012))
            d = self.dynamic(d.reshape(3*n, 1, 32, 32))
            d = d.reshape(n, 3, self.anchors, 5, -1)
            ao, rv = d[:, :, :, 1:].unflatten(3, (2, 2)).unbind(4)
            lv = d[:, :, :, :1].expand_as(rv)
            phase = self.phase_mix(torch.stack((lv, ao, rv), -1)).abs().mean(1)

            fit = self.side_fit(torch.cat((side, joint, phase), dim=-1)).amax(2)
            fit = (fit.reshape(n, -1, 2) * attn.unsqueeze(-1)).sum(1)
            delta = self.accessory(fit).reshape(b, 2, 3).mean(1)
            apical = base[:, :3] + delta
            apical = apical - apical.amax(1, keepdim=True) + base[:, :3].amax(1, keepdim=True)
            return torch.cat((apical, base[:, 3:]), dim=1)

    model = EchoNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        def tensor(a):
            return torch.tensor(a, dtype=torch.float32)

        tw = model.temporal.weight
        tw.zero_()
        tw[0].fill_(1/8)
        for k in range(4):
            for t in range(2):
                i = 2*k+t
                tw[1+2*k, i, 0, 0] += .5
                tw[1+2*k, (i+4) % 8, 0, 0] -= .5
            tw[2+2*k].copy_(-tw[1+2*k])
        model.combine.weight[0, 0].fill_(.83)
        model.combine.weight[0, 1].fill_(.17)
        model.pulses.weight.zero_()
        for i, (a, b) in enumerate(((0, 4), (2, 6), (0, 6))):
            model.pulses.weight[i, a:a+2].fill_(.5)
            model.pulses.weight[i, b:b+2].fill_(-.5)

        d = torch.arange(-2, 3, dtype=torch.float32)
        ey, ex = torch.meshgrid(d, d, indexing="ij")
        env = torch.exp(-(ex.square()+ey.square())/2.5)
        ow = model.orientation.weight
        ow.zero_()
        for j in range(4):
            a = j*math.pi/4
            f = env*(math.cos(a)*ex + math.sin(a)*ey)
            f = f/f.clamp_min(0).sum()
            model.edges.weight[2*j, 0].copy_(f)
            model.edges.weight[2*j+1, 0].copy_(-f)
            ow[j % 2, 2*j:2*j+2, 0, 0].fill_(2.1 if j < 2 else -2.1)

        q = (torch.arange(64, dtype=torch.float32)+.5)/64
        y, x = torch.meshgrid(q, q, indexing="ij")

        def unit(a):
            return a/a.sum().clamp_min(1e-12)

        def contrast(a, b):
            return unit(a)-unit(b)

        def axes(cx, cy, rx, ry, deg):
            a = math.radians(deg)
            c, s = math.cos(a), math.sin(a)
            return (((x-cx)*c+(y-cy)*s)/rx, ((y-cy)*c-(x-cx)*s)/ry)

        def blob(cx, cy, rx, ry, deg=0):
            u, v = axes(cx, cy, rx, ry, deg)
            return unit(torch.exp(-.5*(u.square()+v.square())))

        def chamber(cx, cy, rx, ry, deg=0, taper=0., face="all"):
            u, v = axes(cx, cy, rx, ry, deg)
            u = u/(1+taper*torch.tanh(1.6*v))
            r = (u.abs().pow(2.2)+v.abs().pow(2.2)).pow(1/2.2)
            wall = torch.exp(-.5*((r-1.055)/.205).square())
            lumen = torch.sigmoid(10*(.77-r))
            if face == "sides":
                wall = wall*(.16+.84*u.abs().clamp(max=1))
            elif face == "top":
                wall = wall*torch.sigmoid(-6*(v+.28))
                lumen = lumen*torch.sigmoid(-4*v)
            elif face == "bottom":
                wall = wall*torch.sigmoid(6*(v-.28))
                lumen = lumen*torch.sigmoid(4*v)
            elif face == "lateral":
                wall = wall*torch.sigmoid(7*(u.abs()-.55))
            return contrast(wall, lumen)

        def tube(cx, cy, length, radius, deg):
            u, v = axes(cx, cy, length, radius, deg)
            along = torch.exp(-.85*u.pow(4))
            wall = along*torch.exp(-.5*((v.abs()-1.04)/.24).square())
            lumen = along*torch.exp(-.5*(v/.55).pow(4))
            return contrast(wall, lumen)

        def anatomy(label, k):
            w = (1., .83, 1.14)[k]
            h = (1., 1.06, .89)[k]
            aw = (1., 1.12, .94)[k]
            by = (.716, .728, .680)[k]

            if label == 0:
                a = (3, -4, 8)[k]
                ax = (.486, .524, .451)[k]
                lv = chamber(.500, .430, .120*w, .202*h, a, .17, "sides")
                cap = chamber(.500, .430, .120*w, .202*h, a, .17, "top")
                la = chamber(ax, by, .110*aw, .100*aw, -4)
                fl = blob(.500-.152*w, .485, .032, .082, a)
                fr = blob(.500+.152*w, .485, .032, .082, a)
                mid = blob(.500, .445, .054*w, .080, a)
                flank = contrast(fl+fr, mid)
                tissue = contrast(fl+fr+.48*blob(ax-.135*aw, by, .025, .064)
                                  +.48*blob(ax+.135*aw, by, .025, .064),
                                  mid+blob(ax, by, .060*aw, .056))
                motion = contrast(blob(.500, .566, .077, .068, a),
                                  blob(.504, .342, .061, .056)
                                  +blob(ax, by+.019, .065, .049))
                return [lv, cap, la, flank], tissue, motion

            if label == 1:
                ax = (.561, .589, .547)[k]
                ox, oy = (.389, .414, .367)[k], (.655, .694, .626)[k]
                oa, a = (-54, -74, -40)[k], (-7, -12, 2)[k]
                lv = chamber(.519, .423, .108*w, .200*h, a, .14, "sides")
                la = chamber(ax, by, .107*aw, .100, 8)
                ao = tube(ox, oy, (.125, .128, .105)[k],
                          (.047, .041, .054)[k], oa)
                rv = chamber(.354, .456, .062*w, .095*h, 15, .20, "sides")
                curtain = blob((ox+ax)/2, (oy+by)/2, .021, .068, oa+90)
                tissue = contrast(
                    curtain+.7*blob(.524+.130*w, .473, .027, .093, a)
                    +.5*blob(ox-.057, oy-.017, .023, .059, oa+90),
                    .95*blob(ox, oy, .074, .024, oa)
                    +.72*blob(ax, by, .059, .059)
                    +.66*blob(.519, .434, .057, .080, a))
                motion = contrast(blob(.544, .560, .073, .061)
                                  +.65*blob(ox+.022, oy-.025, .048, .053),
                                  blob(ax, by+.024, .060, .042)
                                  +blob(.514, .341, .058, .051))
                return [lv, la, ao, rv], tissue, motion

            if label == 2:
                dt = (0, -.014, .015)[k]
                lx, rx = .590+dt, .396-dt
                lv = chamber(lx, .431, .105*w, .199*h, -10, .15, "sides")
                rv = chamber(rx, .465, .096*w, .151*h, 12, .32, "sides")
                la = chamber(lx+.027, by, .103*aw, .100*aw, -7)
                ra = chamber(rx-.025, by-.012, .101*aw, .101*aw, 7)
                ventricles = (blob(lx, .448, .057*w, .091, -10)
                              +blob(rx, .476, .056*w, .074, 12))
                atria = (blob(lx+.026, by, .060, .057)
                         +blob(rx-.024, by-.010, .059, .055))
                ias = blob(.492, by-.004, .018, .061)
                septum = blob(.493, .460, .021, .109, -2)
                tissue = contrast(1.2*septum+.8*ias, ventricles+atria)
                motion = contrast(blob(lx+.010, .564, .066, .059)
                                  +.84*blob(rx-.010, .586, .061, .053),
                                  atria+blob(lx-.012, .333, .052, .047))
                return [lv, rv, la, .65*ra+.35*contrast(ias, atria)], tissue, motion

            if label == 3:
                cx, cy = .510, .540
                rx, ry = (.137, .120, .156)[k], (.142, .138, .131)[k]
                lat = chamber(cx, cy, rx, ry, 0, 0, "lateral")
                top = chamber(cx, cy, rx, ry, 0, 0, "top")
                bot = chamber(cx, cy, rx, ry, 0, 0, "bottom")
                rv = chamber(cx-.066, cy-ry-.042, .111, .044, -14)
                mv = contrast(blob(cx, cy+.013, .066, .015, -8),
                              blob(cx, cy-.042, .061, .021)
                              +blob(cx, cy+.057, .060, .022))
                muscle = (blob(cx, cy+1.21*ry, .088, .034)
                          +.7*blob(cx-1.17*rx, cy+.018, .035, .074)
                          +.7*blob(cx+1.17*rx, cy+.018, .035, .074))
                tissue = contrast(muscle, blob(cx, cy, .072, .064)
                                  +.60*blob(cx-.063, cy-ry-.043, .073, .030))
                motion = contrast(blob(cx, cy, .105, .098),
                                  blob(cx, cy+1.75*ry, .098, .049)
                                  +blob(cx+1.75*rx, cy, .052, .082))
                return [lat, top, bot, .72*rv+.28*mv], tissue, motion

            a = (-11, -19, -4)[k]
            vy = (.526, .543, .512)[k]
            ox, oy = (.694, .655, .701)[k], (.416, .398, .448)[k]
            ax, ay = (.680, .654, .687)[k], (.622, .598, .658)[k]
            lv = tube(.402, vy, (.194, .220, .168)[k], .092*w, a)
            ao = tube(ox, oy, .120, (.046, .041, .056)[k], (-10, -21, 1)[k])
            la = chamber(ax, ay, .120*aw, .090*aw, -8)
            rv = tube(.418, vy-.168*w, .117, .057, a-2)
            tissue = contrast(blob(.400, vy+.104*w, .127, .025, a)
                              +blob(.408, vy-.104*w, .127, .025, a)
                              +blob((ax+ox)/2, oy+.058, .086, .021, -8),
                              blob(.404, vy, .128, .050, a)
                              +blob(ox, oy, .077, .023, -9)
                              +blob(ax, ay, .065, .046))
            motion = contrast(blob(.524, vy+.004, .075, .064, a)
                              +.6*blob(ox-.037, oy, .054, .039, -8),
                              blob(ax+.020, ay+.020, .069, .046)
                              +blob(.270, vy, .065, .049, a))
            return [lv, ao, la, rv], tissue, motion

        def make_grid(angles, scales, mirrors):
            mats = []
            for mirror in mirrors:
                for deg in angles:
                    a = math.radians(deg)
                    for scale in scales:
                        c, s = math.cos(a)/scale, math.sin(a)/scale
                        mats.append([[mirror*c, mirror*s, 0], [-s, c, 0]])
            return F.affine_grid(tensor(mats), (len(mats), 1, 32, 32),
                                 align_corners=False)

        def warp(fields, grid):
            stack = torch.stack(fields)[None].expand(grid.size(0), -1, -1, -1)
            raw = F.grid_sample(stack, grid, align_corners=False)
            pos, neg = raw.clamp_min(0), (-raw).clamp_min(0)
            return (pos/pos.sum((-2, -1), keepdim=True).clamp_min(.008)
                    -neg/neg.sum((-2, -1), keepdim=True).clamp_min(.008))

        gains = ((.38, .14, .33, .15), (.38, .24, .29, .09),
                 (.32, .26, .20, .22), (.33, .23, .28, .16),
                 (.42, .22, .25, .11))
        flex = ((0, .04, .52, .06), (0, .48, .46, .46),
                (0, .37, .54, .49), (0, .02, .02, .42),
                (0, .54, .50, .50))
        bias = (-.016, .100, .042, -.058, .059)
        scales = (.74, .94, 1.15, 1.38)
        n = model.poses
        dest = model.parts.weight.view(5, 3, n, 4, 32, 32)
        cb = model.context.weight.view_as(dest)
        wf = model.fixed.weight.view(5, 3, n, 4)
        wm = model.mobile.weight.view_as(wf)
        bs = model.fixed.bias.view(5, 3, n)

        for label in range(5):
            angles = (-32, -16, 0, 16, 32) if label == 4 else (-24, -12, 0, 12, 24)
            grid = make_grid(angles, scales, (1, -1))
            priors = [bias[label] - .006*abs(deg)/angles[-1]
                      - .007*abs(math.log(scale))
                      - (.010 if mirror < 0 and label in (2, 4) else 0)
                      for mirror in (1, -1) for deg in angles for scale in scales]
            g, f = tensor(gains[label]), tensor(flex[label])
            for k in range(3):
                parts, tissue, motion = anatomy(label, k)
                bank = warp(parts+[tissue, motion], grid)
                fields = bank[:, :4]
                dest[label, k].copy_(fields)
                cb[label, k, :, 0].copy_(.115*bank[:, 4])
                cb[label, k, :, 1].copy_(.085*bank[:, 5])
                pad = F.pad(fields, (1, 1, 1, 1), mode="replicate")
                dx = pad[:, :, 1:-1, 2:]-pad[:, :, 1:-1, :-2]
                dy = pad[:, :, 2:, 1:-1]-pad[:, :, :-2, 1:-1]
                mag = (dx.square()+dy.square()).sqrt()
                denom = (mag.clamp_min(1e-8) *
                         mag.sum((-2, -1), keepdim=True).clamp_min(1e-8))
                for j, field in enumerate(((dx.square()-dy.square())/denom,
                                           2*dx*dy/denom), start=2):
                    field = (field*g.view(1, 4, 1, 1)).sum(1, keepdim=True)
                    field = F.avg_pool2d(field, 3, 1, 1)
                    cb[label, k, :, j].copy_(.19*field[:, 0])
                wf[label, k].copy_((g*(1-f)).expand(n, 4))
                wm[label, k].copy_((g*f).expand(n, 4))
                bs[label, k].copy_(tensor(priors))

        def inner_boundary(cx, cy, rx, ry, deg, taper):
            u, v = axes(cx, cy, rx, ry, deg)
            u = u/(1+taper*torch.tanh(1.6*v))
            r = (u.square()+v.square()).sqrt()
            rim = torch.exp(-.5*((r-.80)/.24).square())
            core = torch.exp(-.5*(r/.38).square())
            return contrast(rim, core)

        ag = make_grid((-30, -15, 0, 15, 30), (.76, .95, 1.16, 1.38), (1,))
        ab = model.anchorbank.weight.view(4, 20, 13, 32, 32)
        db = model.dynamic.weight.view(4, 20, 5, 32, 32)
        for k in range(4):
            rw = (.112, .098, .125, .110)[k]
            rh = (.197, .218, .165, .184)[k]
            ay = .435 + rh + (.091, .099, .102, .106)[k]
            lv = chamber(.5, .435, rw, rh, 0, .23, "sides")
            apex = chamber(.5, .435, rw, rh, 0, .23, "top")
            la = chamber(.5, ay, 1.01*rw, .102)
            fields = [.51*lv + .15*apex + .34*la]
            dynamic = [inner_boundary(.5, .435, rw, rh, 0, .23)]

            for sign in (-1, 1):
                oa = sign*(54, 68, 36, 48)[k]
                ox = .5 + sign*(.135, .123, .155, .167)[k]
                oy = ay - (.086, .051, .106, .063)[k]
                radius = (.048, .040, .054, .058)[k]
                tx = sign*math.cos(math.radians(oa))
                ty = abs(math.sin(math.radians(oa)))
                ao = tube(ox, oy, .115, radius, oa)
                distal = tube(ox+.063*tx, oy+.063*ty, .078, radius*1.02, oa)
                # Proximal passage between basal septum and mitral curtain.
                nx, ny = ox-.085*tx, oy-.085*ty
                neck = contrast(
                    blob(nx-.054*ty, ny+.054*tx, .045, .020, oa)
                    +blob(nx+.054*ty, ny-.054*tx, .045, .020, oa),
                    blob(nx, ny, .062, .025, oa))

                rx = .5 + sign*(.195, .176, .218, .239)[k]
                ax = rx + sign*(.052, .038, .057, .043)[k]
                rrv, hrv = (.094, .081, .107, .102)[k], (.158, .161, .135, .150)[k]
                rv = chamber(rx, .472, rrv, hrv, -sign*17, .36, "sides")
                ra = chamber(ax, ay-.015, (.097, .088, .110, .119)[k],
                             .103, -sign*10)
                septa = contrast(
                    blob((.5+rx)/2, .480, .023, .093, -sign*4)
                    +blob((.5+ax)/2, ay-.017, .023, .060, -sign*8),
                    blob(rx, .481, .054, .082, -sign*17)
                    +blob(ax, ay-.014, .059, .055))
                fields.extend((ao, distal, neck, rv, ra, septa))

                av = contrast(blob(ox, oy, .034, .041, oa),
                              blob(ox+.076*tx, oy+.076*ty, .038, .031, oa))
                dynamic.extend((av, inner_boundary(rx, .472, rrv, hrv, -sign*17, .36)))
            ab[k].copy_(warp(fields, ag))
            db[k].copy_(warp(dynamic, ag))

        model.phase_mix.weight.copy_(tensor([
            [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 0, -1]
        ]))
        # The difference of the last two modulus responses favors motion
        # with the same sign at both ventricular boundaries.
        model.side_fit.weight.copy_(tensor([
            [.39, .21, .24, 0, 0, 0, .16, 0, .15, 0, 0, 0],
            [0, 0, 0, .28, .29, .23, 0, .20, 0, .09, .20, -.20],
        ]))
        w = .26*tensor([[-.42, -.48], [.95, -.48], [-.35, .98]])
        model.accessory.weight.copy_(w)
        model.accessory.bias.copy_(tensor([-.003, .005, .009])
                                   - w @ tensor([.119, .116]))
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.427 (chance 0.200), accuracy 0.427
class            recall    clips you assigned to it
A2C               0.400                          53
A3C               0.267                          64
A4C               0.367                          66
PSAX Mitral       0.400                          56
PLAX Standard     0.700                          61
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        24             9            17             8             2
A3C                        16            16            21             5             2
A4C                         9            18            22            10             1
PSAX Mitral                 4            14             4            24            14
PLAX Standard               0             7             2             9            42
```

</details>

<details><summary>Code written: model.py</summary>

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_model() -> nn.Module:
    class EchoNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.poses = 40
            self.variants = 3
            self.anchors = 80
            g = 5 * self.variants * self.poses

            self.temporal = nn.Conv2d(8, 9, 1, bias=False)
            self.combine = nn.Conv2d(2, 1, 1, bias=False)
            self.edges = nn.Conv2d(1, 8, 5, padding=2, bias=False)
            self.orientation = nn.Conv2d(8, 2, 1, bias=False)
            self.parts = nn.Conv2d(1, 4*g, 32, stride=2, padding=6,
                                   bias=False)
            self.context = nn.Conv2d(4, g, 32, stride=2, padding=6,
                                     bias=False)
            self.fixed = nn.Conv2d(4*g, g, 1, groups=g)
            self.mobile = nn.Conv2d(4*g, g, 1, groups=g, bias=False)

            self.anchorbank = nn.Conv2d(1, 13*self.anchors, 32, stride=2,
                                        padding=6, bias=False)
            self.pulses = nn.Conv2d(8, 3, 1, bias=False)
            self.dynamic = nn.Conv2d(1, 5*self.anchors, 32, stride=2,
                                     padding=6, bias=False)
            self.phase_mix = nn.Linear(3, 4, bias=False)
            self.side_fit = nn.Linear(12, 2, bias=False)
            self.accessory = nn.Linear(2, 3)

        def forward(self, x):
            b = x.shape[0]
            n = 2*b
            x = F.avg_pool2d(x, 7).reshape(n, 8, 32, 32)
            h = F.relu(self.temporal(x))
            h = torch.cat((h[:, :1], h[:, 1:].mean(1, keepdim=True)), 1)
            h = torch.tanh(.74 * F.instance_norm(h, eps=.00004))
            image = self.combine(h)
            orient = torch.tanh(self.orientation(F.relu(self.edges(h[:, :1]))))
            scene = self.context(torch.cat((image, h[:, 1:], orient), 1))

            p = F.hardtanh(self.parts(image), -.24, .85)
            s = self.fixed(p) + self.mobile(F.max_pool2d(p, 3, 1, 1)) + scene
            s = s.flatten(2).amax(-1).reshape(b, 2, 5, -1)
            base = s.topk(4, dim=-1).values.mean(dim=(1, 3))

            z = self.anchorbank(image).reshape(n, self.anchors, 13, -1)
            attn = F.softmax((28*z[:, :, 0]).flatten(1), dim=1)
            side = z[:, :, 1:].reshape(n, self.anchors, 2, 6, -1)
            side = F.hardtanh(side.transpose(-1, -2), -.35, .85)
            joint = torch.stack((torch.minimum(side[..., 0], side[..., 1]),
                                 torch.minimum(side[..., 3], side[..., 4])), -1)

            d = torch.tanh(.9 * F.instance_norm(self.pulses(x), eps=.00012))
            d = self.dynamic(d.reshape(3*n, 1, 32, 32))
            d = d.reshape(n, 3, self.anchors, 5, -1)
            ao, rv = d[:, :, :, 1:].unflatten(3, (2, 2)).unbind(4)
            lv = d[:, :, :, :1].expand_as(rv)
            phase = self.phase_mix(torch.stack((lv, ao, rv), -1)).abs().mean(1)

            fit = self.side_fit(torch.cat((side, joint, phase), dim=-1)).amax(2)
            fit = (fit.reshape(n, -1, 2) * attn.unsqueeze(-1)).sum(1)
            delta = self.accessory(fit).reshape(b, 2, 3).mean(1)
            apical = base[:, :3] + delta
            apical = apical - apical.amax(1, keepdim=True) + base[:, :3].amax(1, keepdim=True)
            return torch.cat((apical, base[:, 3:]), dim=1)

    model = EchoNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        def tensor(a):
            return torch.tensor(a, dtype=torch.float32)

        tw = model.temporal.weight
        tw.zero_()
        tw[0].fill_(1/8)
        for k in range(4):
            for t in range(2):
                i = 2*k+t
                tw[1+2*k, i, 0, 0] += .5
                tw[1+2*k, (i+4) % 8, 0, 0] -= .5
            tw[2+2*k].copy_(-tw[1+2*k])
        model.combine.weight[0, 0].fill_(.83)
        model.combine.weight[0, 1].fill_(.17)
        model.pulses.weight.zero_()
        for i, (a, b) in enumerate(((0, 4), (2, 6), (0, 6))):
            model.pulses.weight[i, a:a+2].fill_(.5)
            model.pulses.weight[i, b:b+2].fill_(-.5)

        d = torch.arange(-2, 3, dtype=torch.float32)
        ey, ex = torch.meshgrid(d, d, indexing="ij")
        env = torch.exp(-(ex.square()+ey.square())/2.5)
        ow = model.orientation.weight
        ow.zero_()
        for j in range(4):
            a = j*math.pi/4
            f = env*(math.cos(a)*ex + math.sin(a)*ey)
            f = f/f.clamp_min(0).sum()
            model.edges.weight[2*j, 0].copy_(f)
            model.edges.weight[2*j+1, 0].copy_(-f)
            ow[j % 2, 2*j:2*j+2, 0, 0].fill_(2.1 if j < 2 else -2.1)

        q = (torch.arange(64, dtype=torch.float32)+.5)/64
        y, x = torch.meshgrid(q, q, indexing="ij")

        def unit(a):
            return a/a.sum().clamp_min(1e-12)

        def contrast(a, b):
            return unit(a)-unit(b)

        def axes(cx, cy, rx, ry, deg):
            a = math.radians(deg)
            c, s = math.cos(a), math.sin(a)
            return (((x-cx)*c+(y-cy)*s)/rx, ((y-cy)*c-(x-cx)*s)/ry)

        def blob(cx, cy, rx, ry, deg=0):
            u, v = axes(cx, cy, rx, ry, deg)
            return unit(torch.exp(-.5*(u.square()+v.square())))

        def chamber(cx, cy, rx, ry, deg=0, taper=0., face="all"):
            u, v = axes(cx, cy, rx, ry, deg)
            u = u/(1+taper*torch.tanh(1.6*v))
            r = (u.abs().pow(2.2)+v.abs().pow(2.2)).pow(1/2.2)
            wall = torch.exp(-.5*((r-1.055)/.205).square())
            lumen = torch.sigmoid(10*(.77-r))
            if face == "sides":
                wall = wall*(.16+.84*u.abs().clamp(max=1))
            elif face == "top":
                wall = wall*torch.sigmoid(-6*(v+.28))
                lumen = lumen*torch.sigmoid(-4*v)
            elif face == "bottom":
                wall = wall*torch.sigmoid(6*(v-.28))
                lumen = lumen*torch.sigmoid(4*v)
            elif face == "lateral":
                wall = wall*torch.sigmoid(7*(u.abs()-.55))
            return contrast(wall, lumen)

        def tube(cx, cy, length, radius, deg):
            u, v = axes(cx, cy, length, radius, deg)
            along = torch.exp(-.85*u.pow(4))
            wall = along*torch.exp(-.5*((v.abs()-1.04)/.24).square())
            lumen = along*torch.exp(-.5*(v/.55).pow(4))
            return contrast(wall, lumen)

        def anatomy(label, k):
            w = (1., .83, 1.14)[k]
            h = (1., 1.06, .89)[k]
            aw = (1., 1.12, .94)[k]
            by = (.716, .728, .680)[k]

            if label == 0:
                a = (3, -4, 8)[k]
                ax = (.486, .524, .451)[k]
                lv = chamber(.500, .430, .120*w, .202*h, a, .17, "sides")
                cap = chamber(.500, .430, .120*w, .202*h, a, .17, "top")
                la = chamber(ax, by, .110*aw, .100*aw, -4)
                fl = blob(.500-.152*w, .485, .032, .082, a)
                fr = blob(.500+.152*w, .485, .032, .082, a)
                mid = blob(.500, .445, .054*w, .080, a)
                flank = contrast(fl+fr, mid)
                tissue = contrast(fl+fr+.48*blob(ax-.135*aw, by, .025, .064)
                                  +.48*blob(ax+.135*aw, by, .025, .064),
                                  mid+blob(ax, by, .060*aw, .056))
                motion = contrast(blob(.500, .566, .077, .068, a),
                                  blob(.504, .342, .061, .056)
                                  +blob(ax, by+.019, .065, .049))
                return [lv, cap, la, flank], tissue, motion

            if label == 1:
                ax = (.561, .589, .547)[k]
                ox, oy = (.389, .414, .367)[k], (.655, .694, .626)[k]
                oa, a = (-54, -74, -40)[k], (-7, -12, 2)[k]
                lv = chamber(.519, .423, .108*w, .200*h, a, .14, "sides")
                la = chamber(ax, by, .107*aw, .100, 8)
                ao = tube(ox, oy, (.125, .128, .105)[k],
                          (.047, .041, .054)[k], oa)
                rv = chamber(.354, .456, .062*w, .095*h, 15, .20, "sides")
                curtain = blob((ox+ax)/2, (oy+by)/2, .021, .068, oa+90)
                tissue = contrast(
                    curtain+.7*blob(.524+.130*w, .473, .027, .093, a)
                    +.5*blob(ox-.057, oy-.017, .023, .059, oa+90),
                    .95*blob(ox, oy, .074, .024, oa)
                    +.72*blob(ax, by, .059, .059)
                    +.66*blob(.519, .434, .057, .080, a))
                motion = contrast(blob(.544, .560, .073, .061)
                                  +.65*blob(ox+.022, oy-.025, .048, .053),
                                  blob(ax, by+.024, .060, .042)
                                  +blob(.514, .341, .058, .051))
                return [lv, la, ao, rv], tissue, motion

            if label == 2:
                dt = (0, -.014, .015)[k]
                lx, rx = .590+dt, .396-dt
                lv = chamber(lx, .431, .105*w, .199*h, -10, .15, "sides")
                rv = chamber(rx, .465, .096*w, .151*h, 12, .32, "sides")
                la = chamber(lx+.027, by, .103*aw, .100*aw, -7)
                ra = chamber(rx-.025, by-.012, .101*aw, .101*aw, 7)
                ventricles = (blob(lx, .448, .057*w, .091, -10)
                              +blob(rx, .476, .056*w, .074, 12))
                atria = (blob(lx+.026, by, .060, .057)
                         +blob(rx-.024, by-.010, .059, .055))
                ias = blob(.492, by-.004, .018, .061)
                septum = blob(.493, .460, .021, .109, -2)
                tissue = contrast(1.2*septum+.8*ias, ventricles+atria)
                motion = contrast(blob(lx+.010, .564, .066, .059)
                                  +.84*blob(rx-.010, .586, .061, .053),
                                  atria+blob(lx-.012, .333, .052, .047))
                return [lv, rv, la, .65*ra+.35*contrast(ias, atria)], tissue, motion

            if label == 3:
                cx, cy = .510, .540
                rx, ry = (.137, .120, .156)[k], (.142, .138, .131)[k]
                lat = chamber(cx, cy, rx, ry, 0, 0, "lateral")
                top = chamber(cx, cy, rx, ry, 0, 0, "top")
                bot = chamber(cx, cy, rx, ry, 0, 0, "bottom")
                rv = chamber(cx-.066, cy-ry-.042, .111, .044, -14)
                mv = contrast(blob(cx, cy+.013, .066, .015, -8),
                              blob(cx, cy-.042, .061, .021)
                              +blob(cx, cy+.057, .060, .022))
                muscle = (blob(cx, cy+1.21*ry, .088, .034)
                          +.7*blob(cx-1.17*rx, cy+.018, .035, .074)
                          +.7*blob(cx+1.17*rx, cy+.018, .035, .074))
                tissue = contrast(muscle, blob(cx, cy, .072, .064)
                                  +.60*blob(cx-.063, cy-ry-.043, .073, .030))
                motion = contrast(blob(cx, cy, .105, .098),
                                  blob(cx, cy+1.75*ry, .098, .049)
                                  +blob(cx+1.75*rx, cy, .052, .082))
                return [lat, top, bot, .72*rv+.28*mv], tissue, motion

            a = (-11, -19, -4)[k]
            vy = (.526, .543, .512)[k]
            ox, oy = (.694, .655, .701)[k], (.416, .398, .448)[k]
            ax, ay = (.680, .654, .687)[k], (.622, .598, .658)[k]
            lv = tube(.402, vy, (.194, .220, .168)[k], .092*w, a)
            ao = tube(ox, oy, .120, (.046, .041, .056)[k], (-10, -21, 1)[k])
            la = chamber(ax, ay, .120*aw, .090*aw, -8)
            rv = tube(.418, vy-.168*w, .117, .057, a-2)
            tissue = contrast(blob(.400, vy+.104*w, .127, .025, a)
                              +blob(.408, vy-.104*w, .127, .025, a)
                              +blob((ax+ox)/2, oy+.058, .086, .021, -8),
                              blob(.404, vy, .128, .050, a)
                              +blob(ox, oy, .077, .023, -9)
                              +blob(ax, ay, .065, .046))
            motion = contrast(blob(.524, vy+.004, .075, .064, a)
                              +.6*blob(ox-.037, oy, .054, .039, -8),
                              blob(ax+.020, ay+.020, .069, .046)
                              +blob(.270, vy, .065, .049, a))
            return [lv, ao, la, rv], tissue, motion

        def make_grid(angles, scales, mirrors):
            mats = []
            for mirror in mirrors:
                for deg in angles:
                    a = math.radians(deg)
                    for scale in scales:
                        c, s = math.cos(a)/scale, math.sin(a)/scale
                        mats.append([[mirror*c, mirror*s, 0], [-s, c, 0]])
            return F.affine_grid(tensor(mats), (len(mats), 1, 32, 32),
                                 align_corners=False)

        def warp(fields, grid):
            stack = torch.stack(fields)[None].expand(grid.size(0), -1, -1, -1)
            raw = F.grid_sample(stack, grid, align_corners=False)
            pos, neg = raw.clamp_min(0), (-raw).clamp_min(0)
            return (pos/pos.sum((-2, -1), keepdim=True).clamp_min(.008)
                    -neg/neg.sum((-2, -1), keepdim=True).clamp_min(.008))

        gains = ((.38, .14, .33, .15), (.38, .24, .29, .09),
                 (.32, .26, .20, .22), (.33, .23, .28, .16),
                 (.42, .22, .25, .11))
        flex = ((0, .04, .52, .06), (0, .48, .46, .46),
                (0, .37, .54, .49), (0, .02, .02, .42),
                (0, .54, .50, .50))
        bias = (-.016, .100, .042, -.058, .059)
        scales = (.74, .94, 1.15, 1.38)
        n = model.poses
        dest = model.parts.weight.view(5, 3, n, 4, 32, 32)
        cb = model.context.weight.view_as(dest)
        wf = model.fixed.weight.view(5, 3, n, 4)
        wm = model.mobile.weight.view_as(wf)
        bs = model.fixed.bias.view(5, 3, n)

        for label in range(5):
            angles = (-32, -16, 0, 16, 32) if label == 4 else (-24, -12, 0, 12, 24)
            grid = make_grid(angles, scales, (1, -1))
            priors = [bias[label] - .006*abs(deg)/angles[-1]
                      - .007*abs(math.log(scale))
                      - (.010 if mirror < 0 and label in (2, 4) else 0)
                      for mirror in (1, -1) for deg in angles for scale in scales]
            g, f = tensor(gains[label]), tensor(flex[label])
            for k in range(3):
                parts, tissue, motion = anatomy(label, k)
                bank = warp(parts+[tissue, motion], grid)
                fields = bank[:, :4]
                dest[label, k].copy_(fields)
                cb[label, k, :, 0].copy_(.115*bank[:, 4])
                cb[label, k, :, 1].copy_(.085*bank[:, 5])
                pad = F.pad(fields, (1, 1, 1, 1), mode="replicate")
                dx = pad[:, :, 1:-1, 2:]-pad[:, :, 1:-1, :-2]
                dy = pad[:, :, 2:, 1:-1]-pad[:, :, :-2, 1:-1]
                mag = (dx.square()+dy.square()).sqrt()
                denom = (mag.clamp_min(1e-8) *
                         mag.sum((-2, -1), keepdim=True).clamp_min(1e-8))
                for j, field in enumerate(((dx.square()-dy.square())/denom,
                                           2*dx*dy/denom), start=2):
                    field = (field*g.view(1, 4, 1, 1)).sum(1, keepdim=True)
                    field = F.avg_pool2d(field, 3, 1, 1)
                    cb[label, k, :, j].copy_(.19*field[:, 0])
                wf[label, k].copy_((g*(1-f)).expand(n, 4))
                wm[label, k].copy_((g*f).expand(n, 4))
                bs[label, k].copy_(tensor(priors))

        def inner_boundary(cx, cy, rx, ry, deg, taper):
            u, v = axes(cx, cy, rx, ry, deg)
            u = u/(1+taper*torch.tanh(1.6*v))
            r = (u.square()+v.square()).sqrt()
            rim = torch.exp(-.5*((r-.80)/.24).square())
            core = torch.exp(-.5*(r/.38).square())
            return contrast(rim, core)

        ag = make_grid((-30, -15, 0, 15, 30), (.76, .95, 1.16, 1.38), (1,))
        ab = model.anchorbank.weight.view(4, 20, 13, 32, 32)
        db = model.dynamic.weight.view(4, 20, 5, 32, 32)
        for k in range(4):
            rw = (.112, .098, .125, .110)[k]
            rh = (.197, .218, .165, .184)[k]
            ay = .435 + rh + (.091, .099, .102, .106)[k]
            lv = chamber(.5, .435, rw, rh, 0, .23, "sides")
            apex = chamber(.5, .435, rw, rh, 0, .23, "top")
            la = chamber(.5, ay, 1.01*rw, .102)
            fields = [.51*lv + .15*apex + .34*la]
            dynamic = [inner_boundary(.5, .435, rw, rh, 0, .23)]

            for sign in (-1, 1):
                oa = sign*(54, 68, 36, 48)[k]
                ox = .5 + sign*(.135, .123, .155, .167)[k]
                oy = ay - (.086, .051, .106, .063)[k]
                radius = (.048, .040, .054, .058)[k]
                tx = sign*math.cos(math.radians(oa))
                ty = abs(math.sin(math.radians(oa)))
                ao = tube(ox, oy, .115, radius, oa)
                distal = tube(ox+.063*tx, oy+.063*ty, .078, radius*1.02, oa)
                # Proximal passage between basal septum and mitral curtain.
                nx, ny = ox-.085*tx, oy-.085*ty
                neck = contrast(
                    blob(nx-.054*ty, ny+.054*tx, .045, .020, oa)
                    +blob(nx+.054*ty, ny-.054*tx, .045, .020, oa),
                    blob(nx, ny, .062, .025, oa))

                rx = .5 + sign*(.195, .176, .218, .239)[k]
                ax = rx + sign*(.052, .038, .057, .043)[k]
                rrv, hrv = (.094, .081, .107, .102)[k], (.158, .161, .135, .150)[k]
                rv = chamber(rx, .472, rrv, hrv, -sign*17, .36, "sides")
                ra = chamber(ax, ay-.015, (.097, .088, .110, .119)[k],
                             .103, -sign*10)
                septa = contrast(
                    blob((.5+rx)/2, .480, .023, .093, -sign*4)
                    +blob((.5+ax)/2, ay-.017, .023, .060, -sign*8),
                    blob(rx, .481, .054, .082, -sign*17)
                    +blob(ax, ay-.014, .059, .055))
                fields.extend((ao, distal, neck, rv, ra, septa))

                av = contrast(blob(ox, oy, .034, .041, oa),
                              blob(ox+.076*tx, oy+.076*ty, .038, .031, oa))
                dynamic.extend((av, inner_boundary(rx, .472, rrv, hrv, -sign*17, .36)))
            ab[k].copy_(warp(fields, ag))
            db[k].copy_(warp(dynamic, ag))

        model.phase_mix.weight.copy_(tensor([
            [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 0, -1]
        ]))
        # The difference of the last two modulus responses favors motion
        # with the same sign at both ventricular boundaries.
        model.side_fit.weight.copy_(tensor([
            [.39, .21, .24, 0, 0, 0, .16, 0, .15, 0, 0, 0],
            [0, 0, 0, .28, .29, .23, 0, .20, 0, .09, .20, -.20],
        ]))
        w = .26*tensor([[-.42, -.48], [.95, -.48], [-.35, .98]])
        model.accessory.weight.copy_(w)
        model.accessory.bias.copy_(tensor([-.003, .005, .009])
                                   - w @ tensor([.119, .116]))
```

</details>
