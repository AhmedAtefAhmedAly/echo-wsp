# Programming · loop_own_views · GPT-6.2-sol

|  |  |
|---|---|
| Experiment | loop_own_views |
| Arm / run | sol_20261128T234804Z_7551eb |
| Writer | GPT-6.2-sol |
| Task | views |

## Test AUROC by round

The round marked * had the best validation AUROC.

| Test set | Round | AUROC |
|---|---|---|
| views_cardiobench | 0 | 0.65 |
| views_cardiobench | 0 | 0.48 |
| views_cardiobench | 1 | 0.66 |
| views_cardiobench | 2 | 0.65 |
| views_cardiobench | 3 * | 0.64 |
| views_cardiobench | 4 | 0.66 |
| views_cardiobench | 5 | 0.64 |
| views_private (5) | 0 | 0.73 |
| views_private (5) | 0 | 0.53 |
| views_private (5) | 1 | 0.78 |
| views_private (5) | 2 | 0.79 |
| views_private (5) | 3 * | 0.80 |
| views_private (5) | 4 | 0.76 |
| views_private (5) | 5 | 0.79 |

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

The network uses fixed convolutional weights that encode approximate chamber layouts and local brightness contrasts. It needs no training or pretrained weights, but its classification accuracy is unknown and it is not validated for clinical use.

```python
import math

import torch
import torch.nn as nn


# Each row specifies one contrast filter in normalized image coordinates:
# (center_x, center_y, width, height, angle_radians, polarity, score_weight).
# Positive polarity detects a bright center; negative detects a dark center.
# The five groups follow the required class order.
_LANDMARKS = (
    # 0: A2C — LV and LA along one axis, with two LV walls.
    (
        ( 0.00, -0.22, 0.12, 0.22,  0.05, -1, 2.8),
        ( 0.02,  0.36, 0.12, 0.11,  0.00, -1, 1.7),
        (-0.21, -0.23, 0.04, 0.16, -0.17, +1, 1.1),
        ( 0.21, -0.23, 0.04, 0.16,  0.17, +1, 1.1),
        ( 0.01,  0.12, 0.11, 0.04,  0.00, +1, 0.7),
    ),
    # 1: A3C — LV and LA with a lateral LV outflow tract and aortic root.
    (
        (-0.13, -0.22, 0.12, 0.20,  0.10, -1, 2.2),
        ( 0.01,  0.36, 0.12, 0.10,  0.00, -1, 1.4),
        ( 0.15, -0.03, 0.14, 0.06,  0.48, -1, 1.8),
        ( 0.35,  0.10, 0.08, 0.06,  0.48, -1, 1.0),
        ( 0.24,  0.20, 0.13, 0.04,  0.48, +1, 1.0),
    ),
    # 2: A4C — two ventricles, two atria, and the ventricular septum.
    (
        ( 0.18, -0.22, 0.11, 0.20, -0.14, -1, 1.9),
        (-0.23, -0.19, 0.10, 0.15,  0.25, -1, 1.7),
        ( 0.24,  0.35, 0.10, 0.11,  0.00, -1, 1.3),
        (-0.24,  0.32, 0.10, 0.11,  0.00, -1, 1.3),
        (-0.02, -0.18, 0.04, 0.17, -0.06, +1, 1.2),
    ),
    # 3: PSAX Mitral — short-axis LV cavity and central leaflet echoes.
    (
        ( 0.00,  0.02, 0.17, 0.16,  0.00, -1, 2.9),
        ( 0.00,  0.01, 0.11, 0.035, 0.00, +1, 1.3),
        (-0.29,  0.02, 0.045, 0.10, 0.00, +1, 0.9),
        ( 0.29,  0.02, 0.045, 0.10, 0.00, +1, 0.9),
        ( 0.00,  0.31, 0.11, 0.045, 0.00, +1, 0.8),
    ),
    # 4: PLAX Standard — oblique LV, shallow RV, aortic root, and LA.
    (
        (-0.20, -0.02, 0.22, 0.10,  0.32, -1, 2.6),
        ( 0.31, -0.02, 0.11, 0.06,  0.30, -1, 1.3),
        ( 0.29,  0.28, 0.11, 0.09,  0.10, -1, 1.4),
        (-0.19, -0.31, 0.16, 0.06,  0.26, -1, 0.8),
        (-0.10, -0.19, 0.20, 0.04,  0.32, +1, 1.3),
    ),
)

_VARIANTS = tuple(
    (scale, mirror, math.cos(tilt), math.sin(tilt))
    for scale in (0.85, 1.0, 1.15)
    for mirror in (1.0, -1.0)
    for tilt in (-0.18, 0.0, 0.18)
)
_N_VARIANTS = len(_VARIANTS)
_N_PARTS = len(_LANDMARKS[0])
_KERNEL = 24


class _EchoViewNet(nn.Module):
    def __init__(self):
        super().__init__()
        n_templates = 5 * _N_VARIANTS
        # (B, 1, 16, 224, 224) -> (B, 1, 4, 28, 28).
        self.pool = nn.AvgPool3d(kernel_size=(4, 8, 8))
        self.parts = nn.Conv3d(
            1, n_templates * _N_PARTS, (1, _KERNEL, _KERNEL),
            bias=False, dtype=torch.float32,
        )
        self.activation = nn.Tanh()
        self.combine = nn.Conv3d(
            n_templates * _N_PARTS, n_templates, 1,
            groups=n_templates, bias=False, dtype=torch.float32,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.pool(x.unsqueeze(1))
        z = self.combine(self.activation(self.parts(z)))
        # Axes: batch, class, variant, time, vertical offset, horizontal offset.
        z = z.unflatten(1, (5, _N_VARIANTS))
        # Average temporal evidence before selecting a pose shared by the clip.
        return z.mean(dim=3).amax(dim=(2, 3, 4)).float()


def build_model() -> nn.Module:
    """Construct the network. Call set_weights before inference."""
    return _EchoViewNet()


def set_weights(model: nn.Module) -> None:
    """Overwrite every trainable tensor with deterministic analytic weights."""
    with torch.no_grad():
        device = model.parts.weight.device
        landmarks = torch.tensor(_LANDMARKS, device=device, dtype=torch.float32)
        variants = torch.tensor(_VARIANTS, device=device, dtype=torch.float32)

        axis = (torch.arange(_KERNEL, device=device, dtype=torch.float32)
                - (_KERNEL - 1) / 2) * (2.0 / 28.0)
        y, x = torch.meshgrid(axis, axis, indexing="ij")

        scale, mirror, c, s = (v[:, None, None] for v in variants.unbind(-1))
        # Inverse pose transforms, broadcast across classes and landmarks.
        u = ((c * x + s * y) * mirror / scale)[None, :, None]
        v = ((-s * x + c * y) / scale)[None, :, None]

        cx, cy, sx, sy, angle, polarity, _ = (
            p[:, None, :, None, None] for p in landmarks.unbind(-1)
        )
        dx, dy = u - cx, v - cy
        c, s = angle.cos(), angle.sin()
        rx = (c * dx + s * dy) / sx
        ry = (-s * dx + c * dy) / sy
        r2 = rx.square() + ry.square()

        center = torch.exp(-0.5 * r2)
        ring = torch.exp(-0.5 * ((r2.sqrt() - 1.8) / 0.48).square())
        center = center / center.sum(dim=(-2, -1), keepdim=True)
        ring = ring / ring.sum(dim=(-2, -1), keepdim=True)
        # Zero-sum kernels respond to local contrast, not uniform gain offsets.
        kernels = 10.0 * polarity * (center - ring)
        model.parts.weight.copy_(kernels.reshape_as(model.parts.weight))

        scores = landmarks[..., -1]
        scores = scores / scores.sum(dim=-1, keepdim=True)
        scores = scores[:, None, :].expand(-1, _N_VARIANTS, -1)
        model.combine.weight.copy_(scores.reshape_as(model.combine.weight))
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.403 (chance 0.200), accuracy 0.403
class            recall    clips you assigned to it
A2C               0.600                          94
A3C               0.200                          37
A4C               0.450                          74
PSAX Mitral       0.433                          61
PLAX Standard     0.333                          34
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        36             2            19             2             1
A3C                        31            12             8             7             2
A4C                        18             7            27             6             2
PSAX Mitral                 3             5            17            26             9
PLAX Standard               6            11             3            20            20
```

</details>

<details><summary>Code written: model.py</summary>

```python
import math

import torch
import torch.nn as nn


# Each row specifies one contrast filter in normalized image coordinates:
# (center_x, center_y, width, height, angle_radians, polarity, score_weight).
# Positive polarity detects a bright center; negative detects a dark center.
# The five groups follow the required class order.
_LANDMARKS = (
    # 0: A2C — LV and LA along one axis, with two LV walls.
    (
        ( 0.00, -0.22, 0.12, 0.22,  0.05, -1, 2.8),
        ( 0.02,  0.36, 0.12, 0.11,  0.00, -1, 1.7),
        (-0.21, -0.23, 0.04, 0.16, -0.17, +1, 1.1),
        ( 0.21, -0.23, 0.04, 0.16,  0.17, +1, 1.1),
        ( 0.01,  0.12, 0.11, 0.04,  0.00, +1, 0.7),
    ),
    # 1: A3C — LV and LA with a lateral LV outflow tract and aortic root.
    (
        (-0.13, -0.22, 0.12, 0.20,  0.10, -1, 2.2),
        ( 0.01,  0.36, 0.12, 0.10,  0.00, -1, 1.4),
        ( 0.15, -0.03, 0.14, 0.06,  0.48, -1, 1.8),
        ( 0.35,  0.10, 0.08, 0.06,  0.48, -1, 1.0),
        ( 0.24,  0.20, 0.13, 0.04,  0.48, +1, 1.0),
    ),
    # 2: A4C — two ventricles, two atria, and the ventricular septum.
    (
        ( 0.18, -0.22, 0.11, 0.20, -0.14, -1, 1.9),
        (-0.23, -0.19, 0.10, 0.15,  0.25, -1, 1.7),
        ( 0.24,  0.35, 0.10, 0.11,  0.00, -1, 1.3),
        (-0.24,  0.32, 0.10, 0.11,  0.00, -1, 1.3),
        (-0.02, -0.18, 0.04, 0.17, -0.06, +1, 1.2),
    ),
    # 3: PSAX Mitral — short-axis LV cavity and central leaflet echoes.
    (
        ( 0.00,  0.02, 0.17, 0.16,  0.00, -1, 2.9),
        ( 0.00,  0.01, 0.11, 0.035, 0.00, +1, 1.3),
        (-0.29,  0.02, 0.045, 0.10, 0.00, +1, 0.9),
        ( 0.29,  0.02, 0.045, 0.10, 0.00, +1, 0.9),
        ( 0.00,  0.31, 0.11, 0.045, 0.00, +1, 0.8),
    ),
    # 4: PLAX Standard — oblique LV, shallow RV, aortic root, and LA.
    (
        (-0.20, -0.02, 0.22, 0.10,  0.32, -1, 2.6),
        ( 0.31, -0.02, 0.11, 0.06,  0.30, -1, 1.3),
        ( 0.29,  0.28, 0.11, 0.09,  0.10, -1, 1.4),
        (-0.19, -0.31, 0.16, 0.06,  0.26, -1, 0.8),
        (-0.10, -0.19, 0.20, 0.04,  0.32, +1, 1.3),
    ),
)

_VARIANTS = tuple(
    (scale, mirror, math.cos(tilt), math.sin(tilt))
    for scale in (0.85, 1.0, 1.15)
    for mirror in (1.0, -1.0)
    for tilt in (-0.18, 0.0, 0.18)
)
_N_VARIANTS = len(_VARIANTS)
_N_PARTS = len(_LANDMARKS[0])
_KERNEL = 24


class _EchoViewNet(nn.Module):
    def __init__(self):
        super().__init__()
        n_templates = 5 * _N_VARIANTS
        # (B, 1, 16, 224, 224) -> (B, 1, 4, 28, 28).
        self.pool = nn.AvgPool3d(kernel_size=(4, 8, 8))
        self.parts = nn.Conv3d(
            1, n_templates * _N_PARTS, (1, _KERNEL, _KERNEL),
            bias=False, dtype=torch.float32,
        )
        self.activation = nn.Tanh()
        self.combine = nn.Conv3d(
            n_templates * _N_PARTS, n_templates, 1,
            groups=n_templates, bias=False, dtype=torch.float32,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.pool(x.unsqueeze(1))
        z = self.combine(self.activation(self.parts(z)))
        # Axes: batch, class, variant, time, vertical offset, horizontal offset.
        z = z.unflatten(1, (5, _N_VARIANTS))
        # Average temporal evidence before selecting a pose shared by the clip.
        return z.mean(dim=3).amax(dim=(2, 3, 4)).float()


def build_model() -> nn.Module:
    """Construct the network. Call set_weights before inference."""
    return _EchoViewNet()


def set_weights(model: nn.Module) -> None:
    """Overwrite every trainable tensor with deterministic analytic weights."""
    with torch.no_grad():
        device = model.parts.weight.device
        landmarks = torch.tensor(_LANDMARKS, device=device, dtype=torch.float32)
        variants = torch.tensor(_VARIANTS, device=device, dtype=torch.float32)

        axis = (torch.arange(_KERNEL, device=device, dtype=torch.float32)
                - (_KERNEL - 1) / 2) * (2.0 / 28.0)
        y, x = torch.meshgrid(axis, axis, indexing="ij")

        scale, mirror, c, s = (v[:, None, None] for v in variants.unbind(-1))
        # Inverse pose transforms, broadcast across classes and landmarks.
        u = ((c * x + s * y) * mirror / scale)[None, :, None]
        v = ((-s * x + c * y) / scale)[None, :, None]

        cx, cy, sx, sy, angle, polarity, _ = (
            p[:, None, :, None, None] for p in landmarks.unbind(-1)
        )
        dx, dy = u - cx, v - cy
        c, s = angle.cos(), angle.sin()
        rx = (c * dx + s * dy) / sx
        ry = (-s * dx + c * dy) / sy
        r2 = rx.square() + ry.square()

        center = torch.exp(-0.5 * r2)
        ring = torch.exp(-0.5 * ((r2.sqrt() - 1.8) / 0.48).square())
        center = center / center.sum(dim=(-2, -1), keepdim=True)
        ring = ring / ring.sum(dim=(-2, -1), keepdim=True)
        # Zero-sum kernels respond to local contrast, not uniform gain offsets.
        kernels = 10.0 * polarity * (center - ring)
        model.parts.weight.copy_(kernels.reshape_as(model.parts.weight))

        scores = landmarks[..., -1]
        scores = scores / scores.sum(dim=-1, keepdim=True)
        scores = scores[:, None, :].expand(-1, _N_VARIANTS, -1)
        model.combine.weight.copy_(scores.reshape_as(model.combine.weight))
```

</details>

## Round 1

<details><summary>Prompt</summary>

Results of round 0 (you have 5 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `views`: balanced accuracy 0.403 (chance 0.200), accuracy 0.403
class            recall    clips you assigned to it
A2C               0.600                          94
A3C               0.200                          37
A4C               0.450                          74
PSAX Mitral       0.433                          61
PLAX Standard     0.333                          34
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        36             2            19             2             1
A3C                        31            12             8             7             2
A4C                        18             7            27             6             2
PSAX Mitral                 3             5            17            26             9
PLAX Standard               6            11             3            20            20

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

I kept the original template bank and added a second that emphasizes the aortic outflow tract in A3C, the elongated ventricular cavity in PLAX, and the surrounding wall in PSAX. Small fixed logit offsets address the overprediction of A2C and underprediction of A3C and PLAX. The revised weights are analytic and untrained; their accuracy has not been measured.

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# Landmark rows are (x, y, sigma_x, sigma_y, angle, polarity, weight).
# Coordinates are relative to the image center; y increases downward.
# Positive polarity detects a bright center; negative detects a dark center.
_BASE = (
    (  # A2C
        ( 0.00, -0.22, 0.12, 0.22,  0.05, -1, 2.8),
        ( 0.02,  0.36, 0.12, 0.11,  0.00, -1, 1.7),
        (-0.21, -0.23, 0.04, 0.16, -0.17, +1, 1.1),
        ( 0.21, -0.23, 0.04, 0.16,  0.17, +1, 1.1),
        ( 0.01,  0.12, 0.11, 0.04,  0.00, +1, 0.7),
    ),
    (  # A3C
        (-0.13, -0.22, 0.12, 0.20,  0.10, -1, 2.2),
        ( 0.01,  0.36, 0.12, 0.10,  0.00, -1, 1.4),
        ( 0.15, -0.03, 0.14, 0.06,  0.48, -1, 1.8),
        ( 0.35,  0.10, 0.08, 0.06,  0.48, -1, 1.0),
        ( 0.24,  0.20, 0.13, 0.04,  0.48, +1, 1.0),
    ),
    (  # A4C
        ( 0.18, -0.22, 0.11, 0.20, -0.14, -1, 1.9),
        (-0.23, -0.19, 0.10, 0.15,  0.25, -1, 1.7),
        ( 0.24,  0.35, 0.10, 0.11,  0.00, -1, 1.3),
        (-0.24,  0.32, 0.10, 0.11,  0.00, -1, 1.3),
        (-0.02, -0.18, 0.04, 0.17, -0.06, +1, 1.2),
    ),
    (  # PSAX Mitral
        ( 0.00,  0.02, 0.17, 0.16,  0.00, -1, 2.9),
        ( 0.00,  0.01, 0.11, 0.035, 0.00, +1, 1.3),
        (-0.29,  0.02, 0.045, 0.10, 0.00, +1, 0.9),
        ( 0.29,  0.02, 0.045, 0.10, 0.00, +1, 0.9),
        ( 0.00,  0.31, 0.11, 0.045, 0.00, +1, 0.8),
    ),
    (  # PLAX Standard
        (-0.20, -0.02, 0.22, 0.10,  0.32, -1, 2.6),
        ( 0.31, -0.02, 0.11, 0.06,  0.30, -1, 1.3),
        ( 0.29,  0.28, 0.11, 0.09,  0.10, -1, 1.4),
        (-0.19, -0.31, 0.16, 0.06,  0.26, -1, 0.8),
        (-0.10, -0.19, 0.20, 0.04,  0.32, +1, 1.3),
    ),
)

# In each template, the first four filters score the cavity/valve layout;
# the remaining four score its walls and interfaces.
_STRUCTURE = (
    (  # A2C: one long ventricular cavity and an atrium on the same axis.
        (-0.01, -0.25, 0.115, 0.215,  0.05, -1, 2.60),
        ( 0.02,  0.34, 0.130, 0.105,  0.05, -1, 1.75),
        ( 0.00,  0.09, 0.100, 0.045,  0.04, +1, 0.65),
        ( 0.00, -0.04, 0.105, 0.100,  0.04, -1, 0.75),
        (-0.20, -0.23, 0.048, 0.155, -0.16, +1, 1.25),
        ( 0.20, -0.23, 0.048, 0.155,  0.16, +1, 1.25),
        (-0.19,  0.17, 0.055, 0.105,  0.03, +1, 0.65),
        ( 0.20,  0.17, 0.055, 0.105, -0.03, +1, 0.65),
    ),
    (  # A3C: the LVOT extends obliquely beside the mitral inflow axis.
        (-0.14, -0.24, 0.118, 0.200, -0.12, -1, 2.00),
        (-0.04,  0.34, 0.122, 0.105,  0.00, -1, 1.25),
        ( 0.12,  0.02, 0.143, 0.063,  0.72, -1, 1.65),
        ( 0.32,  0.21, 0.103, 0.065,  0.72, -1, 1.25),
        ( 0.31,  0.067, 0.127, 0.047,  0.72, +1, 1.10),
        ( 0.20,  0.225, 0.117, 0.047,  0.72, +1, 1.20),
        (-0.33, -0.20, 0.044, 0.149, -0.16, +1, 0.75),
        ( 0.10, -0.18, 0.041, 0.135, -0.28, +1, 0.75),
    ),
    (  # A4C: two ventricular and two atrial cavities around a septum.
        ( 0.18, -0.24, 0.108, 0.195, -0.16, -1, 1.75),
        (-0.20, -0.17, 0.096, 0.149,  0.29, -1, 1.60),
        ( 0.22,  0.34, 0.105, 0.110,  0.00, -1, 1.20),
        (-0.23,  0.30, 0.105, 0.103,  0.00, -1, 1.20),
        (-0.005, -0.18, 0.042, 0.158, -0.05, +1, 1.70),
        ( 0.005,  0.26, 0.046, 0.115,  0.06, +1, 0.65),
        ( 0.21,  0.095, 0.093, 0.045,  0.03, +1, 0.70),
        (-0.20,  0.075, 0.081, 0.045, -0.06, +1, 0.65),
    ),
    (  # PSAX Mitral: a compact LV cavity with walls on four sides.
        ( 0.00,  0.03, 0.151, 0.144,  0.00, -1, 3.00),
        ( 0.00,  0.01, 0.102, 0.044,  0.00, +1, 0.75),
        (-0.065, 0.123, 0.074, 0.063,  0.20, -1, 0.75),
        ( 0.065, -0.080, 0.072, 0.063, -0.20, -1, 0.75),
        (-0.25,  0.035, 0.054, 0.112, -0.04, +1, 1.10),
        ( 0.25,  0.035, 0.054, 0.112,  0.04, +1, 1.10),
        ( 0.00, -0.202, 0.104, 0.048,  0.00, +1, 1.08),
        ( 0.00,  0.266, 0.115, 0.052,  0.00, +1, 1.15),
    ),
    (  # PLAX: elongated LV, shallow RV, and stacked aorta and LA.
        (-0.19, -0.018, 0.225, 0.095, 0.24, -1, 2.65),
        ( 0.31, -0.035, 0.126, 0.062, 0.18, -1, 1.40),
        ( 0.28,  0.254, 0.122, 0.087, 0.10, -1, 1.45),
        (-0.17, -0.305, 0.159, 0.057, 0.23, -1, 0.65),
        (-0.16, -0.178, 0.185, 0.043, 0.24, +1, 1.38),
        (-0.20,  0.154, 0.188, 0.049, 0.24, +1, 1.42),
        ( 0.29,  0.089, 0.140, 0.044, 0.17, +1, 1.00),
        ( 0.31, -0.151, 0.133, 0.042, 0.18, +1, 0.72),
    ),
)

_KERNEL = 24


def _poses(scales, tilts):
    return tuple(
        (scale, mirror, math.cos(tilt), math.sin(tilt))
        for scale in scales
        for mirror in (1.0, -1.0)
        for tilt in tilts
    )


_BASE_POSES = _poses((0.85, 1.0, 1.15), (-0.18, 0.0, 0.18))
_STRUCTURE_POSES = _poses((0.82, 1.0, 1.20), (-0.29, 0.0, 0.29))


class _TemplateBank(nn.Module):
    def __init__(self, n_parts, n_poses, coupled):
        super().__init__()
        self.n_poses = n_poses
        self.n_templates = 5 * n_poses
        n = self.n_templates
        self.coupled = coupled
        self.parts = nn.Conv3d(
            1, n * n_parts, (1, _KERNEL, _KERNEL),
            bias=False, dtype=torch.float32,
        )
        self.mix = nn.Conv3d(
            n * n_parts, n * (4 if coupled else 1), 1,
            groups=n, bias=False, dtype=torch.float32,
        )
        if coupled:
            self.readout = nn.Conv3d(
                n * 4, n, 1, groups=n, bias=False, dtype=torch.float32,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.mix(torch.tanh(self.parts(x)))
        if self.coupled:
            z = self.readout(F.relu(z))
        # Pool time before pose, so all time blocks support the same layout.
        z = z.unflatten(1, (5, self.n_poses))
        return z.mean(dim=3).amax(dim=(2, 3, 4))


class _EchoViewNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = nn.AvgPool3d(kernel_size=(4, 8, 8))
        self.base = _TemplateBank(5, len(_BASE_POSES), coupled=False)
        self.structure = _TemplateBank(8, len(_STRUCTURE_POSES), coupled=True)
        self.head = nn.Linear(10, 5, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.pool(x.unsqueeze(1))
        logits = self.head(torch.cat((self.base(z), self.structure(z)), dim=1))
        return logits.float()


def build_model() -> nn.Module:
    """Construct the architecture. Call set_weights before inference."""
    return _EchoViewNet()


def _fill_bank(bank, specification, poses, gain):
    device = bank.parts.weight.device
    rows = torch.tensor(specification, device=device, dtype=torch.float32)
    pose = torch.tensor(poses, device=device, dtype=torch.float32)

    axis = (
        torch.arange(_KERNEL, device=device, dtype=torch.float32)
        - (_KERNEL - 1) / 2
    ) * (2.0 / 28.0)
    y, x = torch.meshgrid(axis, axis, indexing="ij")

    scale, mirror, c, s = (p[:, None, None] for p in pose.unbind(-1))
    u = ((c * x + s * y) * mirror / scale)[None, :, None]
    v = ((-s * x + c * y) / scale)[None, :, None]
    cx, cy, sx, sy, angle, sign, _ = (
        p[:, None, :, None, None] for p in rows.unbind(-1)
    )

    dx, dy = u - cx, v - cy
    c, s = angle.cos(), angle.sin()
    r2 = ((c * dx + s * dy) / sx).square()
    r2 = r2 + ((-s * dx + c * dy) / sy).square()
    center = torch.exp(-0.5 * r2)
    surround = torch.exp(-0.5 * ((r2.sqrt() - 1.8) / 0.48).square())
    center = center / center.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
    surround = surround / surround.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
    filters = gain * sign * (center - surround)
    bank.parts.weight.copy_(filters.reshape_as(bank.parts.weight))

    weights = rows[..., -1]
    if not bank.coupled:
        mix = weights / weights.sum(dim=-1, keepdim=True)
        mix = mix[:, None, :].expand(-1, len(poses), -1)
    else:
        interior = weights[:, :4]
        boundary = weights[:, 4:]
        interior = interior / interior.sum(dim=-1, keepdim=True)
        boundary = boundary / boundary.sum(dim=-1, keepdim=True)
        total = torch.cat((0.62 * interior, 0.38 * boundary), dim=-1)
        delta = torch.cat((interior, -boundary), dim=-1)
        mix = torch.stack((total, -total, delta, -delta), dim=1)
        mix = mix[:, None, :, :].expand(-1, len(poses), -1, -1)

        # The ReLU pairs preserve the signed total and penalize disagreement
        # between cavity and wall evidence at the same pose.
        readout = rows.new_tensor((1.0, -1.0, -0.12, -0.12))
        readout = readout.view(1, 4, 1, 1, 1).expand_as(bank.readout.weight)
        bank.readout.weight.copy_(readout)

    bank.mix.weight.copy_(mix.reshape_as(bank.mix.weight))


def set_weights(model: nn.Module) -> None:
    """Set every parameter directly, without data or optimization."""
    with torch.no_grad():
        _fill_bank(model.base, _BASE, _BASE_POSES, gain=10.0)
        _fill_bank(model.structure, _STRUCTURE, _STRUCTURE_POSES, gain=9.0)

        eye = torch.eye(5, device=model.head.weight.device, dtype=torch.float32)
        model.head.weight.copy_(torch.cat((0.60 * eye, 0.40 * eye), dim=1))
        model.head.bias.copy_(
            model.head.bias.new_tensor((-0.025, 0.027, -0.012, -0.006, 0.033))
        )
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.467 (chance 0.200), accuracy 0.467
class            recall    clips you assigned to it
A2C               0.417                          60
A3C               0.400                          67
A4C               0.433                          51
PSAX Mitral       0.500                          63
PLAX Standard     0.583                          59
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        25            13            13             3             6
A3C                        22            24             4             9             1
A4C                        12            14            26             7             1
PSAX Mitral                 0             8             6            30            16
PLAX Standard               1             8             2            14            35
```

</details>

<details><summary>Code written: model.py</summary>

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# Landmark rows are (x, y, sigma_x, sigma_y, angle, polarity, weight).
# Coordinates are relative to the image center; y increases downward.
# Positive polarity detects a bright center; negative detects a dark center.
_BASE = (
    (  # A2C
        ( 0.00, -0.22, 0.12, 0.22,  0.05, -1, 2.8),
        ( 0.02,  0.36, 0.12, 0.11,  0.00, -1, 1.7),
        (-0.21, -0.23, 0.04, 0.16, -0.17, +1, 1.1),
        ( 0.21, -0.23, 0.04, 0.16,  0.17, +1, 1.1),
        ( 0.01,  0.12, 0.11, 0.04,  0.00, +1, 0.7),
    ),
    (  # A3C
        (-0.13, -0.22, 0.12, 0.20,  0.10, -1, 2.2),
        ( 0.01,  0.36, 0.12, 0.10,  0.00, -1, 1.4),
        ( 0.15, -0.03, 0.14, 0.06,  0.48, -1, 1.8),
        ( 0.35,  0.10, 0.08, 0.06,  0.48, -1, 1.0),
        ( 0.24,  0.20, 0.13, 0.04,  0.48, +1, 1.0),
    ),
    (  # A4C
        ( 0.18, -0.22, 0.11, 0.20, -0.14, -1, 1.9),
        (-0.23, -0.19, 0.10, 0.15,  0.25, -1, 1.7),
        ( 0.24,  0.35, 0.10, 0.11,  0.00, -1, 1.3),
        (-0.24,  0.32, 0.10, 0.11,  0.00, -1, 1.3),
        (-0.02, -0.18, 0.04, 0.17, -0.06, +1, 1.2),
    ),
    (  # PSAX Mitral
        ( 0.00,  0.02, 0.17, 0.16,  0.00, -1, 2.9),
        ( 0.00,  0.01, 0.11, 0.035, 0.00, +1, 1.3),
        (-0.29,  0.02, 0.045, 0.10, 0.00, +1, 0.9),
        ( 0.29,  0.02, 0.045, 0.10, 0.00, +1, 0.9),
        ( 0.00,  0.31, 0.11, 0.045, 0.00, +1, 0.8),
    ),
    (  # PLAX Standard
        (-0.20, -0.02, 0.22, 0.10,  0.32, -1, 2.6),
        ( 0.31, -0.02, 0.11, 0.06,  0.30, -1, 1.3),
        ( 0.29,  0.28, 0.11, 0.09,  0.10, -1, 1.4),
        (-0.19, -0.31, 0.16, 0.06,  0.26, -1, 0.8),
        (-0.10, -0.19, 0.20, 0.04,  0.32, +1, 1.3),
    ),
)

# In each template, the first four filters score the cavity/valve layout;
# the remaining four score its walls and interfaces.
_STRUCTURE = (
    (  # A2C: one long ventricular cavity and an atrium on the same axis.
        (-0.01, -0.25, 0.115, 0.215,  0.05, -1, 2.60),
        ( 0.02,  0.34, 0.130, 0.105,  0.05, -1, 1.75),
        ( 0.00,  0.09, 0.100, 0.045,  0.04, +1, 0.65),
        ( 0.00, -0.04, 0.105, 0.100,  0.04, -1, 0.75),
        (-0.20, -0.23, 0.048, 0.155, -0.16, +1, 1.25),
        ( 0.20, -0.23, 0.048, 0.155,  0.16, +1, 1.25),
        (-0.19,  0.17, 0.055, 0.105,  0.03, +1, 0.65),
        ( 0.20,  0.17, 0.055, 0.105, -0.03, +1, 0.65),
    ),
    (  # A3C: the LVOT extends obliquely beside the mitral inflow axis.
        (-0.14, -0.24, 0.118, 0.200, -0.12, -1, 2.00),
        (-0.04,  0.34, 0.122, 0.105,  0.00, -1, 1.25),
        ( 0.12,  0.02, 0.143, 0.063,  0.72, -1, 1.65),
        ( 0.32,  0.21, 0.103, 0.065,  0.72, -1, 1.25),
        ( 0.31,  0.067, 0.127, 0.047,  0.72, +1, 1.10),
        ( 0.20,  0.225, 0.117, 0.047,  0.72, +1, 1.20),
        (-0.33, -0.20, 0.044, 0.149, -0.16, +1, 0.75),
        ( 0.10, -0.18, 0.041, 0.135, -0.28, +1, 0.75),
    ),
    (  # A4C: two ventricular and two atrial cavities around a septum.
        ( 0.18, -0.24, 0.108, 0.195, -0.16, -1, 1.75),
        (-0.20, -0.17, 0.096, 0.149,  0.29, -1, 1.60),
        ( 0.22,  0.34, 0.105, 0.110,  0.00, -1, 1.20),
        (-0.23,  0.30, 0.105, 0.103,  0.00, -1, 1.20),
        (-0.005, -0.18, 0.042, 0.158, -0.05, +1, 1.70),
        ( 0.005,  0.26, 0.046, 0.115,  0.06, +1, 0.65),
        ( 0.21,  0.095, 0.093, 0.045,  0.03, +1, 0.70),
        (-0.20,  0.075, 0.081, 0.045, -0.06, +1, 0.65),
    ),
    (  # PSAX Mitral: a compact LV cavity with walls on four sides.
        ( 0.00,  0.03, 0.151, 0.144,  0.00, -1, 3.00),
        ( 0.00,  0.01, 0.102, 0.044,  0.00, +1, 0.75),
        (-0.065, 0.123, 0.074, 0.063,  0.20, -1, 0.75),
        ( 0.065, -0.080, 0.072, 0.063, -0.20, -1, 0.75),
        (-0.25,  0.035, 0.054, 0.112, -0.04, +1, 1.10),
        ( 0.25,  0.035, 0.054, 0.112,  0.04, +1, 1.10),
        ( 0.00, -0.202, 0.104, 0.048,  0.00, +1, 1.08),
        ( 0.00,  0.266, 0.115, 0.052,  0.00, +1, 1.15),
    ),
    (  # PLAX: elongated LV, shallow RV, and stacked aorta and LA.
        (-0.19, -0.018, 0.225, 0.095, 0.24, -1, 2.65),
        ( 0.31, -0.035, 0.126, 0.062, 0.18, -1, 1.40),
        ( 0.28,  0.254, 0.122, 0.087, 0.10, -1, 1.45),
        (-0.17, -0.305, 0.159, 0.057, 0.23, -1, 0.65),
        (-0.16, -0.178, 0.185, 0.043, 0.24, +1, 1.38),
        (-0.20,  0.154, 0.188, 0.049, 0.24, +1, 1.42),
        ( 0.29,  0.089, 0.140, 0.044, 0.17, +1, 1.00),
        ( 0.31, -0.151, 0.133, 0.042, 0.18, +1, 0.72),
    ),
)

_KERNEL = 24


def _poses(scales, tilts):
    return tuple(
        (scale, mirror, math.cos(tilt), math.sin(tilt))
        for scale in scales
        for mirror in (1.0, -1.0)
        for tilt in tilts
    )


_BASE_POSES = _poses((0.85, 1.0, 1.15), (-0.18, 0.0, 0.18))
_STRUCTURE_POSES = _poses((0.82, 1.0, 1.20), (-0.29, 0.0, 0.29))


class _TemplateBank(nn.Module):
    def __init__(self, n_parts, n_poses, coupled):
        super().__init__()
        self.n_poses = n_poses
        self.n_templates = 5 * n_poses
        n = self.n_templates
        self.coupled = coupled
        self.parts = nn.Conv3d(
            1, n * n_parts, (1, _KERNEL, _KERNEL),
            bias=False, dtype=torch.float32,
        )
        self.mix = nn.Conv3d(
            n * n_parts, n * (4 if coupled else 1), 1,
            groups=n, bias=False, dtype=torch.float32,
        )
        if coupled:
            self.readout = nn.Conv3d(
                n * 4, n, 1, groups=n, bias=False, dtype=torch.float32,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.mix(torch.tanh(self.parts(x)))
        if self.coupled:
            z = self.readout(F.relu(z))
        # Pool time before pose, so all time blocks support the same layout.
        z = z.unflatten(1, (5, self.n_poses))
        return z.mean(dim=3).amax(dim=(2, 3, 4))


class _EchoViewNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = nn.AvgPool3d(kernel_size=(4, 8, 8))
        self.base = _TemplateBank(5, len(_BASE_POSES), coupled=False)
        self.structure = _TemplateBank(8, len(_STRUCTURE_POSES), coupled=True)
        self.head = nn.Linear(10, 5, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.pool(x.unsqueeze(1))
        logits = self.head(torch.cat((self.base(z), self.structure(z)), dim=1))
        return logits.float()


def build_model() -> nn.Module:
    """Construct the architecture. Call set_weights before inference."""
    return _EchoViewNet()


def _fill_bank(bank, specification, poses, gain):
    device = bank.parts.weight.device
    rows = torch.tensor(specification, device=device, dtype=torch.float32)
    pose = torch.tensor(poses, device=device, dtype=torch.float32)

    axis = (
        torch.arange(_KERNEL, device=device, dtype=torch.float32)
        - (_KERNEL - 1) / 2
    ) * (2.0 / 28.0)
    y, x = torch.meshgrid(axis, axis, indexing="ij")

    scale, mirror, c, s = (p[:, None, None] for p in pose.unbind(-1))
    u = ((c * x + s * y) * mirror / scale)[None, :, None]
    v = ((-s * x + c * y) / scale)[None, :, None]
    cx, cy, sx, sy, angle, sign, _ = (
        p[:, None, :, None, None] for p in rows.unbind(-1)
    )

    dx, dy = u - cx, v - cy
    c, s = angle.cos(), angle.sin()
    r2 = ((c * dx + s * dy) / sx).square()
    r2 = r2 + ((-s * dx + c * dy) / sy).square()
    center = torch.exp(-0.5 * r2)
    surround = torch.exp(-0.5 * ((r2.sqrt() - 1.8) / 0.48).square())
    center = center / center.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
    surround = surround / surround.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
    filters = gain * sign * (center - surround)
    bank.parts.weight.copy_(filters.reshape_as(bank.parts.weight))

    weights = rows[..., -1]
    if not bank.coupled:
        mix = weights / weights.sum(dim=-1, keepdim=True)
        mix = mix[:, None, :].expand(-1, len(poses), -1)
    else:
        interior = weights[:, :4]
        boundary = weights[:, 4:]
        interior = interior / interior.sum(dim=-1, keepdim=True)
        boundary = boundary / boundary.sum(dim=-1, keepdim=True)
        total = torch.cat((0.62 * interior, 0.38 * boundary), dim=-1)
        delta = torch.cat((interior, -boundary), dim=-1)
        mix = torch.stack((total, -total, delta, -delta), dim=1)
        mix = mix[:, None, :, :].expand(-1, len(poses), -1, -1)

        # The ReLU pairs preserve the signed total and penalize disagreement
        # between cavity and wall evidence at the same pose.
        readout = rows.new_tensor((1.0, -1.0, -0.12, -0.12))
        readout = readout.view(1, 4, 1, 1, 1).expand_as(bank.readout.weight)
        bank.readout.weight.copy_(readout)

    bank.mix.weight.copy_(mix.reshape_as(bank.mix.weight))


def set_weights(model: nn.Module) -> None:
    """Set every parameter directly, without data or optimization."""
    with torch.no_grad():
        _fill_bank(model.base, _BASE, _BASE_POSES, gain=10.0)
        _fill_bank(model.structure, _STRUCTURE, _STRUCTURE_POSES, gain=9.0)

        eye = torch.eye(5, device=model.head.weight.device, dtype=torch.float32)
        model.head.weight.copy_(torch.cat((0.60 * eye, 0.40 * eye), dim=1))
        model.head.bias.copy_(
            model.head.bias.new_tensor((-0.025, 0.027, -0.012, -0.006, 0.033))
        )
```

</details>

## Round 2

<details><summary>Prompt</summary>

Results of round 1 (you have 4 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `views`: balanced accuracy 0.467 (chance 0.200), accuracy 0.467
class            recall    clips you assigned to it
A2C               0.417                          60
A3C               0.400                          67
A4C               0.433                          51
PSAX Mitral       0.500                          63
PLAX Standard     0.583                          59
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        25            13            13             3             6
A3C                        22            24             4             9             1
A4C                        12            14            26             7             1
PSAX Mitral                 0             8             6            30            16
PLAX Standard               1             8             2            14            35

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

I’d keep the two existing template banks and add a third that tests the anatomy behind the largest confusions: an outflow tract versus a second ventricle in the apical views, and an elongated cavity versus an enclosed short-axis cavity in the parasternal views. The new bank contributes a smaller share of each logit, so it supplements rather than replaces the previous scores.

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# Rows are (x, y, sigma_x, sigma_y, angle, polarity, weight).
# Coordinates are centered on the template; y increases downward.
# Positive polarity detects bright structures, negative detects dark ones.
# Class order: A2C, A3C, A4C, PSAX Mitral, PLAX Standard.
_BASE = (
    (
        ( 0.00, -0.22, 0.12, 0.22,  0.05, -1, 2.8),
        ( 0.02,  0.36, 0.12, 0.11,  0.00, -1, 1.7),
        (-0.21, -0.23, 0.04, 0.16, -0.17,  1, 1.1),
        ( 0.21, -0.23, 0.04, 0.16,  0.17,  1, 1.1),
        ( 0.01,  0.12, 0.11, 0.04,  0.00,  1, 0.7),
    ),
    (
        (-0.13, -0.22, 0.12, 0.20,  0.10, -1, 2.2),
        ( 0.01,  0.36, 0.12, 0.10,  0.00, -1, 1.4),
        ( 0.15, -0.03, 0.14, 0.06,  0.48, -1, 1.8),
        ( 0.35,  0.10, 0.08, 0.06,  0.48, -1, 1.0),
        ( 0.24,  0.20, 0.13, 0.04,  0.48,  1, 1.0),
    ),
    (
        ( 0.18, -0.22, 0.11, 0.20, -0.14, -1, 1.9),
        (-0.23, -0.19, 0.10, 0.15,  0.25, -1, 1.7),
        ( 0.24,  0.35, 0.10, 0.11,  0.00, -1, 1.3),
        (-0.24,  0.32, 0.10, 0.11,  0.00, -1, 1.3),
        (-0.02, -0.18, 0.04, 0.17, -0.06,  1, 1.2),
    ),
    (
        ( 0.00,  0.02, 0.17, 0.16,  0.00, -1, 2.9),
        ( 0.00,  0.01, 0.11, 0.035, 0.00, 1, 1.3),
        (-0.29,  0.02, 0.045, 0.10, 0.00, 1, 0.9),
        ( 0.29,  0.02, 0.045, 0.10, 0.00, 1, 0.9),
        ( 0.00,  0.31, 0.11, 0.045, 0.00, 1, 0.8),
    ),
    (
        (-0.20, -0.02, 0.22, 0.10,  0.32, -1, 2.6),
        ( 0.31, -0.02, 0.11, 0.06,  0.30, -1, 1.3),
        ( 0.29,  0.28, 0.11, 0.09,  0.10, -1, 1.4),
        (-0.19, -0.31, 0.16, 0.06,  0.26, -1, 0.8),
        (-0.10, -0.19, 0.20, 0.04,  0.32,  1, 1.3),
    ),
)

_STRUCTURE = (
    (
        (-0.01, -0.25, 0.115, 0.215,  0.05, -1, 2.60),
        ( 0.02,  0.34, 0.130, 0.105,  0.05, -1, 1.75),
        ( 0.00,  0.09, 0.100, 0.045,  0.04,  1, 0.65),
        ( 0.00, -0.04, 0.105, 0.100,  0.04, -1, 0.75),
        (-0.20, -0.23, 0.048, 0.155, -0.16,  1, 1.25),
        ( 0.20, -0.23, 0.048, 0.155,  0.16,  1, 1.25),
        (-0.19,  0.17, 0.055, 0.105,  0.03,  1, 0.65),
        ( 0.20,  0.17, 0.055, 0.105, -0.03,  1, 0.65),
    ),
    (
        (-0.14, -0.24, 0.118, 0.200, -0.12, -1, 2.00),
        (-0.04,  0.34, 0.122, 0.105,  0.00, -1, 1.25),
        ( 0.12,  0.02, 0.143, 0.063,  0.72, -1, 1.65),
        ( 0.32,  0.21, 0.103, 0.065,  0.72, -1, 1.25),
        ( 0.31,  0.067, 0.127, 0.047, 0.72,  1, 1.10),
        ( 0.20,  0.225, 0.117, 0.047, 0.72,  1, 1.20),
        (-0.33, -0.20, 0.044, 0.149, -0.16,  1, 0.75),
        ( 0.10, -0.18, 0.041, 0.135, -0.28,  1, 0.75),
    ),
    (
        ( 0.18, -0.24, 0.108, 0.195, -0.16, -1, 1.75),
        (-0.20, -0.17, 0.096, 0.149,  0.29, -1, 1.60),
        ( 0.22,  0.34, 0.105, 0.110,  0.00, -1, 1.20),
        (-0.23,  0.30, 0.105, 0.103,  0.00, -1, 1.20),
        (-0.005, -0.18, 0.042, 0.158, -0.05, 1, 1.70),
        ( 0.005,  0.26, 0.046, 0.115, 0.06,  1, 0.65),
        ( 0.21,  0.095, 0.093, 0.045, 0.03,  1, 0.70),
        (-0.20,  0.075, 0.081, 0.045, -0.06, 1, 0.65),
    ),
    (
        ( 0.00,  0.03, 0.151, 0.144,  0.00, -1, 3.00),
        ( 0.00,  0.01, 0.102, 0.044,  0.00,  1, 0.75),
        (-0.065, 0.123, 0.074, 0.063, 0.20, -1, 0.75),
        ( 0.065, -0.080, 0.072, 0.063, -0.20, -1, 0.75),
        (-0.25,  0.035, 0.054, 0.112, -0.04, 1, 1.10),
        ( 0.25,  0.035, 0.054, 0.112, 0.04,  1, 1.10),
        ( 0.00, -0.202, 0.104, 0.048, 0.00,  1, 1.08),
        ( 0.00,  0.266, 0.115, 0.052, 0.00,  1, 1.15),
    ),
    (
        (-0.19, -0.018, 0.225, 0.095, 0.24, -1, 2.65),
        ( 0.31, -0.035, 0.126, 0.062, 0.18, -1, 1.40),
        ( 0.28,  0.254, 0.122, 0.087, 0.10, -1, 1.45),
        (-0.17, -0.305, 0.159, 0.057, 0.23, -1, 0.65),
        (-0.16, -0.178, 0.185, 0.043, 0.24,  1, 1.38),
        (-0.20,  0.154, 0.188, 0.049, 0.24,  1, 1.42),
        ( 0.29,  0.089, 0.140, 0.044, 0.17,  1, 1.00),
        ( 0.31, -0.151, 0.133, 0.042, 0.18,  1, 0.72),
    ),
)

# Geometry rows are grouped 4/3/3: coarse layout, diagnostic cue 1,
# diagnostic cue 2. All three groups are evaluated at the same pose.
_GEOMETRY = (
    (  # A2C: single LV bounded on both sides, with LA on the inflow axis.
        ( 0.00, -0.25, 0.119, 0.211,  0.02, -1, 2.4),
        ( 0.01,  0.34, 0.123, 0.107,  0.00, -1, 1.7),
        ( 0.00, -0.045, 0.104, 0.095, 0.02, -1, 0.8),
        ( 0.00,  0.118, 0.102, 0.041, 0.01,  1, 0.7),
        (-0.189, -0.225, 0.052, 0.154, -0.15, 1, 1.5),
        ( 0.189, -0.225, 0.052, 0.154,  0.15, 1, 1.5),
        ( 0.00, -0.490, 0.092, 0.052,  0.00,  1, 0.5),
        (-0.174, 0.227, 0.052, 0.104, -0.13,  1, 1.0),
        ( 0.179, 0.227, 0.052, 0.104,  0.13,  1, 1.0),
        ( 0.01,  0.318, 0.113, 0.097,  0.00, -1, 0.9),
    ),
    (  # A3C: two basal paths, with a separately bounded oblique LVOT.
        (-0.15, -0.239, 0.118, 0.196, -0.13, -1, 2.1),
        (-0.06,  0.332, 0.121, 0.111, -0.04, -1, 1.5),
        (-0.11,  0.103, 0.081, 0.048, -0.05,  1, 0.7),
        (-0.33, -0.174, 0.051, 0.149, -0.12,  1, 0.8),
        ( 0.134, 0.023, 0.142, 0.064,  0.66, -1, 1.5),
        ( 0.307, 0.157, 0.113, 0.061,  0.66, -1, 1.3),
        ( 0.393, 0.239, 0.078, 0.064,  0.66, -1, 0.6),
        ( 0.281, 0.018, 0.147, 0.044,  0.66,  1, 1.2),
        ( 0.188, 0.177, 0.135, 0.045,  0.66,  1, 1.2),
        ( 0.296, 0.278, 0.098, 0.044,  0.66,  1, 0.6),
    ),
    (  # A4C: bilateral chambers with ventricular and atrial septa.
        ( 0.173, -0.246, 0.106, 0.195, -0.16, -1, 1.6),
        (-0.195, -0.158, 0.098, 0.141,  0.29, -1, 1.5),
        ( 0.216,  0.326, 0.108, 0.108,  0.00, -1, 1.2),
        (-0.214,  0.290, 0.116, 0.107,  0.00, -1, 1.2),
        ( 0.000, -0.176, 0.044, 0.168, -0.05,  1, 1.6),
        (-0.184, -0.156, 0.091, 0.133,  0.27, -1, 1.0),
        ( 0.168, -0.168, 0.095, 0.129, -0.13, -1, 1.0),
        ( 0.005,  0.221, 0.044, 0.119,  0.06,  1, 1.15),
        ( 0.189,  0.102, 0.087, 0.046,  0.04,  1, 0.85),
        (-0.185,  0.072, 0.085, 0.045, -0.06,  1, 0.85),
    ),
    (  # PSAX: compact lumen with wall support along both axes.
        ( 0.000,  0.035, 0.153, 0.141, 0.00, -1, 2.5),
        (-0.073,  0.081, 0.078, 0.070, 0.00, -1, 0.9),
        ( 0.068, -0.058, 0.078, 0.065, 0.00, -1, 0.9),
        ( 0.000,  0.013, 0.090, 0.040, 0.08,  1, 0.6),
        (-0.247,  0.034, 0.049, 0.104, 0.00,  1, 1.3),
        ( 0.247,  0.034, 0.049, 0.104, 0.00,  1, 1.3),
        ( 0.000,  0.069, 0.127, 0.101, 0.00, -1, 0.8),
        ( 0.000, -0.194, 0.092, 0.050, 0.00,  1, 1.3),
        ( 0.000,  0.254, 0.102, 0.053, 0.00,  1, 1.3),
        ( 0.000,  0.020, 0.106, 0.093, 0.00, -1, 0.8),
    ),
    (  # PLAX: continuous long LV and vertically separated aorta and LA.
        (-0.199,  0.020, 0.226, 0.093, -0.13, -1, 2.5),
        ( 0.298, -0.063, 0.120, 0.063,  0.03, -1, 1.4),
        ( 0.284,  0.235, 0.123, 0.094,  0.04, -1, 1.4),
        (-0.150, -0.271, 0.161, 0.066, -0.05, -1, 0.7),
        (-0.221, -0.132, 0.176, 0.048, -0.14,  1, 1.2),
        (-0.187,  0.175, 0.182, 0.050, -0.14,  1, 1.2),
        (-0.257,  0.033, 0.185, 0.082, -0.13, -1, 1.4),
        ( 0.289,  0.071, 0.126, 0.043,  0.03,  1, 1.25),
        ( 0.289, -0.171, 0.126, 0.047,  0.03,  1, 0.9),
        ( 0.285,  0.237, 0.110, 0.089,  0.03, -1, 1.1),
    ),
)

_KERNEL = 24
_N_CLASSES = 5


def _poses(scales, tilts, aspects=(1.0,)):
    return tuple(
        (scale * aspect, scale / aspect, mirror, math.cos(tilt), math.sin(tilt))
        for scale in scales
        for mirror in (1.0, -1.0)
        for tilt in tilts
        for aspect in aspects
    )


_BASE_POSES = _poses((0.85, 1.0, 1.15), (-0.18, 0.0, 0.18))
_STRUCTURE_POSES = _poses((0.82, 1.0, 1.20), (-0.29, 0.0, 0.29))
_GEOMETRY_POSES = _poses((0.82, 1.0, 1.19), (-0.34, 0.0, 0.34), (0.88, 1.0, 1.14))


class _TemplateBank(nn.Module):
    def __init__(self, n_parts, n_poses, mode):
        super().__init__()
        self.n_poses = n_poses
        self.mode = mode
        n = _N_CLASSES * n_poses
        self.parts = nn.Conv3d(
            1, n * n_parts, (1, _KERNEL, _KERNEL),
            bias=False, dtype=torch.float32,
        )
        self.mix = nn.Conv3d(
            n * n_parts, n * (1 if mode == 0 else 4), 1,
            groups=n, bias=False, dtype=torch.float32,
        )
        if mode != 0:
            self.readout = nn.Conv3d(
                n * 4, n, 1, groups=n, bias=False, dtype=torch.float32,
            )
        self.spatial_pool = (
            nn.AvgPool3d((1, 2, 2), stride=1) if mode == 2 else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.mix(torch.tanh(self.parts(x)))
        if self.mode != 0:
            z = self.readout(F.relu(z))
        z = self.spatial_pool(z)
        # Average over time before choosing a common pose and position.
        z = z.unflatten(1, (_N_CLASSES, self.n_poses))
        return z.mean(dim=3).amax(dim=(2, 3, 4))


class _EchoViewNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = nn.AvgPool3d((4, 8, 8))
        self.base = _TemplateBank(5, len(_BASE_POSES), mode=0)
        self.structure = _TemplateBank(8, len(_STRUCTURE_POSES), mode=1)
        self.geometry = _TemplateBank(10, len(_GEOMETRY_POSES), mode=2)
        self.head = nn.Linear(15, 5, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.pool(x.unsqueeze(1))
        features = torch.cat(
            (self.base(z), self.structure(z), self.geometry(z)), dim=1
        )
        return self.head(features).float()


def build_model() -> nn.Module:
    """Construct the architecture. Call set_weights before inference."""
    return _EchoViewNet()


def _unit_sum(x, dim):
    return x / x.sum(dim=dim, keepdim=True).clamp_min(1e-12)


def _fill_bank(bank, specification, poses, gain):
    device = bank.parts.weight.device
    rows = torch.tensor(specification, device=device, dtype=torch.float32)
    pose = torch.tensor(poses, device=device, dtype=torch.float32)

    axis = (
        torch.arange(_KERNEL, device=device, dtype=torch.float32)
        - (_KERNEL - 1) / 2
    ) * (2.0 / 28.0)
    y, x = torch.meshgrid(axis, axis, indexing="ij")

    sx_pose, sy_pose, mirror, c, s = (
        p[:, None, None] for p in pose.unbind(-1)
    )
    u = ((c * x + s * y) * mirror / sx_pose)[None, :, None]
    v = ((-s * x + c * y) / sy_pose)[None, :, None]
    cx, cy, sx, sy, angle, sign, _ = (
        p[:, None, :, None, None] for p in rows.unbind(-1)
    )
    dx, dy = u - cx, v - cy
    c, s = angle.cos(), angle.sin()
    rx = (c * dx + s * dy) / sx
    ry = (-s * dx + c * dy) / sy
    r2 = rx.square() + ry.square()

    center = _unit_sum(torch.exp(-0.5 * r2), (-2, -1))
    ring = torch.exp(-0.5 * ((r2.sqrt() - 1.8) / 0.48).square())
    surround = _unit_sum(ring, (-2, -1))

    if bank.mode == 2:
        # For elongated parts, compare increasingly against flanks across
        # the short axis, not against the expected continuation at the ends.
        short = torch.where(sx >= sy, ry, rx)
        long = torch.where(sx >= sy, rx, ry)
        flanks = torch.exp(
            -0.5 * ((long / 1.10).square() + ((short.abs() - 1.95) / 0.62).square())
        )
        flanks = _unit_sum(flanks, (-2, -1))
        ratio = torch.maximum(sx / sy, sy / sx)
        blend = 0.60 * ((ratio - 1.15) / 1.6).clamp(0.0, 1.0)
        surround = (1.0 - blend) * surround + blend * flanks

    kernels = gain * sign * (center - surround)
    bank.parts.weight.copy_(kernels.reshape_as(bank.parts.weight))

    weights = rows[..., -1]
    if bank.mode == 0:
        mix = _unit_sum(weights, -1)[:, None, :].expand(-1, len(poses), -1)
    elif bank.mode == 1:
        interior = _unit_sum(weights[:, :4], -1)
        boundary = _unit_sum(weights[:, 4:], -1)
        total = torch.cat((0.62 * interior, 0.38 * boundary), dim=-1)
        delta = torch.cat((interior, -boundary), dim=-1)
        mix = torch.stack((total, -total, delta, -delta), dim=1)
        mix = mix[:, None].expand(-1, len(poses), -1, -1)
        readout = (1.0, -1.0, -0.12, -0.12)
    else:
        context = _unit_sum(weights[:, :4], -1)
        cue1 = _unit_sum(weights[:, 4:7], -1)
        cue2 = _unit_sum(weights[:, 7:], -1)
        total = torch.cat((0.40 * context, 0.32 * cue1, 0.28 * cue2), dim=-1)
        missing1 = torch.cat((context, -cue1, torch.zeros_like(cue2)), dim=-1)
        missing2 = torch.cat((context, torch.zeros_like(cue1), -cue2), dim=-1)
        mix = torch.stack((total, -total, missing1, missing2), dim=1)
        mix = mix[:, None].expand(-1, len(poses), -1, -1)
        # Keep the signed score but discount poses where a strong coarse
        # layout is not supported by one or both diagnostic cues.
        readout = (1.0, -1.0, -0.14, -0.14)

    bank.mix.weight.copy_(mix.reshape_as(bank.mix.weight))
    if bank.mode != 0:
        w = rows.new_tensor(readout).view(1, 4, 1, 1, 1)
        bank.readout.weight.copy_(w.expand_as(bank.readout.weight))


def set_weights(model: nn.Module) -> None:
    """Set every parameter analytically, without training or pretrained weights."""
    with torch.no_grad():
        _fill_bank(model.base, _BASE, _BASE_POSES, gain=10.0)
        _fill_bank(model.structure, _STRUCTURE, _STRUCTURE_POSES, gain=9.0)
        _fill_bank(model.geometry, _GEOMETRY, _GEOMETRY_POSES, gain=9.0)

        eye = torch.eye(5, device=model.head.weight.device, dtype=torch.float32)
        model.head.weight.copy_(torch.cat((0.60 * eye, 0.40 * eye, 0.23 * eye), dim=1))
        model.head.bias.copy_(
            model.head.bias.new_tensor((-0.025, 0.027, -0.012, -0.006, 0.033))
        )
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.470 (chance 0.200), accuracy 0.470
class            recall    clips you assigned to it
A2C               0.500                          72
A3C               0.333                          45
A4C               0.417                          51
PSAX Mitral       0.517                          71
PLAX Standard     0.583                          61
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        30             8            13             4             5
A3C                        26            20             3            10             1
A4C                        15            10            25            10             0
PSAX Mitral                 0             2             7            31            20
PLAX Standard               1             5             3            16            35
```

</details>

<details><summary>Code written: model.py</summary>

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# Rows are (x, y, sigma_x, sigma_y, angle, polarity, weight).
# Coordinates are centered on the template; y increases downward.
# Positive polarity detects bright structures, negative detects dark ones.
# Class order: A2C, A3C, A4C, PSAX Mitral, PLAX Standard.
_BASE = (
    (
        ( 0.00, -0.22, 0.12, 0.22,  0.05, -1, 2.8),
        ( 0.02,  0.36, 0.12, 0.11,  0.00, -1, 1.7),
        (-0.21, -0.23, 0.04, 0.16, -0.17,  1, 1.1),
        ( 0.21, -0.23, 0.04, 0.16,  0.17,  1, 1.1),
        ( 0.01,  0.12, 0.11, 0.04,  0.00,  1, 0.7),
    ),
    (
        (-0.13, -0.22, 0.12, 0.20,  0.10, -1, 2.2),
        ( 0.01,  0.36, 0.12, 0.10,  0.00, -1, 1.4),
        ( 0.15, -0.03, 0.14, 0.06,  0.48, -1, 1.8),
        ( 0.35,  0.10, 0.08, 0.06,  0.48, -1, 1.0),
        ( 0.24,  0.20, 0.13, 0.04,  0.48,  1, 1.0),
    ),
    (
        ( 0.18, -0.22, 0.11, 0.20, -0.14, -1, 1.9),
        (-0.23, -0.19, 0.10, 0.15,  0.25, -1, 1.7),
        ( 0.24,  0.35, 0.10, 0.11,  0.00, -1, 1.3),
        (-0.24,  0.32, 0.10, 0.11,  0.00, -1, 1.3),
        (-0.02, -0.18, 0.04, 0.17, -0.06,  1, 1.2),
    ),
    (
        ( 0.00,  0.02, 0.17, 0.16,  0.00, -1, 2.9),
        ( 0.00,  0.01, 0.11, 0.035, 0.00, 1, 1.3),
        (-0.29,  0.02, 0.045, 0.10, 0.00, 1, 0.9),
        ( 0.29,  0.02, 0.045, 0.10, 0.00, 1, 0.9),
        ( 0.00,  0.31, 0.11, 0.045, 0.00, 1, 0.8),
    ),
    (
        (-0.20, -0.02, 0.22, 0.10,  0.32, -1, 2.6),
        ( 0.31, -0.02, 0.11, 0.06,  0.30, -1, 1.3),
        ( 0.29,  0.28, 0.11, 0.09,  0.10, -1, 1.4),
        (-0.19, -0.31, 0.16, 0.06,  0.26, -1, 0.8),
        (-0.10, -0.19, 0.20, 0.04,  0.32,  1, 1.3),
    ),
)

_STRUCTURE = (
    (
        (-0.01, -0.25, 0.115, 0.215,  0.05, -1, 2.60),
        ( 0.02,  0.34, 0.130, 0.105,  0.05, -1, 1.75),
        ( 0.00,  0.09, 0.100, 0.045,  0.04,  1, 0.65),
        ( 0.00, -0.04, 0.105, 0.100,  0.04, -1, 0.75),
        (-0.20, -0.23, 0.048, 0.155, -0.16,  1, 1.25),
        ( 0.20, -0.23, 0.048, 0.155,  0.16,  1, 1.25),
        (-0.19,  0.17, 0.055, 0.105,  0.03,  1, 0.65),
        ( 0.20,  0.17, 0.055, 0.105, -0.03,  1, 0.65),
    ),
    (
        (-0.14, -0.24, 0.118, 0.200, -0.12, -1, 2.00),
        (-0.04,  0.34, 0.122, 0.105,  0.00, -1, 1.25),
        ( 0.12,  0.02, 0.143, 0.063,  0.72, -1, 1.65),
        ( 0.32,  0.21, 0.103, 0.065,  0.72, -1, 1.25),
        ( 0.31,  0.067, 0.127, 0.047, 0.72,  1, 1.10),
        ( 0.20,  0.225, 0.117, 0.047, 0.72,  1, 1.20),
        (-0.33, -0.20, 0.044, 0.149, -0.16,  1, 0.75),
        ( 0.10, -0.18, 0.041, 0.135, -0.28,  1, 0.75),
    ),
    (
        ( 0.18, -0.24, 0.108, 0.195, -0.16, -1, 1.75),
        (-0.20, -0.17, 0.096, 0.149,  0.29, -1, 1.60),
        ( 0.22,  0.34, 0.105, 0.110,  0.00, -1, 1.20),
        (-0.23,  0.30, 0.105, 0.103,  0.00, -1, 1.20),
        (-0.005, -0.18, 0.042, 0.158, -0.05, 1, 1.70),
        ( 0.005,  0.26, 0.046, 0.115, 0.06,  1, 0.65),
        ( 0.21,  0.095, 0.093, 0.045, 0.03,  1, 0.70),
        (-0.20,  0.075, 0.081, 0.045, -0.06, 1, 0.65),
    ),
    (
        ( 0.00,  0.03, 0.151, 0.144,  0.00, -1, 3.00),
        ( 0.00,  0.01, 0.102, 0.044,  0.00,  1, 0.75),
        (-0.065, 0.123, 0.074, 0.063, 0.20, -1, 0.75),
        ( 0.065, -0.080, 0.072, 0.063, -0.20, -1, 0.75),
        (-0.25,  0.035, 0.054, 0.112, -0.04, 1, 1.10),
        ( 0.25,  0.035, 0.054, 0.112, 0.04,  1, 1.10),
        ( 0.00, -0.202, 0.104, 0.048, 0.00,  1, 1.08),
        ( 0.00,  0.266, 0.115, 0.052, 0.00,  1, 1.15),
    ),
    (
        (-0.19, -0.018, 0.225, 0.095, 0.24, -1, 2.65),
        ( 0.31, -0.035, 0.126, 0.062, 0.18, -1, 1.40),
        ( 0.28,  0.254, 0.122, 0.087, 0.10, -1, 1.45),
        (-0.17, -0.305, 0.159, 0.057, 0.23, -1, 0.65),
        (-0.16, -0.178, 0.185, 0.043, 0.24,  1, 1.38),
        (-0.20,  0.154, 0.188, 0.049, 0.24,  1, 1.42),
        ( 0.29,  0.089, 0.140, 0.044, 0.17,  1, 1.00),
        ( 0.31, -0.151, 0.133, 0.042, 0.18,  1, 0.72),
    ),
)

# Geometry rows are grouped 4/3/3: coarse layout, diagnostic cue 1,
# diagnostic cue 2. All three groups are evaluated at the same pose.
_GEOMETRY = (
    (  # A2C: single LV bounded on both sides, with LA on the inflow axis.
        ( 0.00, -0.25, 0.119, 0.211,  0.02, -1, 2.4),
        ( 0.01,  0.34, 0.123, 0.107,  0.00, -1, 1.7),
        ( 0.00, -0.045, 0.104, 0.095, 0.02, -1, 0.8),
        ( 0.00,  0.118, 0.102, 0.041, 0.01,  1, 0.7),
        (-0.189, -0.225, 0.052, 0.154, -0.15, 1, 1.5),
        ( 0.189, -0.225, 0.052, 0.154,  0.15, 1, 1.5),
        ( 0.00, -0.490, 0.092, 0.052,  0.00,  1, 0.5),
        (-0.174, 0.227, 0.052, 0.104, -0.13,  1, 1.0),
        ( 0.179, 0.227, 0.052, 0.104,  0.13,  1, 1.0),
        ( 0.01,  0.318, 0.113, 0.097,  0.00, -1, 0.9),
    ),
    (  # A3C: two basal paths, with a separately bounded oblique LVOT.
        (-0.15, -0.239, 0.118, 0.196, -0.13, -1, 2.1),
        (-0.06,  0.332, 0.121, 0.111, -0.04, -1, 1.5),
        (-0.11,  0.103, 0.081, 0.048, -0.05,  1, 0.7),
        (-0.33, -0.174, 0.051, 0.149, -0.12,  1, 0.8),
        ( 0.134, 0.023, 0.142, 0.064,  0.66, -1, 1.5),
        ( 0.307, 0.157, 0.113, 0.061,  0.66, -1, 1.3),
        ( 0.393, 0.239, 0.078, 0.064,  0.66, -1, 0.6),
        ( 0.281, 0.018, 0.147, 0.044,  0.66,  1, 1.2),
        ( 0.188, 0.177, 0.135, 0.045,  0.66,  1, 1.2),
        ( 0.296, 0.278, 0.098, 0.044,  0.66,  1, 0.6),
    ),
    (  # A4C: bilateral chambers with ventricular and atrial septa.
        ( 0.173, -0.246, 0.106, 0.195, -0.16, -1, 1.6),
        (-0.195, -0.158, 0.098, 0.141,  0.29, -1, 1.5),
        ( 0.216,  0.326, 0.108, 0.108,  0.00, -1, 1.2),
        (-0.214,  0.290, 0.116, 0.107,  0.00, -1, 1.2),
        ( 0.000, -0.176, 0.044, 0.168, -0.05,  1, 1.6),
        (-0.184, -0.156, 0.091, 0.133,  0.27, -1, 1.0),
        ( 0.168, -0.168, 0.095, 0.129, -0.13, -1, 1.0),
        ( 0.005,  0.221, 0.044, 0.119,  0.06,  1, 1.15),
        ( 0.189,  0.102, 0.087, 0.046,  0.04,  1, 0.85),
        (-0.185,  0.072, 0.085, 0.045, -0.06,  1, 0.85),
    ),
    (  # PSAX: compact lumen with wall support along both axes.
        ( 0.000,  0.035, 0.153, 0.141, 0.00, -1, 2.5),
        (-0.073,  0.081, 0.078, 0.070, 0.00, -1, 0.9),
        ( 0.068, -0.058, 0.078, 0.065, 0.00, -1, 0.9),
        ( 0.000,  0.013, 0.090, 0.040, 0.08,  1, 0.6),
        (-0.247,  0.034, 0.049, 0.104, 0.00,  1, 1.3),
        ( 0.247,  0.034, 0.049, 0.104, 0.00,  1, 1.3),
        ( 0.000,  0.069, 0.127, 0.101, 0.00, -1, 0.8),
        ( 0.000, -0.194, 0.092, 0.050, 0.00,  1, 1.3),
        ( 0.000,  0.254, 0.102, 0.053, 0.00,  1, 1.3),
        ( 0.000,  0.020, 0.106, 0.093, 0.00, -1, 0.8),
    ),
    (  # PLAX: continuous long LV and vertically separated aorta and LA.
        (-0.199,  0.020, 0.226, 0.093, -0.13, -1, 2.5),
        ( 0.298, -0.063, 0.120, 0.063,  0.03, -1, 1.4),
        ( 0.284,  0.235, 0.123, 0.094,  0.04, -1, 1.4),
        (-0.150, -0.271, 0.161, 0.066, -0.05, -1, 0.7),
        (-0.221, -0.132, 0.176, 0.048, -0.14,  1, 1.2),
        (-0.187,  0.175, 0.182, 0.050, -0.14,  1, 1.2),
        (-0.257,  0.033, 0.185, 0.082, -0.13, -1, 1.4),
        ( 0.289,  0.071, 0.126, 0.043,  0.03,  1, 1.25),
        ( 0.289, -0.171, 0.126, 0.047,  0.03,  1, 0.9),
        ( 0.285,  0.237, 0.110, 0.089,  0.03, -1, 1.1),
    ),
)

_KERNEL = 24
_N_CLASSES = 5


def _poses(scales, tilts, aspects=(1.0,)):
    return tuple(
        (scale * aspect, scale / aspect, mirror, math.cos(tilt), math.sin(tilt))
        for scale in scales
        for mirror in (1.0, -1.0)
        for tilt in tilts
        for aspect in aspects
    )


_BASE_POSES = _poses((0.85, 1.0, 1.15), (-0.18, 0.0, 0.18))
_STRUCTURE_POSES = _poses((0.82, 1.0, 1.20), (-0.29, 0.0, 0.29))
_GEOMETRY_POSES = _poses((0.82, 1.0, 1.19), (-0.34, 0.0, 0.34), (0.88, 1.0, 1.14))


class _TemplateBank(nn.Module):
    def __init__(self, n_parts, n_poses, mode):
        super().__init__()
        self.n_poses = n_poses
        self.mode = mode
        n = _N_CLASSES * n_poses
        self.parts = nn.Conv3d(
            1, n * n_parts, (1, _KERNEL, _KERNEL),
            bias=False, dtype=torch.float32,
        )
        self.mix = nn.Conv3d(
            n * n_parts, n * (1 if mode == 0 else 4), 1,
            groups=n, bias=False, dtype=torch.float32,
        )
        if mode != 0:
            self.readout = nn.Conv3d(
                n * 4, n, 1, groups=n, bias=False, dtype=torch.float32,
            )
        self.spatial_pool = (
            nn.AvgPool3d((1, 2, 2), stride=1) if mode == 2 else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.mix(torch.tanh(self.parts(x)))
        if self.mode != 0:
            z = self.readout(F.relu(z))
        z = self.spatial_pool(z)
        # Average over time before choosing a common pose and position.
        z = z.unflatten(1, (_N_CLASSES, self.n_poses))
        return z.mean(dim=3).amax(dim=(2, 3, 4))


class _EchoViewNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = nn.AvgPool3d((4, 8, 8))
        self.base = _TemplateBank(5, len(_BASE_POSES), mode=0)
        self.structure = _TemplateBank(8, len(_STRUCTURE_POSES), mode=1)
        self.geometry = _TemplateBank(10, len(_GEOMETRY_POSES), mode=2)
        self.head = nn.Linear(15, 5, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.pool(x.unsqueeze(1))
        features = torch.cat(
            (self.base(z), self.structure(z), self.geometry(z)), dim=1
        )
        return self.head(features).float()


def build_model() -> nn.Module:
    """Construct the architecture. Call set_weights before inference."""
    return _EchoViewNet()


def _unit_sum(x, dim):
    return x / x.sum(dim=dim, keepdim=True).clamp_min(1e-12)


def _fill_bank(bank, specification, poses, gain):
    device = bank.parts.weight.device
    rows = torch.tensor(specification, device=device, dtype=torch.float32)
    pose = torch.tensor(poses, device=device, dtype=torch.float32)

    axis = (
        torch.arange(_KERNEL, device=device, dtype=torch.float32)
        - (_KERNEL - 1) / 2
    ) * (2.0 / 28.0)
    y, x = torch.meshgrid(axis, axis, indexing="ij")

    sx_pose, sy_pose, mirror, c, s = (
        p[:, None, None] for p in pose.unbind(-1)
    )
    u = ((c * x + s * y) * mirror / sx_pose)[None, :, None]
    v = ((-s * x + c * y) / sy_pose)[None, :, None]
    cx, cy, sx, sy, angle, sign, _ = (
        p[:, None, :, None, None] for p in rows.unbind(-1)
    )
    dx, dy = u - cx, v - cy
    c, s = angle.cos(), angle.sin()
    rx = (c * dx + s * dy) / sx
    ry = (-s * dx + c * dy) / sy
    r2 = rx.square() + ry.square()

    center = _unit_sum(torch.exp(-0.5 * r2), (-2, -1))
    ring = torch.exp(-0.5 * ((r2.sqrt() - 1.8) / 0.48).square())
    surround = _unit_sum(ring, (-2, -1))

    if bank.mode == 2:
        # For elongated parts, compare increasingly against flanks across
        # the short axis, not against the expected continuation at the ends.
        short = torch.where(sx >= sy, ry, rx)
        long = torch.where(sx >= sy, rx, ry)
        flanks = torch.exp(
            -0.5 * ((long / 1.10).square() + ((short.abs() - 1.95) / 0.62).square())
        )
        flanks = _unit_sum(flanks, (-2, -1))
        ratio = torch.maximum(sx / sy, sy / sx)
        blend = 0.60 * ((ratio - 1.15) / 1.6).clamp(0.0, 1.0)
        surround = (1.0 - blend) * surround + blend * flanks

    kernels = gain * sign * (center - surround)
    bank.parts.weight.copy_(kernels.reshape_as(bank.parts.weight))

    weights = rows[..., -1]
    if bank.mode == 0:
        mix = _unit_sum(weights, -1)[:, None, :].expand(-1, len(poses), -1)
    elif bank.mode == 1:
        interior = _unit_sum(weights[:, :4], -1)
        boundary = _unit_sum(weights[:, 4:], -1)
        total = torch.cat((0.62 * interior, 0.38 * boundary), dim=-1)
        delta = torch.cat((interior, -boundary), dim=-1)
        mix = torch.stack((total, -total, delta, -delta), dim=1)
        mix = mix[:, None].expand(-1, len(poses), -1, -1)
        readout = (1.0, -1.0, -0.12, -0.12)
    else:
        context = _unit_sum(weights[:, :4], -1)
        cue1 = _unit_sum(weights[:, 4:7], -1)
        cue2 = _unit_sum(weights[:, 7:], -1)
        total = torch.cat((0.40 * context, 0.32 * cue1, 0.28 * cue2), dim=-1)
        missing1 = torch.cat((context, -cue1, torch.zeros_like(cue2)), dim=-1)
        missing2 = torch.cat((context, torch.zeros_like(cue1), -cue2), dim=-1)
        mix = torch.stack((total, -total, missing1, missing2), dim=1)
        mix = mix[:, None].expand(-1, len(poses), -1, -1)
        # Keep the signed score but discount poses where a strong coarse
        # layout is not supported by one or both diagnostic cues.
        readout = (1.0, -1.0, -0.14, -0.14)

    bank.mix.weight.copy_(mix.reshape_as(bank.mix.weight))
    if bank.mode != 0:
        w = rows.new_tensor(readout).view(1, 4, 1, 1, 1)
        bank.readout.weight.copy_(w.expand_as(bank.readout.weight))


def set_weights(model: nn.Module) -> None:
    """Set every parameter analytically, without training or pretrained weights."""
    with torch.no_grad():
        _fill_bank(model.base, _BASE, _BASE_POSES, gain=10.0)
        _fill_bank(model.structure, _STRUCTURE, _STRUCTURE_POSES, gain=9.0)
        _fill_bank(model.geometry, _GEOMETRY, _GEOMETRY_POSES, gain=9.0)

        eye = torch.eye(5, device=model.head.weight.device, dtype=torch.float32)
        model.head.weight.copy_(torch.cat((0.60 * eye, 0.40 * eye, 0.23 * eye), dim=1))
        model.head.bias.copy_(
            model.head.bias.new_tensor((-0.025, 0.027, -0.012, -0.006, 0.033))
        )
```

</details>

## Round 3

<details><summary>Prompt</summary>

Results of round 2 (you have 3 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `views`: balanced accuracy 0.470 (chance 0.200), accuracy 0.470
class            recall    clips you assigned to it
A2C               0.500                          72
A3C               0.333                          45
A4C               0.417                          51
PSAX Mitral       0.517                          71
PLAX Standard     0.583                          61
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        30             8            13             4             5
A3C                        26            20             3            10             1
A4C                        15            10            25            10             0
PSAX Mitral                 0             2             7            31            20
PLAX Standard               1             5             3            16            35

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

The largest remaining errors are A3C mistaken for A2C and PSAX confused with PLAX. This revision keeps the first two template banks, reduces the influence of the third, and adds a small contribution from a new bank that tests for a distinct outflow tract, paired apical chambers, and cavity enclosure versus elongation. All weights are still set directly, without training.

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# Rows: (x, y, sigma_x, sigma_y, angle, polarity, weight).
# Coordinates are relative to the template center; y increases downward.
# Negative polarity detects a dark center; positive detects a bright center.
# Class order throughout: A2C, A3C, A4C, PSAX Mitral, PLAX Standard.
_BASE = (
    (
        (0.00, -0.22, 0.12, 0.22, 0.05, -1, 2.8),
        (0.02, 0.36, 0.12, 0.11, 0.00, -1, 1.7),
        (-0.21, -0.23, 0.04, 0.16, -0.17, 1, 1.1),
        (0.21, -0.23, 0.04, 0.16, 0.17, 1, 1.1),
        (0.01, 0.12, 0.11, 0.04, 0.00, 1, 0.7),
    ),
    (
        (-0.13, -0.22, 0.12, 0.20, 0.10, -1, 2.2),
        (0.01, 0.36, 0.12, 0.10, 0.00, -1, 1.4),
        (0.15, -0.03, 0.14, 0.06, 0.48, -1, 1.8),
        (0.35, 0.10, 0.08, 0.06, 0.48, -1, 1.0),
        (0.24, 0.20, 0.13, 0.04, 0.48, 1, 1.0),
    ),
    (
        (0.18, -0.22, 0.11, 0.20, -0.14, -1, 1.9),
        (-0.23, -0.19, 0.10, 0.15, 0.25, -1, 1.7),
        (0.24, 0.35, 0.10, 0.11, 0.00, -1, 1.3),
        (-0.24, 0.32, 0.10, 0.11, 0.00, -1, 1.3),
        (-0.02, -0.18, 0.04, 0.17, -0.06, 1, 1.2),
    ),
    (
        (0.00, 0.02, 0.17, 0.16, 0.00, -1, 2.9),
        (0.00, 0.01, 0.11, 0.035, 0.00, 1, 1.3),
        (-0.29, 0.02, 0.045, 0.10, 0.00, 1, 0.9),
        (0.29, 0.02, 0.045, 0.10, 0.00, 1, 0.9),
        (0.00, 0.31, 0.11, 0.045, 0.00, 1, 0.8),
    ),
    (
        (-0.20, -0.02, 0.22, 0.10, 0.32, -1, 2.6),
        (0.31, -0.02, 0.11, 0.06, 0.30, -1, 1.3),
        (0.29, 0.28, 0.11, 0.09, 0.10, -1, 1.4),
        (-0.19, -0.31, 0.16, 0.06, 0.26, -1, 0.8),
        (-0.10, -0.19, 0.20, 0.04, 0.32, 1, 1.3),
    ),
)

_STRUCTURE = (
    (
        (-0.01, -0.25, 0.115, 0.215, 0.05, -1, 2.60),
        (0.02, 0.34, 0.130, 0.105, 0.05, -1, 1.75),
        (0.00, 0.09, 0.100, 0.045, 0.04, 1, 0.65),
        (0.00, -0.04, 0.105, 0.100, 0.04, -1, 0.75),
        (-0.20, -0.23, 0.048, 0.155, -0.16, 1, 1.25),
        (0.20, -0.23, 0.048, 0.155, 0.16, 1, 1.25),
        (-0.19, 0.17, 0.055, 0.105, 0.03, 1, 0.65),
        (0.20, 0.17, 0.055, 0.105, -0.03, 1, 0.65),
    ),
    (
        (-0.14, -0.24, 0.118, 0.200, -0.12, -1, 2.00),
        (-0.04, 0.34, 0.122, 0.105, 0.00, -1, 1.25),
        (0.12, 0.02, 0.143, 0.063, 0.72, -1, 1.65),
        (0.32, 0.21, 0.103, 0.065, 0.72, -1, 1.25),
        (0.31, 0.067, 0.127, 0.047, 0.72, 1, 1.10),
        (0.20, 0.225, 0.117, 0.047, 0.72, 1, 1.20),
        (-0.33, -0.20, 0.044, 0.149, -0.16, 1, 0.75),
        (0.10, -0.18, 0.041, 0.135, -0.28, 1, 0.75),
    ),
    (
        (0.18, -0.24, 0.108, 0.195, -0.16, -1, 1.75),
        (-0.20, -0.17, 0.096, 0.149, 0.29, -1, 1.60),
        (0.22, 0.34, 0.105, 0.110, 0.00, -1, 1.20),
        (-0.23, 0.30, 0.105, 0.103, 0.00, -1, 1.20),
        (-0.005, -0.18, 0.042, 0.158, -0.05, 1, 1.70),
        (0.005, 0.26, 0.046, 0.115, 0.06, 1, 0.65),
        (0.21, 0.095, 0.093, 0.045, 0.03, 1, 0.70),
        (-0.20, 0.075, 0.081, 0.045, -0.06, 1, 0.65),
    ),
    (
        (0.00, 0.03, 0.151, 0.144, 0.00, -1, 3.00),
        (0.00, 0.01, 0.102, 0.044, 0.00, 1, 0.75),
        (-0.065, 0.123, 0.074, 0.063, 0.20, -1, 0.75),
        (0.065, -0.080, 0.072, 0.063, -0.20, -1, 0.75),
        (-0.25, 0.035, 0.054, 0.112, -0.04, 1, 1.10),
        (0.25, 0.035, 0.054, 0.112, 0.04, 1, 1.10),
        (0.00, -0.202, 0.104, 0.048, 0.00, 1, 1.08),
        (0.00, 0.266, 0.115, 0.052, 0.00, 1, 1.15),
    ),
    (
        (-0.19, -0.018, 0.225, 0.095, 0.24, -1, 2.65),
        (0.31, -0.035, 0.126, 0.062, 0.18, -1, 1.40),
        (0.28, 0.254, 0.122, 0.087, 0.10, -1, 1.45),
        (-0.17, -0.305, 0.159, 0.057, 0.23, -1, 0.65),
        (-0.16, -0.178, 0.185, 0.043, 0.24, 1, 1.38),
        (-0.20, 0.154, 0.188, 0.049, 0.24, 1, 1.42),
        (0.29, 0.089, 0.140, 0.044, 0.17, 1, 1.00),
        (0.31, -0.151, 0.133, 0.042, 0.18, 1, 0.72),
    ),
)

_GEOMETRY = (
    (
        (0.00, -0.25, 0.119, 0.211, 0.02, -1, 2.4),
        (0.01, 0.34, 0.123, 0.107, 0.00, -1, 1.7),
        (0.00, -0.045, 0.104, 0.095, 0.02, -1, 0.8),
        (0.00, 0.118, 0.102, 0.041, 0.01, 1, 0.7),
        (-0.189, -0.225, 0.052, 0.154, -0.15, 1, 1.5),
        (0.189, -0.225, 0.052, 0.154, 0.15, 1, 1.5),
        (0.00, -0.490, 0.092, 0.052, 0.00, 1, 0.5),
        (-0.174, 0.227, 0.052, 0.104, -0.13, 1, 1.0),
        (0.179, 0.227, 0.052, 0.104, 0.13, 1, 1.0),
        (0.01, 0.318, 0.113, 0.097, 0.00, -1, 0.9),
    ),
    (
        (-0.15, -0.239, 0.118, 0.196, -0.13, -1, 2.1),
        (-0.06, 0.332, 0.121, 0.111, -0.04, -1, 1.5),
        (-0.11, 0.103, 0.081, 0.048, -0.05, 1, 0.7),
        (-0.33, -0.174, 0.051, 0.149, -0.12, 1, 0.8),
        (0.134, 0.023, 0.142, 0.064, 0.66, -1, 1.5),
        (0.307, 0.157, 0.113, 0.061, 0.66, -1, 1.3),
        (0.393, 0.239, 0.078, 0.064, 0.66, -1, 0.6),
        (0.281, 0.018, 0.147, 0.044, 0.66, 1, 1.2),
        (0.188, 0.177, 0.135, 0.045, 0.66, 1, 1.2),
        (0.296, 0.278, 0.098, 0.044, 0.66, 1, 0.6),
    ),
    (
        (0.173, -0.246, 0.106, 0.195, -0.16, -1, 1.6),
        (-0.195, -0.158, 0.098, 0.141, 0.29, -1, 1.5),
        (0.216, 0.326, 0.108, 0.108, 0.00, -1, 1.2),
        (-0.214, 0.290, 0.116, 0.107, 0.00, -1, 1.2),
        (0.000, -0.176, 0.044, 0.168, -0.05, 1, 1.6),
        (-0.184, -0.156, 0.091, 0.133, 0.27, -1, 1.0),
        (0.168, -0.168, 0.095, 0.129, -0.13, -1, 1.0),
        (0.005, 0.221, 0.044, 0.119, 0.06, 1, 1.15),
        (0.189, 0.102, 0.087, 0.046, 0.04, 1, 0.85),
        (-0.185, 0.072, 0.085, 0.045, -0.06, 1, 0.85),
    ),
    (
        (0.000, 0.035, 0.153, 0.141, 0.00, -1, 2.5),
        (-0.073, 0.081, 0.078, 0.070, 0.00, -1, 0.9),
        (0.068, -0.058, 0.078, 0.065, 0.00, -1, 0.9),
        (0.000, 0.013, 0.090, 0.040, 0.08, 1, 0.6),
        (-0.247, 0.034, 0.049, 0.104, 0.00, 1, 1.3),
        (0.247, 0.034, 0.049, 0.104, 0.00, 1, 1.3),
        (0.000, 0.069, 0.127, 0.101, 0.00, -1, 0.8),
        (0.000, -0.194, 0.092, 0.050, 0.00, 1, 1.3),
        (0.000, 0.254, 0.102, 0.053, 0.00, 1, 1.3),
        (0.000, 0.020, 0.106, 0.093, 0.00, -1, 0.8),
    ),
    (
        (-0.199, 0.020, 0.226, 0.093, -0.13, -1, 2.5),
        (0.298, -0.063, 0.120, 0.063, 0.03, -1, 1.4),
        (0.284, 0.235, 0.123, 0.094, 0.04, -1, 1.4),
        (-0.150, -0.271, 0.161, 0.066, -0.05, -1, 0.7),
        (-0.221, -0.132, 0.176, 0.048, -0.14, 1, 1.2),
        (-0.187, 0.175, 0.182, 0.050, -0.14, 1, 1.2),
        (-0.257, 0.033, 0.185, 0.082, -0.13, -1, 1.4),
        (0.289, 0.071, 0.126, 0.043, 0.03, 1, 1.25),
        (0.289, -0.171, 0.126, 0.047, 0.03, 1, 0.9),
        (0.285, 0.237, 0.110, 0.089, 0.03, -1, 1.1),
    ),
)

# Four groups of three parts: context, then three supporting cues.
# The eighth field selects the reference shape:
# 0 = ring, 1 = flanks along local y, 2 = flanks along local x.
_LAYOUT = (
    (  # A2C: centered LV, two LV walls, and one basal inflow chamber.
        (0.000, -0.245, 0.104, 0.184, 0.00, -1, 1.6, 2),
        (0.018, 0.338, 0.117, 0.111, 0.02, -1, 1.4, 0),
        (0.002, 0.100, 0.098, 0.052, 0.01, 1, 0.7, 1),
        (-0.184, -0.232, 0.049, 0.138, -0.17, 1, 1.0, 2),
        (0.184, -0.232, 0.049, 0.138, 0.17, 1, 1.0, 2),
        (0.000, -0.368, 0.083, 0.097, 0.00, -1, 1.0, 2),
        (-0.172, 0.222, 0.051, 0.093, -0.12, 1, 1.0, 2),
        (0.179, 0.222, 0.051, 0.093, 0.12, 1, 1.0, 2),
        (0.007, 0.292, 0.098, 0.091, 0.00, -1, 1.3, 2),
        (-0.139, -0.383, 0.047, 0.082, -0.26, 1, 0.8, 2),
        (0.139, -0.383, 0.047, 0.082, 0.26, 1, 0.8, 2),
        (0.005, -0.096, 0.096, 0.128, 0.00, -1, 1.4, 2),
    ),
    (  # A3C: oblique continuation of the LVOT plus a separate LA.
        (-0.107, -0.254, 0.113, 0.192, -0.04, -1, 1.6, 2),
        (-0.069, 0.355, 0.115, 0.104, 0.02, -1, 1.3, 0),
        (-0.111, 0.112, 0.090, 0.050, 0.06, 1, 0.7, 1),
        (0.088, 0.009, 0.115, 0.060, 0.90, -1, 1.05, 1),
        (0.219, 0.171, 0.112, 0.057, 0.90, -1, 1.40, 1),
        (0.317, 0.286, 0.098, 0.059, 0.90, -1, 1.00, 1),
        (0.303, 0.083, 0.118, 0.046, 0.90, 1, 1.25, 1),
        (0.148, 0.241, 0.115, 0.043, 0.90, 1, 1.20, 1),
        (0.256, 0.371, 0.080, 0.047, 0.90, 1, 0.75, 1),
        (-0.287, -0.226, 0.047, 0.139, -0.16, 1, 0.8, 2),
        (0.077, 0.329, 0.052, 0.103, -0.18, 1, 1.0, 2),
        (-0.071, 0.290, 0.098, 0.087, 0.00, -1, 1.2, 2),
    ),
    (  # A4C: LV and RV above two distinct atria.
        (0.158, -0.238, 0.105, 0.176, -0.18, -1, 1.4, 2),
        (-0.199, -0.168, 0.092, 0.128, 0.28, -1, 1.4, 2),
        (0.003, -0.174, 0.045, 0.152, -0.06, 1, 1.1, 2),
        (-0.188, -0.078, 0.093, 0.102, 0.23, -1, 1.2, 2),
        (-0.324, -0.119, 0.051, 0.107, 0.26, 1, 0.8, 2),
        (-0.207, 0.062, 0.083, 0.048, -0.07, 1, 1.0, 1),
        (-0.206, 0.284, 0.106, 0.092, 0.02, -1, 1.25, 0),
        (0.199, 0.317, 0.109, 0.098, 0.02, -1, 1.25, 0),
        (0.000, 0.241, 0.048, 0.112, 0.02, 1, 1.0, 2),
        (0.188, 0.101, 0.086, 0.046, 0.01, 1, 0.9, 1),
        (0.179, -0.124, 0.094, 0.104, -0.13, -1, 1.1, 2),
        (0.003, -0.051, 0.048, 0.107, -0.06, 1, 1.2, 2),
    ),
    (  # PSAX: an enclosed LV, including oblique wall support.
        (0.000, 0.040, 0.134, 0.130, 0.00, -1, 1.8, 0),
        (-0.077, 0.101, 0.075, 0.073, 0.00, -1, 0.8, 0),
        (0.078, 0.025, 0.077, 0.073, 0.00, -1, 0.8, 0),
        (-0.230, 0.040, 0.055, 0.103, 0.03, 1, 1.1, 2),
        (0.230, 0.040, 0.055, 0.103, -0.03, 1, 1.1, 2),
        (0.000, 0.047, 0.112, 0.127, 0.00, -1, 1.25, 2),
        (0.000, -0.178, 0.100, 0.055, 0.00, 1, 1.1, 1),
        (0.000, 0.265, 0.108, 0.057, 0.00, 1, 1.1, 1),
        (0.000, 0.044, 0.123, 0.108, 0.00, -1, 1.25, 1),
        (-0.167, 0.192, 0.086, 0.052, 0.77, 1, 0.95, 1),
        (0.161, 0.202, 0.086, 0.052, -0.77, 1, 0.95, 1),
        (0.002, 0.018, 0.076, 0.041, 0.05, 1, 0.55, 1),
    ),
    (  # PLAX: sustained dark long axis plus separate aorta and LA.
        (-0.215, -0.005, 0.216, 0.078, 0.12, -1, 1.7, 1),
        (0.285, -0.064, 0.121, 0.063, 0.11, -1, 1.2, 1),
        (0.274, 0.245, 0.111, 0.095, 0.06, -1, 1.2, 0),
        (-0.345, -0.021, 0.106, 0.074, 0.13, -1, 1.05, 1),
        (-0.143, 0.002, 0.121, 0.078, 0.13, -1, 1.25, 1),
        (0.039, 0.027, 0.096, 0.067, 0.13, -1, 0.95, 1),
        (-0.220, -0.155, 0.173, 0.049, 0.12, 1, 1.30, 1),
        (-0.225, 0.153, 0.176, 0.052, 0.12, 1, 1.30, 1),
        (-0.165, -0.293, 0.139, 0.058, 0.12, -1, 0.65, 1),
        (0.277, 0.068, 0.123, 0.047, 0.12, 1, 1.45, 1),
        (0.291, -0.171, 0.121, 0.045, 0.11, 1, 0.85, 1),
        (0.270, 0.247, 0.110, 0.090, 0.07, -1, 1.10, 1),
    ),
)

_KERNEL = 24
_CLASSES = 5
_MIX_CHANNELS = (1, 4, 4, 5)


def _poses(scales, tilts, aspects=(1.0,)):
    return tuple(
        (scale * aspect, scale / aspect, mirror, math.cos(tilt), math.sin(tilt))
        for scale in scales
        for mirror in (1.0, -1.0)
        for tilt in tilts
        for aspect in aspects
    )


_BASE_POSES = _poses((0.85, 1.0, 1.15), (-0.18, 0.0, 0.18))
_STRUCTURE_POSES = _poses((0.82, 1.0, 1.20), (-0.29, 0.0, 0.29))
_GEOMETRY_POSES = _poses((0.82, 1.0, 1.19), (-0.34, 0.0, 0.34), (0.88, 1.0, 1.14))
_LAYOUT_POSES = _poses((0.82, 1.0, 1.17), (-0.32, 0.0, 0.32), (0.92, 1.08))


class _TemplateBank(nn.Module):
    def __init__(self, n_parts, n_poses, mode):
        super().__init__()
        n = _CLASSES * n_poses
        m = _MIX_CHANNELS[mode]
        self.n_poses = n_poses
        self.mode = mode
        self.parts = nn.Conv3d(
            1, n * n_parts, (1, _KERNEL, _KERNEL),
            bias=False, dtype=torch.float32,
        )
        self.mix = nn.Conv3d(
            n * n_parts, n * m, 1, groups=n,
            bias=False, dtype=torch.float32,
        )
        if mode:
            self.readout = nn.Conv3d(
                n * m, n, 1, groups=n, bias=False, dtype=torch.float32,
            )
        self.spatial_pool = (
            nn.AvgPool3d((1, 2, 2), stride=1) if mode >= 2 else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.mix(torch.tanh(self.parts(x)))
        if self.mode:
            z = self.readout(F.relu(z))
        z = self.spatial_pool(z)
        # Select a single position and pose after pooling clip-level evidence.
        z = z.unflatten(1, (_CLASSES, self.n_poses))
        return z.mean(dim=3).amax(dim=(2, 3, 4))


class _EchoViewNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = nn.AvgPool3d((4, 8, 8))
        self.base = _TemplateBank(5, len(_BASE_POSES), 0)
        self.structure = _TemplateBank(8, len(_STRUCTURE_POSES), 1)
        self.geometry = _TemplateBank(10, len(_GEOMETRY_POSES), 2)
        self.layout = _TemplateBank(12, len(_LAYOUT_POSES), 3)
        self.head = nn.Linear(4 * _CLASSES, _CLASSES, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.pool(x.unsqueeze(1))
        features = torch.cat(
            (self.base(z), self.structure(z), self.geometry(z), self.layout(z)),
            dim=1,
        )
        return self.head(features).float()


def build_model() -> nn.Module:
    """Construct the network. Call set_weights before inference."""
    return _EchoViewNet()


def _unit_sum(x, dim):
    return x / x.sum(dim=dim, keepdim=True).clamp_min(1e-12)


def _fill_bank(bank, specification, poses, gain):
    device = bank.parts.weight.device
    rows = torch.tensor(specification, device=device, dtype=torch.float32)
    pose = torch.tensor(poses, device=device, dtype=torch.float32)
    axis = (
        torch.arange(_KERNEL, device=device, dtype=torch.float32)
        - (_KERNEL - 1) / 2
    ) * (2.0 / 28.0)
    y, x = torch.meshgrid(axis, axis, indexing="ij")

    scale_x, scale_y, mirror, c, s = (
        q[:, None, None] for q in pose.unbind(-1)
    )
    u = ((c * x + s * y) * mirror / scale_x)[None, :, None]
    v = ((-s * x + c * y) / scale_y)[None, :, None]

    cx, cy, sx, sy, angle, sign = (
        q[:, None, :, None, None] for q in rows[..., :6].unbind(-1)
    )
    dx, dy = u - cx, v - cy
    c, s = angle.cos(), angle.sin()
    rx = (c * dx + s * dy) / sx
    ry = (-s * dx + c * dy) / sy
    r2 = rx.square() + ry.square()
    center = _unit_sum(torch.exp(-0.5 * r2), (-2, -1))
    ring = torch.exp(-0.5 * ((r2.sqrt() - 1.8) / 0.48).square())
    surround = _unit_sum(ring, (-2, -1))

    if bank.mode >= 2:
        if bank.mode == 2:
            along_x = sx >= sy
        else:
            kind = rows[:, None, :, None, None, 7]
            along_x = kind == 1
        short = torch.where(along_x, ry, rx)
        long = torch.where(along_x, rx, ry)
        flanks = _unit_sum(
            torch.exp(
                -0.5 * ((long / 1.10).square()
                        + ((short.abs() - 1.95) / 0.62).square())
            ),
            (-2, -1),
        )
        if bank.mode == 2:
            ratio = torch.maximum(sx / sy, sy / sx)
            blend = 0.60 * ((ratio - 1.15) / 1.6).clamp(0.0, 1.0)
        else:
            blend = 0.80 * (kind != 0).to(rows.dtype)
        surround = (1.0 - blend) * surround + blend * flanks

    kernels = gain * sign * (center - surround)
    bank.parts.weight.copy_(kernels.reshape_as(bank.parts.weight))

    weights = rows[..., 6]
    if bank.mode == 0:
        mix = _unit_sum(weights, -1).unsqueeze(1)
        readout = None
    elif bank.mode == 1:
        a = _unit_sum(weights[:, :4], -1)
        b = _unit_sum(weights[:, 4:], -1)
        total = torch.cat((0.62 * a, 0.38 * b), dim=-1)
        delta = torch.cat((a, -b), dim=-1)
        mix = torch.stack((total, -total, delta, -delta), dim=1)
        readout = (1.0, -1.0, -0.12, -0.12)
    else:
        if bank.mode == 2:
            sizes = (4, 3, 3)
            fractions = (0.40, 0.32, 0.28)
            readout = (1.0, -1.0, -0.14, -0.14)
        else:
            sizes = (3, 3, 3, 3)
            fractions = (0.30, 0.27, 0.25, 0.18)
            readout = (1.0, -1.0, -0.15, -0.15, -0.11)
        groups = tuple(_unit_sum(g, -1) for g in weights.split(sizes, dim=-1))
        total = torch.cat(tuple(f * g for f, g in zip(fractions, groups)), dim=-1)
        channels = [total, -total]
        # Discount a strong context match if its specific supporting cues
        # are absent at the same pose. Each comparison is a convolution.
        for target in range(1, len(groups)):
            channels.append(torch.cat(tuple(
                g if i == 0 else -g if i == target else torch.zeros_like(g)
                for i, g in enumerate(groups)
            ), dim=-1))
        mix = torch.stack(channels, dim=1)

    mix = mix[:, None].expand(-1, len(poses), -1, -1)
    bank.mix.weight.copy_(mix.reshape_as(bank.mix.weight))
    if readout is not None:
        w = rows.new_tensor(readout).view(1, -1, 1, 1, 1)
        bank.readout.weight.copy_(w.expand_as(bank.readout.weight))


def set_weights(model: nn.Module) -> None:
    """Set every parameter analytically, with no data or optimization."""
    with torch.no_grad():
        _fill_bank(model.base, _BASE, _BASE_POSES, gain=10.0)
        _fill_bank(model.structure, _STRUCTURE, _STRUCTURE_POSES, gain=9.0)
        _fill_bank(model.geometry, _GEOMETRY, _GEOMETRY_POSES, gain=9.0)
        _fill_bank(model.layout, _LAYOUT, _LAYOUT_POSES, gain=8.5)

        eye = torch.eye(_CLASSES, device=model.head.weight.device, dtype=torch.float32)
        model.head.weight.copy_(
            torch.cat((0.60 * eye, 0.40 * eye, 0.12 * eye, 0.24 * eye), dim=1)
        )
        model.head.bias.copy_(
            model.head.bias.new_tensor((-0.030, 0.047, 0.000, -0.011, 0.033))
        )
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.470 (chance 0.200), accuracy 0.470
class            recall    clips you assigned to it
A2C               0.483                          64
A3C               0.400                          66
A4C               0.433                          54
PSAX Mitral       0.467                          64
PLAX Standard     0.567                          52
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        29            12            16             3             0
A3C                        21            24             5             9             1
A4C                        12            14            26             8             0
PSAX Mitral                 1             9             5            28            17
PLAX Standard               1             7             2            16            34
```

</details>

<details><summary>Code written: model.py</summary>

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# Rows: (x, y, sigma_x, sigma_y, angle, polarity, weight).
# Coordinates are relative to the template center; y increases downward.
# Negative polarity detects a dark center; positive detects a bright center.
# Class order throughout: A2C, A3C, A4C, PSAX Mitral, PLAX Standard.
_BASE = (
    (
        (0.00, -0.22, 0.12, 0.22, 0.05, -1, 2.8),
        (0.02, 0.36, 0.12, 0.11, 0.00, -1, 1.7),
        (-0.21, -0.23, 0.04, 0.16, -0.17, 1, 1.1),
        (0.21, -0.23, 0.04, 0.16, 0.17, 1, 1.1),
        (0.01, 0.12, 0.11, 0.04, 0.00, 1, 0.7),
    ),
    (
        (-0.13, -0.22, 0.12, 0.20, 0.10, -1, 2.2),
        (0.01, 0.36, 0.12, 0.10, 0.00, -1, 1.4),
        (0.15, -0.03, 0.14, 0.06, 0.48, -1, 1.8),
        (0.35, 0.10, 0.08, 0.06, 0.48, -1, 1.0),
        (0.24, 0.20, 0.13, 0.04, 0.48, 1, 1.0),
    ),
    (
        (0.18, -0.22, 0.11, 0.20, -0.14, -1, 1.9),
        (-0.23, -0.19, 0.10, 0.15, 0.25, -1, 1.7),
        (0.24, 0.35, 0.10, 0.11, 0.00, -1, 1.3),
        (-0.24, 0.32, 0.10, 0.11, 0.00, -1, 1.3),
        (-0.02, -0.18, 0.04, 0.17, -0.06, 1, 1.2),
    ),
    (
        (0.00, 0.02, 0.17, 0.16, 0.00, -1, 2.9),
        (0.00, 0.01, 0.11, 0.035, 0.00, 1, 1.3),
        (-0.29, 0.02, 0.045, 0.10, 0.00, 1, 0.9),
        (0.29, 0.02, 0.045, 0.10, 0.00, 1, 0.9),
        (0.00, 0.31, 0.11, 0.045, 0.00, 1, 0.8),
    ),
    (
        (-0.20, -0.02, 0.22, 0.10, 0.32, -1, 2.6),
        (0.31, -0.02, 0.11, 0.06, 0.30, -1, 1.3),
        (0.29, 0.28, 0.11, 0.09, 0.10, -1, 1.4),
        (-0.19, -0.31, 0.16, 0.06, 0.26, -1, 0.8),
        (-0.10, -0.19, 0.20, 0.04, 0.32, 1, 1.3),
    ),
)

_STRUCTURE = (
    (
        (-0.01, -0.25, 0.115, 0.215, 0.05, -1, 2.60),
        (0.02, 0.34, 0.130, 0.105, 0.05, -1, 1.75),
        (0.00, 0.09, 0.100, 0.045, 0.04, 1, 0.65),
        (0.00, -0.04, 0.105, 0.100, 0.04, -1, 0.75),
        (-0.20, -0.23, 0.048, 0.155, -0.16, 1, 1.25),
        (0.20, -0.23, 0.048, 0.155, 0.16, 1, 1.25),
        (-0.19, 0.17, 0.055, 0.105, 0.03, 1, 0.65),
        (0.20, 0.17, 0.055, 0.105, -0.03, 1, 0.65),
    ),
    (
        (-0.14, -0.24, 0.118, 0.200, -0.12, -1, 2.00),
        (-0.04, 0.34, 0.122, 0.105, 0.00, -1, 1.25),
        (0.12, 0.02, 0.143, 0.063, 0.72, -1, 1.65),
        (0.32, 0.21, 0.103, 0.065, 0.72, -1, 1.25),
        (0.31, 0.067, 0.127, 0.047, 0.72, 1, 1.10),
        (0.20, 0.225, 0.117, 0.047, 0.72, 1, 1.20),
        (-0.33, -0.20, 0.044, 0.149, -0.16, 1, 0.75),
        (0.10, -0.18, 0.041, 0.135, -0.28, 1, 0.75),
    ),
    (
        (0.18, -0.24, 0.108, 0.195, -0.16, -1, 1.75),
        (-0.20, -0.17, 0.096, 0.149, 0.29, -1, 1.60),
        (0.22, 0.34, 0.105, 0.110, 0.00, -1, 1.20),
        (-0.23, 0.30, 0.105, 0.103, 0.00, -1, 1.20),
        (-0.005, -0.18, 0.042, 0.158, -0.05, 1, 1.70),
        (0.005, 0.26, 0.046, 0.115, 0.06, 1, 0.65),
        (0.21, 0.095, 0.093, 0.045, 0.03, 1, 0.70),
        (-0.20, 0.075, 0.081, 0.045, -0.06, 1, 0.65),
    ),
    (
        (0.00, 0.03, 0.151, 0.144, 0.00, -1, 3.00),
        (0.00, 0.01, 0.102, 0.044, 0.00, 1, 0.75),
        (-0.065, 0.123, 0.074, 0.063, 0.20, -1, 0.75),
        (0.065, -0.080, 0.072, 0.063, -0.20, -1, 0.75),
        (-0.25, 0.035, 0.054, 0.112, -0.04, 1, 1.10),
        (0.25, 0.035, 0.054, 0.112, 0.04, 1, 1.10),
        (0.00, -0.202, 0.104, 0.048, 0.00, 1, 1.08),
        (0.00, 0.266, 0.115, 0.052, 0.00, 1, 1.15),
    ),
    (
        (-0.19, -0.018, 0.225, 0.095, 0.24, -1, 2.65),
        (0.31, -0.035, 0.126, 0.062, 0.18, -1, 1.40),
        (0.28, 0.254, 0.122, 0.087, 0.10, -1, 1.45),
        (-0.17, -0.305, 0.159, 0.057, 0.23, -1, 0.65),
        (-0.16, -0.178, 0.185, 0.043, 0.24, 1, 1.38),
        (-0.20, 0.154, 0.188, 0.049, 0.24, 1, 1.42),
        (0.29, 0.089, 0.140, 0.044, 0.17, 1, 1.00),
        (0.31, -0.151, 0.133, 0.042, 0.18, 1, 0.72),
    ),
)

_GEOMETRY = (
    (
        (0.00, -0.25, 0.119, 0.211, 0.02, -1, 2.4),
        (0.01, 0.34, 0.123, 0.107, 0.00, -1, 1.7),
        (0.00, -0.045, 0.104, 0.095, 0.02, -1, 0.8),
        (0.00, 0.118, 0.102, 0.041, 0.01, 1, 0.7),
        (-0.189, -0.225, 0.052, 0.154, -0.15, 1, 1.5),
        (0.189, -0.225, 0.052, 0.154, 0.15, 1, 1.5),
        (0.00, -0.490, 0.092, 0.052, 0.00, 1, 0.5),
        (-0.174, 0.227, 0.052, 0.104, -0.13, 1, 1.0),
        (0.179, 0.227, 0.052, 0.104, 0.13, 1, 1.0),
        (0.01, 0.318, 0.113, 0.097, 0.00, -1, 0.9),
    ),
    (
        (-0.15, -0.239, 0.118, 0.196, -0.13, -1, 2.1),
        (-0.06, 0.332, 0.121, 0.111, -0.04, -1, 1.5),
        (-0.11, 0.103, 0.081, 0.048, -0.05, 1, 0.7),
        (-0.33, -0.174, 0.051, 0.149, -0.12, 1, 0.8),
        (0.134, 0.023, 0.142, 0.064, 0.66, -1, 1.5),
        (0.307, 0.157, 0.113, 0.061, 0.66, -1, 1.3),
        (0.393, 0.239, 0.078, 0.064, 0.66, -1, 0.6),
        (0.281, 0.018, 0.147, 0.044, 0.66, 1, 1.2),
        (0.188, 0.177, 0.135, 0.045, 0.66, 1, 1.2),
        (0.296, 0.278, 0.098, 0.044, 0.66, 1, 0.6),
    ),
    (
        (0.173, -0.246, 0.106, 0.195, -0.16, -1, 1.6),
        (-0.195, -0.158, 0.098, 0.141, 0.29, -1, 1.5),
        (0.216, 0.326, 0.108, 0.108, 0.00, -1, 1.2),
        (-0.214, 0.290, 0.116, 0.107, 0.00, -1, 1.2),
        (0.000, -0.176, 0.044, 0.168, -0.05, 1, 1.6),
        (-0.184, -0.156, 0.091, 0.133, 0.27, -1, 1.0),
        (0.168, -0.168, 0.095, 0.129, -0.13, -1, 1.0),
        (0.005, 0.221, 0.044, 0.119, 0.06, 1, 1.15),
        (0.189, 0.102, 0.087, 0.046, 0.04, 1, 0.85),
        (-0.185, 0.072, 0.085, 0.045, -0.06, 1, 0.85),
    ),
    (
        (0.000, 0.035, 0.153, 0.141, 0.00, -1, 2.5),
        (-0.073, 0.081, 0.078, 0.070, 0.00, -1, 0.9),
        (0.068, -0.058, 0.078, 0.065, 0.00, -1, 0.9),
        (0.000, 0.013, 0.090, 0.040, 0.08, 1, 0.6),
        (-0.247, 0.034, 0.049, 0.104, 0.00, 1, 1.3),
        (0.247, 0.034, 0.049, 0.104, 0.00, 1, 1.3),
        (0.000, 0.069, 0.127, 0.101, 0.00, -1, 0.8),
        (0.000, -0.194, 0.092, 0.050, 0.00, 1, 1.3),
        (0.000, 0.254, 0.102, 0.053, 0.00, 1, 1.3),
        (0.000, 0.020, 0.106, 0.093, 0.00, -1, 0.8),
    ),
    (
        (-0.199, 0.020, 0.226, 0.093, -0.13, -1, 2.5),
        (0.298, -0.063, 0.120, 0.063, 0.03, -1, 1.4),
        (0.284, 0.235, 0.123, 0.094, 0.04, -1, 1.4),
        (-0.150, -0.271, 0.161, 0.066, -0.05, -1, 0.7),
        (-0.221, -0.132, 0.176, 0.048, -0.14, 1, 1.2),
        (-0.187, 0.175, 0.182, 0.050, -0.14, 1, 1.2),
        (-0.257, 0.033, 0.185, 0.082, -0.13, -1, 1.4),
        (0.289, 0.071, 0.126, 0.043, 0.03, 1, 1.25),
        (0.289, -0.171, 0.126, 0.047, 0.03, 1, 0.9),
        (0.285, 0.237, 0.110, 0.089, 0.03, -1, 1.1),
    ),
)

# Four groups of three parts: context, then three supporting cues.
# The eighth field selects the reference shape:
# 0 = ring, 1 = flanks along local y, 2 = flanks along local x.
_LAYOUT = (
    (  # A2C: centered LV, two LV walls, and one basal inflow chamber.
        (0.000, -0.245, 0.104, 0.184, 0.00, -1, 1.6, 2),
        (0.018, 0.338, 0.117, 0.111, 0.02, -1, 1.4, 0),
        (0.002, 0.100, 0.098, 0.052, 0.01, 1, 0.7, 1),
        (-0.184, -0.232, 0.049, 0.138, -0.17, 1, 1.0, 2),
        (0.184, -0.232, 0.049, 0.138, 0.17, 1, 1.0, 2),
        (0.000, -0.368, 0.083, 0.097, 0.00, -1, 1.0, 2),
        (-0.172, 0.222, 0.051, 0.093, -0.12, 1, 1.0, 2),
        (0.179, 0.222, 0.051, 0.093, 0.12, 1, 1.0, 2),
        (0.007, 0.292, 0.098, 0.091, 0.00, -1, 1.3, 2),
        (-0.139, -0.383, 0.047, 0.082, -0.26, 1, 0.8, 2),
        (0.139, -0.383, 0.047, 0.082, 0.26, 1, 0.8, 2),
        (0.005, -0.096, 0.096, 0.128, 0.00, -1, 1.4, 2),
    ),
    (  # A3C: oblique continuation of the LVOT plus a separate LA.
        (-0.107, -0.254, 0.113, 0.192, -0.04, -1, 1.6, 2),
        (-0.069, 0.355, 0.115, 0.104, 0.02, -1, 1.3, 0),
        (-0.111, 0.112, 0.090, 0.050, 0.06, 1, 0.7, 1),
        (0.088, 0.009, 0.115, 0.060, 0.90, -1, 1.05, 1),
        (0.219, 0.171, 0.112, 0.057, 0.90, -1, 1.40, 1),
        (0.317, 0.286, 0.098, 0.059, 0.90, -1, 1.00, 1),
        (0.303, 0.083, 0.118, 0.046, 0.90, 1, 1.25, 1),
        (0.148, 0.241, 0.115, 0.043, 0.90, 1, 1.20, 1),
        (0.256, 0.371, 0.080, 0.047, 0.90, 1, 0.75, 1),
        (-0.287, -0.226, 0.047, 0.139, -0.16, 1, 0.8, 2),
        (0.077, 0.329, 0.052, 0.103, -0.18, 1, 1.0, 2),
        (-0.071, 0.290, 0.098, 0.087, 0.00, -1, 1.2, 2),
    ),
    (  # A4C: LV and RV above two distinct atria.
        (0.158, -0.238, 0.105, 0.176, -0.18, -1, 1.4, 2),
        (-0.199, -0.168, 0.092, 0.128, 0.28, -1, 1.4, 2),
        (0.003, -0.174, 0.045, 0.152, -0.06, 1, 1.1, 2),
        (-0.188, -0.078, 0.093, 0.102, 0.23, -1, 1.2, 2),
        (-0.324, -0.119, 0.051, 0.107, 0.26, 1, 0.8, 2),
        (-0.207, 0.062, 0.083, 0.048, -0.07, 1, 1.0, 1),
        (-0.206, 0.284, 0.106, 0.092, 0.02, -1, 1.25, 0),
        (0.199, 0.317, 0.109, 0.098, 0.02, -1, 1.25, 0),
        (0.000, 0.241, 0.048, 0.112, 0.02, 1, 1.0, 2),
        (0.188, 0.101, 0.086, 0.046, 0.01, 1, 0.9, 1),
        (0.179, -0.124, 0.094, 0.104, -0.13, -1, 1.1, 2),
        (0.003, -0.051, 0.048, 0.107, -0.06, 1, 1.2, 2),
    ),
    (  # PSAX: an enclosed LV, including oblique wall support.
        (0.000, 0.040, 0.134, 0.130, 0.00, -1, 1.8, 0),
        (-0.077, 0.101, 0.075, 0.073, 0.00, -1, 0.8, 0),
        (0.078, 0.025, 0.077, 0.073, 0.00, -1, 0.8, 0),
        (-0.230, 0.040, 0.055, 0.103, 0.03, 1, 1.1, 2),
        (0.230, 0.040, 0.055, 0.103, -0.03, 1, 1.1, 2),
        (0.000, 0.047, 0.112, 0.127, 0.00, -1, 1.25, 2),
        (0.000, -0.178, 0.100, 0.055, 0.00, 1, 1.1, 1),
        (0.000, 0.265, 0.108, 0.057, 0.00, 1, 1.1, 1),
        (0.000, 0.044, 0.123, 0.108, 0.00, -1, 1.25, 1),
        (-0.167, 0.192, 0.086, 0.052, 0.77, 1, 0.95, 1),
        (0.161, 0.202, 0.086, 0.052, -0.77, 1, 0.95, 1),
        (0.002, 0.018, 0.076, 0.041, 0.05, 1, 0.55, 1),
    ),
    (  # PLAX: sustained dark long axis plus separate aorta and LA.
        (-0.215, -0.005, 0.216, 0.078, 0.12, -1, 1.7, 1),
        (0.285, -0.064, 0.121, 0.063, 0.11, -1, 1.2, 1),
        (0.274, 0.245, 0.111, 0.095, 0.06, -1, 1.2, 0),
        (-0.345, -0.021, 0.106, 0.074, 0.13, -1, 1.05, 1),
        (-0.143, 0.002, 0.121, 0.078, 0.13, -1, 1.25, 1),
        (0.039, 0.027, 0.096, 0.067, 0.13, -1, 0.95, 1),
        (-0.220, -0.155, 0.173, 0.049, 0.12, 1, 1.30, 1),
        (-0.225, 0.153, 0.176, 0.052, 0.12, 1, 1.30, 1),
        (-0.165, -0.293, 0.139, 0.058, 0.12, -1, 0.65, 1),
        (0.277, 0.068, 0.123, 0.047, 0.12, 1, 1.45, 1),
        (0.291, -0.171, 0.121, 0.045, 0.11, 1, 0.85, 1),
        (0.270, 0.247, 0.110, 0.090, 0.07, -1, 1.10, 1),
    ),
)

_KERNEL = 24
_CLASSES = 5
_MIX_CHANNELS = (1, 4, 4, 5)


def _poses(scales, tilts, aspects=(1.0,)):
    return tuple(
        (scale * aspect, scale / aspect, mirror, math.cos(tilt), math.sin(tilt))
        for scale in scales
        for mirror in (1.0, -1.0)
        for tilt in tilts
        for aspect in aspects
    )


_BASE_POSES = _poses((0.85, 1.0, 1.15), (-0.18, 0.0, 0.18))
_STRUCTURE_POSES = _poses((0.82, 1.0, 1.20), (-0.29, 0.0, 0.29))
_GEOMETRY_POSES = _poses((0.82, 1.0, 1.19), (-0.34, 0.0, 0.34), (0.88, 1.0, 1.14))
_LAYOUT_POSES = _poses((0.82, 1.0, 1.17), (-0.32, 0.0, 0.32), (0.92, 1.08))


class _TemplateBank(nn.Module):
    def __init__(self, n_parts, n_poses, mode):
        super().__init__()
        n = _CLASSES * n_poses
        m = _MIX_CHANNELS[mode]
        self.n_poses = n_poses
        self.mode = mode
        self.parts = nn.Conv3d(
            1, n * n_parts, (1, _KERNEL, _KERNEL),
            bias=False, dtype=torch.float32,
        )
        self.mix = nn.Conv3d(
            n * n_parts, n * m, 1, groups=n,
            bias=False, dtype=torch.float32,
        )
        if mode:
            self.readout = nn.Conv3d(
                n * m, n, 1, groups=n, bias=False, dtype=torch.float32,
            )
        self.spatial_pool = (
            nn.AvgPool3d((1, 2, 2), stride=1) if mode >= 2 else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.mix(torch.tanh(self.parts(x)))
        if self.mode:
            z = self.readout(F.relu(z))
        z = self.spatial_pool(z)
        # Select a single position and pose after pooling clip-level evidence.
        z = z.unflatten(1, (_CLASSES, self.n_poses))
        return z.mean(dim=3).amax(dim=(2, 3, 4))


class _EchoViewNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = nn.AvgPool3d((4, 8, 8))
        self.base = _TemplateBank(5, len(_BASE_POSES), 0)
        self.structure = _TemplateBank(8, len(_STRUCTURE_POSES), 1)
        self.geometry = _TemplateBank(10, len(_GEOMETRY_POSES), 2)
        self.layout = _TemplateBank(12, len(_LAYOUT_POSES), 3)
        self.head = nn.Linear(4 * _CLASSES, _CLASSES, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.pool(x.unsqueeze(1))
        features = torch.cat(
            (self.base(z), self.structure(z), self.geometry(z), self.layout(z)),
            dim=1,
        )
        return self.head(features).float()


def build_model() -> nn.Module:
    """Construct the network. Call set_weights before inference."""
    return _EchoViewNet()


def _unit_sum(x, dim):
    return x / x.sum(dim=dim, keepdim=True).clamp_min(1e-12)


def _fill_bank(bank, specification, poses, gain):
    device = bank.parts.weight.device
    rows = torch.tensor(specification, device=device, dtype=torch.float32)
    pose = torch.tensor(poses, device=device, dtype=torch.float32)
    axis = (
        torch.arange(_KERNEL, device=device, dtype=torch.float32)
        - (_KERNEL - 1) / 2
    ) * (2.0 / 28.0)
    y, x = torch.meshgrid(axis, axis, indexing="ij")

    scale_x, scale_y, mirror, c, s = (
        q[:, None, None] for q in pose.unbind(-1)
    )
    u = ((c * x + s * y) * mirror / scale_x)[None, :, None]
    v = ((-s * x + c * y) / scale_y)[None, :, None]

    cx, cy, sx, sy, angle, sign = (
        q[:, None, :, None, None] for q in rows[..., :6].unbind(-1)
    )
    dx, dy = u - cx, v - cy
    c, s = angle.cos(), angle.sin()
    rx = (c * dx + s * dy) / sx
    ry = (-s * dx + c * dy) / sy
    r2 = rx.square() + ry.square()
    center = _unit_sum(torch.exp(-0.5 * r2), (-2, -1))
    ring = torch.exp(-0.5 * ((r2.sqrt() - 1.8) / 0.48).square())
    surround = _unit_sum(ring, (-2, -1))

    if bank.mode >= 2:
        if bank.mode == 2:
            along_x = sx >= sy
        else:
            kind = rows[:, None, :, None, None, 7]
            along_x = kind == 1
        short = torch.where(along_x, ry, rx)
        long = torch.where(along_x, rx, ry)
        flanks = _unit_sum(
            torch.exp(
                -0.5 * ((long / 1.10).square()
                        + ((short.abs() - 1.95) / 0.62).square())
            ),
            (-2, -1),
        )
        if bank.mode == 2:
            ratio = torch.maximum(sx / sy, sy / sx)
            blend = 0.60 * ((ratio - 1.15) / 1.6).clamp(0.0, 1.0)
        else:
            blend = 0.80 * (kind != 0).to(rows.dtype)
        surround = (1.0 - blend) * surround + blend * flanks

    kernels = gain * sign * (center - surround)
    bank.parts.weight.copy_(kernels.reshape_as(bank.parts.weight))

    weights = rows[..., 6]
    if bank.mode == 0:
        mix = _unit_sum(weights, -1).unsqueeze(1)
        readout = None
    elif bank.mode == 1:
        a = _unit_sum(weights[:, :4], -1)
        b = _unit_sum(weights[:, 4:], -1)
        total = torch.cat((0.62 * a, 0.38 * b), dim=-1)
        delta = torch.cat((a, -b), dim=-1)
        mix = torch.stack((total, -total, delta, -delta), dim=1)
        readout = (1.0, -1.0, -0.12, -0.12)
    else:
        if bank.mode == 2:
            sizes = (4, 3, 3)
            fractions = (0.40, 0.32, 0.28)
            readout = (1.0, -1.0, -0.14, -0.14)
        else:
            sizes = (3, 3, 3, 3)
            fractions = (0.30, 0.27, 0.25, 0.18)
            readout = (1.0, -1.0, -0.15, -0.15, -0.11)
        groups = tuple(_unit_sum(g, -1) for g in weights.split(sizes, dim=-1))
        total = torch.cat(tuple(f * g for f, g in zip(fractions, groups)), dim=-1)
        channels = [total, -total]
        # Discount a strong context match if its specific supporting cues
        # are absent at the same pose. Each comparison is a convolution.
        for target in range(1, len(groups)):
            channels.append(torch.cat(tuple(
                g if i == 0 else -g if i == target else torch.zeros_like(g)
                for i, g in enumerate(groups)
            ), dim=-1))
        mix = torch.stack(channels, dim=1)

    mix = mix[:, None].expand(-1, len(poses), -1, -1)
    bank.mix.weight.copy_(mix.reshape_as(bank.mix.weight))
    if readout is not None:
        w = rows.new_tensor(readout).view(1, -1, 1, 1, 1)
        bank.readout.weight.copy_(w.expand_as(bank.readout.weight))


def set_weights(model: nn.Module) -> None:
    """Set every parameter analytically, with no data or optimization."""
    with torch.no_grad():
        _fill_bank(model.base, _BASE, _BASE_POSES, gain=10.0)
        _fill_bank(model.structure, _STRUCTURE, _STRUCTURE_POSES, gain=9.0)
        _fill_bank(model.geometry, _GEOMETRY, _GEOMETRY_POSES, gain=9.0)
        _fill_bank(model.layout, _LAYOUT, _LAYOUT_POSES, gain=8.5)

        eye = torch.eye(_CLASSES, device=model.head.weight.device, dtype=torch.float32)
        model.head.weight.copy_(
            torch.cat((0.60 * eye, 0.40 * eye, 0.12 * eye, 0.24 * eye), dim=1)
        )
        model.head.bias.copy_(
            model.head.bias.new_tensor((-0.030, 0.047, 0.000, -0.011, 0.033))
        )
```

</details>

## Round 4

<details><summary>Prompt</summary>

Results of round 3 (you have 2 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `views`: balanced accuracy 0.470 (chance 0.200), accuracy 0.470
class            recall    clips you assigned to it
A2C               0.483                          64
A3C               0.400                          66
A4C               0.433                          54
PSAX Mitral       0.467                          64
PLAX Standard     0.567                          52
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        29            12            16             3             0
A3C                        21            24             5             9             1
A4C                        12            14            26             8             0
PSAX Mitral                 1             9             5            28            17
PLAX Standard               1             7             2            16            34

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

The last two revisions tied at 47.0%, so I replaced the newer template banks rather than adding another similar one. This version keeps the two original banks and adds direct chamber-to-wall comparisons, with a small motion cue that tests whether those contrasts change across the clip.

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# Class order: A2C, A3C, A4C, PSAX Mitral, PLAX Standard.
# Coordinates are relative to the template center; positive y is downward.
# Rows: (x, y, sigma_x, sigma_y, angle, polarity, weight).
_BASE = (
    (
        (0.00, -0.22, 0.12, 0.22, 0.05, -1, 2.8),
        (0.02, 0.36, 0.12, 0.11, 0.00, -1, 1.7),
        (-0.21, -0.23, 0.04, 0.16, -0.17, 1, 1.1),
        (0.21, -0.23, 0.04, 0.16, 0.17, 1, 1.1),
        (0.01, 0.12, 0.11, 0.04, 0.00, 1, 0.7),
    ),
    (
        (-0.13, -0.22, 0.12, 0.20, 0.10, -1, 2.2),
        (0.01, 0.36, 0.12, 0.10, 0.00, -1, 1.4),
        (0.15, -0.03, 0.14, 0.06, 0.48, -1, 1.8),
        (0.35, 0.10, 0.08, 0.06, 0.48, -1, 1.0),
        (0.24, 0.20, 0.13, 0.04, 0.48, 1, 1.0),
    ),
    (
        (0.18, -0.22, 0.11, 0.20, -0.14, -1, 1.9),
        (-0.23, -0.19, 0.10, 0.15, 0.25, -1, 1.7),
        (0.24, 0.35, 0.10, 0.11, 0.00, -1, 1.3),
        (-0.24, 0.32, 0.10, 0.11, 0.00, -1, 1.3),
        (-0.02, -0.18, 0.04, 0.17, -0.06, 1, 1.2),
    ),
    (
        (0.00, 0.02, 0.17, 0.16, 0.00, -1, 2.9),
        (0.00, 0.01, 0.11, 0.035, 0.00, 1, 1.3),
        (-0.29, 0.02, 0.045, 0.10, 0.00, 1, 0.9),
        (0.29, 0.02, 0.045, 0.10, 0.00, 1, 0.9),
        (0.00, 0.31, 0.11, 0.045, 0.00, 1, 0.8),
    ),
    (
        (-0.20, -0.02, 0.22, 0.10, 0.32, -1, 2.6),
        (0.31, -0.02, 0.11, 0.06, 0.30, -1, 1.3),
        (0.29, 0.28, 0.11, 0.09, 0.10, -1, 1.4),
        (-0.19, -0.31, 0.16, 0.06, 0.26, -1, 0.8),
        (-0.10, -0.19, 0.20, 0.04, 0.32, 1, 1.3),
    ),
)

_STRUCTURE = (
    (
        (-0.01, -0.25, 0.115, 0.215, 0.05, -1, 2.60),
        (0.02, 0.34, 0.130, 0.105, 0.05, -1, 1.75),
        (0.00, 0.09, 0.100, 0.045, 0.04, 1, 0.65),
        (0.00, -0.04, 0.105, 0.100, 0.04, -1, 0.75),
        (-0.20, -0.23, 0.048, 0.155, -0.16, 1, 1.25),
        (0.20, -0.23, 0.048, 0.155, 0.16, 1, 1.25),
        (-0.19, 0.17, 0.055, 0.105, 0.03, 1, 0.65),
        (0.20, 0.17, 0.055, 0.105, -0.03, 1, 0.65),
    ),
    (
        (-0.14, -0.24, 0.118, 0.200, -0.12, -1, 2.00),
        (-0.04, 0.34, 0.122, 0.105, 0.00, -1, 1.25),
        (0.12, 0.02, 0.143, 0.063, 0.72, -1, 1.65),
        (0.32, 0.21, 0.103, 0.065, 0.72, -1, 1.25),
        (0.31, 0.067, 0.127, 0.047, 0.72, 1, 1.10),
        (0.20, 0.225, 0.117, 0.047, 0.72, 1, 1.20),
        (-0.33, -0.20, 0.044, 0.149, -0.16, 1, 0.75),
        (0.10, -0.18, 0.041, 0.135, -0.28, 1, 0.75),
    ),
    (
        (0.18, -0.24, 0.108, 0.195, -0.16, -1, 1.75),
        (-0.20, -0.17, 0.096, 0.149, 0.29, -1, 1.60),
        (0.22, 0.34, 0.105, 0.110, 0.00, -1, 1.20),
        (-0.23, 0.30, 0.105, 0.103, 0.00, -1, 1.20),
        (-0.005, -0.18, 0.042, 0.158, -0.05, 1, 1.70),
        (0.005, 0.26, 0.046, 0.115, 0.06, 1, 0.65),
        (0.21, 0.095, 0.093, 0.045, 0.03, 1, 0.70),
        (-0.20, 0.075, 0.081, 0.045, -0.06, 1, 0.65),
    ),
    (
        (0.00, 0.03, 0.151, 0.144, 0.00, -1, 3.00),
        (0.00, 0.01, 0.102, 0.044, 0.00, 1, 0.75),
        (-0.065, 0.123, 0.074, 0.063, 0.20, -1, 0.75),
        (0.065, -0.080, 0.072, 0.063, -0.20, -1, 0.75),
        (-0.25, 0.035, 0.054, 0.112, -0.04, 1, 1.10),
        (0.25, 0.035, 0.054, 0.112, 0.04, 1, 1.10),
        (0.00, -0.202, 0.104, 0.048, 0.00, 1, 1.08),
        (0.00, 0.266, 0.115, 0.052, 0.00, 1, 1.15),
    ),
    (
        (-0.19, -0.018, 0.225, 0.095, 0.24, -1, 2.65),
        (0.31, -0.035, 0.126, 0.062, 0.18, -1, 1.40),
        (0.28, 0.254, 0.122, 0.087, 0.10, -1, 1.45),
        (-0.17, -0.305, 0.159, 0.057, 0.23, -1, 0.65),
        (-0.16, -0.178, 0.185, 0.043, 0.24, 1, 1.38),
        (-0.20, 0.154, 0.188, 0.049, 0.24, 1, 1.42),
        (0.29, 0.089, 0.140, 0.044, 0.17, 1, 1.00),
        (0.31, -0.151, 0.133, 0.042, 0.18, 1, 0.72),
    ),
)

# Gaussian regions for direct spatial comparisons.
# Rows: (x, y, sigma_x, sigma_y, angle).
_REGIONS = (
    (  # A2C: LV, LA, LV walls, mitral interface, LA walls, apex, basal LV.
        (0.00, -0.24, 0.101, 0.151, 0.03),
        (0.02, 0.34, 0.106, 0.094, 0.00),
        (-0.19, -0.24, 0.053, 0.129, -0.19),
        (0.19, -0.24, 0.053, 0.129, 0.19),
        (0.01, 0.12, 0.102, 0.047, 0.02),
        (-0.17, 0.23, 0.056, 0.105, -0.11),
        (0.20, 0.22, 0.066, 0.111, 0.11),
        (0.00, -0.48, 0.084, 0.052, 0.00),
        (0.01, -0.05, 0.094, 0.086, 0.02),
    ),
    (  # A3C: LV, LA, proximal LVOT, root lumen, and adjacent interfaces.
        (-0.13, -0.25, 0.111, 0.161, -0.08),
        (-0.06, 0.35, 0.101, 0.093, 0.00),
        (0.10, 0.015, 0.103, 0.060, 0.66),
        (0.29, 0.146, 0.103, 0.062, 0.66),
        (-0.32, -0.22, 0.049, 0.139, -0.18),
        (-0.11, 0.124, 0.080, 0.052, 0.03),
        (0.28, 0.000, 0.122, 0.050, 0.66),
        (0.18, 0.233, 0.105, 0.051, 0.66),
        (0.066, -0.21, 0.053, 0.113, -0.24),
    ),
    (  # A4C: paired ventricles, paired atria, septa, and valve interfaces.
        (0.173, -0.23, 0.097, 0.154, -0.15),
        (-0.195, -0.16, 0.091, 0.113, 0.26),
        (0.220, 0.33, 0.103, 0.096, 0.00),
        (-0.215, 0.29, 0.105, 0.090, 0.00),
        (0.003, -0.18, 0.044, 0.137, -0.05),
        (0.001, 0.25, 0.051, 0.110, 0.03),
        (0.191, 0.107, 0.085, 0.046, 0.01),
        (-0.194, 0.074, 0.081, 0.046, -0.04),
        (-0.335, -0.11, 0.055, 0.100, 0.20),
    ),
    (  # PSAX: lateral and depth-wise boundaries of the same compact lumen.
        (0.00, 0.043, 0.110, 0.104, 0.00),
        (-0.23, 0.036, 0.061, 0.100, 0.00),
        (0.23, 0.036, 0.061, 0.100, 0.00),
        (0.00, -0.19, 0.097, 0.057, 0.00),
        (0.00, 0.267, 0.105, 0.060, 0.00),
        (-0.170, 0.202, 0.093, 0.056, 0.70),
        (0.170, 0.202, 0.093, 0.056, -0.70),
        (-0.061, 0.107, 0.067, 0.063, 0.00),
        (0.060, -0.018, 0.067, 0.064, 0.00),
    ),
    (  # PLAX: two LV samples along its axis, aortic lumen, and deeper LA.
        (-0.33, -0.047, 0.094, 0.073, 0.17),
        (-0.091, 0.001, 0.105, 0.075, 0.17),
        (0.295, -0.027, 0.103, 0.056, 0.15),
        (0.272, 0.239, 0.104, 0.084, 0.08),
        (-0.23, -0.166, 0.168, 0.053, 0.17),
        (-0.21, 0.151, 0.180, 0.053, 0.17),
        (0.275, 0.089, 0.115, 0.046, 0.13),
        (0.288, -0.143, 0.111, 0.048, 0.13),
        (0.068, 0.111, 0.070, 0.050, 0.15),
    ),
)

# Each pair is (brighter_region, darker_region).
# In order, four groups of three comparisons must agree at the same pose.
_PAIRS = (
    ((2, 0), (3, 0), (7, 0), (4, 1), (5, 1), (6, 1),
     (2, 8), (3, 8), (4, 8), (5, 8), (6, 8), (4, 0)),
    ((4, 0), (8, 0), (5, 1), (6, 2), (7, 2), (6, 3),
     (7, 3), (8, 2), (7, 1), (5, 0), (4, 2), (6, 1)),
    ((4, 0), (4, 1), (8, 1), (5, 2), (5, 3), (7, 3),
     (6, 0), (6, 2), (7, 1), (7, 3), (6, 2), (4, 1)),
    ((1, 0), (2, 0), (1, 7), (3, 0), (4, 0), (4, 8),
     (5, 7), (6, 7), (2, 8), (3, 8), (5, 0), (6, 0)),
    ((4, 0), (5, 0), (4, 1), (5, 1), (8, 1), (5, 0),
     (6, 2), (7, 2), (8, 2), (6, 3), (8, 3), (6, 2)),
)

# Relative preference for changes at interfaces rather than uniform
# variation across all comparisons. Centered independently for each class.
_MOTION = (
    (0, 0, 0, 1, 0, 0, 1, 1, 2, 0, 0, 2),
    (0, 0, 1, 1, 1, 0, 1, 0, 1, 2, 0, 0),
    (1, 1, 0, 0, 0, 1, 2, 2, 2, 2, 1, 0),
    (1, 1, 1, 1, 1, 1, 2, 2, 0, 0, 1, 1),
    (0, 1, 0, 1, 2, 0, 1, 0, 2, 0, 2, 1),
)

_CLASSES = 5
_KERNEL = 24
_N_PAIRS = 12


def _poses(scales, tilts, aspects=(1.0,)):
    return tuple(
        (scale * aspect, scale / aspect, mirror, math.cos(tilt), math.sin(tilt))
        for scale in scales
        for mirror in (1.0, -1.0)
        for tilt in tilts
        for aspect in aspects
    )


_BASE_POSES = _poses((0.85, 1.0, 1.15), (-0.18, 0.0, 0.18))
_STRUCTURE_POSES = _poses((0.82, 1.0, 1.20), (-0.29, 0.0, 0.29))
_PAIR_POSES = _poses((0.82, 1.0, 1.18), (-0.33, 0.0, 0.33), (0.90, 1.10))


def _conv(in_channels, out_channels, kernel_size, groups=1):
    return nn.Conv3d(
        in_channels, out_channels, kernel_size,
        groups=groups, bias=False, dtype=torch.float32,
    )


class _LandmarkBank(nn.Module):
    def __init__(self, n_parts, n_poses, coupled):
        super().__init__()
        self.n_poses = n_poses
        self.coupled = coupled
        n = _CLASSES * n_poses
        self.parts = _conv(1, n * n_parts, (1, _KERNEL, _KERNEL))
        self.mix = _conv(n * n_parts, n * (4 if coupled else 1), 1, groups=n)
        if coupled:
            self.readout = _conv(n * 4, n, 1, groups=n)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.mix(torch.tanh(self.parts(x)))
        if self.coupled:
            z = self.readout(F.relu(z))
        z = z.unflatten(1, (_CLASSES, self.n_poses))
        return z.mean(dim=3).amax(dim=(2, 3, 4))


class _PairBank(nn.Module):
    def __init__(self, n_poses):
        super().__init__()
        self.n_poses = n_poses
        self.n_templates = n = _CLASSES * n_poses
        self.parts = _conv(1, n * _N_PAIRS, (1, _KERNEL, _KERNEL))
        self.mix = _conv(n * 2 * _N_PAIRS, n * 6, 1, groups=n)
        self.readout = _conv(n * 6, n, 1, groups=n)
        self.pool = nn.AvgPool3d((1, 2, 2), stride=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.tanh(self.parts(x))
        z = z.unflatten(1, (self.n_templates, _N_PAIRS))
        # Axes: B, template, pair, time, y, x. First differences of
        # filter responses do not depend on the sign of the cardiac phase.
        appearance = z.mean(dim=3, keepdim=True)
        change = (z[:, :, :, 1:] - z[:, :, :, :-1]).abs().mean(dim=3, keepdim=True)
        z = torch.cat((appearance, change), dim=2).flatten(1, 2)
        z = self.pool(self.readout(F.relu(self.mix(z))))
        return z.unflatten(1, (_CLASSES, self.n_poses)).amax(dim=(2, 3, 4, 5))


class _EchoViewNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = nn.AvgPool3d((2, 8, 8))
        self.temporal_pool = nn.AvgPool3d((2, 1, 1))
        self.base = _LandmarkBank(5, len(_BASE_POSES), coupled=False)
        self.structure = _LandmarkBank(8, len(_STRUCTURE_POSES), coupled=True)
        self.pairs = _PairBank(len(_PAIR_POSES))
        self.head = nn.Linear(3 * _CLASSES, _CLASSES, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.pool(x.unsqueeze(1))
        slow = self.temporal_pool(z)
        features = torch.cat(
            (self.base(slow), self.structure(slow), self.pairs(z)), dim=1
        )
        return self.head(features).float()


def build_model() -> nn.Module:
    """Construct the network. Call set_weights before inference."""
    return _EchoViewNet()


def _unit_sum(x, dim):
    return x / x.sum(dim=dim, keepdim=True).clamp_min(1e-12)


def _radius_squared(regions, poses):
    device = regions.device
    pose = torch.tensor(poses, device=device, dtype=torch.float32)
    axis = (
        torch.arange(_KERNEL, device=device, dtype=torch.float32)
        - (_KERNEL - 1) / 2
    ) * (2.0 / 28.0)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    sx_pose, sy_pose, mirror, c, s = (a[:, None, None] for a in pose.unbind(-1))
    u = ((c * x + s * y) * mirror / sx_pose)[None, :, None]
    v = ((-s * x + c * y) / sy_pose)[None, :, None]
    cx, cy, sx, sy, angle = (
        a[:, None, :, None, None] for a in regions.unbind(-1)
    )
    dx, dy = u - cx, v - cy
    c, s = angle.cos(), angle.sin()
    return ((c * dx + s * dy) / sx).square() + ((-s * dx + c * dy) / sy).square()


def _fill_landmarks(bank, specification, poses, gain):
    rows = torch.tensor(specification, device=bank.parts.weight.device, dtype=torch.float32)
    r2 = _radius_squared(rows[..., :5], poses)
    center = _unit_sum(torch.exp(-0.5 * r2), (-2, -1))
    ring = _unit_sum(torch.exp(-0.5 * ((r2.sqrt() - 1.8) / 0.48).square()), (-2, -1))
    sign = rows[:, None, :, 5, None, None]
    bank.parts.weight.copy_((gain * sign * (center - ring)).reshape_as(bank.parts.weight))

    scores = rows[..., 6]
    if bank.coupled:
        a = _unit_sum(scores[:, :4], -1)
        b = _unit_sum(scores[:, 4:], -1)
        total = torch.cat((0.62 * a, 0.38 * b), dim=-1)
        delta = torch.cat((a, -b), dim=-1)
        mix = torch.stack((total, -total, delta, -delta), dim=1)
        w = rows.new_tensor((1.0, -1.0, -0.12, -0.12)).view(1, 4, 1, 1, 1)
        bank.readout.weight.copy_(w.expand_as(bank.readout.weight))
    else:
        mix = _unit_sum(scores, -1).unsqueeze(1)
    mix = mix[:, None].expand(-1, len(poses), -1, -1)
    bank.mix.weight.copy_(mix.reshape_as(bank.mix.weight))


def _fill_pairs(bank):
    device = bank.parts.weight.device
    rows = torch.tensor(_REGIONS, device=device, dtype=torch.float32)
    pairs = torch.tensor(_PAIRS, device=device, dtype=torch.long)
    r2 = _radius_squared(rows, _PAIR_POSES)
    blobs = _unit_sum(torch.exp(-0.5 * r2), (-2, -1))

    def select(indices):
        index = indices[:, None, :, None, None].expand(
            -1, bank.n_poses, -1, _KERNEL, _KERNEL
        )
        return blobs.gather(2, index)

    # Direct zero-sum comparisons between independently shaped regions.
    kernels = 7.0 * (select(pairs[..., 0]) - select(pairs[..., 1]))
    bank.parts.weight.copy_(kernels.reshape_as(bank.parts.weight))

    group_mean = torch.eye(4, device=device, dtype=torch.float32).repeat_interleave(
        3, dim=1
    ) / 3.0
    group_weights = rows.new_tensor((0.30, 0.27, 0.25, 0.18))
    total = group_weights @ group_mean
    total = total.expand(_CLASSES, -1)

    motion = rows.new_tensor(_MOTION)
    motion = motion - motion.mean(dim=-1, keepdim=True)
    motion = 0.20 * motion / motion.abs().sum(dim=-1, keepdim=True).clamp_min(1e-12)
    score = torch.cat((total, motion), dim=-1)

    # The first two channels carry a signed score through ReLU. The last
    # four discount a candidate if one group falls below its spatial mean.
    deficit = total[:, None, :] - group_mean[None, :, :]
    deficit = torch.cat((deficit, torch.zeros_like(deficit)), dim=-1)
    mix = torch.cat((score[:, None], -score[:, None], deficit), dim=1)
    mix = mix[:, None].expand(-1, bank.n_poses, -1, -1)
    bank.mix.weight.copy_(mix.reshape_as(bank.mix.weight))
    readout = rows.new_tensor((1.0, -1.0, -0.16, -0.16, -0.16, -0.16))
    bank.readout.weight.copy_(readout.view(1, 6, 1, 1, 1).expand_as(bank.readout.weight))


def set_weights(model: nn.Module) -> None:
    """Set every parameter analytically, without training or pretrained weights."""
    with torch.no_grad():
        _fill_landmarks(model.base, _BASE, _BASE_POSES, 10.0)
        _fill_landmarks(model.structure, _STRUCTURE, _STRUCTURE_POSES, 9.0)
        _fill_pairs(model.pairs)

        eye = torch.eye(_CLASSES, device=model.head.weight.device, dtype=torch.float32)
        model.head.weight.copy_(torch.cat((0.60 * eye, 0.40 * eye, 0.32 * eye), dim=1))
        model.head.bias.copy_(
            model.head.bias.new_tensor((-0.025, 0.037, 0.000, -0.006, 0.039))
        )
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.430 (chance 0.200), accuracy 0.430
class            recall    clips you assigned to it
A2C               0.417                          52
A3C               0.200                          27
A4C               0.350                          55
PSAX Mitral       0.700                         117
PLAX Standard     0.483                          49
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        25             6            17             9             3
A3C                        14            12            11            21             2
A4C                        12             4            21            20             3
PSAX Mitral                 0             2             4            42            12
PLAX Standard               1             3             2            25            29
```

</details>

<details><summary>Code written: model.py</summary>

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# Class order: A2C, A3C, A4C, PSAX Mitral, PLAX Standard.
# Coordinates are relative to the template center; positive y is downward.
# Rows: (x, y, sigma_x, sigma_y, angle, polarity, weight).
_BASE = (
    (
        (0.00, -0.22, 0.12, 0.22, 0.05, -1, 2.8),
        (0.02, 0.36, 0.12, 0.11, 0.00, -1, 1.7),
        (-0.21, -0.23, 0.04, 0.16, -0.17, 1, 1.1),
        (0.21, -0.23, 0.04, 0.16, 0.17, 1, 1.1),
        (0.01, 0.12, 0.11, 0.04, 0.00, 1, 0.7),
    ),
    (
        (-0.13, -0.22, 0.12, 0.20, 0.10, -1, 2.2),
        (0.01, 0.36, 0.12, 0.10, 0.00, -1, 1.4),
        (0.15, -0.03, 0.14, 0.06, 0.48, -1, 1.8),
        (0.35, 0.10, 0.08, 0.06, 0.48, -1, 1.0),
        (0.24, 0.20, 0.13, 0.04, 0.48, 1, 1.0),
    ),
    (
        (0.18, -0.22, 0.11, 0.20, -0.14, -1, 1.9),
        (-0.23, -0.19, 0.10, 0.15, 0.25, -1, 1.7),
        (0.24, 0.35, 0.10, 0.11, 0.00, -1, 1.3),
        (-0.24, 0.32, 0.10, 0.11, 0.00, -1, 1.3),
        (-0.02, -0.18, 0.04, 0.17, -0.06, 1, 1.2),
    ),
    (
        (0.00, 0.02, 0.17, 0.16, 0.00, -1, 2.9),
        (0.00, 0.01, 0.11, 0.035, 0.00, 1, 1.3),
        (-0.29, 0.02, 0.045, 0.10, 0.00, 1, 0.9),
        (0.29, 0.02, 0.045, 0.10, 0.00, 1, 0.9),
        (0.00, 0.31, 0.11, 0.045, 0.00, 1, 0.8),
    ),
    (
        (-0.20, -0.02, 0.22, 0.10, 0.32, -1, 2.6),
        (0.31, -0.02, 0.11, 0.06, 0.30, -1, 1.3),
        (0.29, 0.28, 0.11, 0.09, 0.10, -1, 1.4),
        (-0.19, -0.31, 0.16, 0.06, 0.26, -1, 0.8),
        (-0.10, -0.19, 0.20, 0.04, 0.32, 1, 1.3),
    ),
)

_STRUCTURE = (
    (
        (-0.01, -0.25, 0.115, 0.215, 0.05, -1, 2.60),
        (0.02, 0.34, 0.130, 0.105, 0.05, -1, 1.75),
        (0.00, 0.09, 0.100, 0.045, 0.04, 1, 0.65),
        (0.00, -0.04, 0.105, 0.100, 0.04, -1, 0.75),
        (-0.20, -0.23, 0.048, 0.155, -0.16, 1, 1.25),
        (0.20, -0.23, 0.048, 0.155, 0.16, 1, 1.25),
        (-0.19, 0.17, 0.055, 0.105, 0.03, 1, 0.65),
        (0.20, 0.17, 0.055, 0.105, -0.03, 1, 0.65),
    ),
    (
        (-0.14, -0.24, 0.118, 0.200, -0.12, -1, 2.00),
        (-0.04, 0.34, 0.122, 0.105, 0.00, -1, 1.25),
        (0.12, 0.02, 0.143, 0.063, 0.72, -1, 1.65),
        (0.32, 0.21, 0.103, 0.065, 0.72, -1, 1.25),
        (0.31, 0.067, 0.127, 0.047, 0.72, 1, 1.10),
        (0.20, 0.225, 0.117, 0.047, 0.72, 1, 1.20),
        (-0.33, -0.20, 0.044, 0.149, -0.16, 1, 0.75),
        (0.10, -0.18, 0.041, 0.135, -0.28, 1, 0.75),
    ),
    (
        (0.18, -0.24, 0.108, 0.195, -0.16, -1, 1.75),
        (-0.20, -0.17, 0.096, 0.149, 0.29, -1, 1.60),
        (0.22, 0.34, 0.105, 0.110, 0.00, -1, 1.20),
        (-0.23, 0.30, 0.105, 0.103, 0.00, -1, 1.20),
        (-0.005, -0.18, 0.042, 0.158, -0.05, 1, 1.70),
        (0.005, 0.26, 0.046, 0.115, 0.06, 1, 0.65),
        (0.21, 0.095, 0.093, 0.045, 0.03, 1, 0.70),
        (-0.20, 0.075, 0.081, 0.045, -0.06, 1, 0.65),
    ),
    (
        (0.00, 0.03, 0.151, 0.144, 0.00, -1, 3.00),
        (0.00, 0.01, 0.102, 0.044, 0.00, 1, 0.75),
        (-0.065, 0.123, 0.074, 0.063, 0.20, -1, 0.75),
        (0.065, -0.080, 0.072, 0.063, -0.20, -1, 0.75),
        (-0.25, 0.035, 0.054, 0.112, -0.04, 1, 1.10),
        (0.25, 0.035, 0.054, 0.112, 0.04, 1, 1.10),
        (0.00, -0.202, 0.104, 0.048, 0.00, 1, 1.08),
        (0.00, 0.266, 0.115, 0.052, 0.00, 1, 1.15),
    ),
    (
        (-0.19, -0.018, 0.225, 0.095, 0.24, -1, 2.65),
        (0.31, -0.035, 0.126, 0.062, 0.18, -1, 1.40),
        (0.28, 0.254, 0.122, 0.087, 0.10, -1, 1.45),
        (-0.17, -0.305, 0.159, 0.057, 0.23, -1, 0.65),
        (-0.16, -0.178, 0.185, 0.043, 0.24, 1, 1.38),
        (-0.20, 0.154, 0.188, 0.049, 0.24, 1, 1.42),
        (0.29, 0.089, 0.140, 0.044, 0.17, 1, 1.00),
        (0.31, -0.151, 0.133, 0.042, 0.18, 1, 0.72),
    ),
)

# Gaussian regions for direct spatial comparisons.
# Rows: (x, y, sigma_x, sigma_y, angle).
_REGIONS = (
    (  # A2C: LV, LA, LV walls, mitral interface, LA walls, apex, basal LV.
        (0.00, -0.24, 0.101, 0.151, 0.03),
        (0.02, 0.34, 0.106, 0.094, 0.00),
        (-0.19, -0.24, 0.053, 0.129, -0.19),
        (0.19, -0.24, 0.053, 0.129, 0.19),
        (0.01, 0.12, 0.102, 0.047, 0.02),
        (-0.17, 0.23, 0.056, 0.105, -0.11),
        (0.20, 0.22, 0.066, 0.111, 0.11),
        (0.00, -0.48, 0.084, 0.052, 0.00),
        (0.01, -0.05, 0.094, 0.086, 0.02),
    ),
    (  # A3C: LV, LA, proximal LVOT, root lumen, and adjacent interfaces.
        (-0.13, -0.25, 0.111, 0.161, -0.08),
        (-0.06, 0.35, 0.101, 0.093, 0.00),
        (0.10, 0.015, 0.103, 0.060, 0.66),
        (0.29, 0.146, 0.103, 0.062, 0.66),
        (-0.32, -0.22, 0.049, 0.139, -0.18),
        (-0.11, 0.124, 0.080, 0.052, 0.03),
        (0.28, 0.000, 0.122, 0.050, 0.66),
        (0.18, 0.233, 0.105, 0.051, 0.66),
        (0.066, -0.21, 0.053, 0.113, -0.24),
    ),
    (  # A4C: paired ventricles, paired atria, septa, and valve interfaces.
        (0.173, -0.23, 0.097, 0.154, -0.15),
        (-0.195, -0.16, 0.091, 0.113, 0.26),
        (0.220, 0.33, 0.103, 0.096, 0.00),
        (-0.215, 0.29, 0.105, 0.090, 0.00),
        (0.003, -0.18, 0.044, 0.137, -0.05),
        (0.001, 0.25, 0.051, 0.110, 0.03),
        (0.191, 0.107, 0.085, 0.046, 0.01),
        (-0.194, 0.074, 0.081, 0.046, -0.04),
        (-0.335, -0.11, 0.055, 0.100, 0.20),
    ),
    (  # PSAX: lateral and depth-wise boundaries of the same compact lumen.
        (0.00, 0.043, 0.110, 0.104, 0.00),
        (-0.23, 0.036, 0.061, 0.100, 0.00),
        (0.23, 0.036, 0.061, 0.100, 0.00),
        (0.00, -0.19, 0.097, 0.057, 0.00),
        (0.00, 0.267, 0.105, 0.060, 0.00),
        (-0.170, 0.202, 0.093, 0.056, 0.70),
        (0.170, 0.202, 0.093, 0.056, -0.70),
        (-0.061, 0.107, 0.067, 0.063, 0.00),
        (0.060, -0.018, 0.067, 0.064, 0.00),
    ),
    (  # PLAX: two LV samples along its axis, aortic lumen, and deeper LA.
        (-0.33, -0.047, 0.094, 0.073, 0.17),
        (-0.091, 0.001, 0.105, 0.075, 0.17),
        (0.295, -0.027, 0.103, 0.056, 0.15),
        (0.272, 0.239, 0.104, 0.084, 0.08),
        (-0.23, -0.166, 0.168, 0.053, 0.17),
        (-0.21, 0.151, 0.180, 0.053, 0.17),
        (0.275, 0.089, 0.115, 0.046, 0.13),
        (0.288, -0.143, 0.111, 0.048, 0.13),
        (0.068, 0.111, 0.070, 0.050, 0.15),
    ),
)

# Each pair is (brighter_region, darker_region).
# In order, four groups of three comparisons must agree at the same pose.
_PAIRS = (
    ((2, 0), (3, 0), (7, 0), (4, 1), (5, 1), (6, 1),
     (2, 8), (3, 8), (4, 8), (5, 8), (6, 8), (4, 0)),
    ((4, 0), (8, 0), (5, 1), (6, 2), (7, 2), (6, 3),
     (7, 3), (8, 2), (7, 1), (5, 0), (4, 2), (6, 1)),
    ((4, 0), (4, 1), (8, 1), (5, 2), (5, 3), (7, 3),
     (6, 0), (6, 2), (7, 1), (7, 3), (6, 2), (4, 1)),
    ((1, 0), (2, 0), (1, 7), (3, 0), (4, 0), (4, 8),
     (5, 7), (6, 7), (2, 8), (3, 8), (5, 0), (6, 0)),
    ((4, 0), (5, 0), (4, 1), (5, 1), (8, 1), (5, 0),
     (6, 2), (7, 2), (8, 2), (6, 3), (8, 3), (6, 2)),
)

# Relative preference for changes at interfaces rather than uniform
# variation across all comparisons. Centered independently for each class.
_MOTION = (
    (0, 0, 0, 1, 0, 0, 1, 1, 2, 0, 0, 2),
    (0, 0, 1, 1, 1, 0, 1, 0, 1, 2, 0, 0),
    (1, 1, 0, 0, 0, 1, 2, 2, 2, 2, 1, 0),
    (1, 1, 1, 1, 1, 1, 2, 2, 0, 0, 1, 1),
    (0, 1, 0, 1, 2, 0, 1, 0, 2, 0, 2, 1),
)

_CLASSES = 5
_KERNEL = 24
_N_PAIRS = 12


def _poses(scales, tilts, aspects=(1.0,)):
    return tuple(
        (scale * aspect, scale / aspect, mirror, math.cos(tilt), math.sin(tilt))
        for scale in scales
        for mirror in (1.0, -1.0)
        for tilt in tilts
        for aspect in aspects
    )


_BASE_POSES = _poses((0.85, 1.0, 1.15), (-0.18, 0.0, 0.18))
_STRUCTURE_POSES = _poses((0.82, 1.0, 1.20), (-0.29, 0.0, 0.29))
_PAIR_POSES = _poses((0.82, 1.0, 1.18), (-0.33, 0.0, 0.33), (0.90, 1.10))


def _conv(in_channels, out_channels, kernel_size, groups=1):
    return nn.Conv3d(
        in_channels, out_channels, kernel_size,
        groups=groups, bias=False, dtype=torch.float32,
    )


class _LandmarkBank(nn.Module):
    def __init__(self, n_parts, n_poses, coupled):
        super().__init__()
        self.n_poses = n_poses
        self.coupled = coupled
        n = _CLASSES * n_poses
        self.parts = _conv(1, n * n_parts, (1, _KERNEL, _KERNEL))
        self.mix = _conv(n * n_parts, n * (4 if coupled else 1), 1, groups=n)
        if coupled:
            self.readout = _conv(n * 4, n, 1, groups=n)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.mix(torch.tanh(self.parts(x)))
        if self.coupled:
            z = self.readout(F.relu(z))
        z = z.unflatten(1, (_CLASSES, self.n_poses))
        return z.mean(dim=3).amax(dim=(2, 3, 4))


class _PairBank(nn.Module):
    def __init__(self, n_poses):
        super().__init__()
        self.n_poses = n_poses
        self.n_templates = n = _CLASSES * n_poses
        self.parts = _conv(1, n * _N_PAIRS, (1, _KERNEL, _KERNEL))
        self.mix = _conv(n * 2 * _N_PAIRS, n * 6, 1, groups=n)
        self.readout = _conv(n * 6, n, 1, groups=n)
        self.pool = nn.AvgPool3d((1, 2, 2), stride=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.tanh(self.parts(x))
        z = z.unflatten(1, (self.n_templates, _N_PAIRS))
        # Axes: B, template, pair, time, y, x. First differences of
        # filter responses do not depend on the sign of the cardiac phase.
        appearance = z.mean(dim=3, keepdim=True)
        change = (z[:, :, :, 1:] - z[:, :, :, :-1]).abs().mean(dim=3, keepdim=True)
        z = torch.cat((appearance, change), dim=2).flatten(1, 2)
        z = self.pool(self.readout(F.relu(self.mix(z))))
        return z.unflatten(1, (_CLASSES, self.n_poses)).amax(dim=(2, 3, 4, 5))


class _EchoViewNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = nn.AvgPool3d((2, 8, 8))
        self.temporal_pool = nn.AvgPool3d((2, 1, 1))
        self.base = _LandmarkBank(5, len(_BASE_POSES), coupled=False)
        self.structure = _LandmarkBank(8, len(_STRUCTURE_POSES), coupled=True)
        self.pairs = _PairBank(len(_PAIR_POSES))
        self.head = nn.Linear(3 * _CLASSES, _CLASSES, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.pool(x.unsqueeze(1))
        slow = self.temporal_pool(z)
        features = torch.cat(
            (self.base(slow), self.structure(slow), self.pairs(z)), dim=1
        )
        return self.head(features).float()


def build_model() -> nn.Module:
    """Construct the network. Call set_weights before inference."""
    return _EchoViewNet()


def _unit_sum(x, dim):
    return x / x.sum(dim=dim, keepdim=True).clamp_min(1e-12)


def _radius_squared(regions, poses):
    device = regions.device
    pose = torch.tensor(poses, device=device, dtype=torch.float32)
    axis = (
        torch.arange(_KERNEL, device=device, dtype=torch.float32)
        - (_KERNEL - 1) / 2
    ) * (2.0 / 28.0)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    sx_pose, sy_pose, mirror, c, s = (a[:, None, None] for a in pose.unbind(-1))
    u = ((c * x + s * y) * mirror / sx_pose)[None, :, None]
    v = ((-s * x + c * y) / sy_pose)[None, :, None]
    cx, cy, sx, sy, angle = (
        a[:, None, :, None, None] for a in regions.unbind(-1)
    )
    dx, dy = u - cx, v - cy
    c, s = angle.cos(), angle.sin()
    return ((c * dx + s * dy) / sx).square() + ((-s * dx + c * dy) / sy).square()


def _fill_landmarks(bank, specification, poses, gain):
    rows = torch.tensor(specification, device=bank.parts.weight.device, dtype=torch.float32)
    r2 = _radius_squared(rows[..., :5], poses)
    center = _unit_sum(torch.exp(-0.5 * r2), (-2, -1))
    ring = _unit_sum(torch.exp(-0.5 * ((r2.sqrt() - 1.8) / 0.48).square()), (-2, -1))
    sign = rows[:, None, :, 5, None, None]
    bank.parts.weight.copy_((gain * sign * (center - ring)).reshape_as(bank.parts.weight))

    scores = rows[..., 6]
    if bank.coupled:
        a = _unit_sum(scores[:, :4], -1)
        b = _unit_sum(scores[:, 4:], -1)
        total = torch.cat((0.62 * a, 0.38 * b), dim=-1)
        delta = torch.cat((a, -b), dim=-1)
        mix = torch.stack((total, -total, delta, -delta), dim=1)
        w = rows.new_tensor((1.0, -1.0, -0.12, -0.12)).view(1, 4, 1, 1, 1)
        bank.readout.weight.copy_(w.expand_as(bank.readout.weight))
    else:
        mix = _unit_sum(scores, -1).unsqueeze(1)
    mix = mix[:, None].expand(-1, len(poses), -1, -1)
    bank.mix.weight.copy_(mix.reshape_as(bank.mix.weight))


def _fill_pairs(bank):
    device = bank.parts.weight.device
    rows = torch.tensor(_REGIONS, device=device, dtype=torch.float32)
    pairs = torch.tensor(_PAIRS, device=device, dtype=torch.long)
    r2 = _radius_squared(rows, _PAIR_POSES)
    blobs = _unit_sum(torch.exp(-0.5 * r2), (-2, -1))

    def select(indices):
        index = indices[:, None, :, None, None].expand(
            -1, bank.n_poses, -1, _KERNEL, _KERNEL
        )
        return blobs.gather(2, index)

    # Direct zero-sum comparisons between independently shaped regions.
    kernels = 7.0 * (select(pairs[..., 0]) - select(pairs[..., 1]))
    bank.parts.weight.copy_(kernels.reshape_as(bank.parts.weight))

    group_mean = torch.eye(4, device=device, dtype=torch.float32).repeat_interleave(
        3, dim=1
    ) / 3.0
    group_weights = rows.new_tensor((0.30, 0.27, 0.25, 0.18))
    total = group_weights @ group_mean
    total = total.expand(_CLASSES, -1)

    motion = rows.new_tensor(_MOTION)
    motion = motion - motion.mean(dim=-1, keepdim=True)
    motion = 0.20 * motion / motion.abs().sum(dim=-1, keepdim=True).clamp_min(1e-12)
    score = torch.cat((total, motion), dim=-1)

    # The first two channels carry a signed score through ReLU. The last
    # four discount a candidate if one group falls below its spatial mean.
    deficit = total[:, None, :] - group_mean[None, :, :]
    deficit = torch.cat((deficit, torch.zeros_like(deficit)), dim=-1)
    mix = torch.cat((score[:, None], -score[:, None], deficit), dim=1)
    mix = mix[:, None].expand(-1, bank.n_poses, -1, -1)
    bank.mix.weight.copy_(mix.reshape_as(bank.mix.weight))
    readout = rows.new_tensor((1.0, -1.0, -0.16, -0.16, -0.16, -0.16))
    bank.readout.weight.copy_(readout.view(1, 6, 1, 1, 1).expand_as(bank.readout.weight))


def set_weights(model: nn.Module) -> None:
    """Set every parameter analytically, without training or pretrained weights."""
    with torch.no_grad():
        _fill_landmarks(model.base, _BASE, _BASE_POSES, 10.0)
        _fill_landmarks(model.structure, _STRUCTURE, _STRUCTURE_POSES, 9.0)
        _fill_pairs(model.pairs)

        eye = torch.eye(_CLASSES, device=model.head.weight.device, dtype=torch.float32)
        model.head.weight.copy_(torch.cat((0.60 * eye, 0.40 * eye, 0.32 * eye), dim=1))
        model.head.bias.copy_(
            model.head.bias.new_tensor((-0.025, 0.037, 0.000, -0.006, 0.039))
        )
```

</details>

## Round 5

<details><summary>Prompt</summary>

Results of round 4 (you have 1 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `views`: balanced accuracy 0.430 (chance 0.200), accuracy 0.430
class            recall    clips you assigned to it
A2C               0.417                          52
A3C               0.200                          27
A4C               0.350                          55
PSAX Mitral       0.700                         117
PLAX Standard     0.483                          49
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        25             6            17             9             3
A3C                        14            12            11            21             2
A4C                        12             4            21            20             3
PSAX Mitral                 0             2             4            42            12
PLAX Standard               1             3             2            25            29

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

I’d roll back the motion and direct-comparison branch: it reduced balanced accuracy to 43% and nearly doubled the number of PSAX predictions. This revision returns to the round 2 model and adds a lightly weighted bank that allows the A3C outflow tract and the A4C right-sided chambers to vary independently of the overall view. The weights remain analytic and untrained.

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# Class order: A2C, A3C, A4C, PSAX Mitral, PLAX Standard.
# Each row is (x, y, sigma_x, sigma_y, angle, polarity, weight).
# Coordinates are centered on the template, with positive y downward.
# A polarity of -1 detects a dark center; +1 detects a bright center.
_BASE = (
    (
        (0.00, -0.22, 0.12, 0.22, 0.05, -1, 2.8),
        (0.02, 0.36, 0.12, 0.11, 0.00, -1, 1.7),
        (-0.21, -0.23, 0.04, 0.16, -0.17, 1, 1.1),
        (0.21, -0.23, 0.04, 0.16, 0.17, 1, 1.1),
        (0.01, 0.12, 0.11, 0.04, 0.00, 1, 0.7),
    ),
    (
        (-0.13, -0.22, 0.12, 0.20, 0.10, -1, 2.2),
        (0.01, 0.36, 0.12, 0.10, 0.00, -1, 1.4),
        (0.15, -0.03, 0.14, 0.06, 0.48, -1, 1.8),
        (0.35, 0.10, 0.08, 0.06, 0.48, -1, 1.0),
        (0.24, 0.20, 0.13, 0.04, 0.48, 1, 1.0),
    ),
    (
        (0.18, -0.22, 0.11, 0.20, -0.14, -1, 1.9),
        (-0.23, -0.19, 0.10, 0.15, 0.25, -1, 1.7),
        (0.24, 0.35, 0.10, 0.11, 0.00, -1, 1.3),
        (-0.24, 0.32, 0.10, 0.11, 0.00, -1, 1.3),
        (-0.02, -0.18, 0.04, 0.17, -0.06, 1, 1.2),
    ),
    (
        (0.00, 0.02, 0.17, 0.16, 0.00, -1, 2.9),
        (0.00, 0.01, 0.11, 0.035, 0.00, 1, 1.3),
        (-0.29, 0.02, 0.045, 0.10, 0.00, 1, 0.9),
        (0.29, 0.02, 0.045, 0.10, 0.00, 1, 0.9),
        (0.00, 0.31, 0.11, 0.045, 0.00, 1, 0.8),
    ),
    (
        (-0.20, -0.02, 0.22, 0.10, 0.32, -1, 2.6),
        (0.31, -0.02, 0.11, 0.06, 0.30, -1, 1.3),
        (0.29, 0.28, 0.11, 0.09, 0.10, -1, 1.4),
        (-0.19, -0.31, 0.16, 0.06, 0.26, -1, 0.8),
        (-0.10, -0.19, 0.20, 0.04, 0.32, 1, 1.3),
    ),
)

_STRUCTURE = (
    (
        (-0.01, -0.25, 0.115, 0.215, 0.05, -1, 2.60),
        (0.02, 0.34, 0.130, 0.105, 0.05, -1, 1.75),
        (0.00, 0.09, 0.100, 0.045, 0.04, 1, 0.65),
        (0.00, -0.04, 0.105, 0.100, 0.04, -1, 0.75),
        (-0.20, -0.23, 0.048, 0.155, -0.16, 1, 1.25),
        (0.20, -0.23, 0.048, 0.155, 0.16, 1, 1.25),
        (-0.19, 0.17, 0.055, 0.105, 0.03, 1, 0.65),
        (0.20, 0.17, 0.055, 0.105, -0.03, 1, 0.65),
    ),
    (
        (-0.14, -0.24, 0.118, 0.200, -0.12, -1, 2.00),
        (-0.04, 0.34, 0.122, 0.105, 0.00, -1, 1.25),
        (0.12, 0.02, 0.143, 0.063, 0.72, -1, 1.65),
        (0.32, 0.21, 0.103, 0.065, 0.72, -1, 1.25),
        (0.31, 0.067, 0.127, 0.047, 0.72, 1, 1.10),
        (0.20, 0.225, 0.117, 0.047, 0.72, 1, 1.20),
        (-0.33, -0.20, 0.044, 0.149, -0.16, 1, 0.75),
        (0.10, -0.18, 0.041, 0.135, -0.28, 1, 0.75),
    ),
    (
        (0.18, -0.24, 0.108, 0.195, -0.16, -1, 1.75),
        (-0.20, -0.17, 0.096, 0.149, 0.29, -1, 1.60),
        (0.22, 0.34, 0.105, 0.110, 0.00, -1, 1.20),
        (-0.23, 0.30, 0.105, 0.103, 0.00, -1, 1.20),
        (-0.005, -0.18, 0.042, 0.158, -0.05, 1, 1.70),
        (0.005, 0.26, 0.046, 0.115, 0.06, 1, 0.65),
        (0.21, 0.095, 0.093, 0.045, 0.03, 1, 0.70),
        (-0.20, 0.075, 0.081, 0.045, -0.06, 1, 0.65),
    ),
    (
        (0.00, 0.03, 0.151, 0.144, 0.00, -1, 3.00),
        (0.00, 0.01, 0.102, 0.044, 0.00, 1, 0.75),
        (-0.065, 0.123, 0.074, 0.063, 0.20, -1, 0.75),
        (0.065, -0.080, 0.072, 0.063, -0.20, -1, 0.75),
        (-0.25, 0.035, 0.054, 0.112, -0.04, 1, 1.10),
        (0.25, 0.035, 0.054, 0.112, 0.04, 1, 1.10),
        (0.00, -0.202, 0.104, 0.048, 0.00, 1, 1.08),
        (0.00, 0.266, 0.115, 0.052, 0.00, 1, 1.15),
    ),
    (
        (-0.19, -0.018, 0.225, 0.095, 0.24, -1, 2.65),
        (0.31, -0.035, 0.126, 0.062, 0.18, -1, 1.40),
        (0.28, 0.254, 0.122, 0.087, 0.10, -1, 1.45),
        (-0.17, -0.305, 0.159, 0.057, 0.23, -1, 0.65),
        (-0.16, -0.178, 0.185, 0.043, 0.24, 1, 1.38),
        (-0.20, 0.154, 0.188, 0.049, 0.24, 1, 1.42),
        (0.29, 0.089, 0.140, 0.044, 0.17, 1, 1.00),
        (0.31, -0.151, 0.133, 0.042, 0.18, 1, 0.72),
    ),
)

# Groups of 4, 3, and 3 parts encode context and two supporting cues.
_GEOMETRY = (
    (
        (0.00, -0.25, 0.119, 0.211, 0.02, -1, 2.4),
        (0.01, 0.34, 0.123, 0.107, 0.00, -1, 1.7),
        (0.00, -0.045, 0.104, 0.095, 0.02, -1, 0.8),
        (0.00, 0.118, 0.102, 0.041, 0.01, 1, 0.7),
        (-0.189, -0.225, 0.052, 0.154, -0.15, 1, 1.5),
        (0.189, -0.225, 0.052, 0.154, 0.15, 1, 1.5),
        (0.00, -0.490, 0.092, 0.052, 0.00, 1, 0.5),
        (-0.174, 0.227, 0.052, 0.104, -0.13, 1, 1.0),
        (0.179, 0.227, 0.052, 0.104, 0.13, 1, 1.0),
        (0.01, 0.318, 0.113, 0.097, 0.00, -1, 0.9),
    ),
    (
        (-0.15, -0.239, 0.118, 0.196, -0.13, -1, 2.1),
        (-0.06, 0.332, 0.121, 0.111, -0.04, -1, 1.5),
        (-0.11, 0.103, 0.081, 0.048, -0.05, 1, 0.7),
        (-0.33, -0.174, 0.051, 0.149, -0.12, 1, 0.8),
        (0.134, 0.023, 0.142, 0.064, 0.66, -1, 1.5),
        (0.307, 0.157, 0.113, 0.061, 0.66, -1, 1.3),
        (0.393, 0.239, 0.078, 0.064, 0.66, -1, 0.6),
        (0.281, 0.018, 0.147, 0.044, 0.66, 1, 1.2),
        (0.188, 0.177, 0.135, 0.045, 0.66, 1, 1.2),
        (0.296, 0.278, 0.098, 0.044, 0.66, 1, 0.6),
    ),
    (
        (0.173, -0.246, 0.106, 0.195, -0.16, -1, 1.6),
        (-0.195, -0.158, 0.098, 0.141, 0.29, -1, 1.5),
        (0.216, 0.326, 0.108, 0.108, 0.00, -1, 1.2),
        (-0.214, 0.290, 0.116, 0.107, 0.00, -1, 1.2),
        (0.000, -0.176, 0.044, 0.168, -0.05, 1, 1.6),
        (-0.184, -0.156, 0.091, 0.133, 0.27, -1, 1.0),
        (0.168, -0.168, 0.095, 0.129, -0.13, -1, 1.0),
        (0.005, 0.221, 0.044, 0.119, 0.06, 1, 1.15),
        (0.189, 0.102, 0.087, 0.046, 0.04, 1, 0.85),
        (-0.185, 0.072, 0.085, 0.045, -0.06, 1, 0.85),
    ),
    (
        (0.000, 0.035, 0.153, 0.141, 0.00, -1, 2.5),
        (-0.073, 0.081, 0.078, 0.070, 0.00, -1, 0.9),
        (0.068, -0.058, 0.078, 0.065, 0.00, -1, 0.9),
        (0.000, 0.013, 0.090, 0.040, 0.08, 1, 0.6),
        (-0.247, 0.034, 0.049, 0.104, 0.00, 1, 1.3),
        (0.247, 0.034, 0.049, 0.104, 0.00, 1, 1.3),
        (0.000, 0.069, 0.127, 0.101, 0.00, -1, 0.8),
        (0.000, -0.194, 0.092, 0.050, 0.00, 1, 1.3),
        (0.000, 0.254, 0.102, 0.053, 0.00, 1, 1.3),
        (0.000, 0.020, 0.106, 0.093, 0.00, -1, 0.8),
    ),
    (
        (-0.199, 0.020, 0.226, 0.093, -0.13, -1, 2.5),
        (0.298, -0.063, 0.120, 0.063, 0.03, -1, 1.4),
        (0.284, 0.235, 0.123, 0.094, 0.04, -1, 1.4),
        (-0.150, -0.271, 0.161, 0.066, -0.05, -1, 0.7),
        (-0.221, -0.132, 0.176, 0.048, -0.14, 1, 1.2),
        (-0.187, 0.175, 0.182, 0.050, -0.14, 1, 1.2),
        (-0.257, 0.033, 0.185, 0.082, -0.13, -1, 1.4),
        (0.289, 0.071, 0.126, 0.043, 0.03, 1, 1.25),
        (0.289, -0.171, 0.126, 0.047, 0.03, 1, 0.9),
        (0.285, 0.237, 0.110, 0.089, 0.03, -1, 1.1),
    ),
)

_CLASSES = 5
_KERNEL = 24


def _poses(scales, tilts, aspects=(1.0,), variants=(0.0,)):
    return tuple(
        (scale * aspect, scale / aspect, mirror,
         math.cos(angle), math.sin(angle), variant)
        for scale in scales
        for mirror in (1.0, -1.0)
        for angle in tilts
        for aspect in aspects
        for variant in variants
    )


_CONFIG = (
    (_BASE, _poses((0.85, 1.0, 1.15), (-0.18, 0.0, 0.18)), 10.0, 0),
    (_STRUCTURE, _poses((0.82, 1.0, 1.20), (-0.29, 0.0, 0.29)), 9.0, 1),
    (_GEOMETRY, _poses((0.82, 1.0, 1.19), (-0.34, 0.0, 0.34),
                       (0.88, 1.0, 1.14)), 9.0, 2),
    (_GEOMETRY, _poses((0.76, 1.0, 1.23), (-0.39, 0.0, 0.39),
                       variants=(-1.0, 1.0)), 8.0, 3),
)


def _conv(n_in, n_out, kernel, groups=1):
    return nn.Conv3d(n_in, n_out, kernel, groups=groups, bias=False,
                     dtype=torch.float32)


class _Bank(nn.Module):
    def __init__(self, n_parts, n_poses, mode):
        super().__init__()
        self.n_poses = n_poses
        n = _CLASSES * n_poses
        self.parts = _conv(1, n * n_parts, (1, _KERNEL, _KERNEL))
        self.mix = _conv(n * n_parts, n * (4 if mode else 1), 1, groups=n)
        self.activate = nn.ReLU() if mode else nn.Identity()
        self.readout = _conv(n * 4, n, 1, groups=n) if mode else nn.Identity()
        self.pool = nn.AvgPool3d((1, 2, 2), stride=1) if mode >= 2 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.tanh(self.parts(x))
        z = self.pool(self.readout(self.activate(self.mix(z))))
        # Integrate evidence across time before selecting a shared pose.
        z = z.unflatten(1, (_CLASSES, self.n_poses))
        return z.mean(dim=3).amax(dim=(2, 3, 4))


class _EchoViewNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = nn.AvgPool3d((4, 8, 8))
        self.banks = nn.ModuleList(
            _Bank(len(parts[0]), len(poses), mode)
            for parts, poses, _, mode in _CONFIG
        )
        self.head = nn.Linear(_CLASSES * len(_CONFIG), _CLASSES,
                              dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.pool(x.unsqueeze(1))
        return self.head(torch.cat([bank(z) for bank in self.banks], dim=1)).float()


def build_model() -> nn.Module:
    """Construct the architecture. Call set_weights before inference."""
    return _EchoViewNet()


def _unit_sum(x, dim):
    return x / x.sum(dim=dim, keepdim=True).clamp_min(1e-12)


def _deformed_rows(rows, poses):
    # Generate two anatomically related alternatives per global pose.
    out = rows[:, None].expand(-1, poses.size(0), -1, -1).clone()
    d = poses[:, 5:6]

    # A2C: vary atrial depth without rotating the ventricular axis.
    out[0, :, (1, 7, 8, 9), 1] += 0.047 * d
    out[0, :, (1, 9), 2] *= 1.0 + 0.11 * d

    # A3C: swing the entire outflow channel about its proximal junction.
    turn = 0.26 * d
    c, s = turn.cos(), turn.sin()
    dx = out[1, :, 4:, 0] - 0.065
    dy = out[1, :, 4:, 1] + 0.045
    out[1, :, 4:, 0] = 0.065 + c * dx - s * dy
    out[1, :, 4:, 1] = -0.045 + s * dx + c * dy
    out[1, :, 4:, 4] += turn

    # A4C: vary the RV and RA widths and their distance from the septum.
    right_heart = (1, 3, 5, 9)
    out[2, :, right_heart, 0] *= 1.0 + 0.18 * d
    out[2, :, right_heart, 2] *= 1.0 + 0.14 * d

    # PSAX: vary cavity size while keeping all wall cues on the same rim.
    radius = 1.0 + 0.13 * d
    out[3, :, :, 0] *= radius
    out[3, :, :, 1] = 0.035 + radius * (out[3, :, :, 1] - 0.035)
    out[3, :, :, 2] *= radius
    out[3, :, :, 3] *= radius

    # PLAX: vary LV length while retaining the aortic root and LA layout.
    lv = (0, 4, 5, 6)
    out[4, :, lv, 0] -= 0.047 * d
    out[4, :, lv, 2] *= 1.0 + 0.15 * d
    return out


def _fill_bank(bank, parts, poses, gain, mode):
    device = bank.parts.weight.device
    rows = torch.tensor(parts, device=device, dtype=torch.float32)
    pose = torch.tensor(poses, device=device, dtype=torch.float32)
    axis = (torch.arange(_KERNEL, device=device, dtype=torch.float32)
            - (_KERNEL - 1) / 2) * (2.0 / 28.0)
    y, x = torch.meshgrid(axis, axis, indexing="ij")

    scale_x, scale_y, mirror, c, s = (
        p[:, None, None] for p in pose[:, :5].unbind(dim=-1)
    )
    u = ((c * x + s * y) * mirror / scale_x)[None, :, None]
    v = ((-s * x + c * y) / scale_y)[None, :, None]

    anchors = _deformed_rows(rows, pose) if mode == 3 else rows[:, None]
    cx, cy, sx, sy, theta, sign = (
        a[..., None, None] for a in anchors[..., :6].unbind(dim=-1)
    )
    dx, dy = u - cx, v - cy
    c, s = theta.cos(), theta.sin()
    rx = (c * dx + s * dy) / sx
    ry = (-s * dx + c * dy) / sy
    r2 = rx.square() + ry.square()

    center = _unit_sum(torch.exp(-0.5 * r2), (-2, -1))
    ring = torch.exp(-0.5 * ((r2.sqrt() - 1.8) / 0.48).square())
    surround = _unit_sum(ring, (-2, -1))
    if mode >= 2:
        short = torch.where(sx >= sy, ry, rx)
        long = torch.where(sx >= sy, rx, ry)
        flank = torch.exp(
            -0.5 * ((long / 1.10).square()
                    + ((short.abs() - 1.95) / 0.62).square())
        )
        flank = _unit_sum(flank, (-2, -1))
        aspect = torch.maximum(sx / sy, sy / sx)
        blend = 0.60 * ((aspect - 1.15) / 1.6).clamp(0.0, 1.0)
        surround = (1.0 - blend) * surround + blend * flank

    # Kernel sums are zero: a uniform brightness offset produces no response.
    kernels = gain * sign * (center - surround)
    bank.parts.weight.copy_(kernels.reshape_as(bank.parts.weight))

    w = rows[..., 6]
    if mode == 0:
        mix = _unit_sum(w, -1).unsqueeze(dim=1)
    elif mode == 1:
        cavities = _unit_sum(w[:, :4], -1)
        walls = _unit_sum(w[:, 4:], -1)
        score = torch.cat((0.62 * cavities, 0.38 * walls), dim=-1)
        discrepancy = torch.cat((cavities, -walls), dim=-1)
        mix = torch.stack((score, -score, discrepancy, -discrepancy), dim=1)
        readout = (1.0, -1.0, -0.12, -0.12)
    else:
        a = _unit_sum(w[:, :4], -1)
        b = _unit_sum(w[:, 4:7], -1)
        c = _unit_sum(w[:, 7:], -1)
        score = torch.cat((0.40 * a, 0.32 * b, 0.28 * c), dim=-1)
        deficit_b = torch.cat((a, -b, torch.zeros_like(c)), dim=-1)
        deficit_c = torch.cat((a, torch.zeros_like(b), -c), dim=-1)
        mix = torch.stack((score, -score, deficit_b, deficit_c), dim=1)
        # A strong generic match is discounted when either cue is missing.
        readout = (1.0, -1.0, -0.14, -0.14)

    mix = mix[:, None].expand(-1, len(poses), -1, -1)
    bank.mix.weight.copy_(mix.reshape_as(bank.mix.weight))
    if mode:
        readout = rows.new_tensor(readout).view(1, 4, 1, 1, 1)
        bank.readout.weight.copy_(readout.expand_as(bank.readout.weight))


def set_weights(model: nn.Module) -> None:
    """Overwrite every trainable tensor with deterministic analytic weights."""
    with torch.no_grad():
        for bank, config in zip(model.banks, _CONFIG):
            _fill_bank(bank, *config)

        eye = torch.eye(_CLASSES, device=model.head.weight.device,
                        dtype=torch.float32)
        model.head.weight.copy_(
            torch.cat([s * eye for s in (0.60, 0.40, 0.20, 0.13)], dim=1)
        )
        model.head.bias.copy_(
            model.head.bias.new_tensor((-0.035, 0.046, 0.004, -0.015, 0.033))
        )
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.457 (chance 0.200), accuracy 0.457
class            recall    clips you assigned to it
A2C               0.383                          51
A3C               0.400                          64
A4C               0.467                          66
PSAX Mitral       0.483                          67
PLAX Standard     0.550                          52
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        23            12            18             5             2
A3C                        18            24             8             9             1
A4C                         9            14            28             9             0
PSAX Mitral                 0             6             9            29            16
PLAX Standard               1             8             3            15            33
```

</details>

<details><summary>Code written: model.py</summary>

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# Class order: A2C, A3C, A4C, PSAX Mitral, PLAX Standard.
# Each row is (x, y, sigma_x, sigma_y, angle, polarity, weight).
# Coordinates are centered on the template, with positive y downward.
# A polarity of -1 detects a dark center; +1 detects a bright center.
_BASE = (
    (
        (0.00, -0.22, 0.12, 0.22, 0.05, -1, 2.8),
        (0.02, 0.36, 0.12, 0.11, 0.00, -1, 1.7),
        (-0.21, -0.23, 0.04, 0.16, -0.17, 1, 1.1),
        (0.21, -0.23, 0.04, 0.16, 0.17, 1, 1.1),
        (0.01, 0.12, 0.11, 0.04, 0.00, 1, 0.7),
    ),
    (
        (-0.13, -0.22, 0.12, 0.20, 0.10, -1, 2.2),
        (0.01, 0.36, 0.12, 0.10, 0.00, -1, 1.4),
        (0.15, -0.03, 0.14, 0.06, 0.48, -1, 1.8),
        (0.35, 0.10, 0.08, 0.06, 0.48, -1, 1.0),
        (0.24, 0.20, 0.13, 0.04, 0.48, 1, 1.0),
    ),
    (
        (0.18, -0.22, 0.11, 0.20, -0.14, -1, 1.9),
        (-0.23, -0.19, 0.10, 0.15, 0.25, -1, 1.7),
        (0.24, 0.35, 0.10, 0.11, 0.00, -1, 1.3),
        (-0.24, 0.32, 0.10, 0.11, 0.00, -1, 1.3),
        (-0.02, -0.18, 0.04, 0.17, -0.06, 1, 1.2),
    ),
    (
        (0.00, 0.02, 0.17, 0.16, 0.00, -1, 2.9),
        (0.00, 0.01, 0.11, 0.035, 0.00, 1, 1.3),
        (-0.29, 0.02, 0.045, 0.10, 0.00, 1, 0.9),
        (0.29, 0.02, 0.045, 0.10, 0.00, 1, 0.9),
        (0.00, 0.31, 0.11, 0.045, 0.00, 1, 0.8),
    ),
    (
        (-0.20, -0.02, 0.22, 0.10, 0.32, -1, 2.6),
        (0.31, -0.02, 0.11, 0.06, 0.30, -1, 1.3),
        (0.29, 0.28, 0.11, 0.09, 0.10, -1, 1.4),
        (-0.19, -0.31, 0.16, 0.06, 0.26, -1, 0.8),
        (-0.10, -0.19, 0.20, 0.04, 0.32, 1, 1.3),
    ),
)

_STRUCTURE = (
    (
        (-0.01, -0.25, 0.115, 0.215, 0.05, -1, 2.60),
        (0.02, 0.34, 0.130, 0.105, 0.05, -1, 1.75),
        (0.00, 0.09, 0.100, 0.045, 0.04, 1, 0.65),
        (0.00, -0.04, 0.105, 0.100, 0.04, -1, 0.75),
        (-0.20, -0.23, 0.048, 0.155, -0.16, 1, 1.25),
        (0.20, -0.23, 0.048, 0.155, 0.16, 1, 1.25),
        (-0.19, 0.17, 0.055, 0.105, 0.03, 1, 0.65),
        (0.20, 0.17, 0.055, 0.105, -0.03, 1, 0.65),
    ),
    (
        (-0.14, -0.24, 0.118, 0.200, -0.12, -1, 2.00),
        (-0.04, 0.34, 0.122, 0.105, 0.00, -1, 1.25),
        (0.12, 0.02, 0.143, 0.063, 0.72, -1, 1.65),
        (0.32, 0.21, 0.103, 0.065, 0.72, -1, 1.25),
        (0.31, 0.067, 0.127, 0.047, 0.72, 1, 1.10),
        (0.20, 0.225, 0.117, 0.047, 0.72, 1, 1.20),
        (-0.33, -0.20, 0.044, 0.149, -0.16, 1, 0.75),
        (0.10, -0.18, 0.041, 0.135, -0.28, 1, 0.75),
    ),
    (
        (0.18, -0.24, 0.108, 0.195, -0.16, -1, 1.75),
        (-0.20, -0.17, 0.096, 0.149, 0.29, -1, 1.60),
        (0.22, 0.34, 0.105, 0.110, 0.00, -1, 1.20),
        (-0.23, 0.30, 0.105, 0.103, 0.00, -1, 1.20),
        (-0.005, -0.18, 0.042, 0.158, -0.05, 1, 1.70),
        (0.005, 0.26, 0.046, 0.115, 0.06, 1, 0.65),
        (0.21, 0.095, 0.093, 0.045, 0.03, 1, 0.70),
        (-0.20, 0.075, 0.081, 0.045, -0.06, 1, 0.65),
    ),
    (
        (0.00, 0.03, 0.151, 0.144, 0.00, -1, 3.00),
        (0.00, 0.01, 0.102, 0.044, 0.00, 1, 0.75),
        (-0.065, 0.123, 0.074, 0.063, 0.20, -1, 0.75),
        (0.065, -0.080, 0.072, 0.063, -0.20, -1, 0.75),
        (-0.25, 0.035, 0.054, 0.112, -0.04, 1, 1.10),
        (0.25, 0.035, 0.054, 0.112, 0.04, 1, 1.10),
        (0.00, -0.202, 0.104, 0.048, 0.00, 1, 1.08),
        (0.00, 0.266, 0.115, 0.052, 0.00, 1, 1.15),
    ),
    (
        (-0.19, -0.018, 0.225, 0.095, 0.24, -1, 2.65),
        (0.31, -0.035, 0.126, 0.062, 0.18, -1, 1.40),
        (0.28, 0.254, 0.122, 0.087, 0.10, -1, 1.45),
        (-0.17, -0.305, 0.159, 0.057, 0.23, -1, 0.65),
        (-0.16, -0.178, 0.185, 0.043, 0.24, 1, 1.38),
        (-0.20, 0.154, 0.188, 0.049, 0.24, 1, 1.42),
        (0.29, 0.089, 0.140, 0.044, 0.17, 1, 1.00),
        (0.31, -0.151, 0.133, 0.042, 0.18, 1, 0.72),
    ),
)

# Groups of 4, 3, and 3 parts encode context and two supporting cues.
_GEOMETRY = (
    (
        (0.00, -0.25, 0.119, 0.211, 0.02, -1, 2.4),
        (0.01, 0.34, 0.123, 0.107, 0.00, -1, 1.7),
        (0.00, -0.045, 0.104, 0.095, 0.02, -1, 0.8),
        (0.00, 0.118, 0.102, 0.041, 0.01, 1, 0.7),
        (-0.189, -0.225, 0.052, 0.154, -0.15, 1, 1.5),
        (0.189, -0.225, 0.052, 0.154, 0.15, 1, 1.5),
        (0.00, -0.490, 0.092, 0.052, 0.00, 1, 0.5),
        (-0.174, 0.227, 0.052, 0.104, -0.13, 1, 1.0),
        (0.179, 0.227, 0.052, 0.104, 0.13, 1, 1.0),
        (0.01, 0.318, 0.113, 0.097, 0.00, -1, 0.9),
    ),
    (
        (-0.15, -0.239, 0.118, 0.196, -0.13, -1, 2.1),
        (-0.06, 0.332, 0.121, 0.111, -0.04, -1, 1.5),
        (-0.11, 0.103, 0.081, 0.048, -0.05, 1, 0.7),
        (-0.33, -0.174, 0.051, 0.149, -0.12, 1, 0.8),
        (0.134, 0.023, 0.142, 0.064, 0.66, -1, 1.5),
        (0.307, 0.157, 0.113, 0.061, 0.66, -1, 1.3),
        (0.393, 0.239, 0.078, 0.064, 0.66, -1, 0.6),
        (0.281, 0.018, 0.147, 0.044, 0.66, 1, 1.2),
        (0.188, 0.177, 0.135, 0.045, 0.66, 1, 1.2),
        (0.296, 0.278, 0.098, 0.044, 0.66, 1, 0.6),
    ),
    (
        (0.173, -0.246, 0.106, 0.195, -0.16, -1, 1.6),
        (-0.195, -0.158, 0.098, 0.141, 0.29, -1, 1.5),
        (0.216, 0.326, 0.108, 0.108, 0.00, -1, 1.2),
        (-0.214, 0.290, 0.116, 0.107, 0.00, -1, 1.2),
        (0.000, -0.176, 0.044, 0.168, -0.05, 1, 1.6),
        (-0.184, -0.156, 0.091, 0.133, 0.27, -1, 1.0),
        (0.168, -0.168, 0.095, 0.129, -0.13, -1, 1.0),
        (0.005, 0.221, 0.044, 0.119, 0.06, 1, 1.15),
        (0.189, 0.102, 0.087, 0.046, 0.04, 1, 0.85),
        (-0.185, 0.072, 0.085, 0.045, -0.06, 1, 0.85),
    ),
    (
        (0.000, 0.035, 0.153, 0.141, 0.00, -1, 2.5),
        (-0.073, 0.081, 0.078, 0.070, 0.00, -1, 0.9),
        (0.068, -0.058, 0.078, 0.065, 0.00, -1, 0.9),
        (0.000, 0.013, 0.090, 0.040, 0.08, 1, 0.6),
        (-0.247, 0.034, 0.049, 0.104, 0.00, 1, 1.3),
        (0.247, 0.034, 0.049, 0.104, 0.00, 1, 1.3),
        (0.000, 0.069, 0.127, 0.101, 0.00, -1, 0.8),
        (0.000, -0.194, 0.092, 0.050, 0.00, 1, 1.3),
        (0.000, 0.254, 0.102, 0.053, 0.00, 1, 1.3),
        (0.000, 0.020, 0.106, 0.093, 0.00, -1, 0.8),
    ),
    (
        (-0.199, 0.020, 0.226, 0.093, -0.13, -1, 2.5),
        (0.298, -0.063, 0.120, 0.063, 0.03, -1, 1.4),
        (0.284, 0.235, 0.123, 0.094, 0.04, -1, 1.4),
        (-0.150, -0.271, 0.161, 0.066, -0.05, -1, 0.7),
        (-0.221, -0.132, 0.176, 0.048, -0.14, 1, 1.2),
        (-0.187, 0.175, 0.182, 0.050, -0.14, 1, 1.2),
        (-0.257, 0.033, 0.185, 0.082, -0.13, -1, 1.4),
        (0.289, 0.071, 0.126, 0.043, 0.03, 1, 1.25),
        (0.289, -0.171, 0.126, 0.047, 0.03, 1, 0.9),
        (0.285, 0.237, 0.110, 0.089, 0.03, -1, 1.1),
    ),
)

_CLASSES = 5
_KERNEL = 24


def _poses(scales, tilts, aspects=(1.0,), variants=(0.0,)):
    return tuple(
        (scale * aspect, scale / aspect, mirror,
         math.cos(angle), math.sin(angle), variant)
        for scale in scales
        for mirror in (1.0, -1.0)
        for angle in tilts
        for aspect in aspects
        for variant in variants
    )


_CONFIG = (
    (_BASE, _poses((0.85, 1.0, 1.15), (-0.18, 0.0, 0.18)), 10.0, 0),
    (_STRUCTURE, _poses((0.82, 1.0, 1.20), (-0.29, 0.0, 0.29)), 9.0, 1),
    (_GEOMETRY, _poses((0.82, 1.0, 1.19), (-0.34, 0.0, 0.34),
                       (0.88, 1.0, 1.14)), 9.0, 2),
    (_GEOMETRY, _poses((0.76, 1.0, 1.23), (-0.39, 0.0, 0.39),
                       variants=(-1.0, 1.0)), 8.0, 3),
)


def _conv(n_in, n_out, kernel, groups=1):
    return nn.Conv3d(n_in, n_out, kernel, groups=groups, bias=False,
                     dtype=torch.float32)


class _Bank(nn.Module):
    def __init__(self, n_parts, n_poses, mode):
        super().__init__()
        self.n_poses = n_poses
        n = _CLASSES * n_poses
        self.parts = _conv(1, n * n_parts, (1, _KERNEL, _KERNEL))
        self.mix = _conv(n * n_parts, n * (4 if mode else 1), 1, groups=n)
        self.activate = nn.ReLU() if mode else nn.Identity()
        self.readout = _conv(n * 4, n, 1, groups=n) if mode else nn.Identity()
        self.pool = nn.AvgPool3d((1, 2, 2), stride=1) if mode >= 2 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.tanh(self.parts(x))
        z = self.pool(self.readout(self.activate(self.mix(z))))
        # Integrate evidence across time before selecting a shared pose.
        z = z.unflatten(1, (_CLASSES, self.n_poses))
        return z.mean(dim=3).amax(dim=(2, 3, 4))


class _EchoViewNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = nn.AvgPool3d((4, 8, 8))
        self.banks = nn.ModuleList(
            _Bank(len(parts[0]), len(poses), mode)
            for parts, poses, _, mode in _CONFIG
        )
        self.head = nn.Linear(_CLASSES * len(_CONFIG), _CLASSES,
                              dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.pool(x.unsqueeze(1))
        return self.head(torch.cat([bank(z) for bank in self.banks], dim=1)).float()


def build_model() -> nn.Module:
    """Construct the architecture. Call set_weights before inference."""
    return _EchoViewNet()


def _unit_sum(x, dim):
    return x / x.sum(dim=dim, keepdim=True).clamp_min(1e-12)


def _deformed_rows(rows, poses):
    # Generate two anatomically related alternatives per global pose.
    out = rows[:, None].expand(-1, poses.size(0), -1, -1).clone()
    d = poses[:, 5:6]

    # A2C: vary atrial depth without rotating the ventricular axis.
    out[0, :, (1, 7, 8, 9), 1] += 0.047 * d
    out[0, :, (1, 9), 2] *= 1.0 + 0.11 * d

    # A3C: swing the entire outflow channel about its proximal junction.
    turn = 0.26 * d
    c, s = turn.cos(), turn.sin()
    dx = out[1, :, 4:, 0] - 0.065
    dy = out[1, :, 4:, 1] + 0.045
    out[1, :, 4:, 0] = 0.065 + c * dx - s * dy
    out[1, :, 4:, 1] = -0.045 + s * dx + c * dy
    out[1, :, 4:, 4] += turn

    # A4C: vary the RV and RA widths and their distance from the septum.
    right_heart = (1, 3, 5, 9)
    out[2, :, right_heart, 0] *= 1.0 + 0.18 * d
    out[2, :, right_heart, 2] *= 1.0 + 0.14 * d

    # PSAX: vary cavity size while keeping all wall cues on the same rim.
    radius = 1.0 + 0.13 * d
    out[3, :, :, 0] *= radius
    out[3, :, :, 1] = 0.035 + radius * (out[3, :, :, 1] - 0.035)
    out[3, :, :, 2] *= radius
    out[3, :, :, 3] *= radius

    # PLAX: vary LV length while retaining the aortic root and LA layout.
    lv = (0, 4, 5, 6)
    out[4, :, lv, 0] -= 0.047 * d
    out[4, :, lv, 2] *= 1.0 + 0.15 * d
    return out


def _fill_bank(bank, parts, poses, gain, mode):
    device = bank.parts.weight.device
    rows = torch.tensor(parts, device=device, dtype=torch.float32)
    pose = torch.tensor(poses, device=device, dtype=torch.float32)
    axis = (torch.arange(_KERNEL, device=device, dtype=torch.float32)
            - (_KERNEL - 1) / 2) * (2.0 / 28.0)
    y, x = torch.meshgrid(axis, axis, indexing="ij")

    scale_x, scale_y, mirror, c, s = (
        p[:, None, None] for p in pose[:, :5].unbind(dim=-1)
    )
    u = ((c * x + s * y) * mirror / scale_x)[None, :, None]
    v = ((-s * x + c * y) / scale_y)[None, :, None]

    anchors = _deformed_rows(rows, pose) if mode == 3 else rows[:, None]
    cx, cy, sx, sy, theta, sign = (
        a[..., None, None] for a in anchors[..., :6].unbind(dim=-1)
    )
    dx, dy = u - cx, v - cy
    c, s = theta.cos(), theta.sin()
    rx = (c * dx + s * dy) / sx
    ry = (-s * dx + c * dy) / sy
    r2 = rx.square() + ry.square()

    center = _unit_sum(torch.exp(-0.5 * r2), (-2, -1))
    ring = torch.exp(-0.5 * ((r2.sqrt() - 1.8) / 0.48).square())
    surround = _unit_sum(ring, (-2, -1))
    if mode >= 2:
        short = torch.where(sx >= sy, ry, rx)
        long = torch.where(sx >= sy, rx, ry)
        flank = torch.exp(
            -0.5 * ((long / 1.10).square()
                    + ((short.abs() - 1.95) / 0.62).square())
        )
        flank = _unit_sum(flank, (-2, -1))
        aspect = torch.maximum(sx / sy, sy / sx)
        blend = 0.60 * ((aspect - 1.15) / 1.6).clamp(0.0, 1.0)
        surround = (1.0 - blend) * surround + blend * flank

    # Kernel sums are zero: a uniform brightness offset produces no response.
    kernels = gain * sign * (center - surround)
    bank.parts.weight.copy_(kernels.reshape_as(bank.parts.weight))

    w = rows[..., 6]
    if mode == 0:
        mix = _unit_sum(w, -1).unsqueeze(dim=1)
    elif mode == 1:
        cavities = _unit_sum(w[:, :4], -1)
        walls = _unit_sum(w[:, 4:], -1)
        score = torch.cat((0.62 * cavities, 0.38 * walls), dim=-1)
        discrepancy = torch.cat((cavities, -walls), dim=-1)
        mix = torch.stack((score, -score, discrepancy, -discrepancy), dim=1)
        readout = (1.0, -1.0, -0.12, -0.12)
    else:
        a = _unit_sum(w[:, :4], -1)
        b = _unit_sum(w[:, 4:7], -1)
        c = _unit_sum(w[:, 7:], -1)
        score = torch.cat((0.40 * a, 0.32 * b, 0.28 * c), dim=-1)
        deficit_b = torch.cat((a, -b, torch.zeros_like(c)), dim=-1)
        deficit_c = torch.cat((a, torch.zeros_like(b), -c), dim=-1)
        mix = torch.stack((score, -score, deficit_b, deficit_c), dim=1)
        # A strong generic match is discounted when either cue is missing.
        readout = (1.0, -1.0, -0.14, -0.14)

    mix = mix[:, None].expand(-1, len(poses), -1, -1)
    bank.mix.weight.copy_(mix.reshape_as(bank.mix.weight))
    if mode:
        readout = rows.new_tensor(readout).view(1, 4, 1, 1, 1)
        bank.readout.weight.copy_(readout.expand_as(bank.readout.weight))


def set_weights(model: nn.Module) -> None:
    """Overwrite every trainable tensor with deterministic analytic weights."""
    with torch.no_grad():
        for bank, config in zip(model.banks, _CONFIG):
            _fill_bank(bank, *config)

        eye = torch.eye(_CLASSES, device=model.head.weight.device,
                        dtype=torch.float32)
        model.head.weight.copy_(
            torch.cat([s * eye for s in (0.60, 0.40, 0.20, 0.13)], dim=1)
        )
        model.head.bias.copy_(
            model.head.bias.new_tensor((-0.035, 0.046, 0.004, -0.015, 0.033))
        )
```

</details>
