# Programming · open_torch_exp1_views · GPT-6.2-astra

|  |  |
|---|---|
| Experiment | open_torch_exp1_views |
| Arm / run | independent/views32_5_astra_20261126T035233Z_d25ab5 |
| Writer | GPT-6.2-astra |
| Task | views32_5 |

## Test AUROC by round

| Test set | Round | AUROC |
|---|---|---|
| views_cardiobench | 0 | 0.64 |
| views_private (5) | 0 | 0.78 |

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

```python
# With no examples to learn from, this network uses anatomical priors: its
# convolution weights encode approximate blood-pool and surrounding-wall layouts.
# Max pooling allows for pose variation. These are unvalidated initial weights,
# not weights known to achieve any particular classification accuracy.
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class _EchoViewNet(nn.Module):
    n_views = 5
    n_poses = 24  # 2 morphologies x 2 scales x 3 rotations x 2 reflections
    n_parts = 3
    kernel = 24

    def __init__(self):
        super().__init__()
        n = self.n_views * self.n_poses
        self.norm = nn.InstanceNorm2d(1, affine=False, eps=1e-4)
        self.parts = nn.Conv2d(1, n * self.n_parts, self.kernel, bias=False)
        self.combine = nn.Conv2d(n * self.n_parts, n, 1, groups=n, bias=False)

    def forward(self, x):
        b = x.shape[0]
        # Local average pooling: (B, 1, 32, 224, 224) -> (B, 1, 8, 28, 28).
        h = F.avg_pool3d(x.unsqueeze(1), kernel_size=(4, 8, 8))
        t = h.shape[2]
        h = self.norm(h.reshape(b * t, 1, 28, 28))
        h = self.combine(torch.tanh(self.parts(h)))
        h = h.reshape(b, t, self.n_views, self.n_poses, -1)
        return h.amax(dim=(3, 4)).mean(dim=1).float()


def build_model() -> nn.Module:
    model = _EchoViewNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        k = model.kernel
        axis = (torch.arange(k, dtype=torch.float32, device="cpu") + 0.5 - k / 2) / 28
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        bank = torch.empty_like(model.parts.weight, device="cpu", dtype=torch.float32)
        mixtures = torch.empty_like(model.combine.weight, device="cpu", dtype=torch.float32)

        def unit(a):
            return a / a.sum().clamp_min(1e-8)

        def union(a, b):
            return torch.maximum(a[0], b[0]), torch.maximum(a[1], b[1])

        def write_pose(view, morph, scale, rotation, reflection, index):
            # Coordinates used only to synthesize weights, never in forward().
            cr, sr = math.cos(rotation), math.sin(rotation)
            u = 0.5 + reflection * (cr * xx + sr * yy) / scale
            v = 0.5 + (-sr * xx + cr * yy) / scale
            width = (0.89, 1.10)[morph]

            def oval(cx, cy, rx, ry, degrees=0.0, taper=0.0):
                """Soft lumen and a slightly wider envelope, in atlas coordinates."""
                angle = math.radians(degrees)
                c, s = math.cos(angle), math.sin(angle)
                dx, dy = u - cx, v - cy
                p, q = c * dx + s * dy, -s * dx + c * dy
                r = rx * (1.0 + taper * (q / ry).clamp(-1.0, 1.0))
                inside = torch.sigmoid(6.0 * (1.0 - (p / r).square() - (q / ry).square()))
                outside = torch.sigmoid(
                    6.0 * (1.0 - (p / (r + 0.042)).square()
                           - (q / (ry + 0.042)).square())
                )
                return inside, outside

            extra = None
            leaflet = torch.zeros_like(u)

            if view == 0:  # A2C: long LV over LA, without a right-heart pair.
                lv = oval(0.50, 0.415, 0.119 * width, 0.226, -3, 0.22)
                distal = oval(0.52, 0.719, 0.105, 0.107)
                left = oval(0.320, 0.480, 0.044, 0.108, 8)[0]
                right = oval(0.684, 0.480, 0.044, 0.108, -8)[0]
                flank = left + right

            elif view == 1:  # A3C: LV, LA and oblique outflow tract/aortic root.
                lv = oval(0.495, 0.409, 0.119 * width, 0.220, 8, 0.22)
                distal = oval(0.435, 0.713, 0.107, 0.110, 9)
                extra = union(
                    oval(0.581, 0.565, 0.047, 0.110, -31),
                    oval(0.660, 0.696, 0.049, 0.097, -23),
                )

            elif view == 2:  # A4C: two ventricular and two atrial cavities.
                lv = oval(0.558, 0.409, 0.101 * width, 0.225, -13, 0.20)
                distal = oval(0.619, 0.715, 0.103, 0.105, -8)
                extra = union(
                    oval(0.381, 0.456, 0.080 * width, 0.174, 20, 0.26),
                    oval(0.318, 0.714, 0.094, 0.104, 10),
                )

            elif view == 3:  # PSAX Mitral: short-axis LV with anterior RV.
                lv = oval(0.518, 0.526, 0.144 * width, 0.148)
                distal = union(
                    oval(0.497, 0.316, 0.113, 0.047, -5),
                    oval(0.377, 0.367, 0.075, 0.048, -38),
                )
                if morph == 1:
                    leaflet = oval(0.518, 0.527, 0.093, 0.020, -7)[0]

            else:  # PLAX Standard: elongated LV, posterior LA and anterior root.
                lv = oval(0.406, 0.507, 0.207, 0.092 * width, -8)
                distal = oval(0.666, 0.625, 0.120, 0.083, -4)
                extra = union(
                    oval(0.670, 0.421, 0.139, 0.050, -12),
                    oval(0.458, 0.300, 0.132, 0.055, -5),
                )

            occupied = torch.maximum(lv[0], distal[0])
            if extra is not None:
                occupied = torch.maximum(occupied, extra[0])

            def wall(region):
                return (region[1] - region[0]).clamp_min(0) * (1.0 - occupied)

            def contrast(bright, dark):
                # Zero DC response; positive activation for relatively dark blood.
                return unit(bright) - unit(dark)

            lv_dark = lv[0].square() * (1.0 - leaflet)
            w0 = contrast(wall(lv) + 0.45 * leaflet, lv_dark)
            w1 = contrast(wall(distal), distal[0].square())

            if view == 0:
                w2 = contrast(flank * (1.0 - occupied), lv_dark)
                mix = (0.45, 0.30, 0.25)
            elif view == 3:
                # Superior/inferior closure distinguishes the short axis from
                # the open ends of a similarly wide longitudinal blood pool.
                caps = ((v - 0.526).abs() / 0.148).clamp(max=1.2).square()
                w2 = contrast(wall(lv) * caps + 0.65 * leaflet, lv_dark)
                mix = (0.42, 0.26, 0.32)
            else:
                w2 = contrast(wall(extra), extra[0].square())
                mix = (0.40, 0.25, 0.35)

            bank[3 * index:3 * index + 3, 0].copy_(
                0.85 * torch.stack((w0, w1, w2))
            )
            mixtures[index, :, 0, 0].copy_(torch.tensor(mix) * 6.0)

        n = 0
        for view in range(5):
            for morph in range(2):
                for scale in (0.86, 1.08):
                    for degrees in (-16, 0, 16):
                        for reflection in (-1, 1):
                            write_pose(view, morph, scale, math.radians(degrees), reflection, n)
                            n += 1

        model.parts.weight.copy_(bank)
        model.combine.weight.copy_(mixtures)
```


<details><summary>Code written: model.py</summary>

```python
# With no examples to learn from, this network uses anatomical priors: its
# convolution weights encode approximate blood-pool and surrounding-wall layouts.
# Max pooling allows for pose variation. These are unvalidated initial weights,
# not weights known to achieve any particular classification accuracy.
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class _EchoViewNet(nn.Module):
    n_views = 5
    n_poses = 24  # 2 morphologies x 2 scales x 3 rotations x 2 reflections
    n_parts = 3
    kernel = 24

    def __init__(self):
        super().__init__()
        n = self.n_views * self.n_poses
        self.norm = nn.InstanceNorm2d(1, affine=False, eps=1e-4)
        self.parts = nn.Conv2d(1, n * self.n_parts, self.kernel, bias=False)
        self.combine = nn.Conv2d(n * self.n_parts, n, 1, groups=n, bias=False)

    def forward(self, x):
        b = x.shape[0]
        # Local average pooling: (B, 1, 32, 224, 224) -> (B, 1, 8, 28, 28).
        h = F.avg_pool3d(x.unsqueeze(1), kernel_size=(4, 8, 8))
        t = h.shape[2]
        h = self.norm(h.reshape(b * t, 1, 28, 28))
        h = self.combine(torch.tanh(self.parts(h)))
        h = h.reshape(b, t, self.n_views, self.n_poses, -1)
        return h.amax(dim=(3, 4)).mean(dim=1).float()


def build_model() -> nn.Module:
    model = _EchoViewNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        k = model.kernel
        axis = (torch.arange(k, dtype=torch.float32, device="cpu") + 0.5 - k / 2) / 28
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        bank = torch.empty_like(model.parts.weight, device="cpu", dtype=torch.float32)
        mixtures = torch.empty_like(model.combine.weight, device="cpu", dtype=torch.float32)

        def unit(a):
            return a / a.sum().clamp_min(1e-8)

        def union(a, b):
            return torch.maximum(a[0], b[0]), torch.maximum(a[1], b[1])

        def write_pose(view, morph, scale, rotation, reflection, index):
            # Coordinates used only to synthesize weights, never in forward().
            cr, sr = math.cos(rotation), math.sin(rotation)
            u = 0.5 + reflection * (cr * xx + sr * yy) / scale
            v = 0.5 + (-sr * xx + cr * yy) / scale
            width = (0.89, 1.10)[morph]

            def oval(cx, cy, rx, ry, degrees=0.0, taper=0.0):
                """Soft lumen and a slightly wider envelope, in atlas coordinates."""
                angle = math.radians(degrees)
                c, s = math.cos(angle), math.sin(angle)
                dx, dy = u - cx, v - cy
                p, q = c * dx + s * dy, -s * dx + c * dy
                r = rx * (1.0 + taper * (q / ry).clamp(-1.0, 1.0))
                inside = torch.sigmoid(6.0 * (1.0 - (p / r).square() - (q / ry).square()))
                outside = torch.sigmoid(
                    6.0 * (1.0 - (p / (r + 0.042)).square()
                           - (q / (ry + 0.042)).square())
                )
                return inside, outside

            extra = None
            leaflet = torch.zeros_like(u)

            if view == 0:  # A2C: long LV over LA, without a right-heart pair.
                lv = oval(0.50, 0.415, 0.119 * width, 0.226, -3, 0.22)
                distal = oval(0.52, 0.719, 0.105, 0.107)
                left = oval(0.320, 0.480, 0.044, 0.108, 8)[0]
                right = oval(0.684, 0.480, 0.044, 0.108, -8)[0]
                flank = left + right

            elif view == 1:  # A3C: LV, LA and oblique outflow tract/aortic root.
                lv = oval(0.495, 0.409, 0.119 * width, 0.220, 8, 0.22)
                distal = oval(0.435, 0.713, 0.107, 0.110, 9)
                extra = union(
                    oval(0.581, 0.565, 0.047, 0.110, -31),
                    oval(0.660, 0.696, 0.049, 0.097, -23),
                )

            elif view == 2:  # A4C: two ventricular and two atrial cavities.
                lv = oval(0.558, 0.409, 0.101 * width, 0.225, -13, 0.20)
                distal = oval(0.619, 0.715, 0.103, 0.105, -8)
                extra = union(
                    oval(0.381, 0.456, 0.080 * width, 0.174, 20, 0.26),
                    oval(0.318, 0.714, 0.094, 0.104, 10),
                )

            elif view == 3:  # PSAX Mitral: short-axis LV with anterior RV.
                lv = oval(0.518, 0.526, 0.144 * width, 0.148)
                distal = union(
                    oval(0.497, 0.316, 0.113, 0.047, -5),
                    oval(0.377, 0.367, 0.075, 0.048, -38),
                )
                if morph == 1:
                    leaflet = oval(0.518, 0.527, 0.093, 0.020, -7)[0]

            else:  # PLAX Standard: elongated LV, posterior LA and anterior root.
                lv = oval(0.406, 0.507, 0.207, 0.092 * width, -8)
                distal = oval(0.666, 0.625, 0.120, 0.083, -4)
                extra = union(
                    oval(0.670, 0.421, 0.139, 0.050, -12),
                    oval(0.458, 0.300, 0.132, 0.055, -5),
                )

            occupied = torch.maximum(lv[0], distal[0])
            if extra is not None:
                occupied = torch.maximum(occupied, extra[0])

            def wall(region):
                return (region[1] - region[0]).clamp_min(0) * (1.0 - occupied)

            def contrast(bright, dark):
                # Zero DC response; positive activation for relatively dark blood.
                return unit(bright) - unit(dark)

            lv_dark = lv[0].square() * (1.0 - leaflet)
            w0 = contrast(wall(lv) + 0.45 * leaflet, lv_dark)
            w1 = contrast(wall(distal), distal[0].square())

            if view == 0:
                w2 = contrast(flank * (1.0 - occupied), lv_dark)
                mix = (0.45, 0.30, 0.25)
            elif view == 3:
                # Superior/inferior closure distinguishes the short axis from
                # the open ends of a similarly wide longitudinal blood pool.
                caps = ((v - 0.526).abs() / 0.148).clamp(max=1.2).square()
                w2 = contrast(wall(lv) * caps + 0.65 * leaflet, lv_dark)
                mix = (0.42, 0.26, 0.32)
            else:
                w2 = contrast(wall(extra), extra[0].square())
                mix = (0.40, 0.25, 0.35)

            bank[3 * index:3 * index + 3, 0].copy_(
                0.85 * torch.stack((w0, w1, w2))
            )
            mixtures[index, :, 0, 0].copy_(torch.tensor(mix) * 6.0)

        n = 0
        for view in range(5):
            for morph in range(2):
                for scale in (0.86, 1.08):
                    for degrees in (-16, 0, 16):
                        for reflection in (-1, 1):
                            write_pose(view, morph, scale, math.radians(degrees), reflection, n)
                            n += 1

        model.parts.weight.copy_(bank)
        model.combine.weight.copy_(mixtures)
```

</details>
