# Programming · open_torch_exp2_quality · GPT-6.2-astra

|  |  |
|---|---|
| Experiment | open_torch_exp2_quality |
| Arm / run | independent/quality_bin_astra_20261126T041156Z_ad79d3 |
| Writer | GPT-6.2-astra |
| Task | quality_bin |

## Test AUROC by round

| Test set | Round | AUROC |
|---|---|---|
| quality_camus | 0 | 0.72 |
| quality_private | 0 | 0.73 |

## Round 0

<details><summary>Prompt</summary>

Write a PyTorch neural network and all of its weights from scratch for echocardiography video image-quality classification.

TASK.
Classify the image quality of each B-mode echocardiography clip into one of these 2 classes:
  0: good
  1: bad

INPUT AND OUTPUT.
- The model receives 32 frames from an echocardiography clip as a `torch.float32` tensor `x` of shape `(B, 32, 224, 224)` with values in `[0, 1]`.
- `model(x)` must return a `torch.float32` tensor of shape `(B, 2)` containing the class logits in the order `0..1` above.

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
# This multiscale CNN uses analytically assigned spatial and temporal filters.
# Its readout favors visible structure at both scales, with penalties for
# excessive grain, flicker, and saturation. These are unvalidated quality
# priors, not weights with established clinical accuracy.

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class _Bank(nn.Module):
    def __init__(self, pre, n_filters, n_features, kernel, stride):
        super().__init__()
        self.pre = pre
        self.filters = nn.Conv3d(
            1, n_filters, kernel, stride=stride,
            padding=tuple(k // 2 for k in kernel),
            padding_mode="replicate", bias=False,
        )
        self.expand = nn.Conv3d(n_filters, 4 * n_filters, 1, groups=n_filters)
        self.mix = nn.Conv3d(4 * n_filters, n_features, 1, bias=False)
        self.pool = nn.AdaptiveAvgPool3d(1)

    def forward(self, x):
        h = self.filters(self.pre(x))
        h = F.relu(self.expand(h))
        return self.pool(F.relu(self.mix(h))).flatten(1)


class _EchoQualityNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fine = _Bank(nn.Identity(), 5, 2, (1, 7, 7), (4, 4, 4))
        self.coarse = _Bank(
            nn.AvgPool3d((2, 4, 4)), 9, 6, (3, 9, 9), (2, 2, 2)
        )
        self.hidden = nn.Linear(8, 11)
        self.logits = nn.Linear(11, 2)

    def forward(self, x):
        x = x.unsqueeze(1)
        h = torch.cat((self.fine(x), self.coarse(x)), dim=1)
        return self.logits(F.relu(self.hidden(h))).float()


def build_model() -> nn.Module:
    model = _EchoQualityNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        def grid(size):
            a = torch.arange(size, dtype=torch.float64) - size // 2
            return torch.meshgrid(a, a, indexing="ij")

        def gaussian(y, x, sigma):
            g = torch.exp(-(x.square() + y.square()) / (2 * sigma**2))
            return g / g.sum()

        def bipolar(k):
            k = k - k.mean()
            return k / k.clamp_min(0).sum()

        def oriented(y, x, sigma, i):
            angle = i * math.pi / 4
            axis = math.cos(angle) * x + math.sin(angle) * y
            return bipolar(axis * gaussian(y, x, sigma))

        def spacetime(t, k):
            return k.new_tensor(t)[:, None, None] * k[None, :, :]

        def install(bank, specs):
            # Four ReLUs per signed filter implement a bounded response:
            # zero below lo in magnitude, linear up to hi, then constant.
            bank.mix.weight.zero_()
            for i, (kernel, feature, lo, hi) in enumerate(specs):
                bank.filters.weight[i, 0].copy_(kernel)
                sl = slice(4 * i, 4 * i + 4)
                w = bank.expand.weight
                w[sl, 0, 0, 0, 0].copy_(w.new_tensor([1, 1, -1, -1]))
                b = bank.expand.bias
                b[sl].copy_(b.new_tensor([-lo, -hi, -lo, -hi]))
                count = sum(s[1] == feature for s in specs)
                m = bank.mix.weight
                m[feature, sl, 0, 0, 0].copy_(
                    m.new_tensor([1, -1, 1, -1]) / (count * (hi - lo))
                )

        y, x = grid(7)
        fine = [
            (oriented(y, x, 1.4, i)[None], 0, 0.012, 0.110)
            for i in range(4)
        ]
        impulse = torch.zeros_like(x)
        impulse[3, 3] = 1
        fine.append((
            bipolar(impulse - gaussian(y, x, 1.1))[None], 1, 0.100, 0.320
        ))
        install(model.fine, fine)

        y, x = grid(9)
        smooth_t = (0.25, 0.5, 0.25)
        coarse = [
            (spacetime(smooth_t, oriented(y, x, 1.95, i)), 0, 0.022, 0.170)
            for i in range(4)
        ]
        g = gaussian(y, x, 1.25)
        surround = bipolar(gaussian(y, x, 0.9) - gaussian(y, x, 2.9))
        coarse.extend([
            (spacetime(smooth_t, surround), 1, 0.020, 0.140),
            (spacetime((-1, 0, 1), g),      2, 0.025, 0.160),
            (spacetime((0.5, -1, 0.5), g),  3, 0.070, 0.240),
            (spacetime(smooth_t, g),        4, 0.025, 0.130),
            (spacetime(smooth_t, g),        5, 0.630, 0.900),
        ])
        install(model.coarse, coarse)

        # Pooled channels: fine structure, grain, coarse structure,
        # center-surround contrast, motion, flicker, exposure, highlights.
        h = model.hidden
        h.weight.zero_()
        h.bias.zero_()
        h.weight[:8].copy_(torch.eye(8, device=h.weight.device,
                                     dtype=h.weight.dtype))
        h.weight[8, 6], h.weight[8, 0] = 0.17, -1.0
        h.weight[9, 6], h.weight[9, 2] = 0.21, -1.0
        h.weight[10, 0], h.weight[10, 2] = 1.0, -1.7
        h.bias[10] = -0.015

        out = model.logits
        good = out.weight.new_tensor([
            1.05, -1.50, 1.65, 0.80, 0.35, -0.85, -0.40, -1.25,
            -1.40, -1.30, -1.60,
        ])
        out.weight.copy_(2.0 * torch.stack((good, -good)))
        out.bias.copy_(out.bias.new_tensor([-0.46, 0.46]))
```


<details><summary>Code written: model.py</summary>

```python
# This multiscale CNN uses analytically assigned spatial and temporal filters.
# Its readout favors visible structure at both scales, with penalties for
# excessive grain, flicker, and saturation. These are unvalidated quality
# priors, not weights with established clinical accuracy.

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class _Bank(nn.Module):
    def __init__(self, pre, n_filters, n_features, kernel, stride):
        super().__init__()
        self.pre = pre
        self.filters = nn.Conv3d(
            1, n_filters, kernel, stride=stride,
            padding=tuple(k // 2 for k in kernel),
            padding_mode="replicate", bias=False,
        )
        self.expand = nn.Conv3d(n_filters, 4 * n_filters, 1, groups=n_filters)
        self.mix = nn.Conv3d(4 * n_filters, n_features, 1, bias=False)
        self.pool = nn.AdaptiveAvgPool3d(1)

    def forward(self, x):
        h = self.filters(self.pre(x))
        h = F.relu(self.expand(h))
        return self.pool(F.relu(self.mix(h))).flatten(1)


class _EchoQualityNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fine = _Bank(nn.Identity(), 5, 2, (1, 7, 7), (4, 4, 4))
        self.coarse = _Bank(
            nn.AvgPool3d((2, 4, 4)), 9, 6, (3, 9, 9), (2, 2, 2)
        )
        self.hidden = nn.Linear(8, 11)
        self.logits = nn.Linear(11, 2)

    def forward(self, x):
        x = x.unsqueeze(1)
        h = torch.cat((self.fine(x), self.coarse(x)), dim=1)
        return self.logits(F.relu(self.hidden(h))).float()


def build_model() -> nn.Module:
    model = _EchoQualityNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        def grid(size):
            a = torch.arange(size, dtype=torch.float64) - size // 2
            return torch.meshgrid(a, a, indexing="ij")

        def gaussian(y, x, sigma):
            g = torch.exp(-(x.square() + y.square()) / (2 * sigma**2))
            return g / g.sum()

        def bipolar(k):
            k = k - k.mean()
            return k / k.clamp_min(0).sum()

        def oriented(y, x, sigma, i):
            angle = i * math.pi / 4
            axis = math.cos(angle) * x + math.sin(angle) * y
            return bipolar(axis * gaussian(y, x, sigma))

        def spacetime(t, k):
            return k.new_tensor(t)[:, None, None] * k[None, :, :]

        def install(bank, specs):
            # Four ReLUs per signed filter implement a bounded response:
            # zero below lo in magnitude, linear up to hi, then constant.
            bank.mix.weight.zero_()
            for i, (kernel, feature, lo, hi) in enumerate(specs):
                bank.filters.weight[i, 0].copy_(kernel)
                sl = slice(4 * i, 4 * i + 4)
                w = bank.expand.weight
                w[sl, 0, 0, 0, 0].copy_(w.new_tensor([1, 1, -1, -1]))
                b = bank.expand.bias
                b[sl].copy_(b.new_tensor([-lo, -hi, -lo, -hi]))
                count = sum(s[1] == feature for s in specs)
                m = bank.mix.weight
                m[feature, sl, 0, 0, 0].copy_(
                    m.new_tensor([1, -1, 1, -1]) / (count * (hi - lo))
                )

        y, x = grid(7)
        fine = [
            (oriented(y, x, 1.4, i)[None], 0, 0.012, 0.110)
            for i in range(4)
        ]
        impulse = torch.zeros_like(x)
        impulse[3, 3] = 1
        fine.append((
            bipolar(impulse - gaussian(y, x, 1.1))[None], 1, 0.100, 0.320
        ))
        install(model.fine, fine)

        y, x = grid(9)
        smooth_t = (0.25, 0.5, 0.25)
        coarse = [
            (spacetime(smooth_t, oriented(y, x, 1.95, i)), 0, 0.022, 0.170)
            for i in range(4)
        ]
        g = gaussian(y, x, 1.25)
        surround = bipolar(gaussian(y, x, 0.9) - gaussian(y, x, 2.9))
        coarse.extend([
            (spacetime(smooth_t, surround), 1, 0.020, 0.140),
            (spacetime((-1, 0, 1), g),      2, 0.025, 0.160),
            (spacetime((0.5, -1, 0.5), g),  3, 0.070, 0.240),
            (spacetime(smooth_t, g),        4, 0.025, 0.130),
            (spacetime(smooth_t, g),        5, 0.630, 0.900),
        ])
        install(model.coarse, coarse)

        # Pooled channels: fine structure, grain, coarse structure,
        # center-surround contrast, motion, flicker, exposure, highlights.
        h = model.hidden
        h.weight.zero_()
        h.bias.zero_()
        h.weight[:8].copy_(torch.eye(8, device=h.weight.device,
                                     dtype=h.weight.dtype))
        h.weight[8, 6], h.weight[8, 0] = 0.17, -1.0
        h.weight[9, 6], h.weight[9, 2] = 0.21, -1.0
        h.weight[10, 0], h.weight[10, 2] = 1.0, -1.7
        h.bias[10] = -0.015

        out = model.logits
        good = out.weight.new_tensor([
            1.05, -1.50, 1.65, 0.80, 0.35, -0.85, -0.40, -1.25,
            -1.40, -1.30, -1.60,
        ])
        out.weight.copy_(2.0 * torch.stack((good, -good)))
        out.bias.copy_(out.bias.new_tensor([-0.46, 0.46]))
```

</details>
