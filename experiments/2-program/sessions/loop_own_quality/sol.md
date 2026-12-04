# Programming · loop_own_quality · GPT-6.2-sol

|  |  |
|---|---|
| Experiment | loop_own_quality |
| Arm / run | sol_20261128T235202Z_b4226d |
| Writer | GPT-6.2-sol |
| Task | quality |

## Test AUROC by round

The round marked * had the best validation AUROC.

| Test set | Round | AUROC |
|---|---|---|
| quality_camus | 0 | 0.73 |
| quality_camus | 0 | 0.54 |
| quality_camus | 1 | 0.73 |
| quality_camus | 2 | 0.73 |
| quality_camus | 3 | 0.73 |
| quality_camus | 4 | 0.73 |
| quality_camus | 5 * | 0.73 |
| quality_private | 0 | 0.66 |
| quality_private | 0 | 0.37 |
| quality_private | 1 | 0.66 |
| quality_private | 2 | 0.68 |
| quality_private | 3 | 0.68 |
| quality_private | 4 | 0.68 |
| quality_private | 5 * | 0.68 |

<details><summary>System prompt</summary>

Answer the user's request with brief reasoning followed by a single self-contained Python code block.


</details>

## Round 0

<details><summary>Prompt</summary>

Write a PyTorch neural network and all of its weights from scratch for echocardiography video image-quality classification.

TASK.
Classify the image quality of each B-mode echocardiography clip into one of these 2 classes:
  0: good
  1: bad

INPUT AND OUTPUT.
- The model receives 16 frames from an echocardiography clip as a `torch.float32` tensor `x` of shape `(B, 16, 224, 224)` with values in `[0, 1]`.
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

This untrained baseline uses fixed neural filters for exposure, spatial structure, and abrupt frame-to-frame changes. Its logits are not clinically validated or calibrated.

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class EchoQualityNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial = nn.Conv2d(
            1, 27, kernel_size=13, stride=4, padding=6, dtype=torch.float32
        )
        self.temporal = nn.Conv3d(
            1, 4, kernel_size=(2, 7, 7), stride=(1, 4, 4),
            padding=(0, 3, 3), dtype=torch.float32
        )
        self.pool = nn.AdaptiveAvgPool3d((1, 7, 7))
        self.evidence = nn.Linear(31 * 49, 6, bias=False, dtype=torch.float32)
        self.assess = nn.Linear(6, 7, dtype=torch.float32)
        self.classifier = nn.Linear(7, 2, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, h, w = x.shape
        s = F.relu(self.spatial(x.reshape(b * t, 1, h, w)))
        s = s.reshape(b, t, 27, s.shape[-2], s.shape[-1]).transpose(1, 2)
        v = F.relu(self.temporal(x.unsqueeze(1)))
        z = torch.cat((self.pool(s), self.pool(v)), dim=1).flatten(1)
        z = F.relu(self.assess(self.evidence(z)))
        return self.classifier(z).float()


def build_model() -> nn.Module:
    return EchoQualityNet()


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()

        def gaussian(radius, sigma):
            a = torch.arange(-radius, radius + 1, dtype=torch.float32)
            g = torch.exp(-0.5 * (a / sigma).square())
            k = g[:, None] * g[None, :]
            return k / k.sum()

        def unit_contrast(kernel):
            # Zero-sum filters have unit positive and negative lobe mass.
            return kernel / kernel.clamp_min(0).sum()

        # A soft spatial prior reduces the influence of borders and overlays
        # without requiring a hard-coded sector mask in forward().
        roi = torch.tensor(
            [
                math.exp(-0.5 * (((r / 3 - 0.10) / 0.58) ** 2
                                 + ((c / 3) / 0.46) ** 2))
                for r in range(-3, 4)
                for c in range(-3, 4)
            ],
            dtype=torch.float32,
        )
        roi /= roi.sum()

        def add_response(conv, row, offset, kernel, feature, low, high=None,
                         gain=1.0):
            # Two ReLU channels implement a bounded ramp in the next layer.
            if high is None:
                knots = ((low, gain / (1.0 - low)),)
            else:
                scale = gain / (high - low)
                knots = ((low, scale), (high, -scale))
            for threshold, coefficient in knots:
                conv.weight[row, 0].copy_(kernel)
                conv.bias[row].fill_(-threshold)
                start = (offset + row) * 49
                model.evidence.weight[feature, start:start + 49].copy_(
                    roi * coefficient
                )
                row += 1
            return row

        broad = gaussian(6, 3.1)
        row = 0
        # Evidence order: coverage, overexposure, coarse edges, local detail,
        # pixel-scale roughness, abrupt temporal change.
        row = add_response(model.spatial, row, 0, broad, 0, 0.025, 0.145)
        row = add_response(model.spatial, row, 0, broad, 1, 0.65)

        a = torch.arange(-6, 7, dtype=torch.float32)
        yy, xx = torch.meshgrid(a, a, indexing="ij")
        for projection in (xx, yy, xx + yy, xx - yy):
            edge = unit_contrast(projection.sign())
            for sign in (-1.0, 1.0):
                row = add_response(
                    model.spatial, row, 0, sign * edge, 2,
                    0.015, 0.135, gain=0.25
                )

        detail = unit_contrast(gaussian(6, 1.4) - broad)
        impulse = torch.zeros_like(broad)
        impulse[6, 6] = 1.0
        roughness = unit_contrast(impulse - gaussian(6, 0.9))
        for feature, kernel, low, high in (
            (3, detail, 0.020, 0.160),
            (4, roughness, 0.030, 0.230),
        ):
            for sign in (-1.0, 1.0):
                row = add_response(
                    model.spatial, row, 0, sign * kernel, feature, low, high
                )
        assert row == model.spatial.out_channels

        smooth = gaussian(3, 1.8)
        change = torch.stack((-smooth, smooth))
        row = 0
        for sign in (-1.0, 1.0):
            row = add_response(
                model.temporal, row, 27, sign * change, 5, 0.10, 0.35
            )
        assert row == model.temporal.out_channels

        model.assess.weight.copy_(torch.tensor([
            [-1.0, 0.0,  0.0,  0.0, 0.0, 0.0],  # Low signal coverage
            [ 0.0, 0.0, -1.0,  0.0, 0.0, 0.0],  # Weak coarse structure
            [ 0.0, 0.0,  0.0, -1.0, 0.0, 0.0],  # Weak local detail
            [ 0.0, 1.0,  0.0,  0.0, 0.0, 0.0],  # Excess brightness
            [ 0.0, 0.0, -0.8,  0.0, 1.0, 0.0],  # Roughness without structure
            [ 0.0, 0.0,  0.0,  0.0, 0.0, 1.0],  # Abrupt temporal change
            [ 0.0, 0.0,  1.0,  0.0, 0.0, 0.0],  # Strong coarse structure
        ], dtype=torch.float32))
        model.assess.bias.copy_(torch.tensor(
            [0.48, 0.14, 0.105, -0.06, -0.16, -0.09, -0.13],
            dtype=torch.float32,
        ))

        bad = torch.tensor(
            [2.3, 4.0, 1.45, 1.7, 1.6, 0.8, -0.45], dtype=torch.float32
        )
        model.classifier.weight.copy_(torch.stack((-bad, bad)))
        model.classifier.bias.copy_(torch.tensor([0.24, -0.24], dtype=torch.float32))
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `quality`: balanced accuracy 0.538 (chance 0.500), accuracy 0.537
AUROC of your `bad` probability: 0.610 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.738                         112
bad              0.338                          48
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      59            21
bad                       53            27
```

</details>

<details><summary>Code written: model.py</summary>

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class EchoQualityNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial = nn.Conv2d(
            1, 27, kernel_size=13, stride=4, padding=6, dtype=torch.float32
        )
        self.temporal = nn.Conv3d(
            1, 4, kernel_size=(2, 7, 7), stride=(1, 4, 4),
            padding=(0, 3, 3), dtype=torch.float32
        )
        self.pool = nn.AdaptiveAvgPool3d((1, 7, 7))
        self.evidence = nn.Linear(31 * 49, 6, bias=False, dtype=torch.float32)
        self.assess = nn.Linear(6, 7, dtype=torch.float32)
        self.classifier = nn.Linear(7, 2, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, h, w = x.shape
        s = F.relu(self.spatial(x.reshape(b * t, 1, h, w)))
        s = s.reshape(b, t, 27, s.shape[-2], s.shape[-1]).transpose(1, 2)
        v = F.relu(self.temporal(x.unsqueeze(1)))
        z = torch.cat((self.pool(s), self.pool(v)), dim=1).flatten(1)
        z = F.relu(self.assess(self.evidence(z)))
        return self.classifier(z).float()


def build_model() -> nn.Module:
    return EchoQualityNet()


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()

        def gaussian(radius, sigma):
            a = torch.arange(-radius, radius + 1, dtype=torch.float32)
            g = torch.exp(-0.5 * (a / sigma).square())
            k = g[:, None] * g[None, :]
            return k / k.sum()

        def unit_contrast(kernel):
            # Zero-sum filters have unit positive and negative lobe mass.
            return kernel / kernel.clamp_min(0).sum()

        # A soft spatial prior reduces the influence of borders and overlays
        # without requiring a hard-coded sector mask in forward().
        roi = torch.tensor(
            [
                math.exp(-0.5 * (((r / 3 - 0.10) / 0.58) ** 2
                                 + ((c / 3) / 0.46) ** 2))
                for r in range(-3, 4)
                for c in range(-3, 4)
            ],
            dtype=torch.float32,
        )
        roi /= roi.sum()

        def add_response(conv, row, offset, kernel, feature, low, high=None,
                         gain=1.0):
            # Two ReLU channels implement a bounded ramp in the next layer.
            if high is None:
                knots = ((low, gain / (1.0 - low)),)
            else:
                scale = gain / (high - low)
                knots = ((low, scale), (high, -scale))
            for threshold, coefficient in knots:
                conv.weight[row, 0].copy_(kernel)
                conv.bias[row].fill_(-threshold)
                start = (offset + row) * 49
                model.evidence.weight[feature, start:start + 49].copy_(
                    roi * coefficient
                )
                row += 1
            return row

        broad = gaussian(6, 3.1)
        row = 0
        # Evidence order: coverage, overexposure, coarse edges, local detail,
        # pixel-scale roughness, abrupt temporal change.
        row = add_response(model.spatial, row, 0, broad, 0, 0.025, 0.145)
        row = add_response(model.spatial, row, 0, broad, 1, 0.65)

        a = torch.arange(-6, 7, dtype=torch.float32)
        yy, xx = torch.meshgrid(a, a, indexing="ij")
        for projection in (xx, yy, xx + yy, xx - yy):
            edge = unit_contrast(projection.sign())
            for sign in (-1.0, 1.0):
                row = add_response(
                    model.spatial, row, 0, sign * edge, 2,
                    0.015, 0.135, gain=0.25
                )

        detail = unit_contrast(gaussian(6, 1.4) - broad)
        impulse = torch.zeros_like(broad)
        impulse[6, 6] = 1.0
        roughness = unit_contrast(impulse - gaussian(6, 0.9))
        for feature, kernel, low, high in (
            (3, detail, 0.020, 0.160),
            (4, roughness, 0.030, 0.230),
        ):
            for sign in (-1.0, 1.0):
                row = add_response(
                    model.spatial, row, 0, sign * kernel, feature, low, high
                )
        assert row == model.spatial.out_channels

        smooth = gaussian(3, 1.8)
        change = torch.stack((-smooth, smooth))
        row = 0
        for sign in (-1.0, 1.0):
            row = add_response(
                model.temporal, row, 27, sign * change, 5, 0.10, 0.35
            )
        assert row == model.temporal.out_channels

        model.assess.weight.copy_(torch.tensor([
            [-1.0, 0.0,  0.0,  0.0, 0.0, 0.0],  # Low signal coverage
            [ 0.0, 0.0, -1.0,  0.0, 0.0, 0.0],  # Weak coarse structure
            [ 0.0, 0.0,  0.0, -1.0, 0.0, 0.0],  # Weak local detail
            [ 0.0, 1.0,  0.0,  0.0, 0.0, 0.0],  # Excess brightness
            [ 0.0, 0.0, -0.8,  0.0, 1.0, 0.0],  # Roughness without structure
            [ 0.0, 0.0,  0.0,  0.0, 0.0, 1.0],  # Abrupt temporal change
            [ 0.0, 0.0,  1.0,  0.0, 0.0, 0.0],  # Strong coarse structure
        ], dtype=torch.float32))
        model.assess.bias.copy_(torch.tensor(
            [0.48, 0.14, 0.105, -0.06, -0.16, -0.09, -0.13],
            dtype=torch.float32,
        ))

        bad = torch.tensor(
            [2.3, 4.0, 1.45, 1.7, 1.6, 0.8, -0.45], dtype=torch.float32
        )
        model.classifier.weight.copy_(torch.stack((-bad, bad)))
        model.classifier.bias.copy_(torch.tensor([0.24, -0.24], dtype=torch.float32))
```

</details>

## Round 1

<details><summary>Prompt</summary>

Results of round 0 (you have 5 more revision(s) after this one).

We ran the network from your last reply on 160 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `quality`: balanced accuracy 0.538 (chance 0.500), accuracy 0.537
AUROC of your `bad` probability: 0.610 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.738                         112
bad              0.338                          48
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      59            21
bad                       53            27

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

I lowered the cutoff for predicting `bad` from `0.24` to `0.16` on the network’s internal score. The previous cutoff flagged only 48 of 160 clips as bad. This change targets missed bad clips while preserving the score ranking, so AUROC should remain unchanged.

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class EchoQualityNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial = nn.Conv2d(
            1, 27, kernel_size=13, stride=4, padding=6, dtype=torch.float32
        )
        self.temporal = nn.Conv3d(
            1, 4, kernel_size=(2, 7, 7), stride=(1, 4, 4),
            padding=(0, 3, 3), dtype=torch.float32,
        )
        self.pool = nn.AdaptiveAvgPool3d((1, 7, 7))
        self.evidence = nn.Linear(31 * 49, 6, bias=False, dtype=torch.float32)
        self.assess = nn.Linear(6, 7, dtype=torch.float32)
        self.classifier = nn.Linear(7, 2, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, h, w = x.shape
        spatial = F.relu(self.spatial(x.reshape(b * t, 1, h, w)))
        spatial = spatial.reshape(
            b, t, 27, spatial.shape[-2], spatial.shape[-1]
        ).transpose(1, 2)
        temporal = F.relu(self.temporal(x.unsqueeze(1)))
        features = torch.cat(
            (self.pool(spatial), self.pool(temporal)), dim=1
        ).flatten(1)
        return self.classifier(F.relu(self.assess(self.evidence(features)))).float()


def build_model() -> nn.Module:
    return EchoQualityNet()


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()

        def gaussian(radius, sigma):
            a = torch.arange(-radius, radius + 1, dtype=torch.float32)
            g = torch.exp(-0.5 * (a / sigma).square())
            kernel = g[:, None] * g[None, :]
            return kernel / kernel.sum()

        def unit_contrast(kernel):
            return kernel / kernel.clamp_min(0).sum()

        roi = torch.tensor(
            [
                math.exp(
                    -0.5 * (((r / 3 - 0.10) / 0.58) ** 2
                            + ((c / 3) / 0.46) ** 2)
                )
                for r in range(-3, 4)
                for c in range(-3, 4)
            ],
            dtype=torch.float32,
        )
        roi /= roi.sum()

        def add_response(conv, row, offset, kernel, feature, low, high=None,
                         gain=1.0):
            # Subtracting two shifted ReLUs gives a bounded response ramp.
            if high is None:
                knots = ((low, gain / (1.0 - low)),)
            else:
                scale = gain / (high - low)
                knots = ((low, scale), (high, -scale))
            for threshold, coefficient in knots:
                conv.weight[row, 0].copy_(kernel)
                conv.bias[row].fill_(-threshold)
                start = (offset + row) * 49
                model.evidence.weight[feature, start:start + 49].copy_(
                    roi * coefficient
                )
                row += 1
            return row

        broad = gaussian(6, 3.1)
        row = 0
        # Evidence: coverage, overexposure, coarse edges, local detail,
        # pixel-scale roughness, and abrupt temporal change.
        row = add_response(model.spatial, row, 0, broad, 0, 0.025, 0.145)
        row = add_response(model.spatial, row, 0, broad, 1, 0.65)

        a = torch.arange(-6, 7, dtype=torch.float32)
        yy, xx = torch.meshgrid(a, a, indexing="ij")
        for projection in (xx, yy, xx + yy, xx - yy):
            edge = unit_contrast(projection.sign())
            for sign in (-1.0, 1.0):
                row = add_response(
                    model.spatial, row, 0, sign * edge, 2,
                    0.015, 0.135, gain=0.25,
                )

        detail = unit_contrast(gaussian(6, 1.4) - broad)
        impulse = torch.zeros_like(broad)
        impulse[6, 6] = 1.0
        roughness = unit_contrast(impulse - gaussian(6, 0.9))
        for feature, kernel, low, high in (
            (3, detail, 0.020, 0.160),
            (4, roughness, 0.030, 0.230),
        ):
            for sign in (-1.0, 1.0):
                row = add_response(
                    model.spatial, row, 0, sign * kernel, feature, low, high
                )
        assert row == model.spatial.out_channels

        smooth = gaussian(3, 1.8)
        change = torch.stack((-smooth, smooth))
        row = 0
        for sign in (-1.0, 1.0):
            row = add_response(
                model.temporal, row, 27, sign * change, 5, 0.10, 0.35
            )
        assert row == model.temporal.out_channels

        model.assess.weight.copy_(torch.tensor([
            [-1.0, 0.0,  0.0,  0.0, 0.0, 0.0],
            [ 0.0, 0.0, -1.0,  0.0, 0.0, 0.0],
            [ 0.0, 0.0,  0.0, -1.0, 0.0, 0.0],
            [ 0.0, 1.0,  0.0,  0.0, 0.0, 0.0],
            [ 0.0, 0.0, -0.8,  0.0, 1.0, 0.0],
            [ 0.0, 0.0,  0.0,  0.0, 0.0, 1.0],
            [ 0.0, 0.0,  1.0,  0.0, 0.0, 0.0],
        ], dtype=torch.float32))
        model.assess.bias.copy_(torch.tensor(
            [0.48, 0.14, 0.105, -0.06, -0.16, -0.09, -0.13],
            dtype=torch.float32,
        ))

        bad = torch.tensor(
            [2.3, 4.0, 1.45, 1.7, 1.6, 0.8, -0.45], dtype=torch.float32
        )
        model.classifier.weight.copy_(torch.stack((-bad, bad)))
        model.classifier.bias.copy_(torch.tensor([0.16, -0.16], dtype=torch.float32))
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `quality`: balanced accuracy 0.531 (chance 0.500), accuracy 0.531
AUROC of your `bad` probability: 0.610 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.675                         103
bad              0.388                          57
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      54            26
bad                       49            31
```

</details>

<details><summary>Code written: model.py</summary>

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class EchoQualityNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial = nn.Conv2d(
            1, 27, kernel_size=13, stride=4, padding=6, dtype=torch.float32
        )
        self.temporal = nn.Conv3d(
            1, 4, kernel_size=(2, 7, 7), stride=(1, 4, 4),
            padding=(0, 3, 3), dtype=torch.float32,
        )
        self.pool = nn.AdaptiveAvgPool3d((1, 7, 7))
        self.evidence = nn.Linear(31 * 49, 6, bias=False, dtype=torch.float32)
        self.assess = nn.Linear(6, 7, dtype=torch.float32)
        self.classifier = nn.Linear(7, 2, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, h, w = x.shape
        spatial = F.relu(self.spatial(x.reshape(b * t, 1, h, w)))
        spatial = spatial.reshape(
            b, t, 27, spatial.shape[-2], spatial.shape[-1]
        ).transpose(1, 2)
        temporal = F.relu(self.temporal(x.unsqueeze(1)))
        features = torch.cat(
            (self.pool(spatial), self.pool(temporal)), dim=1
        ).flatten(1)
        return self.classifier(F.relu(self.assess(self.evidence(features)))).float()


def build_model() -> nn.Module:
    return EchoQualityNet()


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()

        def gaussian(radius, sigma):
            a = torch.arange(-radius, radius + 1, dtype=torch.float32)
            g = torch.exp(-0.5 * (a / sigma).square())
            kernel = g[:, None] * g[None, :]
            return kernel / kernel.sum()

        def unit_contrast(kernel):
            return kernel / kernel.clamp_min(0).sum()

        roi = torch.tensor(
            [
                math.exp(
                    -0.5 * (((r / 3 - 0.10) / 0.58) ** 2
                            + ((c / 3) / 0.46) ** 2)
                )
                for r in range(-3, 4)
                for c in range(-3, 4)
            ],
            dtype=torch.float32,
        )
        roi /= roi.sum()

        def add_response(conv, row, offset, kernel, feature, low, high=None,
                         gain=1.0):
            # Subtracting two shifted ReLUs gives a bounded response ramp.
            if high is None:
                knots = ((low, gain / (1.0 - low)),)
            else:
                scale = gain / (high - low)
                knots = ((low, scale), (high, -scale))
            for threshold, coefficient in knots:
                conv.weight[row, 0].copy_(kernel)
                conv.bias[row].fill_(-threshold)
                start = (offset + row) * 49
                model.evidence.weight[feature, start:start + 49].copy_(
                    roi * coefficient
                )
                row += 1
            return row

        broad = gaussian(6, 3.1)
        row = 0
        # Evidence: coverage, overexposure, coarse edges, local detail,
        # pixel-scale roughness, and abrupt temporal change.
        row = add_response(model.spatial, row, 0, broad, 0, 0.025, 0.145)
        row = add_response(model.spatial, row, 0, broad, 1, 0.65)

        a = torch.arange(-6, 7, dtype=torch.float32)
        yy, xx = torch.meshgrid(a, a, indexing="ij")
        for projection in (xx, yy, xx + yy, xx - yy):
            edge = unit_contrast(projection.sign())
            for sign in (-1.0, 1.0):
                row = add_response(
                    model.spatial, row, 0, sign * edge, 2,
                    0.015, 0.135, gain=0.25,
                )

        detail = unit_contrast(gaussian(6, 1.4) - broad)
        impulse = torch.zeros_like(broad)
        impulse[6, 6] = 1.0
        roughness = unit_contrast(impulse - gaussian(6, 0.9))
        for feature, kernel, low, high in (
            (3, detail, 0.020, 0.160),
            (4, roughness, 0.030, 0.230),
        ):
            for sign in (-1.0, 1.0):
                row = add_response(
                    model.spatial, row, 0, sign * kernel, feature, low, high
                )
        assert row == model.spatial.out_channels

        smooth = gaussian(3, 1.8)
        change = torch.stack((-smooth, smooth))
        row = 0
        for sign in (-1.0, 1.0):
            row = add_response(
                model.temporal, row, 27, sign * change, 5, 0.10, 0.35
            )
        assert row == model.temporal.out_channels

        model.assess.weight.copy_(torch.tensor([
            [-1.0, 0.0,  0.0,  0.0, 0.0, 0.0],
            [ 0.0, 0.0, -1.0,  0.0, 0.0, 0.0],
            [ 0.0, 0.0,  0.0, -1.0, 0.0, 0.0],
            [ 0.0, 1.0,  0.0,  0.0, 0.0, 0.0],
            [ 0.0, 0.0, -0.8,  0.0, 1.0, 0.0],
            [ 0.0, 0.0,  0.0,  0.0, 0.0, 1.0],
            [ 0.0, 0.0,  1.0,  0.0, 0.0, 0.0],
        ], dtype=torch.float32))
        model.assess.bias.copy_(torch.tensor(
            [0.48, 0.14, 0.105, -0.06, -0.16, -0.09, -0.13],
            dtype=torch.float32,
        ))

        bad = torch.tensor(
            [2.3, 4.0, 1.45, 1.7, 1.6, 0.8, -0.45], dtype=torch.float32
        )
        model.classifier.weight.copy_(torch.stack((-bad, bad)))
        model.classifier.bias.copy_(torch.tensor([0.16, -0.16], dtype=torch.float32))
```

</details>

## Round 2

<details><summary>Prompt</summary>

Results of round 1 (you have 4 more revision(s) after this one).

We ran the network from your last reply on 160 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `quality`: balanced accuracy 0.531 (chance 0.500), accuracy 0.531
AUROC of your `bad` probability: 0.610 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.675                         103
bad              0.388                          57
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      54            26
bad                       49            31

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

The cutoff change did not improve balanced accuracy. This revision keeps the original clip-level features and adds a small patch-level correction: it distinguishes dark regions from illuminated regions that lack structure, and checks whether fine texture overwhelms larger contours.

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class EchoQualityNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial = nn.Conv2d(
            1, 27, kernel_size=13, stride=4, padding=6, dtype=torch.float32
        )
        self.temporal = nn.Conv3d(
            1, 4, kernel_size=(2, 7, 7), stride=(1, 4, 4),
            padding=(0, 3, 3), dtype=torch.float32,
        )
        self.pool = nn.AdaptiveAvgPool3d((1, 7, 7))
        self.evidence = nn.Conv2d(31, 6, 1, bias=False, dtype=torch.float32)
        self.local_assess = nn.Conv2d(6, 3, 1, dtype=torch.float32)
        self.region_pool = nn.Linear(49, 1, bias=False, dtype=torch.float32)
        self.global_assess = nn.Linear(6, 7, dtype=torch.float32)
        self.classifier = nn.Linear(10, 2, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, h, w = x.shape
        s = F.relu(self.spatial(x.reshape(b * t, 1, h, w)))
        s = s.reshape(b, t, s.shape[1], s.shape[2], s.shape[3]).transpose(1, 2)
        v = F.relu(self.temporal(x.unsqueeze(1)))

        pooled = torch.cat((self.pool(s), self.pool(v)), dim=1).squeeze(2)
        evidence = self.evidence(pooled)

        global_features = self.region_pool(evidence.flatten(2)).squeeze(-1)
        global_features = F.relu(self.global_assess(global_features))

        local_features = F.relu(self.local_assess(evidence))
        local_features = self.region_pool(local_features.flatten(2)).squeeze(-1)

        return self.classifier(
            torch.cat((global_features, local_features), dim=1)
        ).float()


def build_model() -> nn.Module:
    return EchoQualityNet()


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()

        device = model.spatial.weight.device

        def tensor(values):
            return torch.tensor(values, dtype=torch.float32, device=device)

        def gaussian(radius, sigma):
            a = torch.arange(
                -radius, radius + 1, dtype=torch.float32, device=device
            )
            g = torch.exp(-0.5 * (a / sigma).square())
            kernel = g[:, None] * g[None, :]
            return kernel / kernel.sum()

        def unit_contrast(kernel):
            return kernel / kernel.clamp_min(0).sum()

        roi = tensor([
            math.exp(
                -0.5 * (((r / 3 - 0.10) / 0.58) ** 2
                        + ((c / 3) / 0.46) ** 2)
            )
            for r in range(-3, 4)
            for c in range(-3, 4)
        ])
        model.region_pool.weight[0].copy_(roi / roi.sum())

        def add_response(
            conv, row, offset, kernel, feature, low, high=None, gain=1.0
        ):
            # A pair of shifted ReLUs gives a bounded response ramp.
            if high is None:
                knots = ((low, gain / (1.0 - low)),)
            else:
                scale = gain / (high - low)
                knots = ((low, scale), (high, -scale))
            for threshold, coefficient in knots:
                conv.weight[row, 0].copy_(kernel)
                conv.bias[row].fill_(-threshold)
                model.evidence.weight[feature, offset + row, 0, 0].fill_(
                    coefficient
                )
                row += 1
            return row

        # Evidence: coverage, overexposure, coarse contours, local detail,
        # pixel-scale roughness, abrupt temporal change.
        broad = gaussian(6, 3.1)
        row = add_response(model.spatial, 0, 0, broad, 0, 0.025, 0.145)
        row = add_response(model.spatial, row, 0, broad, 1, 0.65)

        a = torch.arange(-6, 7, dtype=torch.float32, device=device)
        yy, xx = torch.meshgrid(a, a, indexing="ij")
        for projection in (xx, yy, xx + yy, xx - yy):
            edge = unit_contrast(projection.sign())
            for sign in (-1.0, 1.0):
                row = add_response(
                    model.spatial, row, 0, sign * edge, 2,
                    0.015, 0.135, gain=0.25,
                )

        detail = unit_contrast(gaussian(6, 1.4) - broad)
        impulse = torch.zeros_like(broad)
        impulse[6, 6] = 1.0
        roughness = unit_contrast(impulse - gaussian(6, 0.9))
        for feature, kernel, low, high in (
            (3, detail, 0.020, 0.160),
            (4, roughness, 0.030, 0.230),
        ):
            for sign in (-1.0, 1.0):
                row = add_response(
                    model.spatial, row, 0, sign * kernel, feature, low, high
                )
        assert row == model.spatial.out_channels

        smooth = gaussian(3, 1.8)
        change = torch.stack((-smooth, smooth))
        row = 0
        for sign in (-1.0, 1.0):
            row = add_response(
                model.temporal, row, 27, sign * change, 5, 0.10, 0.35
            )
        assert row == model.temporal.out_channels

        model.global_assess.weight.copy_(tensor([
            [-1.0, 0.0,  0.0,  0.0, 0.0, 0.0],
            [ 0.0, 0.0, -1.0,  0.0, 0.0, 0.0],
            [ 0.0, 0.0,  0.0, -1.0, 0.0, 0.0],
            [ 0.0, 1.0,  0.0,  0.0, 0.0, 0.0],
            [ 0.0, 0.0, -0.8,  0.0, 1.0, 0.0],
            [ 0.0, 0.0,  0.0,  0.0, 0.0, 1.0],
            [ 0.0, 0.0,  1.0,  0.0, 0.0, 0.0],
        ]))
        model.global_assess.bias.copy_(tensor(
            [0.48, 0.14, 0.105, -0.06, -0.16, -0.09, -0.13]
        ))

        # Score each patch before averaging so strong contours elsewhere
        # cannot cancel a flat or rough region at this stage.
        model.local_assess.weight[:, :, 0, 0].copy_(tensor([
            [1.0, 0.0, -3.0, -0.65,  0.0,  0.0],  # Lit but flat
            [0.0, 0.0, -1.1,  0.0,   1.0,  0.0],  # Rough relative to contours
            [0.0, 0.0,  1.0,  0.0,  -0.35, 0.0],  # Coherent contrast
        ]))
        model.local_assess.bias.copy_(tensor([-0.30, -0.09, -0.06]))

        bad = tensor([
            2.2, 4.0, 1.45, 1.7, 1.6, 0.8, -0.45,
            0.33, 0.45, -0.40,
        ])
        model.classifier.weight.copy_(torch.stack((-bad, bad)))
        model.classifier.bias.copy_(tensor([0.28, -0.28]))
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `quality`: balanced accuracy 0.562 (chance 0.500), accuracy 0.562
AUROC of your `bad` probability: 0.636 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.863                         128
bad              0.263                          32
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      69            11
bad                       59            21
```

</details>

<details><summary>Code written: model.py</summary>

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class EchoQualityNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial = nn.Conv2d(
            1, 27, kernel_size=13, stride=4, padding=6, dtype=torch.float32
        )
        self.temporal = nn.Conv3d(
            1, 4, kernel_size=(2, 7, 7), stride=(1, 4, 4),
            padding=(0, 3, 3), dtype=torch.float32,
        )
        self.pool = nn.AdaptiveAvgPool3d((1, 7, 7))
        self.evidence = nn.Conv2d(31, 6, 1, bias=False, dtype=torch.float32)
        self.local_assess = nn.Conv2d(6, 3, 1, dtype=torch.float32)
        self.region_pool = nn.Linear(49, 1, bias=False, dtype=torch.float32)
        self.global_assess = nn.Linear(6, 7, dtype=torch.float32)
        self.classifier = nn.Linear(10, 2, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, h, w = x.shape
        s = F.relu(self.spatial(x.reshape(b * t, 1, h, w)))
        s = s.reshape(b, t, s.shape[1], s.shape[2], s.shape[3]).transpose(1, 2)
        v = F.relu(self.temporal(x.unsqueeze(1)))

        pooled = torch.cat((self.pool(s), self.pool(v)), dim=1).squeeze(2)
        evidence = self.evidence(pooled)

        global_features = self.region_pool(evidence.flatten(2)).squeeze(-1)
        global_features = F.relu(self.global_assess(global_features))

        local_features = F.relu(self.local_assess(evidence))
        local_features = self.region_pool(local_features.flatten(2)).squeeze(-1)

        return self.classifier(
            torch.cat((global_features, local_features), dim=1)
        ).float()


def build_model() -> nn.Module:
    return EchoQualityNet()


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()

        device = model.spatial.weight.device

        def tensor(values):
            return torch.tensor(values, dtype=torch.float32, device=device)

        def gaussian(radius, sigma):
            a = torch.arange(
                -radius, radius + 1, dtype=torch.float32, device=device
            )
            g = torch.exp(-0.5 * (a / sigma).square())
            kernel = g[:, None] * g[None, :]
            return kernel / kernel.sum()

        def unit_contrast(kernel):
            return kernel / kernel.clamp_min(0).sum()

        roi = tensor([
            math.exp(
                -0.5 * (((r / 3 - 0.10) / 0.58) ** 2
                        + ((c / 3) / 0.46) ** 2)
            )
            for r in range(-3, 4)
            for c in range(-3, 4)
        ])
        model.region_pool.weight[0].copy_(roi / roi.sum())

        def add_response(
            conv, row, offset, kernel, feature, low, high=None, gain=1.0
        ):
            # A pair of shifted ReLUs gives a bounded response ramp.
            if high is None:
                knots = ((low, gain / (1.0 - low)),)
            else:
                scale = gain / (high - low)
                knots = ((low, scale), (high, -scale))
            for threshold, coefficient in knots:
                conv.weight[row, 0].copy_(kernel)
                conv.bias[row].fill_(-threshold)
                model.evidence.weight[feature, offset + row, 0, 0].fill_(
                    coefficient
                )
                row += 1
            return row

        # Evidence: coverage, overexposure, coarse contours, local detail,
        # pixel-scale roughness, abrupt temporal change.
        broad = gaussian(6, 3.1)
        row = add_response(model.spatial, 0, 0, broad, 0, 0.025, 0.145)
        row = add_response(model.spatial, row, 0, broad, 1, 0.65)

        a = torch.arange(-6, 7, dtype=torch.float32, device=device)
        yy, xx = torch.meshgrid(a, a, indexing="ij")
        for projection in (xx, yy, xx + yy, xx - yy):
            edge = unit_contrast(projection.sign())
            for sign in (-1.0, 1.0):
                row = add_response(
                    model.spatial, row, 0, sign * edge, 2,
                    0.015, 0.135, gain=0.25,
                )

        detail = unit_contrast(gaussian(6, 1.4) - broad)
        impulse = torch.zeros_like(broad)
        impulse[6, 6] = 1.0
        roughness = unit_contrast(impulse - gaussian(6, 0.9))
        for feature, kernel, low, high in (
            (3, detail, 0.020, 0.160),
            (4, roughness, 0.030, 0.230),
        ):
            for sign in (-1.0, 1.0):
                row = add_response(
                    model.spatial, row, 0, sign * kernel, feature, low, high
                )
        assert row == model.spatial.out_channels

        smooth = gaussian(3, 1.8)
        change = torch.stack((-smooth, smooth))
        row = 0
        for sign in (-1.0, 1.0):
            row = add_response(
                model.temporal, row, 27, sign * change, 5, 0.10, 0.35
            )
        assert row == model.temporal.out_channels

        model.global_assess.weight.copy_(tensor([
            [-1.0, 0.0,  0.0,  0.0, 0.0, 0.0],
            [ 0.0, 0.0, -1.0,  0.0, 0.0, 0.0],
            [ 0.0, 0.0,  0.0, -1.0, 0.0, 0.0],
            [ 0.0, 1.0,  0.0,  0.0, 0.0, 0.0],
            [ 0.0, 0.0, -0.8,  0.0, 1.0, 0.0],
            [ 0.0, 0.0,  0.0,  0.0, 0.0, 1.0],
            [ 0.0, 0.0,  1.0,  0.0, 0.0, 0.0],
        ]))
        model.global_assess.bias.copy_(tensor(
            [0.48, 0.14, 0.105, -0.06, -0.16, -0.09, -0.13]
        ))

        # Score each patch before averaging so strong contours elsewhere
        # cannot cancel a flat or rough region at this stage.
        model.local_assess.weight[:, :, 0, 0].copy_(tensor([
            [1.0, 0.0, -3.0, -0.65,  0.0,  0.0],  # Lit but flat
            [0.0, 0.0, -1.1,  0.0,   1.0,  0.0],  # Rough relative to contours
            [0.0, 0.0,  1.0,  0.0,  -0.35, 0.0],  # Coherent contrast
        ]))
        model.local_assess.bias.copy_(tensor([-0.30, -0.09, -0.06]))

        bad = tensor([
            2.2, 4.0, 1.45, 1.7, 1.6, 0.8, -0.45,
            0.33, 0.45, -0.40,
        ])
        model.classifier.weight.copy_(torch.stack((-bad, bad)))
        model.classifier.bias.copy_(tensor([0.28, -0.28]))
```

</details>

## Round 3

<details><summary>Prompt</summary>

Results of round 2 (you have 3 more revision(s) after this one).

We ran the network from your last reply on 160 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `quality`: balanced accuracy 0.562 (chance 0.500), accuracy 0.562
AUROC of your `bad` probability: 0.636 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.863                         128
bad              0.263                          32
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      69            11
bad                       59            21

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

Round 2 improved ranking but flagged only 32 of 160 clips as bad. This revision lowers the cutoff and keeps the round-2 scoring path, adding a small contour signal that requires contrast on both sides of a bright ridge rather than rewarding a single bright edge.

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class EchoQualityNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial = nn.Conv2d(
            1, 27, kernel_size=13, stride=4, padding=6, dtype=torch.float32
        )
        self.temporal = nn.Conv3d(
            1, 4, kernel_size=(2, 7, 7), stride=(1, 4, 4),
            padding=(0, 3, 3), dtype=torch.float32,
        )
        self.pool = nn.AdaptiveAvgPool3d((1, 7, 7))
        self.evidence = nn.Conv2d(31, 6, 1, bias=False, dtype=torch.float32)
        self.local_assess = nn.Conv2d(6, 3, 1, dtype=torch.float32)
        self.region_pool = nn.Linear(49, 1, bias=False, dtype=torch.float32)
        self.global_assess = nn.Linear(6, 7, dtype=torch.float32)

        self.flanks = nn.Conv2d(
            1, 8, kernel_size=13, stride=8, padding=6, dtype=torch.float32
        )
        self.flank_mix = nn.Conv2d(8, 8, 1, bias=False, dtype=torch.float32)
        self.ridge_gate = nn.Conv2d(8, 8, 1, dtype=torch.float32)
        self.classifier = nn.Linear(18, 2, dtype=torch.float32)

    def _pool_frames(self, features: torch.Tensor, b: int, t: int) -> torch.Tensor:
        _, c, h, w = features.shape
        features = features.reshape(b, t, c, h, w).transpose(1, 2)
        return self.pool(features).squeeze(2)

    def _pool_regions(self, features: torch.Tensor) -> torch.Tensor:
        return self.region_pool(features.flatten(2)).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, h, w = x.shape
        frames = x.reshape(b * t, 1, h, w)

        spatial = self._pool_frames(F.relu(self.spatial(frames)), b, t)
        temporal = self.pool(F.relu(self.temporal(x.unsqueeze(1)))).squeeze(2)
        evidence = self.evidence(torch.cat((spatial, temporal), dim=1))

        global_features = F.relu(self.global_assess(self._pool_regions(evidence)))
        local_features = self._pool_regions(F.relu(self.local_assess(evidence)))

        ridges = F.relu(self.flanks(frames))
        ridges = F.relu(self.flank_mix(ridges))
        ridges = F.relu(self.ridge_gate(ridges))
        ridge_features = self._pool_regions(self._pool_frames(ridges, b, t))

        return self.classifier(
            torch.cat((global_features, local_features, ridge_features), dim=1)
        ).float()


def build_model() -> nn.Module:
    return EchoQualityNet()


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()

        device = model.spatial.weight.device

        def tensor(values):
            return torch.tensor(values, dtype=torch.float32, device=device)

        def gaussian(radius, sigma):
            a = torch.arange(
                -radius, radius + 1, dtype=torch.float32, device=device
            )
            g = torch.exp(-0.5 * (a / sigma).square())
            kernel = g[:, None] * g[None, :]
            return kernel / kernel.sum()

        def unit_contrast(kernel):
            return kernel / kernel.clamp_min(0).sum()

        roi = tensor([
            math.exp(
                -0.5 * (((r / 3 - 0.10) / 0.58) ** 2
                        + ((c / 3) / 0.46) ** 2)
            )
            for r in range(-3, 4)
            for c in range(-3, 4)
        ])
        model.region_pool.weight[0].copy_(roi / roi.sum())

        def add_response(
            conv, row, offset, kernel, feature, low, high=None, gain=1.0
        ):
            if high is None:
                knots = ((low, gain / (1.0 - low)),)
            else:
                scale = gain / (high - low)
                knots = ((low, scale), (high, -scale))
            for threshold, coefficient in knots:
                conv.weight[row, 0].copy_(kernel)
                conv.bias[row].fill_(-threshold)
                model.evidence.weight[feature, offset + row, 0, 0].fill_(
                    coefficient
                )
                row += 1
            return row

        # Coverage, overexposure, coarse contours, local detail,
        # pixel-scale roughness, and abrupt temporal change.
        broad = gaussian(6, 3.1)
        row = add_response(model.spatial, 0, 0, broad, 0, 0.025, 0.145)
        row = add_response(model.spatial, row, 0, broad, 1, 0.65)

        a = torch.arange(-6, 7, dtype=torch.float32, device=device)
        yy, xx = torch.meshgrid(a, a, indexing="ij")
        for projection in (xx, yy, xx + yy, xx - yy):
            edge = unit_contrast(projection.sign())
            for sign in (-1.0, 1.0):
                row = add_response(
                    model.spatial, row, 0, sign * edge, 2,
                    0.015, 0.135, gain=0.25,
                )

        detail = unit_contrast(gaussian(6, 1.4) - broad)
        impulse = torch.zeros_like(broad)
        impulse[6, 6] = 1.0
        roughness = unit_contrast(impulse - gaussian(6, 0.9))
        for feature, kernel, low, high in (
            (3, detail, 0.020, 0.160),
            (4, roughness, 0.030, 0.230),
        ):
            for sign in (-1.0, 1.0):
                row = add_response(
                    model.spatial, row, 0, sign * kernel, feature, low, high
                )
        assert row == model.spatial.out_channels

        smooth = gaussian(3, 1.8)
        change = torch.stack((-smooth, smooth))
        row = 0
        for sign in (-1.0, 1.0):
            row = add_response(
                model.temporal, row, 27, sign * change, 5, 0.10, 0.35
            )
        assert row == model.temporal.out_channels

        model.global_assess.weight.copy_(tensor([
            [-1.0, 0.0,  0.0,  0.0, 0.0, 0.0],
            [ 0.0, 0.0, -1.0,  0.0, 0.0, 0.0],
            [ 0.0, 0.0,  0.0, -1.0, 0.0, 0.0],
            [ 0.0, 1.0,  0.0,  0.0, 0.0, 0.0],
            [ 0.0, 0.0, -0.8,  0.0, 1.0, 0.0],
            [ 0.0, 0.0,  0.0,  0.0, 0.0, 1.0],
            [ 0.0, 0.0,  1.0,  0.0, 0.0, 0.0],
        ]))
        model.global_assess.bias.copy_(tensor(
            [0.48, 0.14, 0.105, -0.06, -0.16, -0.09, -0.13]
        ))

        model.local_assess.weight[:, :, 0, 0].copy_(tensor([
            [1.0, 0.0, -3.0, -0.65,  0.0,   0.0],
            [0.0, 0.0, -1.1,  0.0,   1.0,   0.0],
            [0.0, 0.0,  1.0,  0.0,  -0.35,  0.0],
        ]))
        model.local_assess.bias.copy_(tensor([-0.30, -0.09, -0.06]))

        cap = 0.12
        for direction in range(4):
            angle = direction * math.pi / 4.0
            normal = math.cos(angle) * xx + math.sin(angle) * yy
            tangent = -math.sin(angle) * xx + math.cos(angle) * yy

            def lobe(offset):
                k = torch.exp(
                    -0.5 * (((normal - offset) / 1.15).square()
                            + (tangent / 2.8).square())
                )
                return k / k.sum()

            i = 2 * direction
            center = lobe(0.0)
            model.flanks.weight[i, 0].copy_(unit_contrast(center - lobe(-3.5)))
            model.flanks.weight[i + 1, 0].copy_(
                unit_contrast(center - lobe(3.5))
            )
            model.flanks.bias[i:i + 2].fill_(-0.025)

            # For nonnegative flank responses u and v, the next two
            # layers implement min(u, v) = u - ReLU(u - v).
            model.flank_mix.weight[i, i, 0, 0] = 1.0
            model.flank_mix.weight[i + 1, i, 0, 0] = 1.0
            model.flank_mix.weight[i + 1, i + 1, 0, 0] = -1.0
            model.ridge_gate.weight[i:i + 2, i, 0, 0] = 1.0
            model.ridge_gate.weight[i:i + 2, i + 1, 0, 0] = -1.0
            model.ridge_gate.bias[i + 1] = -cap

        # The two channels per direction give a capped ridge response.
        # Across all directions, ridges can reduce the bad score by at most 0.25.
        ridge_weight = 0.25 / (4.0 * cap)
        bad = tensor([
            2.2, 4.0, 1.45, 1.7, 1.6, 0.8, -0.45, 0.33, 0.45, -0.40,
        ] + [-ridge_weight, ridge_weight] * 4)
        model.classifier.weight.copy_(torch.stack((-bad, bad)))
        model.classifier.bias.copy_(tensor([0.20, -0.20]))
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `quality`: balanced accuracy 0.562 (chance 0.500), accuracy 0.562
AUROC of your `bad` probability: 0.637 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.800                         118
bad              0.325                          42
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      64            16
bad                       54            26
```

</details>

<details><summary>Code written: model.py</summary>

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class EchoQualityNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial = nn.Conv2d(
            1, 27, kernel_size=13, stride=4, padding=6, dtype=torch.float32
        )
        self.temporal = nn.Conv3d(
            1, 4, kernel_size=(2, 7, 7), stride=(1, 4, 4),
            padding=(0, 3, 3), dtype=torch.float32,
        )
        self.pool = nn.AdaptiveAvgPool3d((1, 7, 7))
        self.evidence = nn.Conv2d(31, 6, 1, bias=False, dtype=torch.float32)
        self.local_assess = nn.Conv2d(6, 3, 1, dtype=torch.float32)
        self.region_pool = nn.Linear(49, 1, bias=False, dtype=torch.float32)
        self.global_assess = nn.Linear(6, 7, dtype=torch.float32)

        self.flanks = nn.Conv2d(
            1, 8, kernel_size=13, stride=8, padding=6, dtype=torch.float32
        )
        self.flank_mix = nn.Conv2d(8, 8, 1, bias=False, dtype=torch.float32)
        self.ridge_gate = nn.Conv2d(8, 8, 1, dtype=torch.float32)
        self.classifier = nn.Linear(18, 2, dtype=torch.float32)

    def _pool_frames(self, features: torch.Tensor, b: int, t: int) -> torch.Tensor:
        _, c, h, w = features.shape
        features = features.reshape(b, t, c, h, w).transpose(1, 2)
        return self.pool(features).squeeze(2)

    def _pool_regions(self, features: torch.Tensor) -> torch.Tensor:
        return self.region_pool(features.flatten(2)).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, h, w = x.shape
        frames = x.reshape(b * t, 1, h, w)

        spatial = self._pool_frames(F.relu(self.spatial(frames)), b, t)
        temporal = self.pool(F.relu(self.temporal(x.unsqueeze(1)))).squeeze(2)
        evidence = self.evidence(torch.cat((spatial, temporal), dim=1))

        global_features = F.relu(self.global_assess(self._pool_regions(evidence)))
        local_features = self._pool_regions(F.relu(self.local_assess(evidence)))

        ridges = F.relu(self.flanks(frames))
        ridges = F.relu(self.flank_mix(ridges))
        ridges = F.relu(self.ridge_gate(ridges))
        ridge_features = self._pool_regions(self._pool_frames(ridges, b, t))

        return self.classifier(
            torch.cat((global_features, local_features, ridge_features), dim=1)
        ).float()


def build_model() -> nn.Module:
    return EchoQualityNet()


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()

        device = model.spatial.weight.device

        def tensor(values):
            return torch.tensor(values, dtype=torch.float32, device=device)

        def gaussian(radius, sigma):
            a = torch.arange(
                -radius, radius + 1, dtype=torch.float32, device=device
            )
            g = torch.exp(-0.5 * (a / sigma).square())
            kernel = g[:, None] * g[None, :]
            return kernel / kernel.sum()

        def unit_contrast(kernel):
            return kernel / kernel.clamp_min(0).sum()

        roi = tensor([
            math.exp(
                -0.5 * (((r / 3 - 0.10) / 0.58) ** 2
                        + ((c / 3) / 0.46) ** 2)
            )
            for r in range(-3, 4)
            for c in range(-3, 4)
        ])
        model.region_pool.weight[0].copy_(roi / roi.sum())

        def add_response(
            conv, row, offset, kernel, feature, low, high=None, gain=1.0
        ):
            if high is None:
                knots = ((low, gain / (1.0 - low)),)
            else:
                scale = gain / (high - low)
                knots = ((low, scale), (high, -scale))
            for threshold, coefficient in knots:
                conv.weight[row, 0].copy_(kernel)
                conv.bias[row].fill_(-threshold)
                model.evidence.weight[feature, offset + row, 0, 0].fill_(
                    coefficient
                )
                row += 1
            return row

        # Coverage, overexposure, coarse contours, local detail,
        # pixel-scale roughness, and abrupt temporal change.
        broad = gaussian(6, 3.1)
        row = add_response(model.spatial, 0, 0, broad, 0, 0.025, 0.145)
        row = add_response(model.spatial, row, 0, broad, 1, 0.65)

        a = torch.arange(-6, 7, dtype=torch.float32, device=device)
        yy, xx = torch.meshgrid(a, a, indexing="ij")
        for projection in (xx, yy, xx + yy, xx - yy):
            edge = unit_contrast(projection.sign())
            for sign in (-1.0, 1.0):
                row = add_response(
                    model.spatial, row, 0, sign * edge, 2,
                    0.015, 0.135, gain=0.25,
                )

        detail = unit_contrast(gaussian(6, 1.4) - broad)
        impulse = torch.zeros_like(broad)
        impulse[6, 6] = 1.0
        roughness = unit_contrast(impulse - gaussian(6, 0.9))
        for feature, kernel, low, high in (
            (3, detail, 0.020, 0.160),
            (4, roughness, 0.030, 0.230),
        ):
            for sign in (-1.0, 1.0):
                row = add_response(
                    model.spatial, row, 0, sign * kernel, feature, low, high
                )
        assert row == model.spatial.out_channels

        smooth = gaussian(3, 1.8)
        change = torch.stack((-smooth, smooth))
        row = 0
        for sign in (-1.0, 1.0):
            row = add_response(
                model.temporal, row, 27, sign * change, 5, 0.10, 0.35
            )
        assert row == model.temporal.out_channels

        model.global_assess.weight.copy_(tensor([
            [-1.0, 0.0,  0.0,  0.0, 0.0, 0.0],
            [ 0.0, 0.0, -1.0,  0.0, 0.0, 0.0],
            [ 0.0, 0.0,  0.0, -1.0, 0.0, 0.0],
            [ 0.0, 1.0,  0.0,  0.0, 0.0, 0.0],
            [ 0.0, 0.0, -0.8,  0.0, 1.0, 0.0],
            [ 0.0, 0.0,  0.0,  0.0, 0.0, 1.0],
            [ 0.0, 0.0,  1.0,  0.0, 0.0, 0.0],
        ]))
        model.global_assess.bias.copy_(tensor(
            [0.48, 0.14, 0.105, -0.06, -0.16, -0.09, -0.13]
        ))

        model.local_assess.weight[:, :, 0, 0].copy_(tensor([
            [1.0, 0.0, -3.0, -0.65,  0.0,   0.0],
            [0.0, 0.0, -1.1,  0.0,   1.0,   0.0],
            [0.0, 0.0,  1.0,  0.0,  -0.35,  0.0],
        ]))
        model.local_assess.bias.copy_(tensor([-0.30, -0.09, -0.06]))

        cap = 0.12
        for direction in range(4):
            angle = direction * math.pi / 4.0
            normal = math.cos(angle) * xx + math.sin(angle) * yy
            tangent = -math.sin(angle) * xx + math.cos(angle) * yy

            def lobe(offset):
                k = torch.exp(
                    -0.5 * (((normal - offset) / 1.15).square()
                            + (tangent / 2.8).square())
                )
                return k / k.sum()

            i = 2 * direction
            center = lobe(0.0)
            model.flanks.weight[i, 0].copy_(unit_contrast(center - lobe(-3.5)))
            model.flanks.weight[i + 1, 0].copy_(
                unit_contrast(center - lobe(3.5))
            )
            model.flanks.bias[i:i + 2].fill_(-0.025)

            # For nonnegative flank responses u and v, the next two
            # layers implement min(u, v) = u - ReLU(u - v).
            model.flank_mix.weight[i, i, 0, 0] = 1.0
            model.flank_mix.weight[i + 1, i, 0, 0] = 1.0
            model.flank_mix.weight[i + 1, i + 1, 0, 0] = -1.0
            model.ridge_gate.weight[i:i + 2, i, 0, 0] = 1.0
            model.ridge_gate.weight[i:i + 2, i + 1, 0, 0] = -1.0
            model.ridge_gate.bias[i + 1] = -cap

        # The two channels per direction give a capped ridge response.
        # Across all directions, ridges can reduce the bad score by at most 0.25.
        ridge_weight = 0.25 / (4.0 * cap)
        bad = tensor([
            2.2, 4.0, 1.45, 1.7, 1.6, 0.8, -0.45, 0.33, 0.45, -0.40,
        ] + [-ridge_weight, ridge_weight] * 4)
        model.classifier.weight.copy_(torch.stack((-bad, bad)))
        model.classifier.bias.copy_(tensor([0.20, -0.20]))
```

</details>

## Round 4

<details><summary>Prompt</summary>

Results of round 3 (you have 2 more revision(s) after this one).

We ran the network from your last reply on 160 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `quality`: balanced accuracy 0.562 (chance 0.500), accuracy 0.562
AUROC of your `bad` probability: 0.637 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.800                         118
bad              0.325                          42
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      64            16
bad                       54            26

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

Lowering the cutoff improved bad-clip recall but not balanced accuracy. This revision keeps the previous scoring path and adds a patch-level signal that measures whether contrast has a consistent orientation. It also lowers the cutoff modestly; the new feature is intended to improve ranking, while the cutoff change targets missed bad clips.

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class EchoQualityNet(nn.Module):
    def __init__(self):
        super().__init__()
        fp32 = {"dtype": torch.float32}

        self.spatial = nn.Conv2d(
            1, 27, kernel_size=13, stride=4, padding=6, **fp32
        )
        self.temporal = nn.Conv3d(
            1, 4, kernel_size=(2, 7, 7), stride=(1, 4, 4),
            padding=(0, 3, 3), **fp32
        )
        self.pool = nn.AdaptiveAvgPool3d((1, 7, 7))
        self.evidence = nn.Conv2d(31, 6, 1, bias=False, **fp32)
        self.local_assess = nn.Conv2d(6, 3, 1, **fp32)
        self.region_pool = nn.Linear(49, 1, bias=False, **fp32)
        self.global_assess = nn.Linear(6, 7, **fp32)

        self.flanks = nn.Conv2d(
            1, 8, kernel_size=13, stride=8, padding=6, **fp32
        )
        self.flank_mix = nn.Conv2d(8, 8, 1, bias=False, **fp32)
        self.ridge_gate = nn.Conv2d(8, 8, 1, **fp32)

        self.patch_pool = nn.AvgPool2d(4, stride=4)
        self.orientation = nn.Conv2d(27, 5, 1, bias=False, **fp32)
        self.coherence = nn.Conv2d(5, 4, 1, **fp32)
        self.classifier = nn.Linear(22, 2, **fp32)

    def _pool_frames(self, features: torch.Tensor, b: int, t: int) -> torch.Tensor:
        _, c, h, w = features.shape
        features = features.reshape(b, t, c, h, w).transpose(1, 2)
        return self.pool(features).squeeze(2)

    def _pool_regions(self, features: torch.Tensor) -> torch.Tensor:
        return self.region_pool(features.flatten(2)).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, h, w = x.shape
        frames = x.reshape(b * t, 1, h, w)

        spatial_maps = F.relu(self.spatial(frames))
        spatial = self._pool_frames(spatial_maps, b, t)
        temporal = self.pool(F.relu(self.temporal(x.unsqueeze(1)))).squeeze(2)
        evidence = self.evidence(torch.cat((spatial, temporal), dim=1))

        global_features = F.relu(self.global_assess(self._pool_regions(evidence)))
        local_features = self._pool_regions(F.relu(self.local_assess(evidence)))

        ridges = F.relu(self.flanks(frames))
        ridges = F.relu(self.flank_mix(ridges))
        ridges = F.relu(self.ridge_gate(ridges))
        ridge_features = self._pool_regions(self._pool_frames(ridges, b, t))

        patches = self.patch_pool(spatial_maps)
        orientation = F.relu(self.orientation(patches))
        coherence = F.relu(self.coherence(orientation))
        coherence_features = self._pool_regions(
            self._pool_frames(coherence, b, t)
        )

        features = torch.cat(
            (global_features, local_features, ridge_features, coherence_features),
            dim=1,
        )
        return self.classifier(features).float()


def build_model() -> nn.Module:
    return EchoQualityNet()


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()

        device = model.spatial.weight.device

        def tensor(values):
            return torch.tensor(values, dtype=torch.float32, device=device)

        def gaussian(radius, sigma):
            a = torch.arange(
                -radius, radius + 1, dtype=torch.float32, device=device
            )
            g = torch.exp(-0.5 * (a / sigma).square())
            kernel = g[:, None] * g[None, :]
            return kernel / kernel.sum()

        def unit_contrast(kernel):
            return kernel / kernel.clamp_min(0).sum()

        roi = tensor([
            math.exp(
                -0.5 * (((r / 3 - 0.10) / 0.58) ** 2
                        + ((c / 3) / 0.46) ** 2)
            )
            for r in range(-3, 4)
            for c in range(-3, 4)
        ])
        model.region_pool.weight[0].copy_(roi / roi.sum())

        def add_response(
            conv, row, offset, kernel, feature, low, high=None, gain=1.0
        ):
            if high is None:
                knots = ((low, gain / (1.0 - low)),)
            else:
                slope = gain / (high - low)
                knots = ((low, slope), (high, -slope))
            for threshold, coefficient in knots:
                conv.weight[row, 0].copy_(kernel)
                conv.bias[row].fill_(-threshold)
                model.evidence.weight[feature, offset + row, 0, 0].fill_(
                    coefficient
                )
                row += 1
            return row

        # Evidence channels: coverage, overexposure, coarse contrast, detail,
        # pixel-scale roughness, and abrupt temporal change.
        broad = gaussian(6, 3.1)
        row = add_response(model.spatial, 0, 0, broad, 0, 0.025, 0.145)
        row = add_response(model.spatial, row, 0, broad, 1, 0.65)

        a = torch.arange(-6, 7, dtype=torch.float32, device=device)
        yy, xx = torch.meshgrid(a, a, indexing="ij")
        projections = (xx, yy, xx + yy, xx - yy)

        for direction, projection in enumerate(projections):
            start = row
            edge = unit_contrast(projection.sign())
            for sign in (-1.0, 1.0):
                row = add_response(
                    model.spatial, row, 0, sign * edge, 2,
                    0.015, 0.135, gain=0.25,
                )

            # Opponent directions share a pair of outputs. Rectifying and
            # summing the pair yields the absolute orientation difference.
            opponent = 2 * (direction // 2)
            sign = 1.0 if direction % 2 == 0 else -1.0
            coeffs = 4.0 * model.evidence.weight[2, start:row, 0, 0]
            model.orientation.weight[opponent, start:row, 0, 0].copy_(
                sign * coeffs
            )
            model.orientation.weight[opponent + 1, start:row, 0, 0].copy_(
                -sign * coeffs
            )

        detail = unit_contrast(gaussian(6, 1.4) - broad)
        impulse = torch.zeros_like(broad)
        impulse[6, 6] = 1.0
        roughness = unit_contrast(impulse - gaussian(6, 0.9))

        for feature, kernel, low, high in (
            (3, detail, 0.020, 0.160),
            (4, roughness, 0.030, 0.230),
        ):
            for sign in (-1.0, 1.0):
                row = add_response(
                    model.spatial, row, 0, sign * kernel, feature, low, high
                )
        assert row == model.spatial.out_channels
        model.orientation.weight[4, :, 0, 0].copy_(
            model.evidence.weight[4, :27, 0, 0]
        )

        smooth = gaussian(3, 1.8)
        change = torch.stack((-smooth, smooth))
        row = 0
        for sign in (-1.0, 1.0):
            row = add_response(
                model.temporal, row, 27, sign * change, 5, 0.10, 0.35
            )
        assert row == model.temporal.out_channels

        model.global_assess.weight.copy_(tensor([
            [-1.0, 0.0,  0.0,  0.0, 0.0, 0.0],
            [ 0.0, 0.0, -1.0,  0.0, 0.0, 0.0],
            [ 0.0, 0.0,  0.0, -1.0, 0.0, 0.0],
            [ 0.0, 1.0,  0.0,  0.0, 0.0, 0.0],
            [ 0.0, 0.0, -0.8,  0.0, 1.0, 0.0],
            [ 0.0, 0.0,  0.0,  0.0, 0.0, 1.0],
            [ 0.0, 0.0,  1.0,  0.0, 0.0, 0.0],
        ]))
        model.global_assess.bias.copy_(tensor(
            [0.48, 0.14, 0.105, -0.06, -0.16, -0.09, -0.13]
        ))

        model.local_assess.weight[:, :, 0, 0].copy_(tensor([
            [1.0, 0.0, -3.0, -0.65,  0.0,  0.0],
            [0.0, 0.0, -1.1,  0.0,   1.0,  0.0],
            [0.0, 0.0,  1.0,  0.0,  -0.35, 0.0],
        ]))
        model.local_assess.bias.copy_(tensor([-0.30, -0.09, -0.06]))

        ridge_cap = 0.12
        for direction in range(4):
            angle = direction * math.pi / 4.0
            normal = math.cos(angle) * xx + math.sin(angle) * yy
            tangent = -math.sin(angle) * xx + math.cos(angle) * yy

            def lobe(offset):
                k = torch.exp(
                    -0.5 * (((normal - offset) / 1.15).square()
                            + (tangent / 2.8).square())
                )
                return k / k.sum()

            i = 2 * direction
            center = lobe(0.0)
            model.flanks.weight[i, 0].copy_(unit_contrast(center - lobe(-3.5)))
            model.flanks.weight[i + 1, 0].copy_(
                unit_contrast(center - lobe(3.5))
            )
            model.flanks.bias[i:i + 2].fill_(-0.025)

            # For nonnegative flank responses u and v:
            # min(u, v) = u - ReLU(u - v).
            model.flank_mix.weight[i, i, 0, 0] = 1.0
            model.flank_mix.weight[i + 1, i, 0, 0] = 1.0
            model.flank_mix.weight[i + 1, i + 1, 0, 0] = -1.0
            model.ridge_gate.weight[i:i + 2, i, 0, 0] = 1.0
            model.ridge_gate.weight[i:i + 2, i + 1, 0, 0] = -1.0
            model.ridge_gate.bias[i + 1] = -ridge_cap

        # Reward directional contrast and penalize roughness without it.
        # Each pair of shifted ReLUs caps the contribution from one patch.
        model.coherence.weight[:, :, 0, 0].copy_(tensor([
            [ 1.00,  1.00,  1.00,  1.00, -0.18],
            [ 1.00,  1.00,  1.00,  1.00, -0.18],
            [-0.65, -0.65, -0.65, -0.65,  0.50],
            [-0.65, -0.65, -0.65, -0.65,  0.50],
        ]))
        model.coherence.bias.copy_(tensor([-0.055, -0.295, -0.060, -0.190]))

        ridge_weight = 0.25 / (4.0 * ridge_cap)
        bad = tensor(
            [2.2, 4.0, 1.45, 1.7, 1.6, 0.8, -0.45, 0.33, 0.45, -0.40]
            + [-ridge_weight, ridge_weight] * 4
            + [-1.10, 1.10, 0.85, -0.85]
        )
        model.classifier.weight.copy_(torch.stack((-bad, bad)))
        model.classifier.bias.copy_(tensor([0.13, -0.13]))
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `quality`: balanced accuracy 0.569 (chance 0.500), accuracy 0.569
AUROC of your `bad` probability: 0.644 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.850                         125
bad              0.287                          35
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      68            12
bad                       57            23
```

</details>

<details><summary>Code written: model.py</summary>

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class EchoQualityNet(nn.Module):
    def __init__(self):
        super().__init__()
        fp32 = {"dtype": torch.float32}

        self.spatial = nn.Conv2d(
            1, 27, kernel_size=13, stride=4, padding=6, **fp32
        )
        self.temporal = nn.Conv3d(
            1, 4, kernel_size=(2, 7, 7), stride=(1, 4, 4),
            padding=(0, 3, 3), **fp32
        )
        self.pool = nn.AdaptiveAvgPool3d((1, 7, 7))
        self.evidence = nn.Conv2d(31, 6, 1, bias=False, **fp32)
        self.local_assess = nn.Conv2d(6, 3, 1, **fp32)
        self.region_pool = nn.Linear(49, 1, bias=False, **fp32)
        self.global_assess = nn.Linear(6, 7, **fp32)

        self.flanks = nn.Conv2d(
            1, 8, kernel_size=13, stride=8, padding=6, **fp32
        )
        self.flank_mix = nn.Conv2d(8, 8, 1, bias=False, **fp32)
        self.ridge_gate = nn.Conv2d(8, 8, 1, **fp32)

        self.patch_pool = nn.AvgPool2d(4, stride=4)
        self.orientation = nn.Conv2d(27, 5, 1, bias=False, **fp32)
        self.coherence = nn.Conv2d(5, 4, 1, **fp32)
        self.classifier = nn.Linear(22, 2, **fp32)

    def _pool_frames(self, features: torch.Tensor, b: int, t: int) -> torch.Tensor:
        _, c, h, w = features.shape
        features = features.reshape(b, t, c, h, w).transpose(1, 2)
        return self.pool(features).squeeze(2)

    def _pool_regions(self, features: torch.Tensor) -> torch.Tensor:
        return self.region_pool(features.flatten(2)).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, h, w = x.shape
        frames = x.reshape(b * t, 1, h, w)

        spatial_maps = F.relu(self.spatial(frames))
        spatial = self._pool_frames(spatial_maps, b, t)
        temporal = self.pool(F.relu(self.temporal(x.unsqueeze(1)))).squeeze(2)
        evidence = self.evidence(torch.cat((spatial, temporal), dim=1))

        global_features = F.relu(self.global_assess(self._pool_regions(evidence)))
        local_features = self._pool_regions(F.relu(self.local_assess(evidence)))

        ridges = F.relu(self.flanks(frames))
        ridges = F.relu(self.flank_mix(ridges))
        ridges = F.relu(self.ridge_gate(ridges))
        ridge_features = self._pool_regions(self._pool_frames(ridges, b, t))

        patches = self.patch_pool(spatial_maps)
        orientation = F.relu(self.orientation(patches))
        coherence = F.relu(self.coherence(orientation))
        coherence_features = self._pool_regions(
            self._pool_frames(coherence, b, t)
        )

        features = torch.cat(
            (global_features, local_features, ridge_features, coherence_features),
            dim=1,
        )
        return self.classifier(features).float()


def build_model() -> nn.Module:
    return EchoQualityNet()


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()

        device = model.spatial.weight.device

        def tensor(values):
            return torch.tensor(values, dtype=torch.float32, device=device)

        def gaussian(radius, sigma):
            a = torch.arange(
                -radius, radius + 1, dtype=torch.float32, device=device
            )
            g = torch.exp(-0.5 * (a / sigma).square())
            kernel = g[:, None] * g[None, :]
            return kernel / kernel.sum()

        def unit_contrast(kernel):
            return kernel / kernel.clamp_min(0).sum()

        roi = tensor([
            math.exp(
                -0.5 * (((r / 3 - 0.10) / 0.58) ** 2
                        + ((c / 3) / 0.46) ** 2)
            )
            for r in range(-3, 4)
            for c in range(-3, 4)
        ])
        model.region_pool.weight[0].copy_(roi / roi.sum())

        def add_response(
            conv, row, offset, kernel, feature, low, high=None, gain=1.0
        ):
            if high is None:
                knots = ((low, gain / (1.0 - low)),)
            else:
                slope = gain / (high - low)
                knots = ((low, slope), (high, -slope))
            for threshold, coefficient in knots:
                conv.weight[row, 0].copy_(kernel)
                conv.bias[row].fill_(-threshold)
                model.evidence.weight[feature, offset + row, 0, 0].fill_(
                    coefficient
                )
                row += 1
            return row

        # Evidence channels: coverage, overexposure, coarse contrast, detail,
        # pixel-scale roughness, and abrupt temporal change.
        broad = gaussian(6, 3.1)
        row = add_response(model.spatial, 0, 0, broad, 0, 0.025, 0.145)
        row = add_response(model.spatial, row, 0, broad, 1, 0.65)

        a = torch.arange(-6, 7, dtype=torch.float32, device=device)
        yy, xx = torch.meshgrid(a, a, indexing="ij")
        projections = (xx, yy, xx + yy, xx - yy)

        for direction, projection in enumerate(projections):
            start = row
            edge = unit_contrast(projection.sign())
            for sign in (-1.0, 1.0):
                row = add_response(
                    model.spatial, row, 0, sign * edge, 2,
                    0.015, 0.135, gain=0.25,
                )

            # Opponent directions share a pair of outputs. Rectifying and
            # summing the pair yields the absolute orientation difference.
            opponent = 2 * (direction // 2)
            sign = 1.0 if direction % 2 == 0 else -1.0
            coeffs = 4.0 * model.evidence.weight[2, start:row, 0, 0]
            model.orientation.weight[opponent, start:row, 0, 0].copy_(
                sign * coeffs
            )
            model.orientation.weight[opponent + 1, start:row, 0, 0].copy_(
                -sign * coeffs
            )

        detail = unit_contrast(gaussian(6, 1.4) - broad)
        impulse = torch.zeros_like(broad)
        impulse[6, 6] = 1.0
        roughness = unit_contrast(impulse - gaussian(6, 0.9))

        for feature, kernel, low, high in (
            (3, detail, 0.020, 0.160),
            (4, roughness, 0.030, 0.230),
        ):
            for sign in (-1.0, 1.0):
                row = add_response(
                    model.spatial, row, 0, sign * kernel, feature, low, high
                )
        assert row == model.spatial.out_channels
        model.orientation.weight[4, :, 0, 0].copy_(
            model.evidence.weight[4, :27, 0, 0]
        )

        smooth = gaussian(3, 1.8)
        change = torch.stack((-smooth, smooth))
        row = 0
        for sign in (-1.0, 1.0):
            row = add_response(
                model.temporal, row, 27, sign * change, 5, 0.10, 0.35
            )
        assert row == model.temporal.out_channels

        model.global_assess.weight.copy_(tensor([
            [-1.0, 0.0,  0.0,  0.0, 0.0, 0.0],
            [ 0.0, 0.0, -1.0,  0.0, 0.0, 0.0],
            [ 0.0, 0.0,  0.0, -1.0, 0.0, 0.0],
            [ 0.0, 1.0,  0.0,  0.0, 0.0, 0.0],
            [ 0.0, 0.0, -0.8,  0.0, 1.0, 0.0],
            [ 0.0, 0.0,  0.0,  0.0, 0.0, 1.0],
            [ 0.0, 0.0,  1.0,  0.0, 0.0, 0.0],
        ]))
        model.global_assess.bias.copy_(tensor(
            [0.48, 0.14, 0.105, -0.06, -0.16, -0.09, -0.13]
        ))

        model.local_assess.weight[:, :, 0, 0].copy_(tensor([
            [1.0, 0.0, -3.0, -0.65,  0.0,  0.0],
            [0.0, 0.0, -1.1,  0.0,   1.0,  0.0],
            [0.0, 0.0,  1.0,  0.0,  -0.35, 0.0],
        ]))
        model.local_assess.bias.copy_(tensor([-0.30, -0.09, -0.06]))

        ridge_cap = 0.12
        for direction in range(4):
            angle = direction * math.pi / 4.0
            normal = math.cos(angle) * xx + math.sin(angle) * yy
            tangent = -math.sin(angle) * xx + math.cos(angle) * yy

            def lobe(offset):
                k = torch.exp(
                    -0.5 * (((normal - offset) / 1.15).square()
                            + (tangent / 2.8).square())
                )
                return k / k.sum()

            i = 2 * direction
            center = lobe(0.0)
            model.flanks.weight[i, 0].copy_(unit_contrast(center - lobe(-3.5)))
            model.flanks.weight[i + 1, 0].copy_(
                unit_contrast(center - lobe(3.5))
            )
            model.flanks.bias[i:i + 2].fill_(-0.025)

            # For nonnegative flank responses u and v:
            # min(u, v) = u - ReLU(u - v).
            model.flank_mix.weight[i, i, 0, 0] = 1.0
            model.flank_mix.weight[i + 1, i, 0, 0] = 1.0
            model.flank_mix.weight[i + 1, i + 1, 0, 0] = -1.0
            model.ridge_gate.weight[i:i + 2, i, 0, 0] = 1.0
            model.ridge_gate.weight[i:i + 2, i + 1, 0, 0] = -1.0
            model.ridge_gate.bias[i + 1] = -ridge_cap

        # Reward directional contrast and penalize roughness without it.
        # Each pair of shifted ReLUs caps the contribution from one patch.
        model.coherence.weight[:, :, 0, 0].copy_(tensor([
            [ 1.00,  1.00,  1.00,  1.00, -0.18],
            [ 1.00,  1.00,  1.00,  1.00, -0.18],
            [-0.65, -0.65, -0.65, -0.65,  0.50],
            [-0.65, -0.65, -0.65, -0.65,  0.50],
        ]))
        model.coherence.bias.copy_(tensor([-0.055, -0.295, -0.060, -0.190]))

        ridge_weight = 0.25 / (4.0 * ridge_cap)
        bad = tensor(
            [2.2, 4.0, 1.45, 1.7, 1.6, 0.8, -0.45, 0.33, 0.45, -0.40]
            + [-ridge_weight, ridge_weight] * 4
            + [-1.10, 1.10, 0.85, -0.85]
        )
        model.classifier.weight.copy_(torch.stack((-bad, bad)))
        model.classifier.bias.copy_(tensor([0.13, -0.13]))
```

</details>

## Round 5

<details><summary>Prompt</summary>

Results of round 4 (you have 1 more revision(s) after this one).

We ran the network from your last reply on 160 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `quality`: balanced accuracy 0.569 (chance 0.500), accuracy 0.569
AUROC of your `bad` probability: 0.644 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.850                         125
bad              0.287                          35
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      68            12
bad                       57            23

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

Round 4 ranked clips best so far but still missed most bad clips. This revision keeps that scoring path, lowers the cutoff, and adds a bounded signal that rewards edges whose orientation and contrast polarity persist across neighboring patches rather than appearing in isolation.

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class EchoQualityNet(nn.Module):
    def __init__(self):
        super().__init__()
        fp32 = {"dtype": torch.float32}

        self.spatial = nn.Conv2d(1, 27, 13, stride=4, padding=6, **fp32)
        self.temporal = nn.Conv3d(
            1, 4, (2, 7, 7), stride=(1, 4, 4), padding=(0, 3, 3), **fp32
        )
        self.pool = nn.AdaptiveAvgPool3d((1, 7, 7))
        self.region_pool = nn.Linear(49, 1, bias=False, **fp32)
        self.evidence = nn.Conv2d(31, 6, 1, bias=False, **fp32)
        self.local_assess = nn.Conv2d(6, 3, 1, **fp32)
        self.global_assess = nn.Linear(6, 7, **fp32)

        self.flanks = nn.Conv2d(1, 8, 13, stride=8, padding=6, **fp32)
        self.flank_mix = nn.Conv2d(8, 8, 1, bias=False, **fp32)
        self.ridge_gate = nn.Conv2d(8, 8, 1, **fp32)

        self.patch_pool = nn.AvgPool2d(4, stride=4)
        self.orientation = nn.Conv2d(27, 5, 1, bias=False, **fp32)
        self.coherence = nn.Conv2d(5, 4, 1, **fp32)

        self.link_pool = nn.AvgPool2d(2, stride=2)
        self.signed_edges = nn.Conv2d(27, 8, 1, **fp32)
        self.link_mix = nn.Conv2d(
            8, 16, 3, padding=1, groups=8, bias=False, **fp32
        )
        self.link_gate = nn.Conv2d(16, 16, 1, groups=8, **fp32)
        self.classifier = nn.Linear(38, 2, **fp32)

    def _pool_frames(self, z: torch.Tensor, b: int, t: int) -> torch.Tensor:
        _, c, h, w = z.shape
        z = z.reshape(b, t, c, h, w).transpose(1, 2)
        return self.pool(z).squeeze(2)

    def _pool_regions(self, z: torch.Tensor) -> torch.Tensor:
        return self.region_pool(z.flatten(2)).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, h, w = x.shape
        frames = x.reshape(b * t, 1, h, w)

        maps = F.relu(self.spatial(frames))
        spatial = self._pool_frames(maps, b, t)
        temporal = self.pool(F.relu(self.temporal(x.unsqueeze(1)))).squeeze(2)
        evidence = self.evidence(torch.cat((spatial, temporal), dim=1))
        global_features = F.relu(self.global_assess(self._pool_regions(evidence)))
        local_features = self._pool_regions(F.relu(self.local_assess(evidence)))

        ridges = F.relu(self.flanks(frames))
        ridges = F.relu(self.flank_mix(ridges))
        ridges = F.relu(self.ridge_gate(ridges))
        ridge_features = self._pool_regions(self._pool_frames(ridges, b, t))

        orientation = F.relu(self.orientation(self.patch_pool(maps)))
        coherence = F.relu(self.coherence(orientation))
        coherence_features = self._pool_regions(self._pool_frames(coherence, b, t))

        links = F.relu(self.signed_edges(self.link_pool(maps)))
        links = F.relu(self.link_mix(links))
        links = F.relu(self.link_gate(links))
        link_features = self._pool_regions(self._pool_frames(links, b, t))

        z = torch.cat(
            (global_features, local_features, ridge_features,
             coherence_features, link_features),
            dim=1,
        )
        return self.classifier(z).float()


def build_model() -> nn.Module:
    return EchoQualityNet()


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()

        device = model.spatial.weight.device

        def tensor(values):
            return torch.tensor(values, dtype=torch.float32, device=device)

        def axis(radius):
            return torch.arange(
                -radius, radius + 1, dtype=torch.float32, device=device
            )

        def gaussian(radius, sigma):
            g = torch.exp(-0.5 * (axis(radius) / sigma).square())
            k = g[:, None] * g[None, :]
            return k / k.sum()

        def unit_contrast(k):
            return k / k.clamp_min(0).sum()

        roi = tensor([
            math.exp(
                -0.5 * (((r / 3 - 0.10) / 0.58) ** 2
                        + ((c / 3) / 0.46) ** 2)
            )
            for r in range(-3, 4)
            for c in range(-3, 4)
        ])
        model.region_pool.weight[0].copy_(roi / roi.sum())

        def add_response(conv, row, offset, kernel, feature, low, high=None,
                         gain=1.0):
            # A weighted pair of shifted ReLUs gives a bounded ramp.
            if high is None:
                knots = ((low, gain / (1.0 - low)),)
            else:
                slope = gain / (high - low)
                knots = ((low, slope), (high, -slope))
            for threshold, coefficient in knots:
                conv.weight[row, 0].copy_(kernel)
                conv.bias[row].fill_(-threshold)
                model.evidence.weight[feature, offset + row, 0, 0] = coefficient
                row += 1
            return row

        # Evidence order: coverage, overexposure, coarse contrast, detail,
        # pixel-scale roughness, and abrupt temporal change.
        broad = gaussian(6, 3.1)
        row = add_response(model.spatial, 0, 0, broad, 0, 0.025, 0.145)
        row = add_response(model.spatial, row, 0, broad, 1, 0.65)

        a = axis(6)
        yy, xx = torch.meshgrid(a, a, indexing="ij")
        projections = (xx, yy, xx + yy, xx - yy)
        signed_basis = torch.zeros((8, 27), dtype=torch.float32, device=device)

        for d, projection in enumerate(projections):
            start = row
            edge = unit_contrast(projection.sign())
            for p, polarity in enumerate((-1.0, 1.0)):
                lo = row
                row = add_response(
                    model.spatial, row, 0, polarity * edge, 2,
                    0.015, 0.135, gain=0.25
                )
                signed_basis[2 * d + p, lo:row].copy_(
                    4.0 * model.evidence.weight[2, lo:row, 0, 0]
                )

            opponent = 2 * (d // 2)
            sign = 1.0 if d % 2 == 0 else -1.0
            coeffs = 4.0 * model.evidence.weight[2, start:row, 0, 0]
            model.orientation.weight[opponent, start:row, 0, 0].copy_(
                sign * coeffs
            )
            model.orientation.weight[opponent + 1, start:row, 0, 0].copy_(
                -sign * coeffs
            )

        detail = unit_contrast(gaussian(6, 1.4) - broad)
        impulse = torch.zeros_like(broad)
        impulse[6, 6] = 1.0
        roughness = unit_contrast(impulse - gaussian(6, 0.9))
        for feature, kernel, low, high in (
            (3, detail, 0.020, 0.160),
            (4, roughness, 0.030, 0.230),
        ):
            for polarity in (-1.0, 1.0):
                row = add_response(
                    model.spatial, row, 0, polarity * kernel, feature, low, high
                )
        assert row == model.spatial.out_channels
        model.orientation.weight[4, :, 0, 0].copy_(
            model.evidence.weight[4, :27, 0, 0]
        )

        smooth = gaussian(3, 1.8)
        change = torch.stack((-smooth, smooth))
        row = 0
        for polarity in (-1.0, 1.0):
            row = add_response(
                model.temporal, row, 27, polarity * change, 5, 0.10, 0.35
            )
        assert row == model.temporal.out_channels

        model.global_assess.weight.copy_(tensor([
            [-1.0, 0.0,  0.0,  0.0, 0.0, 0.0],
            [ 0.0, 0.0, -1.0,  0.0, 0.0, 0.0],
            [ 0.0, 0.0,  0.0, -1.0, 0.0, 0.0],
            [ 0.0, 1.0,  0.0,  0.0, 0.0, 0.0],
            [ 0.0, 0.0, -0.8,  0.0, 1.0, 0.0],
            [ 0.0, 0.0,  0.0,  0.0, 0.0, 1.0],
            [ 0.0, 0.0,  1.0,  0.0, 0.0, 0.0],
        ]))
        model.global_assess.bias.copy_(tensor(
            [0.48, 0.14, 0.105, -0.06, -0.16, -0.09, -0.13]
        ))
        model.local_assess.weight[:, :, 0, 0].copy_(tensor([
            [1.0, 0.0, -3.0, -0.65,  0.0,  0.0],
            [0.0, 0.0, -1.1,  0.0,   1.0,  0.0],
            [0.0, 0.0,  1.0,  0.0,  -0.35, 0.0],
        ]))
        model.local_assess.bias.copy_(tensor([-0.30, -0.09, -0.06]))

        ridge_cap = 0.12
        for d in range(4):
            angle = d * math.pi / 4.0
            normal = math.cos(angle) * xx + math.sin(angle) * yy
            tangent = -math.sin(angle) * xx + math.cos(angle) * yy

            def lobe(offset):
                k = torch.exp(
                    -0.5 * (((normal - offset) / 1.15).square()
                            + (tangent / 2.8).square())
                )
                return k / k.sum()

            i = 2 * d
            center = lobe(0.0)
            model.flanks.weight[i, 0].copy_(unit_contrast(center - lobe(-3.5)))
            model.flanks.weight[i + 1, 0].copy_(
                unit_contrast(center - lobe(3.5))
            )
            model.flanks.bias[i:i + 2].fill_(-0.025)
            model.flank_mix.weight[i, i, 0, 0] = 1.0
            model.flank_mix.weight[i + 1, i, 0, 0] = 1.0
            model.flank_mix.weight[i + 1, i + 1, 0, 0] = -1.0
            model.ridge_gate.weight[i:i + 2, i, 0, 0] = 1.0
            model.ridge_gate.weight[i:i + 2, i + 1, 0, 0] = -1.0
            model.ridge_gate.bias[i + 1] = -ridge_cap

        model.coherence.weight[:, :, 0, 0].copy_(tensor([
            [ 1.00,  1.00,  1.00,  1.00, -0.18],
            [ 1.00,  1.00,  1.00,  1.00, -0.18],
            [-0.65, -0.65, -0.65, -0.65,  0.50],
            [-0.65, -0.65, -0.65, -0.65,  0.50],
        ]))
        model.coherence.bias.copy_(tensor([-0.055, -0.295, -0.060, -0.190]))

        # Favor a dominant polarity and suppress perpendicular contrast.
        # The grouped kernels compare each patch to its tangential neighbors.
        link_cap = 0.24
        model.signed_edges.bias.fill_(-0.035)
        for d, (dy, dx) in enumerate(((1, 0), (0, 1), (1, -1), (1, 1))):
            perpendicular = 2 * (d ^ 1)
            cross = signed_basis[perpendicular:perpendicular + 2].sum(dim=0)
            for p in range(2):
                i = 2 * d + p
                model.signed_edges.weight[i, :, 0, 0].copy_(
                    signed_basis[i] - 0.55 * signed_basis[i ^ 1] - 0.27 * cross
                )
                j = 2 * i
                model.link_mix.weight[j:j + 2, 0, 1, 1] = 1.0
                model.link_mix.weight[j + 1, 0, 1 + dy, 1 + dx] = -0.5
                model.link_mix.weight[j + 1, 0, 1 - dy, 1 - dx] = -0.5

                # With c = center and a = neighbor average, the difference
                # of these two outputs is min(c, a) capped at link_cap.
                model.link_gate.weight[j:j + 2, 0, 0, 0] = 1.0
                model.link_gate.weight[j:j + 2, 1, 0, 0] = -1.0
                model.link_gate.bias[j + 1] = -link_cap

        ridge_weight = 0.25 / (4.0 * ridge_cap)
        link_weight = 0.36 / (8.0 * link_cap)
        bad = tensor(
            [2.2, 4.0, 1.45, 1.7, 1.6, 0.8, -0.45, 0.33, 0.45, -0.40]
            + [-ridge_weight, ridge_weight] * 4
            + [-1.10, 1.10, 0.85, -0.85]
            + [-link_weight, link_weight] * 8
        )
        model.classifier.weight.copy_(torch.stack((-bad, bad)))
        model.classifier.bias.copy_(tensor([0.045, -0.045]))
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `quality`: balanced accuracy 0.562 (chance 0.500), accuracy 0.562
AUROC of your `bad` probability: 0.648 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.800                         118
bad              0.325                          42
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      64            16
bad                       54            26
```

</details>

<details><summary>Code written: model.py</summary>

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class EchoQualityNet(nn.Module):
    def __init__(self):
        super().__init__()
        fp32 = {"dtype": torch.float32}

        self.spatial = nn.Conv2d(1, 27, 13, stride=4, padding=6, **fp32)
        self.temporal = nn.Conv3d(
            1, 4, (2, 7, 7), stride=(1, 4, 4), padding=(0, 3, 3), **fp32
        )
        self.pool = nn.AdaptiveAvgPool3d((1, 7, 7))
        self.region_pool = nn.Linear(49, 1, bias=False, **fp32)
        self.evidence = nn.Conv2d(31, 6, 1, bias=False, **fp32)
        self.local_assess = nn.Conv2d(6, 3, 1, **fp32)
        self.global_assess = nn.Linear(6, 7, **fp32)

        self.flanks = nn.Conv2d(1, 8, 13, stride=8, padding=6, **fp32)
        self.flank_mix = nn.Conv2d(8, 8, 1, bias=False, **fp32)
        self.ridge_gate = nn.Conv2d(8, 8, 1, **fp32)

        self.patch_pool = nn.AvgPool2d(4, stride=4)
        self.orientation = nn.Conv2d(27, 5, 1, bias=False, **fp32)
        self.coherence = nn.Conv2d(5, 4, 1, **fp32)

        self.link_pool = nn.AvgPool2d(2, stride=2)
        self.signed_edges = nn.Conv2d(27, 8, 1, **fp32)
        self.link_mix = nn.Conv2d(
            8, 16, 3, padding=1, groups=8, bias=False, **fp32
        )
        self.link_gate = nn.Conv2d(16, 16, 1, groups=8, **fp32)
        self.classifier = nn.Linear(38, 2, **fp32)

    def _pool_frames(self, z: torch.Tensor, b: int, t: int) -> torch.Tensor:
        _, c, h, w = z.shape
        z = z.reshape(b, t, c, h, w).transpose(1, 2)
        return self.pool(z).squeeze(2)

    def _pool_regions(self, z: torch.Tensor) -> torch.Tensor:
        return self.region_pool(z.flatten(2)).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, h, w = x.shape
        frames = x.reshape(b * t, 1, h, w)

        maps = F.relu(self.spatial(frames))
        spatial = self._pool_frames(maps, b, t)
        temporal = self.pool(F.relu(self.temporal(x.unsqueeze(1)))).squeeze(2)
        evidence = self.evidence(torch.cat((spatial, temporal), dim=1))
        global_features = F.relu(self.global_assess(self._pool_regions(evidence)))
        local_features = self._pool_regions(F.relu(self.local_assess(evidence)))

        ridges = F.relu(self.flanks(frames))
        ridges = F.relu(self.flank_mix(ridges))
        ridges = F.relu(self.ridge_gate(ridges))
        ridge_features = self._pool_regions(self._pool_frames(ridges, b, t))

        orientation = F.relu(self.orientation(self.patch_pool(maps)))
        coherence = F.relu(self.coherence(orientation))
        coherence_features = self._pool_regions(self._pool_frames(coherence, b, t))

        links = F.relu(self.signed_edges(self.link_pool(maps)))
        links = F.relu(self.link_mix(links))
        links = F.relu(self.link_gate(links))
        link_features = self._pool_regions(self._pool_frames(links, b, t))

        z = torch.cat(
            (global_features, local_features, ridge_features,
             coherence_features, link_features),
            dim=1,
        )
        return self.classifier(z).float()


def build_model() -> nn.Module:
    return EchoQualityNet()


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()

        device = model.spatial.weight.device

        def tensor(values):
            return torch.tensor(values, dtype=torch.float32, device=device)

        def axis(radius):
            return torch.arange(
                -radius, radius + 1, dtype=torch.float32, device=device
            )

        def gaussian(radius, sigma):
            g = torch.exp(-0.5 * (axis(radius) / sigma).square())
            k = g[:, None] * g[None, :]
            return k / k.sum()

        def unit_contrast(k):
            return k / k.clamp_min(0).sum()

        roi = tensor([
            math.exp(
                -0.5 * (((r / 3 - 0.10) / 0.58) ** 2
                        + ((c / 3) / 0.46) ** 2)
            )
            for r in range(-3, 4)
            for c in range(-3, 4)
        ])
        model.region_pool.weight[0].copy_(roi / roi.sum())

        def add_response(conv, row, offset, kernel, feature, low, high=None,
                         gain=1.0):
            # A weighted pair of shifted ReLUs gives a bounded ramp.
            if high is None:
                knots = ((low, gain / (1.0 - low)),)
            else:
                slope = gain / (high - low)
                knots = ((low, slope), (high, -slope))
            for threshold, coefficient in knots:
                conv.weight[row, 0].copy_(kernel)
                conv.bias[row].fill_(-threshold)
                model.evidence.weight[feature, offset + row, 0, 0] = coefficient
                row += 1
            return row

        # Evidence order: coverage, overexposure, coarse contrast, detail,
        # pixel-scale roughness, and abrupt temporal change.
        broad = gaussian(6, 3.1)
        row = add_response(model.spatial, 0, 0, broad, 0, 0.025, 0.145)
        row = add_response(model.spatial, row, 0, broad, 1, 0.65)

        a = axis(6)
        yy, xx = torch.meshgrid(a, a, indexing="ij")
        projections = (xx, yy, xx + yy, xx - yy)
        signed_basis = torch.zeros((8, 27), dtype=torch.float32, device=device)

        for d, projection in enumerate(projections):
            start = row
            edge = unit_contrast(projection.sign())
            for p, polarity in enumerate((-1.0, 1.0)):
                lo = row
                row = add_response(
                    model.spatial, row, 0, polarity * edge, 2,
                    0.015, 0.135, gain=0.25
                )
                signed_basis[2 * d + p, lo:row].copy_(
                    4.0 * model.evidence.weight[2, lo:row, 0, 0]
                )

            opponent = 2 * (d // 2)
            sign = 1.0 if d % 2 == 0 else -1.0
            coeffs = 4.0 * model.evidence.weight[2, start:row, 0, 0]
            model.orientation.weight[opponent, start:row, 0, 0].copy_(
                sign * coeffs
            )
            model.orientation.weight[opponent + 1, start:row, 0, 0].copy_(
                -sign * coeffs
            )

        detail = unit_contrast(gaussian(6, 1.4) - broad)
        impulse = torch.zeros_like(broad)
        impulse[6, 6] = 1.0
        roughness = unit_contrast(impulse - gaussian(6, 0.9))
        for feature, kernel, low, high in (
            (3, detail, 0.020, 0.160),
            (4, roughness, 0.030, 0.230),
        ):
            for polarity in (-1.0, 1.0):
                row = add_response(
                    model.spatial, row, 0, polarity * kernel, feature, low, high
                )
        assert row == model.spatial.out_channels
        model.orientation.weight[4, :, 0, 0].copy_(
            model.evidence.weight[4, :27, 0, 0]
        )

        smooth = gaussian(3, 1.8)
        change = torch.stack((-smooth, smooth))
        row = 0
        for polarity in (-1.0, 1.0):
            row = add_response(
                model.temporal, row, 27, polarity * change, 5, 0.10, 0.35
            )
        assert row == model.temporal.out_channels

        model.global_assess.weight.copy_(tensor([
            [-1.0, 0.0,  0.0,  0.0, 0.0, 0.0],
            [ 0.0, 0.0, -1.0,  0.0, 0.0, 0.0],
            [ 0.0, 0.0,  0.0, -1.0, 0.0, 0.0],
            [ 0.0, 1.0,  0.0,  0.0, 0.0, 0.0],
            [ 0.0, 0.0, -0.8,  0.0, 1.0, 0.0],
            [ 0.0, 0.0,  0.0,  0.0, 0.0, 1.0],
            [ 0.0, 0.0,  1.0,  0.0, 0.0, 0.0],
        ]))
        model.global_assess.bias.copy_(tensor(
            [0.48, 0.14, 0.105, -0.06, -0.16, -0.09, -0.13]
        ))
        model.local_assess.weight[:, :, 0, 0].copy_(tensor([
            [1.0, 0.0, -3.0, -0.65,  0.0,  0.0],
            [0.0, 0.0, -1.1,  0.0,   1.0,  0.0],
            [0.0, 0.0,  1.0,  0.0,  -0.35, 0.0],
        ]))
        model.local_assess.bias.copy_(tensor([-0.30, -0.09, -0.06]))

        ridge_cap = 0.12
        for d in range(4):
            angle = d * math.pi / 4.0
            normal = math.cos(angle) * xx + math.sin(angle) * yy
            tangent = -math.sin(angle) * xx + math.cos(angle) * yy

            def lobe(offset):
                k = torch.exp(
                    -0.5 * (((normal - offset) / 1.15).square()
                            + (tangent / 2.8).square())
                )
                return k / k.sum()

            i = 2 * d
            center = lobe(0.0)
            model.flanks.weight[i, 0].copy_(unit_contrast(center - lobe(-3.5)))
            model.flanks.weight[i + 1, 0].copy_(
                unit_contrast(center - lobe(3.5))
            )
            model.flanks.bias[i:i + 2].fill_(-0.025)
            model.flank_mix.weight[i, i, 0, 0] = 1.0
            model.flank_mix.weight[i + 1, i, 0, 0] = 1.0
            model.flank_mix.weight[i + 1, i + 1, 0, 0] = -1.0
            model.ridge_gate.weight[i:i + 2, i, 0, 0] = 1.0
            model.ridge_gate.weight[i:i + 2, i + 1, 0, 0] = -1.0
            model.ridge_gate.bias[i + 1] = -ridge_cap

        model.coherence.weight[:, :, 0, 0].copy_(tensor([
            [ 1.00,  1.00,  1.00,  1.00, -0.18],
            [ 1.00,  1.00,  1.00,  1.00, -0.18],
            [-0.65, -0.65, -0.65, -0.65,  0.50],
            [-0.65, -0.65, -0.65, -0.65,  0.50],
        ]))
        model.coherence.bias.copy_(tensor([-0.055, -0.295, -0.060, -0.190]))

        # Favor a dominant polarity and suppress perpendicular contrast.
        # The grouped kernels compare each patch to its tangential neighbors.
        link_cap = 0.24
        model.signed_edges.bias.fill_(-0.035)
        for d, (dy, dx) in enumerate(((1, 0), (0, 1), (1, -1), (1, 1))):
            perpendicular = 2 * (d ^ 1)
            cross = signed_basis[perpendicular:perpendicular + 2].sum(dim=0)
            for p in range(2):
                i = 2 * d + p
                model.signed_edges.weight[i, :, 0, 0].copy_(
                    signed_basis[i] - 0.55 * signed_basis[i ^ 1] - 0.27 * cross
                )
                j = 2 * i
                model.link_mix.weight[j:j + 2, 0, 1, 1] = 1.0
                model.link_mix.weight[j + 1, 0, 1 + dy, 1 + dx] = -0.5
                model.link_mix.weight[j + 1, 0, 1 - dy, 1 - dx] = -0.5

                # With c = center and a = neighbor average, the difference
                # of these two outputs is min(c, a) capped at link_cap.
                model.link_gate.weight[j:j + 2, 0, 0, 0] = 1.0
                model.link_gate.weight[j:j + 2, 1, 0, 0] = -1.0
                model.link_gate.bias[j + 1] = -link_cap

        ridge_weight = 0.25 / (4.0 * ridge_cap)
        link_weight = 0.36 / (8.0 * link_cap)
        bad = tensor(
            [2.2, 4.0, 1.45, 1.7, 1.6, 0.8, -0.45, 0.33, 0.45, -0.40]
            + [-ridge_weight, ridge_weight] * 4
            + [-1.10, 1.10, 0.85, -0.85]
            + [-link_weight, link_weight] * 8
        )
        model.classifier.weight.copy_(torch.stack((-bad, bad)))
        model.classifier.bias.copy_(tensor([0.045, -0.045]))
```

</details>
