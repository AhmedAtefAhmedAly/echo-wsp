# Programming · loop_own_quality · GPT-6.2-astra

|  |  |
|---|---|
| Experiment | loop_own_quality |
| Arm / run | astra_20261126T054845Z_b7622d |
| Writer | GPT-6.2-astra |
| Task | quality |

## Test AUROC by round

The round marked * had the best validation AUROC.

| Test set | Round | AUROC |
|---|---|---|
| quality_camus | 0 | 0.65 |
| quality_camus | 0 | 0.62 |
| quality_camus | 1 | 0.65 |
| quality_camus | 2 | 0.71 |
| quality_camus | 3 | 0.72 |
| quality_camus | 4 | 0.72 |
| quality_camus | 5 * | 0.73 |
| quality_private | 0 | 0.72 |
| quality_private | 0 | 0.47 |
| quality_private | 1 | 0.72 |
| quality_private | 2 | 0.73 |
| quality_private | 3 | 0.75 |
| quality_private | 4 | 0.75 |
| quality_private | 5 * | 0.75 |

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

The network combines convolutional responses at three spatial scales and pools evidence across frame pairs. Its weights favor visible tissue boundaries distributed across the image rather than a single bright reflector. This is an untrained baseline; its accuracy on clinical clips is unknown.

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ScaleBranch(nn.Module):
    def __init__(self, scale: int):
        super().__init__()
        self.down = nn.AvgPool2d(scale, scale) if scale > 1 else nn.Identity()
        self.bank = nn.Conv2d(
            1, 17, kernel_size=9, stride=2, padding=4, padding_mode="replicate"
        )
        self.mix = nn.Conv2d(17, 3, kernel_size=1)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))

    def forward(self, x):
        x = F.relu(self.bank(self.down(x)))
        return self.pool(F.relu(self.mix(x)))


class _EchoQualityNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.AvgPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        self.branches = nn.ModuleList([_ScaleBranch(s) for s in (1, 2, 4)])
        self.fuse = nn.Conv2d(9, 3, kernel_size=1)
        self.readout = nn.Linear(3 * 4 * 4, 2)

    def forward(self, x):
        # (B, 16, 224, 224) -> (B, 1, 8, 112, 112)
        x = self.stem(x.unsqueeze(1))
        b, _, t, h, w = x.shape
        frames = x.reshape(b * t, 1, h, w)
        features = torch.cat([branch(frames) for branch in self.branches], dim=1)
        features = F.relu(self.fuse(features))
        logits = self.readout(features.flatten(1))
        return logits.reshape(b, t, 2).mean(dim=1)


def build_model() -> nn.Module:
    model = _EchoQualityNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        ref = model.fuse.weight
        axis = torch.arange(-4, 5, device=ref.device, dtype=ref.dtype)
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        local = torch.exp(-(xx.square() + yy.square()) / (2.0 * 1.8**2))
        local = local / local.sum()

        for branch in model.branches:
            bank = branch.bank
            mix = branch.mix
            mix.weight.zero_()
            mix.bias.zero_()

            for k in range(4):
                theta = k * math.pi / 4.0
                u = xx * math.cos(theta) + yy * math.sin(theta)
                v = -xx * math.sin(theta) + yy * math.cos(theta)
                q = u / 1.25
                envelope = torch.exp(-0.5 * (q.square() + (v / 2.2).square()))

                # Odd and even receptive fields respond to steps and bands.
                # Normalize the lobes separately so constant brightness alone
                # cannot excite either contrast detector.
                for j, raw in enumerate((q * envelope, (1.0 - q.square()) * envelope)):
                    pos = raw.clamp_min(0)
                    neg = (-raw).clamp_min(0)
                    kernel = pos / pos.sum() - neg / neg.sum()
                    i = 4 * k + 2 * j
                    for idx, sign in ((i, 1.0), (i + 1, -1.0)):
                        bank.weight[idx, 0].copy_(sign * kernel - 0.035 * local)
                        bank.bias[idx] = -0.014
                        gain = (0.60 if j == 0 else 0.40) / 4.0
                        mix.weight[0, idx, 0, 0] = gain
                        mix.weight[1, idx, 0, 0] = gain

            bank.weight[16, 0].copy_(local)
            bank.bias[16] = -0.62
            mix.weight[2, 16, 0, 0] = 1.0
            # Subtracting this second ReLU in the fusion layer caps the
            # evidence any one very strong interface can contribute.
            mix.bias[1] = -0.14

        fuse = model.fuse
        fuse.weight.zero_()
        fuse.bias.zero_()
        for s, gain in enumerate((0.32, 0.42, 0.26)):
            for channel in (0, 1):
                fuse.weight[channel, 3 * s, 0, 0] = gain
                fuse.weight[channel, 3 * s + 1, 0, 0] = -gain
            fuse.weight[2, 3 * s + 2, 0, 0] = gain
        fuse.bias[1] = -0.045

        # Mild spatial prior: retain evidence at the margins, but give
        # interior regions more influence than peripheral text or borders.
        g = torch.arange(4, device=ref.device, dtype=ref.dtype) - 1.5
        y, x = torch.meshgrid(g, g, indexing="ij")
        region = 0.45 + torch.exp(-0.65 * (x.square() + y.square()))
        region = region / region.sum()

        row = 48.0 * torch.stack((region, -region, -0.22 * region)).flatten()
        model.readout.weight[0].copy_(row)
        model.readout.weight[1].copy_(-row)
        model.readout.bias[0] = -48.0 * 0.014
        model.readout.bias[1] = 48.0 * 0.014
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `quality`: balanced accuracy 0.594 (chance 0.500), accuracy 0.594
AUROC of your `bad` probability: 0.713 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.912                         131
bad              0.275                          29
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      73             7
bad                       58            22
```

</details>

<details><summary>Code written: model.py</summary>

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ScaleBranch(nn.Module):
    def __init__(self, scale: int):
        super().__init__()
        self.down = nn.AvgPool2d(scale, scale) if scale > 1 else nn.Identity()
        self.bank = nn.Conv2d(
            1, 17, kernel_size=9, stride=2, padding=4, padding_mode="replicate"
        )
        self.mix = nn.Conv2d(17, 3, kernel_size=1)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))

    def forward(self, x):
        x = F.relu(self.bank(self.down(x)))
        return self.pool(F.relu(self.mix(x)))


class _EchoQualityNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.AvgPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        self.branches = nn.ModuleList([_ScaleBranch(s) for s in (1, 2, 4)])
        self.fuse = nn.Conv2d(9, 3, kernel_size=1)
        self.readout = nn.Linear(3 * 4 * 4, 2)

    def forward(self, x):
        # (B, 16, 224, 224) -> (B, 1, 8, 112, 112)
        x = self.stem(x.unsqueeze(1))
        b, _, t, h, w = x.shape
        frames = x.reshape(b * t, 1, h, w)
        features = torch.cat([branch(frames) for branch in self.branches], dim=1)
        features = F.relu(self.fuse(features))
        logits = self.readout(features.flatten(1))
        return logits.reshape(b, t, 2).mean(dim=1)


def build_model() -> nn.Module:
    model = _EchoQualityNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        ref = model.fuse.weight
        axis = torch.arange(-4, 5, device=ref.device, dtype=ref.dtype)
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        local = torch.exp(-(xx.square() + yy.square()) / (2.0 * 1.8**2))
        local = local / local.sum()

        for branch in model.branches:
            bank = branch.bank
            mix = branch.mix
            mix.weight.zero_()
            mix.bias.zero_()

            for k in range(4):
                theta = k * math.pi / 4.0
                u = xx * math.cos(theta) + yy * math.sin(theta)
                v = -xx * math.sin(theta) + yy * math.cos(theta)
                q = u / 1.25
                envelope = torch.exp(-0.5 * (q.square() + (v / 2.2).square()))

                # Odd and even receptive fields respond to steps and bands.
                # Normalize the lobes separately so constant brightness alone
                # cannot excite either contrast detector.
                for j, raw in enumerate((q * envelope, (1.0 - q.square()) * envelope)):
                    pos = raw.clamp_min(0)
                    neg = (-raw).clamp_min(0)
                    kernel = pos / pos.sum() - neg / neg.sum()
                    i = 4 * k + 2 * j
                    for idx, sign in ((i, 1.0), (i + 1, -1.0)):
                        bank.weight[idx, 0].copy_(sign * kernel - 0.035 * local)
                        bank.bias[idx] = -0.014
                        gain = (0.60 if j == 0 else 0.40) / 4.0
                        mix.weight[0, idx, 0, 0] = gain
                        mix.weight[1, idx, 0, 0] = gain

            bank.weight[16, 0].copy_(local)
            bank.bias[16] = -0.62
            mix.weight[2, 16, 0, 0] = 1.0
            # Subtracting this second ReLU in the fusion layer caps the
            # evidence any one very strong interface can contribute.
            mix.bias[1] = -0.14

        fuse = model.fuse
        fuse.weight.zero_()
        fuse.bias.zero_()
        for s, gain in enumerate((0.32, 0.42, 0.26)):
            for channel in (0, 1):
                fuse.weight[channel, 3 * s, 0, 0] = gain
                fuse.weight[channel, 3 * s + 1, 0, 0] = -gain
            fuse.weight[2, 3 * s + 2, 0, 0] = gain
        fuse.bias[1] = -0.045

        # Mild spatial prior: retain evidence at the margins, but give
        # interior regions more influence than peripheral text or borders.
        g = torch.arange(4, device=ref.device, dtype=ref.dtype) - 1.5
        y, x = torch.meshgrid(g, g, indexing="ij")
        region = 0.45 + torch.exp(-0.65 * (x.square() + y.square()))
        region = region / region.sum()

        row = 48.0 * torch.stack((region, -region, -0.22 * region)).flatten()
        model.readout.weight[0].copy_(row)
        model.readout.weight[1].copy_(-row)
        model.readout.bias[0] = -48.0 * 0.014
        model.readout.bias[1] = 48.0 * 0.014
```

</details>

## Round 1

<details><summary>Prompt</summary>

Results of round 0 (you have 5 more revision(s) after this one).

We ran the network from your last reply on 160 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `quality`: balanced accuracy 0.594 (chance 0.500), accuracy 0.594
AUROC of your `bad` probability: 0.713 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.912                         131
bad              0.275                          29
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      73             7
bad                       58            22

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

The AUROC of 0.713 suggests the network ranks clips better than its accuracy implies, but it calls 131 of 160 clips good. I’ve raised the evidence threshold for `good` from 0.014 to 0.020, leaving the feature weights unchanged. This targets bad-clip recall without changing the ranking; the best threshold is still uncertain.

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ScaleBranch(nn.Module):
    def __init__(self, scale: int):
        super().__init__()
        self.down = nn.AvgPool2d(scale, scale) if scale > 1 else nn.Identity()
        self.bank = nn.Conv2d(
            1, 17, kernel_size=9, stride=2, padding=4, padding_mode="replicate"
        )
        self.mix = nn.Conv2d(17, 3, kernel_size=1)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))

    def forward(self, x):
        x = F.relu(self.bank(self.down(x)))
        return self.pool(F.relu(self.mix(x)))


class _EchoQualityNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.AvgPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        self.branches = nn.ModuleList([_ScaleBranch(s) for s in (1, 2, 4)])
        self.fuse = nn.Conv2d(9, 3, kernel_size=1)
        self.readout = nn.Linear(3 * 4 * 4, 2)

    def forward(self, x):
        x = self.stem(x.unsqueeze(1))
        b, _, t, h, w = x.shape
        frames = x.reshape(b * t, 1, h, w)
        features = torch.cat([branch(frames) for branch in self.branches], dim=1)
        features = F.relu(self.fuse(features))
        logits = self.readout(features.flatten(1))
        return logits.reshape(b, t, 2).mean(dim=1)


def build_model() -> nn.Module:
    model = _EchoQualityNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        ref = model.fuse.weight
        axis = torch.arange(-4, 5, device=ref.device, dtype=ref.dtype)
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        local = torch.exp(-(xx.square() + yy.square()) / (2.0 * 1.8**2))
        local = local / local.sum()

        for branch in model.branches:
            bank = branch.bank
            mix = branch.mix
            mix.weight.zero_()
            mix.bias.zero_()

            for k in range(4):
                theta = k * math.pi / 4.0
                u = xx * math.cos(theta) + yy * math.sin(theta)
                v = -xx * math.sin(theta) + yy * math.cos(theta)
                q = u / 1.25
                envelope = torch.exp(-0.5 * (q.square() + (v / 2.2).square()))

                for j, raw in enumerate((q * envelope, (1.0 - q.square()) * envelope)):
                    pos = raw.clamp_min(0)
                    neg = (-raw).clamp_min(0)
                    kernel = pos / pos.sum() - neg / neg.sum()
                    i = 4 * k + 2 * j
                    for idx, sign in ((i, 1.0), (i + 1, -1.0)):
                        bank.weight[idx, 0].copy_(sign * kernel - 0.035 * local)
                        bank.bias[idx] = -0.014
                        gain = (0.60 if j == 0 else 0.40) / 4.0
                        mix.weight[0, idx, 0, 0] = gain
                        mix.weight[1, idx, 0, 0] = gain

            bank.weight[16, 0].copy_(local)
            bank.bias[16] = -0.62
            mix.weight[2, 16, 0, 0] = 1.0
            mix.bias[1] = -0.14

        fuse = model.fuse
        fuse.weight.zero_()
        fuse.bias.zero_()
        for s, gain in enumerate((0.32, 0.42, 0.26)):
            for channel in (0, 1):
                fuse.weight[channel, 3 * s, 0, 0] = gain
                fuse.weight[channel, 3 * s + 1, 0, 0] = -gain
            fuse.weight[2, 3 * s + 2, 0, 0] = gain
        fuse.bias[1] = -0.045

        g = torch.arange(4, device=ref.device, dtype=ref.dtype) - 1.5
        y, x = torch.meshgrid(g, g, indexing="ij")
        region = 0.45 + torch.exp(-0.65 * (x.square() + y.square()))
        region = region / region.sum()

        row = 48.0 * torch.stack((region, -region, -0.22 * region)).flatten()
        model.readout.weight[0].copy_(row)
        model.readout.weight[1].copy_(-row)

        good_threshold = 0.020
        model.readout.bias[0] = -48.0 * good_threshold
        model.readout.bias[1] = 48.0 * good_threshold
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `quality`: balanced accuracy 0.650 (chance 0.500), accuracy 0.650
AUROC of your `bad` probability: 0.713 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.625                          76
bad              0.675                          84
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      50            30
bad                       26            54
```

</details>

<details><summary>Code written: model.py</summary>

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ScaleBranch(nn.Module):
    def __init__(self, scale: int):
        super().__init__()
        self.down = nn.AvgPool2d(scale, scale) if scale > 1 else nn.Identity()
        self.bank = nn.Conv2d(
            1, 17, kernel_size=9, stride=2, padding=4, padding_mode="replicate"
        )
        self.mix = nn.Conv2d(17, 3, kernel_size=1)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))

    def forward(self, x):
        x = F.relu(self.bank(self.down(x)))
        return self.pool(F.relu(self.mix(x)))


class _EchoQualityNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.AvgPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        self.branches = nn.ModuleList([_ScaleBranch(s) for s in (1, 2, 4)])
        self.fuse = nn.Conv2d(9, 3, kernel_size=1)
        self.readout = nn.Linear(3 * 4 * 4, 2)

    def forward(self, x):
        x = self.stem(x.unsqueeze(1))
        b, _, t, h, w = x.shape
        frames = x.reshape(b * t, 1, h, w)
        features = torch.cat([branch(frames) for branch in self.branches], dim=1)
        features = F.relu(self.fuse(features))
        logits = self.readout(features.flatten(1))
        return logits.reshape(b, t, 2).mean(dim=1)


def build_model() -> nn.Module:
    model = _EchoQualityNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        ref = model.fuse.weight
        axis = torch.arange(-4, 5, device=ref.device, dtype=ref.dtype)
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        local = torch.exp(-(xx.square() + yy.square()) / (2.0 * 1.8**2))
        local = local / local.sum()

        for branch in model.branches:
            bank = branch.bank
            mix = branch.mix
            mix.weight.zero_()
            mix.bias.zero_()

            for k in range(4):
                theta = k * math.pi / 4.0
                u = xx * math.cos(theta) + yy * math.sin(theta)
                v = -xx * math.sin(theta) + yy * math.cos(theta)
                q = u / 1.25
                envelope = torch.exp(-0.5 * (q.square() + (v / 2.2).square()))

                for j, raw in enumerate((q * envelope, (1.0 - q.square()) * envelope)):
                    pos = raw.clamp_min(0)
                    neg = (-raw).clamp_min(0)
                    kernel = pos / pos.sum() - neg / neg.sum()
                    i = 4 * k + 2 * j
                    for idx, sign in ((i, 1.0), (i + 1, -1.0)):
                        bank.weight[idx, 0].copy_(sign * kernel - 0.035 * local)
                        bank.bias[idx] = -0.014
                        gain = (0.60 if j == 0 else 0.40) / 4.0
                        mix.weight[0, idx, 0, 0] = gain
                        mix.weight[1, idx, 0, 0] = gain

            bank.weight[16, 0].copy_(local)
            bank.bias[16] = -0.62
            mix.weight[2, 16, 0, 0] = 1.0
            mix.bias[1] = -0.14

        fuse = model.fuse
        fuse.weight.zero_()
        fuse.bias.zero_()
        for s, gain in enumerate((0.32, 0.42, 0.26)):
            for channel in (0, 1):
                fuse.weight[channel, 3 * s, 0, 0] = gain
                fuse.weight[channel, 3 * s + 1, 0, 0] = -gain
            fuse.weight[2, 3 * s + 2, 0, 0] = gain
        fuse.bias[1] = -0.045

        g = torch.arange(4, device=ref.device, dtype=ref.dtype) - 1.5
        y, x = torch.meshgrid(g, g, indexing="ij")
        region = 0.45 + torch.exp(-0.65 * (x.square() + y.square()))
        region = region / region.sum()

        row = 48.0 * torch.stack((region, -region, -0.22 * region)).flatten()
        model.readout.weight[0].copy_(row)
        model.readout.weight[1].copy_(-row)

        good_threshold = 0.020
        model.readout.bias[0] = -48.0 * good_threshold
        model.readout.bias[1] = 48.0 * good_threshold
```

</details>

## Round 2

<details><summary>Prompt</summary>

Results of round 1 (you have 4 more revision(s) after this one).

We ran the network from your last reply on 160 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `quality`: balanced accuracy 0.650 (chance 0.500), accuracy 0.650
AUROC of your `bad` probability: 0.713 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.625                          76
bad              0.675                          84
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      50            30
bad                       26            54

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

The current threshold gives similar recall for good and bad clips, so this revision keeps the spatial classifier and adds a temporal branch. It gives modest weight to changes in locally averaged echoes over two time intervals, with capped responses so a few large changes cannot dominate the prediction.

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ScaleBranch(nn.Module):
    def __init__(self, scale: int):
        super().__init__()
        self.down = nn.AvgPool2d(scale, scale) if scale > 1 else nn.Identity()
        self.bank = nn.Conv2d(
            1, 17, kernel_size=9, stride=2, padding=4, padding_mode="replicate"
        )
        self.mix = nn.Conv2d(17, 3, kernel_size=1)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))

    def forward(self, x):
        x = F.relu(self.bank(self.down(x)))
        return self.pool(F.relu(self.mix(x)))


class _TemporalBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.AvgPool3d((1, 2, 2))
        self.spatial = nn.Conv3d(
            1, 1, kernel_size=(1, 9, 9), padding=(0, 4, 4),
            padding_mode="replicate", bias=False
        )
        self.temporal = nn.Conv3d(1, 8, kernel_size=(4, 1, 1))
        self.pool = nn.AdaptiveAvgPool3d((1, 4, 4))
        self.readout = nn.Linear(8 * 4 * 4, 2)

    def forward(self, x):
        x = self.spatial(self.down(x))
        x = self.pool(F.relu(self.temporal(x)))
        return self.readout(x.flatten(1))


class _EchoQualityNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.AvgPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        self.branches = nn.ModuleList([_ScaleBranch(s) for s in (1, 2, 4)])
        self.fuse = nn.Conv2d(9, 3, kernel_size=1)
        self.readout = nn.Linear(3 * 4 * 4, 2)
        self.motion = _TemporalBranch()

    def forward(self, x):
        x = self.stem(x.unsqueeze(1))
        b, _, t, h, w = x.shape
        frames = x.reshape(b * t, 1, h, w)
        features = torch.cat([branch(frames) for branch in self.branches], dim=1)
        features = F.relu(self.fuse(features))
        logits = self.readout(features.flatten(1)).reshape(b, t, 2).mean(dim=1)
        return logits + self.motion(x)


def build_model() -> nn.Module:
    model = _EchoQualityNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        ref = model.fuse.weight
        axis = torch.arange(-4, 5, device=ref.device, dtype=ref.dtype)
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        r2 = xx.square() + yy.square()
        local = torch.exp(-r2 / (2.0 * 1.8**2))
        local = local / local.sum()

        for branch in model.branches:
            bank = branch.bank
            mix = branch.mix
            mix.weight.zero_()
            mix.bias.zero_()

            for k in range(4):
                theta = k * math.pi / 4.0
                u = xx * math.cos(theta) + yy * math.sin(theta)
                v = -xx * math.sin(theta) + yy * math.cos(theta)
                q = u / 1.25
                envelope = torch.exp(-0.5 * (q.square() + (v / 2.2).square()))
                for j, raw in enumerate((q * envelope, (1.0 - q.square()) * envelope)):
                    pos = raw.clamp_min(0)
                    neg = (-raw).clamp_min(0)
                    kernel = pos / pos.sum() - neg / neg.sum()
                    i = 4 * k + 2 * j
                    for idx, sign in ((i, 1.0), (i + 1, -1.0)):
                        bank.weight[idx, 0].copy_(sign * kernel - 0.035 * local)
                        bank.bias[idx] = -0.014
                        gain = (0.60 if j == 0 else 0.40) / 4.0
                        mix.weight[0, idx, 0, 0] = gain
                        mix.weight[1, idx, 0, 0] = gain

            bank.weight[16, 0].copy_(local)
            bank.bias[16] = -0.62
            mix.weight[2, 16, 0, 0] = 1.0
            mix.bias[1] = -0.14

        fuse = model.fuse
        fuse.weight.zero_()
        fuse.bias.zero_()
        for s, gain in enumerate((0.32, 0.42, 0.26)):
            for channel in (0, 1):
                fuse.weight[channel, 3 * s, 0, 0] = gain
                fuse.weight[channel, 3 * s + 1, 0, 0] = -gain
            fuse.weight[2, 3 * s + 2, 0, 0] = gain
        fuse.bias[1] = -0.045

        g = torch.arange(4, device=ref.device, dtype=ref.dtype) - 1.5
        y, x = torch.meshgrid(g, g, indexing="ij")
        region = 0.45 + torch.exp(-0.65 * (x.square() + y.square()))
        region = region / region.sum()

        row = 48.0 * torch.stack((region, -region, -0.22 * region)).flatten()
        model.readout.weight[0].copy_(row)
        model.readout.weight[1].copy_(-row)
        model.readout.bias[0] = -48.0 * 0.020
        model.readout.bias[1] = 48.0 * 0.020

        motion = model.motion
        narrow = torch.exp(-r2 / (2.0 * 0.9**2))
        wide = torch.exp(-r2 / (2.0 * 2.7**2))
        motion.spatial.weight[0, 0, 0].copy_(
            narrow / narrow.sum() - 0.55 * wide / wide.sum()
        )

        motion.temporal.weight.zero_()
        motion.temporal.bias.zero_()
        motion_region = 0.20 + torch.exp(-0.70 * (x.square() + y.square()))
        motion_region = motion_region / motion_region.sum()

        temporal_gain = 48.0 * 0.40
        for j, (early, late, gain) in enumerate(((1, 2, 0.40), (0, 3, 0.60))):
            for k, (sign, bias, coefficient) in enumerate((
                (1.0, -0.003, 1.0),
                (-1.0, -0.003, 1.0),
                (1.0, -0.093, -1.0),
                (-1.0, -0.093, -1.0),
            )):
                idx = 4 * j + k
                motion.temporal.weight[idx, 0, early, 0, 0] = -sign
                motion.temporal.weight[idx, 0, late, 0, 0] = sign
                motion.temporal.bias[idx] = bias
                row = temporal_gain * gain * coefficient * motion_region.flatten()
                cols = slice(16 * idx, 16 * (idx + 1))
                motion.readout.weight[0, cols].copy_(row)
                motion.readout.weight[1, cols].copy_(-row)

        motion.readout.bias[0] = -temporal_gain * 0.016
        motion.readout.bias[1] = temporal_gain * 0.016
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `quality`: balanced accuracy 0.650 (chance 0.500), accuracy 0.650
AUROC of your `bad` probability: 0.716 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.487                          54
bad              0.812                         106
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      39            41
bad                       15            65
```

</details>

<details><summary>Code written: model.py</summary>

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ScaleBranch(nn.Module):
    def __init__(self, scale: int):
        super().__init__()
        self.down = nn.AvgPool2d(scale, scale) if scale > 1 else nn.Identity()
        self.bank = nn.Conv2d(
            1, 17, kernel_size=9, stride=2, padding=4, padding_mode="replicate"
        )
        self.mix = nn.Conv2d(17, 3, kernel_size=1)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))

    def forward(self, x):
        x = F.relu(self.bank(self.down(x)))
        return self.pool(F.relu(self.mix(x)))


class _TemporalBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.AvgPool3d((1, 2, 2))
        self.spatial = nn.Conv3d(
            1, 1, kernel_size=(1, 9, 9), padding=(0, 4, 4),
            padding_mode="replicate", bias=False
        )
        self.temporal = nn.Conv3d(1, 8, kernel_size=(4, 1, 1))
        self.pool = nn.AdaptiveAvgPool3d((1, 4, 4))
        self.readout = nn.Linear(8 * 4 * 4, 2)

    def forward(self, x):
        x = self.spatial(self.down(x))
        x = self.pool(F.relu(self.temporal(x)))
        return self.readout(x.flatten(1))


class _EchoQualityNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.AvgPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        self.branches = nn.ModuleList([_ScaleBranch(s) for s in (1, 2, 4)])
        self.fuse = nn.Conv2d(9, 3, kernel_size=1)
        self.readout = nn.Linear(3 * 4 * 4, 2)
        self.motion = _TemporalBranch()

    def forward(self, x):
        x = self.stem(x.unsqueeze(1))
        b, _, t, h, w = x.shape
        frames = x.reshape(b * t, 1, h, w)
        features = torch.cat([branch(frames) for branch in self.branches], dim=1)
        features = F.relu(self.fuse(features))
        logits = self.readout(features.flatten(1)).reshape(b, t, 2).mean(dim=1)
        return logits + self.motion(x)


def build_model() -> nn.Module:
    model = _EchoQualityNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        ref = model.fuse.weight
        axis = torch.arange(-4, 5, device=ref.device, dtype=ref.dtype)
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        r2 = xx.square() + yy.square()
        local = torch.exp(-r2 / (2.0 * 1.8**2))
        local = local / local.sum()

        for branch in model.branches:
            bank = branch.bank
            mix = branch.mix
            mix.weight.zero_()
            mix.bias.zero_()

            for k in range(4):
                theta = k * math.pi / 4.0
                u = xx * math.cos(theta) + yy * math.sin(theta)
                v = -xx * math.sin(theta) + yy * math.cos(theta)
                q = u / 1.25
                envelope = torch.exp(-0.5 * (q.square() + (v / 2.2).square()))
                for j, raw in enumerate((q * envelope, (1.0 - q.square()) * envelope)):
                    pos = raw.clamp_min(0)
                    neg = (-raw).clamp_min(0)
                    kernel = pos / pos.sum() - neg / neg.sum()
                    i = 4 * k + 2 * j
                    for idx, sign in ((i, 1.0), (i + 1, -1.0)):
                        bank.weight[idx, 0].copy_(sign * kernel - 0.035 * local)
                        bank.bias[idx] = -0.014
                        gain = (0.60 if j == 0 else 0.40) / 4.0
                        mix.weight[0, idx, 0, 0] = gain
                        mix.weight[1, idx, 0, 0] = gain

            bank.weight[16, 0].copy_(local)
            bank.bias[16] = -0.62
            mix.weight[2, 16, 0, 0] = 1.0
            mix.bias[1] = -0.14

        fuse = model.fuse
        fuse.weight.zero_()
        fuse.bias.zero_()
        for s, gain in enumerate((0.32, 0.42, 0.26)):
            for channel in (0, 1):
                fuse.weight[channel, 3 * s, 0, 0] = gain
                fuse.weight[channel, 3 * s + 1, 0, 0] = -gain
            fuse.weight[2, 3 * s + 2, 0, 0] = gain
        fuse.bias[1] = -0.045

        g = torch.arange(4, device=ref.device, dtype=ref.dtype) - 1.5
        y, x = torch.meshgrid(g, g, indexing="ij")
        region = 0.45 + torch.exp(-0.65 * (x.square() + y.square()))
        region = region / region.sum()

        row = 48.0 * torch.stack((region, -region, -0.22 * region)).flatten()
        model.readout.weight[0].copy_(row)
        model.readout.weight[1].copy_(-row)
        model.readout.bias[0] = -48.0 * 0.020
        model.readout.bias[1] = 48.0 * 0.020

        motion = model.motion
        narrow = torch.exp(-r2 / (2.0 * 0.9**2))
        wide = torch.exp(-r2 / (2.0 * 2.7**2))
        motion.spatial.weight[0, 0, 0].copy_(
            narrow / narrow.sum() - 0.55 * wide / wide.sum()
        )

        motion.temporal.weight.zero_()
        motion.temporal.bias.zero_()
        motion_region = 0.20 + torch.exp(-0.70 * (x.square() + y.square()))
        motion_region = motion_region / motion_region.sum()

        temporal_gain = 48.0 * 0.40
        for j, (early, late, gain) in enumerate(((1, 2, 0.40), (0, 3, 0.60))):
            for k, (sign, bias, coefficient) in enumerate((
                (1.0, -0.003, 1.0),
                (-1.0, -0.003, 1.0),
                (1.0, -0.093, -1.0),
                (-1.0, -0.093, -1.0),
            )):
                idx = 4 * j + k
                motion.temporal.weight[idx, 0, early, 0, 0] = -sign
                motion.temporal.weight[idx, 0, late, 0, 0] = sign
                motion.temporal.bias[idx] = bias
                row = temporal_gain * gain * coefficient * motion_region.flatten()
                cols = slice(16 * idx, 16 * (idx + 1))
                motion.readout.weight[0, cols].copy_(row)
                motion.readout.weight[1, cols].copy_(-row)

        motion.readout.bias[0] = -temporal_gain * 0.016
        motion.readout.bias[1] = temporal_gain * 0.016
```

</details>

## Round 3

<details><summary>Prompt</summary>

Results of round 2 (you have 3 more revision(s) after this one).

We ran the network from your last reply on 160 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `quality`: balanced accuracy 0.650 (chance 0.500), accuracy 0.650
AUROC of your `bad` probability: 0.716 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.487                          54
bad              0.812                         106
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      39            41
bad                       15            65

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

The temporal branch changed recall more than it changed ranking, so this revision reduces its weight and lowers its evidence threshold. It also adds a spatial branch that looks for dark regions with brighter tissue on **both** sides. This gives a chamber-like pattern more weight than an isolated bright edge, without requiring a fixed chamber size or orientation.

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ScaleBranch(nn.Module):
    def __init__(self, scale: int):
        super().__init__()
        self.down = nn.AvgPool2d(scale, scale) if scale > 1 else nn.Identity()
        self.bank = nn.Conv2d(
            1, 17, 9, stride=2, padding=4, padding_mode="replicate"
        )
        self.mix = nn.Conv2d(17, 3, 1)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))

    def forward(self, x):
        x = F.relu(self.bank(self.down(x)))
        return self.pool(F.relu(self.mix(x)))


class _ChamberBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.AvgPool2d(4, 4)
        self.bank = nn.Conv2d(
            1, 24, 17, padding=8, padding_mode="replicate"
        )
        self.mix = nn.Conv2d(24, 16, 1, groups=8)
        self.nearby = nn.MaxPool2d(3, stride=2, padding=1)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.readout = nn.Linear(16 * 4 * 4, 2)

    def forward(self, x):
        x = F.relu(self.bank(self.down(x)))
        x = self.nearby(F.relu(self.mix(x)))
        return self.readout(self.pool(x).flatten(1))


class _TemporalBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.AvgPool3d((1, 2, 2))
        self.spatial = nn.Conv3d(
            1, 1, (1, 9, 9), padding=(0, 4, 4),
            padding_mode="replicate", bias=False
        )
        self.temporal = nn.Conv3d(1, 8, (4, 1, 1))
        self.pool = nn.AdaptiveAvgPool3d((1, 4, 4))
        self.readout = nn.Linear(8 * 4 * 4, 2)

    def forward(self, x):
        x = self.spatial(self.down(x))
        return self.readout(self.pool(F.relu(self.temporal(x))).flatten(1))


class _EchoQualityNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.AvgPool3d((2, 2, 2), stride=(2, 2, 2))
        self.branches = nn.ModuleList([_ScaleBranch(s) for s in (1, 2, 4)])
        self.fuse = nn.Conv2d(9, 3, 1)
        self.readout = nn.Linear(3 * 4 * 4, 2)
        self.chamber = _ChamberBranch()
        self.motion = _TemporalBranch()

    def forward(self, x):
        video = self.stem(x.unsqueeze(1))
        b, _, t, h, w = video.shape
        frames = video.reshape(b * t, 1, h, w)
        features = torch.cat([branch(frames) for branch in self.branches], dim=1)
        spatial = self.readout(F.relu(self.fuse(features)).flatten(1))
        spatial = spatial + self.chamber(frames)
        return spatial.reshape(b, t, 2).mean(dim=1) + self.motion(video)


def build_model() -> nn.Module:
    model = _EchoQualityNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        ref = model.fuse.weight
        opts = {"device": ref.device, "dtype": ref.dtype}

        def grid(n):
            axis = torch.arange(n, **opts) - (n - 1) / 2.0
            return torch.meshgrid(axis, axis, indexing="ij")

        def normalized(a):
            return a / a.sum()

        def set_readout(layer, filters, threshold, gain):
            row = gain * filters.flatten()
            layer.weight[0].copy_(row)
            layer.weight[1].copy_(-row)
            layer.bias[0] = -gain * threshold
            layer.bias[1] = gain * threshold

        yy, xx = grid(9)
        r2 = xx.square() + yy.square()
        local = normalized(torch.exp(-r2 / (2.0 * 1.8**2)))

        for branch in model.branches:
            bank, mix = branch.bank, branch.mix
            mix.weight.zero_()
            mix.bias.zero_()

            for k in range(4):
                theta = k * math.pi / 4.0
                u = xx * math.cos(theta) + yy * math.sin(theta)
                v = -xx * math.sin(theta) + yy * math.cos(theta)
                q = u / 1.25
                envelope = torch.exp(-0.5 * (q.square() + (v / 2.2).square()))
                for j, raw in enumerate((q * envelope, (1.0 - q.square()) * envelope)):
                    kernel = normalized(raw.clamp_min(0)) - normalized((-raw).clamp_min(0))
                    i = 4 * k + 2 * j
                    for idx, sign in ((i, 1.0), (i + 1, -1.0)):
                        bank.weight[idx, 0].copy_(sign * kernel - 0.035 * local)
                        bank.bias[idx] = -0.014
                        gain = (0.60 if j == 0 else 0.40) / 4.0
                        mix.weight[0:2, idx, 0, 0] = gain

            bank.weight[16, 0].copy_(local)
            bank.bias[16] = -0.62
            mix.weight[2, 16, 0, 0] = 1.0
            mix.bias[1] = -0.14

        fuse = model.fuse
        fuse.weight.zero_()
        fuse.bias.zero_()
        for s, gain in enumerate((0.32, 0.42, 0.26)):
            fuse.weight[0:2, 3 * s, 0, 0] = gain
            fuse.weight[0:2, 3 * s + 1, 0, 0] = -gain
            fuse.weight[2, 3 * s + 2, 0, 0] = gain
        fuse.bias[1] = -0.045

        y, x = grid(4)
        dist = x.square() + y.square()
        region = normalized(0.45 + torch.exp(-0.65 * dist))
        interior = normalized(0.20 + torch.exp(-0.70 * dist))
        set_readout(
            model.readout,
            torch.stack((region, -region, -0.22 * region)),
            threshold=0.020, gain=48.0,
        )

        chamber = model.chamber
        cy, cx = grid(17)
        chamber.bank.bias.zero_()
        chamber.mix.weight.zero_()
        chamber.mix.bias.zero_()
        chamber_maps = []
        for s, radius in enumerate((2.5, 4.5)):
            for k in range(4):
                i = 4 * s + k
                theta = k * math.pi / 4.0
                u = cx * math.cos(theta) + cy * math.sin(theta)
                v = -cx * math.sin(theta) + cy * math.cos(theta)

                def patch(offset, width, length):
                    sq = ((u - offset) / width).square() + (v / length).square()
                    return normalized(torch.exp(-0.5 * sq))

                center = patch(0.0, 0.78, 1.10)
                left = patch(-radius, 0.80, 1.35)
                right = patch(radius, 0.80, 1.35)
                chamber.bank.weight[3 * i, 0].copy_(
                    0.5 * (left + right) - 1.20 * center
                )
                chamber.bank.bias[3 * i] = -0.010
                chamber.bank.weight[3 * i + 1, 0].copy_(left - right)
                chamber.bank.weight[3 * i + 2, 0].copy_(right - left)

                # Subtract half the side-to-side difference: the weaker
                # flank sets the response, not the brighter of the two.
                chamber.mix.weight[2 * i:2 * i + 2, 0, 0, 0] = 1.0
                chamber.mix.weight[2 * i:2 * i + 2, 1:, 0, 0] = -0.5
                chamber.mix.bias[2 * i + 1] = -0.16
                chamber_maps.extend((interior / 8.0, -interior / 8.0))

        set_readout(
            chamber.readout, torch.stack(chamber_maps),
            threshold=0.020, gain=48.0 * 0.50,
        )

        motion = model.motion
        narrow = normalized(torch.exp(-r2 / (2.0 * 0.9**2)))
        wide = normalized(torch.exp(-r2 / (2.0 * 2.7**2)))
        motion.spatial.weight[0, 0, 0].copy_(narrow - 0.55 * wide)
        motion.temporal.weight.zero_()
        motion_maps = []
        for j, (early, late, gain) in enumerate(((1, 2, 0.40), (0, 3, 0.60))):
            for k, (sign, bias, coefficient) in enumerate((
                (1.0, -0.003, 1.0),
                (-1.0, -0.003, 1.0),
                (1.0, -0.093, -1.0),
                (-1.0, -0.093, -1.0),
            )):
                idx = 4 * j + k
                motion.temporal.weight[idx, 0, early, 0, 0] = -sign
                motion.temporal.weight[idx, 0, late, 0, 0] = sign
                motion.temporal.bias[idx] = bias
                motion_maps.append(gain * coefficient * interior)

        set_readout(
            motion.readout, torch.stack(motion_maps),
            threshold=0.009, gain=48.0 * 0.30,
        )
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `quality`: balanced accuracy 0.637 (chance 0.500), accuracy 0.637
AUROC of your `bad` probability: 0.729 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.325                          30
bad              0.950                         130
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      26            54
bad                        4            76
```

</details>

<details><summary>Code written: model.py</summary>

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ScaleBranch(nn.Module):
    def __init__(self, scale: int):
        super().__init__()
        self.down = nn.AvgPool2d(scale, scale) if scale > 1 else nn.Identity()
        self.bank = nn.Conv2d(
            1, 17, 9, stride=2, padding=4, padding_mode="replicate"
        )
        self.mix = nn.Conv2d(17, 3, 1)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))

    def forward(self, x):
        x = F.relu(self.bank(self.down(x)))
        return self.pool(F.relu(self.mix(x)))


class _ChamberBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.AvgPool2d(4, 4)
        self.bank = nn.Conv2d(
            1, 24, 17, padding=8, padding_mode="replicate"
        )
        self.mix = nn.Conv2d(24, 16, 1, groups=8)
        self.nearby = nn.MaxPool2d(3, stride=2, padding=1)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.readout = nn.Linear(16 * 4 * 4, 2)

    def forward(self, x):
        x = F.relu(self.bank(self.down(x)))
        x = self.nearby(F.relu(self.mix(x)))
        return self.readout(self.pool(x).flatten(1))


class _TemporalBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.AvgPool3d((1, 2, 2))
        self.spatial = nn.Conv3d(
            1, 1, (1, 9, 9), padding=(0, 4, 4),
            padding_mode="replicate", bias=False
        )
        self.temporal = nn.Conv3d(1, 8, (4, 1, 1))
        self.pool = nn.AdaptiveAvgPool3d((1, 4, 4))
        self.readout = nn.Linear(8 * 4 * 4, 2)

    def forward(self, x):
        x = self.spatial(self.down(x))
        return self.readout(self.pool(F.relu(self.temporal(x))).flatten(1))


class _EchoQualityNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.AvgPool3d((2, 2, 2), stride=(2, 2, 2))
        self.branches = nn.ModuleList([_ScaleBranch(s) for s in (1, 2, 4)])
        self.fuse = nn.Conv2d(9, 3, 1)
        self.readout = nn.Linear(3 * 4 * 4, 2)
        self.chamber = _ChamberBranch()
        self.motion = _TemporalBranch()

    def forward(self, x):
        video = self.stem(x.unsqueeze(1))
        b, _, t, h, w = video.shape
        frames = video.reshape(b * t, 1, h, w)
        features = torch.cat([branch(frames) for branch in self.branches], dim=1)
        spatial = self.readout(F.relu(self.fuse(features)).flatten(1))
        spatial = spatial + self.chamber(frames)
        return spatial.reshape(b, t, 2).mean(dim=1) + self.motion(video)


def build_model() -> nn.Module:
    model = _EchoQualityNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        ref = model.fuse.weight
        opts = {"device": ref.device, "dtype": ref.dtype}

        def grid(n):
            axis = torch.arange(n, **opts) - (n - 1) / 2.0
            return torch.meshgrid(axis, axis, indexing="ij")

        def normalized(a):
            return a / a.sum()

        def set_readout(layer, filters, threshold, gain):
            row = gain * filters.flatten()
            layer.weight[0].copy_(row)
            layer.weight[1].copy_(-row)
            layer.bias[0] = -gain * threshold
            layer.bias[1] = gain * threshold

        yy, xx = grid(9)
        r2 = xx.square() + yy.square()
        local = normalized(torch.exp(-r2 / (2.0 * 1.8**2)))

        for branch in model.branches:
            bank, mix = branch.bank, branch.mix
            mix.weight.zero_()
            mix.bias.zero_()

            for k in range(4):
                theta = k * math.pi / 4.0
                u = xx * math.cos(theta) + yy * math.sin(theta)
                v = -xx * math.sin(theta) + yy * math.cos(theta)
                q = u / 1.25
                envelope = torch.exp(-0.5 * (q.square() + (v / 2.2).square()))
                for j, raw in enumerate((q * envelope, (1.0 - q.square()) * envelope)):
                    kernel = normalized(raw.clamp_min(0)) - normalized((-raw).clamp_min(0))
                    i = 4 * k + 2 * j
                    for idx, sign in ((i, 1.0), (i + 1, -1.0)):
                        bank.weight[idx, 0].copy_(sign * kernel - 0.035 * local)
                        bank.bias[idx] = -0.014
                        gain = (0.60 if j == 0 else 0.40) / 4.0
                        mix.weight[0:2, idx, 0, 0] = gain

            bank.weight[16, 0].copy_(local)
            bank.bias[16] = -0.62
            mix.weight[2, 16, 0, 0] = 1.0
            mix.bias[1] = -0.14

        fuse = model.fuse
        fuse.weight.zero_()
        fuse.bias.zero_()
        for s, gain in enumerate((0.32, 0.42, 0.26)):
            fuse.weight[0:2, 3 * s, 0, 0] = gain
            fuse.weight[0:2, 3 * s + 1, 0, 0] = -gain
            fuse.weight[2, 3 * s + 2, 0, 0] = gain
        fuse.bias[1] = -0.045

        y, x = grid(4)
        dist = x.square() + y.square()
        region = normalized(0.45 + torch.exp(-0.65 * dist))
        interior = normalized(0.20 + torch.exp(-0.70 * dist))
        set_readout(
            model.readout,
            torch.stack((region, -region, -0.22 * region)),
            threshold=0.020, gain=48.0,
        )

        chamber = model.chamber
        cy, cx = grid(17)
        chamber.bank.bias.zero_()
        chamber.mix.weight.zero_()
        chamber.mix.bias.zero_()
        chamber_maps = []
        for s, radius in enumerate((2.5, 4.5)):
            for k in range(4):
                i = 4 * s + k
                theta = k * math.pi / 4.0
                u = cx * math.cos(theta) + cy * math.sin(theta)
                v = -cx * math.sin(theta) + cy * math.cos(theta)

                def patch(offset, width, length):
                    sq = ((u - offset) / width).square() + (v / length).square()
                    return normalized(torch.exp(-0.5 * sq))

                center = patch(0.0, 0.78, 1.10)
                left = patch(-radius, 0.80, 1.35)
                right = patch(radius, 0.80, 1.35)
                chamber.bank.weight[3 * i, 0].copy_(
                    0.5 * (left + right) - 1.20 * center
                )
                chamber.bank.bias[3 * i] = -0.010
                chamber.bank.weight[3 * i + 1, 0].copy_(left - right)
                chamber.bank.weight[3 * i + 2, 0].copy_(right - left)

                # Subtract half the side-to-side difference: the weaker
                # flank sets the response, not the brighter of the two.
                chamber.mix.weight[2 * i:2 * i + 2, 0, 0, 0] = 1.0
                chamber.mix.weight[2 * i:2 * i + 2, 1:, 0, 0] = -0.5
                chamber.mix.bias[2 * i + 1] = -0.16
                chamber_maps.extend((interior / 8.0, -interior / 8.0))

        set_readout(
            chamber.readout, torch.stack(chamber_maps),
            threshold=0.020, gain=48.0 * 0.50,
        )

        motion = model.motion
        narrow = normalized(torch.exp(-r2 / (2.0 * 0.9**2)))
        wide = normalized(torch.exp(-r2 / (2.0 * 2.7**2)))
        motion.spatial.weight[0, 0, 0].copy_(narrow - 0.55 * wide)
        motion.temporal.weight.zero_()
        motion_maps = []
        for j, (early, late, gain) in enumerate(((1, 2, 0.40), (0, 3, 0.60))):
            for k, (sign, bias, coefficient) in enumerate((
                (1.0, -0.003, 1.0),
                (-1.0, -0.003, 1.0),
                (1.0, -0.093, -1.0),
                (-1.0, -0.093, -1.0),
            )):
                idx = 4 * j + k
                motion.temporal.weight[idx, 0, early, 0, 0] = -sign
                motion.temporal.weight[idx, 0, late, 0, 0] = sign
                motion.temporal.bias[idx] = bias
                motion_maps.append(gain * coefficient * interior)

        set_readout(
            motion.readout, torch.stack(motion_maps),
            threshold=0.009, gain=48.0 * 0.30,
        )
```

</details>

## Round 4

<details><summary>Prompt</summary>

Results of round 3 (you have 2 more revision(s) after this one).

We ran the network from your last reply on 160 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `quality`: balanced accuracy 0.637 (chance 0.500), accuracy 0.637
AUROC of your `bad` probability: 0.729 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.325                          30
bad              0.950                         130
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      26            54
bad                        4            76

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

The chamber revision had the highest AUROC so far, but its decision threshold classified only 30 of 160 clips as good. This revision preserves the ranking and lowers the combined evidence threshold from 0.0327 to 0.0267. That targets higher good-clip recall without changing the features; the resulting recall tradeoff still needs validation.

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ScaleBranch(nn.Module):
    def __init__(self, scale: int):
        super().__init__()
        self.down = nn.AvgPool2d(scale, scale) if scale > 1 else nn.Identity()
        self.bank = nn.Conv2d(
            1, 17, 9, stride=2, padding=4, padding_mode="replicate"
        )
        self.mix = nn.Conv2d(17, 3, 1)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))

    def forward(self, x):
        x = F.relu(self.bank(self.down(x)))
        return self.pool(F.relu(self.mix(x)))


class _ChamberBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.AvgPool2d(4, 4)
        self.bank = nn.Conv2d(1, 24, 17, padding=8, padding_mode="replicate")
        self.mix = nn.Conv2d(24, 16, 1, groups=8)
        self.nearby = nn.MaxPool2d(3, stride=2, padding=1)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.readout = nn.Linear(16 * 4 * 4, 2)

    def forward(self, x):
        x = F.relu(self.bank(self.down(x)))
        x = self.nearby(F.relu(self.mix(x)))
        return self.readout(self.pool(x).flatten(1))


class _TemporalBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.AvgPool3d((1, 2, 2))
        self.spatial = nn.Conv3d(
            1, 1, (1, 9, 9), padding=(0, 4, 4),
            padding_mode="replicate", bias=False
        )
        self.temporal = nn.Conv3d(1, 8, (4, 1, 1))
        self.pool = nn.AdaptiveAvgPool3d((1, 4, 4))
        self.readout = nn.Linear(8 * 4 * 4, 2)

    def forward(self, x):
        x = self.spatial(self.down(x))
        return self.readout(self.pool(F.relu(self.temporal(x))).flatten(1))


class _EchoQualityNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.AvgPool3d((2, 2, 2), stride=(2, 2, 2))
        self.branches = nn.ModuleList([_ScaleBranch(s) for s in (1, 2, 4)])
        self.fuse = nn.Conv2d(9, 3, 1)
        self.readout = nn.Linear(3 * 4 * 4, 2)
        self.chamber = _ChamberBranch()
        self.motion = _TemporalBranch()

    def forward(self, x):
        video = self.stem(x.unsqueeze(1))
        b, _, t, h, w = video.shape
        frames = video.reshape(b * t, 1, h, w)

        features = torch.cat([branch(frames) for branch in self.branches], dim=1)
        spatial = self.readout(F.relu(self.fuse(features)).flatten(1))
        spatial = spatial + self.chamber(frames)
        return spatial.reshape(b, t, 2).mean(dim=1) + self.motion(video)


def build_model() -> nn.Module:
    model = _EchoQualityNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        ref = model.fuse.weight
        opts = {"device": ref.device, "dtype": ref.dtype}

        def grid(n):
            axis = torch.arange(n, **opts) - (n - 1) / 2.0
            return torch.meshgrid(axis, axis, indexing="ij")

        def normalized(a):
            return a / a.sum()

        def set_readout(layer, filters, threshold, gain):
            row = gain * filters.flatten()
            layer.weight[0].copy_(row)
            layer.weight[1].copy_(-row)
            layer.bias[0] = -gain * threshold
            layer.bias[1] = gain * threshold

        yy, xx = grid(9)
        r2 = xx.square() + yy.square()
        local = normalized(torch.exp(-r2 / (2.0 * 1.8**2)))

        for branch in model.branches:
            bank, mix = branch.bank, branch.mix
            mix.weight.zero_()
            mix.bias.zero_()

            for k in range(4):
                theta = k * math.pi / 4.0
                u = xx * math.cos(theta) + yy * math.sin(theta)
                v = -xx * math.sin(theta) + yy * math.cos(theta)
                q = u / 1.25
                envelope = torch.exp(-0.5 * (q.square() + (v / 2.2).square()))
                for j, raw in enumerate((q * envelope, (1.0 - q.square()) * envelope)):
                    kernel = normalized(raw.clamp_min(0)) - normalized((-raw).clamp_min(0))
                    i = 4 * k + 2 * j
                    for idx, sign in ((i, 1.0), (i + 1, -1.0)):
                        bank.weight[idx, 0].copy_(sign * kernel - 0.035 * local)
                        bank.bias[idx] = -0.014
                        gain = (0.60 if j == 0 else 0.40) / 4.0
                        mix.weight[0:2, idx, 0, 0] = gain

            bank.weight[16, 0].copy_(local)
            bank.bias[16] = -0.62
            mix.weight[2, 16, 0, 0] = 1.0
            mix.bias[1] = -0.14

        fuse = model.fuse
        fuse.weight.zero_()
        fuse.bias.zero_()
        for s, gain in enumerate((0.32, 0.42, 0.26)):
            fuse.weight[0:2, 3 * s, 0, 0] = gain
            fuse.weight[0:2, 3 * s + 1, 0, 0] = -gain
            fuse.weight[2, 3 * s + 2, 0, 0] = gain
        fuse.bias[1] = -0.045

        y, x = grid(4)
        dist = x.square() + y.square()
        region = normalized(0.45 + torch.exp(-0.65 * dist))
        interior = normalized(0.20 + torch.exp(-0.70 * dist))
        set_readout(
            model.readout,
            torch.stack((region, -region, -0.22 * region)),
            threshold=0.020, gain=48.0,
        )

        chamber = model.chamber
        cy, cx = grid(17)
        chamber.bank.bias.zero_()
        chamber.mix.weight.zero_()
        chamber.mix.bias.zero_()
        chamber_maps = []
        for s, radius in enumerate((2.5, 4.5)):
            for k in range(4):
                i = 4 * s + k
                theta = k * math.pi / 4.0
                u = cx * math.cos(theta) + cy * math.sin(theta)
                v = -cx * math.sin(theta) + cy * math.cos(theta)

                def patch(offset, width, length):
                    sq = ((u - offset) / width).square() + (v / length).square()
                    return normalized(torch.exp(-0.5 * sq))

                center = patch(0.0, 0.78, 1.10)
                left = patch(-radius, 0.80, 1.35)
                right = patch(radius, 0.80, 1.35)
                chamber.bank.weight[3 * i, 0].copy_(
                    0.5 * (left + right) - 1.20 * center
                )
                chamber.bank.bias[3 * i] = -0.010
                chamber.bank.weight[3 * i + 1, 0].copy_(left - right)
                chamber.bank.weight[3 * i + 2, 0].copy_(right - left)

                chamber.mix.weight[2 * i:2 * i + 2, 0, 0, 0] = 1.0
                chamber.mix.weight[2 * i:2 * i + 2, 1:, 0, 0] = -0.5
                chamber.mix.bias[2 * i + 1] = -0.16
                chamber_maps.extend((interior / 8.0, -interior / 8.0))

        # Bias-only revision: 0.50 * (0.020 - 0.008) = 0.006
        # less combined evidence required for class 0.
        set_readout(
            chamber.readout, torch.stack(chamber_maps),
            threshold=0.008, gain=48.0 * 0.50,
        )

        motion = model.motion
        narrow = normalized(torch.exp(-r2 / (2.0 * 0.9**2)))
        wide = normalized(torch.exp(-r2 / (2.0 * 2.7**2)))
        motion.spatial.weight[0, 0, 0].copy_(narrow - 0.55 * wide)
        motion.temporal.weight.zero_()
        motion_maps = []
        for j, (early, late, gain) in enumerate(((1, 2, 0.40), (0, 3, 0.60))):
            for k, (sign, bias, coefficient) in enumerate((
                (1.0, -0.003, 1.0),
                (-1.0, -0.003, 1.0),
                (1.0, -0.093, -1.0),
                (-1.0, -0.093, -1.0),
            )):
                idx = 4 * j + k
                motion.temporal.weight[idx, 0, early, 0, 0] = -sign
                motion.temporal.weight[idx, 0, late, 0, 0] = sign
                motion.temporal.bias[idx] = bias
                motion_maps.append(gain * coefficient * interior)

        set_readout(
            motion.readout, torch.stack(motion_maps),
            threshold=0.009, gain=48.0 * 0.30,
        )
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `quality`: balanced accuracy 0.656 (chance 0.500), accuracy 0.656
AUROC of your `bad` probability: 0.729 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.512                          57
bad              0.800                         103
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      41            39
bad                       16            64
```

</details>

<details><summary>Code written: model.py</summary>

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ScaleBranch(nn.Module):
    def __init__(self, scale: int):
        super().__init__()
        self.down = nn.AvgPool2d(scale, scale) if scale > 1 else nn.Identity()
        self.bank = nn.Conv2d(
            1, 17, 9, stride=2, padding=4, padding_mode="replicate"
        )
        self.mix = nn.Conv2d(17, 3, 1)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))

    def forward(self, x):
        x = F.relu(self.bank(self.down(x)))
        return self.pool(F.relu(self.mix(x)))


class _ChamberBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.AvgPool2d(4, 4)
        self.bank = nn.Conv2d(1, 24, 17, padding=8, padding_mode="replicate")
        self.mix = nn.Conv2d(24, 16, 1, groups=8)
        self.nearby = nn.MaxPool2d(3, stride=2, padding=1)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.readout = nn.Linear(16 * 4 * 4, 2)

    def forward(self, x):
        x = F.relu(self.bank(self.down(x)))
        x = self.nearby(F.relu(self.mix(x)))
        return self.readout(self.pool(x).flatten(1))


class _TemporalBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.AvgPool3d((1, 2, 2))
        self.spatial = nn.Conv3d(
            1, 1, (1, 9, 9), padding=(0, 4, 4),
            padding_mode="replicate", bias=False
        )
        self.temporal = nn.Conv3d(1, 8, (4, 1, 1))
        self.pool = nn.AdaptiveAvgPool3d((1, 4, 4))
        self.readout = nn.Linear(8 * 4 * 4, 2)

    def forward(self, x):
        x = self.spatial(self.down(x))
        return self.readout(self.pool(F.relu(self.temporal(x))).flatten(1))


class _EchoQualityNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.AvgPool3d((2, 2, 2), stride=(2, 2, 2))
        self.branches = nn.ModuleList([_ScaleBranch(s) for s in (1, 2, 4)])
        self.fuse = nn.Conv2d(9, 3, 1)
        self.readout = nn.Linear(3 * 4 * 4, 2)
        self.chamber = _ChamberBranch()
        self.motion = _TemporalBranch()

    def forward(self, x):
        video = self.stem(x.unsqueeze(1))
        b, _, t, h, w = video.shape
        frames = video.reshape(b * t, 1, h, w)

        features = torch.cat([branch(frames) for branch in self.branches], dim=1)
        spatial = self.readout(F.relu(self.fuse(features)).flatten(1))
        spatial = spatial + self.chamber(frames)
        return spatial.reshape(b, t, 2).mean(dim=1) + self.motion(video)


def build_model() -> nn.Module:
    model = _EchoQualityNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        ref = model.fuse.weight
        opts = {"device": ref.device, "dtype": ref.dtype}

        def grid(n):
            axis = torch.arange(n, **opts) - (n - 1) / 2.0
            return torch.meshgrid(axis, axis, indexing="ij")

        def normalized(a):
            return a / a.sum()

        def set_readout(layer, filters, threshold, gain):
            row = gain * filters.flatten()
            layer.weight[0].copy_(row)
            layer.weight[1].copy_(-row)
            layer.bias[0] = -gain * threshold
            layer.bias[1] = gain * threshold

        yy, xx = grid(9)
        r2 = xx.square() + yy.square()
        local = normalized(torch.exp(-r2 / (2.0 * 1.8**2)))

        for branch in model.branches:
            bank, mix = branch.bank, branch.mix
            mix.weight.zero_()
            mix.bias.zero_()

            for k in range(4):
                theta = k * math.pi / 4.0
                u = xx * math.cos(theta) + yy * math.sin(theta)
                v = -xx * math.sin(theta) + yy * math.cos(theta)
                q = u / 1.25
                envelope = torch.exp(-0.5 * (q.square() + (v / 2.2).square()))
                for j, raw in enumerate((q * envelope, (1.0 - q.square()) * envelope)):
                    kernel = normalized(raw.clamp_min(0)) - normalized((-raw).clamp_min(0))
                    i = 4 * k + 2 * j
                    for idx, sign in ((i, 1.0), (i + 1, -1.0)):
                        bank.weight[idx, 0].copy_(sign * kernel - 0.035 * local)
                        bank.bias[idx] = -0.014
                        gain = (0.60 if j == 0 else 0.40) / 4.0
                        mix.weight[0:2, idx, 0, 0] = gain

            bank.weight[16, 0].copy_(local)
            bank.bias[16] = -0.62
            mix.weight[2, 16, 0, 0] = 1.0
            mix.bias[1] = -0.14

        fuse = model.fuse
        fuse.weight.zero_()
        fuse.bias.zero_()
        for s, gain in enumerate((0.32, 0.42, 0.26)):
            fuse.weight[0:2, 3 * s, 0, 0] = gain
            fuse.weight[0:2, 3 * s + 1, 0, 0] = -gain
            fuse.weight[2, 3 * s + 2, 0, 0] = gain
        fuse.bias[1] = -0.045

        y, x = grid(4)
        dist = x.square() + y.square()
        region = normalized(0.45 + torch.exp(-0.65 * dist))
        interior = normalized(0.20 + torch.exp(-0.70 * dist))
        set_readout(
            model.readout,
            torch.stack((region, -region, -0.22 * region)),
            threshold=0.020, gain=48.0,
        )

        chamber = model.chamber
        cy, cx = grid(17)
        chamber.bank.bias.zero_()
        chamber.mix.weight.zero_()
        chamber.mix.bias.zero_()
        chamber_maps = []
        for s, radius in enumerate((2.5, 4.5)):
            for k in range(4):
                i = 4 * s + k
                theta = k * math.pi / 4.0
                u = cx * math.cos(theta) + cy * math.sin(theta)
                v = -cx * math.sin(theta) + cy * math.cos(theta)

                def patch(offset, width, length):
                    sq = ((u - offset) / width).square() + (v / length).square()
                    return normalized(torch.exp(-0.5 * sq))

                center = patch(0.0, 0.78, 1.10)
                left = patch(-radius, 0.80, 1.35)
                right = patch(radius, 0.80, 1.35)
                chamber.bank.weight[3 * i, 0].copy_(
                    0.5 * (left + right) - 1.20 * center
                )
                chamber.bank.bias[3 * i] = -0.010
                chamber.bank.weight[3 * i + 1, 0].copy_(left - right)
                chamber.bank.weight[3 * i + 2, 0].copy_(right - left)

                chamber.mix.weight[2 * i:2 * i + 2, 0, 0, 0] = 1.0
                chamber.mix.weight[2 * i:2 * i + 2, 1:, 0, 0] = -0.5
                chamber.mix.bias[2 * i + 1] = -0.16
                chamber_maps.extend((interior / 8.0, -interior / 8.0))

        # Bias-only revision: 0.50 * (0.020 - 0.008) = 0.006
        # less combined evidence required for class 0.
        set_readout(
            chamber.readout, torch.stack(chamber_maps),
            threshold=0.008, gain=48.0 * 0.50,
        )

        motion = model.motion
        narrow = normalized(torch.exp(-r2 / (2.0 * 0.9**2)))
        wide = normalized(torch.exp(-r2 / (2.0 * 2.7**2)))
        motion.spatial.weight[0, 0, 0].copy_(narrow - 0.55 * wide)
        motion.temporal.weight.zero_()
        motion_maps = []
        for j, (early, late, gain) in enumerate(((1, 2, 0.40), (0, 3, 0.60))):
            for k, (sign, bias, coefficient) in enumerate((
                (1.0, -0.003, 1.0),
                (-1.0, -0.003, 1.0),
                (1.0, -0.093, -1.0),
                (-1.0, -0.093, -1.0),
            )):
                idx = 4 * j + k
                motion.temporal.weight[idx, 0, early, 0, 0] = -sign
                motion.temporal.weight[idx, 0, late, 0, 0] = sign
                motion.temporal.bias[idx] = bias
                motion_maps.append(gain * coefficient * interior)

        set_readout(
            motion.readout, torch.stack(motion_maps),
            threshold=0.009, gain=48.0 * 0.30,
        )
```

</details>

## Round 5

<details><summary>Prompt</summary>

Results of round 4 (you have 1 more revision(s) after this one).

We ran the network from your last reply on 160 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `quality`: balanced accuracy 0.656 (chance 0.500), accuracy 0.656
AUROC of your `bad` probability: 0.729 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.512                          57
bad              0.800                         103
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      41            39
bad                       16            64

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

Round 4 still classified 39 of 80 good clips as bad. This revision lowers the threshold on the existing evidence and adds a complementary feature: elongated bright walls bordered by darker regions. The new feature’s effect on ranking needs validation.

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ScaleBranch(nn.Module):
    def __init__(self, scale: int):
        super().__init__()
        self.down = nn.AvgPool2d(scale, scale) if scale > 1 else nn.Identity()
        self.bank = nn.Conv2d(
            1, 17, 9, stride=2, padding=4, padding_mode="replicate"
        )
        self.mix = nn.Conv2d(17, 3, 1)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))

    def forward(self, x):
        x = F.relu(self.bank(self.down(x)))
        return self.pool(F.relu(self.mix(x)))


class _AnatomyBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.AvgPool2d(4, 4)
        # Sixteen groups: two polarities, two scales, four orientations.
        self.bank = nn.Conv2d(1, 48, 17, padding=8, padding_mode="replicate")
        self.mix = nn.Conv2d(48, 32, 1, groups=16)
        self.nearby = nn.MaxPool2d(3, stride=2, padding=1)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.readout = nn.Linear(32 * 4 * 4, 2, bias=False)

    def forward(self, x):
        x = F.relu(self.bank(self.down(x)))
        x = self.nearby(F.relu(self.mix(x)))
        return self.readout(self.pool(x).flatten(1))


class _TemporalBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.AvgPool3d((1, 2, 2))
        self.spatial = nn.Conv3d(
            1, 1, (1, 9, 9), padding=(0, 4, 4),
            padding_mode="replicate", bias=False
        )
        self.temporal = nn.Conv3d(1, 8, (4, 1, 1))
        self.pool = nn.AdaptiveAvgPool3d((1, 4, 4))
        self.readout = nn.Linear(8 * 4 * 4, 2, bias=False)

    def forward(self, x):
        x = self.spatial(self.down(x))
        return self.readout(self.pool(F.relu(self.temporal(x))).flatten(1))


class _EchoQualityNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.AvgPool3d((2, 2, 2), stride=(2, 2, 2))
        self.branches = nn.ModuleList([_ScaleBranch(s) for s in (1, 2, 4)])
        self.fuse = nn.Conv2d(9, 3, 1)
        self.readout = nn.Linear(3 * 4 * 4, 2)
        self.anatomy = _AnatomyBranch()
        self.motion = _TemporalBranch()

    def forward(self, x):
        video = self.stem(x.unsqueeze(1))
        b, _, t, h, w = video.shape
        frames = video.reshape(b * t, 1, h, w)
        scales = torch.cat([branch(frames) for branch in self.branches], dim=1)
        spatial = self.readout(F.relu(self.fuse(scales)).flatten(1))
        spatial = spatial + self.anatomy(frames)
        return spatial.reshape(b, t, 2).mean(dim=1) + self.motion(video)


def build_model() -> nn.Module:
    model = _EchoQualityNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        ref = model.fuse.weight
        opts = {"dtype": ref.dtype, "device": ref.device}

        def grid(n):
            a = torch.arange(n, **opts) - (n - 1) / 2.0
            return torch.meshgrid(a, a, indexing="ij")

        def normalized(a):
            return a / a.sum()

        def set_rows(layer, maps):
            row = 48.0 * torch.stack(maps).flatten()
            layer.weight[0].copy_(row)
            layer.weight[1].copy_(-row)

        yy, xx = grid(9)
        r2 = xx.square() + yy.square()
        local = normalized(torch.exp(-r2 / (2.0 * 1.8**2)))

        for branch in model.branches:
            bank, mix = branch.bank, branch.mix
            mix.weight.zero_()
            mix.bias.zero_()
            for k in range(4):
                theta = k * math.pi / 4.0
                u = xx * math.cos(theta) + yy * math.sin(theta)
                v = -xx * math.sin(theta) + yy * math.cos(theta)
                q = u / 1.25
                envelope = torch.exp(-0.5 * (q.square() + (v / 2.2).square()))
                for j, raw in enumerate((q * envelope, (1.0 - q.square()) * envelope)):
                    kernel = normalized(raw.clamp_min(0)) - normalized((-raw).clamp_min(0))
                    i = 4 * k + 2 * j
                    for idx, sign in ((i, 1.0), (i + 1, -1.0)):
                        bank.weight[idx, 0].copy_(sign * kernel - 0.035 * local)
                        bank.bias[idx] = -0.014
                        mix.weight[:2, idx, 0, 0] = (0.60 if j == 0 else 0.40) / 4.0

            bank.weight[16, 0].copy_(local)
            bank.bias[16] = -0.62
            mix.weight[2, 16, 0, 0] = 1.0
            mix.bias[1] = -0.14

        fuse = model.fuse
        fuse.weight.zero_()
        fuse.bias.zero_()
        for s, gain in enumerate((0.32, 0.42, 0.26)):
            fuse.weight[:2, 3 * s, 0, 0] = gain
            fuse.weight[:2, 3 * s + 1, 0, 0] = -gain
            fuse.weight[2, 3 * s + 2, 0, 0] = gain
        fuse.bias[1] = -0.045

        y, x = grid(4)
        dist = x.square() + y.square()
        region = normalized(0.45 + torch.exp(-0.65 * dist))
        interior = normalized(0.20 + torch.exp(-0.70 * dist))
        set_rows(model.readout, (region, -region, -0.22 * region))

        anatomy = model.anatomy
        cy, cx = grid(17)
        anatomy.bank.bias.zero_()
        anatomy.mix.weight.zero_()
        anatomy.mix.bias.zero_()
        anatomy_maps = []
        wall_gain = 0.45

        for bright in (False, True):
            for s, radius in enumerate((2.5, 4.5)):
                for k in range(4):
                    i = 8 * int(bright) + 4 * s + k
                    theta = k * math.pi / 4.0
                    u = cx * math.cos(theta) + cy * math.sin(theta)
                    v = -cx * math.sin(theta) + cy * math.cos(theta)

                    def patch(offset, width, length):
                        z = ((u - offset) / width).square() + (v / length).square()
                        return normalized(torch.exp(-0.5 * z))

                    if bright:
                        # Elongate the center along a putative wall. Compare
                        # it with two parallel patches on opposite sides.
                        length = 1.8 + 0.45 * s
                        center = patch(0.0, 0.65 + 0.20 * s, length)
                        left = patch(-radius, 0.85 + 0.15 * s, length)
                        right = patch(radius, 0.85 + 0.15 * s, length)
                        kernel = center - 0.60 * (left + right)
                        floor, asymmetry, cap = 0.015, 0.45, 0.18
                        gain = wall_gain
                    else:
                        center = patch(0.0, 0.78, 1.10)
                        left = patch(-radius, 0.80, 1.35)
                        right = patch(radius, 0.80, 1.35)
                        kernel = 0.5 * (left + right) - 1.20 * center
                        floor, asymmetry, cap = 0.010, 0.50, 0.16
                        gain = 0.50

                    anatomy.bank.weight[3 * i, 0].copy_(kernel)
                    anatomy.bank.bias[3 * i] = -floor
                    anatomy.bank.weight[3 * i + 1, 0].copy_(left - right)
                    anatomy.bank.weight[3 * i + 2, 0].copy_(right - left)

                    pair = slice(2 * i, 2 * i + 2)
                    anatomy.mix.weight[pair, 0, 0, 0] = 1.0
                    anatomy.mix.weight[pair, 1:, 0, 0] = -asymmetry
                    anatomy.mix.bias[2 * i + 1] = -cap
                    m = gain * interior / 8.0
                    anatomy_maps.extend((m, -m))

        set_rows(anatomy.readout, anatomy_maps)

        motion = model.motion
        narrow = normalized(torch.exp(-r2 / (2.0 * 0.9**2)))
        wide = normalized(torch.exp(-r2 / (2.0 * 2.7**2)))
        motion.spatial.weight[0, 0, 0].copy_(narrow - 0.55 * wide)
        motion.temporal.weight.zero_()
        motion_maps = []
        for j, (early, late, gain) in enumerate(((1, 2, 0.40), (0, 3, 0.60))):
            for k, (sign, bias, coefficient) in enumerate((
                (1.0, -0.003, 1.0),
                (-1.0, -0.003, 1.0),
                (1.0, -0.093, -1.0),
                (-1.0, -0.093, -1.0),
            )):
                idx = 4 * j + k
                motion.temporal.weight[idx, 0, early, 0, 0] = -sign
                motion.temporal.weight[idx, 0, late, 0, 0] = sign
                motion.temporal.bias[idx] = bias
                motion_maps.append(0.30 * gain * coefficient * interior)
        set_rows(motion.readout, motion_maps)

        # Collect all offsets into one bias. The old branches now need
        # 0.0235 rather than 0.0267 when the wall response is 0.014.
        threshold = 0.0235 + wall_gain * 0.014
        model.readout.bias[0] = -48.0 * threshold
        model.readout.bias[1] = 48.0 * threshold
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `quality`: balanced accuracy 0.656 (chance 0.500), accuracy 0.656
AUROC of your `bad` probability: 0.735 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.688                          85
bad              0.625                          75
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      55            25
bad                       30            50
```

</details>

<details><summary>Code written: model.py</summary>

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ScaleBranch(nn.Module):
    def __init__(self, scale: int):
        super().__init__()
        self.down = nn.AvgPool2d(scale, scale) if scale > 1 else nn.Identity()
        self.bank = nn.Conv2d(
            1, 17, 9, stride=2, padding=4, padding_mode="replicate"
        )
        self.mix = nn.Conv2d(17, 3, 1)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))

    def forward(self, x):
        x = F.relu(self.bank(self.down(x)))
        return self.pool(F.relu(self.mix(x)))


class _AnatomyBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.AvgPool2d(4, 4)
        # Sixteen groups: two polarities, two scales, four orientations.
        self.bank = nn.Conv2d(1, 48, 17, padding=8, padding_mode="replicate")
        self.mix = nn.Conv2d(48, 32, 1, groups=16)
        self.nearby = nn.MaxPool2d(3, stride=2, padding=1)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.readout = nn.Linear(32 * 4 * 4, 2, bias=False)

    def forward(self, x):
        x = F.relu(self.bank(self.down(x)))
        x = self.nearby(F.relu(self.mix(x)))
        return self.readout(self.pool(x).flatten(1))


class _TemporalBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.AvgPool3d((1, 2, 2))
        self.spatial = nn.Conv3d(
            1, 1, (1, 9, 9), padding=(0, 4, 4),
            padding_mode="replicate", bias=False
        )
        self.temporal = nn.Conv3d(1, 8, (4, 1, 1))
        self.pool = nn.AdaptiveAvgPool3d((1, 4, 4))
        self.readout = nn.Linear(8 * 4 * 4, 2, bias=False)

    def forward(self, x):
        x = self.spatial(self.down(x))
        return self.readout(self.pool(F.relu(self.temporal(x))).flatten(1))


class _EchoQualityNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.AvgPool3d((2, 2, 2), stride=(2, 2, 2))
        self.branches = nn.ModuleList([_ScaleBranch(s) for s in (1, 2, 4)])
        self.fuse = nn.Conv2d(9, 3, 1)
        self.readout = nn.Linear(3 * 4 * 4, 2)
        self.anatomy = _AnatomyBranch()
        self.motion = _TemporalBranch()

    def forward(self, x):
        video = self.stem(x.unsqueeze(1))
        b, _, t, h, w = video.shape
        frames = video.reshape(b * t, 1, h, w)
        scales = torch.cat([branch(frames) for branch in self.branches], dim=1)
        spatial = self.readout(F.relu(self.fuse(scales)).flatten(1))
        spatial = spatial + self.anatomy(frames)
        return spatial.reshape(b, t, 2).mean(dim=1) + self.motion(video)


def build_model() -> nn.Module:
    model = _EchoQualityNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        ref = model.fuse.weight
        opts = {"dtype": ref.dtype, "device": ref.device}

        def grid(n):
            a = torch.arange(n, **opts) - (n - 1) / 2.0
            return torch.meshgrid(a, a, indexing="ij")

        def normalized(a):
            return a / a.sum()

        def set_rows(layer, maps):
            row = 48.0 * torch.stack(maps).flatten()
            layer.weight[0].copy_(row)
            layer.weight[1].copy_(-row)

        yy, xx = grid(9)
        r2 = xx.square() + yy.square()
        local = normalized(torch.exp(-r2 / (2.0 * 1.8**2)))

        for branch in model.branches:
            bank, mix = branch.bank, branch.mix
            mix.weight.zero_()
            mix.bias.zero_()
            for k in range(4):
                theta = k * math.pi / 4.0
                u = xx * math.cos(theta) + yy * math.sin(theta)
                v = -xx * math.sin(theta) + yy * math.cos(theta)
                q = u / 1.25
                envelope = torch.exp(-0.5 * (q.square() + (v / 2.2).square()))
                for j, raw in enumerate((q * envelope, (1.0 - q.square()) * envelope)):
                    kernel = normalized(raw.clamp_min(0)) - normalized((-raw).clamp_min(0))
                    i = 4 * k + 2 * j
                    for idx, sign in ((i, 1.0), (i + 1, -1.0)):
                        bank.weight[idx, 0].copy_(sign * kernel - 0.035 * local)
                        bank.bias[idx] = -0.014
                        mix.weight[:2, idx, 0, 0] = (0.60 if j == 0 else 0.40) / 4.0

            bank.weight[16, 0].copy_(local)
            bank.bias[16] = -0.62
            mix.weight[2, 16, 0, 0] = 1.0
            mix.bias[1] = -0.14

        fuse = model.fuse
        fuse.weight.zero_()
        fuse.bias.zero_()
        for s, gain in enumerate((0.32, 0.42, 0.26)):
            fuse.weight[:2, 3 * s, 0, 0] = gain
            fuse.weight[:2, 3 * s + 1, 0, 0] = -gain
            fuse.weight[2, 3 * s + 2, 0, 0] = gain
        fuse.bias[1] = -0.045

        y, x = grid(4)
        dist = x.square() + y.square()
        region = normalized(0.45 + torch.exp(-0.65 * dist))
        interior = normalized(0.20 + torch.exp(-0.70 * dist))
        set_rows(model.readout, (region, -region, -0.22 * region))

        anatomy = model.anatomy
        cy, cx = grid(17)
        anatomy.bank.bias.zero_()
        anatomy.mix.weight.zero_()
        anatomy.mix.bias.zero_()
        anatomy_maps = []
        wall_gain = 0.45

        for bright in (False, True):
            for s, radius in enumerate((2.5, 4.5)):
                for k in range(4):
                    i = 8 * int(bright) + 4 * s + k
                    theta = k * math.pi / 4.0
                    u = cx * math.cos(theta) + cy * math.sin(theta)
                    v = -cx * math.sin(theta) + cy * math.cos(theta)

                    def patch(offset, width, length):
                        z = ((u - offset) / width).square() + (v / length).square()
                        return normalized(torch.exp(-0.5 * z))

                    if bright:
                        # Elongate the center along a putative wall. Compare
                        # it with two parallel patches on opposite sides.
                        length = 1.8 + 0.45 * s
                        center = patch(0.0, 0.65 + 0.20 * s, length)
                        left = patch(-radius, 0.85 + 0.15 * s, length)
                        right = patch(radius, 0.85 + 0.15 * s, length)
                        kernel = center - 0.60 * (left + right)
                        floor, asymmetry, cap = 0.015, 0.45, 0.18
                        gain = wall_gain
                    else:
                        center = patch(0.0, 0.78, 1.10)
                        left = patch(-radius, 0.80, 1.35)
                        right = patch(radius, 0.80, 1.35)
                        kernel = 0.5 * (left + right) - 1.20 * center
                        floor, asymmetry, cap = 0.010, 0.50, 0.16
                        gain = 0.50

                    anatomy.bank.weight[3 * i, 0].copy_(kernel)
                    anatomy.bank.bias[3 * i] = -floor
                    anatomy.bank.weight[3 * i + 1, 0].copy_(left - right)
                    anatomy.bank.weight[3 * i + 2, 0].copy_(right - left)

                    pair = slice(2 * i, 2 * i + 2)
                    anatomy.mix.weight[pair, 0, 0, 0] = 1.0
                    anatomy.mix.weight[pair, 1:, 0, 0] = -asymmetry
                    anatomy.mix.bias[2 * i + 1] = -cap
                    m = gain * interior / 8.0
                    anatomy_maps.extend((m, -m))

        set_rows(anatomy.readout, anatomy_maps)

        motion = model.motion
        narrow = normalized(torch.exp(-r2 / (2.0 * 0.9**2)))
        wide = normalized(torch.exp(-r2 / (2.0 * 2.7**2)))
        motion.spatial.weight[0, 0, 0].copy_(narrow - 0.55 * wide)
        motion.temporal.weight.zero_()
        motion_maps = []
        for j, (early, late, gain) in enumerate(((1, 2, 0.40), (0, 3, 0.60))):
            for k, (sign, bias, coefficient) in enumerate((
                (1.0, -0.003, 1.0),
                (-1.0, -0.003, 1.0),
                (1.0, -0.093, -1.0),
                (-1.0, -0.093, -1.0),
            )):
                idx = 4 * j + k
                motion.temporal.weight[idx, 0, early, 0, 0] = -sign
                motion.temporal.weight[idx, 0, late, 0, 0] = sign
                motion.temporal.bias[idx] = bias
                motion_maps.append(0.30 * gain * coefficient * interior)
        set_rows(motion.readout, motion_maps)

        # Collect all offsets into one bias. The old branches now need
        # 0.0235 rather than 0.0267 when the wall response is 0.014.
        threshold = 0.0235 + wall_gain * 0.014
        model.readout.bias[0] = -48.0 * threshold
        model.readout.bias[1] = 48.0 * threshold
```

</details>
