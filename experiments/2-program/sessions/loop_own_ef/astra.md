# Programming · loop_own_ef · GPT-6.2-astra

|  |  |
|---|---|
| Experiment | loop_own_ef |
| Arm / run | astra_20261126T060107Z_378e33 |
| Writer | GPT-6.2-astra |
| Task | ef |

## Test AUROC by round

The round marked * had the best validation AUROC.

| Test set | Round | AUROC |
|---|---|---|
| ef_echonet | 0 | 0.73 |
| ef_echonet | 0 | 0.51 |
| ef_echonet | 1 | 0.73 |
| ef_echonet | 2 | 0.74 |
| ef_echonet | 3 | 0.76 |
| ef_echonet | 4 | 0.78 |
| ef_echonet | 5 * | 0.78 |

<details><summary>System prompt</summary>

Answer the user's request with brief reasoning followed by a single self-contained Python code block.


</details>

## Round 0

<details><summary>Prompt</summary>

Write a PyTorch neural network and all of its weights from scratch for echocardiography left ventricular ejection fraction (LVEF) classification.

TASK.
Classify left ventricular ejection fraction (LVEF) from each B-mode echocardiography clip into one of these 2 classes:
  0: normal_ef (LVEF >= 50%)
  1: reduced_ef (LVEF < 50%)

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

The network encodes an approximate cue for apical-view clips: how much the dark LV cavity shrinks between its largest and smallest observed phases. Its weights are deterministic, but without labeled evaluation, its logits are not validated LVEF estimates or suitable for clinical decisions.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class _EFNet(nn.Module):
    def __init__(self):
        super().__init__()
        n = 28 * 28
        self.pool = nn.AvgPool2d(kernel_size=8, stride=8)
        self.embedding = nn.Linear(n, n)
        self.spatial = nn.Conv2d(1, 1, kernel_size=3, padding=1)
        self.frame_readout = nn.Linear(n, 2, bias=False)
        self.clip_readout = nn.Linear(2, 2, bias=False)

    def forward(self, x):
        b = x.shape[0]
        h = self.pool(x.reshape(-1, 1, 224, 224)).flatten(1)
        h = torch.sigmoid(self.embedding(h)).reshape(-1, 1, 28, 28)
        h = F.relu(self.spatial(h)).flatten(1)
        h = self.frame_readout(h).reshape(b, 16, 2).transpose(1, 2)
        h = F.max_pool1d(h, kernel_size=16).squeeze(-1)
        return self.clip_readout(h)


def build_model() -> nn.Module:
    model = _EFNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        w = model.embedding.weight
        q = (torch.arange(28, device=w.device, dtype=w.dtype) + 0.5) / 28
        y, x = torch.meshgrid(q, q, indexing="ij")

        # Each embedding neuron compares one patch with a shared mid-sector
        # brightness reference, rather than using an absolute black level.
        ref = torch.exp(-0.5 * (
            ((x - 0.50) / 0.19).square() + ((y - 0.52) / 0.22).square()
        )).flatten()
        ref = ref / ref.sum()
        w.copy_((40.0 * 0.72 * ref).unsqueeze(0).expand_as(w))
        w.diagonal().sub_(40.0)
        model.embedding.bias.fill_(40.0 * 0.008)

        # Favor spatially coherent activation over isolated dark patches.
        k = w.new_tensor([1.0, 2.0, 1.0])
        model.spatial.weight.copy_((torch.outer(k, k) / 16).view(1, 1, 3, 3))
        model.spatial.bias.fill_(-0.30)

        # A soft apical-view location prior. Opposite readout signs let the
        # temporal max-pool retain both extrema of the same cavity proxy.
        center_x = 0.50 + 0.06 * (y - 0.43)
        rx = 0.155 * (1.0 + 0.65 * (y - 0.43))
        region = torch.exp(-0.5 * (
            ((x - center_x) / rx).pow(4) + ((y - 0.43) / 0.245).pow(4)
        )).flatten()
        region = region / region.sum()
        model.frame_readout.weight.copy_(torch.stack((region, -region)))

        # Illustrative geometry prior: V proportional to projected area^1.75.
        # At EF = 50%, this implies A_min / A_max = 0.5^(1/1.75).
        # Pooled features are [A_max, -A_min]; a larger fractional decrease
        # therefore favors output 0 (normal_ef).
        ratio = math.pow(0.5, 1.0 / 1.75)
        normal = w.new_tensor([ratio, 1.0]) * 8.0
        model.clip_readout.weight.copy_(torch.stack((normal, -normal)))
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `ef`: balanced accuracy 0.567 (chance 0.500), accuracy 0.567
AUROC of your `reduced_ef` probability: 0.720 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
normal_ef        0.213                          44
reduced_ef       0.920                         256
Confusion matrix (rows: true class, columns: your prediction):
                   normal_ef    reduced_ef
normal_ef                 32           118
reduced_ef                12           138
```

</details>

<details><summary>Code written: model.py</summary>

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class _EFNet(nn.Module):
    def __init__(self):
        super().__init__()
        n = 28 * 28
        self.pool = nn.AvgPool2d(kernel_size=8, stride=8)
        self.embedding = nn.Linear(n, n)
        self.spatial = nn.Conv2d(1, 1, kernel_size=3, padding=1)
        self.frame_readout = nn.Linear(n, 2, bias=False)
        self.clip_readout = nn.Linear(2, 2, bias=False)

    def forward(self, x):
        b = x.shape[0]
        h = self.pool(x.reshape(-1, 1, 224, 224)).flatten(1)
        h = torch.sigmoid(self.embedding(h)).reshape(-1, 1, 28, 28)
        h = F.relu(self.spatial(h)).flatten(1)
        h = self.frame_readout(h).reshape(b, 16, 2).transpose(1, 2)
        h = F.max_pool1d(h, kernel_size=16).squeeze(-1)
        return self.clip_readout(h)


def build_model() -> nn.Module:
    model = _EFNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        w = model.embedding.weight
        q = (torch.arange(28, device=w.device, dtype=w.dtype) + 0.5) / 28
        y, x = torch.meshgrid(q, q, indexing="ij")

        # Each embedding neuron compares one patch with a shared mid-sector
        # brightness reference, rather than using an absolute black level.
        ref = torch.exp(-0.5 * (
            ((x - 0.50) / 0.19).square() + ((y - 0.52) / 0.22).square()
        )).flatten()
        ref = ref / ref.sum()
        w.copy_((40.0 * 0.72 * ref).unsqueeze(0).expand_as(w))
        w.diagonal().sub_(40.0)
        model.embedding.bias.fill_(40.0 * 0.008)

        # Favor spatially coherent activation over isolated dark patches.
        k = w.new_tensor([1.0, 2.0, 1.0])
        model.spatial.weight.copy_((torch.outer(k, k) / 16).view(1, 1, 3, 3))
        model.spatial.bias.fill_(-0.30)

        # A soft apical-view location prior. Opposite readout signs let the
        # temporal max-pool retain both extrema of the same cavity proxy.
        center_x = 0.50 + 0.06 * (y - 0.43)
        rx = 0.155 * (1.0 + 0.65 * (y - 0.43))
        region = torch.exp(-0.5 * (
            ((x - center_x) / rx).pow(4) + ((y - 0.43) / 0.245).pow(4)
        )).flatten()
        region = region / region.sum()
        model.frame_readout.weight.copy_(torch.stack((region, -region)))

        # Illustrative geometry prior: V proportional to projected area^1.75.
        # At EF = 50%, this implies A_min / A_max = 0.5^(1/1.75).
        # Pooled features are [A_max, -A_min]; a larger fractional decrease
        # therefore favors output 0 (normal_ef).
        ratio = math.pow(0.5, 1.0 / 1.75)
        normal = w.new_tensor([ratio, 1.0]) * 8.0
        model.clip_readout.weight.copy_(torch.stack((normal, -normal)))
```

</details>

## Round 1

<details><summary>Prompt</summary>

Results of round 0 (you have 5 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `ef`: balanced accuracy 0.567 (chance 0.500), accuracy 0.567
AUROC of your `reduced_ef` probability: 0.720 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
normal_ef        0.213                          44
reduced_ef       0.920                         256
Confusion matrix (rows: true class, columns: your prediction):
                   normal_ef    reduced_ef
normal_ef                 32           118
reduced_ef                12           138

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

The AUROC of 0.720 suggests the clip scores contain useful ranking information, but the decision boundary favored `reduced_ef`. This revision changes only the output bias: it predicts `normal_ef` when the original cavity-proxy margin exceeds −0.034 rather than zero. That preserves the ranking while testing a less skewed operating point.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class _EFNet(nn.Module):
    def __init__(self):
        super().__init__()
        n = 28 * 28
        self.pool = nn.AvgPool2d(kernel_size=8, stride=8)
        self.embedding = nn.Linear(n, n)
        self.spatial = nn.Conv2d(1, 1, kernel_size=3, padding=1)
        self.frame_readout = nn.Linear(n, 2, bias=False)
        self.clip_readout = nn.Linear(2, 2, bias=True)

    def forward(self, x):
        b = x.shape[0]
        h = self.pool(x.reshape(-1, 1, 224, 224)).flatten(1)
        h = torch.sigmoid(self.embedding(h)).reshape(-1, 1, 28, 28)
        h = F.relu(self.spatial(h)).flatten(1)
        h = self.frame_readout(h).reshape(b, 16, 2).transpose(1, 2)
        h = F.max_pool1d(h, kernel_size=16).squeeze(-1)
        return self.clip_readout(h)


def build_model() -> nn.Module:
    model = _EFNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        w = model.embedding.weight
        q = (torch.arange(28, device=w.device, dtype=w.dtype) + 0.5) / 28
        y, x = torch.meshgrid(q, q, indexing="ij")

        ref = torch.exp(-0.5 * (
            ((x - 0.50) / 0.19).square() + ((y - 0.52) / 0.22).square()
        )).flatten()
        ref = ref / ref.sum()
        w.copy_((40.0 * 0.72 * ref).unsqueeze(0).expand_as(w))
        w.diagonal().sub_(40.0)
        model.embedding.bias.fill_(40.0 * 0.008)

        k = w.new_tensor([1.0, 2.0, 1.0])
        model.spatial.weight.copy_((torch.outer(k, k) / 16).view(1, 1, 3, 3))
        model.spatial.bias.fill_(-0.30)

        center_x = 0.50 + 0.06 * (y - 0.43)
        rx = 0.155 * (1.0 + 0.65 * (y - 0.43))
        region = torch.exp(-0.5 * (
            ((x - center_x) / rx).pow(4) + ((y - 0.43) / 0.245).pow(4)
        )).flatten()
        region = region / region.sum()
        model.frame_readout.weight.copy_(torch.stack((region, -region)))

        # Pooled features: [largest frame response, -smallest frame response].
        ratio = math.pow(0.5, 1.0 / 1.75)
        scale = 8.0
        normal = scale * w.new_tensor([ratio, 1.0])
        model.clip_readout.weight.copy_(torch.stack((normal, -normal)))

        # Shift the operating point without changing pairwise clip ordering.
        offset = 0.034
        model.clip_readout.bias.copy_(scale * w.new_tensor([offset, -offset]))
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `ef`: balanced accuracy 0.660 (chance 0.500), accuracy 0.660
AUROC of your `reduced_ef` probability: 0.720 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
normal_ef        0.680                         156
reduced_ef       0.640                         144
Confusion matrix (rows: true class, columns: your prediction):
                   normal_ef    reduced_ef
normal_ef                102            48
reduced_ef                54            96
```

</details>

<details><summary>Code written: model.py</summary>

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class _EFNet(nn.Module):
    def __init__(self):
        super().__init__()
        n = 28 * 28
        self.pool = nn.AvgPool2d(kernel_size=8, stride=8)
        self.embedding = nn.Linear(n, n)
        self.spatial = nn.Conv2d(1, 1, kernel_size=3, padding=1)
        self.frame_readout = nn.Linear(n, 2, bias=False)
        self.clip_readout = nn.Linear(2, 2, bias=True)

    def forward(self, x):
        b = x.shape[0]
        h = self.pool(x.reshape(-1, 1, 224, 224)).flatten(1)
        h = torch.sigmoid(self.embedding(h)).reshape(-1, 1, 28, 28)
        h = F.relu(self.spatial(h)).flatten(1)
        h = self.frame_readout(h).reshape(b, 16, 2).transpose(1, 2)
        h = F.max_pool1d(h, kernel_size=16).squeeze(-1)
        return self.clip_readout(h)


def build_model() -> nn.Module:
    model = _EFNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        w = model.embedding.weight
        q = (torch.arange(28, device=w.device, dtype=w.dtype) + 0.5) / 28
        y, x = torch.meshgrid(q, q, indexing="ij")

        ref = torch.exp(-0.5 * (
            ((x - 0.50) / 0.19).square() + ((y - 0.52) / 0.22).square()
        )).flatten()
        ref = ref / ref.sum()
        w.copy_((40.0 * 0.72 * ref).unsqueeze(0).expand_as(w))
        w.diagonal().sub_(40.0)
        model.embedding.bias.fill_(40.0 * 0.008)

        k = w.new_tensor([1.0, 2.0, 1.0])
        model.spatial.weight.copy_((torch.outer(k, k) / 16).view(1, 1, 3, 3))
        model.spatial.bias.fill_(-0.30)

        center_x = 0.50 + 0.06 * (y - 0.43)
        rx = 0.155 * (1.0 + 0.65 * (y - 0.43))
        region = torch.exp(-0.5 * (
            ((x - center_x) / rx).pow(4) + ((y - 0.43) / 0.245).pow(4)
        )).flatten()
        region = region / region.sum()
        model.frame_readout.weight.copy_(torch.stack((region, -region)))

        # Pooled features: [largest frame response, -smallest frame response].
        ratio = math.pow(0.5, 1.0 / 1.75)
        scale = 8.0
        normal = scale * w.new_tensor([ratio, 1.0])
        model.clip_readout.weight.copy_(torch.stack((normal, -normal)))

        # Shift the operating point without changing pairwise clip ordering.
        offset = 0.034
        model.clip_readout.bias.copy_(scale * w.new_tensor([offset, -offset]))
```

</details>

## Round 2

<details><summary>Prompt</summary>

Results of round 1 (you have 4 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `ef`: balanced accuracy 0.660 (chance 0.500), accuracy 0.660
AUROC of your `reduced_ef` probability: 0.720 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
normal_ef        0.680                         156
reduced_ef       0.640                         144
Confusion matrix (rows: true class, columns: your prediction):
                   normal_ef    reduced_ef
normal_ef                102            48
reduced_ef                54            96

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

The previous bias adjustment improved class balance but left the ranking unchanged. This revision retains that calibrated score as its main signal and adds regional motion measurements: wall motion can change a local response even when changes elsewhere cancel it in the whole-cavity average.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class _EFNet(nn.Module):
    def __init__(self):
        super().__init__()
        n = 28 * 28
        self.pool = nn.AvgPool2d(8, stride=8)
        self.embedding = nn.Linear(n, 2 * n)
        self.spatial = nn.Conv2d(
            2, 2, kernel_size=3, padding=1, groups=2
        )
        # Two whole-cavity regions and twenty smaller wall-motion regions.
        self.frame_readout = nn.Linear(2 * n, 2 * 22, bias=False)
        self.clip_readout = nn.Linear(2 * 22, 2)

    def forward(self, x):
        b = x.shape[0]
        h = self.pool(x.reshape(-1, 1, 224, 224)).flatten(1)
        h = torch.sigmoid(self.embedding(h)).reshape(-1, 2, 28, 28)
        h = F.relu(self.spatial(h)).flatten(1)
        h = self.frame_readout(h).reshape(b, 16, 44).transpose(1, 2)
        h = F.max_pool1d(h, kernel_size=16).squeeze(-1)
        return self.clip_readout(h)


def build_model() -> nn.Module:
    model = _EFNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        w = model.embedding.weight
        n = 28 * 28
        q = (torch.arange(28, device=w.device, dtype=w.dtype) + 0.5) / 28
        y, x = torch.meshgrid(q, q, indexing="ij")

        ref = torch.exp(-0.5 * (
            ((x - 0.50) / 0.19).square() +
            ((y - 0.52) / 0.22).square()
        )).flatten()
        ref = ref / ref.sum()

        # Channel 0 retains the original dark-cavity response. Channel 1
        # uses a softer transition that also responds in intermediate tissue.
        for c, (gain, relative, bias) in enumerate((
            (40.0, 0.72, 0.008),
            (24.0, 1.04, 0.004),
        )):
            block = w[c * n:(c + 1) * n]
            block.copy_((gain * relative * ref).unsqueeze(0).expand_as(block))
            block.diagonal().sub_(gain)
            model.embedding.bias[c * n:(c + 1) * n].fill_(gain * bias)

        k = w.new_tensor([1.0, 2.0, 1.0])
        smooth = torch.outer(k, k) / 16.0
        model.spatial.weight.copy_(
            smooth.reshape(1, 1, 3, 3).expand(2, 1, 3, 3)
        )
        model.spatial.bias.copy_(w.new_tensor([-0.30, -0.12]))

        read = model.frame_readout.weight
        read.zero_()

        def set_region(i, region, first, second):
            r = region.flatten()
            r = r / r.sum()
            read[i, :n].copy_(first * r)
            read[i, n:].copy_(second * r)
            read[i + 22].copy_(-read[i])

        for i, (cx, cy, rx, ry) in enumerate((
            (0.500, 0.430, 0.155, 0.245),
            (0.540, 0.435, 0.145, 0.202),
        )):
            axis = cx + 0.06 * (y - cy)
            width = rx * (1.0 + 0.65 * (y - cy))
            region = torch.exp(-0.5 * (
                ((x - axis) / width).pow(4) +
                ((y - cy) / ry).pow(4)
            ))
            set_region(i, region, 1.0, 0.0)

        i = 2
        for cy in (0.29, 0.40, 0.51, 0.60):
            for lateral in (-0.15, -0.075, 0.0, 0.075, 0.15):
                cx = 0.535 + 0.08 * (cy - 0.43)
                cx += lateral * (1.0 + 0.90 * (cy - 0.43))
                patch = torch.exp(-0.5 * (
                    ((x - cx) / 0.044).square() +
                    ((y - cy) / 0.054).square()
                ))
                set_region(i, patch, 0.64, 0.36)
                i += 1

        # The positive and negative frame projections pool to max(response)
        # and -min(response), respectively, for each spatial region.
        normal = w.new_zeros(44)
        ratio = math.pow(0.5, 1.0 / 1.75)
        for i, mix in enumerate((0.70, 0.30)):
            normal[i] = mix * ratio
            normal[i + 22] = mix

        motion_weight = 0.36
        normal[2:22] = motion_weight / 20.0
        normal[24:44] = motion_weight / 20.0
        offset = 0.70 * 0.034 + 0.30 * 0.043 - motion_weight * 0.145

        scale = 8.0
        model.clip_readout.weight.copy_(
            scale * torch.stack((normal, -normal))
        )
        model.clip_readout.bias.copy_(
            scale * w.new_tensor([offset, -offset])
        )
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `ef`: balanced accuracy 0.687 (chance 0.500), accuracy 0.687
AUROC of your `reduced_ef` probability: 0.724 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
normal_ef        0.873                         206
reduced_ef       0.500                          94
Confusion matrix (rows: true class, columns: your prediction):
                   normal_ef    reduced_ef
normal_ef                131            19
reduced_ef                75            75
```

</details>

<details><summary>Code written: model.py</summary>

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class _EFNet(nn.Module):
    def __init__(self):
        super().__init__()
        n = 28 * 28
        self.pool = nn.AvgPool2d(8, stride=8)
        self.embedding = nn.Linear(n, 2 * n)
        self.spatial = nn.Conv2d(
            2, 2, kernel_size=3, padding=1, groups=2
        )
        # Two whole-cavity regions and twenty smaller wall-motion regions.
        self.frame_readout = nn.Linear(2 * n, 2 * 22, bias=False)
        self.clip_readout = nn.Linear(2 * 22, 2)

    def forward(self, x):
        b = x.shape[0]
        h = self.pool(x.reshape(-1, 1, 224, 224)).flatten(1)
        h = torch.sigmoid(self.embedding(h)).reshape(-1, 2, 28, 28)
        h = F.relu(self.spatial(h)).flatten(1)
        h = self.frame_readout(h).reshape(b, 16, 44).transpose(1, 2)
        h = F.max_pool1d(h, kernel_size=16).squeeze(-1)
        return self.clip_readout(h)


def build_model() -> nn.Module:
    model = _EFNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        w = model.embedding.weight
        n = 28 * 28
        q = (torch.arange(28, device=w.device, dtype=w.dtype) + 0.5) / 28
        y, x = torch.meshgrid(q, q, indexing="ij")

        ref = torch.exp(-0.5 * (
            ((x - 0.50) / 0.19).square() +
            ((y - 0.52) / 0.22).square()
        )).flatten()
        ref = ref / ref.sum()

        # Channel 0 retains the original dark-cavity response. Channel 1
        # uses a softer transition that also responds in intermediate tissue.
        for c, (gain, relative, bias) in enumerate((
            (40.0, 0.72, 0.008),
            (24.0, 1.04, 0.004),
        )):
            block = w[c * n:(c + 1) * n]
            block.copy_((gain * relative * ref).unsqueeze(0).expand_as(block))
            block.diagonal().sub_(gain)
            model.embedding.bias[c * n:(c + 1) * n].fill_(gain * bias)

        k = w.new_tensor([1.0, 2.0, 1.0])
        smooth = torch.outer(k, k) / 16.0
        model.spatial.weight.copy_(
            smooth.reshape(1, 1, 3, 3).expand(2, 1, 3, 3)
        )
        model.spatial.bias.copy_(w.new_tensor([-0.30, -0.12]))

        read = model.frame_readout.weight
        read.zero_()

        def set_region(i, region, first, second):
            r = region.flatten()
            r = r / r.sum()
            read[i, :n].copy_(first * r)
            read[i, n:].copy_(second * r)
            read[i + 22].copy_(-read[i])

        for i, (cx, cy, rx, ry) in enumerate((
            (0.500, 0.430, 0.155, 0.245),
            (0.540, 0.435, 0.145, 0.202),
        )):
            axis = cx + 0.06 * (y - cy)
            width = rx * (1.0 + 0.65 * (y - cy))
            region = torch.exp(-0.5 * (
                ((x - axis) / width).pow(4) +
                ((y - cy) / ry).pow(4)
            ))
            set_region(i, region, 1.0, 0.0)

        i = 2
        for cy in (0.29, 0.40, 0.51, 0.60):
            for lateral in (-0.15, -0.075, 0.0, 0.075, 0.15):
                cx = 0.535 + 0.08 * (cy - 0.43)
                cx += lateral * (1.0 + 0.90 * (cy - 0.43))
                patch = torch.exp(-0.5 * (
                    ((x - cx) / 0.044).square() +
                    ((y - cy) / 0.054).square()
                ))
                set_region(i, patch, 0.64, 0.36)
                i += 1

        # The positive and negative frame projections pool to max(response)
        # and -min(response), respectively, for each spatial region.
        normal = w.new_zeros(44)
        ratio = math.pow(0.5, 1.0 / 1.75)
        for i, mix in enumerate((0.70, 0.30)):
            normal[i] = mix * ratio
            normal[i + 22] = mix

        motion_weight = 0.36
        normal[2:22] = motion_weight / 20.0
        normal[24:44] = motion_weight / 20.0
        offset = 0.70 * 0.034 + 0.30 * 0.043 - motion_weight * 0.145

        scale = 8.0
        model.clip_readout.weight.copy_(
            scale * torch.stack((normal, -normal))
        )
        model.clip_readout.bias.copy_(
            scale * w.new_tensor([offset, -offset])
        )
```

</details>

## Round 3

<details><summary>Prompt</summary>

Results of round 2 (you have 3 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `ef`: balanced accuracy 0.687 (chance 0.500), accuracy 0.687
AUROC of your `reduced_ef` probability: 0.724 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
normal_ef        0.873                         206
reduced_ef       0.500                          94
Confusion matrix (rows: true class, columns: your prediction):
                   normal_ef    reduced_ef
normal_ef                131            19
reduced_ef                75            75

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

The regional motion features improved accuracy, but they also shifted predictions toward `normal_ef`. This revision lowers that offset and adds a complementary cue: a soft estimate of cavity width at four depths. The new branch favors `normal_ef` when the inferred cavity narrows substantially and `reduced_ef` when it remains wide, rather than treating all local motion as contraction.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class _EFNet(nn.Module):
    def __init__(self):
        super().__init__()
        n = 28 * 28
        self.pool = nn.AvgPool2d(8, stride=8)
        self.embedding = nn.Linear(n, 2 * n)
        self.spatial = nn.Conv2d(2, 2, 3, padding=1, groups=2)

        self.frame_readout = nn.Linear(2 * n, 44, bias=False)

        # At each depth, templates compete over 7 centers and 8 widths.
        # Each template has separate left and right boundary projections.
        self.profile_mix = nn.Conv2d(2, 1, 1, bias=False)
        self.profiles = nn.Linear(n, 4 * 7 * 8 * 2)
        self.pair_mix = nn.Linear(2, 2, bias=False)
        self.width_readout = nn.Linear(7 * 8, 1, bias=False)
        self.depth_readout = nn.Linear(4, 2, bias=False)

        self.clip_readout = nn.Linear(46, 2)

    def forward(self, x):
        b = x.shape[0]
        h = self.pool(x.reshape(-1, 1, 224, 224)).flatten(1)
        h = torch.sigmoid(self.embedding(h)).reshape(-1, 2, 28, 28)
        h = F.relu(self.spatial(h))

        regional = self.frame_readout(h.flatten(1))

        profiles = self.profiles(self.profile_mix(h).flatten(1))
        profiles = profiles.reshape(-1, 4, 56, 2)
        scores = self.pair_mix(profiles).amin(dim=-1)
        widths = self.width_readout(F.softmax(scores, dim=-1)).squeeze(-1)
        geometry = self.depth_readout(widths)

        h = torch.cat((regional, geometry), dim=1)
        h = h.reshape(b, 16, 46).transpose(1, 2)
        h = F.max_pool1d(h, kernel_size=16).squeeze(-1)
        return self.clip_readout(h)


def build_model() -> nn.Module:
    model = _EFNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        w = model.embedding.weight
        n = 28 * 28
        q = (torch.arange(28, device=w.device, dtype=w.dtype) + 0.5) / 28
        y, x = torch.meshgrid(q, q, indexing="ij")

        ref = torch.exp(-0.5 * (
            ((x - 0.50) / 0.19).square() +
            ((y - 0.52) / 0.22).square()
        )).flatten()
        ref = ref / ref.sum()

        for c, (gain, relative, bias) in enumerate((
            (40.0, 0.72, 0.008),
            (24.0, 1.04, 0.004),
        )):
            block = w[c * n:(c + 1) * n]
            block.copy_((gain * relative * ref).expand_as(block))
            block.diagonal().sub_(gain)
            model.embedding.bias[c * n:(c + 1) * n].fill_(gain * bias)

        k = w.new_tensor([1.0, 2.0, 1.0])
        model.spatial.weight.copy_(
            (torch.outer(k, k) / 16.0).reshape(1, 1, 3, 3).expand(2, 1, 3, 3)
        )
        model.spatial.bias.copy_(w.new_tensor([-0.30, -0.12]))

        read = model.frame_readout.weight

        def set_region(i, region, first, second):
            r = region.flatten()
            r = r / r.sum()
            read[i, :n].copy_(first * r)
            read[i, n:].copy_(second * r)
            read[i + 22].copy_(-read[i])

        for i, (cx, cy, rx, ry) in enumerate((
            (0.500, 0.430, 0.155, 0.245),
            (0.540, 0.435, 0.145, 0.202),
        )):
            axis = cx + 0.06 * (y - cy)
            width = rx * (1.0 + 0.65 * (y - cy))
            region = torch.exp(-0.5 * (
                ((x - axis) / width).pow(4) + ((y - cy) / ry).pow(4)
            ))
            set_region(i, region, 1.0, 0.0)

        i = 2
        for cy in (0.29, 0.40, 0.51, 0.60):
            for lateral in (-0.15, -0.075, 0.0, 0.075, 0.15):
                cx = 0.535 + 0.08 * (cy - 0.43)
                cx += lateral * (1.0 + 0.90 * (cy - 0.43))
                patch = torch.exp(-0.5 * (
                    ((x - cx) / 0.044).square() +
                    ((y - cy) / 0.054).square()
                ))
                set_region(i, patch, 0.64, 0.36)
                i += 1

        model.profile_mix.weight.copy_(
            w.new_tensor([0.38, 0.62]).reshape(1, 2, 1, 1)
        )

        depths = w.new_tensor([0.30, 0.385, 0.465, 0.545])
        centers = w.new_tensor([0.400, 0.445, 0.490, 0.535, 0.580, 0.625, 0.670])
        sizes = w.new_tensor([0.090, 0.135, 0.180, 0.225, 0.270, 0.315, 0.360, 0.405])

        cy = depths.view(4, 1, 1, 1, 1, 1)
        cx = centers.view(1, 7, 1, 1, 1, 1)
        radius = sizes.view(1, 1, 8, 1, 1, 1) / 2
        side = w.new_tensor([-1.0, 1.0]).view(1, 1, 1, 2, 1, 1)
        dy = y - cy
        axis = cx + 0.06 * dy
        r = radius + 0.11 * dy

        def stripe(distance, sigma):
            dx = x - (axis + side * distance)
            g = torch.exp(-0.5 * ((dx / sigma).square() + (dy / 0.039).square()))
            return g / g.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12)

        # Positive evidence requires a darker cavity interior next to a
        # brighter wall. Normalizing each stripe removes its constant response.
        templates = (
            0.72 * stripe(r - 0.026, 0.022) +
            0.28 * stripe(0.42 * r, 0.029) -
            stripe(r + 0.027, 0.023)
        )
        model.profiles.weight.copy_(templates.reshape(-1, n))

        temperature = 24.0
        preferred_center = 0.535 + 0.08 * (depths - 0.43)
        preferred_size = w.new_tensor([0.190, 0.222, 0.242, 0.246])
        log_prior = -0.5 * (
            ((centers[None, :, None] - preferred_center[:, None, None]) / 0.075).square()
            + ((sizes[None, None, :] - preferred_size[:, None, None]) / 0.095).square()
        )
        model.profiles.bias.copy_(
            (log_prior / temperature).unsqueeze(-1).expand(4, 7, 8, 2).reshape(-1)
        )

        # Min-pooling these two mixtures puts more weight on the weaker
        # flank, discouraging a single bright stripe from defining a cavity.
        model.pair_mix.weight.copy_(
            temperature * w.new_tensor([[0.66, 0.34], [0.34, 0.66]])
        )
        model.width_readout.weight.copy_(sizes.repeat(7).reshape(1, 56))
        depth_weights = w.new_tensor([0.19, 0.33, 0.32, 0.16])
        model.depth_readout.weight.copy_(
            torch.stack((depth_weights, -depth_weights))
        )

        normal = w.new_zeros(46)
        ratio = math.pow(0.5, 1.0 / 1.75)
        for i, mix in enumerate((0.70, 0.30)):
            normal[i] = mix * ratio
            normal[i + 22] = mix

        motion_weight = 0.36
        normal[2:22] = motion_weight / 20
        normal[24:44] = motion_weight / 20
        offset = 0.70 * 0.034 + 0.30 * 0.043 - motion_weight * 0.145 - 0.013

        # The last two pooled channels are maximum width and negative
        # minimum width. Persistent dilation lowers the normal-class score.
        geometry_weight = 0.78
        normal[44] = geometry_weight * 0.67
        normal[45] = geometry_weight
        offset += geometry_weight * 0.040

        model.clip_readout.weight.copy_(8.0 * torch.stack((normal, -normal)))
        model.clip_readout.bias.copy_(8.0 * w.new_tensor([offset, -offset]))
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `ef`: balanced accuracy 0.697 (chance 0.500), accuracy 0.697
AUROC of your `reduced_ef` probability: 0.744 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
normal_ef        0.820                         187
reduced_ef       0.573                         113
Confusion matrix (rows: true class, columns: your prediction):
                   normal_ef    reduced_ef
normal_ef                123            27
reduced_ef                64            86
```

</details>

<details><summary>Code written: model.py</summary>

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class _EFNet(nn.Module):
    def __init__(self):
        super().__init__()
        n = 28 * 28
        self.pool = nn.AvgPool2d(8, stride=8)
        self.embedding = nn.Linear(n, 2 * n)
        self.spatial = nn.Conv2d(2, 2, 3, padding=1, groups=2)

        self.frame_readout = nn.Linear(2 * n, 44, bias=False)

        # At each depth, templates compete over 7 centers and 8 widths.
        # Each template has separate left and right boundary projections.
        self.profile_mix = nn.Conv2d(2, 1, 1, bias=False)
        self.profiles = nn.Linear(n, 4 * 7 * 8 * 2)
        self.pair_mix = nn.Linear(2, 2, bias=False)
        self.width_readout = nn.Linear(7 * 8, 1, bias=False)
        self.depth_readout = nn.Linear(4, 2, bias=False)

        self.clip_readout = nn.Linear(46, 2)

    def forward(self, x):
        b = x.shape[0]
        h = self.pool(x.reshape(-1, 1, 224, 224)).flatten(1)
        h = torch.sigmoid(self.embedding(h)).reshape(-1, 2, 28, 28)
        h = F.relu(self.spatial(h))

        regional = self.frame_readout(h.flatten(1))

        profiles = self.profiles(self.profile_mix(h).flatten(1))
        profiles = profiles.reshape(-1, 4, 56, 2)
        scores = self.pair_mix(profiles).amin(dim=-1)
        widths = self.width_readout(F.softmax(scores, dim=-1)).squeeze(-1)
        geometry = self.depth_readout(widths)

        h = torch.cat((regional, geometry), dim=1)
        h = h.reshape(b, 16, 46).transpose(1, 2)
        h = F.max_pool1d(h, kernel_size=16).squeeze(-1)
        return self.clip_readout(h)


def build_model() -> nn.Module:
    model = _EFNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        w = model.embedding.weight
        n = 28 * 28
        q = (torch.arange(28, device=w.device, dtype=w.dtype) + 0.5) / 28
        y, x = torch.meshgrid(q, q, indexing="ij")

        ref = torch.exp(-0.5 * (
            ((x - 0.50) / 0.19).square() +
            ((y - 0.52) / 0.22).square()
        )).flatten()
        ref = ref / ref.sum()

        for c, (gain, relative, bias) in enumerate((
            (40.0, 0.72, 0.008),
            (24.0, 1.04, 0.004),
        )):
            block = w[c * n:(c + 1) * n]
            block.copy_((gain * relative * ref).expand_as(block))
            block.diagonal().sub_(gain)
            model.embedding.bias[c * n:(c + 1) * n].fill_(gain * bias)

        k = w.new_tensor([1.0, 2.0, 1.0])
        model.spatial.weight.copy_(
            (torch.outer(k, k) / 16.0).reshape(1, 1, 3, 3).expand(2, 1, 3, 3)
        )
        model.spatial.bias.copy_(w.new_tensor([-0.30, -0.12]))

        read = model.frame_readout.weight

        def set_region(i, region, first, second):
            r = region.flatten()
            r = r / r.sum()
            read[i, :n].copy_(first * r)
            read[i, n:].copy_(second * r)
            read[i + 22].copy_(-read[i])

        for i, (cx, cy, rx, ry) in enumerate((
            (0.500, 0.430, 0.155, 0.245),
            (0.540, 0.435, 0.145, 0.202),
        )):
            axis = cx + 0.06 * (y - cy)
            width = rx * (1.0 + 0.65 * (y - cy))
            region = torch.exp(-0.5 * (
                ((x - axis) / width).pow(4) + ((y - cy) / ry).pow(4)
            ))
            set_region(i, region, 1.0, 0.0)

        i = 2
        for cy in (0.29, 0.40, 0.51, 0.60):
            for lateral in (-0.15, -0.075, 0.0, 0.075, 0.15):
                cx = 0.535 + 0.08 * (cy - 0.43)
                cx += lateral * (1.0 + 0.90 * (cy - 0.43))
                patch = torch.exp(-0.5 * (
                    ((x - cx) / 0.044).square() +
                    ((y - cy) / 0.054).square()
                ))
                set_region(i, patch, 0.64, 0.36)
                i += 1

        model.profile_mix.weight.copy_(
            w.new_tensor([0.38, 0.62]).reshape(1, 2, 1, 1)
        )

        depths = w.new_tensor([0.30, 0.385, 0.465, 0.545])
        centers = w.new_tensor([0.400, 0.445, 0.490, 0.535, 0.580, 0.625, 0.670])
        sizes = w.new_tensor([0.090, 0.135, 0.180, 0.225, 0.270, 0.315, 0.360, 0.405])

        cy = depths.view(4, 1, 1, 1, 1, 1)
        cx = centers.view(1, 7, 1, 1, 1, 1)
        radius = sizes.view(1, 1, 8, 1, 1, 1) / 2
        side = w.new_tensor([-1.0, 1.0]).view(1, 1, 1, 2, 1, 1)
        dy = y - cy
        axis = cx + 0.06 * dy
        r = radius + 0.11 * dy

        def stripe(distance, sigma):
            dx = x - (axis + side * distance)
            g = torch.exp(-0.5 * ((dx / sigma).square() + (dy / 0.039).square()))
            return g / g.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12)

        # Positive evidence requires a darker cavity interior next to a
        # brighter wall. Normalizing each stripe removes its constant response.
        templates = (
            0.72 * stripe(r - 0.026, 0.022) +
            0.28 * stripe(0.42 * r, 0.029) -
            stripe(r + 0.027, 0.023)
        )
        model.profiles.weight.copy_(templates.reshape(-1, n))

        temperature = 24.0
        preferred_center = 0.535 + 0.08 * (depths - 0.43)
        preferred_size = w.new_tensor([0.190, 0.222, 0.242, 0.246])
        log_prior = -0.5 * (
            ((centers[None, :, None] - preferred_center[:, None, None]) / 0.075).square()
            + ((sizes[None, None, :] - preferred_size[:, None, None]) / 0.095).square()
        )
        model.profiles.bias.copy_(
            (log_prior / temperature).unsqueeze(-1).expand(4, 7, 8, 2).reshape(-1)
        )

        # Min-pooling these two mixtures puts more weight on the weaker
        # flank, discouraging a single bright stripe from defining a cavity.
        model.pair_mix.weight.copy_(
            temperature * w.new_tensor([[0.66, 0.34], [0.34, 0.66]])
        )
        model.width_readout.weight.copy_(sizes.repeat(7).reshape(1, 56))
        depth_weights = w.new_tensor([0.19, 0.33, 0.32, 0.16])
        model.depth_readout.weight.copy_(
            torch.stack((depth_weights, -depth_weights))
        )

        normal = w.new_zeros(46)
        ratio = math.pow(0.5, 1.0 / 1.75)
        for i, mix in enumerate((0.70, 0.30)):
            normal[i] = mix * ratio
            normal[i + 22] = mix

        motion_weight = 0.36
        normal[2:22] = motion_weight / 20
        normal[24:44] = motion_weight / 20
        offset = 0.70 * 0.034 + 0.30 * 0.043 - motion_weight * 0.145 - 0.013

        # The last two pooled channels are maximum width and negative
        # minimum width. Persistent dilation lowers the normal-class score.
        geometry_weight = 0.78
        normal[44] = geometry_weight * 0.67
        normal[45] = geometry_weight
        offset += geometry_weight * 0.040

        model.clip_readout.weight.copy_(8.0 * torch.stack((normal, -normal)))
        model.clip_readout.bias.copy_(8.0 * w.new_tensor([offset, -offset]))
```

</details>

## Round 4

<details><summary>Prompt</summary>

Results of round 3 (you have 2 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `ef`: balanced accuracy 0.697 (chance 0.500), accuracy 0.697
AUROC of your `reduced_ef` probability: 0.744 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
normal_ef        0.820                         187
reduced_ef       0.573                         113
Confusion matrix (rows: true class, columns: your prediction):
                   normal_ef    reduced_ef
normal_ef                123            27
reduced_ef                64            86

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

Round 3 improved AUROC, so this revision keeps its width measurements and adds a clip-consistent estimate: the candidate cavity location and tilt are weighted across all 16 frames, while cavity width can change frame by frame. It also lowers the existing normal-class offset to address the recall imbalance.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class _EFNet(nn.Module):
    def __init__(self):
        super().__init__()
        n = 28 * 28
        self.pool = nn.AvgPool2d(8, stride=8)
        self.embedding = nn.Linear(n, 2 * n)
        self.spatial = nn.Conv2d(2, 2, 3, padding=1, groups=2)
        self.frame_readout = nn.Linear(2 * n, 44, bias=False)

        self.profile_mix = nn.Conv2d(2, 1, 1, bias=False)
        self.profiles = nn.Linear(n, 4 * 7 * 8 * 2)
        self.pair_mix = nn.Linear(2, 2, bias=False)
        self.width_readout = nn.Linear(7 * 8, 1, bias=False)
        self.depth_readout = nn.Linear(4, 2, bias=False)

        # Each pose specifies a center, depth and tilt, but not a width.
        self.n_pose = 4 * 9 * 3
        self.n_width = 10
        self.wall_bank = nn.Linear(n, self.n_pose * self.n_width * 2)
        self.wall_pair = nn.Linear(2, 2, bias=False)
        self.diameter = nn.Linear(self.n_width, 1, bias=False)
        self.diameter_pair = nn.Linear(1, 2, bias=False)

        self.clip_readout = nn.Linear(48, 2)

    def forward(self, x):
        b = x.shape[0]
        h = self.pool(x.reshape(-1, 1, 224, 224)).flatten(1)
        h = torch.sigmoid(self.embedding(h)).reshape(-1, 2, 28, 28)
        h = F.relu(self.spatial(h))

        regional = self.frame_readout(h.flatten(1)).reshape(b, 16, 44)
        p = self.profile_mix(h).flatten(1)

        local = self.profiles(p).reshape(-1, 4, 56, 2)
        local = self.pair_mix(local).amin(dim=-1)
        local = self.width_readout(F.softmax(local, dim=-1)).squeeze(-1)
        local = self.depth_readout(local).reshape(b, 16, 2)

        walls = self.wall_bank(p).reshape(b, 16, self.n_pose, self.n_width, 2)
        scores = self.wall_pair(walls).amin(dim=-1)
        widths = self.diameter(F.softmax(scores, dim=-1)).squeeze(-1)
        pose = F.softmax(torch.logsumexp(scores, dim=-1).mean(dim=1), dim=-1)
        coherent = self.diameter_pair(torch.bmm(widths, pose.unsqueeze(-1)))

        h = torch.cat((regional, local, coherent), dim=-1).transpose(1, 2)
        return self.clip_readout(F.max_pool1d(h, 16).squeeze(-1))


def build_model() -> nn.Module:
    model = _EFNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        w = model.embedding.weight
        n = 28 * 28
        q = (torch.arange(28, device=w.device, dtype=w.dtype) + 0.5) / 28
        y, x = torch.meshgrid(q, q, indexing="ij")

        ref = torch.exp(-0.5 * (
            ((x - 0.50) / 0.19).square() +
            ((y - 0.52) / 0.22).square()
        )).flatten()
        ref = ref / ref.sum()
        for c, (gain, relative, bias) in enumerate((
            (40.0, 0.72, 0.008),
            (24.0, 1.04, 0.004),
        )):
            block = w[c * n:(c + 1) * n]
            block.copy_((gain * relative * ref).expand_as(block))
            block.diagonal().sub_(gain)
            model.embedding.bias[c * n:(c + 1) * n].fill_(gain * bias)

        k = w.new_tensor([1.0, 2.0, 1.0])
        model.spatial.weight.copy_(
            (torch.outer(k, k) / 16.0).reshape(1, 1, 3, 3).expand(2, 1, 3, 3)
        )
        model.spatial.bias.copy_(w.new_tensor([-0.30, -0.12]))

        read = model.frame_readout.weight

        def set_region(i, region, first, second):
            r = region.flatten()
            r = r / r.sum()
            read[i, :n].copy_(first * r)
            read[i, n:].copy_(second * r)
            read[i + 22].copy_(-read[i])

        for i, (cx, cy, rx, ry) in enumerate((
            (0.500, 0.430, 0.155, 0.245),
            (0.540, 0.435, 0.145, 0.202),
        )):
            axis = cx + 0.06 * (y - cy)
            width = rx * (1.0 + 0.65 * (y - cy))
            region = torch.exp(-0.5 * (
                ((x - axis) / width).pow(4) + ((y - cy) / ry).pow(4)
            ))
            set_region(i, region, 1.0, 0.0)

        i = 2
        for cy in (0.29, 0.40, 0.51, 0.60):
            for lateral in (-0.15, -0.075, 0.0, 0.075, 0.15):
                cx = 0.535 + 0.08 * (cy - 0.43)
                cx += lateral * (1.0 + 0.90 * (cy - 0.43))
                patch = torch.exp(-0.5 * (
                    ((x - cx) / 0.044).square() +
                    ((y - cy) / 0.054).square()
                ))
                set_region(i, patch, 0.64, 0.36)
                i += 1

        model.profile_mix.weight.copy_(
            w.new_tensor([0.38, 0.62]).reshape(1, 2, 1, 1)
        )

        def unit_mass(g):
            return g / g.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12)

        depths = w.new_tensor([0.30, 0.385, 0.465, 0.545])
        centers = w.new_tensor([0.400, 0.445, 0.490, 0.535, 0.580, 0.625, 0.670])
        sizes = w.new_tensor([0.090, 0.135, 0.180, 0.225, 0.270, 0.315, 0.360, 0.405])

        cy = depths.view(4, 1, 1, 1, 1, 1)
        cx = centers.view(1, 7, 1, 1, 1, 1)
        radius = sizes.view(1, 1, 8, 1, 1, 1) / 2
        side = w.new_tensor([-1.0, 1.0]).view(1, 1, 1, 2, 1, 1)
        dy = y - cy
        axis = cx + 0.06 * dy
        r = radius + 0.11 * dy

        def stripe(distance, sigma):
            dx = x - (axis + side * distance)
            return unit_mass(torch.exp(-0.5 * (
                (dx / sigma).square() + (dy / 0.039).square()
            )))

        templates = (
            0.72 * stripe(r - 0.026, 0.022) +
            0.28 * stripe(0.42 * r, 0.029) -
            stripe(r + 0.027, 0.023)
        )
        model.profiles.weight.copy_(templates.reshape(-1, n))

        temperature = 24.0
        preferred_center = 0.535 + 0.08 * (depths - 0.43)
        preferred_size = w.new_tensor([0.190, 0.222, 0.242, 0.246])
        log_prior = -0.5 * (
            ((centers[None, :, None] - preferred_center[:, None, None]) / 0.075).square()
            + ((sizes[None, None, :] - preferred_size[:, None, None]) / 0.095).square()
        )
        model.profiles.bias.copy_(
            (log_prior / temperature).unsqueeze(-1).expand(4, 7, 8, 2).reshape(-1)
        )
        model.pair_mix.weight.copy_(
            temperature * w.new_tensor([[0.66, 0.34], [0.34, 0.66]])
        )
        model.width_readout.weight.copy_(sizes.repeat(7).reshape(1, 56))
        depth_weights = w.new_tensor([0.19, 0.33, 0.32, 0.16])
        model.depth_readout.weight.copy_(torch.stack((depth_weights, -depth_weights)))

        # Longer, tapered flank filters. Pose priors are common to all
        # widths at that pose, so they do not affect its conditional width.
        centers = w.new_tensor([0.38, 0.42, 0.46, 0.50, 0.54, 0.58, 0.62, 0.66, 0.70])
        tilts = w.new_tensor([-0.14, 0.16, 0.46])
        sizes = w.new_tensor([0.072, 0.112, 0.152, 0.192, 0.232,
                              0.272, 0.312, 0.352, 0.392, 0.432])
        cx = centers.view(9, 1, 1, 1, 1, 1)
        slope = tilts.view(1, 3, 1, 1, 1, 1)
        radius = sizes.view(1, 1, 10, 1, 1, 1) / 2
        temp = 32.0
        bank = model.wall_bank.weight.view(4, 9, 3, 10, 2, 28, 28)
        biases = model.wall_bank.bias.view(4, 9, 3, 10, 2)

        for j, depth in enumerate((0.33, 0.40, 0.47, 0.54)):
            dy = y - depth
            axis = cx + slope * dy
            r = radius * (1.0 + 1.15 * dy - 6.5 * dy.square()).clamp(0.48, 1.10)

            def flank(distance, sigma):
                dx = x - axis - side * distance
                return unit_mass(torch.exp(-0.5 * (
                    (dx / sigma).square() + (dy / 0.077).square()
                )))

            bank[j].copy_(
                0.64 * flank(r - 0.025, 0.020) +
                0.36 * flank(0.46 * r, 0.030) -
                flank(r + 0.026, 0.024)
            )
            center_hint = 0.55 + 0.15 * (depth - 0.43)
            prior = -0.5 * (
                ((centers[:, None, None] - center_hint) / 0.082).square()
                + ((tilts[None, :, None] - 0.15) / 0.40).square()
                + ((sizes[None, None, :] - 0.223) / 0.11).square()
                + ((depth - 0.43) / 0.095) ** 2
            )
            biases[j].copy_((prior / temp).unsqueeze(-1).expand(-1, -1, -1, 2))

        model.wall_pair.weight.copy_(
            temp * w.new_tensor([[0.71, 0.29], [0.29, 0.71]])
        )
        model.diameter.weight.copy_(sizes.view(1, 10))
        model.diameter_pair.weight.copy_(w.new_tensor([[1.0], [-1.0]]))

        normal = w.new_zeros(48)
        ratio = math.pow(0.5, 1.0 / 1.75)
        for i, mix in enumerate((0.70, 0.30)):
            normal[i] = mix * ratio
            normal[i + 22] = mix

        motion_weight = 0.36
        normal[2:22] = motion_weight / 20
        normal[24:44] = motion_weight / 20
        offset = 0.70 * 0.034 + 0.30 * 0.043 - motion_weight * 0.145 - 0.026

        for i, weight, fraction, intercept in (
            (44, 0.78, 0.67, 0.040),
            (46, 1.35, 0.64, 0.038),
        ):
            normal[i] = weight * fraction
            normal[i + 1] = weight
            offset += weight * intercept

        model.clip_readout.weight.copy_(8.0 * torch.stack((normal, -normal)))
        model.clip_readout.bias.copy_(8.0 * w.new_tensor([offset, -offset]))
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `ef`: balanced accuracy 0.723 (chance 0.500), accuracy 0.723
AUROC of your `reduced_ef` probability: 0.775 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
normal_ef        0.793                         171
reduced_ef       0.653                         129
Confusion matrix (rows: true class, columns: your prediction):
                   normal_ef    reduced_ef
normal_ef                119            31
reduced_ef                52            98
```

</details>

<details><summary>Code written: model.py</summary>

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class _EFNet(nn.Module):
    def __init__(self):
        super().__init__()
        n = 28 * 28
        self.pool = nn.AvgPool2d(8, stride=8)
        self.embedding = nn.Linear(n, 2 * n)
        self.spatial = nn.Conv2d(2, 2, 3, padding=1, groups=2)
        self.frame_readout = nn.Linear(2 * n, 44, bias=False)

        self.profile_mix = nn.Conv2d(2, 1, 1, bias=False)
        self.profiles = nn.Linear(n, 4 * 7 * 8 * 2)
        self.pair_mix = nn.Linear(2, 2, bias=False)
        self.width_readout = nn.Linear(7 * 8, 1, bias=False)
        self.depth_readout = nn.Linear(4, 2, bias=False)

        # Each pose specifies a center, depth and tilt, but not a width.
        self.n_pose = 4 * 9 * 3
        self.n_width = 10
        self.wall_bank = nn.Linear(n, self.n_pose * self.n_width * 2)
        self.wall_pair = nn.Linear(2, 2, bias=False)
        self.diameter = nn.Linear(self.n_width, 1, bias=False)
        self.diameter_pair = nn.Linear(1, 2, bias=False)

        self.clip_readout = nn.Linear(48, 2)

    def forward(self, x):
        b = x.shape[0]
        h = self.pool(x.reshape(-1, 1, 224, 224)).flatten(1)
        h = torch.sigmoid(self.embedding(h)).reshape(-1, 2, 28, 28)
        h = F.relu(self.spatial(h))

        regional = self.frame_readout(h.flatten(1)).reshape(b, 16, 44)
        p = self.profile_mix(h).flatten(1)

        local = self.profiles(p).reshape(-1, 4, 56, 2)
        local = self.pair_mix(local).amin(dim=-1)
        local = self.width_readout(F.softmax(local, dim=-1)).squeeze(-1)
        local = self.depth_readout(local).reshape(b, 16, 2)

        walls = self.wall_bank(p).reshape(b, 16, self.n_pose, self.n_width, 2)
        scores = self.wall_pair(walls).amin(dim=-1)
        widths = self.diameter(F.softmax(scores, dim=-1)).squeeze(-1)
        pose = F.softmax(torch.logsumexp(scores, dim=-1).mean(dim=1), dim=-1)
        coherent = self.diameter_pair(torch.bmm(widths, pose.unsqueeze(-1)))

        h = torch.cat((regional, local, coherent), dim=-1).transpose(1, 2)
        return self.clip_readout(F.max_pool1d(h, 16).squeeze(-1))


def build_model() -> nn.Module:
    model = _EFNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        w = model.embedding.weight
        n = 28 * 28
        q = (torch.arange(28, device=w.device, dtype=w.dtype) + 0.5) / 28
        y, x = torch.meshgrid(q, q, indexing="ij")

        ref = torch.exp(-0.5 * (
            ((x - 0.50) / 0.19).square() +
            ((y - 0.52) / 0.22).square()
        )).flatten()
        ref = ref / ref.sum()
        for c, (gain, relative, bias) in enumerate((
            (40.0, 0.72, 0.008),
            (24.0, 1.04, 0.004),
        )):
            block = w[c * n:(c + 1) * n]
            block.copy_((gain * relative * ref).expand_as(block))
            block.diagonal().sub_(gain)
            model.embedding.bias[c * n:(c + 1) * n].fill_(gain * bias)

        k = w.new_tensor([1.0, 2.0, 1.0])
        model.spatial.weight.copy_(
            (torch.outer(k, k) / 16.0).reshape(1, 1, 3, 3).expand(2, 1, 3, 3)
        )
        model.spatial.bias.copy_(w.new_tensor([-0.30, -0.12]))

        read = model.frame_readout.weight

        def set_region(i, region, first, second):
            r = region.flatten()
            r = r / r.sum()
            read[i, :n].copy_(first * r)
            read[i, n:].copy_(second * r)
            read[i + 22].copy_(-read[i])

        for i, (cx, cy, rx, ry) in enumerate((
            (0.500, 0.430, 0.155, 0.245),
            (0.540, 0.435, 0.145, 0.202),
        )):
            axis = cx + 0.06 * (y - cy)
            width = rx * (1.0 + 0.65 * (y - cy))
            region = torch.exp(-0.5 * (
                ((x - axis) / width).pow(4) + ((y - cy) / ry).pow(4)
            ))
            set_region(i, region, 1.0, 0.0)

        i = 2
        for cy in (0.29, 0.40, 0.51, 0.60):
            for lateral in (-0.15, -0.075, 0.0, 0.075, 0.15):
                cx = 0.535 + 0.08 * (cy - 0.43)
                cx += lateral * (1.0 + 0.90 * (cy - 0.43))
                patch = torch.exp(-0.5 * (
                    ((x - cx) / 0.044).square() +
                    ((y - cy) / 0.054).square()
                ))
                set_region(i, patch, 0.64, 0.36)
                i += 1

        model.profile_mix.weight.copy_(
            w.new_tensor([0.38, 0.62]).reshape(1, 2, 1, 1)
        )

        def unit_mass(g):
            return g / g.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12)

        depths = w.new_tensor([0.30, 0.385, 0.465, 0.545])
        centers = w.new_tensor([0.400, 0.445, 0.490, 0.535, 0.580, 0.625, 0.670])
        sizes = w.new_tensor([0.090, 0.135, 0.180, 0.225, 0.270, 0.315, 0.360, 0.405])

        cy = depths.view(4, 1, 1, 1, 1, 1)
        cx = centers.view(1, 7, 1, 1, 1, 1)
        radius = sizes.view(1, 1, 8, 1, 1, 1) / 2
        side = w.new_tensor([-1.0, 1.0]).view(1, 1, 1, 2, 1, 1)
        dy = y - cy
        axis = cx + 0.06 * dy
        r = radius + 0.11 * dy

        def stripe(distance, sigma):
            dx = x - (axis + side * distance)
            return unit_mass(torch.exp(-0.5 * (
                (dx / sigma).square() + (dy / 0.039).square()
            )))

        templates = (
            0.72 * stripe(r - 0.026, 0.022) +
            0.28 * stripe(0.42 * r, 0.029) -
            stripe(r + 0.027, 0.023)
        )
        model.profiles.weight.copy_(templates.reshape(-1, n))

        temperature = 24.0
        preferred_center = 0.535 + 0.08 * (depths - 0.43)
        preferred_size = w.new_tensor([0.190, 0.222, 0.242, 0.246])
        log_prior = -0.5 * (
            ((centers[None, :, None] - preferred_center[:, None, None]) / 0.075).square()
            + ((sizes[None, None, :] - preferred_size[:, None, None]) / 0.095).square()
        )
        model.profiles.bias.copy_(
            (log_prior / temperature).unsqueeze(-1).expand(4, 7, 8, 2).reshape(-1)
        )
        model.pair_mix.weight.copy_(
            temperature * w.new_tensor([[0.66, 0.34], [0.34, 0.66]])
        )
        model.width_readout.weight.copy_(sizes.repeat(7).reshape(1, 56))
        depth_weights = w.new_tensor([0.19, 0.33, 0.32, 0.16])
        model.depth_readout.weight.copy_(torch.stack((depth_weights, -depth_weights)))

        # Longer, tapered flank filters. Pose priors are common to all
        # widths at that pose, so they do not affect its conditional width.
        centers = w.new_tensor([0.38, 0.42, 0.46, 0.50, 0.54, 0.58, 0.62, 0.66, 0.70])
        tilts = w.new_tensor([-0.14, 0.16, 0.46])
        sizes = w.new_tensor([0.072, 0.112, 0.152, 0.192, 0.232,
                              0.272, 0.312, 0.352, 0.392, 0.432])
        cx = centers.view(9, 1, 1, 1, 1, 1)
        slope = tilts.view(1, 3, 1, 1, 1, 1)
        radius = sizes.view(1, 1, 10, 1, 1, 1) / 2
        temp = 32.0
        bank = model.wall_bank.weight.view(4, 9, 3, 10, 2, 28, 28)
        biases = model.wall_bank.bias.view(4, 9, 3, 10, 2)

        for j, depth in enumerate((0.33, 0.40, 0.47, 0.54)):
            dy = y - depth
            axis = cx + slope * dy
            r = radius * (1.0 + 1.15 * dy - 6.5 * dy.square()).clamp(0.48, 1.10)

            def flank(distance, sigma):
                dx = x - axis - side * distance
                return unit_mass(torch.exp(-0.5 * (
                    (dx / sigma).square() + (dy / 0.077).square()
                )))

            bank[j].copy_(
                0.64 * flank(r - 0.025, 0.020) +
                0.36 * flank(0.46 * r, 0.030) -
                flank(r + 0.026, 0.024)
            )
            center_hint = 0.55 + 0.15 * (depth - 0.43)
            prior = -0.5 * (
                ((centers[:, None, None] - center_hint) / 0.082).square()
                + ((tilts[None, :, None] - 0.15) / 0.40).square()
                + ((sizes[None, None, :] - 0.223) / 0.11).square()
                + ((depth - 0.43) / 0.095) ** 2
            )
            biases[j].copy_((prior / temp).unsqueeze(-1).expand(-1, -1, -1, 2))

        model.wall_pair.weight.copy_(
            temp * w.new_tensor([[0.71, 0.29], [0.29, 0.71]])
        )
        model.diameter.weight.copy_(sizes.view(1, 10))
        model.diameter_pair.weight.copy_(w.new_tensor([[1.0], [-1.0]]))

        normal = w.new_zeros(48)
        ratio = math.pow(0.5, 1.0 / 1.75)
        for i, mix in enumerate((0.70, 0.30)):
            normal[i] = mix * ratio
            normal[i + 22] = mix

        motion_weight = 0.36
        normal[2:22] = motion_weight / 20
        normal[24:44] = motion_weight / 20
        offset = 0.70 * 0.034 + 0.30 * 0.043 - motion_weight * 0.145 - 0.026

        for i, weight, fraction, intercept in (
            (44, 0.78, 0.67, 0.040),
            (46, 1.35, 0.64, 0.038),
        ):
            normal[i] = weight * fraction
            normal[i + 1] = weight
            offset += weight * intercept

        model.clip_readout.weight.copy_(8.0 * torch.stack((normal, -normal)))
        model.clip_readout.bias.copy_(8.0 * w.new_tensor([offset, -offset]))
```

</details>

## Round 5

<details><summary>Prompt</summary>

Results of round 4 (you have 1 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `ef`: balanced accuracy 0.723 (chance 0.500), accuracy 0.723
AUROC of your `reduced_ef` probability: 0.775 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
normal_ef        0.793                         171
reduced_ef       0.653                         129
Confusion matrix (rows: true class, columns: your prediction):
                   normal_ef    reduced_ef
normal_ef                119            31
reduced_ef                52            98

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

Round 4’s AUROC gain suggests that clip-consistent cavity measurements are useful. This revision retains that branch and adds a whole-cavity branch that estimates width and length jointly. It averages the two most extreme frames at each end of the new size estimate so one poorly matched frame has less influence. The normal-class offset is also slightly lower to address the remaining recall imbalance.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class _EFNet(nn.Module):
    def __init__(self):
        super().__init__()
        n = 28 * 28
        self.pool = nn.AvgPool2d(8, stride=8)
        self.embedding = nn.Linear(n, 2 * n)
        self.spatial = nn.Conv2d(2, 2, 3, padding=1, groups=2)
        self.frame_readout = nn.Linear(2 * n, 44, bias=False)

        self.profile_mix = nn.Conv2d(2, 1, 1, bias=False)
        self.profiles = nn.Linear(n, 4 * 7 * 8 * 2)
        self.pair_mix = nn.Linear(2, 2, bias=False)
        self.width_readout = nn.Linear(7 * 8, 1, bias=False)
        self.depth_readout = nn.Linear(4, 2, bias=False)

        self.wall_bank = nn.Linear(n, 108 * 10 * 2)
        self.wall_pair = nn.Linear(2, 2, bias=False)
        self.diameter = nn.Linear(10, 1, bias=False)
        self.diameter_pair = nn.Linear(1, 2, bias=False)

        # 84 poses; at each pose, 8 widths x 4 lengths.
        self.shape_bank = nn.Linear(n, 84 * 32 * 3)
        self.shape_mix = nn.Linear(3, 2, bias=False)
        self.shape_size = nn.Linear(32, 1, bias=False)
        self.shape_pair = nn.Linear(1, 2, bias=False)

        self.clip_readout = nn.Linear(50, 2)

    def forward(self, x):
        b = x.shape[0]
        h = self.pool(x.reshape(-1, 1, 224, 224)).flatten(1)
        h = torch.sigmoid(self.embedding(h)).reshape(-1, 2, 28, 28)
        h = F.relu(self.spatial(h))
        regional = self.frame_readout(h.flatten(1)).reshape(b, 16, 44)
        p = self.profile_mix(h).flatten(1)

        local = self.profiles(p).reshape(-1, 4, 56, 2)
        local = self.pair_mix(local).amin(dim=-1)
        local = self.width_readout(F.softmax(local, dim=-1)).squeeze(-1)
        local = self.depth_readout(local).reshape(b, 16, 2)

        walls = self.wall_bank(p).reshape(b, 16, 108, 10, 2)
        scores = self.wall_pair(walls).amin(dim=-1)
        widths = self.diameter(F.softmax(scores, dim=-1)).squeeze(-1)
        pose = F.softmax(torch.logsumexp(scores, dim=-1).mean(dim=1), dim=-1)
        coherent = self.diameter_pair(torch.bmm(widths, pose.unsqueeze(-1)))

        shapes = self.shape_bank(p).reshape(b, 16, 84, 32, 3)
        scores = self.shape_mix(shapes).amin(dim=-1)
        sizes = self.shape_size(F.softmax(scores, dim=-1)).squeeze(-1)
        pose = F.softmax(torch.logsumexp(scores, dim=-1).mean(dim=1), dim=-1)
        shape = self.shape_pair(torch.bmm(sizes, pose.unsqueeze(-1)))
        shape = shape.topk(2, dim=1).values.mean(dim=1)

        h = torch.cat((regional, local, coherent), dim=-1).amax(dim=1)
        return self.clip_readout(torch.cat((h, shape), dim=-1))


def build_model() -> nn.Module:
    model = _EFNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        w = model.embedding.weight
        n = 28 * 28
        q = (torch.arange(28, device=w.device, dtype=w.dtype) + 0.5) / 28
        y, x = torch.meshgrid(q, q, indexing="ij")

        def unit_mass(g):
            return g / g.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12)

        def gaussian(t):
            return torch.exp(-0.5 * t.square())

        ref = unit_mass(
            gaussian((x - 0.50) / 0.19) * gaussian((y - 0.52) / 0.22)
        ).flatten()
        for c, (gain, relative, bias) in enumerate((
            (40.0, 0.72, 0.008), (24.0, 1.04, 0.004),
        )):
            block = w[c * n:(c + 1) * n]
            block.copy_((gain * relative * ref).expand_as(block))
            block.diagonal().sub_(gain)
            model.embedding.bias[c * n:(c + 1) * n].fill_(gain * bias)

        k = w.new_tensor([1.0, 2.0, 1.0])
        model.spatial.weight.copy_(
            (torch.outer(k, k) / 16.0).view(1, 1, 3, 3).expand(2, 1, 3, 3)
        )
        model.spatial.bias.copy_(w.new_tensor([-0.30, -0.12]))
        read = model.frame_readout.weight

        def set_region(i, region, first, second):
            r = unit_mass(region).flatten()
            read[i, :n].copy_(first * r)
            read[i, n:].copy_(second * r)
            read[i + 22].copy_(-read[i])

        for i, (cx, cy, rx, ry) in enumerate((
            (0.500, 0.430, 0.155, 0.245),
            (0.540, 0.435, 0.145, 0.202),
        )):
            axis = cx + 0.06 * (y - cy)
            width = rx * (1.0 + 0.65 * (y - cy))
            set_region(i, torch.exp(-0.5 * (
                ((x - axis) / width).pow(4) + ((y - cy) / ry).pow(4)
            )), 1.0, 0.0)

        i = 2
        for cy in (0.29, 0.40, 0.51, 0.60):
            for lateral in (-0.15, -0.075, 0.0, 0.075, 0.15):
                cx = 0.535 + 0.08 * (cy - 0.43)
                cx += lateral * (1.0 + 0.90 * (cy - 0.43))
                patch = gaussian((x - cx) / 0.044) * gaussian((y - cy) / 0.054)
                set_region(i, patch, 0.64, 0.36)
                i += 1

        model.profile_mix.weight.copy_(w.new_tensor([0.38, 0.62]).view(1, 2, 1, 1))
        depths = w.new_tensor([0.30, 0.385, 0.465, 0.545])
        centers = w.new_tensor([0.400, 0.445, 0.490, 0.535, 0.580, 0.625, 0.670])
        sizes = w.new_tensor([0.090, 0.135, 0.180, 0.225, 0.270, 0.315, 0.360, 0.405])
        cy = depths.view(4, 1, 1, 1, 1, 1)
        cx = centers.view(1, 7, 1, 1, 1, 1)
        radius = sizes.view(1, 1, 8, 1, 1, 1) / 2
        side = w.new_tensor([-1.0, 1.0]).view(1, 1, 1, 2, 1, 1)
        dy = y - cy
        axis = cx + 0.06 * dy
        r = radius + 0.11 * dy

        def stripe(distance, sigma):
            return unit_mass(
                gaussian((x - axis - side * distance) / sigma) * gaussian(dy / 0.039)
            )

        templates = (
            0.72 * stripe(r - 0.026, 0.022) + 0.28 * stripe(0.42 * r, 0.029)
            - stripe(r + 0.027, 0.023)
        )
        model.profiles.weight.copy_(templates.reshape(-1, n))
        preferred_center = 0.535 + 0.08 * (depths - 0.43)
        preferred_size = w.new_tensor([0.190, 0.222, 0.242, 0.246])
        prior = -0.5 * (
            ((centers[None, :, None] - preferred_center[:, None, None]) / 0.075).square()
            + ((sizes[None, None, :] - preferred_size[:, None, None]) / 0.095).square()
        )
        model.profiles.bias.copy_(
            (prior / 24.0).unsqueeze(-1).expand(4, 7, 8, 2).reshape(-1)
        )
        model.pair_mix.weight.copy_(24.0 * w.new_tensor([[0.66, 0.34], [0.34, 0.66]]))
        model.width_readout.weight.copy_(sizes.repeat(7).view(1, 56))
        dw = w.new_tensor([0.19, 0.33, 0.32, 0.16])
        model.depth_readout.weight.copy_(torch.stack((dw, -dw)))

        centers = w.new_tensor([0.38, 0.42, 0.46, 0.50, 0.54, 0.58, 0.62, 0.66, 0.70])
        tilts = w.new_tensor([-0.14, 0.16, 0.46])
        sizes = w.new_tensor([0.072, 0.112, 0.152, 0.192, 0.232,
                              0.272, 0.312, 0.352, 0.392, 0.432])
        cx = centers.view(9, 1, 1, 1, 1, 1)
        slope = tilts.view(1, 3, 1, 1, 1, 1)
        radius = sizes.view(1, 1, 10, 1, 1, 1) / 2
        bank = model.wall_bank.weight.view(4, 9, 3, 10, 2, 28, 28)
        biases = model.wall_bank.bias.view(4, 9, 3, 10, 2)
        for j, depth in enumerate((0.33, 0.40, 0.47, 0.54)):
            dy = y - depth
            axis = cx + slope * dy
            r = radius * (1.0 + 1.15 * dy - 6.5 * dy.square()).clamp(0.48, 1.10)

            def flank(distance, sigma):
                return unit_mass(
                    gaussian((x - axis - side * distance) / sigma) * gaussian(dy / 0.077)
                )

            bank[j].copy_(
                0.64 * flank(r - 0.025, 0.020) + 0.36 * flank(0.46 * r, 0.030)
                - flank(r + 0.026, 0.024)
            )
            center_hint = 0.55 + 0.15 * (depth - 0.43)
            prior = -0.5 * (
                ((centers[:, None, None] - center_hint) / 0.082).square()
                + ((tilts[None, :, None] - 0.15) / 0.40).square()
                + ((sizes[None, None, :] - 0.223) / 0.11).square()
                + ((depth - 0.43) / 0.095) ** 2
            )
            biases[j].copy_((prior / 32.0).unsqueeze(-1).expand(-1, -1, -1, 2))
        model.wall_pair.weight.copy_(32.0 * w.new_tensor([[0.71, 0.29], [0.29, 0.71]]))
        model.diameter.weight.copy_(sizes.view(1, 10))
        model.diameter_pair.weight.copy_(w.new_tensor([[1.0], [-1.0]]))

        # Whole-cavity templates: two curved side walls, plus a weaker
        # projection for the apical cap and basal ends of the walls.
        centers = w.new_tensor([0.39, 0.44, 0.49, 0.54, 0.59, 0.64, 0.69])
        tilts = w.new_tensor([-0.20, 0.12, 0.44])
        widths = w.new_tensor([0.103, 0.149, 0.195, 0.241, 0.287, 0.333, 0.379, 0.425])
        lengths = w.new_tensor([0.286, 0.386, 0.486, 0.586])
        ww = widths.view(1, 1, 8, 1, 1, 1)
        ll = lengths.view(1, 1, 1, 4, 1, 1)
        cx = centers.view(7, 1, 1, 1, 1, 1)
        slope = tilts.view(1, 3, 1, 1, 1, 1)
        norm = (1 + slope.square()).sqrt()
        perp = (x - cx - slope * (y - 0.43)) / norm
        bank = model.shape_bank.weight.view(4, 7, 3, 8, 4, 3, 28, 28)
        biases = model.shape_bank.bias.view(4, 7, 3, 8, 4, 3)
        temp = 44.0

        for j, apex in enumerate((0.119, 0.177, 0.235, 0.293)):
            along = (y - apex) * norm + slope * perp
            u = along / ll
            r = 0.5 * ww * (1.0 - ((u - 0.69) / 0.69).square()).clamp(0.015, 1).sqrt()
            window = (
                torch.sigmoid((u - 0.07) / 0.046)
                * torch.sigmoid((0.97 - u) / 0.045)
                * gaussian((u - 0.53) / 0.43)
            )
            for k, sign in enumerate((-1.0, 1.0)):
                pside = perp * sign
                inner = unit_mass(window * gaussian((pside - r + 0.027) / 0.021))
                core = unit_mass(window * gaussian((pside - 0.50 * r) / 0.030))
                outer = unit_mass(window * gaussian((pside - r - 0.023) / 0.022))
                bank[j, :, :, :, :, k].copy_(0.73 * inner + 0.27 * core - outer)

            tip = 0.69 * ll * (1.0 - (1.0 - (2.0 * perp / ww).square()).clamp(0, 1).sqrt())
            tip_window = gaussian(perp / (0.195 * ww))
            base_window = gaussian((perp.abs() / ww - 0.26) / 0.15)
            cap = (
                unit_mass(tip_window * gaussian((along - tip - 0.032) / 0.026))
                - unit_mass(tip_window * gaussian((along - tip + 0.018) / 0.023))
            )
            base = (
                unit_mass(base_window * gaussian((along - ll + 0.034) / 0.029))
                - unit_mass(base_window * gaussian((along - ll - 0.005) / 0.025))
            )
            bank[j, :, :, :, :, 2].copy_(0.48 * cap + 0.52 * base)
            prior = -0.5 * (
                ((centers[:, None, None, None] - 0.542) / 0.080).square()
                + ((tilts[None, :, None, None] - 0.14) / 0.36).square()
                + ((widths[None, None, :, None] - 0.239) / 0.107).square()
                + ((lengths[None, None, None, :] - 0.440) / 0.122).square()
                + ((apex - 0.206) / 0.076) ** 2
            )
            biases[j].copy_((prior / temp).unsqueeze(-1).expand(-1, -1, -1, -1, 3))

        model.shape_mix.weight.copy_(temp * w.new_tensor([
            [0.56, 0.26, 0.18], [0.26, 0.56, 0.18],
        ]))
        # Diameter-equivalent size of a prolate cavity, in image units.
        size = 0.80 * (widths[:, None].square() * lengths[None, :]).pow(1.0 / 3.0)
        model.shape_size.weight.copy_(size.reshape(1, 32))
        model.shape_pair.weight.copy_(w.new_tensor([[1.0], [-1.0]]))

        normal = w.new_zeros(50)
        for i, mix in enumerate((0.70, 0.30)):
            normal[i] = mix * math.pow(0.5, 1.0 / 1.75)
            normal[i + 22] = mix
        normal[2:22] = 0.36 / 20
        normal[24:44] = 0.36 / 20
        offset = 0.70 * 0.034 + 0.30 * 0.043 - 0.36 * 0.145 - 0.037
        for i, weight, fraction, intercept in (
            (44, 0.78, 0.67, 0.040),
            (46, 1.35, 0.64, 0.038),
            (48, 1.75, 0.66, 0.041),
        ):
            normal[i] = weight * fraction
            normal[i + 1] = weight
            offset += weight * intercept

        model.clip_readout.weight.copy_(8.0 * torch.stack((normal, -normal)))
        model.clip_readout.bias.copy_(8.0 * w.new_tensor([offset, -offset]))
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `ef`: balanced accuracy 0.723 (chance 0.500), accuracy 0.723
AUROC of your `reduced_ef` probability: 0.783 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
normal_ef        0.707                         145
reduced_ef       0.740                         155
Confusion matrix (rows: true class, columns: your prediction):
                   normal_ef    reduced_ef
normal_ef                106            44
reduced_ef                39           111
```

</details>

<details><summary>Code written: model.py</summary>

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class _EFNet(nn.Module):
    def __init__(self):
        super().__init__()
        n = 28 * 28
        self.pool = nn.AvgPool2d(8, stride=8)
        self.embedding = nn.Linear(n, 2 * n)
        self.spatial = nn.Conv2d(2, 2, 3, padding=1, groups=2)
        self.frame_readout = nn.Linear(2 * n, 44, bias=False)

        self.profile_mix = nn.Conv2d(2, 1, 1, bias=False)
        self.profiles = nn.Linear(n, 4 * 7 * 8 * 2)
        self.pair_mix = nn.Linear(2, 2, bias=False)
        self.width_readout = nn.Linear(7 * 8, 1, bias=False)
        self.depth_readout = nn.Linear(4, 2, bias=False)

        self.wall_bank = nn.Linear(n, 108 * 10 * 2)
        self.wall_pair = nn.Linear(2, 2, bias=False)
        self.diameter = nn.Linear(10, 1, bias=False)
        self.diameter_pair = nn.Linear(1, 2, bias=False)

        # 84 poses; at each pose, 8 widths x 4 lengths.
        self.shape_bank = nn.Linear(n, 84 * 32 * 3)
        self.shape_mix = nn.Linear(3, 2, bias=False)
        self.shape_size = nn.Linear(32, 1, bias=False)
        self.shape_pair = nn.Linear(1, 2, bias=False)

        self.clip_readout = nn.Linear(50, 2)

    def forward(self, x):
        b = x.shape[0]
        h = self.pool(x.reshape(-1, 1, 224, 224)).flatten(1)
        h = torch.sigmoid(self.embedding(h)).reshape(-1, 2, 28, 28)
        h = F.relu(self.spatial(h))
        regional = self.frame_readout(h.flatten(1)).reshape(b, 16, 44)
        p = self.profile_mix(h).flatten(1)

        local = self.profiles(p).reshape(-1, 4, 56, 2)
        local = self.pair_mix(local).amin(dim=-1)
        local = self.width_readout(F.softmax(local, dim=-1)).squeeze(-1)
        local = self.depth_readout(local).reshape(b, 16, 2)

        walls = self.wall_bank(p).reshape(b, 16, 108, 10, 2)
        scores = self.wall_pair(walls).amin(dim=-1)
        widths = self.diameter(F.softmax(scores, dim=-1)).squeeze(-1)
        pose = F.softmax(torch.logsumexp(scores, dim=-1).mean(dim=1), dim=-1)
        coherent = self.diameter_pair(torch.bmm(widths, pose.unsqueeze(-1)))

        shapes = self.shape_bank(p).reshape(b, 16, 84, 32, 3)
        scores = self.shape_mix(shapes).amin(dim=-1)
        sizes = self.shape_size(F.softmax(scores, dim=-1)).squeeze(-1)
        pose = F.softmax(torch.logsumexp(scores, dim=-1).mean(dim=1), dim=-1)
        shape = self.shape_pair(torch.bmm(sizes, pose.unsqueeze(-1)))
        shape = shape.topk(2, dim=1).values.mean(dim=1)

        h = torch.cat((regional, local, coherent), dim=-1).amax(dim=1)
        return self.clip_readout(torch.cat((h, shape), dim=-1))


def build_model() -> nn.Module:
    model = _EFNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        w = model.embedding.weight
        n = 28 * 28
        q = (torch.arange(28, device=w.device, dtype=w.dtype) + 0.5) / 28
        y, x = torch.meshgrid(q, q, indexing="ij")

        def unit_mass(g):
            return g / g.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12)

        def gaussian(t):
            return torch.exp(-0.5 * t.square())

        ref = unit_mass(
            gaussian((x - 0.50) / 0.19) * gaussian((y - 0.52) / 0.22)
        ).flatten()
        for c, (gain, relative, bias) in enumerate((
            (40.0, 0.72, 0.008), (24.0, 1.04, 0.004),
        )):
            block = w[c * n:(c + 1) * n]
            block.copy_((gain * relative * ref).expand_as(block))
            block.diagonal().sub_(gain)
            model.embedding.bias[c * n:(c + 1) * n].fill_(gain * bias)

        k = w.new_tensor([1.0, 2.0, 1.0])
        model.spatial.weight.copy_(
            (torch.outer(k, k) / 16.0).view(1, 1, 3, 3).expand(2, 1, 3, 3)
        )
        model.spatial.bias.copy_(w.new_tensor([-0.30, -0.12]))
        read = model.frame_readout.weight

        def set_region(i, region, first, second):
            r = unit_mass(region).flatten()
            read[i, :n].copy_(first * r)
            read[i, n:].copy_(second * r)
            read[i + 22].copy_(-read[i])

        for i, (cx, cy, rx, ry) in enumerate((
            (0.500, 0.430, 0.155, 0.245),
            (0.540, 0.435, 0.145, 0.202),
        )):
            axis = cx + 0.06 * (y - cy)
            width = rx * (1.0 + 0.65 * (y - cy))
            set_region(i, torch.exp(-0.5 * (
                ((x - axis) / width).pow(4) + ((y - cy) / ry).pow(4)
            )), 1.0, 0.0)

        i = 2
        for cy in (0.29, 0.40, 0.51, 0.60):
            for lateral in (-0.15, -0.075, 0.0, 0.075, 0.15):
                cx = 0.535 + 0.08 * (cy - 0.43)
                cx += lateral * (1.0 + 0.90 * (cy - 0.43))
                patch = gaussian((x - cx) / 0.044) * gaussian((y - cy) / 0.054)
                set_region(i, patch, 0.64, 0.36)
                i += 1

        model.profile_mix.weight.copy_(w.new_tensor([0.38, 0.62]).view(1, 2, 1, 1))
        depths = w.new_tensor([0.30, 0.385, 0.465, 0.545])
        centers = w.new_tensor([0.400, 0.445, 0.490, 0.535, 0.580, 0.625, 0.670])
        sizes = w.new_tensor([0.090, 0.135, 0.180, 0.225, 0.270, 0.315, 0.360, 0.405])
        cy = depths.view(4, 1, 1, 1, 1, 1)
        cx = centers.view(1, 7, 1, 1, 1, 1)
        radius = sizes.view(1, 1, 8, 1, 1, 1) / 2
        side = w.new_tensor([-1.0, 1.0]).view(1, 1, 1, 2, 1, 1)
        dy = y - cy
        axis = cx + 0.06 * dy
        r = radius + 0.11 * dy

        def stripe(distance, sigma):
            return unit_mass(
                gaussian((x - axis - side * distance) / sigma) * gaussian(dy / 0.039)
            )

        templates = (
            0.72 * stripe(r - 0.026, 0.022) + 0.28 * stripe(0.42 * r, 0.029)
            - stripe(r + 0.027, 0.023)
        )
        model.profiles.weight.copy_(templates.reshape(-1, n))
        preferred_center = 0.535 + 0.08 * (depths - 0.43)
        preferred_size = w.new_tensor([0.190, 0.222, 0.242, 0.246])
        prior = -0.5 * (
            ((centers[None, :, None] - preferred_center[:, None, None]) / 0.075).square()
            + ((sizes[None, None, :] - preferred_size[:, None, None]) / 0.095).square()
        )
        model.profiles.bias.copy_(
            (prior / 24.0).unsqueeze(-1).expand(4, 7, 8, 2).reshape(-1)
        )
        model.pair_mix.weight.copy_(24.0 * w.new_tensor([[0.66, 0.34], [0.34, 0.66]]))
        model.width_readout.weight.copy_(sizes.repeat(7).view(1, 56))
        dw = w.new_tensor([0.19, 0.33, 0.32, 0.16])
        model.depth_readout.weight.copy_(torch.stack((dw, -dw)))

        centers = w.new_tensor([0.38, 0.42, 0.46, 0.50, 0.54, 0.58, 0.62, 0.66, 0.70])
        tilts = w.new_tensor([-0.14, 0.16, 0.46])
        sizes = w.new_tensor([0.072, 0.112, 0.152, 0.192, 0.232,
                              0.272, 0.312, 0.352, 0.392, 0.432])
        cx = centers.view(9, 1, 1, 1, 1, 1)
        slope = tilts.view(1, 3, 1, 1, 1, 1)
        radius = sizes.view(1, 1, 10, 1, 1, 1) / 2
        bank = model.wall_bank.weight.view(4, 9, 3, 10, 2, 28, 28)
        biases = model.wall_bank.bias.view(4, 9, 3, 10, 2)
        for j, depth in enumerate((0.33, 0.40, 0.47, 0.54)):
            dy = y - depth
            axis = cx + slope * dy
            r = radius * (1.0 + 1.15 * dy - 6.5 * dy.square()).clamp(0.48, 1.10)

            def flank(distance, sigma):
                return unit_mass(
                    gaussian((x - axis - side * distance) / sigma) * gaussian(dy / 0.077)
                )

            bank[j].copy_(
                0.64 * flank(r - 0.025, 0.020) + 0.36 * flank(0.46 * r, 0.030)
                - flank(r + 0.026, 0.024)
            )
            center_hint = 0.55 + 0.15 * (depth - 0.43)
            prior = -0.5 * (
                ((centers[:, None, None] - center_hint) / 0.082).square()
                + ((tilts[None, :, None] - 0.15) / 0.40).square()
                + ((sizes[None, None, :] - 0.223) / 0.11).square()
                + ((depth - 0.43) / 0.095) ** 2
            )
            biases[j].copy_((prior / 32.0).unsqueeze(-1).expand(-1, -1, -1, 2))
        model.wall_pair.weight.copy_(32.0 * w.new_tensor([[0.71, 0.29], [0.29, 0.71]]))
        model.diameter.weight.copy_(sizes.view(1, 10))
        model.diameter_pair.weight.copy_(w.new_tensor([[1.0], [-1.0]]))

        # Whole-cavity templates: two curved side walls, plus a weaker
        # projection for the apical cap and basal ends of the walls.
        centers = w.new_tensor([0.39, 0.44, 0.49, 0.54, 0.59, 0.64, 0.69])
        tilts = w.new_tensor([-0.20, 0.12, 0.44])
        widths = w.new_tensor([0.103, 0.149, 0.195, 0.241, 0.287, 0.333, 0.379, 0.425])
        lengths = w.new_tensor([0.286, 0.386, 0.486, 0.586])
        ww = widths.view(1, 1, 8, 1, 1, 1)
        ll = lengths.view(1, 1, 1, 4, 1, 1)
        cx = centers.view(7, 1, 1, 1, 1, 1)
        slope = tilts.view(1, 3, 1, 1, 1, 1)
        norm = (1 + slope.square()).sqrt()
        perp = (x - cx - slope * (y - 0.43)) / norm
        bank = model.shape_bank.weight.view(4, 7, 3, 8, 4, 3, 28, 28)
        biases = model.shape_bank.bias.view(4, 7, 3, 8, 4, 3)
        temp = 44.0

        for j, apex in enumerate((0.119, 0.177, 0.235, 0.293)):
            along = (y - apex) * norm + slope * perp
            u = along / ll
            r = 0.5 * ww * (1.0 - ((u - 0.69) / 0.69).square()).clamp(0.015, 1).sqrt()
            window = (
                torch.sigmoid((u - 0.07) / 0.046)
                * torch.sigmoid((0.97 - u) / 0.045)
                * gaussian((u - 0.53) / 0.43)
            )
            for k, sign in enumerate((-1.0, 1.0)):
                pside = perp * sign
                inner = unit_mass(window * gaussian((pside - r + 0.027) / 0.021))
                core = unit_mass(window * gaussian((pside - 0.50 * r) / 0.030))
                outer = unit_mass(window * gaussian((pside - r - 0.023) / 0.022))
                bank[j, :, :, :, :, k].copy_(0.73 * inner + 0.27 * core - outer)

            tip = 0.69 * ll * (1.0 - (1.0 - (2.0 * perp / ww).square()).clamp(0, 1).sqrt())
            tip_window = gaussian(perp / (0.195 * ww))
            base_window = gaussian((perp.abs() / ww - 0.26) / 0.15)
            cap = (
                unit_mass(tip_window * gaussian((along - tip - 0.032) / 0.026))
                - unit_mass(tip_window * gaussian((along - tip + 0.018) / 0.023))
            )
            base = (
                unit_mass(base_window * gaussian((along - ll + 0.034) / 0.029))
                - unit_mass(base_window * gaussian((along - ll - 0.005) / 0.025))
            )
            bank[j, :, :, :, :, 2].copy_(0.48 * cap + 0.52 * base)
            prior = -0.5 * (
                ((centers[:, None, None, None] - 0.542) / 0.080).square()
                + ((tilts[None, :, None, None] - 0.14) / 0.36).square()
                + ((widths[None, None, :, None] - 0.239) / 0.107).square()
                + ((lengths[None, None, None, :] - 0.440) / 0.122).square()
                + ((apex - 0.206) / 0.076) ** 2
            )
            biases[j].copy_((prior / temp).unsqueeze(-1).expand(-1, -1, -1, -1, 3))

        model.shape_mix.weight.copy_(temp * w.new_tensor([
            [0.56, 0.26, 0.18], [0.26, 0.56, 0.18],
        ]))
        # Diameter-equivalent size of a prolate cavity, in image units.
        size = 0.80 * (widths[:, None].square() * lengths[None, :]).pow(1.0 / 3.0)
        model.shape_size.weight.copy_(size.reshape(1, 32))
        model.shape_pair.weight.copy_(w.new_tensor([[1.0], [-1.0]]))

        normal = w.new_zeros(50)
        for i, mix in enumerate((0.70, 0.30)):
            normal[i] = mix * math.pow(0.5, 1.0 / 1.75)
            normal[i + 22] = mix
        normal[2:22] = 0.36 / 20
        normal[24:44] = 0.36 / 20
        offset = 0.70 * 0.034 + 0.30 * 0.043 - 0.36 * 0.145 - 0.037
        for i, weight, fraction, intercept in (
            (44, 0.78, 0.67, 0.040),
            (46, 1.35, 0.64, 0.038),
            (48, 1.75, 0.66, 0.041),
        ):
            normal[i] = weight * fraction
            normal[i + 1] = weight
            offset += weight * intercept

        model.clip_readout.weight.copy_(8.0 * torch.stack((normal, -normal)))
        model.clip_readout.bias.copy_(8.0 * w.new_tensor([offset, -offset]))
```

</details>
