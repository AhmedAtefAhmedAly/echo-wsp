# Programming · open_torch_exp4_ef · GPT-6.2-astra

|  |  |
|---|---|
| Experiment | open_torch_exp4_ef |
| Arm / run | independent/ef_bin_astra_20261126T041111Z_7ca79e |
| Writer | GPT-6.2-astra |
| Task | ef_bin |

## Test AUROC by round

| Test set | Round | AUROC |
|---|---|---|
| ef_echonet | 0 | 0.62 |

## Round 0

<details><summary>Prompt</summary>

Write a PyTorch neural network and all of its weights from scratch for echocardiography left ventricular ejection fraction (LVEF) classification.

TASK.
Classify left ventricular ejection fraction (LVEF) from each B-mode echocardiography clip into one of these 2 classes:
  0: normal_ef (LVEF >= 50%)
  1: reduced_ef (LVEF < 50%)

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

The network encodes a motion prior: stronger ventricular contraction tends to produce larger changes in wall-edge responses over a clip. Its weights are deterministic, but the decision boundary is not calibrated to 50% LVEF or validated for clinical use.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class _EFNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Conv3d(
            1, 16, kernel_size=(1, 9, 9), padding=(0, 4, 4), bias=False
        )
        self.readout = nn.Linear(2 * 16 * 7 * 7, 2, bias=False)

    def forward(self, x):
        z = F.avg_pool3d(x.unsqueeze(1), kernel_size=(2, 4, 4))
        z = F.relu(self.features(z))                         # (B, 16, 16, 56, 56)
        z = F.avg_pool3d(z, kernel_size=(1, 2, 2))
        peak = F.max_pool3d(z, kernel_size=(16, 1, 1))
        mean = F.avg_pool3d(z, kernel_size=(16, 1, 1))
        z = F.avg_pool3d(torch.cat((peak, mean), dim=1), (1, 4, 4))
        return self.readout(z.flatten(1))


def build_model() -> nn.Module:
    model = _EFNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        w = model.features.weight
        axis = torch.arange(-4, 5, device=w.device, dtype=w.dtype)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        filters = []
        mean_penalties = []

        # Two spatial scales, four edge orientations, and both polarities.
        # Zero DC response makes the features insensitive to a uniform
        # brightness offset away from the image boundary.
        for sigma, penalty in ((1.15, 1.45), (2.0, 1.30)):
            envelope = torch.exp(-(x.square() + y.square()) / (2 * sigma**2))
            for i in range(4):
                angle = i * math.pi / 4
                k = envelope * (math.cos(angle) * x + math.sin(angle) * y)
                k = k - k.mean()
                k = k / (0.5 * k.abs().sum())
                filters.extend((k, -k))
                mean_penalties.extend((penalty, penalty))
        w.copy_(torch.stack(filters)[:, None, None, :, :])

        # A broad spatial readout gives central anatomy more weight than
        # peripheral text and sector boundaries, without requiring a crop.
        t = torch.linspace(-1, 1, 7, device=w.device, dtype=w.dtype)
        v, u = torch.meshgrid(t, t, indexing="ij")
        spatial = torch.exp(-0.5 * ((u / 0.55).square() + (v / 0.72).square()))
        spatial = spatial / spatial.sum()

        # At a stationary edge, peak equals mean. An edge moving through
        # a location can give a strong peak with a smaller temporal mean.
        # The comparison is relative so uniform gain scales both terms.
        h = model.readout.weight.view(2, 2, 16, 7, 7)
        penalty = w.new_tensor(mean_penalties).view(16, 1, 1)
        h[0, 0].copy_((8.0 / 16) * spatial.expand(16, -1, -1))
        h[0, 1].copy_(-penalty * h[0, 0])
        h[1].copy_(-h[0])  # logits: [normal_ef, reduced_ef]
```


<details><summary>Code written: model.py</summary>

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class _EFNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Conv3d(
            1, 16, kernel_size=(1, 9, 9), padding=(0, 4, 4), bias=False
        )
        self.readout = nn.Linear(2 * 16 * 7 * 7, 2, bias=False)

    def forward(self, x):
        z = F.avg_pool3d(x.unsqueeze(1), kernel_size=(2, 4, 4))
        z = F.relu(self.features(z))                         # (B, 16, 16, 56, 56)
        z = F.avg_pool3d(z, kernel_size=(1, 2, 2))
        peak = F.max_pool3d(z, kernel_size=(16, 1, 1))
        mean = F.avg_pool3d(z, kernel_size=(16, 1, 1))
        z = F.avg_pool3d(torch.cat((peak, mean), dim=1), (1, 4, 4))
        return self.readout(z.flatten(1))


def build_model() -> nn.Module:
    model = _EFNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        w = model.features.weight
        axis = torch.arange(-4, 5, device=w.device, dtype=w.dtype)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        filters = []
        mean_penalties = []

        # Two spatial scales, four edge orientations, and both polarities.
        # Zero DC response makes the features insensitive to a uniform
        # brightness offset away from the image boundary.
        for sigma, penalty in ((1.15, 1.45), (2.0, 1.30)):
            envelope = torch.exp(-(x.square() + y.square()) / (2 * sigma**2))
            for i in range(4):
                angle = i * math.pi / 4
                k = envelope * (math.cos(angle) * x + math.sin(angle) * y)
                k = k - k.mean()
                k = k / (0.5 * k.abs().sum())
                filters.extend((k, -k))
                mean_penalties.extend((penalty, penalty))
        w.copy_(torch.stack(filters)[:, None, None, :, :])

        # A broad spatial readout gives central anatomy more weight than
        # peripheral text and sector boundaries, without requiring a crop.
        t = torch.linspace(-1, 1, 7, device=w.device, dtype=w.dtype)
        v, u = torch.meshgrid(t, t, indexing="ij")
        spatial = torch.exp(-0.5 * ((u / 0.55).square() + (v / 0.72).square()))
        spatial = spatial / spatial.sum()

        # At a stationary edge, peak equals mean. An edge moving through
        # a location can give a strong peak with a smaller temporal mean.
        # The comparison is relative so uniform gain scales both terms.
        h = model.readout.weight.view(2, 2, 16, 7, 7)
        penalty = w.new_tensor(mean_penalties).view(16, 1, 1)
        h[0, 0].copy_((8.0 / 16) * spatial.expand(16, -1, -1))
        h[0, 1].copy_(-penalty * h[0, 0])
        h[1].copy_(-h[0])  # logits: [normal_ef, reduced_ef]
```

</details>
