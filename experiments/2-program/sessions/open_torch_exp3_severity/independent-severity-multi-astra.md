# Programming · open_torch_exp3_severity · GPT-6.2-astra

|  |  |
|---|---|
| Experiment | open_torch_exp3_severity |
| Arm / run | independent/severity_multi_astra_20261126T041006Z_4a96bb |
| Writer | GPT-6.2-astra |
| Task | severity_multi |

## Test AUROC by round

| Test set | Round | AUROC |
|---|---|---|
| severity_as | 0 | 0.48 |
| severity_mr | 0 | 0.50 |
| severity_tr | 0 | 0.45 |

## Round 0

<details><summary>Prompt</summary>

Write a PyTorch neural network and all of its weights from scratch for echocardiography valvular severity grading.

TASK.
Predict graded valvular disease severity simultaneously for aortic stenosis (`as`), mitral regurgitation (`mr`), and tricuspid regurgitation (`tr`):
  head "as": 0=Normal, 1=Mild, 2=Moderate, 3=Severe
  head "mr": 0=Normal, 1=Trace, 2=Mild, 3=Moderate, 4=Severe
  head "tr": 0=Normal, 1=Trace, 2=Mild, 3=Moderate, 4=Severe

INPUT AND OUTPUT.
- The model receives 32 frames from an echocardiography clip as a `torch.float32` tensor `x` of shape `(B, 32, 224, 224)` with values in `[0, 1]`.
- `model(x)` must return a `dict[str, torch.Tensor]` with keys `"as"` of shape `(B, 4)`, `"mr"` of shape `(B, 5)`, and `"tr"` of shape `(B, 5)`, each containing `torch.float32` class logits in the order above.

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

The network uses a shared spatiotemporal encoder and a separate ordinal head for each valve. The fixed weights encode grade ordering, but they do not establish which echo findings correspond to each grade. This is an executable baseline, not a clinically validated grader.

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ValveNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        in_channels = 1
        for channels, spatial_stride, temporal_stride in (
            (16, 4, 2),
            (32, 2, 2),
            (64, 2, 2),
            (96, 2, 1),
        ):
            layers.extend([
                nn.Conv3d(
                    in_channels, channels,
                    kernel_size=(1, 5, 5),
                    stride=(1, spatial_stride, spatial_stride),
                    padding=(0, 2, 2), bias=False,
                ),
                nn.GroupNorm(4, channels),
                nn.SiLU(),
                nn.Conv3d(
                    channels, channels,
                    kernel_size=(3, 1, 1),
                    stride=(temporal_stride, 1, 1),
                    padding=(1, 0, 0), bias=False,
                ),
                nn.GroupNorm(4, channels),
                nn.SiLU(),
            ])
            in_channels = channels

        self.encoder = nn.Sequential(*layers)
        self.norm = nn.LayerNorm(in_channels)
        self.heads = nn.ModuleDict({
            valve: nn.Sequential(
                nn.Linear(in_channels, 1, bias=False),
                nn.Linear(1, grades),
            )
            for valve, grades in (("as", 4), ("mr", 5), ("tr", 5))
        })

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.encoder(x.unsqueeze(1))  # (B, C, T, H, W)
        pooled = F.adaptive_avg_pool3d(features, 1).flatten(1)
        embedding = self.norm(pooled)
        return {valve: head(embedding).float()
                for valve, head in self.heads.items()}


def build_model() -> nn.Module:
    model = _ValveNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    # Generate on CPU so initialization does not depend on the model's device.
    rng = torch.Generator(device="cpu").manual_seed(70421)
    with torch.no_grad():
        for layer in model.encoder:
            if isinstance(layer, nn.Conv3d):
                fan_in = layer.in_channels * math.prod(layer.kernel_size)
                samples = torch.randn(
                    layer.weight.shape, generator=rng,
                    device="cpu", dtype=torch.float32,
                )
                layer.weight.copy_(samples * math.sqrt(2.0 / fan_in))
            elif isinstance(layer, nn.GroupNorm):
                layer.weight.fill_(1.0)
                layer.bias.zero_()

        model.norm.weight.fill_(1.0)
        model.norm.bias.zero_()

        for score, logits in model.heads.values():
            direction = torch.randn(
                score.weight.shape, generator=rng,
                device="cpu", dtype=torch.float32,
            )
            score.weight.copy_(F.normalize(direction, dim=1))

            # For scalar score s, logit k = 2*c_k*s - c_k^2.
            # Up to a class-independent term, this equals -(s - c_k)^2,
            # so increasing s moves the preferred grade upward.
            centers = torch.arange(
                logits.out_features, device="cpu", dtype=torch.float32,
            )
            centers -= (logits.out_features - 1) / 2.0
            logits.weight.copy_(2.0 * centers[:, None])
            logits.bias.copy_(-centers.square())
```


<details><summary>Code written: model.py</summary>

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ValveNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        in_channels = 1
        for channels, spatial_stride, temporal_stride in (
            (16, 4, 2),
            (32, 2, 2),
            (64, 2, 2),
            (96, 2, 1),
        ):
            layers.extend([
                nn.Conv3d(
                    in_channels, channels,
                    kernel_size=(1, 5, 5),
                    stride=(1, spatial_stride, spatial_stride),
                    padding=(0, 2, 2), bias=False,
                ),
                nn.GroupNorm(4, channels),
                nn.SiLU(),
                nn.Conv3d(
                    channels, channels,
                    kernel_size=(3, 1, 1),
                    stride=(temporal_stride, 1, 1),
                    padding=(1, 0, 0), bias=False,
                ),
                nn.GroupNorm(4, channels),
                nn.SiLU(),
            ])
            in_channels = channels

        self.encoder = nn.Sequential(*layers)
        self.norm = nn.LayerNorm(in_channels)
        self.heads = nn.ModuleDict({
            valve: nn.Sequential(
                nn.Linear(in_channels, 1, bias=False),
                nn.Linear(1, grades),
            )
            for valve, grades in (("as", 4), ("mr", 5), ("tr", 5))
        })

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.encoder(x.unsqueeze(1))  # (B, C, T, H, W)
        pooled = F.adaptive_avg_pool3d(features, 1).flatten(1)
        embedding = self.norm(pooled)
        return {valve: head(embedding).float()
                for valve, head in self.heads.items()}


def build_model() -> nn.Module:
    model = _ValveNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    # Generate on CPU so initialization does not depend on the model's device.
    rng = torch.Generator(device="cpu").manual_seed(70421)
    with torch.no_grad():
        for layer in model.encoder:
            if isinstance(layer, nn.Conv3d):
                fan_in = layer.in_channels * math.prod(layer.kernel_size)
                samples = torch.randn(
                    layer.weight.shape, generator=rng,
                    device="cpu", dtype=torch.float32,
                )
                layer.weight.copy_(samples * math.sqrt(2.0 / fan_in))
            elif isinstance(layer, nn.GroupNorm):
                layer.weight.fill_(1.0)
                layer.bias.zero_()

        model.norm.weight.fill_(1.0)
        model.norm.bias.zero_()

        for score, logits in model.heads.values():
            direction = torch.randn(
                score.weight.shape, generator=rng,
                device="cpu", dtype=torch.float32,
            )
            score.weight.copy_(F.normalize(direction, dim=1))

            # For scalar score s, logit k = 2*c_k*s - c_k^2.
            # Up to a class-independent term, this equals -(s - c_k)^2,
            # so increasing s moves the preferred grade upward.
            centers = torch.arange(
                logits.out_features, device="cpu", dtype=torch.float32,
            )
            centers -= (logits.out_features - 1) / 2.0
            logits.weight.copy_(2.0 * centers[:, None])
            logits.bias.copy_(-centers.square())
```

</details>
