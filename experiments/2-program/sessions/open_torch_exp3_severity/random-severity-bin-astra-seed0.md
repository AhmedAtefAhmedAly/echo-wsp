# Programming · open_torch_exp3_severity · GPT-6.2-astra

|  |  |
|---|---|
| Experiment | open_torch_exp3_severity |
| Arm / run | random/severity_bin_astra_20261126T040948Z_c4f7f3_seed0 |
| Writer | GPT-6.2-astra |
| Task | severity_bin |

## Test AUROC by round

| Test set | Round | AUROC |
|---|---|---|
| severity_as | 0 | 0.47 |
| severity_mr | 0 | 0.49 |
| severity_tr | 0 | 0.48 |

## Round 0

<details><summary>Code written: model.py</summary>

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _EchoNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        in_channels = 1
        for out_channels, kernel, stride in (
            (12, (3, 7, 7), (2, 4, 4)),
            (24, (3, 3, 3), (1, 2, 2)),
            (48, (3, 3, 3), (2, 2, 2)),
            (80, (3, 3, 3), (2, 2, 2)),
        ):
            layers.extend([
                nn.Conv3d(
                    in_channels, out_channels, kernel_size=kernel,
                    stride=stride, padding=tuple(k // 2 for k in kernel),
                    bias=False,
                ),
                nn.GroupNorm(4, out_channels),
                nn.SiLU(),
            ])
            in_channels = out_channels

        self.encoder = nn.Sequential(*layers, nn.AdaptiveAvgPool3d(1))
        self.projection = nn.Linear(80, 64)
        self.heads = nn.ModuleDict({
            valve: nn.Linear(64, 2) for valve in ("as", "mr", "tr")
        })

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        # (batch, frames, height, width) -> (batch, channel, time, height, width)
        features = self.encoder(x.unsqueeze(1)).flatten(1)
        features = F.silu(self.projection(features))
        # Column 0: below_moderate; column 1: moderate_plus.
        return {valve: head(features).float() for valve, head in self.heads.items()}


def build_model() -> nn.Module:
    model = _EchoNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    generator = torch.Generator(device="cpu").manual_seed(31907)
    with torch.no_grad():
        for layer in model.modules():
            if isinstance(layer, (nn.Conv3d, nn.Linear)):
                fan_in = math.prod(layer.weight.shape[1:])
                samples = torch.randn(
                    layer.weight.shape, generator=generator,
                    device="cpu", dtype=torch.float32,
                )
                layer.weight.copy_(samples * math.sqrt(2.0 / fan_in))
                if layer.bias is not None:
                    layer.bias.zero_()
            elif isinstance(layer, nn.GroupNorm):
                layer.weight.fill_(1.0)
                layer.bias.zero_()
```

</details>
