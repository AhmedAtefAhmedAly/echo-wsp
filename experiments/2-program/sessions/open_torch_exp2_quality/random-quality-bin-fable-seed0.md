# Programming · open_torch_exp2_quality · Claude Fable 5.2

|  |  |
|---|---|
| Experiment | open_torch_exp2_quality |
| Arm / run | random/quality_bin_fable_20261126T040934Z_6c9aa8_seed0 |
| Writer | Claude Fable 5.2 |
| Task | quality_bin |

## Test AUROC by round

| Test set | Round | AUROC |
|---|---|---|
| quality_camus | 0 | 0.57 |
| quality_private | 0 | 0.59 |

## Round 0

<details><summary>Code written: model.py</summary>

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class EchoQualityNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Layer 1: speckle-suppressing spatial down-sampling (8x8 average), per frame
        self.pool_conv = nn.Conv3d(1, 1, kernel_size=(1, 8, 8), stride=(1, 8, 8), bias=True)
        # Layer 2: coarse-scale oriented edge detectors (+/-x, +/-y) + brightness channel
        self.feat_conv = nn.Conv3d(1, 5, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=True)
        # Global pooling over time and space
        self.gap = nn.AdaptiveAvgPool3d(1)
        # Classifier: structural contrast relative to brightness
        self.fc = nn.Linear(5, 2, bias=True)

    def forward(self, x):
        x = x.unsqueeze(1)                 # (B, 1, 32, 224, 224)
        x = self.pool_conv(x)              # (B, 1, 32, 28, 28)
        x = F.relu(self.feat_conv(x))      # (B, 5, 32, 28, 28)
        x = self.gap(x).flatten(1)         # (B, 5)
        return self.fc(x)                  # (B, 2)


def build_model() -> nn.Module:
    return EchoQualityNet()


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        # 8x8 box average
        model.pool_conv.weight.fill_(1.0 / 64.0)
        model.pool_conv.bias.zero_()

        # Sobel-style kernels normalised so the response equals a smoothed central difference
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0],
                                [-2.0, 0.0, 2.0],
                                [-1.0, 0.0, 1.0]]) / 4.0
        sobel_y = sobel_x.t().contiguous()
        ident = torch.zeros(3, 3)
        ident[1, 1] = 1.0

        w = torch.zeros(5, 1, 1, 3, 3)
        w[0, 0, 0] = sobel_x
        w[1, 0, 0] = -sobel_x
        w[2, 0, 0] = sobel_y
        w[3, 0, 0] = -sobel_y
        w[4, 0, 0] = ident
        model.feat_conv.weight.copy_(w)
        model.feat_conv.bias.zero_()

        # Decision: good if coarse edge energy (|gx|+|gy|) exceeds alpha * mean brightness
        alpha = 0.75
        scale = 25.0  # each logit gets +/- scale * (E - alpha*M); difference = 2*scale*(...)
        fc_w = torch.zeros(2, 5)
        fc_w[0, :4] = scale
        fc_w[0, 4] = -scale * alpha
        fc_w[1, :4] = -scale
        fc_w[1, 4] = scale * alpha
        model.fc.weight.copy_(fc_w)
        model.fc.bias.zero_()
```

</details>
