# Programming · open_torch_exp4_ef · Claude Fable 5.2

|  |  |
|---|---|
| Experiment | open_torch_exp4_ef |
| Arm / run | random/ef_bin_fable_20261126T041043Z_5e4500_seed0 |
| Writer | Claude Fable 5.2 |
| Task | ef_bin |

## Test AUROC by round

| Test set | Round | AUROC |
|---|---|---|
| ef_echonet | 0 | 0.49 |

## Round 0

<details><summary>Code written: model.py</summary>

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

T = 32          # frames
THR = 0.15      # intensity below which a (blurred) pixel counts as blood pool
TAU = 0.10      # motion / cavity ratio threshold
GAIN = 40.0     # logit scale


class EFNet(nn.Module):
    def __init__(self):
        super().__init__()
        # per-frame blur + soft dark threshold (blood pool indicator)
        self.dark = nn.Conv2d(T, T, kernel_size=8, stride=8, groups=T, bias=True)
        self.pool = nn.AvgPool2d(2)
        # temporal deviation from mean (pos / neg parts) + temporal mean
        self.temporal = nn.Conv2d(T, 2 * T + 1, kernel_size=1, bias=True)
        # collapse to [motion map, mean-darkness map]
        self.reduce = nn.Conv2d(2 * T + 1, 2, kernel_size=1, bias=False)
        # spatially weighted readout to logits
        self.fc = nn.Linear(2 * 14 * 14, 2, bias=True)

    def forward(self, x):
        x = x.float()
        d = F.relu(self.dark(x))          # (B,32,28,28) darkness in [0,1]
        d = self.pool(d)                  # (B,32,14,14) local cavity fraction
        h = F.relu(self.temporal(d))      # (B,65,14,14)
        m = self.reduce(h)                # (B,2,14,14)
        return self.fc(m.flatten(1))      # (B,2)


def build_model() -> nn.Module:
    return EFNet()


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        # darkness = ReLU(1 - mean8x8(x) / THR)
        model.dark.weight.fill_(-1.0 / (64.0 * THR))
        model.dark.bias.fill_(1.0)

        # temporal layer
        W = torch.zeros(2 * T + 1, T)
        eye = torch.eye(T)
        mean = torch.full((T, T), 1.0 / T)
        W[:T] = eye - mean            # positive deviations
        W[T:2 * T] = -(eye - mean)    # negative deviations
        W[2 * T] = 1.0 / T            # temporal mean
        model.temporal.weight.copy_(W.view(2 * T + 1, T, 1, 1))
        model.temporal.bias.zero_()

        # reduce: channel 0 = mean abs deviation (motion), channel 1 = mean darkness
        R = torch.zeros(2, 2 * T + 1)
        R[0, :2 * T] = 1.0 / T
        R[1, 2 * T] = 1.0
        model.reduce.weight.copy_(R.view(2, 2 * T + 1, 1, 1))

        # Gaussian ROI over the expected LV region (upper-centre of the sector)
        n = 14
        cy, cx, sy, sx = 0.42, 0.50, 0.17, 0.20
        g = torch.zeros(n, n)
        for i in range(n):
            for j in range(n):
                y = (i + 0.5) / n
                xx = (j + 0.5) / n
                g[i, j] = math.exp(-0.5 * (((y - cy) / sy) ** 2 + ((xx - cx) / sx) ** 2))
        g = g / g.sum()
        gf = g.flatten()

        Wfc = torch.zeros(2, 2 * n * n)
        # logit for reduced EF: GAIN * (TAU * D - M)
        Wfc[1, :n * n] = -GAIN * gf
        Wfc[1, n * n:] = GAIN * TAU * gf
        model.fc.weight.copy_(Wfc)
        model.fc.bias.zero_()
```

</details>
