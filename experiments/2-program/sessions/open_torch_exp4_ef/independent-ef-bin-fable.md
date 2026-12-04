# Programming · open_torch_exp4_ef · Claude Fable 5.2

|  |  |
|---|---|
| Experiment | open_torch_exp4_ef |
| Arm / run | independent/ef_bin_fable_20261126T041043Z_5e4500 |
| Writer | Claude Fable 5.2 |
| Task | ef_bin |

## Test AUROC by round

| Test set | Round | AUROC |
|---|---|---|
| ef_echonet | 0 | 0.67 |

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

**Approach:** Since no training is allowed, I hand-set the weights so the network measures how much the dark blood-pool area changes over time relative to its average size. This is a proxy for fractional area change, which tracks ejection fraction. The thresholds and the assumed left-ventricle location are my own estimates and have not been tested on any data, so accuracy is unknown.

1. **Darkness map:** a per-frame 8×8 stride-8 convolution with ReLU computes `ReLU(1 - blur(x)/0.15)`, a soft "blood pool" indicator on a 28×28 grid, then average-pooled to 14×14.
2. **Temporal deviation:** a 1×1 convolution over the 32 frame-channels outputs each frame's deviation from the temporal mean (both signs, so ReLU gives the absolute value) plus the temporal mean itself.
3. **Summary maps:** a second 1×1 convolution reduces these to two maps: M, the temporal mean absolute deviation of darkness (wall motion / cavity area change), and D, the mean darkness (cavity size).
4. **Decision:** a linear layer applies a Gaussian window over the assumed left-ventricle region (centre, slightly above the middle) and outputs `logit_reduced = k·(τ·D − M)` with τ = 0.10, and `logit_normal = 0`. Little cavity change relative to cavity size therefore predicts reduced EF.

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
