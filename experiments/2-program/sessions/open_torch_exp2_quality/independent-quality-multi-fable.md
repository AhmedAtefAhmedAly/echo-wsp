# Programming · open_torch_exp2_quality · Claude Fable 5.2

|  |  |
|---|---|
| Experiment | open_torch_exp2_quality |
| Arm / run | independent/quality_multi_fable_20261126T041127Z_4e47c4 |
| Writer | Claude Fable 5.2 |
| Task | quality_multi |

## Test AUROC by round

| Test set | Round | AUROC |
|---|---|---|
| quality_camus | 0 | 0.59 |

## Round 0

<details><summary>Prompt</summary>

Write a PyTorch neural network and all of its weights from scratch for echocardiography video image-quality grading.

TASK.
Classify the image quality of each B-mode echocardiography clip into one of these 3 classes:
  0: Good
  1: Medium
  2: Poor

INPUT AND OUTPUT.
- The model receives 32 frames from an echocardiography clip as a `torch.float32` tensor `x` of shape `(B, 32, 224, 224)` with values in `[0, 1]`.
- `model(x)` must return a `torch.float32` tensor of shape `(B, 3)` containing the class logits in the order `0..2` above.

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

This is a tiny hand-weighted 3D CNN that grades quality from edge strength relative to brightness. It has not been run or calibrated: with no data allowed, the class thresholds are back-of-envelope guesses.

- **Stem:** a 4×4 box filter with stride 4 reduces each frame to 56×56 and suppresses speckle.
- **Edges:** a 3×3×3 convolution applies temporally smoothed Sobel filters (both signs, x and y) and a binomial local mean.
- **Features:** a 1×1×1 convolution forms local brightness `m`, edge magnitude `e`, and a high-contrast-edge unit `u = ReLU(e - 0.35·m)`, which fires on crisp wall/cavity borders but not on haze or speckle.
- **Head:** global average pooling gives `M`, `E`, `U`, and a linear layer forms a gain-invariant score. Good needs `E + 2U > 0.55·M`, Poor needs `E + 2U < 0.40·M`, and Medium is the zero reference. Poor has a small negative bias so it is only predicted on clear evidence.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class EchoQualityNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Stem: 4x4 spatial aggregation per frame (speckle suppression / coarse scale)
        self.stem = nn.Conv3d(1, 1, kernel_size=(1, 4, 4), stride=(1, 4, 4), bias=True)
        # Spatio-temporal filters: +/-gx, +/-gy (temporally smoothed Sobel), local mean
        self.conv2 = nn.Conv3d(1, 5, kernel_size=3, padding=1,
                               padding_mode='replicate', bias=True)
        # 1x1x1 feature mixing: [local mean, edge magnitude, high-contrast edge]
        self.conv3 = nn.Conv3d(5, 3, kernel_size=1, bias=True)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Linear(3, 3)

    def forward(self, x):
        if x.dim() == 4:
            x = x.unsqueeze(1)  # (B, 1, T, H, W)
        x = x.float()
        x = F.relu(self.stem(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = self.pool(x).flatten(1)  # (B, 3) -> [M, E, U]
        return self.fc(x)


def build_model() -> nn.Module:
    return EchoQualityNet()


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        # ---- stem: box filter 4x4 ----
        model.stem.weight.fill_(1.0 / 16.0)
        model.stem.bias.zero_()

        # ---- conv2: temporally-smoothed Sobel pairs + binomial local mean ----
        t = torch.tensor([0.25, 0.5, 0.25])
        sob_x = torch.tensor([[-1.0, 0.0, 1.0],
                              [-2.0, 0.0, 2.0],
                              [-1.0, 0.0, 1.0]]) / 8.0
        sob_y = sob_x.t().contiguous()
        smooth = torch.tensor([[1.0, 2.0, 1.0],
                               [2.0, 4.0, 2.0],
                               [1.0, 2.0, 1.0]]) / 16.0

        def st(kernel2d):
            return t.view(3, 1, 1) * kernel2d.view(1, 3, 3)

        w2 = torch.zeros(5, 1, 3, 3, 3)
        w2[0, 0] = st(sob_x)
        w2[1, 0] = -st(sob_x)
        w2[2, 0] = st(sob_y)
        w2[3, 0] = -st(sob_y)
        w2[4, 0] = st(smooth)
        model.conv2.weight.copy_(w2)
        model.conv2.bias.zero_()

        # ---- conv3: m, e = |gx|+|gy|, u = relu(e - tau*m) ----
        tau = 0.35
        w3 = torch.zeros(3, 5, 1, 1, 1)
        w3[0, 4, 0, 0, 0] = 1.0                 # local mean
        w3[1, 0:4, 0, 0, 0] = 1.0               # edge magnitude
        w3[2, 0:4, 0, 0, 0] = 1.0               # high-contrast edges
        w3[2, 4, 0, 0, 0] = -tau
        model.conv3.weight.copy_(w3)
        model.conv3.bias.zero_()

        # ---- head: ordinal, gain-invariant thresholds on (E + 2U) / M ----
        k = 200.0
        r_good = 0.55
        r_poor = 0.40
        W = torch.zeros(3, 3)
        # features: [M, E, U]
        W[0] = torch.tensor([-k * r_good, k, 2.0 * k])    # Good
        W[1] = torch.tensor([0.0, 0.0, 0.0])              # Medium (reference)
        W[2] = torch.tensor([k * r_poor, -k, -2.0 * k])   # Poor
        model.fc.weight.copy_(W)
        model.fc.bias.copy_(torch.tensor([0.0, 0.0, -0.5]))
```


<details><summary>Code written: model.py</summary>

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class EchoQualityNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Stem: 4x4 spatial aggregation per frame (speckle suppression / coarse scale)
        self.stem = nn.Conv3d(1, 1, kernel_size=(1, 4, 4), stride=(1, 4, 4), bias=True)
        # Spatio-temporal filters: +/-gx, +/-gy (temporally smoothed Sobel), local mean
        self.conv2 = nn.Conv3d(1, 5, kernel_size=3, padding=1,
                               padding_mode='replicate', bias=True)
        # 1x1x1 feature mixing: [local mean, edge magnitude, high-contrast edge]
        self.conv3 = nn.Conv3d(5, 3, kernel_size=1, bias=True)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Linear(3, 3)

    def forward(self, x):
        if x.dim() == 4:
            x = x.unsqueeze(1)  # (B, 1, T, H, W)
        x = x.float()
        x = F.relu(self.stem(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = self.pool(x).flatten(1)  # (B, 3) -> [M, E, U]
        return self.fc(x)


def build_model() -> nn.Module:
    return EchoQualityNet()


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        # ---- stem: box filter 4x4 ----
        model.stem.weight.fill_(1.0 / 16.0)
        model.stem.bias.zero_()

        # ---- conv2: temporally-smoothed Sobel pairs + binomial local mean ----
        t = torch.tensor([0.25, 0.5, 0.25])
        sob_x = torch.tensor([[-1.0, 0.0, 1.0],
                              [-2.0, 0.0, 2.0],
                              [-1.0, 0.0, 1.0]]) / 8.0
        sob_y = sob_x.t().contiguous()
        smooth = torch.tensor([[1.0, 2.0, 1.0],
                               [2.0, 4.0, 2.0],
                               [1.0, 2.0, 1.0]]) / 16.0

        def st(kernel2d):
            return t.view(3, 1, 1) * kernel2d.view(1, 3, 3)

        w2 = torch.zeros(5, 1, 3, 3, 3)
        w2[0, 0] = st(sob_x)
        w2[1, 0] = -st(sob_x)
        w2[2, 0] = st(sob_y)
        w2[3, 0] = -st(sob_y)
        w2[4, 0] = st(smooth)
        model.conv2.weight.copy_(w2)
        model.conv2.bias.zero_()

        # ---- conv3: m, e = |gx|+|gy|, u = relu(e - tau*m) ----
        tau = 0.35
        w3 = torch.zeros(3, 5, 1, 1, 1)
        w3[0, 4, 0, 0, 0] = 1.0                 # local mean
        w3[1, 0:4, 0, 0, 0] = 1.0               # edge magnitude
        w3[2, 0:4, 0, 0, 0] = 1.0               # high-contrast edges
        w3[2, 4, 0, 0, 0] = -tau
        model.conv3.weight.copy_(w3)
        model.conv3.bias.zero_()

        # ---- head: ordinal, gain-invariant thresholds on (E + 2U) / M ----
        k = 200.0
        r_good = 0.55
        r_poor = 0.40
        W = torch.zeros(3, 3)
        # features: [M, E, U]
        W[0] = torch.tensor([-k * r_good, k, 2.0 * k])    # Good
        W[1] = torch.tensor([0.0, 0.0, 0.0])              # Medium (reference)
        W[2] = torch.tensor([k * r_poor, -k, -2.0 * k])   # Poor
        model.fc.weight.copy_(W)
        model.fc.bias.copy_(torch.tensor([0.0, 0.0, -0.5]))
```

</details>
