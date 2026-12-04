# Programming · open_torch_exp2_quality · GPT-6.2-astra

|  |  |
|---|---|
| Experiment | open_torch_exp2_quality |
| Arm / run | independent/quality_multi_astra_20261126T041059Z_9ce990 |
| Writer | GPT-6.2-astra |
| Task | quality_multi |

## Test AUROC by round

| Test set | Round | AUROC |
|---|---|---|
| quality_camus | 0 | 0.75 |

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

The network pools multiscale spatial responses across the clip, then uses an ordinal readout with separate Poor–Medium and Medium–Good boundaries. Its weights are specified analytically; without labeled evaluation, its grading accuracy is unknown.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class _EchoQualityNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fine = nn.Conv3d(
            1, 11, kernel_size=(1, 5, 5), stride=(1, 2, 2),
            padding=(0, 2, 2), padding_mode="replicate", bias=False,
        )
        self.coarse = nn.Conv3d(
            11, 11, kernel_size=(1, 5, 5),
            padding=(0, 2, 2), padding_mode="replicate", bias=False,
        )
        self.local = nn.Conv3d(11, 12, kernel_size=1)
        self.readout = nn.Linear(12, 3)

    def forward(self, x):
        h = F.avg_pool3d(x.unsqueeze(1), kernel_size=(2, 2, 2))
        h = F.relu(self.fine(h))
        h = F.avg_pool3d(h, kernel_size=(1, 2, 2))
        h = F.relu(self.coarse(h))
        h = F.relu(self.local(h))
        h = F.adaptive_avg_pool3d(h, 1).flatten(1)
        return self.readout(h)


def build_model() -> nn.Module:
    model = _EchoQualityNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()

        w = model.fine.weight
        coords = torch.arange(-2, 3, dtype=w.dtype, device=w.device)
        y, x = torch.meshgrid(coords, coords, indexing="ij")

        def gaussian(sigma):
            g = torch.exp(-(x.square() + y.square()) / (2.0 * sigma**2))
            return g / g.sum()

        def oriented(g, angle):
            d = (math.cos(angle) * x + math.sin(angle) * y) * g
            d = d - d.mean()
            return d / d.clamp_min(0).sum()

        # Fine-scale bank: local intensity, four opponent orientation
        # pairs, and a center-surround pair.
        gf = gaussian(0.95)
        w[0, 0, 0].copy_(gf)
        for i in range(4):
            d = oriented(gf, i * math.pi / 4)
            w[1 + 2*i, 0, 0].copy_(d)
            w[2 + 2*i, 0, 0].copy_(-d)

        surround = -gf.clone()
        surround[2, 2] += 1.0
        surround = surround / surround[2, 2]
        w[9, 0, 0].copy_(surround)
        w[10, 0, 0].copy_(-surround)

        # Coarse-scale bank: carry local averages of fine responses and
        # detect larger transitions on the lower-resolution intensity map.
        v = model.coarse.weight
        gc = gaussian(1.15)
        v[0, 0, 0].copy_(gc)
        for j in range(1, 9):
            v[1, j, 0].copy_(gc / 4)
        for j in (9, 10):
            v[2, j, 0].copy_(gc)
        for i in range(4):
            d = oriented(gc, i * math.pi / 4)
            v[3 + 2*i, 0, 0].copy_(d)
            v[4 + 2*i, 0, 0].copy_(-d)

        # Each pair of ReLUs implements one bounded ramp in the readout:
        # (relu(s - lo) - relu(s - hi)) / (hi - lo).
        # Columns: intensity, fine orientation, fine residual,
        # coarse orientation, ramp start, ramp end.
        ramps = (
            ( 1.00,  0.00,  0.00,  0.00, 0.012, 0.100),  # coverage
            (-0.06,  0.00,  0.00,  1.00, 0.014, 0.095),  # coarse structure
            (-0.08,  1.00, -0.32,  0.00, 0.007, 0.058),  # fine structure
            (-0.12,  0.90, -0.55,  0.60, 0.012, 0.110),  # multiscale detail
            ( 0.00, -0.75,  1.00, -0.12, 0.020, 0.110),  # residual dominance
            ( 1.00,  0.00,  0.00,  0.00, 0.780, 0.950),  # bright washout
        )
        for i, (m, f, r, c, lo, hi) in enumerate(ramps):
            a = w.new_tensor([m, f, r] + [c / 4] * 8) / (hi - lo)
            for j, threshold in ((2*i, lo), (2*i + 1, hi)):
                model.local.weight[j, :, 0, 0, 0].copy_(a)
                model.local.bias[j] = -threshold / (hi - lo)

        # Good and Poor accumulate opposite evidence relative to visible
        # coverage. Medium is the reference logit between the boundaries.
        evidence = (0.42, 0.33, 0.25, -0.18, -0.15)
        gain = 10.0
        for cls, coefficients, bias in (
            (0, (-0.55,) + evidence, -0.020),
            (2, ( 0.27,) + tuple(-a for a in evidence), 0.015),
        ):
            for i, a in enumerate(coefficients):
                model.readout.weight[cls, 2*i] = gain * a
                model.readout.weight[cls, 2*i + 1] = -gain * a
            model.readout.bias[cls] = gain * bias
```


<details><summary>Code written: model.py</summary>

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class _EchoQualityNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fine = nn.Conv3d(
            1, 11, kernel_size=(1, 5, 5), stride=(1, 2, 2),
            padding=(0, 2, 2), padding_mode="replicate", bias=False,
        )
        self.coarse = nn.Conv3d(
            11, 11, kernel_size=(1, 5, 5),
            padding=(0, 2, 2), padding_mode="replicate", bias=False,
        )
        self.local = nn.Conv3d(11, 12, kernel_size=1)
        self.readout = nn.Linear(12, 3)

    def forward(self, x):
        h = F.avg_pool3d(x.unsqueeze(1), kernel_size=(2, 2, 2))
        h = F.relu(self.fine(h))
        h = F.avg_pool3d(h, kernel_size=(1, 2, 2))
        h = F.relu(self.coarse(h))
        h = F.relu(self.local(h))
        h = F.adaptive_avg_pool3d(h, 1).flatten(1)
        return self.readout(h)


def build_model() -> nn.Module:
    model = _EchoQualityNet().float()
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()

        w = model.fine.weight
        coords = torch.arange(-2, 3, dtype=w.dtype, device=w.device)
        y, x = torch.meshgrid(coords, coords, indexing="ij")

        def gaussian(sigma):
            g = torch.exp(-(x.square() + y.square()) / (2.0 * sigma**2))
            return g / g.sum()

        def oriented(g, angle):
            d = (math.cos(angle) * x + math.sin(angle) * y) * g
            d = d - d.mean()
            return d / d.clamp_min(0).sum()

        # Fine-scale bank: local intensity, four opponent orientation
        # pairs, and a center-surround pair.
        gf = gaussian(0.95)
        w[0, 0, 0].copy_(gf)
        for i in range(4):
            d = oriented(gf, i * math.pi / 4)
            w[1 + 2*i, 0, 0].copy_(d)
            w[2 + 2*i, 0, 0].copy_(-d)

        surround = -gf.clone()
        surround[2, 2] += 1.0
        surround = surround / surround[2, 2]
        w[9, 0, 0].copy_(surround)
        w[10, 0, 0].copy_(-surround)

        # Coarse-scale bank: carry local averages of fine responses and
        # detect larger transitions on the lower-resolution intensity map.
        v = model.coarse.weight
        gc = gaussian(1.15)
        v[0, 0, 0].copy_(gc)
        for j in range(1, 9):
            v[1, j, 0].copy_(gc / 4)
        for j in (9, 10):
            v[2, j, 0].copy_(gc)
        for i in range(4):
            d = oriented(gc, i * math.pi / 4)
            v[3 + 2*i, 0, 0].copy_(d)
            v[4 + 2*i, 0, 0].copy_(-d)

        # Each pair of ReLUs implements one bounded ramp in the readout:
        # (relu(s - lo) - relu(s - hi)) / (hi - lo).
        # Columns: intensity, fine orientation, fine residual,
        # coarse orientation, ramp start, ramp end.
        ramps = (
            ( 1.00,  0.00,  0.00,  0.00, 0.012, 0.100),  # coverage
            (-0.06,  0.00,  0.00,  1.00, 0.014, 0.095),  # coarse structure
            (-0.08,  1.00, -0.32,  0.00, 0.007, 0.058),  # fine structure
            (-0.12,  0.90, -0.55,  0.60, 0.012, 0.110),  # multiscale detail
            ( 0.00, -0.75,  1.00, -0.12, 0.020, 0.110),  # residual dominance
            ( 1.00,  0.00,  0.00,  0.00, 0.780, 0.950),  # bright washout
        )
        for i, (m, f, r, c, lo, hi) in enumerate(ramps):
            a = w.new_tensor([m, f, r] + [c / 4] * 8) / (hi - lo)
            for j, threshold in ((2*i, lo), (2*i + 1, hi)):
                model.local.weight[j, :, 0, 0, 0].copy_(a)
                model.local.bias[j] = -threshold / (hi - lo)

        # Good and Poor accumulate opposite evidence relative to visible
        # coverage. Medium is the reference logit between the boundaries.
        evidence = (0.42, 0.33, 0.25, -0.18, -0.15)
        gain = 10.0
        for cls, coefficients, bias in (
            (0, (-0.55,) + evidence, -0.020),
            (2, ( 0.27,) + tuple(-a for a in evidence), 0.015),
        ):
            for i, a in enumerate(coefficients):
                model.readout.weight[cls, 2*i] = gain * a
                model.readout.weight[cls, 2*i + 1] = -gain * a
            model.readout.bias[cls] = gain * bias
```

</details>
