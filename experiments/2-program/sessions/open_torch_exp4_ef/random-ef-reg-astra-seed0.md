# Programming · open_torch_exp4_ef · GPT-6.2-astra

|  |  |
|---|---|
| Experiment | open_torch_exp4_ef |
| Arm / run | random/ef_reg_astra_20261126T041157Z_8359e6_seed0 |
| Writer | GPT-6.2-astra |
| Task | ef_reg |

## Test AUROC by round

| Test set | Round | AUROC |
|---|---|---|
| ef_echonet | 0 | 0.48 |

## Round 0

<details><summary>Code written: model.py</summary>

```python
# The weights encode a prior for apical views: a centrally located blood pool
# changes apparent area over the cardiac cycle. The readout approximates
# volume change from area change. This is an untrained, unvalidated estimator;
# its outputs are not clinical measurements.
import math
import torch
import torch.nn as nn


def build_model() -> nn.Module:
    model = nn.Sequential(
        nn.Unflatten(1, (1, 32)),                         # B, 1, T, H, W
        nn.AvgPool3d((1, 8, 8)),                          # B, 1, T, 28, 28
        nn.Conv3d(1, 3, (1, 15, 15), padding=(0, 7, 7),
                  dtype=torch.float32),
        nn.Hardtanh(0.0, 1.0),
        nn.Conv3d(3, 2, (1, 28, 28), dtype=torch.float32),
        nn.AvgPool3d((3, 1, 1), stride=1),
        nn.AdaptiveMaxPool3d((1, 1, 1)),
        nn.Flatten(1),                                    # B, 2
        nn.Linear(2, 64, dtype=torch.float32),
        nn.Hardtanh(0.0, 1.0),
        nn.Linear(64, 1, dtype=torch.float32),
        nn.Hardtanh(0.0, 100.0),
    )
    set_weights(model)
    return model


def set_weights(model: nn.Module) -> None:
    feature, spatial, thresholds, readout = (
        model[2], model[4], model[8], model[10]
    )
    with torch.no_grad():
        opts = dict(device=feature.weight.device, dtype=feature.weight.dtype)
        axis = torch.arange(-7, 8, **opts)
        y, x = torch.meshgrid(axis, axis, indexing="ij")

        def gaussian(cx, sx, sy):
            return torch.exp(-0.5 * (((x - cx) / sx)**2 + (y / sy)**2))

        # Three soft lumen detectors, with differing sensitivity to gain.
        # The lateral context filters compare the central patch to tissue
        # on both sides rather than requiring a single blood intensity.
        center = gaussian(0.0, 0.60, 0.60)
        center = center / center.sum()
        for i, (radius, context, cutoff, width) in enumerate((
            (4.0, 0.00, 0.155, 0.115),
            (4.5, 0.55, 0.075, 0.110),
            (5.5, 0.80, 0.040, 0.120),
        )):
            sides = gaussian(-radius, 1.5, 2.0) + gaussian(radius, 1.5, 2.0)
            sides = sides / sides.sum()
            feature.weight[i, 0, 0].copy_((context * sides - center) / width)
            feature.bias[i] = cutoff / width

        # A soft spatial receptive field emphasizes the expected LV location
        # and tapers toward the sector boundary and the atrium.
        pos = (torch.arange(28, **opts) + 0.5) / 28
        v, u = torch.meshgrid(pos, pos, indexing="ij")
        long_axis = (v - 0.45) / 0.30
        short_axis = (u - (0.50 - 0.10 * (v - 0.45))) / 0.205
        field = torch.sigmoid(5.0 * (1.0 - long_axis**2 - short_axis**2))
        field = field / field.sum()
        for i, mix in enumerate((0.25, 0.40, 0.35)):
            spatial.weight[0, i, 0].copy_(mix * field)
        spatial.weight[1].copy_(-spatial.weight[0])
        spatial.bias.zero_()

        # After temporal pooling the two activations are D and -S, where
        # D and S are the largest and smallest soft area responses.
        # Under V proportional to A^(3/2), EF exceeds fraction f when
        # (1-f)^(2/3) * D - S > 0. Average soft threshold votes over f
        # to read out a continuous fraction without dividing by a small D.
        n = thresholds.out_features
        gain = 80.0
        for j in range(n):
            f = (j + 0.5) / n
            q = math.pow(1.0 - f, 2.0 / 3.0)
            thresholds.weight[j, 0] = gain * q
            thresholds.weight[j, 1] = gain
            thresholds.bias[j] = 0.5 + gain * (q - 1.0) * 0.02

        # Partial shrinkage toward a nominal EF because a single 2-D view
        # supplies neither a calibrated volume nor a verified LV contour.
        signal_fraction = 0.65
        readout.weight.fill_(100.0 * signal_fraction / n)
        readout.bias.fill_((1.0 - signal_fraction) * 55.0)
```

</details>
