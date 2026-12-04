# Programming · open_torch_exp3_severity · Claude Fable 5.2

|  |  |
|---|---|
| Experiment | open_torch_exp3_severity |
| Arm / run | random/severity_bin_fable_20261126T041025Z_b957c8_seed0 |
| Writer | Claude Fable 5.2 |
| Task | severity_bin |

## Test AUROC by round

| Test set | Round | AUROC |
|---|---|---|
| severity_as | 0 | 0.47 |
| severity_mr | 0 | 0.50 |
| severity_tr | 0 | 0.55 |

## Round 0

<details><summary>Code written: model.py</summary>

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

_HEADS = ("as", "mr", "tr")
_N_MIX = 10
_N_HID = 12
_GRID = 4


class EchoValveNet(nn.Module):
    def __init__(self):
        super().__init__()
        # spatio-temporal filter bank
        self.stem = nn.Conv3d(1, 8, kernel_size=(3, 7, 7), stride=(1, 4, 4), padding=(1, 3, 3))
        # 1x1x1 feature combinations
        self.mix = nn.Conv3d(8, _N_MIX, kernel_size=1)
        self.pool = nn.AdaptiveAvgPool3d((1, _GRID, _GRID))
        # regional "concept" units
        self.trunk = nn.Linear(_N_MIX * _GRID * _GRID, _N_HID)
        self.heads = nn.ModuleDict({k: nn.Linear(_N_HID, 2) for k in _HEADS})

    def forward(self, x):
        h = x.unsqueeze(1)                      # (B,1,T,H,W)
        h = F.relu(self.stem(h))
        h = F.relu(self.mix(h))
        h = self.pool(h).flatten(1)             # (B, 160)
        z = F.relu(self.trunk(h))
        return {k: self.heads[k](z) for k in _HEADS}


def build_model() -> nn.Module:
    return EchoValveNet()


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        # ---------------- stem: analytic filters ----------------
        size, sigma = 7, 1.5
        ax = torch.arange(size, dtype=torch.float32) - (size - 1) / 2.0
        yy, xx = torch.meshgrid(ax, ax, indexing="ij")
        g = torch.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
        g = g / g.sum()
        dx = -xx * g
        dx = dx / dx.abs().sum() * 2.0
        dy = -yy * g
        dy = dy / dy.abs().sum() * 2.0

        w = torch.zeros(8, 1, 3, size, size)
        b = torch.zeros(8)
        for t in range(3):
            w[0, 0, t] = g / 3.0          # smoothed intensity
            w[1, 0, t] = g / 3.0          # bright-echo detector (thresholded)
            w[4, 0, t] = dx / 3.0         # horizontal gradient +
            w[5, 0, t] = -dx / 3.0        # horizontal gradient -
            w[6, 0, t] = dy / 3.0         # vertical gradient +
            w[7, 0, t] = -dy / 3.0        # vertical gradient -
        b[1] = -0.55
        w[2, 0, 0] = -g                   # temporal derivative +
        w[2, 0, 2] = g
        w[3, 0, 0] = g                    # temporal derivative -
        w[3, 0, 2] = -g
        model.stem.weight.copy_(w)
        model.stem.bias.copy_(b)

        # ---------------- mix: 1x1x1 combinations ----------------
        m = torch.zeros(_N_MIX, 8)
        mb = torch.zeros(_N_MIX)
        m[0, 0] = 1.0                                   # 0 intensity
        m[1, 1] = 4.0                                   # 1 bright echoes
        m[2, 2] = 4.0; m[2, 3] = 4.0                    # 2 motion energy
        m[3, 4:8] = 1.0                                 # 3 edge energy
        m[4, 0] = -1.0; mb[4] = 0.3                     # 4 darkness (blood pool)
        m[5, 1] = 4.0; m[5, 2] = -8.0; m[5, 3] = -8.0   # 5 static bright (immobile calcium)
        m[6, 4:8] = 1.0; m[6, 2] = 4.0; m[6, 3] = 4.0; mb[6] = -0.1  # 6 moving edges
        m[7, 6] = 1.0; m[7, 7] = 1.0                    # 7 horizontal structures
        m[8, 4] = 1.0; m[8, 5] = 1.0                    # 8 vertical structures
        m[9, 0] = 1.0; m[9, 1] = -3.0; mb[9] = -0.2     # 9 mid-grey tissue
        model.mix.weight.copy_(m.view(_N_MIX, 8, 1, 1, 1))
        model.mix.bias.copy_(mb)

        # ---------------- trunk: regional concept units ----------------
        cells = _GRID * _GRID
        W = torch.zeros(_N_HID, _N_MIX * cells)
        Bt = torch.zeros(_N_HID)

        ALL = [(r, c) for r in range(_GRID) for c in range(_GRID)]
        CENTER = [(1, 1), (1, 2), (2, 1), (2, 2)]
        RIGHT = [(1, 2), (2, 2), (2, 3), (3, 2)]   # image-right: left heart (A4C)
        LEFT = [(1, 1), (2, 1), (2, 0), (3, 1)]    # image-left: right heart (A4C)

        def add(unit, ch, region, weight):
            for (r, c) in region:
                W[unit, ch * cells + r * _GRID + c] += weight / len(region)

        # 0: central static-bright excess (calcified immobile valve)
        add(0, 5, CENTER, 10.0); add(0, 5, ALL, -10.0)
        # 1: central hypomobility
        add(1, 2, ALL, 10.0); add(1, 2, CENTER, -10.0)
        # 2: central hypermobility
        add(2, 2, CENTER, 10.0); add(2, 2, ALL, -10.0)
        # 3: image-right dark pool (left atrium / LV size)
        add(3, 4, RIGHT, 8.0); Bt[3] = -1.0
        # 4: image-left dark pool (right atrium / RV size)
        add(4, 4, LEFT, 8.0); Bt[4] = -1.0
        # 5: central tissue amount (wall thickness proxy)
        add(5, 9, CENTER, 4.0); Bt[5] = -0.4
        # 6: global motion
        add(6, 2, ALL, 10.0)
        # 7: global edge energy
        add(7, 3, ALL, 5.0)
        # 8: right-vs-left dark asymmetry (left heart bigger)
        add(8, 4, RIGHT, 8.0); add(8, 4, LEFT, -8.0)
        # 9: left-vs-right dark asymmetry (right heart bigger)
        add(9, 4, LEFT, 8.0); add(9, 4, RIGHT, -8.0)
        # 10: overall brightness (gain)
        add(10, 0, ALL, 3.0)
        # 11: central moving edges (mobile leaflets)
        add(11, 6, CENTER, 10.0)

        model.trunk.weight.copy_(W)
        model.trunk.bias.copy_(Bt)

        # ---------------- heads ----------------
        specs = {
            "as": ({0: 1.5, 1: 1.0, 2: -1.0, 5: 0.5, 11: -0.3}, -1.2),
            "mr": ({3: 0.8, 8: 0.8, 9: -0.4, 2: 0.6, 6: 0.3}, -1.2),
            "tr": ({4: 0.8, 9: 0.8, 8: -0.4, 6: 0.3}, -1.2),
        }
        for name, (ws, bias) in specs.items():
            hw = torch.zeros(2, _N_HID)
            hb = torch.zeros(2)
            for idx, val in ws.items():
                hw[1, idx] = val / 2.0
                hw[0, idx] = -val / 2.0
            hb[1] = bias / 2.0
            hb[0] = -bias / 2.0
            model.heads[name].weight.copy_(hw)
            model.heads[name].bias.copy_(hb)
```

</details>
