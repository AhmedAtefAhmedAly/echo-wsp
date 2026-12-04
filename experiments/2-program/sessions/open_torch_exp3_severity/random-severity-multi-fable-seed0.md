# Programming · open_torch_exp3_severity · Claude Fable 5.2

|  |  |
|---|---|
| Experiment | open_torch_exp3_severity |
| Arm / run | random/severity_multi_fable_20261126T040945Z_c6fadf_seed0 |
| Writer | Claude Fable 5.2 |
| Task | severity_multi |

## Test AUROC by round

| Test set | Round | AUROC |
|---|---|---|
| severity_as | 0 | 0.49 |
| severity_mr | 0 | 0.54 |
| severity_tr | 0 | 0.55 |

## Round 0

<details><summary>Code written: model.py</summary>

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class EchoValveNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Spatio-temporal stem: 8 hand-designed filters
        self.stem = nn.Conv3d(1, 8, kernel_size=(3, 5, 5), stride=(1, 2, 2), padding=(1, 2, 2))
        self.pool = nn.AvgPool3d(kernel_size=(2, 2, 2))
        # 1x1x1 mixing layer: combines stem responses into higher-level cues
        self.mix = nn.Conv3d(8, 8, kernel_size=1)
        self.gap = nn.AdaptiveAvgPool3d(1)
        # One bounded "severity score" per valve
        self.trunk = nn.Linear(8, 3)
        # Classification heads
        self.head_as = nn.Linear(3, 4)
        self.head_mr = nn.Linear(3, 5)
        self.head_tr = nn.Linear(3, 5)

    def forward(self, x):
        x = x.float().unsqueeze(1)            # (B,1,32,224,224)
        x = F.relu(self.stem(x))              # (B,8,32,112,112)
        x = self.pool(x)                      # (B,8,16,56,56)
        x = F.relu(self.mix(x))               # (B,8,16,56,56)
        x = self.gap(x).flatten(1)            # (B,8)
        s = torch.tanh(self.trunk(x))         # (B,3) in [-1,1]
        return {
            "as": self.head_as(s),
            "mr": self.head_mr(s),
            "tr": self.head_tr(s),
        }


def build_model() -> nn.Module:
    return EchoValveNet()


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()

        # ---------- stem filters ----------
        g1 = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
        gauss = torch.outer(g1, g1)                                  # 5x5, sums to 1

        sob_x = torch.zeros(5, 5)
        sob_x[1:4, 1:4] = torch.tensor([[-1.0, 0.0, 1.0],
                                        [-2.0, 0.0, 2.0],
                                        [-1.0, 0.0, 1.0]]) / 4.0
        sob_y = sob_x.t().clone()

        lap = -gauss.clone()
        lap[2, 2] += 1.0                                             # center minus blur

        w = model.stem.weight                                        # (8,1,3,5,5)
        b = model.stem.bias
        # 0: smoothed intensity
        w[0, 0, 1] = gauss
        # 1: bright echoes (calcification-like): relu(blur - 0.6)
        w[1, 0, 1] = gauss
        b[1] = -0.6
        # 2: dark blood pool: relu(0.15 - blur)
        w[2, 0, 1] = -gauss
        b[2] = 0.15
        # 3/4: temporal derivative, both signs (motion)
        w[3, 0, 2] = gauss
        w[3, 0, 0] = -gauss
        w[4, 0, 2] = -gauss
        w[4, 0, 0] = gauss
        # 5/6: spatial edges
        w[5, 0, 1] = sob_x
        w[6, 0, 1] = sob_y
        # 7: texture / speckle (Laplacian-like)
        w[7, 0, 1] = lap

        # ---------- 1x1x1 mixing ----------
        m = model.mix.weight                                         # (8,8,1,1,1)
        mb = model.mix.bias
        m[0, 0] = 1.0                      # intensity
        m[1, 1] = 1.0                      # bright
        m[2, 2] = 1.0                      # dark pool
        m[3, 3] = 1.0; m[3, 4] = 1.0       # motion energy |dI/dt|
        m[4, 5] = 1.0; m[4, 6] = 1.0       # edge energy
        m[5, 7] = 1.0                      # texture
        # 6: bright AND static (immobile bright structure)
        m[6, 1] = 4.0; m[6, 3] = -4.0; m[6, 4] = -4.0
        # 7: dark AND moving (blood pool with wall/valve motion nearby)
        m[7, 2] = 4.0; m[7, 3] = 2.0; m[7, 4] = 2.0
        mb[7] = -0.3

        # ---------- severity scores (bounded by tanh) ----------
        t = model.trunk.weight                                       # (3,8)
        tb = model.trunk.bias
        # AS: bright, immobile structures push up; overall motion pushes down
        t[0, 6] = 30.0; t[0, 1] = 10.0; t[0, 3] = -2.0
        tb[0] = -0.3
        # MR: larger dark pool + motion
        t[1, 2] = 3.0; t[1, 3] = 4.0; t[1, 7] = 2.0
        tb[1] = -0.35
        # TR: similar heuristic, slightly different mix
        t[2, 2] = 3.5; t[2, 3] = 3.0; t[2, 7] = 1.5
        tb[2] = -0.35

        # ---------- heads: log-prior bias + small ordinal shift ----------
        alpha = 0.1

        def set_head(head, col, priors):
            k = len(priors)
            for i in range(k):
                head.weight[i, col] = alpha * (i - (k - 1) / 2.0)
                head.bias[i] = math.log(priors[i])

        # Assumed prevalences (guesses for a general echo population)
        set_head(model.head_as, 0, [0.80, 0.08, 0.07, 0.05])
        set_head(model.head_mr, 1, [0.36, 0.30, 0.21, 0.09, 0.04])
        set_head(model.head_tr, 2, [0.33, 0.34, 0.21, 0.08, 0.04])
```

</details>
