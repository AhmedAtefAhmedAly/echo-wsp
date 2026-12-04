# Programming · open_torch_exp4_ef · Claude Fable 5.2

|  |  |
|---|---|
| Experiment | open_torch_exp4_ef |
| Arm / run | random/ef_reg_fable_20261126T041057Z_e283f1_seed0 |
| Writer | Claude Fable 5.2 |
| Task | ef_reg |

## Test AUROC by round

| Test set | Round | AUROC |
|---|---|---|
| ef_echonet | 0 | 0.50 |

## Round 0

<details><summary>Code written: model.py</summary>

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LVEFNet(nn.Module):
    def __init__(self):
        super().__init__()
        # spatial speckle-averaging / downsampling: 224x224 -> 28x28
        self.pool = nn.Conv2d(1, 1, kernel_size=8, stride=8, bias=True)
        # clip-level brightness context around the LV (adaptive threshold)
        self.ctx = nn.Linear(28 * 28, 1, bias=False)
        # dark (blood pool) detector on [local intensity, context intensity]
        self.dark = nn.Linear(2, 1, bias=True)
        # spatial LV prior readout -> cavity area per frame
        self.area = nn.Linear(28 * 28, 1, bias=False)
        # temporal smoothing of area curve
        self.smooth = nn.Conv1d(1, 1, kernel_size=3, padding=1,
                                padding_mode='replicate', bias=True)
        # [a, -a] so that temporal max-pool yields [A_max, -A_min]
        self.ext = nn.Linear(1, 2, bias=True)
        # -> [A_max + eps, A_min + eps]
        self.pre = nn.Linear(2, 2, bias=True)
        # 1.5 * (log A_min - log A_max)
        self.ratio = nn.Linear(2, 1, bias=True)
        # EF_raw = 100 * (1 - (A_min/A_max)^1.5)
        self.ef = nn.Linear(1, 1, bias=True)
        # bounded calibration / shrinkage toward population mean
        self.cal1 = nn.Linear(1, 1, bias=True)
        self.cal2 = nn.Linear(1, 1, bias=True)

    def forward(self, x):
        B, T, H, W = x.shape
        p = self.pool(x.reshape(B * T, 1, H, W)).reshape(B, T, -1)   # (B,T,784)
        ctx = self.ctx(p).mean(dim=1, keepdim=True)                  # (B,1,1)
        f = torch.stack([p, ctx.expand_as(p)], dim=-1)               # (B,T,784,2)
        m = torch.sigmoid(self.dark(f)).squeeze(-1)                  # (B,T,784)
        a = self.area(m)                                             # (B,T,1)
        a = self.smooth(a.transpose(1, 2)).transpose(1, 2)           # (B,T,1)
        e = self.ext(a).amax(dim=1)                                  # (B,2) [Amax,-Amin]
        v = self.pre(e).clamp_min(1e-6)                              # (B,2) [Amax+eps, Amin+eps]
        lr = self.ratio(torch.log(v))                                # (B,1)
        ef_raw = self.ef(torch.exp(lr))                              # (B,1)
        out = self.cal2(torch.tanh(self.cal1(ef_raw)))               # (B,1)
        return out.to(torch.float32)


def build_model() -> nn.Module:
    return LVEFNet()


def _gauss_prior(cx, cy, sx, sy, n=28):
    ys = torch.arange(n, dtype=torch.float32).view(n, 1)
    xs = torch.arange(n, dtype=torch.float32).view(1, n)
    g = torch.exp(-0.5 * (((xs - cx) / sx) ** 2 + ((ys - cy) / sy) ** 2))
    g = g / g.sum()
    return g.reshape(1, n * n)


def set_weights(model: nn.Module) -> None:
    with torch.no_grad():
        # 8x8 box average
        model.pool.weight.fill_(1.0 / 64.0)
        model.pool.bias.zero_()

        # LV expected roughly at pixel (x=118, y=100) -> grid (14.25, 12.0)
        cx, cy = 14.25, 12.0
        model.ctx.weight.copy_(_gauss_prior(cx, cy, 6.0, 7.0))
        model.area.weight.copy_(_gauss_prior(cx, cy, 4.0, 5.25))

        # dark logit = gain * (0.08 + 0.6*context - intensity)
        gain = 30.0
        model.dark.weight.copy_(torch.tensor([[-gain, 0.6 * gain]]))
        model.dark.bias.fill_(0.08 * gain)

        # temporal smoothing [0.25, 0.5, 0.25]
        model.smooth.weight.copy_(torch.tensor([[[0.25, 0.5, 0.25]]]))
        model.smooth.bias.zero_()

        # [a, -a]
        model.ext.weight.copy_(torch.tensor([[1.0], [-1.0]]))
        model.ext.bias.zero_()

        # [Amax + eps, Amin + eps]
        eps = 0.02
        model.pre.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, -1.0]]))
        model.pre.bias.fill_(eps)

        # 1.5 * (log Amin - log Amax)  (area -> volume exponent)
        model.ratio.weight.copy_(torch.tensor([[-1.5, 1.5]]))
        model.ratio.bias.zero_()

        # EF_raw = 100 - 100 * ratio^1.5
        model.ef.weight.fill_(-100.0)
        model.ef.bias.fill_(100.0)

        # calibration: 55.5 + 8 * tanh((EF_raw - 35) / 25)
        model.cal1.weight.fill_(1.0 / 25.0)
        model.cal1.bias.fill_(-35.0 / 25.0)
        model.cal2.weight.fill_(8.0)
        model.cal2.bias.fill_(55.5)
```

</details>
