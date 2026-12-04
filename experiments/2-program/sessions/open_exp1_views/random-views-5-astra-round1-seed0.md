# Programming · open_exp1_views · GPT-6.2-astra

|  |  |
|---|---|
| Experiment | open_exp1_views |
| Arm / run | random/views_5_astra_20261126T030021Z_562c8a_round1_seed0 |
| Writer | GPT-6.2-astra |
| Task | views_5 |

## Round 0

<details><summary>Diagnostic</summary>

```
PARAMETERS: total=2,850,386 | non-zero=2,850,195 (100.0%) | tensors=14
PER-TENSOR WEIGHT SUMMARY:
  blur.weight                              shape=[2, 1, 23, 23] mean=-0.0004 std=0.0257 min=-0.043 max=+0.043 l2=0.836 nz=1.00
  clip_gain                                shape=[1, 1, 1, 1]   mean=-55867976481421040447100297211281408.0000 std=0.0000 min=-55867976481421040447100297211281408.000 max=-55867976481421040447100297211281408.000 l2=inf nz=1.00
  edges.weight                             shape=[12, 1, 13, 13] mean=-0.0011 std=0.0434 min=-0.077 max=+0.077 l2=1.956 nz=1.00
  elasticity                               shape=[1, 5, 1, 3, 1, 1] mean=-24157639771470074841167621169086464.0000 std=inf min=-191266608601585879728676695560945664.000 max=+0.000 l2=inf nz=0.13
  field_gain                               shape=[1, 4, 1, 1]   mean=-48679129927526751511212493333594112.0000 std=inf min=-194716519710107006044849973334376448.000 max=+12219.344 l2=inf nz=0.50
  flux.weight                              shape=[32, 16, 1, 1] mean=-0.0005 std=0.1456 min=-0.249 max=+0.250 l2=3.294 nz=1.00
  heads.views.weight                       shape=[5, 5]         mean=+0.0029 std=0.2923 min=-0.406 max=+0.432 l2=1.462 nz=1.00
  level.weight                             shape=[1, 16, 1, 1]  mean=-0.0420 std=0.1192 min=-0.239 max=+0.198 l2=0.505 nz=1.00
  parts.weight                             shape=[900, 4, 28, 28] mean=+0.0000 std=0.0103 min=-0.018 max=+0.018 l2=17.325 nz=1.00
  pose_prior                               shape=[1, 5, 60, 9, 9] mean=-4075196757327169332459947950080.0000 std=inf min=-55983174229716780793961310115069952.000 max=+12221.094 l2=inf nz=1.00
  sharpness                                shape=[1]            mean=-182016245259070432728604878095515648.0000 std=0.0000 min=-182016245259070432728604878095515648.000 max=-182016245259070432728604878095515648.000 l2=inf nz=1.00
  spin.weight                              shape=[2, 12, 1, 1]  mean=-0.0338 std=0.1554 min=-0.282 max=+0.273 l2=0.779 nz=1.00
  support.bias                             shape=[1]            mean=-0.4845 std=0.0000 min=-0.484 max=-0.484 l2=0.484 nz=1.00
  support.weight                           shape=[1, 1, 1, 1]   mean=-0.0027 std=0.0000 min=-0.003 max=-0.003 l2=0.003 nz=1.00

SYNTHETIC SIGNAL-FLOW & LOGIT CALIBRATION (analytic probes, zero real data):
  probe                  |           A2C |           A3C |           A4C |   PSAX Mitral | PLAX Standard | top_class (prob)
  dark_uniform (0.05)    |       +0.0000 |       +0.0000 |       +0.0000 |       +0.0000 |       +0.0000 | A2C (0.20)
  mid_uniform (0.25)     |       +0.0000 |       +0.0000 |       +0.0000 |       +0.0000 |       +0.0000 | A2C (0.20)
  bright_uniform (0.65)  |       +0.0000 |       +0.0000 |       +0.0000 |       +0.0000 |       +0.0000 | A2C (0.20)
  sector_cone_flat       |       +0.0000 |       +0.0000 |       +0.0000 |       +0.0000 |       +0.0000 | A2C (0.20)
  sector_cone_speckle    |       +0.0000 |       +0.0000 |       +0.0000 |       +0.0000 |       +0.0000 | A2C (0.20)
  sector_ring_pulsing    |       +0.0000 |       +0.0000 |       +0.0000 |       +0.0000 |       +0.0000 | A2C (0.20)

RANDOM [0, 1] NOISE (16 clips) — BASELINE BALANCE CHECK:
  A2C             : logit=+0.0000 ± 0.0000 | mean_prob=0.200 | argmax_wins=16/16
  A3C             : logit=+0.0000 ± 0.0000 | mean_prob=0.200 | argmax_wins=0/16
  A4C             : logit=+0.0000 ± 0.0000 | mean_prob=0.200 | argmax_wins=0/16
  PSAX Mitral     : logit=+0.0000 ± 0.0000 | mean_prob=0.200 | argmax_wins=0/16
  PLAX Standard   : logit=+0.0000 ± 0.0000 | mean_prob=0.200 | argmax_wins=0/16

EFFECTIVE 7x7 SPATIAL SENSITIVITY MAPS d(logit_c - mean_logit)/dx ON NEUTRAL SPECKLED SECTOR CONE
(scaled to [-9, +9]; + means brighter tissue there boosts class c; - means darker blood cavity there boosts class c; row 0 = apex, row 6 = far field):
  [0] A2C (max |grad|=0.000e+00):
      (all zeros — class logit has zero gradient w.r.t. input!)
  [1] A3C (max |grad|=0.000e+00):
      (all zeros — class logit has zero gradient w.r.t. input!)
  [2] A4C (max |grad|=0.000e+00):
      (all zeros — class logit has zero gradient w.r.t. input!)
  [3] PSAX Mitral (max |grad|=0.000e+00):
      (all zeros — class logit has zero gradient w.r.t. input!)
  [4] PLAX Standard (max |grad|=0.000e+00):
      (all zeros — class logit has zero gradient w.r.t. input!)
```

</details>

<details><summary>Code written: model.py</summary>

```python
# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class EchoViews(nn.Module):
    def __init__(self):
        super().__init__()
        self.pixel_pool = nn.AvgPool2d(4)
        self.clip_gain = nn.Parameter(torch.empty(1, 1, 1, 1))
        self.level = nn.Conv2d(16, 1, 1, bias=False)
        self.flux = nn.Conv2d(16, 32, 1, bias=False)

        self.support = nn.Conv2d(1, 1, 1)
        self.close_pool = nn.MaxPool2d(9, stride=1, padding=4)
        self.trim_pool = nn.MaxPool2d(5, stride=1, padding=2)
        self.blur = nn.Conv2d(
            1, 2, 23, padding=11, padding_mode="replicate", bias=False
        )

        self.edges = nn.Conv2d(
            1, 12, 13, padding=6, padding_mode="replicate", bias=False
        )
        self.spin = nn.Conv2d(12, 2, 1, bias=False)
        self.field_gain = nn.Parameter(torch.empty(1, 4, 1, 1))
        self.cell_pool = nn.AvgPool2d(2)

        self.parts = nn.Conv2d(4, 900, 28, padding=4, bias=False)
        self.part_pool = nn.MaxPool2d(3, stride=1, padding=1)
        self.elasticity = nn.Parameter(torch.empty(1, 5, 1, 3, 1, 1))
        self.pose_prior = nn.Parameter(torch.empty(1, 5, 60, 9, 9))
        self.sharpness = nn.Parameter(torch.empty(1))
        self.heads = nn.ModuleDict({"views": nn.Linear(5, 5, bias=False)})

    def forward(self, x):
        v = self.pixel_pool(x)
        v = self.clip_gain * F.normalize(
            v.flatten(1), dim=1, eps=1.e-5
        ).reshape_as(v)
        s = self.level(v)
        m = F.relu(self.flux(v)).mean(dim=1, keepdim=True)

        # Closing preserves small anechoic holes as valid imaging locations.
        # Trimming rejects partial-volume samples along the outer fan edge.
        g = torch.tanh(F.relu(self.support(s)))
        g = -self.close_pool(-self.close_pool(g))
        g = -self.trim_pool(-g)

        z = torch.cat((s * g, m * g, g), dim=1)
        z = self.blur(z.reshape(-1, 1, 56, 56))
        near, far = z.reshape(x.size(0), 3, 2, 56, 56).unbind(dim=2)
        sn, mn, gn = near.chunk(3, dim=1)
        sf, mf, gf = far.chunk(3, dim=1)

        # Difference of two support-normalized averages. Cross multiplication
        # cancels a constant interior level even when kernel coverage differs.
        den = gn * gf + 1.e-4
        sc = g * ((sn * gf - sf * gn) / den)
        mc = g * ((mn * gf - mf * gn) / den)
        axis = self.spin(F.relu(self.edges(sc)))
        field = self.cell_pool(
            g * torch.tanh(self.field_gain * torch.cat((sc, mc, axis), dim=1))
        )

        r = self.parts(field)
        p = self.part_pool(r).reshape(x.size(0), 5, 60, 3, 9, 9)
        r = r.reshape_as(p)
        evidence = (r + self.elasticity * (p - r)).sum(dim=3)
        att = F.softmax(
            (self.sharpness * evidence + self.pose_prior).flatten(2), dim=2
        )
        return self.heads["views"]((att * evidence.flatten(2)).sum(dim=2))


def build_model() -> nn.Module:
    return EchoViews()
```

</details>
