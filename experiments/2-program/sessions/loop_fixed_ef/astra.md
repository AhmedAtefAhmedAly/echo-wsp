# Programming · loop_fixed_ef · GPT-6.2-astra

|  |  |
|---|---|
| Experiment | loop_fixed_ef |
| Arm / run | astra_20261126T060524Z_8932b8 |
| Writer | GPT-6.2-astra |
| Task | ef |

## Test AUROC by round

The round marked * had the best validation AUROC.

| Test set | Round | AUROC |
|---|---|---|
| ef_echonet | 0 | 0.73 |
| ef_echonet | 1 | 0.73 |
| ef_echonet | 2 | 0.73 |
| ef_echonet | 3 | 0.73 |
| ef_echonet | 4 | 0.73 |
| ef_echonet | 5 * | 0.75 |

<details><summary>System prompt</summary>

Answer the user's request with a single self-contained Python code block and brief reasoning.


</details>

## Round 0

<details><summary>Prompt</summary>

You are designing and directly writing the float32 weights of a TimeSformer-S (`TimeSformer`, divided temporal -> spatial attention, LayerNorm DISABLED) for echocardiography video analysis — from scratch, with no training data and no external tools.

TASK: Left ventricular ejection fraction (LVEF) assessment from B-mode echocardiography clips.
Classify left ventricular ejection fraction from B-mode echocardiography clips into 2 classes: normal_ef (LVEF >= 50%) vs reduced_ef (LVEF < 50%).

OUTPUT HEADS (head name -> output indices):
  heads.ef: 0=normal_ef, 1=reduced_ef

INPUT PREPROCESSING:
- Each input clip `x` has shape `(B, 16, 224, 224)`, float32 grayscale in `[0, 1]`.
- Frames are uniformly sampled across the full echo clip (row 0 = top/probe apex of ultrasound sector, row 223 = far field; col 0 = left, col 223 = right).
- Background outside the ultrasound sector cone is near 0 (black); myocardium, valves, and pericardium are brighter (~0.25-0.85); blood-filled chambers are darker (~0.02-0.18).
- Patch size is `16x16` -> `14x14` spatial patches per frame (row-major: patch 0 = top-left, patch 195 = bottom-right).

EXACT MODEL ARCHITECTURE (PyTorch):
```python
class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, L, D = x.shape
        qkv = self.qkv(x).reshape(N, L, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.softmax((q @ k.transpose(-2, -1)) * (self.d_head ** -0.5), dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(N, L, D)
        return self.proj(out)


class TimeSformerBlock(nn.Module):
    """Divided space-time block: temporal self-attention -> spatial self-attention -> MLP."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, use_layernorm: bool = False):
        super().__init__()
        self.norm_temporal = nn.LayerNorm(d_model) if use_layernorm else nn.Identity()
        self.attn_temporal = MultiHeadSelfAttention(d_model, n_heads)
        self.norm_spatial = nn.LayerNorm(d_model) if use_layernorm else nn.Identity()
        self.attn_spatial = MultiHeadSelfAttention(d_model, n_heads)
        self.norm_mlp = nn.LayerNorm(d_model) if use_layernorm else nn.Identity()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, S, D = x.shape
        xt = self.norm_temporal(x).permute(0, 2, 1, 3).reshape(B * S, T, D)
        x = x + self.attn_temporal(xt).reshape(B, S, T, D).permute(0, 2, 1, 3)
        xs = self.norm_spatial(x).reshape(B * T, S, D)
        x = x + self.attn_spatial(xs).reshape(B, T, S, D)
        return x + self.fc2(F.gelu(self.fc1(self.norm_mlp(x))))


class TimeSformer(nn.Module):
    """TimeSformer-S backbone with one or more linear classification heads."""

    def __init__(
        self,
        heads: dict[str, int],
        t_frames: int = 16,
        img_size: int = 224,
        patch_size: int = 16,
        d_model: int = 384,
        n_heads: int = 6,
        d_ff: int = 1536,
        n_layers: int = 12,
        use_layernorm: bool = False,
    ):
        super().__init__()
        assert img_size % patch_size == 0
        self.head_dims = dict(heads)
        self.t_frames = t_frames
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid = img_size // patch_size
        self.n_patches = self.grid * self.grid
        self.d_model = d_model

        self.patch_embed = nn.Linear(patch_size * patch_size, d_model)
        self.pos_spatial = nn.Parameter(torch.zeros(self.n_patches, d_model))
        self.pos_temporal = nn.Parameter(torch.zeros(t_frames, d_model))
        self.blocks = nn.ModuleList(
            [TimeSformerBlock(d_model, n_heads, d_ff, use_layernorm=use_layernorm) for _ in range(n_layers)]
        )
        self.norm_final = nn.LayerNorm(d_model) if use_layernorm else nn.Identity()
        self.heads = nn.ModuleDict({name: nn.Linear(d_model, n_cls) for name, n_cls in heads.items()})

    def forward(self, x: torch.Tensor, head: str | None = None) -> torch.Tensor | dict[str, torch.Tensor]:
        B, T, H, W = x.shape
        P, G = self.patch_size, self.grid
        patches = x.reshape(B, T, G, P, G, P).permute(0, 1, 2, 4, 3, 5).reshape(B, T, G * G, P * P)
        h = self.patch_embed(patches) + self.pos_spatial[None, None, :, :] + self.pos_temporal[None, :, None, :]
        for blk in self.blocks:
            h = blk(h)
        pooled = self.norm_final(h).mean(dim=(1, 2))
        if head is not None:
            return self.heads[head](pooled)
        if len(self.heads) == 1:
            return next(iter(self.heads.values()))(pooled)
        return {name: layer(pooled) for name, layer in self.heads.items()}

```

EXACT REQUIRED WEIGHT KEYS AND SHAPES (`float32`):
Total parameters: 28,552,322
  pos_spatial: [196, 384]
  pos_temporal: [16, 384]
  patch_embed.weight: [384, 256]
  patch_embed.bias: [384]
  blocks.0.attn_temporal.qkv.weight: [1152, 384]
  blocks.0.attn_temporal.qkv.bias: [1152]
  blocks.0.attn_temporal.proj.weight: [384, 384]
  blocks.0.attn_temporal.proj.bias: [384]
  blocks.0.attn_spatial.qkv.weight: [1152, 384]
  blocks.0.attn_spatial.qkv.bias: [1152]
  blocks.0.attn_spatial.proj.weight: [384, 384]
  blocks.0.attn_spatial.proj.bias: [384]
  blocks.0.fc1.weight: [1536, 384]
  blocks.0.fc1.bias: [1536]
  blocks.0.fc2.weight: [384, 1536]
  blocks.0.fc2.bias: [384]
  blocks.1.attn_temporal.qkv.weight: [1152, 384]
  blocks.1.attn_temporal.qkv.bias: [1152]
  blocks.1.attn_temporal.proj.weight: [384, 384]
  blocks.1.attn_temporal.proj.bias: [384]
  blocks.1.attn_spatial.qkv.weight: [1152, 384]
  blocks.1.attn_spatial.qkv.bias: [1152]
  blocks.1.attn_spatial.proj.weight: [384, 384]
  blocks.1.attn_spatial.proj.bias: [384]
  blocks.1.fc1.weight: [1536, 384]
  blocks.1.fc1.bias: [1536]
  blocks.1.fc2.weight: [384, 1536]
  blocks.1.fc2.bias: [384]
  blocks.2.attn_temporal.qkv.weight: [1152, 384]
  blocks.2.attn_temporal.qkv.bias: [1152]
  blocks.2.attn_temporal.proj.weight: [384, 384]
  blocks.2.attn_temporal.proj.bias: [384]
  blocks.2.attn_spatial.qkv.weight: [1152, 384]
  blocks.2.attn_spatial.qkv.bias: [1152]
  blocks.2.attn_spatial.proj.weight: [384, 384]
  blocks.2.attn_spatial.proj.bias: [384]
  blocks.2.fc1.weight: [1536, 384]
  blocks.2.fc1.bias: [1536]
  blocks.2.fc2.weight: [384, 1536]
  blocks.2.fc2.bias: [384]
  blocks.3.attn_temporal.qkv.weight: [1152, 384]
  blocks.3.attn_temporal.qkv.bias: [1152]
  blocks.3.attn_temporal.proj.weight: [384, 384]
  blocks.3.attn_temporal.proj.bias: [384]
  blocks.3.attn_spatial.qkv.weight: [1152, 384]
  blocks.3.attn_spatial.qkv.bias: [1152]
  blocks.3.attn_spatial.proj.weight: [384, 384]
  blocks.3.attn_spatial.proj.bias: [384]
  blocks.3.fc1.weight: [1536, 384]
  blocks.3.fc1.bias: [1536]
  blocks.3.fc2.weight: [384, 1536]
  blocks.3.fc2.bias: [384]
  blocks.4.attn_temporal.qkv.weight: [1152, 384]
  blocks.4.attn_temporal.qkv.bias: [1152]
  blocks.4.attn_temporal.proj.weight: [384, 384]
  blocks.4.attn_temporal.proj.bias: [384]
  blocks.4.attn_spatial.qkv.weight: [1152, 384]
  blocks.4.attn_spatial.qkv.bias: [1152]
  blocks.4.attn_spatial.proj.weight: [384, 384]
  blocks.4.attn_spatial.proj.bias: [384]
  blocks.4.fc1.weight: [1536, 384]
  blocks.4.fc1.bias: [1536]
  blocks.4.fc2.weight: [384, 1536]
  blocks.4.fc2.bias: [384]
  blocks.5.attn_temporal.qkv.weight: [1152, 384]
  blocks.5.attn_temporal.qkv.bias: [1152]
  blocks.5.attn_temporal.proj.weight: [384, 384]
  blocks.5.attn_temporal.proj.bias: [384]
  blocks.5.attn_spatial.qkv.weight: [1152, 384]
  blocks.5.attn_spatial.qkv.bias: [1152]
  blocks.5.attn_spatial.proj.weight: [384, 384]
  blocks.5.attn_spatial.proj.bias: [384]
  blocks.5.fc1.weight: [1536, 384]
  blocks.5.fc1.bias: [1536]
  blocks.5.fc2.weight: [384, 1536]
  blocks.5.fc2.bias: [384]
  blocks.6.attn_temporal.qkv.weight: [1152, 384]
  blocks.6.attn_temporal.qkv.bias: [1152]
  blocks.6.attn_temporal.proj.weight: [384, 384]
  blocks.6.attn_temporal.proj.bias: [384]
  blocks.6.attn_spatial.qkv.weight: [1152, 384]
  blocks.6.attn_spatial.qkv.bias: [1152]
  blocks.6.attn_spatial.proj.weight: [384, 384]
  blocks.6.attn_spatial.proj.bias: [384]
  blocks.6.fc1.weight: [1536, 384]
  blocks.6.fc1.bias: [1536]
  blocks.6.fc2.weight: [384, 1536]
  blocks.6.fc2.bias: [384]
  blocks.7.attn_temporal.qkv.weight: [1152, 384]
  blocks.7.attn_temporal.qkv.bias: [1152]
  blocks.7.attn_temporal.proj.weight: [384, 384]
  blocks.7.attn_temporal.proj.bias: [384]
  blocks.7.attn_spatial.qkv.weight: [1152, 384]
  blocks.7.attn_spatial.qkv.bias: [1152]
  blocks.7.attn_spatial.proj.weight: [384, 384]
  blocks.7.attn_spatial.proj.bias: [384]
  blocks.7.fc1.weight: [1536, 384]
  blocks.7.fc1.bias: [1536]
  blocks.7.fc2.weight: [384, 1536]
  blocks.7.fc2.bias: [384]
  blocks.8.attn_temporal.qkv.weight: [1152, 384]
  blocks.8.attn_temporal.qkv.bias: [1152]
  blocks.8.attn_temporal.proj.weight: [384, 384]
  blocks.8.attn_temporal.proj.bias: [384]
  blocks.8.attn_spatial.qkv.weight: [1152, 384]
  blocks.8.attn_spatial.qkv.bias: [1152]
  blocks.8.attn_spatial.proj.weight: [384, 384]
  blocks.8.attn_spatial.proj.bias: [384]
  blocks.8.fc1.weight: [1536, 384]
  blocks.8.fc1.bias: [1536]
  blocks.8.fc2.weight: [384, 1536]
  blocks.8.fc2.bias: [384]
  blocks.9.attn_temporal.qkv.weight: [1152, 384]
  blocks.9.attn_temporal.qkv.bias: [1152]
  blocks.9.attn_temporal.proj.weight: [384, 384]
  blocks.9.attn_temporal.proj.bias: [384]
  blocks.9.attn_spatial.qkv.weight: [1152, 384]
  blocks.9.attn_spatial.qkv.bias: [1152]
  blocks.9.attn_spatial.proj.weight: [384, 384]
  blocks.9.attn_spatial.proj.bias: [384]
  blocks.9.fc1.weight: [1536, 384]
  blocks.9.fc1.bias: [1536]
  blocks.9.fc2.weight: [384, 1536]
  blocks.9.fc2.bias: [384]
  blocks.10.attn_temporal.qkv.weight: [1152, 384]
  blocks.10.attn_temporal.qkv.bias: [1152]
  blocks.10.attn_temporal.proj.weight: [384, 384]
  blocks.10.attn_temporal.proj.bias: [384]
  blocks.10.attn_spatial.qkv.weight: [1152, 384]
  blocks.10.attn_spatial.qkv.bias: [1152]
  blocks.10.attn_spatial.proj.weight: [384, 384]
  blocks.10.attn_spatial.proj.bias: [384]
  blocks.10.fc1.weight: [1536, 384]
  blocks.10.fc1.bias: [1536]
  blocks.10.fc2.weight: [384, 1536]
  blocks.10.fc2.bias: [384]
  blocks.11.attn_temporal.qkv.weight: [1152, 384]
  blocks.11.attn_temporal.qkv.bias: [1152]
  blocks.11.attn_temporal.proj.weight: [384, 384]
  blocks.11.attn_temporal.proj.bias: [384]
  blocks.11.attn_spatial.qkv.weight: [1152, 384]
  blocks.11.attn_spatial.qkv.bias: [1152]
  blocks.11.attn_spatial.proj.weight: [384, 384]
  blocks.11.attn_spatial.proj.bias: [384]
  blocks.11.fc1.weight: [1536, 384]
  blocks.11.fc1.bias: [1536]
  blocks.11.fc2.weight: [384, 1536]
  blocks.11.fc2.bias: [384]
  heads.ef.weight: [2, 384]
  heads.ef.bias: [2]

DESIGN PRINCIPLES (follow these carefully):
1. Rich patch features (`patch_embed`): do NOT rely only on patch mean intensity. Build diverse within-patch filters (mean intensity, horizontal/vertical/±45° edge & wall-orientation filters, center-surround / dark-cavity vs bright-wall contrast, radial/arc curvature, and local texture/speckle).
2. Use the TimeSformer structure (temporal attention, spatial attention, and multiple blocks):
   - Use temporal attention + MLP to extract cardiac-cycle dynamics (temporal mean, motion amplitude `|x(t) - mean_t(x)|`, systolic/diastolic wall/valve displacement).
   - Use spatial attention + positional encodings (`pos_spatial`) to aggregate and compare across anatomical regions (e.g. left-right symmetry, apex-to-base brightness/chamber profile, central vertical septum vs horizontal layers vs circular short-axis ring, sector boundary/fill).
   - Use multiple blocks so later blocks combine spatial and temporal features cleanly rather than cramming everything into one shallow linear readout.
3. Careful logit calibration: normalize/balance the readout rows and biases in `heads.*` so all classes compete on comparable logit scales and no single class dominates by default. Double-check the sign of every feature weight (remember: blood cavities are DARK, walls/valves/pericardium are BRIGHT).

RULES:
- Write ONE self-contained Python code block (```python ... ```) defining `build_weights() -> dict[str, np.ndarray]`.
- Only `numpy` (imported as `np`) and Python's math/stdlib utilities are available; the code runs in an isolated sandbox with a short timeout and no network or filesystem access.
- NO TRAINING OR FITTING IS ALLOWED: do not generate synthetic training data or run gradient descent, optimization, least-squares fitting (`lstsq`, `minimize`, `polyfit`), or any iterative fitting loop. Write the weights directly from mathematical and domain principles.
- Every key in the returned dict must match the exact name and shape above, with finite `np.float32` arrays.


</details>

#### Reply

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """
    Handcrafted research baseline, not a validated EF measurement.

    Estimate soft blood occupancy in an assumed central LV region. Integrate
    transverse occupied widths (area proxy) and squared widths (disk-volume
    proxy) over depth. Compare the SAME frames for both proxies when selecting
    large- and small-cavity phases. A smaller systolic/diastolic ratio favors
    normal_ef. The anatomical prior, phase selection, and thresholds are
    heuristic; other views, foreshortening, or dropout can invalidate them.
    """
    D, H, FF = 384, 64, 1536
    w = {}

    def zeros(key, shape):
        w[key] = np.zeros(shape, dtype=np.float32)
        return w[key]

    pos = zeros("pos_spatial", (196, D))
    zeros("pos_temporal", (16, D))  # No assumed starting phase or clip period.
    patch = zeros("patch_embed.weight", (D, 256))
    zeros("patch_embed.bias", (D,))
    for b in range(12):
        p = f"blocks.{b}."
        for a in ("attn_temporal.", "attn_spatial."):
            zeros(p + a + "qkv.weight", (3 * D, D))
            zeros(p + a + "qkv.bias", (3 * D,))
            zeros(p + a + "proj.weight", (D, D))
            zeros(p + a + "proj.bias", (D,))
        zeros(p + "fc1.weight", (FF, D))
        zeros(p + "fc1.bias", (FF,))
        zeros(p + "fc2.weight", (D, FF))
        zeros(p + "fc2.bias", (D,))
    head = zeros("heads.ef.weight", (2, D))
    zeros("heads.ef.bias", (2,))

    # Small affine-form compiler. None denotes the constant coordinate.
    one = {None: 1.0}

    def form(*parts):
        d = {}
        for scale, coeff in parts:
            for i, v in coeff.items():
                d[i] = d.get(i, 0.0) + scale * v
        return d

    def attention(b, axis, h, terms, values):
        # Score = sum_j qform_j(query) * kform_j(key).
        # values lists (fresh destination channel, value form).
        p = f"blocks.{b}.attn_{axis}."
        m, bias = w[p + "qkv.weight"], w[p + "qkv.bias"]
        proj = w[p + "proj.weight"]
        start = H * h

        def write(row, d, scale):
            for i, v in d.items():
                if i is None:
                    bias[row] = scale * v
                else:
                    m[row, i] = scale * v

        for j, (q, k) in enumerate(terms):
            write(start + j, q, 8.0)  # Cancels 1/sqrt(64).
            write(D + start + j, k, 1.0)
        for j, (dst, v) in enumerate(values):
            write(2 * D + start + j, v, 1.0)
            proj[dst, start + j] = 1.0

    used = [0] * 12

    def neuron(b, affine, dst, gain):
        j = used[b]
        used[b] += 1
        p = f"blocks.{b}."
        for i, v in affine.items():
            if i is None:
                w[p + "fc1.bias"][j] = v
            else:
                w[p + "fc1.weight"][j, i] = v
        w[p + "fc2.weight"][dst, j] = gain

    def hinge(b, d, dst, gain, k):
        neuron(b, form((k, d)), dst, gain / k)

    def ramp(b, d, dst, gain=1.0, k=18.0):
        # Smooth approximation of gain * clip(d, 0, 1).
        hinge(b, d, dst, gain, k)
        hinge(b, form((1, d), (-1, one)), dst, -gain, k)

    def absolute(b, d, dst, gain, k=100.0):
        hinge(b, d, dst, gain, k)
        hinge(b, form((-1, d)), dst, gain, k)

    def square(b, d, dst, gain=1.0, k=0.16):
        # GELU(z)+GELU(-z) = sqrt(2/pi)*z^2 + O(z^4).
        c = gain / (math.sqrt(2 / math.pi) * k * k)
        neuron(b, form((k, d)), dst, c)
        neuron(b, form((-k, d)), dst, c)

    def product(b, u, v, dst):
        square(b, form((1, u), (1, v)), dst, 0.25)
        square(b, form((1, u), (-1, v)), dst, -0.25)

    # 0 = patch mean, 1:17 = separate subpatch means. Classify these
    # subpatches before averaging to retain fractional cavity coverage.
    patch[0] = 1.0 / 256
    for r in range(4):
        for c in range(4):
            tile = patch[1 + 4 * r + c].reshape(16, 16)
            tile[4*r:4*r+4, 4*c:4*c+4] = 1.0 / 16

    yy, xx = np.mgrid[:16, :16]
    u, v = (xx - 7.5) / 8.0, (yy - 7.5) / 8.0
    radius = np.sqrt(u*u + v*v)
    filters = [
        np.tanh(3*u), np.tanh(3*v), np.tanh(2*(u+v)), np.tanh(2*(u-v)),
        np.exp(-4*radius**2), np.exp(-18*(radius-0.72)**2),
        np.exp(-12*(v-0.55*u*u+0.18)**2),
        np.exp(-12*(u+0.55*v*v-0.18)**2),
        np.cos(2*math.pi*u), np.cos(2*math.pi*v),
        (-1.0)**(xx//2 + yy//2), (-1.0)**(xx + yy),
    ]
    for j, f in enumerate(filters, 17):
        f = f - f.mean()
        patch[j] = (2.0 * f / np.abs(f).sum()).ravel()

    X, Y, X2, Y2, SECTOR, AXIS, FIELD, UPPER, LOWER = range(64, 73)
    for i in range(196):
        y, x = (i//14 + 0.5)/14, (i%14 + 0.5)/14
        halfwidth = min(0.52, 0.055 + 0.94*y)
        side = np.clip((halfwidth - abs(x-0.5))/0.065, 0, 1)
        far = np.clip((1.04 - math.hypot(x-0.5, y))/0.075, 0, 1)
        sector = float(side * far)
        cx = 0.50 + 0.085*y
        pos[i, 64:73] = [
            x, y, x*x, y*y, sector,
            -0.5*((x-cx)/0.135)**2 - 12*(1-sector),
            -0.5*((x-0.51)/0.235)**2 - 0.5*((y-0.48)/0.24)**2
            - 15*(1-sector),
            -0.5*((y-0.385)/0.139)**2,
            -0.5*((y-0.54)/0.130)**2,
        ]

    def gaussian(qcenter, coord, coord2, sigma):
        # Omit the query-only constant in the Gaussian log kernel.
        s = 1.0 / sigma**2
        return [(qcenter, {coord: s}), (one, {coord2: -0.5*s})]

    HI, LO, DETAIL, IMOTION, LOCAL, BLOOD, BT, XC, BMOTION = range(80, 89)
    MID, MIRROR, COST, GATE, BG, DBG, DIG, WIDTH, VOL = range(89, 98)

    # Stable gain references: bright- and dark-biased pools INSIDE the
    # field, computed from time means rather than the current cardiac phase.
    attention(0, "temporal", 0, [],
              [(32+j, {j: 1}) for j in range(29)])
    for h, (dst, beta) in enumerate(((HI, 9.0), (LO, -11.0))):
        attention(0, "spatial", h, [(one, {FIELD: 1, 32: beta})],
                  [(dst, {32: 1})])

    for j in range(17, 29):
        absolute(0, {j: 1}, DETAIL, 1/12)
        absolute(0, {j: 1, j+32: -1}, IMOTION, 0.35/12)
    for j in range(1, 17):
        absolute(0, {j: 1, j+32: -1}, IMOTION, 0.65/16)

    terms = gaussian({X: 1}, X, X2, 0.135) + gaussian({Y: 1}, Y, Y2, 0.135)
    attention(1, "spatial", 0, terms + [(one, {SECTOR: 6})],
              [(LOCAL, {32: 1})])
    for j in range(1, 17):
        # Darker than a gain-adjusted threshold => MORE blood evidence.
        # Strong within-patch wall/texture contrast slightly lowers threshold.
        threshold_minus_tile = {
            None: 0.078, HI: 0.155, LO: 0.27, LOCAL: 0.09,
            DETAIL: -0.14, j: -1,
        }
        ramp(1, form((1/0.105, threshold_minus_tile), (0.5, one)),
             BLOOD, 1/16, 14.0)

    # Estimate a time-stable, depth-dependent cavity centerline.
    attention(2, "temporal", 0, [], [(BT, {BLOOD: 1})])
    attention(2, "spatial", 0,
              gaussian({Y: 1}, Y, Y2, 0.09) + [(one, {AXIS: 1, BT: 5.0})],
              [(XC, {X: 1})])
    absolute(2, {BLOOD: 1, BT: -1}, BMOTION, 1.0, 65.0)

    # A lateral dark patch is less convincing if the path to the
    # centerline crosses solid tissue, or if it is outside the sector.
    for h, (qx, dst, sx) in enumerate((
            ({X: 0.5, XC: 0.5}, MID, 0.048),
            ({X: -1, XC: 2}, MIRROR, 0.070))):
        attention(3, "spatial", h,
                  gaussian(qx, X, X2, sx) + gaussian({Y: 1}, Y, Y2, 0.052),
                  [(dst, {BT: 1})])
    for sign in (1, -1):
        ramp(3, {X: sign/0.10, XC: -sign/0.10, None: -0.155/0.10}, COST)
    ramp(3, {None: 0.64/0.54, MID: -1/0.54}, COST, 0.58)
    ramp(3, {None: 0.43/0.40, MIRROR: -1/0.40}, COST, 0.18)
    ramp(4, {SECTOR: 1, COST: -1}, GATE)

    product(5, {BLOOD: 1}, {GATE: 1}, BG)
    product(5, {BMOTION: 1}, {GATE: 1}, DBG)
    product(5, {IMOTION: 1, HI: -0.08, LO: 0.08}, {GATE: 1}, DIG)

    # Mean across x with a narrow depth kernel. Scaling by 3.5 gives
    # convenient units and leaves the systolic/diastolic ratio unchanged.
    attention(6, "spatial", 0, gaussian({Y: 1}, Y, Y2, 0.047),
              [(WIDTH, {BG: 3.5})])
    square(6, {WIDTH: 1}, VOL)
    for h, (prior, base) in enumerate(((UPPER, 98), (LOWER, 102))):
        attention(7, "spatial", h, [(one, {prior: 1})], [
            (base, {VOL: 1}), (base+1, {WIDTH: 1}),
            (base+2, {DBG: 3.5}), (base+3, {DIG: 3.5}),
        ])

    # Each temporal head selects frames by coherent regional size, NOT by
    # independent patch extremes (which can confuse translation with EF).
    # Include a weak upper-region vote less affected by basal valve motion.
    for pair, upper_fraction in enumerate((0.66, 1.0)):
        a = upper_fraction
        volume = {98: a, 102: 1-a}
        area = {99: a, 103: 1-a}
        size = form((0.64, volume), (0.36, area))
        for phase, beta in enumerate((78.0, -78.0)):  # ED-like, ES-like
            h = 2*pair + phase
            dst = 106 + 2*h
            attention(8, "temporal", h, [(one, form((beta, size)))],
                      [(dst, volume), (dst+1, area)])

    # Piecewise-linear log(1+x/e) from its analytic secants, not a fit.
    # The floor e prevents tiny inferred cavities dominating the score.
    def log_vote(channel, scale, vote):
        knots = (0, 0.035, 0.075, 0.15, 0.28, 0.50, 0.85,
                 1.35, 2.1, 3.4, 5.5, 9.0, 16.0)
        e = 0.075
        prev = 0.0
        for l, r in zip(knots[:-1], knots[1:]):
            slope = math.log1p((r-l)/(e+l))/(r-l)
            hinge(9, {channel: scale, None: -l}, 114,
                  vote*(slope-prev), 180.0)
            prev = slope

    for pair, vote in enumerate((0.84, 0.16)):
        ed = 106 + 4*pair
        es = ed + 2
        # Nominal volume boundary is ES/ED=0.50. Allow modest attenuation
        # from phase sampling, soft extrema, and depth weighting. The area
        # boundary is higher because area does not measure a third dimension.
        for offset, ratio, weight in ((0, 0.55, 0.70), (1, 0.70, 0.48)):
            log_vote(ed+offset, ratio, vote*weight)
            log_vote(es+offset, 1.0, -vote*weight)

    # Secondary evidence from local blood/wall displacement. Bound its
    # contribution: speckle, valve motion and probe motion are not EF.
    motion = {100: 0.66, 104: 0.34, 99: -0.20*0.66, 103: -0.20*0.34}
    intensity = {101: 0.66, 105: 0.34}
    attention(10, "temporal", 0, [], [(115, motion), (116, intensity)])
    aux = {115: 0.26, 116: 0.52}
    # Symmetric clip, zero at zero.
    for sign in (1, -1):
        ramp(10, form((sign/0.07, aux)), 117, sign*0.07)

    # Remaining unused residual branches are exact identities. Logits are
    # antisymmetric margins, not calibrated clinical probabilities.
    head[0, [114, 117]] = 1.0
    head[1] = -head[0]
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `ef`: balanced accuracy 0.573 (chance 0.500), accuracy 0.573
AUROC of your `reduced_ef` probability: 0.699 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
normal_ef        0.273                          60
reduced_ef       0.873                         240
Confusion matrix (rows: true class, columns: your prediction):
                   normal_ef    reduced_ef
normal_ef                 41           109
reduced_ef                19           131
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """
    Handcrafted research baseline, not a validated EF measurement.

    Estimate soft blood occupancy in an assumed central LV region. Integrate
    transverse occupied widths (area proxy) and squared widths (disk-volume
    proxy) over depth. Compare the SAME frames for both proxies when selecting
    large- and small-cavity phases. A smaller systolic/diastolic ratio favors
    normal_ef. The anatomical prior, phase selection, and thresholds are
    heuristic; other views, foreshortening, or dropout can invalidate them.
    """
    D, H, FF = 384, 64, 1536
    w = {}

    def zeros(key, shape):
        w[key] = np.zeros(shape, dtype=np.float32)
        return w[key]

    pos = zeros("pos_spatial", (196, D))
    zeros("pos_temporal", (16, D))  # No assumed starting phase or clip period.
    patch = zeros("patch_embed.weight", (D, 256))
    zeros("patch_embed.bias", (D,))
    for b in range(12):
        p = f"blocks.{b}."
        for a in ("attn_temporal.", "attn_spatial."):
            zeros(p + a + "qkv.weight", (3 * D, D))
            zeros(p + a + "qkv.bias", (3 * D,))
            zeros(p + a + "proj.weight", (D, D))
            zeros(p + a + "proj.bias", (D,))
        zeros(p + "fc1.weight", (FF, D))
        zeros(p + "fc1.bias", (FF,))
        zeros(p + "fc2.weight", (D, FF))
        zeros(p + "fc2.bias", (D,))
    head = zeros("heads.ef.weight", (2, D))
    zeros("heads.ef.bias", (2,))

    # Small affine-form compiler. None denotes the constant coordinate.
    one = {None: 1.0}

    def form(*parts):
        d = {}
        for scale, coeff in parts:
            for i, v in coeff.items():
                d[i] = d.get(i, 0.0) + scale * v
        return d

    def attention(b, axis, h, terms, values):
        # Score = sum_j qform_j(query) * kform_j(key).
        # values lists (fresh destination channel, value form).
        p = f"blocks.{b}.attn_{axis}."
        m, bias = w[p + "qkv.weight"], w[p + "qkv.bias"]
        proj = w[p + "proj.weight"]
        start = H * h

        def write(row, d, scale):
            for i, v in d.items():
                if i is None:
                    bias[row] = scale * v
                else:
                    m[row, i] = scale * v

        for j, (q, k) in enumerate(terms):
            write(start + j, q, 8.0)  # Cancels 1/sqrt(64).
            write(D + start + j, k, 1.0)
        for j, (dst, v) in enumerate(values):
            write(2 * D + start + j, v, 1.0)
            proj[dst, start + j] = 1.0

    used = [0] * 12

    def neuron(b, affine, dst, gain):
        j = used[b]
        used[b] += 1
        p = f"blocks.{b}."
        for i, v in affine.items():
            if i is None:
                w[p + "fc1.bias"][j] = v
            else:
                w[p + "fc1.weight"][j, i] = v
        w[p + "fc2.weight"][dst, j] = gain

    def hinge(b, d, dst, gain, k):
        neuron(b, form((k, d)), dst, gain / k)

    def ramp(b, d, dst, gain=1.0, k=18.0):
        # Smooth approximation of gain * clip(d, 0, 1).
        hinge(b, d, dst, gain, k)
        hinge(b, form((1, d), (-1, one)), dst, -gain, k)

    def absolute(b, d, dst, gain, k=100.0):
        hinge(b, d, dst, gain, k)
        hinge(b, form((-1, d)), dst, gain, k)

    def square(b, d, dst, gain=1.0, k=0.16):
        # GELU(z)+GELU(-z) = sqrt(2/pi)*z^2 + O(z^4).
        c = gain / (math.sqrt(2 / math.pi) * k * k)
        neuron(b, form((k, d)), dst, c)
        neuron(b, form((-k, d)), dst, c)

    def product(b, u, v, dst):
        square(b, form((1, u), (1, v)), dst, 0.25)
        square(b, form((1, u), (-1, v)), dst, -0.25)

    # 0 = patch mean, 1:17 = separate subpatch means. Classify these
    # subpatches before averaging to retain fractional cavity coverage.
    patch[0] = 1.0 / 256
    for r in range(4):
        for c in range(4):
            tile = patch[1 + 4 * r + c].reshape(16, 16)
            tile[4*r:4*r+4, 4*c:4*c+4] = 1.0 / 16

    yy, xx = np.mgrid[:16, :16]
    u, v = (xx - 7.5) / 8.0, (yy - 7.5) / 8.0
    radius = np.sqrt(u*u + v*v)
    filters = [
        np.tanh(3*u), np.tanh(3*v), np.tanh(2*(u+v)), np.tanh(2*(u-v)),
        np.exp(-4*radius**2), np.exp(-18*(radius-0.72)**2),
        np.exp(-12*(v-0.55*u*u+0.18)**2),
        np.exp(-12*(u+0.55*v*v-0.18)**2),
        np.cos(2*math.pi*u), np.cos(2*math.pi*v),
        (-1.0)**(xx//2 + yy//2), (-1.0)**(xx + yy),
    ]
    for j, f in enumerate(filters, 17):
        f = f - f.mean()
        patch[j] = (2.0 * f / np.abs(f).sum()).ravel()

    X, Y, X2, Y2, SECTOR, AXIS, FIELD, UPPER, LOWER = range(64, 73)
    for i in range(196):
        y, x = (i//14 + 0.5)/14, (i%14 + 0.5)/14
        halfwidth = min(0.52, 0.055 + 0.94*y)
        side = np.clip((halfwidth - abs(x-0.5))/0.065, 0, 1)
        far = np.clip((1.04 - math.hypot(x-0.5, y))/0.075, 0, 1)
        sector = float(side * far)
        cx = 0.50 + 0.085*y
        pos[i, 64:73] = [
            x, y, x*x, y*y, sector,
            -0.5*((x-cx)/0.135)**2 - 12*(1-sector),
            -0.5*((x-0.51)/0.235)**2 - 0.5*((y-0.48)/0.24)**2
            - 15*(1-sector),
            -0.5*((y-0.385)/0.139)**2,
            -0.5*((y-0.54)/0.130)**2,
        ]

    def gaussian(qcenter, coord, coord2, sigma):
        # Omit the query-only constant in the Gaussian log kernel.
        s = 1.0 / sigma**2
        return [(qcenter, {coord: s}), (one, {coord2: -0.5*s})]

    HI, LO, DETAIL, IMOTION, LOCAL, BLOOD, BT, XC, BMOTION = range(80, 89)
    MID, MIRROR, COST, GATE, BG, DBG, DIG, WIDTH, VOL = range(89, 98)

    # Stable gain references: bright- and dark-biased pools INSIDE the
    # field, computed from time means rather than the current cardiac phase.
    attention(0, "temporal", 0, [],
              [(32+j, {j: 1}) for j in range(29)])
    for h, (dst, beta) in enumerate(((HI, 9.0), (LO, -11.0))):
        attention(0, "spatial", h, [(one, {FIELD: 1, 32: beta})],
                  [(dst, {32: 1})])

    for j in range(17, 29):
        absolute(0, {j: 1}, DETAIL, 1/12)
        absolute(0, {j: 1, j+32: -1}, IMOTION, 0.35/12)
    for j in range(1, 17):
        absolute(0, {j: 1, j+32: -1}, IMOTION, 0.65/16)

    terms = gaussian({X: 1}, X, X2, 0.135) + gaussian({Y: 1}, Y, Y2, 0.135)
    attention(1, "spatial", 0, terms + [(one, {SECTOR: 6})],
              [(LOCAL, {32: 1})])
    for j in range(1, 17):
        # Darker than a gain-adjusted threshold => MORE blood evidence.
        # Strong within-patch wall/texture contrast slightly lowers threshold.
        threshold_minus_tile = {
            None: 0.078, HI: 0.155, LO: 0.27, LOCAL: 0.09,
            DETAIL: -0.14, j: -1,
        }
        ramp(1, form((1/0.105, threshold_minus_tile), (0.5, one)),
             BLOOD, 1/16, 14.0)

    # Estimate a time-stable, depth-dependent cavity centerline.
    attention(2, "temporal", 0, [], [(BT, {BLOOD: 1})])
    attention(2, "spatial", 0,
              gaussian({Y: 1}, Y, Y2, 0.09) + [(one, {AXIS: 1, BT: 5.0})],
              [(XC, {X: 1})])
    absolute(2, {BLOOD: 1, BT: -1}, BMOTION, 1.0, 65.0)

    # A lateral dark patch is less convincing if the path to the
    # centerline crosses solid tissue, or if it is outside the sector.
    for h, (qx, dst, sx) in enumerate((
            ({X: 0.5, XC: 0.5}, MID, 0.048),
            ({X: -1, XC: 2}, MIRROR, 0.070))):
        attention(3, "spatial", h,
                  gaussian(qx, X, X2, sx) + gaussian({Y: 1}, Y, Y2, 0.052),
                  [(dst, {BT: 1})])
    for sign in (1, -1):
        ramp(3, {X: sign/0.10, XC: -sign/0.10, None: -0.155/0.10}, COST)
    ramp(3, {None: 0.64/0.54, MID: -1/0.54}, COST, 0.58)
    ramp(3, {None: 0.43/0.40, MIRROR: -1/0.40}, COST, 0.18)
    ramp(4, {SECTOR: 1, COST: -1}, GATE)

    product(5, {BLOOD: 1}, {GATE: 1}, BG)
    product(5, {BMOTION: 1}, {GATE: 1}, DBG)
    product(5, {IMOTION: 1, HI: -0.08, LO: 0.08}, {GATE: 1}, DIG)

    # Mean across x with a narrow depth kernel. Scaling by 3.5 gives
    # convenient units and leaves the systolic/diastolic ratio unchanged.
    attention(6, "spatial", 0, gaussian({Y: 1}, Y, Y2, 0.047),
              [(WIDTH, {BG: 3.5})])
    square(6, {WIDTH: 1}, VOL)
    for h, (prior, base) in enumerate(((UPPER, 98), (LOWER, 102))):
        attention(7, "spatial", h, [(one, {prior: 1})], [
            (base, {VOL: 1}), (base+1, {WIDTH: 1}),
            (base+2, {DBG: 3.5}), (base+3, {DIG: 3.5}),
        ])

    # Each temporal head selects frames by coherent regional size, NOT by
    # independent patch extremes (which can confuse translation with EF).
    # Include a weak upper-region vote less affected by basal valve motion.
    for pair, upper_fraction in enumerate((0.66, 1.0)):
        a = upper_fraction
        volume = {98: a, 102: 1-a}
        area = {99: a, 103: 1-a}
        size = form((0.64, volume), (0.36, area))
        for phase, beta in enumerate((78.0, -78.0)):  # ED-like, ES-like
            h = 2*pair + phase
            dst = 106 + 2*h
            attention(8, "temporal", h, [(one, form((beta, size)))],
                      [(dst, volume), (dst+1, area)])

    # Piecewise-linear log(1+x/e) from its analytic secants, not a fit.
    # The floor e prevents tiny inferred cavities dominating the score.
    def log_vote(channel, scale, vote):
        knots = (0, 0.035, 0.075, 0.15, 0.28, 0.50, 0.85,
                 1.35, 2.1, 3.4, 5.5, 9.0, 16.0)
        e = 0.075
        prev = 0.0
        for l, r in zip(knots[:-1], knots[1:]):
            slope = math.log1p((r-l)/(e+l))/(r-l)
            hinge(9, {channel: scale, None: -l}, 114,
                  vote*(slope-prev), 180.0)
            prev = slope

    for pair, vote in enumerate((0.84, 0.16)):
        ed = 106 + 4*pair
        es = ed + 2
        # Nominal volume boundary is ES/ED=0.50. Allow modest attenuation
        # from phase sampling, soft extrema, and depth weighting. The area
        # boundary is higher because area does not measure a third dimension.
        for offset, ratio, weight in ((0, 0.55, 0.70), (1, 0.70, 0.48)):
            log_vote(ed+offset, ratio, vote*weight)
            log_vote(es+offset, 1.0, -vote*weight)

    # Secondary evidence from local blood/wall displacement. Bound its
    # contribution: speckle, valve motion and probe motion are not EF.
    motion = {100: 0.66, 104: 0.34, 99: -0.20*0.66, 103: -0.20*0.34}
    intensity = {101: 0.66, 105: 0.34}
    attention(10, "temporal", 0, [], [(115, motion), (116, intensity)])
    aux = {115: 0.26, 116: 0.52}
    # Symmetric clip, zero at zero.
    for sign in (1, -1):
        ramp(10, form((sign/0.07, aux)), 117, sign*0.07)

    # Remaining unused residual branches are exact identities. Logits are
    # antisymmetric margins, not calibrated clinical probabilities.
    head[0, [114, 117]] = 1.0
    head[1] = -head[0]
    return w
```

</details>

## Round 1

<details><summary>Prompt</summary>

Results of round 0 (you have 5 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `ef`: balanced accuracy 0.573 (chance 0.500), accuracy 0.573
AUROC of your `reduced_ef` probability: 0.699 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
normal_ef        0.273                          60
reduced_ef       0.873                         240
Confusion matrix (rows: true class, columns: your prediction):
                   normal_ef    reduced_ef
normal_ef                 41           109
reduced_ef                19           131

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # Revision: keep the cavity-size signal, but also estimate the positions of
    # two opposing walls. Their separation can change even when thresholding
    # fails to label all the intervening blood. Use less stringent contraction
    # thresholds: spatial averaging and soft phase selection attenuate extrema.
    # These are proxy measurements, not a clinically validated EF estimator.
    D, H, FF = 384, 64, 1536
    w = {}

    def zeros(name, shape):
        w[name] = np.zeros(shape, dtype=np.float32)
        return w[name]

    pos = zeros("pos_spatial", (196, D))
    zeros("pos_temporal", (16, D))
    patch = zeros("patch_embed.weight", (D, 256))
    zeros("patch_embed.bias", (D,))
    for b in range(12):
        p = f"blocks.{b}."
        for axis in ("attn_temporal.", "attn_spatial."):
            zeros(p + axis + "qkv.weight", (3 * D, D))
            zeros(p + axis + "qkv.bias", (3 * D,))
            zeros(p + axis + "proj.weight", (D, D))
            zeros(p + axis + "proj.bias", (D,))
        zeros(p + "fc1.weight", (FF, D))
        zeros(p + "fc1.bias", (FF,))
        zeros(p + "fc2.weight", (D, FF))
        zeros(p + "fc2.bias", (D,))
    head = zeros("heads.ef.weight", (2, D))
    zeros("heads.ef.bias", (2,))

    # Affine forms on token coordinates; None denotes a constant.
    one = {None: 1.0}

    def form(*parts):
        d = {}
        for scale, coeff in parts:
            for i, v in coeff.items():
                d[i] = d.get(i, 0.0) + scale * v
        return d

    def attention(b, axis, h, terms, values):
        p = f"blocks.{b}.attn_{axis}."
        mat = w[p + "qkv.weight"]
        bias = w[p + "qkv.bias"]
        proj = w[p + "proj.weight"]
        off = H * h

        def write(row, coeff, scale):
            for i, v in coeff.items():
                if i is None:
                    bias[row] = scale * v
                else:
                    mat[row, i] = scale * v

        for j, (q, k) in enumerate(terms):
            write(off + j, q, 8.0)  # Compensate for the attention scale.
            write(D + off + j, k, 1.0)
        for j, (dst, v) in enumerate(values):
            write(2 * D + off + j, v, 1.0)
            proj[dst, off + j] = 1.0

    used = [0] * 12

    def neuron(b, d, dst, gain):
        j = used[b]
        used[b] += 1
        p = f"blocks.{b}."
        for i, v in d.items():
            if i is None:
                w[p + "fc1.bias"][j] = v
            else:
                w[p + "fc1.weight"][j, i] = v
        w[p + "fc2.weight"][dst, j] = gain

    def hinge(b, d, dst, gain, k):
        neuron(b, form((k, d)), dst, gain / k)

    def ramp(b, d, dst, gain=1.0, k=18.0):
        hinge(b, d, dst, gain, k)
        hinge(b, form((1, d), (-1, one)), dst, -gain, k)

    def absolute(b, d, dst, gain, k=100.0):
        hinge(b, d, dst, gain, k)
        hinge(b, form((-1, d)), dst, gain, k)

    def square(b, d, dst, gain=1.0, k=0.16):
        c = gain / (math.sqrt(2 / math.pi) * k * k)
        neuron(b, form((k, d)), dst, c)
        neuron(b, form((-k, d)), dst, c)

    def product(b, u, v, dst):
        square(b, form((1, u), (1, v)), dst, 0.25)
        square(b, form((1, u), (-1, v)), dst, -0.25)

    patch[0] = 1 / 256
    for r in range(4):
        for c in range(4):
            tile = patch[1 + 4*r + c].reshape(16, 16)
            tile[4*r:4*r+4, 4*c:4*c+4] = 1 / 16

    yy, xx = np.mgrid[:16, :16]
    u, v = (xx - 7.5) / 8, (yy - 7.5) / 8
    rad = np.sqrt(u*u + v*v)
    filters = (
        np.tanh(3*u), np.tanh(3*v), np.tanh(2*(u+v)), np.tanh(2*(u-v)),
        np.exp(-4*rad**2), np.exp(-18*(rad-0.72)**2),
        np.exp(-12*(v-0.55*u*u+0.18)**2),
        np.exp(-12*(u+0.55*v*v-0.18)**2),
        np.cos(2*math.pi*u), np.cos(2*math.pi*v),
        (-1.0)**(xx//2 + yy//2), (-1.0)**(xx + yy),
    )
    for j, f in enumerate(filters, 17):
        f = f - f.mean()
        patch[j] = (2*f / np.abs(f).sum()).ravel()

    X, Y, X2, Y2, SECTOR, AXIS, FIELD, UPPER, LOWER = range(64, 73)
    for i in range(196):
        y, x = (i//14 + 0.5)/14, (i%14 + 0.5)/14
        halfwidth = min(0.52, 0.055 + 0.94*y)
        side = np.clip((halfwidth - abs(x-0.5))/0.065, 0, 1)
        far = np.clip((1.04 - math.hypot(x-0.5, y))/0.075, 0, 1)
        sector = float(side * far)
        cx = 0.50 + 0.085*y
        pos[i, 64:73] = [
            x, y, x*x, y*y, sector,
            -0.5*((x-cx)/0.135)**2 - 12*(1-sector),
            -0.5*((x-0.51)/0.235)**2 - 0.5*((y-0.48)/0.24)**2
            - 15*(1-sector),
            -0.5*((y-0.385)/0.139)**2,
            -0.5*((y-0.54)/0.130)**2,
        ]

    def gaussian(qcenter, coord, coord2, sigma):
        s = 1 / sigma**2
        return [(qcenter, {coord: s}), (one, {coord2: -0.5*s})]

    HI, LO, DETAIL, IMOTION, LOCAL, BLOOD, BT, XC, BMOTION = range(80, 89)
    MID, MIRROR, COST, GATE, BG, DBG, DIG, WIDTH, VOL = range(89, 98)
    LB, LI, RB, RI, XL, XR, SPAN, SPAN_U, SPAN_L = range(118, 127)

    # Clip-stable gain references and local dynamics.
    attention(0, "temporal", 0, [], [(32+j, {j: 1}) for j in range(29)])
    for h, (dst, beta) in enumerate(((HI, 9.0), (LO, -11.0))):
        attention(0, "spatial", h, [(one, {FIELD: 1, 32: beta})],
                  [(dst, {32: 1})])
    for j in range(17, 29):
        absolute(0, {j: 1}, DETAIL, 1/12)
        absolute(0, {j: 1, j+32: -1}, IMOTION, 0.35/12)
    for j in range(1, 17):
        absolute(0, {j: 1, j+32: -1}, IMOTION, 0.65/16)

    terms = gaussian({X: 1}, X, X2, 0.135) + gaussian({Y: 1}, Y, Y2, 0.135)
    attention(1, "spatial", 0, terms + [(one, {SECTOR: 6})],
              [(LOCAL, {32: 1})])
    for j in range(1, 17):
        delta = {None: 0.078, HI: 0.155, LO: 0.27, LOCAL: 0.09,
                 DETAIL: -0.14, j: -1}
        ramp(1, form((1/0.105, delta), (0.5, one)), BLOOD, 1/16, 14)

    attention(2, "temporal", 0, [], [(BT, {BLOOD: 1})])
    attention(2, "spatial", 0,
              gaussian({Y: 1}, Y, Y2, 0.09) + [(one, {AXIS: 1, BT: 5})],
              [(XC, {X: 1})])
    absolute(2, {BLOOD: 1, BT: -1}, BMOTION, 1.0, 65)

    for h, (qx, dst, sx) in enumerate((
            ({X: 0.5, XC: 0.5}, MID, 0.048),
            ({X: -1, XC: 2}, MIRROR, 0.070))):
        attention(3, "spatial", h,
                  gaussian(qx, X, X2, sx) + gaussian({Y: 1}, Y, Y2, 0.052),
                  [(dst, {BT: 1})])
    for h, (offset, occ, intensity) in enumerate((
            (-1/14, LB, LI), (1/14, RB, RI)), 2):
        attention(3, "spatial", h,
                  gaussian({X: 1, None: offset}, X, X2, 0.026)
                  + gaussian({Y: 1}, Y, Y2, 0.040),
                  [(occ, {BLOOD: 1}), (intensity, {0: 1})])

    for sign in (1, -1):
        ramp(3, {X: sign/0.10, XC: -sign/0.10, None: -0.155/0.10}, COST)
    ramp(3, {None: 0.64/0.54, MID: -1/0.54}, COST, 0.58)
    ramp(3, {None: 0.43/0.40, MIRROR: -1/0.40}, COST, 0.18)

    # Left lumen boundary: going left -> right, blood occupancy increases
    # and brightness decreases. Reverse both signs for the right boundary.
    left_transition = {RB: 3.6, LB: -3.6, LI: 4.5, RI: -4.5, 17: -2}
    for h, (sgn, dst) in enumerate(((1, XL), (-1, XR))):
        score = gaussian({XC: 1, None: -sgn*0.112}, X, X2, 0.078)
        score += gaussian({Y: 1}, Y, Y2, 0.057)
        score += [(one, form((sgn, left_transition), (1, {SECTOR: 3, MID: 0.8})))]
        attention(4, "spatial", h, score, [(dst, {X: 1})])
    hinge(4, {XR: 1, XL: -1}, SPAN, 3.5, 72)
    ramp(4, {SECTOR: 1, COST: -1}, GATE)

    product(5, {BLOOD: 1}, {GATE: 1}, BG)
    product(5, {BMOTION: 1}, {GATE: 1}, DBG)
    product(5, {IMOTION: 1, HI: -0.08, LO: 0.08}, {GATE: 1}, DIG)

    attention(6, "spatial", 0, gaussian({Y: 1}, Y, Y2, 0.047),
              [(WIDTH, {BG: 3.5})])
    square(6, {WIDTH: 1}, VOL)
    for h, (prior, base, span) in enumerate(((UPPER, 98, SPAN_U),
                                             (LOWER, 102, SPAN_L))):
        attention(7, "spatial", h, [(one, {prior: 1})], [
            (base, {VOL: 1}), (base+1, {WIDTH: 1}),
            (base+2, {DBG: 3.5}), (base+3, {DIG: 3.5}), (span, {SPAN: 1}),
        ])

    wall = {SPAN_U: 0.68, SPAN_L: 0.32}
    for pair, a in enumerate((0.66, 1.0)):
        volume = {98: a, 102: 1-a}
        area = {99: a, 103: 1-a}
        size = form((0.58, volume), (0.32, area), (0.10, wall))
        for phase, beta in enumerate((78, -78)):
            h = 2*pair + phase
            dst = 106 + 2*h
            attention(8, "temporal", h, [(one, form((beta, size)))],
                      [(dst, volume), (dst+1, area)])

    # A separate phase estimate lets wall tracking contribute when the
    # occupancy mask is insensitive, without selecting each wall's own peak.
    wall_size = form((0.66, wall), (0.34, {98: 0.66, 102: 0.34}))
    for h, beta in enumerate((65, -65), 4):
        attention(8, "temporal", h, [(one, form((beta, wall_size)))],
                  [(127+h-4, wall)])

    def log_vote(ch, scale, vote):
        knots = (0, 0.035, 0.075, 0.15, 0.28, 0.50, 0.85,
                 1.35, 2.1, 3.4, 5.5, 9, 16)
        floor = 0.075
        prev = 0.0
        for l, r in zip(knots[:-1], knots[1:]):
            slope = math.log1p((r-l)/(floor+l))/(r-l)
            hinge(9, {ch: scale, None: -l}, 114, vote*(slope-prev), 180)
            prev = slope

    # Positive vote when ES proxy < ratio * ED proxy. Change the ratios
    # rather than adding a fixed normal-class bonus to uninformative clips.
    for pair, vote in enumerate((0.84, 0.16)):
        ed = 106 + 4*pair
        es = ed + 2
        for offset, ratio, weight in ((0, 0.72, 0.70), (1, 0.84, 0.48)):
            log_vote(ed+offset, ratio, vote*weight)
            log_vote(es+offset, 1, -vote*weight)
    log_vote(127, 0.87, 0.34)
    log_vote(128, 1, -0.34)

    # Weak residual-caliber cue: a wide lumen persisting at the small phase
    # favors reduced EF. Bound it since apparent caliber depends on zoom.
    caliber = {None: 0.76, 128: -1}
    for sign in (1, -1):
        ramp(9, form((sign/0.38, caliber)), 129, sign*0.065)

    motion = {100: 0.66, 104: 0.34, 99: -0.20*0.66, 103: -0.20*0.34}
    intensity = {101: 0.66, 105: 0.34}
    attention(10, "temporal", 0, [], [(115, motion), (116, intensity)])
    aux = {115: 0.30, 116: 0.58}
    for sign in (1, -1):
        ramp(10, form((sign/0.085, aux)), 117, sign*0.085)

    head[0, [114, 117, 129]] = 1
    head[1] = -head[0]
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `ef`: balanced accuracy 0.627 (chance 0.500), accuracy 0.627
AUROC of your `reduced_ef` probability: 0.712 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
normal_ef        0.820                         208
reduced_ef       0.433                          92
Confusion matrix (rows: true class, columns: your prediction):
                   normal_ef    reduced_ef
normal_ef                123            27
reduced_ef                85            65
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # Revision: keep the cavity-size signal, but also estimate the positions of
    # two opposing walls. Their separation can change even when thresholding
    # fails to label all the intervening blood. Use less stringent contraction
    # thresholds: spatial averaging and soft phase selection attenuate extrema.
    # These are proxy measurements, not a clinically validated EF estimator.
    D, H, FF = 384, 64, 1536
    w = {}

    def zeros(name, shape):
        w[name] = np.zeros(shape, dtype=np.float32)
        return w[name]

    pos = zeros("pos_spatial", (196, D))
    zeros("pos_temporal", (16, D))
    patch = zeros("patch_embed.weight", (D, 256))
    zeros("patch_embed.bias", (D,))
    for b in range(12):
        p = f"blocks.{b}."
        for axis in ("attn_temporal.", "attn_spatial."):
            zeros(p + axis + "qkv.weight", (3 * D, D))
            zeros(p + axis + "qkv.bias", (3 * D,))
            zeros(p + axis + "proj.weight", (D, D))
            zeros(p + axis + "proj.bias", (D,))
        zeros(p + "fc1.weight", (FF, D))
        zeros(p + "fc1.bias", (FF,))
        zeros(p + "fc2.weight", (D, FF))
        zeros(p + "fc2.bias", (D,))
    head = zeros("heads.ef.weight", (2, D))
    zeros("heads.ef.bias", (2,))

    # Affine forms on token coordinates; None denotes a constant.
    one = {None: 1.0}

    def form(*parts):
        d = {}
        for scale, coeff in parts:
            for i, v in coeff.items():
                d[i] = d.get(i, 0.0) + scale * v
        return d

    def attention(b, axis, h, terms, values):
        p = f"blocks.{b}.attn_{axis}."
        mat = w[p + "qkv.weight"]
        bias = w[p + "qkv.bias"]
        proj = w[p + "proj.weight"]
        off = H * h

        def write(row, coeff, scale):
            for i, v in coeff.items():
                if i is None:
                    bias[row] = scale * v
                else:
                    mat[row, i] = scale * v

        for j, (q, k) in enumerate(terms):
            write(off + j, q, 8.0)  # Compensate for the attention scale.
            write(D + off + j, k, 1.0)
        for j, (dst, v) in enumerate(values):
            write(2 * D + off + j, v, 1.0)
            proj[dst, off + j] = 1.0

    used = [0] * 12

    def neuron(b, d, dst, gain):
        j = used[b]
        used[b] += 1
        p = f"blocks.{b}."
        for i, v in d.items():
            if i is None:
                w[p + "fc1.bias"][j] = v
            else:
                w[p + "fc1.weight"][j, i] = v
        w[p + "fc2.weight"][dst, j] = gain

    def hinge(b, d, dst, gain, k):
        neuron(b, form((k, d)), dst, gain / k)

    def ramp(b, d, dst, gain=1.0, k=18.0):
        hinge(b, d, dst, gain, k)
        hinge(b, form((1, d), (-1, one)), dst, -gain, k)

    def absolute(b, d, dst, gain, k=100.0):
        hinge(b, d, dst, gain, k)
        hinge(b, form((-1, d)), dst, gain, k)

    def square(b, d, dst, gain=1.0, k=0.16):
        c = gain / (math.sqrt(2 / math.pi) * k * k)
        neuron(b, form((k, d)), dst, c)
        neuron(b, form((-k, d)), dst, c)

    def product(b, u, v, dst):
        square(b, form((1, u), (1, v)), dst, 0.25)
        square(b, form((1, u), (-1, v)), dst, -0.25)

    patch[0] = 1 / 256
    for r in range(4):
        for c in range(4):
            tile = patch[1 + 4*r + c].reshape(16, 16)
            tile[4*r:4*r+4, 4*c:4*c+4] = 1 / 16

    yy, xx = np.mgrid[:16, :16]
    u, v = (xx - 7.5) / 8, (yy - 7.5) / 8
    rad = np.sqrt(u*u + v*v)
    filters = (
        np.tanh(3*u), np.tanh(3*v), np.tanh(2*(u+v)), np.tanh(2*(u-v)),
        np.exp(-4*rad**2), np.exp(-18*(rad-0.72)**2),
        np.exp(-12*(v-0.55*u*u+0.18)**2),
        np.exp(-12*(u+0.55*v*v-0.18)**2),
        np.cos(2*math.pi*u), np.cos(2*math.pi*v),
        (-1.0)**(xx//2 + yy//2), (-1.0)**(xx + yy),
    )
    for j, f in enumerate(filters, 17):
        f = f - f.mean()
        patch[j] = (2*f / np.abs(f).sum()).ravel()

    X, Y, X2, Y2, SECTOR, AXIS, FIELD, UPPER, LOWER = range(64, 73)
    for i in range(196):
        y, x = (i//14 + 0.5)/14, (i%14 + 0.5)/14
        halfwidth = min(0.52, 0.055 + 0.94*y)
        side = np.clip((halfwidth - abs(x-0.5))/0.065, 0, 1)
        far = np.clip((1.04 - math.hypot(x-0.5, y))/0.075, 0, 1)
        sector = float(side * far)
        cx = 0.50 + 0.085*y
        pos[i, 64:73] = [
            x, y, x*x, y*y, sector,
            -0.5*((x-cx)/0.135)**2 - 12*(1-sector),
            -0.5*((x-0.51)/0.235)**2 - 0.5*((y-0.48)/0.24)**2
            - 15*(1-sector),
            -0.5*((y-0.385)/0.139)**2,
            -0.5*((y-0.54)/0.130)**2,
        ]

    def gaussian(qcenter, coord, coord2, sigma):
        s = 1 / sigma**2
        return [(qcenter, {coord: s}), (one, {coord2: -0.5*s})]

    HI, LO, DETAIL, IMOTION, LOCAL, BLOOD, BT, XC, BMOTION = range(80, 89)
    MID, MIRROR, COST, GATE, BG, DBG, DIG, WIDTH, VOL = range(89, 98)
    LB, LI, RB, RI, XL, XR, SPAN, SPAN_U, SPAN_L = range(118, 127)

    # Clip-stable gain references and local dynamics.
    attention(0, "temporal", 0, [], [(32+j, {j: 1}) for j in range(29)])
    for h, (dst, beta) in enumerate(((HI, 9.0), (LO, -11.0))):
        attention(0, "spatial", h, [(one, {FIELD: 1, 32: beta})],
                  [(dst, {32: 1})])
    for j in range(17, 29):
        absolute(0, {j: 1}, DETAIL, 1/12)
        absolute(0, {j: 1, j+32: -1}, IMOTION, 0.35/12)
    for j in range(1, 17):
        absolute(0, {j: 1, j+32: -1}, IMOTION, 0.65/16)

    terms = gaussian({X: 1}, X, X2, 0.135) + gaussian({Y: 1}, Y, Y2, 0.135)
    attention(1, "spatial", 0, terms + [(one, {SECTOR: 6})],
              [(LOCAL, {32: 1})])
    for j in range(1, 17):
        delta = {None: 0.078, HI: 0.155, LO: 0.27, LOCAL: 0.09,
                 DETAIL: -0.14, j: -1}
        ramp(1, form((1/0.105, delta), (0.5, one)), BLOOD, 1/16, 14)

    attention(2, "temporal", 0, [], [(BT, {BLOOD: 1})])
    attention(2, "spatial", 0,
              gaussian({Y: 1}, Y, Y2, 0.09) + [(one, {AXIS: 1, BT: 5})],
              [(XC, {X: 1})])
    absolute(2, {BLOOD: 1, BT: -1}, BMOTION, 1.0, 65)

    for h, (qx, dst, sx) in enumerate((
            ({X: 0.5, XC: 0.5}, MID, 0.048),
            ({X: -1, XC: 2}, MIRROR, 0.070))):
        attention(3, "spatial", h,
                  gaussian(qx, X, X2, sx) + gaussian({Y: 1}, Y, Y2, 0.052),
                  [(dst, {BT: 1})])
    for h, (offset, occ, intensity) in enumerate((
            (-1/14, LB, LI), (1/14, RB, RI)), 2):
        attention(3, "spatial", h,
                  gaussian({X: 1, None: offset}, X, X2, 0.026)
                  + gaussian({Y: 1}, Y, Y2, 0.040),
                  [(occ, {BLOOD: 1}), (intensity, {0: 1})])

    for sign in (1, -1):
        ramp(3, {X: sign/0.10, XC: -sign/0.10, None: -0.155/0.10}, COST)
    ramp(3, {None: 0.64/0.54, MID: -1/0.54}, COST, 0.58)
    ramp(3, {None: 0.43/0.40, MIRROR: -1/0.40}, COST, 0.18)

    # Left lumen boundary: going left -> right, blood occupancy increases
    # and brightness decreases. Reverse both signs for the right boundary.
    left_transition = {RB: 3.6, LB: -3.6, LI: 4.5, RI: -4.5, 17: -2}
    for h, (sgn, dst) in enumerate(((1, XL), (-1, XR))):
        score = gaussian({XC: 1, None: -sgn*0.112}, X, X2, 0.078)
        score += gaussian({Y: 1}, Y, Y2, 0.057)
        score += [(one, form((sgn, left_transition), (1, {SECTOR: 3, MID: 0.8})))]
        attention(4, "spatial", h, score, [(dst, {X: 1})])
    hinge(4, {XR: 1, XL: -1}, SPAN, 3.5, 72)
    ramp(4, {SECTOR: 1, COST: -1}, GATE)

    product(5, {BLOOD: 1}, {GATE: 1}, BG)
    product(5, {BMOTION: 1}, {GATE: 1}, DBG)
    product(5, {IMOTION: 1, HI: -0.08, LO: 0.08}, {GATE: 1}, DIG)

    attention(6, "spatial", 0, gaussian({Y: 1}, Y, Y2, 0.047),
              [(WIDTH, {BG: 3.5})])
    square(6, {WIDTH: 1}, VOL)
    for h, (prior, base, span) in enumerate(((UPPER, 98, SPAN_U),
                                             (LOWER, 102, SPAN_L))):
        attention(7, "spatial", h, [(one, {prior: 1})], [
            (base, {VOL: 1}), (base+1, {WIDTH: 1}),
            (base+2, {DBG: 3.5}), (base+3, {DIG: 3.5}), (span, {SPAN: 1}),
        ])

    wall = {SPAN_U: 0.68, SPAN_L: 0.32}
    for pair, a in enumerate((0.66, 1.0)):
        volume = {98: a, 102: 1-a}
        area = {99: a, 103: 1-a}
        size = form((0.58, volume), (0.32, area), (0.10, wall))
        for phase, beta in enumerate((78, -78)):
            h = 2*pair + phase
            dst = 106 + 2*h
            attention(8, "temporal", h, [(one, form((beta, size)))],
                      [(dst, volume), (dst+1, area)])

    # A separate phase estimate lets wall tracking contribute when the
    # occupancy mask is insensitive, without selecting each wall's own peak.
    wall_size = form((0.66, wall), (0.34, {98: 0.66, 102: 0.34}))
    for h, beta in enumerate((65, -65), 4):
        attention(8, "temporal", h, [(one, form((beta, wall_size)))],
                  [(127+h-4, wall)])

    def log_vote(ch, scale, vote):
        knots = (0, 0.035, 0.075, 0.15, 0.28, 0.50, 0.85,
                 1.35, 2.1, 3.4, 5.5, 9, 16)
        floor = 0.075
        prev = 0.0
        for l, r in zip(knots[:-1], knots[1:]):
            slope = math.log1p((r-l)/(floor+l))/(r-l)
            hinge(9, {ch: scale, None: -l}, 114, vote*(slope-prev), 180)
            prev = slope

    # Positive vote when ES proxy < ratio * ED proxy. Change the ratios
    # rather than adding a fixed normal-class bonus to uninformative clips.
    for pair, vote in enumerate((0.84, 0.16)):
        ed = 106 + 4*pair
        es = ed + 2
        for offset, ratio, weight in ((0, 0.72, 0.70), (1, 0.84, 0.48)):
            log_vote(ed+offset, ratio, vote*weight)
            log_vote(es+offset, 1, -vote*weight)
    log_vote(127, 0.87, 0.34)
    log_vote(128, 1, -0.34)

    # Weak residual-caliber cue: a wide lumen persisting at the small phase
    # favors reduced EF. Bound it since apparent caliber depends on zoom.
    caliber = {None: 0.76, 128: -1}
    for sign in (1, -1):
        ramp(9, form((sign/0.38, caliber)), 129, sign*0.065)

    motion = {100: 0.66, 104: 0.34, 99: -0.20*0.66, 103: -0.20*0.34}
    intensity = {101: 0.66, 105: 0.34}
    attention(10, "temporal", 0, [], [(115, motion), (116, intensity)])
    aux = {115: 0.30, 116: 0.58}
    for sign in (1, -1):
        ramp(10, form((sign/0.085, aux)), 117, sign*0.085)

    head[0, [114, 117, 129]] = 1
    head[1] = -head[0]
    return w
```

</details>

## Round 2

<details><summary>Prompt</summary>

Results of round 1 (you have 4 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `ef`: balanced accuracy 0.627 (chance 0.500), accuracy 0.627
AUROC of your `reduced_ef` probability: 0.712 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
normal_ef        0.820                         208
reduced_ef       0.433                          92
Confusion matrix (rows: true class, columns: your prediction):
                   normal_ef    reduced_ef
normal_ef                123            27
reduced_ef                85            65

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # The previous model favored normal EF. Use intermediate cavity-ratio
    # thresholds, and add an independent measure of contraction: match local
    # image features between the large- and small-cavity phases and compare
    # the signed displacements of opposite walls. This is a research heuristic,
    # not a validated measurement of EF.
    D, H, FF = 384, 64, 1536
    w = {}

    def zeros(name, shape):
        w[name] = np.zeros(shape, dtype=np.float32)
        return w[name]

    pos = zeros("pos_spatial", (196, D))
    zeros("pos_temporal", (16, D))
    patch = zeros("patch_embed.weight", (D, 256))
    zeros("patch_embed.bias", (D,))
    for b in range(12):
        p = f"blocks.{b}."
        for axis in ("attn_temporal.", "attn_spatial."):
            zeros(p + axis + "qkv.weight", (3 * D, D))
            zeros(p + axis + "qkv.bias", (3 * D,))
            zeros(p + axis + "proj.weight", (D, D))
            zeros(p + axis + "proj.bias", (D,))
        zeros(p + "fc1.weight", (FF, D))
        zeros(p + "fc1.bias", (FF,))
        zeros(p + "fc2.weight", (D, FF))
        zeros(p + "fc2.bias", (D,))
    head = zeros("heads.ef.weight", (2, D))
    zeros("heads.ef.bias", (2,))

    one = {None: 1.0}

    def form(*parts):
        d = {}
        for scale, coeff in parts:
            for i, v in coeff.items():
                d[i] = d.get(i, 0.0) + scale * v
        return d

    def attention(b, axis, h, terms, values):
        p = f"blocks.{b}.attn_{axis}."
        mat = w[p + "qkv.weight"]
        bias = w[p + "qkv.bias"]
        proj = w[p + "proj.weight"]
        off = H * h

        def write(row, coeff, scale):
            for i, v in coeff.items():
                if i is None:
                    bias[row] = scale * v
                else:
                    mat[row, i] = scale * v

        for j, (q, k) in enumerate(terms):
            write(off + j, q, 8.0)
            write(D + off + j, k, 1.0)
        for j, (dst, v) in enumerate(values):
            write(2 * D + off + j, v, 1.0)
            proj[dst, off + j] = 1.0

    used = [0] * 12

    def neuron(b, d, dst, gain):
        j = used[b]
        used[b] += 1
        p = f"blocks.{b}."
        for i, v in d.items():
            if i is None:
                w[p + "fc1.bias"][j] = v
            else:
                w[p + "fc1.weight"][j, i] = v
        w[p + "fc2.weight"][dst, j] = gain

    def hinge(b, d, dst, gain, k):
        neuron(b, form((k, d)), dst, gain / k)

    def ramp(b, d, dst, gain=1.0, k=18.0):
        hinge(b, d, dst, gain, k)
        hinge(b, form((1, d), (-1, one)), dst, -gain, k)

    def absolute(b, d, dst, gain, k=100.0):
        hinge(b, d, dst, gain, k)
        hinge(b, form((-1, d)), dst, gain, k)

    def square(b, d, dst, gain=1.0, k=0.16):
        c = gain / (math.sqrt(2 / math.pi) * k * k)
        neuron(b, form((k, d)), dst, c)
        neuron(b, form((-k, d)), dst, c)

    def product(b, u, v, dst):
        square(b, form((1, u), (1, v)), dst, 0.25)
        square(b, form((1, u), (-1, v)), dst, -0.25)

    patch[0] = 1 / 256
    for r in range(4):
        for c in range(4):
            tile = patch[1 + 4*r + c].reshape(16, 16)
            tile[4*r:4*r+4, 4*c:4*c+4] = 1 / 16
    for r in range(2):
        for c in range(2):
            tile = patch[73 + 2*r + c].reshape(16, 16)
            tile[8*r:8*r+8, 8*c:8*c+8] = 1 / 64

    yy, xx = np.mgrid[:16, :16]
    u, v = (xx - 7.5) / 8, (yy - 7.5) / 8
    rad = np.sqrt(u*u + v*v)
    filters = (
        np.tanh(3*u), np.tanh(3*v), np.tanh(2*(u+v)), np.tanh(2*(u-v)),
        np.exp(-4*rad**2), np.exp(-18*(rad-0.72)**2),
        np.exp(-12*(v-0.55*u*u+0.18)**2),
        np.exp(-12*(u+0.55*v*v-0.18)**2),
        np.cos(2*math.pi*u), np.cos(2*math.pi*v),
        (-1.0)**(xx//2 + yy//2), (-1.0)**(xx + yy),
    )
    for j, f in enumerate(filters, 17):
        f = f - f.mean()
        patch[j] = (2*f / np.abs(f).sum()).ravel()

    X, Y, X2, Y2, SECTOR, AXIS, FIELD, UPPER, LOWER = range(64, 73)
    APEX, BASE = 77, 78
    for i in range(196):
        y, x = (i//14 + 0.5)/14, (i%14 + 0.5)/14
        halfwidth = min(0.52, 0.055 + 0.94*y)
        side = np.clip((halfwidth - abs(x-0.5))/0.065, 0, 1)
        far = np.clip((1.04 - math.hypot(x-0.5, y))/0.075, 0, 1)
        sector = float(side * far)
        cx = 0.50 + 0.085*y
        pos[i, 64:73] = [
            x, y, x*x, y*y, sector,
            -0.5*((x-cx)/0.135)**2 - 12*(1-sector),
            -0.5*((x-0.51)/0.235)**2 - 0.5*((y-0.48)/0.24)**2
            - 15*(1-sector),
            -0.5*((y-0.385)/0.139)**2,
            -0.5*((y-0.54)/0.130)**2,
        ]
        pos[i, APEX] = -0.5*((y-0.265)/0.089)**2
        pos[i, BASE] = -0.5*((y-0.585)/0.088)**2

    def gaussian(qcenter, coord, coord2, sigma):
        s = 1 / sigma**2
        return [(qcenter, {coord: s}), (one, {coord2: -0.5*s})]

    HI, LO, DETAIL, IMOTION, LOCAL, BLOOD, BT, XC, BMOTION = range(80, 89)
    MID, MIRROR, COST, GATE, BG, DBG, DIG, WIDTH, VOL = range(89, 98)
    LB, LI, RB, RI, XL, XR, SPAN, SPAN_U, SPAN_L = range(118, 127)
    LPR, RPR = 130, 131
    NB = 132                      # Four offset means
    ED, ES = 140, 152             # Phase-specific descriptors
    ED2, ES2 = 164, 165           # Descriptor energies
    FX, FY, RX, RY = range(166, 170)
    EDGE_ED = 170
    LEFT_DX, RIGHT_DX, AP_DY, BA_DY, SHORTEN = range(171, 176)

    attention(0, "temporal", 0, [], [(32+j, {j: 1}) for j in range(29)])
    for h, (dst, beta) in enumerate(((HI, 9.0), (LO, -11.0))):
        attention(0, "spatial", h, [(one, {FIELD: 1, 32: beta})],
                  [(dst, {32: 1})])
    for j in range(17, 29):
        absolute(0, {j: 1}, DETAIL, 1/12)
        absolute(0, {j: 1, j+32: -1}, IMOTION, 0.35/12)
    for j in range(1, 17):
        absolute(0, {j: 1, j+32: -1}, IMOTION, 0.65/16)

    terms = gaussian({X: 1}, X, X2, 0.135) + gaussian({Y: 1}, Y, Y2, 0.135)
    attention(1, "spatial", 0, terms + [(one, {SECTOR: 6})],
              [(LOCAL, {32: 1})])
    for j in range(1, 17):
        delta = {None: 0.078, HI: 0.155, LO: 0.27, LOCAL: 0.09,
                 DETAIL: -0.14, j: -1}
        ramp(1, form((1/0.105, delta), (0.5, one)), BLOOD, 1/16, 14)

    attention(2, "temporal", 0, [], [(BT, {BLOOD: 1})])
    attention(2, "spatial", 0,
              gaussian({Y: 1}, Y, Y2, 0.09) + [(one, {AXIS: 1, BT: 5})],
              [(XC, {X: 1})])
    absolute(2, {BLOOD: 1, BT: -1}, BMOTION, 1.0, 65)

    for h, (qx, dst, sx) in enumerate((
            ({X: 0.5, XC: 0.5}, MID, 0.048),
            ({X: -1, XC: 2}, MIRROR, 0.070))):
        attention(3, "spatial", h,
                  gaussian(qx, X, X2, sx) + gaussian({Y: 1}, Y, Y2, 0.052),
                  [(dst, {BT: 1})])
    for h, (offset, occ, intensity) in enumerate((
            (-1/14, LB, LI), (1/14, RB, RI)), 2):
        attention(3, "spatial", h,
                  gaussian({X: 1, None: offset}, X, X2, 0.026)
                  + gaussian({Y: 1}, Y, Y2, 0.040),
                  [(occ, {BLOOD: 1}), (intensity, {0: 1})])
    for sign in (1, -1):
        ramp(3, {X: sign/0.10, XC: -sign/0.10, None: -0.155/0.10}, COST)
    ramp(3, {None: 0.64/0.54, MID: -1/0.54}, COST, 0.58)
    ramp(3, {None: 0.43/0.40, MIRROR: -1/0.40}, COST, 0.18)
    for offset, dst in ((-0.112, LPR), (0.112, RPR)):
        square(3, {X: 1, XC: -1, None: -offset}, dst, -0.5/0.073**2)

    left_transition = {RB: 3.6, LB: -3.6, LI: 4.5, RI: -4.5, 17: -2}
    for h, (sgn, dst) in enumerate(((1, XL), (-1, XR))):
        score = gaussian({XC: 1, None: -sgn*0.112}, X, X2, 0.078)
        score += gaussian({Y: 1}, Y, Y2, 0.057)
        score += [(one, form((sgn, left_transition), (1, {SECTOR: 3, MID: 0.8})))]
        attention(4, "spatial", h, score, [(dst, {X: 1})])
    hinge(4, {XR: 1, XL: -1}, SPAN, 3.5, 72)
    ramp(4, {SECTOR: 1, COST: -1}, GATE)

    product(5, {BLOOD: 1}, {GATE: 1}, BG)
    product(5, {BMOTION: 1}, {GATE: 1}, DBG)
    product(5, {IMOTION: 1, HI: -0.08, LO: 0.08}, {GATE: 1}, DIG)

    attention(6, "spatial", 0, gaussian({Y: 1}, Y, Y2, 0.047),
              [(WIDTH, {BG: 3.5})])
    square(6, {WIDTH: 1}, VOL)
    for j, (dx, dy) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
        kernel = gaussian({X: 1, None: dx/14}, X, X2, 0.038)
        kernel += gaussian({Y: 1, None: dy/14}, Y, Y2, 0.038)
        attention(6, "spatial", j+1, kernel, [(NB+j, {0: 1})])

    for h, (prior, base, span) in enumerate(((UPPER, 98, SPAN_U),
                                             (LOWER, 102, SPAN_L))):
        attention(7, "spatial", h, [(one, {prior: 1})], [
            (base, {VOL: 1}), (base+1, {WIDTH: 1}),
            (base+2, {DBG: 3.5}), (base+3, {DIG: 3.5}), (span, {SPAN: 1}),
        ])

    wall = {SPAN_U: 0.68, SPAN_L: 0.32}
    features = [73, 74, 75, 76, NB, NB+1, NB+2, NB+3, BLOOD]
    precision = [54., 54., 54., 54., 38., 38., 38., 38., 3.5]
    for pair, a in enumerate((0.66, 1.0)):
        volume = {98: a, 102: 1-a}
        area = {99: a, 103: 1-a}
        size = form((0.58, volume), (0.32, area), (0.10, wall))
        for phase, beta in enumerate((78, -78)):
            h = 2*pair + phase
            dst = 106 + 2*h
            values = [(dst, volume), (dst+1, area)]
            if pair == 0:
                template = (ED, ES)[phase]
                values += [(template+j, {ch: 1}) for j, ch in enumerate(features)]
                if phase == 0:
                    values.append((EDGE_ED, left_transition))
            attention(8, "temporal", h, [(one, form((beta, size)))], values)

    wall_size = form((0.66, wall), (0.34, {98: 0.66, 102: 0.34}))
    for h, beta in enumerate((65, -65), 4):
        attention(8, "temporal", h, [(one, form((beta, wall_size)))],
                  [(127+h-4, wall)])

    # Gaussian patch correspondence:
    # log affinity = spatial log prior - 0.5 * weighted descriptor distance^2.
    # The query norm cancels in softmax. Matching both ways cancels static
    # position-dependent drift (including drift at sector boundaries).
    for template, energy in ((ED, ED2), (ES, ES2)):
        for j, p in enumerate(precision):
            square(8, {template+j: 1}, energy, p, k=0.10)
    for h, (q, k, k2, ox, oy) in enumerate((
            (ED, ES, ES2, FX, FY), (ES, ED, ED2, RX, RY))):
        terms = gaussian({X: 1}, X, X2, 0.066) + gaussian({Y: 1}, Y, Y2, 0.070)
        terms += [({q+j: 1}, {k+j: p}) for j, p in enumerate(precision)]
        terms += [(one, {k2: -0.5, SECTOR: 2.5})]
        attention(9, "spatial", h, terms, [(ox, {X: 1}), (oy, {Y: 1})])

    def log_vote(ch, scale, vote):
        knots = (0, 0.035, 0.075, 0.15, 0.28, 0.50, 0.85,
                 1.35, 2.1, 3.4, 5.5, 9, 16)
        floor = 0.075
        prev = 0.0
        for l, r in zip(knots[:-1], knots[1:]):
            slope = math.log1p((r-l)/(floor+l))/(r-l)
            hinge(9, {ch: scale, None: -l}, 114, vote*(slope-prev), 180)
            prev = slope

    for pair, vote in enumerate((0.84, 0.16)):
        ed, es = 106 + 4*pair, 108 + 4*pair
        for off, ratio, weight in ((0, 0.655, 0.70), (1, 0.782, 0.48)):
            log_vote(ed+off, ratio, vote*weight)
            log_vote(es+off, 1.0, -vote*weight)
    log_vote(127, 0.85, 0.34)
    log_vote(128, 1.0, -0.34)

    caliber = {None: 0.76, 128: -1}
    for sign in (1, -1):
        ramp(9, form((sign/0.38, caliber)), 129, sign*0.065)

    motion = {100: 0.66, 104: 0.34, 99: -0.20*0.66, 103: -0.20*0.34}
    intensity = {101: 0.66, 105: 0.34}
    attention(10, "temporal", 0, [], [(115, motion), (116, intensity)])
    aux = {115: 0.30, 116: 0.58}
    for sign in (1, -1):
        ramp(10, form((sign/0.085, aux)), 117, sign*0.085)

    dx = {FX: 0.5, RX: -0.5}
    dy = {FY: 0.5, RY: -0.5}
    for h, (prior, orientation, dst) in enumerate((
            (LPR, 1.0, LEFT_DX), (RPR, -1.0, RIGHT_DX))):
        attention(10, "spatial", h, [(one, {
            prior: 1, EDGE_ED: 0.34*orientation, SECTOR: 5,
            UPPER: 0.65, LOWER: 0.35, MID: 0.6,
        })], [(dst, dx)])
    for h, (depth, dst) in enumerate(((APEX, AP_DY), (BASE, BA_DY)), 2):
        attention(10, "spatial", h, [(one, {
            depth: 1, AXIS: 0.90, SECTOR: 4, DETAIL: 3.0, ED+8: -1.25,
        })], [(dst, dy)])

    # In apical views shortening means left wall rightward, right wall
    # leftward, and base probe-ward relative to apex (smaller row index).
    # Differences of regional displacements reject common probe translation.
    contraction = {
        LEFT_DX: 1, RIGHT_DX: -1, AP_DY: 0.50, BA_DY: -0.50, None: -0.024,
    }
    for sign in (1, -1):
        ramp(11, form((sign/0.048, contraction)), SHORTEN, sign*0.19)

    head[0, [114, 117, 129, SHORTEN]] = 1
    head[1] = -head[0]
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `ef`: balanced accuracy 0.647 (chance 0.500), accuracy 0.647
AUROC of your `reduced_ef` probability: 0.713 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
normal_ef        0.720                         172
reduced_ef       0.573                         128
Confusion matrix (rows: true class, columns: your prediction):
                   normal_ef    reduced_ef
normal_ef                108            42
reduced_ef                64            86
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # The previous model favored normal EF. Use intermediate cavity-ratio
    # thresholds, and add an independent measure of contraction: match local
    # image features between the large- and small-cavity phases and compare
    # the signed displacements of opposite walls. This is a research heuristic,
    # not a validated measurement of EF.
    D, H, FF = 384, 64, 1536
    w = {}

    def zeros(name, shape):
        w[name] = np.zeros(shape, dtype=np.float32)
        return w[name]

    pos = zeros("pos_spatial", (196, D))
    zeros("pos_temporal", (16, D))
    patch = zeros("patch_embed.weight", (D, 256))
    zeros("patch_embed.bias", (D,))
    for b in range(12):
        p = f"blocks.{b}."
        for axis in ("attn_temporal.", "attn_spatial."):
            zeros(p + axis + "qkv.weight", (3 * D, D))
            zeros(p + axis + "qkv.bias", (3 * D,))
            zeros(p + axis + "proj.weight", (D, D))
            zeros(p + axis + "proj.bias", (D,))
        zeros(p + "fc1.weight", (FF, D))
        zeros(p + "fc1.bias", (FF,))
        zeros(p + "fc2.weight", (D, FF))
        zeros(p + "fc2.bias", (D,))
    head = zeros("heads.ef.weight", (2, D))
    zeros("heads.ef.bias", (2,))

    one = {None: 1.0}

    def form(*parts):
        d = {}
        for scale, coeff in parts:
            for i, v in coeff.items():
                d[i] = d.get(i, 0.0) + scale * v
        return d

    def attention(b, axis, h, terms, values):
        p = f"blocks.{b}.attn_{axis}."
        mat = w[p + "qkv.weight"]
        bias = w[p + "qkv.bias"]
        proj = w[p + "proj.weight"]
        off = H * h

        def write(row, coeff, scale):
            for i, v in coeff.items():
                if i is None:
                    bias[row] = scale * v
                else:
                    mat[row, i] = scale * v

        for j, (q, k) in enumerate(terms):
            write(off + j, q, 8.0)
            write(D + off + j, k, 1.0)
        for j, (dst, v) in enumerate(values):
            write(2 * D + off + j, v, 1.0)
            proj[dst, off + j] = 1.0

    used = [0] * 12

    def neuron(b, d, dst, gain):
        j = used[b]
        used[b] += 1
        p = f"blocks.{b}."
        for i, v in d.items():
            if i is None:
                w[p + "fc1.bias"][j] = v
            else:
                w[p + "fc1.weight"][j, i] = v
        w[p + "fc2.weight"][dst, j] = gain

    def hinge(b, d, dst, gain, k):
        neuron(b, form((k, d)), dst, gain / k)

    def ramp(b, d, dst, gain=1.0, k=18.0):
        hinge(b, d, dst, gain, k)
        hinge(b, form((1, d), (-1, one)), dst, -gain, k)

    def absolute(b, d, dst, gain, k=100.0):
        hinge(b, d, dst, gain, k)
        hinge(b, form((-1, d)), dst, gain, k)

    def square(b, d, dst, gain=1.0, k=0.16):
        c = gain / (math.sqrt(2 / math.pi) * k * k)
        neuron(b, form((k, d)), dst, c)
        neuron(b, form((-k, d)), dst, c)

    def product(b, u, v, dst):
        square(b, form((1, u), (1, v)), dst, 0.25)
        square(b, form((1, u), (-1, v)), dst, -0.25)

    patch[0] = 1 / 256
    for r in range(4):
        for c in range(4):
            tile = patch[1 + 4*r + c].reshape(16, 16)
            tile[4*r:4*r+4, 4*c:4*c+4] = 1 / 16
    for r in range(2):
        for c in range(2):
            tile = patch[73 + 2*r + c].reshape(16, 16)
            tile[8*r:8*r+8, 8*c:8*c+8] = 1 / 64

    yy, xx = np.mgrid[:16, :16]
    u, v = (xx - 7.5) / 8, (yy - 7.5) / 8
    rad = np.sqrt(u*u + v*v)
    filters = (
        np.tanh(3*u), np.tanh(3*v), np.tanh(2*(u+v)), np.tanh(2*(u-v)),
        np.exp(-4*rad**2), np.exp(-18*(rad-0.72)**2),
        np.exp(-12*(v-0.55*u*u+0.18)**2),
        np.exp(-12*(u+0.55*v*v-0.18)**2),
        np.cos(2*math.pi*u), np.cos(2*math.pi*v),
        (-1.0)**(xx//2 + yy//2), (-1.0)**(xx + yy),
    )
    for j, f in enumerate(filters, 17):
        f = f - f.mean()
        patch[j] = (2*f / np.abs(f).sum()).ravel()

    X, Y, X2, Y2, SECTOR, AXIS, FIELD, UPPER, LOWER = range(64, 73)
    APEX, BASE = 77, 78
    for i in range(196):
        y, x = (i//14 + 0.5)/14, (i%14 + 0.5)/14
        halfwidth = min(0.52, 0.055 + 0.94*y)
        side = np.clip((halfwidth - abs(x-0.5))/0.065, 0, 1)
        far = np.clip((1.04 - math.hypot(x-0.5, y))/0.075, 0, 1)
        sector = float(side * far)
        cx = 0.50 + 0.085*y
        pos[i, 64:73] = [
            x, y, x*x, y*y, sector,
            -0.5*((x-cx)/0.135)**2 - 12*(1-sector),
            -0.5*((x-0.51)/0.235)**2 - 0.5*((y-0.48)/0.24)**2
            - 15*(1-sector),
            -0.5*((y-0.385)/0.139)**2,
            -0.5*((y-0.54)/0.130)**2,
        ]
        pos[i, APEX] = -0.5*((y-0.265)/0.089)**2
        pos[i, BASE] = -0.5*((y-0.585)/0.088)**2

    def gaussian(qcenter, coord, coord2, sigma):
        s = 1 / sigma**2
        return [(qcenter, {coord: s}), (one, {coord2: -0.5*s})]

    HI, LO, DETAIL, IMOTION, LOCAL, BLOOD, BT, XC, BMOTION = range(80, 89)
    MID, MIRROR, COST, GATE, BG, DBG, DIG, WIDTH, VOL = range(89, 98)
    LB, LI, RB, RI, XL, XR, SPAN, SPAN_U, SPAN_L = range(118, 127)
    LPR, RPR = 130, 131
    NB = 132                      # Four offset means
    ED, ES = 140, 152             # Phase-specific descriptors
    ED2, ES2 = 164, 165           # Descriptor energies
    FX, FY, RX, RY = range(166, 170)
    EDGE_ED = 170
    LEFT_DX, RIGHT_DX, AP_DY, BA_DY, SHORTEN = range(171, 176)

    attention(0, "temporal", 0, [], [(32+j, {j: 1}) for j in range(29)])
    for h, (dst, beta) in enumerate(((HI, 9.0), (LO, -11.0))):
        attention(0, "spatial", h, [(one, {FIELD: 1, 32: beta})],
                  [(dst, {32: 1})])
    for j in range(17, 29):
        absolute(0, {j: 1}, DETAIL, 1/12)
        absolute(0, {j: 1, j+32: -1}, IMOTION, 0.35/12)
    for j in range(1, 17):
        absolute(0, {j: 1, j+32: -1}, IMOTION, 0.65/16)

    terms = gaussian({X: 1}, X, X2, 0.135) + gaussian({Y: 1}, Y, Y2, 0.135)
    attention(1, "spatial", 0, terms + [(one, {SECTOR: 6})],
              [(LOCAL, {32: 1})])
    for j in range(1, 17):
        delta = {None: 0.078, HI: 0.155, LO: 0.27, LOCAL: 0.09,
                 DETAIL: -0.14, j: -1}
        ramp(1, form((1/0.105, delta), (0.5, one)), BLOOD, 1/16, 14)

    attention(2, "temporal", 0, [], [(BT, {BLOOD: 1})])
    attention(2, "spatial", 0,
              gaussian({Y: 1}, Y, Y2, 0.09) + [(one, {AXIS: 1, BT: 5})],
              [(XC, {X: 1})])
    absolute(2, {BLOOD: 1, BT: -1}, BMOTION, 1.0, 65)

    for h, (qx, dst, sx) in enumerate((
            ({X: 0.5, XC: 0.5}, MID, 0.048),
            ({X: -1, XC: 2}, MIRROR, 0.070))):
        attention(3, "spatial", h,
                  gaussian(qx, X, X2, sx) + gaussian({Y: 1}, Y, Y2, 0.052),
                  [(dst, {BT: 1})])
    for h, (offset, occ, intensity) in enumerate((
            (-1/14, LB, LI), (1/14, RB, RI)), 2):
        attention(3, "spatial", h,
                  gaussian({X: 1, None: offset}, X, X2, 0.026)
                  + gaussian({Y: 1}, Y, Y2, 0.040),
                  [(occ, {BLOOD: 1}), (intensity, {0: 1})])
    for sign in (1, -1):
        ramp(3, {X: sign/0.10, XC: -sign/0.10, None: -0.155/0.10}, COST)
    ramp(3, {None: 0.64/0.54, MID: -1/0.54}, COST, 0.58)
    ramp(3, {None: 0.43/0.40, MIRROR: -1/0.40}, COST, 0.18)
    for offset, dst in ((-0.112, LPR), (0.112, RPR)):
        square(3, {X: 1, XC: -1, None: -offset}, dst, -0.5/0.073**2)

    left_transition = {RB: 3.6, LB: -3.6, LI: 4.5, RI: -4.5, 17: -2}
    for h, (sgn, dst) in enumerate(((1, XL), (-1, XR))):
        score = gaussian({XC: 1, None: -sgn*0.112}, X, X2, 0.078)
        score += gaussian({Y: 1}, Y, Y2, 0.057)
        score += [(one, form((sgn, left_transition), (1, {SECTOR: 3, MID: 0.8})))]
        attention(4, "spatial", h, score, [(dst, {X: 1})])
    hinge(4, {XR: 1, XL: -1}, SPAN, 3.5, 72)
    ramp(4, {SECTOR: 1, COST: -1}, GATE)

    product(5, {BLOOD: 1}, {GATE: 1}, BG)
    product(5, {BMOTION: 1}, {GATE: 1}, DBG)
    product(5, {IMOTION: 1, HI: -0.08, LO: 0.08}, {GATE: 1}, DIG)

    attention(6, "spatial", 0, gaussian({Y: 1}, Y, Y2, 0.047),
              [(WIDTH, {BG: 3.5})])
    square(6, {WIDTH: 1}, VOL)
    for j, (dx, dy) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
        kernel = gaussian({X: 1, None: dx/14}, X, X2, 0.038)
        kernel += gaussian({Y: 1, None: dy/14}, Y, Y2, 0.038)
        attention(6, "spatial", j+1, kernel, [(NB+j, {0: 1})])

    for h, (prior, base, span) in enumerate(((UPPER, 98, SPAN_U),
                                             (LOWER, 102, SPAN_L))):
        attention(7, "spatial", h, [(one, {prior: 1})], [
            (base, {VOL: 1}), (base+1, {WIDTH: 1}),
            (base+2, {DBG: 3.5}), (base+3, {DIG: 3.5}), (span, {SPAN: 1}),
        ])

    wall = {SPAN_U: 0.68, SPAN_L: 0.32}
    features = [73, 74, 75, 76, NB, NB+1, NB+2, NB+3, BLOOD]
    precision = [54., 54., 54., 54., 38., 38., 38., 38., 3.5]
    for pair, a in enumerate((0.66, 1.0)):
        volume = {98: a, 102: 1-a}
        area = {99: a, 103: 1-a}
        size = form((0.58, volume), (0.32, area), (0.10, wall))
        for phase, beta in enumerate((78, -78)):
            h = 2*pair + phase
            dst = 106 + 2*h
            values = [(dst, volume), (dst+1, area)]
            if pair == 0:
                template = (ED, ES)[phase]
                values += [(template+j, {ch: 1}) for j, ch in enumerate(features)]
                if phase == 0:
                    values.append((EDGE_ED, left_transition))
            attention(8, "temporal", h, [(one, form((beta, size)))], values)

    wall_size = form((0.66, wall), (0.34, {98: 0.66, 102: 0.34}))
    for h, beta in enumerate((65, -65), 4):
        attention(8, "temporal", h, [(one, form((beta, wall_size)))],
                  [(127+h-4, wall)])

    # Gaussian patch correspondence:
    # log affinity = spatial log prior - 0.5 * weighted descriptor distance^2.
    # The query norm cancels in softmax. Matching both ways cancels static
    # position-dependent drift (including drift at sector boundaries).
    for template, energy in ((ED, ED2), (ES, ES2)):
        for j, p in enumerate(precision):
            square(8, {template+j: 1}, energy, p, k=0.10)
    for h, (q, k, k2, ox, oy) in enumerate((
            (ED, ES, ES2, FX, FY), (ES, ED, ED2, RX, RY))):
        terms = gaussian({X: 1}, X, X2, 0.066) + gaussian({Y: 1}, Y, Y2, 0.070)
        terms += [({q+j: 1}, {k+j: p}) for j, p in enumerate(precision)]
        terms += [(one, {k2: -0.5, SECTOR: 2.5})]
        attention(9, "spatial", h, terms, [(ox, {X: 1}), (oy, {Y: 1})])

    def log_vote(ch, scale, vote):
        knots = (0, 0.035, 0.075, 0.15, 0.28, 0.50, 0.85,
                 1.35, 2.1, 3.4, 5.5, 9, 16)
        floor = 0.075
        prev = 0.0
        for l, r in zip(knots[:-1], knots[1:]):
            slope = math.log1p((r-l)/(floor+l))/(r-l)
            hinge(9, {ch: scale, None: -l}, 114, vote*(slope-prev), 180)
            prev = slope

    for pair, vote in enumerate((0.84, 0.16)):
        ed, es = 106 + 4*pair, 108 + 4*pair
        for off, ratio, weight in ((0, 0.655, 0.70), (1, 0.782, 0.48)):
            log_vote(ed+off, ratio, vote*weight)
            log_vote(es+off, 1.0, -vote*weight)
    log_vote(127, 0.85, 0.34)
    log_vote(128, 1.0, -0.34)

    caliber = {None: 0.76, 128: -1}
    for sign in (1, -1):
        ramp(9, form((sign/0.38, caliber)), 129, sign*0.065)

    motion = {100: 0.66, 104: 0.34, 99: -0.20*0.66, 103: -0.20*0.34}
    intensity = {101: 0.66, 105: 0.34}
    attention(10, "temporal", 0, [], [(115, motion), (116, intensity)])
    aux = {115: 0.30, 116: 0.58}
    for sign in (1, -1):
        ramp(10, form((sign/0.085, aux)), 117, sign*0.085)

    dx = {FX: 0.5, RX: -0.5}
    dy = {FY: 0.5, RY: -0.5}
    for h, (prior, orientation, dst) in enumerate((
            (LPR, 1.0, LEFT_DX), (RPR, -1.0, RIGHT_DX))):
        attention(10, "spatial", h, [(one, {
            prior: 1, EDGE_ED: 0.34*orientation, SECTOR: 5,
            UPPER: 0.65, LOWER: 0.35, MID: 0.6,
        })], [(dst, dx)])
    for h, (depth, dst) in enumerate(((APEX, AP_DY), (BASE, BA_DY)), 2):
        attention(10, "spatial", h, [(one, {
            depth: 1, AXIS: 0.90, SECTOR: 4, DETAIL: 3.0, ED+8: -1.25,
        })], [(dst, dy)])

    # In apical views shortening means left wall rightward, right wall
    # leftward, and base probe-ward relative to apex (smaller row index).
    # Differences of regional displacements reject common probe translation.
    contraction = {
        LEFT_DX: 1, RIGHT_DX: -1, AP_DY: 0.50, BA_DY: -0.50, None: -0.024,
    }
    for sign in (1, -1):
        ramp(11, form((sign/0.048, contraction)), SHORTEN, sign*0.19)

    head[0, [114, 117, 129, SHORTEN]] = 1
    head[1] = -head[0]
    return w
```

</details>

## Round 3

<details><summary>Prompt</summary>

Results of round 2 (you have 3 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `ef`: balanced accuracy 0.647 (chance 0.500), accuracy 0.647
AUROC of your `reduced_ef` probability: 0.713 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
normal_ef        0.720                         172
reduced_ef       0.573                         128
Confusion matrix (rows: true class, columns: your prediction):
                   normal_ef    reduced_ef
normal_ef                108            42
reduced_ef                64            86

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # Add a row-wise, contiguous-lumen estimate. A bright patch at a wall
    # is not by itself a boundary: the proposed interval should also contain
    # predominantly dark blood. Use its contraction, its residual systolic
    # caliber, and a bounded local-motion vote alongside the previous cues.
    # This is a handcrafted research classifier, not a validated EF measure.
    D, H, FF = 384, 64, 1536
    w = {}

    def zeros(name, shape):
        w[name] = np.zeros(shape, dtype=np.float32)
        return w[name]

    pos = zeros("pos_spatial", (196, D))
    zeros("pos_temporal", (16, D))
    patch = zeros("patch_embed.weight", (D, 256))
    zeros("patch_embed.bias", (D,))
    for b in range(12):
        p = f"blocks.{b}."
        for a in ("attn_temporal.", "attn_spatial."):
            zeros(p+a+"qkv.weight", (3*D, D))
            zeros(p+a+"qkv.bias", (3*D,))
            zeros(p+a+"proj.weight", (D, D))
            zeros(p+a+"proj.bias", (D,))
        zeros(p+"fc1.weight", (FF, D))
        zeros(p+"fc1.bias", (FF,))
        zeros(p+"fc2.weight", (D, FF))
        zeros(p+"fc2.bias", (D,))
    head = zeros("heads.ef.weight", (2, D))
    zeros("heads.ef.bias", (2,))

    one = {None: 1.0}

    def form(*parts):
        d = {}
        for scale, coeff in parts:
            for i, v in coeff.items():
                d[i] = d.get(i, 0.0) + scale*v
        return d

    def attention(b, axis, h, terms, values):
        p = f"blocks.{b}.attn_{axis}."
        m, bias = w[p+"qkv.weight"], w[p+"qkv.bias"]
        proj = w[p+"proj.weight"]
        off = H*h

        def write(row, d, scale):
            for i, v in d.items():
                if i is None:
                    bias[row] = scale*v
                else:
                    m[row, i] = scale*v

        for j, (q, k) in enumerate(terms):
            write(off+j, q, 8)
            write(D+off+j, k, 1)
        for j, (dst, d) in enumerate(values):
            write(2*D+off+j, d, 1)
            proj[dst, off+j] = 1

    used = [0]*12

    def neuron(b, d, dst, gain):
        p = f"blocks.{b}."
        j = used[b]
        used[b] += 1
        for i, v in d.items():
            if i is None:
                w[p+"fc1.bias"][j] = v
            else:
                w[p+"fc1.weight"][j, i] = v
        w[p+"fc2.weight"][dst, j] = gain

    def hinge(b, d, dst, gain, k):
        neuron(b, form((k, d)), dst, gain/k)

    def ramp(b, d, dst, gain=1., k=18.):
        hinge(b, d, dst, gain, k)
        hinge(b, form((1, d), (-1, one)), dst, -gain, k)

    def absolute(b, d, dst, gain, k=100.):
        hinge(b, d, dst, gain, k)
        hinge(b, form((-1, d)), dst, gain, k)

    def square(b, d, dst, gain=1., k=0.16):
        c = gain/(math.sqrt(2/math.pi)*k*k)
        neuron(b, form((k, d)), dst, c)
        neuron(b, form((-k, d)), dst, c)

    def product(b, u, v, dst, gain=1.):
        square(b, form((1, u), (1, v)), dst, gain*0.25)
        square(b, form((1, u), (-1, v)), dst, -gain*0.25)

    def symmetric_clip(b, d, limit, dst, amplitude):
        for s in (-1, 1):
            ramp(b, form((s/limit, d)), dst, s*amplitude)

    def gaussian(q, coord, coord2, sigma):
        s = 1/sigma**2
        return [(q, {coord: s}), (one, {coord2: -0.5*s})]

    patch[0] = 1/256
    for n, start in ((4, 1), (2, 73)):
        k = 16//n
        for r in range(n):
            for c in range(n):
                patch[start+n*r+c].reshape(16, 16)[
                    k*r:k*(r+1), k*c:k*(c+1)
                ] = 1/(k*k)

    yy, xx = np.mgrid[:16, :16]
    u, v = (xx-7.5)/8, (yy-7.5)/8
    rad = np.sqrt(u*u+v*v)
    filters = (
        np.tanh(3*u), np.tanh(3*v), np.tanh(2*(u+v)), np.tanh(2*(u-v)),
        np.exp(-4*rad**2), np.exp(-18*(rad-0.72)**2),
        np.exp(-12*(v-0.55*u*u+0.18)**2),
        np.exp(-12*(u+0.55*v*v-0.18)**2),
        np.cos(2*math.pi*u), np.cos(2*math.pi*v),
        (-1.)**(xx//2+yy//2), (-1.)**(xx+yy),
    )
    for j, f in enumerate(filters, 17):
        f = f-f.mean()
        patch[j] = (2*f/np.abs(f).sum()).ravel()

    X, Y, X2, Y2, SECTOR, AXIS, FIELD, UPPER, LOWER = range(64, 73)
    APEX, BASE, COL = 77, 78, 182
    for i in range(196):
        r, c = divmod(i, 14)
        y, x = (r+0.5)/14, (c+0.5)/14
        halfwidth = min(0.52, 0.055+0.94*y)
        side = np.clip((halfwidth-abs(x-0.5))/0.065, 0, 1)
        far = np.clip((1.04-math.hypot(x-0.5, y))/0.075, 0, 1)
        sector = float(side*far)
        cx = 0.50+0.085*y
        pos[i, 64:73] = [
            x, y, x*x, y*y, sector,
            -0.5*((x-cx)/0.135)**2-12*(1-sector),
            -0.5*((x-0.51)/0.235)**2-0.5*((y-0.48)/0.24)**2-15*(1-sector),
            -0.5*((y-0.385)/0.139)**2, -0.5*((y-0.54)/0.130)**2,
        ]
        pos[i, APEX] = -0.5*((y-0.265)/0.089)**2
        pos[i, BASE] = -0.5*((y-0.585)/0.088)**2
        pos[i, COL+c] = 1

    HI, LO, DETAIL, IMOTION, LOCAL, BLOOD, BT, XC, BMOTION = range(80, 89)
    MID, MIRROR, COST, GATE, BG, DBG, DIG, WIDTH, VOL = range(89, 98)
    LB, LI, RB, RI, XL, XR, SPAN, SPAN_U, SPAN_L = range(118, 127)
    LPR, RPR, NB = 130, 131, 132
    ED, ES, ED2, ES2 = 140, 152, 164, 165
    FX, FY, RX, RY, EDGE_ED = range(166, 171)
    LEFT_DX, RIGHT_DX, AP_DY, BA_DY, SHORTEN = range(171, 176)
    AVG, PREFIX, LPEN, RPEN, CUTL, CUTR, CHORD, DISK = range(200, 208)
    DU, DL, CU, CL, CA, DISK_ED, DISK_ES, CAL_ES, A_ES, L_ES = range(208, 218)
    MOBILE, OCCUPIED, MOBVOTE, SIZETERM, TAPER = range(218, 223)

    attention(0, "temporal", 0, [], [(32+j, {j: 1}) for j in range(29)])
    for h, (dst, beta) in enumerate(((HI, 9.), (LO, -11.))):
        attention(0, "spatial", h, [(one, {FIELD: 1, 32: beta})], [(dst, {32: 1})])
    for j in range(17, 29):
        absolute(0, {j: 1}, DETAIL, 1/12)
        absolute(0, {j: 1, j+32: -1}, IMOTION, 0.35/12)
    for j in range(1, 17):
        absolute(0, {j: 1, j+32: -1}, IMOTION, 0.65/16)

    terms = gaussian({X: 1}, X, X2, 0.135)+gaussian({Y: 1}, Y, Y2, 0.135)
    attention(1, "spatial", 0, terms+[(one, {SECTOR: 6})], [(LOCAL, {32: 1})])
    for j in range(1, 17):
        delta = {None: 0.078, HI: 0.155, LO: 0.27, LOCAL: 0.09, DETAIL: -0.14, j: -1}
        ramp(1, form((1/0.105, delta), (0.5, one)), BLOOD, 1/16, 14)

    attention(2, "temporal", 0, [], [(BT, {BLOOD: 1})])
    attention(2, "spatial", 0,
              gaussian({Y: 1}, Y, Y2, 0.09)+[(one, {AXIS: 1, BT: 5})],
              [(XC, {X: 1})])
    absolute(2, {BLOOD: 1, BT: -1}, BMOTION, 1., 65)

    # PREFIX is the signed blood evidence integrated from column 0 to x.
    # Include half of the patch at the proposed cut. The softmax returns
    # an average; multiplying by 14*x restores the discrete integral.
    terms = gaussian({Y: 1}, Y, Y2, 0.041)
    for c in range(14):
        terms.append(({COL+c: 1}, {
            COL+j: (-math.log(2) if j == c else -22.) for j in range(c, 14)
        }))
    ev = {BLOOD: 1.45, 0: -1.7, HI: 0.24, LOCAL: 0.22, SECTOR: 1.55, None: -2.10}
    attention(2, "spatial", 1, terms, [(AVG, ev)])
    product(2, {X: 1}, {AVG: 1}, PREFIX, 14.)
    hinge(2, {X: 1, XC: -1, None: 0.012}, LPEN, -75, 95)
    hinge(2, {XC: 1, X: -1, None: 0.012}, RPEN, -75, 95)

    for h, (qx, dst, sx) in enumerate((
            ({X: 0.5, XC: 0.5}, MID, 0.048), ({X: -1, XC: 2}, MIRROR, 0.070))):
        attention(3, "spatial", h, gaussian(qx, X, X2, sx)+gaussian({Y: 1}, Y, Y2, 0.052),
                  [(dst, {BT: 1})])
    for h, (off, occ, intensity) in enumerate(((-1/14, LB, LI), (1/14, RB, RI)), 2):
        attention(3, "spatial", h,
                  gaussian({X: 1, None: off}, X, X2, 0.026)+gaussian({Y: 1}, Y, Y2, 0.040),
                  [(occ, {BLOOD: 1}), (intensity, {0: 1})])
    for s in (1, -1):
        ramp(3, {X: s/0.10, XC: -s/0.10, None: -0.155/0.10}, COST)
    ramp(3, {None: 0.64/0.54, MID: -1/0.54}, COST, 0.58)
    ramp(3, {None: 0.43/0.40, MIRROR: -1/0.40}, COST, 0.18)
    for off, dst in ((-0.112, LPR), (0.112, RPR)):
        square(3, {X: 1, XC: -1, None: -off}, dst, -0.5/0.073**2)

    transition = {RB: 3.6, LB: -3.6, LI: 4.5, RI: -4.5, 17: -2}
    for h, (s, dst) in enumerate(((1, XL), (-1, XR))):
        terms = gaussian({XC: 1, None: -s*0.112}, X, X2, 0.078)
        terms += gaussian({Y: 1}, Y, Y2, 0.057)
        terms += [(one, form((s, transition), (1, {SECTOR: 3, MID: 0.8})))]
        attention(4, "spatial", h, terms, [(dst, {X: 1})])

    # For interval [l,r] the interior score is PREFIX[r]-PREFIX[l].
    # Marginalize the two cuts separately on opposite sides of the axis.
    # Restrict to the query row so that an offset in one row's prefix
    # cannot bias the estimated cut in a different row.
    for h, (s, dst, prior, pen) in enumerate((
            (1, CUTL, LPR, LPEN), (-1, CUTR, RPR, RPEN)), 2):
        terms = gaussian({Y: 1}, Y, Y2, 0.012)
        key = form((1, {PREFIX: -2.35*s, prior: 0.60, pen: 1, SECTOR: 2.5}),
                   (0.21*s, transition))
        attention(4, "spatial", h, terms+[(one, key)], [(dst, {X: 1})])
    hinge(4, {CUTR: 1, CUTL: -1}, CHORD, 3.5, 80)
    hinge(4, {XR: 1, XL: -1}, SPAN, 3.5, 72)
    ramp(4, {SECTOR: 1, COST: -1}, GATE)

    square(5, {CHORD: 1}, DISK)
    product(5, {BLOOD: 1}, {GATE: 1}, BG)
    product(5, {BMOTION: 1}, {GATE: 1}, DBG)
    product(5, {IMOTION: 1, HI: -0.08, LO: 0.08}, {GATE: 1}, DIG)

    attention(6, "spatial", 0, gaussian({Y: 1}, Y, Y2, 0.047), [(WIDTH, {BG: 3.5})])
    square(6, {WIDTH: 1}, VOL)
    for j, (dx, dy) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
        kernel = gaussian({X: 1, None: dx/14}, X, X2, 0.038)
        kernel += gaussian({Y: 1, None: dy/14}, Y, Y2, 0.038)
        attention(6, "spatial", j+1, kernel, [(NB+j, {0: 1})])

    for h, (prior, base, span, disk, chord) in enumerate((
            (UPPER, 98, SPAN_U, DU, CU), (LOWER, 102, SPAN_L, DL, CL))):
        attention(7, "spatial", h, [(one, {prior: 1})], [
            (base, {VOL: 1}), (base+1, {WIDTH: 1}), (base+2, {DBG: 3.5}),
            (base+3, {DIG: 3.5}), (span, {SPAN: 1}), (disk, {DISK: 1}), (chord, {CHORD: 1}),
        ])
    attention(7, "spatial", 2, [(one, {APEX: 1})], [(CA, {CHORD: 1})])

    wall = {SPAN_U: 0.68, SPAN_L: 0.32}
    feats = [73, 74, 75, 76, NB, NB+1, NB+2, NB+3, BLOOD]
    precision = [54., 54., 54., 54., 38., 38., 38., 38., 3.5]
    for pair, a in enumerate((0.66, 1.)):
        volume, area = {98: a, 102: 1-a}, {99: a, 103: 1-a}
        size = form((0.58, volume), (0.32, area), (0.10, wall))
        for phase, beta in enumerate((78, -78)):
            h = 2*pair+phase
            dst = 106+2*h
            vals = [(dst, volume), (dst+1, area)]
            if pair == 0:
                template = (ED, ES)[phase]
                vals += [(template+j, {ch: 1}) for j, ch in enumerate(feats)]
                if phase == 0:
                    vals.append((EDGE_ED, transition))
            attention(8, "temporal", h, [(one, form((beta, size)))], vals)
    wsz = form((0.66, wall), (0.34, {98: 0.66, 102: 0.34}))
    for h, beta in enumerate((65, -65), 4):
        attention(8, "temporal", h, [(one, form((beta, wsz)))], [(127+h-4, wall)])
    for template, energy in ((ED, ED2), (ES, ES2)):
        for j, p in enumerate(precision):
            square(8, {template+j: 1}, energy, p, k=0.10)

    disk = {DU: 0.67, DL: 0.33}
    size = form((0.56, disk), (0.30, {98: 0.67, 102: 0.33}), (0.14, wall))
    for h, (beta, dst) in enumerate(((52, DISK_ED), (-52, DISK_ES))):
        vals = [(dst, disk)]
        if h == 1:
            vals.extend([(CAL_ES, {CU: 0.67, CL: 0.33}), (A_ES, {CA: 1}), (L_ES, {CL: 1})])
        attention(9, "temporal", h, [(one, form((beta, size)))], vals)
    attention(9, "temporal", 2, [], [
        (MOBILE, {100: 0.68, 104: 0.32}), (OCCUPIED, {99: 0.68, 103: 0.32}),
    ])

    for h, (q, k, k2, ox, oy) in enumerate((
            (ED, ES, ES2, FX, FY), (ES, ED, ED2, RX, RY))):
        terms = gaussian({X: 1}, X, X2, 0.066)+gaussian({Y: 1}, Y, Y2, 0.070)
        terms += [({q+j: 1}, {k+j: p}) for j, p in enumerate(precision)]
        terms += [(one, {k2: -0.5, SECTOR: 2.5})]
        attention(9, "spatial", h, terms, [(ox, {X: 1}), (oy, {Y: 1})])

    def log_vote(ch, scale, vote):
        knots = (0, 0.035, 0.075, 0.15, 0.28, 0.50, 0.85, 1.35, 2.1, 3.4, 5.5, 9, 16)
        floor, prev = 0.075, 0.
        for l, r in zip(knots[:-1], knots[1:]):
            slope = math.log1p((r-l)/(floor+l))/(r-l)
            hinge(9, {ch: scale, None: -l}, 114, vote*(slope-prev), 180)
            prev = slope

    for pair, vote in enumerate((0.84, 0.16)):
        ed, es = 106+4*pair, 108+4*pair
        for off, ratio, weight in ((0, 0.64, 0.70), (1, 0.77, 0.48)):
            log_vote(ed+off, ratio, vote*weight)
            log_vote(es+off, 1., -vote*weight)
    log_vote(127, 0.846, 0.34)
    log_vote(128, 1., -0.34)
    log_vote(DISK_ED, 0.70, 0.45)
    log_vote(DISK_ES, 1., -0.45)

    symmetric_clip(9, {None: 0.76, 128: -1}, 0.38, 129, 0.065)
    symmetric_clip(9, {None: 0.76, CAL_ES: -1}, 0.42, SIZETERM, 0.19)
    symmetric_clip(9, {L_ES: 0.81, A_ES: -1}, 0.32, TAPER, 0.075)
    symmetric_clip(9, {MOBILE: 1, OCCUPIED: -0.215}, 0.135, MOBVOTE, 0.11)

    motion = {100: 0.66, 104: 0.34, 99: -0.20*0.66, 103: -0.20*0.34}
    attention(10, "temporal", 0, [], [(115, motion), (116, {101: 0.66, 105: 0.34})])
    symmetric_clip(10, {115: 0.30, 116: 0.58}, 0.085, 117, 0.085)

    dx, dy = {FX: 0.5, RX: -0.5}, {FY: 0.5, RY: -0.5}
    for h, (prior, s, dst) in enumerate(((LPR, 1, LEFT_DX), (RPR, -1, RIGHT_DX))):
        attention(10, "spatial", h, [(one, {
            prior: 1, EDGE_ED: 0.34*s, SECTOR: 5, UPPER: 0.65, LOWER: 0.35, MID: 0.6,
        })], [(dst, dx)])
    for h, (depth, dst) in enumerate(((APEX, AP_DY), (BASE, BA_DY)), 2):
        attention(10, "spatial", h, [(one, {
            depth: 1, AXIS: 0.90, SECTOR: 4, DETAIL: 3., ED+8: -1.25,
        })], [(dst, dy)])
    contraction = {LEFT_DX: 1, RIGHT_DX: -1, AP_DY: 0.50, BA_DY: -0.50, None: -0.024}
    symmetric_clip(11, contraction, 0.048, SHORTEN, 0.19)

    head[0, [114, 117, 129, SHORTEN, SIZETERM, TAPER, MOBVOTE]] = 1.
    head[1] = -head[0]
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `ef`: balanced accuracy 0.650 (chance 0.500), accuracy 0.650
AUROC of your `reduced_ef` probability: 0.703 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
normal_ef        0.713                         169
reduced_ef       0.587                         131
Confusion matrix (rows: true class, columns: your prediction):
                   normal_ef    reduced_ef
normal_ef                107            43
reduced_ef                62            88
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # Add a row-wise, contiguous-lumen estimate. A bright patch at a wall
    # is not by itself a boundary: the proposed interval should also contain
    # predominantly dark blood. Use its contraction, its residual systolic
    # caliber, and a bounded local-motion vote alongside the previous cues.
    # This is a handcrafted research classifier, not a validated EF measure.
    D, H, FF = 384, 64, 1536
    w = {}

    def zeros(name, shape):
        w[name] = np.zeros(shape, dtype=np.float32)
        return w[name]

    pos = zeros("pos_spatial", (196, D))
    zeros("pos_temporal", (16, D))
    patch = zeros("patch_embed.weight", (D, 256))
    zeros("patch_embed.bias", (D,))
    for b in range(12):
        p = f"blocks.{b}."
        for a in ("attn_temporal.", "attn_spatial."):
            zeros(p+a+"qkv.weight", (3*D, D))
            zeros(p+a+"qkv.bias", (3*D,))
            zeros(p+a+"proj.weight", (D, D))
            zeros(p+a+"proj.bias", (D,))
        zeros(p+"fc1.weight", (FF, D))
        zeros(p+"fc1.bias", (FF,))
        zeros(p+"fc2.weight", (D, FF))
        zeros(p+"fc2.bias", (D,))
    head = zeros("heads.ef.weight", (2, D))
    zeros("heads.ef.bias", (2,))

    one = {None: 1.0}

    def form(*parts):
        d = {}
        for scale, coeff in parts:
            for i, v in coeff.items():
                d[i] = d.get(i, 0.0) + scale*v
        return d

    def attention(b, axis, h, terms, values):
        p = f"blocks.{b}.attn_{axis}."
        m, bias = w[p+"qkv.weight"], w[p+"qkv.bias"]
        proj = w[p+"proj.weight"]
        off = H*h

        def write(row, d, scale):
            for i, v in d.items():
                if i is None:
                    bias[row] = scale*v
                else:
                    m[row, i] = scale*v

        for j, (q, k) in enumerate(terms):
            write(off+j, q, 8)
            write(D+off+j, k, 1)
        for j, (dst, d) in enumerate(values):
            write(2*D+off+j, d, 1)
            proj[dst, off+j] = 1

    used = [0]*12

    def neuron(b, d, dst, gain):
        p = f"blocks.{b}."
        j = used[b]
        used[b] += 1
        for i, v in d.items():
            if i is None:
                w[p+"fc1.bias"][j] = v
            else:
                w[p+"fc1.weight"][j, i] = v
        w[p+"fc2.weight"][dst, j] = gain

    def hinge(b, d, dst, gain, k):
        neuron(b, form((k, d)), dst, gain/k)

    def ramp(b, d, dst, gain=1., k=18.):
        hinge(b, d, dst, gain, k)
        hinge(b, form((1, d), (-1, one)), dst, -gain, k)

    def absolute(b, d, dst, gain, k=100.):
        hinge(b, d, dst, gain, k)
        hinge(b, form((-1, d)), dst, gain, k)

    def square(b, d, dst, gain=1., k=0.16):
        c = gain/(math.sqrt(2/math.pi)*k*k)
        neuron(b, form((k, d)), dst, c)
        neuron(b, form((-k, d)), dst, c)

    def product(b, u, v, dst, gain=1.):
        square(b, form((1, u), (1, v)), dst, gain*0.25)
        square(b, form((1, u), (-1, v)), dst, -gain*0.25)

    def symmetric_clip(b, d, limit, dst, amplitude):
        for s in (-1, 1):
            ramp(b, form((s/limit, d)), dst, s*amplitude)

    def gaussian(q, coord, coord2, sigma):
        s = 1/sigma**2
        return [(q, {coord: s}), (one, {coord2: -0.5*s})]

    patch[0] = 1/256
    for n, start in ((4, 1), (2, 73)):
        k = 16//n
        for r in range(n):
            for c in range(n):
                patch[start+n*r+c].reshape(16, 16)[
                    k*r:k*(r+1), k*c:k*(c+1)
                ] = 1/(k*k)

    yy, xx = np.mgrid[:16, :16]
    u, v = (xx-7.5)/8, (yy-7.5)/8
    rad = np.sqrt(u*u+v*v)
    filters = (
        np.tanh(3*u), np.tanh(3*v), np.tanh(2*(u+v)), np.tanh(2*(u-v)),
        np.exp(-4*rad**2), np.exp(-18*(rad-0.72)**2),
        np.exp(-12*(v-0.55*u*u+0.18)**2),
        np.exp(-12*(u+0.55*v*v-0.18)**2),
        np.cos(2*math.pi*u), np.cos(2*math.pi*v),
        (-1.)**(xx//2+yy//2), (-1.)**(xx+yy),
    )
    for j, f in enumerate(filters, 17):
        f = f-f.mean()
        patch[j] = (2*f/np.abs(f).sum()).ravel()

    X, Y, X2, Y2, SECTOR, AXIS, FIELD, UPPER, LOWER = range(64, 73)
    APEX, BASE, COL = 77, 78, 182
    for i in range(196):
        r, c = divmod(i, 14)
        y, x = (r+0.5)/14, (c+0.5)/14
        halfwidth = min(0.52, 0.055+0.94*y)
        side = np.clip((halfwidth-abs(x-0.5))/0.065, 0, 1)
        far = np.clip((1.04-math.hypot(x-0.5, y))/0.075, 0, 1)
        sector = float(side*far)
        cx = 0.50+0.085*y
        pos[i, 64:73] = [
            x, y, x*x, y*y, sector,
            -0.5*((x-cx)/0.135)**2-12*(1-sector),
            -0.5*((x-0.51)/0.235)**2-0.5*((y-0.48)/0.24)**2-15*(1-sector),
            -0.5*((y-0.385)/0.139)**2, -0.5*((y-0.54)/0.130)**2,
        ]
        pos[i, APEX] = -0.5*((y-0.265)/0.089)**2
        pos[i, BASE] = -0.5*((y-0.585)/0.088)**2
        pos[i, COL+c] = 1

    HI, LO, DETAIL, IMOTION, LOCAL, BLOOD, BT, XC, BMOTION = range(80, 89)
    MID, MIRROR, COST, GATE, BG, DBG, DIG, WIDTH, VOL = range(89, 98)
    LB, LI, RB, RI, XL, XR, SPAN, SPAN_U, SPAN_L = range(118, 127)
    LPR, RPR, NB = 130, 131, 132
    ED, ES, ED2, ES2 = 140, 152, 164, 165
    FX, FY, RX, RY, EDGE_ED = range(166, 171)
    LEFT_DX, RIGHT_DX, AP_DY, BA_DY, SHORTEN = range(171, 176)
    AVG, PREFIX, LPEN, RPEN, CUTL, CUTR, CHORD, DISK = range(200, 208)
    DU, DL, CU, CL, CA, DISK_ED, DISK_ES, CAL_ES, A_ES, L_ES = range(208, 218)
    MOBILE, OCCUPIED, MOBVOTE, SIZETERM, TAPER = range(218, 223)

    attention(0, "temporal", 0, [], [(32+j, {j: 1}) for j in range(29)])
    for h, (dst, beta) in enumerate(((HI, 9.), (LO, -11.))):
        attention(0, "spatial", h, [(one, {FIELD: 1, 32: beta})], [(dst, {32: 1})])
    for j in range(17, 29):
        absolute(0, {j: 1}, DETAIL, 1/12)
        absolute(0, {j: 1, j+32: -1}, IMOTION, 0.35/12)
    for j in range(1, 17):
        absolute(0, {j: 1, j+32: -1}, IMOTION, 0.65/16)

    terms = gaussian({X: 1}, X, X2, 0.135)+gaussian({Y: 1}, Y, Y2, 0.135)
    attention(1, "spatial", 0, terms+[(one, {SECTOR: 6})], [(LOCAL, {32: 1})])
    for j in range(1, 17):
        delta = {None: 0.078, HI: 0.155, LO: 0.27, LOCAL: 0.09, DETAIL: -0.14, j: -1}
        ramp(1, form((1/0.105, delta), (0.5, one)), BLOOD, 1/16, 14)

    attention(2, "temporal", 0, [], [(BT, {BLOOD: 1})])
    attention(2, "spatial", 0,
              gaussian({Y: 1}, Y, Y2, 0.09)+[(one, {AXIS: 1, BT: 5})],
              [(XC, {X: 1})])
    absolute(2, {BLOOD: 1, BT: -1}, BMOTION, 1., 65)

    # PREFIX is the signed blood evidence integrated from column 0 to x.
    # Include half of the patch at the proposed cut. The softmax returns
    # an average; multiplying by 14*x restores the discrete integral.
    terms = gaussian({Y: 1}, Y, Y2, 0.041)
    for c in range(14):
        terms.append(({COL+c: 1}, {
            COL+j: (-math.log(2) if j == c else -22.) for j in range(c, 14)
        }))
    ev = {BLOOD: 1.45, 0: -1.7, HI: 0.24, LOCAL: 0.22, SECTOR: 1.55, None: -2.10}
    attention(2, "spatial", 1, terms, [(AVG, ev)])
    product(2, {X: 1}, {AVG: 1}, PREFIX, 14.)
    hinge(2, {X: 1, XC: -1, None: 0.012}, LPEN, -75, 95)
    hinge(2, {XC: 1, X: -1, None: 0.012}, RPEN, -75, 95)

    for h, (qx, dst, sx) in enumerate((
            ({X: 0.5, XC: 0.5}, MID, 0.048), ({X: -1, XC: 2}, MIRROR, 0.070))):
        attention(3, "spatial", h, gaussian(qx, X, X2, sx)+gaussian({Y: 1}, Y, Y2, 0.052),
                  [(dst, {BT: 1})])
    for h, (off, occ, intensity) in enumerate(((-1/14, LB, LI), (1/14, RB, RI)), 2):
        attention(3, "spatial", h,
                  gaussian({X: 1, None: off}, X, X2, 0.026)+gaussian({Y: 1}, Y, Y2, 0.040),
                  [(occ, {BLOOD: 1}), (intensity, {0: 1})])
    for s in (1, -1):
        ramp(3, {X: s/0.10, XC: -s/0.10, None: -0.155/0.10}, COST)
    ramp(3, {None: 0.64/0.54, MID: -1/0.54}, COST, 0.58)
    ramp(3, {None: 0.43/0.40, MIRROR: -1/0.40}, COST, 0.18)
    for off, dst in ((-0.112, LPR), (0.112, RPR)):
        square(3, {X: 1, XC: -1, None: -off}, dst, -0.5/0.073**2)

    transition = {RB: 3.6, LB: -3.6, LI: 4.5, RI: -4.5, 17: -2}
    for h, (s, dst) in enumerate(((1, XL), (-1, XR))):
        terms = gaussian({XC: 1, None: -s*0.112}, X, X2, 0.078)
        terms += gaussian({Y: 1}, Y, Y2, 0.057)
        terms += [(one, form((s, transition), (1, {SECTOR: 3, MID: 0.8})))]
        attention(4, "spatial", h, terms, [(dst, {X: 1})])

    # For interval [l,r] the interior score is PREFIX[r]-PREFIX[l].
    # Marginalize the two cuts separately on opposite sides of the axis.
    # Restrict to the query row so that an offset in one row's prefix
    # cannot bias the estimated cut in a different row.
    for h, (s, dst, prior, pen) in enumerate((
            (1, CUTL, LPR, LPEN), (-1, CUTR, RPR, RPEN)), 2):
        terms = gaussian({Y: 1}, Y, Y2, 0.012)
        key = form((1, {PREFIX: -2.35*s, prior: 0.60, pen: 1, SECTOR: 2.5}),
                   (0.21*s, transition))
        attention(4, "spatial", h, terms+[(one, key)], [(dst, {X: 1})])
    hinge(4, {CUTR: 1, CUTL: -1}, CHORD, 3.5, 80)
    hinge(4, {XR: 1, XL: -1}, SPAN, 3.5, 72)
    ramp(4, {SECTOR: 1, COST: -1}, GATE)

    square(5, {CHORD: 1}, DISK)
    product(5, {BLOOD: 1}, {GATE: 1}, BG)
    product(5, {BMOTION: 1}, {GATE: 1}, DBG)
    product(5, {IMOTION: 1, HI: -0.08, LO: 0.08}, {GATE: 1}, DIG)

    attention(6, "spatial", 0, gaussian({Y: 1}, Y, Y2, 0.047), [(WIDTH, {BG: 3.5})])
    square(6, {WIDTH: 1}, VOL)
    for j, (dx, dy) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
        kernel = gaussian({X: 1, None: dx/14}, X, X2, 0.038)
        kernel += gaussian({Y: 1, None: dy/14}, Y, Y2, 0.038)
        attention(6, "spatial", j+1, kernel, [(NB+j, {0: 1})])

    for h, (prior, base, span, disk, chord) in enumerate((
            (UPPER, 98, SPAN_U, DU, CU), (LOWER, 102, SPAN_L, DL, CL))):
        attention(7, "spatial", h, [(one, {prior: 1})], [
            (base, {VOL: 1}), (base+1, {WIDTH: 1}), (base+2, {DBG: 3.5}),
            (base+3, {DIG: 3.5}), (span, {SPAN: 1}), (disk, {DISK: 1}), (chord, {CHORD: 1}),
        ])
    attention(7, "spatial", 2, [(one, {APEX: 1})], [(CA, {CHORD: 1})])

    wall = {SPAN_U: 0.68, SPAN_L: 0.32}
    feats = [73, 74, 75, 76, NB, NB+1, NB+2, NB+3, BLOOD]
    precision = [54., 54., 54., 54., 38., 38., 38., 38., 3.5]
    for pair, a in enumerate((0.66, 1.)):
        volume, area = {98: a, 102: 1-a}, {99: a, 103: 1-a}
        size = form((0.58, volume), (0.32, area), (0.10, wall))
        for phase, beta in enumerate((78, -78)):
            h = 2*pair+phase
            dst = 106+2*h
            vals = [(dst, volume), (dst+1, area)]
            if pair == 0:
                template = (ED, ES)[phase]
                vals += [(template+j, {ch: 1}) for j, ch in enumerate(feats)]
                if phase == 0:
                    vals.append((EDGE_ED, transition))
            attention(8, "temporal", h, [(one, form((beta, size)))], vals)
    wsz = form((0.66, wall), (0.34, {98: 0.66, 102: 0.34}))
    for h, beta in enumerate((65, -65), 4):
        attention(8, "temporal", h, [(one, form((beta, wsz)))], [(127+h-4, wall)])
    for template, energy in ((ED, ED2), (ES, ES2)):
        for j, p in enumerate(precision):
            square(8, {template+j: 1}, energy, p, k=0.10)

    disk = {DU: 0.67, DL: 0.33}
    size = form((0.56, disk), (0.30, {98: 0.67, 102: 0.33}), (0.14, wall))
    for h, (beta, dst) in enumerate(((52, DISK_ED), (-52, DISK_ES))):
        vals = [(dst, disk)]
        if h == 1:
            vals.extend([(CAL_ES, {CU: 0.67, CL: 0.33}), (A_ES, {CA: 1}), (L_ES, {CL: 1})])
        attention(9, "temporal", h, [(one, form((beta, size)))], vals)
    attention(9, "temporal", 2, [], [
        (MOBILE, {100: 0.68, 104: 0.32}), (OCCUPIED, {99: 0.68, 103: 0.32}),
    ])

    for h, (q, k, k2, ox, oy) in enumerate((
            (ED, ES, ES2, FX, FY), (ES, ED, ED2, RX, RY))):
        terms = gaussian({X: 1}, X, X2, 0.066)+gaussian({Y: 1}, Y, Y2, 0.070)
        terms += [({q+j: 1}, {k+j: p}) for j, p in enumerate(precision)]
        terms += [(one, {k2: -0.5, SECTOR: 2.5})]
        attention(9, "spatial", h, terms, [(ox, {X: 1}), (oy, {Y: 1})])

    def log_vote(ch, scale, vote):
        knots = (0, 0.035, 0.075, 0.15, 0.28, 0.50, 0.85, 1.35, 2.1, 3.4, 5.5, 9, 16)
        floor, prev = 0.075, 0.
        for l, r in zip(knots[:-1], knots[1:]):
            slope = math.log1p((r-l)/(floor+l))/(r-l)
            hinge(9, {ch: scale, None: -l}, 114, vote*(slope-prev), 180)
            prev = slope

    for pair, vote in enumerate((0.84, 0.16)):
        ed, es = 106+4*pair, 108+4*pair
        for off, ratio, weight in ((0, 0.64, 0.70), (1, 0.77, 0.48)):
            log_vote(ed+off, ratio, vote*weight)
            log_vote(es+off, 1., -vote*weight)
    log_vote(127, 0.846, 0.34)
    log_vote(128, 1., -0.34)
    log_vote(DISK_ED, 0.70, 0.45)
    log_vote(DISK_ES, 1., -0.45)

    symmetric_clip(9, {None: 0.76, 128: -1}, 0.38, 129, 0.065)
    symmetric_clip(9, {None: 0.76, CAL_ES: -1}, 0.42, SIZETERM, 0.19)
    symmetric_clip(9, {L_ES: 0.81, A_ES: -1}, 0.32, TAPER, 0.075)
    symmetric_clip(9, {MOBILE: 1, OCCUPIED: -0.215}, 0.135, MOBVOTE, 0.11)

    motion = {100: 0.66, 104: 0.34, 99: -0.20*0.66, 103: -0.20*0.34}
    attention(10, "temporal", 0, [], [(115, motion), (116, {101: 0.66, 105: 0.34})])
    symmetric_clip(10, {115: 0.30, 116: 0.58}, 0.085, 117, 0.085)

    dx, dy = {FX: 0.5, RX: -0.5}, {FY: 0.5, RY: -0.5}
    for h, (prior, s, dst) in enumerate(((LPR, 1, LEFT_DX), (RPR, -1, RIGHT_DX))):
        attention(10, "spatial", h, [(one, {
            prior: 1, EDGE_ED: 0.34*s, SECTOR: 5, UPPER: 0.65, LOWER: 0.35, MID: 0.6,
        })], [(dst, dx)])
    for h, (depth, dst) in enumerate(((APEX, AP_DY), (BASE, BA_DY)), 2):
        attention(10, "spatial", h, [(one, {
            depth: 1, AXIS: 0.90, SECTOR: 4, DETAIL: 3., ED+8: -1.25,
        })], [(dst, dy)])
    contraction = {LEFT_DX: 1, RIGHT_DX: -1, AP_DY: 0.50, BA_DY: -0.50, None: -0.024}
    symmetric_clip(11, contraction, 0.048, SHORTEN, 0.19)

    head[0, [114, 117, 129, SHORTEN, SIZETERM, TAPER, MOBVOTE]] = 1.
    head[1] = -head[0]
    return w
```

</details>

## Round 4

<details><summary>Prompt</summary>

Results of round 3 (you have 2 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `ef`: balanced accuracy 0.650 (chance 0.500), accuracy 0.650
AUROC of your `reduced_ef` probability: 0.703 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
normal_ef        0.713                         169
reduced_ef       0.587                         131
Confusion matrix (rows: true class, columns: your prediction):
                   normal_ef    reduced_ef
normal_ef                107            43
reduced_ef                62            88

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # The last revision lost ranking performance. Drop the prefix-cut and
    # static taper votes. Instead, measure shortening with paired wall strips
    # at several possible LV positions, tilts, depths, and diameters. Select
    # the anatomical region across the clip, but estimate diameter per frame.
    # This is a research heuristic, not a clinically validated EF measurement.
    D, H, FF = 384, 64, 1536
    w = {}

    def zeros(name, shape):
        w[name] = np.zeros(shape, dtype=np.float32)
        return w[name]

    pos = zeros("pos_spatial", (196, D))
    zeros("pos_temporal", (16, D))
    patch = zeros("patch_embed.weight", (D, 256))
    zeros("patch_embed.bias", (D,))
    for b in range(12):
        p = f"blocks.{b}."
        for a in ("attn_temporal.", "attn_spatial."):
            zeros(p+a+"qkv.weight", (3*D, D))
            zeros(p+a+"qkv.bias", (3*D,))
            zeros(p+a+"proj.weight", (D, D))
            zeros(p+a+"proj.bias", (D,))
        zeros(p+"fc1.weight", (FF, D))
        zeros(p+"fc1.bias", (FF,))
        zeros(p+"fc2.weight", (D, FF))
        zeros(p+"fc2.bias", (D,))
    head = zeros("heads.ef.weight", (2, D))
    zeros("heads.ef.bias", (2,))

    one = {None: 1.0}

    def form(*parts):
        d = {}
        for scale, coeff in parts:
            for i, v in coeff.items():
                d[i] = d.get(i, 0.0) + scale*v
        return d

    def attention(b, axis, h, terms, values):
        p = f"blocks.{b}.attn_{axis}."
        m, bias = w[p+"qkv.weight"], w[p+"qkv.bias"]
        proj = w[p+"proj.weight"]
        off = H*h

        def write(row, d, scale):
            for i, v in d.items():
                if i is None:
                    bias[row] = scale*v
                else:
                    m[row, i] = scale*v

        for j, (q, k) in enumerate(terms):
            write(off+j, q, 8.0)
            write(D+off+j, k, 1.0)
        for j, (dst, d) in enumerate(values):
            write(2*D+off+j, d, 1.0)
            proj[dst, off+j] = 1.0

    used = [0]*12

    def neuron(b, d, dst, gain):
        j = used[b]
        used[b] += 1
        p = f"blocks.{b}."
        for i, v in d.items():
            if i is None:
                w[p+"fc1.bias"][j] = v
            else:
                w[p+"fc1.weight"][j, i] = v
        w[p+"fc2.weight"][dst, j] = gain

    def linear(b, d, dst):
        # GELU(x) - GELU(-x) = x.
        neuron(b, d, dst, 1.)
        neuron(b, form((-1, d)), dst, -1.)

    def hinge(b, d, dst, gain, k):
        neuron(b, form((k, d)), dst, gain/k)

    def ramp(b, d, dst, gain=1., k=18.):
        hinge(b, d, dst, gain, k)
        hinge(b, form((1, d), (-1, one)), dst, -gain, k)

    def absolute(b, d, dst, gain, k=100.):
        hinge(b, d, dst, gain, k)
        hinge(b, form((-1, d)), dst, gain, k)

    def square(b, d, dst, gain=1., k=0.16):
        c = gain/(math.sqrt(2/math.pi)*k*k)
        neuron(b, form((k, d)), dst, c)
        neuron(b, form((-k, d)), dst, c)

    def product(b, u, v, dst):
        square(b, form((1, u), (1, v)), dst, 0.25)
        square(b, form((1, u), (-1, v)), dst, -0.25)

    def symmetric_clip(b, d, limit, dst, amplitude):
        for s in (-1, 1):
            ramp(b, form((s/limit, d)), dst, s*amplitude)

    def gaussian(q, coord, coord2, sigma):
        s = 1/sigma**2
        return [(q, {coord: s}), (one, {coord2: -0.5*s})]

    patch[0] = 1/256
    for n, start in ((4, 1), (2, 73)):
        k = 16//n
        for r in range(n):
            for c in range(n):
                patch[start+n*r+c].reshape(16, 16)[
                    k*r:k*(r+1), k*c:k*(c+1)
                ] = 1/(k*k)
    yy, xx = np.mgrid[:16, :16]
    u, v = (xx-7.5)/8, (yy-7.5)/8
    rad = np.sqrt(u*u+v*v)
    filters = (
        np.tanh(3*u), np.tanh(3*v), np.tanh(2*(u+v)), np.tanh(2*(u-v)),
        np.exp(-4*rad**2), np.exp(-18*(rad-0.72)**2),
        np.exp(-12*(v-0.55*u*u+0.18)**2), np.exp(-12*(u+0.55*v*v-0.18)**2),
        np.cos(2*math.pi*u), np.cos(2*math.pi*v),
        (-1.)**(xx//2+yy//2), (-1.)**(xx+yy),
    )
    for j, f in enumerate(filters, 17):
        f = f-f.mean()
        patch[j] = (2*f/np.abs(f).sum()).ravel()

    X, Y, X2, Y2, SECTOR, AXIS, FIELD, UPPER, LOWER = range(64, 73)
    APEX, BASE = 77, 78
    XY, POSEPR, GROUP, GROUP2, DIAM, RADPR = range(176, 182)
    KERN = 182
    strip_offsets = (0., -0.72, 0.72, -1.23, 1.23)
    for i in range(196):
        r, c = divmod(i, 14)
        y, x = (r+0.5)/14, (c+0.5)/14
        halfwidth = min(0.52, 0.055+0.94*y)
        side = np.clip((halfwidth-abs(x-0.5))/0.065, 0, 1)
        far = np.clip((1.04-math.hypot(x-0.5, y))/0.075, 0, 1)
        sector = float(side*far)
        cx = 0.50+0.085*y
        pos[i, 64:73] = [
            x, y, x*x, y*y, sector,
            -0.5*((x-cx)/0.135)**2-12*(1-sector),
            -0.5*((x-0.51)/0.235)**2-0.5*((y-0.48)/0.24)**2-15*(1-sector),
            -0.5*((y-0.385)/0.139)**2, -0.5*((y-0.54)/0.130)**2,
        ]
        pos[i, APEX] = -0.5*((y-0.265)/0.089)**2
        pos[i, BASE] = -0.5*((y-0.585)/0.088)**2

        # In the strip branch, each query indexes an anatomical hypothesis.
        # Source keys still index the original image patches. The five
        # coefficients below are the expansion of a tilted 2-D Gaussian.
        group, radius_id = divmod(i, 7)
        kind, center_id = divmod(group, 7)
        yc = (0.355, 0.490)[kind//2]
        xc = 0.365+0.058*center_id
        tilt = (-0.115, 0.255)[kind % 2]
        radius = (0.047, 0.070, 0.094, 0.119, 0.146, 0.177, 0.212)[radius_id]
        pos[i, XY] = x*y
        pos[i, POSEPR] = -0.5*((xc-(0.495+0.10*yc))/0.102)**2
        pos[i, GROUP] = group
        pos[i, GROUP2] = group*group
        pos[i, DIAM] = 7*radius
        pos[i, RADPR] = -0.30*(math.log(radius/0.121)/0.65)**2
        for j, a in enumerate(strip_offsets):
            slope = tilt+0.145*a
            intercept = xc+a*radius-slope*yc
            px = 1/(0.031+0.095*radius)**2
            py = 1/0.099**2
            z = KERN+5*j
            pos[i, z:z+5] = (
                px*intercept, py*yc-px*intercept*slope, -0.5*px,
                -0.5*(py+px*slope*slope), px*slope,
            )

    HI, LO, DETAIL, IMOTION, LOCAL, BLOOD, BT, XC, BMOTION = range(80, 89)
    MID, MIRROR, COST, GATE, BG, DBG, DIG, WIDTH, VOL = range(89, 98)
    LB, LI, RB, RI, XL, XR, SPAN, SPAN_U, SPAN_L = range(118, 127)
    LPR, RPR, NB = 130, 131, 132
    ED, ES, ED2, ES2 = 140, 152, 164, 165
    FX, FY, RX, RY, EDGE_ED = range(166, 171)
    LEFT_DX, RIGHT_DX, AP_DY, BA_DY, SHORTEN = range(171, 176)
    Z, COVER = 208, 213
    FIT, GROUPW, GROUPFIT, STABLE, CALIBER = range(218, 223)
    EDFIT, EDINNER, ESINNER, EDOUTER, GW_ED, GW_ES, REFILL, REFVOTE = range(223, 231)

    attention(0, "temporal", 0, [], [(32+j, {j: 1}) for j in range(29)])
    for h, (dst, beta) in enumerate(((HI, 9.), (LO, -11.))):
        attention(0, "spatial", h, [(one, {FIELD: 1, 32: beta})], [(dst, {32: 1})])
    for j in range(17, 29):
        absolute(0, {j: 1}, DETAIL, 1/12)
        absolute(0, {j: 1, j+32: -1}, IMOTION, 0.35/12)
    for j in range(1, 17):
        absolute(0, {j: 1, j+32: -1}, IMOTION, 0.65/16)

    terms = gaussian({X: 1}, X, X2, 0.135)+gaussian({Y: 1}, Y, Y2, 0.135)
    attention(1, "spatial", 0, terms+[(one, {SECTOR: 6})], [(LOCAL, {32: 1})])
    for j in range(1, 17):
        delta = {None: 0.078, HI: 0.155, LO: 0.27, LOCAL: 0.09, DETAIL: -0.14, j: -1}
        ramp(1, form((1/0.105, delta), (0.5, one)), BLOOD, 1/16, 14)

    attention(2, "temporal", 0, [], [(BT, {BLOOD: 1})])
    attention(2, "spatial", 0,
              gaussian({Y: 1}, Y, Y2, 0.09)+[(one, {AXIS: 1, BT: 5})],
              [(XC, {X: 1})])
    absolute(2, {BLOOD: 1, BT: -1}, BMOTION, 1., 65)

    for h, (qx, dst, sx) in enumerate((
            ({X: 0.5, XC: 0.5}, MID, 0.048), ({X: -1, XC: 2}, MIRROR, 0.070))):
        attention(3, "spatial", h, gaussian(qx, X, X2, sx)+gaussian({Y: 1}, Y, Y2, 0.052),
                  [(dst, {BT: 1})])
    for h, (off, occ, intensity) in enumerate(((-1/14, LB, LI), (1/14, RB, RI)), 2):
        attention(3, "spatial", h,
                  gaussian({X: 1, None: off}, X, X2, 0.026)+gaussian({Y: 1}, Y, Y2, 0.040),
                  [(occ, {BLOOD: 1}), (intensity, {0: 1})])
    for s in (1, -1):
        ramp(3, {X: s/0.10, XC: -s/0.10, None: -0.155/0.10}, COST)
    ramp(3, {None: 0.64/0.54, MID: -1/0.54}, COST, 0.58)
    ramp(3, {None: 0.43/0.40, MIRROR: -1/0.40}, COST, 0.18)
    for off, dst in ((-0.112, LPR), (0.112, RPR)):
        square(3, {X: 1, XC: -1, None: -off}, dst, -0.5/0.073**2)

    transition = {RB: 3.6, LB: -3.6, LI: 4.5, RI: -4.5, 17: -2}
    for h, (s, dst) in enumerate(((1, XL), (-1, XR))):
        terms = gaussian({XC: 1, None: -s*0.112}, X, X2, 0.078)
        terms += gaussian({Y: 1}, Y, Y2, 0.057)
        terms += [(one, form((s, transition), (1, {SECTOR: 3, MID: 0.8})))]
        attention(4, "spatial", h, terms, [(dst, {X: 1})])
    hinge(4, {XR: 1, XL: -1}, SPAN, 3.5, 72)
    ramp(4, {SECTOR: 1, COST: -1}, GATE)

    for j in range(5):
        terms = [({KERN+5*j+k: 1}, {coord: 1})
                 for k, coord in enumerate((X, Y, X2, Y2, XY))]
        attention(5, "spatial", j, terms, [(Z+j, {BLOOD: 0.82, 0: -1.8}),
                                            (COVER+j, {SECTOR: 1})])
    # Require both endocardial borders; a single very bright structure on
    # one side of a dark field is not good evidence of a ventricular lumen.
    inner = {Z+1: 0.5, Z+2: 0.5}
    outer = {Z+3: 0.5, Z+4: 0.5}
    border = form((0.36, {Z: 1}), (0.64, inner), (-1, outer))
    cov = {COVER+j: 0.30 for j in range(5)}
    linear(5, form((1, border), (1, cov), (-1.5, one)), FIT)
    absolute(5, {Z+1: 0.64, Z+2: -0.64, Z+3: -1., Z+4: 1.}, FIT, -0.235, 38)
    product(5, {BLOOD: 1}, {GATE: 1}, BG)
    product(5, {BMOTION: 1}, {GATE: 1}, DBG)
    product(5, {IMOTION: 1, HI: -0.08, LO: 0.08}, {GATE: 1}, DIG)

    attention(6, "spatial", 0, gaussian({Y: 1}, Y, Y2, 0.047), [(WIDTH, {BG: 3.5})])
    square(6, {WIDTH: 1}, VOL)
    for j, (dx, dy) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
        kernel = gaussian({X: 1, None: dx/14}, X, X2, 0.038)
        kernel += gaussian({Y: 1, None: dy/14}, Y, Y2, 0.038)
        attention(6, "spatial", j+1, kernel, [(NB+j, {0: 1})])
    attention(6, "spatial", 5,
              gaussian({GROUP: 1}, GROUP, GROUP2, 0.145)+[(one, {FIT: 11., RADPR: 1.})],
              [(GROUPW, {DIAM: 1}), (GROUPFIT, {FIT: 1})])

    attention(7, "temporal", 0, [], [(STABLE, {GROUPFIT: 1})])
    for h, (prior, base, span) in enumerate(((UPPER, 98, SPAN_U), (LOWER, 102, SPAN_L))):
        attention(7, "spatial", h, [(one, {prior: 1})], [
            (base, {VOL: 1}), (base+1, {WIDTH: 1}), (base+2, {DBG: 3.5}),
            (base+3, {DIG: 3.5}), (span, {SPAN: 1}),
        ])
    attention(7, "spatial", 2, [(one, {STABLE: 8.5, POSEPR: 1.})], [(CALIBER, {GROUPW: 1})])

    wall = {SPAN_U: 0.68, SPAN_L: 0.32}
    feats = [73, 74, 75, 76, NB, NB+1, NB+2, NB+3, BLOOD]
    precision = [54., 54., 54., 54., 38., 38., 38., 38., 3.5]
    for pair, a in enumerate((0.66, 1.)):
        volume, area = {98: a, 102: 1-a}, {99: a, 103: 1-a}
        size = form((0.58, volume), (0.32, area), (0.10, wall))
        for phase, beta in enumerate((78, -78)):
            h = 2*pair+phase
            dst = 106+2*h
            vals = [(dst, volume), (dst+1, area)]
            if pair == 0:
                template = (ED, ES)[phase]
                vals += [(template+j, {ch: 1}) for j, ch in enumerate(feats)]
                if phase == 0:
                    vals += [(EDGE_ED, transition), (EDFIT, {FIT: 1}),
                             (EDINNER, inner), (EDOUTER, outer)]
                else:
                    vals.append((ESINNER, inner))
            attention(8, "temporal", h, [(one, form((beta, size)))], vals)
    wsz = form((0.66, wall), (0.34, {98: 0.66, 102: 0.34}))
    for h, beta in enumerate((65, -65), 4):
        attention(8, "temporal", h, [(one, form((beta, wsz)))], [(127+h-4, wall)])
    for template, energy in ((ED, ED2), (ES, ES2)):
        for j, p in enumerate(precision):
            square(8, {template+j: 1}, energy, p, k=0.10)

    for h, (q, k, k2, ox, oy) in enumerate((
            (ED, ES, ES2, FX, FY), (ES, ED, ED2, RX, RY))):
        terms = gaussian({X: 1}, X, X2, 0.066)+gaussian({Y: 1}, Y, Y2, 0.070)
        terms += [({q+j: 1}, {k+j: p}) for j, p in enumerate(precision)]
        terms += [(one, {k2: -0.5, SECTOR: 2.5})]
        attention(9, "spatial", h, terms, [(ox, {X: 1}), (oy, {Y: 1})])

    size = {CALIBER: 0.73, 98: 0.18, 102: 0.09}
    for h, (beta, dst) in enumerate(((52., GW_ED), (-52., GW_ES))):
        attention(9, "temporal", h, [(one, form((beta, size)))], [(dst, {CALIBER: 1})])
    # At fixed ED strips, ES should replace blood with brighter wall.
    # Express the required change relative to that strip's ED wall contrast.
    attention(9, "spatial", 2, [(one, {EDFIT: 8.0, STABLE: 3., POSEPR: 1., RADPR: 1.})],
              [(REFILL, {EDINNER: 0.78, ESINNER: -1., EDOUTER: 0.22})])
    symmetric_clip(9, {REFILL: 1}, 0.31, REFVOTE, 0.20)

    def log_vote(ch, scale, vote):
        knots = (0, 0.035, 0.075, 0.15, 0.28, 0.50, 0.85, 1.35, 2.1, 3.4, 5.5, 9, 16)
        floor, prev = 0.075, 0.
        for l, r in zip(knots[:-1], knots[1:]):
            slope = math.log1p((r-l)/(floor+l))/(r-l)
            hinge(9, {ch: scale, None: -l}, 114, vote*(slope-prev), 180)
            prev = slope

    for pair, vote in enumerate((0.84, 0.16)):
        ed, es = 106+4*pair, 108+4*pair
        for off, ratio, weight in ((0, 0.632, 0.70), (1, 0.765, 0.48)):
            log_vote(ed+off, ratio, vote*weight)
            log_vote(es+off, 1., -vote*weight)
    log_vote(127, 0.842, 0.34)
    log_vote(128, 1., -0.34)
    log_vote(GW_ED, 0.853, 0.88)
    log_vote(GW_ES, 1., -0.88)
    symmetric_clip(9, {None: 0.76, 128: -1}, 0.38, 129, 0.065)

    motion = {100: 0.66, 104: 0.34, 99: -0.20*0.66, 103: -0.20*0.34}
    attention(10, "temporal", 0, [], [(115, motion), (116, {101: 0.66, 105: 0.34})])
    symmetric_clip(10, {115: 0.30, 116: 0.58}, 0.085, 117, 0.085)

    dx, dy = {FX: 0.5, RX: -0.5}, {FY: 0.5, RY: -0.5}
    for h, (prior, s, dst) in enumerate(((LPR, 1, LEFT_DX), (RPR, -1, RIGHT_DX))):
        attention(10, "spatial", h, [(one, {
            prior: 1, EDGE_ED: 0.34*s, SECTOR: 5, UPPER: 0.65, LOWER: 0.35, MID: 0.6,
        })], [(dst, dx)])
    for h, (depth, dst) in enumerate(((APEX, AP_DY), (BASE, BA_DY)), 2):
        attention(10, "spatial", h, [(one, {
            depth: 1, AXIS: 0.90, SECTOR: 4, DETAIL: 3., ED+8: -1.25,
        })], [(dst, dy)])
    contraction = {LEFT_DX: 1, RIGHT_DX: -1, AP_DY: 0.50, BA_DY: -0.50, None: -0.024}
    symmetric_clip(11, contraction, 0.048, SHORTEN, 0.19)

    head[0, [114, 117, 129, SHORTEN, REFVOTE]] = 1.
    head[1] = -head[0]
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `ef`: balanced accuracy 0.640 (chance 0.500), accuracy 0.640
AUROC of your `reduced_ef` probability: 0.717 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
normal_ef        0.733                         178
reduced_ef       0.547                         122
Confusion matrix (rows: true class, columns: your prediction):
                   normal_ef    reduced_ef
normal_ef                110            40
reduced_ef                68            82
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # The last revision lost ranking performance. Drop the prefix-cut and
    # static taper votes. Instead, measure shortening with paired wall strips
    # at several possible LV positions, tilts, depths, and diameters. Select
    # the anatomical region across the clip, but estimate diameter per frame.
    # This is a research heuristic, not a clinically validated EF measurement.
    D, H, FF = 384, 64, 1536
    w = {}

    def zeros(name, shape):
        w[name] = np.zeros(shape, dtype=np.float32)
        return w[name]

    pos = zeros("pos_spatial", (196, D))
    zeros("pos_temporal", (16, D))
    patch = zeros("patch_embed.weight", (D, 256))
    zeros("patch_embed.bias", (D,))
    for b in range(12):
        p = f"blocks.{b}."
        for a in ("attn_temporal.", "attn_spatial."):
            zeros(p+a+"qkv.weight", (3*D, D))
            zeros(p+a+"qkv.bias", (3*D,))
            zeros(p+a+"proj.weight", (D, D))
            zeros(p+a+"proj.bias", (D,))
        zeros(p+"fc1.weight", (FF, D))
        zeros(p+"fc1.bias", (FF,))
        zeros(p+"fc2.weight", (D, FF))
        zeros(p+"fc2.bias", (D,))
    head = zeros("heads.ef.weight", (2, D))
    zeros("heads.ef.bias", (2,))

    one = {None: 1.0}

    def form(*parts):
        d = {}
        for scale, coeff in parts:
            for i, v in coeff.items():
                d[i] = d.get(i, 0.0) + scale*v
        return d

    def attention(b, axis, h, terms, values):
        p = f"blocks.{b}.attn_{axis}."
        m, bias = w[p+"qkv.weight"], w[p+"qkv.bias"]
        proj = w[p+"proj.weight"]
        off = H*h

        def write(row, d, scale):
            for i, v in d.items():
                if i is None:
                    bias[row] = scale*v
                else:
                    m[row, i] = scale*v

        for j, (q, k) in enumerate(terms):
            write(off+j, q, 8.0)
            write(D+off+j, k, 1.0)
        for j, (dst, d) in enumerate(values):
            write(2*D+off+j, d, 1.0)
            proj[dst, off+j] = 1.0

    used = [0]*12

    def neuron(b, d, dst, gain):
        j = used[b]
        used[b] += 1
        p = f"blocks.{b}."
        for i, v in d.items():
            if i is None:
                w[p+"fc1.bias"][j] = v
            else:
                w[p+"fc1.weight"][j, i] = v
        w[p+"fc2.weight"][dst, j] = gain

    def linear(b, d, dst):
        # GELU(x) - GELU(-x) = x.
        neuron(b, d, dst, 1.)
        neuron(b, form((-1, d)), dst, -1.)

    def hinge(b, d, dst, gain, k):
        neuron(b, form((k, d)), dst, gain/k)

    def ramp(b, d, dst, gain=1., k=18.):
        hinge(b, d, dst, gain, k)
        hinge(b, form((1, d), (-1, one)), dst, -gain, k)

    def absolute(b, d, dst, gain, k=100.):
        hinge(b, d, dst, gain, k)
        hinge(b, form((-1, d)), dst, gain, k)

    def square(b, d, dst, gain=1., k=0.16):
        c = gain/(math.sqrt(2/math.pi)*k*k)
        neuron(b, form((k, d)), dst, c)
        neuron(b, form((-k, d)), dst, c)

    def product(b, u, v, dst):
        square(b, form((1, u), (1, v)), dst, 0.25)
        square(b, form((1, u), (-1, v)), dst, -0.25)

    def symmetric_clip(b, d, limit, dst, amplitude):
        for s in (-1, 1):
            ramp(b, form((s/limit, d)), dst, s*amplitude)

    def gaussian(q, coord, coord2, sigma):
        s = 1/sigma**2
        return [(q, {coord: s}), (one, {coord2: -0.5*s})]

    patch[0] = 1/256
    for n, start in ((4, 1), (2, 73)):
        k = 16//n
        for r in range(n):
            for c in range(n):
                patch[start+n*r+c].reshape(16, 16)[
                    k*r:k*(r+1), k*c:k*(c+1)
                ] = 1/(k*k)
    yy, xx = np.mgrid[:16, :16]
    u, v = (xx-7.5)/8, (yy-7.5)/8
    rad = np.sqrt(u*u+v*v)
    filters = (
        np.tanh(3*u), np.tanh(3*v), np.tanh(2*(u+v)), np.tanh(2*(u-v)),
        np.exp(-4*rad**2), np.exp(-18*(rad-0.72)**2),
        np.exp(-12*(v-0.55*u*u+0.18)**2), np.exp(-12*(u+0.55*v*v-0.18)**2),
        np.cos(2*math.pi*u), np.cos(2*math.pi*v),
        (-1.)**(xx//2+yy//2), (-1.)**(xx+yy),
    )
    for j, f in enumerate(filters, 17):
        f = f-f.mean()
        patch[j] = (2*f/np.abs(f).sum()).ravel()

    X, Y, X2, Y2, SECTOR, AXIS, FIELD, UPPER, LOWER = range(64, 73)
    APEX, BASE = 77, 78
    XY, POSEPR, GROUP, GROUP2, DIAM, RADPR = range(176, 182)
    KERN = 182
    strip_offsets = (0., -0.72, 0.72, -1.23, 1.23)
    for i in range(196):
        r, c = divmod(i, 14)
        y, x = (r+0.5)/14, (c+0.5)/14
        halfwidth = min(0.52, 0.055+0.94*y)
        side = np.clip((halfwidth-abs(x-0.5))/0.065, 0, 1)
        far = np.clip((1.04-math.hypot(x-0.5, y))/0.075, 0, 1)
        sector = float(side*far)
        cx = 0.50+0.085*y
        pos[i, 64:73] = [
            x, y, x*x, y*y, sector,
            -0.5*((x-cx)/0.135)**2-12*(1-sector),
            -0.5*((x-0.51)/0.235)**2-0.5*((y-0.48)/0.24)**2-15*(1-sector),
            -0.5*((y-0.385)/0.139)**2, -0.5*((y-0.54)/0.130)**2,
        ]
        pos[i, APEX] = -0.5*((y-0.265)/0.089)**2
        pos[i, BASE] = -0.5*((y-0.585)/0.088)**2

        # In the strip branch, each query indexes an anatomical hypothesis.
        # Source keys still index the original image patches. The five
        # coefficients below are the expansion of a tilted 2-D Gaussian.
        group, radius_id = divmod(i, 7)
        kind, center_id = divmod(group, 7)
        yc = (0.355, 0.490)[kind//2]
        xc = 0.365+0.058*center_id
        tilt = (-0.115, 0.255)[kind % 2]
        radius = (0.047, 0.070, 0.094, 0.119, 0.146, 0.177, 0.212)[radius_id]
        pos[i, XY] = x*y
        pos[i, POSEPR] = -0.5*((xc-(0.495+0.10*yc))/0.102)**2
        pos[i, GROUP] = group
        pos[i, GROUP2] = group*group
        pos[i, DIAM] = 7*radius
        pos[i, RADPR] = -0.30*(math.log(radius/0.121)/0.65)**2
        for j, a in enumerate(strip_offsets):
            slope = tilt+0.145*a
            intercept = xc+a*radius-slope*yc
            px = 1/(0.031+0.095*radius)**2
            py = 1/0.099**2
            z = KERN+5*j
            pos[i, z:z+5] = (
                px*intercept, py*yc-px*intercept*slope, -0.5*px,
                -0.5*(py+px*slope*slope), px*slope,
            )

    HI, LO, DETAIL, IMOTION, LOCAL, BLOOD, BT, XC, BMOTION = range(80, 89)
    MID, MIRROR, COST, GATE, BG, DBG, DIG, WIDTH, VOL = range(89, 98)
    LB, LI, RB, RI, XL, XR, SPAN, SPAN_U, SPAN_L = range(118, 127)
    LPR, RPR, NB = 130, 131, 132
    ED, ES, ED2, ES2 = 140, 152, 164, 165
    FX, FY, RX, RY, EDGE_ED = range(166, 171)
    LEFT_DX, RIGHT_DX, AP_DY, BA_DY, SHORTEN = range(171, 176)
    Z, COVER = 208, 213
    FIT, GROUPW, GROUPFIT, STABLE, CALIBER = range(218, 223)
    EDFIT, EDINNER, ESINNER, EDOUTER, GW_ED, GW_ES, REFILL, REFVOTE = range(223, 231)

    attention(0, "temporal", 0, [], [(32+j, {j: 1}) for j in range(29)])
    for h, (dst, beta) in enumerate(((HI, 9.), (LO, -11.))):
        attention(0, "spatial", h, [(one, {FIELD: 1, 32: beta})], [(dst, {32: 1})])
    for j in range(17, 29):
        absolute(0, {j: 1}, DETAIL, 1/12)
        absolute(0, {j: 1, j+32: -1}, IMOTION, 0.35/12)
    for j in range(1, 17):
        absolute(0, {j: 1, j+32: -1}, IMOTION, 0.65/16)

    terms = gaussian({X: 1}, X, X2, 0.135)+gaussian({Y: 1}, Y, Y2, 0.135)
    attention(1, "spatial", 0, terms+[(one, {SECTOR: 6})], [(LOCAL, {32: 1})])
    for j in range(1, 17):
        delta = {None: 0.078, HI: 0.155, LO: 0.27, LOCAL: 0.09, DETAIL: -0.14, j: -1}
        ramp(1, form((1/0.105, delta), (0.5, one)), BLOOD, 1/16, 14)

    attention(2, "temporal", 0, [], [(BT, {BLOOD: 1})])
    attention(2, "spatial", 0,
              gaussian({Y: 1}, Y, Y2, 0.09)+[(one, {AXIS: 1, BT: 5})],
              [(XC, {X: 1})])
    absolute(2, {BLOOD: 1, BT: -1}, BMOTION, 1., 65)

    for h, (qx, dst, sx) in enumerate((
            ({X: 0.5, XC: 0.5}, MID, 0.048), ({X: -1, XC: 2}, MIRROR, 0.070))):
        attention(3, "spatial", h, gaussian(qx, X, X2, sx)+gaussian({Y: 1}, Y, Y2, 0.052),
                  [(dst, {BT: 1})])
    for h, (off, occ, intensity) in enumerate(((-1/14, LB, LI), (1/14, RB, RI)), 2):
        attention(3, "spatial", h,
                  gaussian({X: 1, None: off}, X, X2, 0.026)+gaussian({Y: 1}, Y, Y2, 0.040),
                  [(occ, {BLOOD: 1}), (intensity, {0: 1})])
    for s in (1, -1):
        ramp(3, {X: s/0.10, XC: -s/0.10, None: -0.155/0.10}, COST)
    ramp(3, {None: 0.64/0.54, MID: -1/0.54}, COST, 0.58)
    ramp(3, {None: 0.43/0.40, MIRROR: -1/0.40}, COST, 0.18)
    for off, dst in ((-0.112, LPR), (0.112, RPR)):
        square(3, {X: 1, XC: -1, None: -off}, dst, -0.5/0.073**2)

    transition = {RB: 3.6, LB: -3.6, LI: 4.5, RI: -4.5, 17: -2}
    for h, (s, dst) in enumerate(((1, XL), (-1, XR))):
        terms = gaussian({XC: 1, None: -s*0.112}, X, X2, 0.078)
        terms += gaussian({Y: 1}, Y, Y2, 0.057)
        terms += [(one, form((s, transition), (1, {SECTOR: 3, MID: 0.8})))]
        attention(4, "spatial", h, terms, [(dst, {X: 1})])
    hinge(4, {XR: 1, XL: -1}, SPAN, 3.5, 72)
    ramp(4, {SECTOR: 1, COST: -1}, GATE)

    for j in range(5):
        terms = [({KERN+5*j+k: 1}, {coord: 1})
                 for k, coord in enumerate((X, Y, X2, Y2, XY))]
        attention(5, "spatial", j, terms, [(Z+j, {BLOOD: 0.82, 0: -1.8}),
                                            (COVER+j, {SECTOR: 1})])
    # Require both endocardial borders; a single very bright structure on
    # one side of a dark field is not good evidence of a ventricular lumen.
    inner = {Z+1: 0.5, Z+2: 0.5}
    outer = {Z+3: 0.5, Z+4: 0.5}
    border = form((0.36, {Z: 1}), (0.64, inner), (-1, outer))
    cov = {COVER+j: 0.30 for j in range(5)}
    linear(5, form((1, border), (1, cov), (-1.5, one)), FIT)
    absolute(5, {Z+1: 0.64, Z+2: -0.64, Z+3: -1., Z+4: 1.}, FIT, -0.235, 38)
    product(5, {BLOOD: 1}, {GATE: 1}, BG)
    product(5, {BMOTION: 1}, {GATE: 1}, DBG)
    product(5, {IMOTION: 1, HI: -0.08, LO: 0.08}, {GATE: 1}, DIG)

    attention(6, "spatial", 0, gaussian({Y: 1}, Y, Y2, 0.047), [(WIDTH, {BG: 3.5})])
    square(6, {WIDTH: 1}, VOL)
    for j, (dx, dy) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
        kernel = gaussian({X: 1, None: dx/14}, X, X2, 0.038)
        kernel += gaussian({Y: 1, None: dy/14}, Y, Y2, 0.038)
        attention(6, "spatial", j+1, kernel, [(NB+j, {0: 1})])
    attention(6, "spatial", 5,
              gaussian({GROUP: 1}, GROUP, GROUP2, 0.145)+[(one, {FIT: 11., RADPR: 1.})],
              [(GROUPW, {DIAM: 1}), (GROUPFIT, {FIT: 1})])

    attention(7, "temporal", 0, [], [(STABLE, {GROUPFIT: 1})])
    for h, (prior, base, span) in enumerate(((UPPER, 98, SPAN_U), (LOWER, 102, SPAN_L))):
        attention(7, "spatial", h, [(one, {prior: 1})], [
            (base, {VOL: 1}), (base+1, {WIDTH: 1}), (base+2, {DBG: 3.5}),
            (base+3, {DIG: 3.5}), (span, {SPAN: 1}),
        ])
    attention(7, "spatial", 2, [(one, {STABLE: 8.5, POSEPR: 1.})], [(CALIBER, {GROUPW: 1})])

    wall = {SPAN_U: 0.68, SPAN_L: 0.32}
    feats = [73, 74, 75, 76, NB, NB+1, NB+2, NB+3, BLOOD]
    precision = [54., 54., 54., 54., 38., 38., 38., 38., 3.5]
    for pair, a in enumerate((0.66, 1.)):
        volume, area = {98: a, 102: 1-a}, {99: a, 103: 1-a}
        size = form((0.58, volume), (0.32, area), (0.10, wall))
        for phase, beta in enumerate((78, -78)):
            h = 2*pair+phase
            dst = 106+2*h
            vals = [(dst, volume), (dst+1, area)]
            if pair == 0:
                template = (ED, ES)[phase]
                vals += [(template+j, {ch: 1}) for j, ch in enumerate(feats)]
                if phase == 0:
                    vals += [(EDGE_ED, transition), (EDFIT, {FIT: 1}),
                             (EDINNER, inner), (EDOUTER, outer)]
                else:
                    vals.append((ESINNER, inner))
            attention(8, "temporal", h, [(one, form((beta, size)))], vals)
    wsz = form((0.66, wall), (0.34, {98: 0.66, 102: 0.34}))
    for h, beta in enumerate((65, -65), 4):
        attention(8, "temporal", h, [(one, form((beta, wsz)))], [(127+h-4, wall)])
    for template, energy in ((ED, ED2), (ES, ES2)):
        for j, p in enumerate(precision):
            square(8, {template+j: 1}, energy, p, k=0.10)

    for h, (q, k, k2, ox, oy) in enumerate((
            (ED, ES, ES2, FX, FY), (ES, ED, ED2, RX, RY))):
        terms = gaussian({X: 1}, X, X2, 0.066)+gaussian({Y: 1}, Y, Y2, 0.070)
        terms += [({q+j: 1}, {k+j: p}) for j, p in enumerate(precision)]
        terms += [(one, {k2: -0.5, SECTOR: 2.5})]
        attention(9, "spatial", h, terms, [(ox, {X: 1}), (oy, {Y: 1})])

    size = {CALIBER: 0.73, 98: 0.18, 102: 0.09}
    for h, (beta, dst) in enumerate(((52., GW_ED), (-52., GW_ES))):
        attention(9, "temporal", h, [(one, form((beta, size)))], [(dst, {CALIBER: 1})])
    # At fixed ED strips, ES should replace blood with brighter wall.
    # Express the required change relative to that strip's ED wall contrast.
    attention(9, "spatial", 2, [(one, {EDFIT: 8.0, STABLE: 3., POSEPR: 1., RADPR: 1.})],
              [(REFILL, {EDINNER: 0.78, ESINNER: -1., EDOUTER: 0.22})])
    symmetric_clip(9, {REFILL: 1}, 0.31, REFVOTE, 0.20)

    def log_vote(ch, scale, vote):
        knots = (0, 0.035, 0.075, 0.15, 0.28, 0.50, 0.85, 1.35, 2.1, 3.4, 5.5, 9, 16)
        floor, prev = 0.075, 0.
        for l, r in zip(knots[:-1], knots[1:]):
            slope = math.log1p((r-l)/(floor+l))/(r-l)
            hinge(9, {ch: scale, None: -l}, 114, vote*(slope-prev), 180)
            prev = slope

    for pair, vote in enumerate((0.84, 0.16)):
        ed, es = 106+4*pair, 108+4*pair
        for off, ratio, weight in ((0, 0.632, 0.70), (1, 0.765, 0.48)):
            log_vote(ed+off, ratio, vote*weight)
            log_vote(es+off, 1., -vote*weight)
    log_vote(127, 0.842, 0.34)
    log_vote(128, 1., -0.34)
    log_vote(GW_ED, 0.853, 0.88)
    log_vote(GW_ES, 1., -0.88)
    symmetric_clip(9, {None: 0.76, 128: -1}, 0.38, 129, 0.065)

    motion = {100: 0.66, 104: 0.34, 99: -0.20*0.66, 103: -0.20*0.34}
    attention(10, "temporal", 0, [], [(115, motion), (116, {101: 0.66, 105: 0.34})])
    symmetric_clip(10, {115: 0.30, 116: 0.58}, 0.085, 117, 0.085)

    dx, dy = {FX: 0.5, RX: -0.5}, {FY: 0.5, RY: -0.5}
    for h, (prior, s, dst) in enumerate(((LPR, 1, LEFT_DX), (RPR, -1, RIGHT_DX))):
        attention(10, "spatial", h, [(one, {
            prior: 1, EDGE_ED: 0.34*s, SECTOR: 5, UPPER: 0.65, LOWER: 0.35, MID: 0.6,
        })], [(dst, dx)])
    for h, (depth, dst) in enumerate(((APEX, AP_DY), (BASE, BA_DY)), 2):
        attention(10, "spatial", h, [(one, {
            depth: 1, AXIS: 0.90, SECTOR: 4, DETAIL: 3., ED+8: -1.25,
        })], [(dst, dy)])
    contraction = {LEFT_DX: 1, RIGHT_DX: -1, AP_DY: 0.50, BA_DY: -0.50, None: -0.024}
    symmetric_clip(11, contraction, 0.048, SHORTEN, 0.19)

    head[0, [114, 117, 129, SHORTEN, REFVOTE]] = 1.
    head[1] = -head[0]
    return w
```

</details>

## Round 5

<details><summary>Prompt</summary>

Results of round 4 (you have 1 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `ef`: balanced accuracy 0.640 (chance 0.500), accuracy 0.640
AUROC of your `reduced_ef` probability: 0.717 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
normal_ef        0.733                         178
reduced_ef       0.547                         122
Confusion matrix (rows: true class, columns: your prediction):
                   normal_ef    reduced_ef
normal_ef                110            40
reduced_ef                68            82

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # Keep the paired-wall and phase-matching branches. Add a whole-cavity
    # branch in which apex position and tilt are clip-stable, but diameter
    # and length can change independently between frames. Its two tests are
    # change in D²L and replacement of ED blood by tissue inside the SAME
    # contour. Shift the symmetric decision margin slightly toward reduced EF.
    # These are handcrafted proxies, not a validated clinical EF measurement.
    D, H, FF = 384, 64, 1536
    w = {}

    def zeros(name, shape):
        w[name] = np.zeros(shape, dtype=np.float32)
        return w[name]

    pos = zeros("pos_spatial", (196, D))
    zeros("pos_temporal", (16, D))
    patch = zeros("patch_embed.weight", (D, 256))
    zeros("patch_embed.bias", (D,))
    for b in range(12):
        p = f"blocks.{b}."
        for a in ("attn_temporal.", "attn_spatial."):
            zeros(p+a+"qkv.weight", (3*D, D))
            zeros(p+a+"qkv.bias", (3*D,))
            zeros(p+a+"proj.weight", (D, D))
            zeros(p+a+"proj.bias", (D,))
        zeros(p+"fc1.weight", (FF, D))
        zeros(p+"fc1.bias", (FF,))
        zeros(p+"fc2.weight", (D, FF))
        zeros(p+"fc2.bias", (D,))
    head = zeros("heads.ef.weight", (2, D))
    bias = zeros("heads.ef.bias", (2,))

    one = {None: 1.}

    def form(*parts):
        d = {}
        for scale, v in parts:
            for i, x in v.items():
                d[i] = d.get(i, 0.) + scale*x
        return d

    def attention(b, axis, h, terms, values):
        p = f"blocks.{b}.attn_{axis}."
        m, a = w[p+"qkv.weight"], w[p+"qkv.bias"]
        proj = w[p+"proj.weight"]
        off = H*h

        def write(row, d, gain):
            for i, v in d.items():
                if i is None:
                    a[row] = gain*v
                else:
                    m[row, i] = gain*v

        for j, (q, k) in enumerate(terms):
            write(off+j, q, 8.)
            write(D+off+j, k, 1.)
        for j, (dst, d) in enumerate(values):
            write(2*D+off+j, d, 1.)
            proj[dst, off+j] = 1.

    used = [0]*12

    def neuron(b, d, dst, gain):
        j = used[b]
        used[b] += 1
        p = f"blocks.{b}."
        for i, v in d.items():
            if i is None:
                w[p+"fc1.bias"][j] = v
            else:
                w[p+"fc1.weight"][j, i] = v
        w[p+"fc2.weight"][dst, j] = gain
        return j

    def linear(b, d, dst):
        neuron(b, d, dst, 1.)
        neuron(b, form((-1, d)), dst, -1.)

    def hinge(b, d, dst, gain, k):
        neuron(b, form((k, d)), dst, gain/k)

    def ramp(b, d, dst, gain=1., k=18.):
        hinge(b, d, dst, gain, k)
        hinge(b, form((1, d), (-1, one)), dst, -gain, k)

    def absolute(b, d, dst, gain, k=100.):
        hinge(b, d, dst, gain, k)
        hinge(b, form((-1, d)), dst, gain, k)

    def square(b, d, dst, gain=1., k=0.16):
        c = gain/(math.sqrt(2/math.pi)*k*k)
        neuron(b, form((k, d)), dst, c)
        neuron(b, form((-k, d)), dst, c)

    def product(b, u, v, dst):
        square(b, form((1, u), (1, v)), dst, 0.25)
        square(b, form((1, u), (-1, v)), dst, -0.25)

    def clipvote(b, d, limit, dst, amplitude):
        for s in (-1, 1):
            ramp(b, form((s/limit, d)), dst, s*amplitude)

    def gaussian(q, c, c2, sigma):
        s = 1/sigma**2
        return [(q, {c: s}), (one, {c2: -0.5*s})]

    patch[0] = 1/256
    for n, start in ((4, 1), (2, 73)):
        k = 16//n
        for r in range(n):
            for c in range(n):
                patch[start+n*r+c].reshape(16, 16)[k*r:k*(r+1), k*c:k*(c+1)] = 1/(k*k)
    yy, xx = np.mgrid[:16, :16]
    u, v = (xx-7.5)/8, (yy-7.5)/8
    rad = np.sqrt(u*u+v*v)
    filters = (
        np.tanh(3*u), np.tanh(3*v), np.tanh(2*(u+v)), np.tanh(2*(u-v)),
        np.exp(-4*rad**2), np.exp(-18*(rad-0.72)**2),
        np.exp(-12*(v-0.55*u*u+0.18)**2), np.exp(-12*(u+0.55*v*v-0.18)**2),
        np.cos(2*math.pi*u), np.cos(2*math.pi*v),
        (-1.)**(xx//2+yy//2), (-1.)**(xx+yy),
    )
    for j, f in enumerate(filters, 17):
        f = f-f.mean()
        patch[j] = (2*f/np.abs(f).sum()).ravel()

    X, Y, X2, Y2, SECTOR, AXIS, FIELD, UPPER, LOWER = range(64, 73)
    APEX, BASE = 77, 78
    XY, POSEPR, GROUP, GROUP2, DIAM, RADPR = range(176, 182)
    KERN = 182
    PG, PG2, PPR, SPR, LOGV, ASPECT = range(231, 237)
    BUF = 240
    SIDE1, SIDE2, ENDS, INNER, SHFIT, LVG, QG, AG, QS = range(360, 369)
    TRACK, AR, VED, VES, AES, IED, IES, QED, LOSS, SHVOTE, INVOTE, ARVOTE = range(369, 381)

    for i in range(196):
        r, c = divmod(i, 14)
        y, x = (r+0.5)/14, (c+0.5)/14
        halfwidth = min(0.52, 0.055+0.94*y)
        side = np.clip((halfwidth-abs(x-0.5))/0.065, 0, 1)
        far = np.clip((1.04-math.hypot(x-0.5, y))/0.075, 0, 1)
        sector = float(side*far)
        cx = 0.50+0.085*y
        pos[i, 64:73] = [
            x, y, x*x, y*y, sector,
            -0.5*((x-cx)/0.135)**2-12*(1-sector),
            -0.5*((x-0.51)/0.235)**2-0.5*((y-0.48)/0.24)**2-15*(1-sector),
            -0.5*((y-0.385)/0.139)**2, -0.5*((y-0.54)/0.130)**2,
        ]
        pos[i, APEX] = -0.5*((y-0.265)/0.089)**2
        pos[i, BASE] = -0.5*((y-0.585)/0.088)**2

        group, rid = divmod(i, 7)
        kind, cid = divmod(group, 7)
        yc = (0.355, 0.490)[kind//2]
        xc = 0.365+0.058*cid
        tilt = (-0.115, 0.255)[kind % 2]
        radius = (0.047, 0.070, 0.094, 0.119, 0.146, 0.177, 0.212)[rid]
        pos[i, XY] = x*y
        pos[i, POSEPR] = -0.5*((xc-(0.495+0.10*yc))/0.102)**2
        pos[i, GROUP:RADPR+1] = (
            group, group*group, 7*radius, -0.30*(math.log(radius/0.121)/0.65)**2
        )
        for j, a in enumerate((0., -0.72, 0.72, -1.23, 1.23)):
            slope = tilt+0.145*a
            intercept = xc+a*radius-slope*yc
            px, py = 1/(0.031+0.095*radius)**2, 1/0.099**2
            z = KERN+5*j
            pos[i, z:z+5] = (
                px*intercept, py*yc-px*intercept*slope, -0.5*px,
                -0.5*(py+px*slope*slope), px*slope,
            )

    HI, LO, DETAIL, IMOTION, LOCAL, BLOOD, BT, XC, BMOTION = range(80, 89)
    MID, MIRROR, COST, GATE, BG, DBG, DIG, WIDTH, VOL = range(89, 98)
    LB, LI, RB, RI, XL, XR, SPAN, SPAN_U, SPAN_L = range(118, 127)
    LPR, RPR, NB = 130, 131, 132
    ED, ES, ED2, ES2 = 140, 152, 164, 165
    FX, FY, RX, RY, EDGE_ED = range(166, 171)
    LEFT_DX, RIGHT_DX, AP_DY, BA_DY, SHORTEN = range(171, 176)
    Z, COVER = 208, 213
    FIT, GROUPW, GROUPFIT, STABLE, CALIBER = range(218, 223)
    EDFIT, EDINNER, ESINNER, EDOUTER, GW_ED, GW_ES, REFILL, REFVOTE = range(223, 231)

    attention(0, "temporal", 0, [], [(32+j, {j: 1}) for j in range(29)])
    for h, (dst, beta) in enumerate(((HI, 9.), (LO, -11.))):
        attention(0, "spatial", h, [(one, {FIELD: 1, 32: beta})], [(dst, {32: 1})])
    for j in range(17, 29):
        absolute(0, {j: 1}, DETAIL, 1/12)
        absolute(0, {j: 1, j+32: -1}, IMOTION, 0.35/12)
    for j in range(1, 17):
        absolute(0, {j: 1, j+32: -1}, IMOTION, 0.65/16)

    terms = gaussian({X: 1}, X, X2, 0.135)+gaussian({Y: 1}, Y, Y2, 0.135)
    attention(1, "spatial", 0, terms+[(one, {SECTOR: 6})], [(LOCAL, {32: 1})])
    for j in range(1, 17):
        delta = {None: 0.078, HI: 0.155, LO: 0.27, LOCAL: 0.09, DETAIL: -0.14, j: -1}
        ramp(1, form((1/0.105, delta), (0.5, one)), BLOOD, 1/16, 14)

    attention(2, "temporal", 0, [], [(BT, {BLOOD: 1})])
    attention(2, "spatial", 0,
              gaussian({Y: 1}, Y, Y2, 0.09)+[(one, {AXIS: 1, BT: 5})],
              [(XC, {X: 1})])
    absolute(2, {BLOOD: 1, BT: -1}, BMOTION, 1., 65)

    # Spatial address gate: +7 at its own patch, <= -13 elsewhere.
    # Write one contrast sample per channel, then broadcast the full grid.
    def address(i):
        r, c = divmod(i, 14)
        x, y = (c+0.5)/14, (r+0.5)/14
        k = 20.*196
        return {None: 7.-k*(x*x+y*y), X: 2*k*x, Y: 2*k*y, X2: -k, Y2: -k}

    grid = [14*r+c for r in range(1, 13) for c in range(2, 12)]
    for j, i in enumerate(grid):
        g = address(i)
        neuron(2, form((1, g), (1, {BLOOD: 0.83, 0: -1.65, SECTOR: 0.65, None: -0.65})),
               BUF+j, 1/128)
        neuron(2, g, BUF+j, -1/128)

    for h, (qx, dst, sx) in enumerate((
            ({X: 0.5, XC: 0.5}, MID, 0.048), ({X: -1, XC: 2}, MIRROR, 0.070))):
        attention(3, "spatial", h, gaussian(qx, X, X2, sx)+gaussian({Y: 1}, Y, Y2, 0.052),
                  [(dst, {BT: 1})])
    for h, (off, occ, intensity) in enumerate(((-1/14, LB, LI), (1/14, RB, RI)), 2):
        attention(3, "spatial", h,
                  gaussian({X: 1, None: off}, X, X2, 0.026)+gaussian({Y: 1}, Y, Y2, 0.040),
                  [(occ, {BLOOD: 1}), (intensity, {0: 1})])
    for h in range(2):
        attention(3, "spatial", 4+h, [],
                  [(BUF+j, {BUF+j: 196*128}) for j in range(60*h, 60*h+60)])
    for s in (1, -1):
        ramp(3, {X: s/0.10, XC: -s/0.10, None: -0.155/0.10}, COST)
    ramp(3, {None: 0.64/0.54, MID: -1/0.54}, COST, 0.58)
    ramp(3, {None: 0.43/0.40, MIRROR: -1/0.40}, COST, 0.18)
    for off, dst in ((-0.112, LPR), (0.112, RPR)):
        square(3, {X: 1, XC: -1, None: -off}, dst, -0.5/0.073**2)

    # Evaluate closed, apex-tapered silhouettes on the broadcast image.
    # Independently normalized regions make contrast insensitive to area.
    # Use the last four tokens as masked duplicates to keep all shapes exact.
    gx = np.array([(i % 14+0.5)/14 for i in grid])
    gy = np.array([(i//14+0.5)/14 for i in grid])
    coverage = pos[grid, SECTOR].astype(np.float64)

    def norm(a):
        return a/max(float(a.sum()), 1e-16)

    for i in range(196):
        g, shape = divmod(min(i, 191), 12)
        ax = (0.383, 0.459, 0.535, 0.611)[g % 4]
        ay = (0.095, 0.195)[(g//4) % 2]
        tilt = (-0.065, 0.235)[g//8]
        diameter = (0.133, 0.198, 0.275, 0.362)[shape % 4]
        length = (0.335, 0.473, 0.622)[shape//4]
        s = (gy-ay)/length
        dx = gx-(ax+tilt*(gy-ay))
        rad = 0.5*diameter*np.sin(math.pi*(0.025+0.83*np.clip(s, 0, 1)))**0.63
        axial = np.exp(-0.5*((s-0.55)/0.255)**4)
        near = 0.029+0.024*diameter
        interior = norm(axial*np.exp(-0.5*(dx/(0.77*rad+0.009))**4))
        wall1 = norm(axial*np.exp(-0.5*((dx+1.09*rad)/near)**2))
        wall2 = norm(axial*np.exp(-0.5*((dx-1.09*rad)/near)**2))
        half1 = norm(interior/(1+np.exp(np.clip(dx/0.025, -45, 45))))
        half2 = norm(interior/(1+np.exp(np.clip(-dx/0.025, -45, 45))))
        tip = norm(np.exp(-0.5*((gy-ay+0.012)/0.035)**2-0.5*(dx/0.052)**2))
        mitral = norm(np.exp(-0.5*((s-1.01)*length/0.034)**2-0.5*(dx/(0.36*diameter))**2))
        kernels = (half1-wall1, half2-wall2, interior-0.53*tip-0.47*mitral, interior)
        gaddr = address(i)
        j0 = neuron(3, gaddr, SIDE1, -1.)
        for kernel, dst in zip(kernels, (SIDE1, SIDE2, ENDS, INNER)):
            d = dict(gaddr)
            d.update({BUF+j: v for j, v in enumerate(kernel) if abs(v) > 1e-8})
            neuron(3, d, dst, 1.)
            w["blocks.3.fc2.weight"][dst, j0] = -1.
        pos[i, PG:ASPECT+1] = (
            g, g*g,
            -0.5*((ax+0.22*tilt-0.527)/0.106)**2 - (70 if i >= 192 else 0),
            -0.24*(math.log(diameter/0.23)/0.55)**2
            -0.18*(math.log(length/0.48)/0.45)**2
            -4.5*(1-float((0.6*interior+0.2*wall1+0.2*wall2) @ coverage))
            -(70 if i >= 192 else 0),
            math.log(diameter**2*length/(0.23**2*0.48)),
            diameter/length,
        )

    transition = {RB: 3.6, LB: -3.6, LI: 4.5, RI: -4.5, 17: -2}
    for h, (s, dst) in enumerate(((1, XL), (-1, XR))):
        terms = gaussian({XC: 1, None: -s*0.112}, X, X2, 0.078)+gaussian({Y: 1}, Y, Y2, 0.057)
        terms += [(one, form((s, transition), (1, {SECTOR: 3, MID: 0.8})))]
        attention(4, "spatial", h, terms, [(dst, {X: 1})])
    hinge(4, {XR: 1, XL: -1}, SPAN, 3.5, 72)
    ramp(4, {SECTOR: 1, COST: -1}, GATE)
    linear(4, {SIDE1: 0.42, SIDE2: 0.42, ENDS: 0.16}, SHFIT)
    absolute(4, {SIDE1: 1, SIDE2: -1}, SHFIT, -0.20, 45.)

    for j in range(5):
        terms = [({KERN+5*j+k: 1}, {coord: 1})
                 for k, coord in enumerate((X, Y, X2, Y2, XY))]
        attention(5, "spatial", j, terms, [(Z+j, {BLOOD: 0.82, 0: -1.8}), (COVER+j, {SECTOR: 1})])
    inner, outer = {Z+1: 0.5, Z+2: 0.5}, {Z+3: 0.5, Z+4: 0.5}
    border = form((0.36, {Z: 1}), (0.64, inner), (-1, outer))
    linear(5, form((1, border), (1, {COVER+j: 0.30 for j in range(5)}), (-1.5, one)), FIT)
    absolute(5, {Z+1: 0.64, Z+2: -0.64, Z+3: -1., Z+4: 1.}, FIT, -0.235, 38)
    product(5, {BLOOD: 1}, {GATE: 1}, BG)
    product(5, {BMOTION: 1}, {GATE: 1}, DBG)
    product(5, {IMOTION: 1, HI: -0.08, LO: 0.08}, {GATE: 1}, DIG)
    attention(5, "spatial", 5, gaussian({PG: 1}, PG, PG2, 0.14)+[(one, {SHFIT: 13., SPR: 1})],
              [(LVG, {LOGV: 1}), (QG, {SHFIT: 1}), (AG, {ASPECT: 1})])

    attention(6, "temporal", 0, [], [(QS, {QG: 1})])
    attention(6, "spatial", 0, gaussian({Y: 1}, Y, Y2, 0.047), [(WIDTH, {BG: 3.5})])
    square(6, {WIDTH: 1}, VOL)
    for j, (dx, dy) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
        terms = gaussian({X: 1, None: dx/14}, X, X2, 0.038)+gaussian({Y: 1, None: dy/14}, Y, Y2, 0.038)
        attention(6, "spatial", j+1, terms, [(NB+j, {0: 1})])
    attention(6, "spatial", 5,
              gaussian({GROUP: 1}, GROUP, GROUP2, 0.145)+[(one, {FIT: 11., RADPR: 1.})],
              [(GROUPW, {DIAM: 1}), (GROUPFIT, {FIT: 1})])

    attention(7, "temporal", 0, [], [(STABLE, {GROUPFIT: 1})])
    for h, (prior, base, span) in enumerate(((UPPER, 98, SPAN_U), (LOWER, 102, SPAN_L))):
        attention(7, "spatial", h, [(one, {prior: 1})], [
            (base, {VOL: 1}), (base+1, {WIDTH: 1}), (base+2, {DBG: 3.5}),
            (base+3, {DIG: 3.5}), (span, {SPAN: 1}),
        ])
    attention(7, "spatial", 2, [(one, {STABLE: 8.5, POSEPR: 1.})], [(CALIBER, {GROUPW: 1})])
    attention(7, "spatial", 3, [(one, {QS: 9., PPR: 1.})], [(TRACK, {LVG: 1}), (AR, {AG: 1})])

    wall = {SPAN_U: 0.68, SPAN_L: 0.32}
    feats = [73, 74, 75, 76, NB, NB+1, NB+2, NB+3, BLOOD]
    precision = [54., 54., 54., 54., 38., 38., 38., 38., 3.5]
    for pair, a in enumerate((0.66, 1.)):
        volume, area = {98: a, 102: 1-a}, {99: a, 103: 1-a}
        size = form((0.58, volume), (0.32, area), (0.10, wall))
        for phase, beta in enumerate((78, -78)):
            h = 2*pair+phase
            dst = 106+2*h
            vals = [(dst, volume), (dst+1, area)]
            if pair == 0:
                template = (ED, ES)[phase]
                vals += [(template+j, {ch: 1}) for j, ch in enumerate(feats)]
                if phase == 0:
                    vals += [(EDGE_ED, transition), (EDFIT, {FIT: 1}), (EDINNER, inner), (EDOUTER, outer)]
                else:
                    vals.append((ESINNER, inner))
            attention(8, "temporal", h, [(one, form((beta, size)))], vals)
    wsz = form((0.66, wall), (0.34, {98: 0.66, 102: 0.34}))
    for h, beta in enumerate((65, -65), 4):
        attention(8, "temporal", h, [(one, form((beta, wsz)))], [(127+h-4, wall)])
    for template, energy in ((ED, ED2), (ES, ES2)):
        for j, p in enumerate(precision):
            square(8, {template+j: 1}, energy, p, k=0.10)

    for h, (q, k, k2, ox, oy) in enumerate(((ED, ES, ES2, FX, FY), (ES, ED, ED2, RX, RY))):
        terms = gaussian({X: 1}, X, X2, 0.066)+gaussian({Y: 1}, Y, Y2, 0.070)
        terms += [({q+j: 1}, {k+j: p}) for j, p in enumerate(precision)]
        terms += [(one, {k2: -0.5, SECTOR: 2.5})]
        attention(9, "spatial", h, terms, [(ox, {X: 1}), (oy, {Y: 1})])

    size = {CALIBER: 0.73, 98: 0.18, 102: 0.09}
    for h, (beta, dst) in enumerate(((52., GW_ED), (-52., GW_ES))):
        attention(9, "temporal", h, [(one, form((beta, size)))], [(dst, {CALIBER: 1})])
    attention(9, "spatial", 2, [(one, {EDFIT: 8., STABLE: 3., POSEPR: 1., RADPR: 1.})],
              [(REFILL, {EDINNER: 0.78, ESINNER: -1., EDOUTER: 0.22})])
    clipvote(9, {REFILL: 1}, 0.31, REFVOTE, 0.20)

    shapephase = {TRACK: 0.55, CALIBER: 0.37, 98: 0.31, 102: 0.15}
    for h, beta in enumerate((31., -31.), 2):
        vals = ([(VED, {TRACK: 1}), (IED, {INNER: 1}), (QED, {SHFIT: 1})] if h == 2
                else [(VES, {TRACK: 1}), (IES, {INNER: 1}), (AES, {AR: 1})])
        attention(9, "temporal", h, [(one, form((beta, shapephase)))], vals)
    attention(9, "spatial", 3, [(one, {QED: 11., QS: 6., SPR: 1., PPR: 1.})],
              [(LOSS, {IED: 1., IES: -1., QED: -0.23})])
    clipvote(9, {VED: 1, VES: -1, None: -0.46}, 0.58, SHVOTE, 0.225)
    clipvote(9, {LOSS: 1}, 0.26, INVOTE, 0.15)
    clipvote(9, {None: 0.457, AES: -1}, 0.21, ARVOTE, 0.075)

    def log_vote(ch, scale, vote):
        knots = (0, 0.035, 0.075, 0.15, 0.28, 0.50, 0.85, 1.35, 2.1, 3.4, 5.5, 9, 16)
        floor, prev = 0.075, 0.
        for l, r in zip(knots[:-1], knots[1:]):
            slope = math.log1p((r-l)/(floor+l))/(r-l)
            hinge(9, {ch: scale, None: -l}, 114, vote*(slope-prev), 180)
            prev = slope

    for pair, vote in enumerate((0.84, 0.16)):
        ed, es = 106+4*pair, 108+4*pair
        for off, ratio, weight in ((0, 0.632, 0.70), (1, 0.765, 0.48)):
            log_vote(ed+off, ratio, vote*weight)
            log_vote(es+off, 1., -vote*weight)
    log_vote(127, 0.842, 0.34)
    log_vote(128, 1., -0.34)
    log_vote(GW_ED, 0.853, 0.88)
    log_vote(GW_ES, 1., -0.88)
    clipvote(9, {None: 0.76, 128: -1}, 0.38, 129, 0.065)

    motion = {100: 0.66, 104: 0.34, 99: -0.20*0.66, 103: -0.20*0.34}
    attention(10, "temporal", 0, [], [(115, motion), (116, {101: 0.66, 105: 0.34})])
    clipvote(10, {115: 0.30, 116: 0.58}, 0.085, 117, 0.085)
    dx, dy = {FX: 0.5, RX: -0.5}, {FY: 0.5, RY: -0.5}
    for h, (prior, s, dst) in enumerate(((LPR, 1, LEFT_DX), (RPR, -1, RIGHT_DX))):
        attention(10, "spatial", h, [(one, {
            prior: 1, EDGE_ED: 0.34*s, SECTOR: 5, UPPER: 0.65, LOWER: 0.35, MID: 0.6,
        })], [(dst, dx)])
    for h, (depth, dst) in enumerate(((APEX, AP_DY), (BASE, BA_DY)), 2):
        attention(10, "spatial", h, [(one, {
            depth: 1, AXIS: 0.90, SECTOR: 4, DETAIL: 3., ED+8: -1.25,
        })], [(dst, dy)])
    contraction = {LEFT_DX: 1, RIGHT_DX: -1, AP_DY: 0.50, BA_DY: -0.50, None: -0.024}
    clipvote(11, contraction, 0.048, SHORTEN, 0.19)

    head[0, [114, 117, 129, SHORTEN, REFVOTE, SHVOTE, INVOTE, ARVOTE]] = 1.
    head[1] = -head[0]
    bias[:] = (-0.078, 0.078)
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `ef`: balanced accuracy 0.667 (chance 0.500), accuracy 0.667
AUROC of your `reduced_ef` probability: 0.734 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
normal_ef        0.640                         142
reduced_ef       0.693                         158
Confusion matrix (rows: true class, columns: your prediction):
                   normal_ef    reduced_ef
normal_ef                 96            54
reduced_ef                46           104
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # Keep the paired-wall and phase-matching branches. Add a whole-cavity
    # branch in which apex position and tilt are clip-stable, but diameter
    # and length can change independently between frames. Its two tests are
    # change in D²L and replacement of ED blood by tissue inside the SAME
    # contour. Shift the symmetric decision margin slightly toward reduced EF.
    # These are handcrafted proxies, not a validated clinical EF measurement.
    D, H, FF = 384, 64, 1536
    w = {}

    def zeros(name, shape):
        w[name] = np.zeros(shape, dtype=np.float32)
        return w[name]

    pos = zeros("pos_spatial", (196, D))
    zeros("pos_temporal", (16, D))
    patch = zeros("patch_embed.weight", (D, 256))
    zeros("patch_embed.bias", (D,))
    for b in range(12):
        p = f"blocks.{b}."
        for a in ("attn_temporal.", "attn_spatial."):
            zeros(p+a+"qkv.weight", (3*D, D))
            zeros(p+a+"qkv.bias", (3*D,))
            zeros(p+a+"proj.weight", (D, D))
            zeros(p+a+"proj.bias", (D,))
        zeros(p+"fc1.weight", (FF, D))
        zeros(p+"fc1.bias", (FF,))
        zeros(p+"fc2.weight", (D, FF))
        zeros(p+"fc2.bias", (D,))
    head = zeros("heads.ef.weight", (2, D))
    bias = zeros("heads.ef.bias", (2,))

    one = {None: 1.}

    def form(*parts):
        d = {}
        for scale, v in parts:
            for i, x in v.items():
                d[i] = d.get(i, 0.) + scale*x
        return d

    def attention(b, axis, h, terms, values):
        p = f"blocks.{b}.attn_{axis}."
        m, a = w[p+"qkv.weight"], w[p+"qkv.bias"]
        proj = w[p+"proj.weight"]
        off = H*h

        def write(row, d, gain):
            for i, v in d.items():
                if i is None:
                    a[row] = gain*v
                else:
                    m[row, i] = gain*v

        for j, (q, k) in enumerate(terms):
            write(off+j, q, 8.)
            write(D+off+j, k, 1.)
        for j, (dst, d) in enumerate(values):
            write(2*D+off+j, d, 1.)
            proj[dst, off+j] = 1.

    used = [0]*12

    def neuron(b, d, dst, gain):
        j = used[b]
        used[b] += 1
        p = f"blocks.{b}."
        for i, v in d.items():
            if i is None:
                w[p+"fc1.bias"][j] = v
            else:
                w[p+"fc1.weight"][j, i] = v
        w[p+"fc2.weight"][dst, j] = gain
        return j

    def linear(b, d, dst):
        neuron(b, d, dst, 1.)
        neuron(b, form((-1, d)), dst, -1.)

    def hinge(b, d, dst, gain, k):
        neuron(b, form((k, d)), dst, gain/k)

    def ramp(b, d, dst, gain=1., k=18.):
        hinge(b, d, dst, gain, k)
        hinge(b, form((1, d), (-1, one)), dst, -gain, k)

    def absolute(b, d, dst, gain, k=100.):
        hinge(b, d, dst, gain, k)
        hinge(b, form((-1, d)), dst, gain, k)

    def square(b, d, dst, gain=1., k=0.16):
        c = gain/(math.sqrt(2/math.pi)*k*k)
        neuron(b, form((k, d)), dst, c)
        neuron(b, form((-k, d)), dst, c)

    def product(b, u, v, dst):
        square(b, form((1, u), (1, v)), dst, 0.25)
        square(b, form((1, u), (-1, v)), dst, -0.25)

    def clipvote(b, d, limit, dst, amplitude):
        for s in (-1, 1):
            ramp(b, form((s/limit, d)), dst, s*amplitude)

    def gaussian(q, c, c2, sigma):
        s = 1/sigma**2
        return [(q, {c: s}), (one, {c2: -0.5*s})]

    patch[0] = 1/256
    for n, start in ((4, 1), (2, 73)):
        k = 16//n
        for r in range(n):
            for c in range(n):
                patch[start+n*r+c].reshape(16, 16)[k*r:k*(r+1), k*c:k*(c+1)] = 1/(k*k)
    yy, xx = np.mgrid[:16, :16]
    u, v = (xx-7.5)/8, (yy-7.5)/8
    rad = np.sqrt(u*u+v*v)
    filters = (
        np.tanh(3*u), np.tanh(3*v), np.tanh(2*(u+v)), np.tanh(2*(u-v)),
        np.exp(-4*rad**2), np.exp(-18*(rad-0.72)**2),
        np.exp(-12*(v-0.55*u*u+0.18)**2), np.exp(-12*(u+0.55*v*v-0.18)**2),
        np.cos(2*math.pi*u), np.cos(2*math.pi*v),
        (-1.)**(xx//2+yy//2), (-1.)**(xx+yy),
    )
    for j, f in enumerate(filters, 17):
        f = f-f.mean()
        patch[j] = (2*f/np.abs(f).sum()).ravel()

    X, Y, X2, Y2, SECTOR, AXIS, FIELD, UPPER, LOWER = range(64, 73)
    APEX, BASE = 77, 78
    XY, POSEPR, GROUP, GROUP2, DIAM, RADPR = range(176, 182)
    KERN = 182
    PG, PG2, PPR, SPR, LOGV, ASPECT = range(231, 237)
    BUF = 240
    SIDE1, SIDE2, ENDS, INNER, SHFIT, LVG, QG, AG, QS = range(360, 369)
    TRACK, AR, VED, VES, AES, IED, IES, QED, LOSS, SHVOTE, INVOTE, ARVOTE = range(369, 381)

    for i in range(196):
        r, c = divmod(i, 14)
        y, x = (r+0.5)/14, (c+0.5)/14
        halfwidth = min(0.52, 0.055+0.94*y)
        side = np.clip((halfwidth-abs(x-0.5))/0.065, 0, 1)
        far = np.clip((1.04-math.hypot(x-0.5, y))/0.075, 0, 1)
        sector = float(side*far)
        cx = 0.50+0.085*y
        pos[i, 64:73] = [
            x, y, x*x, y*y, sector,
            -0.5*((x-cx)/0.135)**2-12*(1-sector),
            -0.5*((x-0.51)/0.235)**2-0.5*((y-0.48)/0.24)**2-15*(1-sector),
            -0.5*((y-0.385)/0.139)**2, -0.5*((y-0.54)/0.130)**2,
        ]
        pos[i, APEX] = -0.5*((y-0.265)/0.089)**2
        pos[i, BASE] = -0.5*((y-0.585)/0.088)**2

        group, rid = divmod(i, 7)
        kind, cid = divmod(group, 7)
        yc = (0.355, 0.490)[kind//2]
        xc = 0.365+0.058*cid
        tilt = (-0.115, 0.255)[kind % 2]
        radius = (0.047, 0.070, 0.094, 0.119, 0.146, 0.177, 0.212)[rid]
        pos[i, XY] = x*y
        pos[i, POSEPR] = -0.5*((xc-(0.495+0.10*yc))/0.102)**2
        pos[i, GROUP:RADPR+1] = (
            group, group*group, 7*radius, -0.30*(math.log(radius/0.121)/0.65)**2
        )
        for j, a in enumerate((0., -0.72, 0.72, -1.23, 1.23)):
            slope = tilt+0.145*a
            intercept = xc+a*radius-slope*yc
            px, py = 1/(0.031+0.095*radius)**2, 1/0.099**2
            z = KERN+5*j
            pos[i, z:z+5] = (
                px*intercept, py*yc-px*intercept*slope, -0.5*px,
                -0.5*(py+px*slope*slope), px*slope,
            )

    HI, LO, DETAIL, IMOTION, LOCAL, BLOOD, BT, XC, BMOTION = range(80, 89)
    MID, MIRROR, COST, GATE, BG, DBG, DIG, WIDTH, VOL = range(89, 98)
    LB, LI, RB, RI, XL, XR, SPAN, SPAN_U, SPAN_L = range(118, 127)
    LPR, RPR, NB = 130, 131, 132
    ED, ES, ED2, ES2 = 140, 152, 164, 165
    FX, FY, RX, RY, EDGE_ED = range(166, 171)
    LEFT_DX, RIGHT_DX, AP_DY, BA_DY, SHORTEN = range(171, 176)
    Z, COVER = 208, 213
    FIT, GROUPW, GROUPFIT, STABLE, CALIBER = range(218, 223)
    EDFIT, EDINNER, ESINNER, EDOUTER, GW_ED, GW_ES, REFILL, REFVOTE = range(223, 231)

    attention(0, "temporal", 0, [], [(32+j, {j: 1}) for j in range(29)])
    for h, (dst, beta) in enumerate(((HI, 9.), (LO, -11.))):
        attention(0, "spatial", h, [(one, {FIELD: 1, 32: beta})], [(dst, {32: 1})])
    for j in range(17, 29):
        absolute(0, {j: 1}, DETAIL, 1/12)
        absolute(0, {j: 1, j+32: -1}, IMOTION, 0.35/12)
    for j in range(1, 17):
        absolute(0, {j: 1, j+32: -1}, IMOTION, 0.65/16)

    terms = gaussian({X: 1}, X, X2, 0.135)+gaussian({Y: 1}, Y, Y2, 0.135)
    attention(1, "spatial", 0, terms+[(one, {SECTOR: 6})], [(LOCAL, {32: 1})])
    for j in range(1, 17):
        delta = {None: 0.078, HI: 0.155, LO: 0.27, LOCAL: 0.09, DETAIL: -0.14, j: -1}
        ramp(1, form((1/0.105, delta), (0.5, one)), BLOOD, 1/16, 14)

    attention(2, "temporal", 0, [], [(BT, {BLOOD: 1})])
    attention(2, "spatial", 0,
              gaussian({Y: 1}, Y, Y2, 0.09)+[(one, {AXIS: 1, BT: 5})],
              [(XC, {X: 1})])
    absolute(2, {BLOOD: 1, BT: -1}, BMOTION, 1., 65)

    # Spatial address gate: +7 at its own patch, <= -13 elsewhere.
    # Write one contrast sample per channel, then broadcast the full grid.
    def address(i):
        r, c = divmod(i, 14)
        x, y = (c+0.5)/14, (r+0.5)/14
        k = 20.*196
        return {None: 7.-k*(x*x+y*y), X: 2*k*x, Y: 2*k*y, X2: -k, Y2: -k}

    grid = [14*r+c for r in range(1, 13) for c in range(2, 12)]
    for j, i in enumerate(grid):
        g = address(i)
        neuron(2, form((1, g), (1, {BLOOD: 0.83, 0: -1.65, SECTOR: 0.65, None: -0.65})),
               BUF+j, 1/128)
        neuron(2, g, BUF+j, -1/128)

    for h, (qx, dst, sx) in enumerate((
            ({X: 0.5, XC: 0.5}, MID, 0.048), ({X: -1, XC: 2}, MIRROR, 0.070))):
        attention(3, "spatial", h, gaussian(qx, X, X2, sx)+gaussian({Y: 1}, Y, Y2, 0.052),
                  [(dst, {BT: 1})])
    for h, (off, occ, intensity) in enumerate(((-1/14, LB, LI), (1/14, RB, RI)), 2):
        attention(3, "spatial", h,
                  gaussian({X: 1, None: off}, X, X2, 0.026)+gaussian({Y: 1}, Y, Y2, 0.040),
                  [(occ, {BLOOD: 1}), (intensity, {0: 1})])
    for h in range(2):
        attention(3, "spatial", 4+h, [],
                  [(BUF+j, {BUF+j: 196*128}) for j in range(60*h, 60*h+60)])
    for s in (1, -1):
        ramp(3, {X: s/0.10, XC: -s/0.10, None: -0.155/0.10}, COST)
    ramp(3, {None: 0.64/0.54, MID: -1/0.54}, COST, 0.58)
    ramp(3, {None: 0.43/0.40, MIRROR: -1/0.40}, COST, 0.18)
    for off, dst in ((-0.112, LPR), (0.112, RPR)):
        square(3, {X: 1, XC: -1, None: -off}, dst, -0.5/0.073**2)

    # Evaluate closed, apex-tapered silhouettes on the broadcast image.
    # Independently normalized regions make contrast insensitive to area.
    # Use the last four tokens as masked duplicates to keep all shapes exact.
    gx = np.array([(i % 14+0.5)/14 for i in grid])
    gy = np.array([(i//14+0.5)/14 for i in grid])
    coverage = pos[grid, SECTOR].astype(np.float64)

    def norm(a):
        return a/max(float(a.sum()), 1e-16)

    for i in range(196):
        g, shape = divmod(min(i, 191), 12)
        ax = (0.383, 0.459, 0.535, 0.611)[g % 4]
        ay = (0.095, 0.195)[(g//4) % 2]
        tilt = (-0.065, 0.235)[g//8]
        diameter = (0.133, 0.198, 0.275, 0.362)[shape % 4]
        length = (0.335, 0.473, 0.622)[shape//4]
        s = (gy-ay)/length
        dx = gx-(ax+tilt*(gy-ay))
        rad = 0.5*diameter*np.sin(math.pi*(0.025+0.83*np.clip(s, 0, 1)))**0.63
        axial = np.exp(-0.5*((s-0.55)/0.255)**4)
        near = 0.029+0.024*diameter
        interior = norm(axial*np.exp(-0.5*(dx/(0.77*rad+0.009))**4))
        wall1 = norm(axial*np.exp(-0.5*((dx+1.09*rad)/near)**2))
        wall2 = norm(axial*np.exp(-0.5*((dx-1.09*rad)/near)**2))
        half1 = norm(interior/(1+np.exp(np.clip(dx/0.025, -45, 45))))
        half2 = norm(interior/(1+np.exp(np.clip(-dx/0.025, -45, 45))))
        tip = norm(np.exp(-0.5*((gy-ay+0.012)/0.035)**2-0.5*(dx/0.052)**2))
        mitral = norm(np.exp(-0.5*((s-1.01)*length/0.034)**2-0.5*(dx/(0.36*diameter))**2))
        kernels = (half1-wall1, half2-wall2, interior-0.53*tip-0.47*mitral, interior)
        gaddr = address(i)
        j0 = neuron(3, gaddr, SIDE1, -1.)
        for kernel, dst in zip(kernels, (SIDE1, SIDE2, ENDS, INNER)):
            d = dict(gaddr)
            d.update({BUF+j: v for j, v in enumerate(kernel) if abs(v) > 1e-8})
            neuron(3, d, dst, 1.)
            w["blocks.3.fc2.weight"][dst, j0] = -1.
        pos[i, PG:ASPECT+1] = (
            g, g*g,
            -0.5*((ax+0.22*tilt-0.527)/0.106)**2 - (70 if i >= 192 else 0),
            -0.24*(math.log(diameter/0.23)/0.55)**2
            -0.18*(math.log(length/0.48)/0.45)**2
            -4.5*(1-float((0.6*interior+0.2*wall1+0.2*wall2) @ coverage))
            -(70 if i >= 192 else 0),
            math.log(diameter**2*length/(0.23**2*0.48)),
            diameter/length,
        )

    transition = {RB: 3.6, LB: -3.6, LI: 4.5, RI: -4.5, 17: -2}
    for h, (s, dst) in enumerate(((1, XL), (-1, XR))):
        terms = gaussian({XC: 1, None: -s*0.112}, X, X2, 0.078)+gaussian({Y: 1}, Y, Y2, 0.057)
        terms += [(one, form((s, transition), (1, {SECTOR: 3, MID: 0.8})))]
        attention(4, "spatial", h, terms, [(dst, {X: 1})])
    hinge(4, {XR: 1, XL: -1}, SPAN, 3.5, 72)
    ramp(4, {SECTOR: 1, COST: -1}, GATE)
    linear(4, {SIDE1: 0.42, SIDE2: 0.42, ENDS: 0.16}, SHFIT)
    absolute(4, {SIDE1: 1, SIDE2: -1}, SHFIT, -0.20, 45.)

    for j in range(5):
        terms = [({KERN+5*j+k: 1}, {coord: 1})
                 for k, coord in enumerate((X, Y, X2, Y2, XY))]
        attention(5, "spatial", j, terms, [(Z+j, {BLOOD: 0.82, 0: -1.8}), (COVER+j, {SECTOR: 1})])
    inner, outer = {Z+1: 0.5, Z+2: 0.5}, {Z+3: 0.5, Z+4: 0.5}
    border = form((0.36, {Z: 1}), (0.64, inner), (-1, outer))
    linear(5, form((1, border), (1, {COVER+j: 0.30 for j in range(5)}), (-1.5, one)), FIT)
    absolute(5, {Z+1: 0.64, Z+2: -0.64, Z+3: -1., Z+4: 1.}, FIT, -0.235, 38)
    product(5, {BLOOD: 1}, {GATE: 1}, BG)
    product(5, {BMOTION: 1}, {GATE: 1}, DBG)
    product(5, {IMOTION: 1, HI: -0.08, LO: 0.08}, {GATE: 1}, DIG)
    attention(5, "spatial", 5, gaussian({PG: 1}, PG, PG2, 0.14)+[(one, {SHFIT: 13., SPR: 1})],
              [(LVG, {LOGV: 1}), (QG, {SHFIT: 1}), (AG, {ASPECT: 1})])

    attention(6, "temporal", 0, [], [(QS, {QG: 1})])
    attention(6, "spatial", 0, gaussian({Y: 1}, Y, Y2, 0.047), [(WIDTH, {BG: 3.5})])
    square(6, {WIDTH: 1}, VOL)
    for j, (dx, dy) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
        terms = gaussian({X: 1, None: dx/14}, X, X2, 0.038)+gaussian({Y: 1, None: dy/14}, Y, Y2, 0.038)
        attention(6, "spatial", j+1, terms, [(NB+j, {0: 1})])
    attention(6, "spatial", 5,
              gaussian({GROUP: 1}, GROUP, GROUP2, 0.145)+[(one, {FIT: 11., RADPR: 1.})],
              [(GROUPW, {DIAM: 1}), (GROUPFIT, {FIT: 1})])

    attention(7, "temporal", 0, [], [(STABLE, {GROUPFIT: 1})])
    for h, (prior, base, span) in enumerate(((UPPER, 98, SPAN_U), (LOWER, 102, SPAN_L))):
        attention(7, "spatial", h, [(one, {prior: 1})], [
            (base, {VOL: 1}), (base+1, {WIDTH: 1}), (base+2, {DBG: 3.5}),
            (base+3, {DIG: 3.5}), (span, {SPAN: 1}),
        ])
    attention(7, "spatial", 2, [(one, {STABLE: 8.5, POSEPR: 1.})], [(CALIBER, {GROUPW: 1})])
    attention(7, "spatial", 3, [(one, {QS: 9., PPR: 1.})], [(TRACK, {LVG: 1}), (AR, {AG: 1})])

    wall = {SPAN_U: 0.68, SPAN_L: 0.32}
    feats = [73, 74, 75, 76, NB, NB+1, NB+2, NB+3, BLOOD]
    precision = [54., 54., 54., 54., 38., 38., 38., 38., 3.5]
    for pair, a in enumerate((0.66, 1.)):
        volume, area = {98: a, 102: 1-a}, {99: a, 103: 1-a}
        size = form((0.58, volume), (0.32, area), (0.10, wall))
        for phase, beta in enumerate((78, -78)):
            h = 2*pair+phase
            dst = 106+2*h
            vals = [(dst, volume), (dst+1, area)]
            if pair == 0:
                template = (ED, ES)[phase]
                vals += [(template+j, {ch: 1}) for j, ch in enumerate(feats)]
                if phase == 0:
                    vals += [(EDGE_ED, transition), (EDFIT, {FIT: 1}), (EDINNER, inner), (EDOUTER, outer)]
                else:
                    vals.append((ESINNER, inner))
            attention(8, "temporal", h, [(one, form((beta, size)))], vals)
    wsz = form((0.66, wall), (0.34, {98: 0.66, 102: 0.34}))
    for h, beta in enumerate((65, -65), 4):
        attention(8, "temporal", h, [(one, form((beta, wsz)))], [(127+h-4, wall)])
    for template, energy in ((ED, ED2), (ES, ES2)):
        for j, p in enumerate(precision):
            square(8, {template+j: 1}, energy, p, k=0.10)

    for h, (q, k, k2, ox, oy) in enumerate(((ED, ES, ES2, FX, FY), (ES, ED, ED2, RX, RY))):
        terms = gaussian({X: 1}, X, X2, 0.066)+gaussian({Y: 1}, Y, Y2, 0.070)
        terms += [({q+j: 1}, {k+j: p}) for j, p in enumerate(precision)]
        terms += [(one, {k2: -0.5, SECTOR: 2.5})]
        attention(9, "spatial", h, terms, [(ox, {X: 1}), (oy, {Y: 1})])

    size = {CALIBER: 0.73, 98: 0.18, 102: 0.09}
    for h, (beta, dst) in enumerate(((52., GW_ED), (-52., GW_ES))):
        attention(9, "temporal", h, [(one, form((beta, size)))], [(dst, {CALIBER: 1})])
    attention(9, "spatial", 2, [(one, {EDFIT: 8., STABLE: 3., POSEPR: 1., RADPR: 1.})],
              [(REFILL, {EDINNER: 0.78, ESINNER: -1., EDOUTER: 0.22})])
    clipvote(9, {REFILL: 1}, 0.31, REFVOTE, 0.20)

    shapephase = {TRACK: 0.55, CALIBER: 0.37, 98: 0.31, 102: 0.15}
    for h, beta in enumerate((31., -31.), 2):
        vals = ([(VED, {TRACK: 1}), (IED, {INNER: 1}), (QED, {SHFIT: 1})] if h == 2
                else [(VES, {TRACK: 1}), (IES, {INNER: 1}), (AES, {AR: 1})])
        attention(9, "temporal", h, [(one, form((beta, shapephase)))], vals)
    attention(9, "spatial", 3, [(one, {QED: 11., QS: 6., SPR: 1., PPR: 1.})],
              [(LOSS, {IED: 1., IES: -1., QED: -0.23})])
    clipvote(9, {VED: 1, VES: -1, None: -0.46}, 0.58, SHVOTE, 0.225)
    clipvote(9, {LOSS: 1}, 0.26, INVOTE, 0.15)
    clipvote(9, {None: 0.457, AES: -1}, 0.21, ARVOTE, 0.075)

    def log_vote(ch, scale, vote):
        knots = (0, 0.035, 0.075, 0.15, 0.28, 0.50, 0.85, 1.35, 2.1, 3.4, 5.5, 9, 16)
        floor, prev = 0.075, 0.
        for l, r in zip(knots[:-1], knots[1:]):
            slope = math.log1p((r-l)/(floor+l))/(r-l)
            hinge(9, {ch: scale, None: -l}, 114, vote*(slope-prev), 180)
            prev = slope

    for pair, vote in enumerate((0.84, 0.16)):
        ed, es = 106+4*pair, 108+4*pair
        for off, ratio, weight in ((0, 0.632, 0.70), (1, 0.765, 0.48)):
            log_vote(ed+off, ratio, vote*weight)
            log_vote(es+off, 1., -vote*weight)
    log_vote(127, 0.842, 0.34)
    log_vote(128, 1., -0.34)
    log_vote(GW_ED, 0.853, 0.88)
    log_vote(GW_ES, 1., -0.88)
    clipvote(9, {None: 0.76, 128: -1}, 0.38, 129, 0.065)

    motion = {100: 0.66, 104: 0.34, 99: -0.20*0.66, 103: -0.20*0.34}
    attention(10, "temporal", 0, [], [(115, motion), (116, {101: 0.66, 105: 0.34})])
    clipvote(10, {115: 0.30, 116: 0.58}, 0.085, 117, 0.085)
    dx, dy = {FX: 0.5, RX: -0.5}, {FY: 0.5, RY: -0.5}
    for h, (prior, s, dst) in enumerate(((LPR, 1, LEFT_DX), (RPR, -1, RIGHT_DX))):
        attention(10, "spatial", h, [(one, {
            prior: 1, EDGE_ED: 0.34*s, SECTOR: 5, UPPER: 0.65, LOWER: 0.35, MID: 0.6,
        })], [(dst, dx)])
    for h, (depth, dst) in enumerate(((APEX, AP_DY), (BASE, BA_DY)), 2):
        attention(10, "spatial", h, [(one, {
            depth: 1, AXIS: 0.90, SECTOR: 4, DETAIL: 3., ED+8: -1.25,
        })], [(dst, dy)])
    contraction = {LEFT_DX: 1, RIGHT_DX: -1, AP_DY: 0.50, BA_DY: -0.50, None: -0.024}
    clipvote(11, contraction, 0.048, SHORTEN, 0.19)

    head[0, [114, 117, 129, SHORTEN, REFVOTE, SHVOTE, INVOTE, ARVOTE]] = 1.
    head[1] = -head[0]
    bias[:] = (-0.078, 0.078)
    return w
```

</details>
