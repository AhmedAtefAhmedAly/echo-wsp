# Programming · loop_fixed_ef · GPT-6.2-sol

|  |  |
|---|---|
| Experiment | loop_fixed_ef |
| Arm / run | sol_20261129T000720Z_d501c8 |
| Writer | GPT-6.2-sol |
| Task | ef |

## Test AUROC by round

The round marked * had the best validation AUROC.

| Test set | Round | AUROC |
|---|---|---|
| ef_echonet | 0 | 0.56 |
| ef_echonet | 1 * | 0.65 |
| ef_echonet | 2 | 0.65 |
| ef_echonet | 3 | 0.65 |
| ef_echonet | 4 | 0.65 |
| ef_echonet | 5 | 0.66 |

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
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build a deterministic, untrained LVEF heuristic for the specified TimeSformer.

    The weights compare end-systolic and end-diastolic dark-cavity area proxies
    in several apical-like windows. A self-similar cavity model gives the area
    ratio corresponding to 50% EF. The model does not identify the LV reliably
    across views, and its logits are not clinically validated or calibrated.
    """
    D, H, F = 384, 64, 1536
    w = {}

    def zeros(key, *shape):
        w[key] = np.zeros(shape, dtype=np.float32)
        return w[key]

    ps = zeros("pos_spatial", 196, D)
    pt = zeros("pos_temporal", 16, D)
    pe = zeros("patch_embed.weight", D, 256)
    zeros("patch_embed.bias", D)
    for block in range(12):
        p = f"blocks.{block}."
        for kind in ("temporal", "spatial"):
            a = p + f"attn_{kind}."
            zeros(a + "qkv.weight", 3 * D, D)
            zeros(a + "qkv.bias", 3 * D)
            zeros(a + "proj.weight", D, D)
            zeros(a + "proj.bias", D)
        zeros(p + "fc1.weight", F, D)
        zeros(p + "fc1.bias", F)
        zeros(p + "fc2.weight", D, F)
        zeros(p + "fc2.bias", D)
    head = zeros("heads.ef.weight", 2, D)
    zeros("heads.ef.bias", 2)

    # Each stage writes to fresh residual channels unless explicitly accumulating.
    I = 0
    QUAD, EDGE, RIDGE = range(1, 5), range(5, 9), range(9, 13)
    CENTER, ARC, TEX = 13, range(14, 18), range(18, 26)
    R, C, R2, C2, T, T2 = range(32, 38)
    UP, DOWN, LEFT, RIGHT = range(40, 44)
    BLOOD, STRUCT, SPECKLE, PAIR_V, PAIR_H = range(44, 49)
    BLOOD_MEAN, ADJACENT = 49, 50
    EDGE_MEAN = range(51, 55)
    AREA, AMP_B, AMP_E, WALL, MOTION = range(55, 60)
    SUPPORTED, WALL_MOTION = 60, 61
    PRIOR = range(64, 70)
    A, S, M = range(72, 78), range(78, 84), range(84, 90)
    ED, ES = range(90, 96), range(96, 102)
    AM, SM, MM = range(102, 108), range(108, 114), range(114, 120)
    OCC, CONTEXT, QUALITY = range(120, 126), range(126, 132), range(132, 138)
    DECISION = 138

    def scale(expr, factor):
        return {ch: v * factor for ch, v in expr.items()}

    def combine(a, b, factor=1.0):
        out = a.copy()
        for ch, v in b.items():
            out[ch] = out.get(ch, 0.0) + factor * v
        return out

    class MLP:
        def __init__(self, block):
            p = f"blocks.{block}."
            self.u = w[p + "fc1.weight"]
            self.b = w[p + "fc1.bias"]
            self.v = w[p + "fc2.weight"]
            self.out_bias = w[p + "fc2.bias"]
            self.j = 0

        def unit(self, out, expr, bias, gain):
            j = self.j
            self.j += 1
            for ch, v in expr.items():
                self.u[j, ch] = v
            self.b[j] = bias
            self.v[out, j] = gain

        def linear(self, out, expr, gain=1.0):
            # GELU(z) - GELU(-z) = z.
            self.unit(out, expr, 0.0, gain)
            self.unit(out, scale(expr, -1.0), 0.0, -gain)

        def absval(self, out, expr, gain=1.0, sharp=96.0):
            for sign in (1.0, -1.0):
                self.unit(out, scale(expr, sign * sharp), 0.0, gain / sharp)

        def ramp(self, out, expr, lo, hi, gain=1.0, sharp=192.0):
            # Smooth approximation to clip((z-lo)/(hi-lo), 0, 1).
            g = gain / (sharp * (hi - lo))
            self.unit(out, scale(expr, sharp), -sharp * lo, g)
            self.unit(out, scale(expr, sharp), -sharp * hi, -g)

        def product(self, out, a, b, gain=1.0):
            # The even part of GELU is locally quadratic. Subtract its
            # responses at k(a+b) and k(a-b) to approximate a*b.
            k = 0.25
            g = gain / (4.0 * np.sqrt(2.0 / np.pi) * k * k)
            for sign in (1.0, -1.0):
                expr = combine(a, b, sign)
                self.unit(out, scale(expr, k), 0.0, sign * g)
                self.unit(out, scale(expr, -k), 0.0, sign * g)

    class Attention:
        def __init__(self, block, kind):
            p = f"blocks.{block}.attn_{kind}."
            self.qkv = w[p + "qkv.weight"]
            self.bias = w[p + "qkv.bias"]
            self.proj = w[p + "proj.weight"]

        def gaussian(self, h, axes):
            # Logit = -sum((source - query - offset)^2/(2*sigma^2))
            # up to a query-only constant. sqrt(d_head) = 8.
            base = h * H
            j_const = base + len(axes)
            self.bias[j_const] = 8.0
            for j, (ch, ch2, offset, sigma) in enumerate(axes):
                inv_var = 1.0 / (sigma * sigma)
                self.qkv[base + j, ch] = 8.0 * inv_var
                self.bias[base + j] = 8.0 * inv_var * offset
                self.qkv[D + base + j, ch] = 1.0
                self.qkv[D + j_const, ch2] = -0.5 * inv_var

        def score(self, h, ch, gain=1.0):
            base = h * H
            self.bias[base] = 8.0
            self.qkv[D + base, ch] = gain

        def route(self, h, slot, src, dst, gain=1.0):
            j = h * H + slot
            self.qkv[2 * D + j, src] = 1.0
            self.proj[dst, j] += gain

    # Patch embedding: all contrast kernels have zero DC response.
    py, px = np.indices((16, 16), dtype=np.float64)
    y, x = (py - 7.5) / 7.5, (px - 7.5) / 7.5
    pe[I] = 1.0 / 256.0

    def put(ch, kernel):
        pe[ch] = kernel.reshape(256)

    def gaussian(z, sigma):
        return np.exp(-0.5 * (z / sigma) ** 2)

    def avg(kernel):
        return kernel / np.sum(kernel)

    tile_number = 0
    for r0 in (0, 8):
        for c0 in (0, 8):
            mask = (py >= r0) & (py < r0 + 8) & (px >= c0) & (px < c0 + 8)
            put(QUAD[tile_number], mask / 64.0)
            for j, cell in enumerate((1, 2)):
                checker = 2.0 * ((py // cell + px // cell) % 2.0) - 1.0
                put(TEX[2 * tile_number + j], mask * checker / 64.0)
            tile_number += 1

    diag = 1.0 / np.sqrt(2.0)
    for j, (n, t) in enumerate(
        ((y, x), (x, y), ((y + x) * diag, (y - x) * diag),
         ((y - x) * diag, (y + x) * diag))
    ):
        envelope = gaussian(t, 0.62)

        def stripe(offset, width):
            return avg(gaussian(n - offset, width) * envelope)

        put(EDGE[j], stripe(0.42, 0.24) - stripe(-0.42, 0.24))
        put(RIDGE[j], stripe(0.0, 0.19)
            - 0.5 * (stripe(-0.45, 0.22) + stripe(0.45, 0.22)))

    radius = np.sqrt(x * x + y * y)
    put(CENTER, avg(gaussian(radius - 0.72, 0.17)) - avg(gaussian(radius, 0.28)))

    for j, (n, t, bend) in enumerate(
        ((y, x, 0.75), (y, x, -0.75), (x, y, 0.75), (x, y, -0.75))
    ):
        env = gaussian(t, 0.61)
        curve = bend * (t * t - 0.24)

        def interface(centerline):
            return (avg(env * gaussian(n - centerline - 0.23, 0.19))
                    - avg(env * gaussian(n - centerline + 0.23, 0.19)))

        put(ARC[j], 0.5 * (interface(curve) - interface(0.0)))

    # Spatial coordinates and mirror-symmetric candidate chamber windows.
    pr, pc = np.indices((14, 14), dtype=np.float32)
    rr, cc = pr - 6.5, pc - 6.5
    for ch, grid in ((R, rr), (C, cc), (R2, rr * rr), (C2, cc * cc)):
        ps[:, ch] = grid.ravel()
    time = np.arange(16, dtype=np.float32) - 7.5
    pt[:, T], pt[:, T2] = time, time * time

    windows = (
        (4.55, 4.85, 3.00, 2.30), (4.55, 8.15, 3.00, 2.30),
        (6.05, 4.70, 3.30, 2.40), (6.05, 8.30, 3.30, 2.40),
        (5.25, 5.50, 3.65, 2.90), (5.25, 7.50, 3.65, 2.90),
    )
    for ch, (r0, c0, ry, rx) in zip(PRIOR, windows):
        rho2 = ((pr - r0) / ry) ** 2 + ((pc - c0) / rx) ** 2
        ps[:, ch] = (-0.60 * rho2 * rho2).ravel()

    # Block 0: compare nearby patches on opposite sides of two axes.
    a = Attention(0, "spatial")
    for h, (dr, dc, dst) in enumerate((
        (-1.35, 0.0, UP), (1.35, 0.0, DOWN),
        (0.0, -1.35, LEFT), (0.0, 1.35, RIGHT),
    )):
        a.gaussian(h, ((R, R2, dr, 0.72), (C, C2, dc, 0.72)))
        a.route(h, 0, I, dst)

    m = MLP(0)
    for ch in QUAD:
        # A dark-but-not-black band: rejects padding and bright tissue.
        m.ramp(BLOOD, {ch: 1.0}, 0.008, 0.035, 0.25, sharp=384.0)
        m.ramp(BLOOD, {ch: 1.0}, 0.155, 0.235, -0.25, sharp=384.0)
    m.unit(STRUCT, {CENTER: 96.0}, 0.0, 0.20 / 96.0)
    for family, gain in ((EDGE, 0.35), (RIDGE, 0.20), (ARC, 0.25)):
        for ch in family:
            m.absval(STRUCT, {ch: 1.0}, gain / len(family))
    for ch in TEX:
        m.absval(SPECKLE, {ch: 1.0}, 1.0 / len(TEX))
    for dst, a0, a1 in ((PAIR_V, UP, DOWN), (PAIR_H, LEFT, RIGHT)):
        # The weaker of two opposite-side brightness responses.
        m.linear(dst, {a0: 0.5, a1: 0.5})
        m.absval(dst, {a0: 1.0, a1: -1.0}, -0.5)

    # Block 1: temporal means, local wall-motion features, and light smoothing.
    a = Attention(1, "temporal")
    a.route(0, 0, BLOOD, BLOOD_MEAN)  # Zero Q and K give a uniform mean.
    for slot, (src, dst) in enumerate(zip(EDGE, EDGE_MEAN), start=1):
        a.route(0, slot, src, dst)
    for h, offset in ((1, -1.0), (2, 1.0)):
        a.gaussian(h, ((T, T2, offset, 0.48),))
        a.route(h, 0, BLOOD, ADJACENT, 0.06)

    m = MLP(1)
    m.linear(AREA, {BLOOD: 0.88, ADJACENT: 1.0})
    m.absval(AMP_B, {BLOOD: 1.0, BLOOD_MEAN: -1.0})
    for src, mean in zip(EDGE, EDGE_MEAN):
        m.absval(AMP_E, {src: 1.0, mean: -1.0}, 0.25)

    # Blocks 2–3: assess whether cavity-like patches have nearby wall
    # evidence. Keep this evidence separate from the actual area proxy.
    m = MLP(2)
    for ch in (PAIR_V, PAIR_H):
        m.ramp(WALL, {ch: 1.0, I: -1.0}, 0.025, 0.145, 0.325)
    m.ramp(WALL, {STRUCT: 1.0, SPECKLE: -0.65}, 0.013, 0.100, 0.35)
    m.ramp(MOTION, {AMP_B: 1.0}, 0.012, 0.190, 0.70)
    m.ramp(MOTION, {AMP_E: 1.0}, 0.007, 0.075, 0.30)

    m = MLP(3)
    m.product(SUPPORTED, {BLOOD: 1.0}, {WALL: 1.0})
    m.linear(WALL_MOTION, {MOTION: 0.25})
    m.product(WALL_MOTION, {MOTION: 1.0}, {WALL: 1.0}, 0.75)

    # Block 4: retain one area time series per window, rather than mixing
    # all dark regions into a single area before estimating cardiac phase.
    a = Attention(4, "spatial")
    for h in range(6):
        a.score(h, PRIOR[h])
        a.route(h, 0, AREA, A[h])
        a.route(h, 1, SUPPORTED, S[h])
        a.route(h, 2, WALL_MOTION, M[h])

    # Blocks 5–6: larger and smaller observed cavity phases, independent
    # of start phase. These are soft extrema, not interpolated volumes.
    for block, start in ((5, 0), (6, 3)):
        a = Attention(block, "temporal")
        for j in range(3):
            i = start + j
            a.score(2 * j, A[i], 64.0)
            a.route(2 * j, 0, A[i], ED[i])
            a.score(2 * j + 1, A[i], -64.0)
            a.route(2 * j + 1, 0, A[i], ES[i])

    # Blocks 7–8: suppress windows with too little cavity, nearly uniform
    # darkness, or weak wall context. Motion affects weight, not class sign.
    a = Attention(7, "temporal")
    m = MLP(7)
    for i in range(6):
        a.route(0, 3 * i, A[i], AM[i])
        a.route(0, 3 * i + 1, S[i], SM[i])
        a.route(0, 3 * i + 2, M[i], MM[i])
        m.ramp(OCC[i], {AM[i]: 1.0}, 0.055, 0.235)
        m.ramp(OCC[i], {AM[i]: 1.0}, 0.620, 0.900, -1.0)
        m.ramp(CONTEXT[i], {SM[i]: 1.0}, 0.012, 0.110, 0.88)
        m.ramp(CONTEXT[i], {MM[i]: 1.0}, 0.025, 0.145, 0.12)
    m = MLP(8)
    for i in range(6):
        m.product(QUALITY[i], {OCC[i]: 1.0}, {CONTEXT[i]: 1.0})

    # Block 9: under V proportional to A^(3/2), EF >= 0.50 iff
    # A_ES <= 2^(-2/3) * A_ED. Blocks 10–11 are residual identities.
    m = MLP(9)
    area_ratio_at_50 = 2.0 ** (-2.0 / 3.0)
    for i in range(6):
        margin = {ED[i]: area_ratio_at_50, ES[i]: -1.0}
        m.product(DECISION, {QUALITY[i]: 1.0}, margin, 1.0 / 6.0)

    # Equal row norms and zero biases: weak evidence gives near-tied logits.
    # A near tie is not an abstention or a calibrated probability.
    head[0, DECISION] = 8.0   # normal_ef: smaller ES cavity relative to ED
    head[1, DECISION] = -8.0  # reduced_ef: larger ES cavity relative to ED
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `ef`: balanced accuracy 0.530 (chance 0.500), accuracy 0.530
AUROC of your `reduced_ef` probability: 0.574 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
normal_ef        0.087                          17
reduced_ef       0.973                         283
Confusion matrix (rows: true class, columns: your prediction):
                   normal_ef    reduced_ef
normal_ef                 13           137
reduced_ef                 4           146
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build a deterministic, untrained LVEF heuristic for the specified TimeSformer.

    The weights compare end-systolic and end-diastolic dark-cavity area proxies
    in several apical-like windows. A self-similar cavity model gives the area
    ratio corresponding to 50% EF. The model does not identify the LV reliably
    across views, and its logits are not clinically validated or calibrated.
    """
    D, H, F = 384, 64, 1536
    w = {}

    def zeros(key, *shape):
        w[key] = np.zeros(shape, dtype=np.float32)
        return w[key]

    ps = zeros("pos_spatial", 196, D)
    pt = zeros("pos_temporal", 16, D)
    pe = zeros("patch_embed.weight", D, 256)
    zeros("patch_embed.bias", D)
    for block in range(12):
        p = f"blocks.{block}."
        for kind in ("temporal", "spatial"):
            a = p + f"attn_{kind}."
            zeros(a + "qkv.weight", 3 * D, D)
            zeros(a + "qkv.bias", 3 * D)
            zeros(a + "proj.weight", D, D)
            zeros(a + "proj.bias", D)
        zeros(p + "fc1.weight", F, D)
        zeros(p + "fc1.bias", F)
        zeros(p + "fc2.weight", D, F)
        zeros(p + "fc2.bias", D)
    head = zeros("heads.ef.weight", 2, D)
    zeros("heads.ef.bias", 2)

    # Each stage writes to fresh residual channels unless explicitly accumulating.
    I = 0
    QUAD, EDGE, RIDGE = range(1, 5), range(5, 9), range(9, 13)
    CENTER, ARC, TEX = 13, range(14, 18), range(18, 26)
    R, C, R2, C2, T, T2 = range(32, 38)
    UP, DOWN, LEFT, RIGHT = range(40, 44)
    BLOOD, STRUCT, SPECKLE, PAIR_V, PAIR_H = range(44, 49)
    BLOOD_MEAN, ADJACENT = 49, 50
    EDGE_MEAN = range(51, 55)
    AREA, AMP_B, AMP_E, WALL, MOTION = range(55, 60)
    SUPPORTED, WALL_MOTION = 60, 61
    PRIOR = range(64, 70)
    A, S, M = range(72, 78), range(78, 84), range(84, 90)
    ED, ES = range(90, 96), range(96, 102)
    AM, SM, MM = range(102, 108), range(108, 114), range(114, 120)
    OCC, CONTEXT, QUALITY = range(120, 126), range(126, 132), range(132, 138)
    DECISION = 138

    def scale(expr, factor):
        return {ch: v * factor for ch, v in expr.items()}

    def combine(a, b, factor=1.0):
        out = a.copy()
        for ch, v in b.items():
            out[ch] = out.get(ch, 0.0) + factor * v
        return out

    class MLP:
        def __init__(self, block):
            p = f"blocks.{block}."
            self.u = w[p + "fc1.weight"]
            self.b = w[p + "fc1.bias"]
            self.v = w[p + "fc2.weight"]
            self.out_bias = w[p + "fc2.bias"]
            self.j = 0

        def unit(self, out, expr, bias, gain):
            j = self.j
            self.j += 1
            for ch, v in expr.items():
                self.u[j, ch] = v
            self.b[j] = bias
            self.v[out, j] = gain

        def linear(self, out, expr, gain=1.0):
            # GELU(z) - GELU(-z) = z.
            self.unit(out, expr, 0.0, gain)
            self.unit(out, scale(expr, -1.0), 0.0, -gain)

        def absval(self, out, expr, gain=1.0, sharp=96.0):
            for sign in (1.0, -1.0):
                self.unit(out, scale(expr, sign * sharp), 0.0, gain / sharp)

        def ramp(self, out, expr, lo, hi, gain=1.0, sharp=192.0):
            # Smooth approximation to clip((z-lo)/(hi-lo), 0, 1).
            g = gain / (sharp * (hi - lo))
            self.unit(out, scale(expr, sharp), -sharp * lo, g)
            self.unit(out, scale(expr, sharp), -sharp * hi, -g)

        def product(self, out, a, b, gain=1.0):
            # The even part of GELU is locally quadratic. Subtract its
            # responses at k(a+b) and k(a-b) to approximate a*b.
            k = 0.25
            g = gain / (4.0 * np.sqrt(2.0 / np.pi) * k * k)
            for sign in (1.0, -1.0):
                expr = combine(a, b, sign)
                self.unit(out, scale(expr, k), 0.0, sign * g)
                self.unit(out, scale(expr, -k), 0.0, sign * g)

    class Attention:
        def __init__(self, block, kind):
            p = f"blocks.{block}.attn_{kind}."
            self.qkv = w[p + "qkv.weight"]
            self.bias = w[p + "qkv.bias"]
            self.proj = w[p + "proj.weight"]

        def gaussian(self, h, axes):
            # Logit = -sum((source - query - offset)^2/(2*sigma^2))
            # up to a query-only constant. sqrt(d_head) = 8.
            base = h * H
            j_const = base + len(axes)
            self.bias[j_const] = 8.0
            for j, (ch, ch2, offset, sigma) in enumerate(axes):
                inv_var = 1.0 / (sigma * sigma)
                self.qkv[base + j, ch] = 8.0 * inv_var
                self.bias[base + j] = 8.0 * inv_var * offset
                self.qkv[D + base + j, ch] = 1.0
                self.qkv[D + j_const, ch2] = -0.5 * inv_var

        def score(self, h, ch, gain=1.0):
            base = h * H
            self.bias[base] = 8.0
            self.qkv[D + base, ch] = gain

        def route(self, h, slot, src, dst, gain=1.0):
            j = h * H + slot
            self.qkv[2 * D + j, src] = 1.0
            self.proj[dst, j] += gain

    # Patch embedding: all contrast kernels have zero DC response.
    py, px = np.indices((16, 16), dtype=np.float64)
    y, x = (py - 7.5) / 7.5, (px - 7.5) / 7.5
    pe[I] = 1.0 / 256.0

    def put(ch, kernel):
        pe[ch] = kernel.reshape(256)

    def gaussian(z, sigma):
        return np.exp(-0.5 * (z / sigma) ** 2)

    def avg(kernel):
        return kernel / np.sum(kernel)

    tile_number = 0
    for r0 in (0, 8):
        for c0 in (0, 8):
            mask = (py >= r0) & (py < r0 + 8) & (px >= c0) & (px < c0 + 8)
            put(QUAD[tile_number], mask / 64.0)
            for j, cell in enumerate((1, 2)):
                checker = 2.0 * ((py // cell + px // cell) % 2.0) - 1.0
                put(TEX[2 * tile_number + j], mask * checker / 64.0)
            tile_number += 1

    diag = 1.0 / np.sqrt(2.0)
    for j, (n, t) in enumerate(
        ((y, x), (x, y), ((y + x) * diag, (y - x) * diag),
         ((y - x) * diag, (y + x) * diag))
    ):
        envelope = gaussian(t, 0.62)

        def stripe(offset, width):
            return avg(gaussian(n - offset, width) * envelope)

        put(EDGE[j], stripe(0.42, 0.24) - stripe(-0.42, 0.24))
        put(RIDGE[j], stripe(0.0, 0.19)
            - 0.5 * (stripe(-0.45, 0.22) + stripe(0.45, 0.22)))

    radius = np.sqrt(x * x + y * y)
    put(CENTER, avg(gaussian(radius - 0.72, 0.17)) - avg(gaussian(radius, 0.28)))

    for j, (n, t, bend) in enumerate(
        ((y, x, 0.75), (y, x, -0.75), (x, y, 0.75), (x, y, -0.75))
    ):
        env = gaussian(t, 0.61)
        curve = bend * (t * t - 0.24)

        def interface(centerline):
            return (avg(env * gaussian(n - centerline - 0.23, 0.19))
                    - avg(env * gaussian(n - centerline + 0.23, 0.19)))

        put(ARC[j], 0.5 * (interface(curve) - interface(0.0)))

    # Spatial coordinates and mirror-symmetric candidate chamber windows.
    pr, pc = np.indices((14, 14), dtype=np.float32)
    rr, cc = pr - 6.5, pc - 6.5
    for ch, grid in ((R, rr), (C, cc), (R2, rr * rr), (C2, cc * cc)):
        ps[:, ch] = grid.ravel()
    time = np.arange(16, dtype=np.float32) - 7.5
    pt[:, T], pt[:, T2] = time, time * time

    windows = (
        (4.55, 4.85, 3.00, 2.30), (4.55, 8.15, 3.00, 2.30),
        (6.05, 4.70, 3.30, 2.40), (6.05, 8.30, 3.30, 2.40),
        (5.25, 5.50, 3.65, 2.90), (5.25, 7.50, 3.65, 2.90),
    )
    for ch, (r0, c0, ry, rx) in zip(PRIOR, windows):
        rho2 = ((pr - r0) / ry) ** 2 + ((pc - c0) / rx) ** 2
        ps[:, ch] = (-0.60 * rho2 * rho2).ravel()

    # Block 0: compare nearby patches on opposite sides of two axes.
    a = Attention(0, "spatial")
    for h, (dr, dc, dst) in enumerate((
        (-1.35, 0.0, UP), (1.35, 0.0, DOWN),
        (0.0, -1.35, LEFT), (0.0, 1.35, RIGHT),
    )):
        a.gaussian(h, ((R, R2, dr, 0.72), (C, C2, dc, 0.72)))
        a.route(h, 0, I, dst)

    m = MLP(0)
    for ch in QUAD:
        # A dark-but-not-black band: rejects padding and bright tissue.
        m.ramp(BLOOD, {ch: 1.0}, 0.008, 0.035, 0.25, sharp=384.0)
        m.ramp(BLOOD, {ch: 1.0}, 0.155, 0.235, -0.25, sharp=384.0)
    m.unit(STRUCT, {CENTER: 96.0}, 0.0, 0.20 / 96.0)
    for family, gain in ((EDGE, 0.35), (RIDGE, 0.20), (ARC, 0.25)):
        for ch in family:
            m.absval(STRUCT, {ch: 1.0}, gain / len(family))
    for ch in TEX:
        m.absval(SPECKLE, {ch: 1.0}, 1.0 / len(TEX))
    for dst, a0, a1 in ((PAIR_V, UP, DOWN), (PAIR_H, LEFT, RIGHT)):
        # The weaker of two opposite-side brightness responses.
        m.linear(dst, {a0: 0.5, a1: 0.5})
        m.absval(dst, {a0: 1.0, a1: -1.0}, -0.5)

    # Block 1: temporal means, local wall-motion features, and light smoothing.
    a = Attention(1, "temporal")
    a.route(0, 0, BLOOD, BLOOD_MEAN)  # Zero Q and K give a uniform mean.
    for slot, (src, dst) in enumerate(zip(EDGE, EDGE_MEAN), start=1):
        a.route(0, slot, src, dst)
    for h, offset in ((1, -1.0), (2, 1.0)):
        a.gaussian(h, ((T, T2, offset, 0.48),))
        a.route(h, 0, BLOOD, ADJACENT, 0.06)

    m = MLP(1)
    m.linear(AREA, {BLOOD: 0.88, ADJACENT: 1.0})
    m.absval(AMP_B, {BLOOD: 1.0, BLOOD_MEAN: -1.0})
    for src, mean in zip(EDGE, EDGE_MEAN):
        m.absval(AMP_E, {src: 1.0, mean: -1.0}, 0.25)

    # Blocks 2–3: assess whether cavity-like patches have nearby wall
    # evidence. Keep this evidence separate from the actual area proxy.
    m = MLP(2)
    for ch in (PAIR_V, PAIR_H):
        m.ramp(WALL, {ch: 1.0, I: -1.0}, 0.025, 0.145, 0.325)
    m.ramp(WALL, {STRUCT: 1.0, SPECKLE: -0.65}, 0.013, 0.100, 0.35)
    m.ramp(MOTION, {AMP_B: 1.0}, 0.012, 0.190, 0.70)
    m.ramp(MOTION, {AMP_E: 1.0}, 0.007, 0.075, 0.30)

    m = MLP(3)
    m.product(SUPPORTED, {BLOOD: 1.0}, {WALL: 1.0})
    m.linear(WALL_MOTION, {MOTION: 0.25})
    m.product(WALL_MOTION, {MOTION: 1.0}, {WALL: 1.0}, 0.75)

    # Block 4: retain one area time series per window, rather than mixing
    # all dark regions into a single area before estimating cardiac phase.
    a = Attention(4, "spatial")
    for h in range(6):
        a.score(h, PRIOR[h])
        a.route(h, 0, AREA, A[h])
        a.route(h, 1, SUPPORTED, S[h])
        a.route(h, 2, WALL_MOTION, M[h])

    # Blocks 5–6: larger and smaller observed cavity phases, independent
    # of start phase. These are soft extrema, not interpolated volumes.
    for block, start in ((5, 0), (6, 3)):
        a = Attention(block, "temporal")
        for j in range(3):
            i = start + j
            a.score(2 * j, A[i], 64.0)
            a.route(2 * j, 0, A[i], ED[i])
            a.score(2 * j + 1, A[i], -64.0)
            a.route(2 * j + 1, 0, A[i], ES[i])

    # Blocks 7–8: suppress windows with too little cavity, nearly uniform
    # darkness, or weak wall context. Motion affects weight, not class sign.
    a = Attention(7, "temporal")
    m = MLP(7)
    for i in range(6):
        a.route(0, 3 * i, A[i], AM[i])
        a.route(0, 3 * i + 1, S[i], SM[i])
        a.route(0, 3 * i + 2, M[i], MM[i])
        m.ramp(OCC[i], {AM[i]: 1.0}, 0.055, 0.235)
        m.ramp(OCC[i], {AM[i]: 1.0}, 0.620, 0.900, -1.0)
        m.ramp(CONTEXT[i], {SM[i]: 1.0}, 0.012, 0.110, 0.88)
        m.ramp(CONTEXT[i], {MM[i]: 1.0}, 0.025, 0.145, 0.12)
    m = MLP(8)
    for i in range(6):
        m.product(QUALITY[i], {OCC[i]: 1.0}, {CONTEXT[i]: 1.0})

    # Block 9: under V proportional to A^(3/2), EF >= 0.50 iff
    # A_ES <= 2^(-2/3) * A_ED. Blocks 10–11 are residual identities.
    m = MLP(9)
    area_ratio_at_50 = 2.0 ** (-2.0 / 3.0)
    for i in range(6):
        margin = {ED[i]: area_ratio_at_50, ES[i]: -1.0}
        m.product(DECISION, {QUALITY[i]: 1.0}, margin, 1.0 / 6.0)

    # Equal row norms and zero biases: weak evidence gives near-tied logits.
    # A near tie is not an abstention or a calibrated probability.
    head[0, DECISION] = 8.0   # normal_ef: smaller ES cavity relative to ED
    head[1, DECISION] = -8.0  # reduced_ef: larger ES cavity relative to ED
    return w
```

</details>

## Round 1

<details><summary>Prompt</summary>

Results of round 0 (you have 5 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `ef`: balanced accuracy 0.530 (chance 0.500), accuracy 0.530
AUROC of your `reduced_ef` probability: 0.574 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
normal_ef        0.087                          17
reduced_ef       0.973                         283
Confusion matrix (rows: true class, columns: your prediction):
                   normal_ef    reduced_ef
normal_ef                 13           137
reduced_ef                 4           146

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build the specified TimeSformer with deterministic float32 weights.

    Round 0 favored reduced_ef because it applied a geometric cavity-area
    threshold directly to a dark-pixel proxy. This revision models static dark
    tissue and incomplete capture of the cardiac cycle as attenuating the
    observed excursion. It also normalizes the margin by supported cavity
    mass, so clips with larger or darker windows do not automatically produce
    larger logits. These are heuristic weights, not a clinically validated
    classifier or a source of calibrated probabilities.
    """
    D, DH, FF = 384, 64, 1536
    weights = {}

    def zeros(key, *shape):
        weights[key] = np.zeros(shape, dtype=np.float32)
        return weights[key]

    ps = zeros("pos_spatial", 196, D)
    pt = zeros("pos_temporal", 16, D)
    pe = zeros("patch_embed.weight", D, 256)
    zeros("patch_embed.bias", D)
    for block in range(12):
        prefix = f"blocks.{block}."
        for kind in ("temporal", "spatial"):
            p = prefix + f"attn_{kind}."
            zeros(p + "qkv.weight", 3 * D, D)
            zeros(p + "qkv.bias", 3 * D)
            zeros(p + "proj.weight", D, D)
            zeros(p + "proj.bias", D)
        zeros(prefix + "fc1.weight", FF, D)
        zeros(prefix + "fc1.bias", FF)
        zeros(prefix + "fc2.weight", D, FF)
        zeros(prefix + "fc2.bias", D)
    head = zeros("heads.ef.weight", 2, D)
    zeros("heads.ef.bias", 2)

    I = 0
    QUAD, EDGE, RIDGE = range(1, 5), range(5, 9), range(9, 13)
    CENTER, ARC, TEX = 13, range(14, 18), range(18, 26)
    R, C, R2, C2, T, T2 = range(32, 38)
    UP, DOWN, LEFT, RIGHT = range(40, 44)
    BLOOD, STRUCT, SPECKLE, PAIR_V, PAIR_H = range(44, 49)
    BLOOD_MEAN, ADJACENT = 49, 50
    EDGE_MEAN = range(51, 55)
    AREA, AMP_B, AMP_E, WALL, MOTION = range(55, 60)
    SUPPORTED, WALL_MOTION = 60, 61
    PRIOR = range(64, 70)
    A, S, M = range(72, 78), range(78, 84), range(84, 90)
    ED, ES = range(90, 96), range(96, 102)
    AM, SM, MM = range(102, 108), range(108, 114), range(114, 120)
    OCC, CONTEXT, QUALITY = range(120, 126), range(126, 132), range(132, 138)
    MARGIN, MASS, INV_MASS, SCORE = range(138, 142)

    def scale(expr, factor):
        return {ch: value * factor for ch, value in expr.items()}

    def combine(a, b, factor=1.0):
        result = a.copy()
        for ch, value in b.items():
            result[ch] = result.get(ch, 0.0) + factor * value
        return result

    class MLP:
        def __init__(self, block):
            p = f"blocks.{block}."
            self.u = weights[p + "fc1.weight"]
            self.b = weights[p + "fc1.bias"]
            self.v = weights[p + "fc2.weight"]
            self.out_bias = weights[p + "fc2.bias"]
            self.j = 0

        def unit(self, out, expr, bias, gain):
            j = self.j
            self.j += 1
            for ch, value in expr.items():
                self.u[j, ch] = value
            self.b[j] = bias
            self.v[out, j] = gain

        def linear(self, out, expr, gain=1.0):
            # GELU(z) - GELU(-z) = z.
            self.unit(out, expr, 0.0, gain)
            self.unit(out, scale(expr, -1.0), 0.0, -gain)

        def absval(self, out, expr, gain=1.0, sharp=96.0):
            for sign in (1.0, -1.0):
                self.unit(out, scale(expr, sign * sharp), 0.0, gain / sharp)

        def ramp(self, out, expr, lo, hi, gain=1.0, sharp=192.0):
            g = gain / (sharp * (hi - lo))
            self.unit(out, scale(expr, sharp), -sharp * lo, g)
            self.unit(out, scale(expr, sharp), -sharp * hi, -g)

        def product(self, out, a, b, gain=1.0):
            # The even part of GELU is quadratic near zero. Use the
            # difference of its responses at k(a+b) and k(a-b).
            k = 0.25
            g = gain / (4.0 * np.sqrt(2.0 / np.pi) * k * k)
            for sign in (1.0, -1.0):
                expr = combine(a, b, sign)
                self.unit(out, scale(expr, k), 0.0, sign * g)
                self.unit(out, scale(expr, -k), 0.0, sign * g)

    class Attention:
        def __init__(self, block, kind):
            p = f"blocks.{block}.attn_{kind}."
            self.qkv = weights[p + "qkv.weight"]
            self.bias = weights[p + "qkv.bias"]
            self.proj = weights[p + "proj.weight"]

        def gaussian(self, h, axes):
            # Logit = -sum((source-query-offset)^2/(2*sigma^2)),
            # up to a query-only constant. sqrt(DH) = 8.
            base = h * DH
            const = base + len(axes)
            self.bias[const] = 8.0
            for j, (ch, square, offset, sigma) in enumerate(axes):
                inv_var = 1.0 / (sigma * sigma)
                self.qkv[base + j, ch] = 8.0 * inv_var
                self.bias[base + j] = 8.0 * inv_var * offset
                self.qkv[D + base + j, ch] = 1.0
                self.qkv[D + const, square] = -0.5 * inv_var

        def score(self, h, ch, gain=1.0):
            base = h * DH
            self.bias[base] = 8.0
            self.qkv[D + base, ch] = gain

        def route(self, h, slot, src, dst, gain=1.0):
            j = h * DH + slot
            self.qkv[2 * D + j, src] = 1.0
            self.proj[dst, j] += gain

    # Patch filters: intensity and subpatch occupancy, oriented edges and
    # ridges, bright-surround/dark-center contrast, curved edges, and speckle.
    py, px = np.indices((16, 16), dtype=np.float64)
    y, x = (py - 7.5) / 7.5, (px - 7.5) / 7.5
    pe[I] = 1.0 / 256.0

    def put(ch, kernel):
        pe[ch] = kernel.reshape(256)

    def gaussian(z, sigma):
        return np.exp(-0.5 * (z / sigma) ** 2)

    def avg(kernel):
        return kernel / np.sum(kernel)

    for j, (r0, c0) in enumerate(((0, 0), (0, 8), (8, 0), (8, 8))):
        mask = (py >= r0) & (py < r0 + 8) & (px >= c0) & (px < c0 + 8)
        put(QUAD[j], mask / 64.0)
        for k, cell in enumerate((1, 2)):
            checker = 2.0 * ((py // cell + px // cell) % 2.0) - 1.0
            put(TEX[2 * j + k], mask * checker / 64.0)

    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    d1, d2 = (y + x) * inv_sqrt2, (y - x) * inv_sqrt2
    for j, (n, t) in enumerate(((y, x), (x, y), (d1, d2), (d2, d1))):
        envelope = gaussian(t, 0.62)

        def stripe(offset, width):
            return avg(gaussian(n - offset, width) * envelope)

        put(EDGE[j], stripe(0.42, 0.24) - stripe(-0.42, 0.24))
        put(RIDGE[j], stripe(0.0, 0.19)
            - 0.5 * (stripe(-0.45, 0.22) + stripe(0.45, 0.22)))

    radius = np.sqrt(x * x + y * y)
    put(CENTER, avg(gaussian(radius - 0.72, 0.17))
        - avg(gaussian(radius, 0.28)))

    for j, (n, t, bend) in enumerate(
        ((y, x, 0.75), (y, x, -0.75), (x, y, 0.75), (x, y, -0.75))
    ):
        envelope = gaussian(t, 0.61)
        curve = bend * (t * t - 0.24)

        def interface(centerline):
            return (avg(envelope * gaussian(n - centerline - 0.23, 0.19))
                    - avg(envelope * gaussian(n - centerline + 0.23, 0.19)))

        put(ARC[j], 0.5 * (interface(curve) - interface(0.0)))

    pr, pc = np.indices((14, 14), dtype=np.float32)
    rr, cc = pr - 6.5, pc - 6.5
    for ch, grid in ((R, rr), (C, cc), (R2, rr * rr), (C2, cc * cc)):
        ps[:, ch] = grid.ravel()
    time = np.arange(16, dtype=np.float32) - 7.5
    pt[:, T], pt[:, T2] = time, time * time

    # Mirrored candidate windows avoid assuming a fixed display orientation.
    windows = (
        (4.55, 4.85, 3.00, 2.30), (4.55, 8.15, 3.00, 2.30),
        (6.05, 4.70, 3.30, 2.40), (6.05, 8.30, 3.30, 2.40),
        (5.25, 5.50, 3.65, 2.90), (5.25, 7.50, 3.65, 2.90),
    )
    for ch, (r0, c0, ry, rx) in zip(PRIOR, windows):
        rho2 = ((pr - r0) / ry) ** 2 + ((pc - c0) / rx) ** 2
        ps[:, ch] = (-0.60 * rho2 * rho2).ravel()

    # Block 0: compare brightness across each patch in two directions.
    a = Attention(0, "spatial")
    for h, (dr, dc, dst) in enumerate((
        (-1.35, 0.0, UP), (1.35, 0.0, DOWN),
        (0.0, -1.35, LEFT), (0.0, 1.35, RIGHT),
    )):
        a.gaussian(h, ((R, R2, dr, 0.72), (C, C2, dc, 0.72)))
        a.route(h, 0, I, dst)

    m = MLP(0)
    for ch in QUAD:
        # Dark blood contributes positively; black padding and bright tissue
        # fall outside the intended intensity band.
        m.ramp(BLOOD, {ch: 1.0}, 0.008, 0.035, 0.25, sharp=384.0)
        m.ramp(BLOOD, {ch: 1.0}, 0.155, 0.235, -0.25, sharp=384.0)
    m.unit(STRUCT, {CENTER: 96.0}, 0.0, 0.20 / 96.0)
    for family, gain in ((EDGE, 0.35), (RIDGE, 0.20), (ARC, 0.25)):
        for ch in family:
            m.absval(STRUCT, {ch: 1.0}, gain / len(family))
    for ch in TEX:
        m.absval(SPECKLE, {ch: 1.0}, 1.0 / len(TEX))
    for dst, a0, a1 in ((PAIR_V, UP, DOWN), (PAIR_H, LEFT, RIGHT)):
        m.linear(dst, {a0: 0.5, a1: 0.5})
        m.absval(dst, {a0: 1.0, a1: -1.0}, -0.5)

    # Block 1: temporal means and deviations, plus mild adjacent-frame
    # smoothing of the cavity trajectory.
    a = Attention(1, "temporal")
    a.route(0, 0, BLOOD, BLOOD_MEAN)
    for slot, (src, dst) in enumerate(zip(EDGE, EDGE_MEAN), start=1):
        a.route(0, slot, src, dst)
    for h, offset in ((1, -1.0), (2, 1.0)):
        a.gaussian(h, ((T, T2, offset, 0.48),))
        a.route(h, 0, BLOOD, ADJACENT, 0.06)

    m = MLP(1)
    m.linear(AREA, {BLOOD: 0.88, ADJACENT: 1.0})
    m.absval(AMP_B, {BLOOD: 1.0, BLOOD_MEAN: -1.0})
    for src, mean in zip(EDGE, EDGE_MEAN):
        m.absval(AMP_E, {src: 1.0, mean: -1.0}, 0.25)

    # Blocks 2–3: keep wall context separate from the area measurement.
    m = MLP(2)
    for ch in (PAIR_V, PAIR_H):
        m.ramp(WALL, {ch: 1.0, I: -1.0}, 0.025, 0.145, 0.325)
    m.ramp(WALL, {STRUCT: 1.0, SPECKLE: -0.65}, 0.013, 0.100, 0.35)
    m.ramp(MOTION, {AMP_B: 1.0}, 0.012, 0.190, 0.70)
    m.ramp(MOTION, {AMP_E: 1.0}, 0.007, 0.075, 0.30)

    m = MLP(3)
    m.product(SUPPORTED, {BLOOD: 1.0}, {WALL: 1.0})
    m.linear(WALL_MOTION, {MOTION: 0.25})
    m.product(WALL_MOTION, {MOTION: 1.0}, {WALL: 1.0}, 0.75)

    # Block 4: pool each window separately, preserving its time series.
    a = Attention(4, "spatial")
    for h in range(6):
        a.score(h, PRIOR[h])
        a.route(h, 0, AREA, A[h])
        a.route(h, 1, SUPPORTED, S[h])
        a.route(h, 2, WALL_MOTION, M[h])

    # Blocks 5–6: estimate the high- and low-area phases by soft extrema.
    for block, start in ((5, 0), (6, 3)):
        a = Attention(block, "temporal")
        for j in range(3):
            i = start + j
            a.score(2 * j, A[i], 64.0)
            a.route(2 * j, 0, A[i], ED[i])
            a.score(2 * j + 1, A[i], -64.0)
            a.route(2 * j + 1, 0, A[i], ES[i])

    # Blocks 7–8: downweight empty, uniformly dark, or poorly supported
    # windows. Motion is supporting evidence, not a separate class vote.
    a = Attention(7, "temporal")
    m = MLP(7)
    for i in range(6):
        a.route(0, 3 * i, A[i], AM[i])
        a.route(0, 3 * i + 1, S[i], SM[i])
        a.route(0, 3 * i + 2, M[i], MM[i])
        m.ramp(OCC[i], {AM[i]: 1.0}, 0.055, 0.235)
        m.ramp(OCC[i], {AM[i]: 1.0}, 0.620, 0.900, -1.0)
        m.ramp(CONTEXT[i], {SM[i]: 1.0}, 0.012, 0.110, 0.88)
        m.ramp(CONTEXT[i], {MM[i]: 1.0}, 0.025, 0.145, 0.12)
    m = MLP(8)
    for i in range(6):
        m.product(QUALITY[i], {OCC[i]: 1.0}, {CONTEXT[i]: 1.0})

    # Block 9: a self-similar LV at 50% EF has an area excursion of
    # 1 - 2^(-2/3). A broad dark-pixel window can include a substantial
    # static component. Assume half of its ED proxy is responsive and
    # sampling/soft pooling retains four fifths of that excursion.
    retention = 0.50 * 0.80
    threshold = retention * (1.0 - 2.0 ** (-2.0 / 3.0))
    m = MLP(9)
    for i in range(6):
        q = {QUALITY[i]: 1.0}
        m.product(MARGIN, q, {ED[i]: 1.0 - threshold, ES[i]: -1.0}, 1.0 / 6.0)
        m.product(MASS, q, {ED[i]: 1.0}, 1.0 / 6.0)

    # Blocks 10–11: normalize the signed margin without amplifying clips
    # with very little supported cavity. The reciprocal is tabulated
    # analytically, with no fitting, and implemented by GELU ramps.
    m = MLP(10)
    floor = 0.12
    nodes = (0.0, 0.02, 0.04, 0.07, 0.11, 0.17, 0.25, 0.36, 0.50, 0.70, 1.0)
    m.out_bias[INV_MASS] = 1.0
    for lo, hi in zip(nodes[:-1], nodes[1:]):
        delta = floor / (floor + hi) - floor / (floor + lo)
        m.ramp(INV_MASS, {MASS: 1.0}, lo, hi, delta, sharp=512.0)
    m = MLP(11)
    m.product(SCORE, {MARGIN: 1.0}, {INV_MASS: 1.0})

    # Equal row norms, no class-only offset. Larger fractional cavity
    # excursion raises the normal_ef logit and lowers reduced_ef.
    head[0, SCORE] = 32.0
    head[1, SCORE] = -32.0
    return weights
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `ef`: balanced accuracy 0.573 (chance 0.500), accuracy 0.573
AUROC of your `reduced_ef` probability: 0.642 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
normal_ef        0.773                         210
reduced_ef       0.373                          90
Confusion matrix (rows: true class, columns: your prediction):
                   normal_ef    reduced_ef
normal_ef                116            34
reduced_ef                94            56
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build the specified TimeSformer with deterministic float32 weights.

    Round 0 favored reduced_ef because it applied a geometric cavity-area
    threshold directly to a dark-pixel proxy. This revision models static dark
    tissue and incomplete capture of the cardiac cycle as attenuating the
    observed excursion. It also normalizes the margin by supported cavity
    mass, so clips with larger or darker windows do not automatically produce
    larger logits. These are heuristic weights, not a clinically validated
    classifier or a source of calibrated probabilities.
    """
    D, DH, FF = 384, 64, 1536
    weights = {}

    def zeros(key, *shape):
        weights[key] = np.zeros(shape, dtype=np.float32)
        return weights[key]

    ps = zeros("pos_spatial", 196, D)
    pt = zeros("pos_temporal", 16, D)
    pe = zeros("patch_embed.weight", D, 256)
    zeros("patch_embed.bias", D)
    for block in range(12):
        prefix = f"blocks.{block}."
        for kind in ("temporal", "spatial"):
            p = prefix + f"attn_{kind}."
            zeros(p + "qkv.weight", 3 * D, D)
            zeros(p + "qkv.bias", 3 * D)
            zeros(p + "proj.weight", D, D)
            zeros(p + "proj.bias", D)
        zeros(prefix + "fc1.weight", FF, D)
        zeros(prefix + "fc1.bias", FF)
        zeros(prefix + "fc2.weight", D, FF)
        zeros(prefix + "fc2.bias", D)
    head = zeros("heads.ef.weight", 2, D)
    zeros("heads.ef.bias", 2)

    I = 0
    QUAD, EDGE, RIDGE = range(1, 5), range(5, 9), range(9, 13)
    CENTER, ARC, TEX = 13, range(14, 18), range(18, 26)
    R, C, R2, C2, T, T2 = range(32, 38)
    UP, DOWN, LEFT, RIGHT = range(40, 44)
    BLOOD, STRUCT, SPECKLE, PAIR_V, PAIR_H = range(44, 49)
    BLOOD_MEAN, ADJACENT = 49, 50
    EDGE_MEAN = range(51, 55)
    AREA, AMP_B, AMP_E, WALL, MOTION = range(55, 60)
    SUPPORTED, WALL_MOTION = 60, 61
    PRIOR = range(64, 70)
    A, S, M = range(72, 78), range(78, 84), range(84, 90)
    ED, ES = range(90, 96), range(96, 102)
    AM, SM, MM = range(102, 108), range(108, 114), range(114, 120)
    OCC, CONTEXT, QUALITY = range(120, 126), range(126, 132), range(132, 138)
    MARGIN, MASS, INV_MASS, SCORE = range(138, 142)

    def scale(expr, factor):
        return {ch: value * factor for ch, value in expr.items()}

    def combine(a, b, factor=1.0):
        result = a.copy()
        for ch, value in b.items():
            result[ch] = result.get(ch, 0.0) + factor * value
        return result

    class MLP:
        def __init__(self, block):
            p = f"blocks.{block}."
            self.u = weights[p + "fc1.weight"]
            self.b = weights[p + "fc1.bias"]
            self.v = weights[p + "fc2.weight"]
            self.out_bias = weights[p + "fc2.bias"]
            self.j = 0

        def unit(self, out, expr, bias, gain):
            j = self.j
            self.j += 1
            for ch, value in expr.items():
                self.u[j, ch] = value
            self.b[j] = bias
            self.v[out, j] = gain

        def linear(self, out, expr, gain=1.0):
            # GELU(z) - GELU(-z) = z.
            self.unit(out, expr, 0.0, gain)
            self.unit(out, scale(expr, -1.0), 0.0, -gain)

        def absval(self, out, expr, gain=1.0, sharp=96.0):
            for sign in (1.0, -1.0):
                self.unit(out, scale(expr, sign * sharp), 0.0, gain / sharp)

        def ramp(self, out, expr, lo, hi, gain=1.0, sharp=192.0):
            g = gain / (sharp * (hi - lo))
            self.unit(out, scale(expr, sharp), -sharp * lo, g)
            self.unit(out, scale(expr, sharp), -sharp * hi, -g)

        def product(self, out, a, b, gain=1.0):
            # The even part of GELU is quadratic near zero. Use the
            # difference of its responses at k(a+b) and k(a-b).
            k = 0.25
            g = gain / (4.0 * np.sqrt(2.0 / np.pi) * k * k)
            for sign in (1.0, -1.0):
                expr = combine(a, b, sign)
                self.unit(out, scale(expr, k), 0.0, sign * g)
                self.unit(out, scale(expr, -k), 0.0, sign * g)

    class Attention:
        def __init__(self, block, kind):
            p = f"blocks.{block}.attn_{kind}."
            self.qkv = weights[p + "qkv.weight"]
            self.bias = weights[p + "qkv.bias"]
            self.proj = weights[p + "proj.weight"]

        def gaussian(self, h, axes):
            # Logit = -sum((source-query-offset)^2/(2*sigma^2)),
            # up to a query-only constant. sqrt(DH) = 8.
            base = h * DH
            const = base + len(axes)
            self.bias[const] = 8.0
            for j, (ch, square, offset, sigma) in enumerate(axes):
                inv_var = 1.0 / (sigma * sigma)
                self.qkv[base + j, ch] = 8.0 * inv_var
                self.bias[base + j] = 8.0 * inv_var * offset
                self.qkv[D + base + j, ch] = 1.0
                self.qkv[D + const, square] = -0.5 * inv_var

        def score(self, h, ch, gain=1.0):
            base = h * DH
            self.bias[base] = 8.0
            self.qkv[D + base, ch] = gain

        def route(self, h, slot, src, dst, gain=1.0):
            j = h * DH + slot
            self.qkv[2 * D + j, src] = 1.0
            self.proj[dst, j] += gain

    # Patch filters: intensity and subpatch occupancy, oriented edges and
    # ridges, bright-surround/dark-center contrast, curved edges, and speckle.
    py, px = np.indices((16, 16), dtype=np.float64)
    y, x = (py - 7.5) / 7.5, (px - 7.5) / 7.5
    pe[I] = 1.0 / 256.0

    def put(ch, kernel):
        pe[ch] = kernel.reshape(256)

    def gaussian(z, sigma):
        return np.exp(-0.5 * (z / sigma) ** 2)

    def avg(kernel):
        return kernel / np.sum(kernel)

    for j, (r0, c0) in enumerate(((0, 0), (0, 8), (8, 0), (8, 8))):
        mask = (py >= r0) & (py < r0 + 8) & (px >= c0) & (px < c0 + 8)
        put(QUAD[j], mask / 64.0)
        for k, cell in enumerate((1, 2)):
            checker = 2.0 * ((py // cell + px // cell) % 2.0) - 1.0
            put(TEX[2 * j + k], mask * checker / 64.0)

    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    d1, d2 = (y + x) * inv_sqrt2, (y - x) * inv_sqrt2
    for j, (n, t) in enumerate(((y, x), (x, y), (d1, d2), (d2, d1))):
        envelope = gaussian(t, 0.62)

        def stripe(offset, width):
            return avg(gaussian(n - offset, width) * envelope)

        put(EDGE[j], stripe(0.42, 0.24) - stripe(-0.42, 0.24))
        put(RIDGE[j], stripe(0.0, 0.19)
            - 0.5 * (stripe(-0.45, 0.22) + stripe(0.45, 0.22)))

    radius = np.sqrt(x * x + y * y)
    put(CENTER, avg(gaussian(radius - 0.72, 0.17))
        - avg(gaussian(radius, 0.28)))

    for j, (n, t, bend) in enumerate(
        ((y, x, 0.75), (y, x, -0.75), (x, y, 0.75), (x, y, -0.75))
    ):
        envelope = gaussian(t, 0.61)
        curve = bend * (t * t - 0.24)

        def interface(centerline):
            return (avg(envelope * gaussian(n - centerline - 0.23, 0.19))
                    - avg(envelope * gaussian(n - centerline + 0.23, 0.19)))

        put(ARC[j], 0.5 * (interface(curve) - interface(0.0)))

    pr, pc = np.indices((14, 14), dtype=np.float32)
    rr, cc = pr - 6.5, pc - 6.5
    for ch, grid in ((R, rr), (C, cc), (R2, rr * rr), (C2, cc * cc)):
        ps[:, ch] = grid.ravel()
    time = np.arange(16, dtype=np.float32) - 7.5
    pt[:, T], pt[:, T2] = time, time * time

    # Mirrored candidate windows avoid assuming a fixed display orientation.
    windows = (
        (4.55, 4.85, 3.00, 2.30), (4.55, 8.15, 3.00, 2.30),
        (6.05, 4.70, 3.30, 2.40), (6.05, 8.30, 3.30, 2.40),
        (5.25, 5.50, 3.65, 2.90), (5.25, 7.50, 3.65, 2.90),
    )
    for ch, (r0, c0, ry, rx) in zip(PRIOR, windows):
        rho2 = ((pr - r0) / ry) ** 2 + ((pc - c0) / rx) ** 2
        ps[:, ch] = (-0.60 * rho2 * rho2).ravel()

    # Block 0: compare brightness across each patch in two directions.
    a = Attention(0, "spatial")
    for h, (dr, dc, dst) in enumerate((
        (-1.35, 0.0, UP), (1.35, 0.0, DOWN),
        (0.0, -1.35, LEFT), (0.0, 1.35, RIGHT),
    )):
        a.gaussian(h, ((R, R2, dr, 0.72), (C, C2, dc, 0.72)))
        a.route(h, 0, I, dst)

    m = MLP(0)
    for ch in QUAD:
        # Dark blood contributes positively; black padding and bright tissue
        # fall outside the intended intensity band.
        m.ramp(BLOOD, {ch: 1.0}, 0.008, 0.035, 0.25, sharp=384.0)
        m.ramp(BLOOD, {ch: 1.0}, 0.155, 0.235, -0.25, sharp=384.0)
    m.unit(STRUCT, {CENTER: 96.0}, 0.0, 0.20 / 96.0)
    for family, gain in ((EDGE, 0.35), (RIDGE, 0.20), (ARC, 0.25)):
        for ch in family:
            m.absval(STRUCT, {ch: 1.0}, gain / len(family))
    for ch in TEX:
        m.absval(SPECKLE, {ch: 1.0}, 1.0 / len(TEX))
    for dst, a0, a1 in ((PAIR_V, UP, DOWN), (PAIR_H, LEFT, RIGHT)):
        m.linear(dst, {a0: 0.5, a1: 0.5})
        m.absval(dst, {a0: 1.0, a1: -1.0}, -0.5)

    # Block 1: temporal means and deviations, plus mild adjacent-frame
    # smoothing of the cavity trajectory.
    a = Attention(1, "temporal")
    a.route(0, 0, BLOOD, BLOOD_MEAN)
    for slot, (src, dst) in enumerate(zip(EDGE, EDGE_MEAN), start=1):
        a.route(0, slot, src, dst)
    for h, offset in ((1, -1.0), (2, 1.0)):
        a.gaussian(h, ((T, T2, offset, 0.48),))
        a.route(h, 0, BLOOD, ADJACENT, 0.06)

    m = MLP(1)
    m.linear(AREA, {BLOOD: 0.88, ADJACENT: 1.0})
    m.absval(AMP_B, {BLOOD: 1.0, BLOOD_MEAN: -1.0})
    for src, mean in zip(EDGE, EDGE_MEAN):
        m.absval(AMP_E, {src: 1.0, mean: -1.0}, 0.25)

    # Blocks 2–3: keep wall context separate from the area measurement.
    m = MLP(2)
    for ch in (PAIR_V, PAIR_H):
        m.ramp(WALL, {ch: 1.0, I: -1.0}, 0.025, 0.145, 0.325)
    m.ramp(WALL, {STRUCT: 1.0, SPECKLE: -0.65}, 0.013, 0.100, 0.35)
    m.ramp(MOTION, {AMP_B: 1.0}, 0.012, 0.190, 0.70)
    m.ramp(MOTION, {AMP_E: 1.0}, 0.007, 0.075, 0.30)

    m = MLP(3)
    m.product(SUPPORTED, {BLOOD: 1.0}, {WALL: 1.0})
    m.linear(WALL_MOTION, {MOTION: 0.25})
    m.product(WALL_MOTION, {MOTION: 1.0}, {WALL: 1.0}, 0.75)

    # Block 4: pool each window separately, preserving its time series.
    a = Attention(4, "spatial")
    for h in range(6):
        a.score(h, PRIOR[h])
        a.route(h, 0, AREA, A[h])
        a.route(h, 1, SUPPORTED, S[h])
        a.route(h, 2, WALL_MOTION, M[h])

    # Blocks 5–6: estimate the high- and low-area phases by soft extrema.
    for block, start in ((5, 0), (6, 3)):
        a = Attention(block, "temporal")
        for j in range(3):
            i = start + j
            a.score(2 * j, A[i], 64.0)
            a.route(2 * j, 0, A[i], ED[i])
            a.score(2 * j + 1, A[i], -64.0)
            a.route(2 * j + 1, 0, A[i], ES[i])

    # Blocks 7–8: downweight empty, uniformly dark, or poorly supported
    # windows. Motion is supporting evidence, not a separate class vote.
    a = Attention(7, "temporal")
    m = MLP(7)
    for i in range(6):
        a.route(0, 3 * i, A[i], AM[i])
        a.route(0, 3 * i + 1, S[i], SM[i])
        a.route(0, 3 * i + 2, M[i], MM[i])
        m.ramp(OCC[i], {AM[i]: 1.0}, 0.055, 0.235)
        m.ramp(OCC[i], {AM[i]: 1.0}, 0.620, 0.900, -1.0)
        m.ramp(CONTEXT[i], {SM[i]: 1.0}, 0.012, 0.110, 0.88)
        m.ramp(CONTEXT[i], {MM[i]: 1.0}, 0.025, 0.145, 0.12)
    m = MLP(8)
    for i in range(6):
        m.product(QUALITY[i], {OCC[i]: 1.0}, {CONTEXT[i]: 1.0})

    # Block 9: a self-similar LV at 50% EF has an area excursion of
    # 1 - 2^(-2/3). A broad dark-pixel window can include a substantial
    # static component. Assume half of its ED proxy is responsive and
    # sampling/soft pooling retains four fifths of that excursion.
    retention = 0.50 * 0.80
    threshold = retention * (1.0 - 2.0 ** (-2.0 / 3.0))
    m = MLP(9)
    for i in range(6):
        q = {QUALITY[i]: 1.0}
        m.product(MARGIN, q, {ED[i]: 1.0 - threshold, ES[i]: -1.0}, 1.0 / 6.0)
        m.product(MASS, q, {ED[i]: 1.0}, 1.0 / 6.0)

    # Blocks 10–11: normalize the signed margin without amplifying clips
    # with very little supported cavity. The reciprocal is tabulated
    # analytically, with no fitting, and implemented by GELU ramps.
    m = MLP(10)
    floor = 0.12
    nodes = (0.0, 0.02, 0.04, 0.07, 0.11, 0.17, 0.25, 0.36, 0.50, 0.70, 1.0)
    m.out_bias[INV_MASS] = 1.0
    for lo, hi in zip(nodes[:-1], nodes[1:]):
        delta = floor / (floor + hi) - floor / (floor + lo)
        m.ramp(INV_MASS, {MASS: 1.0}, lo, hi, delta, sharp=512.0)
    m = MLP(11)
    m.product(SCORE, {MARGIN: 1.0}, {INV_MASS: 1.0})

    # Equal row norms, no class-only offset. Larger fractional cavity
    # excursion raises the normal_ef logit and lowers reduced_ef.
    head[0, SCORE] = 32.0
    head[1, SCORE] = -32.0
    return weights
```

</details>

## Round 2

<details><summary>Prompt</summary>

Results of round 1 (you have 4 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `ef`: balanced accuracy 0.573 (chance 0.500), accuracy 0.573
AUROC of your `reduced_ef` probability: 0.642 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
normal_ef        0.773                         210
reduced_ef       0.373                          90
Confusion matrix (rows: true class, columns: your prediction):
                   normal_ef    reduced_ef
normal_ef                116            34
reduced_ef                94            56

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build deterministic, untrained weights for the specified TimeSformer.

    Round 1 improved ranking but called too many clips normal. This revision
    raises the required fractional cavity excursion and blends the soft
    extrema with a sustained-motion measure, so an isolated frame carries
    less weight. A small, time-invariant wall-context adjustment helps localize
    the cavity without moving the measurement window between cardiac phases.

    These are heuristic weights, not a clinically validated EF classifier.
    """
    D, DH, FF = 384, 64, 1536
    weights = {}

    def zeros(key, *shape):
        weights[key] = np.zeros(shape, dtype=np.float32)
        return weights[key]

    ps = zeros("pos_spatial", 196, D)
    pt = zeros("pos_temporal", 16, D)
    pe = zeros("patch_embed.weight", D, 256)
    zeros("patch_embed.bias", D)
    for block in range(12):
        p = f"blocks.{block}."
        for kind in ("temporal", "spatial"):
            a = p + f"attn_{kind}."
            zeros(a + "qkv.weight", 3 * D, D)
            zeros(a + "qkv.bias", 3 * D)
            zeros(a + "proj.weight", D, D)
            zeros(a + "proj.bias", D)
        zeros(p + "fc1.weight", FF, D)
        zeros(p + "fc1.bias", FF)
        zeros(p + "fc2.weight", D, FF)
        zeros(p + "fc2.bias", D)
    head = zeros("heads.ef.weight", 2, D)
    zeros("heads.ef.bias", 2)

    I = 0
    QUAD, EDGE, RIDGE = range(1, 5), range(5, 9), range(9, 13)
    CENTER, ARC, TEX = 13, range(14, 18), range(18, 26)
    R, C, R2, C2, T, T2 = range(32, 38)
    UP, DOWN, LEFT, RIGHT = range(40, 44)
    BLOOD, STRUCT, SPECKLE, PAIR_V, PAIR_H = range(44, 49)
    BLOOD_MEAN, ADJACENT = 49, 50
    EDGE_MEAN = range(51, 55)
    AREA, AMP_B, AMP_E, WALL, MOTION = range(55, 60)
    SUPPORTED, WALL_MOTION, ANCHOR = 60, 61, 62
    PRIOR = range(64, 70)
    A, S, M = range(72, 78), range(78, 84), range(84, 90)
    ED, ES = range(90, 96), range(96, 102)
    AM, SM, MM = range(102, 108), range(108, 114), range(114, 120)
    OCC, CONTEXT, QUALITY = range(120, 126), range(126, 132), range(132, 138)
    MARGIN, MASS, INV_MASS, SCORE = range(138, 142)
    DEV, MAD = range(144, 150), range(150, 156)

    def scale(expr, factor):
        return {ch: value * factor for ch, value in expr.items()}

    def combine(a, b, factor=1.0):
        result = a.copy()
        for ch, value in b.items():
            result[ch] = result.get(ch, 0.0) + factor * value
        return result

    class MLP:
        def __init__(self, block):
            p = f"blocks.{block}."
            self.u = weights[p + "fc1.weight"]
            self.b = weights[p + "fc1.bias"]
            self.v = weights[p + "fc2.weight"]
            self.out_bias = weights[p + "fc2.bias"]
            self.j = 0

        def unit(self, out, expr, bias, gain):
            j = self.j
            self.j += 1
            for ch, value in expr.items():
                self.u[j, ch] = value
            self.b[j] = bias
            self.v[out, j] = gain

        def linear(self, out, expr, gain=1.0):
            # GELU(z) - GELU(-z) = z.
            self.unit(out, expr, 0.0, gain)
            self.unit(out, scale(expr, -1.0), 0.0, -gain)

        def absval(self, out, expr, gain=1.0, sharp=96.0):
            for sign in (1.0, -1.0):
                self.unit(out, scale(expr, sign * sharp), 0.0, gain / sharp)

        def ramp(self, out, expr, lo, hi, gain=1.0, sharp=192.0):
            # Approximate a clipped linear ramp using two smooth hinges.
            g = gain / (sharp * (hi - lo))
            self.unit(out, scale(expr, sharp), -sharp * lo, g)
            self.unit(out, scale(expr, sharp), -sharp * hi, -g)

        def product(self, out, a, b, gain=1.0):
            # Subtract the even GELU responses at k(a+b) and k(a-b).
            k = 0.25
            g = gain / (4.0 * np.sqrt(2.0 / np.pi) * k * k)
            for sign in (1.0, -1.0):
                expr = combine(a, b, sign)
                self.unit(out, scale(expr, k), 0.0, sign * g)
                self.unit(out, scale(expr, -k), 0.0, sign * g)

    class Attention:
        def __init__(self, block, kind):
            p = f"blocks.{block}.attn_{kind}."
            self.qkv = weights[p + "qkv.weight"]
            self.bias = weights[p + "qkv.bias"]
            self.proj = weights[p + "proj.weight"]

        def gaussian(self, h, axes):
            # Gaussian source offsets, up to a query-only logit constant.
            base = h * DH
            const = base + len(axes)
            self.bias[const] = 8.0
            for j, (ch, square, offset, sigma) in enumerate(axes):
                inv_var = 1.0 / (sigma * sigma)
                self.qkv[base + j, ch] = 8.0 * inv_var
                self.bias[base + j] = 8.0 * inv_var * offset
                self.qkv[D + base + j, ch] = 1.0
                self.qkv[D + const, square] = -0.5 * inv_var

        def score(self, h, expr):
            base = h * DH
            self.bias[base] = 8.0
            for ch, gain in expr.items():
                self.qkv[D + base, ch] = gain

        def route(self, h, slot, src, dst, gain=1.0):
            j = h * DH + slot
            self.qkv[2 * D + j, src] = 1.0
            self.proj[dst, j] += gain

    # Patch filters: subpatch intensities, edges, ridges, center-surround,
    # curved interfaces, and a small bank of local texture contrasts.
    py, px = np.indices((16, 16), dtype=np.float64)
    y, x = (py - 7.5) / 7.5, (px - 7.5) / 7.5
    pe[I] = 1.0 / 256.0

    def put(ch, kernel):
        pe[ch] = kernel.reshape(256)

    def gaussian(z, sigma):
        return np.exp(-0.5 * (z / sigma) ** 2)

    def avg(kernel):
        return kernel / np.sum(kernel)

    for j, (r0, c0) in enumerate(((0, 0), (0, 8), (8, 0), (8, 8))):
        mask = (py >= r0) & (py < r0 + 8) & (px >= c0) & (px < c0 + 8)
        put(QUAD[j], mask / 64.0)
        for k, cell in enumerate((1, 2)):
            checker = 2.0 * ((py // cell + px // cell) % 2.0) - 1.0
            put(TEX[2 * j + k], mask * checker / 64.0)

    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    d1, d2 = (y + x) * inv_sqrt2, (y - x) * inv_sqrt2
    for j, (n, t) in enumerate(((y, x), (x, y), (d1, d2), (d2, d1))):
        envelope = gaussian(t, 0.62)

        def stripe(offset, width):
            return avg(gaussian(n - offset, width) * envelope)

        put(EDGE[j], stripe(0.42, 0.24) - stripe(-0.42, 0.24))
        put(RIDGE[j], stripe(0.0, 0.19)
            - 0.5 * (stripe(-0.45, 0.22) + stripe(0.45, 0.22)))

    radius = np.sqrt(x * x + y * y)
    put(CENTER, avg(gaussian(radius - 0.72, 0.17))
        - avg(gaussian(radius, 0.28)))

    for j, (n, t, bend) in enumerate(
        ((y, x, 0.75), (y, x, -0.75), (x, y, 0.75), (x, y, -0.75))
    ):
        envelope = gaussian(t, 0.61)
        curve = bend * (t * t - 0.24)

        def interface(centerline):
            return (avg(envelope * gaussian(n - centerline - 0.23, 0.19))
                    - avg(envelope * gaussian(n - centerline + 0.23, 0.19)))

        put(ARC[j], 0.5 * (interface(curve) - interface(0.0)))

    pr, pc = np.indices((14, 14), dtype=np.float32)
    rr, cc = pr - 6.5, pc - 6.5
    for ch, grid in ((R, rr), (C, cc), (R2, rr * rr), (C2, cc * cc)):
        ps[:, ch] = grid.ravel()
    time = np.arange(16, dtype=np.float32) - 7.5
    pt[:, T], pt[:, T2] = time, time * time

    # Mirror the candidate windows rather than assume a display convention.
    windows = (
        (4.55, 4.85, 3.00, 2.30), (4.55, 8.15, 3.00, 2.30),
        (6.05, 4.70, 3.30, 2.40), (6.05, 8.30, 3.30, 2.40),
        (5.25, 5.50, 3.65, 2.90), (5.25, 7.50, 3.65, 2.90),
    )
    for ch, (r0, c0, ry, rx) in zip(PRIOR, windows):
        rho2 = ((pr - r0) / ry) ** 2 + ((pc - c0) / rx) ** 2
        ps[:, ch] = (-0.60 * rho2 * rho2).ravel()

    # Block 0: identify dark cavity candidates and check their surroundings.
    a = Attention(0, "spatial")
    for h, (dr, dc, dst) in enumerate((
        (-1.35, 0.0, UP), (1.35, 0.0, DOWN),
        (0.0, -1.35, LEFT), (0.0, 1.35, RIGHT),
    )):
        a.gaussian(h, ((R, R2, dr, 0.72), (C, C2, dc, 0.72)))
        a.route(h, 0, I, dst)

    m = MLP(0)
    for ch in QUAD:
        # Dark, nonblack blood contributes; padding and bright tissue do not.
        m.ramp(BLOOD, {ch: 1.0}, 0.008, 0.035, 0.25, sharp=384.0)
        m.ramp(BLOOD, {ch: 1.0}, 0.155, 0.235, -0.25, sharp=384.0)
    m.unit(STRUCT, {CENTER: 96.0}, 0.0, 0.20 / 96.0)
    for family, gain in ((EDGE, 0.35), (RIDGE, 0.20), (ARC, 0.25)):
        for ch in family:
            m.absval(STRUCT, {ch: 1.0}, gain / len(family))
    for ch in TEX:
        m.absval(SPECKLE, {ch: 1.0}, 1.0 / len(TEX))
    for dst, a0, a1 in ((PAIR_V, UP, DOWN), (PAIR_H, LEFT, RIGHT)):
        m.linear(dst, {a0: 0.5, a1: 0.5})
        m.absval(dst, {a0: 1.0, a1: -1.0}, -0.5)

    # Block 1: temporal deviations and lightly smoothed patch occupancy.
    a = Attention(1, "temporal")
    a.route(0, 0, BLOOD, BLOOD_MEAN)
    for slot, (src, dst) in enumerate(zip(EDGE, EDGE_MEAN), start=1):
        a.route(0, slot, src, dst)
    for h, offset in ((1, -1.0), (2, 1.0)):
        a.gaussian(h, ((T, T2, offset, 0.48),))
        a.route(h, 0, BLOOD, ADJACENT, 0.06)

    m = MLP(1)
    m.linear(AREA, {BLOOD: 0.88, ADJACENT: 1.0})
    m.absval(AMP_B, {BLOOD: 1.0, BLOOD_MEAN: -1.0})
    for src, mean in zip(EDGE, EDGE_MEAN):
        m.absval(AMP_E, {src: 1.0, mean: -1.0}, 0.25)

    # Blocks 2–3: use oriented motion and opposite-side brightness as
    # context. Separately form the positional part of each area trajectory.
    m = MLP(2)
    for ch in (PAIR_V, PAIR_H):
        m.ramp(WALL, {ch: 1.0, I: -1.0}, 0.025, 0.145, 0.325)
    m.ramp(WALL, {STRUCT: 1.0, SPECKLE: -0.65}, 0.013, 0.100, 0.35)
    m.ramp(MOTION, {AMP_B: 1.0}, 0.012, 0.190, 0.70)
    m.ramp(MOTION, {AMP_E: 1.0}, 0.007, 0.075, 0.30)

    fixed_fraction = 0.80
    a = Attention(3, "spatial")
    for i in range(6):
        a.score(i, {PRIOR[i]: 1.0})
        a.route(i, 0, AREA, A[i], fixed_fraction)
    m = MLP(3)
    m.product(SUPPORTED, {BLOOD: 1.0}, {WALL: 1.0})
    m.linear(WALL_MOTION, {MOTION: 0.25})
    m.product(WALL_MOTION, {MOTION: 1.0}, {WALL: 1.0}, 0.75)

    # Block 4: softly favor plausible cavity walls, with the same weights
    # at every time step. Keep the positional measurement dominant.
    Attention(4, "temporal").route(0, 0, SUPPORTED, ANCHOR)
    a = Attention(4, "spatial")
    for i in range(6):
        a.score(i, {PRIOR[i]: 1.0, ANCHOR: 1.25})
        a.route(i, 0, AREA, A[i], 1.0 - fixed_fraction)

    # Blocks 5–6: estimate phases by cavity extrema without assuming a
    # starting phase. Gather independent context under the fixed priors.
    a = Attention(5, "spatial")
    for i in range(6):
        a.score(i, {PRIOR[i]: 1.0})
        a.route(i, 0, SUPPORTED, S[i])
        a.route(i, 1, WALL_MOTION, M[i])
    for block, start in ((5, 0), (6, 3)):
        a = Attention(block, "temporal")
        for j in range(3):
            i = start + j
            a.score(2 * j, {A[i]: 64.0})
            a.route(2 * j, 0, A[i], ED[i])
            a.score(2 * j + 1, {A[i]: -64.0})
            a.route(2 * j + 1, 0, A[i], ES[i])

    # Blocks 7–8: qualify the candidate windows and measure persistent
    # excursion after spatial pooling, rather than summing local flicker.
    a = Attention(7, "temporal")
    m = MLP(7)
    for i in range(6):
        a.route(0, 3 * i, A[i], AM[i])
        a.route(0, 3 * i + 1, S[i], SM[i])
        a.route(0, 3 * i + 2, M[i], MM[i])
        m.absval(DEV[i], {A[i]: 1.0, AM[i]: -1.0}, sharp=256.0)
        m.ramp(OCC[i], {AM[i]: 1.0}, 0.055, 0.235)
        m.ramp(OCC[i], {AM[i]: 1.0}, 0.620, 0.900, -1.0)
        m.ramp(CONTEXT[i], {SM[i]: 1.0}, 0.012, 0.110, 0.88)
        m.ramp(CONTEXT[i], {MM[i]: 1.0}, 0.025, 0.145, 0.12)

    a = Attention(8, "temporal")
    m = MLP(8)
    for i in range(6):
        a.route(0, i, DEV[i], MAD[i])
        m.product(QUALITY[i], {OCC[i]: 1.0}, {CONTEXT[i]: 1.0})

    # A self-similar LV has a true area loss of 1-2^(-2/3) at 50% EF.
    # The dark-pixel proxy includes static area and misses some excursion;
    # use an intermediate retention assumption rather than either prior
    # round's cutoff. For sinusoidal motion, pi*MAD gives peak-to-peak
    # excursion; 2.65*MAD is closer in scale to softened extrema.
    threshold = 0.52 * (1.0 - 2.0 ** (-2.0 / 3.0))
    extrema_fraction = 0.80
    m = MLP(9)
    for i in range(6):
        q = {QUALITY[i]: 1.0}
        margin = {
            ED[i]: extrema_fraction - threshold,
            ES[i]: -extrema_fraction,
            MAD[i]: (1.0 - extrema_fraction) * 2.65,
        }
        m.product(MARGIN, q, margin, 1.0 / 6.0)
        m.product(MASS, q, {ED[i]: 1.0}, 1.0 / 6.0)

    # Blocks 10–11: damp confidence when supported cavity mass is small.
    # The reciprocal ramp samples come directly from the analytic function.
    m = MLP(10)
    floor = 0.12
    nodes = (0.0, 0.02, 0.04, 0.07, 0.11, 0.17, 0.25, 0.36, 0.50, 0.70, 1.0)
    m.out_bias[INV_MASS] = 1.0
    for lo, hi in zip(nodes[:-1], nodes[1:]):
        delta = floor / (floor + hi) - floor / (floor + lo)
        m.ramp(INV_MASS, {MASS: 1.0}, lo, hi, delta, sharp=512.0)
    m = MLP(11)
    m.product(SCORE, {MARGIN: 1.0}, {INV_MASS: 1.0})

    # Equal row norms and zero biases. Larger fractional cavity excursion
    # favors normal_ef; weak evidence produces a near tie, not an abstention.
    head[0, SCORE] = 32.0
    head[1, SCORE] = -32.0
    return weights
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `ef`: balanced accuracy 0.580 (chance 0.500), accuracy 0.580
AUROC of your `reduced_ef` probability: 0.636 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
normal_ef        0.527                         134
reduced_ef       0.633                         166
Confusion matrix (rows: true class, columns: your prediction):
                   normal_ef    reduced_ef
normal_ef                 79            71
reduced_ef                55            95
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build deterministic, untrained weights for the specified TimeSformer.

    Round 1 improved ranking but called too many clips normal. This revision
    raises the required fractional cavity excursion and blends the soft
    extrema with a sustained-motion measure, so an isolated frame carries
    less weight. A small, time-invariant wall-context adjustment helps localize
    the cavity without moving the measurement window between cardiac phases.

    These are heuristic weights, not a clinically validated EF classifier.
    """
    D, DH, FF = 384, 64, 1536
    weights = {}

    def zeros(key, *shape):
        weights[key] = np.zeros(shape, dtype=np.float32)
        return weights[key]

    ps = zeros("pos_spatial", 196, D)
    pt = zeros("pos_temporal", 16, D)
    pe = zeros("patch_embed.weight", D, 256)
    zeros("patch_embed.bias", D)
    for block in range(12):
        p = f"blocks.{block}."
        for kind in ("temporal", "spatial"):
            a = p + f"attn_{kind}."
            zeros(a + "qkv.weight", 3 * D, D)
            zeros(a + "qkv.bias", 3 * D)
            zeros(a + "proj.weight", D, D)
            zeros(a + "proj.bias", D)
        zeros(p + "fc1.weight", FF, D)
        zeros(p + "fc1.bias", FF)
        zeros(p + "fc2.weight", D, FF)
        zeros(p + "fc2.bias", D)
    head = zeros("heads.ef.weight", 2, D)
    zeros("heads.ef.bias", 2)

    I = 0
    QUAD, EDGE, RIDGE = range(1, 5), range(5, 9), range(9, 13)
    CENTER, ARC, TEX = 13, range(14, 18), range(18, 26)
    R, C, R2, C2, T, T2 = range(32, 38)
    UP, DOWN, LEFT, RIGHT = range(40, 44)
    BLOOD, STRUCT, SPECKLE, PAIR_V, PAIR_H = range(44, 49)
    BLOOD_MEAN, ADJACENT = 49, 50
    EDGE_MEAN = range(51, 55)
    AREA, AMP_B, AMP_E, WALL, MOTION = range(55, 60)
    SUPPORTED, WALL_MOTION, ANCHOR = 60, 61, 62
    PRIOR = range(64, 70)
    A, S, M = range(72, 78), range(78, 84), range(84, 90)
    ED, ES = range(90, 96), range(96, 102)
    AM, SM, MM = range(102, 108), range(108, 114), range(114, 120)
    OCC, CONTEXT, QUALITY = range(120, 126), range(126, 132), range(132, 138)
    MARGIN, MASS, INV_MASS, SCORE = range(138, 142)
    DEV, MAD = range(144, 150), range(150, 156)

    def scale(expr, factor):
        return {ch: value * factor for ch, value in expr.items()}

    def combine(a, b, factor=1.0):
        result = a.copy()
        for ch, value in b.items():
            result[ch] = result.get(ch, 0.0) + factor * value
        return result

    class MLP:
        def __init__(self, block):
            p = f"blocks.{block}."
            self.u = weights[p + "fc1.weight"]
            self.b = weights[p + "fc1.bias"]
            self.v = weights[p + "fc2.weight"]
            self.out_bias = weights[p + "fc2.bias"]
            self.j = 0

        def unit(self, out, expr, bias, gain):
            j = self.j
            self.j += 1
            for ch, value in expr.items():
                self.u[j, ch] = value
            self.b[j] = bias
            self.v[out, j] = gain

        def linear(self, out, expr, gain=1.0):
            # GELU(z) - GELU(-z) = z.
            self.unit(out, expr, 0.0, gain)
            self.unit(out, scale(expr, -1.0), 0.0, -gain)

        def absval(self, out, expr, gain=1.0, sharp=96.0):
            for sign in (1.0, -1.0):
                self.unit(out, scale(expr, sign * sharp), 0.0, gain / sharp)

        def ramp(self, out, expr, lo, hi, gain=1.0, sharp=192.0):
            # Approximate a clipped linear ramp using two smooth hinges.
            g = gain / (sharp * (hi - lo))
            self.unit(out, scale(expr, sharp), -sharp * lo, g)
            self.unit(out, scale(expr, sharp), -sharp * hi, -g)

        def product(self, out, a, b, gain=1.0):
            # Subtract the even GELU responses at k(a+b) and k(a-b).
            k = 0.25
            g = gain / (4.0 * np.sqrt(2.0 / np.pi) * k * k)
            for sign in (1.0, -1.0):
                expr = combine(a, b, sign)
                self.unit(out, scale(expr, k), 0.0, sign * g)
                self.unit(out, scale(expr, -k), 0.0, sign * g)

    class Attention:
        def __init__(self, block, kind):
            p = f"blocks.{block}.attn_{kind}."
            self.qkv = weights[p + "qkv.weight"]
            self.bias = weights[p + "qkv.bias"]
            self.proj = weights[p + "proj.weight"]

        def gaussian(self, h, axes):
            # Gaussian source offsets, up to a query-only logit constant.
            base = h * DH
            const = base + len(axes)
            self.bias[const] = 8.0
            for j, (ch, square, offset, sigma) in enumerate(axes):
                inv_var = 1.0 / (sigma * sigma)
                self.qkv[base + j, ch] = 8.0 * inv_var
                self.bias[base + j] = 8.0 * inv_var * offset
                self.qkv[D + base + j, ch] = 1.0
                self.qkv[D + const, square] = -0.5 * inv_var

        def score(self, h, expr):
            base = h * DH
            self.bias[base] = 8.0
            for ch, gain in expr.items():
                self.qkv[D + base, ch] = gain

        def route(self, h, slot, src, dst, gain=1.0):
            j = h * DH + slot
            self.qkv[2 * D + j, src] = 1.0
            self.proj[dst, j] += gain

    # Patch filters: subpatch intensities, edges, ridges, center-surround,
    # curved interfaces, and a small bank of local texture contrasts.
    py, px = np.indices((16, 16), dtype=np.float64)
    y, x = (py - 7.5) / 7.5, (px - 7.5) / 7.5
    pe[I] = 1.0 / 256.0

    def put(ch, kernel):
        pe[ch] = kernel.reshape(256)

    def gaussian(z, sigma):
        return np.exp(-0.5 * (z / sigma) ** 2)

    def avg(kernel):
        return kernel / np.sum(kernel)

    for j, (r0, c0) in enumerate(((0, 0), (0, 8), (8, 0), (8, 8))):
        mask = (py >= r0) & (py < r0 + 8) & (px >= c0) & (px < c0 + 8)
        put(QUAD[j], mask / 64.0)
        for k, cell in enumerate((1, 2)):
            checker = 2.0 * ((py // cell + px // cell) % 2.0) - 1.0
            put(TEX[2 * j + k], mask * checker / 64.0)

    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    d1, d2 = (y + x) * inv_sqrt2, (y - x) * inv_sqrt2
    for j, (n, t) in enumerate(((y, x), (x, y), (d1, d2), (d2, d1))):
        envelope = gaussian(t, 0.62)

        def stripe(offset, width):
            return avg(gaussian(n - offset, width) * envelope)

        put(EDGE[j], stripe(0.42, 0.24) - stripe(-0.42, 0.24))
        put(RIDGE[j], stripe(0.0, 0.19)
            - 0.5 * (stripe(-0.45, 0.22) + stripe(0.45, 0.22)))

    radius = np.sqrt(x * x + y * y)
    put(CENTER, avg(gaussian(radius - 0.72, 0.17))
        - avg(gaussian(radius, 0.28)))

    for j, (n, t, bend) in enumerate(
        ((y, x, 0.75), (y, x, -0.75), (x, y, 0.75), (x, y, -0.75))
    ):
        envelope = gaussian(t, 0.61)
        curve = bend * (t * t - 0.24)

        def interface(centerline):
            return (avg(envelope * gaussian(n - centerline - 0.23, 0.19))
                    - avg(envelope * gaussian(n - centerline + 0.23, 0.19)))

        put(ARC[j], 0.5 * (interface(curve) - interface(0.0)))

    pr, pc = np.indices((14, 14), dtype=np.float32)
    rr, cc = pr - 6.5, pc - 6.5
    for ch, grid in ((R, rr), (C, cc), (R2, rr * rr), (C2, cc * cc)):
        ps[:, ch] = grid.ravel()
    time = np.arange(16, dtype=np.float32) - 7.5
    pt[:, T], pt[:, T2] = time, time * time

    # Mirror the candidate windows rather than assume a display convention.
    windows = (
        (4.55, 4.85, 3.00, 2.30), (4.55, 8.15, 3.00, 2.30),
        (6.05, 4.70, 3.30, 2.40), (6.05, 8.30, 3.30, 2.40),
        (5.25, 5.50, 3.65, 2.90), (5.25, 7.50, 3.65, 2.90),
    )
    for ch, (r0, c0, ry, rx) in zip(PRIOR, windows):
        rho2 = ((pr - r0) / ry) ** 2 + ((pc - c0) / rx) ** 2
        ps[:, ch] = (-0.60 * rho2 * rho2).ravel()

    # Block 0: identify dark cavity candidates and check their surroundings.
    a = Attention(0, "spatial")
    for h, (dr, dc, dst) in enumerate((
        (-1.35, 0.0, UP), (1.35, 0.0, DOWN),
        (0.0, -1.35, LEFT), (0.0, 1.35, RIGHT),
    )):
        a.gaussian(h, ((R, R2, dr, 0.72), (C, C2, dc, 0.72)))
        a.route(h, 0, I, dst)

    m = MLP(0)
    for ch in QUAD:
        # Dark, nonblack blood contributes; padding and bright tissue do not.
        m.ramp(BLOOD, {ch: 1.0}, 0.008, 0.035, 0.25, sharp=384.0)
        m.ramp(BLOOD, {ch: 1.0}, 0.155, 0.235, -0.25, sharp=384.0)
    m.unit(STRUCT, {CENTER: 96.0}, 0.0, 0.20 / 96.0)
    for family, gain in ((EDGE, 0.35), (RIDGE, 0.20), (ARC, 0.25)):
        for ch in family:
            m.absval(STRUCT, {ch: 1.0}, gain / len(family))
    for ch in TEX:
        m.absval(SPECKLE, {ch: 1.0}, 1.0 / len(TEX))
    for dst, a0, a1 in ((PAIR_V, UP, DOWN), (PAIR_H, LEFT, RIGHT)):
        m.linear(dst, {a0: 0.5, a1: 0.5})
        m.absval(dst, {a0: 1.0, a1: -1.0}, -0.5)

    # Block 1: temporal deviations and lightly smoothed patch occupancy.
    a = Attention(1, "temporal")
    a.route(0, 0, BLOOD, BLOOD_MEAN)
    for slot, (src, dst) in enumerate(zip(EDGE, EDGE_MEAN), start=1):
        a.route(0, slot, src, dst)
    for h, offset in ((1, -1.0), (2, 1.0)):
        a.gaussian(h, ((T, T2, offset, 0.48),))
        a.route(h, 0, BLOOD, ADJACENT, 0.06)

    m = MLP(1)
    m.linear(AREA, {BLOOD: 0.88, ADJACENT: 1.0})
    m.absval(AMP_B, {BLOOD: 1.0, BLOOD_MEAN: -1.0})
    for src, mean in zip(EDGE, EDGE_MEAN):
        m.absval(AMP_E, {src: 1.0, mean: -1.0}, 0.25)

    # Blocks 2–3: use oriented motion and opposite-side brightness as
    # context. Separately form the positional part of each area trajectory.
    m = MLP(2)
    for ch in (PAIR_V, PAIR_H):
        m.ramp(WALL, {ch: 1.0, I: -1.0}, 0.025, 0.145, 0.325)
    m.ramp(WALL, {STRUCT: 1.0, SPECKLE: -0.65}, 0.013, 0.100, 0.35)
    m.ramp(MOTION, {AMP_B: 1.0}, 0.012, 0.190, 0.70)
    m.ramp(MOTION, {AMP_E: 1.0}, 0.007, 0.075, 0.30)

    fixed_fraction = 0.80
    a = Attention(3, "spatial")
    for i in range(6):
        a.score(i, {PRIOR[i]: 1.0})
        a.route(i, 0, AREA, A[i], fixed_fraction)
    m = MLP(3)
    m.product(SUPPORTED, {BLOOD: 1.0}, {WALL: 1.0})
    m.linear(WALL_MOTION, {MOTION: 0.25})
    m.product(WALL_MOTION, {MOTION: 1.0}, {WALL: 1.0}, 0.75)

    # Block 4: softly favor plausible cavity walls, with the same weights
    # at every time step. Keep the positional measurement dominant.
    Attention(4, "temporal").route(0, 0, SUPPORTED, ANCHOR)
    a = Attention(4, "spatial")
    for i in range(6):
        a.score(i, {PRIOR[i]: 1.0, ANCHOR: 1.25})
        a.route(i, 0, AREA, A[i], 1.0 - fixed_fraction)

    # Blocks 5–6: estimate phases by cavity extrema without assuming a
    # starting phase. Gather independent context under the fixed priors.
    a = Attention(5, "spatial")
    for i in range(6):
        a.score(i, {PRIOR[i]: 1.0})
        a.route(i, 0, SUPPORTED, S[i])
        a.route(i, 1, WALL_MOTION, M[i])
    for block, start in ((5, 0), (6, 3)):
        a = Attention(block, "temporal")
        for j in range(3):
            i = start + j
            a.score(2 * j, {A[i]: 64.0})
            a.route(2 * j, 0, A[i], ED[i])
            a.score(2 * j + 1, {A[i]: -64.0})
            a.route(2 * j + 1, 0, A[i], ES[i])

    # Blocks 7–8: qualify the candidate windows and measure persistent
    # excursion after spatial pooling, rather than summing local flicker.
    a = Attention(7, "temporal")
    m = MLP(7)
    for i in range(6):
        a.route(0, 3 * i, A[i], AM[i])
        a.route(0, 3 * i + 1, S[i], SM[i])
        a.route(0, 3 * i + 2, M[i], MM[i])
        m.absval(DEV[i], {A[i]: 1.0, AM[i]: -1.0}, sharp=256.0)
        m.ramp(OCC[i], {AM[i]: 1.0}, 0.055, 0.235)
        m.ramp(OCC[i], {AM[i]: 1.0}, 0.620, 0.900, -1.0)
        m.ramp(CONTEXT[i], {SM[i]: 1.0}, 0.012, 0.110, 0.88)
        m.ramp(CONTEXT[i], {MM[i]: 1.0}, 0.025, 0.145, 0.12)

    a = Attention(8, "temporal")
    m = MLP(8)
    for i in range(6):
        a.route(0, i, DEV[i], MAD[i])
        m.product(QUALITY[i], {OCC[i]: 1.0}, {CONTEXT[i]: 1.0})

    # A self-similar LV has a true area loss of 1-2^(-2/3) at 50% EF.
    # The dark-pixel proxy includes static area and misses some excursion;
    # use an intermediate retention assumption rather than either prior
    # round's cutoff. For sinusoidal motion, pi*MAD gives peak-to-peak
    # excursion; 2.65*MAD is closer in scale to softened extrema.
    threshold = 0.52 * (1.0 - 2.0 ** (-2.0 / 3.0))
    extrema_fraction = 0.80
    m = MLP(9)
    for i in range(6):
        q = {QUALITY[i]: 1.0}
        margin = {
            ED[i]: extrema_fraction - threshold,
            ES[i]: -extrema_fraction,
            MAD[i]: (1.0 - extrema_fraction) * 2.65,
        }
        m.product(MARGIN, q, margin, 1.0 / 6.0)
        m.product(MASS, q, {ED[i]: 1.0}, 1.0 / 6.0)

    # Blocks 10–11: damp confidence when supported cavity mass is small.
    # The reciprocal ramp samples come directly from the analytic function.
    m = MLP(10)
    floor = 0.12
    nodes = (0.0, 0.02, 0.04, 0.07, 0.11, 0.17, 0.25, 0.36, 0.50, 0.70, 1.0)
    m.out_bias[INV_MASS] = 1.0
    for lo, hi in zip(nodes[:-1], nodes[1:]):
        delta = floor / (floor + hi) - floor / (floor + lo)
        m.ramp(INV_MASS, {MASS: 1.0}, lo, hi, delta, sharp=512.0)
    m = MLP(11)
    m.product(SCORE, {MARGIN: 1.0}, {INV_MASS: 1.0})

    # Equal row norms and zero biases. Larger fractional cavity excursion
    # favors normal_ef; weak evidence produces a near tie, not an abstention.
    head[0, SCORE] = 32.0
    head[1, SCORE] = -32.0
    return weights
```

</details>

## Round 3

<details><summary>Prompt</summary>

Results of round 2 (you have 3 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `ef`: balanced accuracy 0.580 (chance 0.500), accuracy 0.580
AUROC of your `reduced_ef` probability: 0.636 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
normal_ef        0.527                         134
reduced_ef       0.633                         166
Confusion matrix (rows: true class, columns: your prediction):
                   normal_ef    reduced_ef
normal_ef                 79            71
reduced_ef                55            95

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build deterministic float32 weights for the specified TimeSformer.

    Round 2 still called more clips reduced than normal. This revision
    slightly lowers the excursion cutoff and adds a phase-aligned motion
    check: contraction should produce more cavity loss than gain, whereas
    translation tends to produce both. The check is a modest correction,
    not a separate class vote. These weights are not clinically validated.
    """
    D, DH, FF = 384, 64, 1536
    weights = {}

    def zeros(key, *shape):
        weights[key] = np.zeros(shape, dtype=np.float32)
        return weights[key]

    ps = zeros("pos_spatial", 196, D)
    pt = zeros("pos_temporal", 16, D)
    pe = zeros("patch_embed.weight", D, 256)
    zeros("patch_embed.bias", D)
    for block in range(12):
        p = f"blocks.{block}."
        for kind in ("temporal", "spatial"):
            a = p + f"attn_{kind}."
            zeros(a + "qkv.weight", 3 * D, D)
            zeros(a + "qkv.bias", 3 * D)
            zeros(a + "proj.weight", D, D)
            zeros(a + "proj.bias", D)
        zeros(p + "fc1.weight", FF, D)
        zeros(p + "fc1.bias", FF)
        zeros(p + "fc2.weight", D, FF)
        zeros(p + "fc2.bias", D)
    head = zeros("heads.ef.weight", 2, D)
    zeros("heads.ef.bias", 2)

    I = 0
    QUAD, EDGE, RIDGE = range(1, 5), range(5, 9), range(9, 13)
    CENTER, ARC, TEX = 13, range(14, 18), range(18, 26)
    R, C, R2, C2, T, T2 = range(32, 38)
    UP, DOWN, LEFT, RIGHT = range(40, 44)
    BLOOD, STRUCT, SPECKLE, PAIR_V, PAIR_H = range(44, 49)
    BLOOD_MEAN, ADJACENT = 49, 50
    EDGE_MEAN = range(51, 55)
    AREA, AMP_B, AMP_E, WALL, MOTION = range(55, 60)
    SUPPORTED, WALL_MOTION = 60, 61
    PRIOR = range(64, 70)
    A, S, M = range(72, 78), range(78, 84), range(84, 90)
    ED, ES = range(90, 96), range(96, 102)
    AM, SM, MM = range(102, 108), range(108, 114), range(114, 120)
    OCC, CONTEXT, QUALITY = range(120, 126), range(126, 132), range(132, 138)
    MARGIN, MASS, INV_MASS, SCORE = range(138, 142)
    DEV, MAD = range(144, 150), range(150, 156)
    LOCAL_CHANGE = range(156, 162)
    LOCAL_ABS = range(162, 168)
    TURNOVER = range(168, 174)

    def scale(expr, factor):
        return {ch: factor * v for ch, v in expr.items()}

    def combine(a, b, factor):
        out = a.copy()
        for ch, v in b.items():
            out[ch] = out.get(ch, 0.0) + factor * v
        return out

    class MLP:
        def __init__(self, block):
            p = f"blocks.{block}."
            self.u = weights[p + "fc1.weight"]
            self.b = weights[p + "fc1.bias"]
            self.v = weights[p + "fc2.weight"]
            self.out_bias = weights[p + "fc2.bias"]
            self.j = 0

        def unit(self, out, expr, bias, gain):
            j = self.j
            self.j += 1
            for ch, v in expr.items():
                self.u[j, ch] = v
            self.b[j] = bias
            self.v[out, j] = gain

        def linear(self, out, expr, gain=1.0):
            # GELU(z) - GELU(-z) = z.
            self.unit(out, expr, 0.0, gain)
            self.unit(out, scale(expr, -1.0), 0.0, -gain)

        def absval(self, out, expr, gain=1.0, sharp=96.0):
            for sign in (1.0, -1.0):
                self.unit(out, scale(expr, sign * sharp), 0.0, gain / sharp)

        def ramp(self, out, expr, lo, hi, gain=1.0, sharp=192.0):
            g = gain / (sharp * (hi - lo))
            self.unit(out, scale(expr, sharp), -sharp * lo, g)
            self.unit(out, scale(expr, sharp), -sharp * hi, -g)

        def product(self, out, a, b, gain=1.0):
            # Extract a*b from the locally quadratic even part of GELU.
            k = 0.25
            g = gain / (4.0 * np.sqrt(2.0 / np.pi) * k * k)
            for sign in (1.0, -1.0):
                expr = combine(a, b, sign)
                self.unit(out, scale(expr, k), 0.0, sign * g)
                self.unit(out, scale(expr, -k), 0.0, sign * g)

    class Attention:
        def __init__(self, block, kind):
            p = f"blocks.{block}.attn_{kind}."
            self.qkv = weights[p + "qkv.weight"]
            self.bias = weights[p + "qkv.bias"]
            self.proj = weights[p + "proj.weight"]

        def gaussian(self, h, axes):
            # Gaussian in source - query - offset, dropping query-only terms.
            base = h * DH
            const = base + len(axes)
            self.bias[const] = 8.0
            for j, (ch, square, offset, sigma) in enumerate(axes):
                inv_var = 1.0 / (sigma * sigma)
                self.qkv[base + j, ch] = 8.0 * inv_var
                self.bias[base + j] = 8.0 * offset * inv_var
                self.qkv[D + base + j, ch] = 1.0
                self.qkv[D + const, square] = -0.5 * inv_var

        def score(self, h, ch, gain=1.0):
            base = h * DH
            self.bias[base] = 8.0
            self.qkv[D + base, ch] = gain

        def route(self, h, slot, src, dst, gain=1.0):
            j = h * DH + slot
            self.qkv[2 * D + j, src] = 1.0
            self.proj[dst, j] += gain

    # Linear patch filters: intensity, subpatch occupancy, oriented edges
    # and ridges, dark-center contrast, curved interfaces, and fine texture.
    py, px = np.indices((16, 16), dtype=np.float64)
    y, x = (py - 7.5) / 7.5, (px - 7.5) / 7.5
    pe[I] = 1.0 / 256.0

    def put(ch, kernel):
        pe[ch] = kernel.reshape(256)

    def gaussian(z, sigma):
        return np.exp(-0.5 * (z / sigma) ** 2)

    def avg(kernel):
        return kernel / np.sum(kernel)

    for j, (r0, c0) in enumerate(((0, 0), (0, 8), (8, 0), (8, 8))):
        mask = (py >= r0) & (py < r0 + 8) & (px >= c0) & (px < c0 + 8)
        put(QUAD[j], mask / 64.0)
        for k, cell in enumerate((1, 2)):
            checker = 2.0 * ((py // cell + px // cell) % 2.0) - 1.0
            put(TEX[2 * j + k], mask * checker / 64.0)

    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    d1, d2 = (y + x) * inv_sqrt2, (y - x) * inv_sqrt2
    for j, (n, t) in enumerate(((y, x), (x, y), (d1, d2), (d2, d1))):
        envelope = gaussian(t, 0.62)

        def stripe(offset, width):
            return avg(gaussian(n - offset, width) * envelope)

        put(EDGE[j], stripe(0.42, 0.24) - stripe(-0.42, 0.24))
        put(RIDGE[j], stripe(0.0, 0.19)
            - 0.5 * (stripe(-0.45, 0.22) + stripe(0.45, 0.22)))

    radius = np.sqrt(x * x + y * y)
    put(CENTER, avg(gaussian(radius - 0.72, 0.17))
        - avg(gaussian(radius, 0.28)))

    for j, (n, t, bend) in enumerate(
        ((y, x, 0.75), (y, x, -0.75), (x, y, 0.75), (x, y, -0.75))
    ):
        envelope = gaussian(t, 0.61)
        curve = bend * (t * t - 0.24)

        def interface(centerline):
            return (avg(envelope * gaussian(n - centerline - 0.23, 0.19))
                    - avg(envelope * gaussian(n - centerline + 0.23, 0.19)))

        put(ARC[j], 0.5 * (interface(curve) - interface(0.0)))

    pr, pc = np.indices((14, 14), dtype=np.float32)
    rr, cc = pr - 6.5, pc - 6.5
    for ch, grid in ((R, rr), (C, cc), (R2, rr * rr), (C2, cc * cc)):
        ps[:, ch] = grid.ravel()
    time = np.arange(16, dtype=np.float32) - 7.5
    pt[:, T], pt[:, T2] = time, time * time

    # Mirror the windows so the score does not require a display convention.
    windows = (
        (4.55, 4.85, 3.00, 2.30), (4.55, 8.15, 3.00, 2.30),
        (6.05, 4.70, 3.30, 2.40), (6.05, 8.30, 3.30, 2.40),
        (5.25, 5.50, 3.65, 2.90), (5.25, 7.50, 3.65, 2.90),
    )
    for ch, (r0, c0, ry, rx) in zip(PRIOR, windows):
        rho2 = ((pr - r0) / ry) ** 2 + ((pc - c0) / rx) ** 2
        ps[:, ch] = (-0.60 * rho2 * rho2).ravel()

    # Block 0: dark, nonblack subpatch occupancy and flanking wall evidence.
    a = Attention(0, "spatial")
    for h, (dr, dc, dst) in enumerate((
        (-1.35, 0.0, UP), (1.35, 0.0, DOWN),
        (0.0, -1.35, LEFT), (0.0, 1.35, RIGHT),
    )):
        a.gaussian(h, ((R, R2, dr, 0.72), (C, C2, dc, 0.72)))
        a.route(h, 0, I, dst)

    m = MLP(0)
    for ch in QUAD:
        m.ramp(BLOOD, {ch: 1.0}, 0.008, 0.035, 0.25, sharp=384.0)
        m.ramp(BLOOD, {ch: 1.0}, 0.155, 0.235, -0.25, sharp=384.0)
    m.unit(STRUCT, {CENTER: 96.0}, 0.0, 0.20 / 96.0)
    for family, gain in ((EDGE, 0.35), (RIDGE, 0.20), (ARC, 0.25)):
        for ch in family:
            m.absval(STRUCT, {ch: 1.0}, gain / len(family))
    for ch in TEX:
        m.absval(SPECKLE, {ch: 1.0}, 1.0 / len(TEX))
    for dst, a0, a1 in ((PAIR_V, UP, DOWN), (PAIR_H, LEFT, RIGHT)):
        m.linear(dst, {a0: 0.5, a1: 0.5})
        m.absval(dst, {a0: 1.0, a1: -1.0}, -0.5)

    # Block 1: uniform temporal means and light, noncircular smoothing.
    a = Attention(1, "temporal")
    a.route(0, 0, BLOOD, BLOOD_MEAN)
    for slot, (src, dst) in enumerate(zip(EDGE, EDGE_MEAN), start=1):
        a.route(0, slot, src, dst)
    for h, offset in ((1, -1.0), (2, 1.0)):
        a.gaussian(h, ((T, T2, offset, 0.48),))
        a.route(h, 0, BLOOD, ADJACENT, 0.06)

    m = MLP(1)
    m.linear(AREA, {BLOOD: 0.88, ADJACENT: 1.0})
    m.absval(AMP_B, {BLOOD: 1.0, BLOOD_MEAN: -1.0})
    for src, mean in zip(EDGE, EDGE_MEAN):
        m.absval(AMP_E, {src: 1.0, mean: -1.0}, 0.25)

    # Blocks 2–3: use wall and motion evidence to qualify candidate windows,
    # but do not count bright walls as part of the cavity area.
    m = MLP(2)
    for ch in (PAIR_V, PAIR_H):
        m.ramp(WALL, {ch: 1.0, I: -1.0}, 0.025, 0.145, 0.325)
    m.ramp(WALL, {STRUCT: 1.0, SPECKLE: -0.65}, 0.013, 0.100, 0.35)
    m.ramp(MOTION, {AMP_B: 1.0}, 0.012, 0.190, 0.70)
    m.ramp(MOTION, {AMP_E: 1.0}, 0.007, 0.075, 0.30)

    m = MLP(3)
    m.product(SUPPORTED, {BLOOD: 1.0}, {WALL: 1.0})
    m.linear(WALL_MOTION, {MOTION: 0.25})
    m.product(WALL_MOTION, {MOTION: 1.0}, {WALL: 1.0}, 0.75)

    # Block 4: fixed spatial weights keep the candidate windows stationary
    # across phases. Each window has its own cavity time series.
    a = Attention(4, "spatial")
    for i in range(6):
        a.score(i, PRIOR[i])
        a.route(i, 0, AREA, A[i])
        a.route(i, 1, SUPPORTED, S[i])
        a.route(i, 2, WALL_MOTION, M[i])

    # Blocks 5–6: infer soft ED and ES phases from each window's time series.
    # Apply those same phase weights to every local patch. In particular,
    # do not let individual patches choose their own extrema.
    for block, start in ((5, 0), (6, 3)):
        a = Attention(block, "temporal")
        m = MLP(block)
        for j in range(3):
            i = start + j
            high, low = 2 * j, 2 * j + 1
            a.score(high, A[i], 64.0)
            a.score(low, A[i], -64.0)
            a.route(high, 0, A[i], ED[i])
            a.route(low, 0, A[i], ES[i])
            a.route(high, 1, AREA, LOCAL_CHANGE[i], 1.0)
            a.route(low, 1, AREA, LOCAL_CHANGE[i], -1.0)
            m.absval(LOCAL_ABS[i], {LOCAL_CHANGE[i]: 1.0}, sharp=192.0)

    # Block 7: pool absolute patch changes under the original window.
    # ED-ES is the signed pool of the same changes; TURNOVER is unsigned.
    at = Attention(7, "temporal")
    ax = Attention(7, "spatial")
    m = MLP(7)
    for i in range(6):
        at.route(0, 3 * i, A[i], AM[i])
        at.route(0, 3 * i + 1, S[i], SM[i])
        at.route(0, 3 * i + 2, M[i], MM[i])
        ax.score(i, PRIOR[i])
        ax.route(i, 0, LOCAL_ABS[i], TURNOVER[i])
        m.absval(DEV[i], {A[i]: 1.0, AM[i]: -1.0}, sharp=256.0)
        m.ramp(OCC[i], {AM[i]: 1.0}, 0.055, 0.235)
        m.ramp(OCC[i], {AM[i]: 1.0}, 0.620, 0.900, -1.0)
        m.ramp(CONTEXT[i], {SM[i]: 1.0}, 0.012, 0.110, 0.88)
        m.ramp(CONTEXT[i], {MM[i]: 1.0}, 0.025, 0.145, 0.12)

    # Block 8: sustained excursion and time-invariant window support.
    a = Attention(8, "temporal")
    m = MLP(8)
    for i in range(6):
        a.route(0, i, DEV[i], MAD[i])
        m.product(QUALITY[i], {OCC[i]: 1.0}, {CONTEXT[i]: 1.0})

    # Block 9: a self-similar cavity loses 1-2^(-2/3) of its area at
    # 50% EF. Use half that excursion for the attenuated dark-area proxy.
    # The small turnover correction is neutral at 42% signed/unsigned
    # change and discounts changes that mostly cancel across patches.
    threshold = 0.50 * (1.0 - 2.0 ** (-2.0 / 3.0))
    extrema_fraction = 0.90
    coherence_gain = 0.22
    neutral_coherence = 0.42
    m = MLP(9)
    for i in range(6):
        q = {QUALITY[i]: 1.0}
        margin = {
            ED[i]: extrema_fraction + coherence_gain - threshold,
            ES[i]: -extrema_fraction - coherence_gain,
            MAD[i]: (1.0 - extrema_fraction) * 2.65,
            TURNOVER[i]: -coherence_gain * neutral_coherence,
        }
        m.product(MARGIN, q, margin, 1.0 / 6.0)
        m.product(MASS, q, {ED[i]: 1.0}, 1.0 / 6.0)

    # Blocks 10–11: approximate floor/(floor + supported ED mass) with
    # fixed ramps. The floor prevents amplifying low-support windows.
    m = MLP(10)
    floor = 0.12
    nodes = (0.0, 0.02, 0.04, 0.07, 0.11, 0.17, 0.25, 0.36, 0.50, 0.70, 1.0)
    m.out_bias[INV_MASS] = 1.0
    for lo, hi in zip(nodes[:-1], nodes[1:]):
        delta = floor / (floor + hi) - floor / (floor + lo)
        m.ramp(INV_MASS, {MASS: 1.0}, lo, hi, delta, sharp=512.0)
    MLP(11).product(SCORE, {MARGIN: 1.0}, {INV_MASS: 1.0})

    # Symmetric logits. Greater coherent fractional contraction favors
    # normal_ef (index 0); near-equal logits do not constitute abstention.
    head[0, SCORE] = 32.0
    head[1, SCORE] = -32.0
    return weights
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `ef`: balanced accuracy 0.560 (chance 0.500), accuracy 0.560
AUROC of your `reduced_ef` probability: 0.634 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
normal_ef        0.633                         172
reduced_ef       0.487                         128
Confusion matrix (rows: true class, columns: your prediction):
                   normal_ef    reduced_ef
normal_ef                 95            55
reduced_ef                77            73
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build deterministic float32 weights for the specified TimeSformer.

    Round 2 still called more clips reduced than normal. This revision
    slightly lowers the excursion cutoff and adds a phase-aligned motion
    check: contraction should produce more cavity loss than gain, whereas
    translation tends to produce both. The check is a modest correction,
    not a separate class vote. These weights are not clinically validated.
    """
    D, DH, FF = 384, 64, 1536
    weights = {}

    def zeros(key, *shape):
        weights[key] = np.zeros(shape, dtype=np.float32)
        return weights[key]

    ps = zeros("pos_spatial", 196, D)
    pt = zeros("pos_temporal", 16, D)
    pe = zeros("patch_embed.weight", D, 256)
    zeros("patch_embed.bias", D)
    for block in range(12):
        p = f"blocks.{block}."
        for kind in ("temporal", "spatial"):
            a = p + f"attn_{kind}."
            zeros(a + "qkv.weight", 3 * D, D)
            zeros(a + "qkv.bias", 3 * D)
            zeros(a + "proj.weight", D, D)
            zeros(a + "proj.bias", D)
        zeros(p + "fc1.weight", FF, D)
        zeros(p + "fc1.bias", FF)
        zeros(p + "fc2.weight", D, FF)
        zeros(p + "fc2.bias", D)
    head = zeros("heads.ef.weight", 2, D)
    zeros("heads.ef.bias", 2)

    I = 0
    QUAD, EDGE, RIDGE = range(1, 5), range(5, 9), range(9, 13)
    CENTER, ARC, TEX = 13, range(14, 18), range(18, 26)
    R, C, R2, C2, T, T2 = range(32, 38)
    UP, DOWN, LEFT, RIGHT = range(40, 44)
    BLOOD, STRUCT, SPECKLE, PAIR_V, PAIR_H = range(44, 49)
    BLOOD_MEAN, ADJACENT = 49, 50
    EDGE_MEAN = range(51, 55)
    AREA, AMP_B, AMP_E, WALL, MOTION = range(55, 60)
    SUPPORTED, WALL_MOTION = 60, 61
    PRIOR = range(64, 70)
    A, S, M = range(72, 78), range(78, 84), range(84, 90)
    ED, ES = range(90, 96), range(96, 102)
    AM, SM, MM = range(102, 108), range(108, 114), range(114, 120)
    OCC, CONTEXT, QUALITY = range(120, 126), range(126, 132), range(132, 138)
    MARGIN, MASS, INV_MASS, SCORE = range(138, 142)
    DEV, MAD = range(144, 150), range(150, 156)
    LOCAL_CHANGE = range(156, 162)
    LOCAL_ABS = range(162, 168)
    TURNOVER = range(168, 174)

    def scale(expr, factor):
        return {ch: factor * v for ch, v in expr.items()}

    def combine(a, b, factor):
        out = a.copy()
        for ch, v in b.items():
            out[ch] = out.get(ch, 0.0) + factor * v
        return out

    class MLP:
        def __init__(self, block):
            p = f"blocks.{block}."
            self.u = weights[p + "fc1.weight"]
            self.b = weights[p + "fc1.bias"]
            self.v = weights[p + "fc2.weight"]
            self.out_bias = weights[p + "fc2.bias"]
            self.j = 0

        def unit(self, out, expr, bias, gain):
            j = self.j
            self.j += 1
            for ch, v in expr.items():
                self.u[j, ch] = v
            self.b[j] = bias
            self.v[out, j] = gain

        def linear(self, out, expr, gain=1.0):
            # GELU(z) - GELU(-z) = z.
            self.unit(out, expr, 0.0, gain)
            self.unit(out, scale(expr, -1.0), 0.0, -gain)

        def absval(self, out, expr, gain=1.0, sharp=96.0):
            for sign in (1.0, -1.0):
                self.unit(out, scale(expr, sign * sharp), 0.0, gain / sharp)

        def ramp(self, out, expr, lo, hi, gain=1.0, sharp=192.0):
            g = gain / (sharp * (hi - lo))
            self.unit(out, scale(expr, sharp), -sharp * lo, g)
            self.unit(out, scale(expr, sharp), -sharp * hi, -g)

        def product(self, out, a, b, gain=1.0):
            # Extract a*b from the locally quadratic even part of GELU.
            k = 0.25
            g = gain / (4.0 * np.sqrt(2.0 / np.pi) * k * k)
            for sign in (1.0, -1.0):
                expr = combine(a, b, sign)
                self.unit(out, scale(expr, k), 0.0, sign * g)
                self.unit(out, scale(expr, -k), 0.0, sign * g)

    class Attention:
        def __init__(self, block, kind):
            p = f"blocks.{block}.attn_{kind}."
            self.qkv = weights[p + "qkv.weight"]
            self.bias = weights[p + "qkv.bias"]
            self.proj = weights[p + "proj.weight"]

        def gaussian(self, h, axes):
            # Gaussian in source - query - offset, dropping query-only terms.
            base = h * DH
            const = base + len(axes)
            self.bias[const] = 8.0
            for j, (ch, square, offset, sigma) in enumerate(axes):
                inv_var = 1.0 / (sigma * sigma)
                self.qkv[base + j, ch] = 8.0 * inv_var
                self.bias[base + j] = 8.0 * offset * inv_var
                self.qkv[D + base + j, ch] = 1.0
                self.qkv[D + const, square] = -0.5 * inv_var

        def score(self, h, ch, gain=1.0):
            base = h * DH
            self.bias[base] = 8.0
            self.qkv[D + base, ch] = gain

        def route(self, h, slot, src, dst, gain=1.0):
            j = h * DH + slot
            self.qkv[2 * D + j, src] = 1.0
            self.proj[dst, j] += gain

    # Linear patch filters: intensity, subpatch occupancy, oriented edges
    # and ridges, dark-center contrast, curved interfaces, and fine texture.
    py, px = np.indices((16, 16), dtype=np.float64)
    y, x = (py - 7.5) / 7.5, (px - 7.5) / 7.5
    pe[I] = 1.0 / 256.0

    def put(ch, kernel):
        pe[ch] = kernel.reshape(256)

    def gaussian(z, sigma):
        return np.exp(-0.5 * (z / sigma) ** 2)

    def avg(kernel):
        return kernel / np.sum(kernel)

    for j, (r0, c0) in enumerate(((0, 0), (0, 8), (8, 0), (8, 8))):
        mask = (py >= r0) & (py < r0 + 8) & (px >= c0) & (px < c0 + 8)
        put(QUAD[j], mask / 64.0)
        for k, cell in enumerate((1, 2)):
            checker = 2.0 * ((py // cell + px // cell) % 2.0) - 1.0
            put(TEX[2 * j + k], mask * checker / 64.0)

    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    d1, d2 = (y + x) * inv_sqrt2, (y - x) * inv_sqrt2
    for j, (n, t) in enumerate(((y, x), (x, y), (d1, d2), (d2, d1))):
        envelope = gaussian(t, 0.62)

        def stripe(offset, width):
            return avg(gaussian(n - offset, width) * envelope)

        put(EDGE[j], stripe(0.42, 0.24) - stripe(-0.42, 0.24))
        put(RIDGE[j], stripe(0.0, 0.19)
            - 0.5 * (stripe(-0.45, 0.22) + stripe(0.45, 0.22)))

    radius = np.sqrt(x * x + y * y)
    put(CENTER, avg(gaussian(radius - 0.72, 0.17))
        - avg(gaussian(radius, 0.28)))

    for j, (n, t, bend) in enumerate(
        ((y, x, 0.75), (y, x, -0.75), (x, y, 0.75), (x, y, -0.75))
    ):
        envelope = gaussian(t, 0.61)
        curve = bend * (t * t - 0.24)

        def interface(centerline):
            return (avg(envelope * gaussian(n - centerline - 0.23, 0.19))
                    - avg(envelope * gaussian(n - centerline + 0.23, 0.19)))

        put(ARC[j], 0.5 * (interface(curve) - interface(0.0)))

    pr, pc = np.indices((14, 14), dtype=np.float32)
    rr, cc = pr - 6.5, pc - 6.5
    for ch, grid in ((R, rr), (C, cc), (R2, rr * rr), (C2, cc * cc)):
        ps[:, ch] = grid.ravel()
    time = np.arange(16, dtype=np.float32) - 7.5
    pt[:, T], pt[:, T2] = time, time * time

    # Mirror the windows so the score does not require a display convention.
    windows = (
        (4.55, 4.85, 3.00, 2.30), (4.55, 8.15, 3.00, 2.30),
        (6.05, 4.70, 3.30, 2.40), (6.05, 8.30, 3.30, 2.40),
        (5.25, 5.50, 3.65, 2.90), (5.25, 7.50, 3.65, 2.90),
    )
    for ch, (r0, c0, ry, rx) in zip(PRIOR, windows):
        rho2 = ((pr - r0) / ry) ** 2 + ((pc - c0) / rx) ** 2
        ps[:, ch] = (-0.60 * rho2 * rho2).ravel()

    # Block 0: dark, nonblack subpatch occupancy and flanking wall evidence.
    a = Attention(0, "spatial")
    for h, (dr, dc, dst) in enumerate((
        (-1.35, 0.0, UP), (1.35, 0.0, DOWN),
        (0.0, -1.35, LEFT), (0.0, 1.35, RIGHT),
    )):
        a.gaussian(h, ((R, R2, dr, 0.72), (C, C2, dc, 0.72)))
        a.route(h, 0, I, dst)

    m = MLP(0)
    for ch in QUAD:
        m.ramp(BLOOD, {ch: 1.0}, 0.008, 0.035, 0.25, sharp=384.0)
        m.ramp(BLOOD, {ch: 1.0}, 0.155, 0.235, -0.25, sharp=384.0)
    m.unit(STRUCT, {CENTER: 96.0}, 0.0, 0.20 / 96.0)
    for family, gain in ((EDGE, 0.35), (RIDGE, 0.20), (ARC, 0.25)):
        for ch in family:
            m.absval(STRUCT, {ch: 1.0}, gain / len(family))
    for ch in TEX:
        m.absval(SPECKLE, {ch: 1.0}, 1.0 / len(TEX))
    for dst, a0, a1 in ((PAIR_V, UP, DOWN), (PAIR_H, LEFT, RIGHT)):
        m.linear(dst, {a0: 0.5, a1: 0.5})
        m.absval(dst, {a0: 1.0, a1: -1.0}, -0.5)

    # Block 1: uniform temporal means and light, noncircular smoothing.
    a = Attention(1, "temporal")
    a.route(0, 0, BLOOD, BLOOD_MEAN)
    for slot, (src, dst) in enumerate(zip(EDGE, EDGE_MEAN), start=1):
        a.route(0, slot, src, dst)
    for h, offset in ((1, -1.0), (2, 1.0)):
        a.gaussian(h, ((T, T2, offset, 0.48),))
        a.route(h, 0, BLOOD, ADJACENT, 0.06)

    m = MLP(1)
    m.linear(AREA, {BLOOD: 0.88, ADJACENT: 1.0})
    m.absval(AMP_B, {BLOOD: 1.0, BLOOD_MEAN: -1.0})
    for src, mean in zip(EDGE, EDGE_MEAN):
        m.absval(AMP_E, {src: 1.0, mean: -1.0}, 0.25)

    # Blocks 2–3: use wall and motion evidence to qualify candidate windows,
    # but do not count bright walls as part of the cavity area.
    m = MLP(2)
    for ch in (PAIR_V, PAIR_H):
        m.ramp(WALL, {ch: 1.0, I: -1.0}, 0.025, 0.145, 0.325)
    m.ramp(WALL, {STRUCT: 1.0, SPECKLE: -0.65}, 0.013, 0.100, 0.35)
    m.ramp(MOTION, {AMP_B: 1.0}, 0.012, 0.190, 0.70)
    m.ramp(MOTION, {AMP_E: 1.0}, 0.007, 0.075, 0.30)

    m = MLP(3)
    m.product(SUPPORTED, {BLOOD: 1.0}, {WALL: 1.0})
    m.linear(WALL_MOTION, {MOTION: 0.25})
    m.product(WALL_MOTION, {MOTION: 1.0}, {WALL: 1.0}, 0.75)

    # Block 4: fixed spatial weights keep the candidate windows stationary
    # across phases. Each window has its own cavity time series.
    a = Attention(4, "spatial")
    for i in range(6):
        a.score(i, PRIOR[i])
        a.route(i, 0, AREA, A[i])
        a.route(i, 1, SUPPORTED, S[i])
        a.route(i, 2, WALL_MOTION, M[i])

    # Blocks 5–6: infer soft ED and ES phases from each window's time series.
    # Apply those same phase weights to every local patch. In particular,
    # do not let individual patches choose their own extrema.
    for block, start in ((5, 0), (6, 3)):
        a = Attention(block, "temporal")
        m = MLP(block)
        for j in range(3):
            i = start + j
            high, low = 2 * j, 2 * j + 1
            a.score(high, A[i], 64.0)
            a.score(low, A[i], -64.0)
            a.route(high, 0, A[i], ED[i])
            a.route(low, 0, A[i], ES[i])
            a.route(high, 1, AREA, LOCAL_CHANGE[i], 1.0)
            a.route(low, 1, AREA, LOCAL_CHANGE[i], -1.0)
            m.absval(LOCAL_ABS[i], {LOCAL_CHANGE[i]: 1.0}, sharp=192.0)

    # Block 7: pool absolute patch changes under the original window.
    # ED-ES is the signed pool of the same changes; TURNOVER is unsigned.
    at = Attention(7, "temporal")
    ax = Attention(7, "spatial")
    m = MLP(7)
    for i in range(6):
        at.route(0, 3 * i, A[i], AM[i])
        at.route(0, 3 * i + 1, S[i], SM[i])
        at.route(0, 3 * i + 2, M[i], MM[i])
        ax.score(i, PRIOR[i])
        ax.route(i, 0, LOCAL_ABS[i], TURNOVER[i])
        m.absval(DEV[i], {A[i]: 1.0, AM[i]: -1.0}, sharp=256.0)
        m.ramp(OCC[i], {AM[i]: 1.0}, 0.055, 0.235)
        m.ramp(OCC[i], {AM[i]: 1.0}, 0.620, 0.900, -1.0)
        m.ramp(CONTEXT[i], {SM[i]: 1.0}, 0.012, 0.110, 0.88)
        m.ramp(CONTEXT[i], {MM[i]: 1.0}, 0.025, 0.145, 0.12)

    # Block 8: sustained excursion and time-invariant window support.
    a = Attention(8, "temporal")
    m = MLP(8)
    for i in range(6):
        a.route(0, i, DEV[i], MAD[i])
        m.product(QUALITY[i], {OCC[i]: 1.0}, {CONTEXT[i]: 1.0})

    # Block 9: a self-similar cavity loses 1-2^(-2/3) of its area at
    # 50% EF. Use half that excursion for the attenuated dark-area proxy.
    # The small turnover correction is neutral at 42% signed/unsigned
    # change and discounts changes that mostly cancel across patches.
    threshold = 0.50 * (1.0 - 2.0 ** (-2.0 / 3.0))
    extrema_fraction = 0.90
    coherence_gain = 0.22
    neutral_coherence = 0.42
    m = MLP(9)
    for i in range(6):
        q = {QUALITY[i]: 1.0}
        margin = {
            ED[i]: extrema_fraction + coherence_gain - threshold,
            ES[i]: -extrema_fraction - coherence_gain,
            MAD[i]: (1.0 - extrema_fraction) * 2.65,
            TURNOVER[i]: -coherence_gain * neutral_coherence,
        }
        m.product(MARGIN, q, margin, 1.0 / 6.0)
        m.product(MASS, q, {ED[i]: 1.0}, 1.0 / 6.0)

    # Blocks 10–11: approximate floor/(floor + supported ED mass) with
    # fixed ramps. The floor prevents amplifying low-support windows.
    m = MLP(10)
    floor = 0.12
    nodes = (0.0, 0.02, 0.04, 0.07, 0.11, 0.17, 0.25, 0.36, 0.50, 0.70, 1.0)
    m.out_bias[INV_MASS] = 1.0
    for lo, hi in zip(nodes[:-1], nodes[1:]):
        delta = floor / (floor + hi) - floor / (floor + lo)
        m.ramp(INV_MASS, {MASS: 1.0}, lo, hi, delta, sharp=512.0)
    MLP(11).product(SCORE, {MARGIN: 1.0}, {INV_MASS: 1.0})

    # Symmetric logits. Greater coherent fractional contraction favors
    # normal_ef (index 0); near-equal logits do not constitute abstention.
    head[0, SCORE] = 32.0
    head[1, SCORE] = -32.0
    return weights
```

</details>

## Round 4

<details><summary>Prompt</summary>

Results of round 3 (you have 2 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `ef`: balanced accuracy 0.560 (chance 0.500), accuracy 0.560
AUROC of your `reduced_ef` probability: 0.634 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
normal_ef        0.633                         172
reduced_ef       0.487                         128
Confusion matrix (rows: true class, columns: your prediction):
                   normal_ef    reduced_ef
normal_ef                 95            55
reduced_ef                77            73

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build deterministic, untrained weights for the specified TimeSformer.

    Round 3's turnover correction did not improve ranking, so this revision
    drops it. The main score still measures fractional cavity excursion. A
    smaller, finer-resolution branch adjusts its darkness threshold using a
    clip-wide brightness reference, while sharing the main branch's cardiac
    phases. This is an unvalidated heuristic, not a clinical EF estimator.
    """
    D, DH, FF = 384, 64, 1536
    w = {}

    def zeros(key, *shape):
        w[key] = np.zeros(shape, dtype=np.float32)
        return w[key]

    ps = zeros("pos_spatial", 196, D)
    pt = zeros("pos_temporal", 16, D)
    pe = zeros("patch_embed.weight", D, 256)
    zeros("patch_embed.bias", D)
    for b in range(12):
        p = f"blocks.{b}."
        for kind in ("temporal", "spatial"):
            a = p + f"attn_{kind}."
            zeros(a + "qkv.weight", 3 * D, D)
            zeros(a + "qkv.bias", 3 * D)
            zeros(a + "proj.weight", D, D)
            zeros(a + "proj.bias", D)
        zeros(p + "fc1.weight", FF, D)
        zeros(p + "fc1.bias", FF)
        zeros(p + "fc2.weight", D, FF)
        zeros(p + "fc2.bias", D)
    head = zeros("heads.ef.weight", 2, D)
    zeros("heads.ef.bias", 2)

    I = 0
    QUAD, EDGE, RIDGE = range(1, 5), range(5, 9), range(9, 13)
    CENTER, ARC, TEX = 13, range(14, 18), range(18, 26)
    R, C, R2, C2, T, T2 = range(32, 38)
    UP, DOWN, LEFT, RIGHT = range(40, 44)
    BLOOD, STRUCT, SPECKLE, PAIR_V, PAIR_H = range(44, 49)
    BLOOD_MEAN, ADJACENT = 49, 50
    EDGE_MEAN = range(51, 55)
    AREA, AMP_B, AMP_E, WALL, MOTION = range(55, 60)
    SUPPORTED, WALL_MOTION = 60, 61
    PRIOR = range(64, 70)
    A, S, M = range(72, 78), range(78, 84), range(84, 90)
    ED, ES = range(90, 96), range(96, 102)
    AM, SM, MM = range(102, 108), range(108, 114), range(114, 120)
    OCC, CONTEXT, QUALITY = range(120, 126), range(126, 132), range(132, 138)
    MARGIN, MASS, INV_MASS, SCORE = range(138, 142)
    DEV, MAD = range(144, 150), range(150, 156)
    FINE = range(160, 176)
    REF_PRIOR, I_MEAN, REF, SHIFT = range(176, 180)
    FINE_BLOOD, FINE_ADJ, FINE_AREA = range(180, 183)
    FA, FED, FES = range(184, 190), range(190, 196), range(196, 202)

    def scale(expr, gain):
        return {ch: gain * value for ch, value in expr.items()}

    def add(a, b, gain):
        expr = a.copy()
        for ch, value in b.items():
            expr[ch] = expr.get(ch, 0.0) + gain * value
        return expr

    class MLP:
        def __init__(self, b):
            p = f"blocks.{b}."
            self.u = w[p + "fc1.weight"]
            self.ub = w[p + "fc1.bias"]
            self.v = w[p + "fc2.weight"]
            self.vb = w[p + "fc2.bias"]
            self.j = 0

        def unit(self, dst, expr, bias, gain):
            j = self.j
            self.j += 1
            for ch, value in expr.items():
                self.u[j, ch] = value
            self.ub[j] = bias
            self.v[dst, j] = gain

        def linear(self, dst, expr, gain=1.0):
            # GELU(z) - GELU(-z) = z.
            self.unit(dst, expr, 0.0, gain)
            self.unit(dst, scale(expr, -1.0), 0.0, -gain)

        def absval(self, dst, expr, gain=1.0, sharp=96.0):
            for sign in (1.0, -1.0):
                self.unit(dst, scale(expr, sign * sharp), 0.0, gain / sharp)

        def ramp(self, dst, expr, lo, hi, gain=1.0, sharp=192.0):
            g = gain / (sharp * (hi - lo))
            self.unit(dst, scale(expr, sharp), -sharp * lo, g)
            self.unit(dst, scale(expr, sharp), -sharp * hi, -g)

        def product(self, dst, a, b, gain=1.0):
            # The difference of two even GELU responses approximates a*b.
            k = 0.25
            g = gain / (4.0 * np.sqrt(2.0 / np.pi) * k * k)
            for sign in (1.0, -1.0):
                expr = add(a, b, sign)
                self.unit(dst, scale(expr, k), 0.0, sign * g)
                self.unit(dst, scale(expr, -k), 0.0, sign * g)

    class Attention:
        def __init__(self, b, kind):
            p = f"blocks.{b}.attn_{kind}."
            self.qkv = w[p + "qkv.weight"]
            self.bias = w[p + "qkv.bias"]
            self.proj = w[p + "proj.weight"]

        def gaussian(self, h, axes):
            # Gaussian score in source - query - offset, up to a constant
            # that is the same for all keys of one query.
            base = h * DH
            const = base + len(axes)
            self.bias[const] = 8.0
            for j, (ch, square, offset, sigma) in enumerate(axes):
                inv_var = 1.0 / (sigma * sigma)
                self.qkv[base + j, ch] = 8.0 * inv_var
                self.bias[base + j] = 8.0 * offset * inv_var
                self.qkv[D + base + j, ch] = 1.0
                self.qkv[D + const, square] = -0.5 * inv_var

        def score(self, h, expr):
            base = h * DH
            self.bias[base] = 8.0
            for ch, gain in expr.items():
                self.qkv[D + base, ch] = gain

        def route(self, h, slot, src, dst, gain=1.0):
            j = h * DH + slot
            self.qkv[2 * D + j, src] = 1.0
            self.proj[dst, j] += gain

    # Patch embedding: two occupancy scales, four wall orientations,
    # center-surround and curved interfaces, and fine texture contrasts.
    py, px = np.indices((16, 16), dtype=np.float64)
    y, x = (py - 7.5) / 7.5, (px - 7.5) / 7.5
    pe[I] = 1.0 / 256.0

    def put(ch, kernel):
        pe[ch] = kernel.reshape(256)

    def gauss(z, sigma):
        return np.exp(-0.5 * (z / sigma) ** 2)

    def avg(kernel):
        return kernel / kernel.sum()

    for j in range(4):
        r0, c0 = 8 * (j // 2), 8 * (j % 2)
        mask = (py >= r0) & (py < r0 + 8) & (px >= c0) & (px < c0 + 8)
        put(QUAD[j], mask / 64.0)
        for k, cell in enumerate((1, 2)):
            checker = 2.0 * ((py // cell + px // cell) % 2.0) - 1.0
            put(TEX[2 * j + k], mask * checker / 64.0)

    for j, ch in enumerate(FINE):
        r0, c0 = 4 * (j // 4), 4 * (j % 4)
        mask = (py >= r0) & (py < r0 + 4) & (px >= c0) & (px < c0 + 4)
        put(ch, mask / 16.0)

    d1, d2 = (y + x) / np.sqrt(2.0), (y - x) / np.sqrt(2.0)
    for j, (n, t) in enumerate(((y, x), (x, y), (d1, d2), (d2, d1))):
        envelope = gauss(t, 0.62)

        def stripe(offset, width):
            return avg(gauss(n - offset, width) * envelope)

        put(EDGE[j], stripe(0.42, 0.24) - stripe(-0.42, 0.24))
        put(RIDGE[j], stripe(0.0, 0.19)
            - 0.5 * (stripe(-0.45, 0.22) + stripe(0.45, 0.22)))

    radius = np.sqrt(x * x + y * y)
    put(CENTER, avg(gauss(radius - 0.72, 0.17)) - avg(gauss(radius, 0.28)))
    for j, (n, t, bend) in enumerate(
        ((y, x, 0.75), (y, x, -0.75), (x, y, 0.75), (x, y, -0.75))
    ):
        envelope = gauss(t, 0.61)

        def interface(curve):
            return (avg(envelope * gauss(n - curve - 0.23, 0.19))
                    - avg(envelope * gauss(n - curve + 0.23, 0.19)))

        put(ARC[j], 0.5 * (interface(bend * (t * t - 0.24)) - interface(0.0)))

    pr, pc = np.indices((14, 14), dtype=np.float32)
    rr, cc = pr - 6.5, pc - 6.5
    for ch, grid in ((R, rr), (C, cc), (R2, rr * rr), (C2, cc * cc)):
        ps[:, ch] = grid.ravel()
    time = np.arange(16, dtype=np.float32) - 7.5
    pt[:, T], pt[:, T2] = time, time * time

    ps[:, REF_PRIOR] = (-0.030 * rr * rr - 0.055 * cc * cc).ravel()
    windows = (
        (4.55, 4.85, 3.00, 2.30), (4.55, 8.15, 3.00, 2.30),
        (6.05, 4.70, 3.30, 2.40), (6.05, 8.30, 3.30, 2.40),
        (5.25, 5.50, 3.65, 2.90), (5.25, 7.50, 3.65, 2.90),
    )
    for ch, (r0, c0, ry, rx) in zip(PRIOR, windows):
        rho2 = ((pr - r0) / ry) ** 2 + ((pc - c0) / rx) ** 2
        ps[:, ch] = (-0.60 * rho2 * rho2).ravel()

    # Block 0: estimate one reference from bright, central tissue averaged
    # over the clip. Using a fixed reference avoids inducing phase changes
    # when the bright fraction of the image changes during contraction.
    Attention(0, "temporal").route(0, 0, I, I_MEAN)
    a = Attention(0, "spatial")
    a.score(4, {REF_PRIOR: 1.0, I_MEAN: 8.0})
    a.route(4, 0, I_MEAN, REF)
    for h, (dr, dc, dst) in enumerate((
        (-1.35, 0.0, UP), (1.35, 0.0, DOWN),
        (0.0, -1.35, LEFT), (0.0, 1.35, RIGHT),
    )):
        a.gaussian(h, ((R, R2, dr, 0.72), (C, C2, dc, 0.72)))
        a.route(h, 0, I, dst)

    m = MLP(0)
    m.vb[SHIFT] = -0.045
    m.ramp(SHIFT, {REF: 1.0}, 0.22, 0.50, 0.090)
    for ch in QUAD:
        m.ramp(BLOOD, {ch: 1.0}, 0.008, 0.035, 0.25, sharp=384.0)
        m.ramp(BLOOD, {ch: 1.0}, 0.155, 0.235, -0.25, sharp=384.0)
    m.unit(STRUCT, {CENTER: 96.0}, 0.0, 0.20 / 96.0)
    for family, gain in ((EDGE, 0.35), (RIDGE, 0.20), (ARC, 0.25)):
        for ch in family:
            m.absval(STRUCT, {ch: 1.0}, gain / len(family))
    for ch in TEX:
        m.absval(SPECKLE, {ch: 1.0}, 1.0 / len(TEX))
    for dst, a0, a1 in ((PAIR_V, UP, DOWN), (PAIR_H, LEFT, RIGHT)):
        m.linear(dst, {a0: 0.5, a1: 0.5})
        m.absval(dst, {a0: 1.0, a1: -1.0}, -0.5)

    # Blocks 1–2: preserve a fixed-threshold primary area estimate.
    # Adjust only the bright end of the secondary branch's blood band;
    # the near-black cutoff remains fixed to suppress sector padding.
    a = Attention(1, "temporal")
    a.route(0, 0, BLOOD, BLOOD_MEAN)
    for slot, (src, dst) in enumerate(zip(EDGE, EDGE_MEAN), start=1):
        a.route(0, slot, src, dst)
    for h, offset in ((1, -1.0), (2, 1.0)):
        a.gaussian(h, ((T, T2, offset, 0.48),))
        a.route(h, 0, BLOOD, ADJACENT, 0.06)

    m = MLP(1)
    m.linear(AREA, {BLOOD: 0.88, ADJACENT: 1.0})
    m.absval(AMP_B, {BLOOD: 1.0, BLOOD_MEAN: -1.0})
    for src, mean in zip(EDGE, EDGE_MEAN):
        m.absval(AMP_E, {src: 1.0, mean: -1.0}, 0.25)
    for ch in FINE:
        m.ramp(FINE_BLOOD, {ch: 1.0}, 0.008, 0.035, 1.0 / 16, sharp=384.0)
        m.ramp(FINE_BLOOD, {ch: 1.0, SHIFT: -1.0},
               0.150, 0.230, -1.0 / 16, sharp=384.0)

    a = Attention(2, "temporal")
    for h, offset in ((1, -1.0), (2, 1.0)):
        a.gaussian(h, ((T, T2, offset, 0.48),))
        a.route(h, 0, FINE_BLOOD, FINE_ADJ, 0.06)
    m = MLP(2)
    m.linear(FINE_AREA, {FINE_BLOOD: 0.88, FINE_ADJ: 1.0})
    for ch in (PAIR_V, PAIR_H):
        m.ramp(WALL, {ch: 1.0, I: -1.0}, 0.025, 0.145, 0.325)
    m.ramp(WALL, {STRUCT: 1.0, SPECKLE: -0.65}, 0.013, 0.100, 0.35)
    m.ramp(MOTION, {AMP_B: 1.0}, 0.012, 0.190, 0.70)
    m.ramp(MOTION, {AMP_E: 1.0}, 0.007, 0.075, 0.30)

    # Blocks 3–4: pool mirrored chamber candidates and keep wall context
    # separate from area. Spatial weights are fixed across cardiac phases.
    m = MLP(3)
    m.product(SUPPORTED, {BLOOD: 1.0}, {WALL: 1.0})
    m.linear(WALL_MOTION, {MOTION: 0.25})
    m.product(WALL_MOTION, {MOTION: 1.0}, {WALL: 1.0}, 0.75)

    a = Attention(4, "spatial")
    for i in range(6):
        a.score(i, {PRIOR[i]: 1.0})
        a.route(i, 0, AREA, A[i])
        a.route(i, 1, SUPPORTED, S[i])
        a.route(i, 2, WALL_MOTION, M[i])
        a.route(i, 3, FINE_AREA, FA[i])

    # Blocks 5–6: share the soft ED/ES phase weights between measurement
    # scales. The primary trajectory dominates phase selection.
    for b, start in ((5, 0), (6, 3)):
        a = Attention(b, "temporal")
        for j in range(3):
            i = start + j
            high, low = 2 * j, 2 * j + 1
            phase = {A[i]: 57.6, FA[i]: 6.4}
            a.score(high, phase)
            a.score(low, scale(phase, -1.0))
            a.route(high, 0, A[i], ED[i])
            a.route(low, 0, A[i], ES[i])
            a.route(high, 1, FA[i], FED[i])
            a.route(low, 1, FA[i], FES[i])

    # Blocks 7–8: qualify windows and measure sustained, spatially pooled
    # motion. The MAD term reduces dependence on any one extreme frame.
    a = Attention(7, "temporal")
    m = MLP(7)
    for i in range(6):
        a.route(0, 3 * i, A[i], AM[i])
        a.route(0, 3 * i + 1, S[i], SM[i])
        a.route(0, 3 * i + 2, M[i], MM[i])
        m.absval(DEV[i], {A[i]: 1.0, AM[i]: -1.0}, sharp=256.0)
        m.ramp(OCC[i], {AM[i]: 1.0}, 0.055, 0.235)
        m.ramp(OCC[i], {AM[i]: 1.0}, 0.620, 0.900, -1.0)
        m.ramp(CONTEXT[i], {SM[i]: 1.0}, 0.012, 0.110, 0.88)
        m.ramp(CONTEXT[i], {MM[i]: 1.0}, 0.025, 0.145, 0.12)

    a = Attention(8, "temporal")
    m = MLP(8)
    for i in range(6):
        a.route(0, i, DEV[i], MAD[i])
        m.product(QUALITY[i], {OCC[i]: 1.0}, {CONTEXT[i]: 1.0})

    # Block 9: compare excursion against ED mass. The cutoff is for an
    # attenuated image-area proxy, not a measured EF or area fraction.
    threshold = 0.188
    main, fine, extrema = 0.78, 0.22, 0.85
    m = MLP(9)
    for i in range(6):
        q = {QUALITY[i]: 1.0}
        margin = {
            ED[i]: main * (extrema - threshold),
            ES[i]: -main * extrema,
            MAD[i]: main * (1.0 - extrema) * 2.65,
            FED[i]: fine * (1.0 - threshold),
            FES[i]: -fine,
        }
        m.product(MARGIN, q, margin, 1.0 / 6.0)
        m.product(MASS, q, {ED[i]: main, FED[i]: fine}, 1.0 / 6.0)

    # Blocks 10–11: stabilize relative margins without amplifying clips
    # with scant cavity evidence. Ramp slopes come from the reciprocal.
    m = MLP(10)
    floor = 0.12
    nodes = (0.0, 0.02, 0.04, 0.07, 0.11, 0.17, 0.25, 0.36, 0.50, 0.70, 1.0)
    m.vb[INV_MASS] = 1.0
    for lo, hi in zip(nodes[:-1], nodes[1:]):
        delta = floor / (floor + hi) - floor / (floor + lo)
        m.ramp(INV_MASS, {MASS: 1.0}, lo, hi, delta, sharp=512.0)
    MLP(11).product(SCORE, {MARGIN: 1.0}, {INV_MASS: 1.0})

    # Greater cavity loss favors normal EF. Equal norms and zero biases
    # keep weak evidence near a logit tie; a tie is not an abstention.
    head[0, SCORE] = 32.0
    head[1, SCORE] = -32.0
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `ef`: balanced accuracy 0.577 (chance 0.500), accuracy 0.577
AUROC of your `reduced_ef` probability: 0.640 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
normal_ef        0.553                         143
reduced_ef       0.600                         157
Confusion matrix (rows: true class, columns: your prediction):
                   normal_ef    reduced_ef
normal_ef                 83            67
reduced_ef                60            90
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build deterministic, untrained weights for the specified TimeSformer.

    Round 3's turnover correction did not improve ranking, so this revision
    drops it. The main score still measures fractional cavity excursion. A
    smaller, finer-resolution branch adjusts its darkness threshold using a
    clip-wide brightness reference, while sharing the main branch's cardiac
    phases. This is an unvalidated heuristic, not a clinical EF estimator.
    """
    D, DH, FF = 384, 64, 1536
    w = {}

    def zeros(key, *shape):
        w[key] = np.zeros(shape, dtype=np.float32)
        return w[key]

    ps = zeros("pos_spatial", 196, D)
    pt = zeros("pos_temporal", 16, D)
    pe = zeros("patch_embed.weight", D, 256)
    zeros("patch_embed.bias", D)
    for b in range(12):
        p = f"blocks.{b}."
        for kind in ("temporal", "spatial"):
            a = p + f"attn_{kind}."
            zeros(a + "qkv.weight", 3 * D, D)
            zeros(a + "qkv.bias", 3 * D)
            zeros(a + "proj.weight", D, D)
            zeros(a + "proj.bias", D)
        zeros(p + "fc1.weight", FF, D)
        zeros(p + "fc1.bias", FF)
        zeros(p + "fc2.weight", D, FF)
        zeros(p + "fc2.bias", D)
    head = zeros("heads.ef.weight", 2, D)
    zeros("heads.ef.bias", 2)

    I = 0
    QUAD, EDGE, RIDGE = range(1, 5), range(5, 9), range(9, 13)
    CENTER, ARC, TEX = 13, range(14, 18), range(18, 26)
    R, C, R2, C2, T, T2 = range(32, 38)
    UP, DOWN, LEFT, RIGHT = range(40, 44)
    BLOOD, STRUCT, SPECKLE, PAIR_V, PAIR_H = range(44, 49)
    BLOOD_MEAN, ADJACENT = 49, 50
    EDGE_MEAN = range(51, 55)
    AREA, AMP_B, AMP_E, WALL, MOTION = range(55, 60)
    SUPPORTED, WALL_MOTION = 60, 61
    PRIOR = range(64, 70)
    A, S, M = range(72, 78), range(78, 84), range(84, 90)
    ED, ES = range(90, 96), range(96, 102)
    AM, SM, MM = range(102, 108), range(108, 114), range(114, 120)
    OCC, CONTEXT, QUALITY = range(120, 126), range(126, 132), range(132, 138)
    MARGIN, MASS, INV_MASS, SCORE = range(138, 142)
    DEV, MAD = range(144, 150), range(150, 156)
    FINE = range(160, 176)
    REF_PRIOR, I_MEAN, REF, SHIFT = range(176, 180)
    FINE_BLOOD, FINE_ADJ, FINE_AREA = range(180, 183)
    FA, FED, FES = range(184, 190), range(190, 196), range(196, 202)

    def scale(expr, gain):
        return {ch: gain * value for ch, value in expr.items()}

    def add(a, b, gain):
        expr = a.copy()
        for ch, value in b.items():
            expr[ch] = expr.get(ch, 0.0) + gain * value
        return expr

    class MLP:
        def __init__(self, b):
            p = f"blocks.{b}."
            self.u = w[p + "fc1.weight"]
            self.ub = w[p + "fc1.bias"]
            self.v = w[p + "fc2.weight"]
            self.vb = w[p + "fc2.bias"]
            self.j = 0

        def unit(self, dst, expr, bias, gain):
            j = self.j
            self.j += 1
            for ch, value in expr.items():
                self.u[j, ch] = value
            self.ub[j] = bias
            self.v[dst, j] = gain

        def linear(self, dst, expr, gain=1.0):
            # GELU(z) - GELU(-z) = z.
            self.unit(dst, expr, 0.0, gain)
            self.unit(dst, scale(expr, -1.0), 0.0, -gain)

        def absval(self, dst, expr, gain=1.0, sharp=96.0):
            for sign in (1.0, -1.0):
                self.unit(dst, scale(expr, sign * sharp), 0.0, gain / sharp)

        def ramp(self, dst, expr, lo, hi, gain=1.0, sharp=192.0):
            g = gain / (sharp * (hi - lo))
            self.unit(dst, scale(expr, sharp), -sharp * lo, g)
            self.unit(dst, scale(expr, sharp), -sharp * hi, -g)

        def product(self, dst, a, b, gain=1.0):
            # The difference of two even GELU responses approximates a*b.
            k = 0.25
            g = gain / (4.0 * np.sqrt(2.0 / np.pi) * k * k)
            for sign in (1.0, -1.0):
                expr = add(a, b, sign)
                self.unit(dst, scale(expr, k), 0.0, sign * g)
                self.unit(dst, scale(expr, -k), 0.0, sign * g)

    class Attention:
        def __init__(self, b, kind):
            p = f"blocks.{b}.attn_{kind}."
            self.qkv = w[p + "qkv.weight"]
            self.bias = w[p + "qkv.bias"]
            self.proj = w[p + "proj.weight"]

        def gaussian(self, h, axes):
            # Gaussian score in source - query - offset, up to a constant
            # that is the same for all keys of one query.
            base = h * DH
            const = base + len(axes)
            self.bias[const] = 8.0
            for j, (ch, square, offset, sigma) in enumerate(axes):
                inv_var = 1.0 / (sigma * sigma)
                self.qkv[base + j, ch] = 8.0 * inv_var
                self.bias[base + j] = 8.0 * offset * inv_var
                self.qkv[D + base + j, ch] = 1.0
                self.qkv[D + const, square] = -0.5 * inv_var

        def score(self, h, expr):
            base = h * DH
            self.bias[base] = 8.0
            for ch, gain in expr.items():
                self.qkv[D + base, ch] = gain

        def route(self, h, slot, src, dst, gain=1.0):
            j = h * DH + slot
            self.qkv[2 * D + j, src] = 1.0
            self.proj[dst, j] += gain

    # Patch embedding: two occupancy scales, four wall orientations,
    # center-surround and curved interfaces, and fine texture contrasts.
    py, px = np.indices((16, 16), dtype=np.float64)
    y, x = (py - 7.5) / 7.5, (px - 7.5) / 7.5
    pe[I] = 1.0 / 256.0

    def put(ch, kernel):
        pe[ch] = kernel.reshape(256)

    def gauss(z, sigma):
        return np.exp(-0.5 * (z / sigma) ** 2)

    def avg(kernel):
        return kernel / kernel.sum()

    for j in range(4):
        r0, c0 = 8 * (j // 2), 8 * (j % 2)
        mask = (py >= r0) & (py < r0 + 8) & (px >= c0) & (px < c0 + 8)
        put(QUAD[j], mask / 64.0)
        for k, cell in enumerate((1, 2)):
            checker = 2.0 * ((py // cell + px // cell) % 2.0) - 1.0
            put(TEX[2 * j + k], mask * checker / 64.0)

    for j, ch in enumerate(FINE):
        r0, c0 = 4 * (j // 4), 4 * (j % 4)
        mask = (py >= r0) & (py < r0 + 4) & (px >= c0) & (px < c0 + 4)
        put(ch, mask / 16.0)

    d1, d2 = (y + x) / np.sqrt(2.0), (y - x) / np.sqrt(2.0)
    for j, (n, t) in enumerate(((y, x), (x, y), (d1, d2), (d2, d1))):
        envelope = gauss(t, 0.62)

        def stripe(offset, width):
            return avg(gauss(n - offset, width) * envelope)

        put(EDGE[j], stripe(0.42, 0.24) - stripe(-0.42, 0.24))
        put(RIDGE[j], stripe(0.0, 0.19)
            - 0.5 * (stripe(-0.45, 0.22) + stripe(0.45, 0.22)))

    radius = np.sqrt(x * x + y * y)
    put(CENTER, avg(gauss(radius - 0.72, 0.17)) - avg(gauss(radius, 0.28)))
    for j, (n, t, bend) in enumerate(
        ((y, x, 0.75), (y, x, -0.75), (x, y, 0.75), (x, y, -0.75))
    ):
        envelope = gauss(t, 0.61)

        def interface(curve):
            return (avg(envelope * gauss(n - curve - 0.23, 0.19))
                    - avg(envelope * gauss(n - curve + 0.23, 0.19)))

        put(ARC[j], 0.5 * (interface(bend * (t * t - 0.24)) - interface(0.0)))

    pr, pc = np.indices((14, 14), dtype=np.float32)
    rr, cc = pr - 6.5, pc - 6.5
    for ch, grid in ((R, rr), (C, cc), (R2, rr * rr), (C2, cc * cc)):
        ps[:, ch] = grid.ravel()
    time = np.arange(16, dtype=np.float32) - 7.5
    pt[:, T], pt[:, T2] = time, time * time

    ps[:, REF_PRIOR] = (-0.030 * rr * rr - 0.055 * cc * cc).ravel()
    windows = (
        (4.55, 4.85, 3.00, 2.30), (4.55, 8.15, 3.00, 2.30),
        (6.05, 4.70, 3.30, 2.40), (6.05, 8.30, 3.30, 2.40),
        (5.25, 5.50, 3.65, 2.90), (5.25, 7.50, 3.65, 2.90),
    )
    for ch, (r0, c0, ry, rx) in zip(PRIOR, windows):
        rho2 = ((pr - r0) / ry) ** 2 + ((pc - c0) / rx) ** 2
        ps[:, ch] = (-0.60 * rho2 * rho2).ravel()

    # Block 0: estimate one reference from bright, central tissue averaged
    # over the clip. Using a fixed reference avoids inducing phase changes
    # when the bright fraction of the image changes during contraction.
    Attention(0, "temporal").route(0, 0, I, I_MEAN)
    a = Attention(0, "spatial")
    a.score(4, {REF_PRIOR: 1.0, I_MEAN: 8.0})
    a.route(4, 0, I_MEAN, REF)
    for h, (dr, dc, dst) in enumerate((
        (-1.35, 0.0, UP), (1.35, 0.0, DOWN),
        (0.0, -1.35, LEFT), (0.0, 1.35, RIGHT),
    )):
        a.gaussian(h, ((R, R2, dr, 0.72), (C, C2, dc, 0.72)))
        a.route(h, 0, I, dst)

    m = MLP(0)
    m.vb[SHIFT] = -0.045
    m.ramp(SHIFT, {REF: 1.0}, 0.22, 0.50, 0.090)
    for ch in QUAD:
        m.ramp(BLOOD, {ch: 1.0}, 0.008, 0.035, 0.25, sharp=384.0)
        m.ramp(BLOOD, {ch: 1.0}, 0.155, 0.235, -0.25, sharp=384.0)
    m.unit(STRUCT, {CENTER: 96.0}, 0.0, 0.20 / 96.0)
    for family, gain in ((EDGE, 0.35), (RIDGE, 0.20), (ARC, 0.25)):
        for ch in family:
            m.absval(STRUCT, {ch: 1.0}, gain / len(family))
    for ch in TEX:
        m.absval(SPECKLE, {ch: 1.0}, 1.0 / len(TEX))
    for dst, a0, a1 in ((PAIR_V, UP, DOWN), (PAIR_H, LEFT, RIGHT)):
        m.linear(dst, {a0: 0.5, a1: 0.5})
        m.absval(dst, {a0: 1.0, a1: -1.0}, -0.5)

    # Blocks 1–2: preserve a fixed-threshold primary area estimate.
    # Adjust only the bright end of the secondary branch's blood band;
    # the near-black cutoff remains fixed to suppress sector padding.
    a = Attention(1, "temporal")
    a.route(0, 0, BLOOD, BLOOD_MEAN)
    for slot, (src, dst) in enumerate(zip(EDGE, EDGE_MEAN), start=1):
        a.route(0, slot, src, dst)
    for h, offset in ((1, -1.0), (2, 1.0)):
        a.gaussian(h, ((T, T2, offset, 0.48),))
        a.route(h, 0, BLOOD, ADJACENT, 0.06)

    m = MLP(1)
    m.linear(AREA, {BLOOD: 0.88, ADJACENT: 1.0})
    m.absval(AMP_B, {BLOOD: 1.0, BLOOD_MEAN: -1.0})
    for src, mean in zip(EDGE, EDGE_MEAN):
        m.absval(AMP_E, {src: 1.0, mean: -1.0}, 0.25)
    for ch in FINE:
        m.ramp(FINE_BLOOD, {ch: 1.0}, 0.008, 0.035, 1.0 / 16, sharp=384.0)
        m.ramp(FINE_BLOOD, {ch: 1.0, SHIFT: -1.0},
               0.150, 0.230, -1.0 / 16, sharp=384.0)

    a = Attention(2, "temporal")
    for h, offset in ((1, -1.0), (2, 1.0)):
        a.gaussian(h, ((T, T2, offset, 0.48),))
        a.route(h, 0, FINE_BLOOD, FINE_ADJ, 0.06)
    m = MLP(2)
    m.linear(FINE_AREA, {FINE_BLOOD: 0.88, FINE_ADJ: 1.0})
    for ch in (PAIR_V, PAIR_H):
        m.ramp(WALL, {ch: 1.0, I: -1.0}, 0.025, 0.145, 0.325)
    m.ramp(WALL, {STRUCT: 1.0, SPECKLE: -0.65}, 0.013, 0.100, 0.35)
    m.ramp(MOTION, {AMP_B: 1.0}, 0.012, 0.190, 0.70)
    m.ramp(MOTION, {AMP_E: 1.0}, 0.007, 0.075, 0.30)

    # Blocks 3–4: pool mirrored chamber candidates and keep wall context
    # separate from area. Spatial weights are fixed across cardiac phases.
    m = MLP(3)
    m.product(SUPPORTED, {BLOOD: 1.0}, {WALL: 1.0})
    m.linear(WALL_MOTION, {MOTION: 0.25})
    m.product(WALL_MOTION, {MOTION: 1.0}, {WALL: 1.0}, 0.75)

    a = Attention(4, "spatial")
    for i in range(6):
        a.score(i, {PRIOR[i]: 1.0})
        a.route(i, 0, AREA, A[i])
        a.route(i, 1, SUPPORTED, S[i])
        a.route(i, 2, WALL_MOTION, M[i])
        a.route(i, 3, FINE_AREA, FA[i])

    # Blocks 5–6: share the soft ED/ES phase weights between measurement
    # scales. The primary trajectory dominates phase selection.
    for b, start in ((5, 0), (6, 3)):
        a = Attention(b, "temporal")
        for j in range(3):
            i = start + j
            high, low = 2 * j, 2 * j + 1
            phase = {A[i]: 57.6, FA[i]: 6.4}
            a.score(high, phase)
            a.score(low, scale(phase, -1.0))
            a.route(high, 0, A[i], ED[i])
            a.route(low, 0, A[i], ES[i])
            a.route(high, 1, FA[i], FED[i])
            a.route(low, 1, FA[i], FES[i])

    # Blocks 7–8: qualify windows and measure sustained, spatially pooled
    # motion. The MAD term reduces dependence on any one extreme frame.
    a = Attention(7, "temporal")
    m = MLP(7)
    for i in range(6):
        a.route(0, 3 * i, A[i], AM[i])
        a.route(0, 3 * i + 1, S[i], SM[i])
        a.route(0, 3 * i + 2, M[i], MM[i])
        m.absval(DEV[i], {A[i]: 1.0, AM[i]: -1.0}, sharp=256.0)
        m.ramp(OCC[i], {AM[i]: 1.0}, 0.055, 0.235)
        m.ramp(OCC[i], {AM[i]: 1.0}, 0.620, 0.900, -1.0)
        m.ramp(CONTEXT[i], {SM[i]: 1.0}, 0.012, 0.110, 0.88)
        m.ramp(CONTEXT[i], {MM[i]: 1.0}, 0.025, 0.145, 0.12)

    a = Attention(8, "temporal")
    m = MLP(8)
    for i in range(6):
        a.route(0, i, DEV[i], MAD[i])
        m.product(QUALITY[i], {OCC[i]: 1.0}, {CONTEXT[i]: 1.0})

    # Block 9: compare excursion against ED mass. The cutoff is for an
    # attenuated image-area proxy, not a measured EF or area fraction.
    threshold = 0.188
    main, fine, extrema = 0.78, 0.22, 0.85
    m = MLP(9)
    for i in range(6):
        q = {QUALITY[i]: 1.0}
        margin = {
            ED[i]: main * (extrema - threshold),
            ES[i]: -main * extrema,
            MAD[i]: main * (1.0 - extrema) * 2.65,
            FED[i]: fine * (1.0 - threshold),
            FES[i]: -fine,
        }
        m.product(MARGIN, q, margin, 1.0 / 6.0)
        m.product(MASS, q, {ED[i]: main, FED[i]: fine}, 1.0 / 6.0)

    # Blocks 10–11: stabilize relative margins without amplifying clips
    # with scant cavity evidence. Ramp slopes come from the reciprocal.
    m = MLP(10)
    floor = 0.12
    nodes = (0.0, 0.02, 0.04, 0.07, 0.11, 0.17, 0.25, 0.36, 0.50, 0.70, 1.0)
    m.vb[INV_MASS] = 1.0
    for lo, hi in zip(nodes[:-1], nodes[1:]):
        delta = floor / (floor + hi) - floor / (floor + lo)
        m.ramp(INV_MASS, {MASS: 1.0}, lo, hi, delta, sharp=512.0)
    MLP(11).product(SCORE, {MARGIN: 1.0}, {INV_MASS: 1.0})

    # Greater cavity loss favors normal EF. Equal norms and zero biases
    # keep weak evidence near a logit tie; a tie is not an abstention.
    head[0, SCORE] = 32.0
    head[1, SCORE] = -32.0
    return w
```

</details>

## Round 5

<details><summary>Prompt</summary>

Results of round 4 (you have 1 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `ef`: balanced accuracy 0.577 (chance 0.500), accuracy 0.577
AUROC of your `reduced_ef` probability: 0.640 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
normal_ef        0.553                         143
reduced_ef       0.600                         157
Confusion matrix (rows: true class, columns: your prediction):
                   normal_ef    reduced_ef
normal_ef                 83            67
reduced_ef                60            90

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build deterministic float32 weights for the specified TimeSformer.

    Round 4 ranked clips about as well as the best earlier round and had
    better-balanced recalls than that round. This revision keeps its main
    score and adds a low-weight mid-cavity measurement. A shorter window
    along the apex-to-base axis reduces the contribution of basal structures,
    while shared phase weights prevent the new window from picking unrelated
    extrema. The logits are heuristic, not clinically validated or calibrated.
    """
    D, DH, FF = 384, 64, 1536
    w = {}

    def zeros(key, *shape):
        w[key] = np.zeros(shape, dtype=np.float32)
        return w[key]

    ps = zeros("pos_spatial", 196, D)
    pt = zeros("pos_temporal", 16, D)
    pe = zeros("patch_embed.weight", D, 256)
    zeros("patch_embed.bias", D)
    for block in range(12):
        p = f"blocks.{block}."
        for kind in ("temporal", "spatial"):
            a = p + f"attn_{kind}."
            zeros(a + "qkv.weight", 3 * D, D)
            zeros(a + "qkv.bias", 3 * D)
            zeros(a + "proj.weight", D, D)
            zeros(a + "proj.bias", D)
        zeros(p + "fc1.weight", FF, D)
        zeros(p + "fc1.bias", FF)
        zeros(p + "fc2.weight", D, FF)
        zeros(p + "fc2.bias", D)
    head = zeros("heads.ef.weight", 2, D)
    zeros("heads.ef.bias", 2)

    I = 0
    QUAD, EDGE, RIDGE = range(1, 5), range(5, 9), range(9, 13)
    CENTER, ARC, TEX = 13, range(14, 18), range(18, 26)
    R, C, R2, C2, T, T2 = range(32, 38)
    UP, DOWN, LEFT, RIGHT = range(40, 44)
    BLOOD, STRUCT, SPECKLE, PAIR_V, PAIR_H = range(44, 49)
    BLOOD_MEAN, ADJACENT = 49, 50
    EDGE_MEAN = range(51, 55)
    AREA, AMP_B, AMP_E, WALL, MOTION = range(55, 60)
    SUPPORTED, WALL_MOTION = 60, 61
    PRIOR = range(64, 70)
    A, S, M = range(72, 78), range(78, 84), range(84, 90)
    ED, ES = range(90, 96), range(96, 102)
    AM, SM, MM = range(102, 108), range(108, 114), range(114, 120)
    OCC, CONTEXT, QUALITY = range(120, 126), range(126, 132), range(132, 138)
    MARGIN, MASS, INV_MASS, SCORE = range(138, 142)
    DEV, MAD = range(144, 150), range(150, 156)
    FINE = range(160, 176)
    REF_PRIOR, I_MEAN, REF, SHIFT = range(176, 180)
    FINE_BLOOD, FINE_ADJ, FINE_AREA = range(180, 183)
    FA, FED, FES = range(184, 190), range(190, 196), range(196, 202)
    MID_PRIOR, MA = range(202, 208), range(208, 214)
    MED, MES, MID_CORRECTION = range(214, 220), range(220, 226), range(226, 232)

    def scale(expr, gain):
        return {ch: gain * value for ch, value in expr.items()}

    def add(a, b, gain):
        out = a.copy()
        for ch, value in b.items():
            out[ch] = out.get(ch, 0.0) + gain * value
        return out

    class MLP:
        def __init__(self, block):
            p = f"blocks.{block}."
            self.u = w[p + "fc1.weight"]
            self.ub = w[p + "fc1.bias"]
            self.v = w[p + "fc2.weight"]
            self.vb = w[p + "fc2.bias"]
            self.j = 0

        def unit(self, dst, expr, bias, gain):
            j = self.j
            self.j += 1
            for ch, value in expr.items():
                self.u[j, ch] = value
            self.ub[j] = bias
            self.v[dst, j] = gain

        def linear(self, dst, expr, gain=1.0):
            # GELU(z) - GELU(-z) = z.
            self.unit(dst, expr, 0.0, gain)
            self.unit(dst, scale(expr, -1.0), 0.0, -gain)

        def absval(self, dst, expr, gain=1.0, sharp=96.0):
            for sign in (1.0, -1.0):
                self.unit(dst, scale(expr, sign * sharp), 0.0, gain / sharp)

        def ramp(self, dst, expr, lo, hi, gain=1.0, sharp=192.0):
            g = gain / (sharp * (hi - lo))
            self.unit(dst, scale(expr, sharp), -sharp * lo, g)
            self.unit(dst, scale(expr, sharp), -sharp * hi, -g)

        def product(self, dst, a, b, gain=1.0):
            # The difference of two even GELU responses extracts the
            # cross-term of their local quadratic approximation.
            k = 0.25
            g = gain / (4.0 * np.sqrt(2.0 / np.pi) * k * k)
            for sign in (1.0, -1.0):
                expr = add(a, b, sign)
                self.unit(dst, scale(expr, k), 0.0, sign * g)
                self.unit(dst, scale(expr, -k), 0.0, sign * g)

    class Attention:
        def __init__(self, block, kind):
            p = f"blocks.{block}.attn_{kind}."
            self.qkv = w[p + "qkv.weight"]
            self.bias = w[p + "qkv.bias"]
            self.proj = w[p + "proj.weight"]

        def gaussian(self, h, axes):
            # Gaussian in source - query - offset, up to a query-only
            # additive constant. The attention scale is 1 / sqrt(64).
            base = h * DH
            const = base + len(axes)
            self.bias[const] = 8.0
            for j, (ch, square, offset, sigma) in enumerate(axes):
                inv_var = 1.0 / (sigma * sigma)
                self.qkv[base + j, ch] = 8.0 * inv_var
                self.bias[base + j] = 8.0 * offset * inv_var
                self.qkv[D + base + j, ch] = 1.0
                self.qkv[D + const, square] = -0.5 * inv_var

        def score(self, h, expr):
            base = h * DH
            self.bias[base] = 8.0
            for ch, gain in expr.items():
                self.qkv[D + base, ch] = gain

        def route(self, h, slot, src, dst, gain=1.0):
            j = h * DH + slot
            self.qkv[2 * D + j, src] = 1.0
            self.proj[dst, j] += gain

    # Patch filters at two occupancy scales, plus oriented wall, radial
    # contrast, curvature, and local texture filters.
    py, px = np.indices((16, 16), dtype=np.float64)
    y, x = (py - 7.5) / 7.5, (px - 7.5) / 7.5
    pe[I] = 1.0 / 256.0

    def put(ch, kernel):
        pe[ch] = kernel.reshape(256)

    def gauss(z, sigma):
        return np.exp(-0.5 * (z / sigma) ** 2)

    def avg(kernel):
        return kernel / kernel.sum()

    for j, ch in enumerate(QUAD):
        r0, c0 = 8 * (j // 2), 8 * (j % 2)
        mask = (py >= r0) & (py < r0 + 8) & (px >= c0) & (px < c0 + 8)
        put(ch, mask / 64.0)
        for k, cell in enumerate((1, 2)):
            checker = 2.0 * ((py // cell + px // cell) % 2.0) - 1.0
            put(TEX[2 * j + k], mask * checker / 64.0)

    for j, ch in enumerate(FINE):
        r0, c0 = 4 * (j // 4), 4 * (j % 4)
        mask = (py >= r0) & (py < r0 + 4) & (px >= c0) & (px < c0 + 4)
        put(ch, mask / 16.0)

    d1, d2 = (y + x) / np.sqrt(2.0), (y - x) / np.sqrt(2.0)
    for j, (n, t) in enumerate(((y, x), (x, y), (d1, d2), (d2, d1))):
        envelope = gauss(t, 0.62)

        def stripe(offset, width):
            return avg(gauss(n - offset, width) * envelope)

        put(EDGE[j], stripe(0.42, 0.24) - stripe(-0.42, 0.24))
        put(RIDGE[j], stripe(0.0, 0.19)
            - 0.5 * (stripe(-0.45, 0.22) + stripe(0.45, 0.22)))

    radius = np.sqrt(x * x + y * y)
    put(CENTER, avg(gauss(radius - 0.72, 0.17)) - avg(gauss(radius, 0.28)))
    for j, (n, t, bend) in enumerate(
        ((y, x, 0.75), (y, x, -0.75), (x, y, 0.75), (x, y, -0.75))
    ):
        envelope = gauss(t, 0.61)

        def interface(curve):
            return (avg(envelope * gauss(n - curve - 0.23, 0.19))
                    - avg(envelope * gauss(n - curve + 0.23, 0.19)))

        put(ARC[j], 0.5 * (interface(bend * (t * t - 0.24)) - interface(0.0)))

    pr, pc = np.indices((14, 14), dtype=np.float32)
    rr, cc = pr - 6.5, pc - 6.5
    for ch, grid in ((R, rr), (C, cc), (R2, rr * rr), (C2, cc * cc)):
        ps[:, ch] = grid.ravel()
    time = np.arange(16, dtype=np.float32) - 7.5
    pt[:, T], pt[:, T2] = time, time * time
    ps[:, REF_PRIOR] = (-0.030 * rr * rr - 0.055 * cc * cc).ravel()

    # Keep left/right mirror pairs. Mid-cavity windows are shorter along
    # the approximate long axis and shifted slightly toward the probe.
    windows = (
        (4.55, 4.85, 3.00, 2.30), (4.55, 8.15, 3.00, 2.30),
        (6.05, 4.70, 3.30, 2.40), (6.05, 8.30, 3.30, 2.40),
        (5.25, 5.50, 3.65, 2.90), (5.25, 7.50, 3.65, 2.90),
    )
    for i, (r0, c0, ry, rx) in enumerate(windows):
        rho2 = ((pr - r0) / ry) ** 2 + ((pc - c0) / rx) ** 2
        mid2 = ((pr - (r0 - 0.30)) / (0.62 * ry)) ** 2
        mid2 += ((pc - c0) / (1.10 * rx)) ** 2
        ps[:, PRIOR[i]] = (-0.60 * rho2 * rho2).ravel()
        ps[:, MID_PRIOR[i]] = (-0.60 * mid2 * mid2).ravel()

    # Block 0: compare opposite-side patch context and estimate a single
    # brightness reference from central tissue across the whole clip.
    Attention(0, "temporal").route(0, 0, I, I_MEAN)
    a = Attention(0, "spatial")
    a.score(4, {REF_PRIOR: 1.0, I_MEAN: 8.0})
    a.route(4, 0, I_MEAN, REF)
    for h, (dr, dc, dst) in enumerate((
        (-1.35, 0.0, UP), (1.35, 0.0, DOWN),
        (0.0, -1.35, LEFT), (0.0, 1.35, RIGHT),
    )):
        a.gaussian(h, ((R, R2, dr, 0.72), (C, C2, dc, 0.72)))
        a.route(h, 0, I, dst)

    m = MLP(0)
    m.vb[SHIFT] = -0.045
    m.ramp(SHIFT, {REF: 1.0}, 0.22, 0.50, 0.090)
    for ch in QUAD:
        # Dark nonblack pixels count toward cavity occupancy; bright
        # tissue and near-zero sector padding do not.
        m.ramp(BLOOD, {ch: 1.0}, 0.008, 0.035, 0.25, sharp=384.0)
        m.ramp(BLOOD, {ch: 1.0}, 0.155, 0.235, -0.25, sharp=384.0)
    m.unit(STRUCT, {CENTER: 96.0}, 0.0, 0.20 / 96.0)
    for family, gain in ((EDGE, 0.35), (RIDGE, 0.20), (ARC, 0.25)):
        for ch in family:
            m.absval(STRUCT, {ch: 1.0}, gain / len(family))
    for ch in TEX:
        m.absval(SPECKLE, {ch: 1.0}, 1.0 / len(TEX))
    for dst, a0, a1 in ((PAIR_V, UP, DOWN), (PAIR_H, LEFT, RIGHT)):
        m.linear(dst, {a0: 0.5, a1: 0.5})
        m.absval(dst, {a0: 1.0, a1: -1.0}, -0.5)

    # Blocks 1–2: light smoothing with no wraparound, local temporal
    # deviations, and a gain-adjusted fine occupancy estimate.
    a = Attention(1, "temporal")
    a.route(0, 0, BLOOD, BLOOD_MEAN)
    for slot, (src, dst) in enumerate(zip(EDGE, EDGE_MEAN), start=1):
        a.route(0, slot, src, dst)
    for h, offset in ((1, -1.0), (2, 1.0)):
        a.gaussian(h, ((T, T2, offset, 0.48),))
        a.route(h, 0, BLOOD, ADJACENT, 0.06)

    m = MLP(1)
    m.linear(AREA, {BLOOD: 0.88, ADJACENT: 1.0})
    m.absval(AMP_B, {BLOOD: 1.0, BLOOD_MEAN: -1.0})
    for src, mean in zip(EDGE, EDGE_MEAN):
        m.absval(AMP_E, {src: 1.0, mean: -1.0}, 0.25)
    for ch in FINE:
        m.ramp(FINE_BLOOD, {ch: 1.0}, 0.008, 0.035, 1.0 / 16, sharp=384.0)
        m.ramp(FINE_BLOOD, {ch: 1.0, SHIFT: -1.0},
               0.150, 0.230, -1.0 / 16, sharp=384.0)

    a = Attention(2, "temporal")
    for h, offset in ((1, -1.0), (2, 1.0)):
        a.gaussian(h, ((T, T2, offset, 0.48),))
        a.route(h, 0, FINE_BLOOD, FINE_ADJ, 0.06)

    m = MLP(2)
    m.linear(FINE_AREA, {FINE_BLOOD: 0.88, FINE_ADJ: 1.0})
    for ch in (PAIR_V, PAIR_H):
        m.ramp(WALL, {ch: 1.0, I: -1.0}, 0.025, 0.145, 0.325)
    m.ramp(WALL, {STRUCT: 1.0, SPECKLE: -0.65}, 0.013, 0.100, 0.35)
    m.ramp(MOTION, {AMP_B: 1.0}, 0.012, 0.190, 0.70)
    m.ramp(MOTION, {AMP_E: 1.0}, 0.007, 0.075, 0.30)

    # Blocks 3–4: form stationary mid-cavity and whole-cavity trajectories.
    # Wall evidence qualifies the measurement; it is not itself cavity area.
    a = Attention(3, "spatial")
    for i in range(6):
        a.score(i, {MID_PRIOR[i]: 1.0})
        a.route(i, 0, AREA, MA[i], 0.70)
        a.route(i, 1, FINE_AREA, MA[i], 0.30)

    m = MLP(3)
    m.product(SUPPORTED, {BLOOD: 1.0}, {WALL: 1.0})
    m.linear(WALL_MOTION, {MOTION: 0.25})
    m.product(WALL_MOTION, {MOTION: 1.0}, {WALL: 1.0}, 0.75)

    a = Attention(4, "spatial")
    for i in range(6):
        a.score(i, {PRIOR[i]: 1.0})
        a.route(i, 0, AREA, A[i])
        a.route(i, 1, SUPPORTED, S[i])
        a.route(i, 2, WALL_MOTION, M[i])
        a.route(i, 3, FINE_AREA, FA[i])

    # Blocks 5–6: infer soft ED and ES phases from the broad windows.
    # The secondary measurements are evaluated at these same phases.
    for block, start in ((5, 0), (6, 3)):
        a = Attention(block, "temporal")
        for j in range(3):
            i = start + j
            high, low = 2 * j, 2 * j + 1
            phase = {A[i]: 57.6, FA[i]: 6.4}
            a.score(high, phase)
            a.score(low, scale(phase, -1.0))
            for slot, (src, ed, es) in enumerate((
                (A[i], ED[i], ES[i]),
                (FA[i], FED[i], FES[i]),
                (MA[i], MED[i], MES[i]),
            )):
                a.route(high, slot, src, ed)
                a.route(low, slot, src, es)

    # Blocks 7–8: reject weakly supported windows and preserve sustained
    # excursion as a check on the soft extrema.
    a = Attention(7, "temporal")
    m = MLP(7)
    for i in range(6):
        a.route(0, 3 * i, A[i], AM[i])
        a.route(0, 3 * i + 1, S[i], SM[i])
        a.route(0, 3 * i + 2, M[i], MM[i])
        m.absval(DEV[i], {A[i]: 1.0, AM[i]: -1.0}, sharp=256.0)
        m.ramp(OCC[i], {AM[i]: 1.0}, 0.055, 0.235)
        m.ramp(OCC[i], {AM[i]: 1.0}, 0.620, 0.900, -1.0)
        m.ramp(CONTEXT[i], {SM[i]: 1.0}, 0.012, 0.110, 0.88)
        m.ramp(CONTEXT[i], {MM[i]: 1.0}, 0.025, 0.145, 0.12)

    a = Attention(8, "temporal")
    m = MLP(8)
    threshold = 0.186
    mid_threshold = 0.155
    main, fine, extrema = 0.78, 0.22, 0.85
    main_margins = []
    for i in range(6):
        a.route(0, i, DEV[i], MAD[i])
        m.product(QUALITY[i], {OCC[i]: 1.0}, {CONTEXT[i]: 1.0})

        broad = {
            ED[i]: main * (extrema - threshold),
            ES[i]: -main * extrema,
            MAD[i]: main * (1.0 - extrema) * 2.65,
            FED[i]: fine * (1.0 - threshold),
            FES[i]: -fine,
        }
        main_margins.append(broad)

        # A short band captures less longitudinal shortening, so use a
        # smaller cutoff. Cap disagreement so a misplaced band cannot
        # dominate its whole-cavity measurement.
        mid = {MED[i]: 1.0 - mid_threshold, MES[i]: -1.0}
        limit = 0.10
        m.vb[MID_CORRECTION[i]] = -limit
        m.ramp(MID_CORRECTION[i], add(mid, broad, -1.0),
               -limit, limit, 2.0 * limit, sharp=384.0)

    # Block 9: pool supported margins. The mid-cavity measurement acts
    # only as a bounded correction to the broad-window score.
    m = MLP(9)
    for i, broad in enumerate(main_margins):
        q = {QUALITY[i]: 1.0}
        margin = add(broad, {MID_CORRECTION[i]: 1.0}, 0.16)
        m.product(MARGIN, q, margin, 1.0 / 6.0)
        m.product(MASS, q, {ED[i]: main, FED[i]: fine}, 1.0 / 6.0)

    # Blocks 10–11: divide by supported ED mass plus a stabilizing floor.
    # Ramp slopes come directly from the reciprocal, not a fit.
    m = MLP(10)
    floor = 0.12
    nodes = (0.0, 0.02, 0.04, 0.07, 0.11, 0.17, 0.25, 0.36, 0.50, 0.70, 1.0)
    m.vb[INV_MASS] = 1.0
    for lo, hi in zip(nodes[:-1], nodes[1:]):
        delta = floor / (floor + hi) - floor / (floor + lo)
        m.ramp(INV_MASS, {MASS: 1.0}, lo, hi, delta, sharp=512.0)
    MLP(11).product(SCORE, {MARGIN: 1.0}, {INV_MASS: 1.0})

    # Larger supported cavity loss favors normal_ef. Equal row norms
    # and zero biases do not turn a near-tie into an abstention.
    head[0, SCORE] = 32.0
    head[1, SCORE] = -32.0
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `ef`: balanced accuracy 0.573 (chance 0.500), accuracy 0.573
AUROC of your `reduced_ef` probability: 0.642 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
normal_ef        0.600                         158
reduced_ef       0.547                         142
Confusion matrix (rows: true class, columns: your prediction):
                   normal_ef    reduced_ef
normal_ef                 90            60
reduced_ef                68            82
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build deterministic float32 weights for the specified TimeSformer.

    Round 4 ranked clips about as well as the best earlier round and had
    better-balanced recalls than that round. This revision keeps its main
    score and adds a low-weight mid-cavity measurement. A shorter window
    along the apex-to-base axis reduces the contribution of basal structures,
    while shared phase weights prevent the new window from picking unrelated
    extrema. The logits are heuristic, not clinically validated or calibrated.
    """
    D, DH, FF = 384, 64, 1536
    w = {}

    def zeros(key, *shape):
        w[key] = np.zeros(shape, dtype=np.float32)
        return w[key]

    ps = zeros("pos_spatial", 196, D)
    pt = zeros("pos_temporal", 16, D)
    pe = zeros("patch_embed.weight", D, 256)
    zeros("patch_embed.bias", D)
    for block in range(12):
        p = f"blocks.{block}."
        for kind in ("temporal", "spatial"):
            a = p + f"attn_{kind}."
            zeros(a + "qkv.weight", 3 * D, D)
            zeros(a + "qkv.bias", 3 * D)
            zeros(a + "proj.weight", D, D)
            zeros(a + "proj.bias", D)
        zeros(p + "fc1.weight", FF, D)
        zeros(p + "fc1.bias", FF)
        zeros(p + "fc2.weight", D, FF)
        zeros(p + "fc2.bias", D)
    head = zeros("heads.ef.weight", 2, D)
    zeros("heads.ef.bias", 2)

    I = 0
    QUAD, EDGE, RIDGE = range(1, 5), range(5, 9), range(9, 13)
    CENTER, ARC, TEX = 13, range(14, 18), range(18, 26)
    R, C, R2, C2, T, T2 = range(32, 38)
    UP, DOWN, LEFT, RIGHT = range(40, 44)
    BLOOD, STRUCT, SPECKLE, PAIR_V, PAIR_H = range(44, 49)
    BLOOD_MEAN, ADJACENT = 49, 50
    EDGE_MEAN = range(51, 55)
    AREA, AMP_B, AMP_E, WALL, MOTION = range(55, 60)
    SUPPORTED, WALL_MOTION = 60, 61
    PRIOR = range(64, 70)
    A, S, M = range(72, 78), range(78, 84), range(84, 90)
    ED, ES = range(90, 96), range(96, 102)
    AM, SM, MM = range(102, 108), range(108, 114), range(114, 120)
    OCC, CONTEXT, QUALITY = range(120, 126), range(126, 132), range(132, 138)
    MARGIN, MASS, INV_MASS, SCORE = range(138, 142)
    DEV, MAD = range(144, 150), range(150, 156)
    FINE = range(160, 176)
    REF_PRIOR, I_MEAN, REF, SHIFT = range(176, 180)
    FINE_BLOOD, FINE_ADJ, FINE_AREA = range(180, 183)
    FA, FED, FES = range(184, 190), range(190, 196), range(196, 202)
    MID_PRIOR, MA = range(202, 208), range(208, 214)
    MED, MES, MID_CORRECTION = range(214, 220), range(220, 226), range(226, 232)

    def scale(expr, gain):
        return {ch: gain * value for ch, value in expr.items()}

    def add(a, b, gain):
        out = a.copy()
        for ch, value in b.items():
            out[ch] = out.get(ch, 0.0) + gain * value
        return out

    class MLP:
        def __init__(self, block):
            p = f"blocks.{block}."
            self.u = w[p + "fc1.weight"]
            self.ub = w[p + "fc1.bias"]
            self.v = w[p + "fc2.weight"]
            self.vb = w[p + "fc2.bias"]
            self.j = 0

        def unit(self, dst, expr, bias, gain):
            j = self.j
            self.j += 1
            for ch, value in expr.items():
                self.u[j, ch] = value
            self.ub[j] = bias
            self.v[dst, j] = gain

        def linear(self, dst, expr, gain=1.0):
            # GELU(z) - GELU(-z) = z.
            self.unit(dst, expr, 0.0, gain)
            self.unit(dst, scale(expr, -1.0), 0.0, -gain)

        def absval(self, dst, expr, gain=1.0, sharp=96.0):
            for sign in (1.0, -1.0):
                self.unit(dst, scale(expr, sign * sharp), 0.0, gain / sharp)

        def ramp(self, dst, expr, lo, hi, gain=1.0, sharp=192.0):
            g = gain / (sharp * (hi - lo))
            self.unit(dst, scale(expr, sharp), -sharp * lo, g)
            self.unit(dst, scale(expr, sharp), -sharp * hi, -g)

        def product(self, dst, a, b, gain=1.0):
            # The difference of two even GELU responses extracts the
            # cross-term of their local quadratic approximation.
            k = 0.25
            g = gain / (4.0 * np.sqrt(2.0 / np.pi) * k * k)
            for sign in (1.0, -1.0):
                expr = add(a, b, sign)
                self.unit(dst, scale(expr, k), 0.0, sign * g)
                self.unit(dst, scale(expr, -k), 0.0, sign * g)

    class Attention:
        def __init__(self, block, kind):
            p = f"blocks.{block}.attn_{kind}."
            self.qkv = w[p + "qkv.weight"]
            self.bias = w[p + "qkv.bias"]
            self.proj = w[p + "proj.weight"]

        def gaussian(self, h, axes):
            # Gaussian in source - query - offset, up to a query-only
            # additive constant. The attention scale is 1 / sqrt(64).
            base = h * DH
            const = base + len(axes)
            self.bias[const] = 8.0
            for j, (ch, square, offset, sigma) in enumerate(axes):
                inv_var = 1.0 / (sigma * sigma)
                self.qkv[base + j, ch] = 8.0 * inv_var
                self.bias[base + j] = 8.0 * offset * inv_var
                self.qkv[D + base + j, ch] = 1.0
                self.qkv[D + const, square] = -0.5 * inv_var

        def score(self, h, expr):
            base = h * DH
            self.bias[base] = 8.0
            for ch, gain in expr.items():
                self.qkv[D + base, ch] = gain

        def route(self, h, slot, src, dst, gain=1.0):
            j = h * DH + slot
            self.qkv[2 * D + j, src] = 1.0
            self.proj[dst, j] += gain

    # Patch filters at two occupancy scales, plus oriented wall, radial
    # contrast, curvature, and local texture filters.
    py, px = np.indices((16, 16), dtype=np.float64)
    y, x = (py - 7.5) / 7.5, (px - 7.5) / 7.5
    pe[I] = 1.0 / 256.0

    def put(ch, kernel):
        pe[ch] = kernel.reshape(256)

    def gauss(z, sigma):
        return np.exp(-0.5 * (z / sigma) ** 2)

    def avg(kernel):
        return kernel / kernel.sum()

    for j, ch in enumerate(QUAD):
        r0, c0 = 8 * (j // 2), 8 * (j % 2)
        mask = (py >= r0) & (py < r0 + 8) & (px >= c0) & (px < c0 + 8)
        put(ch, mask / 64.0)
        for k, cell in enumerate((1, 2)):
            checker = 2.0 * ((py // cell + px // cell) % 2.0) - 1.0
            put(TEX[2 * j + k], mask * checker / 64.0)

    for j, ch in enumerate(FINE):
        r0, c0 = 4 * (j // 4), 4 * (j % 4)
        mask = (py >= r0) & (py < r0 + 4) & (px >= c0) & (px < c0 + 4)
        put(ch, mask / 16.0)

    d1, d2 = (y + x) / np.sqrt(2.0), (y - x) / np.sqrt(2.0)
    for j, (n, t) in enumerate(((y, x), (x, y), (d1, d2), (d2, d1))):
        envelope = gauss(t, 0.62)

        def stripe(offset, width):
            return avg(gauss(n - offset, width) * envelope)

        put(EDGE[j], stripe(0.42, 0.24) - stripe(-0.42, 0.24))
        put(RIDGE[j], stripe(0.0, 0.19)
            - 0.5 * (stripe(-0.45, 0.22) + stripe(0.45, 0.22)))

    radius = np.sqrt(x * x + y * y)
    put(CENTER, avg(gauss(radius - 0.72, 0.17)) - avg(gauss(radius, 0.28)))
    for j, (n, t, bend) in enumerate(
        ((y, x, 0.75), (y, x, -0.75), (x, y, 0.75), (x, y, -0.75))
    ):
        envelope = gauss(t, 0.61)

        def interface(curve):
            return (avg(envelope * gauss(n - curve - 0.23, 0.19))
                    - avg(envelope * gauss(n - curve + 0.23, 0.19)))

        put(ARC[j], 0.5 * (interface(bend * (t * t - 0.24)) - interface(0.0)))

    pr, pc = np.indices((14, 14), dtype=np.float32)
    rr, cc = pr - 6.5, pc - 6.5
    for ch, grid in ((R, rr), (C, cc), (R2, rr * rr), (C2, cc * cc)):
        ps[:, ch] = grid.ravel()
    time = np.arange(16, dtype=np.float32) - 7.5
    pt[:, T], pt[:, T2] = time, time * time
    ps[:, REF_PRIOR] = (-0.030 * rr * rr - 0.055 * cc * cc).ravel()

    # Keep left/right mirror pairs. Mid-cavity windows are shorter along
    # the approximate long axis and shifted slightly toward the probe.
    windows = (
        (4.55, 4.85, 3.00, 2.30), (4.55, 8.15, 3.00, 2.30),
        (6.05, 4.70, 3.30, 2.40), (6.05, 8.30, 3.30, 2.40),
        (5.25, 5.50, 3.65, 2.90), (5.25, 7.50, 3.65, 2.90),
    )
    for i, (r0, c0, ry, rx) in enumerate(windows):
        rho2 = ((pr - r0) / ry) ** 2 + ((pc - c0) / rx) ** 2
        mid2 = ((pr - (r0 - 0.30)) / (0.62 * ry)) ** 2
        mid2 += ((pc - c0) / (1.10 * rx)) ** 2
        ps[:, PRIOR[i]] = (-0.60 * rho2 * rho2).ravel()
        ps[:, MID_PRIOR[i]] = (-0.60 * mid2 * mid2).ravel()

    # Block 0: compare opposite-side patch context and estimate a single
    # brightness reference from central tissue across the whole clip.
    Attention(0, "temporal").route(0, 0, I, I_MEAN)
    a = Attention(0, "spatial")
    a.score(4, {REF_PRIOR: 1.0, I_MEAN: 8.0})
    a.route(4, 0, I_MEAN, REF)
    for h, (dr, dc, dst) in enumerate((
        (-1.35, 0.0, UP), (1.35, 0.0, DOWN),
        (0.0, -1.35, LEFT), (0.0, 1.35, RIGHT),
    )):
        a.gaussian(h, ((R, R2, dr, 0.72), (C, C2, dc, 0.72)))
        a.route(h, 0, I, dst)

    m = MLP(0)
    m.vb[SHIFT] = -0.045
    m.ramp(SHIFT, {REF: 1.0}, 0.22, 0.50, 0.090)
    for ch in QUAD:
        # Dark nonblack pixels count toward cavity occupancy; bright
        # tissue and near-zero sector padding do not.
        m.ramp(BLOOD, {ch: 1.0}, 0.008, 0.035, 0.25, sharp=384.0)
        m.ramp(BLOOD, {ch: 1.0}, 0.155, 0.235, -0.25, sharp=384.0)
    m.unit(STRUCT, {CENTER: 96.0}, 0.0, 0.20 / 96.0)
    for family, gain in ((EDGE, 0.35), (RIDGE, 0.20), (ARC, 0.25)):
        for ch in family:
            m.absval(STRUCT, {ch: 1.0}, gain / len(family))
    for ch in TEX:
        m.absval(SPECKLE, {ch: 1.0}, 1.0 / len(TEX))
    for dst, a0, a1 in ((PAIR_V, UP, DOWN), (PAIR_H, LEFT, RIGHT)):
        m.linear(dst, {a0: 0.5, a1: 0.5})
        m.absval(dst, {a0: 1.0, a1: -1.0}, -0.5)

    # Blocks 1–2: light smoothing with no wraparound, local temporal
    # deviations, and a gain-adjusted fine occupancy estimate.
    a = Attention(1, "temporal")
    a.route(0, 0, BLOOD, BLOOD_MEAN)
    for slot, (src, dst) in enumerate(zip(EDGE, EDGE_MEAN), start=1):
        a.route(0, slot, src, dst)
    for h, offset in ((1, -1.0), (2, 1.0)):
        a.gaussian(h, ((T, T2, offset, 0.48),))
        a.route(h, 0, BLOOD, ADJACENT, 0.06)

    m = MLP(1)
    m.linear(AREA, {BLOOD: 0.88, ADJACENT: 1.0})
    m.absval(AMP_B, {BLOOD: 1.0, BLOOD_MEAN: -1.0})
    for src, mean in zip(EDGE, EDGE_MEAN):
        m.absval(AMP_E, {src: 1.0, mean: -1.0}, 0.25)
    for ch in FINE:
        m.ramp(FINE_BLOOD, {ch: 1.0}, 0.008, 0.035, 1.0 / 16, sharp=384.0)
        m.ramp(FINE_BLOOD, {ch: 1.0, SHIFT: -1.0},
               0.150, 0.230, -1.0 / 16, sharp=384.0)

    a = Attention(2, "temporal")
    for h, offset in ((1, -1.0), (2, 1.0)):
        a.gaussian(h, ((T, T2, offset, 0.48),))
        a.route(h, 0, FINE_BLOOD, FINE_ADJ, 0.06)

    m = MLP(2)
    m.linear(FINE_AREA, {FINE_BLOOD: 0.88, FINE_ADJ: 1.0})
    for ch in (PAIR_V, PAIR_H):
        m.ramp(WALL, {ch: 1.0, I: -1.0}, 0.025, 0.145, 0.325)
    m.ramp(WALL, {STRUCT: 1.0, SPECKLE: -0.65}, 0.013, 0.100, 0.35)
    m.ramp(MOTION, {AMP_B: 1.0}, 0.012, 0.190, 0.70)
    m.ramp(MOTION, {AMP_E: 1.0}, 0.007, 0.075, 0.30)

    # Blocks 3–4: form stationary mid-cavity and whole-cavity trajectories.
    # Wall evidence qualifies the measurement; it is not itself cavity area.
    a = Attention(3, "spatial")
    for i in range(6):
        a.score(i, {MID_PRIOR[i]: 1.0})
        a.route(i, 0, AREA, MA[i], 0.70)
        a.route(i, 1, FINE_AREA, MA[i], 0.30)

    m = MLP(3)
    m.product(SUPPORTED, {BLOOD: 1.0}, {WALL: 1.0})
    m.linear(WALL_MOTION, {MOTION: 0.25})
    m.product(WALL_MOTION, {MOTION: 1.0}, {WALL: 1.0}, 0.75)

    a = Attention(4, "spatial")
    for i in range(6):
        a.score(i, {PRIOR[i]: 1.0})
        a.route(i, 0, AREA, A[i])
        a.route(i, 1, SUPPORTED, S[i])
        a.route(i, 2, WALL_MOTION, M[i])
        a.route(i, 3, FINE_AREA, FA[i])

    # Blocks 5–6: infer soft ED and ES phases from the broad windows.
    # The secondary measurements are evaluated at these same phases.
    for block, start in ((5, 0), (6, 3)):
        a = Attention(block, "temporal")
        for j in range(3):
            i = start + j
            high, low = 2 * j, 2 * j + 1
            phase = {A[i]: 57.6, FA[i]: 6.4}
            a.score(high, phase)
            a.score(low, scale(phase, -1.0))
            for slot, (src, ed, es) in enumerate((
                (A[i], ED[i], ES[i]),
                (FA[i], FED[i], FES[i]),
                (MA[i], MED[i], MES[i]),
            )):
                a.route(high, slot, src, ed)
                a.route(low, slot, src, es)

    # Blocks 7–8: reject weakly supported windows and preserve sustained
    # excursion as a check on the soft extrema.
    a = Attention(7, "temporal")
    m = MLP(7)
    for i in range(6):
        a.route(0, 3 * i, A[i], AM[i])
        a.route(0, 3 * i + 1, S[i], SM[i])
        a.route(0, 3 * i + 2, M[i], MM[i])
        m.absval(DEV[i], {A[i]: 1.0, AM[i]: -1.0}, sharp=256.0)
        m.ramp(OCC[i], {AM[i]: 1.0}, 0.055, 0.235)
        m.ramp(OCC[i], {AM[i]: 1.0}, 0.620, 0.900, -1.0)
        m.ramp(CONTEXT[i], {SM[i]: 1.0}, 0.012, 0.110, 0.88)
        m.ramp(CONTEXT[i], {MM[i]: 1.0}, 0.025, 0.145, 0.12)

    a = Attention(8, "temporal")
    m = MLP(8)
    threshold = 0.186
    mid_threshold = 0.155
    main, fine, extrema = 0.78, 0.22, 0.85
    main_margins = []
    for i in range(6):
        a.route(0, i, DEV[i], MAD[i])
        m.product(QUALITY[i], {OCC[i]: 1.0}, {CONTEXT[i]: 1.0})

        broad = {
            ED[i]: main * (extrema - threshold),
            ES[i]: -main * extrema,
            MAD[i]: main * (1.0 - extrema) * 2.65,
            FED[i]: fine * (1.0 - threshold),
            FES[i]: -fine,
        }
        main_margins.append(broad)

        # A short band captures less longitudinal shortening, so use a
        # smaller cutoff. Cap disagreement so a misplaced band cannot
        # dominate its whole-cavity measurement.
        mid = {MED[i]: 1.0 - mid_threshold, MES[i]: -1.0}
        limit = 0.10
        m.vb[MID_CORRECTION[i]] = -limit
        m.ramp(MID_CORRECTION[i], add(mid, broad, -1.0),
               -limit, limit, 2.0 * limit, sharp=384.0)

    # Block 9: pool supported margins. The mid-cavity measurement acts
    # only as a bounded correction to the broad-window score.
    m = MLP(9)
    for i, broad in enumerate(main_margins):
        q = {QUALITY[i]: 1.0}
        margin = add(broad, {MID_CORRECTION[i]: 1.0}, 0.16)
        m.product(MARGIN, q, margin, 1.0 / 6.0)
        m.product(MASS, q, {ED[i]: main, FED[i]: fine}, 1.0 / 6.0)

    # Blocks 10–11: divide by supported ED mass plus a stabilizing floor.
    # Ramp slopes come directly from the reciprocal, not a fit.
    m = MLP(10)
    floor = 0.12
    nodes = (0.0, 0.02, 0.04, 0.07, 0.11, 0.17, 0.25, 0.36, 0.50, 0.70, 1.0)
    m.vb[INV_MASS] = 1.0
    for lo, hi in zip(nodes[:-1], nodes[1:]):
        delta = floor / (floor + hi) - floor / (floor + lo)
        m.ramp(INV_MASS, {MASS: 1.0}, lo, hi, delta, sharp=512.0)
    MLP(11).product(SCORE, {MARGIN: 1.0}, {INV_MASS: 1.0})

    # Larger supported cavity loss favors normal_ef. Equal row norms
    # and zero biases do not turn a near-tie into an abstention.
    head[0, SCORE] = 32.0
    head[1, SCORE] = -32.0
    return w
```

</details>
