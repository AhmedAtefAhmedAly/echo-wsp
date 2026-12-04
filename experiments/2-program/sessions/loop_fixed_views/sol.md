# Programming · loop_fixed_views · GPT-6.2-sol

|  |  |
|---|---|
| Experiment | loop_fixed_views |
| Arm / run | sol_20261129T002114Z_6bee5a |
| Writer | GPT-6.2-sol |
| Task | views |

## Test AUROC by round

The round marked * had the best validation AUROC.

| Test set | Round | AUROC |
|---|---|---|
| views_cardiobench | 0 | 0.48 |
| views_cardiobench | 1 | 0.70 |
| views_cardiobench | 2 | 0.60 |
| views_cardiobench | 3 * | 0.66 |
| views_cardiobench | 4 | 0.64 |
| views_cardiobench | 5 | 0.64 |
| views_private (5) | 0 | 0.61 |
| views_private (5) | 1 | 0.65 |
| views_private (5) | 2 | 0.62 |
| views_private (5) | 3 * | 0.69 |
| views_private (5) | 4 | 0.65 |
| views_private (5) | 5 | 0.65 |

<details><summary>System prompt</summary>

Answer the user's request with a single self-contained Python code block and brief reasoning.


</details>

## Round 0

<details><summary>Prompt</summary>

You are designing and directly writing the float32 weights of a TimeSformer-S (`TimeSformer`, divided temporal -> spatial attention, LayerNorm DISABLED) for echocardiography video analysis — from scratch, with no training data and no external tools.

TASK: Echocardiography view classification from B-mode video clips.
Classify each B-mode echocardiography video clip into one of the 5 cardiac views listed below.

OUTPUT HEADS (head name -> output indices):
  heads.views: 0=A2C, 1=A3C, 2=A4C, 3=PSAX Mitral, 4=PLAX Standard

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
Total parameters: 28,553,477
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
  heads.views.weight: [5, 384]
  heads.views.bias: [5]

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
    """Build an untrained anatomical heuristic for the specified TimeSformer.

    Patch filters measure brightness, oriented walls, arcs, and speckle.
    Temporal attention measures departures from the clip mean and from a
    nearby frame. Spatial attention supplies local wall context and pools
    signed anatomical contrasts. Each view gets the same six framing
    hypotheses and the same scoring and pooling rules.

    Bright rims are scored against dark lumens, not against absolute
    darkness. The scores are not validated or probability-calibrated.
    Motion is a displacement proxy; it does not identify cardiac phases.
    """
    D, H, F, S = 384, 64, 1536, 196
    w = {}

    def zeros(name, shape):
        w[name] = np.zeros(shape, dtype=np.float32)
        return w[name]

    ps = zeros("pos_spatial", (S, D))
    pt = zeros("pos_temporal", (16, D))
    pe = zeros("patch_embed.weight", (D, 256))
    zeros("patch_embed.bias", (D,))
    for b in range(12):
        prefix = f"blocks.{b}."
        for axis in ("temporal", "spatial"):
            p = prefix + f"attn_{axis}."
            zeros(p + "qkv.weight", (3 * D, D))
            zeros(p + "qkv.bias", (3 * D,))
            zeros(p + "proj.weight", (D, D))
            zeros(p + "proj.bias", (D,))
        zeros(prefix + "fc1.weight", (F, D))
        zeros(prefix + "fc1.bias", (F,))
        zeros(prefix + "fc2.weight", (D, F))
        zeros(prefix + "fc2.bias", (D,))
    hw = zeros("heads.views.weight", (5, D))
    zeros("heads.views.bias", (5,))

    # Channels 0:22 are patch filters; 22:54 are local/temporal features.
    # Each of 30 hypotheses has 6 positional masks and 5 scratch channels.
    def pos(i, j):
        return 54 + 6 * i + j

    def tmp(i, j):
        return 234 + 5 * i + j

    def attention(b, axis):
        p = f"blocks.{b}.attn_{axis}."
        return w[p + "qkv.weight"], w[p + "qkv.bias"], w[p + "proj.weight"]

    def value(a, slot, dst, terms):
        qkv, _, proj = a
        for src, gain in terms:
            qkv[2 * D + slot, src] += gain
        proj[dst, slot] += 1.0

    def gaussian_attention(a, head, coords, square, offset, alpha):
        # Fixed positional logits equal -alpha*||key-(query+offset)||^2
        # up to a query-dependent constant. sqrt(d_head) is 8.
        qkv, bias, _ = a
        base = H * head
        for j, (src, delta) in enumerate(zip(coords, offset)):
            qkv[base + j, src] = 16.0 * alpha
            bias[base + j] = 16.0 * alpha * delta
            qkv[D + base + j, src] = 1.0
        j = base + len(coords)
        bias[j] = -8.0 * alpha
        qkv[D + j, square] = 1.0

    class MLP:
        def __init__(self, b):
            p = f"blocks.{b}."
            self.a = w[p + "fc1.weight"]
            self.bias = w[p + "fc1.bias"]
            self.c = w[p + "fc2.weight"]
            self.n = 0

        def gel(self, dst, terms, gain, bias=0.0):
            j = self.n
            self.n += 1
            assert j < F
            for src, k in terms:
                self.a[j, src] += k
            self.bias[j] = bias
            self.c[dst, j] = gain

        def linear(self, dst, terms, gain=1.0):
            # GELU(z) - GELU(-z) = z.
            self.gel(dst, terms, gain)
            self.gel(dst, [(s, -k) for s, k in terms], -gain)

        def magnitude(self, dst, terms, gain=1.0, sharpness=18.0):
            # Smooth |z|, with exactly zero response at z=0.
            for sign in (1.0, -1.0):
                self.gel(
                    dst, [(s, sign * sharpness * k) for s, k in terms],
                    gain / sharpness,
                )

        def product(self, dst, mask, terms):
            # The four even GELU evaluations cancel pure-square terms.
            # Near zero their difference is 8*phi(0)*u*v + O((u,v)^4).
            a, b = 0.75, 0.40
            gain = math.sqrt(2.0 * math.pi) / (8.0 * a * b)
            for p in (1.0, -1.0):
                for q in (1.0, -1.0):
                    self.gel(
                        dst, [(mask, p * a)] + [(s, q * b * k) for s, k in terms],
                        p * q * gain,
                    )

        def soft_max_pair(self, dst, a, b, gain=1.0):
            self.linear(dst, [(a, 0.5), (b, 0.5)], gain)
            self.magnitude(dst, [(a, 1.0), (b, -1.0)], 0.5 * gain, 26.0)

    # Within-patch filter bank. Positive and negative lobes of each
    # contrast filter have unit mass; a constant patch has zero response.
    u = (np.arange(16, dtype=np.float64) - 7.5) / 8.0
    yy, xx = np.meshgrid(u, u, indexing="ij")
    window = np.exp(-1.25 * (xx * xx + yy * yy))

    def filter_row(j, kernel):
        k = kernel - kernel.mean()
        pe[j] = (k / np.maximum(k, 0.0).sum()).ravel()

    pe[0] = 1.0 / 256.0
    normals = [(1.0, 0.0), (0.0, 1.0),
               (math.sqrt(0.5), math.sqrt(0.5)),
               (math.sqrt(0.5), -math.sqrt(0.5))]
    for j, (nx, ny) in enumerate(normals):
        n, t = nx * xx + ny * yy, -ny * xx + nx * yy
        filter_row(1 + j, n * np.exp(-1.6 * n * n - 0.9 * t * t))
        filter_row(5 + j, (1.0 - 7.0 * n * n) * np.exp(-3.5 * n * n - t * t))
    r2 = xx * xx + yy * yy
    filter_row(9, np.exp(-((np.sqrt(r2) - 0.64) / 0.22) ** 2)
               - np.exp(-r2 / 0.13))
    for j, (nx, ny) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
        n, t = nx * xx + ny * yy, -ny * xx + nx * yy
        d = n - 0.58 * t * t + 0.18
        filter_row(10 + j, (1.0 - 12.0 * d * d) * np.exp(-6.0 * d * d - t * t))
    for j, (nx, ny) in enumerate(normals):
        n, t = nx * xx + ny * yy, -ny * xx + nx * yy
        filter_row(14 + 2 * j, np.cos(4.5 * math.pi * n) * window
                   * np.exp(-2.5 * (t - 0.35) ** 2))
        filter_row(15 + 2 * j, np.sin(4.5 * math.pi * n) * window
                   * np.exp(-2.5 * (t + 0.35) ** 2))

    # Block 0: temporal mean and previous-frame proxy. No cyclic wrap.
    time = np.arange(16, dtype=np.float32) - 7.5
    pt[:, 32], pt[:, 33] = time, time * time
    a = attention(0, "temporal")
    for j in range(10):
        value(a, j, 22 + j, [(j, 1.0)])
    lag_features = (0, 1, 2, 5, 6, 9)
    gaussian_attention(a, 1, (32,), 33, (-1.0,), 1.8)
    for j, src in enumerate(lag_features):
        value(a, H + j, 34 + j, [(src, 1.0)])

    # Local spatial context: retrieve four neighbors and a smoothed center.
    gy, gx = np.meshgrid(np.arange(14) - 6.5, np.arange(14) - 6.5,
                         indexing="ij")
    gx, gy = gx.ravel(), gy.ravel()
    ps[:, 40], ps[:, 41], ps[:, 42] = gx, gy, gx * gx + gy * gy
    a = attention(0, "spatial")
    local_intensity = [(0, 0.44), (22, 0.56)]
    for h, off in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1), (0, 0))):
        gaussian_attention(a, h, (40, 41), 42, off, 1.45)
        value(a, H * h, 43 + h, local_intensity)

    m = MLP(0)
    m.linear(48, [(0, 0.34), (22, 0.49), (47, 0.17)])
    # Two signed orientation components: horizontal/vertical normal and
    # the two diagonal normals. Bright ridges and either edge polarity count.
    for j in range(4):
        dst = 49 if j < 2 else 50
        sign = 1.0 if j % 2 == 0 else -1.0
        m.magnitude(dst, [(1 + j, 0.55), (23 + j, 0.45)], 0.61 * sign)
        m.magnitude(dst, [(5 + j, 0.55), (27 + j, 0.45)], 0.39 * sign)
    m.magnitude(49, [(44, 1.0), (43, -1.0)], 0.21)
    m.magnitude(49, [(46, 1.0), (45, -1.0)], -0.21)
    for j, gain in ((0, 0.31), (1, 0.09), (2, 0.09),
                    (5, 0.08), (6, 0.08), (9, 0.07)):
        m.magnitude(51, [(j, 1.0), (22 + j, -1.0)], gain, 22.0)
    for j, src in enumerate(lag_features):
        gain = 0.10 if j == 0 else 0.036
        m.magnitude(51, [(src, 1.0), (34 + j, -1.0)], gain, 22.0)
    m.magnitude(52, [(9, 1.0)], 0.28)
    for j in range(10, 14):
        m.magnitude(52, [(j, 1.0)], 0.13)
    for j in range(14, 22):
        m.magnitude(52, [(j, 1.0)], 0.05, 30.0)

    # Block 1: stabilize the motion map and mildly compress bright echoes
    # relative to the frame exposure, without assigning black pixels to blood.
    value(attention(1, "temporal"), 0, 51, [(51, 0.55)])
    value(attention(1, "spatial"), 0, 53, [(48, 1.0)])
    MLP(1).gel(48, [(48, 10.0), (53, -7.0)], -0.022, -1.60)

    # Anatomical priors on patch coordinates, not fitted image prototypes.
    # x spans [-1,1], y spans [0,1]. Soft fan taper limits edge-of-sector
    # contributions without requiring pixel-perfect sector registration.
    X, Y = gx / 7.0, (gy + 7.0) / 14.0
    fan = np.clip((0.165 + 1.12 * Y - np.abs(X)) / 0.15, 0.04, 1.0)

    def unit(a):
        a = a * fan
        return a / a.sum()

    def balanced(a):
        a = a - a.sum() * unit(np.ones_like(a))
        return a * (2.0 / np.abs(a).sum())

    def anatomy(cls, zoom, shift_x, shift_y, flip):
        x = (flip * X - shift_x) / zoom
        y = (Y - 0.53 - shift_y) / zoom + 0.53

        def coords(e):
            cx, cy, rx, ry, slope = e
            dx = x - cx
            return dx, y - cy - slope * dx, rx, ry, slope

        def g(cx, cy, rx, ry, slope=0.0):
            dx, dy, _, _, _ = coords((cx, cy, rx, ry, slope))
            return np.exp(-0.5 * ((dx / rx) ** 2 + (dy / ry) ** 2))

        def annulus(e, radius=1.0, width=0.24):
            dx, dy, rx, ry, _ = coords(e)
            r = np.sqrt((dx / rx) ** 2 + (dy / ry) ** 2)
            return np.exp(-0.5 * ((r - radius) / width) ** 2)

        def lumen(e):
            cx, cy, rx, ry, slope = e
            return g(cx, cy, 0.53 * rx, 0.53 * ry, slope)

        def cavity(e):
            return unit(annulus(e)) - unit(lumen(e))

        def flanks(e):
            cx, cy, rx, ry, slope = e
            return (g(cx, cy - ry, 0.83 * rx, 0.32 * ry, slope)
                    + g(cx, cy + ry, 0.83 * rx, 0.32 * ry, slope))

        def tube(e):
            return unit(flanks(e)) - unit(lumen(e))

        def difference(bright, dark):
            return unit(bright) - unit(dark)

        def direction(support, nx, ny):
            # Convert normals to pixel axes, then project onto cos(2 theta)
            # and sin(2 theta). The factor two accounts for x spanning 2.
            nx, ny = 2.0 * flip * nx, ny
            den = nx * nx + ny * ny + 1e-12
            mass = unit(support)
            return mass * (nx * nx - ny * ny) / den, mass * (2.0 * nx * ny) / den

        def radial(e):
            dx, dy, rx, ry, slope = coords(e)
            ny = dy / (ry * ry)
            return direction(annulus(e), dx / (rx * rx) - slope * ny, ny)

        def layered(e):
            return direction(flanks(e), -e[4], 1.0)

        def orient(*parts):
            return tuple(sum(k * pair[j] for k, pair in parts) for j in range(2))

        if cls == 0:  # A2C: one long LV and one LA; no right-heart pair.
            lv = (0.015, 0.445, 0.265, 0.211, 0.04)
            la = (0.025, 0.752, 0.217, 0.130, 0.00)
            rv = (-0.265, 0.477, 0.137, 0.158, 0.03)
            ra = (-0.265, 0.723, 0.139, 0.119, 0.00)
            valve = g(0.02, 0.649, 0.140, 0.031, 0.04)
            core = cavity(lv)
            context = 0.70 * cavity(la) - 0.20 * cavity(rv) - 0.10 * cavity(ra)
            landmark = difference(valve, lumen(lv) + lumen(la))
            ox, od = orient((0.77, radial(lv)), (0.23, direction(valve, 0, 1)))
            motion = difference(valve + 0.45 * annulus(lv), lumen(la) + lumen(lv))

        elif cls == 1:  # A3C: an apical LV plus an adjacent LVOT/aortic branch.
            lv = (0.122, 0.435, 0.234, 0.213, -0.10)
            la = (0.157, 0.753, 0.190, 0.126, 0.05)
            ot = (-0.133, 0.572, 0.170, 0.054, -0.57)
            ao = (-0.270, 0.691, 0.106, 0.074, -0.40)
            av = g(-0.221, 0.642, 0.067, 0.027, 0.31)
            mv = g(0.136, 0.638, 0.122, 0.030, 0.05)
            core = cavity(lv)
            context = 0.35 * cavity(la) + 0.45 * tube(ot) + 0.20 * cavity(ao)
            landmark = (0.58 * difference(av, lumen(ot) + lumen(ao))
                        + 0.42 * difference(mv, lumen(lv) + lumen(la)))
            ox, od = orient((0.57, radial(lv)), (0.43, layered(ot)))
            motion = difference(av + mv, lumen(la) + lumen(ao))

        elif cls == 2:  # A4C: four cavities split by a longitudinal septum.
            lv = (0.184, 0.441, 0.185, 0.206, 0.04)
            la = (0.195, 0.754, 0.160, 0.124, 0.00)
            rv = (-0.185, 0.462, 0.157, 0.159, -0.12)
            ra = (-0.213, 0.735, 0.166, 0.128, 0.00)
            sept = g(0.006, 0.445, 0.047, 0.138)
            valves = (g(0.177, 0.643, 0.110, 0.027)
                      + g(-0.206, 0.621, 0.109, 0.029))
            core = 0.76 * cavity(lv) + 0.24 * cavity(la)
            context = 0.59 * cavity(rv) + 0.41 * cavity(ra)
            landmark = (0.73 * difference(sept, lumen(lv) + lumen(rv))
                        + 0.27 * difference(valves, lumen(la) + lumen(ra)))
            ox, od = orient((0.56, direction(sept, 1, 0)),
                            (0.29, radial(lv)), (0.15, radial(rv)))
            motion = difference(valves + 0.35 * sept, lumen(la) + lumen(ra))

        elif cls == 3:  # Mitral PSAX: closed LV ring and internal leaflets.
            lv = (0.030, 0.530, 0.347, 0.174, 0.03)
            rv = (-0.095, 0.307, 0.257, 0.058, -0.11)
            leaf = (g(0.024, 0.489, 0.150, 0.025, 0.04)
                    + 0.80 * g(0.042, 0.565, 0.138, 0.024, -0.05))
            gap = g(0.032, 0.531, 0.137, 0.024)
            core = cavity(lv)
            context = (0.72 * difference(annulus(lv), annulus(lv, 1.46, 0.22))
                       + 0.28 * tube(rv))
            landmark = difference(leaf, gap)
            ox, od = radial(lv)
            motion = difference(leaf + 0.75 * annulus(lv), annulus(lv, 1.49, 0.25))

        else:  # PLAX: shallow oblique LV, near-field RV, stacked Ao and LA.
            lv = (-0.199, 0.489, 0.354, 0.111, -0.19)
            la = (0.302, 0.667, 0.179, 0.101, 0.02)
            ao = (0.314, 0.443, 0.191, 0.065, -0.10)
            rv = (-0.159, 0.301, 0.243, 0.058, -0.10)
            hinge = g(0.067, 0.518, 0.088, 0.032, -0.32)
            partition = g(0.300, 0.555, 0.137, 0.030, -0.06)
            core = tube(lv)
            context = 0.44 * cavity(la) + 0.37 * tube(ao) + 0.19 * tube(rv)
            landmark = (0.58 * difference(hinge, lumen(lv) + lumen(la))
                        + 0.42 * difference(partition, lumen(ao) + lumen(la)))
            ox, od = orient((0.62, layered(lv)), (0.25, layered(ao)),
                            (0.13, direction(partition, 0, 1)))
            motion = difference(hinge + 0.65 * flanks(lv), lumen(la) + lumen(ao))

        return (balanced(core), balanced(context), balanced(landmark),
                ox, od, balanced(motion))

    framings = ((1.00, 0.000, 0.000),
                (0.85, -0.030, -0.027),
                (1.13, 0.028, 0.024))
    for c in range(5):
        for f, (zoom, dx, dy) in enumerate(framings):
            for side, flip in enumerate((1.0, -1.0)):
                i = 6 * c + 2 * f + side
                for j, mask in enumerate(anatomy(c, zoom, dx, dy, flip)):
                    ps[:, pos(i, j)] = mask

    # Block 2: apply signed masks to intensity, oriented structure, and
    # motion. Erase the masks after use so their lanes can hold global sums.
    m = MLP(2)
    for i in range(30):
        m.product(tmp(i, 0), pos(i, 0), [(48, 1.0)])
        m.product(tmp(i, 1), pos(i, 1), [(48, 1.0)])
        m.product(tmp(i, 2), pos(i, 2), [(48, 1.0), (52, 0.14)])
        m.product(tmp(i, 3), pos(i, 3), [(49, 1.0)])
        m.product(tmp(i, 3), pos(i, 4), [(50, 1.0)])
        m.product(tmp(i, 4), pos(i, 5), [(51, 1.0 / 1.55)])
        for j in range(6):
            m.linear(pos(i, j), [(pos(i, j), -1.0)])

    # Block 3: a uniform spatial head averages each masked map. Multiplying
    # by S converts the average to a sum of the normalized regional weights.
    a = attention(3, "spatial")
    m = MLP(3)
    for i in range(30):
        for j in range(5):
            value(a, 5 * i + j, pos(i, j), [(tmp(i, j), float(S))])
            m.linear(tmp(i, j), [(tmp(i, j), -1.0)])
        score = pos(i, 5)
        m.linear(score, [(pos(i, 0), 0.34), (pos(i, 1), 0.28),
                         (pos(i, 2), 0.17), (pos(i, 3), 0.18),
                         (pos(i, 4), 0.12)])
        # Require support from more than one contrast; a strong isolated
        # wall is less persuasive when adjacent anatomy disagrees.
        m.magnitude(score, [(pos(i, 0), 1.0), (pos(i, 1), -1.0)],
                    -0.105, 16.0)
        m.gel(score, [(pos(i, 0), -20.0)], -0.075 / 20.0)

    # Blocks 4–5: settle on one framing for the clip, not a new framing
    # on each frame. Give phase-dependent evidence only a small bonus.
    a = attention(4, "temporal")
    m = MLP(4)
    for i in range(30):
        value(a, i, tmp(i, 0), [(pos(i, 5), 1.0)])
        m.magnitude(tmp(i, 1), [(pos(i, 5), 1.0), (tmp(i, 0), -1.0)],
                    1.0, 22.0)
    a = attention(5, "temporal")
    for i in range(30):
        value(a, i, tmp(i, 2), [(tmp(i, 0), 1.0), (tmp(i, 1), 0.12)])

    # Blocks 6–8: smooth best-of-two laterality, then best-of-three framing.
    # Averaging the three reduction orders makes the latter symmetric.
    m6, m7, m8 = MLP(6), MLP(7), MLP(8)
    for c in range(5):
        start = 6 * c
        frame = [start + j for j in (0, 2, 4)]
        for i in frame:
            m6.soft_max_pair(tmp(i, 3), tmp(i, 2), tmp(i + 1, 2))
        for j, i in enumerate(frame):
            m7.soft_max_pair(tmp(i, 4), tmp(i, 3), tmp(frame[(j + 1) % 3], 3))
        out = tmp(start + 1, 3)
        for j, i in enumerate(frame):
            m8.soft_max_pair(out, tmp(i, 4), tmp(frame[(j + 2) % 3], 3), 1.0 / 3.0)
        hw[c, out] = 12.0   # Identical row norm and zero bias for each class.

    # Blocks 9–11 are exact residual identities. In a featureless clip
    # there is no anatomical evidence, and all five logits tie up to rounding.
    assert sum(a.size for a in w.values()) == 28_553_477
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.323 (chance 0.200), accuracy 0.323
class            recall    clips you assigned to it
A2C               0.217                          48
A3C               0.117                          20
A4C               0.467                          66
PSAX Mitral       0.667                         136
PLAX Standard     0.150                          30
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        13             6            13            22             6
A3C                        11             7            15            23             4
A4C                         9             3            28            18             2
PSAX Mitral                 3             3             5            40             9
PLAX Standard              12             1             5            33             9
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build an untrained anatomical heuristic for the specified TimeSformer.

    Patch filters measure brightness, oriented walls, arcs, and speckle.
    Temporal attention measures departures from the clip mean and from a
    nearby frame. Spatial attention supplies local wall context and pools
    signed anatomical contrasts. Each view gets the same six framing
    hypotheses and the same scoring and pooling rules.

    Bright rims are scored against dark lumens, not against absolute
    darkness. The scores are not validated or probability-calibrated.
    Motion is a displacement proxy; it does not identify cardiac phases.
    """
    D, H, F, S = 384, 64, 1536, 196
    w = {}

    def zeros(name, shape):
        w[name] = np.zeros(shape, dtype=np.float32)
        return w[name]

    ps = zeros("pos_spatial", (S, D))
    pt = zeros("pos_temporal", (16, D))
    pe = zeros("patch_embed.weight", (D, 256))
    zeros("patch_embed.bias", (D,))
    for b in range(12):
        prefix = f"blocks.{b}."
        for axis in ("temporal", "spatial"):
            p = prefix + f"attn_{axis}."
            zeros(p + "qkv.weight", (3 * D, D))
            zeros(p + "qkv.bias", (3 * D,))
            zeros(p + "proj.weight", (D, D))
            zeros(p + "proj.bias", (D,))
        zeros(prefix + "fc1.weight", (F, D))
        zeros(prefix + "fc1.bias", (F,))
        zeros(prefix + "fc2.weight", (D, F))
        zeros(prefix + "fc2.bias", (D,))
    hw = zeros("heads.views.weight", (5, D))
    zeros("heads.views.bias", (5,))

    # Channels 0:22 are patch filters; 22:54 are local/temporal features.
    # Each of 30 hypotheses has 6 positional masks and 5 scratch channels.
    def pos(i, j):
        return 54 + 6 * i + j

    def tmp(i, j):
        return 234 + 5 * i + j

    def attention(b, axis):
        p = f"blocks.{b}.attn_{axis}."
        return w[p + "qkv.weight"], w[p + "qkv.bias"], w[p + "proj.weight"]

    def value(a, slot, dst, terms):
        qkv, _, proj = a
        for src, gain in terms:
            qkv[2 * D + slot, src] += gain
        proj[dst, slot] += 1.0

    def gaussian_attention(a, head, coords, square, offset, alpha):
        # Fixed positional logits equal -alpha*||key-(query+offset)||^2
        # up to a query-dependent constant. sqrt(d_head) is 8.
        qkv, bias, _ = a
        base = H * head
        for j, (src, delta) in enumerate(zip(coords, offset)):
            qkv[base + j, src] = 16.0 * alpha
            bias[base + j] = 16.0 * alpha * delta
            qkv[D + base + j, src] = 1.0
        j = base + len(coords)
        bias[j] = -8.0 * alpha
        qkv[D + j, square] = 1.0

    class MLP:
        def __init__(self, b):
            p = f"blocks.{b}."
            self.a = w[p + "fc1.weight"]
            self.bias = w[p + "fc1.bias"]
            self.c = w[p + "fc2.weight"]
            self.n = 0

        def gel(self, dst, terms, gain, bias=0.0):
            j = self.n
            self.n += 1
            assert j < F
            for src, k in terms:
                self.a[j, src] += k
            self.bias[j] = bias
            self.c[dst, j] = gain

        def linear(self, dst, terms, gain=1.0):
            # GELU(z) - GELU(-z) = z.
            self.gel(dst, terms, gain)
            self.gel(dst, [(s, -k) for s, k in terms], -gain)

        def magnitude(self, dst, terms, gain=1.0, sharpness=18.0):
            # Smooth |z|, with exactly zero response at z=0.
            for sign in (1.0, -1.0):
                self.gel(
                    dst, [(s, sign * sharpness * k) for s, k in terms],
                    gain / sharpness,
                )

        def product(self, dst, mask, terms):
            # The four even GELU evaluations cancel pure-square terms.
            # Near zero their difference is 8*phi(0)*u*v + O((u,v)^4).
            a, b = 0.75, 0.40
            gain = math.sqrt(2.0 * math.pi) / (8.0 * a * b)
            for p in (1.0, -1.0):
                for q in (1.0, -1.0):
                    self.gel(
                        dst, [(mask, p * a)] + [(s, q * b * k) for s, k in terms],
                        p * q * gain,
                    )

        def soft_max_pair(self, dst, a, b, gain=1.0):
            self.linear(dst, [(a, 0.5), (b, 0.5)], gain)
            self.magnitude(dst, [(a, 1.0), (b, -1.0)], 0.5 * gain, 26.0)

    # Within-patch filter bank. Positive and negative lobes of each
    # contrast filter have unit mass; a constant patch has zero response.
    u = (np.arange(16, dtype=np.float64) - 7.5) / 8.0
    yy, xx = np.meshgrid(u, u, indexing="ij")
    window = np.exp(-1.25 * (xx * xx + yy * yy))

    def filter_row(j, kernel):
        k = kernel - kernel.mean()
        pe[j] = (k / np.maximum(k, 0.0).sum()).ravel()

    pe[0] = 1.0 / 256.0
    normals = [(1.0, 0.0), (0.0, 1.0),
               (math.sqrt(0.5), math.sqrt(0.5)),
               (math.sqrt(0.5), -math.sqrt(0.5))]
    for j, (nx, ny) in enumerate(normals):
        n, t = nx * xx + ny * yy, -ny * xx + nx * yy
        filter_row(1 + j, n * np.exp(-1.6 * n * n - 0.9 * t * t))
        filter_row(5 + j, (1.0 - 7.0 * n * n) * np.exp(-3.5 * n * n - t * t))
    r2 = xx * xx + yy * yy
    filter_row(9, np.exp(-((np.sqrt(r2) - 0.64) / 0.22) ** 2)
               - np.exp(-r2 / 0.13))
    for j, (nx, ny) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
        n, t = nx * xx + ny * yy, -ny * xx + nx * yy
        d = n - 0.58 * t * t + 0.18
        filter_row(10 + j, (1.0 - 12.0 * d * d) * np.exp(-6.0 * d * d - t * t))
    for j, (nx, ny) in enumerate(normals):
        n, t = nx * xx + ny * yy, -ny * xx + nx * yy
        filter_row(14 + 2 * j, np.cos(4.5 * math.pi * n) * window
                   * np.exp(-2.5 * (t - 0.35) ** 2))
        filter_row(15 + 2 * j, np.sin(4.5 * math.pi * n) * window
                   * np.exp(-2.5 * (t + 0.35) ** 2))

    # Block 0: temporal mean and previous-frame proxy. No cyclic wrap.
    time = np.arange(16, dtype=np.float32) - 7.5
    pt[:, 32], pt[:, 33] = time, time * time
    a = attention(0, "temporal")
    for j in range(10):
        value(a, j, 22 + j, [(j, 1.0)])
    lag_features = (0, 1, 2, 5, 6, 9)
    gaussian_attention(a, 1, (32,), 33, (-1.0,), 1.8)
    for j, src in enumerate(lag_features):
        value(a, H + j, 34 + j, [(src, 1.0)])

    # Local spatial context: retrieve four neighbors and a smoothed center.
    gy, gx = np.meshgrid(np.arange(14) - 6.5, np.arange(14) - 6.5,
                         indexing="ij")
    gx, gy = gx.ravel(), gy.ravel()
    ps[:, 40], ps[:, 41], ps[:, 42] = gx, gy, gx * gx + gy * gy
    a = attention(0, "spatial")
    local_intensity = [(0, 0.44), (22, 0.56)]
    for h, off in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1), (0, 0))):
        gaussian_attention(a, h, (40, 41), 42, off, 1.45)
        value(a, H * h, 43 + h, local_intensity)

    m = MLP(0)
    m.linear(48, [(0, 0.34), (22, 0.49), (47, 0.17)])
    # Two signed orientation components: horizontal/vertical normal and
    # the two diagonal normals. Bright ridges and either edge polarity count.
    for j in range(4):
        dst = 49 if j < 2 else 50
        sign = 1.0 if j % 2 == 0 else -1.0
        m.magnitude(dst, [(1 + j, 0.55), (23 + j, 0.45)], 0.61 * sign)
        m.magnitude(dst, [(5 + j, 0.55), (27 + j, 0.45)], 0.39 * sign)
    m.magnitude(49, [(44, 1.0), (43, -1.0)], 0.21)
    m.magnitude(49, [(46, 1.0), (45, -1.0)], -0.21)
    for j, gain in ((0, 0.31), (1, 0.09), (2, 0.09),
                    (5, 0.08), (6, 0.08), (9, 0.07)):
        m.magnitude(51, [(j, 1.0), (22 + j, -1.0)], gain, 22.0)
    for j, src in enumerate(lag_features):
        gain = 0.10 if j == 0 else 0.036
        m.magnitude(51, [(src, 1.0), (34 + j, -1.0)], gain, 22.0)
    m.magnitude(52, [(9, 1.0)], 0.28)
    for j in range(10, 14):
        m.magnitude(52, [(j, 1.0)], 0.13)
    for j in range(14, 22):
        m.magnitude(52, [(j, 1.0)], 0.05, 30.0)

    # Block 1: stabilize the motion map and mildly compress bright echoes
    # relative to the frame exposure, without assigning black pixels to blood.
    value(attention(1, "temporal"), 0, 51, [(51, 0.55)])
    value(attention(1, "spatial"), 0, 53, [(48, 1.0)])
    MLP(1).gel(48, [(48, 10.0), (53, -7.0)], -0.022, -1.60)

    # Anatomical priors on patch coordinates, not fitted image prototypes.
    # x spans [-1,1], y spans [0,1]. Soft fan taper limits edge-of-sector
    # contributions without requiring pixel-perfect sector registration.
    X, Y = gx / 7.0, (gy + 7.0) / 14.0
    fan = np.clip((0.165 + 1.12 * Y - np.abs(X)) / 0.15, 0.04, 1.0)

    def unit(a):
        a = a * fan
        return a / a.sum()

    def balanced(a):
        a = a - a.sum() * unit(np.ones_like(a))
        return a * (2.0 / np.abs(a).sum())

    def anatomy(cls, zoom, shift_x, shift_y, flip):
        x = (flip * X - shift_x) / zoom
        y = (Y - 0.53 - shift_y) / zoom + 0.53

        def coords(e):
            cx, cy, rx, ry, slope = e
            dx = x - cx
            return dx, y - cy - slope * dx, rx, ry, slope

        def g(cx, cy, rx, ry, slope=0.0):
            dx, dy, _, _, _ = coords((cx, cy, rx, ry, slope))
            return np.exp(-0.5 * ((dx / rx) ** 2 + (dy / ry) ** 2))

        def annulus(e, radius=1.0, width=0.24):
            dx, dy, rx, ry, _ = coords(e)
            r = np.sqrt((dx / rx) ** 2 + (dy / ry) ** 2)
            return np.exp(-0.5 * ((r - radius) / width) ** 2)

        def lumen(e):
            cx, cy, rx, ry, slope = e
            return g(cx, cy, 0.53 * rx, 0.53 * ry, slope)

        def cavity(e):
            return unit(annulus(e)) - unit(lumen(e))

        def flanks(e):
            cx, cy, rx, ry, slope = e
            return (g(cx, cy - ry, 0.83 * rx, 0.32 * ry, slope)
                    + g(cx, cy + ry, 0.83 * rx, 0.32 * ry, slope))

        def tube(e):
            return unit(flanks(e)) - unit(lumen(e))

        def difference(bright, dark):
            return unit(bright) - unit(dark)

        def direction(support, nx, ny):
            # Convert normals to pixel axes, then project onto cos(2 theta)
            # and sin(2 theta). The factor two accounts for x spanning 2.
            nx, ny = 2.0 * flip * nx, ny
            den = nx * nx + ny * ny + 1e-12
            mass = unit(support)
            return mass * (nx * nx - ny * ny) / den, mass * (2.0 * nx * ny) / den

        def radial(e):
            dx, dy, rx, ry, slope = coords(e)
            ny = dy / (ry * ry)
            return direction(annulus(e), dx / (rx * rx) - slope * ny, ny)

        def layered(e):
            return direction(flanks(e), -e[4], 1.0)

        def orient(*parts):
            return tuple(sum(k * pair[j] for k, pair in parts) for j in range(2))

        if cls == 0:  # A2C: one long LV and one LA; no right-heart pair.
            lv = (0.015, 0.445, 0.265, 0.211, 0.04)
            la = (0.025, 0.752, 0.217, 0.130, 0.00)
            rv = (-0.265, 0.477, 0.137, 0.158, 0.03)
            ra = (-0.265, 0.723, 0.139, 0.119, 0.00)
            valve = g(0.02, 0.649, 0.140, 0.031, 0.04)
            core = cavity(lv)
            context = 0.70 * cavity(la) - 0.20 * cavity(rv) - 0.10 * cavity(ra)
            landmark = difference(valve, lumen(lv) + lumen(la))
            ox, od = orient((0.77, radial(lv)), (0.23, direction(valve, 0, 1)))
            motion = difference(valve + 0.45 * annulus(lv), lumen(la) + lumen(lv))

        elif cls == 1:  # A3C: an apical LV plus an adjacent LVOT/aortic branch.
            lv = (0.122, 0.435, 0.234, 0.213, -0.10)
            la = (0.157, 0.753, 0.190, 0.126, 0.05)
            ot = (-0.133, 0.572, 0.170, 0.054, -0.57)
            ao = (-0.270, 0.691, 0.106, 0.074, -0.40)
            av = g(-0.221, 0.642, 0.067, 0.027, 0.31)
            mv = g(0.136, 0.638, 0.122, 0.030, 0.05)
            core = cavity(lv)
            context = 0.35 * cavity(la) + 0.45 * tube(ot) + 0.20 * cavity(ao)
            landmark = (0.58 * difference(av, lumen(ot) + lumen(ao))
                        + 0.42 * difference(mv, lumen(lv) + lumen(la)))
            ox, od = orient((0.57, radial(lv)), (0.43, layered(ot)))
            motion = difference(av + mv, lumen(la) + lumen(ao))

        elif cls == 2:  # A4C: four cavities split by a longitudinal septum.
            lv = (0.184, 0.441, 0.185, 0.206, 0.04)
            la = (0.195, 0.754, 0.160, 0.124, 0.00)
            rv = (-0.185, 0.462, 0.157, 0.159, -0.12)
            ra = (-0.213, 0.735, 0.166, 0.128, 0.00)
            sept = g(0.006, 0.445, 0.047, 0.138)
            valves = (g(0.177, 0.643, 0.110, 0.027)
                      + g(-0.206, 0.621, 0.109, 0.029))
            core = 0.76 * cavity(lv) + 0.24 * cavity(la)
            context = 0.59 * cavity(rv) + 0.41 * cavity(ra)
            landmark = (0.73 * difference(sept, lumen(lv) + lumen(rv))
                        + 0.27 * difference(valves, lumen(la) + lumen(ra)))
            ox, od = orient((0.56, direction(sept, 1, 0)),
                            (0.29, radial(lv)), (0.15, radial(rv)))
            motion = difference(valves + 0.35 * sept, lumen(la) + lumen(ra))

        elif cls == 3:  # Mitral PSAX: closed LV ring and internal leaflets.
            lv = (0.030, 0.530, 0.347, 0.174, 0.03)
            rv = (-0.095, 0.307, 0.257, 0.058, -0.11)
            leaf = (g(0.024, 0.489, 0.150, 0.025, 0.04)
                    + 0.80 * g(0.042, 0.565, 0.138, 0.024, -0.05))
            gap = g(0.032, 0.531, 0.137, 0.024)
            core = cavity(lv)
            context = (0.72 * difference(annulus(lv), annulus(lv, 1.46, 0.22))
                       + 0.28 * tube(rv))
            landmark = difference(leaf, gap)
            ox, od = radial(lv)
            motion = difference(leaf + 0.75 * annulus(lv), annulus(lv, 1.49, 0.25))

        else:  # PLAX: shallow oblique LV, near-field RV, stacked Ao and LA.
            lv = (-0.199, 0.489, 0.354, 0.111, -0.19)
            la = (0.302, 0.667, 0.179, 0.101, 0.02)
            ao = (0.314, 0.443, 0.191, 0.065, -0.10)
            rv = (-0.159, 0.301, 0.243, 0.058, -0.10)
            hinge = g(0.067, 0.518, 0.088, 0.032, -0.32)
            partition = g(0.300, 0.555, 0.137, 0.030, -0.06)
            core = tube(lv)
            context = 0.44 * cavity(la) + 0.37 * tube(ao) + 0.19 * tube(rv)
            landmark = (0.58 * difference(hinge, lumen(lv) + lumen(la))
                        + 0.42 * difference(partition, lumen(ao) + lumen(la)))
            ox, od = orient((0.62, layered(lv)), (0.25, layered(ao)),
                            (0.13, direction(partition, 0, 1)))
            motion = difference(hinge + 0.65 * flanks(lv), lumen(la) + lumen(ao))

        return (balanced(core), balanced(context), balanced(landmark),
                ox, od, balanced(motion))

    framings = ((1.00, 0.000, 0.000),
                (0.85, -0.030, -0.027),
                (1.13, 0.028, 0.024))
    for c in range(5):
        for f, (zoom, dx, dy) in enumerate(framings):
            for side, flip in enumerate((1.0, -1.0)):
                i = 6 * c + 2 * f + side
                for j, mask in enumerate(anatomy(c, zoom, dx, dy, flip)):
                    ps[:, pos(i, j)] = mask

    # Block 2: apply signed masks to intensity, oriented structure, and
    # motion. Erase the masks after use so their lanes can hold global sums.
    m = MLP(2)
    for i in range(30):
        m.product(tmp(i, 0), pos(i, 0), [(48, 1.0)])
        m.product(tmp(i, 1), pos(i, 1), [(48, 1.0)])
        m.product(tmp(i, 2), pos(i, 2), [(48, 1.0), (52, 0.14)])
        m.product(tmp(i, 3), pos(i, 3), [(49, 1.0)])
        m.product(tmp(i, 3), pos(i, 4), [(50, 1.0)])
        m.product(tmp(i, 4), pos(i, 5), [(51, 1.0 / 1.55)])
        for j in range(6):
            m.linear(pos(i, j), [(pos(i, j), -1.0)])

    # Block 3: a uniform spatial head averages each masked map. Multiplying
    # by S converts the average to a sum of the normalized regional weights.
    a = attention(3, "spatial")
    m = MLP(3)
    for i in range(30):
        for j in range(5):
            value(a, 5 * i + j, pos(i, j), [(tmp(i, j), float(S))])
            m.linear(tmp(i, j), [(tmp(i, j), -1.0)])
        score = pos(i, 5)
        m.linear(score, [(pos(i, 0), 0.34), (pos(i, 1), 0.28),
                         (pos(i, 2), 0.17), (pos(i, 3), 0.18),
                         (pos(i, 4), 0.12)])
        # Require support from more than one contrast; a strong isolated
        # wall is less persuasive when adjacent anatomy disagrees.
        m.magnitude(score, [(pos(i, 0), 1.0), (pos(i, 1), -1.0)],
                    -0.105, 16.0)
        m.gel(score, [(pos(i, 0), -20.0)], -0.075 / 20.0)

    # Blocks 4–5: settle on one framing for the clip, not a new framing
    # on each frame. Give phase-dependent evidence only a small bonus.
    a = attention(4, "temporal")
    m = MLP(4)
    for i in range(30):
        value(a, i, tmp(i, 0), [(pos(i, 5), 1.0)])
        m.magnitude(tmp(i, 1), [(pos(i, 5), 1.0), (tmp(i, 0), -1.0)],
                    1.0, 22.0)
    a = attention(5, "temporal")
    for i in range(30):
        value(a, i, tmp(i, 2), [(tmp(i, 0), 1.0), (tmp(i, 1), 0.12)])

    # Blocks 6–8: smooth best-of-two laterality, then best-of-three framing.
    # Averaging the three reduction orders makes the latter symmetric.
    m6, m7, m8 = MLP(6), MLP(7), MLP(8)
    for c in range(5):
        start = 6 * c
        frame = [start + j for j in (0, 2, 4)]
        for i in frame:
            m6.soft_max_pair(tmp(i, 3), tmp(i, 2), tmp(i + 1, 2))
        for j, i in enumerate(frame):
            m7.soft_max_pair(tmp(i, 4), tmp(i, 3), tmp(frame[(j + 1) % 3], 3))
        out = tmp(start + 1, 3)
        for j, i in enumerate(frame):
            m8.soft_max_pair(out, tmp(i, 4), tmp(frame[(j + 2) % 3], 3), 1.0 / 3.0)
        hw[c, out] = 12.0   # Identical row norm and zero bias for each class.

    # Blocks 9–11 are exact residual identities. In a featureless clip
    # there is no anatomical evidence, and all five logits tie up to rounding.
    assert sum(a.size for a in w.values()) == 28_553_477
    return w
```

</details>

## Round 1

<details><summary>Prompt</summary>

Results of round 0 (you have 5 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `views`: balanced accuracy 0.323 (chance 0.200), accuracy 0.323
class            recall    clips you assigned to it
A2C               0.217                          48
A3C               0.117                          20
A4C               0.467                          66
PSAX Mitral       0.667                         136
PLAX Standard     0.150                          30
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        13             6            13            22             6
A3C                        11             7            15            23             4
A4C                         9             3            28            18             2
PSAX Mitral                 3             3             5            40             9
PLAX Standard              12             1             5            33             9

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Construct the specified TimeSformer without training or fitting.

    This revision makes PSAX require support from both axes of the LV ring,
    rather than rewarding the same bright arc twice. It separates A3C from
    A4C using the outflow branch versus the right-heart pair, and separates
    PLAX from the apical views using elongated, stacked structures. Local
    enclosure provides evidence for a lumen without treating black sector
    background as blood. All classes use the same framing reduction and
    readout scale. The logits are heuristic scores, not probabilities.
    """
    D, DH, FF, S, T = 384, 64, 1536, 196, 16
    N = 50
    SHRINK = 1.0 / 256.0
    w = {}

    def zeros(key, shape):
        w[key] = np.zeros(shape, dtype=np.float32)
        return w[key]

    ps = zeros("pos_spatial", (S, D))
    pt = zeros("pos_temporal", (T, D))
    pe = zeros("patch_embed.weight", (D, 256))
    zeros("patch_embed.bias", (D,))
    for b in range(12):
        p = f"blocks.{b}."
        for axis in ("temporal", "spatial"):
            a = p + f"attn_{axis}."
            zeros(a + "qkv.weight", (3 * D, D))
            zeros(a + "qkv.bias", (3 * D,))
            zeros(a + "proj.weight", (D, D))
            zeros(a + "proj.bias", (D,))
        zeros(p + "fc1.weight", (FF, D))
        zeros(p + "fc1.bias", (FF,))
        zeros(p + "fc2.weight", (D, FF))
        zeros(p + "fc2.bias", (D,))
    head = zeros("heads.views.weight", (5, D))
    zeros("heads.views.bias", (5,))

    def lane(i, j):
        return 34 + 6 * i + j

    def score(i):
        return 334 + i

    def attention(b, axis):
        p = f"blocks.{b}.attn_{axis}."
        return w[p + "qkv.weight"], w[p + "qkv.bias"], w[p + "proj.weight"]

    def value(a, slot, dst, terms, gain=1.0):
        qkv, _, proj = a
        for src, coeff in terms:
            qkv[2 * D + slot, src] += coeff
        proj[dst, slot] += gain

    def gaussian(a, h, coord, square, offset, sharpness):
        # Logits are -sharpness * |key - query - offset|^2,
        # apart from a term constant over the keys.
        qkv, bias, _ = a
        j = h * DH
        for src, off in zip(coord, offset):
            qkv[j, src] = 16.0 * sharpness
            bias[j] = 16.0 * sharpness * off
            qkv[D + j, src] = 1.0
            j += 1
        bias[j] = -8.0 * sharpness
        qkv[D + j, square] = 1.0

    class MLP:
        def __init__(self, b):
            p = f"blocks.{b}."
            self.a = w[p + "fc1.weight"]
            self.bias = w[p + "fc1.bias"]
            self.c = w[p + "fc2.weight"]
            self.n = 0

        def gel(self, dst, terms, gain, bias=0.0):
            j = self.n
            self.n += 1
            assert j < FF
            for src, coeff in terms:
                self.a[j, src] += coeff
            self.bias[j] = bias
            self.c[dst, j] = gain

        def linear(self, dst, terms, gain=1.0):
            # GELU(z) - GELU(-z) = z.
            self.gel(dst, terms, gain)
            self.gel(dst, [(src, -c) for src, c in terms], -gain)

        def magnitude(self, dst, terms, gain=1.0, sharpness=24.0):
            for s in (1.0, -1.0):
                self.gel(dst, [(src, s * sharpness * c) for src, c in terms],
                         gain / sharpness)

        def hinge(self, dst, terms, gain=1.0, sharpness=24.0, threshold=0.0):
            self.gel(dst, [(src, sharpness * c) for src, c in terms],
                     gain / sharpness, -sharpness * threshold)

        def multiply_mask(self, mask, terms):
            # Mixed finite difference of GELU: the constant, linear, and
            # pure-square terms cancel. Keep the result small so that the
            # residual local term is negligible after spatial broadcasting.
            a, b = 0.65, 0.45
            coeff = SHRINK * math.sqrt(2.0 * math.pi) / (8.0 * a * b)
            for p in (1.0, -1.0):
                for q in (1.0, -1.0):
                    self.gel(mask, [(mask, p * a)] +
                             [(src, q * b * c) for src, c in terms],
                             p * q * coeff)
            self.linear(mask, [(mask, -1.0)])

        def smooth_max(self, dst, a, b, gain=1.0):
            self.linear(dst, [(a, 0.5), (b, 0.5)], gain)
            self.magnitude(dst, [(a, 1.0), (b, -1.0)], 0.5 * gain, 32.0)

    # Patch filters: signed gradients, bright ridges, a ring/disk contrast,
    # four directed arcs, and two quadrature bands for local speckle.
    u = (np.arange(16, dtype=np.float64) - 7.5) / 8.0
    yy, xx = np.meshgrid(u, u, indexing="ij")
    r2 = xx * xx + yy * yy
    q = math.sqrt(0.5)
    normals = ((1.0, 0.0), (0.0, 1.0), (q, q), (q, -q))

    def kernel(j, k):
        k = k - k.mean()
        pe[j] = (k / np.maximum(k, 0.0).sum()).ravel()

    pe[0] = 1.0 / 256.0
    for j, (nx, ny) in enumerate(normals):
        n, t = nx * xx + ny * yy, -ny * xx + nx * yy
        kernel(1 + j, n * np.exp(-1.6 * n * n - 0.9 * t * t))
        kernel(5 + j, (1.0 - 7.0 * n * n) *
               np.exp(-3.5 * n * n - 1.1 * t * t))
    kernel(9, np.exp(-((np.sqrt(r2) - 0.65) / 0.23) ** 2) -
           np.exp(-r2 / 0.145))
    for j, (nx, ny) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
        n, t = nx * xx + ny * yy, -ny * xx + nx * yy
        d = n - 0.58 * t * t + 0.17
        kernel(10 + j, (1.0 - 12.0 * d * d) * np.exp(-6.0 * d * d - t * t))
    window = np.exp(-1.7 * r2)
    for j, (nx, ny) in enumerate((normals[0], normals[2])):
        n = nx * xx + ny * yy
        k = (4.4 + 0.8 * j) * math.pi * n
        kernel(14 + 2 * j, window * np.cos(k))
        kernel(15 + 2 * j, window * np.sin(k))

    gy, gx = np.meshgrid(np.arange(14) - 6.5, np.arange(14) - 6.5,
                         indexing="ij")
    gx, gy = gx.ravel(), gy.ravel()
    ps[:, 21], ps[:, 22], ps[:, 23] = gx, gy, gx * gx + gy * gy
    time = np.arange(T, dtype=np.float32) - 7.5
    pt[:, 24], pt[:, 25] = time, time * time

    # Transient lanes are cleared before they become hypothesis scores.
    L, R, U, B, C, PX, PY, SX, SY, TEXT, ARC_MEAN, ARC_LAG = range(334, 346)
    MEAN, LAG, EXP = 18, 19, 20
    IMAGE, ENC_X, ENC_Y, LAND, OR_X, OR_D, CLOSED, MOT = range(26, 34)

    # Block 0: average over the clip and retrieve the preceding frame
    # without wrapping the first frame to the end of the clip.
    a = attention(0, "temporal")
    value(a, 0, MEAN, [(0, 1.0)])
    value(a, 1, ARC_MEAN, [(9, 1.0)])
    gaussian(a, 1, (24,), 25, (-1.0,), 2.0)
    value(a, DH, LAG, [(0, 1.0)])
    value(a, DH + 1, ARC_LAG, [(9, 1.0)])

    a = attention(0, "spatial")
    base = [(0, 0.25), (MEAN, 0.75)]
    for h, (off, dst) in enumerate(zip(
            ((-1.42, 0.0), (1.42, 0.0), (0.0, -1.42), (0.0, 1.42), (0.0, 0.0)),
            (L, R, U, B, C))):
        gaussian(a, h, (21, 22), 23, off, 1.4)
        value(a, h * DH, dst, base)
    value(a, 5 * DH, EXP, base)

    m = MLP(0)
    image = [(0, 0.23), (MEAN, 0.65), (C, 0.12)]
    m.linear(IMAGE, image)
    m.hinge(IMAGE, image + [(EXP, -0.55)], -0.21, 14.0, 0.31)

    # A weak or absent wall on either side limits the enclosure response.
    for dst, lo, hi in ((PX, L, R), (PY, U, B)):
        m.linear(dst, [(lo, 0.5), (hi, 0.5)] + [(j, -k) for j, k in base])
        m.magnitude(dst, [(lo, 1.0), (hi, -1.0)], -0.5, 27.0)

    # Orientation is represented in doubled-angle coordinates so edge
    # polarity and the direction along a wall do not change its sign.
    for j in range(4):
        dst = OR_X if j < 2 else OR_D
        sign = 1.0 if j % 2 == 0 else -1.0
        m.magnitude(dst, [(1 + j, 1.0)], sign * (0.45 if j < 2 else 0.60))
        m.magnitude(dst, [(5 + j, 1.0)], sign * 0.34)
    m.magnitude(OR_X, [(R, 1.0), (L, -1.0)], 0.31)
    m.magnitude(OR_X, [(B, 1.0), (U, -1.0)], -0.31)
    m.magnitude(TEXT, [(9, 1.0)], 0.24)
    for j in range(10, 14):
        m.magnitude(TEXT, [(j, 1.0)], 0.11)
    for j in range(14, 18):
        m.magnitude(TEXT, [(j, 1.0)], 0.08, 32.0)
    m.magnitude(MOT, [(0, 1.0), (MEAN, -1.0)], 0.47)
    m.magnitude(MOT, [(0, 1.0), (LAG, -1.0)], 0.27)
    m.magnitude(MOT, [(9, 1.0), (ARC_MEAN, -1.0)], 0.17)
    m.magnitude(MOT, [(9, 1.0), (ARC_LAG, -1.0)], 0.09)

    # Blocks 1–2: stabilize local anatomy and form a two-axis closure map.
    value(attention(1, "temporal"), 0, MOT, [(MOT, 0.43)])
    a = attention(1, "spatial")
    gaussian(a, 0, (21, 22), 23, (0.0, 0.0), 1.2)
    value(a, 0, SX, [(PX, 1.0)])
    value(a, 1, SY, [(PY, 1.0)])
    value(a, 2, OR_X, [(OR_X, 0.23)])
    value(a, 3, OR_D, [(OR_D, 0.23)])

    m = MLP(1)
    m.hinge(ENC_X, [(PX, 0.78), (SX, 0.22)], sharpness=26.0)
    m.hinge(ENC_Y, [(PY, 0.78), (SY, 0.22)], sharpness=26.0)
    m.linear(LAND, [(IMAGE, 1.0), (TEXT, 0.18), (MOT, 0.14)])
    m = MLP(2)
    m.linear(CLOSED, [(ENC_X, 0.5), (ENC_Y, 0.5)])
    m.magnitude(CLOSED, [(ENC_X, 1.0), (ENC_Y, -1.0)], -0.62, 28.0)
    for j in range(L, ARC_LAG + 1):
        m.linear(j, [(j, -1.0)])

    # Anatomical coordinate system: X spans [-1,1], Y spans [0,1].
    # Each view has five size/position/angle hypotheses and both reflections.
    X, Y = gx / 7.0, (gy + 7.0) / 14.0
    fan = np.clip((0.18 + 1.11 * Y - np.abs(X)) / 0.18, 0.035, 1.0)
    framing = (
        (1.00, 1.00, 0.000, 0.000, 0.0),
        (0.86, 0.86, 0.025, 0.036, -5.5),
        (1.16, 1.13, -0.015, -0.029, 6.0),
        (1.03, 0.99, 0.087, 0.024, 14.0),
        (0.98, 1.05, -0.084, -0.042, -12.0),
    )

    def unit(a):
        a = a * fan
        return a / a.sum()

    def contrast(bright, dark):
        return unit(bright) - unit(dark)

    def anatomy(cls, f, flip):
        zx, zy, dx, dy, degrees = framing[f]
        if cls == 4 and f == 3:
            degrees = 21.0
        angle = math.radians(degrees)
        ca, sa = math.cos(angle), math.sin(angle)
        x0, y0 = 0.5 * (flip * X - dx), Y - 0.53 - dy
        x = 2.0 * (ca * x0 + sa * y0) / zx
        y = 0.53 + (-sa * x0 + ca * y0) / zy

        def local(e):
            cx, cy, rx, ry, slope = e
            ax = x - cx
            ay = y - cy - slope * ax
            return ax, ay, rx, ry, slope

        def g(e):
            ax, ay, rx, ry, _ = local(e)
            return np.exp(-0.5 * ((ax / rx) ** 2 + (ay / ry) ** 2))

        def shift(e, dx=0.0, dy=0.0, sx=1.0, sy=1.0):
            cx, cy, rx, ry, sl = e
            return cx + dx, cy + dy, rx * sx, ry * sy, sl

        def lumen(e):
            return g(shift(e, sx=0.55, sy=0.55))

        def ring(e):
            ax, ay, rx, ry, _ = local(e)
            r = np.sqrt((ax / rx) ** 2 + (ay / ry) ** 2)
            return np.exp(-0.5 * ((r - 1.0) / 0.235) ** 2)

        def apical_wall(e):
            _, ay, _, ry, _ = local(e)
            # The open basal end of an apical LV is not a closed ring.
            return ring(e) * (1.0 - 0.72 * np.clip((ay / ry - 0.52) / 0.48, 0, 1))

        def cavity(e, apical=False):
            return contrast(apical_wall(e) if apical else ring(e), lumen(e))

        def flanks(e):
            r = e[3]
            return (g(shift(e, dy=-r, sx=0.86, sy=0.35)) +
                    g(shift(e, dy=r, sx=0.86, sy=0.35)))

        def tube(e):
            return contrast(flanks(e), lumen(e))

        def stripe(e, sep):
            return contrast(g(e), g(shift(e, dy=-sep)) + g(shift(e, dy=sep)))

        def direction(mask, nx, ny):
            # Transform template normals into the original pixel axes.
            gx_n = flip * (2.0 * ca * nx / zx - sa * ny / zy)
            gy_n = 2.0 * sa * nx / zx + ca * ny / zy
            d = gx_n * gx_n + gy_n * gy_n + 1e-12
            m = unit(mask)
            return m * (gx_n * gx_n - gy_n * gy_n) / d, m * (2.0 * gx_n * gy_n) / d

        def radial(e, apical=False):
            ax, ay, rx, ry, sl = local(e)
            ny = ay / (ry * ry)
            return direction(apical_wall(e) if apical else ring(e),
                             ax / (rx * rx) - sl * ny, ny)

        def layer(e):
            return direction(flanks(e), -e[4], 1.0)

        def orient(*parts):
            return tuple(sum(k * p[j] for k, p in parts) for j in range(2))

        if cls == 0:  # A2C: LV/LA column, without a second chamber pair.
            lv = (0.015, 0.451, 0.255, 0.216, 0.03)
            la = (0.028, 0.751, 0.216, 0.131, 0.02)
            rv = (-0.288, 0.457, 0.145, 0.150, -0.10)
            ra = (-0.288, 0.729, 0.145, 0.112, 0.0)
            mv = (0.020, 0.648, 0.143, 0.028, 0.035)
            core = cavity(lv, True)
            context = 0.74 * cavity(la) - 0.17 * cavity(rv) - 0.09 * cavity(ra)
            mark = stripe(mv, 0.054)
            ox, od = orient((0.82, radial(lv, True)),
                            (0.18, direction(g(mv), -mv[4], 1.0)))
            shape = unit(lumen(lv))

        elif cls == 1:  # A3C: elongated LV and a separate LVOT/aortic branch.
            lv = (0.118, 0.443, 0.222, 0.213, -0.12)
            la = (0.153, 0.749, 0.191, 0.126, 0.055)
            ot = (-0.112, 0.564, 0.164, 0.055, -0.54)
            ao = (-0.255, 0.678, 0.116, 0.071, -0.36)
            partition = (-0.033, 0.697, 0.043, 0.090, 0.03)
            av = (-0.206, 0.627, 0.073, 0.026, 0.36)
            core = cavity(lv, True)
            context = 0.29 * cavity(la) + 0.48 * tube(ot) + 0.23 * cavity(ao)
            mark = (0.57 * contrast(g(partition), lumen(la) + lumen(ao)) +
                    0.43 * stripe(av, 0.047))
            ox, od = orient((0.49, radial(lv, True)), (0.40, layer(ot)),
                            (0.11, direction(g(partition), 1.0, 0.0)))
            shape = unit(lumen(lv))

        elif cls == 2:  # A4C: bilateral chamber pairs and a septal boundary.
            lv = (0.179, 0.436, 0.184, 0.212, 0.055)
            la = (0.190, 0.752, 0.161, 0.122, 0.0)
            rv = (-0.177, 0.459, 0.151, 0.155, -0.13)
            ra = (-0.208, 0.734, 0.162, 0.121, -0.03)
            sept = (0.006, 0.450, 0.046, 0.139, 0.0)
            mv = (0.176, 0.641, 0.116, 0.026, 0.02)
            tv = (-0.188, 0.613, 0.114, 0.027, -0.03)
            core = 0.73 * cavity(lv, True) + 0.27 * cavity(la)
            context = 0.56 * cavity(rv, True) + 0.44 * cavity(ra)
            mark = (0.68 * contrast(g(sept), lumen(lv) + lumen(rv)) +
                    0.17 * stripe(mv, 0.052) + 0.15 * stripe(tv, 0.051))
            ox, od = orient((0.55, direction(g(sept), 1.0, 0.0)),
                            (0.28, radial(lv, True)), (0.17, radial(rv, True)))
            shape = 0.65 * unit(lumen(lv)) + 0.35 * unit(lumen(rv))

        elif cls == 3:  # Mitral PSAX: require lateral AND axial ring support.
            lv = (0.016, 0.533, 0.342, 0.172, 0.025)
            ax, ay, rx, ry, _ = local(lv)
            ax2, ay2 = (ax / rx) ** 2, (ay / ry) ** 2
            lateral = ax2 / (ax2 + ay2 + 1e-12)
            wall = ring(lv)
            core = contrast(wall * lateral, lumen(lv))
            context = contrast(wall * (1.0 - lateral), lumen(lv))
            leaf_a = (0.008, 0.486, 0.132, 0.023, 0.06)
            leaf_b = (0.029, 0.570, 0.130, 0.023, -0.05)
            gap = (0.018, 0.530, 0.140, 0.024, 0.0)
            mark = contrast(g(leaf_a) + 0.83 * g(leaf_b), g(gap))
            ox, od = radial(lv)
            shape = unit(g(shift(lv, sx=0.46, sy=0.46)))

        else:  # PLAX: long LV and near-RV; aortic root above the LA.
            lv = (-0.192, 0.493, 0.351, 0.108, -0.14)
            ao = (0.309, 0.445, 0.186, 0.062, -0.06)
            la = (0.304, 0.662, 0.181, 0.100, 0.025)
            rv = (-0.151, 0.300, 0.250, 0.057, -0.12)
            hinge = (0.068, 0.525, 0.089, 0.027, -0.24)
            partition = (0.286, 0.546, 0.147, 0.027, -0.05)
            core = tube(lv)
            context = 0.41 * cavity(la) + 0.40 * tube(ao) + 0.19 * tube(rv)
            mark = 0.47 * stripe(hinge, 0.049) + 0.53 * stripe(partition, 0.051)
            ox, od = orient((0.63, layer(lv)), (0.24, layer(ao)),
                            (0.13, direction(g(partition), -partition[4], 1.0)))
            shape = unit(lumen(lv))

        return core, context, mark, ox, od, shape

    for c in range(5):
        for f in range(5):
            for side, flip in enumerate((1.0, -1.0)):
                i = 10 * c + 2 * f + side
                for j, mask in enumerate(anatomy(c, f, flip)):
                    ps[:, lane(i, j)] = mask

    # Blocks 3–4: multiply feature maps by anatomical masks. Three products
    # per hypothesis per block leave room for exact residual cancellation.
    m3, m4 = MLP(3), MLP(4)
    for i in range(N):
        c = i // 10
        m3.multiply_mask(lane(i, 0), [(IMAGE, 1.0)])
        m3.multiply_mask(lane(i, 1), [(IMAGE, 1.0)])
        m3.multiply_mask(lane(i, 2), [(LAND, 1.0)])
        m4.multiply_mask(lane(i, 3), [(OR_X, 1.0)])
        m4.multiply_mask(lane(i, 4), [(OR_D, 1.0)])
        if c == 3:
            shape_terms = [(CLOSED, 1.0)]
        elif c == 4:
            shape_terms = [(ENC_Y, 1.0), (ENC_X, -0.68)]
        else:
            shape_terms = [(ENC_X, 1.0), (ENC_Y, -0.68)]
        m4.multiply_mask(lane(i, 5), shape_terms)

    # Block 5: sum normalized regional evidence. The PSAX disagreement
    # penalty makes a strong arc insufficient if its orthogonal rim fails.
    a = attention(5, "spatial")
    m = MLP(5)
    mixes = (
        (0.32, 0.31, 0.13, 0.17, 0.13),
        (0.27, 0.35, 0.15, 0.16, 0.13),
        (0.29, 0.33, 0.15, 0.17, 0.12),
        (0.25, 0.25, 0.14, 0.17, 0.25),
        (0.29, 0.31, 0.15, 0.18, 0.13),
    )
    for i in range(N):
        c = i // 10
        p = [lane(i, j) for j in range(6)]
        for j in range(6):
            value(a, 6 * i + j, p[j], [(p[j], 1.0)], S / SHRINK)
        k0, k1, k2, ko, ks = mixes[c]
        m.linear(score(i), [(p[0], k0), (p[1], k1), (p[2], k2),
                            (p[3], ko), (p[4], ko), (p[5], ks)])
        if c == 3:
            m.magnitude(score(i), [(p[0], 1.0), (p[1], -1.0)], -0.21, 26.0)
            m.hinge(score(i), [(EXP, 0.11), (p[5], -1.0)], -0.18, 26.0)
        else:
            # A generic LV profile cannot substitute for the class-specific
            # adjacent structures. This is a one-sided consistency penalty.
            m.hinge(score(i), [(p[0], 0.60), (p[1], -1.0)], -0.16, 25.0)
        m.hinge(score(i), [(p[0], -1.0)], -0.09, 24.0)
        for j in range(6):
            m.linear(p[j], [(p[j], -1.0)])

    # Blocks 6–7: score a whole clip under a common framing. A small bonus
    # retains phase-dependent visibility without picking a new frame each time.
    a = attention(6, "temporal")
    m = MLP(6)
    for i in range(N):
        value(a, i, lane(i, 0), [(score(i), 1.0)])
        m.magnitude(lane(i, 1), [(score(i), 1.0), (lane(i, 0), -1.0)],
                    1.0, 32.0)
    a = attention(7, "temporal")
    for i in range(N):
        value(a, i, lane(i, 2), [(lane(i, 0), 1.0), (lane(i, 1), 0.10)])

    # Blocks 8–11: reduce both reflections and all framings in the same
    # order for every class. A small mean term tempers isolated good matches.
    m8, m9, m10, m11 = MLP(8), MLP(9), MLP(10), MLP(11)
    for c in range(5):
        start = 10 * c
        f = [start + 2 * j for j in range(5)]
        for i in f:
            m8.smooth_max(lane(i, 3), lane(i, 2), lane(i + 1, 2))
        m9.smooth_max(lane(f[1], 4), lane(f[1], 3), lane(f[2], 3))
        m9.smooth_max(lane(f[3], 4), lane(f[3], 3), lane(f[4], 3))
        m10.smooth_max(lane(start, 5), lane(f[1], 4), lane(f[3], 4))
        out = lane(start + 1, 5)
        m11.smooth_max(out, lane(start, 3), lane(start, 5), 0.86)
        m11.linear(out, [(lane(i, 3), 0.14 / 5.0) for i in f])
        head[c, out] = 14.0

    assert sum(a.size for a in w.values()) == 28_553_477
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.297 (chance 0.200), accuracy 0.297
class            recall    clips you assigned to it
A2C               0.133                          37
A3C               0.133                          35
A4C               0.267                          47
PSAX Mitral       0.483                         115
PLAX Standard     0.467                          66
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                         8            11            14            24             3
A3C                        13             8            11            20             8
A4C                         4             8            16            23             9
PSAX Mitral                 4             6             3            29            18
PLAX Standard               8             2             3            19            28
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Construct the specified TimeSformer without training or fitting.

    This revision makes PSAX require support from both axes of the LV ring,
    rather than rewarding the same bright arc twice. It separates A3C from
    A4C using the outflow branch versus the right-heart pair, and separates
    PLAX from the apical views using elongated, stacked structures. Local
    enclosure provides evidence for a lumen without treating black sector
    background as blood. All classes use the same framing reduction and
    readout scale. The logits are heuristic scores, not probabilities.
    """
    D, DH, FF, S, T = 384, 64, 1536, 196, 16
    N = 50
    SHRINK = 1.0 / 256.0
    w = {}

    def zeros(key, shape):
        w[key] = np.zeros(shape, dtype=np.float32)
        return w[key]

    ps = zeros("pos_spatial", (S, D))
    pt = zeros("pos_temporal", (T, D))
    pe = zeros("patch_embed.weight", (D, 256))
    zeros("patch_embed.bias", (D,))
    for b in range(12):
        p = f"blocks.{b}."
        for axis in ("temporal", "spatial"):
            a = p + f"attn_{axis}."
            zeros(a + "qkv.weight", (3 * D, D))
            zeros(a + "qkv.bias", (3 * D,))
            zeros(a + "proj.weight", (D, D))
            zeros(a + "proj.bias", (D,))
        zeros(p + "fc1.weight", (FF, D))
        zeros(p + "fc1.bias", (FF,))
        zeros(p + "fc2.weight", (D, FF))
        zeros(p + "fc2.bias", (D,))
    head = zeros("heads.views.weight", (5, D))
    zeros("heads.views.bias", (5,))

    def lane(i, j):
        return 34 + 6 * i + j

    def score(i):
        return 334 + i

    def attention(b, axis):
        p = f"blocks.{b}.attn_{axis}."
        return w[p + "qkv.weight"], w[p + "qkv.bias"], w[p + "proj.weight"]

    def value(a, slot, dst, terms, gain=1.0):
        qkv, _, proj = a
        for src, coeff in terms:
            qkv[2 * D + slot, src] += coeff
        proj[dst, slot] += gain

    def gaussian(a, h, coord, square, offset, sharpness):
        # Logits are -sharpness * |key - query - offset|^2,
        # apart from a term constant over the keys.
        qkv, bias, _ = a
        j = h * DH
        for src, off in zip(coord, offset):
            qkv[j, src] = 16.0 * sharpness
            bias[j] = 16.0 * sharpness * off
            qkv[D + j, src] = 1.0
            j += 1
        bias[j] = -8.0 * sharpness
        qkv[D + j, square] = 1.0

    class MLP:
        def __init__(self, b):
            p = f"blocks.{b}."
            self.a = w[p + "fc1.weight"]
            self.bias = w[p + "fc1.bias"]
            self.c = w[p + "fc2.weight"]
            self.n = 0

        def gel(self, dst, terms, gain, bias=0.0):
            j = self.n
            self.n += 1
            assert j < FF
            for src, coeff in terms:
                self.a[j, src] += coeff
            self.bias[j] = bias
            self.c[dst, j] = gain

        def linear(self, dst, terms, gain=1.0):
            # GELU(z) - GELU(-z) = z.
            self.gel(dst, terms, gain)
            self.gel(dst, [(src, -c) for src, c in terms], -gain)

        def magnitude(self, dst, terms, gain=1.0, sharpness=24.0):
            for s in (1.0, -1.0):
                self.gel(dst, [(src, s * sharpness * c) for src, c in terms],
                         gain / sharpness)

        def hinge(self, dst, terms, gain=1.0, sharpness=24.0, threshold=0.0):
            self.gel(dst, [(src, sharpness * c) for src, c in terms],
                     gain / sharpness, -sharpness * threshold)

        def multiply_mask(self, mask, terms):
            # Mixed finite difference of GELU: the constant, linear, and
            # pure-square terms cancel. Keep the result small so that the
            # residual local term is negligible after spatial broadcasting.
            a, b = 0.65, 0.45
            coeff = SHRINK * math.sqrt(2.0 * math.pi) / (8.0 * a * b)
            for p in (1.0, -1.0):
                for q in (1.0, -1.0):
                    self.gel(mask, [(mask, p * a)] +
                             [(src, q * b * c) for src, c in terms],
                             p * q * coeff)
            self.linear(mask, [(mask, -1.0)])

        def smooth_max(self, dst, a, b, gain=1.0):
            self.linear(dst, [(a, 0.5), (b, 0.5)], gain)
            self.magnitude(dst, [(a, 1.0), (b, -1.0)], 0.5 * gain, 32.0)

    # Patch filters: signed gradients, bright ridges, a ring/disk contrast,
    # four directed arcs, and two quadrature bands for local speckle.
    u = (np.arange(16, dtype=np.float64) - 7.5) / 8.0
    yy, xx = np.meshgrid(u, u, indexing="ij")
    r2 = xx * xx + yy * yy
    q = math.sqrt(0.5)
    normals = ((1.0, 0.0), (0.0, 1.0), (q, q), (q, -q))

    def kernel(j, k):
        k = k - k.mean()
        pe[j] = (k / np.maximum(k, 0.0).sum()).ravel()

    pe[0] = 1.0 / 256.0
    for j, (nx, ny) in enumerate(normals):
        n, t = nx * xx + ny * yy, -ny * xx + nx * yy
        kernel(1 + j, n * np.exp(-1.6 * n * n - 0.9 * t * t))
        kernel(5 + j, (1.0 - 7.0 * n * n) *
               np.exp(-3.5 * n * n - 1.1 * t * t))
    kernel(9, np.exp(-((np.sqrt(r2) - 0.65) / 0.23) ** 2) -
           np.exp(-r2 / 0.145))
    for j, (nx, ny) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
        n, t = nx * xx + ny * yy, -ny * xx + nx * yy
        d = n - 0.58 * t * t + 0.17
        kernel(10 + j, (1.0 - 12.0 * d * d) * np.exp(-6.0 * d * d - t * t))
    window = np.exp(-1.7 * r2)
    for j, (nx, ny) in enumerate((normals[0], normals[2])):
        n = nx * xx + ny * yy
        k = (4.4 + 0.8 * j) * math.pi * n
        kernel(14 + 2 * j, window * np.cos(k))
        kernel(15 + 2 * j, window * np.sin(k))

    gy, gx = np.meshgrid(np.arange(14) - 6.5, np.arange(14) - 6.5,
                         indexing="ij")
    gx, gy = gx.ravel(), gy.ravel()
    ps[:, 21], ps[:, 22], ps[:, 23] = gx, gy, gx * gx + gy * gy
    time = np.arange(T, dtype=np.float32) - 7.5
    pt[:, 24], pt[:, 25] = time, time * time

    # Transient lanes are cleared before they become hypothesis scores.
    L, R, U, B, C, PX, PY, SX, SY, TEXT, ARC_MEAN, ARC_LAG = range(334, 346)
    MEAN, LAG, EXP = 18, 19, 20
    IMAGE, ENC_X, ENC_Y, LAND, OR_X, OR_D, CLOSED, MOT = range(26, 34)

    # Block 0: average over the clip and retrieve the preceding frame
    # without wrapping the first frame to the end of the clip.
    a = attention(0, "temporal")
    value(a, 0, MEAN, [(0, 1.0)])
    value(a, 1, ARC_MEAN, [(9, 1.0)])
    gaussian(a, 1, (24,), 25, (-1.0,), 2.0)
    value(a, DH, LAG, [(0, 1.0)])
    value(a, DH + 1, ARC_LAG, [(9, 1.0)])

    a = attention(0, "spatial")
    base = [(0, 0.25), (MEAN, 0.75)]
    for h, (off, dst) in enumerate(zip(
            ((-1.42, 0.0), (1.42, 0.0), (0.0, -1.42), (0.0, 1.42), (0.0, 0.0)),
            (L, R, U, B, C))):
        gaussian(a, h, (21, 22), 23, off, 1.4)
        value(a, h * DH, dst, base)
    value(a, 5 * DH, EXP, base)

    m = MLP(0)
    image = [(0, 0.23), (MEAN, 0.65), (C, 0.12)]
    m.linear(IMAGE, image)
    m.hinge(IMAGE, image + [(EXP, -0.55)], -0.21, 14.0, 0.31)

    # A weak or absent wall on either side limits the enclosure response.
    for dst, lo, hi in ((PX, L, R), (PY, U, B)):
        m.linear(dst, [(lo, 0.5), (hi, 0.5)] + [(j, -k) for j, k in base])
        m.magnitude(dst, [(lo, 1.0), (hi, -1.0)], -0.5, 27.0)

    # Orientation is represented in doubled-angle coordinates so edge
    # polarity and the direction along a wall do not change its sign.
    for j in range(4):
        dst = OR_X if j < 2 else OR_D
        sign = 1.0 if j % 2 == 0 else -1.0
        m.magnitude(dst, [(1 + j, 1.0)], sign * (0.45 if j < 2 else 0.60))
        m.magnitude(dst, [(5 + j, 1.0)], sign * 0.34)
    m.magnitude(OR_X, [(R, 1.0), (L, -1.0)], 0.31)
    m.magnitude(OR_X, [(B, 1.0), (U, -1.0)], -0.31)
    m.magnitude(TEXT, [(9, 1.0)], 0.24)
    for j in range(10, 14):
        m.magnitude(TEXT, [(j, 1.0)], 0.11)
    for j in range(14, 18):
        m.magnitude(TEXT, [(j, 1.0)], 0.08, 32.0)
    m.magnitude(MOT, [(0, 1.0), (MEAN, -1.0)], 0.47)
    m.magnitude(MOT, [(0, 1.0), (LAG, -1.0)], 0.27)
    m.magnitude(MOT, [(9, 1.0), (ARC_MEAN, -1.0)], 0.17)
    m.magnitude(MOT, [(9, 1.0), (ARC_LAG, -1.0)], 0.09)

    # Blocks 1–2: stabilize local anatomy and form a two-axis closure map.
    value(attention(1, "temporal"), 0, MOT, [(MOT, 0.43)])
    a = attention(1, "spatial")
    gaussian(a, 0, (21, 22), 23, (0.0, 0.0), 1.2)
    value(a, 0, SX, [(PX, 1.0)])
    value(a, 1, SY, [(PY, 1.0)])
    value(a, 2, OR_X, [(OR_X, 0.23)])
    value(a, 3, OR_D, [(OR_D, 0.23)])

    m = MLP(1)
    m.hinge(ENC_X, [(PX, 0.78), (SX, 0.22)], sharpness=26.0)
    m.hinge(ENC_Y, [(PY, 0.78), (SY, 0.22)], sharpness=26.0)
    m.linear(LAND, [(IMAGE, 1.0), (TEXT, 0.18), (MOT, 0.14)])
    m = MLP(2)
    m.linear(CLOSED, [(ENC_X, 0.5), (ENC_Y, 0.5)])
    m.magnitude(CLOSED, [(ENC_X, 1.0), (ENC_Y, -1.0)], -0.62, 28.0)
    for j in range(L, ARC_LAG + 1):
        m.linear(j, [(j, -1.0)])

    # Anatomical coordinate system: X spans [-1,1], Y spans [0,1].
    # Each view has five size/position/angle hypotheses and both reflections.
    X, Y = gx / 7.0, (gy + 7.0) / 14.0
    fan = np.clip((0.18 + 1.11 * Y - np.abs(X)) / 0.18, 0.035, 1.0)
    framing = (
        (1.00, 1.00, 0.000, 0.000, 0.0),
        (0.86, 0.86, 0.025, 0.036, -5.5),
        (1.16, 1.13, -0.015, -0.029, 6.0),
        (1.03, 0.99, 0.087, 0.024, 14.0),
        (0.98, 1.05, -0.084, -0.042, -12.0),
    )

    def unit(a):
        a = a * fan
        return a / a.sum()

    def contrast(bright, dark):
        return unit(bright) - unit(dark)

    def anatomy(cls, f, flip):
        zx, zy, dx, dy, degrees = framing[f]
        if cls == 4 and f == 3:
            degrees = 21.0
        angle = math.radians(degrees)
        ca, sa = math.cos(angle), math.sin(angle)
        x0, y0 = 0.5 * (flip * X - dx), Y - 0.53 - dy
        x = 2.0 * (ca * x0 + sa * y0) / zx
        y = 0.53 + (-sa * x0 + ca * y0) / zy

        def local(e):
            cx, cy, rx, ry, slope = e
            ax = x - cx
            ay = y - cy - slope * ax
            return ax, ay, rx, ry, slope

        def g(e):
            ax, ay, rx, ry, _ = local(e)
            return np.exp(-0.5 * ((ax / rx) ** 2 + (ay / ry) ** 2))

        def shift(e, dx=0.0, dy=0.0, sx=1.0, sy=1.0):
            cx, cy, rx, ry, sl = e
            return cx + dx, cy + dy, rx * sx, ry * sy, sl

        def lumen(e):
            return g(shift(e, sx=0.55, sy=0.55))

        def ring(e):
            ax, ay, rx, ry, _ = local(e)
            r = np.sqrt((ax / rx) ** 2 + (ay / ry) ** 2)
            return np.exp(-0.5 * ((r - 1.0) / 0.235) ** 2)

        def apical_wall(e):
            _, ay, _, ry, _ = local(e)
            # The open basal end of an apical LV is not a closed ring.
            return ring(e) * (1.0 - 0.72 * np.clip((ay / ry - 0.52) / 0.48, 0, 1))

        def cavity(e, apical=False):
            return contrast(apical_wall(e) if apical else ring(e), lumen(e))

        def flanks(e):
            r = e[3]
            return (g(shift(e, dy=-r, sx=0.86, sy=0.35)) +
                    g(shift(e, dy=r, sx=0.86, sy=0.35)))

        def tube(e):
            return contrast(flanks(e), lumen(e))

        def stripe(e, sep):
            return contrast(g(e), g(shift(e, dy=-sep)) + g(shift(e, dy=sep)))

        def direction(mask, nx, ny):
            # Transform template normals into the original pixel axes.
            gx_n = flip * (2.0 * ca * nx / zx - sa * ny / zy)
            gy_n = 2.0 * sa * nx / zx + ca * ny / zy
            d = gx_n * gx_n + gy_n * gy_n + 1e-12
            m = unit(mask)
            return m * (gx_n * gx_n - gy_n * gy_n) / d, m * (2.0 * gx_n * gy_n) / d

        def radial(e, apical=False):
            ax, ay, rx, ry, sl = local(e)
            ny = ay / (ry * ry)
            return direction(apical_wall(e) if apical else ring(e),
                             ax / (rx * rx) - sl * ny, ny)

        def layer(e):
            return direction(flanks(e), -e[4], 1.0)

        def orient(*parts):
            return tuple(sum(k * p[j] for k, p in parts) for j in range(2))

        if cls == 0:  # A2C: LV/LA column, without a second chamber pair.
            lv = (0.015, 0.451, 0.255, 0.216, 0.03)
            la = (0.028, 0.751, 0.216, 0.131, 0.02)
            rv = (-0.288, 0.457, 0.145, 0.150, -0.10)
            ra = (-0.288, 0.729, 0.145, 0.112, 0.0)
            mv = (0.020, 0.648, 0.143, 0.028, 0.035)
            core = cavity(lv, True)
            context = 0.74 * cavity(la) - 0.17 * cavity(rv) - 0.09 * cavity(ra)
            mark = stripe(mv, 0.054)
            ox, od = orient((0.82, radial(lv, True)),
                            (0.18, direction(g(mv), -mv[4], 1.0)))
            shape = unit(lumen(lv))

        elif cls == 1:  # A3C: elongated LV and a separate LVOT/aortic branch.
            lv = (0.118, 0.443, 0.222, 0.213, -0.12)
            la = (0.153, 0.749, 0.191, 0.126, 0.055)
            ot = (-0.112, 0.564, 0.164, 0.055, -0.54)
            ao = (-0.255, 0.678, 0.116, 0.071, -0.36)
            partition = (-0.033, 0.697, 0.043, 0.090, 0.03)
            av = (-0.206, 0.627, 0.073, 0.026, 0.36)
            core = cavity(lv, True)
            context = 0.29 * cavity(la) + 0.48 * tube(ot) + 0.23 * cavity(ao)
            mark = (0.57 * contrast(g(partition), lumen(la) + lumen(ao)) +
                    0.43 * stripe(av, 0.047))
            ox, od = orient((0.49, radial(lv, True)), (0.40, layer(ot)),
                            (0.11, direction(g(partition), 1.0, 0.0)))
            shape = unit(lumen(lv))

        elif cls == 2:  # A4C: bilateral chamber pairs and a septal boundary.
            lv = (0.179, 0.436, 0.184, 0.212, 0.055)
            la = (0.190, 0.752, 0.161, 0.122, 0.0)
            rv = (-0.177, 0.459, 0.151, 0.155, -0.13)
            ra = (-0.208, 0.734, 0.162, 0.121, -0.03)
            sept = (0.006, 0.450, 0.046, 0.139, 0.0)
            mv = (0.176, 0.641, 0.116, 0.026, 0.02)
            tv = (-0.188, 0.613, 0.114, 0.027, -0.03)
            core = 0.73 * cavity(lv, True) + 0.27 * cavity(la)
            context = 0.56 * cavity(rv, True) + 0.44 * cavity(ra)
            mark = (0.68 * contrast(g(sept), lumen(lv) + lumen(rv)) +
                    0.17 * stripe(mv, 0.052) + 0.15 * stripe(tv, 0.051))
            ox, od = orient((0.55, direction(g(sept), 1.0, 0.0)),
                            (0.28, radial(lv, True)), (0.17, radial(rv, True)))
            shape = 0.65 * unit(lumen(lv)) + 0.35 * unit(lumen(rv))

        elif cls == 3:  # Mitral PSAX: require lateral AND axial ring support.
            lv = (0.016, 0.533, 0.342, 0.172, 0.025)
            ax, ay, rx, ry, _ = local(lv)
            ax2, ay2 = (ax / rx) ** 2, (ay / ry) ** 2
            lateral = ax2 / (ax2 + ay2 + 1e-12)
            wall = ring(lv)
            core = contrast(wall * lateral, lumen(lv))
            context = contrast(wall * (1.0 - lateral), lumen(lv))
            leaf_a = (0.008, 0.486, 0.132, 0.023, 0.06)
            leaf_b = (0.029, 0.570, 0.130, 0.023, -0.05)
            gap = (0.018, 0.530, 0.140, 0.024, 0.0)
            mark = contrast(g(leaf_a) + 0.83 * g(leaf_b), g(gap))
            ox, od = radial(lv)
            shape = unit(g(shift(lv, sx=0.46, sy=0.46)))

        else:  # PLAX: long LV and near-RV; aortic root above the LA.
            lv = (-0.192, 0.493, 0.351, 0.108, -0.14)
            ao = (0.309, 0.445, 0.186, 0.062, -0.06)
            la = (0.304, 0.662, 0.181, 0.100, 0.025)
            rv = (-0.151, 0.300, 0.250, 0.057, -0.12)
            hinge = (0.068, 0.525, 0.089, 0.027, -0.24)
            partition = (0.286, 0.546, 0.147, 0.027, -0.05)
            core = tube(lv)
            context = 0.41 * cavity(la) + 0.40 * tube(ao) + 0.19 * tube(rv)
            mark = 0.47 * stripe(hinge, 0.049) + 0.53 * stripe(partition, 0.051)
            ox, od = orient((0.63, layer(lv)), (0.24, layer(ao)),
                            (0.13, direction(g(partition), -partition[4], 1.0)))
            shape = unit(lumen(lv))

        return core, context, mark, ox, od, shape

    for c in range(5):
        for f in range(5):
            for side, flip in enumerate((1.0, -1.0)):
                i = 10 * c + 2 * f + side
                for j, mask in enumerate(anatomy(c, f, flip)):
                    ps[:, lane(i, j)] = mask

    # Blocks 3–4: multiply feature maps by anatomical masks. Three products
    # per hypothesis per block leave room for exact residual cancellation.
    m3, m4 = MLP(3), MLP(4)
    for i in range(N):
        c = i // 10
        m3.multiply_mask(lane(i, 0), [(IMAGE, 1.0)])
        m3.multiply_mask(lane(i, 1), [(IMAGE, 1.0)])
        m3.multiply_mask(lane(i, 2), [(LAND, 1.0)])
        m4.multiply_mask(lane(i, 3), [(OR_X, 1.0)])
        m4.multiply_mask(lane(i, 4), [(OR_D, 1.0)])
        if c == 3:
            shape_terms = [(CLOSED, 1.0)]
        elif c == 4:
            shape_terms = [(ENC_Y, 1.0), (ENC_X, -0.68)]
        else:
            shape_terms = [(ENC_X, 1.0), (ENC_Y, -0.68)]
        m4.multiply_mask(lane(i, 5), shape_terms)

    # Block 5: sum normalized regional evidence. The PSAX disagreement
    # penalty makes a strong arc insufficient if its orthogonal rim fails.
    a = attention(5, "spatial")
    m = MLP(5)
    mixes = (
        (0.32, 0.31, 0.13, 0.17, 0.13),
        (0.27, 0.35, 0.15, 0.16, 0.13),
        (0.29, 0.33, 0.15, 0.17, 0.12),
        (0.25, 0.25, 0.14, 0.17, 0.25),
        (0.29, 0.31, 0.15, 0.18, 0.13),
    )
    for i in range(N):
        c = i // 10
        p = [lane(i, j) for j in range(6)]
        for j in range(6):
            value(a, 6 * i + j, p[j], [(p[j], 1.0)], S / SHRINK)
        k0, k1, k2, ko, ks = mixes[c]
        m.linear(score(i), [(p[0], k0), (p[1], k1), (p[2], k2),
                            (p[3], ko), (p[4], ko), (p[5], ks)])
        if c == 3:
            m.magnitude(score(i), [(p[0], 1.0), (p[1], -1.0)], -0.21, 26.0)
            m.hinge(score(i), [(EXP, 0.11), (p[5], -1.0)], -0.18, 26.0)
        else:
            # A generic LV profile cannot substitute for the class-specific
            # adjacent structures. This is a one-sided consistency penalty.
            m.hinge(score(i), [(p[0], 0.60), (p[1], -1.0)], -0.16, 25.0)
        m.hinge(score(i), [(p[0], -1.0)], -0.09, 24.0)
        for j in range(6):
            m.linear(p[j], [(p[j], -1.0)])

    # Blocks 6–7: score a whole clip under a common framing. A small bonus
    # retains phase-dependent visibility without picking a new frame each time.
    a = attention(6, "temporal")
    m = MLP(6)
    for i in range(N):
        value(a, i, lane(i, 0), [(score(i), 1.0)])
        m.magnitude(lane(i, 1), [(score(i), 1.0), (lane(i, 0), -1.0)],
                    1.0, 32.0)
    a = attention(7, "temporal")
    for i in range(N):
        value(a, i, lane(i, 2), [(lane(i, 0), 1.0), (lane(i, 1), 0.10)])

    # Blocks 8–11: reduce both reflections and all framings in the same
    # order for every class. A small mean term tempers isolated good matches.
    m8, m9, m10, m11 = MLP(8), MLP(9), MLP(10), MLP(11)
    for c in range(5):
        start = 10 * c
        f = [start + 2 * j for j in range(5)]
        for i in f:
            m8.smooth_max(lane(i, 3), lane(i, 2), lane(i + 1, 2))
        m9.smooth_max(lane(f[1], 4), lane(f[1], 3), lane(f[2], 3))
        m9.smooth_max(lane(f[3], 4), lane(f[3], 3), lane(f[4], 3))
        m10.smooth_max(lane(start, 5), lane(f[1], 4), lane(f[3], 4))
        out = lane(start + 1, 5)
        m11.smooth_max(out, lane(start, 3), lane(start, 5), 0.86)
        m11.linear(out, [(lane(i, 3), 0.14 / 5.0) for i in f])
        head[c, out] = 14.0

    assert sum(a.size for a in w.values()) == 28_553_477
    return w
```

</details>

## Round 2

<details><summary>Prompt</summary>

Results of round 1 (you have 4 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `views`: balanced accuracy 0.297 (chance 0.200), accuracy 0.297
class            recall    clips you assigned to it
A2C               0.133                          37
A3C               0.133                          35
A4C               0.267                          47
PSAX Mitral       0.483                         115
PLAX Standard     0.467                          66
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                         8            11            14            24             3
A3C                        13             8            11            20             8
A4C                         4             8            16            23             9
PSAX Mitral                 4             6             3            29            18
PLAX Standard               8             2             3            19            28

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build the specified TimeSformer directly, without fitting.

    The previous revision improved PLAX but still confused apical views
    with PSAX. This version tests short-axis closure in both directions
    and at two distances, then checks whether the surrounding anatomy
    supports that interpretation. Apical views share an open-ended LV
    model and compete on the LA, right-heart pair, and outflow tract.
    All logits are unvalidated heuristic scores, not probabilities.
    """
    D, DH, FF, S, T = 384, 64, 1536, 196, 16
    N, SHRINK = 40, 1.0 / 256.0
    w = {}

    def zeros(key, shape):
        arr = np.zeros(shape, dtype=np.float32)
        w[key] = arr
        return arr

    ps = zeros("pos_spatial", (S, D))
    pt = zeros("pos_temporal", (T, D))
    pe = zeros("patch_embed.weight", (D, 256))
    zeros("patch_embed.bias", (D,))
    for b in range(12):
        p = f"blocks.{b}."
        for axis in ("temporal", "spatial"):
            a = p + f"attn_{axis}."
            zeros(a + "qkv.weight", (3 * D, D))
            zeros(a + "qkv.bias", (3 * D,))
            zeros(a + "proj.weight", (D, D))
            zeros(a + "proj.bias", (D,))
        zeros(p + "fc1.weight", (FF, D))
        zeros(p + "fc1.bias", (FF,))
        zeros(p + "fc2.weight", (D, FF))
        zeros(p + "fc2.bias", (D,))
    head = zeros("heads.views.weight", (5, D))
    zeros("heads.views.bias", (5,))

    def lane(i, j):
        return 64 + 8 * i + j

    def attention(b, axis):
        p = f"blocks.{b}.attn_{axis}."
        return w[p + "qkv.weight"], w[p + "qkv.bias"], w[p + "proj.weight"]

    def value(a, slot, dst, terms, gain=1.0):
        qkv, _, proj = a
        for src, k in terms:
            qkv[2 * D + slot, src] += k
        proj[dst, slot] += gain

    def gaussian(a, h, coords, square, offsets, alpha):
        # The query-key product encodes a Gaussian in relative position.
        # The omitted squared-query term cancels in softmax.
        qkv, bias, _ = a
        j = h * DH
        for src, off in zip(coords, offsets):
            qkv[j, src] = 16.0 * alpha
            bias[j] = 16.0 * alpha * off
            qkv[D + j, src] = 1.0
            j += 1
        bias[j] = -8.0 * alpha
        qkv[D + j, square] = 1.0

    class MLP:
        def __init__(self, b):
            p = f"blocks.{b}."
            self.a = w[p + "fc1.weight"]
            self.bias = w[p + "fc1.bias"]
            self.c = w[p + "fc2.weight"]
            self.n = 0

        def gel(self, dst, terms, gain, bias=0.0):
            j = self.n
            self.n += 1
            assert j < FF
            for src, k in terms:
                self.a[j, src] += k
            self.bias[j] = bias
            self.c[dst, j] = gain

        def linear(self, dst, terms, gain=1.0):
            # GELU(z) - GELU(-z) = z.
            self.gel(dst, terms, gain)
            self.gel(dst, [(s, -k) for s, k in terms], -gain)

        def magnitude(self, dst, terms, gain=1.0, sharpness=28.0):
            for sgn in (1.0, -1.0):
                self.gel(dst, [(s, sgn * sharpness * k) for s, k in terms],
                         gain / sharpness)

        def hinge(self, dst, terms, gain=1.0, sharpness=36.0, threshold=0.0):
            self.gel(dst, [(s, sharpness * k) for s, k in terms],
                     gain / sharpness, -sharpness * threshold)

        def multiply_mask(self, dst, terms):
            # Mixed GELU difference approximates mask*feature. Cancel
            # the original mask and store a small local product so that
            # it contributes negligibly after the spatial sum is broadcast.
            a, b = 0.60, 0.36
            k = SHRINK * math.sqrt(2.0 * math.pi) / (8.0 * a * b)
            for p in (1.0, -1.0):
                for q in (1.0, -1.0):
                    self.gel(dst, [(dst, p * a)] +
                             [(s, q * b * c) for s, c in terms], p * q * k)
            self.linear(dst, [(dst, -1.0)])

        def best_pair(self, dst, a, b, gain=1.0):
            self.linear(dst, [(a, 0.5), (b, 0.5)], gain)
            self.magnitude(dst, [(a, 1.0), (b, -1.0)], gain * 0.5, 64.0)

    # Patch filters have zero DC and equal positive/negative lobe mass,
    # except the mean. Normals (not tangents) define wall orientation.
    u = (np.arange(16, dtype=np.float64) - 7.5) / 8.0
    yy, xx = np.meshgrid(u, u, indexing="ij")
    rr = xx * xx + yy * yy
    q = math.sqrt(0.5)
    normals = ((1.0, 0.0), (0.0, 1.0), (q, q), (q, -q))

    def filter_row(j, k):
        k = k - k.mean()
        pe[j] = (k / np.maximum(k, 0.0).sum()).ravel()

    pe[0] = 1.0 / 256.0
    for j, (nx, ny) in enumerate(normals):
        n, t = nx * xx + ny * yy, -ny * xx + nx * yy
        filter_row(1 + j, n * np.exp(-1.8 * n * n - 1.1 * t * t))
        filter_row(5 + j, (1.0 - 7.4 * n * n) *
                   np.exp(-3.4 * n * n - 1.2 * t * t))
    filter_row(9, np.exp(-((np.sqrt(rr) - 0.65) / 0.23) ** 2)
               - np.exp(-rr / 0.14))
    for j, (nx, ny) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
        n, t = nx * xx + ny * yy, -ny * xx + nx * yy
        d = n - 0.62 * t * t + 0.17
        filter_row(10 + j, (1.0 - 11.0 * d * d) *
                   np.exp(-5.9 * d * d - 1.1 * t * t))
    for j, (nx, ny) in enumerate((normals[0], normals[2])):
        z = (4.4 + 0.8 * j) * math.pi * (nx * xx + ny * yy)
        filter_row(14 + 2 * j, np.exp(-1.8 * rr) * np.cos(z))
        filter_row(15 + 2 * j, np.exp(-1.8 * rr) * np.sin(z))

    TT, TT2, XX, YY, RR = range(18, 23)
    MEAN, ARC_MEAN, LAG, ARC_LAG, EXP, CENTER = range(23, 29)
    NEAR, FAR = tuple(range(29, 33)), tuple(range(33, 37))
    NX, NY, FX, FY = range(37, 41)
    IMAGE, OX, OD, TEX, MOT, ENC_X, ENC_Y, CLOSED, LAND = range(41, 50)

    gy, gx = np.meshgrid(np.arange(14) - 6.5, np.arange(14) - 6.5,
                         indexing="ij")
    gx, gy = gx.ravel(), gy.ravel()
    ps[:, XX], ps[:, YY], ps[:, RR] = gx, gy, gx * gx + gy * gy
    ti = np.arange(T, dtype=np.float32) - 7.5
    pt[:, TT], pt[:, TT2] = ti, ti * ti

    # Block 0: temporal background and previous-frame comparisons.
    # The lag attention clips at the start; it does not wrap.
    a = attention(0, "temporal")
    value(a, 0, MEAN, [(0, 1.0)])
    value(a, 1, ARC_MEAN, [(9, 1.0)])
    gaussian(a, 1, (TT,), TT2, (-1.0,), 2.1)
    value(a, DH, LAG, [(0, 1.0)])
    value(a, DH + 1, ARC_LAG, [(9, 1.0)])

    a = attention(0, "spatial")
    base = [(0, 0.24), (MEAN, 0.76)]
    offsets = ((-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0))
    for h, (dx, dy) in enumerate(offsets):
        gaussian(a, h, (XX, YY), RR, (1.40 * dx, 1.40 * dy), 1.42)
        value(a, h * DH, NEAR[h], base)
    gaussian(a, 4, (XX, YY), RR, (0.0, 0.0), 1.50)
    value(a, 4 * DH, CENTER, base)
    value(a, 5 * DH, EXP, base)

    m = MLP(0)
    im = [(0, 0.19), (MEAN, 0.69), (CENTER, 0.12)]
    m.linear(IMAGE, im)
    m.hinge(IMAGE, im + [(EXP, -0.65)], -0.24, 16.0, 0.29)
    for j in range(4):
        dst = OX if j < 2 else OD
        sign = 1.0 if j % 2 == 0 else -1.0
        m.magnitude(dst, [(1 + j, 1.0)], 0.51 * sign)
        m.magnitude(dst, [(5 + j, 1.0)], 0.36 * sign)
    for a0, a1, sign in ((NEAR[0], NEAR[1], 1.0),
                          (NEAR[2], NEAR[3], -1.0)):
        m.magnitude(OX, [(a1, 1.0), (a0, -1.0)], 0.25 * sign)
    for j in range(9, 18):
        gain = 0.24 if j == 9 else (0.12 if j < 14 else 0.07)
        m.magnitude(TEX, [(j, 1.0)], gain, 32.0)
    for now, then, k in ((0, MEAN, 0.47), (0, LAG, 0.25),
                         (9, ARC_MEAN, 0.18), (9, ARC_LAG, 0.10)):
        m.magnitude(MOT, [(now, 1.0), (then, -1.0)], k)

    # Block 1: retrieve a second radius. Enclosure is limited by the
    # weaker opposing wall; a single bright sector boundary is insufficient.
    a = attention(1, "temporal")
    value(a, 0, MOT, [(MOT, 1.0)], 0.62)
    a = attention(1, "spatial")
    for h, (dx, dy) in enumerate(offsets):
        gaussian(a, h, (XX, YY), RR, (2.65 * dx, 2.65 * dy), 0.96)
        value(a, h * DH, FAR[h], base)
    gaussian(a, 4, (XX, YY), RR, (0.0, 0.0), 1.05)
    value(a, 4 * DH, OX, [(OX, 1.0)], 0.23)
    value(a, 4 * DH + 1, OD, [(OD, 1.0)], 0.23)
    m = MLP(1)
    for dst, l, r in ((NX, *NEAR[:2]), (NY, *NEAR[2:]),
                      (FX, *FAR[:2]), (FY, *FAR[2:])):
        m.linear(dst, [(l, 0.5), (r, 0.5)] + [(j, -k) for j, k in base])
        m.magnitude(dst, [(l, 1.0), (r, -1.0)], -0.50, 40.0)
    m.linear(LAND, [(IMAGE, 1.0), (TEX, 0.19), (MOT, 0.08)])

    # Block 2: compare axial enclosure and require both axes at a
    # compatible radius for the closed-cavity feature.
    m = MLP(2)
    for dst, near, far in ((ENC_X, NX, FX), (ENC_Y, NY, FY)):
        m.hinge(dst, [(near, 1.0)], 0.50, 36.0)
        m.hinge(dst, [(far, 1.0)], 0.50, 36.0)
    for ax, ay, k in ((NX, NY, 0.38), (FX, FY, 0.62)):
        m.hinge(CLOSED, [(ax, 1.0)], 0.50 * k, 36.0)
        m.hinge(CLOSED, [(ay, 1.0)], 0.50 * k, 36.0)
        m.magnitude(CLOSED, [(ax, 1.0), (ay, -1.0)], -0.47 * k, 36.0)

    # Coordinate masks describe anatomical relations, not fitted clips.
    # X has twice the numerical span of Y; the rotation is in pixel axes.
    X, Y = gx / 7.0, (gy + 7.0) / 14.0
    fan = np.clip((0.21 + 1.10 * Y - np.abs(X)) / 0.18, 0.05, 1.0)
    frames = (
        (1.00, 1.00, 0.000, 0.000, 0.0),
        (0.89, 0.89, 0.018, -0.078, -5.0),
        (0.95, 1.03, -0.030, 0.071, 7.0),
        (1.12, 1.07, 0.056, -0.012, 14.0),
    )

    def unit(a):
        a = a * fan
        return a / a.sum()

    def contrast(bright, dark):
        return unit(bright) - unit(dark)

    def anatomy(cls, f, flip):
        zx, zy, dx, dy, theta = frames[f]
        if cls == 4:
            # PLAX has a broader range of long-axis inclinations.
            theta = (0.0, -12.0, 9.0, 23.0)[f]
        elif cls == 3:
            theta = (0.0, -3.0, 4.0, 8.0)[f]
        theta = math.radians(theta)
        ca, sa = math.cos(theta), math.sin(theta)
        xx0, yy0 = (flip * X - dx) * 0.5, Y - 0.53 - dy
        x = 2.0 * (ca * xx0 + sa * yy0) / zx
        y = 0.53 + (-sa * xx0 + ca * yy0) / zy

        def local(e):
            cx, cy, rx, ry, sl = e
            ax = x - cx
            return ax, y - cy - sl * ax, rx, ry, sl

        def g(e):
            ax, ay, rx, ry, _ = local(e)
            return np.exp(-0.5 * ((ax / rx) ** 2 + (ay / ry) ** 2))

        def change(e, dx=0.0, dy=0.0, sx=1.0, sy=1.0):
            cx, cy, rx, ry, sl = e
            return cx + dx, cy + dy, rx * sx, ry * sy, sl

        def lumen(e):
            return g(change(e, sx=0.53, sy=0.57))

        def ring(e, radius=1.0, width=0.23):
            ax, ay, rx, ry, _ = local(e)
            r = np.sqrt((ax / rx) ** 2 + (ay / ry) ** 2)
            return np.exp(-0.5 * ((r - radius) / width) ** 2)

        def wall(e, opened=False):
            r = ring(e)
            if opened:
                _, ay, _, ry, _ = local(e)
                r = r * (1.0 - 0.79 * np.clip((ay / ry - 0.46) / 0.56, 0, 1))
            return r

        def cavity(e, opened=False):
            return contrast(wall(e, opened), lumen(e))

        def flanks(e):
            r = e[3]
            return (g(change(e, dy=-r, sx=0.90, sy=0.36)) +
                    g(change(e, dy=r, sx=0.90, sy=0.36)))

        def tube(e):
            return contrast(flanks(e), lumen(e))

        def stripe(e, sep):
            return contrast(g(e), g(change(e, dy=-sep)) + g(change(e, dy=sep)))

        def direction(mask, nx, ny):
            nx0 = flip * (2.0 * ca * nx / zx - sa * ny / zy)
            ny0 = 2.0 * sa * nx / zx + ca * ny / zy
            den = nx0 * nx0 + ny0 * ny0 + 1e-12
            m = unit(mask)
            return m * (nx0 * nx0 - ny0 * ny0) / den, m * (2.0 * nx0 * ny0) / den

        def radial(e, opened=False):
            ax, ay, rx, ry, sl = local(e)
            ny = ay / (ry * ry)
            return direction(wall(e, opened), ax / (rx * rx) - sl * ny, ny)

        def planar(e):
            return direction(flanks(e), -e[4], 1.0)

        def orient(*parts):
            return tuple(sum(k * a[j] for k, a in parts) for j in range(2))

        if cls == 0:
            # A2C: one open long-axis LV and its LA, not a bilateral pair.
            lv = (0.025, 0.432, 0.250, 0.222, 0.02)
            la = (0.037, 0.742, 0.215, 0.126, 0.03)
            mv = (0.030, 0.638, 0.149, 0.030, 0.055)
            rv = (-0.288, 0.444, 0.150, 0.158, -0.12)
            ra = (-0.284, 0.719, 0.143, 0.117, 0.02)
            core = cavity(lv, True)
            context = cavity(la)
            detail = stripe(mv, 0.054)
            ox, od = orient((0.81, radial(lv, True)),
                            (0.19, direction(g(mv), -mv[4], 1.0)))
            shape = unit(lumen(lv))
            extra = 0.58 * cavity(rv, True) + 0.42 * cavity(ra)
            motion = contrast(g(mv) + 0.40 * wall(lv, True), lumen(lv) + lumen(la))

        elif cls == 1:
            # A3C: open LV/LA column and a narrow branching LVOT.
            lv = (0.115, 0.430, 0.225, 0.219, -0.095)
            la = (0.152, 0.747, 0.187, 0.126, 0.05)
            ot = (-0.117, 0.554, 0.174, 0.060, -0.51)
            ao = (-0.258, 0.668, 0.111, 0.072, -0.40)
            av = (-0.217, 0.622, 0.084, 0.030, 0.30)
            ridge = (-0.023, 0.691, 0.047, 0.093, 0.03)
            core = cavity(lv, True)
            context = 0.81 * cavity(la) + 0.19 * cavity(ao)
            detail = 0.78 * tube(ot) + 0.22 * cavity(ao)
            ox, od = orient((0.52, radial(lv, True)), (0.42, planar(ot)),
                            (0.06, direction(g(ridge), 1.0, 0.0)))
            shape = unit(lumen(lv))
            extra = (0.63 * contrast(g(ridge), lumen(la) + lumen(ao)) +
                     0.37 * stripe(av, 0.052))
            motion = contrast(g(av) + 0.40 * flanks(ot), lumen(la) + lumen(ot))

        elif cls == 2:
            # A4C: each of two ventricular lumens leads to an atrium;
            # the central septum must be brighter than either lumen.
            lv = (0.176, 0.427, 0.190, 0.215, 0.050)
            rv = (-0.174, 0.449, 0.156, 0.159, -0.12)
            la = (0.194, 0.748, 0.162, 0.125, 0.005)
            ra = (-0.212, 0.729, 0.166, 0.124, -0.025)
            sept = (0.005, 0.439, 0.049, 0.138, 0.0)
            mv = (0.174, 0.632, 0.119, 0.029, 0.03)
            tv = (-0.184, 0.608, 0.120, 0.030, -0.065)
            core = cavity(lv, True)
            context = 0.66 * cavity(la) + 0.34 * cavity(ra)
            detail = 0.72 * cavity(rv, True) + 0.28 * cavity(ra)
            ox, od = orient((0.54, direction(g(sept), 1.0, 0.0)),
                            (0.28, radial(lv, True)), (0.18, radial(rv, True)))
            shape = 0.64 * unit(lumen(lv)) + 0.36 * unit(lumen(rv))
            extra = (0.76 * contrast(g(sept), lumen(lv) + lumen(rv)) +
                     0.12 * stripe(mv, 0.055) + 0.12 * stripe(tv, 0.054))
            motion = contrast(g(mv) + g(tv) + 0.45 * g(sept), lumen(la) + lumen(ra))

        elif cls == 3:
            # PSAX: separate sidewalls from top/bottom walls. A single
            # bright segment must not contribute strongly to both tests.
            lv = (0.014, 0.515, 0.332, 0.169, 0.01)
            ax, ay, rx, ry, _ = local(lv)
            sx, sy = (ax / rx) ** 4, (ay / ry) ** 4
            side = sx / (sx + sy + 1e-12)
            r = ring(lv)
            core = contrast(r * side, lumen(lv))
            context = contrast(r * (1.0 - side), lumen(lv))
            ma = (0.016, 0.474, 0.142, 0.024, 0.055)
            mb = (0.023, 0.558, 0.140, 0.024, -0.04)
            gap = (0.020, 0.516, 0.139, 0.025, 0.0)
            detail = contrast(g(ma) + g(mb), g(gap))
            ox, od = radial(lv)
            shape = unit(g(change(lv, sx=0.47, sy=0.47)))
            # A compact rim should stand out against its immediate
            # exterior. This has low weight because RV and pericardium vary.
            extra = contrast(r, ring(lv, 1.53, 0.25))
            motion = contrast(r + 0.45 * (g(ma) + g(mb)), ring(lv, 1.49, 0.27))

        else:
            # PLAX: LV and near RV are elongated, while the Ao and LA
            # are stacked at the basal end rather than along a deep apex.
            lv = (-0.192, 0.490, 0.358, 0.111, -0.155)
            ao = (0.313, 0.439, 0.184, 0.067, -0.055)
            la = (0.306, 0.661, 0.192, 0.107, 0.015)
            rv = (-0.152, 0.295, 0.246, 0.059, -0.115)
            mv = (0.073, 0.520, 0.098, 0.032, -0.27)
            part = (0.292, 0.548, 0.148, 0.030, -0.055)
            core = tube(lv)
            context = 0.58 * cavity(la) + 0.42 * tube(ao)
            detail = 0.59 * tube(rv) + 0.41 * stripe(part, 0.055)
            ox, od = orient((0.63, planar(lv)), (0.25, planar(ao)),
                            (0.12, direction(g(part), -part[4], 1.0)))
            shape = unit(lumen(lv))
            extra = 0.51 * stripe(mv, 0.053) + 0.49 * stripe(part, 0.061)
            motion = contrast(g(mv) + 0.65 * flanks(lv), lumen(la) + lumen(ao))

        return core, context, detail, ox, od, shape, extra, motion

    for c in range(5):
        for f in range(4):
            for side, flip in enumerate((1.0, -1.0)):
                i = c * 8 + 2 * f + side
                for j, mask in enumerate(anatomy(c, f, flip)):
                    ps[:, lane(i, j)] = mask

    # Blocks 3–4: positional feature products. For long-axis views the
    # local enclosure term favors the axis across, not along, the LV.
    m3, m4 = MLP(3), MLP(4)
    for i in range(N):
        c = i // 8
        if c == 3:
            shape_terms = [(CLOSED, 1.0)]
        elif c == 4:
            shape_terms = [(ENC_Y, 1.0), (ENC_X, -0.70)]
        else:
            shape_terms = [(ENC_X, 1.0), (ENC_Y, -0.55)]
        for j, terms in enumerate((
            [(IMAGE, 1.0)], [(IMAGE, 1.0)], [(LAND, 1.0)], [(OX, 1.0)],
            [(OD, 1.0)], shape_terms, [(IMAGE, 1.0)], [(MOT, 1.0 / 1.62)],
        )):
            (m3 if j < 4 else m4).multiply_mask(lane(i, j), terms)

    # Block 5: aggregate signed regional evidence, then score consistency.
    # A good match to the generic LV cannot replace the distinguishing
    # structures. PSAX must have positive evidence on its weaker axis.
    a = attention(5, "spatial")
    m = MLP(5)
    # Columns: core, context, detail, orientation, shape, extra, motion.
    mix = (
        (0.34, 0.31, 0.15, 0.17, 0.14, 0.00, 0.10),
        (0.28, 0.23, 0.26, 0.17, 0.12, 0.12, 0.09),
        (0.26, 0.23, 0.24, 0.18, 0.11, 0.16, 0.08),
        (0.24, 0.24, 0.11, 0.18, 0.19, 0.10, 0.08),
        (0.29, 0.29, 0.16, 0.18, 0.14, 0.11, 0.08),
    )
    for i in range(N):
        c = i // 8
        p = [lane(i, j) for j in range(8)]
        for j, dst in enumerate(p):
            value(a, 8 * i + j, dst, [(dst, 1.0)], S / SHRINK)
        p0, p1, p2, ox, od, sh, ex, mot = p
        k0, k1, k2, ko, ks, ke, km = mix[c]
        m.linear(mot, [(p0, k0), (p1, k1), (p2, k2), (ox, ko),
                       (od, ko), (sh, ks), (ex, ke), (mot, km)])
        m.hinge(mot, [(p0, -1.0)], -0.10)
        if c == 0:
            # Absence is not positive evidence. Penalize only an actual
            # second pair that competes with the identified LV/LA column.
            m.hinge(mot, [(ex, 1.0), (p1, -0.45), (EXP, -0.08)], -0.22)
            m.hinge(mot, [(p0, 0.44), (p1, -1.0)], -0.13)
        elif c in (1, 2):
            m.hinge(mot, [(p0, 0.35), (p2, -1.0)], -0.15)
            m.hinge(mot, [(p0, 0.27), (p1, -1.0)], -0.09)
        elif c == 3:
            m.magnitude(mot, [(p0, 1.0), (p1, -1.0)], -0.22, 48.0)
            for axis in (p0, p1):
                m.hinge(mot, [(EXP, 0.21), (axis, -1.0)], -0.25)
            m.hinge(mot, [(EXP, 0.17), (sh, -1.0)], -0.26)
        else:
            m.hinge(mot, [(p0, 0.40), (p1, -1.0)], -0.15)
            m.hinge(mot, [(p0, 0.16), (sh, -1.0)], -0.08)
        for dst in p:
            m.linear(dst, [(dst, -1.0)])

    # Blocks 6–7: evaluate a common framing throughout the clip.
    # Only a small part of the score can come from transient visibility.
    a = attention(6, "temporal")
    m = MLP(6)
    for i in range(N):
        avg, fluct, sc = lane(i, 0), lane(i, 1), lane(i, 7)
        value(a, i, avg, [(sc, 1.0)])
        m.magnitude(fluct, [(sc, 1.0), (avg, -1.0)], 1.0, 40.0)
    a = attention(7, "temporal")
    for i in range(N):
        value(a, i, lane(i, 2),
              [(lane(i, 0), 1.0), (lane(i, 1), 0.085)])

    # Blocks 8–11: the same balanced reduction tree for every class.
    # Blend a small mean into the best-framing score to temper outliers.
    m8, m9, m10, m11 = MLP(8), MLP(9), MLP(10), MLP(11)
    for c in range(5):
        start = 8 * c
        locations = [start + 2 * j for j in range(4)]
        for i in locations:
            m8.best_pair(lane(i, 3), lane(i, 2), lane(i + 1, 2))
        left, right = lane(start, 4), lane(start + 4, 4)
        m9.best_pair(left, lane(locations[0], 3), lane(locations[1], 3))
        m9.best_pair(right, lane(locations[2], 3), lane(locations[3], 3))
        best = lane(start, 5)
        m10.best_pair(best, left, right)
        out = lane(start, 6)
        m11.linear(out, [(best, 0.92)] +
                   [(lane(i, 3), 0.08 / 4.0) for i in locations])
        head[c, out] = 14.0

    assert sum(a.size for a in w.values()) == 28_553_477
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.313 (chance 0.200), accuracy 0.313
class            recall    clips you assigned to it
A2C               0.367                          70
A3C               0.067                          25
A4C               0.317                          76
PSAX Mitral       0.250                          64
PLAX Standard     0.567                          65
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        22             5            18            14             1
A3C                        25             4            16            10             5
A4C                         8             7            19            17             9
PSAX Mitral                 8             5            16            15            16
PLAX Standard               7             4             7             8            34
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build the specified TimeSformer directly, without fitting.

    The previous revision improved PLAX but still confused apical views
    with PSAX. This version tests short-axis closure in both directions
    and at two distances, then checks whether the surrounding anatomy
    supports that interpretation. Apical views share an open-ended LV
    model and compete on the LA, right-heart pair, and outflow tract.
    All logits are unvalidated heuristic scores, not probabilities.
    """
    D, DH, FF, S, T = 384, 64, 1536, 196, 16
    N, SHRINK = 40, 1.0 / 256.0
    w = {}

    def zeros(key, shape):
        arr = np.zeros(shape, dtype=np.float32)
        w[key] = arr
        return arr

    ps = zeros("pos_spatial", (S, D))
    pt = zeros("pos_temporal", (T, D))
    pe = zeros("patch_embed.weight", (D, 256))
    zeros("patch_embed.bias", (D,))
    for b in range(12):
        p = f"blocks.{b}."
        for axis in ("temporal", "spatial"):
            a = p + f"attn_{axis}."
            zeros(a + "qkv.weight", (3 * D, D))
            zeros(a + "qkv.bias", (3 * D,))
            zeros(a + "proj.weight", (D, D))
            zeros(a + "proj.bias", (D,))
        zeros(p + "fc1.weight", (FF, D))
        zeros(p + "fc1.bias", (FF,))
        zeros(p + "fc2.weight", (D, FF))
        zeros(p + "fc2.bias", (D,))
    head = zeros("heads.views.weight", (5, D))
    zeros("heads.views.bias", (5,))

    def lane(i, j):
        return 64 + 8 * i + j

    def attention(b, axis):
        p = f"blocks.{b}.attn_{axis}."
        return w[p + "qkv.weight"], w[p + "qkv.bias"], w[p + "proj.weight"]

    def value(a, slot, dst, terms, gain=1.0):
        qkv, _, proj = a
        for src, k in terms:
            qkv[2 * D + slot, src] += k
        proj[dst, slot] += gain

    def gaussian(a, h, coords, square, offsets, alpha):
        # The query-key product encodes a Gaussian in relative position.
        # The omitted squared-query term cancels in softmax.
        qkv, bias, _ = a
        j = h * DH
        for src, off in zip(coords, offsets):
            qkv[j, src] = 16.0 * alpha
            bias[j] = 16.0 * alpha * off
            qkv[D + j, src] = 1.0
            j += 1
        bias[j] = -8.0 * alpha
        qkv[D + j, square] = 1.0

    class MLP:
        def __init__(self, b):
            p = f"blocks.{b}."
            self.a = w[p + "fc1.weight"]
            self.bias = w[p + "fc1.bias"]
            self.c = w[p + "fc2.weight"]
            self.n = 0

        def gel(self, dst, terms, gain, bias=0.0):
            j = self.n
            self.n += 1
            assert j < FF
            for src, k in terms:
                self.a[j, src] += k
            self.bias[j] = bias
            self.c[dst, j] = gain

        def linear(self, dst, terms, gain=1.0):
            # GELU(z) - GELU(-z) = z.
            self.gel(dst, terms, gain)
            self.gel(dst, [(s, -k) for s, k in terms], -gain)

        def magnitude(self, dst, terms, gain=1.0, sharpness=28.0):
            for sgn in (1.0, -1.0):
                self.gel(dst, [(s, sgn * sharpness * k) for s, k in terms],
                         gain / sharpness)

        def hinge(self, dst, terms, gain=1.0, sharpness=36.0, threshold=0.0):
            self.gel(dst, [(s, sharpness * k) for s, k in terms],
                     gain / sharpness, -sharpness * threshold)

        def multiply_mask(self, dst, terms):
            # Mixed GELU difference approximates mask*feature. Cancel
            # the original mask and store a small local product so that
            # it contributes negligibly after the spatial sum is broadcast.
            a, b = 0.60, 0.36
            k = SHRINK * math.sqrt(2.0 * math.pi) / (8.0 * a * b)
            for p in (1.0, -1.0):
                for q in (1.0, -1.0):
                    self.gel(dst, [(dst, p * a)] +
                             [(s, q * b * c) for s, c in terms], p * q * k)
            self.linear(dst, [(dst, -1.0)])

        def best_pair(self, dst, a, b, gain=1.0):
            self.linear(dst, [(a, 0.5), (b, 0.5)], gain)
            self.magnitude(dst, [(a, 1.0), (b, -1.0)], gain * 0.5, 64.0)

    # Patch filters have zero DC and equal positive/negative lobe mass,
    # except the mean. Normals (not tangents) define wall orientation.
    u = (np.arange(16, dtype=np.float64) - 7.5) / 8.0
    yy, xx = np.meshgrid(u, u, indexing="ij")
    rr = xx * xx + yy * yy
    q = math.sqrt(0.5)
    normals = ((1.0, 0.0), (0.0, 1.0), (q, q), (q, -q))

    def filter_row(j, k):
        k = k - k.mean()
        pe[j] = (k / np.maximum(k, 0.0).sum()).ravel()

    pe[0] = 1.0 / 256.0
    for j, (nx, ny) in enumerate(normals):
        n, t = nx * xx + ny * yy, -ny * xx + nx * yy
        filter_row(1 + j, n * np.exp(-1.8 * n * n - 1.1 * t * t))
        filter_row(5 + j, (1.0 - 7.4 * n * n) *
                   np.exp(-3.4 * n * n - 1.2 * t * t))
    filter_row(9, np.exp(-((np.sqrt(rr) - 0.65) / 0.23) ** 2)
               - np.exp(-rr / 0.14))
    for j, (nx, ny) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
        n, t = nx * xx + ny * yy, -ny * xx + nx * yy
        d = n - 0.62 * t * t + 0.17
        filter_row(10 + j, (1.0 - 11.0 * d * d) *
                   np.exp(-5.9 * d * d - 1.1 * t * t))
    for j, (nx, ny) in enumerate((normals[0], normals[2])):
        z = (4.4 + 0.8 * j) * math.pi * (nx * xx + ny * yy)
        filter_row(14 + 2 * j, np.exp(-1.8 * rr) * np.cos(z))
        filter_row(15 + 2 * j, np.exp(-1.8 * rr) * np.sin(z))

    TT, TT2, XX, YY, RR = range(18, 23)
    MEAN, ARC_MEAN, LAG, ARC_LAG, EXP, CENTER = range(23, 29)
    NEAR, FAR = tuple(range(29, 33)), tuple(range(33, 37))
    NX, NY, FX, FY = range(37, 41)
    IMAGE, OX, OD, TEX, MOT, ENC_X, ENC_Y, CLOSED, LAND = range(41, 50)

    gy, gx = np.meshgrid(np.arange(14) - 6.5, np.arange(14) - 6.5,
                         indexing="ij")
    gx, gy = gx.ravel(), gy.ravel()
    ps[:, XX], ps[:, YY], ps[:, RR] = gx, gy, gx * gx + gy * gy
    ti = np.arange(T, dtype=np.float32) - 7.5
    pt[:, TT], pt[:, TT2] = ti, ti * ti

    # Block 0: temporal background and previous-frame comparisons.
    # The lag attention clips at the start; it does not wrap.
    a = attention(0, "temporal")
    value(a, 0, MEAN, [(0, 1.0)])
    value(a, 1, ARC_MEAN, [(9, 1.0)])
    gaussian(a, 1, (TT,), TT2, (-1.0,), 2.1)
    value(a, DH, LAG, [(0, 1.0)])
    value(a, DH + 1, ARC_LAG, [(9, 1.0)])

    a = attention(0, "spatial")
    base = [(0, 0.24), (MEAN, 0.76)]
    offsets = ((-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0))
    for h, (dx, dy) in enumerate(offsets):
        gaussian(a, h, (XX, YY), RR, (1.40 * dx, 1.40 * dy), 1.42)
        value(a, h * DH, NEAR[h], base)
    gaussian(a, 4, (XX, YY), RR, (0.0, 0.0), 1.50)
    value(a, 4 * DH, CENTER, base)
    value(a, 5 * DH, EXP, base)

    m = MLP(0)
    im = [(0, 0.19), (MEAN, 0.69), (CENTER, 0.12)]
    m.linear(IMAGE, im)
    m.hinge(IMAGE, im + [(EXP, -0.65)], -0.24, 16.0, 0.29)
    for j in range(4):
        dst = OX if j < 2 else OD
        sign = 1.0 if j % 2 == 0 else -1.0
        m.magnitude(dst, [(1 + j, 1.0)], 0.51 * sign)
        m.magnitude(dst, [(5 + j, 1.0)], 0.36 * sign)
    for a0, a1, sign in ((NEAR[0], NEAR[1], 1.0),
                          (NEAR[2], NEAR[3], -1.0)):
        m.magnitude(OX, [(a1, 1.0), (a0, -1.0)], 0.25 * sign)
    for j in range(9, 18):
        gain = 0.24 if j == 9 else (0.12 if j < 14 else 0.07)
        m.magnitude(TEX, [(j, 1.0)], gain, 32.0)
    for now, then, k in ((0, MEAN, 0.47), (0, LAG, 0.25),
                         (9, ARC_MEAN, 0.18), (9, ARC_LAG, 0.10)):
        m.magnitude(MOT, [(now, 1.0), (then, -1.0)], k)

    # Block 1: retrieve a second radius. Enclosure is limited by the
    # weaker opposing wall; a single bright sector boundary is insufficient.
    a = attention(1, "temporal")
    value(a, 0, MOT, [(MOT, 1.0)], 0.62)
    a = attention(1, "spatial")
    for h, (dx, dy) in enumerate(offsets):
        gaussian(a, h, (XX, YY), RR, (2.65 * dx, 2.65 * dy), 0.96)
        value(a, h * DH, FAR[h], base)
    gaussian(a, 4, (XX, YY), RR, (0.0, 0.0), 1.05)
    value(a, 4 * DH, OX, [(OX, 1.0)], 0.23)
    value(a, 4 * DH + 1, OD, [(OD, 1.0)], 0.23)
    m = MLP(1)
    for dst, l, r in ((NX, *NEAR[:2]), (NY, *NEAR[2:]),
                      (FX, *FAR[:2]), (FY, *FAR[2:])):
        m.linear(dst, [(l, 0.5), (r, 0.5)] + [(j, -k) for j, k in base])
        m.magnitude(dst, [(l, 1.0), (r, -1.0)], -0.50, 40.0)
    m.linear(LAND, [(IMAGE, 1.0), (TEX, 0.19), (MOT, 0.08)])

    # Block 2: compare axial enclosure and require both axes at a
    # compatible radius for the closed-cavity feature.
    m = MLP(2)
    for dst, near, far in ((ENC_X, NX, FX), (ENC_Y, NY, FY)):
        m.hinge(dst, [(near, 1.0)], 0.50, 36.0)
        m.hinge(dst, [(far, 1.0)], 0.50, 36.0)
    for ax, ay, k in ((NX, NY, 0.38), (FX, FY, 0.62)):
        m.hinge(CLOSED, [(ax, 1.0)], 0.50 * k, 36.0)
        m.hinge(CLOSED, [(ay, 1.0)], 0.50 * k, 36.0)
        m.magnitude(CLOSED, [(ax, 1.0), (ay, -1.0)], -0.47 * k, 36.0)

    # Coordinate masks describe anatomical relations, not fitted clips.
    # X has twice the numerical span of Y; the rotation is in pixel axes.
    X, Y = gx / 7.0, (gy + 7.0) / 14.0
    fan = np.clip((0.21 + 1.10 * Y - np.abs(X)) / 0.18, 0.05, 1.0)
    frames = (
        (1.00, 1.00, 0.000, 0.000, 0.0),
        (0.89, 0.89, 0.018, -0.078, -5.0),
        (0.95, 1.03, -0.030, 0.071, 7.0),
        (1.12, 1.07, 0.056, -0.012, 14.0),
    )

    def unit(a):
        a = a * fan
        return a / a.sum()

    def contrast(bright, dark):
        return unit(bright) - unit(dark)

    def anatomy(cls, f, flip):
        zx, zy, dx, dy, theta = frames[f]
        if cls == 4:
            # PLAX has a broader range of long-axis inclinations.
            theta = (0.0, -12.0, 9.0, 23.0)[f]
        elif cls == 3:
            theta = (0.0, -3.0, 4.0, 8.0)[f]
        theta = math.radians(theta)
        ca, sa = math.cos(theta), math.sin(theta)
        xx0, yy0 = (flip * X - dx) * 0.5, Y - 0.53 - dy
        x = 2.0 * (ca * xx0 + sa * yy0) / zx
        y = 0.53 + (-sa * xx0 + ca * yy0) / zy

        def local(e):
            cx, cy, rx, ry, sl = e
            ax = x - cx
            return ax, y - cy - sl * ax, rx, ry, sl

        def g(e):
            ax, ay, rx, ry, _ = local(e)
            return np.exp(-0.5 * ((ax / rx) ** 2 + (ay / ry) ** 2))

        def change(e, dx=0.0, dy=0.0, sx=1.0, sy=1.0):
            cx, cy, rx, ry, sl = e
            return cx + dx, cy + dy, rx * sx, ry * sy, sl

        def lumen(e):
            return g(change(e, sx=0.53, sy=0.57))

        def ring(e, radius=1.0, width=0.23):
            ax, ay, rx, ry, _ = local(e)
            r = np.sqrt((ax / rx) ** 2 + (ay / ry) ** 2)
            return np.exp(-0.5 * ((r - radius) / width) ** 2)

        def wall(e, opened=False):
            r = ring(e)
            if opened:
                _, ay, _, ry, _ = local(e)
                r = r * (1.0 - 0.79 * np.clip((ay / ry - 0.46) / 0.56, 0, 1))
            return r

        def cavity(e, opened=False):
            return contrast(wall(e, opened), lumen(e))

        def flanks(e):
            r = e[3]
            return (g(change(e, dy=-r, sx=0.90, sy=0.36)) +
                    g(change(e, dy=r, sx=0.90, sy=0.36)))

        def tube(e):
            return contrast(flanks(e), lumen(e))

        def stripe(e, sep):
            return contrast(g(e), g(change(e, dy=-sep)) + g(change(e, dy=sep)))

        def direction(mask, nx, ny):
            nx0 = flip * (2.0 * ca * nx / zx - sa * ny / zy)
            ny0 = 2.0 * sa * nx / zx + ca * ny / zy
            den = nx0 * nx0 + ny0 * ny0 + 1e-12
            m = unit(mask)
            return m * (nx0 * nx0 - ny0 * ny0) / den, m * (2.0 * nx0 * ny0) / den

        def radial(e, opened=False):
            ax, ay, rx, ry, sl = local(e)
            ny = ay / (ry * ry)
            return direction(wall(e, opened), ax / (rx * rx) - sl * ny, ny)

        def planar(e):
            return direction(flanks(e), -e[4], 1.0)

        def orient(*parts):
            return tuple(sum(k * a[j] for k, a in parts) for j in range(2))

        if cls == 0:
            # A2C: one open long-axis LV and its LA, not a bilateral pair.
            lv = (0.025, 0.432, 0.250, 0.222, 0.02)
            la = (0.037, 0.742, 0.215, 0.126, 0.03)
            mv = (0.030, 0.638, 0.149, 0.030, 0.055)
            rv = (-0.288, 0.444, 0.150, 0.158, -0.12)
            ra = (-0.284, 0.719, 0.143, 0.117, 0.02)
            core = cavity(lv, True)
            context = cavity(la)
            detail = stripe(mv, 0.054)
            ox, od = orient((0.81, radial(lv, True)),
                            (0.19, direction(g(mv), -mv[4], 1.0)))
            shape = unit(lumen(lv))
            extra = 0.58 * cavity(rv, True) + 0.42 * cavity(ra)
            motion = contrast(g(mv) + 0.40 * wall(lv, True), lumen(lv) + lumen(la))

        elif cls == 1:
            # A3C: open LV/LA column and a narrow branching LVOT.
            lv = (0.115, 0.430, 0.225, 0.219, -0.095)
            la = (0.152, 0.747, 0.187, 0.126, 0.05)
            ot = (-0.117, 0.554, 0.174, 0.060, -0.51)
            ao = (-0.258, 0.668, 0.111, 0.072, -0.40)
            av = (-0.217, 0.622, 0.084, 0.030, 0.30)
            ridge = (-0.023, 0.691, 0.047, 0.093, 0.03)
            core = cavity(lv, True)
            context = 0.81 * cavity(la) + 0.19 * cavity(ao)
            detail = 0.78 * tube(ot) + 0.22 * cavity(ao)
            ox, od = orient((0.52, radial(lv, True)), (0.42, planar(ot)),
                            (0.06, direction(g(ridge), 1.0, 0.0)))
            shape = unit(lumen(lv))
            extra = (0.63 * contrast(g(ridge), lumen(la) + lumen(ao)) +
                     0.37 * stripe(av, 0.052))
            motion = contrast(g(av) + 0.40 * flanks(ot), lumen(la) + lumen(ot))

        elif cls == 2:
            # A4C: each of two ventricular lumens leads to an atrium;
            # the central septum must be brighter than either lumen.
            lv = (0.176, 0.427, 0.190, 0.215, 0.050)
            rv = (-0.174, 0.449, 0.156, 0.159, -0.12)
            la = (0.194, 0.748, 0.162, 0.125, 0.005)
            ra = (-0.212, 0.729, 0.166, 0.124, -0.025)
            sept = (0.005, 0.439, 0.049, 0.138, 0.0)
            mv = (0.174, 0.632, 0.119, 0.029, 0.03)
            tv = (-0.184, 0.608, 0.120, 0.030, -0.065)
            core = cavity(lv, True)
            context = 0.66 * cavity(la) + 0.34 * cavity(ra)
            detail = 0.72 * cavity(rv, True) + 0.28 * cavity(ra)
            ox, od = orient((0.54, direction(g(sept), 1.0, 0.0)),
                            (0.28, radial(lv, True)), (0.18, radial(rv, True)))
            shape = 0.64 * unit(lumen(lv)) + 0.36 * unit(lumen(rv))
            extra = (0.76 * contrast(g(sept), lumen(lv) + lumen(rv)) +
                     0.12 * stripe(mv, 0.055) + 0.12 * stripe(tv, 0.054))
            motion = contrast(g(mv) + g(tv) + 0.45 * g(sept), lumen(la) + lumen(ra))

        elif cls == 3:
            # PSAX: separate sidewalls from top/bottom walls. A single
            # bright segment must not contribute strongly to both tests.
            lv = (0.014, 0.515, 0.332, 0.169, 0.01)
            ax, ay, rx, ry, _ = local(lv)
            sx, sy = (ax / rx) ** 4, (ay / ry) ** 4
            side = sx / (sx + sy + 1e-12)
            r = ring(lv)
            core = contrast(r * side, lumen(lv))
            context = contrast(r * (1.0 - side), lumen(lv))
            ma = (0.016, 0.474, 0.142, 0.024, 0.055)
            mb = (0.023, 0.558, 0.140, 0.024, -0.04)
            gap = (0.020, 0.516, 0.139, 0.025, 0.0)
            detail = contrast(g(ma) + g(mb), g(gap))
            ox, od = radial(lv)
            shape = unit(g(change(lv, sx=0.47, sy=0.47)))
            # A compact rim should stand out against its immediate
            # exterior. This has low weight because RV and pericardium vary.
            extra = contrast(r, ring(lv, 1.53, 0.25))
            motion = contrast(r + 0.45 * (g(ma) + g(mb)), ring(lv, 1.49, 0.27))

        else:
            # PLAX: LV and near RV are elongated, while the Ao and LA
            # are stacked at the basal end rather than along a deep apex.
            lv = (-0.192, 0.490, 0.358, 0.111, -0.155)
            ao = (0.313, 0.439, 0.184, 0.067, -0.055)
            la = (0.306, 0.661, 0.192, 0.107, 0.015)
            rv = (-0.152, 0.295, 0.246, 0.059, -0.115)
            mv = (0.073, 0.520, 0.098, 0.032, -0.27)
            part = (0.292, 0.548, 0.148, 0.030, -0.055)
            core = tube(lv)
            context = 0.58 * cavity(la) + 0.42 * tube(ao)
            detail = 0.59 * tube(rv) + 0.41 * stripe(part, 0.055)
            ox, od = orient((0.63, planar(lv)), (0.25, planar(ao)),
                            (0.12, direction(g(part), -part[4], 1.0)))
            shape = unit(lumen(lv))
            extra = 0.51 * stripe(mv, 0.053) + 0.49 * stripe(part, 0.061)
            motion = contrast(g(mv) + 0.65 * flanks(lv), lumen(la) + lumen(ao))

        return core, context, detail, ox, od, shape, extra, motion

    for c in range(5):
        for f in range(4):
            for side, flip in enumerate((1.0, -1.0)):
                i = c * 8 + 2 * f + side
                for j, mask in enumerate(anatomy(c, f, flip)):
                    ps[:, lane(i, j)] = mask

    # Blocks 3–4: positional feature products. For long-axis views the
    # local enclosure term favors the axis across, not along, the LV.
    m3, m4 = MLP(3), MLP(4)
    for i in range(N):
        c = i // 8
        if c == 3:
            shape_terms = [(CLOSED, 1.0)]
        elif c == 4:
            shape_terms = [(ENC_Y, 1.0), (ENC_X, -0.70)]
        else:
            shape_terms = [(ENC_X, 1.0), (ENC_Y, -0.55)]
        for j, terms in enumerate((
            [(IMAGE, 1.0)], [(IMAGE, 1.0)], [(LAND, 1.0)], [(OX, 1.0)],
            [(OD, 1.0)], shape_terms, [(IMAGE, 1.0)], [(MOT, 1.0 / 1.62)],
        )):
            (m3 if j < 4 else m4).multiply_mask(lane(i, j), terms)

    # Block 5: aggregate signed regional evidence, then score consistency.
    # A good match to the generic LV cannot replace the distinguishing
    # structures. PSAX must have positive evidence on its weaker axis.
    a = attention(5, "spatial")
    m = MLP(5)
    # Columns: core, context, detail, orientation, shape, extra, motion.
    mix = (
        (0.34, 0.31, 0.15, 0.17, 0.14, 0.00, 0.10),
        (0.28, 0.23, 0.26, 0.17, 0.12, 0.12, 0.09),
        (0.26, 0.23, 0.24, 0.18, 0.11, 0.16, 0.08),
        (0.24, 0.24, 0.11, 0.18, 0.19, 0.10, 0.08),
        (0.29, 0.29, 0.16, 0.18, 0.14, 0.11, 0.08),
    )
    for i in range(N):
        c = i // 8
        p = [lane(i, j) for j in range(8)]
        for j, dst in enumerate(p):
            value(a, 8 * i + j, dst, [(dst, 1.0)], S / SHRINK)
        p0, p1, p2, ox, od, sh, ex, mot = p
        k0, k1, k2, ko, ks, ke, km = mix[c]
        m.linear(mot, [(p0, k0), (p1, k1), (p2, k2), (ox, ko),
                       (od, ko), (sh, ks), (ex, ke), (mot, km)])
        m.hinge(mot, [(p0, -1.0)], -0.10)
        if c == 0:
            # Absence is not positive evidence. Penalize only an actual
            # second pair that competes with the identified LV/LA column.
            m.hinge(mot, [(ex, 1.0), (p1, -0.45), (EXP, -0.08)], -0.22)
            m.hinge(mot, [(p0, 0.44), (p1, -1.0)], -0.13)
        elif c in (1, 2):
            m.hinge(mot, [(p0, 0.35), (p2, -1.0)], -0.15)
            m.hinge(mot, [(p0, 0.27), (p1, -1.0)], -0.09)
        elif c == 3:
            m.magnitude(mot, [(p0, 1.0), (p1, -1.0)], -0.22, 48.0)
            for axis in (p0, p1):
                m.hinge(mot, [(EXP, 0.21), (axis, -1.0)], -0.25)
            m.hinge(mot, [(EXP, 0.17), (sh, -1.0)], -0.26)
        else:
            m.hinge(mot, [(p0, 0.40), (p1, -1.0)], -0.15)
            m.hinge(mot, [(p0, 0.16), (sh, -1.0)], -0.08)
        for dst in p:
            m.linear(dst, [(dst, -1.0)])

    # Blocks 6–7: evaluate a common framing throughout the clip.
    # Only a small part of the score can come from transient visibility.
    a = attention(6, "temporal")
    m = MLP(6)
    for i in range(N):
        avg, fluct, sc = lane(i, 0), lane(i, 1), lane(i, 7)
        value(a, i, avg, [(sc, 1.0)])
        m.magnitude(fluct, [(sc, 1.0), (avg, -1.0)], 1.0, 40.0)
    a = attention(7, "temporal")
    for i in range(N):
        value(a, i, lane(i, 2),
              [(lane(i, 0), 1.0), (lane(i, 1), 0.085)])

    # Blocks 8–11: the same balanced reduction tree for every class.
    # Blend a small mean into the best-framing score to temper outliers.
    m8, m9, m10, m11 = MLP(8), MLP(9), MLP(10), MLP(11)
    for c in range(5):
        start = 8 * c
        locations = [start + 2 * j for j in range(4)]
        for i in locations:
            m8.best_pair(lane(i, 3), lane(i, 2), lane(i + 1, 2))
        left, right = lane(start, 4), lane(start + 4, 4)
        m9.best_pair(left, lane(locations[0], 3), lane(locations[1], 3))
        m9.best_pair(right, lane(locations[2], 3), lane(locations[3], 3))
        best = lane(start, 5)
        m10.best_pair(best, left, right)
        out = lane(start, 6)
        m11.linear(out, [(best, 0.92)] +
                   [(lane(i, 3), 0.08 / 4.0) for i in locations])
        head[c, out] = 14.0

    assert sum(a.size for a in w.values()) == 28_553_477
    return w
```

</details>

## Round 3

<details><summary>Prompt</summary>

Results of round 2 (you have 3 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `views`: balanced accuracy 0.313 (chance 0.200), accuracy 0.313
class            recall    clips you assigned to it
A2C               0.367                          70
A3C               0.067                          25
A4C               0.317                          76
PSAX Mitral       0.250                          64
PLAX Standard     0.567                          65
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        22             5            18            14             1
A3C                        25             4            16            10             5
A4C                         8             7            19            17             9
PSAX Mitral                 8             5            16            15            16
PLAX Standard               7             4             7             8            34

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build the specified untrained TimeSformer.

    Instead of comparing a clip to a few fixed masks, spatial attention
    evaluates 38 placements per view. A3C uses separate tests for the LVOT
    and aortic root; PSAX tests opposing walls on four axes; PLAX tests
    whether the LV's parallel walls persist along its length. Temporal
    attention measures motion and averages evidence before choosing a
    placement. The logits are heuristic scores, not probabilities.
    """
    D, DH, FF, S, T = 384, 64, 1536, 196, 16
    w = {}

    def zeros(name, shape):
        a = np.zeros(shape, dtype=np.float32)
        w[name] = a
        return a

    ps = zeros("pos_spatial", (S, D))
    pt = zeros("pos_temporal", (T, D))
    pe = zeros("patch_embed.weight", (D, 256))
    zeros("patch_embed.bias", (D,))
    for b in range(12):
        p = f"blocks.{b}."
        for axis in ("temporal", "spatial"):
            a = p + f"attn_{axis}."
            zeros(a + "qkv.weight", (3 * D, D))
            zeros(a + "qkv.bias", (3 * D,))
            zeros(a + "proj.weight", (D, D))
            zeros(a + "proj.bias", (D,))
        zeros(p + "fc1.weight", (FF, D))
        zeros(p + "fc1.bias", (FF,))
        zeros(p + "fc2.weight", (D, FF))
        zeros(p + "fc2.bias", (D,))
    head = zeros("heads.views.weight", (5, D))
    zeros("heads.views.bias", (5,))

    def attention(b, axis):
        p = f"blocks.{b}.attn_{axis}."
        return w[p + "qkv.weight"], w[p + "qkv.bias"], w[p + "proj.weight"]

    def value(attn, slot, dst, terms, gain=1.0):
        qw, _, ow = attn
        for src, k in terms:
            qw[2 * D + slot, src] += k
        ow[dst, slot] += gain

    def relative_gaussian(attn, h, coords, sq, offsets, alpha):
        # After the 1/sqrt(64) scaling, the dot product equals
        # -alpha * |key - query - offset|^2 plus a query-only constant.
        qw, qb, _ = attn
        row = DH * h
        for src, delta in zip(coords, offsets):
            qw[row, src] = 16.0 * alpha
            qb[row] = 16.0 * alpha * delta
            qw[D + row, src] = 1.0
            row += 1
        qb[row] = -8.0 * alpha
        qw[D + row, sq] = 1.0

    class MLP:
        def __init__(self, b):
            p = f"blocks.{b}."
            self.aw = w[p + "fc1.weight"]
            self.ab = w[p + "fc1.bias"]
            self.cw = w[p + "fc2.weight"]
            self.n = 0

        def gel(self, dst, terms, gain, bias=0.0):
            j = self.n
            self.n += 1
            assert j < FF
            for src, k in terms:
                self.aw[j, src] += k
            self.ab[j] = bias
            self.cw[dst, j] = gain

        def linear(self, dst, terms, gain=1.0):
            # GELU(z) - GELU(-z) is exactly z.
            self.gel(dst, terms, gain)
            self.gel(dst, [(s, -k) for s, k in terms], -gain)

        def mag(self, dst, terms, gain=1.0, sharpness=36.0):
            for sign in (1.0, -1.0):
                self.gel(dst, [(s, sign * sharpness * k) for s, k in terms],
                         gain / sharpness)

        def hinge(self, dst, terms, gain=1.0, sharpness=44.0, threshold=0.0):
            self.gel(dst, [(s, sharpness * k) for s, k in terms],
                     gain / sharpness, -sharpness * threshold)

        def product(self, dst, a, terms):
            # Mixed difference of four GELUs cancels constant, linear and
            # unmixed terms. The leading term is a * sum(k_i * feature_i).
            p, q = 0.36, 0.65
            scale = math.sqrt(2.0 * math.pi) / (8.0 * p * q)
            for i in (1.0, -1.0):
                for j in (1.0, -1.0):
                    self.gel(dst, [(a, i * p)] +
                             [(s, j * q * k) for s, k in terms], i * j * scale)

    # Patch filter bank: DC, four edge normals, four bright ridges,
    # ring-minus-disk, four curved ridges, and two quadrature bands.
    u = (np.arange(16, dtype=np.float64) - 7.5) / 8.0
    yy, xx = np.meshgrid(u, u, indexing="ij")
    r2 = xx * xx + yy * yy
    rt = math.sqrt(0.5)
    normals = ((1.0, 0.0), (0.0, 1.0), (rt, rt), (rt, -rt))

    def filt(j, k):
        k = k - k.mean()
        pe[j] = (k / np.maximum(k, 0).sum()).ravel()

    pe[0] = 1.0 / 256.0
    for j, (nx, ny) in enumerate(normals):
        n, t = nx * xx + ny * yy, -ny * xx + nx * yy
        filt(1 + j, n * np.exp(-1.7 * n * n - 1.0 * t * t))
        filt(5 + j, (1.0 - 7.4 * n * n) *
             np.exp(-3.6 * n * n - 1.1 * t * t))
    filt(9, np.exp(-((np.sqrt(r2) - 0.64) / 0.23) ** 2)
         - np.exp(-r2 / 0.135))
    for j, (nx, ny) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
        n, t = nx * xx + ny * yy, -ny * xx + nx * yy
        d = n - 0.63 * t * t + 0.18
        filt(10 + j, (1.0 - 11.0 * d * d) * np.exp(-6.0 * d * d - t * t))
    for j, (nx, ny) in enumerate((normals[0], normals[2])):
        n = nx * xx + ny * yy
        phase = (4.4 + 0.8 * j) * math.pi * n
        filt(14 + 2 * j, np.exp(-1.8 * r2) * np.cos(phase))
        filt(15 + 2 * j, np.exp(-1.8 * r2) * np.sin(phase))

    TT, TT2, GX, GY, GR2 = range(18, 23)
    MEAN, ARC_MEAN, LAG, ARC_LAG, EXP, CENTER = range(23, 29)
    NEAR = tuple(range(29, 33))
    FAR = tuple(range(33, 37))
    NX, NY, FX, FY = range(37, 41)
    IM, OX, OD, TEX, MOT, ENC_X, ENC_Y = range(41, 48)
    PX, PY, PXX, PXY, PYY, FAN = range(48, 54)
    POLY = (PX, PY, PXX, PXY, PYY)
    gy, gx = np.meshgrid(np.arange(14) - 6.5, np.arange(14) - 6.5,
                         indexing="ij")
    gx, gy = gx.ravel(), gy.ravel()
    ps[:, GX], ps[:, GY], ps[:, GR2] = gx, gy, gx * gx + gy * gy
    ti = np.arange(T, dtype=np.float32) - 7.5
    pt[:, TT], pt[:, TT2] = ti, ti * ti
    x, y = gx / 14.0, (gy + 7.0) / 14.0
    for ch, val in zip(POLY, (x, y - 0.53, x*x, x*(y-0.53), (y-0.53)**2)):
        ps[:, ch] = val
    # A soft sector prior reduces background contamination without hard
    # cropping or making zero brightness itself a chamber cue.
    ps[:, FAN] = np.log(np.clip(
        (0.20 + 1.13 * y - 2.0 * np.abs(x)) / 0.19, 0.075, 1.0))

    a = attention(0, "temporal")
    value(a, 0, MEAN, [(0, 1.0)])
    value(a, 1, ARC_MEAN, [(9, 1.0)])
    relative_gaussian(a, 1, (TT,), TT2, (-1.0,), 2.0)
    value(a, DH, LAG, [(0, 1.0)])
    value(a, DH + 1, ARC_LAG, [(9, 1.0)])

    offsets = ((-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0))
    base = [(0, 0.27), (MEAN, 0.73)]
    a = attention(0, "spatial")
    for h, (dx, dy) in enumerate(offsets):
        relative_gaussian(a, h, (GX, GY), GR2, (1.35*dx, 1.35*dy), 1.4)
        value(a, DH*h, NEAR[h], base)
    relative_gaussian(a, 4, (GX, GY), GR2, (0.0, 0.0), 1.4)
    value(a, 4*DH, CENTER, base)
    value(a, 5*DH, EXP, base)

    m = MLP(0)
    image = [(0, 0.22), (MEAN, 0.68), (CENTER, 0.10)]
    m.linear(IM, image)
    m.hinge(IM, image + [(EXP, -0.60)], -0.23, 16.0, 0.27)
    for j in range(4):
        dst = OX if j < 2 else OD
        sign = 1.0 if j % 2 == 0 else -1.0
        m.mag(dst, [(1 + j, 1.0)], sign * 0.50)
        m.mag(dst, [(5 + j, 1.0)], sign * 0.34)
    m.mag(OX, [(NEAR[0], 1.0), (NEAR[1], -1.0)], 0.25)
    m.mag(OX, [(NEAR[2], 1.0), (NEAR[3], -1.0)], -0.25)
    for j in range(9, 18):
        m.mag(TEX, [(j, 1.0)], 0.23 if j == 9 else (0.12 if j < 14 else 0.07))
    for src, ref, k in ((0, MEAN, 0.47), (0, LAG, 0.25),
                        (9, ARC_MEAN, 0.18), (9, ARC_LAG, 0.10)):
        m.mag(MOT, [(src, 1.0), (ref, -1.0)], k)

    # Two radii of opposing-wall evidence. A single bright flank cannot
    # make a strong enclosure response if the opposite flank is black.
    value(attention(1, "temporal"), 0, MOT, [(MOT, 0.55)])
    a = attention(1, "spatial")
    for h, (dx, dy) in enumerate(offsets):
        relative_gaussian(a, h, (GX, GY), GR2, (2.60*dx, 2.60*dy), 1.0)
        value(a, DH*h, FAR[h], base)
    relative_gaussian(a, 4, (GX, GY), GR2, (0.0, 0.0), 1.05)
    value(a, 4*DH, OX, [(OX, 0.23)])
    value(a, 4*DH+1, OD, [(OD, 0.23)])
    m = MLP(1)
    for dst, l, r in ((NX, *NEAR[:2]), (NY, *NEAR[2:]),
                      (FX, *FAR[:2]), (FY, *FAR[2:])):
        m.linear(dst, [(l, 0.5), (r, 0.5)] + [(j, -k) for j, k in base])
        m.mag(dst, [(l, 1.0), (r, -1.0)], -0.50)
    m = MLP(2)
    for dst, near, far in ((ENC_X, NX, FX), (ENC_Y, NY, FY)):
        m.hinge(dst, [(near, 1.0)], 0.50)
        m.hinge(dst, [(far, 1.0)], 0.50)

    # Each spatial token doubles as a query slot for one placement. Its
    # patch features are still available to all the other query slots.
    # The first five positional coefficients of each region encode its
    # Gaussian's linear and quadratic terms in (x, y).
    QBASE, ORBASE, CLASS = 64, 244, 268
    SCRATCH, SUMMARY = 273, 309

    def summary(j, k):
        return SUMMARY + 6*j + k

    # (zoom, horizontal shift, depth shift, angle, anatomical variant).
    # Fixed geometric quadrature, not prototypes or fitted sample points.
    poses = (
        (1.00,  0.000,  0.000,   0.0,  0),
        (0.86,  0.000,  0.000,   0.0, -1),
        (1.15,  0.000,  0.000,   0.0,  1),
        (1.00,  0.000, -0.088,   0.0,  0),
        (1.00,  0.000,  0.083,   0.0,  0),
        (1.00,  0.052,  0.000,   0.0,  1),
        (1.00, -0.052,  0.000,   0.0, -1),
        (0.90,  0.010, -0.069,  -9.0, -1),
        (0.89, -0.016,  0.061,  10.0,  1),
        (1.12,  0.018, -0.036,  11.0,  1),
        (1.08, -0.020,  0.046, -11.0, -1),
        (1.00,  0.019,  0.000,  15.0,  0),
        (1.00, -0.019,  0.000, -15.0,  0),
        (0.95,  0.040,  0.040,  22.0,  1),
        (0.98, -0.041, -0.029, -21.0, -1),
        (1.16,  0.038,  0.005,   5.0,  0),
        (1.08, -0.036,  0.005,  -6.0,  0),
        (0.81,  0.014,  0.105,   0.0,  0),
        (0.90, -0.009, -0.106,   0.0,  0),
    )
    AX, AY, DIAG1, DIAG2 = 0.0, math.pi/2, math.pi/4, -math.pi/4

    def edit(e, dx=0., dy=0., sx=1., sy=1.):
        cx, cy, rx, ry, sl = e
        return cx+dx, cy+dy, rx*sx, ry*sy, sl

    def regions(cls, v):
        # Ellipses are (center X, center Y, radius X, radius Y, shear).
        # X spans [-1,1] and Y spans [0,1]. For a tube, measure across
        # its short axis; for a stripe, the center is the bright sample.
        if cls == 0:
            lv = (0.025, .431, .255, .220, .025)
            la = (0.031, .749, .213, .128, .025)
            mv = (0.028, .638, .144, .051, .045)
            rv = (-.280, .450, .141, .145, -.10)
            ra = (-.282, .718, .144, .114, -.015)
            sept = (-.107, .441, .072, .135, -.025)
            tv = (-.253, .609, .111, .050, -.06)
            ot = (-.179, .565 + .025*v, .176, .057, -.43)
            ao = (-.274, .671 + .035*v, .105, .071, -.36)
            tip = edit(lv, dy=-.105, sx=.71, sy=.60)
            return ((lv, AX), (lv, AY), (la, AX), (mv, AY),
                    (rv, AX), (ra, AX), (sept, AX), (tv, AY),
                    (ot, AY), (tip, AX), (ao, AY), (la, AY))
        if cls == 1:
            # The LVOT is a short oblique lumen continuing to a smaller
            # aortic root. Vary branch takeoff independently of LV depth.
            lv = (.112 + .024*v, .432, .226, .215, -.096)
            la = (.150 + .019*v, .751, .190, .125, .045)
            ot = (-.118 + .031*v, .550 + .024*v, .176, .059, -.48 - .11*v)
            ao = (-.264 + .039*v, .657 + .053*v, .121, .069, -.29 - .08*v)
            mv = (.139, .632, .125, .051, .040)
            ridge = (-.022 + .028*v, .686 + .021*v, .070, .088, -.08)
            av = (-.208 + .036*v, .610 + .047*v, .080, .047, .26)
            rv = (-.224, .416, .149, .138, -.095)
            tip = edit(lv, dy=-.099, sx=.73, sy=.61)
            neck = edit(ot, dx=.075, dy=-.033, sx=.66, sy=1.02)
            return ((lv, AX), (lv, AY), (la, AX), (mv, AY),
                    (ot, AY), (ao, AY), (ridge, AX), (av, AY),
                    (rv, AX), (tip, AX), (neck, AY), (la, AY))
        if cls == 2:
            lv = (.176, .429, .191, .213, .050)
            la = (.196, .746, .162, .124, .005)
            rv = (-.173 - .027*v, .453, .158 + .022*v, .153, -.12)
            ra = (-.207 - .024*v, .734, .162 + .019*v, .120, -.025)
            mv = (.175, .635, .122, .052, .032)
            tv = (-.181 - .018*v, .612, .119, .052, -.060)
            sept = (.004 - .018*v, .444, .118, .132, .015)
            ot = (-.105, .557 + .024*v, .164, .059, -.49)
            tip = edit(lv, dy=-.098, sx=.70, sy=.62)
            lower_sep = (-.006, .728, .119, .100, .010)
            return ((lv, AX), (lv, AY), (la, AX), (mv, AY),
                    (rv, AX), (ra, AX), (sept, AX), (tv, AY),
                    (ot, AY), (tip, AX), (lower_sep, AX), (la, AY))
        if cls == 3:
            # PSAX needs two opposed walls on both main axes. Diagonal
            # samples add closure evidence independent of those axes.
            lv = (.012, .522, .334 + .020*v, .170 - .010*v, .016)
            distal = (.008, .777, .186, .100, .00)
            leaf = (.017, .521, .137, .046, .03)
            rv = (-.092, .309, .221, .058, -.10)
            outer = edit(lv, sx=1.40, sy=1.43)
            rim = edit(lv, sx=.87, sy=.87)
            return ((lv, AX), (lv, AY), (distal, AX), (leaf, AY),
                    (rv, AY), (outer, AY), (rim, AX), (distal, AY),
                    (lv, DIAG1), (lv, DIAG2), (outer, AX), (rim, AY))

        lv = (-.175, .487, .361, .110, -.150)
        la = (.303, .669, .190, .103, .020)
        ao = (.299, .439 + .026*v, .183, .067, -.055)
        rv = (-.153, .296, .248, .060, -.113)
        mv = (.080, .523, .098, .052, -.25)
        part = (.289, .551 + .013*v, .150, .054, -.054)
        av = (.264, .442 + .026*v, .083, .049, -.25)
        tip = edit(lv, dx=-.145, dy=.023, sx=.63, sy=.83)
        basal = edit(lv, dx=.132, dy=-.020, sx=.64, sy=.89)
        return ((lv, AY), (lv, AX), (la, AY), (mv, AY),
                (rv, AY), (ao, AY), (part, AY), (av, AX),
                (tip, AY), (basal, AY), (ao, AX), (la, AX))

    def set_regions(token, specs, transform, shift):
        for j, (e, angle) in enumerate(specs):
            cx, cy, rx, ry, shear = e
            center = transform @ np.array([0.5*cx, cy - 0.53]) + shift
            # Map the canonical disk to the observed ellipse.
            e_map = transform @ np.array(
                [[0.5*rx, 0.0], [shear*rx, ry]], dtype=np.float64)
            n = np.array([math.cos(angle), math.sin(angle)])
            t = np.array([-n[1], n[0]])
            normal = np.linalg.solve(e_map.T, n)
            den = float(normal @ normal)
            ps[token, ORBASE + 2*j] = (normal[0]**2 - normal[1]**2) / den
            ps[token, ORBASE + 2*j + 1] = 2.0*normal[0]*normal[1] / den
            radial, tangent = e_map @ n, e_map @ t
            for k in range(3):
                if k == 0:
                    loc = center
                    cov = 0.50**2 * (e_map @ e_map.T)
                else:
                    loc = center + (1.0 if k == 1 else -1.0)*0.98*radial
                    cov = (0.29**2 * np.outer(radial, radial) +
                           0.49**2 * np.outer(tangent, tangent))
                # A quarter-patch floor keeps thin features from aliasing
                # onto one patch as a hypothesis translates.
                cov[0, 0] += 0.023**2
                cov[1, 1] += 0.023**2
                aa, bb, cc = cov[0, 0], cov[0, 1], cov[1, 1]
                det = aa*cc - bb*bb
                ixx, ixy, iyy = cc/det, -bb/det, aa/det
                mx, my = loc
                start = QBASE + 5*(3*j+k)
                ps[token, start:start+5] = (
                    ixx*mx+ixy*my, ixy*mx+iyy*my, -.5*ixx, -ixy, -.5*iyy)

    for c in range(5):
        for p, (zoom, dx, dy, deg, v) in enumerate(poses):
            for sign_id, flip in enumerate((1.0, -1.0)):
                token = 38*c + 2*p + sign_id
                if c == 3:
                    a = math.radians(0.44*deg)
                elif c == 4:
                    a = math.radians(1.32*deg)
                else:
                    a = math.radians(deg)
                ca, sa = math.cos(a), math.sin(a)
                trans = zoom * np.array([[flip*ca, -flip*sa], [sa, ca]])
                ps[token, CLASS+c] = 1.0
                set_regions(token, regions(c, v), trans, np.array([flip*dx, dy]))

    # Blocks 3–8: all query slots sample six regions at once. An entry in
    # SUMMARY is brightness contrast, flank imbalance, orientation
    # agreement, center-minus-flank motion, and x/y enclosure at center.
    for stage in range(6):
        b = 3 + stage
        a = attention(b, "spatial")
        qw, qb, _ = a
        for h in range(6):
            trip = 2*stage + h//3
            k = h % 3
            row = DH*h
            q0 = QBASE + 5*(3*trip+k)
            for j, src in enumerate(POLY):
                qw[row+j, q0+j] = 8.0
                qw[D+row+j, src] = 1.0
            qb[row+5] = 8.0
            qw[D+row+5, FAN] = 1.0
            intensity = [(IM, 1.0)]
            if trip in (3, 6, 7):
                intensity.append((TEX, 0.12))
            for j, terms in enumerate(
                (intensity, [(OX, 1.0)], [(OD, 1.0)], [(MOT, 1.0/1.55)],
                 [(ENC_X, 1.0)], [(ENC_Y, 1.0)])
            ):
                value(a, row+j, SCRATCH+6*h+j, terms)
        m = MLP(b)
        for k in range(2):
            j = 2*stage+k
            c0, w0, w1 = (SCRATCH+6*(3*k+h) for h in range(3))
            m.linear(summary(j, 0), [(w0, .5), (w1, .5), (c0, -1.0)])
            m.mag(summary(j, 1), [(w0, 1.0), (w1, -1.0)])
            for z in range(2):
                m.product(summary(j, 2), ORBASE+2*j+z,
                          [(w0+1+z, .5), (w1+1+z, .5), (c0+1+z, -.35)])
            m.linear(summary(j, 3),
                     [(c0+3, 1.0), (w0+3, -.5), (w1+3, -.5)])
            m.linear(summary(j, 4), [(c0+4, 1.0)])
            m.linear(summary(j, 5), [(c0+5, 1.0)])
        for j in range(36):
            s = SCRATCH+j
            m.linear(s, [(s, -1.0)])

    # Positive C means dark center flanked by bright walls. B is the
    # signed reverse test for bright septa, valve stripes and partitions.
    def C(j, k=1.0, asym=.24):
        return [(summary(j, 0), k), (summary(j, 1), -asym*k)]

    def B(j, k=1.0):
        return [(summary(j, 0), -k)]

    def O(j, k):
        return [(summary(j, 2), k)]

    def M(j, k):
        return [(summary(j, 3), k)]

    def shape(j, k, across_x=True):
        return [(summary(j, 4 if across_x else 5), k),
                (summary(j, 5 if across_x else 4), -.62*k)]

    SCORE, STABLE, OUT1, OUT2 = 273, 279, 291, 297
    m = MLP(9)

    d = SCORE
    m.linear(d, C(0, .42) + C(2, .31) + C(9, .13) + C(11, .06) +
             B(3, .10) + O(0, .14) + shape(0, .13) + M(3, .09))
    # Do not reward absence of side chambers, but do make a consistent
    # second pair or outflow branch count against the two-chamber model.
    m.hinge(d, C(4, .62) + C(5, .38) + C(2, -.50) + [(EXP, -.13)], -.24)
    m.hinge(d, C(8, .68) + C(10, .32) + C(2, -.47) + [(EXP, -.18)], -.14)
    m.hinge(d, C(0, .38) + C(2, -1.0), -.13)

    d = SCORE+1
    m.linear(d, C(0, .30) + C(2, .22) + C(4, .24, .17) +
             C(5, .12, .16) + C(9, .09) + C(10, .12, .16) +
             B(6, .10) + B(7, .055) + B(3, .035) +
             O(0, .085) + O(4, .11) + shape(0, .09) +
             M(7, .07) + M(3, .04) + [(EXP, .027)])
    # Either part of the outflow path may be poorly visible. Penalize a
    # missing branch only when its adjacent samples also fail to support it.
    m.hinge(d, C(0, .23) + C(4, -.54) + C(5, -.25) + C(10, -.21), -.16)
    m.hinge(d, C(8) + C(4, -.55) + [(EXP, -.18)], -.10)
    m.hinge(d, C(0, .23) + C(2, -1.0), -.09)

    d = SCORE+2
    m.linear(d, C(0, .29) + C(2, .18) + C(4, .22) + C(5, .17) +
             C(9, .06) + B(6, .15) + B(10, .05) + B(3, .065) +
             B(7, .055) + O(0, .085) + O(4, .065) + shape(0, .10) +
             M(3, .045) + M(7, .045))
    m.hinge(d, C(0, .40) + C(4, -.63) + C(5, -.37), -.19)
    m.hinge(d, C(4, .40) + C(5, -1.0), -.11)
    m.hinge(d, C(8) + C(4, -.64) + [(EXP, -.23)], -.10)

    d = SCORE+3
    m.linear(d, C(0, .255, .34) + C(1, .255, .34) +
             C(8, .115, .30) + C(9, .115, .30) + C(3, .105, .20) +
             C(4, .055) + C(6, .055, .32) + C(11, .045, .32) +
             O(0, .080) + O(1, .080) + O(8, .042) + O(9, .042) +
             [(summary(0, 4), .097), (summary(0, 5), .097)] + M(3, -.05))
    m.mag(d, C(0, 1.0, .34) + C(1, -1.0, .34), -.155, 50.0)
    m.mag(d, [(summary(0, 4), 1.0), (summary(0, 5), -1.0)], -.075)
    for j in (0, 1):
        m.hinge(d, [(EXP, .13)] + C(j, -1.0, .34), -.135)
    m.hinge(d, C(2, .64) + C(11, .0) + C(0, -.24) +
            C(1, -.24) + [(EXP, -.09)], -.13)
    m.hinge(d, C(10, .50) + C(5, .50) + C(0, -.30) + C(1, -.30),
            -.10)

    d = SCORE+4
    m.linear(d, C(0, .29, .20) + C(2, .14) + C(4, .11) +
             C(5, .21, .20) + C(8, .105, .18) + C(9, .10, .18) +
             C(11, .055) + B(3, .075) + B(6, .12) +
             O(0, .11) + O(5, .075) + shape(0, .14, False) + M(3, .08))
    m.hinge(d, C(0, .34) + C(8, -.55) + C(9, -.45), -.16)
    m.hinge(d, C(0, .37) + C(2, -.55) + C(5, -.45), -.15)
    m.hinge(d, C(1, .70) + C(0, -.77) + [(EXP, -.10)], -.11)

    # Aggregate over time before scanning placements. This avoids selecting
    # a different anatomy on each frame. Two spatial pooling temperatures
    # trade off finding a good placement against rewarding broad support.
    a = attention(10, "temporal")
    for c in range(5):
        value(a, c, STABLE+c, [(SCORE+c, 1.0)])

    for b, beta, out in ((10, 108.0, OUT1), (11, 34.0, OUT2)):
        a = attention(b, "spatial")
        qw, qb, _ = a
        for c in range(5):
            row = DH*c
            qb[row] = 8.0
            qw[D+row, STABLE+c] = beta
            qw[D+row, CLASS+c] = 148.0
            value(a, row, out+c, [(STABLE+c, 1.0)])
    for c in range(5):
        head[c, OUT1+c] = 13.0 * .82
        head[c, OUT2+c] = 13.0 * .18

    assert sum(v.size for v in w.values()) == 28_553_477
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.290 (chance 0.200), accuracy 0.290
class            recall    clips you assigned to it
A2C               0.183                          29
A3C               0.083                          30
A4C               0.267                          24
PSAX Mitral       0.433                         100
PLAX Standard     0.483                         117
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        11            13             5            10            21
A3C                        10             5             3            22            20
A4C                         7            11            16            12            14
PSAX Mitral                 1             0             0            26            33
PLAX Standard               0             1             0            30            29
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build the specified untrained TimeSformer.

    Instead of comparing a clip to a few fixed masks, spatial attention
    evaluates 38 placements per view. A3C uses separate tests for the LVOT
    and aortic root; PSAX tests opposing walls on four axes; PLAX tests
    whether the LV's parallel walls persist along its length. Temporal
    attention measures motion and averages evidence before choosing a
    placement. The logits are heuristic scores, not probabilities.
    """
    D, DH, FF, S, T = 384, 64, 1536, 196, 16
    w = {}

    def zeros(name, shape):
        a = np.zeros(shape, dtype=np.float32)
        w[name] = a
        return a

    ps = zeros("pos_spatial", (S, D))
    pt = zeros("pos_temporal", (T, D))
    pe = zeros("patch_embed.weight", (D, 256))
    zeros("patch_embed.bias", (D,))
    for b in range(12):
        p = f"blocks.{b}."
        for axis in ("temporal", "spatial"):
            a = p + f"attn_{axis}."
            zeros(a + "qkv.weight", (3 * D, D))
            zeros(a + "qkv.bias", (3 * D,))
            zeros(a + "proj.weight", (D, D))
            zeros(a + "proj.bias", (D,))
        zeros(p + "fc1.weight", (FF, D))
        zeros(p + "fc1.bias", (FF,))
        zeros(p + "fc2.weight", (D, FF))
        zeros(p + "fc2.bias", (D,))
    head = zeros("heads.views.weight", (5, D))
    zeros("heads.views.bias", (5,))

    def attention(b, axis):
        p = f"blocks.{b}.attn_{axis}."
        return w[p + "qkv.weight"], w[p + "qkv.bias"], w[p + "proj.weight"]

    def value(attn, slot, dst, terms, gain=1.0):
        qw, _, ow = attn
        for src, k in terms:
            qw[2 * D + slot, src] += k
        ow[dst, slot] += gain

    def relative_gaussian(attn, h, coords, sq, offsets, alpha):
        # After the 1/sqrt(64) scaling, the dot product equals
        # -alpha * |key - query - offset|^2 plus a query-only constant.
        qw, qb, _ = attn
        row = DH * h
        for src, delta in zip(coords, offsets):
            qw[row, src] = 16.0 * alpha
            qb[row] = 16.0 * alpha * delta
            qw[D + row, src] = 1.0
            row += 1
        qb[row] = -8.0 * alpha
        qw[D + row, sq] = 1.0

    class MLP:
        def __init__(self, b):
            p = f"blocks.{b}."
            self.aw = w[p + "fc1.weight"]
            self.ab = w[p + "fc1.bias"]
            self.cw = w[p + "fc2.weight"]
            self.n = 0

        def gel(self, dst, terms, gain, bias=0.0):
            j = self.n
            self.n += 1
            assert j < FF
            for src, k in terms:
                self.aw[j, src] += k
            self.ab[j] = bias
            self.cw[dst, j] = gain

        def linear(self, dst, terms, gain=1.0):
            # GELU(z) - GELU(-z) is exactly z.
            self.gel(dst, terms, gain)
            self.gel(dst, [(s, -k) for s, k in terms], -gain)

        def mag(self, dst, terms, gain=1.0, sharpness=36.0):
            for sign in (1.0, -1.0):
                self.gel(dst, [(s, sign * sharpness * k) for s, k in terms],
                         gain / sharpness)

        def hinge(self, dst, terms, gain=1.0, sharpness=44.0, threshold=0.0):
            self.gel(dst, [(s, sharpness * k) for s, k in terms],
                     gain / sharpness, -sharpness * threshold)

        def product(self, dst, a, terms):
            # Mixed difference of four GELUs cancels constant, linear and
            # unmixed terms. The leading term is a * sum(k_i * feature_i).
            p, q = 0.36, 0.65
            scale = math.sqrt(2.0 * math.pi) / (8.0 * p * q)
            for i in (1.0, -1.0):
                for j in (1.0, -1.0):
                    self.gel(dst, [(a, i * p)] +
                             [(s, j * q * k) for s, k in terms], i * j * scale)

    # Patch filter bank: DC, four edge normals, four bright ridges,
    # ring-minus-disk, four curved ridges, and two quadrature bands.
    u = (np.arange(16, dtype=np.float64) - 7.5) / 8.0
    yy, xx = np.meshgrid(u, u, indexing="ij")
    r2 = xx * xx + yy * yy
    rt = math.sqrt(0.5)
    normals = ((1.0, 0.0), (0.0, 1.0), (rt, rt), (rt, -rt))

    def filt(j, k):
        k = k - k.mean()
        pe[j] = (k / np.maximum(k, 0).sum()).ravel()

    pe[0] = 1.0 / 256.0
    for j, (nx, ny) in enumerate(normals):
        n, t = nx * xx + ny * yy, -ny * xx + nx * yy
        filt(1 + j, n * np.exp(-1.7 * n * n - 1.0 * t * t))
        filt(5 + j, (1.0 - 7.4 * n * n) *
             np.exp(-3.6 * n * n - 1.1 * t * t))
    filt(9, np.exp(-((np.sqrt(r2) - 0.64) / 0.23) ** 2)
         - np.exp(-r2 / 0.135))
    for j, (nx, ny) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
        n, t = nx * xx + ny * yy, -ny * xx + nx * yy
        d = n - 0.63 * t * t + 0.18
        filt(10 + j, (1.0 - 11.0 * d * d) * np.exp(-6.0 * d * d - t * t))
    for j, (nx, ny) in enumerate((normals[0], normals[2])):
        n = nx * xx + ny * yy
        phase = (4.4 + 0.8 * j) * math.pi * n
        filt(14 + 2 * j, np.exp(-1.8 * r2) * np.cos(phase))
        filt(15 + 2 * j, np.exp(-1.8 * r2) * np.sin(phase))

    TT, TT2, GX, GY, GR2 = range(18, 23)
    MEAN, ARC_MEAN, LAG, ARC_LAG, EXP, CENTER = range(23, 29)
    NEAR = tuple(range(29, 33))
    FAR = tuple(range(33, 37))
    NX, NY, FX, FY = range(37, 41)
    IM, OX, OD, TEX, MOT, ENC_X, ENC_Y = range(41, 48)
    PX, PY, PXX, PXY, PYY, FAN = range(48, 54)
    POLY = (PX, PY, PXX, PXY, PYY)
    gy, gx = np.meshgrid(np.arange(14) - 6.5, np.arange(14) - 6.5,
                         indexing="ij")
    gx, gy = gx.ravel(), gy.ravel()
    ps[:, GX], ps[:, GY], ps[:, GR2] = gx, gy, gx * gx + gy * gy
    ti = np.arange(T, dtype=np.float32) - 7.5
    pt[:, TT], pt[:, TT2] = ti, ti * ti
    x, y = gx / 14.0, (gy + 7.0) / 14.0
    for ch, val in zip(POLY, (x, y - 0.53, x*x, x*(y-0.53), (y-0.53)**2)):
        ps[:, ch] = val
    # A soft sector prior reduces background contamination without hard
    # cropping or making zero brightness itself a chamber cue.
    ps[:, FAN] = np.log(np.clip(
        (0.20 + 1.13 * y - 2.0 * np.abs(x)) / 0.19, 0.075, 1.0))

    a = attention(0, "temporal")
    value(a, 0, MEAN, [(0, 1.0)])
    value(a, 1, ARC_MEAN, [(9, 1.0)])
    relative_gaussian(a, 1, (TT,), TT2, (-1.0,), 2.0)
    value(a, DH, LAG, [(0, 1.0)])
    value(a, DH + 1, ARC_LAG, [(9, 1.0)])

    offsets = ((-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0))
    base = [(0, 0.27), (MEAN, 0.73)]
    a = attention(0, "spatial")
    for h, (dx, dy) in enumerate(offsets):
        relative_gaussian(a, h, (GX, GY), GR2, (1.35*dx, 1.35*dy), 1.4)
        value(a, DH*h, NEAR[h], base)
    relative_gaussian(a, 4, (GX, GY), GR2, (0.0, 0.0), 1.4)
    value(a, 4*DH, CENTER, base)
    value(a, 5*DH, EXP, base)

    m = MLP(0)
    image = [(0, 0.22), (MEAN, 0.68), (CENTER, 0.10)]
    m.linear(IM, image)
    m.hinge(IM, image + [(EXP, -0.60)], -0.23, 16.0, 0.27)
    for j in range(4):
        dst = OX if j < 2 else OD
        sign = 1.0 if j % 2 == 0 else -1.0
        m.mag(dst, [(1 + j, 1.0)], sign * 0.50)
        m.mag(dst, [(5 + j, 1.0)], sign * 0.34)
    m.mag(OX, [(NEAR[0], 1.0), (NEAR[1], -1.0)], 0.25)
    m.mag(OX, [(NEAR[2], 1.0), (NEAR[3], -1.0)], -0.25)
    for j in range(9, 18):
        m.mag(TEX, [(j, 1.0)], 0.23 if j == 9 else (0.12 if j < 14 else 0.07))
    for src, ref, k in ((0, MEAN, 0.47), (0, LAG, 0.25),
                        (9, ARC_MEAN, 0.18), (9, ARC_LAG, 0.10)):
        m.mag(MOT, [(src, 1.0), (ref, -1.0)], k)

    # Two radii of opposing-wall evidence. A single bright flank cannot
    # make a strong enclosure response if the opposite flank is black.
    value(attention(1, "temporal"), 0, MOT, [(MOT, 0.55)])
    a = attention(1, "spatial")
    for h, (dx, dy) in enumerate(offsets):
        relative_gaussian(a, h, (GX, GY), GR2, (2.60*dx, 2.60*dy), 1.0)
        value(a, DH*h, FAR[h], base)
    relative_gaussian(a, 4, (GX, GY), GR2, (0.0, 0.0), 1.05)
    value(a, 4*DH, OX, [(OX, 0.23)])
    value(a, 4*DH+1, OD, [(OD, 0.23)])
    m = MLP(1)
    for dst, l, r in ((NX, *NEAR[:2]), (NY, *NEAR[2:]),
                      (FX, *FAR[:2]), (FY, *FAR[2:])):
        m.linear(dst, [(l, 0.5), (r, 0.5)] + [(j, -k) for j, k in base])
        m.mag(dst, [(l, 1.0), (r, -1.0)], -0.50)
    m = MLP(2)
    for dst, near, far in ((ENC_X, NX, FX), (ENC_Y, NY, FY)):
        m.hinge(dst, [(near, 1.0)], 0.50)
        m.hinge(dst, [(far, 1.0)], 0.50)

    # Each spatial token doubles as a query slot for one placement. Its
    # patch features are still available to all the other query slots.
    # The first five positional coefficients of each region encode its
    # Gaussian's linear and quadratic terms in (x, y).
    QBASE, ORBASE, CLASS = 64, 244, 268
    SCRATCH, SUMMARY = 273, 309

    def summary(j, k):
        return SUMMARY + 6*j + k

    # (zoom, horizontal shift, depth shift, angle, anatomical variant).
    # Fixed geometric quadrature, not prototypes or fitted sample points.
    poses = (
        (1.00,  0.000,  0.000,   0.0,  0),
        (0.86,  0.000,  0.000,   0.0, -1),
        (1.15,  0.000,  0.000,   0.0,  1),
        (1.00,  0.000, -0.088,   0.0,  0),
        (1.00,  0.000,  0.083,   0.0,  0),
        (1.00,  0.052,  0.000,   0.0,  1),
        (1.00, -0.052,  0.000,   0.0, -1),
        (0.90,  0.010, -0.069,  -9.0, -1),
        (0.89, -0.016,  0.061,  10.0,  1),
        (1.12,  0.018, -0.036,  11.0,  1),
        (1.08, -0.020,  0.046, -11.0, -1),
        (1.00,  0.019,  0.000,  15.0,  0),
        (1.00, -0.019,  0.000, -15.0,  0),
        (0.95,  0.040,  0.040,  22.0,  1),
        (0.98, -0.041, -0.029, -21.0, -1),
        (1.16,  0.038,  0.005,   5.0,  0),
        (1.08, -0.036,  0.005,  -6.0,  0),
        (0.81,  0.014,  0.105,   0.0,  0),
        (0.90, -0.009, -0.106,   0.0,  0),
    )
    AX, AY, DIAG1, DIAG2 = 0.0, math.pi/2, math.pi/4, -math.pi/4

    def edit(e, dx=0., dy=0., sx=1., sy=1.):
        cx, cy, rx, ry, sl = e
        return cx+dx, cy+dy, rx*sx, ry*sy, sl

    def regions(cls, v):
        # Ellipses are (center X, center Y, radius X, radius Y, shear).
        # X spans [-1,1] and Y spans [0,1]. For a tube, measure across
        # its short axis; for a stripe, the center is the bright sample.
        if cls == 0:
            lv = (0.025, .431, .255, .220, .025)
            la = (0.031, .749, .213, .128, .025)
            mv = (0.028, .638, .144, .051, .045)
            rv = (-.280, .450, .141, .145, -.10)
            ra = (-.282, .718, .144, .114, -.015)
            sept = (-.107, .441, .072, .135, -.025)
            tv = (-.253, .609, .111, .050, -.06)
            ot = (-.179, .565 + .025*v, .176, .057, -.43)
            ao = (-.274, .671 + .035*v, .105, .071, -.36)
            tip = edit(lv, dy=-.105, sx=.71, sy=.60)
            return ((lv, AX), (lv, AY), (la, AX), (mv, AY),
                    (rv, AX), (ra, AX), (sept, AX), (tv, AY),
                    (ot, AY), (tip, AX), (ao, AY), (la, AY))
        if cls == 1:
            # The LVOT is a short oblique lumen continuing to a smaller
            # aortic root. Vary branch takeoff independently of LV depth.
            lv = (.112 + .024*v, .432, .226, .215, -.096)
            la = (.150 + .019*v, .751, .190, .125, .045)
            ot = (-.118 + .031*v, .550 + .024*v, .176, .059, -.48 - .11*v)
            ao = (-.264 + .039*v, .657 + .053*v, .121, .069, -.29 - .08*v)
            mv = (.139, .632, .125, .051, .040)
            ridge = (-.022 + .028*v, .686 + .021*v, .070, .088, -.08)
            av = (-.208 + .036*v, .610 + .047*v, .080, .047, .26)
            rv = (-.224, .416, .149, .138, -.095)
            tip = edit(lv, dy=-.099, sx=.73, sy=.61)
            neck = edit(ot, dx=.075, dy=-.033, sx=.66, sy=1.02)
            return ((lv, AX), (lv, AY), (la, AX), (mv, AY),
                    (ot, AY), (ao, AY), (ridge, AX), (av, AY),
                    (rv, AX), (tip, AX), (neck, AY), (la, AY))
        if cls == 2:
            lv = (.176, .429, .191, .213, .050)
            la = (.196, .746, .162, .124, .005)
            rv = (-.173 - .027*v, .453, .158 + .022*v, .153, -.12)
            ra = (-.207 - .024*v, .734, .162 + .019*v, .120, -.025)
            mv = (.175, .635, .122, .052, .032)
            tv = (-.181 - .018*v, .612, .119, .052, -.060)
            sept = (.004 - .018*v, .444, .118, .132, .015)
            ot = (-.105, .557 + .024*v, .164, .059, -.49)
            tip = edit(lv, dy=-.098, sx=.70, sy=.62)
            lower_sep = (-.006, .728, .119, .100, .010)
            return ((lv, AX), (lv, AY), (la, AX), (mv, AY),
                    (rv, AX), (ra, AX), (sept, AX), (tv, AY),
                    (ot, AY), (tip, AX), (lower_sep, AX), (la, AY))
        if cls == 3:
            # PSAX needs two opposed walls on both main axes. Diagonal
            # samples add closure evidence independent of those axes.
            lv = (.012, .522, .334 + .020*v, .170 - .010*v, .016)
            distal = (.008, .777, .186, .100, .00)
            leaf = (.017, .521, .137, .046, .03)
            rv = (-.092, .309, .221, .058, -.10)
            outer = edit(lv, sx=1.40, sy=1.43)
            rim = edit(lv, sx=.87, sy=.87)
            return ((lv, AX), (lv, AY), (distal, AX), (leaf, AY),
                    (rv, AY), (outer, AY), (rim, AX), (distal, AY),
                    (lv, DIAG1), (lv, DIAG2), (outer, AX), (rim, AY))

        lv = (-.175, .487, .361, .110, -.150)
        la = (.303, .669, .190, .103, .020)
        ao = (.299, .439 + .026*v, .183, .067, -.055)
        rv = (-.153, .296, .248, .060, -.113)
        mv = (.080, .523, .098, .052, -.25)
        part = (.289, .551 + .013*v, .150, .054, -.054)
        av = (.264, .442 + .026*v, .083, .049, -.25)
        tip = edit(lv, dx=-.145, dy=.023, sx=.63, sy=.83)
        basal = edit(lv, dx=.132, dy=-.020, sx=.64, sy=.89)
        return ((lv, AY), (lv, AX), (la, AY), (mv, AY),
                (rv, AY), (ao, AY), (part, AY), (av, AX),
                (tip, AY), (basal, AY), (ao, AX), (la, AX))

    def set_regions(token, specs, transform, shift):
        for j, (e, angle) in enumerate(specs):
            cx, cy, rx, ry, shear = e
            center = transform @ np.array([0.5*cx, cy - 0.53]) + shift
            # Map the canonical disk to the observed ellipse.
            e_map = transform @ np.array(
                [[0.5*rx, 0.0], [shear*rx, ry]], dtype=np.float64)
            n = np.array([math.cos(angle), math.sin(angle)])
            t = np.array([-n[1], n[0]])
            normal = np.linalg.solve(e_map.T, n)
            den = float(normal @ normal)
            ps[token, ORBASE + 2*j] = (normal[0]**2 - normal[1]**2) / den
            ps[token, ORBASE + 2*j + 1] = 2.0*normal[0]*normal[1] / den
            radial, tangent = e_map @ n, e_map @ t
            for k in range(3):
                if k == 0:
                    loc = center
                    cov = 0.50**2 * (e_map @ e_map.T)
                else:
                    loc = center + (1.0 if k == 1 else -1.0)*0.98*radial
                    cov = (0.29**2 * np.outer(radial, radial) +
                           0.49**2 * np.outer(tangent, tangent))
                # A quarter-patch floor keeps thin features from aliasing
                # onto one patch as a hypothesis translates.
                cov[0, 0] += 0.023**2
                cov[1, 1] += 0.023**2
                aa, bb, cc = cov[0, 0], cov[0, 1], cov[1, 1]
                det = aa*cc - bb*bb
                ixx, ixy, iyy = cc/det, -bb/det, aa/det
                mx, my = loc
                start = QBASE + 5*(3*j+k)
                ps[token, start:start+5] = (
                    ixx*mx+ixy*my, ixy*mx+iyy*my, -.5*ixx, -ixy, -.5*iyy)

    for c in range(5):
        for p, (zoom, dx, dy, deg, v) in enumerate(poses):
            for sign_id, flip in enumerate((1.0, -1.0)):
                token = 38*c + 2*p + sign_id
                if c == 3:
                    a = math.radians(0.44*deg)
                elif c == 4:
                    a = math.radians(1.32*deg)
                else:
                    a = math.radians(deg)
                ca, sa = math.cos(a), math.sin(a)
                trans = zoom * np.array([[flip*ca, -flip*sa], [sa, ca]])
                ps[token, CLASS+c] = 1.0
                set_regions(token, regions(c, v), trans, np.array([flip*dx, dy]))

    # Blocks 3–8: all query slots sample six regions at once. An entry in
    # SUMMARY is brightness contrast, flank imbalance, orientation
    # agreement, center-minus-flank motion, and x/y enclosure at center.
    for stage in range(6):
        b = 3 + stage
        a = attention(b, "spatial")
        qw, qb, _ = a
        for h in range(6):
            trip = 2*stage + h//3
            k = h % 3
            row = DH*h
            q0 = QBASE + 5*(3*trip+k)
            for j, src in enumerate(POLY):
                qw[row+j, q0+j] = 8.0
                qw[D+row+j, src] = 1.0
            qb[row+5] = 8.0
            qw[D+row+5, FAN] = 1.0
            intensity = [(IM, 1.0)]
            if trip in (3, 6, 7):
                intensity.append((TEX, 0.12))
            for j, terms in enumerate(
                (intensity, [(OX, 1.0)], [(OD, 1.0)], [(MOT, 1.0/1.55)],
                 [(ENC_X, 1.0)], [(ENC_Y, 1.0)])
            ):
                value(a, row+j, SCRATCH+6*h+j, terms)
        m = MLP(b)
        for k in range(2):
            j = 2*stage+k
            c0, w0, w1 = (SCRATCH+6*(3*k+h) for h in range(3))
            m.linear(summary(j, 0), [(w0, .5), (w1, .5), (c0, -1.0)])
            m.mag(summary(j, 1), [(w0, 1.0), (w1, -1.0)])
            for z in range(2):
                m.product(summary(j, 2), ORBASE+2*j+z,
                          [(w0+1+z, .5), (w1+1+z, .5), (c0+1+z, -.35)])
            m.linear(summary(j, 3),
                     [(c0+3, 1.0), (w0+3, -.5), (w1+3, -.5)])
            m.linear(summary(j, 4), [(c0+4, 1.0)])
            m.linear(summary(j, 5), [(c0+5, 1.0)])
        for j in range(36):
            s = SCRATCH+j
            m.linear(s, [(s, -1.0)])

    # Positive C means dark center flanked by bright walls. B is the
    # signed reverse test for bright septa, valve stripes and partitions.
    def C(j, k=1.0, asym=.24):
        return [(summary(j, 0), k), (summary(j, 1), -asym*k)]

    def B(j, k=1.0):
        return [(summary(j, 0), -k)]

    def O(j, k):
        return [(summary(j, 2), k)]

    def M(j, k):
        return [(summary(j, 3), k)]

    def shape(j, k, across_x=True):
        return [(summary(j, 4 if across_x else 5), k),
                (summary(j, 5 if across_x else 4), -.62*k)]

    SCORE, STABLE, OUT1, OUT2 = 273, 279, 291, 297
    m = MLP(9)

    d = SCORE
    m.linear(d, C(0, .42) + C(2, .31) + C(9, .13) + C(11, .06) +
             B(3, .10) + O(0, .14) + shape(0, .13) + M(3, .09))
    # Do not reward absence of side chambers, but do make a consistent
    # second pair or outflow branch count against the two-chamber model.
    m.hinge(d, C(4, .62) + C(5, .38) + C(2, -.50) + [(EXP, -.13)], -.24)
    m.hinge(d, C(8, .68) + C(10, .32) + C(2, -.47) + [(EXP, -.18)], -.14)
    m.hinge(d, C(0, .38) + C(2, -1.0), -.13)

    d = SCORE+1
    m.linear(d, C(0, .30) + C(2, .22) + C(4, .24, .17) +
             C(5, .12, .16) + C(9, .09) + C(10, .12, .16) +
             B(6, .10) + B(7, .055) + B(3, .035) +
             O(0, .085) + O(4, .11) + shape(0, .09) +
             M(7, .07) + M(3, .04) + [(EXP, .027)])
    # Either part of the outflow path may be poorly visible. Penalize a
    # missing branch only when its adjacent samples also fail to support it.
    m.hinge(d, C(0, .23) + C(4, -.54) + C(5, -.25) + C(10, -.21), -.16)
    m.hinge(d, C(8) + C(4, -.55) + [(EXP, -.18)], -.10)
    m.hinge(d, C(0, .23) + C(2, -1.0), -.09)

    d = SCORE+2
    m.linear(d, C(0, .29) + C(2, .18) + C(4, .22) + C(5, .17) +
             C(9, .06) + B(6, .15) + B(10, .05) + B(3, .065) +
             B(7, .055) + O(0, .085) + O(4, .065) + shape(0, .10) +
             M(3, .045) + M(7, .045))
    m.hinge(d, C(0, .40) + C(4, -.63) + C(5, -.37), -.19)
    m.hinge(d, C(4, .40) + C(5, -1.0), -.11)
    m.hinge(d, C(8) + C(4, -.64) + [(EXP, -.23)], -.10)

    d = SCORE+3
    m.linear(d, C(0, .255, .34) + C(1, .255, .34) +
             C(8, .115, .30) + C(9, .115, .30) + C(3, .105, .20) +
             C(4, .055) + C(6, .055, .32) + C(11, .045, .32) +
             O(0, .080) + O(1, .080) + O(8, .042) + O(9, .042) +
             [(summary(0, 4), .097), (summary(0, 5), .097)] + M(3, -.05))
    m.mag(d, C(0, 1.0, .34) + C(1, -1.0, .34), -.155, 50.0)
    m.mag(d, [(summary(0, 4), 1.0), (summary(0, 5), -1.0)], -.075)
    for j in (0, 1):
        m.hinge(d, [(EXP, .13)] + C(j, -1.0, .34), -.135)
    m.hinge(d, C(2, .64) + C(11, .0) + C(0, -.24) +
            C(1, -.24) + [(EXP, -.09)], -.13)
    m.hinge(d, C(10, .50) + C(5, .50) + C(0, -.30) + C(1, -.30),
            -.10)

    d = SCORE+4
    m.linear(d, C(0, .29, .20) + C(2, .14) + C(4, .11) +
             C(5, .21, .20) + C(8, .105, .18) + C(9, .10, .18) +
             C(11, .055) + B(3, .075) + B(6, .12) +
             O(0, .11) + O(5, .075) + shape(0, .14, False) + M(3, .08))
    m.hinge(d, C(0, .34) + C(8, -.55) + C(9, -.45), -.16)
    m.hinge(d, C(0, .37) + C(2, -.55) + C(5, -.45), -.15)
    m.hinge(d, C(1, .70) + C(0, -.77) + [(EXP, -.10)], -.11)

    # Aggregate over time before scanning placements. This avoids selecting
    # a different anatomy on each frame. Two spatial pooling temperatures
    # trade off finding a good placement against rewarding broad support.
    a = attention(10, "temporal")
    for c in range(5):
        value(a, c, STABLE+c, [(SCORE+c, 1.0)])

    for b, beta, out in ((10, 108.0, OUT1), (11, 34.0, OUT2)):
        a = attention(b, "spatial")
        qw, qb, _ = a
        for c in range(5):
            row = DH*c
            qb[row] = 8.0
            qw[D+row, STABLE+c] = beta
            qw[D+row, CLASS+c] = 148.0
            value(a, row, out+c, [(STABLE+c, 1.0)])
    for c in range(5):
        head[c, OUT1+c] = 13.0 * .82
        head[c, OUT2+c] = 13.0 * .18

    assert sum(v.size for v in w.values()) == 28_553_477
    return w
```

</details>

## Round 4

<details><summary>Prompt</summary>

Results of round 3 (you have 2 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `views`: balanced accuracy 0.290 (chance 0.200), accuracy 0.290
class            recall    clips you assigned to it
A2C               0.183                          29
A3C               0.083                          30
A4C               0.267                          24
PSAX Mitral       0.433                         100
PLAX Standard     0.483                         117
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        11            13             5            10            21
A3C                        10             5             3            22            20
A4C                         7            11            16            12            14
PSAX Mitral                 1             0             0            26            33
PLAX Standard               0             1             0            30            29

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build an untrained anatomical heuristic for the specified TimeSformer.

    This revision separates local cavity geometry from template placement.
    Long-axis evidence must persist along the lumen; short-axis evidence
    requires opposing walls in both directions. Broad spatial evidence
    corroborates the templates, and a placement must work across the clip.
    The scores are not validated or probability-calibrated.
    """
    D, DH, FF, S, T = 384, 64, 1536, 196, 16
    N = 40
    SMALL = 1.0 / 128.0
    weights = {}

    def zero(key, shape):
        a = np.zeros(shape, dtype=np.float32)
        weights[key] = a
        return a

    ps = zero("pos_spatial", (S, D))
    pt = zero("pos_temporal", (T, D))
    pe = zero("patch_embed.weight", (D, 256))
    zero("patch_embed.bias", (D,))
    for block in range(12):
        p = f"blocks.{block}."
        for axis in ("temporal", "spatial"):
            a = p + f"attn_{axis}."
            zero(a + "qkv.weight", (3 * D, D))
            zero(a + "qkv.bias", (3 * D,))
            zero(a + "proj.weight", (D, D))
            zero(a + "proj.bias", (D,))
        zero(p + "fc1.weight", (FF, D))
        zero(p + "fc1.bias", (FF,))
        zero(p + "fc2.weight", (D, FF))
        zero(p + "fc2.bias", (D,))
    head = zero("heads.views.weight", (5, D))
    zero("heads.views.bias", (5,))

    def lane(i, j):
        return 64 + 8 * i + j

    def attn(block, axis):
        p = f"blocks.{block}.attn_{axis}."
        return weights[p + "qkv.weight"], weights[p + "qkv.bias"], weights[p + "proj.weight"]

    def value(a, slot, dst, terms, gain=1.0):
        qkv, _, out = a
        for src, k in terms:
            qkv[2 * D + slot, src] += k
        out[dst, slot] += gain

    def offset_gaussian(a, h, coords, squared, offset, alpha):
        # QK/sqrt(64) gives -alpha*|key-query-offset|^2 up to a
        # query-only constant, which cancels in the softmax.
        qkv, bias, _ = a
        j = h * DH
        for src, delta in zip(coords, offset):
            qkv[j, src] = 16.0 * alpha
            bias[j] = 16.0 * alpha * delta
            qkv[D + j, src] = 1.0
            j += 1
        bias[j] = -8.0 * alpha
        qkv[D + j, squared] = 1.0

    class MLP:
        def __init__(self, block):
            p = f"blocks.{block}."
            self.a = weights[p + "fc1.weight"]
            self.b = weights[p + "fc1.bias"]
            self.c = weights[p + "fc2.weight"]
            self.n = 0

        def gel(self, dst, terms, gain, bias=0.0):
            j = self.n
            self.n += 1
            assert j < FF
            for src, k in terms:
                self.a[j, src] += k
            self.b[j] = bias
            self.c[dst, j] = gain

        def linear(self, dst, terms, gain=1.0):
            # GELU(z) - GELU(-z) is exactly z.
            self.gel(dst, terms, gain)
            self.gel(dst, [(s, -k) for s, k in terms], -gain)

        def mag(self, dst, terms, gain=1.0, sharp=42.0):
            for sign in (1.0, -1.0):
                self.gel(dst, [(s, sign * sharp * k) for s, k in terms], gain / sharp)

        def hinge(self, dst, terms, gain=1.0, sharp=48.0, threshold=0.0):
            self.gel(dst, [(s, sharp * k) for s, k in terms],
                     gain / sharp, -sharp * threshold)

        def masked(self, dst, terms):
            # Centered mixed difference: the leading term is mask*feature.
            # Overwrite the mask with a small product; spatial pooling
            # later restores its scale without amplifying the local residual.
            a, b = 0.54, 0.33
            scale = SMALL * math.sqrt(2.0 * math.pi) / (8.0 * a * b)
            for i in (1.0, -1.0):
                for j in (1.0, -1.0):
                    self.gel(dst, [(dst, i * a)] +
                             [(s, j * b * k) for s, k in terms], i * j * scale)
            self.linear(dst, [(dst, -1.0)])

        def best_pair(self, dst, a, b, gain=1.0):
            self.linear(dst, [(a, 0.5), (b, 0.5)], gain)
            self.mag(dst, [(a, 1.0), (b, -1.0)], 0.5 * gain, 64.0)

    # Patch filter bank: intensity, signed edges, oriented bright ridges,
    # ring-minus-disk, curved ridges, and windowed speckle bands.
    u = (np.arange(16, dtype=np.float64) - 7.5) / 8.0
    yy, xx = np.meshgrid(u, u, indexing="ij")
    rr = xx * xx + yy * yy
    q = math.sqrt(0.5)
    normals = ((1.0, 0.0), (0.0, 1.0), (q, q), (q, -q))

    def filter_row(j, k):
        k = k - k.mean()
        pe[j] = (k / np.maximum(k, 0.0).sum()).ravel()

    pe[0] = 1.0 / 256.0
    for j, (nx, ny) in enumerate(normals):
        n, t = nx * xx + ny * yy, -ny * xx + nx * yy
        filter_row(1 + j, n * np.exp(-1.7 * n * n - 1.0 * t * t))
        filter_row(5 + j, (1.0 - 7.3 * n * n) * np.exp(-3.6 * n * n - 1.1 * t * t))
    filter_row(9, np.exp(-((np.sqrt(rr) - 0.64) / 0.23) ** 2) - np.exp(-rr / 0.14))
    for j, (nx, ny) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
        n, t = nx * xx + ny * yy, -ny * xx + nx * yy
        d = n - 0.60 * t * t + 0.17
        filter_row(10 + j, (1.0 - 11.0 * d * d) * np.exp(-6.0 * d * d - t * t))
    for j, (nx, ny) in enumerate((normals[0], normals[2])):
        z = (4.4 + 0.8 * j) * math.pi * (nx * xx + ny * yy)
        filter_row(14 + 2 * j, np.exp(-1.8 * rr) * np.cos(z))
        filter_row(15 + 2 * j, np.exp(-1.8 * rr) * np.sin(z))

    TT, TT2, GX, GY, GR2 = range(18, 23)
    MEAN, ARC_MEAN, LAG, ARC_LAG, EXP, CENTER = range(23, 29)
    NEAR = tuple(range(29, 33))
    FAR = tuple(range(33, 37))
    NX, NY, FX, FY = range(37, 41)
    IMAGE, OX, OD, TEXT, MOT = range(41, 46)
    EX, EY, VUP, VDOWN, HLEFT, HRIGHT = range(46, 52)
    VLONG, HLONG, RING_SIGNED, LAND = range(52, 56)
    GV, GH, GRING, PV, PH, PR, RING = range(56, 63)

    gy, gx = np.meshgrid(np.arange(14) - 6.5, np.arange(14) - 6.5, indexing="ij")
    gx, gy = gx.ravel(), gy.ravel()
    X, Y = gx / 7.0, (gy + 7.0) / 14.0
    fan = np.clip((0.19 + 1.14 * Y - np.abs(X)) / 0.17, 0.055, 1.0)
    ps[:, GX], ps[:, GY], ps[:, GR2] = gx, gy, gx * gx + gy * gy
    for dst, depth, rx, ry in ((PV, .45, .46, .25), (PH, .49, .49, .23),
                                (PR, .53, .43, .22)):
        ps[:, dst] = np.log(fan) - 0.5 * ((X / rx) ** 2 + ((Y - depth) / ry) ** 2)
    ti = np.arange(T, dtype=np.float32) - 7.5
    pt[:, TT], pt[:, TT2] = ti, ti * ti

    # Block 0: average anatomy over the clip and measure departures from
    # both the mean and an adjacent frame, without wrapping time.
    a = attn(0, "temporal")
    value(a, 0, MEAN, [(0, 1.0)])
    value(a, 1, ARC_MEAN, [(9, 1.0)])
    offset_gaussian(a, 1, (TT,), TT2, (-1.0,), 2.1)
    value(a, DH, LAG, [(0, 1.0)])
    value(a, DH + 1, ARC_LAG, [(9, 1.0)])

    a = attn(0, "spatial")
    offsets = ((-1, 0), (1, 0), (0, -1), (0, 1))
    base = [(0, 0.28), (MEAN, 0.72)]
    for h, (dx, dy) in enumerate(offsets):
        offset_gaussian(a, h, (GX, GY), GR2, (1.30 * dx, 1.30 * dy), 1.50)
        value(a, DH * h, NEAR[h], base)
    offset_gaussian(a, 4, (GX, GY), GR2, (0., 0.), 1.4)
    value(a, 4 * DH, CENTER, base)
    value(a, 5 * DH, EXP, base)

    m = MLP(0)
    im = [(0, 0.24), (MEAN, 0.66), (CENTER, 0.10)]
    m.linear(IMAGE, im)
    m.hinge(IMAGE, im + [(EXP, -0.60)], -0.23, 16.0, 0.28)
    for j in range(4):
        dst = OX if j < 2 else OD
        sign = 1.0 if j % 2 == 0 else -1.0
        m.mag(dst, [(1 + j, 1.0)], sign * 0.51)
        m.mag(dst, [(5 + j, 1.0)], sign * 0.35)
    m.mag(OX, [(NEAR[0], 1.), (NEAR[1], -1.)], 0.24)
    m.mag(OX, [(NEAR[2], 1.), (NEAR[3], -1.)], -0.24)
    for j in range(9, 18):
        m.mag(TEXT, [(j, 1.0)], 0.24 if j == 9 else (0.12 if j < 14 else 0.07))
    for src, ref, k in ((0, MEAN, .47), (0, LAG, .24),
                        (9, ARC_MEAN, .18), (9, ARC_LAG, .11)):
        m.mag(MOT, [(src, 1.), (ref, -1.)], k, 30.0)

    # Block 1: signed enclosure at two distances. The response is limited
    # by the weaker flank, so a dark patch outside the fan is not a lumen.
    value(attn(1, "temporal"), 0, MOT, [(MOT, 0.55)])
    a = attn(1, "spatial")
    for h, (dx, dy) in enumerate(offsets):
        offset_gaussian(a, h, (GX, GY), GR2, (2.50 * dx, 2.50 * dy), 1.06)
        value(a, DH * h, FAR[h], base)
    offset_gaussian(a, 4, (GX, GY), GR2, (0., 0.), 1.15)
    value(a, 4 * DH, OX, [(OX, 0.23)])
    value(a, 4 * DH + 1, OD, [(OD, 0.23)])
    m = MLP(1)
    for dst, mix_dst, l, r, k in (
        (NX, EX, *NEAR[:2], .55), (NY, EY, *NEAR[2:], .55),
        (FX, EX, *FAR[:2], .45), (FY, EY, *FAR[2:], .45),
    ):
        mid = [(l, .5), (r, .5)] + [(s, -v) for s, v in base]
        diff = [(l, 1.), (r, -1.)]
        m.linear(dst, mid)
        m.mag(dst, diff, -.5, 55.0)
        m.linear(mix_dst, mid, k)
        m.mag(mix_dst, diff, -.5 * k, 55.0)
    m.linear(LAND, [(IMAGE, 1.), (TEXT, .18), (MOT, .07)])

    # Block 2: a vertical lumen sustains x enclosure above and below
    # its center; a horizontal lumen sustains y enclosure left and right.
    a = attn(2, "spatial")
    for h, (step, src, dst) in enumerate((
        ((0., -1.55), EX, VUP), ((0., 1.55), EX, VDOWN),
        ((-1.55, 0.), EY, HLEFT), ((1.55, 0.), EY, HRIGHT),
    )):
        offset_gaussian(a, h, (GX, GY), GR2, step, 1.04)
        value(a, DH * h, dst, [(src, 1.)])

    m = MLP(2)
    for dst, center, a0, a1 in ((VLONG, EX, VUP, VDOWN), (HLONG, EY, HLEFT, HRIGHT)):
        m.hinge(dst, [(center, .53), (a0, .235), (a1, .235)], 1., 52.)
        m.mag(dst, [(a0, 1.), (a1, -1.)], -.075, 48.)
    # Tight opposing walls need not imply a ring at the same scale.
    # Combine the weaker axis at each radius, not the best axis at either.
    for sx, sy, k in ((NX, NY, .40), (FX, FY, .60)):
        m.linear(RING_SIGNED, [(sx, .5 * k), (sy, .5 * k)])
        m.mag(RING_SIGNED, [(sx, 1.), (sy, -1.)], -.5 * k, 55.)

    def unit(a):
        a = a * fan
        return a / a.sum()

    def contrast(a, b):
        return unit(a) - unit(b)

    # Four framings, each mirrored. Geometry is specified in image
    # coordinates: X spans [-1,1], and Y is normalized probe depth.
    poses = (
        (1.00, 1.00, 0.000, 0.000, 0.0, 0),
        (0.88, 0.90, 0.023, -.057, -7.0, -1),
        (1.08, 1.02, -.028, .061, 10.0, 1),
        (1.02, 1.10, 0.044, -.012, -16.0, 1),
    )

    def anatomy(c, framing, flip):
        zx, zy, dx, dy, angle, v = poses[framing]
        if c == 4:
            angle = (0., -12., 11., -24.)[framing]
        elif c == 3:
            angle *= .38
        ca, sa = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        x0, y0 = 0.5 * (flip * X - dx), Y - .53 - dy
        x = 2.0 * (ca * x0 + sa * y0) / zx
        y = .53 + (-sa * x0 + ca * y0) / zy

        def coords(e):
            cx, cy, rx, ry, sl = e
            dx1 = x - cx
            return dx1, y - cy - sl * dx1, rx, ry, sl

        def change(e, dx=0., dy=0., sx=1., sy=1.):
            cx, cy, rx, ry, sl = e
            return cx + dx, cy + dy, sx * rx, sy * ry, sl

        def g(e):
            ax, ay, rx, ry, _ = coords(e)
            return np.exp(-.5 * ((ax / rx) ** 2 + (ay / ry) ** 2))

        def lumen(e):
            return g(change(e, sx=.55, sy=.55))

        def ring(e, radius=1., width=.24):
            ax, ay, rx, ry, _ = coords(e)
            r = np.sqrt((ax / rx) ** 2 + (ay / ry) ** 2)
            return np.exp(-.5 * ((r - radius) / width) ** 2)

        def wall(e, opened=False):
            r = ring(e)
            if opened:
                _, ay, _, ry, _ = coords(e)
                r *= 1.0 - .77 * np.clip((ay / ry - .44) / .57, 0., 1.)
            return r

        def cavity(e, opened=False):
            return contrast(wall(e, opened), lumen(e))

        def flanks(e):
            r = e[3]
            return g(change(e, dy=-r, sx=.9, sy=.37)) + g(change(e, dy=r, sx=.9, sy=.37))

        def tube(e):
            return contrast(flanks(e), lumen(e))

        def stripe(e, sep):
            return contrast(g(e), g(change(e, dy=-sep)) + g(change(e, dy=sep)))

        def direction(support, nx, ny):
            a = flip * (2.0 * ca * nx / zx - sa * ny / zy)
            b = 2.0 * sa * nx / zx + ca * ny / zy
            den = a * a + b * b + 1e-12
            m = unit(support)
            return m * (a * a - b * b) / den, m * (2.0 * a * b) / den

        def radial(e, opened=False):
            ax, ay, rx, ry, sl = coords(e)
            n = ay / (ry * ry)
            return direction(wall(e, opened), ax / (rx * rx) - sl * n, n)

        def layer(e):
            return direction(flanks(e), -e[4], 1.)

        def orient(*parts):
            return tuple(sum(k * p[j] for k, p in parts) for j in range(2))

        if c == 0:
            # A2C: a single LV/LA column and mitral plane.
            lv = (.020, .437, .254, .217, .030)
            la = (.032, .746, .214, .129, .023)
            mv = (.023, .639, .145, .033, .045)
            rv = (-.275, .449, .153, .154, -.10)
            ra = (-.278, .725, .150, .118, .00)
            ot = (-.153, .558, .169, .060, -.48)
            core, context = cavity(lv, True), cavity(la)
            mark = stripe(mv, .057)
            ox, od = orient((.80, radial(lv, True)),
                            (.20, direction(g(mv), -mv[4], 1.)))
            shape = unit(lumen(lv))
            extra = .49 * cavity(rv, True) + .36 * cavity(ra) + .15 * tube(ot)
            motion = contrast(g(mv) + .43 * wall(lv, True), lumen(la) + lumen(lv))

        elif c == 1:
            # A3C: retain the apical LV/LA evidence. Test a neighboring
            # outflow lumen and its continuation, with variable takeoff.
            lv = (.109 + .017*v, .434, .228, .217, -.099)
            la = (.151 + .013*v, .744, .192, .127, .047)
            ot = (-.119 + .025*v, .555 + .022*v, .172, .064, -.48 - .080*v)
            ao = (-.257 + .032*v, .667 + .043*v, .121, .074, -.34)
            av = (-.205 + .031*v, .616 + .035*v, .086, .035, .29)
            mv = (.141, .637, .128, .033, .039)
            ridge = (-.012 + .022*v, .689 + .013*v, .050, .084, -.06)
            core, context = cavity(lv, True), cavity(la)
            mark = .73 * tube(ot) + .27 * cavity(ao)
            ox, od = orient((.57, radial(lv, True)), (.36, layer(ot)),
                            (.07, direction(g(ridge), 1., 0.)))
            shape = unit(lumen(lv))
            extra = (.48 * contrast(g(ridge), lumen(la) + lumen(ao))
                     + .30 * stripe(av, .056) + .22 * stripe(mv, .055))
            motion = contrast(g(mv) + g(av) + .35 * flanks(ot), lumen(la) + lumen(ot))

        elif c == 2:
            # A4C: a longitudinal septum and a distinct second chamber pair.
            lv = (.181, .436, .183, .208, .047)
            la = (.194, .750, .163, .124, .00)
            rv = (-.177 - .025*v, .458, .156 + .017*v, .155, -.12)
            ra = (-.205 - .019*v, .732, .163 + .017*v, .123, -.022)
            sept = (.007 - .012*v, .447, .049, .143, .014)
            mv = (.175, .640, .116, .030, .026)
            tv = (-.193, .614, .118, .032, -.061)
            core = .77 * cavity(lv, True) + .23 * cavity(la)
            context = .58 * cavity(rv, True) + .42 * cavity(ra)
            mark = contrast(g(sept), lumen(lv) + lumen(rv))
            ox, od = orient((.55, direction(g(sept), 1., 0.)),
                            (.29, radial(lv, True)), (.16, radial(rv, True)))
            shape = .66 * unit(lumen(lv)) + .34 * unit(lumen(rv))
            extra = .52 * stripe(mv, .054) + .48 * stripe(tv, .054)
            motion = contrast(g(mv) + g(tv) + .4 * g(sept), lumen(la) + lumen(ra))

        elif c == 3:
            # PSAX: radial wall orientations and two independently
            # sampled wall pairs, plus leaflet echoes inside the ring.
            lv = (.020, .526, .339 + .012*v, .170 - .006*v, .023)
            r = ring(lv)
            ax, ay, rx, ry, _ = coords(lv)
            sx, sy = (ax / rx)**4, (ay / ry)**4
            lat = sx / (sx + sy + 1e-12)
            core = contrast(r * lat, lumen(lv))
            context = contrast(r * (1.0 - lat), lumen(lv))
            leaf1 = (.020, .482, .142, .027, .056)
            leaf2 = (.037, .569, .139, .026, -.048)
            gap = (.025, .524, .140, .026, .006)
            distal = (.020, .778, .184, .102, .011)
            leaf = g(leaf1) + .84 * g(leaf2)
            mark = contrast(leaf, g(gap))
            ox, od = radial(lv)
            shape = unit(g(change(lv, sx=.49, sy=.49)))
            extra = .74 * contrast(r, ring(lv, 1.49, .26)) - .26 * cavity(distal)
            motion = contrast(.72 * r + leaf, ring(lv, 1.52, .28))

        else:
            # PLAX: an elongated LV alongside a nearer RV; the Ao and
            # LA are stacked at the end containing the mitral hinge.
            lv = (-.192, .490, .358, .111, -.154)
            ao = (.313, .438 + .020*v, .184, .067, -.055)
            la = (.306, .661, .189, .105, .015)
            rv = (-.152, .295, .246, .059, -.115)
            mv = (.074, .521, .098, .034, -.26)
            part = (.291, .548 + .009*v, .147, .032, -.055)
            core = tube(lv)
            context = .55 * cavity(la) + .45 * tube(ao)
            mark = .51 * stripe(mv, .055) + .49 * stripe(part, .059)
            ox, od = orient((.64, layer(lv)), (.25, layer(ao)),
                            (.11, direction(g(part), -part[4], 1.)))
            shape = unit(lumen(lv))
            extra = .57 * tube(rv) + .43 * tube(change(lv, dx=-.129, dy=.020, sx=.65))
            motion = contrast(g(mv) + .64 * flanks(lv), lumen(la) + lumen(ao))

        return core, context, mark, ox, od, shape, extra, motion

    for c in range(5):
        for p in range(4):
            for side, flip in enumerate((1.0, -1.0)):
                i = 8*c + 2*p + side
                for j, mask in enumerate(anatomy(c, p, flip)):
                    ps[:, lane(i, j)] = mask

    # Blocks 3–4: attach positional weights to local evidence. In
    # parallel, collect broad geometry cues without requiring that any
    # particular template center be correct.
    m3, m4 = MLP(3), MLP(4)
    m3.hinge(RING, [(RING_SIGNED, 1.)], sharp=55.)
    a = attn(4, "spatial")
    qkv, bias, _ = a
    for h, (prior, main, dst, terms) in enumerate((
        (PV, VLONG, GV, [(VLONG, 1.), (HLONG, -.62)]),
        (PH, HLONG, GH, [(HLONG, 1.), (VLONG, -.62)]),
        (PR, RING, GRING, [(RING, 1.), (VLONG, -.13), (HLONG, -.13)]),
    )):
        j = h * DH
        bias[j] = 8.0
        qkv[D + j, prior] = 1.0
        qkv[D + j, main] = 12.0
        value(a, j, dst, terms)

    for i in range(N):
        c = i // 8
        if c == 3:
            form = [(RING, 1.), (VLONG, -.13), (HLONG, -.13)]
        elif c == 4:
            form = [(HLONG, 1.), (VLONG, -.53)]
        else:
            form = [(VLONG, 1.), (HLONG, -.53)]
        evidence = (
            [(IMAGE, 1.)], [(IMAGE, 1.)], [(LAND, 1.)], [(OX, 1.)],
            [(OD, 1.)], form, [(IMAGE, 1.)], [(MOT, 1./1.55)],
        )
        for j, terms in enumerate(evidence):
            (m3 if j < 4 else m4).masked(lane(i, j), terms)

    # Block 5: pool each regional contrast and score joint evidence.
    # The common scale is intensity contrast; offsets do not depend on
    # the held-out class frequencies.
    a = attn(5, "spatial")
    m = MLP(5)
    # Core, context, landmark, orientation, local form, extra, motion.
    mixes = (
        (.34, .30, .15, .18, .17, .00, .09),
        (.31, .25, .20, .17, .15, .12, .09),
        (.29, .29, .18, .19, .13, .07, .09),
        (.25, .25, .11, .18, .16, .10, .08),
        (.28, .27, .15, .17, .16, .14, .08),
    )
    for i in range(N):
        c = i // 8
        p = [lane(i, j) for j in range(8)]
        for j, dst in enumerate(p):
            value(a, 8*i + j, dst, [(dst, 1.)], S / SMALL)
        p0, p1, mark, ox, od, form, extra, out = p
        k0, k1, km, ko, kf, ke, kt = mixes[c]
        if c < 3:
            broad = [(GV, .15), (GH, -.12)]
        elif c == 3:
            broad = [(GRING, .17), (GV, -.055), (GH, -.055)]
        else:
            broad = [(GH, .17), (GV, -.12)]
        m.linear(out, [(p0, k0), (p1, k1), (mark, km), (ox, ko), (od, ko),
                       (form, kf), (extra, ke), (out, kt)] + broad)
        m.hinge(out, [(p0, -1.)], -.10)
        if c == 0:
            # A2C does not gain points from a missing chamber in shadow.
            m.hinge(out, [(extra, 1.), (p1, -.39), (EXP, -.08)], -.24)
            m.hinge(out, [(p0, .43), (p1, -1.)], -.13)
        elif c == 1:
            # Allow an indistinct aortic valve when the adjacent path is
            # present; demand less of this small structure than of the LV.
            m.hinge(out, [(p0, .22), (mark, -.68), (extra, -.32)], -.15)
            m.hinge(out, [(p0, .29), (p1, -1.)], -.11)
        elif c == 2:
            m.hinge(out, [(p0, .34), (p1, -1.)], -.19)
            m.hinge(out, [(p1, .27), (mark, -1.)], -.10)
        elif c == 3:
            m.mag(out, [(p0, 1.), (p1, -1.)], -.16, 54.)
            for axis in (p0, p1):
                m.hinge(out, [(EXP, .16), (axis, -1.)], -.15)
            m.hinge(out, [(EXP, .10), (form, -1.)], -.15)
        else:
            m.hinge(out, [(p0, .36), (p1, -1.)], -.15)
            m.hinge(out, [(p0, .19), (extra, -1.)], -.08)
        for dst in p:
            m.linear(dst, [(dst, -1.)])

    # Blocks 6–7: retain a small phase-visibility term, but do not let
    # the network choose a different framing for each frame.
    a = attn(6, "temporal")
    m = MLP(6)
    for i in range(N):
        avg, fluct, sc = lane(i, 0), lane(i, 1), lane(i, 7)
        value(a, i, avg, [(sc, 1.)])
        m.mag(fluct, [(sc, 1.), (avg, -1.)], sharp=46.0)
    a = attn(7, "temporal")
    for i in range(N):
        value(a, i, lane(i, 2), [(lane(i, 0), 1.), (lane(i, 1), .075)])

    # Blocks 8–11: reduce reflections and framings equally for all views.
    # Blend the best match with support from other plausible placements.
    m8, m9, m10, m11 = (MLP(b) for b in (8, 9, 10, 11))
    for c in range(5):
        start = 8*c
        f = [start + 2*j for j in range(4)]
        for i in f:
            m8.best_pair(lane(i, 3), lane(i, 2), lane(i + 1, 2))
        a0, a1 = lane(start, 4), lane(start + 4, 4)
        m9.best_pair(a0, lane(f[0], 3), lane(f[1], 3))
        m9.best_pair(a1, lane(f[2], 3), lane(f[3], 3))
        best, out = lane(start, 5), lane(start, 6)
        m10.best_pair(best, a0, a1)
        m11.linear(out, [(best, .78), (a0, .07), (a1, .07)] +
                   [(lane(i, 3), .02) for i in f])
        head[c, out] = 14.0

    assert sum(a.size for a in weights.values()) == 28_553_477
    return weights
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.337 (chance 0.200), accuracy 0.337
class            recall    clips you assigned to it
A2C               0.300                          53
A3C               0.050                          13
A4C               0.433                          62
PSAX Mitral       0.417                         110
PLAX Standard     0.483                          62
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        18             6            10            22             4
A3C                        20             3            12            20             5
A4C                         4             1            26            24             5
PSAX Mitral                 6             0            10            25            19
PLAX Standard               5             3             4            19            29
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build an untrained anatomical heuristic for the specified TimeSformer.

    This revision separates local cavity geometry from template placement.
    Long-axis evidence must persist along the lumen; short-axis evidence
    requires opposing walls in both directions. Broad spatial evidence
    corroborates the templates, and a placement must work across the clip.
    The scores are not validated or probability-calibrated.
    """
    D, DH, FF, S, T = 384, 64, 1536, 196, 16
    N = 40
    SMALL = 1.0 / 128.0
    weights = {}

    def zero(key, shape):
        a = np.zeros(shape, dtype=np.float32)
        weights[key] = a
        return a

    ps = zero("pos_spatial", (S, D))
    pt = zero("pos_temporal", (T, D))
    pe = zero("patch_embed.weight", (D, 256))
    zero("patch_embed.bias", (D,))
    for block in range(12):
        p = f"blocks.{block}."
        for axis in ("temporal", "spatial"):
            a = p + f"attn_{axis}."
            zero(a + "qkv.weight", (3 * D, D))
            zero(a + "qkv.bias", (3 * D,))
            zero(a + "proj.weight", (D, D))
            zero(a + "proj.bias", (D,))
        zero(p + "fc1.weight", (FF, D))
        zero(p + "fc1.bias", (FF,))
        zero(p + "fc2.weight", (D, FF))
        zero(p + "fc2.bias", (D,))
    head = zero("heads.views.weight", (5, D))
    zero("heads.views.bias", (5,))

    def lane(i, j):
        return 64 + 8 * i + j

    def attn(block, axis):
        p = f"blocks.{block}.attn_{axis}."
        return weights[p + "qkv.weight"], weights[p + "qkv.bias"], weights[p + "proj.weight"]

    def value(a, slot, dst, terms, gain=1.0):
        qkv, _, out = a
        for src, k in terms:
            qkv[2 * D + slot, src] += k
        out[dst, slot] += gain

    def offset_gaussian(a, h, coords, squared, offset, alpha):
        # QK/sqrt(64) gives -alpha*|key-query-offset|^2 up to a
        # query-only constant, which cancels in the softmax.
        qkv, bias, _ = a
        j = h * DH
        for src, delta in zip(coords, offset):
            qkv[j, src] = 16.0 * alpha
            bias[j] = 16.0 * alpha * delta
            qkv[D + j, src] = 1.0
            j += 1
        bias[j] = -8.0 * alpha
        qkv[D + j, squared] = 1.0

    class MLP:
        def __init__(self, block):
            p = f"blocks.{block}."
            self.a = weights[p + "fc1.weight"]
            self.b = weights[p + "fc1.bias"]
            self.c = weights[p + "fc2.weight"]
            self.n = 0

        def gel(self, dst, terms, gain, bias=0.0):
            j = self.n
            self.n += 1
            assert j < FF
            for src, k in terms:
                self.a[j, src] += k
            self.b[j] = bias
            self.c[dst, j] = gain

        def linear(self, dst, terms, gain=1.0):
            # GELU(z) - GELU(-z) is exactly z.
            self.gel(dst, terms, gain)
            self.gel(dst, [(s, -k) for s, k in terms], -gain)

        def mag(self, dst, terms, gain=1.0, sharp=42.0):
            for sign in (1.0, -1.0):
                self.gel(dst, [(s, sign * sharp * k) for s, k in terms], gain / sharp)

        def hinge(self, dst, terms, gain=1.0, sharp=48.0, threshold=0.0):
            self.gel(dst, [(s, sharp * k) for s, k in terms],
                     gain / sharp, -sharp * threshold)

        def masked(self, dst, terms):
            # Centered mixed difference: the leading term is mask*feature.
            # Overwrite the mask with a small product; spatial pooling
            # later restores its scale without amplifying the local residual.
            a, b = 0.54, 0.33
            scale = SMALL * math.sqrt(2.0 * math.pi) / (8.0 * a * b)
            for i in (1.0, -1.0):
                for j in (1.0, -1.0):
                    self.gel(dst, [(dst, i * a)] +
                             [(s, j * b * k) for s, k in terms], i * j * scale)
            self.linear(dst, [(dst, -1.0)])

        def best_pair(self, dst, a, b, gain=1.0):
            self.linear(dst, [(a, 0.5), (b, 0.5)], gain)
            self.mag(dst, [(a, 1.0), (b, -1.0)], 0.5 * gain, 64.0)

    # Patch filter bank: intensity, signed edges, oriented bright ridges,
    # ring-minus-disk, curved ridges, and windowed speckle bands.
    u = (np.arange(16, dtype=np.float64) - 7.5) / 8.0
    yy, xx = np.meshgrid(u, u, indexing="ij")
    rr = xx * xx + yy * yy
    q = math.sqrt(0.5)
    normals = ((1.0, 0.0), (0.0, 1.0), (q, q), (q, -q))

    def filter_row(j, k):
        k = k - k.mean()
        pe[j] = (k / np.maximum(k, 0.0).sum()).ravel()

    pe[0] = 1.0 / 256.0
    for j, (nx, ny) in enumerate(normals):
        n, t = nx * xx + ny * yy, -ny * xx + nx * yy
        filter_row(1 + j, n * np.exp(-1.7 * n * n - 1.0 * t * t))
        filter_row(5 + j, (1.0 - 7.3 * n * n) * np.exp(-3.6 * n * n - 1.1 * t * t))
    filter_row(9, np.exp(-((np.sqrt(rr) - 0.64) / 0.23) ** 2) - np.exp(-rr / 0.14))
    for j, (nx, ny) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
        n, t = nx * xx + ny * yy, -ny * xx + nx * yy
        d = n - 0.60 * t * t + 0.17
        filter_row(10 + j, (1.0 - 11.0 * d * d) * np.exp(-6.0 * d * d - t * t))
    for j, (nx, ny) in enumerate((normals[0], normals[2])):
        z = (4.4 + 0.8 * j) * math.pi * (nx * xx + ny * yy)
        filter_row(14 + 2 * j, np.exp(-1.8 * rr) * np.cos(z))
        filter_row(15 + 2 * j, np.exp(-1.8 * rr) * np.sin(z))

    TT, TT2, GX, GY, GR2 = range(18, 23)
    MEAN, ARC_MEAN, LAG, ARC_LAG, EXP, CENTER = range(23, 29)
    NEAR = tuple(range(29, 33))
    FAR = tuple(range(33, 37))
    NX, NY, FX, FY = range(37, 41)
    IMAGE, OX, OD, TEXT, MOT = range(41, 46)
    EX, EY, VUP, VDOWN, HLEFT, HRIGHT = range(46, 52)
    VLONG, HLONG, RING_SIGNED, LAND = range(52, 56)
    GV, GH, GRING, PV, PH, PR, RING = range(56, 63)

    gy, gx = np.meshgrid(np.arange(14) - 6.5, np.arange(14) - 6.5, indexing="ij")
    gx, gy = gx.ravel(), gy.ravel()
    X, Y = gx / 7.0, (gy + 7.0) / 14.0
    fan = np.clip((0.19 + 1.14 * Y - np.abs(X)) / 0.17, 0.055, 1.0)
    ps[:, GX], ps[:, GY], ps[:, GR2] = gx, gy, gx * gx + gy * gy
    for dst, depth, rx, ry in ((PV, .45, .46, .25), (PH, .49, .49, .23),
                                (PR, .53, .43, .22)):
        ps[:, dst] = np.log(fan) - 0.5 * ((X / rx) ** 2 + ((Y - depth) / ry) ** 2)
    ti = np.arange(T, dtype=np.float32) - 7.5
    pt[:, TT], pt[:, TT2] = ti, ti * ti

    # Block 0: average anatomy over the clip and measure departures from
    # both the mean and an adjacent frame, without wrapping time.
    a = attn(0, "temporal")
    value(a, 0, MEAN, [(0, 1.0)])
    value(a, 1, ARC_MEAN, [(9, 1.0)])
    offset_gaussian(a, 1, (TT,), TT2, (-1.0,), 2.1)
    value(a, DH, LAG, [(0, 1.0)])
    value(a, DH + 1, ARC_LAG, [(9, 1.0)])

    a = attn(0, "spatial")
    offsets = ((-1, 0), (1, 0), (0, -1), (0, 1))
    base = [(0, 0.28), (MEAN, 0.72)]
    for h, (dx, dy) in enumerate(offsets):
        offset_gaussian(a, h, (GX, GY), GR2, (1.30 * dx, 1.30 * dy), 1.50)
        value(a, DH * h, NEAR[h], base)
    offset_gaussian(a, 4, (GX, GY), GR2, (0., 0.), 1.4)
    value(a, 4 * DH, CENTER, base)
    value(a, 5 * DH, EXP, base)

    m = MLP(0)
    im = [(0, 0.24), (MEAN, 0.66), (CENTER, 0.10)]
    m.linear(IMAGE, im)
    m.hinge(IMAGE, im + [(EXP, -0.60)], -0.23, 16.0, 0.28)
    for j in range(4):
        dst = OX if j < 2 else OD
        sign = 1.0 if j % 2 == 0 else -1.0
        m.mag(dst, [(1 + j, 1.0)], sign * 0.51)
        m.mag(dst, [(5 + j, 1.0)], sign * 0.35)
    m.mag(OX, [(NEAR[0], 1.), (NEAR[1], -1.)], 0.24)
    m.mag(OX, [(NEAR[2], 1.), (NEAR[3], -1.)], -0.24)
    for j in range(9, 18):
        m.mag(TEXT, [(j, 1.0)], 0.24 if j == 9 else (0.12 if j < 14 else 0.07))
    for src, ref, k in ((0, MEAN, .47), (0, LAG, .24),
                        (9, ARC_MEAN, .18), (9, ARC_LAG, .11)):
        m.mag(MOT, [(src, 1.), (ref, -1.)], k, 30.0)

    # Block 1: signed enclosure at two distances. The response is limited
    # by the weaker flank, so a dark patch outside the fan is not a lumen.
    value(attn(1, "temporal"), 0, MOT, [(MOT, 0.55)])
    a = attn(1, "spatial")
    for h, (dx, dy) in enumerate(offsets):
        offset_gaussian(a, h, (GX, GY), GR2, (2.50 * dx, 2.50 * dy), 1.06)
        value(a, DH * h, FAR[h], base)
    offset_gaussian(a, 4, (GX, GY), GR2, (0., 0.), 1.15)
    value(a, 4 * DH, OX, [(OX, 0.23)])
    value(a, 4 * DH + 1, OD, [(OD, 0.23)])
    m = MLP(1)
    for dst, mix_dst, l, r, k in (
        (NX, EX, *NEAR[:2], .55), (NY, EY, *NEAR[2:], .55),
        (FX, EX, *FAR[:2], .45), (FY, EY, *FAR[2:], .45),
    ):
        mid = [(l, .5), (r, .5)] + [(s, -v) for s, v in base]
        diff = [(l, 1.), (r, -1.)]
        m.linear(dst, mid)
        m.mag(dst, diff, -.5, 55.0)
        m.linear(mix_dst, mid, k)
        m.mag(mix_dst, diff, -.5 * k, 55.0)
    m.linear(LAND, [(IMAGE, 1.), (TEXT, .18), (MOT, .07)])

    # Block 2: a vertical lumen sustains x enclosure above and below
    # its center; a horizontal lumen sustains y enclosure left and right.
    a = attn(2, "spatial")
    for h, (step, src, dst) in enumerate((
        ((0., -1.55), EX, VUP), ((0., 1.55), EX, VDOWN),
        ((-1.55, 0.), EY, HLEFT), ((1.55, 0.), EY, HRIGHT),
    )):
        offset_gaussian(a, h, (GX, GY), GR2, step, 1.04)
        value(a, DH * h, dst, [(src, 1.)])

    m = MLP(2)
    for dst, center, a0, a1 in ((VLONG, EX, VUP, VDOWN), (HLONG, EY, HLEFT, HRIGHT)):
        m.hinge(dst, [(center, .53), (a0, .235), (a1, .235)], 1., 52.)
        m.mag(dst, [(a0, 1.), (a1, -1.)], -.075, 48.)
    # Tight opposing walls need not imply a ring at the same scale.
    # Combine the weaker axis at each radius, not the best axis at either.
    for sx, sy, k in ((NX, NY, .40), (FX, FY, .60)):
        m.linear(RING_SIGNED, [(sx, .5 * k), (sy, .5 * k)])
        m.mag(RING_SIGNED, [(sx, 1.), (sy, -1.)], -.5 * k, 55.)

    def unit(a):
        a = a * fan
        return a / a.sum()

    def contrast(a, b):
        return unit(a) - unit(b)

    # Four framings, each mirrored. Geometry is specified in image
    # coordinates: X spans [-1,1], and Y is normalized probe depth.
    poses = (
        (1.00, 1.00, 0.000, 0.000, 0.0, 0),
        (0.88, 0.90, 0.023, -.057, -7.0, -1),
        (1.08, 1.02, -.028, .061, 10.0, 1),
        (1.02, 1.10, 0.044, -.012, -16.0, 1),
    )

    def anatomy(c, framing, flip):
        zx, zy, dx, dy, angle, v = poses[framing]
        if c == 4:
            angle = (0., -12., 11., -24.)[framing]
        elif c == 3:
            angle *= .38
        ca, sa = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        x0, y0 = 0.5 * (flip * X - dx), Y - .53 - dy
        x = 2.0 * (ca * x0 + sa * y0) / zx
        y = .53 + (-sa * x0 + ca * y0) / zy

        def coords(e):
            cx, cy, rx, ry, sl = e
            dx1 = x - cx
            return dx1, y - cy - sl * dx1, rx, ry, sl

        def change(e, dx=0., dy=0., sx=1., sy=1.):
            cx, cy, rx, ry, sl = e
            return cx + dx, cy + dy, sx * rx, sy * ry, sl

        def g(e):
            ax, ay, rx, ry, _ = coords(e)
            return np.exp(-.5 * ((ax / rx) ** 2 + (ay / ry) ** 2))

        def lumen(e):
            return g(change(e, sx=.55, sy=.55))

        def ring(e, radius=1., width=.24):
            ax, ay, rx, ry, _ = coords(e)
            r = np.sqrt((ax / rx) ** 2 + (ay / ry) ** 2)
            return np.exp(-.5 * ((r - radius) / width) ** 2)

        def wall(e, opened=False):
            r = ring(e)
            if opened:
                _, ay, _, ry, _ = coords(e)
                r *= 1.0 - .77 * np.clip((ay / ry - .44) / .57, 0., 1.)
            return r

        def cavity(e, opened=False):
            return contrast(wall(e, opened), lumen(e))

        def flanks(e):
            r = e[3]
            return g(change(e, dy=-r, sx=.9, sy=.37)) + g(change(e, dy=r, sx=.9, sy=.37))

        def tube(e):
            return contrast(flanks(e), lumen(e))

        def stripe(e, sep):
            return contrast(g(e), g(change(e, dy=-sep)) + g(change(e, dy=sep)))

        def direction(support, nx, ny):
            a = flip * (2.0 * ca * nx / zx - sa * ny / zy)
            b = 2.0 * sa * nx / zx + ca * ny / zy
            den = a * a + b * b + 1e-12
            m = unit(support)
            return m * (a * a - b * b) / den, m * (2.0 * a * b) / den

        def radial(e, opened=False):
            ax, ay, rx, ry, sl = coords(e)
            n = ay / (ry * ry)
            return direction(wall(e, opened), ax / (rx * rx) - sl * n, n)

        def layer(e):
            return direction(flanks(e), -e[4], 1.)

        def orient(*parts):
            return tuple(sum(k * p[j] for k, p in parts) for j in range(2))

        if c == 0:
            # A2C: a single LV/LA column and mitral plane.
            lv = (.020, .437, .254, .217, .030)
            la = (.032, .746, .214, .129, .023)
            mv = (.023, .639, .145, .033, .045)
            rv = (-.275, .449, .153, .154, -.10)
            ra = (-.278, .725, .150, .118, .00)
            ot = (-.153, .558, .169, .060, -.48)
            core, context = cavity(lv, True), cavity(la)
            mark = stripe(mv, .057)
            ox, od = orient((.80, radial(lv, True)),
                            (.20, direction(g(mv), -mv[4], 1.)))
            shape = unit(lumen(lv))
            extra = .49 * cavity(rv, True) + .36 * cavity(ra) + .15 * tube(ot)
            motion = contrast(g(mv) + .43 * wall(lv, True), lumen(la) + lumen(lv))

        elif c == 1:
            # A3C: retain the apical LV/LA evidence. Test a neighboring
            # outflow lumen and its continuation, with variable takeoff.
            lv = (.109 + .017*v, .434, .228, .217, -.099)
            la = (.151 + .013*v, .744, .192, .127, .047)
            ot = (-.119 + .025*v, .555 + .022*v, .172, .064, -.48 - .080*v)
            ao = (-.257 + .032*v, .667 + .043*v, .121, .074, -.34)
            av = (-.205 + .031*v, .616 + .035*v, .086, .035, .29)
            mv = (.141, .637, .128, .033, .039)
            ridge = (-.012 + .022*v, .689 + .013*v, .050, .084, -.06)
            core, context = cavity(lv, True), cavity(la)
            mark = .73 * tube(ot) + .27 * cavity(ao)
            ox, od = orient((.57, radial(lv, True)), (.36, layer(ot)),
                            (.07, direction(g(ridge), 1., 0.)))
            shape = unit(lumen(lv))
            extra = (.48 * contrast(g(ridge), lumen(la) + lumen(ao))
                     + .30 * stripe(av, .056) + .22 * stripe(mv, .055))
            motion = contrast(g(mv) + g(av) + .35 * flanks(ot), lumen(la) + lumen(ot))

        elif c == 2:
            # A4C: a longitudinal septum and a distinct second chamber pair.
            lv = (.181, .436, .183, .208, .047)
            la = (.194, .750, .163, .124, .00)
            rv = (-.177 - .025*v, .458, .156 + .017*v, .155, -.12)
            ra = (-.205 - .019*v, .732, .163 + .017*v, .123, -.022)
            sept = (.007 - .012*v, .447, .049, .143, .014)
            mv = (.175, .640, .116, .030, .026)
            tv = (-.193, .614, .118, .032, -.061)
            core = .77 * cavity(lv, True) + .23 * cavity(la)
            context = .58 * cavity(rv, True) + .42 * cavity(ra)
            mark = contrast(g(sept), lumen(lv) + lumen(rv))
            ox, od = orient((.55, direction(g(sept), 1., 0.)),
                            (.29, radial(lv, True)), (.16, radial(rv, True)))
            shape = .66 * unit(lumen(lv)) + .34 * unit(lumen(rv))
            extra = .52 * stripe(mv, .054) + .48 * stripe(tv, .054)
            motion = contrast(g(mv) + g(tv) + .4 * g(sept), lumen(la) + lumen(ra))

        elif c == 3:
            # PSAX: radial wall orientations and two independently
            # sampled wall pairs, plus leaflet echoes inside the ring.
            lv = (.020, .526, .339 + .012*v, .170 - .006*v, .023)
            r = ring(lv)
            ax, ay, rx, ry, _ = coords(lv)
            sx, sy = (ax / rx)**4, (ay / ry)**4
            lat = sx / (sx + sy + 1e-12)
            core = contrast(r * lat, lumen(lv))
            context = contrast(r * (1.0 - lat), lumen(lv))
            leaf1 = (.020, .482, .142, .027, .056)
            leaf2 = (.037, .569, .139, .026, -.048)
            gap = (.025, .524, .140, .026, .006)
            distal = (.020, .778, .184, .102, .011)
            leaf = g(leaf1) + .84 * g(leaf2)
            mark = contrast(leaf, g(gap))
            ox, od = radial(lv)
            shape = unit(g(change(lv, sx=.49, sy=.49)))
            extra = .74 * contrast(r, ring(lv, 1.49, .26)) - .26 * cavity(distal)
            motion = contrast(.72 * r + leaf, ring(lv, 1.52, .28))

        else:
            # PLAX: an elongated LV alongside a nearer RV; the Ao and
            # LA are stacked at the end containing the mitral hinge.
            lv = (-.192, .490, .358, .111, -.154)
            ao = (.313, .438 + .020*v, .184, .067, -.055)
            la = (.306, .661, .189, .105, .015)
            rv = (-.152, .295, .246, .059, -.115)
            mv = (.074, .521, .098, .034, -.26)
            part = (.291, .548 + .009*v, .147, .032, -.055)
            core = tube(lv)
            context = .55 * cavity(la) + .45 * tube(ao)
            mark = .51 * stripe(mv, .055) + .49 * stripe(part, .059)
            ox, od = orient((.64, layer(lv)), (.25, layer(ao)),
                            (.11, direction(g(part), -part[4], 1.)))
            shape = unit(lumen(lv))
            extra = .57 * tube(rv) + .43 * tube(change(lv, dx=-.129, dy=.020, sx=.65))
            motion = contrast(g(mv) + .64 * flanks(lv), lumen(la) + lumen(ao))

        return core, context, mark, ox, od, shape, extra, motion

    for c in range(5):
        for p in range(4):
            for side, flip in enumerate((1.0, -1.0)):
                i = 8*c + 2*p + side
                for j, mask in enumerate(anatomy(c, p, flip)):
                    ps[:, lane(i, j)] = mask

    # Blocks 3–4: attach positional weights to local evidence. In
    # parallel, collect broad geometry cues without requiring that any
    # particular template center be correct.
    m3, m4 = MLP(3), MLP(4)
    m3.hinge(RING, [(RING_SIGNED, 1.)], sharp=55.)
    a = attn(4, "spatial")
    qkv, bias, _ = a
    for h, (prior, main, dst, terms) in enumerate((
        (PV, VLONG, GV, [(VLONG, 1.), (HLONG, -.62)]),
        (PH, HLONG, GH, [(HLONG, 1.), (VLONG, -.62)]),
        (PR, RING, GRING, [(RING, 1.), (VLONG, -.13), (HLONG, -.13)]),
    )):
        j = h * DH
        bias[j] = 8.0
        qkv[D + j, prior] = 1.0
        qkv[D + j, main] = 12.0
        value(a, j, dst, terms)

    for i in range(N):
        c = i // 8
        if c == 3:
            form = [(RING, 1.), (VLONG, -.13), (HLONG, -.13)]
        elif c == 4:
            form = [(HLONG, 1.), (VLONG, -.53)]
        else:
            form = [(VLONG, 1.), (HLONG, -.53)]
        evidence = (
            [(IMAGE, 1.)], [(IMAGE, 1.)], [(LAND, 1.)], [(OX, 1.)],
            [(OD, 1.)], form, [(IMAGE, 1.)], [(MOT, 1./1.55)],
        )
        for j, terms in enumerate(evidence):
            (m3 if j < 4 else m4).masked(lane(i, j), terms)

    # Block 5: pool each regional contrast and score joint evidence.
    # The common scale is intensity contrast; offsets do not depend on
    # the held-out class frequencies.
    a = attn(5, "spatial")
    m = MLP(5)
    # Core, context, landmark, orientation, local form, extra, motion.
    mixes = (
        (.34, .30, .15, .18, .17, .00, .09),
        (.31, .25, .20, .17, .15, .12, .09),
        (.29, .29, .18, .19, .13, .07, .09),
        (.25, .25, .11, .18, .16, .10, .08),
        (.28, .27, .15, .17, .16, .14, .08),
    )
    for i in range(N):
        c = i // 8
        p = [lane(i, j) for j in range(8)]
        for j, dst in enumerate(p):
            value(a, 8*i + j, dst, [(dst, 1.)], S / SMALL)
        p0, p1, mark, ox, od, form, extra, out = p
        k0, k1, km, ko, kf, ke, kt = mixes[c]
        if c < 3:
            broad = [(GV, .15), (GH, -.12)]
        elif c == 3:
            broad = [(GRING, .17), (GV, -.055), (GH, -.055)]
        else:
            broad = [(GH, .17), (GV, -.12)]
        m.linear(out, [(p0, k0), (p1, k1), (mark, km), (ox, ko), (od, ko),
                       (form, kf), (extra, ke), (out, kt)] + broad)
        m.hinge(out, [(p0, -1.)], -.10)
        if c == 0:
            # A2C does not gain points from a missing chamber in shadow.
            m.hinge(out, [(extra, 1.), (p1, -.39), (EXP, -.08)], -.24)
            m.hinge(out, [(p0, .43), (p1, -1.)], -.13)
        elif c == 1:
            # Allow an indistinct aortic valve when the adjacent path is
            # present; demand less of this small structure than of the LV.
            m.hinge(out, [(p0, .22), (mark, -.68), (extra, -.32)], -.15)
            m.hinge(out, [(p0, .29), (p1, -1.)], -.11)
        elif c == 2:
            m.hinge(out, [(p0, .34), (p1, -1.)], -.19)
            m.hinge(out, [(p1, .27), (mark, -1.)], -.10)
        elif c == 3:
            m.mag(out, [(p0, 1.), (p1, -1.)], -.16, 54.)
            for axis in (p0, p1):
                m.hinge(out, [(EXP, .16), (axis, -1.)], -.15)
            m.hinge(out, [(EXP, .10), (form, -1.)], -.15)
        else:
            m.hinge(out, [(p0, .36), (p1, -1.)], -.15)
            m.hinge(out, [(p0, .19), (extra, -1.)], -.08)
        for dst in p:
            m.linear(dst, [(dst, -1.)])

    # Blocks 6–7: retain a small phase-visibility term, but do not let
    # the network choose a different framing for each frame.
    a = attn(6, "temporal")
    m = MLP(6)
    for i in range(N):
        avg, fluct, sc = lane(i, 0), lane(i, 1), lane(i, 7)
        value(a, i, avg, [(sc, 1.)])
        m.mag(fluct, [(sc, 1.), (avg, -1.)], sharp=46.0)
    a = attn(7, "temporal")
    for i in range(N):
        value(a, i, lane(i, 2), [(lane(i, 0), 1.), (lane(i, 1), .075)])

    # Blocks 8–11: reduce reflections and framings equally for all views.
    # Blend the best match with support from other plausible placements.
    m8, m9, m10, m11 = (MLP(b) for b in (8, 9, 10, 11))
    for c in range(5):
        start = 8*c
        f = [start + 2*j for j in range(4)]
        for i in f:
            m8.best_pair(lane(i, 3), lane(i, 2), lane(i + 1, 2))
        a0, a1 = lane(start, 4), lane(start + 4, 4)
        m9.best_pair(a0, lane(f[0], 3), lane(f[1], 3))
        m9.best_pair(a1, lane(f[2], 3), lane(f[3], 3))
        best, out = lane(start, 5), lane(start, 6)
        m10.best_pair(best, a0, a1)
        m11.linear(out, [(best, .78), (a0, .07), (a1, .07)] +
                   [(lane(i, 3), .02) for i in f])
        head[c, out] = 14.0

    assert sum(a.size for a in weights.values()) == 28_553_477
    return weights
```

</details>

## Round 5

<details><summary>Prompt</summary>

Results of round 4 (you have 1 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `views`: balanced accuracy 0.337 (chance 0.200), accuracy 0.337
class            recall    clips you assigned to it
A2C               0.300                          53
A3C               0.050                          13
A4C               0.433                          62
PSAX Mitral       0.417                         110
PLAX Standard     0.483                          62
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        18             6            10            22             4
A3C                        20             3            12            20             5
A4C                         4             1            26            24             5
PSAX Mitral                 6             0            10            25            19
PLAX Standard               5             3             4            19            29

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build the specified TimeSformer with hand-written weights.

    A2C and A3C use identical LV, LA, and mitral-plane anchors. They
    compete on added evidence for the outflow tract and aortic root,
    rather than on which template happens to align better with the LV.
    PSAX needs diagonal as well as axial enclosure, so an isolated arc
    or two parallel walls are less likely to count as a ring. PLAX
    retains the long-axis and stacked aorta/LA tests.

    The weights are not fitted. Logits are heuristic scores, not
    calibrated probabilities.
    """
    D, DH, FF, S, T = 384, 64, 1536, 196, 16
    N, SMALL = 40, 1.0 / 128.0
    w = {}

    def zero(key, shape):
        a = np.zeros(shape, dtype=np.float32)
        w[key] = a
        return a

    ps = zero("pos_spatial", (S, D))
    pt = zero("pos_temporal", (T, D))
    pe = zero("patch_embed.weight", (D, 256))
    zero("patch_embed.bias", (D,))
    for b in range(12):
        p = f"blocks.{b}."
        for axis in ("temporal", "spatial"):
            a = p + f"attn_{axis}."
            zero(a + "qkv.weight", (3 * D, D))
            zero(a + "qkv.bias", (3 * D,))
            zero(a + "proj.weight", (D, D))
            zero(a + "proj.bias", (D,))
        zero(p + "fc1.weight", (FF, D))
        zero(p + "fc1.bias", (FF,))
        zero(p + "fc2.weight", (D, FF))
        zero(p + "fc2.bias", (D,))
    head = zero("heads.views.weight", (5, D))
    zero("heads.views.bias", (5,))

    def lane(i, j):
        return 64 + 8 * i + j

    def attn(b, axis):
        p = f"blocks.{b}.attn_{axis}."
        return w[p + "qkv.weight"], w[p + "qkv.bias"], w[p + "proj.weight"]

    def value(a, slot, dst, terms, gain=1.0):
        qkv, _, out = a
        for src, k in terms:
            qkv[2 * D + slot, src] += k
        out[dst, slot] += gain

    def gaussian(a, h, coords, squared, offsets, alpha):
        # Scaled attention logits equal -alpha*|key-query-offset|^2
        # plus a query-only term that cancels in softmax.
        qkv, bias, _ = a
        j = h * DH
        for src, delta in zip(coords, offsets):
            qkv[j, src] = 16.0 * alpha
            bias[j] = 16.0 * alpha * delta
            qkv[D + j, src] = 1.0
            j += 1
        bias[j] = -8.0 * alpha
        qkv[D + j, squared] = 1.0

    class MLP:
        def __init__(self, b):
            p = f"blocks.{b}."
            self.a = w[p + "fc1.weight"]
            self.bias = w[p + "fc1.bias"]
            self.c = w[p + "fc2.weight"]
            self.n = 0

        def gel(self, dst, terms, gain, bias=0.0):
            j = self.n
            self.n += 1
            assert j < FF
            for src, k in terms:
                self.a[j, src] += k
            self.bias[j] = bias
            self.c[dst, j] = gain

        def linear(self, dst, terms, gain=1.0):
            # GELU(z) - GELU(-z) = z.
            self.gel(dst, terms, gain)
            self.gel(dst, [(s, -k) for s, k in terms], -gain)

        def mag(self, dst, terms, gain=1.0, sharp=42.0):
            for sign in (1.0, -1.0):
                self.gel(dst, [(s, sign * sharp * k) for s, k in terms], gain / sharp)

        def hinge(self, dst, terms, gain=1.0, sharp=48.0, threshold=0.0):
            self.gel(dst, [(s, sharp * k) for s, k in terms],
                     gain / sharp, -sharp * threshold)

        def masked(self, dst, terms):
            # Centered GELU mixed difference approximates mask*feature.
            # Store a small product to keep the local residual negligible
            # once the spatial sum is broadcast.
            a, b = 0.54, 0.33
            gain = SMALL * math.sqrt(2.0 * math.pi) / (8.0 * a * b)
            for p in (1.0, -1.0):
                for q in (1.0, -1.0):
                    self.gel(dst, [(dst, p * a)] +
                             [(s, q * b * k) for s, k in terms], p * q * gain)
            self.linear(dst, [(dst, -1.0)])

        def best_pair(self, dst, a, b):
            self.linear(dst, [(a, 0.5), (b, 0.5)])
            self.mag(dst, [(a, 1.0), (b, -1.0)], 0.5, 64.0)

    # Patch filters: mean, signed edges, oriented bright ridges,
    # bright annulus versus dark center, curved ridges, and speckle.
    u = (np.arange(16, dtype=np.float64) - 7.5) / 8.0
    yy, xx = np.meshgrid(u, u, indexing="ij")
    rr = xx * xx + yy * yy
    q = math.sqrt(0.5)
    normals = ((1.0, 0.0), (0.0, 1.0), (q, q), (q, -q))

    def filter_row(j, k):
        k = k - k.mean()
        pe[j] = (k / np.maximum(k, 0.0).sum()).ravel()

    pe[0] = 1.0 / 256.0
    for j, (nx, ny) in enumerate(normals):
        n, t = nx * xx + ny * yy, -ny * xx + nx * yy
        filter_row(1 + j, n * np.exp(-1.7 * n * n - t * t))
        filter_row(5 + j, (1.0 - 7.3 * n * n) * np.exp(-3.6 * n * n - 1.1 * t * t))
    filter_row(9, np.exp(-((np.sqrt(rr) - 0.64) / 0.23) ** 2) - np.exp(-rr / 0.14))
    for j, (nx, ny) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
        n, t = nx * xx + ny * yy, -ny * xx + nx * yy
        d = n - 0.60 * t * t + 0.17
        filter_row(10 + j, (1.0 - 11.0 * d * d) * np.exp(-6.0 * d * d - t * t))
    for j, (nx, ny) in enumerate((normals[0], normals[2])):
        z = (4.4 + 0.8 * j) * math.pi * (nx * xx + ny * yy)
        filter_row(14 + 2 * j, np.exp(-1.8 * rr) * np.cos(z))
        filter_row(15 + 2 * j, np.exp(-1.8 * rr) * np.sin(z))

    TT, TT2, GX, GY, GR2 = range(18, 23)
    MEAN, ARC_MEAN, LAG, ARC_LAG, EXP, CENTER = range(23, 29)
    NEAR = tuple(range(29, 33))
    FAR = tuple(range(33, 37))
    NX, NY, FX, FY = range(37, 41)
    IMAGE, OX, OD, TEXT, MOT = range(41, 46)
    EX, EY, VUP, VDOWN, HLEFT, HRIGHT = range(46, 52)
    VLONG, HLONG, AXIAL, LAND = range(52, 56)
    GV, GH, GRING, PV, PH, PR, RING, DIAG = range(56, 64)

    gy, gx = np.meshgrid(np.arange(14) - 6.5, np.arange(14) - 6.5,
                         indexing="ij")
    gx, gy = gx.ravel(), gy.ravel()
    X, Y = gx / 7.0, (gy + 7.0) / 14.0
    fan = np.clip((0.19 + 1.14 * Y - np.abs(X)) / 0.17, 0.055, 1.0)
    ps[:, GX], ps[:, GY], ps[:, GR2] = gx, gy, gx * gx + gy * gy
    for dst, depth, rx, ry in ((PV, .45, .46, .25), (PH, .49, .49, .23),
                                (PR, .53, .43, .22)):
        ps[:, dst] = np.log(fan) - .5 * ((X / rx) ** 2 + ((Y - depth) / ry) ** 2)
    ti = np.arange(T, dtype=np.float32) - 7.5
    pt[:, TT], pt[:, TT2] = ti, ti * ti

    # Block 0: temporal mean, adjacent-frame comparison, and local
    # gradients. Time offsets do not wrap around at the clip boundary.
    a = attn(0, "temporal")
    value(a, 0, MEAN, [(0, 1.)])
    value(a, 1, ARC_MEAN, [(9, 1.)])
    gaussian(a, 1, (TT,), TT2, (-1.,), 2.1)
    value(a, DH, LAG, [(0, 1.)])
    value(a, DH + 1, ARC_LAG, [(9, 1.)])

    a = attn(0, "spatial")
    offsets = ((-1, 0), (1, 0), (0, -1), (0, 1))
    base = [(0, .28), (MEAN, .72)]
    for h, (dx, dy) in enumerate(offsets):
        gaussian(a, h, (GX, GY), GR2, (1.30 * dx, 1.30 * dy), 1.50)
        value(a, DH * h, NEAR[h], base)
    gaussian(a, 4, (GX, GY), GR2, (0., 0.), 1.40)
    value(a, 4 * DH, CENTER, base)
    value(a, 5 * DH, EXP, base)

    m = MLP(0)
    im = [(0, .24), (MEAN, .66), (CENTER, .10)]
    m.linear(IMAGE, im)
    m.hinge(IMAGE, im + [(EXP, -.60)], -.23, 16., .28)
    for j in range(4):
        dst = OX if j < 2 else OD
        sign = 1. if j % 2 == 0 else -1.
        m.mag(dst, [(1 + j, 1.)], .51 * sign)
        m.mag(dst, [(5 + j, 1.)], .35 * sign)
    m.mag(OX, [(NEAR[0], 1.), (NEAR[1], -1.)], .24)
    m.mag(OX, [(NEAR[2], 1.), (NEAR[3], -1.)], -.24)
    for j in range(9, 18):
        m.mag(TEXT, [(j, 1.)], .24 if j == 9 else (.12 if j < 14 else .07))
    for now, ref, k in ((0, MEAN, .47), (0, LAG, .24),
                        (9, ARC_MEAN, .18), (9, ARC_LAG, .11)):
        m.mag(MOT, [(now, 1.), (ref, -1.)], k, 30.)

    # Block 1: enclosure is the weaker opposing wall minus the center.
    # Black background next to a single bright boundary scores poorly.
    value(attn(1, "temporal"), 0, MOT, [(MOT, .55)])
    a = attn(1, "spatial")
    for h, (dx, dy) in enumerate(offsets):
        gaussian(a, h, (GX, GY), GR2, (2.50 * dx, 2.50 * dy), 1.06)
        value(a, DH * h, FAR[h], base)
    gaussian(a, 4, (GX, GY), GR2, (0., 0.), 1.15)
    value(a, 4 * DH, OX, [(OX, .23)])
    value(a, 4 * DH + 1, OD, [(OD, .23)])
    m = MLP(1)
    for dst, mix_dst, l, r, k in (
        (NX, EX, *NEAR[:2], .55), (NY, EY, *NEAR[2:], .55),
        (FX, EX, *FAR[:2], .45), (FY, EY, *FAR[2:], .45),
    ):
        mid = [(l, .5), (r, .5)] + [(s, -v) for s, v in base]
        diff = [(l, 1.), (r, -1.)]
        m.linear(dst, mid)
        m.mag(dst, diff, -.5, 55.)
        m.linear(mix_dst, mid, k)
        m.mag(mix_dst, diff, -.5 * k, 55.)
    m.linear(LAND, [(IMAGE, 1.), (TEXT, .18), (MOT, .07)])

    # Block 2: long-axis evidence must persist along the lumen.
    a = attn(2, "spatial")
    for h, (step, src, dst) in enumerate((
        ((0., -1.55), EX, VUP), ((0., 1.55), EX, VDOWN),
        ((-1.55, 0.), EY, HLEFT), ((1.55, 0.), EY, HRIGHT),
    )):
        gaussian(a, h, (GX, GY), GR2, step, 1.04)
        value(a, DH * h, dst, [(src, 1.)])
    m = MLP(2)
    for dst, center, a0, a1 in ((VLONG, EX, VUP, VDOWN), (HLONG, EY, HLEFT, HRIGHT)):
        m.hinge(dst, [(center, .53), (a0, .235), (a1, .235)], 1., 52.)
        m.mag(dst, [(a0, 1.), (a1, -1.)], -.075, 48.)
    for sx, sy, k in ((NX, NY, .40), (FX, FY, .60)):
        m.linear(AXIAL, [(sx, .5 * k), (sy, .5 * k)])
        m.mag(AXIAL, [(sx, 1.), (sy, -1.)], -.5 * k, 55.)
    for dst in FAR:
        m.linear(dst, [(dst, -1.)])

    def unit(a):
        a = a * fan
        return a / a.sum()

    def contrast(a, b):
        return unit(a) - unit(b)

    # Size, position, tilt, and outflow variation; each is also mirrored.
    poses = (
        (1.00, 1.00, .000, .000, 0., 0),
        (.88, .90, .023, -.057, -7., -1),
        (1.08, 1.02, -.028, .061, 10., 1),
        (1.02, 1.10, .044, -.012, -16., 1),
    )

    def anatomy(c, framing, flip):
        zx, zy, dx, dy, angle, v = poses[framing]
        if c == 4:
            angle = (0., -12., 11., -24.)[framing]
        elif c == 3:
            angle *= .38
        angle = math.radians(angle)
        ca, sa = math.cos(angle), math.sin(angle)
        x0, y0 = .5 * (flip * X - dx), Y - .53 - dy
        x = 2. * (ca * x0 + sa * y0) / zx
        y = .53 + (-sa * x0 + ca * y0) / zy

        def coords(e):
            cx, cy, rx, ry, sl = e
            ax = x - cx
            return ax, y - cy - sl * ax, rx, ry, sl

        def change(e, dx=0., dy=0., sx=1., sy=1.):
            cx, cy, rx, ry, sl = e
            return cx + dx, cy + dy, sx * rx, sy * ry, sl

        def g(e):
            ax, ay, rx, ry, _ = coords(e)
            return np.exp(-.5 * ((ax / rx) ** 2 + (ay / ry) ** 2))

        def lumen(e):
            return g(change(e, sx=.55, sy=.55))

        def ring(e, radius=1., width=.24):
            ax, ay, rx, ry, _ = coords(e)
            r = np.sqrt((ax / rx) ** 2 + (ay / ry) ** 2)
            return np.exp(-.5 * ((r - radius) / width) ** 2)

        def wall(e, opened=False):
            r = ring(e)
            if opened:
                _, ay, _, ry, _ = coords(e)
                r *= 1. - .77 * np.clip((ay / ry - .44) / .57, 0., 1.)
            return r

        def cavity(e, opened=False):
            return contrast(wall(e, opened), lumen(e))

        def flanks(e):
            r = e[3]
            return g(change(e, dy=-r, sx=.90, sy=.37)) + g(change(e, dy=r, sx=.90, sy=.37))

        def tube(e):
            return contrast(flanks(e), lumen(e))

        def stripe(e, sep):
            return contrast(g(e), g(change(e, dy=-sep)) + g(change(e, dy=sep)))

        def direction(support, nx, ny):
            a = flip * (2. * ca * nx / zx - sa * ny / zy)
            b = 2. * sa * nx / zx + ca * ny / zy
            den = a * a + b * b + 1e-12
            mass = unit(support)
            return mass * (a * a - b * b) / den, mass * (2. * a * b) / den

        def radial(e, opened=False):
            ax, ay, rx, ry, sl = coords(e)
            n = ay / (ry * ry)
            return direction(wall(e, opened), ax / (rx * rx) - sl * n, n)

        def layer(e):
            return direction(flanks(e), -e[4], 1.)

        def orient(*parts):
            return tuple(sum(k * p[j] for k, p in parts) for j in range(2))

        if c < 2:
            # Paired A2C/A3C placements have exactly the same main
            # chamber locations and mitral plane.
            lv = (.060 + .033*v, .435, .246 - .009*v, .217, -.028 - .035*v)
            la = (.079 + .036*v, .746, .206 - .009*v, .128, .030)
            mv = (.063 + .036*v, .639, .139, .033, .045)
            core, context = cavity(lv, True), cavity(la)
            ox, od = orient((.80, radial(lv, True)),
                            (.20, direction(g(mv), -mv[4], 1.)))
            shape = unit(lumen(lv))
            motion = contrast(g(mv) + .43 * wall(lv, True), lumen(la) + lumen(lv))

            if c == 0:
                rv = (-.267, .449, .154, .153, -.10)
                ra = (-.268, .727, .152, .119, .00)
                mark = stripe(mv, .057)
                extra = .57 * cavity(rv, True) + .43 * cavity(ra)
            else:
                ot = (-.119 + .028*v, .552 + .024*v, .174, .064, -.48 - .085*v)
                neck = change(ot, dx=.061, dy=-.031, sx=.70, sy=.94)
                ao = (-.247 + .039*v, .659 + .042*v, .120, .073, -.34 - .055*v)
                av = (-.204 + .034*v, .612 + .038*v, .084, .033, .30)
                div = (-.009 + .027*v, .689 + .017*v, .052, .088, -.06)
                # Dark outflow lumen along two adjacent segments; an
                # independent root/separator sample checks continuation.
                mark = .76 * tube(ot) + .24 * tube(neck)
                extra = (.59 * cavity(ao) + .25 * contrast(g(div), lumen(la) + lumen(ao))
                         + .16 * stripe(av, .055))

        elif c == 2:
            lv = (.181, .436, .183, .208, .047)
            la = (.194, .750, .163, .124, .00)
            rv = (-.177 - .025*v, .458, .156 + .017*v, .155, -.12)
            ra = (-.205 - .019*v, .732, .163 + .017*v, .123, -.022)
            sept = (.007 - .012*v, .447, .049, .143, .014)
            mv = (.175, .640, .116, .030, .026)
            tv = (-.193, .614, .118, .032, -.061)
            core = .77 * cavity(lv, True) + .23 * cavity(la)
            context = .58 * cavity(rv, True) + .42 * cavity(ra)
            mark = contrast(g(sept), lumen(lv) + lumen(rv))
            ox, od = orient((.55, direction(g(sept), 1., 0.)),
                            (.29, radial(lv, True)), (.16, radial(rv, True)))
            shape = .66 * unit(lumen(lv)) + .34 * unit(lumen(rv))
            extra = .52 * stripe(mv, .054) + .48 * stripe(tv, .054)
            motion = contrast(g(mv) + g(tv) + .40 * g(sept), lumen(la) + lumen(ra))

        elif c == 3:
            lv = (.020, .526, .339 + .012*v, .170 - .006*v, .023)
            r = ring(lv)
            ax, ay, rx, ry, _ = coords(lv)
            sx, sy = (ax / rx)**4, (ay / ry)**4
            lat = sx / (sx + sy + 1e-12)
            core = contrast(r * lat, lumen(lv))
            context = contrast(r * (1. - lat), lumen(lv))
            leaf1 = (.020, .482, .142, .027, .056)
            leaf2 = (.037, .569, .139, .026, -.048)
            gap = (.025, .524, .140, .026, .006)
            distal = (.020, .778, .184, .102, .011)
            leaf = g(leaf1) + .84 * g(leaf2)
            mark = contrast(leaf, g(gap))
            ox, od = radial(lv)
            shape = unit(g(change(lv, sx=.49, sy=.49)))
            extra = .69 * contrast(r, ring(lv, 1.49, .26)) - .31 * cavity(distal)
            motion = contrast(.72 * r + leaf, ring(lv, 1.52, .28))

        else:
            lv = (-.192, .490, .358, .111, -.154)
            ao = (.313, .438 + .020*v, .184, .067, -.055)
            la = (.306, .661, .189, .105, .015)
            rv = (-.152, .295, .246, .059, -.115)
            mv = (.074, .521, .098, .034, -.26)
            part = (.291, .548 + .009*v, .147, .032, -.055)
            core = tube(lv)
            context = .55 * cavity(la) + .45 * tube(ao)
            mark = .51 * stripe(mv, .055) + .49 * stripe(part, .059)
            ox, od = orient((.64, layer(lv)), (.25, layer(ao)),
                            (.11, direction(g(part), -part[4], 1.)))
            shape = unit(lumen(lv))
            extra = .57 * tube(rv) + .43 * tube(change(lv, dx=-.129, dy=.020, sx=.65))
            motion = contrast(g(mv) + .64 * flanks(lv), lumen(la) + lumen(ao))

        return core, context, mark, ox, od, shape, extra, motion

    for c in range(5):
        for p in range(4):
            for side, flip in enumerate((1., -1.)):
                i = 8 * c + 2 * p + side
                for j, mask in enumerate(anatomy(c, p, flip)):
                    ps[:, lane(i, j)] = mask

    # Block 3: sample the two diagonal wall pairs. Their signed score
    # is used alongside, rather than in place of, the axial closure.
    a = attn(3, "spatial")
    for h, (dx, dy) in enumerate(((-1.58, -1.58), (1.58, 1.58),
                                  (-1.58, 1.58), (1.58, -1.58))):
        gaussian(a, h, (GX, GY), GR2, (dx, dy), 1.06)
        value(a, DH * h, FAR[h], base)
    m3, m4 = MLP(3), MLP(4)
    m3.hinge(RING, [(AXIAL, 1.)], sharp=55.)
    m3.linear(DIAG, [(dst, .25) for dst in FAR] + [(s, -k) for s, k in base])
    for l, r in (FAR[:2], FAR[2:]):
        m3.mag(DIAG, [(l, 1.), (r, -1.)], -.25, 55.)

    # Block 4: broad shape cues use soft position priors rather than
    # choosing one template center. Local cues still enter each template.
    a = attn(4, "spatial")
    qkv, bias, _ = a
    ring_form = [(RING, .78), (DIAG, .22), (VLONG, -.13), (HLONG, -.13)]
    for h, (prior, terms, dst) in enumerate((
        (PV, [(VLONG, 1.), (HLONG, -.62)], GV),
        (PH, [(HLONG, 1.), (VLONG, -.62)], GH),
        (PR, ring_form, GRING),
    )):
        j = h * DH
        bias[j] = 8.
        qkv[D + j, prior] = 1.
        for src, k in terms:
            qkv[D + j, src] = 12. * k
        value(a, j, dst, terms)

    for i in range(N):
        c = i // 8
        if c == 3:
            form = ring_form
        elif c == 4:
            form = [(HLONG, 1.), (VLONG, -.53)]
        else:
            form = [(VLONG, 1.), (HLONG, -.53)]
        evidence = (
            [(IMAGE, 1.)], [(IMAGE, 1.)], [(LAND, 1.)], [(OX, 1.)],
            [(OD, 1.)], form, [(IMAGE, 1.)], [(MOT, 1. / 1.55)],
        )
        for j, terms in enumerate(evidence):
            (m3 if j < 4 else m4).masked(lane(i, j), terms)

    # Block 5: broadcast regional sums and evaluate view-specific evidence.
    a = attn(5, "spatial")
    m = MLP(5)
    mixes = (
        (.29, .29, .18, .19, .13, .07, .09),  # A4C
        (.25, .25, .11, .18, .17, .10, .08),  # PSAX
        (.28, .27, .15, .17, .16, .14, .08),  # PLAX
    )
    for i in range(N):
        c = i // 8
        p = [lane(i, j) for j in range(8)]
        for j, dst in enumerate(p):
            value(a, 8 * i + j, dst, [(dst, 1.)], S / SMALL)
        p0, p1, mark, ox, od, form, extra, out = p

        if c < 2:
            # Identical common score: the two hypotheses face the same
            # penalties for a weak apical column or a competing RV/RA.
            a2, a3 = i % 8, 8 + i % 8
            mitral = lane(a2, 2)
            right_pair = lane(a2, 6)
            tract, root = lane(a3, 2), lane(a3, 6)
            branch = [(tract, .64), (root, .36)]
            m.linear(out, [(p0, .34), (p1, .30), (mitral, .15),
                           (ox, .18), (od, .18), (form, .17), (out, .09),
                           (GV, .15), (GH, -.12)])
            m.hinge(out, [(right_pair, 1.), (p1, -.39), (EXP, -.08)], -.22)
            m.hinge(out, [(p0, .43), (p1, -1.)], -.13)
            if c == 0:
                m.hinge(out, branch + [(EXP, -.085)], -.12)
            else:
                # Compete on evidence in the neighboring branch, not
                # on the much brighter LV wall. Scale the contrast floor
                # by clip exposure; a blank clip gets no class offset.
                m.linear(out, branch + [(EXP, -.057)], .39)
                m.mag(out, [(tract, 1.), (root, -1.)], -.075, 52.)

        else:
            k0, k1, km, ko, kf, ke, kt = mixes[c - 2]
            if c == 2:
                broad = [(GV, .15), (GH, -.12)]
            elif c == 3:
                broad = [(GRING, .17), (GV, -.065), (GH, -.065)]
            else:
                broad = [(GH, .17), (GV, -.12)]
            m.linear(out, [(p0, k0), (p1, k1), (mark, km), (ox, ko), (od, ko),
                           (form, kf), (extra, ke), (out, kt)] + broad)
            if c == 2:
                m.hinge(out, [(p0, .34), (p1, -1.)], -.19)
                m.hinge(out, [(p1, .27), (mark, -1.)], -.10)
            elif c == 3:
                m.mag(out, [(p0, 1.), (p1, -1.)], -.17, 54.)
                for axis in (p0, p1):
                    m.hinge(out, [(EXP, .17), (axis, -1.)], -.17)
                # Closure must be visible relative to exposure. This
                # discounts apparent rings built from weak partial arcs.
                m.hinge(out, [(EXP, .18), (form, -1.)], -.21)
                m.linear(out, [(EXP, -.034)])
            else:
                m.hinge(out, [(p0, .36), (p1, -1.)], -.15)
                m.hinge(out, [(p0, .19), (extra, -1.)], -.08)
        m.hinge(out, [(p0, -1.)], -.10)
        for dst in p:
            m.linear(dst, [(dst, -1.)])

    # Blocks 6–7: average each fixed placement over time. Frame-to-frame
    # deviations contribute only a small visibility bonus, not a phase label.
    a = attn(6, "temporal")
    m = MLP(6)
    for i in range(N):
        avg, fluct, sc = lane(i, 0), lane(i, 1), lane(i, 7)
        value(a, i, avg, [(sc, 1.)])
        m.mag(fluct, [(sc, 1.), (avg, -1.)], sharp=46.)
    a = attn(7, "temporal")
    for i in range(N):
        value(a, i, lane(i, 2), [(lane(i, 0), 1.), (lane(i, 1), .075)])

    # Blocks 8–11: equal framing search and equal readout scale.
    m8, m9, m10, m11 = (MLP(b) for b in (8, 9, 10, 11))
    for c in range(5):
        start = 8 * c
        f = [start + 2 * j for j in range(4)]
        for i in f:
            m8.best_pair(lane(i, 3), lane(i, 2), lane(i + 1, 2))
        left, right = lane(start, 4), lane(start + 4, 4)
        m9.best_pair(left, lane(f[0], 3), lane(f[1], 3))
        m9.best_pair(right, lane(f[2], 3), lane(f[3], 3))
        best, out = lane(start, 5), lane(start, 6)
        m10.best_pair(best, left, right)
        m11.linear(out, [(best, .78), (left, .07), (right, .07)] +
                   [(lane(i, 3), .02) for i in f])
        head[c, out] = 14.

    assert sum(a.size for a in w.values()) == 28_553_477
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.387 (chance 0.200), accuracy 0.387
class            recall    clips you assigned to it
A2C               0.450                          59
A3C               0.150                          42
A4C               0.533                          72
PSAX Mitral       0.283                          58
PLAX Standard     0.517                          69
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        27             8            13             9             3
A3C                        18             9            13            11             9
A4C                         6             8            32            11             3
PSAX Mitral                 3             8             9            17            23
PLAX Standard               5             9             5            10            31
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build the specified TimeSformer with hand-written weights.

    A2C and A3C use identical LV, LA, and mitral-plane anchors. They
    compete on added evidence for the outflow tract and aortic root,
    rather than on which template happens to align better with the LV.
    PSAX needs diagonal as well as axial enclosure, so an isolated arc
    or two parallel walls are less likely to count as a ring. PLAX
    retains the long-axis and stacked aorta/LA tests.

    The weights are not fitted. Logits are heuristic scores, not
    calibrated probabilities.
    """
    D, DH, FF, S, T = 384, 64, 1536, 196, 16
    N, SMALL = 40, 1.0 / 128.0
    w = {}

    def zero(key, shape):
        a = np.zeros(shape, dtype=np.float32)
        w[key] = a
        return a

    ps = zero("pos_spatial", (S, D))
    pt = zero("pos_temporal", (T, D))
    pe = zero("patch_embed.weight", (D, 256))
    zero("patch_embed.bias", (D,))
    for b in range(12):
        p = f"blocks.{b}."
        for axis in ("temporal", "spatial"):
            a = p + f"attn_{axis}."
            zero(a + "qkv.weight", (3 * D, D))
            zero(a + "qkv.bias", (3 * D,))
            zero(a + "proj.weight", (D, D))
            zero(a + "proj.bias", (D,))
        zero(p + "fc1.weight", (FF, D))
        zero(p + "fc1.bias", (FF,))
        zero(p + "fc2.weight", (D, FF))
        zero(p + "fc2.bias", (D,))
    head = zero("heads.views.weight", (5, D))
    zero("heads.views.bias", (5,))

    def lane(i, j):
        return 64 + 8 * i + j

    def attn(b, axis):
        p = f"blocks.{b}.attn_{axis}."
        return w[p + "qkv.weight"], w[p + "qkv.bias"], w[p + "proj.weight"]

    def value(a, slot, dst, terms, gain=1.0):
        qkv, _, out = a
        for src, k in terms:
            qkv[2 * D + slot, src] += k
        out[dst, slot] += gain

    def gaussian(a, h, coords, squared, offsets, alpha):
        # Scaled attention logits equal -alpha*|key-query-offset|^2
        # plus a query-only term that cancels in softmax.
        qkv, bias, _ = a
        j = h * DH
        for src, delta in zip(coords, offsets):
            qkv[j, src] = 16.0 * alpha
            bias[j] = 16.0 * alpha * delta
            qkv[D + j, src] = 1.0
            j += 1
        bias[j] = -8.0 * alpha
        qkv[D + j, squared] = 1.0

    class MLP:
        def __init__(self, b):
            p = f"blocks.{b}."
            self.a = w[p + "fc1.weight"]
            self.bias = w[p + "fc1.bias"]
            self.c = w[p + "fc2.weight"]
            self.n = 0

        def gel(self, dst, terms, gain, bias=0.0):
            j = self.n
            self.n += 1
            assert j < FF
            for src, k in terms:
                self.a[j, src] += k
            self.bias[j] = bias
            self.c[dst, j] = gain

        def linear(self, dst, terms, gain=1.0):
            # GELU(z) - GELU(-z) = z.
            self.gel(dst, terms, gain)
            self.gel(dst, [(s, -k) for s, k in terms], -gain)

        def mag(self, dst, terms, gain=1.0, sharp=42.0):
            for sign in (1.0, -1.0):
                self.gel(dst, [(s, sign * sharp * k) for s, k in terms], gain / sharp)

        def hinge(self, dst, terms, gain=1.0, sharp=48.0, threshold=0.0):
            self.gel(dst, [(s, sharp * k) for s, k in terms],
                     gain / sharp, -sharp * threshold)

        def masked(self, dst, terms):
            # Centered GELU mixed difference approximates mask*feature.
            # Store a small product to keep the local residual negligible
            # once the spatial sum is broadcast.
            a, b = 0.54, 0.33
            gain = SMALL * math.sqrt(2.0 * math.pi) / (8.0 * a * b)
            for p in (1.0, -1.0):
                for q in (1.0, -1.0):
                    self.gel(dst, [(dst, p * a)] +
                             [(s, q * b * k) for s, k in terms], p * q * gain)
            self.linear(dst, [(dst, -1.0)])

        def best_pair(self, dst, a, b):
            self.linear(dst, [(a, 0.5), (b, 0.5)])
            self.mag(dst, [(a, 1.0), (b, -1.0)], 0.5, 64.0)

    # Patch filters: mean, signed edges, oriented bright ridges,
    # bright annulus versus dark center, curved ridges, and speckle.
    u = (np.arange(16, dtype=np.float64) - 7.5) / 8.0
    yy, xx = np.meshgrid(u, u, indexing="ij")
    rr = xx * xx + yy * yy
    q = math.sqrt(0.5)
    normals = ((1.0, 0.0), (0.0, 1.0), (q, q), (q, -q))

    def filter_row(j, k):
        k = k - k.mean()
        pe[j] = (k / np.maximum(k, 0.0).sum()).ravel()

    pe[0] = 1.0 / 256.0
    for j, (nx, ny) in enumerate(normals):
        n, t = nx * xx + ny * yy, -ny * xx + nx * yy
        filter_row(1 + j, n * np.exp(-1.7 * n * n - t * t))
        filter_row(5 + j, (1.0 - 7.3 * n * n) * np.exp(-3.6 * n * n - 1.1 * t * t))
    filter_row(9, np.exp(-((np.sqrt(rr) - 0.64) / 0.23) ** 2) - np.exp(-rr / 0.14))
    for j, (nx, ny) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
        n, t = nx * xx + ny * yy, -ny * xx + nx * yy
        d = n - 0.60 * t * t + 0.17
        filter_row(10 + j, (1.0 - 11.0 * d * d) * np.exp(-6.0 * d * d - t * t))
    for j, (nx, ny) in enumerate((normals[0], normals[2])):
        z = (4.4 + 0.8 * j) * math.pi * (nx * xx + ny * yy)
        filter_row(14 + 2 * j, np.exp(-1.8 * rr) * np.cos(z))
        filter_row(15 + 2 * j, np.exp(-1.8 * rr) * np.sin(z))

    TT, TT2, GX, GY, GR2 = range(18, 23)
    MEAN, ARC_MEAN, LAG, ARC_LAG, EXP, CENTER = range(23, 29)
    NEAR = tuple(range(29, 33))
    FAR = tuple(range(33, 37))
    NX, NY, FX, FY = range(37, 41)
    IMAGE, OX, OD, TEXT, MOT = range(41, 46)
    EX, EY, VUP, VDOWN, HLEFT, HRIGHT = range(46, 52)
    VLONG, HLONG, AXIAL, LAND = range(52, 56)
    GV, GH, GRING, PV, PH, PR, RING, DIAG = range(56, 64)

    gy, gx = np.meshgrid(np.arange(14) - 6.5, np.arange(14) - 6.5,
                         indexing="ij")
    gx, gy = gx.ravel(), gy.ravel()
    X, Y = gx / 7.0, (gy + 7.0) / 14.0
    fan = np.clip((0.19 + 1.14 * Y - np.abs(X)) / 0.17, 0.055, 1.0)
    ps[:, GX], ps[:, GY], ps[:, GR2] = gx, gy, gx * gx + gy * gy
    for dst, depth, rx, ry in ((PV, .45, .46, .25), (PH, .49, .49, .23),
                                (PR, .53, .43, .22)):
        ps[:, dst] = np.log(fan) - .5 * ((X / rx) ** 2 + ((Y - depth) / ry) ** 2)
    ti = np.arange(T, dtype=np.float32) - 7.5
    pt[:, TT], pt[:, TT2] = ti, ti * ti

    # Block 0: temporal mean, adjacent-frame comparison, and local
    # gradients. Time offsets do not wrap around at the clip boundary.
    a = attn(0, "temporal")
    value(a, 0, MEAN, [(0, 1.)])
    value(a, 1, ARC_MEAN, [(9, 1.)])
    gaussian(a, 1, (TT,), TT2, (-1.,), 2.1)
    value(a, DH, LAG, [(0, 1.)])
    value(a, DH + 1, ARC_LAG, [(9, 1.)])

    a = attn(0, "spatial")
    offsets = ((-1, 0), (1, 0), (0, -1), (0, 1))
    base = [(0, .28), (MEAN, .72)]
    for h, (dx, dy) in enumerate(offsets):
        gaussian(a, h, (GX, GY), GR2, (1.30 * dx, 1.30 * dy), 1.50)
        value(a, DH * h, NEAR[h], base)
    gaussian(a, 4, (GX, GY), GR2, (0., 0.), 1.40)
    value(a, 4 * DH, CENTER, base)
    value(a, 5 * DH, EXP, base)

    m = MLP(0)
    im = [(0, .24), (MEAN, .66), (CENTER, .10)]
    m.linear(IMAGE, im)
    m.hinge(IMAGE, im + [(EXP, -.60)], -.23, 16., .28)
    for j in range(4):
        dst = OX if j < 2 else OD
        sign = 1. if j % 2 == 0 else -1.
        m.mag(dst, [(1 + j, 1.)], .51 * sign)
        m.mag(dst, [(5 + j, 1.)], .35 * sign)
    m.mag(OX, [(NEAR[0], 1.), (NEAR[1], -1.)], .24)
    m.mag(OX, [(NEAR[2], 1.), (NEAR[3], -1.)], -.24)
    for j in range(9, 18):
        m.mag(TEXT, [(j, 1.)], .24 if j == 9 else (.12 if j < 14 else .07))
    for now, ref, k in ((0, MEAN, .47), (0, LAG, .24),
                        (9, ARC_MEAN, .18), (9, ARC_LAG, .11)):
        m.mag(MOT, [(now, 1.), (ref, -1.)], k, 30.)

    # Block 1: enclosure is the weaker opposing wall minus the center.
    # Black background next to a single bright boundary scores poorly.
    value(attn(1, "temporal"), 0, MOT, [(MOT, .55)])
    a = attn(1, "spatial")
    for h, (dx, dy) in enumerate(offsets):
        gaussian(a, h, (GX, GY), GR2, (2.50 * dx, 2.50 * dy), 1.06)
        value(a, DH * h, FAR[h], base)
    gaussian(a, 4, (GX, GY), GR2, (0., 0.), 1.15)
    value(a, 4 * DH, OX, [(OX, .23)])
    value(a, 4 * DH + 1, OD, [(OD, .23)])
    m = MLP(1)
    for dst, mix_dst, l, r, k in (
        (NX, EX, *NEAR[:2], .55), (NY, EY, *NEAR[2:], .55),
        (FX, EX, *FAR[:2], .45), (FY, EY, *FAR[2:], .45),
    ):
        mid = [(l, .5), (r, .5)] + [(s, -v) for s, v in base]
        diff = [(l, 1.), (r, -1.)]
        m.linear(dst, mid)
        m.mag(dst, diff, -.5, 55.)
        m.linear(mix_dst, mid, k)
        m.mag(mix_dst, diff, -.5 * k, 55.)
    m.linear(LAND, [(IMAGE, 1.), (TEXT, .18), (MOT, .07)])

    # Block 2: long-axis evidence must persist along the lumen.
    a = attn(2, "spatial")
    for h, (step, src, dst) in enumerate((
        ((0., -1.55), EX, VUP), ((0., 1.55), EX, VDOWN),
        ((-1.55, 0.), EY, HLEFT), ((1.55, 0.), EY, HRIGHT),
    )):
        gaussian(a, h, (GX, GY), GR2, step, 1.04)
        value(a, DH * h, dst, [(src, 1.)])
    m = MLP(2)
    for dst, center, a0, a1 in ((VLONG, EX, VUP, VDOWN), (HLONG, EY, HLEFT, HRIGHT)):
        m.hinge(dst, [(center, .53), (a0, .235), (a1, .235)], 1., 52.)
        m.mag(dst, [(a0, 1.), (a1, -1.)], -.075, 48.)
    for sx, sy, k in ((NX, NY, .40), (FX, FY, .60)):
        m.linear(AXIAL, [(sx, .5 * k), (sy, .5 * k)])
        m.mag(AXIAL, [(sx, 1.), (sy, -1.)], -.5 * k, 55.)
    for dst in FAR:
        m.linear(dst, [(dst, -1.)])

    def unit(a):
        a = a * fan
        return a / a.sum()

    def contrast(a, b):
        return unit(a) - unit(b)

    # Size, position, tilt, and outflow variation; each is also mirrored.
    poses = (
        (1.00, 1.00, .000, .000, 0., 0),
        (.88, .90, .023, -.057, -7., -1),
        (1.08, 1.02, -.028, .061, 10., 1),
        (1.02, 1.10, .044, -.012, -16., 1),
    )

    def anatomy(c, framing, flip):
        zx, zy, dx, dy, angle, v = poses[framing]
        if c == 4:
            angle = (0., -12., 11., -24.)[framing]
        elif c == 3:
            angle *= .38
        angle = math.radians(angle)
        ca, sa = math.cos(angle), math.sin(angle)
        x0, y0 = .5 * (flip * X - dx), Y - .53 - dy
        x = 2. * (ca * x0 + sa * y0) / zx
        y = .53 + (-sa * x0 + ca * y0) / zy

        def coords(e):
            cx, cy, rx, ry, sl = e
            ax = x - cx
            return ax, y - cy - sl * ax, rx, ry, sl

        def change(e, dx=0., dy=0., sx=1., sy=1.):
            cx, cy, rx, ry, sl = e
            return cx + dx, cy + dy, sx * rx, sy * ry, sl

        def g(e):
            ax, ay, rx, ry, _ = coords(e)
            return np.exp(-.5 * ((ax / rx) ** 2 + (ay / ry) ** 2))

        def lumen(e):
            return g(change(e, sx=.55, sy=.55))

        def ring(e, radius=1., width=.24):
            ax, ay, rx, ry, _ = coords(e)
            r = np.sqrt((ax / rx) ** 2 + (ay / ry) ** 2)
            return np.exp(-.5 * ((r - radius) / width) ** 2)

        def wall(e, opened=False):
            r = ring(e)
            if opened:
                _, ay, _, ry, _ = coords(e)
                r *= 1. - .77 * np.clip((ay / ry - .44) / .57, 0., 1.)
            return r

        def cavity(e, opened=False):
            return contrast(wall(e, opened), lumen(e))

        def flanks(e):
            r = e[3]
            return g(change(e, dy=-r, sx=.90, sy=.37)) + g(change(e, dy=r, sx=.90, sy=.37))

        def tube(e):
            return contrast(flanks(e), lumen(e))

        def stripe(e, sep):
            return contrast(g(e), g(change(e, dy=-sep)) + g(change(e, dy=sep)))

        def direction(support, nx, ny):
            a = flip * (2. * ca * nx / zx - sa * ny / zy)
            b = 2. * sa * nx / zx + ca * ny / zy
            den = a * a + b * b + 1e-12
            mass = unit(support)
            return mass * (a * a - b * b) / den, mass * (2. * a * b) / den

        def radial(e, opened=False):
            ax, ay, rx, ry, sl = coords(e)
            n = ay / (ry * ry)
            return direction(wall(e, opened), ax / (rx * rx) - sl * n, n)

        def layer(e):
            return direction(flanks(e), -e[4], 1.)

        def orient(*parts):
            return tuple(sum(k * p[j] for k, p in parts) for j in range(2))

        if c < 2:
            # Paired A2C/A3C placements have exactly the same main
            # chamber locations and mitral plane.
            lv = (.060 + .033*v, .435, .246 - .009*v, .217, -.028 - .035*v)
            la = (.079 + .036*v, .746, .206 - .009*v, .128, .030)
            mv = (.063 + .036*v, .639, .139, .033, .045)
            core, context = cavity(lv, True), cavity(la)
            ox, od = orient((.80, radial(lv, True)),
                            (.20, direction(g(mv), -mv[4], 1.)))
            shape = unit(lumen(lv))
            motion = contrast(g(mv) + .43 * wall(lv, True), lumen(la) + lumen(lv))

            if c == 0:
                rv = (-.267, .449, .154, .153, -.10)
                ra = (-.268, .727, .152, .119, .00)
                mark = stripe(mv, .057)
                extra = .57 * cavity(rv, True) + .43 * cavity(ra)
            else:
                ot = (-.119 + .028*v, .552 + .024*v, .174, .064, -.48 - .085*v)
                neck = change(ot, dx=.061, dy=-.031, sx=.70, sy=.94)
                ao = (-.247 + .039*v, .659 + .042*v, .120, .073, -.34 - .055*v)
                av = (-.204 + .034*v, .612 + .038*v, .084, .033, .30)
                div = (-.009 + .027*v, .689 + .017*v, .052, .088, -.06)
                # Dark outflow lumen along two adjacent segments; an
                # independent root/separator sample checks continuation.
                mark = .76 * tube(ot) + .24 * tube(neck)
                extra = (.59 * cavity(ao) + .25 * contrast(g(div), lumen(la) + lumen(ao))
                         + .16 * stripe(av, .055))

        elif c == 2:
            lv = (.181, .436, .183, .208, .047)
            la = (.194, .750, .163, .124, .00)
            rv = (-.177 - .025*v, .458, .156 + .017*v, .155, -.12)
            ra = (-.205 - .019*v, .732, .163 + .017*v, .123, -.022)
            sept = (.007 - .012*v, .447, .049, .143, .014)
            mv = (.175, .640, .116, .030, .026)
            tv = (-.193, .614, .118, .032, -.061)
            core = .77 * cavity(lv, True) + .23 * cavity(la)
            context = .58 * cavity(rv, True) + .42 * cavity(ra)
            mark = contrast(g(sept), lumen(lv) + lumen(rv))
            ox, od = orient((.55, direction(g(sept), 1., 0.)),
                            (.29, radial(lv, True)), (.16, radial(rv, True)))
            shape = .66 * unit(lumen(lv)) + .34 * unit(lumen(rv))
            extra = .52 * stripe(mv, .054) + .48 * stripe(tv, .054)
            motion = contrast(g(mv) + g(tv) + .40 * g(sept), lumen(la) + lumen(ra))

        elif c == 3:
            lv = (.020, .526, .339 + .012*v, .170 - .006*v, .023)
            r = ring(lv)
            ax, ay, rx, ry, _ = coords(lv)
            sx, sy = (ax / rx)**4, (ay / ry)**4
            lat = sx / (sx + sy + 1e-12)
            core = contrast(r * lat, lumen(lv))
            context = contrast(r * (1. - lat), lumen(lv))
            leaf1 = (.020, .482, .142, .027, .056)
            leaf2 = (.037, .569, .139, .026, -.048)
            gap = (.025, .524, .140, .026, .006)
            distal = (.020, .778, .184, .102, .011)
            leaf = g(leaf1) + .84 * g(leaf2)
            mark = contrast(leaf, g(gap))
            ox, od = radial(lv)
            shape = unit(g(change(lv, sx=.49, sy=.49)))
            extra = .69 * contrast(r, ring(lv, 1.49, .26)) - .31 * cavity(distal)
            motion = contrast(.72 * r + leaf, ring(lv, 1.52, .28))

        else:
            lv = (-.192, .490, .358, .111, -.154)
            ao = (.313, .438 + .020*v, .184, .067, -.055)
            la = (.306, .661, .189, .105, .015)
            rv = (-.152, .295, .246, .059, -.115)
            mv = (.074, .521, .098, .034, -.26)
            part = (.291, .548 + .009*v, .147, .032, -.055)
            core = tube(lv)
            context = .55 * cavity(la) + .45 * tube(ao)
            mark = .51 * stripe(mv, .055) + .49 * stripe(part, .059)
            ox, od = orient((.64, layer(lv)), (.25, layer(ao)),
                            (.11, direction(g(part), -part[4], 1.)))
            shape = unit(lumen(lv))
            extra = .57 * tube(rv) + .43 * tube(change(lv, dx=-.129, dy=.020, sx=.65))
            motion = contrast(g(mv) + .64 * flanks(lv), lumen(la) + lumen(ao))

        return core, context, mark, ox, od, shape, extra, motion

    for c in range(5):
        for p in range(4):
            for side, flip in enumerate((1., -1.)):
                i = 8 * c + 2 * p + side
                for j, mask in enumerate(anatomy(c, p, flip)):
                    ps[:, lane(i, j)] = mask

    # Block 3: sample the two diagonal wall pairs. Their signed score
    # is used alongside, rather than in place of, the axial closure.
    a = attn(3, "spatial")
    for h, (dx, dy) in enumerate(((-1.58, -1.58), (1.58, 1.58),
                                  (-1.58, 1.58), (1.58, -1.58))):
        gaussian(a, h, (GX, GY), GR2, (dx, dy), 1.06)
        value(a, DH * h, FAR[h], base)
    m3, m4 = MLP(3), MLP(4)
    m3.hinge(RING, [(AXIAL, 1.)], sharp=55.)
    m3.linear(DIAG, [(dst, .25) for dst in FAR] + [(s, -k) for s, k in base])
    for l, r in (FAR[:2], FAR[2:]):
        m3.mag(DIAG, [(l, 1.), (r, -1.)], -.25, 55.)

    # Block 4: broad shape cues use soft position priors rather than
    # choosing one template center. Local cues still enter each template.
    a = attn(4, "spatial")
    qkv, bias, _ = a
    ring_form = [(RING, .78), (DIAG, .22), (VLONG, -.13), (HLONG, -.13)]
    for h, (prior, terms, dst) in enumerate((
        (PV, [(VLONG, 1.), (HLONG, -.62)], GV),
        (PH, [(HLONG, 1.), (VLONG, -.62)], GH),
        (PR, ring_form, GRING),
    )):
        j = h * DH
        bias[j] = 8.
        qkv[D + j, prior] = 1.
        for src, k in terms:
            qkv[D + j, src] = 12. * k
        value(a, j, dst, terms)

    for i in range(N):
        c = i // 8
        if c == 3:
            form = ring_form
        elif c == 4:
            form = [(HLONG, 1.), (VLONG, -.53)]
        else:
            form = [(VLONG, 1.), (HLONG, -.53)]
        evidence = (
            [(IMAGE, 1.)], [(IMAGE, 1.)], [(LAND, 1.)], [(OX, 1.)],
            [(OD, 1.)], form, [(IMAGE, 1.)], [(MOT, 1. / 1.55)],
        )
        for j, terms in enumerate(evidence):
            (m3 if j < 4 else m4).masked(lane(i, j), terms)

    # Block 5: broadcast regional sums and evaluate view-specific evidence.
    a = attn(5, "spatial")
    m = MLP(5)
    mixes = (
        (.29, .29, .18, .19, .13, .07, .09),  # A4C
        (.25, .25, .11, .18, .17, .10, .08),  # PSAX
        (.28, .27, .15, .17, .16, .14, .08),  # PLAX
    )
    for i in range(N):
        c = i // 8
        p = [lane(i, j) for j in range(8)]
        for j, dst in enumerate(p):
            value(a, 8 * i + j, dst, [(dst, 1.)], S / SMALL)
        p0, p1, mark, ox, od, form, extra, out = p

        if c < 2:
            # Identical common score: the two hypotheses face the same
            # penalties for a weak apical column or a competing RV/RA.
            a2, a3 = i % 8, 8 + i % 8
            mitral = lane(a2, 2)
            right_pair = lane(a2, 6)
            tract, root = lane(a3, 2), lane(a3, 6)
            branch = [(tract, .64), (root, .36)]
            m.linear(out, [(p0, .34), (p1, .30), (mitral, .15),
                           (ox, .18), (od, .18), (form, .17), (out, .09),
                           (GV, .15), (GH, -.12)])
            m.hinge(out, [(right_pair, 1.), (p1, -.39), (EXP, -.08)], -.22)
            m.hinge(out, [(p0, .43), (p1, -1.)], -.13)
            if c == 0:
                m.hinge(out, branch + [(EXP, -.085)], -.12)
            else:
                # Compete on evidence in the neighboring branch, not
                # on the much brighter LV wall. Scale the contrast floor
                # by clip exposure; a blank clip gets no class offset.
                m.linear(out, branch + [(EXP, -.057)], .39)
                m.mag(out, [(tract, 1.), (root, -1.)], -.075, 52.)

        else:
            k0, k1, km, ko, kf, ke, kt = mixes[c - 2]
            if c == 2:
                broad = [(GV, .15), (GH, -.12)]
            elif c == 3:
                broad = [(GRING, .17), (GV, -.065), (GH, -.065)]
            else:
                broad = [(GH, .17), (GV, -.12)]
            m.linear(out, [(p0, k0), (p1, k1), (mark, km), (ox, ko), (od, ko),
                           (form, kf), (extra, ke), (out, kt)] + broad)
            if c == 2:
                m.hinge(out, [(p0, .34), (p1, -1.)], -.19)
                m.hinge(out, [(p1, .27), (mark, -1.)], -.10)
            elif c == 3:
                m.mag(out, [(p0, 1.), (p1, -1.)], -.17, 54.)
                for axis in (p0, p1):
                    m.hinge(out, [(EXP, .17), (axis, -1.)], -.17)
                # Closure must be visible relative to exposure. This
                # discounts apparent rings built from weak partial arcs.
                m.hinge(out, [(EXP, .18), (form, -1.)], -.21)
                m.linear(out, [(EXP, -.034)])
            else:
                m.hinge(out, [(p0, .36), (p1, -1.)], -.15)
                m.hinge(out, [(p0, .19), (extra, -1.)], -.08)
        m.hinge(out, [(p0, -1.)], -.10)
        for dst in p:
            m.linear(dst, [(dst, -1.)])

    # Blocks 6–7: average each fixed placement over time. Frame-to-frame
    # deviations contribute only a small visibility bonus, not a phase label.
    a = attn(6, "temporal")
    m = MLP(6)
    for i in range(N):
        avg, fluct, sc = lane(i, 0), lane(i, 1), lane(i, 7)
        value(a, i, avg, [(sc, 1.)])
        m.mag(fluct, [(sc, 1.), (avg, -1.)], sharp=46.)
    a = attn(7, "temporal")
    for i in range(N):
        value(a, i, lane(i, 2), [(lane(i, 0), 1.), (lane(i, 1), .075)])

    # Blocks 8–11: equal framing search and equal readout scale.
    m8, m9, m10, m11 = (MLP(b) for b in (8, 9, 10, 11))
    for c in range(5):
        start = 8 * c
        f = [start + 2 * j for j in range(4)]
        for i in f:
            m8.best_pair(lane(i, 3), lane(i, 2), lane(i + 1, 2))
        left, right = lane(start, 4), lane(start + 4, 4)
        m9.best_pair(left, lane(f[0], 3), lane(f[1], 3))
        m9.best_pair(right, lane(f[2], 3), lane(f[3], 3))
        best, out = lane(start, 5), lane(start, 6)
        m10.best_pair(best, left, right)
        m11.linear(out, [(best, .78), (left, .07), (right, .07)] +
                   [(lane(i, 3), .02) for i in f])
        head[c, out] = 14.

    assert sum(a.size for a in w.values()) == 28_553_477
    return w
```

</details>
