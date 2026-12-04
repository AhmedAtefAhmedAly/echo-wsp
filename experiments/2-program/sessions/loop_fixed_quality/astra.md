# Programming · loop_fixed_quality · GPT-6.2-astra

|  |  |
|---|---|
| Experiment | loop_fixed_quality |
| Arm / run | astra_20261126T055122Z_1e22fd |
| Writer | GPT-6.2-astra |
| Task | quality |

## Test AUROC by round

The round marked * had the best validation AUROC.

| Test set | Round | AUROC |
|---|---|---|
| quality_camus | 0 | 0.78 |
| quality_camus | 1 | 0.78 |
| quality_camus | 2 | 0.77 |
| quality_camus | 3 | 0.76 |
| quality_camus | 4 | 0.77 |
| quality_camus | 5 * | 0.75 |
| quality_private | 0 | 0.70 |
| quality_private | 1 | 0.73 |
| quality_private | 2 | 0.75 |
| quality_private | 3 | 0.72 |
| quality_private | 4 | 0.75 |
| quality_private | 5 * | 0.76 |

<details><summary>System prompt</summary>

Answer the user's request with a single self-contained Python code block and brief reasoning.


</details>

## Round 0

<details><summary>Prompt</summary>

You are designing and directly writing the float32 weights of a TimeSformer-S (`TimeSformer`, divided temporal -> spatial attention, LayerNorm DISABLED) for echocardiography video analysis — from scratch, with no training data and no external tools.

TASK: Echocardiography image quality assessment from B-mode video clips.
Classify each B-mode echocardiography video clip's image quality into the 2 classes listed below (good vs bad).

OUTPUT HEADS (head name -> output indices):
  heads.quality: 0=good, 1=bad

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
  heads.quality.weight: [2, 384]
  heads.quality.bias: [2]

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
    # A hand-coded quality heuristic, not a clinically validated classifier.
    # Channels retain their units through the residual stream (no LayerNorm).
    # In particular, a dark patch is not by itself a defect: dark and bright
    # structures in the SAME neighborhood are positive evidence of an interface.
    w = {}

    def zeros(key, shape):
        w[key] = np.zeros(shape, dtype=np.float32)
        return w[key]

    ps = zeros("pos_spatial", (196, 384))
    zeros("pos_temporal", (16, 384))
    pe = zeros("patch_embed.weight", (384, 256))
    zeros("patch_embed.bias", (384,))
    for b in range(12):
        p = f"blocks.{b}."
        for a in ("attn_temporal.", "attn_spatial."):
            zeros(p + a + "qkv.weight", (1152, 384))
            zeros(p + a + "qkv.bias", (1152,))
            zeros(p + a + "proj.weight", (384, 384))
            zeros(p + a + "proj.bias", (384,))
        zeros(p + "fc1.weight", (1536, 384))
        zeros(p + "fc1.bias", (1536,))
        zeros(p + "fc2.weight", (384, 1536))
        zeros(p + "fc2.bias", (384,))
    hw = zeros("heads.quality.weight", (2, 384))
    hb = zeros("heads.quality.bias", (2,))

    cursor = 0

    def new():
        nonlocal cursor
        j = cursor
        cursor += 1
        assert cursor <= 384
        return j

    def one(i):
        return [(i, 1.0)]

    def filt(a):
        j = new()
        pe[j] = np.asarray(a, dtype=np.float32).reshape(256)
        return j

    def contrast(a):
        # Unit positive mass and unit negative mass: output is a difference
        # of intensities, comparable across orientations and spatial scales.
        a = a.astype(np.float64) - a.mean(dtype=np.float64)
        return filt(a / np.maximum(a, 0.0).sum())

    mu = filt(np.full((16, 16), 1.0 / 256))
    tiles = []
    for r in range(4):
        for c in range(4):
            a = np.zeros((16, 16))
            a[4*r:4*r+4, 4*c:4*c+4] = 1.0 / 16
            tiles.append(filt(a))

    yy, xx = np.mgrid[:16, :16].astype(np.float64) - 7.5
    steps, lines, arcs = [], [], []
    for theta in (0, math.pi/2, math.pi/4, -math.pi/4):
        u = xx * math.cos(theta) + yy * math.sin(theta)
        v = -xx * math.sin(theta) + yy * math.cos(theta)
        steps.append(contrast(np.tanh(u / 1.3)))
        for offset in (-2.5, 2.5):
            lines.append(contrast(np.exp(-0.5 * ((u-offset)/1.65)**2)))
        arcs.append(contrast(np.exp(-0.5 * ((u + 1.5 - v*v/15)/1.6)**2)))
    radius = np.hypot(xx, yy)
    arcs.append(contrast(np.exp(-0.5 * (radius/3.2)**2)))
    arcs.append(contrast(np.exp(-0.5 * ((radius-5.2)/1.45)**2)))

    fine, meso = [], []
    for r in (1, 4, 8, 12):
        for c in (1, 5, 9, 13):
            for dr, dc in ((1, 0), (0, 1)):
                a = np.zeros((16, 16))
                a[r, c], a[r+dr, c+dc] = 1.0, -1.0
                fine.append(filt(a))
    for r in (0, 5, 10):
        for c in (0, 5, 10):
            for dr, dc in ((3, 0), (0, 3)):
                a = np.zeros((16, 16))
                a[r:r+3, c:c+3] += 1/9
                a[r+dr:r+dr+3, c+dc:c+dc+3] -= 1/9
                meso.append(filt(a))

    # Position-only channels implement Gaussian neighborhoods and broad
    # soft anatomical regions. No particular chamber or view is mandatory.
    px, py, p2 = new(), new(), new()
    regions = [new() for _ in range(6)]  # core, near, middle, far, left, right
    for r in range(14):
        for c in range(14):
            j = 14*r + c
            X, Y = c-6.5, r-6.5
            x, depth = X/7, (r+0.5)/14
            ps[j, [px, py, p2]] = (X, Y, X*X + Y*Y)
            width = 0.095 + 0.85*depth
            fan = -0.5*(max(0.0, abs(x)-width)/(0.07+0.04*depth))**2
            fan -= 0.5*(max(0.0, depth-0.90)/0.07)**2
            for i, (z, sz, side) in enumerate((
                (0.55, 0.34, 0), (0.29, 0.15, 0), (0.54, 0.16, 0),
                (0.78, 0.14, 0), (0.57, 0.24, -1), (0.57, 0.24, 1)
            )):
                prior = fan - 0.5*((depth-z)/sz)**2
                if side:
                    prior -= 0.5*((x-side*0.60*width)/(0.13+0.14*depth))**2
                ps[j, regions[i]] = prior

    def attention(b, axis, head, dot, values):
        # dot: (query linear form, query intercept, key linear form)
        # values: (fresh residual destination, value linear form)
        # The factor 8 cancels the model's 1/sqrt(64).
        p = f"blocks.{b}.attn_{axis}."
        mat, bias, proj = w[p+"qkv.weight"], w[p+"qkv.bias"], w[p+"proj.weight"]
        off = 64*head
        assert len(dot) <= 64 and len(values) <= 64
        for u, (q, intercept, k) in enumerate(dot):
            bias[off+u] = 8*intercept
            for i, a in q:
                mat[off+u, i] += 8*a
            for i, a in k:
                mat[384+off+u, i] += a
        for u, (dest, v) in enumerate(values):
            for i, a in v:
                mat[768+off+u, i] += a
            proj[dest, off+u] = 1.0

    def local(sigma, dx=0, dy=0):
        h = 1.0/(sigma*sigma)
        return [
            ([(px, h)], dx*h, one(px)), ([(py, h)], dy*h, one(py)),
            ([], 1, [(p2, -0.5*h), (regions[0], 0.45)])
        ]

    # Uniform temporal attention gives an exact per-location cycle mean.
    # Opposite soft extremes of two signed edge responses approximate the
    # excursion of a moving wall, without assuming a fixed systolic frame.
    tmu = new()
    tt = [new() for _ in tiles]
    attention(0, "temporal", 0, [], [(tmu, one(mu))] +
              [(j, one(i)) for j, i in zip(tt, tiles)])
    extremes = []
    for axis in range(2):
        for h, sign in enumerate((1, -1)):
            j = new()
            attention(0, "temporal", 1+2*axis+h,
                      [([], 1, [(steps[axis], sign*13.0)])],
                      [(j, one(steps[axis]))])
            extremes.append(j)

    neighbors = []
    for h, (dx, dy, sig) in enumerate(((0, 0, 1.45), (-1.3, 0, 0.78),
                                        (1.3, 0, 0.78), (0, -1.3, 0.78),
                                        (0, 1.3, 0.78))):
        j = new()
        neighbors.append(j)
        attention(0, "spatial", h, local(sig, dx, dy), [(j, one(mu))])
    flicker = new()
    attention(0, "spatial", 5, [([], 1, one(regions[0]))],
              [(flicker, [(mu, 1), (tmu, -1)])])

    used = [0]*12

    def hinge(b, dest, expr, intercept, gain, coeff):
        # GELU(gain*z)/gain is a smooth positive part in z's native units.
        n = used[b]
        used[b] += 1
        assert n < 1536
        p = f"blocks.{b}."
        for i, a in expr:
            w[p+"fc1.weight"][n, i] += gain*a
        w[p+"fc1.bias"][n] = gain*intercept
        w[p+"fc2.weight"][dest, n] = coeff/gain

    def ramp(b, dest, expr, lo, hi, weight=1.0):
        s = hi-lo
        hinge(b, dest, expr, -lo, 6/s, weight/s)
        hinge(b, dest, expr, -hi, 6/s, -weight/s)

    def absolute(b, dest, expr, weight=1.0, gain=110.0):
        hinge(b, dest, expr, 0, gain, weight)
        hinge(b, dest, [(i, -a) for i, a in expr], 0, gain, weight)

    def linear(b, dest, expr):
        # GELU(z) - GELU(-z) = z.
        hinge(b, dest, expr, 0, 1, 1)
        hinge(b, dest, [(i, -a) for i, a in expr], 0, 1, -1)

    dark, tissue, black, hot = [new() for _ in range(4)]
    spread, oriented, curved, grain1, detail3 = [new() for _ in range(5)]
    motion1, motion2, gradient = new(), new(), new()
    for i, ti in zip(tiles, tt):
        ramp(0, dark, [(i, -1)], -0.165, -0.080, 1/16)
        ramp(0, tissue, one(i), 0.175, 0.30, 1/16)
        ramp(0, black, [(i, -1)], -0.034, -0.008, 1/16)
        ramp(0, hot, one(i), 0.76, 0.93, 1/16)
        absolute(0, spread, [(i, 1), (mu, -1)], 1/16)
        absolute(0, motion1, [(i, 1), (ti, -1), (flicker, -1)], 1/16)
        absolute(0, motion2, [(i, 1), (ti, -1), (mu, -1), (tmu, 1)], 1/16)
    for bank, dest in ((steps+lines, oriented), (arcs, curved), (fine, grain1),
                       (meso, detail3)):
        for i in bank:
            absolute(0, dest, one(i), 1/len(bank))
    for i in neighbors[1:]:
        absolute(0, gradient, [(i, 1), (mu, -1)], 0.18)
    for i, j in ((neighbors[1], neighbors[2]), (neighbors[3], neighbors[4])):
        absolute(0, gradient, [(i, 1), (j, -1)], 0.14)

    ld, lt = new(), new()
    attention(1, "spatial", 0, local(1.40), [(ld, one(dark)), (lt, one(tissue))])
    interface, clarity, layout, sharp, noise, moving = [new() for _ in range(6)]
    # Soft minimum of local dark and tissue fractions; high only if both occur.
    linear(1, interface, one(ld))
    hinge(1, interface, [(ld, 1), (lt, -1)], 0, 95, -1)

    ramp(1, clarity, [(spread, .46), (oriented, .34), (curved, .20)],
         .018, .093)
    ramp(1, layout, one(gradient), .022, .145)
    ramp(1, sharp, [(detail3, .80), (curved, .20)], .016, .085)
    # Penalize anomalous pixel roughness rather than treating ordinary
    # myocardial speckle as either an anatomical edge or a defect.
    ramp(1, noise, [(grain1, 1), (detail3, -.85), (spread, -.40)], .035, .15)
    ramp(1, moving, [(motion1, .59), (motion2, .31),
                     (extremes[0], .05), (extremes[1], -.05),
                     (extremes[2], .05), (extremes[3], -.05)], .010, .066)

    sources = [tissue, dark, interface, clarity, layout, sharp, moving, black, hot, noise]
    summaries, scores = [], []
    for h in range(6):
        row = [new() for _ in sources]
        summaries.append(row)
        attention(2, "spatial", h, [([], 1, one(regions[h]))],
                  [(j, one(i)) for j, i in zip(row, sources)])
        s = new()
        scores.append(s)
        # Bounded contributions prevent one bright reflector or a vigorous
        # but poorly delineated motion from dominating the entire clip.
        for i, lo, hi, a in zip(
            row,
            (.045, .05, .025, .14, .15, .13, .07, .34, .045, .08),
            (.26,  .31, .185, .55, .55, .55, .44, .78, .32,  .43),
            (.18,  .12, .20,  .20, .10, .13, .07, -.25, -.26, -.25)
        ):
            ramp(2, s, one(i), lo, hi, a)
        if h == 0:
            ramp(2, s, [(row[1], -1)], -.085, -.015, -.17)

    # Average quality plus a small soft lower-tail term for intermittent
    # loss of visibility. Large unilateral dropout and far-field extinction
    # are secondary penalties, not requirements for perfect symmetry.
    expr = list(zip(scores, (.43, .09, .16, .14, .09, .09)))
    avg, low = new(), new()
    attention(3, "temporal", 0, [], [(avg, expr)])
    attention(3, "temporal", 1, [([], 1, [(i, -5*a) for i, a in expr])],
              [(low, expr)])
    score = new()
    linear(3, score, [(avg, .84), (low, .16)])
    lb, rb = summaries[4][7], summaries[5][7]
    for i, j in ((lb, rb), (rb, lb)):
        ramp(3, score, [(i, 1), (j, -1)], .32, .75, -.075)
    ramp(3, score, [(summaries[3][7], 1), (summaries[2][7], -1)],
         .32, .78, -.055)

    # Remaining zero residual branches are identities. Opposite logits give
    # equal row norms and an explicit, hand-set (not data-fitted) crossover.
    hw[:, score] = (3.5, -3.5)
    hb[:] = (-3.5*0.535, 3.5*0.535)
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `quality`: balanced accuracy 0.600 (chance 0.500), accuracy 0.600
AUROC of your `bad` probability: 0.683 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.500                          64
bad              0.700                          96
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      40            40
bad                       24            56
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # A hand-coded quality heuristic, not a clinically validated classifier.
    # Channels retain their units through the residual stream (no LayerNorm).
    # In particular, a dark patch is not by itself a defect: dark and bright
    # structures in the SAME neighborhood are positive evidence of an interface.
    w = {}

    def zeros(key, shape):
        w[key] = np.zeros(shape, dtype=np.float32)
        return w[key]

    ps = zeros("pos_spatial", (196, 384))
    zeros("pos_temporal", (16, 384))
    pe = zeros("patch_embed.weight", (384, 256))
    zeros("patch_embed.bias", (384,))
    for b in range(12):
        p = f"blocks.{b}."
        for a in ("attn_temporal.", "attn_spatial."):
            zeros(p + a + "qkv.weight", (1152, 384))
            zeros(p + a + "qkv.bias", (1152,))
            zeros(p + a + "proj.weight", (384, 384))
            zeros(p + a + "proj.bias", (384,))
        zeros(p + "fc1.weight", (1536, 384))
        zeros(p + "fc1.bias", (1536,))
        zeros(p + "fc2.weight", (384, 1536))
        zeros(p + "fc2.bias", (384,))
    hw = zeros("heads.quality.weight", (2, 384))
    hb = zeros("heads.quality.bias", (2,))

    cursor = 0

    def new():
        nonlocal cursor
        j = cursor
        cursor += 1
        assert cursor <= 384
        return j

    def one(i):
        return [(i, 1.0)]

    def filt(a):
        j = new()
        pe[j] = np.asarray(a, dtype=np.float32).reshape(256)
        return j

    def contrast(a):
        # Unit positive mass and unit negative mass: output is a difference
        # of intensities, comparable across orientations and spatial scales.
        a = a.astype(np.float64) - a.mean(dtype=np.float64)
        return filt(a / np.maximum(a, 0.0).sum())

    mu = filt(np.full((16, 16), 1.0 / 256))
    tiles = []
    for r in range(4):
        for c in range(4):
            a = np.zeros((16, 16))
            a[4*r:4*r+4, 4*c:4*c+4] = 1.0 / 16
            tiles.append(filt(a))

    yy, xx = np.mgrid[:16, :16].astype(np.float64) - 7.5
    steps, lines, arcs = [], [], []
    for theta in (0, math.pi/2, math.pi/4, -math.pi/4):
        u = xx * math.cos(theta) + yy * math.sin(theta)
        v = -xx * math.sin(theta) + yy * math.cos(theta)
        steps.append(contrast(np.tanh(u / 1.3)))
        for offset in (-2.5, 2.5):
            lines.append(contrast(np.exp(-0.5 * ((u-offset)/1.65)**2)))
        arcs.append(contrast(np.exp(-0.5 * ((u + 1.5 - v*v/15)/1.6)**2)))
    radius = np.hypot(xx, yy)
    arcs.append(contrast(np.exp(-0.5 * (radius/3.2)**2)))
    arcs.append(contrast(np.exp(-0.5 * ((radius-5.2)/1.45)**2)))

    fine, meso = [], []
    for r in (1, 4, 8, 12):
        for c in (1, 5, 9, 13):
            for dr, dc in ((1, 0), (0, 1)):
                a = np.zeros((16, 16))
                a[r, c], a[r+dr, c+dc] = 1.0, -1.0
                fine.append(filt(a))
    for r in (0, 5, 10):
        for c in (0, 5, 10):
            for dr, dc in ((3, 0), (0, 3)):
                a = np.zeros((16, 16))
                a[r:r+3, c:c+3] += 1/9
                a[r+dr:r+dr+3, c+dc:c+dc+3] -= 1/9
                meso.append(filt(a))

    # Position-only channels implement Gaussian neighborhoods and broad
    # soft anatomical regions. No particular chamber or view is mandatory.
    px, py, p2 = new(), new(), new()
    regions = [new() for _ in range(6)]  # core, near, middle, far, left, right
    for r in range(14):
        for c in range(14):
            j = 14*r + c
            X, Y = c-6.5, r-6.5
            x, depth = X/7, (r+0.5)/14
            ps[j, [px, py, p2]] = (X, Y, X*X + Y*Y)
            width = 0.095 + 0.85*depth
            fan = -0.5*(max(0.0, abs(x)-width)/(0.07+0.04*depth))**2
            fan -= 0.5*(max(0.0, depth-0.90)/0.07)**2
            for i, (z, sz, side) in enumerate((
                (0.55, 0.34, 0), (0.29, 0.15, 0), (0.54, 0.16, 0),
                (0.78, 0.14, 0), (0.57, 0.24, -1), (0.57, 0.24, 1)
            )):
                prior = fan - 0.5*((depth-z)/sz)**2
                if side:
                    prior -= 0.5*((x-side*0.60*width)/(0.13+0.14*depth))**2
                ps[j, regions[i]] = prior

    def attention(b, axis, head, dot, values):
        # dot: (query linear form, query intercept, key linear form)
        # values: (fresh residual destination, value linear form)
        # The factor 8 cancels the model's 1/sqrt(64).
        p = f"blocks.{b}.attn_{axis}."
        mat, bias, proj = w[p+"qkv.weight"], w[p+"qkv.bias"], w[p+"proj.weight"]
        off = 64*head
        assert len(dot) <= 64 and len(values) <= 64
        for u, (q, intercept, k) in enumerate(dot):
            bias[off+u] = 8*intercept
            for i, a in q:
                mat[off+u, i] += 8*a
            for i, a in k:
                mat[384+off+u, i] += a
        for u, (dest, v) in enumerate(values):
            for i, a in v:
                mat[768+off+u, i] += a
            proj[dest, off+u] = 1.0

    def local(sigma, dx=0, dy=0):
        h = 1.0/(sigma*sigma)
        return [
            ([(px, h)], dx*h, one(px)), ([(py, h)], dy*h, one(py)),
            ([], 1, [(p2, -0.5*h), (regions[0], 0.45)])
        ]

    # Uniform temporal attention gives an exact per-location cycle mean.
    # Opposite soft extremes of two signed edge responses approximate the
    # excursion of a moving wall, without assuming a fixed systolic frame.
    tmu = new()
    tt = [new() for _ in tiles]
    attention(0, "temporal", 0, [], [(tmu, one(mu))] +
              [(j, one(i)) for j, i in zip(tt, tiles)])
    extremes = []
    for axis in range(2):
        for h, sign in enumerate((1, -1)):
            j = new()
            attention(0, "temporal", 1+2*axis+h,
                      [([], 1, [(steps[axis], sign*13.0)])],
                      [(j, one(steps[axis]))])
            extremes.append(j)

    neighbors = []
    for h, (dx, dy, sig) in enumerate(((0, 0, 1.45), (-1.3, 0, 0.78),
                                        (1.3, 0, 0.78), (0, -1.3, 0.78),
                                        (0, 1.3, 0.78))):
        j = new()
        neighbors.append(j)
        attention(0, "spatial", h, local(sig, dx, dy), [(j, one(mu))])
    flicker = new()
    attention(0, "spatial", 5, [([], 1, one(regions[0]))],
              [(flicker, [(mu, 1), (tmu, -1)])])

    used = [0]*12

    def hinge(b, dest, expr, intercept, gain, coeff):
        # GELU(gain*z)/gain is a smooth positive part in z's native units.
        n = used[b]
        used[b] += 1
        assert n < 1536
        p = f"blocks.{b}."
        for i, a in expr:
            w[p+"fc1.weight"][n, i] += gain*a
        w[p+"fc1.bias"][n] = gain*intercept
        w[p+"fc2.weight"][dest, n] = coeff/gain

    def ramp(b, dest, expr, lo, hi, weight=1.0):
        s = hi-lo
        hinge(b, dest, expr, -lo, 6/s, weight/s)
        hinge(b, dest, expr, -hi, 6/s, -weight/s)

    def absolute(b, dest, expr, weight=1.0, gain=110.0):
        hinge(b, dest, expr, 0, gain, weight)
        hinge(b, dest, [(i, -a) for i, a in expr], 0, gain, weight)

    def linear(b, dest, expr):
        # GELU(z) - GELU(-z) = z.
        hinge(b, dest, expr, 0, 1, 1)
        hinge(b, dest, [(i, -a) for i, a in expr], 0, 1, -1)

    dark, tissue, black, hot = [new() for _ in range(4)]
    spread, oriented, curved, grain1, detail3 = [new() for _ in range(5)]
    motion1, motion2, gradient = new(), new(), new()
    for i, ti in zip(tiles, tt):
        ramp(0, dark, [(i, -1)], -0.165, -0.080, 1/16)
        ramp(0, tissue, one(i), 0.175, 0.30, 1/16)
        ramp(0, black, [(i, -1)], -0.034, -0.008, 1/16)
        ramp(0, hot, one(i), 0.76, 0.93, 1/16)
        absolute(0, spread, [(i, 1), (mu, -1)], 1/16)
        absolute(0, motion1, [(i, 1), (ti, -1), (flicker, -1)], 1/16)
        absolute(0, motion2, [(i, 1), (ti, -1), (mu, -1), (tmu, 1)], 1/16)
    for bank, dest in ((steps+lines, oriented), (arcs, curved), (fine, grain1),
                       (meso, detail3)):
        for i in bank:
            absolute(0, dest, one(i), 1/len(bank))
    for i in neighbors[1:]:
        absolute(0, gradient, [(i, 1), (mu, -1)], 0.18)
    for i, j in ((neighbors[1], neighbors[2]), (neighbors[3], neighbors[4])):
        absolute(0, gradient, [(i, 1), (j, -1)], 0.14)

    ld, lt = new(), new()
    attention(1, "spatial", 0, local(1.40), [(ld, one(dark)), (lt, one(tissue))])
    interface, clarity, layout, sharp, noise, moving = [new() for _ in range(6)]
    # Soft minimum of local dark and tissue fractions; high only if both occur.
    linear(1, interface, one(ld))
    hinge(1, interface, [(ld, 1), (lt, -1)], 0, 95, -1)

    ramp(1, clarity, [(spread, .46), (oriented, .34), (curved, .20)],
         .018, .093)
    ramp(1, layout, one(gradient), .022, .145)
    ramp(1, sharp, [(detail3, .80), (curved, .20)], .016, .085)
    # Penalize anomalous pixel roughness rather than treating ordinary
    # myocardial speckle as either an anatomical edge or a defect.
    ramp(1, noise, [(grain1, 1), (detail3, -.85), (spread, -.40)], .035, .15)
    ramp(1, moving, [(motion1, .59), (motion2, .31),
                     (extremes[0], .05), (extremes[1], -.05),
                     (extremes[2], .05), (extremes[3], -.05)], .010, .066)

    sources = [tissue, dark, interface, clarity, layout, sharp, moving, black, hot, noise]
    summaries, scores = [], []
    for h in range(6):
        row = [new() for _ in sources]
        summaries.append(row)
        attention(2, "spatial", h, [([], 1, one(regions[h]))],
                  [(j, one(i)) for j, i in zip(row, sources)])
        s = new()
        scores.append(s)
        # Bounded contributions prevent one bright reflector or a vigorous
        # but poorly delineated motion from dominating the entire clip.
        for i, lo, hi, a in zip(
            row,
            (.045, .05, .025, .14, .15, .13, .07, .34, .045, .08),
            (.26,  .31, .185, .55, .55, .55, .44, .78, .32,  .43),
            (.18,  .12, .20,  .20, .10, .13, .07, -.25, -.26, -.25)
        ):
            ramp(2, s, one(i), lo, hi, a)
        if h == 0:
            ramp(2, s, [(row[1], -1)], -.085, -.015, -.17)

    # Average quality plus a small soft lower-tail term for intermittent
    # loss of visibility. Large unilateral dropout and far-field extinction
    # are secondary penalties, not requirements for perfect symmetry.
    expr = list(zip(scores, (.43, .09, .16, .14, .09, .09)))
    avg, low = new(), new()
    attention(3, "temporal", 0, [], [(avg, expr)])
    attention(3, "temporal", 1, [([], 1, [(i, -5*a) for i, a in expr])],
              [(low, expr)])
    score = new()
    linear(3, score, [(avg, .84), (low, .16)])
    lb, rb = summaries[4][7], summaries[5][7]
    for i, j in ((lb, rb), (rb, lb)):
        ramp(3, score, [(i, 1), (j, -1)], .32, .75, -.075)
    ramp(3, score, [(summaries[3][7], 1), (summaries[2][7], -1)],
         .32, .78, -.055)

    # Remaining zero residual branches are identities. Opposite logits give
    # equal row norms and an explicit, hand-set (not data-fitted) crossover.
    hw[:, score] = (3.5, -3.5)
    hb[:] = (-3.5*0.535, 3.5*0.535)
    return w
```

</details>

## Round 1

<details><summary>Prompt</summary>

Results of round 0 (you have 5 more revision(s) after this one).

We ran the network from your last reply on 160 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `quality`: balanced accuracy 0.600 (chance 0.500), accuracy 0.600
AUROC of your `bad` probability: 0.683 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.500                          64
bad              0.700                          96
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      40            40
bad                       24            56

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # Retain absolute gain/coverage cues, but also measure whether a dark
    # region is distinguishable from *its own* surrounding walls. This gives
    # a dim, well-defined chamber a different score from acoustic dropout.
    w = {}

    def zeros(key, shape):
        w[key] = np.zeros(shape, dtype=np.float32)
        return w[key]

    ps = zeros("pos_spatial", (196, 384))
    zeros("pos_temporal", (16, 384))
    pe = zeros("patch_embed.weight", (384, 256))
    zeros("patch_embed.bias", (384,))
    for b in range(12):
        p = f"blocks.{b}."
        for a in ("attn_temporal.", "attn_spatial."):
            zeros(p + a + "qkv.weight", (1152, 384))
            zeros(p + a + "qkv.bias", (1152,))
            zeros(p + a + "proj.weight", (384, 384))
            zeros(p + a + "proj.bias", (384,))
        zeros(p + "fc1.weight", (1536, 384))
        zeros(p + "fc1.bias", (1536,))
        zeros(p + "fc2.weight", (384, 1536))
        zeros(p + "fc2.bias", (384,))
    hw = zeros("heads.quality.weight", (2, 384))
    hb = zeros("heads.quality.bias", (2,))

    cursor = 0

    def new():
        nonlocal cursor
        j = cursor
        cursor += 1
        assert cursor <= 384
        return j

    def one(i):
        return [(i, 1.0)]

    def filt(a):
        j = new()
        pe[j] = np.asarray(a, dtype=np.float32).reshape(256)
        return j

    def contrast(a):
        a = a.astype(np.float64) - a.mean(dtype=np.float64)
        return filt(a / np.maximum(a, 0.0).sum())

    mu = filt(np.full((16, 16), 1/256))
    tiles = []
    for r in range(4):
        for c in range(4):
            a = np.zeros((16, 16))
            a[4*r:4*r+4, 4*c:4*c+4] = 1/16
            tiles.append(filt(a))

    yy, xx = np.mgrid[:16, :16].astype(np.float64) - 7.5
    steps, lines, arcs = [], [], []
    for theta in (0, math.pi/2, math.pi/4, -math.pi/4):
        u = xx*math.cos(theta) + yy*math.sin(theta)
        v = -xx*math.sin(theta) + yy*math.cos(theta)
        steps.append(contrast(np.tanh(u/1.3)))
        for offset in (-2.5, 2.5):
            lines.append(contrast(np.exp(-0.5*((u-offset)/1.65)**2)))
        arcs.append(contrast(np.exp(-0.5*((u+1.5-v*v/15)/1.6)**2)))
    radius = np.hypot(xx, yy)
    arcs += [contrast(np.exp(-0.5*(radius/3.2)**2)),
             contrast(np.exp(-0.5*((radius-5.2)/1.45)**2))]

    fine, meso = [], []
    for r in (1, 4, 8, 12):
        for c in (1, 5, 9, 13):
            for dr, dc in ((1, 0), (0, 1)):
                a = np.zeros((16, 16))
                a[r, c], a[r+dr, c+dc] = 1, -1
                fine.append(filt(a))
    for r in (0, 5, 10):
        for c in (0, 5, 10):
            for dr, dc in ((3, 0), (0, 3)):
                a = np.zeros((16, 16))
                a[r:r+3, c:c+3] += 1/9
                a[r+dr:r+dr+3, c+dc:c+dc+3] -= 1/9
                meso.append(filt(a))

    px, py, p2 = new(), new(), new()
    regions = [new() for _ in range(6)]
    for r in range(14):
        for c in range(14):
            j = 14*r + c
            X, Y = c-6.5, r-6.5
            x, depth = X/7, (r+0.5)/14
            ps[j, [px, py, p2]] = (X, Y, X*X+Y*Y)
            width = 0.095 + 0.85*depth
            fan = -0.5*(max(0.0, abs(x)-width)/(0.07+0.04*depth))**2
            fan -= 0.5*(max(0.0, depth-0.90)/0.07)**2
            for i, (z, sz, side) in enumerate((
                (0.55, 0.34, 0), (0.29, 0.15, 0), (0.54, 0.16, 0),
                (0.78, 0.14, 0), (0.57, 0.24, -1), (0.57, 0.24, 1)
            )):
                prior = fan - 0.5*((depth-z)/sz)**2
                if side:
                    prior -= 0.5*((x-side*0.60*width)/(0.13+0.14*depth))**2
                ps[j, regions[i]] = prior

    def attention(b, axis, head, dot, values):
        p = f"blocks.{b}.attn_{axis}."
        mat, bias, proj = w[p+"qkv.weight"], w[p+"qkv.bias"], w[p+"proj.weight"]
        off = 64*head
        assert len(dot) <= 64 and len(values) <= 64
        for u, (q, intercept, k) in enumerate(dot):
            bias[off+u] = 8*intercept
            for i, a in q:
                mat[off+u, i] += 8*a
            for i, a in k:
                mat[384+off+u, i] += a
        for u, (dest, v) in enumerate(values):
            for i, a in v:
                mat[768+off+u, i] += a
            proj[dest, off+u] = 1

    def local(sigma, dx=0, dy=0):
        h = 1/(sigma*sigma)
        return [
            ([(px, h)], dx*h, one(px)), ([(py, h)], dy*h, one(py)),
            ([], 1, [(p2, -0.5*h), (regions[0], 0.45)])
        ]

    used = [0]*12

    def hinge(b, dest, expr, intercept, gain, coeff):
        n = used[b]
        used[b] += 1
        assert n < 1536
        p = f"blocks.{b}."
        for i, a in expr:
            w[p+"fc1.weight"][n, i] += gain*a
        w[p+"fc1.bias"][n] = gain*intercept
        w[p+"fc2.weight"][dest, n] = coeff/gain

    def ramp(b, dest, expr, lo, hi, weight=1.0):
        s = hi-lo
        hinge(b, dest, expr, -lo, 6/s, weight/s)
        hinge(b, dest, expr, -hi, 6/s, -weight/s)

    def absolute(b, dest, expr, weight=1.0, gain=110):
        hinge(b, dest, expr, 0, gain, weight)
        hinge(b, dest, [(i, -a) for i, a in expr], 0, gain, weight)

    def linear(b, dest, expr):
        hinge(b, dest, expr, 0, 1, 1)
        hinge(b, dest, [(i, -a) for i, a in expr], 0, 1, -1)

    tmu, tt = new(), [new() for _ in tiles]
    attention(0, "temporal", 0, [], [(tmu, one(mu))] +
              [(j, one(i)) for j, i in zip(tt, tiles)])
    extremes = []
    for axis in range(2):
        for h, sign in enumerate((1, -1)):
            j = new()
            attention(0, "temporal", 1+2*axis+h,
                      [([], 1, [(steps[axis], sign*13)])],
                      [(j, one(steps[axis]))])
            extremes.append(j)

    nb = []
    for h, (dx, dy, sig) in enumerate(((0, 0, 1.45), (-1.3, 0, 0.78),
                                        (1.3, 0, 0.78), (0, -1.3, 0.78),
                                        (0, 1.3, 0.78))):
        j = new()
        nb.append(j)
        attention(0, "spatial", h, local(sig, dx, dy), [(j, one(mu))])
    flicker = new()
    attention(0, "spatial", 5, [([], 1, one(regions[0]))],
              [(flicker, [(mu, 1), (tmu, -1)])])

    dark, tissue, black, hot = [new() for _ in range(4)]
    spread, oriented, curved, grain, detail = [new() for _ in range(5)]
    motion1, motion2, motion8, gradient = [new() for _ in range(4)]
    for i, ti in zip(tiles, tt):
        ramp(0, dark, [(i, -1)], -0.165, -0.080, 1/16)
        ramp(0, tissue, one(i), 0.175, 0.30, 1/16)
        ramp(0, black, [(i, -1)], -0.034, -0.008, 1/16)
        ramp(0, hot, one(i), 0.76, 0.93, 1/16)
        absolute(0, spread, [(i, 1), (mu, -1)], 1/16)
        absolute(0, motion1, [(i, 1), (ti, -1), (flicker, -1)], 1/16)
        absolute(0, motion2, [(i, 1), (ti, -1), (mu, -1), (tmu, 1)], 1/16)
    for k in (0, 2, 8, 10):
        cell = [k, k+1, k+4, k+5]
        absolute(0, motion8, [(tiles[i], .25) for i in cell] +
                 [(tt[i], -.25) for i in cell] + [(flicker, -1)], .25)
    for bank, dest in ((steps+lines, oriented), (arcs, curved),
                       (fine, grain), (meso, detail)):
        for i in bank:
            absolute(0, dest, one(i), 1/len(bank))
    for i in nb[1:]:
        absolute(0, gradient, [(i, 1), (mu, -1)], 0.18)
    for i, j in ((nb[1], nb[2]), (nb[3], nb[4])):
        absolute(0, gradient, [(i, 1), (j, -1)], 0.14)

    # Contrast continuity: two nearby parallel differences should have
    # matching polarity at a boundary. Uncorrelated speckle contributes
    # little on average to |A+B| - |A-B|, even when |A| is substantial.
    continuity = new()
    for r in range(3):
        for c in range(3):
            a = 4*r+c
            for u, v in ((1, 4), (4, 1)):
                g1 = [(tiles[a+u], 1), (tiles[a], -1)]
                g2 = [(tiles[a+v+u], 1), (tiles[a+v], -1)]
                absolute(0, continuity, g1+g2, 1/36)
                absolute(0, continuity, g1+[(i, -k) for i, k in g2], -1/36)

    ld, lt = new(), new()
    attention(1, "spatial", 0, local(1.40), [(ld, one(dark)), (lt, one(tissue))])

    # Soft bright and dark references in the same anatomical neighborhood.
    # Pool texture with the identical attention weights so that texture
    # separation is measured at the selected walls and lumen, respectively.
    crest, floor, wall_detail, blood_detail, blood_spread = [new() for _ in range(5)]
    upper = [(mu, 1), (spread, .80)]
    attention(1, "spatial", 1, local(1.65) +
              [([], 1, [(mu, 9), (spread, 6), (hot, -2)])],
              [(crest, upper), (wall_detail, one(detail))])
    attention(1, "spatial", 2, local(1.65) +
              [([], 1, [(mu, -10), (nb[0], 1.5)])],
              [(floor, one(mu)), (blood_detail, one(detail)),
               (blood_spread, one(spread))])

    interface, clarity, layout, sharp, noise, moving = [new() for _ in range(6)]
    linear(1, interface, one(ld))
    hinge(1, interface, [(ld, 1), (lt, -1)], 0, 95, -1)
    ramp(1, clarity, [(spread, .46), (oriented, .34), (curved, .20)], .018, .093)
    ramp(1, layout, one(gradient), .022, .145)
    ramp(1, sharp, [(detail, .80), (curved, .20)], .016, .085)
    ramp(1, noise, [(grain, 1), (detail, -.85), (spread, -.40)], .035, .15)
    ramp(1, moving, [(motion1, .34), (motion8, .30), (motion2, .26),
                     (extremes[0], .05), (extremes[1], -.05),
                     (extremes[2], .05), (extremes[3], -.05)], .009, .060)

    span, lumen, wall, organized, texture_sep = [new() for _ in range(5)]
    ramp(1, span, [(crest, 1), (floor, -1.28), (blood_spread, -.7)], .045, .245)
    ramp(1, lumen, [(crest, 1), (mu, -1.30), (spread, -.80), (grain, -.45)],
         .030, .195)
    ramp(1, wall, [(mu, 1), (spread, .82), (oriented, .48),
                   (floor, -1.25), (blood_spread, -.50)], .030, .180)
    ramp(1, organized, [(oriented, .57), (curved, .28), (continuity, .85),
                        (gradient, .13), (grain, -.25), (mu, -.050)], .009, .087)
    ramp(1, texture_sep, [(wall_detail, 1), (blood_detail, -1.25)], .004, .055)

    # Sample wall evidence on opposing sides, along three axes. A dark
    # center next to visible walls is useful; a black patch in an entirely
    # shadowed region should not produce the same chamber evidence.
    sides = []
    for h, (dx, dy) in enumerate(((-1.6, 0), (1.6, 0), (0, -1.6),
                                  (0, 1.6), (-1.15, -1.15), (1.15, 1.15))):
        j = new()
        sides.append(j)
        attention(2, "spatial", h, local(1.0, dx, dy),
                  [(j, [(wall, .76), (organized, .24)])])

    paired, boundary, live_edge = new(), new(), new()
    for i in (0, 2, 4):
        hinge(2, paired, [(lumen, 1), (sides[i], .5), (sides[i+1], .5)],
              -.98, 24, 1/3)
    hinge(2, boundary, [(wall, 1), (organized, 1)], -.98, 24, 1)
    hinge(2, live_edge, [(moving, 1), (organized, .72), (wall, .28)], -.98, 24, 1)

    sources = [tissue, dark, interface, clarity, layout, sharp, moving, black, hot,
               noise, span, paired, boundary, live_edge, organized, texture_sep]
    summaries, scores = [], []
    for h in range(6):
        row = [new() for _ in sources]
        summaries.append(row)
        attention(3, "spatial", h, [([], 1, one(regions[h]))],
                  [(j, one(i)) for j, i in zip(row, sources)])
        s = new()
        scores.append(s)
        # Absolute appearance and relative boundary definition are partially
        # independent. Bound both branches before combining across regions.
        for i, lo, hi, a in zip(
            row[:10],
            (.045, .05, .025, .14, .15, .13, .07, .34, .045, .08),
            (.26,  .31, .185, .55, .55, .55, .44, .78, .32,  .43),
            (.18,  .12, .20,  .20, .10, .13, .07, -.25, -.26, -.25)
        ):
            ramp(3, s, one(i), lo, hi, .60*a)
        if h == 0:
            ramp(3, s, [(row[1], -1)], -.085, -.015, -.10)
        for i, lo, hi, a in zip(
            row[10:],
            (.16, .025, .042, .028, .12, .10),
            (.76, .270, .340, .290, .56, .63),
            (.21, .22, .23, .08, .17, .09)
        ):
            ramp(3, s, one(i), lo, hi, .40*a)

    expr = list(zip(scores, (.43, .09, .16, .14, .09, .09)))
    avg, low = new(), new()
    attention(4, "temporal", 0, [], [(avg, expr)])
    attention(4, "temporal", 1, [([], 1, [(i, -5*a) for i, a in expr])],
              [(low, expr)])
    score = new()
    linear(4, score, [(avg, .84), (low, .16)])
    lb, rb = summaries[4][7], summaries[5][7]
    for i, j in ((lb, rb), (rb, lb)):
        ramp(4, score, [(i, 1), (j, -1)], .32, .75, -.060)
    ramp(4, score, [(summaries[3][7], 1), (summaries[2][7], -1)],
         .32, .78, -.045)

    # Modestly lower the crossover rather than reversing the ranking or
    # treating the previous round's hard class counts as probability labels.
    hw[:, score] = (3.5, -3.5)
    hb[:] = (-3.5*.497, 3.5*.497)
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `quality`: balanced accuracy 0.650 (chance 0.500), accuracy 0.650
AUROC of your `bad` probability: 0.725 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.650                          80
bad              0.650                          80
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      52            28
bad                       28            52
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # Retain absolute gain/coverage cues, but also measure whether a dark
    # region is distinguishable from *its own* surrounding walls. This gives
    # a dim, well-defined chamber a different score from acoustic dropout.
    w = {}

    def zeros(key, shape):
        w[key] = np.zeros(shape, dtype=np.float32)
        return w[key]

    ps = zeros("pos_spatial", (196, 384))
    zeros("pos_temporal", (16, 384))
    pe = zeros("patch_embed.weight", (384, 256))
    zeros("patch_embed.bias", (384,))
    for b in range(12):
        p = f"blocks.{b}."
        for a in ("attn_temporal.", "attn_spatial."):
            zeros(p + a + "qkv.weight", (1152, 384))
            zeros(p + a + "qkv.bias", (1152,))
            zeros(p + a + "proj.weight", (384, 384))
            zeros(p + a + "proj.bias", (384,))
        zeros(p + "fc1.weight", (1536, 384))
        zeros(p + "fc1.bias", (1536,))
        zeros(p + "fc2.weight", (384, 1536))
        zeros(p + "fc2.bias", (384,))
    hw = zeros("heads.quality.weight", (2, 384))
    hb = zeros("heads.quality.bias", (2,))

    cursor = 0

    def new():
        nonlocal cursor
        j = cursor
        cursor += 1
        assert cursor <= 384
        return j

    def one(i):
        return [(i, 1.0)]

    def filt(a):
        j = new()
        pe[j] = np.asarray(a, dtype=np.float32).reshape(256)
        return j

    def contrast(a):
        a = a.astype(np.float64) - a.mean(dtype=np.float64)
        return filt(a / np.maximum(a, 0.0).sum())

    mu = filt(np.full((16, 16), 1/256))
    tiles = []
    for r in range(4):
        for c in range(4):
            a = np.zeros((16, 16))
            a[4*r:4*r+4, 4*c:4*c+4] = 1/16
            tiles.append(filt(a))

    yy, xx = np.mgrid[:16, :16].astype(np.float64) - 7.5
    steps, lines, arcs = [], [], []
    for theta in (0, math.pi/2, math.pi/4, -math.pi/4):
        u = xx*math.cos(theta) + yy*math.sin(theta)
        v = -xx*math.sin(theta) + yy*math.cos(theta)
        steps.append(contrast(np.tanh(u/1.3)))
        for offset in (-2.5, 2.5):
            lines.append(contrast(np.exp(-0.5*((u-offset)/1.65)**2)))
        arcs.append(contrast(np.exp(-0.5*((u+1.5-v*v/15)/1.6)**2)))
    radius = np.hypot(xx, yy)
    arcs += [contrast(np.exp(-0.5*(radius/3.2)**2)),
             contrast(np.exp(-0.5*((radius-5.2)/1.45)**2))]

    fine, meso = [], []
    for r in (1, 4, 8, 12):
        for c in (1, 5, 9, 13):
            for dr, dc in ((1, 0), (0, 1)):
                a = np.zeros((16, 16))
                a[r, c], a[r+dr, c+dc] = 1, -1
                fine.append(filt(a))
    for r in (0, 5, 10):
        for c in (0, 5, 10):
            for dr, dc in ((3, 0), (0, 3)):
                a = np.zeros((16, 16))
                a[r:r+3, c:c+3] += 1/9
                a[r+dr:r+dr+3, c+dc:c+dc+3] -= 1/9
                meso.append(filt(a))

    px, py, p2 = new(), new(), new()
    regions = [new() for _ in range(6)]
    for r in range(14):
        for c in range(14):
            j = 14*r + c
            X, Y = c-6.5, r-6.5
            x, depth = X/7, (r+0.5)/14
            ps[j, [px, py, p2]] = (X, Y, X*X+Y*Y)
            width = 0.095 + 0.85*depth
            fan = -0.5*(max(0.0, abs(x)-width)/(0.07+0.04*depth))**2
            fan -= 0.5*(max(0.0, depth-0.90)/0.07)**2
            for i, (z, sz, side) in enumerate((
                (0.55, 0.34, 0), (0.29, 0.15, 0), (0.54, 0.16, 0),
                (0.78, 0.14, 0), (0.57, 0.24, -1), (0.57, 0.24, 1)
            )):
                prior = fan - 0.5*((depth-z)/sz)**2
                if side:
                    prior -= 0.5*((x-side*0.60*width)/(0.13+0.14*depth))**2
                ps[j, regions[i]] = prior

    def attention(b, axis, head, dot, values):
        p = f"blocks.{b}.attn_{axis}."
        mat, bias, proj = w[p+"qkv.weight"], w[p+"qkv.bias"], w[p+"proj.weight"]
        off = 64*head
        assert len(dot) <= 64 and len(values) <= 64
        for u, (q, intercept, k) in enumerate(dot):
            bias[off+u] = 8*intercept
            for i, a in q:
                mat[off+u, i] += 8*a
            for i, a in k:
                mat[384+off+u, i] += a
        for u, (dest, v) in enumerate(values):
            for i, a in v:
                mat[768+off+u, i] += a
            proj[dest, off+u] = 1

    def local(sigma, dx=0, dy=0):
        h = 1/(sigma*sigma)
        return [
            ([(px, h)], dx*h, one(px)), ([(py, h)], dy*h, one(py)),
            ([], 1, [(p2, -0.5*h), (regions[0], 0.45)])
        ]

    used = [0]*12

    def hinge(b, dest, expr, intercept, gain, coeff):
        n = used[b]
        used[b] += 1
        assert n < 1536
        p = f"blocks.{b}."
        for i, a in expr:
            w[p+"fc1.weight"][n, i] += gain*a
        w[p+"fc1.bias"][n] = gain*intercept
        w[p+"fc2.weight"][dest, n] = coeff/gain

    def ramp(b, dest, expr, lo, hi, weight=1.0):
        s = hi-lo
        hinge(b, dest, expr, -lo, 6/s, weight/s)
        hinge(b, dest, expr, -hi, 6/s, -weight/s)

    def absolute(b, dest, expr, weight=1.0, gain=110):
        hinge(b, dest, expr, 0, gain, weight)
        hinge(b, dest, [(i, -a) for i, a in expr], 0, gain, weight)

    def linear(b, dest, expr):
        hinge(b, dest, expr, 0, 1, 1)
        hinge(b, dest, [(i, -a) for i, a in expr], 0, 1, -1)

    tmu, tt = new(), [new() for _ in tiles]
    attention(0, "temporal", 0, [], [(tmu, one(mu))] +
              [(j, one(i)) for j, i in zip(tt, tiles)])
    extremes = []
    for axis in range(2):
        for h, sign in enumerate((1, -1)):
            j = new()
            attention(0, "temporal", 1+2*axis+h,
                      [([], 1, [(steps[axis], sign*13)])],
                      [(j, one(steps[axis]))])
            extremes.append(j)

    nb = []
    for h, (dx, dy, sig) in enumerate(((0, 0, 1.45), (-1.3, 0, 0.78),
                                        (1.3, 0, 0.78), (0, -1.3, 0.78),
                                        (0, 1.3, 0.78))):
        j = new()
        nb.append(j)
        attention(0, "spatial", h, local(sig, dx, dy), [(j, one(mu))])
    flicker = new()
    attention(0, "spatial", 5, [([], 1, one(regions[0]))],
              [(flicker, [(mu, 1), (tmu, -1)])])

    dark, tissue, black, hot = [new() for _ in range(4)]
    spread, oriented, curved, grain, detail = [new() for _ in range(5)]
    motion1, motion2, motion8, gradient = [new() for _ in range(4)]
    for i, ti in zip(tiles, tt):
        ramp(0, dark, [(i, -1)], -0.165, -0.080, 1/16)
        ramp(0, tissue, one(i), 0.175, 0.30, 1/16)
        ramp(0, black, [(i, -1)], -0.034, -0.008, 1/16)
        ramp(0, hot, one(i), 0.76, 0.93, 1/16)
        absolute(0, spread, [(i, 1), (mu, -1)], 1/16)
        absolute(0, motion1, [(i, 1), (ti, -1), (flicker, -1)], 1/16)
        absolute(0, motion2, [(i, 1), (ti, -1), (mu, -1), (tmu, 1)], 1/16)
    for k in (0, 2, 8, 10):
        cell = [k, k+1, k+4, k+5]
        absolute(0, motion8, [(tiles[i], .25) for i in cell] +
                 [(tt[i], -.25) for i in cell] + [(flicker, -1)], .25)
    for bank, dest in ((steps+lines, oriented), (arcs, curved),
                       (fine, grain), (meso, detail)):
        for i in bank:
            absolute(0, dest, one(i), 1/len(bank))
    for i in nb[1:]:
        absolute(0, gradient, [(i, 1), (mu, -1)], 0.18)
    for i, j in ((nb[1], nb[2]), (nb[3], nb[4])):
        absolute(0, gradient, [(i, 1), (j, -1)], 0.14)

    # Contrast continuity: two nearby parallel differences should have
    # matching polarity at a boundary. Uncorrelated speckle contributes
    # little on average to |A+B| - |A-B|, even when |A| is substantial.
    continuity = new()
    for r in range(3):
        for c in range(3):
            a = 4*r+c
            for u, v in ((1, 4), (4, 1)):
                g1 = [(tiles[a+u], 1), (tiles[a], -1)]
                g2 = [(tiles[a+v+u], 1), (tiles[a+v], -1)]
                absolute(0, continuity, g1+g2, 1/36)
                absolute(0, continuity, g1+[(i, -k) for i, k in g2], -1/36)

    ld, lt = new(), new()
    attention(1, "spatial", 0, local(1.40), [(ld, one(dark)), (lt, one(tissue))])

    # Soft bright and dark references in the same anatomical neighborhood.
    # Pool texture with the identical attention weights so that texture
    # separation is measured at the selected walls and lumen, respectively.
    crest, floor, wall_detail, blood_detail, blood_spread = [new() for _ in range(5)]
    upper = [(mu, 1), (spread, .80)]
    attention(1, "spatial", 1, local(1.65) +
              [([], 1, [(mu, 9), (spread, 6), (hot, -2)])],
              [(crest, upper), (wall_detail, one(detail))])
    attention(1, "spatial", 2, local(1.65) +
              [([], 1, [(mu, -10), (nb[0], 1.5)])],
              [(floor, one(mu)), (blood_detail, one(detail)),
               (blood_spread, one(spread))])

    interface, clarity, layout, sharp, noise, moving = [new() for _ in range(6)]
    linear(1, interface, one(ld))
    hinge(1, interface, [(ld, 1), (lt, -1)], 0, 95, -1)
    ramp(1, clarity, [(spread, .46), (oriented, .34), (curved, .20)], .018, .093)
    ramp(1, layout, one(gradient), .022, .145)
    ramp(1, sharp, [(detail, .80), (curved, .20)], .016, .085)
    ramp(1, noise, [(grain, 1), (detail, -.85), (spread, -.40)], .035, .15)
    ramp(1, moving, [(motion1, .34), (motion8, .30), (motion2, .26),
                     (extremes[0], .05), (extremes[1], -.05),
                     (extremes[2], .05), (extremes[3], -.05)], .009, .060)

    span, lumen, wall, organized, texture_sep = [new() for _ in range(5)]
    ramp(1, span, [(crest, 1), (floor, -1.28), (blood_spread, -.7)], .045, .245)
    ramp(1, lumen, [(crest, 1), (mu, -1.30), (spread, -.80), (grain, -.45)],
         .030, .195)
    ramp(1, wall, [(mu, 1), (spread, .82), (oriented, .48),
                   (floor, -1.25), (blood_spread, -.50)], .030, .180)
    ramp(1, organized, [(oriented, .57), (curved, .28), (continuity, .85),
                        (gradient, .13), (grain, -.25), (mu, -.050)], .009, .087)
    ramp(1, texture_sep, [(wall_detail, 1), (blood_detail, -1.25)], .004, .055)

    # Sample wall evidence on opposing sides, along three axes. A dark
    # center next to visible walls is useful; a black patch in an entirely
    # shadowed region should not produce the same chamber evidence.
    sides = []
    for h, (dx, dy) in enumerate(((-1.6, 0), (1.6, 0), (0, -1.6),
                                  (0, 1.6), (-1.15, -1.15), (1.15, 1.15))):
        j = new()
        sides.append(j)
        attention(2, "spatial", h, local(1.0, dx, dy),
                  [(j, [(wall, .76), (organized, .24)])])

    paired, boundary, live_edge = new(), new(), new()
    for i in (0, 2, 4):
        hinge(2, paired, [(lumen, 1), (sides[i], .5), (sides[i+1], .5)],
              -.98, 24, 1/3)
    hinge(2, boundary, [(wall, 1), (organized, 1)], -.98, 24, 1)
    hinge(2, live_edge, [(moving, 1), (organized, .72), (wall, .28)], -.98, 24, 1)

    sources = [tissue, dark, interface, clarity, layout, sharp, moving, black, hot,
               noise, span, paired, boundary, live_edge, organized, texture_sep]
    summaries, scores = [], []
    for h in range(6):
        row = [new() for _ in sources]
        summaries.append(row)
        attention(3, "spatial", h, [([], 1, one(regions[h]))],
                  [(j, one(i)) for j, i in zip(row, sources)])
        s = new()
        scores.append(s)
        # Absolute appearance and relative boundary definition are partially
        # independent. Bound both branches before combining across regions.
        for i, lo, hi, a in zip(
            row[:10],
            (.045, .05, .025, .14, .15, .13, .07, .34, .045, .08),
            (.26,  .31, .185, .55, .55, .55, .44, .78, .32,  .43),
            (.18,  .12, .20,  .20, .10, .13, .07, -.25, -.26, -.25)
        ):
            ramp(3, s, one(i), lo, hi, .60*a)
        if h == 0:
            ramp(3, s, [(row[1], -1)], -.085, -.015, -.10)
        for i, lo, hi, a in zip(
            row[10:],
            (.16, .025, .042, .028, .12, .10),
            (.76, .270, .340, .290, .56, .63),
            (.21, .22, .23, .08, .17, .09)
        ):
            ramp(3, s, one(i), lo, hi, .40*a)

    expr = list(zip(scores, (.43, .09, .16, .14, .09, .09)))
    avg, low = new(), new()
    attention(4, "temporal", 0, [], [(avg, expr)])
    attention(4, "temporal", 1, [([], 1, [(i, -5*a) for i, a in expr])],
              [(low, expr)])
    score = new()
    linear(4, score, [(avg, .84), (low, .16)])
    lb, rb = summaries[4][7], summaries[5][7]
    for i, j in ((lb, rb), (rb, lb)):
        ramp(4, score, [(i, 1), (j, -1)], .32, .75, -.060)
    ramp(4, score, [(summaries[3][7], 1), (summaries[2][7], -1)],
         .32, .78, -.045)

    # Modestly lower the crossover rather than reversing the ranking or
    # treating the previous round's hard class counts as probability labels.
    hw[:, score] = (3.5, -3.5)
    hb[:] = (-3.5*.497, 3.5*.497)
    return w
```

</details>

## Round 2

<details><summary>Prompt</summary>

Results of round 1 (you have 4 more revision(s) after this one).

We ran the network from your last reply on 160 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `quality`: balanced accuracy 0.650 (chance 0.500), accuracy 0.650
AUROC of your `bad` probability: 0.725 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.650                          80
bad              0.650                          80
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      52            28
bad                       28            52

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # Keep the previous gain, coverage, and motion cues. The new branch asks
    # a different question: from a plausible chamber interior, how clearly
    # can one see opposing borders? Selecting the interior by content avoids
    # assuming the same chamber position in every view.
    w = {}

    def zeros(key, shape):
        w[key] = np.zeros(shape, dtype=np.float32)
        return w[key]

    ps = zeros("pos_spatial", (196, 384))
    pt = zeros("pos_temporal", (16, 384))
    pe = zeros("patch_embed.weight", (384, 256))
    zeros("patch_embed.bias", (384,))
    for b in range(12):
        p = f"blocks.{b}."
        for a in ("attn_temporal.", "attn_spatial."):
            zeros(p+a+"qkv.weight", (1152, 384))
            zeros(p+a+"qkv.bias", (1152,))
            zeros(p+a+"proj.weight", (384, 384))
            zeros(p+a+"proj.bias", (384,))
        zeros(p+"fc1.weight", (1536, 384))
        zeros(p+"fc1.bias", (1536,))
        zeros(p+"fc2.weight", (384, 1536))
        zeros(p+"fc2.bias", (384,))
    hw = zeros("heads.quality.weight", (2, 384))
    hb = zeros("heads.quality.bias", (2,))

    cursor = 0

    def new():
        nonlocal cursor
        i = cursor
        cursor += 1
        assert cursor <= 384
        return i

    def one(i):
        return [(i, 1.0)]

    def filt(a):
        i = new()
        pe[i] = np.asarray(a, dtype=np.float32).reshape(256)
        return i

    def contrast(a):
        a = a.astype(np.float64)
        a = a - a.mean()
        return filt(a / np.maximum(a, 0).sum())

    mu = filt(np.full((16, 16), 1/256))
    tiles = []
    for r in range(4):
        for c in range(4):
            a = np.zeros((16, 16))
            a[r*4:r*4+4, c*4:c*4+4] = 1/16
            tiles.append(filt(a))

    yy, xx = np.mgrid[:16, :16].astype(np.float64) - 7.5
    steps, lines, arcs, scales = [], [], [], []
    for theta in (0, math.pi/2, math.pi/4, -math.pi/4):
        u = xx*math.cos(theta) + yy*math.sin(theta)
        v = -xx*math.sin(theta) + yy*math.cos(theta)
        steps.append(contrast(np.tanh(u/1.3)))
        for o in (-2.5, 2.5):
            lines.append(contrast(np.exp(-.5*((u-o)/1.65)**2)))
        arcs.append(contrast(np.exp(-.5*((u+1.5-v*v/15)/1.6)**2)))
        # Narrow and broad signed differences at the SAME edge location.
        # A resolved boundary should exhibit concordant polarity at both
        # scales. Fine roughness by itself need not indicate resolution.
        for o in (-3, 0, 3):
            pair = []
            for d, sig in ((1.5, .85), (3.6, 1.25)):
                a = np.exp(-.5*((u-o-d)/sig)**2 - .5*(v/3.9)**2)
                b = np.exp(-.5*((u-o+d)/sig)**2 - .5*(v/3.9)**2)
                pair.append(filt(a/a.sum() - b/b.sum()))
            scales.append(pair)
    radius = np.hypot(xx, yy)
    arcs.extend((contrast(np.exp(-.5*(radius/3.2)**2)),
                 contrast(np.exp(-.5*((radius-5.2)/1.45)**2))))

    fine, meso = [], []
    for r in (1, 4, 8, 12):
        for c in (1, 5, 9, 13):
            for dr, dc in ((1, 0), (0, 1)):
                a = np.zeros((16, 16))
                a[r, c], a[r+dr, c+dc] = 1, -1
                fine.append(filt(a))
    for r in (0, 5, 10):
        for c in (0, 5, 10):
            for dr, dc in ((3, 0), (0, 3)):
                a = np.zeros((16, 16))
                a[r:r+3, c:c+3] += 1/9
                a[r+dr:r+dr+3, c+dc:c+dc+3] -= 1/9
                meso.append(filt(a))

    px, py, p2, ts, ts2 = [new() for _ in range(5)]
    pt[:, ts] = np.arange(16) - 7.5
    pt[:, ts2] = pt[:, ts]**2
    regions = [new() for _ in range(6)]
    for r in range(14):
        for c in range(14):
            j = 14*r+c
            X, Y = c-6.5, r-6.5
            x, depth = X/7, (r+.5)/14
            ps[j, [px, py, p2]] = (X, Y, X*X+Y*Y)
            width = .095+.85*depth
            fan = -.5*(max(0., abs(x)-width)/(.07+.04*depth))**2
            fan -= .5*(max(0., depth-.90)/.07)**2
            for i, (z, sz, side) in enumerate((
                (.55, .34, 0), (.29, .15, 0), (.54, .16, 0),
                (.78, .14, 0), (.57, .24, -1), (.57, .24, 1)
            )):
                prior = fan - .5*((depth-z)/sz)**2
                if side:
                    prior -= .5*((x-side*.60*width)/(.13+.14*depth))**2
                ps[j, regions[i]] = prior

    def attention(b, axis, head, dot, values):
        p = f"blocks.{b}.attn_{axis}."
        mat, bias, proj = w[p+"qkv.weight"], w[p+"qkv.bias"], w[p+"proj.weight"]
        off = 64*head
        assert len(dot) <= 64 and len(values) <= 64
        for u, (q, intercept, k) in enumerate(dot):
            bias[off+u] = 8*intercept
            for i, a in q:
                mat[off+u, i] += 8*a
            for i, a in k:
                mat[384+off+u, i] += a
        for u, (dest, v) in enumerate(values):
            for i, a in v:
                mat[768+off+u, i] += a
            proj[dest, off+u] = 1

    def local(sigma, dx=0., dy=0.):
        h = 1/(sigma*sigma)
        return [([(px, h)], dx*h, one(px)), ([(py, h)], dy*h, one(py)),
                ([], 1, [(p2, -.5*h), (regions[0], .45)])]

    used = [0]*12

    def hinge(b, dest, expr, intercept, gain, coeff):
        n = used[b]
        used[b] += 1
        assert n < 1536
        p = f"blocks.{b}."
        for i, a in expr:
            w[p+"fc1.weight"][n, i] += gain*a
        w[p+"fc1.bias"][n] = gain*intercept
        w[p+"fc2.weight"][dest, n] = coeff/gain

    def ramp(b, dest, expr, lo, hi, weight=1.):
        s = hi-lo
        hinge(b, dest, expr, -lo, 6/s, weight/s)
        hinge(b, dest, expr, -hi, 6/s, -weight/s)

    def absolute(b, dest, expr, weight=1., gain=110.):
        hinge(b, dest, expr, 0, gain, weight)
        hinge(b, dest, [(i, -a) for i, a in expr], 0, gain, weight)

    def linear(b, dest, expr):
        hinge(b, dest, expr, 0, 1, 1)
        hinge(b, dest, [(i, -a) for i, a in expr], 0, 1, -1)

    tmu, tt = new(), [new() for _ in tiles]
    attention(0, "temporal", 0, [], [(tmu, one(mu))] +
              [(j, one(i)) for i, j in zip(tiles, tt)])
    extremes = []
    for axis in range(2):
        for h, sign in enumerate((1, -1)):
            j = new()
            attention(0, "temporal", 1+2*axis+h,
                      [([], 1, [(steps[axis], sign*13)])], [(j, one(steps[axis]))])
            extremes.append(j)

    nb = []
    for h, (dx, dy, sig) in enumerate(((0, 0, 1.45), (-1.3, 0, .78),
                                        (1.3, 0, .78), (0, -1.3, .78),
                                        (0, 1.3, .78))):
        j = new()
        nb.append(j)
        attention(0, "spatial", h, local(sig, dx, dy), [(j, one(mu))])
    flicker = new()
    attention(0, "spatial", 5, [([], 1, one(regions[0]))],
              [(flicker, [(mu, 1), (tmu, -1)])])

    dark, tissue, black, hot = [new() for _ in range(4)]
    spread, oriented, curved, grain, detail = [new() for _ in range(5)]
    motion1, motion2, motion8, gradient = [new() for _ in range(4)]
    for i, ti in zip(tiles, tt):
        ramp(0, dark, [(i, -1)], -.165, -.080, 1/16)
        ramp(0, tissue, one(i), .175, .30, 1/16)
        ramp(0, black, [(i, -1)], -.034, -.008, 1/16)
        ramp(0, hot, one(i), .76, .93, 1/16)
        absolute(0, spread, [(i, 1), (mu, -1)], 1/16)
        absolute(0, motion1, [(i, 1), (ti, -1), (flicker, -1)], 1/16)
        absolute(0, motion2, [(i, 1), (ti, -1), (mu, -1), (tmu, 1)], 1/16)
    for k in (0, 2, 8, 10):
        cell = [k, k+1, k+4, k+5]
        absolute(0, motion8, [(tiles[i], .25) for i in cell] +
                 [(tt[i], -.25) for i in cell]+[(flicker, -1)], .25)
    for bank, dest in ((steps+lines, oriented), (arcs, curved),
                       (fine, grain), (meso, detail)):
        for i in bank:
            absolute(0, dest, one(i), 1/len(bank))
    for i in nb[1:]:
        absolute(0, gradient, [(i, 1), (mu, -1)], .18)
    for i, j in ((nb[1], nb[2]), (nb[3], nb[4])):
        absolute(0, gradient, [(i, 1), (j, -1)], .14)

    continuity, agree, broad = new(), new(), new()
    for r in range(3):
        for c in range(3):
            a = 4*r+c
            for u, v in ((1, 4), (4, 1)):
                g1 = [(tiles[a+u], 1), (tiles[a], -1)]
                g2 = [(tiles[a+v+u], 1), (tiles[a+v], -1)]
                absolute(0, continuity, g1+g2, 1/36)
                absolute(0, continuity, g1+[(i, -v) for i, v in g2], -1/36)
    for inner, outer in scales:
        absolute(0, agree, [(inner, 1), (outer, 1)], .5/len(scales))
        absolute(0, agree, [(inner, 1), (outer, -1)], -.5/len(scales))
        absolute(0, broad, one(outer), 1/len(scales))

    ld, lt = new(), new()
    attention(1, "spatial", 0, local(1.4), [(ld, one(dark)), (lt, one(tissue))])
    crest, floor, wall_detail, blood_detail, blood_spread = [new() for _ in range(5)]
    upper = [(mu, 1), (spread, .80)]
    attention(1, "spatial", 1, local(1.65) +
              [([], 1, [(mu, 9), (spread, 6), (hot, -2)])],
              [(crest, upper), (wall_detail, one(detail))])
    attention(1, "spatial", 2, local(1.65) +
              [([], 1, [(mu, -10), (nb[0], 1.5)])],
              [(floor, one(mu)), (blood_detail, one(detail)), (blood_spread, one(spread))])

    interface, clarity, layout, sharp, noise, moving = [new() for _ in range(6)]
    linear(1, interface, one(ld))
    hinge(1, interface, [(ld, 1), (lt, -1)], 0, 95, -1)
    ramp(1, clarity, [(spread, .46), (oriented, .34), (curved, .20)], .018, .093)
    ramp(1, layout, one(gradient), .022, .145)
    ramp(1, sharp, [(detail, .80), (curved, .20)], .016, .085)
    ramp(1, noise, [(grain, 1), (detail, -.85), (spread, -.40)], .035, .15)
    ramp(1, moving, [(motion1, .34), (motion8, .30), (motion2, .26),
                     (extremes[0], .05), (extremes[1], -.05),
                     (extremes[2], .05), (extremes[3], -.05)], .009, .060)

    span, lumen, wall, organized, texture_sep = [new() for _ in range(5)]
    ramp(1, span, [(crest, 1), (floor, -1.28), (blood_spread, -.7)], .045, .245)
    ramp(1, lumen, [(crest, 1), (mu, -1.30), (spread, -.80), (grain, -.45)],
         .030, .195)
    ramp(1, wall, [(mu, 1), (spread, .82), (oriented, .48),
                   (floor, -1.25), (blood_spread, -.50)], .030, .180)
    ramp(1, organized, [(oriented, .57), (curved, .28), (continuity, .85),
                        (gradient, .13), (grain, -.25), (mu, -.050)], .009, .087)
    ramp(1, texture_sep, [(wall_detail, 1), (blood_detail, -1.25)], .004, .055)
    acuity, coherent_move = new(), new()
    ramp(1, acuity, [(agree, 1), (broad, -.23), (continuity, .24),
                     (grain, -.08)], .003, .046)
    ramp(1, coherent_move, [(motion8, .75), (motion1, .25), (motion2, -.66),
                            (mu, -.020)], .003, .043)

    sides = []
    for h, (dx, dy) in enumerate(((-1.6, 0), (1.6, 0), (0, -1.6),
                                  (0, 1.6), (-1.15, -1.15), (1.15, 1.15))):
        j = new()
        sides.append(j)
        attention(2, "spatial", h, local(1., dx, dy),
                  [(j, [(wall, .76), (organized, .24)])])
    paired, boundary, live_edge = new(), new(), new()
    for i in (0, 2, 4):
        hinge(2, paired, [(lumen, 1), (sides[i], .5), (sides[i+1], .5)],
              -.98, 24, 1/3)
    hinge(2, boundary, [(wall, 1), (organized, 1)], -.98, 24, 1)
    hinge(2, live_edge, [(moving, 1), (organized, .72), (wall, .28)], -.98, 24, 1)

    # Signed, inward-looking reference for each candidate wall. The proximal
    # tissue sample is on the chamber side when the direction is correct.
    directions = [(1., 0.), (-1., 0.), (.5, .866), (-.5, -.866),
                  (-.5, .866), (.5, -.866)]
    rims = []
    for dx, dy in directions:
        rim = new()
        rims.append(rim)
        norm = abs(dx)+abs(dy)
        ix, iy = nb[1 if dx > 0 else 2], nb[3 if dy > 0 else 4]
        ramp(2, rim, [(mu, 1), (ix, -abs(dx)/norm), (iy, -abs(dy)/norm),
                      (steps[0], .32*dx), (steps[1], .32*dy), (spread, .45),
                      (grain, -.22)], .014, .158)

    sources = [tissue, dark, interface, clarity, layout, sharp, moving, black,
               hot, noise, span, paired, boundary, live_edge, organized, texture_sep]
    summaries, scores = [], []
    for h in range(6):
        row = [new() for _ in sources]
        summaries.append(row)
        attention(3, "spatial", h, [([], 1, one(regions[h]))],
                  [(j, one(i)) for j, i in zip(row, sources)])
        s = new()
        scores.append(s)
        for i, lo, hi, a in zip(
            row[:10],
            (.045, .05, .025, .14, .15, .13, .07, .34, .045, .08),
            (.26, .31, .185, .55, .55, .55, .44, .78, .32, .43),
            (.18, .12, .20, .20, .10, .13, .07, -.25, -.26, -.25)
        ):
            ramp(3, s, one(i), lo, hi, .60*a)
        if h == 0:
            ramp(3, s, [(row[1], -1)], -.085, -.015, -.10)
        for i, lo, hi, a in zip(
            row[10:],
            (.16, .025, .042, .028, .12, .10),
            (.76, .270, .340, .290, .56, .63),
            (.21, .22, .23, .08, .17, .09)
        ):
            ramp(3, s, one(i), lo, hi, .40*a)

    expr = list(zip(scores, (.43, .09, .16, .14, .09, .09)))
    avg, low = new(), new()
    attention(4, "temporal", 0, [], [(avg, expr)])
    attention(4, "temporal", 1, [([], 1, [(i, -5*a) for i, a in expr])],
              [(low, expr)])
    baseline = new()
    linear(4, baseline, [(avg, .84), (low, .16)])
    lb, rb = summaries[4][7], summaries[5][7]
    for i, j in ((lb, rb), (rb, lb)):
        ramp(4, baseline, [(i, 1), (j, -1)], .32, .75, -.060)
    ramp(4, baseline, [(summaries[3][7], 1), (summaries[2][7], -1)],
         .32, .78, -.045)

    rays = []
    for h, (dx, dy) in enumerate(directions):
        echo, polarity, definition = new(), new(), new()
        rim = rims[h]
        attention(4, "spatial", h, local(.90, 2.35*dx, 2.35*dy) +
                  [([], 1, [(mu, 3.5), (spread, 3), (rim, 1.7),
                            (organized, .55), (hot, -1.5)])],
                  [(echo, [(mu, 1), (spread, .58)]), (polarity, one(rim)),
                   (definition, [(acuity, .64), (organized, .36)])])
        j = new()
        rays.append(j)
        # The high side must be brighter than the upper part of the local
        # blood distribution; uniformly bright clutter should not qualify.
        ramp(4, j, [(echo, 1), (mu, -1.25), (spread, -.82), (grain, -.30)],
             .021, .215, .70)
        linear(4, j, [(polarity, .18), (definition, .12)])

    enclosure = new()
    linear(5, enclosure, [(i, 1/6) for i in rays])
    for k in (0, 2, 4):
        absolute(5, enclosure, [(rays[k], 1), (rays[k+1], -1)], -.13, 40)

    # Separately assess border definition where the walls are, rather than
    # expecting high spatial frequencies everywhere inside the sector.
    wallscores = []
    for h in range(6):
        j = new()
        wallscores.append(j)
        key = [(regions[h], 1), (boundary, 1.20), (wall, .72),
               (interface, .60), (hot, -1.6)]
        attention(5, "spatial", h, [([], 1, key)],
                  [(j, [(acuity, .53), (organized, .27), (coherent_move, .20),
                        (noise, -.22)])])

    persistent = new()
    attention(6, "temporal", 0,
              [([(ts, .55)], 0, one(ts)), ([], 1, [(ts2, -.275)])],
              [(persistent, one(enclosure))])

    zonal = []
    for h in range(6):
        j, z = new(), new()
        zonal.append(z)
        key = [(regions[h], 1), (lumen, 1.45), (ld, .72), (mu, -2.0),
               (black, -.32), (persistent, 1.10)]
        attention(6, "spatial", h, [([], 1, key)],
                  [(j, [(enclosure, .77), (persistent, .23)])])
        ramp(6, z, one(j), .22, .83, .68)
        ramp(6, z, one(wallscores[h]), .18, .73, .32)

    border_score = new()
    linear(7, border_score, list(zip(zonal, (.38, .115, .18, .125, .10, .10))))
    # Preserve the previous crossover for the baseline branch. Opposite
    # rows mix the two signed margins without introducing a class prior.
    hw[0, baseline], hw[0, border_score] = 3.5*.67, 3.5*.33
    hw[1] = -hw[0]
    bias = -3.5*(.67*.497 + .33*.50)
    hb[:] = (bias, -bias)
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `quality`: balanced accuracy 0.669 (chance 0.500), accuracy 0.669
AUROC of your `bad` probability: 0.738 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.512                          55
bad              0.825                         105
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      41            39
bad                       14            66
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # Keep the previous gain, coverage, and motion cues. The new branch asks
    # a different question: from a plausible chamber interior, how clearly
    # can one see opposing borders? Selecting the interior by content avoids
    # assuming the same chamber position in every view.
    w = {}

    def zeros(key, shape):
        w[key] = np.zeros(shape, dtype=np.float32)
        return w[key]

    ps = zeros("pos_spatial", (196, 384))
    pt = zeros("pos_temporal", (16, 384))
    pe = zeros("patch_embed.weight", (384, 256))
    zeros("patch_embed.bias", (384,))
    for b in range(12):
        p = f"blocks.{b}."
        for a in ("attn_temporal.", "attn_spatial."):
            zeros(p+a+"qkv.weight", (1152, 384))
            zeros(p+a+"qkv.bias", (1152,))
            zeros(p+a+"proj.weight", (384, 384))
            zeros(p+a+"proj.bias", (384,))
        zeros(p+"fc1.weight", (1536, 384))
        zeros(p+"fc1.bias", (1536,))
        zeros(p+"fc2.weight", (384, 1536))
        zeros(p+"fc2.bias", (384,))
    hw = zeros("heads.quality.weight", (2, 384))
    hb = zeros("heads.quality.bias", (2,))

    cursor = 0

    def new():
        nonlocal cursor
        i = cursor
        cursor += 1
        assert cursor <= 384
        return i

    def one(i):
        return [(i, 1.0)]

    def filt(a):
        i = new()
        pe[i] = np.asarray(a, dtype=np.float32).reshape(256)
        return i

    def contrast(a):
        a = a.astype(np.float64)
        a = a - a.mean()
        return filt(a / np.maximum(a, 0).sum())

    mu = filt(np.full((16, 16), 1/256))
    tiles = []
    for r in range(4):
        for c in range(4):
            a = np.zeros((16, 16))
            a[r*4:r*4+4, c*4:c*4+4] = 1/16
            tiles.append(filt(a))

    yy, xx = np.mgrid[:16, :16].astype(np.float64) - 7.5
    steps, lines, arcs, scales = [], [], [], []
    for theta in (0, math.pi/2, math.pi/4, -math.pi/4):
        u = xx*math.cos(theta) + yy*math.sin(theta)
        v = -xx*math.sin(theta) + yy*math.cos(theta)
        steps.append(contrast(np.tanh(u/1.3)))
        for o in (-2.5, 2.5):
            lines.append(contrast(np.exp(-.5*((u-o)/1.65)**2)))
        arcs.append(contrast(np.exp(-.5*((u+1.5-v*v/15)/1.6)**2)))
        # Narrow and broad signed differences at the SAME edge location.
        # A resolved boundary should exhibit concordant polarity at both
        # scales. Fine roughness by itself need not indicate resolution.
        for o in (-3, 0, 3):
            pair = []
            for d, sig in ((1.5, .85), (3.6, 1.25)):
                a = np.exp(-.5*((u-o-d)/sig)**2 - .5*(v/3.9)**2)
                b = np.exp(-.5*((u-o+d)/sig)**2 - .5*(v/3.9)**2)
                pair.append(filt(a/a.sum() - b/b.sum()))
            scales.append(pair)
    radius = np.hypot(xx, yy)
    arcs.extend((contrast(np.exp(-.5*(radius/3.2)**2)),
                 contrast(np.exp(-.5*((radius-5.2)/1.45)**2))))

    fine, meso = [], []
    for r in (1, 4, 8, 12):
        for c in (1, 5, 9, 13):
            for dr, dc in ((1, 0), (0, 1)):
                a = np.zeros((16, 16))
                a[r, c], a[r+dr, c+dc] = 1, -1
                fine.append(filt(a))
    for r in (0, 5, 10):
        for c in (0, 5, 10):
            for dr, dc in ((3, 0), (0, 3)):
                a = np.zeros((16, 16))
                a[r:r+3, c:c+3] += 1/9
                a[r+dr:r+dr+3, c+dc:c+dc+3] -= 1/9
                meso.append(filt(a))

    px, py, p2, ts, ts2 = [new() for _ in range(5)]
    pt[:, ts] = np.arange(16) - 7.5
    pt[:, ts2] = pt[:, ts]**2
    regions = [new() for _ in range(6)]
    for r in range(14):
        for c in range(14):
            j = 14*r+c
            X, Y = c-6.5, r-6.5
            x, depth = X/7, (r+.5)/14
            ps[j, [px, py, p2]] = (X, Y, X*X+Y*Y)
            width = .095+.85*depth
            fan = -.5*(max(0., abs(x)-width)/(.07+.04*depth))**2
            fan -= .5*(max(0., depth-.90)/.07)**2
            for i, (z, sz, side) in enumerate((
                (.55, .34, 0), (.29, .15, 0), (.54, .16, 0),
                (.78, .14, 0), (.57, .24, -1), (.57, .24, 1)
            )):
                prior = fan - .5*((depth-z)/sz)**2
                if side:
                    prior -= .5*((x-side*.60*width)/(.13+.14*depth))**2
                ps[j, regions[i]] = prior

    def attention(b, axis, head, dot, values):
        p = f"blocks.{b}.attn_{axis}."
        mat, bias, proj = w[p+"qkv.weight"], w[p+"qkv.bias"], w[p+"proj.weight"]
        off = 64*head
        assert len(dot) <= 64 and len(values) <= 64
        for u, (q, intercept, k) in enumerate(dot):
            bias[off+u] = 8*intercept
            for i, a in q:
                mat[off+u, i] += 8*a
            for i, a in k:
                mat[384+off+u, i] += a
        for u, (dest, v) in enumerate(values):
            for i, a in v:
                mat[768+off+u, i] += a
            proj[dest, off+u] = 1

    def local(sigma, dx=0., dy=0.):
        h = 1/(sigma*sigma)
        return [([(px, h)], dx*h, one(px)), ([(py, h)], dy*h, one(py)),
                ([], 1, [(p2, -.5*h), (regions[0], .45)])]

    used = [0]*12

    def hinge(b, dest, expr, intercept, gain, coeff):
        n = used[b]
        used[b] += 1
        assert n < 1536
        p = f"blocks.{b}."
        for i, a in expr:
            w[p+"fc1.weight"][n, i] += gain*a
        w[p+"fc1.bias"][n] = gain*intercept
        w[p+"fc2.weight"][dest, n] = coeff/gain

    def ramp(b, dest, expr, lo, hi, weight=1.):
        s = hi-lo
        hinge(b, dest, expr, -lo, 6/s, weight/s)
        hinge(b, dest, expr, -hi, 6/s, -weight/s)

    def absolute(b, dest, expr, weight=1., gain=110.):
        hinge(b, dest, expr, 0, gain, weight)
        hinge(b, dest, [(i, -a) for i, a in expr], 0, gain, weight)

    def linear(b, dest, expr):
        hinge(b, dest, expr, 0, 1, 1)
        hinge(b, dest, [(i, -a) for i, a in expr], 0, 1, -1)

    tmu, tt = new(), [new() for _ in tiles]
    attention(0, "temporal", 0, [], [(tmu, one(mu))] +
              [(j, one(i)) for i, j in zip(tiles, tt)])
    extremes = []
    for axis in range(2):
        for h, sign in enumerate((1, -1)):
            j = new()
            attention(0, "temporal", 1+2*axis+h,
                      [([], 1, [(steps[axis], sign*13)])], [(j, one(steps[axis]))])
            extremes.append(j)

    nb = []
    for h, (dx, dy, sig) in enumerate(((0, 0, 1.45), (-1.3, 0, .78),
                                        (1.3, 0, .78), (0, -1.3, .78),
                                        (0, 1.3, .78))):
        j = new()
        nb.append(j)
        attention(0, "spatial", h, local(sig, dx, dy), [(j, one(mu))])
    flicker = new()
    attention(0, "spatial", 5, [([], 1, one(regions[0]))],
              [(flicker, [(mu, 1), (tmu, -1)])])

    dark, tissue, black, hot = [new() for _ in range(4)]
    spread, oriented, curved, grain, detail = [new() for _ in range(5)]
    motion1, motion2, motion8, gradient = [new() for _ in range(4)]
    for i, ti in zip(tiles, tt):
        ramp(0, dark, [(i, -1)], -.165, -.080, 1/16)
        ramp(0, tissue, one(i), .175, .30, 1/16)
        ramp(0, black, [(i, -1)], -.034, -.008, 1/16)
        ramp(0, hot, one(i), .76, .93, 1/16)
        absolute(0, spread, [(i, 1), (mu, -1)], 1/16)
        absolute(0, motion1, [(i, 1), (ti, -1), (flicker, -1)], 1/16)
        absolute(0, motion2, [(i, 1), (ti, -1), (mu, -1), (tmu, 1)], 1/16)
    for k in (0, 2, 8, 10):
        cell = [k, k+1, k+4, k+5]
        absolute(0, motion8, [(tiles[i], .25) for i in cell] +
                 [(tt[i], -.25) for i in cell]+[(flicker, -1)], .25)
    for bank, dest in ((steps+lines, oriented), (arcs, curved),
                       (fine, grain), (meso, detail)):
        for i in bank:
            absolute(0, dest, one(i), 1/len(bank))
    for i in nb[1:]:
        absolute(0, gradient, [(i, 1), (mu, -1)], .18)
    for i, j in ((nb[1], nb[2]), (nb[3], nb[4])):
        absolute(0, gradient, [(i, 1), (j, -1)], .14)

    continuity, agree, broad = new(), new(), new()
    for r in range(3):
        for c in range(3):
            a = 4*r+c
            for u, v in ((1, 4), (4, 1)):
                g1 = [(tiles[a+u], 1), (tiles[a], -1)]
                g2 = [(tiles[a+v+u], 1), (tiles[a+v], -1)]
                absolute(0, continuity, g1+g2, 1/36)
                absolute(0, continuity, g1+[(i, -v) for i, v in g2], -1/36)
    for inner, outer in scales:
        absolute(0, agree, [(inner, 1), (outer, 1)], .5/len(scales))
        absolute(0, agree, [(inner, 1), (outer, -1)], -.5/len(scales))
        absolute(0, broad, one(outer), 1/len(scales))

    ld, lt = new(), new()
    attention(1, "spatial", 0, local(1.4), [(ld, one(dark)), (lt, one(tissue))])
    crest, floor, wall_detail, blood_detail, blood_spread = [new() for _ in range(5)]
    upper = [(mu, 1), (spread, .80)]
    attention(1, "spatial", 1, local(1.65) +
              [([], 1, [(mu, 9), (spread, 6), (hot, -2)])],
              [(crest, upper), (wall_detail, one(detail))])
    attention(1, "spatial", 2, local(1.65) +
              [([], 1, [(mu, -10), (nb[0], 1.5)])],
              [(floor, one(mu)), (blood_detail, one(detail)), (blood_spread, one(spread))])

    interface, clarity, layout, sharp, noise, moving = [new() for _ in range(6)]
    linear(1, interface, one(ld))
    hinge(1, interface, [(ld, 1), (lt, -1)], 0, 95, -1)
    ramp(1, clarity, [(spread, .46), (oriented, .34), (curved, .20)], .018, .093)
    ramp(1, layout, one(gradient), .022, .145)
    ramp(1, sharp, [(detail, .80), (curved, .20)], .016, .085)
    ramp(1, noise, [(grain, 1), (detail, -.85), (spread, -.40)], .035, .15)
    ramp(1, moving, [(motion1, .34), (motion8, .30), (motion2, .26),
                     (extremes[0], .05), (extremes[1], -.05),
                     (extremes[2], .05), (extremes[3], -.05)], .009, .060)

    span, lumen, wall, organized, texture_sep = [new() for _ in range(5)]
    ramp(1, span, [(crest, 1), (floor, -1.28), (blood_spread, -.7)], .045, .245)
    ramp(1, lumen, [(crest, 1), (mu, -1.30), (spread, -.80), (grain, -.45)],
         .030, .195)
    ramp(1, wall, [(mu, 1), (spread, .82), (oriented, .48),
                   (floor, -1.25), (blood_spread, -.50)], .030, .180)
    ramp(1, organized, [(oriented, .57), (curved, .28), (continuity, .85),
                        (gradient, .13), (grain, -.25), (mu, -.050)], .009, .087)
    ramp(1, texture_sep, [(wall_detail, 1), (blood_detail, -1.25)], .004, .055)
    acuity, coherent_move = new(), new()
    ramp(1, acuity, [(agree, 1), (broad, -.23), (continuity, .24),
                     (grain, -.08)], .003, .046)
    ramp(1, coherent_move, [(motion8, .75), (motion1, .25), (motion2, -.66),
                            (mu, -.020)], .003, .043)

    sides = []
    for h, (dx, dy) in enumerate(((-1.6, 0), (1.6, 0), (0, -1.6),
                                  (0, 1.6), (-1.15, -1.15), (1.15, 1.15))):
        j = new()
        sides.append(j)
        attention(2, "spatial", h, local(1., dx, dy),
                  [(j, [(wall, .76), (organized, .24)])])
    paired, boundary, live_edge = new(), new(), new()
    for i in (0, 2, 4):
        hinge(2, paired, [(lumen, 1), (sides[i], .5), (sides[i+1], .5)],
              -.98, 24, 1/3)
    hinge(2, boundary, [(wall, 1), (organized, 1)], -.98, 24, 1)
    hinge(2, live_edge, [(moving, 1), (organized, .72), (wall, .28)], -.98, 24, 1)

    # Signed, inward-looking reference for each candidate wall. The proximal
    # tissue sample is on the chamber side when the direction is correct.
    directions = [(1., 0.), (-1., 0.), (.5, .866), (-.5, -.866),
                  (-.5, .866), (.5, -.866)]
    rims = []
    for dx, dy in directions:
        rim = new()
        rims.append(rim)
        norm = abs(dx)+abs(dy)
        ix, iy = nb[1 if dx > 0 else 2], nb[3 if dy > 0 else 4]
        ramp(2, rim, [(mu, 1), (ix, -abs(dx)/norm), (iy, -abs(dy)/norm),
                      (steps[0], .32*dx), (steps[1], .32*dy), (spread, .45),
                      (grain, -.22)], .014, .158)

    sources = [tissue, dark, interface, clarity, layout, sharp, moving, black,
               hot, noise, span, paired, boundary, live_edge, organized, texture_sep]
    summaries, scores = [], []
    for h in range(6):
        row = [new() for _ in sources]
        summaries.append(row)
        attention(3, "spatial", h, [([], 1, one(regions[h]))],
                  [(j, one(i)) for j, i in zip(row, sources)])
        s = new()
        scores.append(s)
        for i, lo, hi, a in zip(
            row[:10],
            (.045, .05, .025, .14, .15, .13, .07, .34, .045, .08),
            (.26, .31, .185, .55, .55, .55, .44, .78, .32, .43),
            (.18, .12, .20, .20, .10, .13, .07, -.25, -.26, -.25)
        ):
            ramp(3, s, one(i), lo, hi, .60*a)
        if h == 0:
            ramp(3, s, [(row[1], -1)], -.085, -.015, -.10)
        for i, lo, hi, a in zip(
            row[10:],
            (.16, .025, .042, .028, .12, .10),
            (.76, .270, .340, .290, .56, .63),
            (.21, .22, .23, .08, .17, .09)
        ):
            ramp(3, s, one(i), lo, hi, .40*a)

    expr = list(zip(scores, (.43, .09, .16, .14, .09, .09)))
    avg, low = new(), new()
    attention(4, "temporal", 0, [], [(avg, expr)])
    attention(4, "temporal", 1, [([], 1, [(i, -5*a) for i, a in expr])],
              [(low, expr)])
    baseline = new()
    linear(4, baseline, [(avg, .84), (low, .16)])
    lb, rb = summaries[4][7], summaries[5][7]
    for i, j in ((lb, rb), (rb, lb)):
        ramp(4, baseline, [(i, 1), (j, -1)], .32, .75, -.060)
    ramp(4, baseline, [(summaries[3][7], 1), (summaries[2][7], -1)],
         .32, .78, -.045)

    rays = []
    for h, (dx, dy) in enumerate(directions):
        echo, polarity, definition = new(), new(), new()
        rim = rims[h]
        attention(4, "spatial", h, local(.90, 2.35*dx, 2.35*dy) +
                  [([], 1, [(mu, 3.5), (spread, 3), (rim, 1.7),
                            (organized, .55), (hot, -1.5)])],
                  [(echo, [(mu, 1), (spread, .58)]), (polarity, one(rim)),
                   (definition, [(acuity, .64), (organized, .36)])])
        j = new()
        rays.append(j)
        # The high side must be brighter than the upper part of the local
        # blood distribution; uniformly bright clutter should not qualify.
        ramp(4, j, [(echo, 1), (mu, -1.25), (spread, -.82), (grain, -.30)],
             .021, .215, .70)
        linear(4, j, [(polarity, .18), (definition, .12)])

    enclosure = new()
    linear(5, enclosure, [(i, 1/6) for i in rays])
    for k in (0, 2, 4):
        absolute(5, enclosure, [(rays[k], 1), (rays[k+1], -1)], -.13, 40)

    # Separately assess border definition where the walls are, rather than
    # expecting high spatial frequencies everywhere inside the sector.
    wallscores = []
    for h in range(6):
        j = new()
        wallscores.append(j)
        key = [(regions[h], 1), (boundary, 1.20), (wall, .72),
               (interface, .60), (hot, -1.6)]
        attention(5, "spatial", h, [([], 1, key)],
                  [(j, [(acuity, .53), (organized, .27), (coherent_move, .20),
                        (noise, -.22)])])

    persistent = new()
    attention(6, "temporal", 0,
              [([(ts, .55)], 0, one(ts)), ([], 1, [(ts2, -.275)])],
              [(persistent, one(enclosure))])

    zonal = []
    for h in range(6):
        j, z = new(), new()
        zonal.append(z)
        key = [(regions[h], 1), (lumen, 1.45), (ld, .72), (mu, -2.0),
               (black, -.32), (persistent, 1.10)]
        attention(6, "spatial", h, [([], 1, key)],
                  [(j, [(enclosure, .77), (persistent, .23)])])
        ramp(6, z, one(j), .22, .83, .68)
        ramp(6, z, one(wallscores[h]), .18, .73, .32)

    border_score = new()
    linear(7, border_score, list(zip(zonal, (.38, .115, .18, .125, .10, .10))))
    # Preserve the previous crossover for the baseline branch. Opposite
    # rows mix the two signed margins without introducing a class prior.
    hw[0, baseline], hw[0, border_score] = 3.5*.67, 3.5*.33
    hw[1] = -hw[0]
    bias = -3.5*(.67*.497 + .33*.50)
    hb[:] = (bias, -bias)
    return w
```

</details>

## Round 3

<details><summary>Prompt</summary>

Results of round 2 (you have 3 more revision(s) after this one).

We ran the network from your last reply on 160 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `quality`: balanced accuracy 0.669 (chance 0.500), accuracy 0.669
AUROC of your `bad` probability: 0.738 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.512                          55
bad              0.825                         105
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      41            39
bad                       14            66

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # Retain the chamber-to-wall score. Add a complementary test from the
    # border itself: does a resolved intensity step continue along a contour,
    # with distinguishable tissue and blood on its two flanks? Lower the
    # crossover on the retained score, which was conservative for "good".
    w = {}

    def zeros(key, shape):
        w[key] = np.zeros(shape, dtype=np.float32)
        return w[key]

    ps = zeros("pos_spatial", (196, 384))
    pt = zeros("pos_temporal", (16, 384))
    pe = zeros("patch_embed.weight", (384, 256))
    zeros("patch_embed.bias", (384,))
    for b in range(12):
        p = f"blocks.{b}."
        for a in ("attn_temporal.", "attn_spatial."):
            zeros(p+a+"qkv.weight", (1152, 384))
            zeros(p+a+"qkv.bias", (1152,))
            zeros(p+a+"proj.weight", (384, 384))
            zeros(p+a+"proj.bias", (384,))
        zeros(p+"fc1.weight", (1536, 384))
        zeros(p+"fc1.bias", (1536,))
        zeros(p+"fc2.weight", (384, 1536))
        zeros(p+"fc2.bias", (384,))
    hw = zeros("heads.quality.weight", (2, 384))
    hb = zeros("heads.quality.bias", (2,))

    cursor = 0

    def new():
        nonlocal cursor
        i = cursor
        cursor += 1
        assert cursor <= 384
        return i

    def one(i):
        return [(i, 1.)]

    def filt(a):
        i = new()
        pe[i] = np.asarray(a, dtype=np.float32).reshape(256)
        return i

    def contrast(a):
        a = a.astype(np.float64)
        a -= a.mean()
        return filt(a / np.maximum(a, 0).sum())

    mu = filt(np.full((16, 16), 1/256))
    tiles = []
    for r in range(4):
        for c in range(4):
            a = np.zeros((16, 16))
            a[r*4:r*4+4, c*4:c*4+4] = 1/16
            tiles.append(filt(a))

    yy, xx = np.mgrid[:16, :16].astype(np.float64) - 7.5
    angles = (0., math.pi/2, math.pi/4, -math.pi/4)
    steps, lines, arcs, scales = [], [], [], []
    for theta in angles:
        u = xx*math.cos(theta) + yy*math.sin(theta)
        v = -xx*math.sin(theta) + yy*math.cos(theta)
        steps.append(contrast(np.tanh(u/1.3)))
        for o in (-2.5, 2.5):
            lines.append(contrast(np.exp(-.5*((u-o)/1.65)**2)))
        arcs.append(contrast(np.exp(-.5*((u+1.5-v*v/15)/1.6)**2)))
        for o in (-3, 0, 3):
            pair = []
            for d, sig in ((1.5, .85), (3.6, 1.25)):
                a = np.exp(-.5*((u-o-d)/sig)**2 - .5*(v/3.9)**2)
                b = np.exp(-.5*((u-o+d)/sig)**2 - .5*(v/3.9)**2)
                pair.append(filt(a/a.sum() - b/b.sum()))
            scales.append(pair)
    radius = np.hypot(xx, yy)
    arcs.extend((contrast(np.exp(-.5*(radius/3.2)**2)),
                 contrast(np.exp(-.5*((radius-5.2)/1.45)**2))))

    fine, meso = [], []
    for r in (1, 4, 8, 12):
        for c in (1, 5, 9, 13):
            for dr, dc in ((1, 0), (0, 1)):
                a = np.zeros((16, 16))
                a[r, c], a[r+dr, c+dc] = 1, -1
                fine.append(filt(a))
    for r in (0, 5, 10):
        for c in (0, 5, 10):
            for dr, dc in ((3, 0), (0, 3)):
                a = np.zeros((16, 16))
                a[r:r+3, c:c+3] += 1/9
                a[r+dr:r+dr+3, c+dc:c+dc+3] -= 1/9
                meso.append(filt(a))

    px, py, p2, ts, ts2 = [new() for _ in range(5)]
    pt[:, ts] = np.arange(16)-7.5
    pt[:, ts2] = pt[:, ts]**2
    regions = [new() for _ in range(6)]
    nsq = [new() for _ in angles]
    for r in range(14):
        for c in range(14):
            j = 14*r+c
            X, Y = c-6.5, r-6.5
            x, depth = X/7, (r+.5)/14
            ps[j, [px, py, p2]] = (X, Y, X*X+Y*Y)
            for k, theta in enumerate(angles):
                ps[j, nsq[k]] = (X*math.cos(theta)+Y*math.sin(theta))**2
            width = .095+.85*depth
            fan = -.5*(max(0., abs(x)-width)/(.07+.04*depth))**2
            fan -= .5*(max(0., depth-.90)/.07)**2
            for i, (z, sz, side) in enumerate((
                (.55, .34, 0), (.29, .15, 0), (.54, .16, 0),
                (.78, .14, 0), (.57, .24, -1), (.57, .24, 1)
            )):
                prior = fan - .5*((depth-z)/sz)**2
                if side:
                    prior -= .5*((x-side*.60*width)/(.13+.14*depth))**2
                ps[j, regions[i]] = prior

    def attention(b, axis, head, dot, values):
        p = f"blocks.{b}.attn_{axis}."
        mat, bias, proj = w[p+"qkv.weight"], w[p+"qkv.bias"], w[p+"proj.weight"]
        off = 64*head
        assert len(dot) <= 64 and len(values) <= 64
        for u, (q, intercept, k) in enumerate(dot):
            bias[off+u] = 8*intercept
            for i, a in q:
                mat[off+u, i] += 8*a
            for i, a in k:
                mat[384+off+u, i] += a
        for u, (dest, v) in enumerate(values):
            for i, a in v:
                mat[768+off+u, i] += a
            proj[dest, off+u] = 1

    def local(sigma, dx=0., dy=0.):
        h = 1/(sigma*sigma)
        return [([(px, h)], dx*h, one(px)), ([(py, h)], dy*h, one(py)),
                ([], 1, [(p2, -.5*h), (regions[0], .45)])]

    used = [0]*12

    def hinge(b, dest, expr, intercept, gain, coeff):
        n = used[b]
        used[b] += 1
        assert n < 1536
        p = f"blocks.{b}."
        for i, a in expr:
            w[p+"fc1.weight"][n, i] += gain*a
        w[p+"fc1.bias"][n] = gain*intercept
        w[p+"fc2.weight"][dest, n] = coeff/gain

    def ramp(b, dest, expr, lo, hi, weight=1.):
        s = hi-lo
        hinge(b, dest, expr, -lo, 6/s, weight/s)
        hinge(b, dest, expr, -hi, 6/s, -weight/s)

    def absolute(b, dest, expr, weight=1., gain=110.):
        hinge(b, dest, expr, 0, gain, weight)
        hinge(b, dest, [(i, -a) for i, a in expr], 0, gain, weight)

    def linear(b, dest, expr):
        hinge(b, dest, expr, 0, 1, 1)
        hinge(b, dest, [(i, -a) for i, a in expr], 0, 1, -1)

    tmu, tt = new(), [new() for _ in tiles]
    attention(0, "temporal", 0, [], [(tmu, one(mu))] +
              [(j, one(i)) for i, j in zip(tiles, tt)])
    extremes = []
    for axis in range(2):
        for h, sign in enumerate((1, -1)):
            j = new()
            attention(0, "temporal", 1, [], []) if False else None
            attention(0, "temporal", 1+2*axis+h,
                      [([], 1, [(steps[axis], sign*13)])], [(j, one(steps[axis]))])
            extremes.append(j)

    nb = []
    for h, (dx, dy, sig) in enumerate(((0, 0, 1.45), (-1.3, 0, .78),
                                        (1.3, 0, .78), (0, -1.3, .78),
                                        (0, 1.3, .78))):
        j = new()
        nb.append(j)
        attention(0, "spatial", h, local(sig, dx, dy), [(j, one(mu))])
    flicker = new()
    attention(0, "spatial", 5, [([], 1, one(regions[0]))],
              [(flicker, [(mu, 1), (tmu, -1)])])

    dark, tissue, black, hot = [new() for _ in range(4)]
    spread, oriented, curved, grain, detail = [new() for _ in range(5)]
    motion1, motion2, motion8, gradient = [new() for _ in range(4)]
    for i, ti in zip(tiles, tt):
        ramp(0, dark, [(i, -1)], -.165, -.080, 1/16)
        ramp(0, tissue, one(i), .175, .30, 1/16)
        ramp(0, black, [(i, -1)], -.034, -.008, 1/16)
        ramp(0, hot, one(i), .76, .93, 1/16)
        absolute(0, spread, [(i, 1), (mu, -1)], 1/16)
        absolute(0, motion1, [(i, 1), (ti, -1), (flicker, -1)], 1/16)
        absolute(0, motion2, [(i, 1), (ti, -1), (mu, -1), (tmu, 1)], 1/16)
    for k in (0, 2, 8, 10):
        cell = [k, k+1, k+4, k+5]
        absolute(0, motion8, [(tiles[i], .25) for i in cell] +
                 [(tt[i], -.25) for i in cell]+[(flicker, -1)], .25)
    for bank, dest in ((steps+lines, oriented), (arcs, curved),
                       (fine, grain), (meso, detail)):
        for i in bank:
            absolute(0, dest, one(i), 1/len(bank))
    for i in nb[1:]:
        absolute(0, gradient, [(i, 1), (mu, -1)], .18)
    for i, j in ((nb[1], nb[2]), (nb[3], nb[4])):
        absolute(0, gradient, [(i, 1), (j, -1)], .14)

    continuity, agree, broad = new(), new(), new()
    for r in range(3):
        for c in range(3):
            a = 4*r+c
            for u, v in ((1, 4), (4, 1)):
                g1 = [(tiles[a+u], 1), (tiles[a], -1)]
                g2 = [(tiles[a+v+u], 1), (tiles[a+v], -1)]
                absolute(0, continuity, g1+g2, 1/36)
                absolute(0, continuity, g1+[(i, -v) for i, v in g2], -1/36)
    for inner, outer in scales:
        absolute(0, agree, [(inner, 1), (outer, 1)], .5/len(scales))
        absolute(0, agree, [(inner, 1), (outer, -1)], -.5/len(scales))
        absolute(0, broad, one(outer), 1/len(scales))

    ld, lt = new(), new()
    attention(1, "spatial", 0, local(1.4), [(ld, one(dark)), (lt, one(tissue))])
    crest, floor, wall_detail, blood_detail, blood_spread = [new() for _ in range(5)]
    attention(1, "spatial", 1, local(1.65) +
              [([], 1, [(mu, 9), (spread, 6), (hot, -2)])],
              [(crest, [(mu, 1), (spread, .8)]), (wall_detail, one(detail))])
    attention(1, "spatial", 2, local(1.65) +
              [([], 1, [(mu, -10), (nb[0], 1.5)])],
              [(floor, one(mu)), (blood_detail, one(detail)), (blood_spread, one(spread))])

    interface, clarity, layout, sharp, noise, moving = [new() for _ in range(6)]
    linear(1, interface, one(ld))
    hinge(1, interface, [(ld, 1), (lt, -1)], 0, 95, -1)
    ramp(1, clarity, [(spread, .46), (oriented, .34), (curved, .20)], .018, .093)
    ramp(1, layout, one(gradient), .022, .145)
    ramp(1, sharp, [(detail, .80), (curved, .20)], .016, .085)
    ramp(1, noise, [(grain, 1), (detail, -.85), (spread, -.40)], .035, .15)
    ramp(1, moving, [(motion1, .34), (motion8, .30), (motion2, .26),
                     (extremes[0], .05), (extremes[1], -.05),
                     (extremes[2], .05), (extremes[3], -.05)], .009, .060)

    span, lumen, wall, organized, texture_sep = [new() for _ in range(5)]
    ramp(1, span, [(crest, 1), (floor, -1.28), (blood_spread, -.7)], .045, .245)
    ramp(1, lumen, [(crest, 1), (mu, -1.30), (spread, -.80), (grain, -.45)],
         .030, .195)
    ramp(1, wall, [(mu, 1), (spread, .82), (oriented, .48),
                   (floor, -1.25), (blood_spread, -.50)], .030, .180)
    ramp(1, organized, [(oriented, .57), (curved, .28), (continuity, .85),
                        (gradient, .13), (grain, -.25), (mu, -.050)], .009, .087)
    ramp(1, texture_sep, [(wall_detail, 1), (blood_detail, -1.25)], .004, .055)
    acuity, coherent_move = new(), new()
    ramp(1, acuity, [(agree, 1), (broad, -.23), (continuity, .24),
                     (grain, -.08)], .003, .046)
    ramp(1, coherent_move, [(motion8, .75), (motion1, .25), (motion2, -.66),
                            (mu, -.020)], .003, .043)

    sides = []
    for h, (dx, dy) in enumerate(((-1.6, 0), (1.6, 0), (0, -1.6),
                                  (0, 1.6), (-1.15, -1.15), (1.15, 1.15))):
        j = new()
        sides.append(j)
        attention(2, "spatial", h, local(1., dx, dy),
                  [(j, [(wall, .76), (organized, .24)])])
    paired, boundary, live_edge = new(), new(), new()
    for i in (0, 2, 4):
        hinge(2, paired, [(lumen, 1), (sides[i], .5), (sides[i+1], .5)],
              -.98, 24, 1/3)
    hinge(2, boundary, [(wall, 1), (organized, 1)], -.98, 24, 1)
    hinge(2, live_edge, [(moving, 1), (organized, .72), (wall, .28)], -.98, 24, 1)

    directions = [(1., 0.), (-1., 0.), (.5, .866), (-.5, -.866),
                  (-.5, .866), (.5, -.866)]
    rims = []
    for dx, dy in directions:
        rim = new()
        rims.append(rim)
        norm = abs(dx)+abs(dy)
        ix, iy = nb[1 if dx > 0 else 2], nb[3 if dy > 0 else 4]
        ramp(2, rim, [(mu, 1), (ix, -abs(dx)/norm), (iy, -abs(dy)/norm),
                      (steps[0], .32*dx), (steps[1], .32*dy), (spread, .45),
                      (grain, -.22)], .014, .158)

    sources = [tissue, dark, interface, clarity, layout, sharp, moving, black,
               hot, noise, span, paired, boundary, live_edge, organized, texture_sep]
    summaries, scores = [], []
    for h in range(6):
        row = [new() for _ in sources]
        summaries.append(row)
        attention(3, "spatial", h, [([], 1, one(regions[h]))],
                  [(j, one(i)) for j, i in zip(row, sources)])
        s = new()
        scores.append(s)
        for i, lo, hi, a in zip(
            row[:10],
            (.045, .05, .025, .14, .15, .13, .07, .34, .045, .08),
            (.26, .31, .185, .55, .55, .55, .44, .78, .32, .43),
            (.18, .12, .20, .20, .10, .13, .07, -.25, -.26, -.25)
        ):
            ramp(3, s, one(i), lo, hi, .60*a)
        if h == 0:
            ramp(3, s, [(row[1], -1)], -.085, -.015, -.10)
        for i, lo, hi, a in zip(
            row[10:],
            (.16, .025, .042, .028, .12, .10),
            (.76, .270, .340, .290, .56, .63),
            (.21, .22, .23, .08, .17, .09)
        ):
            ramp(3, s, one(i), lo, hi, .40*a)

    expr = list(zip(scores, (.43, .09, .16, .14, .09, .09)))
    avg, low = new(), new()
    attention(4, "temporal", 0, [], [(avg, expr)])
    attention(4, "temporal", 1, [([], 1, [(i, -5*a) for i, a in expr])],
              [(low, expr)])
    baseline = new()
    linear(4, baseline, [(avg, .84), (low, .16)])
    lb, rb = summaries[4][7], summaries[5][7]
    for i, j in ((lb, rb), (rb, lb)):
        ramp(4, baseline, [(i, 1), (j, -1)], .32, .75, -.060)
    ramp(4, baseline, [(summaries[3][7], 1), (summaries[2][7], -1)],
         .32, .78, -.045)

    rays = []
    for h, (dx, dy) in enumerate(directions):
        echo, j = new(), new()
        rim = rims[h]
        rays.append(j)
        attention(4, "spatial", h, local(.90, 2.35*dx, 2.35*dy) +
                  [([], 1, [(mu, 3.5), (spread, 3), (rim, 1.7),
                            (organized, .55), (hot, -1.5)])],
                  [(echo, [(mu, 1), (spread, .58)]),
                   (j, [(rim, .18), (acuity, .12*.64), (organized, .12*.36)])])
        ramp(4, j, [(echo, 1), (mu, -1.25), (spread, -.82), (grain, -.30)],
             .021, .215, .70)

    enclosure = new()
    linear(5, enclosure, [(i, 1/6) for i in rays])
    for k in (0, 2, 4):
        absolute(5, enclosure, [(rays[k], 1), (rays[k+1], -1)], -.13, 40)

    wallscores = []
    for h in range(6):
        j = new()
        wallscores.append(j)
        key = [(regions[h], 1), (boundary, 1.20), (wall, .72),
               (interface, .60), (hot, -1.6)]
        attention(5, "spatial", h, [([], 1, key)],
                  [(j, [(acuity, .53), (organized, .27), (coherent_move, .20),
                        (noise, -.22)])])

    persistent = new()
    attention(6, "temporal", 0,
              [([(ts, .55)], 0, one(ts)), ([], 1, [(ts2, -.275)])],
              [(persistent, one(enclosure))])

    zonal = []
    for h in range(6):
        j, z = new(), new()
        zonal.append(z)
        key = [(regions[h], 1), (lumen, 1.45), (ld, .72), (mu, -2.0),
               (black, -.32), (persistent, 1.10)]
        attention(6, "spatial", h, [([], 1, key)],
                  [(j, [(enclosure, .77), (persistent, .23)])])
        ramp(6, z, one(j), .22, .83, .68)
        ramp(6, z, one(wallscores[h]), .18, .73, .32)

    border_score = new()
    linear(7, border_score, list(zip(zonal, (.38, .115, .18, .125, .10, .10))))

    # Matched opposing apertures do not select their pixels by brightness.
    # This avoids manufacturing high contrast by always taking two extrema.
    flanks = []
    for k, theta in enumerate(angles):
        side = []
        nx, ny = math.cos(theta), math.sin(theta)
        for s, sign in enumerate((1., -1.)):
            m, deviation = new(), new()
            side.append((m, deviation))
            h = 2*k+s
            attention(7+h//6, "spatial", h % 6,
                      local(.67, 1.28*sign*nx, 1.28*sign*ny),
                      [(m, one(mu)), (deviation, [(spread, .82), (grain, .28)])])
        flanks.append(side)

    # Estimate the polarity and definition of an edge inside each patch,
    # allowing three offsets from the patch center rather than fixing one.
    edge = []
    for k in range(4):
        e = []
        for sign in (1., -1.):
            j = new()
            e.append(j)
            for inner, outer in scales[3*k:3*k+3]:
                ramp(8, j, [(inner, .67*sign), (outer, .33*sign),
                            (grain, -.19), (spread, -.095)], .008, .103, 1/3)
        edge.append(e)

    trace = new()
    for k, theta in enumerate(angles):
        nx, ny = math.cos(theta), math.sin(theta)
        # Tangential smoothing tests agreement along the length of a border,
        # without averaging strongly across its normal. Keep polarity signed:
        # opposing gradients are not evidence for the same continuing wall.
        normal = [(px, nx), (py, ny)]
        extra = 1/.62**2 - 1/1.48**2
        dot = local(1.48) + [
            ([(i, extra*v) for i, v in normal], 0, normal),
            ([], 1, [(nsq[k], -.5*extra)])
        ]
        along = [new(), new()]
        attention(9, "spatial", k, dot,
                  [(j, one(i)) for j, i in zip(along, edge[k])])
        for s in range(2):
            hi, shi = flanks[k][s]
            lo, slo = flanks[k][1-s]
            # Dark-side clutter reduces separability, but normal variation on
            # the tissue side is less concerning. Local and elongated support
            # must favor the same sign as the measured flank difference.
            ramp(9, trace, [(edge[k][s], .39), (along[s], .61),
                            (along[1-s], -.30), (hi, 1.72), (lo, -2.00),
                            (slo, -1.12), (shi, -.48)], .145, .74, .25)

    contour_score = new()
    for h, weight in enumerate((.36, .11, .18, .15, .10, .10)):
        region_trace = new()
        key = [(regions[h], 1), (trace, 1.65), (organized, .57),
               (interface, .76), (hot, -1.3)]
        attention(10, "spatial", h, [([], 1, key)], [(region_trace, one(trace))])
        ramp(10, contour_score, one(region_trace), .050, .425, weight)

    # Mix signed margins, not probabilities. Keep the original two branches
    # in their previous proportion, so the new contour cue is supplementary.
    old, new_part = .77, .23
    hw[0, baseline] = 3.5*old*.67
    hw[0, border_score] = 3.5*old*.33
    hw[0, contour_score] = 3.5*new_part
    hw[1] = -hw[0]
    bias = -3.5*(old*.445 + new_part*.45)
    hb[:] = (bias, -bias)
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `quality`: balanced accuracy 0.656 (chance 0.500), accuracy 0.656
AUROC of your `bad` probability: 0.714 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.600                          71
bad              0.713                          89
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      48            32
bad                       23            57
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # Retain the chamber-to-wall score. Add a complementary test from the
    # border itself: does a resolved intensity step continue along a contour,
    # with distinguishable tissue and blood on its two flanks? Lower the
    # crossover on the retained score, which was conservative for "good".
    w = {}

    def zeros(key, shape):
        w[key] = np.zeros(shape, dtype=np.float32)
        return w[key]

    ps = zeros("pos_spatial", (196, 384))
    pt = zeros("pos_temporal", (16, 384))
    pe = zeros("patch_embed.weight", (384, 256))
    zeros("patch_embed.bias", (384,))
    for b in range(12):
        p = f"blocks.{b}."
        for a in ("attn_temporal.", "attn_spatial."):
            zeros(p+a+"qkv.weight", (1152, 384))
            zeros(p+a+"qkv.bias", (1152,))
            zeros(p+a+"proj.weight", (384, 384))
            zeros(p+a+"proj.bias", (384,))
        zeros(p+"fc1.weight", (1536, 384))
        zeros(p+"fc1.bias", (1536,))
        zeros(p+"fc2.weight", (384, 1536))
        zeros(p+"fc2.bias", (384,))
    hw = zeros("heads.quality.weight", (2, 384))
    hb = zeros("heads.quality.bias", (2,))

    cursor = 0

    def new():
        nonlocal cursor
        i = cursor
        cursor += 1
        assert cursor <= 384
        return i

    def one(i):
        return [(i, 1.)]

    def filt(a):
        i = new()
        pe[i] = np.asarray(a, dtype=np.float32).reshape(256)
        return i

    def contrast(a):
        a = a.astype(np.float64)
        a -= a.mean()
        return filt(a / np.maximum(a, 0).sum())

    mu = filt(np.full((16, 16), 1/256))
    tiles = []
    for r in range(4):
        for c in range(4):
            a = np.zeros((16, 16))
            a[r*4:r*4+4, c*4:c*4+4] = 1/16
            tiles.append(filt(a))

    yy, xx = np.mgrid[:16, :16].astype(np.float64) - 7.5
    angles = (0., math.pi/2, math.pi/4, -math.pi/4)
    steps, lines, arcs, scales = [], [], [], []
    for theta in angles:
        u = xx*math.cos(theta) + yy*math.sin(theta)
        v = -xx*math.sin(theta) + yy*math.cos(theta)
        steps.append(contrast(np.tanh(u/1.3)))
        for o in (-2.5, 2.5):
            lines.append(contrast(np.exp(-.5*((u-o)/1.65)**2)))
        arcs.append(contrast(np.exp(-.5*((u+1.5-v*v/15)/1.6)**2)))
        for o in (-3, 0, 3):
            pair = []
            for d, sig in ((1.5, .85), (3.6, 1.25)):
                a = np.exp(-.5*((u-o-d)/sig)**2 - .5*(v/3.9)**2)
                b = np.exp(-.5*((u-o+d)/sig)**2 - .5*(v/3.9)**2)
                pair.append(filt(a/a.sum() - b/b.sum()))
            scales.append(pair)
    radius = np.hypot(xx, yy)
    arcs.extend((contrast(np.exp(-.5*(radius/3.2)**2)),
                 contrast(np.exp(-.5*((radius-5.2)/1.45)**2))))

    fine, meso = [], []
    for r in (1, 4, 8, 12):
        for c in (1, 5, 9, 13):
            for dr, dc in ((1, 0), (0, 1)):
                a = np.zeros((16, 16))
                a[r, c], a[r+dr, c+dc] = 1, -1
                fine.append(filt(a))
    for r in (0, 5, 10):
        for c in (0, 5, 10):
            for dr, dc in ((3, 0), (0, 3)):
                a = np.zeros((16, 16))
                a[r:r+3, c:c+3] += 1/9
                a[r+dr:r+dr+3, c+dc:c+dc+3] -= 1/9
                meso.append(filt(a))

    px, py, p2, ts, ts2 = [new() for _ in range(5)]
    pt[:, ts] = np.arange(16)-7.5
    pt[:, ts2] = pt[:, ts]**2
    regions = [new() for _ in range(6)]
    nsq = [new() for _ in angles]
    for r in range(14):
        for c in range(14):
            j = 14*r+c
            X, Y = c-6.5, r-6.5
            x, depth = X/7, (r+.5)/14
            ps[j, [px, py, p2]] = (X, Y, X*X+Y*Y)
            for k, theta in enumerate(angles):
                ps[j, nsq[k]] = (X*math.cos(theta)+Y*math.sin(theta))**2
            width = .095+.85*depth
            fan = -.5*(max(0., abs(x)-width)/(.07+.04*depth))**2
            fan -= .5*(max(0., depth-.90)/.07)**2
            for i, (z, sz, side) in enumerate((
                (.55, .34, 0), (.29, .15, 0), (.54, .16, 0),
                (.78, .14, 0), (.57, .24, -1), (.57, .24, 1)
            )):
                prior = fan - .5*((depth-z)/sz)**2
                if side:
                    prior -= .5*((x-side*.60*width)/(.13+.14*depth))**2
                ps[j, regions[i]] = prior

    def attention(b, axis, head, dot, values):
        p = f"blocks.{b}.attn_{axis}."
        mat, bias, proj = w[p+"qkv.weight"], w[p+"qkv.bias"], w[p+"proj.weight"]
        off = 64*head
        assert len(dot) <= 64 and len(values) <= 64
        for u, (q, intercept, k) in enumerate(dot):
            bias[off+u] = 8*intercept
            for i, a in q:
                mat[off+u, i] += 8*a
            for i, a in k:
                mat[384+off+u, i] += a
        for u, (dest, v) in enumerate(values):
            for i, a in v:
                mat[768+off+u, i] += a
            proj[dest, off+u] = 1

    def local(sigma, dx=0., dy=0.):
        h = 1/(sigma*sigma)
        return [([(px, h)], dx*h, one(px)), ([(py, h)], dy*h, one(py)),
                ([], 1, [(p2, -.5*h), (regions[0], .45)])]

    used = [0]*12

    def hinge(b, dest, expr, intercept, gain, coeff):
        n = used[b]
        used[b] += 1
        assert n < 1536
        p = f"blocks.{b}."
        for i, a in expr:
            w[p+"fc1.weight"][n, i] += gain*a
        w[p+"fc1.bias"][n] = gain*intercept
        w[p+"fc2.weight"][dest, n] = coeff/gain

    def ramp(b, dest, expr, lo, hi, weight=1.):
        s = hi-lo
        hinge(b, dest, expr, -lo, 6/s, weight/s)
        hinge(b, dest, expr, -hi, 6/s, -weight/s)

    def absolute(b, dest, expr, weight=1., gain=110.):
        hinge(b, dest, expr, 0, gain, weight)
        hinge(b, dest, [(i, -a) for i, a in expr], 0, gain, weight)

    def linear(b, dest, expr):
        hinge(b, dest, expr, 0, 1, 1)
        hinge(b, dest, [(i, -a) for i, a in expr], 0, 1, -1)

    tmu, tt = new(), [new() for _ in tiles]
    attention(0, "temporal", 0, [], [(tmu, one(mu))] +
              [(j, one(i)) for i, j in zip(tiles, tt)])
    extremes = []
    for axis in range(2):
        for h, sign in enumerate((1, -1)):
            j = new()
            attention(0, "temporal", 1, [], []) if False else None
            attention(0, "temporal", 1+2*axis+h,
                      [([], 1, [(steps[axis], sign*13)])], [(j, one(steps[axis]))])
            extremes.append(j)

    nb = []
    for h, (dx, dy, sig) in enumerate(((0, 0, 1.45), (-1.3, 0, .78),
                                        (1.3, 0, .78), (0, -1.3, .78),
                                        (0, 1.3, .78))):
        j = new()
        nb.append(j)
        attention(0, "spatial", h, local(sig, dx, dy), [(j, one(mu))])
    flicker = new()
    attention(0, "spatial", 5, [([], 1, one(regions[0]))],
              [(flicker, [(mu, 1), (tmu, -1)])])

    dark, tissue, black, hot = [new() for _ in range(4)]
    spread, oriented, curved, grain, detail = [new() for _ in range(5)]
    motion1, motion2, motion8, gradient = [new() for _ in range(4)]
    for i, ti in zip(tiles, tt):
        ramp(0, dark, [(i, -1)], -.165, -.080, 1/16)
        ramp(0, tissue, one(i), .175, .30, 1/16)
        ramp(0, black, [(i, -1)], -.034, -.008, 1/16)
        ramp(0, hot, one(i), .76, .93, 1/16)
        absolute(0, spread, [(i, 1), (mu, -1)], 1/16)
        absolute(0, motion1, [(i, 1), (ti, -1), (flicker, -1)], 1/16)
        absolute(0, motion2, [(i, 1), (ti, -1), (mu, -1), (tmu, 1)], 1/16)
    for k in (0, 2, 8, 10):
        cell = [k, k+1, k+4, k+5]
        absolute(0, motion8, [(tiles[i], .25) for i in cell] +
                 [(tt[i], -.25) for i in cell]+[(flicker, -1)], .25)
    for bank, dest in ((steps+lines, oriented), (arcs, curved),
                       (fine, grain), (meso, detail)):
        for i in bank:
            absolute(0, dest, one(i), 1/len(bank))
    for i in nb[1:]:
        absolute(0, gradient, [(i, 1), (mu, -1)], .18)
    for i, j in ((nb[1], nb[2]), (nb[3], nb[4])):
        absolute(0, gradient, [(i, 1), (j, -1)], .14)

    continuity, agree, broad = new(), new(), new()
    for r in range(3):
        for c in range(3):
            a = 4*r+c
            for u, v in ((1, 4), (4, 1)):
                g1 = [(tiles[a+u], 1), (tiles[a], -1)]
                g2 = [(tiles[a+v+u], 1), (tiles[a+v], -1)]
                absolute(0, continuity, g1+g2, 1/36)
                absolute(0, continuity, g1+[(i, -v) for i, v in g2], -1/36)
    for inner, outer in scales:
        absolute(0, agree, [(inner, 1), (outer, 1)], .5/len(scales))
        absolute(0, agree, [(inner, 1), (outer, -1)], -.5/len(scales))
        absolute(0, broad, one(outer), 1/len(scales))

    ld, lt = new(), new()
    attention(1, "spatial", 0, local(1.4), [(ld, one(dark)), (lt, one(tissue))])
    crest, floor, wall_detail, blood_detail, blood_spread = [new() for _ in range(5)]
    attention(1, "spatial", 1, local(1.65) +
              [([], 1, [(mu, 9), (spread, 6), (hot, -2)])],
              [(crest, [(mu, 1), (spread, .8)]), (wall_detail, one(detail))])
    attention(1, "spatial", 2, local(1.65) +
              [([], 1, [(mu, -10), (nb[0], 1.5)])],
              [(floor, one(mu)), (blood_detail, one(detail)), (blood_spread, one(spread))])

    interface, clarity, layout, sharp, noise, moving = [new() for _ in range(6)]
    linear(1, interface, one(ld))
    hinge(1, interface, [(ld, 1), (lt, -1)], 0, 95, -1)
    ramp(1, clarity, [(spread, .46), (oriented, .34), (curved, .20)], .018, .093)
    ramp(1, layout, one(gradient), .022, .145)
    ramp(1, sharp, [(detail, .80), (curved, .20)], .016, .085)
    ramp(1, noise, [(grain, 1), (detail, -.85), (spread, -.40)], .035, .15)
    ramp(1, moving, [(motion1, .34), (motion8, .30), (motion2, .26),
                     (extremes[0], .05), (extremes[1], -.05),
                     (extremes[2], .05), (extremes[3], -.05)], .009, .060)

    span, lumen, wall, organized, texture_sep = [new() for _ in range(5)]
    ramp(1, span, [(crest, 1), (floor, -1.28), (blood_spread, -.7)], .045, .245)
    ramp(1, lumen, [(crest, 1), (mu, -1.30), (spread, -.80), (grain, -.45)],
         .030, .195)
    ramp(1, wall, [(mu, 1), (spread, .82), (oriented, .48),
                   (floor, -1.25), (blood_spread, -.50)], .030, .180)
    ramp(1, organized, [(oriented, .57), (curved, .28), (continuity, .85),
                        (gradient, .13), (grain, -.25), (mu, -.050)], .009, .087)
    ramp(1, texture_sep, [(wall_detail, 1), (blood_detail, -1.25)], .004, .055)
    acuity, coherent_move = new(), new()
    ramp(1, acuity, [(agree, 1), (broad, -.23), (continuity, .24),
                     (grain, -.08)], .003, .046)
    ramp(1, coherent_move, [(motion8, .75), (motion1, .25), (motion2, -.66),
                            (mu, -.020)], .003, .043)

    sides = []
    for h, (dx, dy) in enumerate(((-1.6, 0), (1.6, 0), (0, -1.6),
                                  (0, 1.6), (-1.15, -1.15), (1.15, 1.15))):
        j = new()
        sides.append(j)
        attention(2, "spatial", h, local(1., dx, dy),
                  [(j, [(wall, .76), (organized, .24)])])
    paired, boundary, live_edge = new(), new(), new()
    for i in (0, 2, 4):
        hinge(2, paired, [(lumen, 1), (sides[i], .5), (sides[i+1], .5)],
              -.98, 24, 1/3)
    hinge(2, boundary, [(wall, 1), (organized, 1)], -.98, 24, 1)
    hinge(2, live_edge, [(moving, 1), (organized, .72), (wall, .28)], -.98, 24, 1)

    directions = [(1., 0.), (-1., 0.), (.5, .866), (-.5, -.866),
                  (-.5, .866), (.5, -.866)]
    rims = []
    for dx, dy in directions:
        rim = new()
        rims.append(rim)
        norm = abs(dx)+abs(dy)
        ix, iy = nb[1 if dx > 0 else 2], nb[3 if dy > 0 else 4]
        ramp(2, rim, [(mu, 1), (ix, -abs(dx)/norm), (iy, -abs(dy)/norm),
                      (steps[0], .32*dx), (steps[1], .32*dy), (spread, .45),
                      (grain, -.22)], .014, .158)

    sources = [tissue, dark, interface, clarity, layout, sharp, moving, black,
               hot, noise, span, paired, boundary, live_edge, organized, texture_sep]
    summaries, scores = [], []
    for h in range(6):
        row = [new() for _ in sources]
        summaries.append(row)
        attention(3, "spatial", h, [([], 1, one(regions[h]))],
                  [(j, one(i)) for j, i in zip(row, sources)])
        s = new()
        scores.append(s)
        for i, lo, hi, a in zip(
            row[:10],
            (.045, .05, .025, .14, .15, .13, .07, .34, .045, .08),
            (.26, .31, .185, .55, .55, .55, .44, .78, .32, .43),
            (.18, .12, .20, .20, .10, .13, .07, -.25, -.26, -.25)
        ):
            ramp(3, s, one(i), lo, hi, .60*a)
        if h == 0:
            ramp(3, s, [(row[1], -1)], -.085, -.015, -.10)
        for i, lo, hi, a in zip(
            row[10:],
            (.16, .025, .042, .028, .12, .10),
            (.76, .270, .340, .290, .56, .63),
            (.21, .22, .23, .08, .17, .09)
        ):
            ramp(3, s, one(i), lo, hi, .40*a)

    expr = list(zip(scores, (.43, .09, .16, .14, .09, .09)))
    avg, low = new(), new()
    attention(4, "temporal", 0, [], [(avg, expr)])
    attention(4, "temporal", 1, [([], 1, [(i, -5*a) for i, a in expr])],
              [(low, expr)])
    baseline = new()
    linear(4, baseline, [(avg, .84), (low, .16)])
    lb, rb = summaries[4][7], summaries[5][7]
    for i, j in ((lb, rb), (rb, lb)):
        ramp(4, baseline, [(i, 1), (j, -1)], .32, .75, -.060)
    ramp(4, baseline, [(summaries[3][7], 1), (summaries[2][7], -1)],
         .32, .78, -.045)

    rays = []
    for h, (dx, dy) in enumerate(directions):
        echo, j = new(), new()
        rim = rims[h]
        rays.append(j)
        attention(4, "spatial", h, local(.90, 2.35*dx, 2.35*dy) +
                  [([], 1, [(mu, 3.5), (spread, 3), (rim, 1.7),
                            (organized, .55), (hot, -1.5)])],
                  [(echo, [(mu, 1), (spread, .58)]),
                   (j, [(rim, .18), (acuity, .12*.64), (organized, .12*.36)])])
        ramp(4, j, [(echo, 1), (mu, -1.25), (spread, -.82), (grain, -.30)],
             .021, .215, .70)

    enclosure = new()
    linear(5, enclosure, [(i, 1/6) for i in rays])
    for k in (0, 2, 4):
        absolute(5, enclosure, [(rays[k], 1), (rays[k+1], -1)], -.13, 40)

    wallscores = []
    for h in range(6):
        j = new()
        wallscores.append(j)
        key = [(regions[h], 1), (boundary, 1.20), (wall, .72),
               (interface, .60), (hot, -1.6)]
        attention(5, "spatial", h, [([], 1, key)],
                  [(j, [(acuity, .53), (organized, .27), (coherent_move, .20),
                        (noise, -.22)])])

    persistent = new()
    attention(6, "temporal", 0,
              [([(ts, .55)], 0, one(ts)), ([], 1, [(ts2, -.275)])],
              [(persistent, one(enclosure))])

    zonal = []
    for h in range(6):
        j, z = new(), new()
        zonal.append(z)
        key = [(regions[h], 1), (lumen, 1.45), (ld, .72), (mu, -2.0),
               (black, -.32), (persistent, 1.10)]
        attention(6, "spatial", h, [([], 1, key)],
                  [(j, [(enclosure, .77), (persistent, .23)])])
        ramp(6, z, one(j), .22, .83, .68)
        ramp(6, z, one(wallscores[h]), .18, .73, .32)

    border_score = new()
    linear(7, border_score, list(zip(zonal, (.38, .115, .18, .125, .10, .10))))

    # Matched opposing apertures do not select their pixels by brightness.
    # This avoids manufacturing high contrast by always taking two extrema.
    flanks = []
    for k, theta in enumerate(angles):
        side = []
        nx, ny = math.cos(theta), math.sin(theta)
        for s, sign in enumerate((1., -1.)):
            m, deviation = new(), new()
            side.append((m, deviation))
            h = 2*k+s
            attention(7+h//6, "spatial", h % 6,
                      local(.67, 1.28*sign*nx, 1.28*sign*ny),
                      [(m, one(mu)), (deviation, [(spread, .82), (grain, .28)])])
        flanks.append(side)

    # Estimate the polarity and definition of an edge inside each patch,
    # allowing three offsets from the patch center rather than fixing one.
    edge = []
    for k in range(4):
        e = []
        for sign in (1., -1.):
            j = new()
            e.append(j)
            for inner, outer in scales[3*k:3*k+3]:
                ramp(8, j, [(inner, .67*sign), (outer, .33*sign),
                            (grain, -.19), (spread, -.095)], .008, .103, 1/3)
        edge.append(e)

    trace = new()
    for k, theta in enumerate(angles):
        nx, ny = math.cos(theta), math.sin(theta)
        # Tangential smoothing tests agreement along the length of a border,
        # without averaging strongly across its normal. Keep polarity signed:
        # opposing gradients are not evidence for the same continuing wall.
        normal = [(px, nx), (py, ny)]
        extra = 1/.62**2 - 1/1.48**2
        dot = local(1.48) + [
            ([(i, extra*v) for i, v in normal], 0, normal),
            ([], 1, [(nsq[k], -.5*extra)])
        ]
        along = [new(), new()]
        attention(9, "spatial", k, dot,
                  [(j, one(i)) for j, i in zip(along, edge[k])])
        for s in range(2):
            hi, shi = flanks[k][s]
            lo, slo = flanks[k][1-s]
            # Dark-side clutter reduces separability, but normal variation on
            # the tissue side is less concerning. Local and elongated support
            # must favor the same sign as the measured flank difference.
            ramp(9, trace, [(edge[k][s], .39), (along[s], .61),
                            (along[1-s], -.30), (hi, 1.72), (lo, -2.00),
                            (slo, -1.12), (shi, -.48)], .145, .74, .25)

    contour_score = new()
    for h, weight in enumerate((.36, .11, .18, .15, .10, .10)):
        region_trace = new()
        key = [(regions[h], 1), (trace, 1.65), (organized, .57),
               (interface, .76), (hot, -1.3)]
        attention(10, "spatial", h, [([], 1, key)], [(region_trace, one(trace))])
        ramp(10, contour_score, one(region_trace), .050, .425, weight)

    # Mix signed margins, not probabilities. Keep the original two branches
    # in their previous proportion, so the new contour cue is supplementary.
    old, new_part = .77, .23
    hw[0, baseline] = 3.5*old*.67
    hw[0, border_score] = 3.5*old*.33
    hw[0, contour_score] = 3.5*new_part
    hw[1] = -hw[0]
    bias = -3.5*(old*.445 + new_part*.45)
    hb[:] = (bias, -bias)
    return w
```

</details>

## Round 4

<details><summary>Prompt</summary>

Results of round 3 (you have 2 more revision(s) after this one).

We ran the network from your last reply on 160 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `quality`: balanced accuracy 0.656 (chance 0.500), accuracy 0.656
AUROC of your `bad` probability: 0.714 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.600                          71
bad              0.713                          89
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      48            32
bad                       23            57

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # Return to the chamber/enclosure design: adding tangential contour
    # strength reduced ranking performance. The new cue compares estimated
    # tissue signal with an upper estimate of blood-pool signal at similar
    # depths. Distal echo recovery helps distinguish a cavity from a shadow.
    w = {}

    def zeros(key, shape):
        w[key] = np.zeros(shape, dtype=np.float32)
        return w[key]

    ps = zeros("pos_spatial", (196, 384))
    pt = zeros("pos_temporal", (16, 384))
    pe = zeros("patch_embed.weight", (384, 256))
    zeros("patch_embed.bias", (384,))
    for b in range(12):
        p = f"blocks.{b}."
        for a in ("attn_temporal.", "attn_spatial."):
            zeros(p+a+"qkv.weight", (1152, 384))
            zeros(p+a+"qkv.bias", (1152,))
            zeros(p+a+"proj.weight", (384, 384))
            zeros(p+a+"proj.bias", (384,))
        zeros(p+"fc1.weight", (1536, 384))
        zeros(p+"fc1.bias", (1536,))
        zeros(p+"fc2.weight", (384, 1536))
        zeros(p+"fc2.bias", (384,))
    hw = zeros("heads.quality.weight", (2, 384))
    hb = zeros("heads.quality.bias", (2,))

    cursor = 0

    def new():
        nonlocal cursor
        j = cursor
        cursor += 1
        assert cursor <= 384
        return j

    def one(i):
        return [(i, 1.)]

    def filt(a):
        i = new()
        pe[i] = np.asarray(a, dtype=np.float32).reshape(256)
        return i

    def contrast(a):
        a = a.astype(np.float64)
        a -= a.mean()
        return filt(a / np.maximum(a, 0).sum())

    mu = filt(np.full((16, 16), 1/256))
    tiles = []
    for r in range(4):
        for c in range(4):
            a = np.zeros((16, 16))
            a[4*r:4*r+4, 4*c:4*c+4] = 1/16
            tiles.append(filt(a))

    yy, xx = np.mgrid[:16, :16].astype(np.float64) - 7.5
    steps, lines, arcs, scales = [], [], [], []
    for theta in (0., math.pi/2, math.pi/4, -math.pi/4):
        u = xx*math.cos(theta) + yy*math.sin(theta)
        v = -xx*math.sin(theta) + yy*math.cos(theta)
        steps.append(contrast(np.tanh(u/1.3)))
        for o in (-2.5, 2.5):
            lines.append(contrast(np.exp(-.5*((u-o)/1.65)**2)))
        arcs.append(contrast(np.exp(-.5*((u+1.5-v*v/15)/1.6)**2)))
        for o in (-3, 0, 3):
            pair = []
            for d, sig in ((1.5, .85), (3.6, 1.25)):
                a = np.exp(-.5*((u-o-d)/sig)**2 - .5*(v/3.9)**2)
                b = np.exp(-.5*((u-o+d)/sig)**2 - .5*(v/3.9)**2)
                pair.append(filt(a/a.sum() - b/b.sum()))
            scales.append(pair)
    radius = np.hypot(xx, yy)
    arcs += [contrast(np.exp(-.5*(radius/3.2)**2)),
             contrast(np.exp(-.5*((radius-5.2)/1.45)**2))]

    fine, meso = [], []
    for r in (1, 4, 8, 12):
        for c in (1, 5, 9, 13):
            for dr, dc in ((1, 0), (0, 1)):
                a = np.zeros((16, 16))
                a[r, c], a[r+dr, c+dc] = 1, -1
                fine.append(filt(a))
    for r in (0, 5, 10):
        for c in (0, 5, 10):
            for dr, dc in ((3, 0), (0, 3)):
                a = np.zeros((16, 16))
                a[r:r+3, c:c+3] += 1/9
                a[r+dr:r+dr+3, c+dc:c+dc+3] -= 1/9
                meso.append(filt(a))

    px, py, p2, ts, ts2 = [new() for _ in range(5)]
    pt[:, ts] = np.arange(16)-7.5
    pt[:, ts2] = pt[:, ts]**2
    regions = [new() for _ in range(6)]
    for r in range(14):
        for c in range(14):
            j = 14*r+c
            X, Y = c-6.5, r-6.5
            x, depth = X/7, (r+.5)/14
            ps[j, [px, py, p2]] = (X, Y, X*X+Y*Y)
            width = .095+.85*depth
            fan = -.5*(max(0., abs(x)-width)/(.07+.04*depth))**2
            fan -= .5*(max(0., depth-.90)/.07)**2
            for i, (z, sz, side) in enumerate((
                (.55, .34, 0), (.29, .15, 0), (.54, .16, 0),
                (.78, .14, 0), (.57, .24, -1), (.57, .24, 1)
            )):
                prior = fan - .5*((depth-z)/sz)**2
                if side:
                    prior -= .5*((x-side*.60*width)/(.13+.14*depth))**2
                ps[j, regions[i]] = prior

    def attention(b, axis, head, dot, values):
        p = f"blocks.{b}.attn_{axis}."
        mat, bias, proj = w[p+"qkv.weight"], w[p+"qkv.bias"], w[p+"proj.weight"]
        off = 64*head
        assert len(dot) <= 64 and len(values) <= 64
        for u, (q, intercept, k) in enumerate(dot):
            bias[off+u] = 8*intercept
            for i, a in q:
                mat[off+u, i] += 8*a
            for i, a in k:
                mat[384+off+u, i] += a
        for u, (dest, v) in enumerate(values):
            for i, a in v:
                mat[768+off+u, i] += a
            proj[dest, off+u] = 1

    def local(sigma, dx=0., dy=0.):
        h = 1/(sigma*sigma)
        return [([(px, h)], dx*h, one(px)), ([(py, h)], dy*h, one(py)),
                ([], 1, [(p2, -.5*h), (regions[0], .45)])]

    used = [0]*12

    def hinge(b, dest, expr, intercept, gain, coeff):
        n = used[b]
        used[b] += 1
        assert n < 1536
        p = f"blocks.{b}."
        for i, a in expr:
            w[p+"fc1.weight"][n, i] += gain*a
        w[p+"fc1.bias"][n] = gain*intercept
        w[p+"fc2.weight"][dest, n] = coeff/gain

    def ramp(b, dest, expr, lo, hi, weight=1.):
        s = hi-lo
        hinge(b, dest, expr, -lo, 6/s, weight/s)
        hinge(b, dest, expr, -hi, 6/s, -weight/s)

    def absolute(b, dest, expr, weight=1., gain=110.):
        hinge(b, dest, expr, 0, gain, weight)
        hinge(b, dest, [(i, -a) for i, a in expr], 0, gain, weight)

    def linear(b, dest, expr):
        hinge(b, dest, expr, 0, 1, 1)
        hinge(b, dest, [(i, -a) for i, a in expr], 0, 1, -1)

    tmu, tt = new(), [new() for _ in tiles]
    attention(0, "temporal", 0, [], [(tmu, one(mu))] +
              [(j, one(i)) for i, j in zip(tiles, tt)])
    extremes = []
    for axis in range(2):
        for h, sign in enumerate((1, -1)):
            j = new()
            attention(0, "temporal", 1+2*axis+h,
                      [([], 1, [(steps[axis], sign*13)])], [(j, one(steps[axis]))])
            extremes.append(j)

    nb = []
    for h, (dx, dy, sig) in enumerate(((0, 0, 1.45), (-1.3, 0, .78),
                                        (1.3, 0, .78), (0, -1.3, .78),
                                        (0, 1.3, .78))):
        j = new()
        nb.append(j)
        attention(0, "spatial", h, local(sig, dx, dy), [(j, one(mu))])
    flicker = new()
    attention(0, "spatial", 5, [([], 1, one(regions[0]))],
              [(flicker, [(mu, 1), (tmu, -1)])])

    dark, tissue, black, hot = [new() for _ in range(4)]
    spread, oriented, curved, grain, detail = [new() for _ in range(5)]
    motion1, motion2, motion8, gradient = [new() for _ in range(4)]
    for i, ti in zip(tiles, tt):
        ramp(0, dark, [(i, -1)], -.165, -.080, 1/16)
        ramp(0, tissue, one(i), .175, .30, 1/16)
        ramp(0, black, [(i, -1)], -.034, -.008, 1/16)
        ramp(0, hot, one(i), .76, .93, 1/16)
        absolute(0, spread, [(i, 1), (mu, -1)], 1/16)
        absolute(0, motion1, [(i, 1), (ti, -1), (flicker, -1)], 1/16)
        absolute(0, motion2, [(i, 1), (ti, -1), (mu, -1), (tmu, 1)], 1/16)
    for k in (0, 2, 8, 10):
        cell = [k, k+1, k+4, k+5]
        absolute(0, motion8, [(tiles[i], .25) for i in cell] +
                 [(tt[i], -.25) for i in cell]+[(flicker, -1)], .25)
    for bank, dest in ((steps+lines, oriented), (arcs, curved),
                       (fine, grain), (meso, detail)):
        for i in bank:
            absolute(0, dest, one(i), 1/len(bank))
    for i in nb[1:]:
        absolute(0, gradient, [(i, 1), (mu, -1)], .18)
    for i, j in ((nb[1], nb[2]), (nb[3], nb[4])):
        absolute(0, gradient, [(i, 1), (j, -1)], .14)

    continuity, agree, broad = new(), new(), new()
    for r in range(3):
        for c in range(3):
            a = 4*r+c
            for u, v in ((1, 4), (4, 1)):
                g1 = [(tiles[a+u], 1), (tiles[a], -1)]
                g2 = [(tiles[a+v+u], 1), (tiles[a+v], -1)]
                absolute(0, continuity, g1+g2, 1/36)
                absolute(0, continuity, g1+[(i, -v) for i, v in g2], -1/36)
    for inner, outer in scales:
        absolute(0, agree, [(inner, 1), (outer, 1)], .5/len(scales))
        absolute(0, agree, [(inner, 1), (outer, -1)], -.5/len(scales))
        absolute(0, broad, one(outer), 1/len(scales))

    # Temporal soft tails of a de-flickered patch mean. A location swept
    # by a wall can change coherently from blood-like to tissue-like.
    tails = [new(), new()]
    for h, sign in enumerate((1., -1.)):
        attention(1, "temporal", h,
                  [([], 1, [(mu, 16*sign), (flicker, -16*sign)])],
                  [(tails[h], [(mu, 1), (flicker, -1)])])

    ld, lt = new(), new()
    attention(1, "spatial", 0, local(1.4), [(ld, one(dark)), (lt, one(tissue))])
    crest, floor, wall_detail, blood_detail, blood_spread = [new() for _ in range(5)]
    attention(1, "spatial", 1, local(1.65) +
              [([], 1, [(mu, 9), (spread, 6), (hot, -2)])],
              [(crest, [(mu, 1), (spread, .8)]), (wall_detail, one(detail))])
    attention(1, "spatial", 2, local(1.65) +
              [([], 1, [(mu, -10), (nb[0], 1.5)])],
              [(floor, one(mu)), (blood_detail, one(detail)), (blood_spread, one(spread))])

    interface, clarity, layout, sharp, noise, moving = [new() for _ in range(6)]
    linear(1, interface, one(ld))
    hinge(1, interface, [(ld, 1), (lt, -1)], 0, 95, -1)
    ramp(1, clarity, [(spread, .46), (oriented, .34), (curved, .20)], .018, .093)
    ramp(1, layout, one(gradient), .022, .145)
    ramp(1, sharp, [(detail, .80), (curved, .20)], .016, .085)
    ramp(1, noise, [(grain, 1), (detail, -.85), (spread, -.40)], .035, .15)
    ramp(1, moving, [(motion1, .34), (motion8, .30), (motion2, .26),
                     (extremes[0], .05), (extremes[1], -.05),
                     (extremes[2], .05), (extremes[3], -.05)], .009, .060)

    span, lumen, wall, organized, texture_sep = [new() for _ in range(5)]
    ramp(1, span, [(crest, 1), (floor, -1.28), (blood_spread, -.7)], .045, .245)
    ramp(1, lumen, [(crest, 1), (mu, -1.30), (spread, -.80), (grain, -.45)],
         .030, .195)
    ramp(1, wall, [(mu, 1), (spread, .82), (oriented, .48),
                   (floor, -1.25), (blood_spread, -.50)], .030, .180)
    ramp(1, organized, [(oriented, .57), (curved, .28), (continuity, .85),
                        (gradient, .13), (grain, -.25), (mu, -.050)], .009, .087)
    ramp(1, texture_sep, [(wall_detail, 1), (blood_detail, -1.25)], .004, .055)
    acuity, coherent_move, sweep = new(), new(), new()
    ramp(1, acuity, [(agree, 1), (broad, -.23), (continuity, .24),
                     (grain, -.08)], .003, .046)
    ramp(1, coherent_move, [(motion8, .75), (motion1, .25), (motion2, -.66),
                            (mu, -.020)], .003, .043)
    ramp(1, sweep, [(tails[0], 1), (tails[1], -1.18), (grain, -.24),
                    (motion2, -.45)], .012, .120)

    sides = []
    for h, (dx, dy) in enumerate(((-1.6, 0), (1.6, 0), (0, -1.6),
                                  (0, 1.6), (-1.15, -1.15), (1.15, 1.15))):
        j = new()
        sides.append(j)
        attention(2, "spatial", h, local(1., dx, dy),
                  [(j, [(wall, .76), (organized, .24)])])
    paired, boundary, live_edge = new(), new(), new()
    for i in (0, 2, 4):
        hinge(2, paired, [(lumen, 1), (sides[i], .5), (sides[i+1], .5)],
              -.98, 24, 1/3)
    hinge(2, boundary, [(wall, 1), (organized, 1)], -.98, 24, 1)
    hinge(2, live_edge, [(moving, 1), (organized, .72), (wall, .28)], -.98, 24, 1)

    directions = [(1., 0.), (-1., 0.), (.5, .866), (-.5, -.866),
                  (-.5, .866), (.5, -.866)]
    rims = []
    for dx, dy in directions:
        rim = new()
        rims.append(rim)
        norm = abs(dx)+abs(dy)
        ix, iy = nb[1 if dx > 0 else 2], nb[3 if dy > 0 else 4]
        ramp(2, rim, [(mu, 1), (ix, -abs(dx)/norm), (iy, -abs(dy)/norm),
                      (steps[0], .32*dx), (steps[1], .32*dy), (spread, .45),
                      (grain, -.22)], .014, .158)

    sources = [tissue, dark, interface, clarity, layout, sharp, moving, black,
               hot, noise, span, paired, boundary, live_edge, organized, texture_sep]
    summaries, scores = [], []
    for h in range(6):
        row = [new() for _ in sources]
        summaries.append(row)
        attention(3, "spatial", h, [([], 1, one(regions[h]))],
                  [(j, one(i)) for j, i in zip(row, sources)])
        s = new()
        scores.append(s)
        for i, lo, hi, a in zip(
            row[:10],
            (.045, .05, .025, .14, .15, .13, .07, .34, .045, .08),
            (.26, .31, .185, .55, .55, .55, .44, .78, .32, .43),
            (.18, .12, .20, .20, .10, .13, .07, -.25, -.26, -.25)
        ):
            ramp(3, s, one(i), lo, hi, .60*a)
        if h == 0:
            ramp(3, s, [(row[1], -1)], -.085, -.015, -.10)
        for i, lo, hi, a in zip(
            row[10:],
            (.16, .025, .042, .028, .12, .10),
            (.76, .270, .340, .290, .56, .63),
            (.21, .22, .23, .08, .17, .09)
        ):
            ramp(3, s, one(i), lo, hi, .40*a)

    expr = list(zip(scores, (.43, .09, .16, .14, .09, .09)))
    avg, low = new(), new()
    attention(4, "temporal", 0, [], [(avg, expr)])
    attention(4, "temporal", 1, [([], 1, [(i, -5*a) for i, a in expr])],
              [(low, expr)])
    baseline = new()
    linear(4, baseline, [(avg, .84), (low, .16)])
    lb, rb = summaries[4][7], summaries[5][7]
    for i, j in ((lb, rb), (rb, lb)):
        ramp(4, baseline, [(i, 1), (j, -1)], .32, .75, -.060)
    ramp(4, baseline, [(summaries[3][7], 1), (summaries[2][7], -1)],
         .32, .78, -.045)

    rays = []
    for h, (dx, dy) in enumerate(directions):
        echo, j = new(), new()
        rim = rims[h]
        rays.append(j)
        attention(4, "spatial", h, local(.90, 2.35*dx, 2.35*dy) +
                  [([], 1, [(mu, 3.5), (spread, 3), (rim, 1.7),
                            (organized, .55), (hot, -1.5)])],
                  [(echo, [(mu, 1), (spread, .58)]),
                   (j, [(rim, .18), (acuity, .12*.64), (organized, .12*.36)])])
        ramp(4, j, [(echo, 1), (mu, -1.25), (spread, -.82), (grain, -.30)],
             .021, .215, .70)

    enclosure = new()
    linear(5, enclosure, [(i, 1/6) for i in rays])
    for k in (0, 2, 4):
        absolute(5, enclosure, [(rays[k], 1), (rays[k+1], -1)], -.13, 40)

    wallscores = []
    for h in range(6):
        j = new()
        wallscores.append(j)
        key = [(regions[h], 1), (boundary, 1.20), (wall, .72),
               (interface, .60), (hot, -1.6)]
        attention(5, "spatial", h, [([], 1, key)],
                  [(j, [(acuity, .53), (organized, .27), (coherent_move, .20),
                        (noise, -.22)])])

    persistent = new()
    attention(6, "temporal", 0,
              [([(ts, .55)], 0, one(ts)), ([], 1, [(ts2, -.275)])],
              [(persistent, one(enclosure))])

    zonal = []
    for h in range(6):
        j, z = new(), new()
        zonal.append(z)
        key = [(regions[h], 1), (lumen, 1.45), (ld, .72), (mu, -2.0),
               (black, -.32), (persistent, 1.10)]
        attention(6, "spatial", h, [([], 1, key)],
                  [(j, [(enclosure, .77), (persistent, .23)])])
        ramp(6, z, one(j), .22, .83, .68)
        ramp(6, z, one(wallscores[h]), .18, .73, .32)

    region_weights = (.38, .115, .18, .125, .10, .10)
    border_score = new()
    linear(7, border_score, list(zip(zonal, region_weights)))

    # Look farther down approximately the same beam. Use a broad aperture:
    # a chamber need not end at a specified distance. A long dark acoustic
    # shadow has little positive distal contrast at either distance.
    recovery = new()
    for h, (dist, sig, coeff) in enumerate(((2.15, .83, .52), (3.65, 1.12, .48))):
        j = new()
        z = 1/sig**2
        dot = [([(px, z*(1+.091*dist))], 0, one(px)),
               ([(py, z)], dist*z, one(py)),
               ([], 1, [(p2, -.5*z), (regions[0], .50), (wall, .95),
                         (hot, -1.4)])]
        attention(7, "spatial", h, dot, [(j, [(mu, 1), (spread, .45)])])
        ramp(7, recovery, [(j, 1), (mu, -1.24), (spread, -.85),
                           (nb[0], -.14), (grain, -.25)], .016, .196, coeff)

    # Use regional conditional expectations instead of the single brightest
    # or darkest token. Cavity selection relies in part on the surroundings,
    # so noise and clutter INSIDE a plausible cavity still affect its score.
    sep_scores = []
    for h in range(6):
        t, mv, c, rec, q = [new() for _ in range(5)]
        sep_scores.append(q)
        wk = [(regions[h], 1.18), (wall, 2.25), (boundary, .82),
              (ld, .72), (hot, -2.35), (black, -.90)]
        ck = [(regions[h], 1.32), (ld, 1.50), (lt, -.54),
              (persistent, 2.12), (lumen, 1.08), (black, -.52)]
        attention(8, "spatial", h, [([], 1, wk)],
                  [(t, [(mu, 1), (spread, .47)]),
                   (mv, [(sweep, .75), (coherent_move, .25)])])
        attention(9, "spatial", h, [([], 1, ck)],
                  [(c, [(mu, 1), (spread, 1.10), (grain, .20)]),
                   (rec, one(recovery))])
        # Linear inequalities in (t,c) compare signal ratios without
        # dividing by a potentially near-zero blood-pool intensity.
        ramp(9, q, [(t, 1), (c, -1.25)], .019, .215, .34)
        ramp(9, q, [(t, 1), (c, -2.25)], -.052, .135, .23)
        ramp(9, q, [(t, 1), (c, -3.40)], -.092, .095, .12)
        ramp(9, q, one(rec), .19, .76, .22)
        ramp(9, q, one(mv), .075, .46, .09)

    sep_expr = list(zip(sep_scores, region_weights))
    sep_low, sep_score = new(), new()
    attention(10, "temporal", 0, [([], 1, [(i, -4.2*a) for i, a in sep_expr])],
              [(sep_low, sep_expr)])
    linear(10, sep_score, [(i, .74*a) for i, a in sep_expr]+[(sep_low, .26)])

    # Keep most weight on the previously stronger ranking, but reduce its
    # decision threshold rather than imposing a hard quota of "good" clips.
    old, added = .70, .30
    hw[0, baseline] = 3.5*old*.67
    hw[0, border_score] = 3.5*old*.33
    hw[0, sep_score] = 3.5*added
    hw[1] = -hw[0]
    bias = -3.5*(old*.447 + added*.475)
    hb[:] = (bias, -bias)
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `quality`: balanced accuracy 0.669 (chance 0.500), accuracy 0.669
AUROC of your `bad` probability: 0.745 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.500                          53
bad              0.838                         107
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      40            40
bad                       13            67
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # Return to the chamber/enclosure design: adding tangential contour
    # strength reduced ranking performance. The new cue compares estimated
    # tissue signal with an upper estimate of blood-pool signal at similar
    # depths. Distal echo recovery helps distinguish a cavity from a shadow.
    w = {}

    def zeros(key, shape):
        w[key] = np.zeros(shape, dtype=np.float32)
        return w[key]

    ps = zeros("pos_spatial", (196, 384))
    pt = zeros("pos_temporal", (16, 384))
    pe = zeros("patch_embed.weight", (384, 256))
    zeros("patch_embed.bias", (384,))
    for b in range(12):
        p = f"blocks.{b}."
        for a in ("attn_temporal.", "attn_spatial."):
            zeros(p+a+"qkv.weight", (1152, 384))
            zeros(p+a+"qkv.bias", (1152,))
            zeros(p+a+"proj.weight", (384, 384))
            zeros(p+a+"proj.bias", (384,))
        zeros(p+"fc1.weight", (1536, 384))
        zeros(p+"fc1.bias", (1536,))
        zeros(p+"fc2.weight", (384, 1536))
        zeros(p+"fc2.bias", (384,))
    hw = zeros("heads.quality.weight", (2, 384))
    hb = zeros("heads.quality.bias", (2,))

    cursor = 0

    def new():
        nonlocal cursor
        j = cursor
        cursor += 1
        assert cursor <= 384
        return j

    def one(i):
        return [(i, 1.)]

    def filt(a):
        i = new()
        pe[i] = np.asarray(a, dtype=np.float32).reshape(256)
        return i

    def contrast(a):
        a = a.astype(np.float64)
        a -= a.mean()
        return filt(a / np.maximum(a, 0).sum())

    mu = filt(np.full((16, 16), 1/256))
    tiles = []
    for r in range(4):
        for c in range(4):
            a = np.zeros((16, 16))
            a[4*r:4*r+4, 4*c:4*c+4] = 1/16
            tiles.append(filt(a))

    yy, xx = np.mgrid[:16, :16].astype(np.float64) - 7.5
    steps, lines, arcs, scales = [], [], [], []
    for theta in (0., math.pi/2, math.pi/4, -math.pi/4):
        u = xx*math.cos(theta) + yy*math.sin(theta)
        v = -xx*math.sin(theta) + yy*math.cos(theta)
        steps.append(contrast(np.tanh(u/1.3)))
        for o in (-2.5, 2.5):
            lines.append(contrast(np.exp(-.5*((u-o)/1.65)**2)))
        arcs.append(contrast(np.exp(-.5*((u+1.5-v*v/15)/1.6)**2)))
        for o in (-3, 0, 3):
            pair = []
            for d, sig in ((1.5, .85), (3.6, 1.25)):
                a = np.exp(-.5*((u-o-d)/sig)**2 - .5*(v/3.9)**2)
                b = np.exp(-.5*((u-o+d)/sig)**2 - .5*(v/3.9)**2)
                pair.append(filt(a/a.sum() - b/b.sum()))
            scales.append(pair)
    radius = np.hypot(xx, yy)
    arcs += [contrast(np.exp(-.5*(radius/3.2)**2)),
             contrast(np.exp(-.5*((radius-5.2)/1.45)**2))]

    fine, meso = [], []
    for r in (1, 4, 8, 12):
        for c in (1, 5, 9, 13):
            for dr, dc in ((1, 0), (0, 1)):
                a = np.zeros((16, 16))
                a[r, c], a[r+dr, c+dc] = 1, -1
                fine.append(filt(a))
    for r in (0, 5, 10):
        for c in (0, 5, 10):
            for dr, dc in ((3, 0), (0, 3)):
                a = np.zeros((16, 16))
                a[r:r+3, c:c+3] += 1/9
                a[r+dr:r+dr+3, c+dc:c+dc+3] -= 1/9
                meso.append(filt(a))

    px, py, p2, ts, ts2 = [new() for _ in range(5)]
    pt[:, ts] = np.arange(16)-7.5
    pt[:, ts2] = pt[:, ts]**2
    regions = [new() for _ in range(6)]
    for r in range(14):
        for c in range(14):
            j = 14*r+c
            X, Y = c-6.5, r-6.5
            x, depth = X/7, (r+.5)/14
            ps[j, [px, py, p2]] = (X, Y, X*X+Y*Y)
            width = .095+.85*depth
            fan = -.5*(max(0., abs(x)-width)/(.07+.04*depth))**2
            fan -= .5*(max(0., depth-.90)/.07)**2
            for i, (z, sz, side) in enumerate((
                (.55, .34, 0), (.29, .15, 0), (.54, .16, 0),
                (.78, .14, 0), (.57, .24, -1), (.57, .24, 1)
            )):
                prior = fan - .5*((depth-z)/sz)**2
                if side:
                    prior -= .5*((x-side*.60*width)/(.13+.14*depth))**2
                ps[j, regions[i]] = prior

    def attention(b, axis, head, dot, values):
        p = f"blocks.{b}.attn_{axis}."
        mat, bias, proj = w[p+"qkv.weight"], w[p+"qkv.bias"], w[p+"proj.weight"]
        off = 64*head
        assert len(dot) <= 64 and len(values) <= 64
        for u, (q, intercept, k) in enumerate(dot):
            bias[off+u] = 8*intercept
            for i, a in q:
                mat[off+u, i] += 8*a
            for i, a in k:
                mat[384+off+u, i] += a
        for u, (dest, v) in enumerate(values):
            for i, a in v:
                mat[768+off+u, i] += a
            proj[dest, off+u] = 1

    def local(sigma, dx=0., dy=0.):
        h = 1/(sigma*sigma)
        return [([(px, h)], dx*h, one(px)), ([(py, h)], dy*h, one(py)),
                ([], 1, [(p2, -.5*h), (regions[0], .45)])]

    used = [0]*12

    def hinge(b, dest, expr, intercept, gain, coeff):
        n = used[b]
        used[b] += 1
        assert n < 1536
        p = f"blocks.{b}."
        for i, a in expr:
            w[p+"fc1.weight"][n, i] += gain*a
        w[p+"fc1.bias"][n] = gain*intercept
        w[p+"fc2.weight"][dest, n] = coeff/gain

    def ramp(b, dest, expr, lo, hi, weight=1.):
        s = hi-lo
        hinge(b, dest, expr, -lo, 6/s, weight/s)
        hinge(b, dest, expr, -hi, 6/s, -weight/s)

    def absolute(b, dest, expr, weight=1., gain=110.):
        hinge(b, dest, expr, 0, gain, weight)
        hinge(b, dest, [(i, -a) for i, a in expr], 0, gain, weight)

    def linear(b, dest, expr):
        hinge(b, dest, expr, 0, 1, 1)
        hinge(b, dest, [(i, -a) for i, a in expr], 0, 1, -1)

    tmu, tt = new(), [new() for _ in tiles]
    attention(0, "temporal", 0, [], [(tmu, one(mu))] +
              [(j, one(i)) for i, j in zip(tiles, tt)])
    extremes = []
    for axis in range(2):
        for h, sign in enumerate((1, -1)):
            j = new()
            attention(0, "temporal", 1+2*axis+h,
                      [([], 1, [(steps[axis], sign*13)])], [(j, one(steps[axis]))])
            extremes.append(j)

    nb = []
    for h, (dx, dy, sig) in enumerate(((0, 0, 1.45), (-1.3, 0, .78),
                                        (1.3, 0, .78), (0, -1.3, .78),
                                        (0, 1.3, .78))):
        j = new()
        nb.append(j)
        attention(0, "spatial", h, local(sig, dx, dy), [(j, one(mu))])
    flicker = new()
    attention(0, "spatial", 5, [([], 1, one(regions[0]))],
              [(flicker, [(mu, 1), (tmu, -1)])])

    dark, tissue, black, hot = [new() for _ in range(4)]
    spread, oriented, curved, grain, detail = [new() for _ in range(5)]
    motion1, motion2, motion8, gradient = [new() for _ in range(4)]
    for i, ti in zip(tiles, tt):
        ramp(0, dark, [(i, -1)], -.165, -.080, 1/16)
        ramp(0, tissue, one(i), .175, .30, 1/16)
        ramp(0, black, [(i, -1)], -.034, -.008, 1/16)
        ramp(0, hot, one(i), .76, .93, 1/16)
        absolute(0, spread, [(i, 1), (mu, -1)], 1/16)
        absolute(0, motion1, [(i, 1), (ti, -1), (flicker, -1)], 1/16)
        absolute(0, motion2, [(i, 1), (ti, -1), (mu, -1), (tmu, 1)], 1/16)
    for k in (0, 2, 8, 10):
        cell = [k, k+1, k+4, k+5]
        absolute(0, motion8, [(tiles[i], .25) for i in cell] +
                 [(tt[i], -.25) for i in cell]+[(flicker, -1)], .25)
    for bank, dest in ((steps+lines, oriented), (arcs, curved),
                       (fine, grain), (meso, detail)):
        for i in bank:
            absolute(0, dest, one(i), 1/len(bank))
    for i in nb[1:]:
        absolute(0, gradient, [(i, 1), (mu, -1)], .18)
    for i, j in ((nb[1], nb[2]), (nb[3], nb[4])):
        absolute(0, gradient, [(i, 1), (j, -1)], .14)

    continuity, agree, broad = new(), new(), new()
    for r in range(3):
        for c in range(3):
            a = 4*r+c
            for u, v in ((1, 4), (4, 1)):
                g1 = [(tiles[a+u], 1), (tiles[a], -1)]
                g2 = [(tiles[a+v+u], 1), (tiles[a+v], -1)]
                absolute(0, continuity, g1+g2, 1/36)
                absolute(0, continuity, g1+[(i, -v) for i, v in g2], -1/36)
    for inner, outer in scales:
        absolute(0, agree, [(inner, 1), (outer, 1)], .5/len(scales))
        absolute(0, agree, [(inner, 1), (outer, -1)], -.5/len(scales))
        absolute(0, broad, one(outer), 1/len(scales))

    # Temporal soft tails of a de-flickered patch mean. A location swept
    # by a wall can change coherently from blood-like to tissue-like.
    tails = [new(), new()]
    for h, sign in enumerate((1., -1.)):
        attention(1, "temporal", h,
                  [([], 1, [(mu, 16*sign), (flicker, -16*sign)])],
                  [(tails[h], [(mu, 1), (flicker, -1)])])

    ld, lt = new(), new()
    attention(1, "spatial", 0, local(1.4), [(ld, one(dark)), (lt, one(tissue))])
    crest, floor, wall_detail, blood_detail, blood_spread = [new() for _ in range(5)]
    attention(1, "spatial", 1, local(1.65) +
              [([], 1, [(mu, 9), (spread, 6), (hot, -2)])],
              [(crest, [(mu, 1), (spread, .8)]), (wall_detail, one(detail))])
    attention(1, "spatial", 2, local(1.65) +
              [([], 1, [(mu, -10), (nb[0], 1.5)])],
              [(floor, one(mu)), (blood_detail, one(detail)), (blood_spread, one(spread))])

    interface, clarity, layout, sharp, noise, moving = [new() for _ in range(6)]
    linear(1, interface, one(ld))
    hinge(1, interface, [(ld, 1), (lt, -1)], 0, 95, -1)
    ramp(1, clarity, [(spread, .46), (oriented, .34), (curved, .20)], .018, .093)
    ramp(1, layout, one(gradient), .022, .145)
    ramp(1, sharp, [(detail, .80), (curved, .20)], .016, .085)
    ramp(1, noise, [(grain, 1), (detail, -.85), (spread, -.40)], .035, .15)
    ramp(1, moving, [(motion1, .34), (motion8, .30), (motion2, .26),
                     (extremes[0], .05), (extremes[1], -.05),
                     (extremes[2], .05), (extremes[3], -.05)], .009, .060)

    span, lumen, wall, organized, texture_sep = [new() for _ in range(5)]
    ramp(1, span, [(crest, 1), (floor, -1.28), (blood_spread, -.7)], .045, .245)
    ramp(1, lumen, [(crest, 1), (mu, -1.30), (spread, -.80), (grain, -.45)],
         .030, .195)
    ramp(1, wall, [(mu, 1), (spread, .82), (oriented, .48),
                   (floor, -1.25), (blood_spread, -.50)], .030, .180)
    ramp(1, organized, [(oriented, .57), (curved, .28), (continuity, .85),
                        (gradient, .13), (grain, -.25), (mu, -.050)], .009, .087)
    ramp(1, texture_sep, [(wall_detail, 1), (blood_detail, -1.25)], .004, .055)
    acuity, coherent_move, sweep = new(), new(), new()
    ramp(1, acuity, [(agree, 1), (broad, -.23), (continuity, .24),
                     (grain, -.08)], .003, .046)
    ramp(1, coherent_move, [(motion8, .75), (motion1, .25), (motion2, -.66),
                            (mu, -.020)], .003, .043)
    ramp(1, sweep, [(tails[0], 1), (tails[1], -1.18), (grain, -.24),
                    (motion2, -.45)], .012, .120)

    sides = []
    for h, (dx, dy) in enumerate(((-1.6, 0), (1.6, 0), (0, -1.6),
                                  (0, 1.6), (-1.15, -1.15), (1.15, 1.15))):
        j = new()
        sides.append(j)
        attention(2, "spatial", h, local(1., dx, dy),
                  [(j, [(wall, .76), (organized, .24)])])
    paired, boundary, live_edge = new(), new(), new()
    for i in (0, 2, 4):
        hinge(2, paired, [(lumen, 1), (sides[i], .5), (sides[i+1], .5)],
              -.98, 24, 1/3)
    hinge(2, boundary, [(wall, 1), (organized, 1)], -.98, 24, 1)
    hinge(2, live_edge, [(moving, 1), (organized, .72), (wall, .28)], -.98, 24, 1)

    directions = [(1., 0.), (-1., 0.), (.5, .866), (-.5, -.866),
                  (-.5, .866), (.5, -.866)]
    rims = []
    for dx, dy in directions:
        rim = new()
        rims.append(rim)
        norm = abs(dx)+abs(dy)
        ix, iy = nb[1 if dx > 0 else 2], nb[3 if dy > 0 else 4]
        ramp(2, rim, [(mu, 1), (ix, -abs(dx)/norm), (iy, -abs(dy)/norm),
                      (steps[0], .32*dx), (steps[1], .32*dy), (spread, .45),
                      (grain, -.22)], .014, .158)

    sources = [tissue, dark, interface, clarity, layout, sharp, moving, black,
               hot, noise, span, paired, boundary, live_edge, organized, texture_sep]
    summaries, scores = [], []
    for h in range(6):
        row = [new() for _ in sources]
        summaries.append(row)
        attention(3, "spatial", h, [([], 1, one(regions[h]))],
                  [(j, one(i)) for j, i in zip(row, sources)])
        s = new()
        scores.append(s)
        for i, lo, hi, a in zip(
            row[:10],
            (.045, .05, .025, .14, .15, .13, .07, .34, .045, .08),
            (.26, .31, .185, .55, .55, .55, .44, .78, .32, .43),
            (.18, .12, .20, .20, .10, .13, .07, -.25, -.26, -.25)
        ):
            ramp(3, s, one(i), lo, hi, .60*a)
        if h == 0:
            ramp(3, s, [(row[1], -1)], -.085, -.015, -.10)
        for i, lo, hi, a in zip(
            row[10:],
            (.16, .025, .042, .028, .12, .10),
            (.76, .270, .340, .290, .56, .63),
            (.21, .22, .23, .08, .17, .09)
        ):
            ramp(3, s, one(i), lo, hi, .40*a)

    expr = list(zip(scores, (.43, .09, .16, .14, .09, .09)))
    avg, low = new(), new()
    attention(4, "temporal", 0, [], [(avg, expr)])
    attention(4, "temporal", 1, [([], 1, [(i, -5*a) for i, a in expr])],
              [(low, expr)])
    baseline = new()
    linear(4, baseline, [(avg, .84), (low, .16)])
    lb, rb = summaries[4][7], summaries[5][7]
    for i, j in ((lb, rb), (rb, lb)):
        ramp(4, baseline, [(i, 1), (j, -1)], .32, .75, -.060)
    ramp(4, baseline, [(summaries[3][7], 1), (summaries[2][7], -1)],
         .32, .78, -.045)

    rays = []
    for h, (dx, dy) in enumerate(directions):
        echo, j = new(), new()
        rim = rims[h]
        rays.append(j)
        attention(4, "spatial", h, local(.90, 2.35*dx, 2.35*dy) +
                  [([], 1, [(mu, 3.5), (spread, 3), (rim, 1.7),
                            (organized, .55), (hot, -1.5)])],
                  [(echo, [(mu, 1), (spread, .58)]),
                   (j, [(rim, .18), (acuity, .12*.64), (organized, .12*.36)])])
        ramp(4, j, [(echo, 1), (mu, -1.25), (spread, -.82), (grain, -.30)],
             .021, .215, .70)

    enclosure = new()
    linear(5, enclosure, [(i, 1/6) for i in rays])
    for k in (0, 2, 4):
        absolute(5, enclosure, [(rays[k], 1), (rays[k+1], -1)], -.13, 40)

    wallscores = []
    for h in range(6):
        j = new()
        wallscores.append(j)
        key = [(regions[h], 1), (boundary, 1.20), (wall, .72),
               (interface, .60), (hot, -1.6)]
        attention(5, "spatial", h, [([], 1, key)],
                  [(j, [(acuity, .53), (organized, .27), (coherent_move, .20),
                        (noise, -.22)])])

    persistent = new()
    attention(6, "temporal", 0,
              [([(ts, .55)], 0, one(ts)), ([], 1, [(ts2, -.275)])],
              [(persistent, one(enclosure))])

    zonal = []
    for h in range(6):
        j, z = new(), new()
        zonal.append(z)
        key = [(regions[h], 1), (lumen, 1.45), (ld, .72), (mu, -2.0),
               (black, -.32), (persistent, 1.10)]
        attention(6, "spatial", h, [([], 1, key)],
                  [(j, [(enclosure, .77), (persistent, .23)])])
        ramp(6, z, one(j), .22, .83, .68)
        ramp(6, z, one(wallscores[h]), .18, .73, .32)

    region_weights = (.38, .115, .18, .125, .10, .10)
    border_score = new()
    linear(7, border_score, list(zip(zonal, region_weights)))

    # Look farther down approximately the same beam. Use a broad aperture:
    # a chamber need not end at a specified distance. A long dark acoustic
    # shadow has little positive distal contrast at either distance.
    recovery = new()
    for h, (dist, sig, coeff) in enumerate(((2.15, .83, .52), (3.65, 1.12, .48))):
        j = new()
        z = 1/sig**2
        dot = [([(px, z*(1+.091*dist))], 0, one(px)),
               ([(py, z)], dist*z, one(py)),
               ([], 1, [(p2, -.5*z), (regions[0], .50), (wall, .95),
                         (hot, -1.4)])]
        attention(7, "spatial", h, dot, [(j, [(mu, 1), (spread, .45)])])
        ramp(7, recovery, [(j, 1), (mu, -1.24), (spread, -.85),
                           (nb[0], -.14), (grain, -.25)], .016, .196, coeff)

    # Use regional conditional expectations instead of the single brightest
    # or darkest token. Cavity selection relies in part on the surroundings,
    # so noise and clutter INSIDE a plausible cavity still affect its score.
    sep_scores = []
    for h in range(6):
        t, mv, c, rec, q = [new() for _ in range(5)]
        sep_scores.append(q)
        wk = [(regions[h], 1.18), (wall, 2.25), (boundary, .82),
              (ld, .72), (hot, -2.35), (black, -.90)]
        ck = [(regions[h], 1.32), (ld, 1.50), (lt, -.54),
              (persistent, 2.12), (lumen, 1.08), (black, -.52)]
        attention(8, "spatial", h, [([], 1, wk)],
                  [(t, [(mu, 1), (spread, .47)]),
                   (mv, [(sweep, .75), (coherent_move, .25)])])
        attention(9, "spatial", h, [([], 1, ck)],
                  [(c, [(mu, 1), (spread, 1.10), (grain, .20)]),
                   (rec, one(recovery))])
        # Linear inequalities in (t,c) compare signal ratios without
        # dividing by a potentially near-zero blood-pool intensity.
        ramp(9, q, [(t, 1), (c, -1.25)], .019, .215, .34)
        ramp(9, q, [(t, 1), (c, -2.25)], -.052, .135, .23)
        ramp(9, q, [(t, 1), (c, -3.40)], -.092, .095, .12)
        ramp(9, q, one(rec), .19, .76, .22)
        ramp(9, q, one(mv), .075, .46, .09)

    sep_expr = list(zip(sep_scores, region_weights))
    sep_low, sep_score = new(), new()
    attention(10, "temporal", 0, [([], 1, [(i, -4.2*a) for i, a in sep_expr])],
              [(sep_low, sep_expr)])
    linear(10, sep_score, [(i, .74*a) for i, a in sep_expr]+[(sep_low, .26)])

    # Keep most weight on the previously stronger ranking, but reduce its
    # decision threshold rather than imposing a hard quota of "good" clips.
    old, added = .70, .30
    hw[0, baseline] = 3.5*old*.67
    hw[0, border_score] = 3.5*old*.33
    hw[0, sep_score] = 3.5*added
    hw[1] = -hw[0]
    bias = -3.5*(old*.447 + added*.475)
    hb[:] = (bias, -bias)
    return w
```

</details>

## Round 5

<details><summary>Prompt</summary>

Results of round 4 (you have 1 more revision(s) after this one).

We ran the network from your last reply on 160 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `quality`: balanced accuracy 0.669 (chance 0.500), accuracy 0.669
AUROC of your `bad` probability: 0.745 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.500                          53
bad              0.838                         107
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      40            40
bad                       13            67

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # Keep the previous tissue/cavity comparison, but supplement absolute
    # contrast with a gain-tolerant measure: the probability that a tissue
    # sample is brighter than a cavity sample. Compare distributions within
    # each region so that depth-dependent gain is less of a confounder.
    w = {}

    def zeros(key, shape):
        w[key] = np.zeros(shape, dtype=np.float32)
        return w[key]

    ps = zeros("pos_spatial", (196, 384))
    pt = zeros("pos_temporal", (16, 384))
    pe = zeros("patch_embed.weight", (384, 256))
    zeros("patch_embed.bias", (384,))
    for b in range(12):
        p = f"blocks.{b}."
        for a in ("attn_temporal.", "attn_spatial."):
            zeros(p+a+"qkv.weight", (1152, 384))
            zeros(p+a+"qkv.bias", (1152,))
            zeros(p+a+"proj.weight", (384, 384))
            zeros(p+a+"proj.bias", (384,))
        zeros(p+"fc1.weight", (1536, 384))
        zeros(p+"fc1.bias", (1536,))
        zeros(p+"fc2.weight", (384, 1536))
        zeros(p+"fc2.bias", (384,))
    hw = zeros("heads.quality.weight", (2, 384))
    hb = zeros("heads.quality.bias", (2,))

    cursor = 0

    def new():
        nonlocal cursor
        j = cursor
        cursor += 1
        assert cursor <= 384
        return j

    def one(i):
        return [(i, 1.)]

    def neg(expr):
        return [(i, -a) for i, a in expr]

    def filt(a):
        i = new()
        pe[i] = np.asarray(a, dtype=np.float32).reshape(256)
        return i

    def contrast(a):
        a = a.astype(np.float64)
        a -= a.mean()
        return filt(a / np.maximum(a, 0).sum())

    mu = filt(np.full((16, 16), 1/256))
    tiles = []
    for r in range(4):
        for c in range(4):
            a = np.zeros((16, 16))
            a[4*r:4*r+4, 4*c:4*c+4] = 1/16
            tiles.append(filt(a))

    yy, xx = np.mgrid[:16, :16].astype(np.float64) - 7.5
    steps, lines, arcs, scales = [], [], [], []
    for theta in (0., math.pi/2, math.pi/4, -math.pi/4):
        u = xx*math.cos(theta) + yy*math.sin(theta)
        v = -xx*math.sin(theta) + yy*math.cos(theta)
        steps.append(contrast(np.tanh(u/1.3)))
        for o in (-2.5, 2.5):
            lines.append(contrast(np.exp(-.5*((u-o)/1.65)**2)))
        arcs.append(contrast(np.exp(-.5*((u+1.5-v*v/15)/1.6)**2)))
        for o in (-3, 0, 3):
            pair = []
            for d, sig in ((1.5, .85), (3.6, 1.25)):
                a = np.exp(-.5*((u-o-d)/sig)**2 - .5*(v/3.9)**2)
                b = np.exp(-.5*((u-o+d)/sig)**2 - .5*(v/3.9)**2)
                pair.append(filt(a/a.sum() - b/b.sum()))
            scales.append(pair)
    radius = np.hypot(xx, yy)
    arcs += [contrast(np.exp(-.5*(radius/3.2)**2)),
             contrast(np.exp(-.5*((radius-5.2)/1.45)**2))]

    fine, meso = [], []
    for r in (1, 4, 8, 12):
        for c in (1, 5, 9, 13):
            for dr, dc in ((1, 0), (0, 1)):
                a = np.zeros((16, 16))
                a[r, c], a[r+dr, c+dc] = 1, -1
                fine.append(filt(a))
    for r in (0, 5, 10):
        for c in (0, 5, 10):
            for dr, dc in ((3, 0), (0, 3)):
                a = np.zeros((16, 16))
                a[r:r+3, c:c+3] += 1/9
                a[r+dr:r+dr+3, c+dc:c+dc+3] -= 1/9
                meso.append(filt(a))

    px, py, p2, ts, ts2 = [new() for _ in range(5)]
    pt[:, ts] = np.arange(16)-7.5
    pt[:, ts2] = pt[:, ts]**2
    regions = [new() for _ in range(6)]
    for r in range(14):
        for c in range(14):
            j = 14*r+c
            X, Y = c-6.5, r-6.5
            x, depth = X/7, (r+.5)/14
            ps[j, [px, py, p2]] = (X, Y, X*X+Y*Y)
            width = .095+.85*depth
            fan = -.5*(max(0., abs(x)-width)/(.07+.04*depth))**2
            fan -= .5*(max(0., depth-.90)/.07)**2
            for i, (z, sz, side) in enumerate((
                (.55, .34, 0), (.29, .15, 0), (.54, .16, 0),
                (.78, .14, 0), (.57, .24, -1), (.57, .24, 1)
            )):
                prior = fan - .5*((depth-z)/sz)**2
                if side:
                    prior -= .5*((x-side*.60*width)/(.13+.14*depth))**2
                ps[j, regions[i]] = prior

    def attention(b, axis, head, dot, values):
        p = f"blocks.{b}.attn_{axis}."
        mat, bias, proj = w[p+"qkv.weight"], w[p+"qkv.bias"], w[p+"proj.weight"]
        off = 64*head
        assert len(dot) <= 64 and len(values) <= 64
        for u, (q, intercept, k) in enumerate(dot):
            bias[off+u] = 8*intercept
            for i, a in q:
                mat[off+u, i] += 8*a
            for i, a in k:
                mat[384+off+u, i] += a
        for u, (dest, v) in enumerate(values):
            for i, a in v:
                mat[768+off+u, i] += a
            proj[dest, off+u] = 1

    def local(sigma, dx=0., dy=0.):
        h = 1/(sigma*sigma)
        return [([(px, h)], dx*h, one(px)), ([(py, h)], dy*h, one(py)),
                ([], 1, [(p2, -.5*h), (regions[0], .45)])]

    used = [0]*12

    def hinge(b, dest, expr, intercept, gain, coeff):
        n = used[b]
        used[b] += 1
        assert n < 1536
        p = f"blocks.{b}."
        for i, a in expr:
            w[p+"fc1.weight"][n, i] += gain*a
        w[p+"fc1.bias"][n] = gain*intercept
        w[p+"fc2.weight"][dest, n] = coeff/gain

    def ramp(b, dest, expr, lo, hi, weight=1.):
        s = hi-lo
        hinge(b, dest, expr, -lo, 6/s, weight/s)
        hinge(b, dest, expr, -hi, 6/s, -weight/s)

    def absolute(b, dest, expr, weight=1., gain=110.):
        hinge(b, dest, expr, 0, gain, weight)
        hinge(b, dest, neg(expr), 0, gain, weight)

    def linear(b, dest, expr):
        hinge(b, dest, expr, 0, 1, 1)
        hinge(b, dest, neg(expr), 0, 1, -1)

    tmu, tt = new(), [new() for _ in tiles]
    attention(0, "temporal", 0, [], [(tmu, one(mu))] +
              [(j, one(i)) for i, j in zip(tiles, tt)])
    extremes = []
    for axis in range(2):
        for h, sign in enumerate((1, -1)):
            j = new()
            attention(0, "temporal", 1+2*axis+h,
                      [([], 1, [(steps[axis], sign*13)])], [(j, one(steps[axis]))])
            extremes.append(j)

    nb = []
    for h, (dx, dy, sig) in enumerate(((0, 0, 1.45), (-1.3, 0, .78),
                                        (1.3, 0, .78), (0, -1.3, .78),
                                        (0, 1.3, .78))):
        j = new()
        nb.append(j)
        attention(0, "spatial", h, local(sig, dx, dy), [(j, one(mu))])
    flicker = new()
    attention(0, "spatial", 5, [([], 1, one(regions[0]))],
              [(flicker, [(mu, 1), (tmu, -1)])])

    dark, tissue, black, hot = [new() for _ in range(4)]
    spread, oriented, curved, grain, detail = [new() for _ in range(5)]
    motion1, motion2, motion8, gradient = [new() for _ in range(4)]
    cuts = (.030, .056, .090, .132, .184, .252, .346, .487)
    survival = [new() for _ in cuts]
    for i, ti in zip(tiles, tt):
        ramp(0, dark, [(i, -1)], -.165, -.080, 1/16)
        ramp(0, tissue, one(i), .175, .30, 1/16)
        ramp(0, black, [(i, -1)], -.034, -.008, 1/16)
        ramp(0, hot, one(i), .76, .93, 1/16)
        absolute(0, spread, [(i, 1), (mu, -1)], 1/16)
        absolute(0, motion1, [(i, 1), (ti, -1), (flicker, -1)], 1/16)
        absolute(0, motion2, [(i, 1), (ti, -1), (mu, -1), (tmu, 1)], 1/16)
        for j, cut in zip(survival, cuts):
            half = .003 + .075*cut
            ramp(0, j, one(i), cut-half, cut+half, 1/16)
    for k in (0, 2, 8, 10):
        cell = [k, k+1, k+4, k+5]
        absolute(0, motion8, [(tiles[i], .25) for i in cell] +
                 [(tt[i], -.25) for i in cell]+[(flicker, -1)], .25)
    for bank, dest in ((steps+lines, oriented), (arcs, curved),
                       (fine, grain), (meso, detail)):
        for i in bank:
            absolute(0, dest, one(i), 1/len(bank))
    for i in nb[1:]:
        absolute(0, gradient, [(i, 1), (mu, -1)], .18)
    for i, j in ((nb[1], nb[2]), (nb[3], nb[4])):
        absolute(0, gradient, [(i, 1), (j, -1)], .14)

    continuity, agree, broad = new(), new(), new()
    for r in range(3):
        for c in range(3):
            a = 4*r+c
            for u, v in ((1, 4), (4, 1)):
                g1 = [(tiles[a+u], 1), (tiles[a], -1)]
                g2 = [(tiles[a+v+u], 1), (tiles[a+v], -1)]
                absolute(0, continuity, g1+g2, 1/36)
                absolute(0, continuity, g1+neg(g2), -1/36)
    for inner, outer in scales:
        absolute(0, agree, [(inner, 1), (outer, 1)], .5/len(scales))
        absolute(0, agree, [(inner, 1), (outer, -1)], -.5/len(scales))
        absolute(0, broad, one(outer), 1/len(scales))

    tails = [new(), new()]
    for h, sign in enumerate((1., -1.)):
        attention(1, "temporal", h,
                  [([], 1, [(mu, 16*sign), (flicker, -16*sign)])],
                  [(tails[h], [(mu, 1), (flicker, -1)])])
    ld, lt = new(), new()
    attention(1, "spatial", 0, local(1.4), [(ld, one(dark)), (lt, one(tissue))])
    crest, floor, wall_detail, blood_detail, blood_spread = [new() for _ in range(5)]
    attention(1, "spatial", 1, local(1.65) +
              [([], 1, [(mu, 9), (spread, 6), (hot, -2)])],
              [(crest, [(mu, 1), (spread, .8)]), (wall_detail, one(detail))])
    attention(1, "spatial", 2, local(1.65) +
              [([], 1, [(mu, -10), (nb[0], 1.5)])],
              [(floor, one(mu)), (blood_detail, one(detail)), (blood_spread, one(spread))])

    interface, clarity, layout, sharp, noise, moving = [new() for _ in range(6)]
    linear(1, interface, one(ld))
    hinge(1, interface, [(ld, 1), (lt, -1)], 0, 95, -1)
    ramp(1, clarity, [(spread, .46), (oriented, .34), (curved, .20)], .018, .093)
    ramp(1, layout, one(gradient), .022, .145)
    ramp(1, sharp, [(detail, .80), (curved, .20)], .016, .085)
    ramp(1, noise, [(grain, 1), (detail, -.85), (spread, -.40)], .035, .15)
    ramp(1, moving, [(motion1, .34), (motion8, .30), (motion2, .26),
                     (extremes[0], .05), (extremes[1], -.05),
                     (extremes[2], .05), (extremes[3], -.05)], .009, .060)

    span, lumen, wall, organized, texture_sep = [new() for _ in range(5)]
    ramp(1, span, [(crest, 1), (floor, -1.28), (blood_spread, -.7)], .045, .245)
    ramp(1, lumen, [(crest, 1), (mu, -1.30), (spread, -.80), (grain, -.45)],
         .030, .195)
    ramp(1, wall, [(mu, 1), (spread, .82), (oriented, .48),
                   (floor, -1.25), (blood_spread, -.50)], .030, .180)
    ramp(1, organized, [(oriented, .57), (curved, .28), (continuity, .85),
                        (gradient, .13), (grain, -.25), (mu, -.050)], .009, .087)
    ramp(1, texture_sep, [(wall_detail, 1), (blood_detail, -1.25)], .004, .055)
    acuity, coherent_move, sweep = new(), new(), new()
    ramp(1, acuity, [(agree, 1), (broad, -.23), (continuity, .24),
                     (grain, -.08)], .003, .046)
    ramp(1, coherent_move, [(motion8, .75), (motion1, .25), (motion2, -.66),
                            (mu, -.020)], .003, .043)
    ramp(1, sweep, [(tails[0], 1), (tails[1], -1.18), (grain, -.24),
                    (motion2, -.45)], .012, .120)

    sides = []
    for h, (dx, dy) in enumerate(((-1.6, 0), (1.6, 0), (0, -1.6),
                                  (0, 1.6), (-1.15, -1.15), (1.15, 1.15))):
        j = new()
        sides.append(j)
        attention(2, "spatial", h, local(1., dx, dy),
                  [(j, [(wall, .76), (organized, .24)])])
    paired, boundary, live_edge = new(), new(), new()
    for i in (0, 2, 4):
        hinge(2, paired, [(lumen, 1), (sides[i], .5), (sides[i+1], .5)],
              -.98, 24, 1/3)
    hinge(2, boundary, [(wall, 1), (organized, 1)], -.98, 24, 1)
    hinge(2, live_edge, [(moving, 1), (organized, .72), (wall, .28)], -.98, 24, 1)

    directions = [(1., 0.), (-1., 0.), (.5, .866), (-.5, -.866),
                  (-.5, .866), (.5, -.866)]
    rims = []
    for dx, dy in directions:
        rim = new()
        rims.append(rim)
        norm = abs(dx)+abs(dy)
        ix, iy = nb[1 if dx > 0 else 2], nb[3 if dy > 0 else 4]
        ramp(2, rim, [(mu, 1), (ix, -abs(dx)/norm), (iy, -abs(dy)/norm),
                      (steps[0], .32*dx), (steps[1], .32*dy), (spread, .45),
                      (grain, -.22)], .014, .158)

    sources = [tissue, dark, interface, clarity, layout, sharp, moving, black,
               hot, noise, span, paired, boundary, live_edge, organized, texture_sep]
    summaries, scores = [], []
    for h in range(6):
        row = [new() for _ in sources]
        summaries.append(row)
        attention(3, "spatial", h, [([], 1, one(regions[h]))],
                  [(j, one(i)) for j, i in zip(row, sources)])
        s = new()
        scores.append(s)
        for i, lo, hi, a in zip(
            row[:10],
            (.045, .05, .025, .14, .15, .13, .07, .34, .045, .08),
            (.26, .31, .185, .55, .55, .55, .44, .78, .32, .43),
            (.18, .12, .20, .20, .10, .13, .07, -.25, -.26, -.25)
        ):
            ramp(3, s, one(i), lo, hi, .60*a)
        if h == 0:
            ramp(3, s, [(row[1], -1)], -.085, -.015, -.10)
        for i, lo, hi, a in zip(
            row[10:],
            (.16, .025, .042, .028, .12, .10),
            (.76, .270, .340, .290, .56, .63),
            (.21, .22, .23, .08, .17, .09)
        ):
            ramp(3, s, one(i), lo, hi, .40*a)

    expr = list(zip(scores, (.43, .09, .16, .14, .09, .09)))
    avg, low = new(), new()
    attention(4, "temporal", 0, [], [(avg, expr)])
    attention(4, "temporal", 1, [([], 1, [(i, -5*a) for i, a in expr])],
              [(low, expr)])
    baseline = new()
    linear(4, baseline, [(avg, .84), (low, .16)])
    lb, rb = summaries[4][7], summaries[5][7]
    for i, j in ((lb, rb), (rb, lb)):
        ramp(4, baseline, [(i, 1), (j, -1)], .32, .75, -.060)
    ramp(4, baseline, [(summaries[3][7], 1), (summaries[2][7], -1)],
         .32, .78, -.045)

    # Retire the old regional summaries after this MLP has read them.
    # GELU(z)-GELU(-z)=z, so the negative copy cancels the residual.
    for row in summaries:
        for i in row:
            linear(4, i, [(i, -1)])
    for i in tt:
        linear(4, i, [(i, -1)])

    rays = []
    for h, (dx, dy) in enumerate(directions):
        echo, j = new(), new()
        rim = rims[h]
        rays.append(j)
        attention(4, "spatial", h, local(.90, 2.35*dx, 2.35*dy) +
                  [([], 1, [(mu, 3.5), (spread, 3), (rim, 1.7),
                            (organized, .55), (hot, -1.5)])],
                  [(echo, [(mu, 1), (spread, .58)]),
                   (j, [(rim, .18), (acuity, .12*.64), (organized, .12*.36)])])
        ramp(4, j, [(echo, 1), (mu, -1.25), (spread, -.82), (grain, -.30)],
             .021, .215, .70)

    enclosure = new()
    linear(5, enclosure, [(i, 1/6) for i in rays])
    for k in (0, 2, 4):
        absolute(5, enclosure, [(rays[k], 1), (rays[k+1], -1)], -.13, 40)

    wallscores = []
    for h in range(6):
        j = new()
        wallscores.append(j)
        key = [(regions[h], 1), (boundary, 1.20), (wall, .72),
               (interface, .60), (hot, -1.6)]
        attention(5, "spatial", h, [([], 1, key)],
                  [(j, [(acuity, .53), (organized, .27), (coherent_move, .20),
                        (noise, -.22)])])

    persistent = new()
    attention(6, "temporal", 0,
              [([(ts, .55)], 0, one(ts)), ([], 1, [(ts2, -.275)])],
              [(persistent, one(enclosure))])

    zonal = []
    for h in range(6):
        j, z = new(), new()
        zonal.append(z)
        key = [(regions[h], 1), (lumen, 1.45), (ld, .72), (mu, -2.0),
               (black, -.32), (persistent, 1.10)]
        attention(6, "spatial", h, [([], 1, key)],
                  [(j, [(enclosure, .77), (persistent, .23)])])
        ramp(6, z, one(j), .22, .83, .68)
        ramp(6, z, one(wallscores[h]), .18, .73, .32)

    region_weights = (.38, .115, .18, .125, .10, .10)
    border_score = new()
    linear(7, border_score, list(zip(zonal, region_weights)))
    recovery = new()
    for h, (dist, sig, coeff) in enumerate(((2.15, .83, .52), (3.65, 1.12, .48))):
        j = new()
        z = 1/sig**2
        dot = [([(px, z*(1+.091*dist))], 0, one(px)),
               ([(py, z)], dist*z, one(py)),
               ([], 1, [(p2, -.5*z), (regions[0], .50), (wall, .95),
                         (hot, -1.4)])]
        attention(7, "spatial", h, dot, [(j, [(mu, 1), (spread, .45)])])
        ramp(7, recovery, [(j, 1), (mu, -1.24), (spread, -.85),
                           (nb[0], -.14), (grain, -.25)], .016, .196, coeff)

    def product(b, dest, x, x0, y):
        # Polarize the even part of GELU near zero to multiply bounded
        # histogram masses. x0 is the constant part of the first factor.
        g = .10
        k = math.sqrt(2*math.pi)/(8*g)
        for sign in (1, -1):
            joint = x + [(i, sign*a) for i, a in y]
            hinge(b, dest, joint, x0, g, sign*k)
            hinge(b, dest, neg(joint), -x0, g, sign*k)

    sep_scores = []
    for h in range(6):
        t, mv, c, rec, q = [new() for _ in range(5)]
        sep_scores.append(q)
        wk = [(regions[h], 1.18), (wall, 2.25), (boundary, .82),
              (ld, .72), (hot, -2.35), (black, -.90)]
        ck = [(regions[h], 1.32), (ld, 1.50), (lt, -.54),
              (persistent, 2.12), (lumen, 1.08), (black, -.52)]
        T, C = summaries[h][:8], summaries[h][8:]
        attention(8, "spatial", h, [([], 1, wk)],
                  [(t, [(mu, 1), (spread, .47)]),
                   (mv, [(sweep, .75), (coherent_move, .25)])] +
                  [(i, one(j)) for i, j in zip(T, survival)])
        attention(9, "spatial", h, [([], 1, ck)],
                  [(c, [(mu, 1), (spread, 1.10), (grain, .20)]),
                   (rec, one(recovery))] +
                  [(i, one(j)) for i, j in zip(C, survival)])
        ramp(9, q, [(t, 1), (c, -1.25)], .019, .215, .34)
        ramp(9, q, [(t, 1), (c, -2.25)], -.052, .135, .23)
        ramp(9, q, [(t, 1), (c, -3.40)], -.092, .095, .12)
        ramp(9, q, one(rec), .19, .76, .22)
        ramp(9, q, one(mv), .075, .46, .09)

        # Trapezoidal area between the tissue-vs-blood ROC and its diagonal:
        # sum over bins of blood mass times the sum of endpoint gaps.
        # Identical histograms contribute zero; strictly brighter tissue
        # with disjoint histograms contributes one, independent of gain.
        for k in range(9):
            mass, gaps = [], []
            if k > 0:
                mass += [(C[k-1], 1)]
                gaps += [(T[k-1], 1), (C[k-1], -1)]
            if k < 8:
                mass += [(C[k], -1)]
                gaps += [(T[k], 1), (C[k], -1)]
            product(9, tt[h], mass, float(k == 0), gaps)

    sep_expr = list(zip(sep_scores, region_weights))
    sep_low, sep_score = new(), new()
    attention(10, "temporal", 0, [([], 1, [(i, -4.2*a) for i, a in sep_expr])],
              [(sep_low, sep_expr)])
    linear(10, sep_score, [(i, .74*a) for i, a in sep_expr]+[(sep_low, .26)])

    rank_frame, rank_low = tt[6:8]
    for h, weight in enumerate(region_weights):
        ramp(10, rank_frame, one(tt[h]), .12, .70, weight)
    attention(11, "temporal", 0, [([], 1, [(rank_frame, -4)])],
              [(rank_low, one(rank_frame))])

    # Round 4 improved ordering but retained low good recall. Lower the
    # crossover on that margin; keep the new rank cue supplementary.
    retained, added = .78, .22
    hw[0, baseline] = 3.5*retained*.70*.67
    hw[0, border_score] = 3.5*retained*.70*.33
    hw[0, sep_score] = 3.5*retained*.30
    hw[0, rank_frame] = 3.5*added*.79
    hw[0, rank_low] = 3.5*added*.21
    hw[1] = -hw[0]
    bias = -3.5*(retained*.382 + added*.46)
    hb[:] = (bias, -bias)
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `quality`: balanced accuracy 0.644 (chance 0.500), accuracy 0.644
AUROC of your `bad` probability: 0.752 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.825                         109
bad              0.463                          51
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      66            14
bad                       43            37
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # Keep the previous tissue/cavity comparison, but supplement absolute
    # contrast with a gain-tolerant measure: the probability that a tissue
    # sample is brighter than a cavity sample. Compare distributions within
    # each region so that depth-dependent gain is less of a confounder.
    w = {}

    def zeros(key, shape):
        w[key] = np.zeros(shape, dtype=np.float32)
        return w[key]

    ps = zeros("pos_spatial", (196, 384))
    pt = zeros("pos_temporal", (16, 384))
    pe = zeros("patch_embed.weight", (384, 256))
    zeros("patch_embed.bias", (384,))
    for b in range(12):
        p = f"blocks.{b}."
        for a in ("attn_temporal.", "attn_spatial."):
            zeros(p+a+"qkv.weight", (1152, 384))
            zeros(p+a+"qkv.bias", (1152,))
            zeros(p+a+"proj.weight", (384, 384))
            zeros(p+a+"proj.bias", (384,))
        zeros(p+"fc1.weight", (1536, 384))
        zeros(p+"fc1.bias", (1536,))
        zeros(p+"fc2.weight", (384, 1536))
        zeros(p+"fc2.bias", (384,))
    hw = zeros("heads.quality.weight", (2, 384))
    hb = zeros("heads.quality.bias", (2,))

    cursor = 0

    def new():
        nonlocal cursor
        j = cursor
        cursor += 1
        assert cursor <= 384
        return j

    def one(i):
        return [(i, 1.)]

    def neg(expr):
        return [(i, -a) for i, a in expr]

    def filt(a):
        i = new()
        pe[i] = np.asarray(a, dtype=np.float32).reshape(256)
        return i

    def contrast(a):
        a = a.astype(np.float64)
        a -= a.mean()
        return filt(a / np.maximum(a, 0).sum())

    mu = filt(np.full((16, 16), 1/256))
    tiles = []
    for r in range(4):
        for c in range(4):
            a = np.zeros((16, 16))
            a[4*r:4*r+4, 4*c:4*c+4] = 1/16
            tiles.append(filt(a))

    yy, xx = np.mgrid[:16, :16].astype(np.float64) - 7.5
    steps, lines, arcs, scales = [], [], [], []
    for theta in (0., math.pi/2, math.pi/4, -math.pi/4):
        u = xx*math.cos(theta) + yy*math.sin(theta)
        v = -xx*math.sin(theta) + yy*math.cos(theta)
        steps.append(contrast(np.tanh(u/1.3)))
        for o in (-2.5, 2.5):
            lines.append(contrast(np.exp(-.5*((u-o)/1.65)**2)))
        arcs.append(contrast(np.exp(-.5*((u+1.5-v*v/15)/1.6)**2)))
        for o in (-3, 0, 3):
            pair = []
            for d, sig in ((1.5, .85), (3.6, 1.25)):
                a = np.exp(-.5*((u-o-d)/sig)**2 - .5*(v/3.9)**2)
                b = np.exp(-.5*((u-o+d)/sig)**2 - .5*(v/3.9)**2)
                pair.append(filt(a/a.sum() - b/b.sum()))
            scales.append(pair)
    radius = np.hypot(xx, yy)
    arcs += [contrast(np.exp(-.5*(radius/3.2)**2)),
             contrast(np.exp(-.5*((radius-5.2)/1.45)**2))]

    fine, meso = [], []
    for r in (1, 4, 8, 12):
        for c in (1, 5, 9, 13):
            for dr, dc in ((1, 0), (0, 1)):
                a = np.zeros((16, 16))
                a[r, c], a[r+dr, c+dc] = 1, -1
                fine.append(filt(a))
    for r in (0, 5, 10):
        for c in (0, 5, 10):
            for dr, dc in ((3, 0), (0, 3)):
                a = np.zeros((16, 16))
                a[r:r+3, c:c+3] += 1/9
                a[r+dr:r+dr+3, c+dc:c+dc+3] -= 1/9
                meso.append(filt(a))

    px, py, p2, ts, ts2 = [new() for _ in range(5)]
    pt[:, ts] = np.arange(16)-7.5
    pt[:, ts2] = pt[:, ts]**2
    regions = [new() for _ in range(6)]
    for r in range(14):
        for c in range(14):
            j = 14*r+c
            X, Y = c-6.5, r-6.5
            x, depth = X/7, (r+.5)/14
            ps[j, [px, py, p2]] = (X, Y, X*X+Y*Y)
            width = .095+.85*depth
            fan = -.5*(max(0., abs(x)-width)/(.07+.04*depth))**2
            fan -= .5*(max(0., depth-.90)/.07)**2
            for i, (z, sz, side) in enumerate((
                (.55, .34, 0), (.29, .15, 0), (.54, .16, 0),
                (.78, .14, 0), (.57, .24, -1), (.57, .24, 1)
            )):
                prior = fan - .5*((depth-z)/sz)**2
                if side:
                    prior -= .5*((x-side*.60*width)/(.13+.14*depth))**2
                ps[j, regions[i]] = prior

    def attention(b, axis, head, dot, values):
        p = f"blocks.{b}.attn_{axis}."
        mat, bias, proj = w[p+"qkv.weight"], w[p+"qkv.bias"], w[p+"proj.weight"]
        off = 64*head
        assert len(dot) <= 64 and len(values) <= 64
        for u, (q, intercept, k) in enumerate(dot):
            bias[off+u] = 8*intercept
            for i, a in q:
                mat[off+u, i] += 8*a
            for i, a in k:
                mat[384+off+u, i] += a
        for u, (dest, v) in enumerate(values):
            for i, a in v:
                mat[768+off+u, i] += a
            proj[dest, off+u] = 1

    def local(sigma, dx=0., dy=0.):
        h = 1/(sigma*sigma)
        return [([(px, h)], dx*h, one(px)), ([(py, h)], dy*h, one(py)),
                ([], 1, [(p2, -.5*h), (regions[0], .45)])]

    used = [0]*12

    def hinge(b, dest, expr, intercept, gain, coeff):
        n = used[b]
        used[b] += 1
        assert n < 1536
        p = f"blocks.{b}."
        for i, a in expr:
            w[p+"fc1.weight"][n, i] += gain*a
        w[p+"fc1.bias"][n] = gain*intercept
        w[p+"fc2.weight"][dest, n] = coeff/gain

    def ramp(b, dest, expr, lo, hi, weight=1.):
        s = hi-lo
        hinge(b, dest, expr, -lo, 6/s, weight/s)
        hinge(b, dest, expr, -hi, 6/s, -weight/s)

    def absolute(b, dest, expr, weight=1., gain=110.):
        hinge(b, dest, expr, 0, gain, weight)
        hinge(b, dest, neg(expr), 0, gain, weight)

    def linear(b, dest, expr):
        hinge(b, dest, expr, 0, 1, 1)
        hinge(b, dest, neg(expr), 0, 1, -1)

    tmu, tt = new(), [new() for _ in tiles]
    attention(0, "temporal", 0, [], [(tmu, one(mu))] +
              [(j, one(i)) for i, j in zip(tiles, tt)])
    extremes = []
    for axis in range(2):
        for h, sign in enumerate((1, -1)):
            j = new()
            attention(0, "temporal", 1+2*axis+h,
                      [([], 1, [(steps[axis], sign*13)])], [(j, one(steps[axis]))])
            extremes.append(j)

    nb = []
    for h, (dx, dy, sig) in enumerate(((0, 0, 1.45), (-1.3, 0, .78),
                                        (1.3, 0, .78), (0, -1.3, .78),
                                        (0, 1.3, .78))):
        j = new()
        nb.append(j)
        attention(0, "spatial", h, local(sig, dx, dy), [(j, one(mu))])
    flicker = new()
    attention(0, "spatial", 5, [([], 1, one(regions[0]))],
              [(flicker, [(mu, 1), (tmu, -1)])])

    dark, tissue, black, hot = [new() for _ in range(4)]
    spread, oriented, curved, grain, detail = [new() for _ in range(5)]
    motion1, motion2, motion8, gradient = [new() for _ in range(4)]
    cuts = (.030, .056, .090, .132, .184, .252, .346, .487)
    survival = [new() for _ in cuts]
    for i, ti in zip(tiles, tt):
        ramp(0, dark, [(i, -1)], -.165, -.080, 1/16)
        ramp(0, tissue, one(i), .175, .30, 1/16)
        ramp(0, black, [(i, -1)], -.034, -.008, 1/16)
        ramp(0, hot, one(i), .76, .93, 1/16)
        absolute(0, spread, [(i, 1), (mu, -1)], 1/16)
        absolute(0, motion1, [(i, 1), (ti, -1), (flicker, -1)], 1/16)
        absolute(0, motion2, [(i, 1), (ti, -1), (mu, -1), (tmu, 1)], 1/16)
        for j, cut in zip(survival, cuts):
            half = .003 + .075*cut
            ramp(0, j, one(i), cut-half, cut+half, 1/16)
    for k in (0, 2, 8, 10):
        cell = [k, k+1, k+4, k+5]
        absolute(0, motion8, [(tiles[i], .25) for i in cell] +
                 [(tt[i], -.25) for i in cell]+[(flicker, -1)], .25)
    for bank, dest in ((steps+lines, oriented), (arcs, curved),
                       (fine, grain), (meso, detail)):
        for i in bank:
            absolute(0, dest, one(i), 1/len(bank))
    for i in nb[1:]:
        absolute(0, gradient, [(i, 1), (mu, -1)], .18)
    for i, j in ((nb[1], nb[2]), (nb[3], nb[4])):
        absolute(0, gradient, [(i, 1), (j, -1)], .14)

    continuity, agree, broad = new(), new(), new()
    for r in range(3):
        for c in range(3):
            a = 4*r+c
            for u, v in ((1, 4), (4, 1)):
                g1 = [(tiles[a+u], 1), (tiles[a], -1)]
                g2 = [(tiles[a+v+u], 1), (tiles[a+v], -1)]
                absolute(0, continuity, g1+g2, 1/36)
                absolute(0, continuity, g1+neg(g2), -1/36)
    for inner, outer in scales:
        absolute(0, agree, [(inner, 1), (outer, 1)], .5/len(scales))
        absolute(0, agree, [(inner, 1), (outer, -1)], -.5/len(scales))
        absolute(0, broad, one(outer), 1/len(scales))

    tails = [new(), new()]
    for h, sign in enumerate((1., -1.)):
        attention(1, "temporal", h,
                  [([], 1, [(mu, 16*sign), (flicker, -16*sign)])],
                  [(tails[h], [(mu, 1), (flicker, -1)])])
    ld, lt = new(), new()
    attention(1, "spatial", 0, local(1.4), [(ld, one(dark)), (lt, one(tissue))])
    crest, floor, wall_detail, blood_detail, blood_spread = [new() for _ in range(5)]
    attention(1, "spatial", 1, local(1.65) +
              [([], 1, [(mu, 9), (spread, 6), (hot, -2)])],
              [(crest, [(mu, 1), (spread, .8)]), (wall_detail, one(detail))])
    attention(1, "spatial", 2, local(1.65) +
              [([], 1, [(mu, -10), (nb[0], 1.5)])],
              [(floor, one(mu)), (blood_detail, one(detail)), (blood_spread, one(spread))])

    interface, clarity, layout, sharp, noise, moving = [new() for _ in range(6)]
    linear(1, interface, one(ld))
    hinge(1, interface, [(ld, 1), (lt, -1)], 0, 95, -1)
    ramp(1, clarity, [(spread, .46), (oriented, .34), (curved, .20)], .018, .093)
    ramp(1, layout, one(gradient), .022, .145)
    ramp(1, sharp, [(detail, .80), (curved, .20)], .016, .085)
    ramp(1, noise, [(grain, 1), (detail, -.85), (spread, -.40)], .035, .15)
    ramp(1, moving, [(motion1, .34), (motion8, .30), (motion2, .26),
                     (extremes[0], .05), (extremes[1], -.05),
                     (extremes[2], .05), (extremes[3], -.05)], .009, .060)

    span, lumen, wall, organized, texture_sep = [new() for _ in range(5)]
    ramp(1, span, [(crest, 1), (floor, -1.28), (blood_spread, -.7)], .045, .245)
    ramp(1, lumen, [(crest, 1), (mu, -1.30), (spread, -.80), (grain, -.45)],
         .030, .195)
    ramp(1, wall, [(mu, 1), (spread, .82), (oriented, .48),
                   (floor, -1.25), (blood_spread, -.50)], .030, .180)
    ramp(1, organized, [(oriented, .57), (curved, .28), (continuity, .85),
                        (gradient, .13), (grain, -.25), (mu, -.050)], .009, .087)
    ramp(1, texture_sep, [(wall_detail, 1), (blood_detail, -1.25)], .004, .055)
    acuity, coherent_move, sweep = new(), new(), new()
    ramp(1, acuity, [(agree, 1), (broad, -.23), (continuity, .24),
                     (grain, -.08)], .003, .046)
    ramp(1, coherent_move, [(motion8, .75), (motion1, .25), (motion2, -.66),
                            (mu, -.020)], .003, .043)
    ramp(1, sweep, [(tails[0], 1), (tails[1], -1.18), (grain, -.24),
                    (motion2, -.45)], .012, .120)

    sides = []
    for h, (dx, dy) in enumerate(((-1.6, 0), (1.6, 0), (0, -1.6),
                                  (0, 1.6), (-1.15, -1.15), (1.15, 1.15))):
        j = new()
        sides.append(j)
        attention(2, "spatial", h, local(1., dx, dy),
                  [(j, [(wall, .76), (organized, .24)])])
    paired, boundary, live_edge = new(), new(), new()
    for i in (0, 2, 4):
        hinge(2, paired, [(lumen, 1), (sides[i], .5), (sides[i+1], .5)],
              -.98, 24, 1/3)
    hinge(2, boundary, [(wall, 1), (organized, 1)], -.98, 24, 1)
    hinge(2, live_edge, [(moving, 1), (organized, .72), (wall, .28)], -.98, 24, 1)

    directions = [(1., 0.), (-1., 0.), (.5, .866), (-.5, -.866),
                  (-.5, .866), (.5, -.866)]
    rims = []
    for dx, dy in directions:
        rim = new()
        rims.append(rim)
        norm = abs(dx)+abs(dy)
        ix, iy = nb[1 if dx > 0 else 2], nb[3 if dy > 0 else 4]
        ramp(2, rim, [(mu, 1), (ix, -abs(dx)/norm), (iy, -abs(dy)/norm),
                      (steps[0], .32*dx), (steps[1], .32*dy), (spread, .45),
                      (grain, -.22)], .014, .158)

    sources = [tissue, dark, interface, clarity, layout, sharp, moving, black,
               hot, noise, span, paired, boundary, live_edge, organized, texture_sep]
    summaries, scores = [], []
    for h in range(6):
        row = [new() for _ in sources]
        summaries.append(row)
        attention(3, "spatial", h, [([], 1, one(regions[h]))],
                  [(j, one(i)) for j, i in zip(row, sources)])
        s = new()
        scores.append(s)
        for i, lo, hi, a in zip(
            row[:10],
            (.045, .05, .025, .14, .15, .13, .07, .34, .045, .08),
            (.26, .31, .185, .55, .55, .55, .44, .78, .32, .43),
            (.18, .12, .20, .20, .10, .13, .07, -.25, -.26, -.25)
        ):
            ramp(3, s, one(i), lo, hi, .60*a)
        if h == 0:
            ramp(3, s, [(row[1], -1)], -.085, -.015, -.10)
        for i, lo, hi, a in zip(
            row[10:],
            (.16, .025, .042, .028, .12, .10),
            (.76, .270, .340, .290, .56, .63),
            (.21, .22, .23, .08, .17, .09)
        ):
            ramp(3, s, one(i), lo, hi, .40*a)

    expr = list(zip(scores, (.43, .09, .16, .14, .09, .09)))
    avg, low = new(), new()
    attention(4, "temporal", 0, [], [(avg, expr)])
    attention(4, "temporal", 1, [([], 1, [(i, -5*a) for i, a in expr])],
              [(low, expr)])
    baseline = new()
    linear(4, baseline, [(avg, .84), (low, .16)])
    lb, rb = summaries[4][7], summaries[5][7]
    for i, j in ((lb, rb), (rb, lb)):
        ramp(4, baseline, [(i, 1), (j, -1)], .32, .75, -.060)
    ramp(4, baseline, [(summaries[3][7], 1), (summaries[2][7], -1)],
         .32, .78, -.045)

    # Retire the old regional summaries after this MLP has read them.
    # GELU(z)-GELU(-z)=z, so the negative copy cancels the residual.
    for row in summaries:
        for i in row:
            linear(4, i, [(i, -1)])
    for i in tt:
        linear(4, i, [(i, -1)])

    rays = []
    for h, (dx, dy) in enumerate(directions):
        echo, j = new(), new()
        rim = rims[h]
        rays.append(j)
        attention(4, "spatial", h, local(.90, 2.35*dx, 2.35*dy) +
                  [([], 1, [(mu, 3.5), (spread, 3), (rim, 1.7),
                            (organized, .55), (hot, -1.5)])],
                  [(echo, [(mu, 1), (spread, .58)]),
                   (j, [(rim, .18), (acuity, .12*.64), (organized, .12*.36)])])
        ramp(4, j, [(echo, 1), (mu, -1.25), (spread, -.82), (grain, -.30)],
             .021, .215, .70)

    enclosure = new()
    linear(5, enclosure, [(i, 1/6) for i in rays])
    for k in (0, 2, 4):
        absolute(5, enclosure, [(rays[k], 1), (rays[k+1], -1)], -.13, 40)

    wallscores = []
    for h in range(6):
        j = new()
        wallscores.append(j)
        key = [(regions[h], 1), (boundary, 1.20), (wall, .72),
               (interface, .60), (hot, -1.6)]
        attention(5, "spatial", h, [([], 1, key)],
                  [(j, [(acuity, .53), (organized, .27), (coherent_move, .20),
                        (noise, -.22)])])

    persistent = new()
    attention(6, "temporal", 0,
              [([(ts, .55)], 0, one(ts)), ([], 1, [(ts2, -.275)])],
              [(persistent, one(enclosure))])

    zonal = []
    for h in range(6):
        j, z = new(), new()
        zonal.append(z)
        key = [(regions[h], 1), (lumen, 1.45), (ld, .72), (mu, -2.0),
               (black, -.32), (persistent, 1.10)]
        attention(6, "spatial", h, [([], 1, key)],
                  [(j, [(enclosure, .77), (persistent, .23)])])
        ramp(6, z, one(j), .22, .83, .68)
        ramp(6, z, one(wallscores[h]), .18, .73, .32)

    region_weights = (.38, .115, .18, .125, .10, .10)
    border_score = new()
    linear(7, border_score, list(zip(zonal, region_weights)))
    recovery = new()
    for h, (dist, sig, coeff) in enumerate(((2.15, .83, .52), (3.65, 1.12, .48))):
        j = new()
        z = 1/sig**2
        dot = [([(px, z*(1+.091*dist))], 0, one(px)),
               ([(py, z)], dist*z, one(py)),
               ([], 1, [(p2, -.5*z), (regions[0], .50), (wall, .95),
                         (hot, -1.4)])]
        attention(7, "spatial", h, dot, [(j, [(mu, 1), (spread, .45)])])
        ramp(7, recovery, [(j, 1), (mu, -1.24), (spread, -.85),
                           (nb[0], -.14), (grain, -.25)], .016, .196, coeff)

    def product(b, dest, x, x0, y):
        # Polarize the even part of GELU near zero to multiply bounded
        # histogram masses. x0 is the constant part of the first factor.
        g = .10
        k = math.sqrt(2*math.pi)/(8*g)
        for sign in (1, -1):
            joint = x + [(i, sign*a) for i, a in y]
            hinge(b, dest, joint, x0, g, sign*k)
            hinge(b, dest, neg(joint), -x0, g, sign*k)

    sep_scores = []
    for h in range(6):
        t, mv, c, rec, q = [new() for _ in range(5)]
        sep_scores.append(q)
        wk = [(regions[h], 1.18), (wall, 2.25), (boundary, .82),
              (ld, .72), (hot, -2.35), (black, -.90)]
        ck = [(regions[h], 1.32), (ld, 1.50), (lt, -.54),
              (persistent, 2.12), (lumen, 1.08), (black, -.52)]
        T, C = summaries[h][:8], summaries[h][8:]
        attention(8, "spatial", h, [([], 1, wk)],
                  [(t, [(mu, 1), (spread, .47)]),
                   (mv, [(sweep, .75), (coherent_move, .25)])] +
                  [(i, one(j)) for i, j in zip(T, survival)])
        attention(9, "spatial", h, [([], 1, ck)],
                  [(c, [(mu, 1), (spread, 1.10), (grain, .20)]),
                   (rec, one(recovery))] +
                  [(i, one(j)) for i, j in zip(C, survival)])
        ramp(9, q, [(t, 1), (c, -1.25)], .019, .215, .34)
        ramp(9, q, [(t, 1), (c, -2.25)], -.052, .135, .23)
        ramp(9, q, [(t, 1), (c, -3.40)], -.092, .095, .12)
        ramp(9, q, one(rec), .19, .76, .22)
        ramp(9, q, one(mv), .075, .46, .09)

        # Trapezoidal area between the tissue-vs-blood ROC and its diagonal:
        # sum over bins of blood mass times the sum of endpoint gaps.
        # Identical histograms contribute zero; strictly brighter tissue
        # with disjoint histograms contributes one, independent of gain.
        for k in range(9):
            mass, gaps = [], []
            if k > 0:
                mass += [(C[k-1], 1)]
                gaps += [(T[k-1], 1), (C[k-1], -1)]
            if k < 8:
                mass += [(C[k], -1)]
                gaps += [(T[k], 1), (C[k], -1)]
            product(9, tt[h], mass, float(k == 0), gaps)

    sep_expr = list(zip(sep_scores, region_weights))
    sep_low, sep_score = new(), new()
    attention(10, "temporal", 0, [([], 1, [(i, -4.2*a) for i, a in sep_expr])],
              [(sep_low, sep_expr)])
    linear(10, sep_score, [(i, .74*a) for i, a in sep_expr]+[(sep_low, .26)])

    rank_frame, rank_low = tt[6:8]
    for h, weight in enumerate(region_weights):
        ramp(10, rank_frame, one(tt[h]), .12, .70, weight)
    attention(11, "temporal", 0, [([], 1, [(rank_frame, -4)])],
              [(rank_low, one(rank_frame))])

    # Round 4 improved ordering but retained low good recall. Lower the
    # crossover on that margin; keep the new rank cue supplementary.
    retained, added = .78, .22
    hw[0, baseline] = 3.5*retained*.70*.67
    hw[0, border_score] = 3.5*retained*.70*.33
    hw[0, sep_score] = 3.5*retained*.30
    hw[0, rank_frame] = 3.5*added*.79
    hw[0, rank_low] = 3.5*added*.21
    hw[1] = -hw[0]
    bias = -3.5*(retained*.382 + added*.46)
    hb[:] = (bias, -bias)
    return w
```

</details>
