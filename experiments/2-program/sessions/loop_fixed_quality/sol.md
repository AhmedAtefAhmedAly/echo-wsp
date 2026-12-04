# Programming · loop_fixed_quality · GPT-6.2-sol

|  |  |
|---|---|
| Experiment | loop_fixed_quality |
| Arm / run | sol_20261129T000554Z_7895b2 |
| Writer | GPT-6.2-sol |
| Task | quality |

## Test AUROC by round

The round marked * had the best validation AUROC.

| Test set | Round | AUROC |
|---|---|---|
| quality_camus | 0 | 0.65 |
| quality_camus | 1 | 0.65 |
| quality_camus | 2 | 0.65 |
| quality_camus | 3 | 0.65 |
| quality_camus | 4 * | 0.66 |
| quality_camus | 5 | 0.65 |
| quality_private | 0 | 0.65 |
| quality_private | 1 | 0.65 |
| quality_private | 2 | 0.66 |
| quality_private | 3 | 0.66 |
| quality_private | 4 * | 0.67 |
| quality_private | 5 | 0.67 |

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
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build an untrained image-quality heuristic, not a clinically validated classifier."""
    D, FF, DH = 384, 1536, 64
    sd = {
        "pos_spatial": np.zeros((196, D), dtype=np.float32),
        "pos_temporal": np.zeros((16, D), dtype=np.float32),
    }

    def affine(name, n_out, n_in):
        sd[name + ".weight"] = np.zeros((n_out, n_in), dtype=np.float32)
        sd[name + ".bias"] = np.zeros(n_out, dtype=np.float32)

    affine("patch_embed", D, 256)
    for b in range(12):
        for axis in ("temporal", "spatial"):
            name = f"blocks.{b}.attn_{axis}"
            affine(name + ".qkv", 3 * D, D)
            affine(name + ".proj", D, D)
        affine(f"blocks.{b}.fc1", FF, D)
        affine(f"blocks.{b}.fc2", D, FF)
    affine("heads.quality", 2, D)

    channel = 0

    def take(n):
        nonlocal channel
        start = channel
        channel += n
        assert channel <= D
        return list(range(start, channel))

    def mix(*terms):
        # An expression is either a channel index or a sparse linear form.
        out = {}
        for a, gain in terms:
            items = ((a, 1.0),) if isinstance(a, int) else a.items()
            for j, v in items:
                out[j] = out.get(j, 0.0) + gain * v
        return out

    def avg(xs):
        return mix(*((a, 1.0 / len(xs)) for a in xs))

    def row(w, i, a, gain=1.0):
        items = ((a, 1.0),) if isinstance(a, int) else a.items()
        for j, v in items:
            w[i, j] = gain * v

    def mlp(b):
        p = f"blocks.{b}"
        w1, b1 = sd[p + ".fc1.weight"], sd[p + ".fc1.bias"]
        w2, b2 = sd[p + ".fc2.weight"], sd[p + ".fc2.bias"]
        n = 0

        def unit(dst, a, slope, bias, weight):
            nonlocal n
            assert n < FF
            row(w1, n, a, slope)
            b1[n] = bias
            w2[dst, n] = weight
            n += 1

        def offset(dst, value):
            b2[dst] += value

        def ramp(dst, a, lo, hi, weight=1.0):
            # Difference of smooth hinges: approximately 0 below lo and 1 above hi.
            s = 8.0 / (hi - lo)
            unit(dst, a, s, -s * lo, weight / 8.0)
            unit(dst, a, s, -s * hi, -weight / 8.0)

        def magnitude(dst, a, weight=1.0, sharpness=90.0):
            unit(dst, a, sharpness, 0.0, weight / sharpness)
            unit(dst, a, -sharpness, 0.0, weight / sharpness)

        def linear(dst, a, weight=1.0):
            # GELU(z) - GELU(-z) = z.
            unit(dst, a, 1.0, 0.0, weight)
            unit(dst, a, -1.0, 0.0, -weight)

        return offset, ramp, magnitude, linear

    def attention(b, axis, h):
        p = f"blocks.{b}.attn_{axis}"
        w, bias = sd[p + ".qkv.weight"], sd[p + ".qkv.bias"]
        proj = sd[p + ".proj.weight"]

        def put(part, slot, a=None, constant=0.0):
            i = part * D + h * DH + slot
            if a is not None:
                row(w, i, a)
            bias[i] = constant

        def values(pairs):
            for slot, (dst, a) in enumerate(pairs):
                assert slot < DH
                put(2, slot, a)
                proj[dst, h * DH + slot] = 1.0

        return put, values

    # Patch bank: luminance, oriented wall gradients, annular cavity contrast,
    # mid-scale bandpass detail, and fine Haar energies for excess grain.
    mu, = take(1)
    tile = take(16)
    orient = [take(9) for _ in range(4)]
    annulus = take(5)
    band = take(9)
    haar = [take(64) for _ in range(3)]
    micro = take(32)

    Y, X = np.mgrid[0:16, 0:16]
    pe = sd["patch_embed.weight"]

    def filt(dst, a):
        pe[dst] = a.reshape(-1)

    def normalized(a):
        return a / a.sum()

    def balanced(a):
        p, m = np.maximum(a, 0), np.maximum(-a, 0)
        return normalized(p) - normalized(m)

    pe[mu] = 1.0 / 256.0
    for i in range(4):
        for j in range(4):
            pe[tile[4 * i + j]].reshape(16, 16)[
                4 * i:4 * i + 4, 4 * j:4 * j + 4
            ] = 1.0 / 16.0

    u = 1.0 / np.sqrt(2.0)
    dirs = ((1.0, 0.0), (0.0, 1.0), (u, u), (u, -u))
    sites = [(y, x) for y in (3.5, 7.5, 11.5) for x in (3.5, 7.5, 11.5)]
    for k, (y, x) in enumerate(sites):
        dx, dy = X - x, Y - y
        r2 = dx * dx + dy * dy
        envelope = np.exp(-r2 / (2.0 * 2.6**2))
        for d, (vx, vy) in enumerate(dirs):
            filt(orient[d][k], balanced((vx * dx + vy * dy) * envelope))
        center = normalized(np.exp(-r2 / (2.0 * 0.95**2)))
        surround = normalized(np.exp(-r2 / (2.0 * 2.15**2)))
        filt(band[k], balanced(center - surround))

    for dst, (y, x) in zip(
        annulus, ((7.5, 7.5), (4.5, 4.5), (4.5, 10.5), (10.5, 4.5), (10.5, 10.5))
    ):
        r = np.sqrt((X - x)**2 + (Y - y)**2)
        ring = normalized(np.exp(-0.5 * ((r - 3.7) / 0.9)**2))
        center = normalized(np.exp(-0.5 * (r / 1.55)**2))
        # Positive means a bright surround and a darker center.
        filt(dst, balanced(ring - center))

    masks = np.array(
        [[[1, -1], [1, -1]], [[1, 1], [-1, -1]], [[1, -1], [-1, 1]]],
        dtype=np.float32,
    ) * 0.5
    k_micro = 0
    for i in range(8):
        for j in range(8):
            ys, xs = slice(2 * i, 2 * i + 2), slice(2 * j, 2 * j + 2)
            for h in range(3):
                pe[haar[h][8 * i + j]].reshape(16, 16)[ys, xs] = masks[h]
            if (i + j) % 2 == 0:
                pe[micro[k_micro]].reshape(16, 16)[ys, xs] = 0.25
                k_micro += 1

    # Soft sector priors downweight the black corners without fixing a view.
    sx, sy, sr2 = take(3)
    region_names = ("core", "left", "right", "mid", "deep", "outer")
    region = dict(zip(region_names, take(len(region_names))))
    ti, ti2, tprev, tnext = take(4)
    rr, cc = np.mgrid[0:14, 0:14]
    x, y = cc.ravel() - 6.5, rr.ravel() - 6.5
    depth = rr.ravel()

    def sigmoid(z):
        return 1.0 / (1.0 + np.exp(-z))

    core = (
        np.exp(-0.5 * (x / (1.2 + 0.28 * (depth + 0.5)))**2)
        * sigmoid((depth - 1.25) / 0.92)
        * sigmoid((12.55 - depth) / 0.80)
    )
    region_weights = (
        core,
        core * sigmoid(-x / 1.05),
        core * sigmoid(x / 1.05),
        core * np.exp(-0.5 * ((depth - 6.4) / 2.15)**2),
        core * np.exp(-0.5 * ((depth - 10.2) / 1.9)**2),
        sigmoid((np.abs(x) - (1.25 + 0.55 * depth)) / 0.62)
        * sigmoid((11.4 - depth) / 1.05)
        * sigmoid((depth - 0.3) / 0.85),
    )
    ps = sd["pos_spatial"]
    ps[:, sx], ps[:, sy], ps[:, sr2] = x, y, x * x + y * y
    for name, w in zip(region_names, region_weights):
        ps[:, region[name]] = np.log(np.maximum(w, 1e-6))

    t = np.arange(16, dtype=np.float32) - 7.5
    pt = sd["pos_temporal"]
    pt[:, ti], pt[:, ti2] = t, t * t
    pt[:, tprev], pt[:, tnext] = np.maximum(t - 1.0, -7.5), np.minimum(t + 1.0, 7.5)

    def regional(b, h, name, pairs):
        put, values = attention(b, "spatial", h)
        put(0, 0, constant=8.0)  # Cancels the attention scale 1/sqrt(64).
        put(1, 0, region[name])
        values(pairs)

    # Block 0 turns signed filter outputs into local evidence.
    activity, dark, wall, clip, black, intra, fine, diag, arc, cavity, mid_detail = take(11)
    oe = take(4)
    offset, ramp, mag, linear = mlp(0)
    offset(black, 1.0)
    for a in tile:
        ramp(activity, a, 0.018, 0.078, 1.0 / 16.0)
        ramp(dark, a, 0.016, 0.052, 1.0 / 16.0)
        ramp(dark, a, 0.150, 0.240, -1.0 / 16.0)
        ramp(wall, a, 0.200, 0.400, 1.0 / 16.0)
        ramp(black, a, 0.007, 0.028, -1.0 / 16.0)
        mag(intra, mix((a, 1.0), (mu, -1.0)), 1.0 / 16.0)
    for a in micro:
        ramp(clip, a, 0.88, 0.98, 1.0 / 32.0)
    for dst, group in zip(oe, orient):
        for a in group:
            mag(dst, a, 1.0 / 9.0)
    for a in annulus:
        mag(arc, a, 1.0 / 5.0)
        ramp(cavity, a, 0.028, 0.130, 1.0 / 5.0)
    for a in band:
        mag(mid_detail, a, 1.0 / 9.0)
    for h, group in enumerate(haar):
        for a in group:
            mag(fine, a, 1.0 / 192.0)
            if h == 2:
                mag(diag, a, 1.0 / 64.0)

    # Block 1 measures local displacement proxies at the given sampling rate.
    # Remove a common luminance shift so gain flicker is not rewarded as motion.
    quad = [
        avg([tile[4 * (2 * i + di) + 2 * j + dj] for di in range(2) for dj in range(2)])
        for i in range(2) for j in range(2)
    ]
    tq, pq, nq = take(4), take(4), take(4)
    common, = take(1)
    motion, rawmotion, rough, flicker = take(4)
    for h, (dst, target) in enumerate(((tq, None), (pq, tprev), (nq, tnext))):
        put, values = attention(1, "temporal", h)
        if target is not None:
            alpha = 9.0
            put(0, 0, mix((target, 16.0 * alpha)))
            put(0, 1, constant=-8.0 * alpha)
            put(1, 0, ti)
            put(1, 1, ti2)
            # Logits equal -alpha * (key_time - target_time)^2 up to a row constant.
        values(zip(dst, quad))
    regional(1, 0, "core", [(common, mix((mu, 1.0), (avg(tq), -1.0)))])
    offset, ramp, mag, linear = mlp(1)
    for a, m, p, n in zip(quad, tq, pq, nq):
        dev = mix((a, 1.0), (m, -1.0))
        mag(rawmotion, dev, 0.25)
        mag(motion, mix((dev, 1.0), (common, -0.8)), 0.25)
        mag(rough, mix((a, 1.0), (p, -0.5), (n, -0.5)), 0.25)
    mag(flicker, common)

    # Block 2 compares adjacent patches. A dark chamber is not a dropout:
    # the hole test requires a much darker center than the surrounding patches.
    left, right, up, down = take(4)
    grain, hole, anis, structure, sharp = take(5)
    for h, (dst, dx, dy) in enumerate(
        ((left, -1, 0), (right, 1, 0), (up, 0, -1), (down, 0, 1))
    ):
        put, values = attention(2, "spatial", h)
        alpha = 8.0
        put(0, 0, mix((sx, 16.0 * alpha)), 16.0 * alpha * dx)
        put(0, 1, mix((sy, 16.0 * alpha)), 16.0 * alpha * dy)
        put(0, 2, constant=-8.0 * alpha)
        put(1, 0, sx)
        put(1, 1, sy)
        put(1, 2, sr2)
        values([(dst, mu)])

    offset, ramp, mag, linear = mlp(2)
    coarse = avg(oe)
    ramp(grain, mix((fine, 0.60), (diag, 0.40), (coarse, -0.70)), 0.024, 0.079)
    ramp(hole, mix((avg([left, right, up, down]), 1.0), (mu, -6.5)), 0.055, 0.175)
    mag(anis, mix((oe[0], 1.0), (oe[1], -1.0)), 0.5)
    mag(anis, mix((oe[2], 1.0), (oe[3], -1.0)), 0.5)
    linear(structure, mix((coarse, 0.50), (intra, 0.22), (arc, 0.10)))
    mag(structure, mix((left, 1.0), (right, -1.0)), 0.09)
    mag(structure, mix((up, 1.0), (down, -1.0)), 0.09)
    linear(sharp, mix((mid_detail, 1.0), (diag, -0.20)))

    # Block 3 broadcasts regional summaries and scores frame-level defects.
    core_src = (
        mu, activity, dark, wall, clip, black, structure, grain, hole, anis,
        cavity, sharp, motion, rawmotion, rough, flicker,
    )
    core_dst = take(len(core_src))
    (cmu, cact, cdark, cwall, cclip, cblack, cstruct, cgrain, chole, canis,
     ccavity, csharp, cmotion, craw, crough, cflicker) = core_dst
    lact, lmu, ract, rmu = take(4)
    mact, mstruct, dact, dstruct, oact = take(5)
    regional(3, 0, "core", zip(core_dst, core_src))
    regional(3, 1, "left", [(lact, activity), (lmu, mu)])
    regional(3, 2, "right", [(ract, activity), (rmu, mu)])
    regional(3, 3, "mid", [(mact, activity), (mstruct, structure)])
    regional(3, 4, "deep", [(dact, activity), (dstruct, structure)])
    regional(3, 5, "outer", [(oact, activity)])

    loss, bright, flat, blur, artifacts, support = take(6)
    offset, ramp, mag, linear = mlp(3)
    offset(loss, 0.69)
    ramp(loss, cact, 0.34, 0.68, -0.49)
    ramp(loss, mact, 0.32, 0.65, -0.08)
    ramp(loss, dact, 0.25, 0.57, -0.12)
    ramp(loss, cblack, 0.27, 0.58, 0.11)
    ramp(loss, chole, 0.013, 0.085, 0.12)
    for sign in (-1.0, 1.0):
        ramp(loss, mix((lact, sign), (ract, -sign)), 0.24, 0.57, 0.05)
        ramp(loss, mix((lmu, sign), (rmu, -sign)), 0.095, 0.23, 0.03)

    ramp(bright, cclip, 0.006, 0.110, 0.56)
    ramp(bright, cmu, 0.32, 0.56, 0.25)
    ramp(bright, cwall, 0.46, 0.80, 0.19)

    offset(flat, 1.0)
    ramp(flat, cstruct, 0.014, 0.040, -0.72)
    ramp(flat, mstruct, 0.010, 0.035, -0.14)
    ramp(flat, dstruct, 0.010, 0.032, -0.14)
    offset(blur, 1.0)
    ramp(blur, csharp, 0.007, 0.026, -0.65)
    ramp(blur, canis, 0.004, 0.021, -0.35)

    ramp(artifacts, cgrain, 0.045, 0.34, 0.78)
    ramp(artifacts, mix((oact, 1.0), (cact, -0.80)), 0.10, 0.42, 0.22)
    ramp(support, cdark, 0.14, 0.37, 0.24)
    ramp(support, cwall, 0.055, 0.21, 0.23)
    ramp(support, ccavity, 0.08, 0.31, 0.15)
    ramp(support, cact, 0.52, 0.78, 0.20)
    ramp(support, cstruct, 0.025, 0.055, 0.18)

    # Block 4 applies clip-level dynamics tests and preserves a separate
    # severe-frame penalty. No heart rate, view, or wall-motion pattern is assumed.
    amotion, araw, arough, aflicker = take(4)
    freeze, unstable, flicker_loss, deficit = take(4)
    _, values = attention(4, "temporal", 0)
    values([(amotion, cmotion), (araw, craw), (arough, crough), (aflicker, cflicker)])
    offset, ramp, mag, linear = mlp(4)
    offset(freeze, 1.0)
    ramp(freeze, amotion, 0.003, 0.017, -1.0)
    ramp(unstable, mix((arough, 1.0), (amotion, -0.82)), 0.014, 0.061)
    ramp(flicker_loss, mix((aflicker, 1.0), (araw, -0.25)), 0.012, 0.059)
    ramp(deficit, mix((loss, 0.36), (bright, 0.33), (flat, 0.22), (artifacts, 0.09)),
         0.36, 0.62)

    # Blocks 5–11 are exact residual identities. Centered logits give the two
    # classes equal row norms; the threshold and feature scales are heuristic.
    score = mix(
        (support, 0.95), (loss, -1.30), (bright, -1.75), (flat, -1.28),
        (blur, -1.02), (artifacts, -1.65), (freeze, -0.78), (unstable, -0.30),
        (flicker_loss, -0.37), (deficit, -0.60),
    )
    w = sd["heads.quality.weight"]
    row(w, 0, score, 0.5)   # 0 = good
    row(w, 1, score, -0.5)  # 1 = bad
    sd["heads.quality.bias"][:] = (0.385, -0.385)
    assert channel == D
    assert sum(a.size for a in sd.values()) == 28_552_322
    return sd
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `quality`: balanced accuracy 0.594 (chance 0.500), accuracy 0.594
AUROC of your `bad` probability: 0.643 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.800                         113
bad              0.388                          47
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      64            16
bad                       49            31
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build an untrained image-quality heuristic, not a clinically validated classifier."""
    D, FF, DH = 384, 1536, 64
    sd = {
        "pos_spatial": np.zeros((196, D), dtype=np.float32),
        "pos_temporal": np.zeros((16, D), dtype=np.float32),
    }

    def affine(name, n_out, n_in):
        sd[name + ".weight"] = np.zeros((n_out, n_in), dtype=np.float32)
        sd[name + ".bias"] = np.zeros(n_out, dtype=np.float32)

    affine("patch_embed", D, 256)
    for b in range(12):
        for axis in ("temporal", "spatial"):
            name = f"blocks.{b}.attn_{axis}"
            affine(name + ".qkv", 3 * D, D)
            affine(name + ".proj", D, D)
        affine(f"blocks.{b}.fc1", FF, D)
        affine(f"blocks.{b}.fc2", D, FF)
    affine("heads.quality", 2, D)

    channel = 0

    def take(n):
        nonlocal channel
        start = channel
        channel += n
        assert channel <= D
        return list(range(start, channel))

    def mix(*terms):
        # An expression is either a channel index or a sparse linear form.
        out = {}
        for a, gain in terms:
            items = ((a, 1.0),) if isinstance(a, int) else a.items()
            for j, v in items:
                out[j] = out.get(j, 0.0) + gain * v
        return out

    def avg(xs):
        return mix(*((a, 1.0 / len(xs)) for a in xs))

    def row(w, i, a, gain=1.0):
        items = ((a, 1.0),) if isinstance(a, int) else a.items()
        for j, v in items:
            w[i, j] = gain * v

    def mlp(b):
        p = f"blocks.{b}"
        w1, b1 = sd[p + ".fc1.weight"], sd[p + ".fc1.bias"]
        w2, b2 = sd[p + ".fc2.weight"], sd[p + ".fc2.bias"]
        n = 0

        def unit(dst, a, slope, bias, weight):
            nonlocal n
            assert n < FF
            row(w1, n, a, slope)
            b1[n] = bias
            w2[dst, n] = weight
            n += 1

        def offset(dst, value):
            b2[dst] += value

        def ramp(dst, a, lo, hi, weight=1.0):
            # Difference of smooth hinges: approximately 0 below lo and 1 above hi.
            s = 8.0 / (hi - lo)
            unit(dst, a, s, -s * lo, weight / 8.0)
            unit(dst, a, s, -s * hi, -weight / 8.0)

        def magnitude(dst, a, weight=1.0, sharpness=90.0):
            unit(dst, a, sharpness, 0.0, weight / sharpness)
            unit(dst, a, -sharpness, 0.0, weight / sharpness)

        def linear(dst, a, weight=1.0):
            # GELU(z) - GELU(-z) = z.
            unit(dst, a, 1.0, 0.0, weight)
            unit(dst, a, -1.0, 0.0, -weight)

        return offset, ramp, magnitude, linear

    def attention(b, axis, h):
        p = f"blocks.{b}.attn_{axis}"
        w, bias = sd[p + ".qkv.weight"], sd[p + ".qkv.bias"]
        proj = sd[p + ".proj.weight"]

        def put(part, slot, a=None, constant=0.0):
            i = part * D + h * DH + slot
            if a is not None:
                row(w, i, a)
            bias[i] = constant

        def values(pairs):
            for slot, (dst, a) in enumerate(pairs):
                assert slot < DH
                put(2, slot, a)
                proj[dst, h * DH + slot] = 1.0

        return put, values

    # Patch bank: luminance, oriented wall gradients, annular cavity contrast,
    # mid-scale bandpass detail, and fine Haar energies for excess grain.
    mu, = take(1)
    tile = take(16)
    orient = [take(9) for _ in range(4)]
    annulus = take(5)
    band = take(9)
    haar = [take(64) for _ in range(3)]
    micro = take(32)

    Y, X = np.mgrid[0:16, 0:16]
    pe = sd["patch_embed.weight"]

    def filt(dst, a):
        pe[dst] = a.reshape(-1)

    def normalized(a):
        return a / a.sum()

    def balanced(a):
        p, m = np.maximum(a, 0), np.maximum(-a, 0)
        return normalized(p) - normalized(m)

    pe[mu] = 1.0 / 256.0
    for i in range(4):
        for j in range(4):
            pe[tile[4 * i + j]].reshape(16, 16)[
                4 * i:4 * i + 4, 4 * j:4 * j + 4
            ] = 1.0 / 16.0

    u = 1.0 / np.sqrt(2.0)
    dirs = ((1.0, 0.0), (0.0, 1.0), (u, u), (u, -u))
    sites = [(y, x) for y in (3.5, 7.5, 11.5) for x in (3.5, 7.5, 11.5)]
    for k, (y, x) in enumerate(sites):
        dx, dy = X - x, Y - y
        r2 = dx * dx + dy * dy
        envelope = np.exp(-r2 / (2.0 * 2.6**2))
        for d, (vx, vy) in enumerate(dirs):
            filt(orient[d][k], balanced((vx * dx + vy * dy) * envelope))
        center = normalized(np.exp(-r2 / (2.0 * 0.95**2)))
        surround = normalized(np.exp(-r2 / (2.0 * 2.15**2)))
        filt(band[k], balanced(center - surround))

    for dst, (y, x) in zip(
        annulus, ((7.5, 7.5), (4.5, 4.5), (4.5, 10.5), (10.5, 4.5), (10.5, 10.5))
    ):
        r = np.sqrt((X - x)**2 + (Y - y)**2)
        ring = normalized(np.exp(-0.5 * ((r - 3.7) / 0.9)**2))
        center = normalized(np.exp(-0.5 * (r / 1.55)**2))
        # Positive means a bright surround and a darker center.
        filt(dst, balanced(ring - center))

    masks = np.array(
        [[[1, -1], [1, -1]], [[1, 1], [-1, -1]], [[1, -1], [-1, 1]]],
        dtype=np.float32,
    ) * 0.5
    k_micro = 0
    for i in range(8):
        for j in range(8):
            ys, xs = slice(2 * i, 2 * i + 2), slice(2 * j, 2 * j + 2)
            for h in range(3):
                pe[haar[h][8 * i + j]].reshape(16, 16)[ys, xs] = masks[h]
            if (i + j) % 2 == 0:
                pe[micro[k_micro]].reshape(16, 16)[ys, xs] = 0.25
                k_micro += 1

    # Soft sector priors downweight the black corners without fixing a view.
    sx, sy, sr2 = take(3)
    region_names = ("core", "left", "right", "mid", "deep", "outer")
    region = dict(zip(region_names, take(len(region_names))))
    ti, ti2, tprev, tnext = take(4)
    rr, cc = np.mgrid[0:14, 0:14]
    x, y = cc.ravel() - 6.5, rr.ravel() - 6.5
    depth = rr.ravel()

    def sigmoid(z):
        return 1.0 / (1.0 + np.exp(-z))

    core = (
        np.exp(-0.5 * (x / (1.2 + 0.28 * (depth + 0.5)))**2)
        * sigmoid((depth - 1.25) / 0.92)
        * sigmoid((12.55 - depth) / 0.80)
    )
    region_weights = (
        core,
        core * sigmoid(-x / 1.05),
        core * sigmoid(x / 1.05),
        core * np.exp(-0.5 * ((depth - 6.4) / 2.15)**2),
        core * np.exp(-0.5 * ((depth - 10.2) / 1.9)**2),
        sigmoid((np.abs(x) - (1.25 + 0.55 * depth)) / 0.62)
        * sigmoid((11.4 - depth) / 1.05)
        * sigmoid((depth - 0.3) / 0.85),
    )
    ps = sd["pos_spatial"]
    ps[:, sx], ps[:, sy], ps[:, sr2] = x, y, x * x + y * y
    for name, w in zip(region_names, region_weights):
        ps[:, region[name]] = np.log(np.maximum(w, 1e-6))

    t = np.arange(16, dtype=np.float32) - 7.5
    pt = sd["pos_temporal"]
    pt[:, ti], pt[:, ti2] = t, t * t
    pt[:, tprev], pt[:, tnext] = np.maximum(t - 1.0, -7.5), np.minimum(t + 1.0, 7.5)

    def regional(b, h, name, pairs):
        put, values = attention(b, "spatial", h)
        put(0, 0, constant=8.0)  # Cancels the attention scale 1/sqrt(64).
        put(1, 0, region[name])
        values(pairs)

    # Block 0 turns signed filter outputs into local evidence.
    activity, dark, wall, clip, black, intra, fine, diag, arc, cavity, mid_detail = take(11)
    oe = take(4)
    offset, ramp, mag, linear = mlp(0)
    offset(black, 1.0)
    for a in tile:
        ramp(activity, a, 0.018, 0.078, 1.0 / 16.0)
        ramp(dark, a, 0.016, 0.052, 1.0 / 16.0)
        ramp(dark, a, 0.150, 0.240, -1.0 / 16.0)
        ramp(wall, a, 0.200, 0.400, 1.0 / 16.0)
        ramp(black, a, 0.007, 0.028, -1.0 / 16.0)
        mag(intra, mix((a, 1.0), (mu, -1.0)), 1.0 / 16.0)
    for a in micro:
        ramp(clip, a, 0.88, 0.98, 1.0 / 32.0)
    for dst, group in zip(oe, orient):
        for a in group:
            mag(dst, a, 1.0 / 9.0)
    for a in annulus:
        mag(arc, a, 1.0 / 5.0)
        ramp(cavity, a, 0.028, 0.130, 1.0 / 5.0)
    for a in band:
        mag(mid_detail, a, 1.0 / 9.0)
    for h, group in enumerate(haar):
        for a in group:
            mag(fine, a, 1.0 / 192.0)
            if h == 2:
                mag(diag, a, 1.0 / 64.0)

    # Block 1 measures local displacement proxies at the given sampling rate.
    # Remove a common luminance shift so gain flicker is not rewarded as motion.
    quad = [
        avg([tile[4 * (2 * i + di) + 2 * j + dj] for di in range(2) for dj in range(2)])
        for i in range(2) for j in range(2)
    ]
    tq, pq, nq = take(4), take(4), take(4)
    common, = take(1)
    motion, rawmotion, rough, flicker = take(4)
    for h, (dst, target) in enumerate(((tq, None), (pq, tprev), (nq, tnext))):
        put, values = attention(1, "temporal", h)
        if target is not None:
            alpha = 9.0
            put(0, 0, mix((target, 16.0 * alpha)))
            put(0, 1, constant=-8.0 * alpha)
            put(1, 0, ti)
            put(1, 1, ti2)
            # Logits equal -alpha * (key_time - target_time)^2 up to a row constant.
        values(zip(dst, quad))
    regional(1, 0, "core", [(common, mix((mu, 1.0), (avg(tq), -1.0)))])
    offset, ramp, mag, linear = mlp(1)
    for a, m, p, n in zip(quad, tq, pq, nq):
        dev = mix((a, 1.0), (m, -1.0))
        mag(rawmotion, dev, 0.25)
        mag(motion, mix((dev, 1.0), (common, -0.8)), 0.25)
        mag(rough, mix((a, 1.0), (p, -0.5), (n, -0.5)), 0.25)
    mag(flicker, common)

    # Block 2 compares adjacent patches. A dark chamber is not a dropout:
    # the hole test requires a much darker center than the surrounding patches.
    left, right, up, down = take(4)
    grain, hole, anis, structure, sharp = take(5)
    for h, (dst, dx, dy) in enumerate(
        ((left, -1, 0), (right, 1, 0), (up, 0, -1), (down, 0, 1))
    ):
        put, values = attention(2, "spatial", h)
        alpha = 8.0
        put(0, 0, mix((sx, 16.0 * alpha)), 16.0 * alpha * dx)
        put(0, 1, mix((sy, 16.0 * alpha)), 16.0 * alpha * dy)
        put(0, 2, constant=-8.0 * alpha)
        put(1, 0, sx)
        put(1, 1, sy)
        put(1, 2, sr2)
        values([(dst, mu)])

    offset, ramp, mag, linear = mlp(2)
    coarse = avg(oe)
    ramp(grain, mix((fine, 0.60), (diag, 0.40), (coarse, -0.70)), 0.024, 0.079)
    ramp(hole, mix((avg([left, right, up, down]), 1.0), (mu, -6.5)), 0.055, 0.175)
    mag(anis, mix((oe[0], 1.0), (oe[1], -1.0)), 0.5)
    mag(anis, mix((oe[2], 1.0), (oe[3], -1.0)), 0.5)
    linear(structure, mix((coarse, 0.50), (intra, 0.22), (arc, 0.10)))
    mag(structure, mix((left, 1.0), (right, -1.0)), 0.09)
    mag(structure, mix((up, 1.0), (down, -1.0)), 0.09)
    linear(sharp, mix((mid_detail, 1.0), (diag, -0.20)))

    # Block 3 broadcasts regional summaries and scores frame-level defects.
    core_src = (
        mu, activity, dark, wall, clip, black, structure, grain, hole, anis,
        cavity, sharp, motion, rawmotion, rough, flicker,
    )
    core_dst = take(len(core_src))
    (cmu, cact, cdark, cwall, cclip, cblack, cstruct, cgrain, chole, canis,
     ccavity, csharp, cmotion, craw, crough, cflicker) = core_dst
    lact, lmu, ract, rmu = take(4)
    mact, mstruct, dact, dstruct, oact = take(5)
    regional(3, 0, "core", zip(core_dst, core_src))
    regional(3, 1, "left", [(lact, activity), (lmu, mu)])
    regional(3, 2, "right", [(ract, activity), (rmu, mu)])
    regional(3, 3, "mid", [(mact, activity), (mstruct, structure)])
    regional(3, 4, "deep", [(dact, activity), (dstruct, structure)])
    regional(3, 5, "outer", [(oact, activity)])

    loss, bright, flat, blur, artifacts, support = take(6)
    offset, ramp, mag, linear = mlp(3)
    offset(loss, 0.69)
    ramp(loss, cact, 0.34, 0.68, -0.49)
    ramp(loss, mact, 0.32, 0.65, -0.08)
    ramp(loss, dact, 0.25, 0.57, -0.12)
    ramp(loss, cblack, 0.27, 0.58, 0.11)
    ramp(loss, chole, 0.013, 0.085, 0.12)
    for sign in (-1.0, 1.0):
        ramp(loss, mix((lact, sign), (ract, -sign)), 0.24, 0.57, 0.05)
        ramp(loss, mix((lmu, sign), (rmu, -sign)), 0.095, 0.23, 0.03)

    ramp(bright, cclip, 0.006, 0.110, 0.56)
    ramp(bright, cmu, 0.32, 0.56, 0.25)
    ramp(bright, cwall, 0.46, 0.80, 0.19)

    offset(flat, 1.0)
    ramp(flat, cstruct, 0.014, 0.040, -0.72)
    ramp(flat, mstruct, 0.010, 0.035, -0.14)
    ramp(flat, dstruct, 0.010, 0.032, -0.14)
    offset(blur, 1.0)
    ramp(blur, csharp, 0.007, 0.026, -0.65)
    ramp(blur, canis, 0.004, 0.021, -0.35)

    ramp(artifacts, cgrain, 0.045, 0.34, 0.78)
    ramp(artifacts, mix((oact, 1.0), (cact, -0.80)), 0.10, 0.42, 0.22)
    ramp(support, cdark, 0.14, 0.37, 0.24)
    ramp(support, cwall, 0.055, 0.21, 0.23)
    ramp(support, ccavity, 0.08, 0.31, 0.15)
    ramp(support, cact, 0.52, 0.78, 0.20)
    ramp(support, cstruct, 0.025, 0.055, 0.18)

    # Block 4 applies clip-level dynamics tests and preserves a separate
    # severe-frame penalty. No heart rate, view, or wall-motion pattern is assumed.
    amotion, araw, arough, aflicker = take(4)
    freeze, unstable, flicker_loss, deficit = take(4)
    _, values = attention(4, "temporal", 0)
    values([(amotion, cmotion), (araw, craw), (arough, crough), (aflicker, cflicker)])
    offset, ramp, mag, linear = mlp(4)
    offset(freeze, 1.0)
    ramp(freeze, amotion, 0.003, 0.017, -1.0)
    ramp(unstable, mix((arough, 1.0), (amotion, -0.82)), 0.014, 0.061)
    ramp(flicker_loss, mix((aflicker, 1.0), (araw, -0.25)), 0.012, 0.059)
    ramp(deficit, mix((loss, 0.36), (bright, 0.33), (flat, 0.22), (artifacts, 0.09)),
         0.36, 0.62)

    # Blocks 5–11 are exact residual identities. Centered logits give the two
    # classes equal row norms; the threshold and feature scales are heuristic.
    score = mix(
        (support, 0.95), (loss, -1.30), (bright, -1.75), (flat, -1.28),
        (blur, -1.02), (artifacts, -1.65), (freeze, -0.78), (unstable, -0.30),
        (flicker_loss, -0.37), (deficit, -0.60),
    )
    w = sd["heads.quality.weight"]
    row(w, 0, score, 0.5)   # 0 = good
    row(w, 1, score, -0.5)  # 1 = bad
    sd["heads.quality.bias"][:] = (0.385, -0.385)
    assert channel == D
    assert sum(a.size for a in sd.values()) == 28_552_322
    return sd
```

</details>

## Round 1

<details><summary>Prompt</summary>

Results of round 0 (you have 5 more revision(s) after this one).

We ran the network from your last reply on 160 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `quality`: balanced accuracy 0.594 (chance 0.500), accuracy 0.594
AUROC of your `bad` probability: 0.643 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.800                         113
bad              0.388                          47
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      64            16
bad                       49            31

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build a deterministic, untrained B-mode image-quality heuristic."""
    # Round 0 favored "good" at the operating threshold. Reduce that bias
    # and add two distinct bad-quality cues: persistent beam-shaped dropout
    # and unusually poor frames within an otherwise usable clip. Reward
    # continuous wall edges rather than treating all high-frequency detail as useful.
    D, FF, DH = 384, 1536, 64
    sd = {
        "pos_spatial": np.zeros((196, D), dtype=np.float32),
        "pos_temporal": np.zeros((16, D), dtype=np.float32),
    }

    def affine(name, n_out, n_in):
        sd[name + ".weight"] = np.zeros((n_out, n_in), dtype=np.float32)
        sd[name + ".bias"] = np.zeros(n_out, dtype=np.float32)

    affine("patch_embed", D, 256)
    for b in range(12):
        for axis in ("temporal", "spatial"):
            p = f"blocks.{b}.attn_{axis}"
            affine(p + ".qkv", 3 * D, D)
            affine(p + ".proj", D, D)
        affine(f"blocks.{b}.fc1", FF, D)
        affine(f"blocks.{b}.fc2", D, FF)
    affine("heads.quality", 2, D)

    channel = 0

    def take(n):
        nonlocal channel
        first = channel
        channel += n
        assert channel <= D
        return list(range(first, channel))

    def mix(*terms):
        out = {}
        for a, gain in terms:
            items = ((a, 1.0),) if isinstance(a, int) else a.items()
            for j, v in items:
                out[j] = out.get(j, 0.0) + gain * v
        return out

    def avg(xs):
        return mix(*((a, 1.0 / len(xs)) for a in xs))

    def row(w, i, a, gain=1.0):
        items = ((a, 1.0),) if isinstance(a, int) else a.items()
        for j, v in items:
            w[i, j] = gain * v

    def mlp(b):
        p = f"blocks.{b}"
        w1, b1 = sd[p + ".fc1.weight"], sd[p + ".fc1.bias"]
        w2, b2 = sd[p + ".fc2.weight"], sd[p + ".fc2.bias"]
        n = 0

        def unit(dst, a, scale, bias, weight):
            nonlocal n
            assert n < FF
            row(w1, n, a, scale)
            b1[n] = bias
            w2[dst, n] = weight
            n += 1

        def offset(dst, value):
            b2[dst] += value

        def ramp(dst, a, lo, hi, weight=1.0):
            # Approximately clip((a - lo) / (hi - lo), 0, 1).
            s = 8.0 / (hi - lo)
            unit(dst, a, s, -s * lo, weight / 8.0)
            unit(dst, a, s, -s * hi, -weight / 8.0)

        def magnitude(dst, a, weight=1.0, sharpness=90.0):
            unit(dst, a, sharpness, 0.0, weight / sharpness)
            unit(dst, a, -sharpness, 0.0, weight / sharpness)

        def linear(dst, a, weight=1.0):
            unit(dst, a, 1.0, 0.0, weight)
            unit(dst, a, -1.0, 0.0, -weight)

        return offset, ramp, magnitude, linear

    def attention(b, axis, h):
        p = f"blocks.{b}.attn_{axis}"
        w, bias = sd[p + ".qkv.weight"], sd[p + ".qkv.bias"]
        proj = sd[p + ".proj.weight"]

        def put(part, slot, a=None, constant=0.0):
            i = part * D + h * DH + slot
            if a is not None:
                row(w, i, a)
            bias[i] = constant

        def values(pairs):
            for slot, (dst, a) in enumerate(pairs):
                assert slot < DH
                put(2, slot, a)
                proj[dst, h * DH + slot] = 1.0

        return put, values

    mu, = take(1)
    tile = take(16)
    orient = [take(9) for _ in range(4)]
    annulus = take(5)
    band = take(9)
    haar = [take(32) for _ in range(3)]
    micro = take(32)

    Y, X = np.mgrid[0:16, 0:16]
    pe = sd["patch_embed.weight"]

    def filt(dst, a):
        pe[dst] = a.reshape(-1)

    def normalized(a):
        return a / a.sum()

    def balanced(a):
        return normalized(np.maximum(a, 0.0)) - normalized(np.maximum(-a, 0.0))

    pe[mu] = 1.0 / 256.0
    for i in range(4):
        for j in range(4):
            pe[tile[4 * i + j]].reshape(16, 16)[
                4 * i:4 * i + 4, 4 * j:4 * j + 4
            ] = 1.0 / 16.0

    u = 1.0 / np.sqrt(2.0)
    dirs = ((1.0, 0.0), (0.0, 1.0), (u, u), (u, -u))
    sites = [(y, x) for y in (3.5, 7.5, 11.5) for x in (3.5, 7.5, 11.5)]
    for k, (y, x) in enumerate(sites):
        dx, dy = X - x, Y - y
        r2 = dx * dx + dy * dy
        envelope = np.exp(-r2 / (2.0 * 2.6**2))
        for d, (vx, vy) in enumerate(dirs):
            filt(orient[d][k], balanced((vx * dx + vy * dy) * envelope))
        center = normalized(np.exp(-r2 / (2.0 * 0.95**2)))
        surround = normalized(np.exp(-r2 / (2.0 * 2.15**2)))
        filt(band[k], balanced(center - surround))

    for dst, (y, x) in zip(
        annulus, ((7.5, 7.5), (4.5, 4.5), (4.5, 10.5), (10.5, 4.5), (10.5, 10.5))
    ):
        r = np.sqrt((X - x)**2 + (Y - y)**2)
        ring = normalized(np.exp(-0.5 * ((r - 3.7) / 0.9)**2))
        center = normalized(np.exp(-0.5 * (r / 1.55)**2))
        filt(dst, balanced(ring - center))  # Positive: darker center, brighter surround.

    masks = np.array(
        [[[1, -1], [1, -1]], [[1, 1], [-1, -1]], [[1, -1], [-1, 1]]],
        dtype=np.float32,
    ) * 0.5
    cells = [(i, j) for i in range(8) for j in range(8) if (i + j) % 2 == 0]
    for k, (i, j) in enumerate(cells):
        ys, xs = slice(2 * i, 2 * i + 2), slice(2 * j, 2 * j + 2)
        pe[micro[k]].reshape(16, 16)[ys, xs] = 0.25
        for h in range(3):
            pe[haar[h][k]].reshape(16, 16)[ys, xs] = masks[h]

    sx, sy, sr2, sy2, beam, beam2 = take(6)
    names = ("core", "left", "right", "mid", "deep", "outer", "inner")
    region = dict(zip(names, take(len(names))))
    ti, ti2, tprev, tnext = take(4)
    rr, cc = np.mgrid[0:14, 0:14]
    x, y = cc.ravel() - 6.5, rr.ravel() - 6.5
    depth = rr.ravel()
    angle_proxy = x / (depth + 3.0)

    def sigmoid(z):
        return 1.0 / (1.0 + np.exp(-z))

    core = (
        np.exp(-0.5 * (x / (1.2 + 0.28 * (depth + 0.5)))**2)
        * sigmoid((depth - 1.25) / 0.92)
        * sigmoid((12.55 - depth) / 0.80)
    )
    inner = (
        core
        * np.exp(-0.5 * (angle_proxy / 0.34)**2)
        * sigmoid((depth - 2.20) / 0.80)
    )
    weights = (
        core,
        core * sigmoid(-x / 1.05),
        core * sigmoid(x / 1.05),
        core * np.exp(-0.5 * ((depth - 6.4) / 2.15)**2),
        core * np.exp(-0.5 * ((depth - 10.2) / 1.9)**2),
        sigmoid((np.abs(x) - (1.25 + 0.55 * depth)) / 0.62)
        * sigmoid((11.4 - depth) / 1.05) * sigmoid((depth - 0.3) / 0.85),
        inner,
    )
    ps = sd["pos_spatial"]
    ps[:, sx], ps[:, sy], ps[:, sr2], ps[:, sy2] = x, y, x*x + y*y, y*y
    ps[:, beam], ps[:, beam2] = angle_proxy, angle_proxy**2
    for name, w in zip(names, weights):
        ps[:, region[name]] = np.log(np.maximum(w, 1e-6))

    t = np.arange(16, dtype=np.float32) - 7.5
    pt = sd["pos_temporal"]
    pt[:, ti], pt[:, ti2] = t, t*t
    pt[:, tprev] = np.maximum(t - 1.0, -7.5)
    pt[:, tnext] = np.minimum(t + 1.0, 7.5)

    def regional(b, h, name, pairs):
        put, values = attention(b, "spatial", h)
        put(0, 0, constant=8.0)
        put(1, 0, region[name])
        values(pairs)

    # Block 0: patch content and texture. Tangentially adjacent gradients
    # support a wall when their signs agree; random signed detail cancels.
    activity, dark, wall, clip, black, intra, fine, diag, arc, cavity, mid_detail = take(11)
    oe = take(4)
    coherence, = take(1)
    offset, ramp, mag, linear = mlp(0)
    offset(black, 1.0)
    for a in tile:
        ramp(activity, a, 0.018, 0.078, 1.0 / 16.0)
        ramp(dark, a, 0.016, 0.052, 1.0 / 16.0)
        ramp(dark, a, 0.150, 0.240, -1.0 / 16.0)
        ramp(wall, a, 0.200, 0.400, 1.0 / 16.0)
        ramp(black, a, 0.007, 0.028, -1.0 / 16.0)
        mag(intra, mix((a, 1.0), (mu, -1.0)), 1.0 / 16.0)
    for a in micro:
        ramp(clip, a, 0.88, 0.98, 1.0 / 32.0)

    tangents = ((1, 0), (0, 1), (1, -1), (1, 1))
    for dst, group, (dr, dc) in zip(oe, orient, tangents):
        for a in group:
            mag(dst, a, 1.0 / 9.0)
        pairs = [
            (group[3*i + j], group[3*(i + dr) + j + dc])
            for i in range(3) for j in range(3)
            if 0 <= i + dr < 3 and 0 <= j + dc < 3
        ]
        for a, b in pairs:
            g = 0.25 / len(pairs)
            mag(coherence, mix((a, 0.5), (b, 0.5)), g)
            mag(coherence, mix((a, 0.5), (b, -0.5)), -g)

    for a in annulus:
        mag(arc, a, 1.0 / 5.0)
        ramp(cavity, a, 0.028, 0.130, 1.0 / 5.0)
    for a in band:
        mag(mid_detail, a, 1.0 / 9.0)
    for h, group in enumerate(haar):
        for a in group:
            mag(fine, a, 1.0 / 96.0)
            if h == 2:
                mag(diag, a, 1.0 / 32.0)

    # Block 1: distinguish local intensity/edge displacement from a
    # common frame-wide gain change. No specific phase order is assumed.
    quad = [
        avg([tile[4 * (2*i + di) + 2*j + dj] for di in range(2) for dj in range(2)])
        for i in range(2) for j in range(2)
    ]
    tq, pq, nq, to = take(4), take(4), take(4), take(4)
    orient_center = [group[4] for group in orient]
    common, = take(1)
    motion, rawmotion, rough, flicker, edgemotion = take(5)
    for h, (dst, target) in enumerate(((tq, None), (pq, tprev), (nq, tnext))):
        put, values = attention(1, "temporal", h)
        if target is None:
            values(list(zip(dst, quad)) + list(zip(to, orient_center)))
        else:
            alpha = 9.0
            put(0, 0, mix((target, 16.0 * alpha)))
            put(0, 1, constant=-8.0 * alpha)
            put(1, 0, ti)
            put(1, 1, ti2)
            values(zip(dst, quad))
    regional(1, 0, "core", [(common, mix((mu, 1.0), (avg(tq), -1.0)))])
    offset, ramp, mag, linear = mlp(1)
    for a, m, p, n in zip(quad, tq, pq, nq):
        dev = mix((a, 1.0), (m, -1.0))
        mag(rawmotion, dev, 0.25)
        mag(motion, mix((dev, 1.0), (common, -0.8)), 0.25)
        mag(rough, mix((a, 1.0), (p, -0.5), (n, -0.5)), 0.25)
    for a, m in zip(orient_center, to):
        mag(edgemotion, mix((a, 1.0), (m, -1.0)), 0.25)
    mag(flicker, common)

    # Block 2: local neighborhood context and bilateral shadow candidates.
    left, right, up, down = take(4)
    grain, hole, anis, structure, sharp, shadow_l, shadow_r = take(7)
    for h, (dst, dx, dy) in enumerate(
        ((left, -1, 0), (right, 1, 0), (up, 0, -1), (down, 0, 1))
    ):
        put, values = attention(2, "spatial", h)
        alpha = 8.0
        put(0, 0, mix((sx, 16.0 * alpha)), 16.0 * alpha * dx)
        put(0, 1, mix((sy, 16.0 * alpha)), 16.0 * alpha * dy)
        put(0, 2, constant=-8.0 * alpha)
        put(1, 0, sx)
        put(1, 1, sy)
        put(1, 2, sr2)
        values([(dst, mu)])

    offset, ramp, mag, linear = mlp(2)
    coarse = avg(oe)
    ramp(grain, mix((fine, 0.60), (diag, 0.40), (coarse, -0.70)), 0.024, 0.079)
    ramp(hole, mix((avg([left, right, up, down]), 1.0), (mu, -6.5)), 0.055, 0.175)
    mag(anis, mix((oe[0], 1.0), (oe[1], -1.0)), 0.5)
    mag(anis, mix((oe[2], 1.0), (oe[3], -1.0)), 0.5)
    linear(structure, mix((coarse, 0.50), (intra, 0.22), (arc, 0.10)))
    mag(structure, mix((left, 1.0), (right, -1.0)), 0.09)
    mag(structure, mix((up, 1.0), (down, -1.0)), 0.09)
    linear(sharp, mix((mid_detail, 1.0), (diag, -0.20)))
    ramp(shadow_l, mix((left, 1.0), (mu, -6.0)), 0.042, 0.158)
    ramp(shadow_r, mix((right, 1.0), (mu, -6.0)), 0.042, 0.158)

    # Block 3: distribute regional summaries to every patch in a frame.
    core_src = (
        mu, activity, dark, wall, clip, black, structure, grain, hole, anis,
        cavity, sharp, motion, rawmotion, rough, flicker, edgemotion,
    )
    core_dst = take(len(core_src))
    (cmu, cact, cdark, cwall, cclip, cblack, cstruct, cgrain, chole, canis,
     ccavity, csharp, cmotion, craw, crough, cflicker, cedgemotion) = core_dst
    lact, lmu, ract, rmu = take(4)
    mact, mstruct, ccoh, dact, dstruct, oact = take(6)
    regional(3, 0, "core", zip(core_dst, core_src))
    regional(3, 1, "left", [(lact, activity), (lmu, mu)])
    regional(3, 2, "right", [(ract, activity), (rmu, mu)])
    regional(3, 3, "mid", [(mact, activity), (mstruct, structure), (ccoh, coherence)])
    regional(3, 4, "deep", [(dact, activity), (dstruct, structure)])
    regional(3, 5, "outer", [(oact, activity)])

    loss, bright, flat, blur, artifacts, support, wall_support, shadow_seed = take(8)
    offset, ramp, mag, linear = mlp(3)
    offset(loss, 0.69)
    ramp(loss, cact, 0.34, 0.68, -0.49)
    ramp(loss, mact, 0.32, 0.65, -0.08)
    ramp(loss, dact, 0.25, 0.57, -0.12)
    ramp(loss, cblack, 0.27, 0.58, 0.11)
    ramp(loss, chole, 0.013, 0.085, 0.12)
    for sign in (-1.0, 1.0):
        ramp(loss, mix((lact, sign), (ract, -sign)), 0.24, 0.57, 0.05)
        ramp(loss, mix((lmu, sign), (rmu, -sign)), 0.095, 0.23, 0.03)

    ramp(bright, cclip, 0.006, 0.110, 0.56)
    ramp(bright, cmu, 0.32, 0.56, 0.25)
    ramp(bright, cwall, 0.46, 0.80, 0.19)

    offset(flat, 1.0)
    ramp(flat, cstruct, 0.014, 0.040, -0.72)
    ramp(flat, mstruct, 0.010, 0.035, -0.14)
    ramp(flat, dstruct, 0.010, 0.032, -0.14)
    offset(blur, 1.0)
    ramp(blur, csharp, 0.007, 0.026, -0.65)
    ramp(blur, canis, 0.004, 0.021, -0.35)

    ramp(artifacts, cgrain, 0.045, 0.34, 0.78)
    ramp(artifacts, mix((oact, 1.0), (cact, -0.80)), 0.10, 0.42, 0.22)
    ramp(support, cdark, 0.14, 0.37, 0.24)
    ramp(support, cwall, 0.055, 0.21, 0.23)
    ramp(support, ccavity, 0.08, 0.31, 0.15)
    ramp(support, cact, 0.52, 0.78, 0.20)
    ramp(support, cstruct, 0.025, 0.055, 0.18)
    ramp(wall_support, ccoh, 0.005, 0.022)
    ramp(shadow_seed, mix((shadow_l, 1.0), (shadow_r, 1.0)), 1.07, 1.80)

    # Block 4: clip-level motion, flicker and gross loss of structure.
    amotion, araw, arough, aflicker, aedge = take(5)
    freeze, unstable, flicker_loss, deficit = take(4)
    _, values = attention(4, "temporal", 0)
    values([
        (amotion, cmotion), (araw, craw), (arough, crough),
        (aflicker, cflicker), (aedge, cedgemotion),
    ])
    offset, ramp, mag, linear = mlp(4)
    offset(freeze, 1.0)
    ramp(freeze, mix((amotion, 0.80), (aedge, 0.20)), 0.003, 0.017, -1.0)
    ramp(unstable, mix((arough, 1.0), (amotion, -0.82)), 0.014, 0.061)
    ramp(flicker_loss, mix((aflicker, 1.0), (araw, -0.25)), 0.012, 0.059)
    ramp(deficit, mix((loss, 0.36), (bright, 0.33), (flat, 0.22), (artifacts, 0.09)),
         0.36, 0.62)

    # Blocks 5 and 6: test whether a nearly black strip persists both
    # over time and along an approximate ray. Dark cavities alone are
    # not shadows; the seed requires a much brighter patch on each side.
    persistent, proximal, distal, stripe = take(4)
    _, values = attention(5, "temporal", 0)
    values([(persistent, shadow_seed)])
    for h, (dst, dy) in enumerate(((proximal, -1.5), (distal, 1.5))):
        put, values = attention(5, "spatial", h)
        a, b = 115.0, 3.2
        put(0, 0, mix((beam, 16.0 * a)))
        put(0, 1, constant=-8.0 * a)
        put(0, 2, mix((sy, 16.0 * b)), 16.0 * b * dy)
        put(0, 3, constant=-8.0 * b)
        put(1, 0, beam)
        put(1, 1, beam2)
        put(1, 2, sy)
        put(1, 3, sy2)
        values([(dst, persistent)])
    offset, ramp, mag, linear = mlp(5)
    ramp(stripe, mix((persistent, 0.44), (proximal, 0.28), (distal, 0.28)), 0.43, 0.77)

    stripe_area, shadow_loss, incoherent = take(3)
    regional(6, 0, "inner", [(stripe_area, stripe)])
    offset, ramp, mag, linear = mlp(6)
    ramp(shadow_loss, stripe_area, 0.008, 0.075)
    ramp(incoherent, mix((cgrain, 0.65), (ccoh, -7.0)), 0.05, 0.25)

    # Block 7: a softly weighted poor-frame score relative to mean quality.
    # Taking the difference avoids charging a constant defect twice.
    tail, baseline, tail_gap = take(3)
    frame_defect = mix((loss, 0.95), (bright, 1.10), (flat, 0.75),
                       (blur, 0.50), (artifacts, 0.80))
    put, values = attention(7, "temporal", 0)
    put(0, 0, constant=8.0)
    put(1, 0, mix((frame_defect, 4.8)))
    values([(tail, frame_defect)])
    _, values = attention(7, "temporal", 1)
    values([(baseline, frame_defect)])
    offset, ramp, mag, linear = mlp(7)
    linear(tail_gap, mix((tail, 1.0), (baseline, -1.0)))

    # Blocks 8–11 are residual identities. The symmetric rows have equal
    # norm, and their difference is the signed good-versus-bad evidence.
    score = mix(
        (support, 0.95), (loss, -1.30), (bright, -1.75), (flat, -1.28),
        (blur, -1.02), (artifacts, -1.65), (freeze, -0.72), (unstable, -0.26),
        (flicker_loss, -0.37), (deficit, -0.60), (wall_support, 0.15),
        (shadow_loss, -0.42), (incoherent, -0.20), (tail_gap, -0.72),
    )
    w = sd["heads.quality.weight"]
    row(w, 0, score, 0.5)
    row(w, 1, score, -0.5)
    sd["heads.quality.bias"][:] = (0.210, -0.210)
    assert sum(a.size for a in sd.values()) == 28_552_322
    return sd
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `quality`: balanced accuracy 0.613 (chance 0.500), accuracy 0.613
AUROC of your `bad` probability: 0.647 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.725                          98
bad              0.500                          62
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      58            22
bad                       40            40
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build a deterministic, untrained B-mode image-quality heuristic."""
    # Round 0 favored "good" at the operating threshold. Reduce that bias
    # and add two distinct bad-quality cues: persistent beam-shaped dropout
    # and unusually poor frames within an otherwise usable clip. Reward
    # continuous wall edges rather than treating all high-frequency detail as useful.
    D, FF, DH = 384, 1536, 64
    sd = {
        "pos_spatial": np.zeros((196, D), dtype=np.float32),
        "pos_temporal": np.zeros((16, D), dtype=np.float32),
    }

    def affine(name, n_out, n_in):
        sd[name + ".weight"] = np.zeros((n_out, n_in), dtype=np.float32)
        sd[name + ".bias"] = np.zeros(n_out, dtype=np.float32)

    affine("patch_embed", D, 256)
    for b in range(12):
        for axis in ("temporal", "spatial"):
            p = f"blocks.{b}.attn_{axis}"
            affine(p + ".qkv", 3 * D, D)
            affine(p + ".proj", D, D)
        affine(f"blocks.{b}.fc1", FF, D)
        affine(f"blocks.{b}.fc2", D, FF)
    affine("heads.quality", 2, D)

    channel = 0

    def take(n):
        nonlocal channel
        first = channel
        channel += n
        assert channel <= D
        return list(range(first, channel))

    def mix(*terms):
        out = {}
        for a, gain in terms:
            items = ((a, 1.0),) if isinstance(a, int) else a.items()
            for j, v in items:
                out[j] = out.get(j, 0.0) + gain * v
        return out

    def avg(xs):
        return mix(*((a, 1.0 / len(xs)) for a in xs))

    def row(w, i, a, gain=1.0):
        items = ((a, 1.0),) if isinstance(a, int) else a.items()
        for j, v in items:
            w[i, j] = gain * v

    def mlp(b):
        p = f"blocks.{b}"
        w1, b1 = sd[p + ".fc1.weight"], sd[p + ".fc1.bias"]
        w2, b2 = sd[p + ".fc2.weight"], sd[p + ".fc2.bias"]
        n = 0

        def unit(dst, a, scale, bias, weight):
            nonlocal n
            assert n < FF
            row(w1, n, a, scale)
            b1[n] = bias
            w2[dst, n] = weight
            n += 1

        def offset(dst, value):
            b2[dst] += value

        def ramp(dst, a, lo, hi, weight=1.0):
            # Approximately clip((a - lo) / (hi - lo), 0, 1).
            s = 8.0 / (hi - lo)
            unit(dst, a, s, -s * lo, weight / 8.0)
            unit(dst, a, s, -s * hi, -weight / 8.0)

        def magnitude(dst, a, weight=1.0, sharpness=90.0):
            unit(dst, a, sharpness, 0.0, weight / sharpness)
            unit(dst, a, -sharpness, 0.0, weight / sharpness)

        def linear(dst, a, weight=1.0):
            unit(dst, a, 1.0, 0.0, weight)
            unit(dst, a, -1.0, 0.0, -weight)

        return offset, ramp, magnitude, linear

    def attention(b, axis, h):
        p = f"blocks.{b}.attn_{axis}"
        w, bias = sd[p + ".qkv.weight"], sd[p + ".qkv.bias"]
        proj = sd[p + ".proj.weight"]

        def put(part, slot, a=None, constant=0.0):
            i = part * D + h * DH + slot
            if a is not None:
                row(w, i, a)
            bias[i] = constant

        def values(pairs):
            for slot, (dst, a) in enumerate(pairs):
                assert slot < DH
                put(2, slot, a)
                proj[dst, h * DH + slot] = 1.0

        return put, values

    mu, = take(1)
    tile = take(16)
    orient = [take(9) for _ in range(4)]
    annulus = take(5)
    band = take(9)
    haar = [take(32) for _ in range(3)]
    micro = take(32)

    Y, X = np.mgrid[0:16, 0:16]
    pe = sd["patch_embed.weight"]

    def filt(dst, a):
        pe[dst] = a.reshape(-1)

    def normalized(a):
        return a / a.sum()

    def balanced(a):
        return normalized(np.maximum(a, 0.0)) - normalized(np.maximum(-a, 0.0))

    pe[mu] = 1.0 / 256.0
    for i in range(4):
        for j in range(4):
            pe[tile[4 * i + j]].reshape(16, 16)[
                4 * i:4 * i + 4, 4 * j:4 * j + 4
            ] = 1.0 / 16.0

    u = 1.0 / np.sqrt(2.0)
    dirs = ((1.0, 0.0), (0.0, 1.0), (u, u), (u, -u))
    sites = [(y, x) for y in (3.5, 7.5, 11.5) for x in (3.5, 7.5, 11.5)]
    for k, (y, x) in enumerate(sites):
        dx, dy = X - x, Y - y
        r2 = dx * dx + dy * dy
        envelope = np.exp(-r2 / (2.0 * 2.6**2))
        for d, (vx, vy) in enumerate(dirs):
            filt(orient[d][k], balanced((vx * dx + vy * dy) * envelope))
        center = normalized(np.exp(-r2 / (2.0 * 0.95**2)))
        surround = normalized(np.exp(-r2 / (2.0 * 2.15**2)))
        filt(band[k], balanced(center - surround))

    for dst, (y, x) in zip(
        annulus, ((7.5, 7.5), (4.5, 4.5), (4.5, 10.5), (10.5, 4.5), (10.5, 10.5))
    ):
        r = np.sqrt((X - x)**2 + (Y - y)**2)
        ring = normalized(np.exp(-0.5 * ((r - 3.7) / 0.9)**2))
        center = normalized(np.exp(-0.5 * (r / 1.55)**2))
        filt(dst, balanced(ring - center))  # Positive: darker center, brighter surround.

    masks = np.array(
        [[[1, -1], [1, -1]], [[1, 1], [-1, -1]], [[1, -1], [-1, 1]]],
        dtype=np.float32,
    ) * 0.5
    cells = [(i, j) for i in range(8) for j in range(8) if (i + j) % 2 == 0]
    for k, (i, j) in enumerate(cells):
        ys, xs = slice(2 * i, 2 * i + 2), slice(2 * j, 2 * j + 2)
        pe[micro[k]].reshape(16, 16)[ys, xs] = 0.25
        for h in range(3):
            pe[haar[h][k]].reshape(16, 16)[ys, xs] = masks[h]

    sx, sy, sr2, sy2, beam, beam2 = take(6)
    names = ("core", "left", "right", "mid", "deep", "outer", "inner")
    region = dict(zip(names, take(len(names))))
    ti, ti2, tprev, tnext = take(4)
    rr, cc = np.mgrid[0:14, 0:14]
    x, y = cc.ravel() - 6.5, rr.ravel() - 6.5
    depth = rr.ravel()
    angle_proxy = x / (depth + 3.0)

    def sigmoid(z):
        return 1.0 / (1.0 + np.exp(-z))

    core = (
        np.exp(-0.5 * (x / (1.2 + 0.28 * (depth + 0.5)))**2)
        * sigmoid((depth - 1.25) / 0.92)
        * sigmoid((12.55 - depth) / 0.80)
    )
    inner = (
        core
        * np.exp(-0.5 * (angle_proxy / 0.34)**2)
        * sigmoid((depth - 2.20) / 0.80)
    )
    weights = (
        core,
        core * sigmoid(-x / 1.05),
        core * sigmoid(x / 1.05),
        core * np.exp(-0.5 * ((depth - 6.4) / 2.15)**2),
        core * np.exp(-0.5 * ((depth - 10.2) / 1.9)**2),
        sigmoid((np.abs(x) - (1.25 + 0.55 * depth)) / 0.62)
        * sigmoid((11.4 - depth) / 1.05) * sigmoid((depth - 0.3) / 0.85),
        inner,
    )
    ps = sd["pos_spatial"]
    ps[:, sx], ps[:, sy], ps[:, sr2], ps[:, sy2] = x, y, x*x + y*y, y*y
    ps[:, beam], ps[:, beam2] = angle_proxy, angle_proxy**2
    for name, w in zip(names, weights):
        ps[:, region[name]] = np.log(np.maximum(w, 1e-6))

    t = np.arange(16, dtype=np.float32) - 7.5
    pt = sd["pos_temporal"]
    pt[:, ti], pt[:, ti2] = t, t*t
    pt[:, tprev] = np.maximum(t - 1.0, -7.5)
    pt[:, tnext] = np.minimum(t + 1.0, 7.5)

    def regional(b, h, name, pairs):
        put, values = attention(b, "spatial", h)
        put(0, 0, constant=8.0)
        put(1, 0, region[name])
        values(pairs)

    # Block 0: patch content and texture. Tangentially adjacent gradients
    # support a wall when their signs agree; random signed detail cancels.
    activity, dark, wall, clip, black, intra, fine, diag, arc, cavity, mid_detail = take(11)
    oe = take(4)
    coherence, = take(1)
    offset, ramp, mag, linear = mlp(0)
    offset(black, 1.0)
    for a in tile:
        ramp(activity, a, 0.018, 0.078, 1.0 / 16.0)
        ramp(dark, a, 0.016, 0.052, 1.0 / 16.0)
        ramp(dark, a, 0.150, 0.240, -1.0 / 16.0)
        ramp(wall, a, 0.200, 0.400, 1.0 / 16.0)
        ramp(black, a, 0.007, 0.028, -1.0 / 16.0)
        mag(intra, mix((a, 1.0), (mu, -1.0)), 1.0 / 16.0)
    for a in micro:
        ramp(clip, a, 0.88, 0.98, 1.0 / 32.0)

    tangents = ((1, 0), (0, 1), (1, -1), (1, 1))
    for dst, group, (dr, dc) in zip(oe, orient, tangents):
        for a in group:
            mag(dst, a, 1.0 / 9.0)
        pairs = [
            (group[3*i + j], group[3*(i + dr) + j + dc])
            for i in range(3) for j in range(3)
            if 0 <= i + dr < 3 and 0 <= j + dc < 3
        ]
        for a, b in pairs:
            g = 0.25 / len(pairs)
            mag(coherence, mix((a, 0.5), (b, 0.5)), g)
            mag(coherence, mix((a, 0.5), (b, -0.5)), -g)

    for a in annulus:
        mag(arc, a, 1.0 / 5.0)
        ramp(cavity, a, 0.028, 0.130, 1.0 / 5.0)
    for a in band:
        mag(mid_detail, a, 1.0 / 9.0)
    for h, group in enumerate(haar):
        for a in group:
            mag(fine, a, 1.0 / 96.0)
            if h == 2:
                mag(diag, a, 1.0 / 32.0)

    # Block 1: distinguish local intensity/edge displacement from a
    # common frame-wide gain change. No specific phase order is assumed.
    quad = [
        avg([tile[4 * (2*i + di) + 2*j + dj] for di in range(2) for dj in range(2)])
        for i in range(2) for j in range(2)
    ]
    tq, pq, nq, to = take(4), take(4), take(4), take(4)
    orient_center = [group[4] for group in orient]
    common, = take(1)
    motion, rawmotion, rough, flicker, edgemotion = take(5)
    for h, (dst, target) in enumerate(((tq, None), (pq, tprev), (nq, tnext))):
        put, values = attention(1, "temporal", h)
        if target is None:
            values(list(zip(dst, quad)) + list(zip(to, orient_center)))
        else:
            alpha = 9.0
            put(0, 0, mix((target, 16.0 * alpha)))
            put(0, 1, constant=-8.0 * alpha)
            put(1, 0, ti)
            put(1, 1, ti2)
            values(zip(dst, quad))
    regional(1, 0, "core", [(common, mix((mu, 1.0), (avg(tq), -1.0)))])
    offset, ramp, mag, linear = mlp(1)
    for a, m, p, n in zip(quad, tq, pq, nq):
        dev = mix((a, 1.0), (m, -1.0))
        mag(rawmotion, dev, 0.25)
        mag(motion, mix((dev, 1.0), (common, -0.8)), 0.25)
        mag(rough, mix((a, 1.0), (p, -0.5), (n, -0.5)), 0.25)
    for a, m in zip(orient_center, to):
        mag(edgemotion, mix((a, 1.0), (m, -1.0)), 0.25)
    mag(flicker, common)

    # Block 2: local neighborhood context and bilateral shadow candidates.
    left, right, up, down = take(4)
    grain, hole, anis, structure, sharp, shadow_l, shadow_r = take(7)
    for h, (dst, dx, dy) in enumerate(
        ((left, -1, 0), (right, 1, 0), (up, 0, -1), (down, 0, 1))
    ):
        put, values = attention(2, "spatial", h)
        alpha = 8.0
        put(0, 0, mix((sx, 16.0 * alpha)), 16.0 * alpha * dx)
        put(0, 1, mix((sy, 16.0 * alpha)), 16.0 * alpha * dy)
        put(0, 2, constant=-8.0 * alpha)
        put(1, 0, sx)
        put(1, 1, sy)
        put(1, 2, sr2)
        values([(dst, mu)])

    offset, ramp, mag, linear = mlp(2)
    coarse = avg(oe)
    ramp(grain, mix((fine, 0.60), (diag, 0.40), (coarse, -0.70)), 0.024, 0.079)
    ramp(hole, mix((avg([left, right, up, down]), 1.0), (mu, -6.5)), 0.055, 0.175)
    mag(anis, mix((oe[0], 1.0), (oe[1], -1.0)), 0.5)
    mag(anis, mix((oe[2], 1.0), (oe[3], -1.0)), 0.5)
    linear(structure, mix((coarse, 0.50), (intra, 0.22), (arc, 0.10)))
    mag(structure, mix((left, 1.0), (right, -1.0)), 0.09)
    mag(structure, mix((up, 1.0), (down, -1.0)), 0.09)
    linear(sharp, mix((mid_detail, 1.0), (diag, -0.20)))
    ramp(shadow_l, mix((left, 1.0), (mu, -6.0)), 0.042, 0.158)
    ramp(shadow_r, mix((right, 1.0), (mu, -6.0)), 0.042, 0.158)

    # Block 3: distribute regional summaries to every patch in a frame.
    core_src = (
        mu, activity, dark, wall, clip, black, structure, grain, hole, anis,
        cavity, sharp, motion, rawmotion, rough, flicker, edgemotion,
    )
    core_dst = take(len(core_src))
    (cmu, cact, cdark, cwall, cclip, cblack, cstruct, cgrain, chole, canis,
     ccavity, csharp, cmotion, craw, crough, cflicker, cedgemotion) = core_dst
    lact, lmu, ract, rmu = take(4)
    mact, mstruct, ccoh, dact, dstruct, oact = take(6)
    regional(3, 0, "core", zip(core_dst, core_src))
    regional(3, 1, "left", [(lact, activity), (lmu, mu)])
    regional(3, 2, "right", [(ract, activity), (rmu, mu)])
    regional(3, 3, "mid", [(mact, activity), (mstruct, structure), (ccoh, coherence)])
    regional(3, 4, "deep", [(dact, activity), (dstruct, structure)])
    regional(3, 5, "outer", [(oact, activity)])

    loss, bright, flat, blur, artifacts, support, wall_support, shadow_seed = take(8)
    offset, ramp, mag, linear = mlp(3)
    offset(loss, 0.69)
    ramp(loss, cact, 0.34, 0.68, -0.49)
    ramp(loss, mact, 0.32, 0.65, -0.08)
    ramp(loss, dact, 0.25, 0.57, -0.12)
    ramp(loss, cblack, 0.27, 0.58, 0.11)
    ramp(loss, chole, 0.013, 0.085, 0.12)
    for sign in (-1.0, 1.0):
        ramp(loss, mix((lact, sign), (ract, -sign)), 0.24, 0.57, 0.05)
        ramp(loss, mix((lmu, sign), (rmu, -sign)), 0.095, 0.23, 0.03)

    ramp(bright, cclip, 0.006, 0.110, 0.56)
    ramp(bright, cmu, 0.32, 0.56, 0.25)
    ramp(bright, cwall, 0.46, 0.80, 0.19)

    offset(flat, 1.0)
    ramp(flat, cstruct, 0.014, 0.040, -0.72)
    ramp(flat, mstruct, 0.010, 0.035, -0.14)
    ramp(flat, dstruct, 0.010, 0.032, -0.14)
    offset(blur, 1.0)
    ramp(blur, csharp, 0.007, 0.026, -0.65)
    ramp(blur, canis, 0.004, 0.021, -0.35)

    ramp(artifacts, cgrain, 0.045, 0.34, 0.78)
    ramp(artifacts, mix((oact, 1.0), (cact, -0.80)), 0.10, 0.42, 0.22)
    ramp(support, cdark, 0.14, 0.37, 0.24)
    ramp(support, cwall, 0.055, 0.21, 0.23)
    ramp(support, ccavity, 0.08, 0.31, 0.15)
    ramp(support, cact, 0.52, 0.78, 0.20)
    ramp(support, cstruct, 0.025, 0.055, 0.18)
    ramp(wall_support, ccoh, 0.005, 0.022)
    ramp(shadow_seed, mix((shadow_l, 1.0), (shadow_r, 1.0)), 1.07, 1.80)

    # Block 4: clip-level motion, flicker and gross loss of structure.
    amotion, araw, arough, aflicker, aedge = take(5)
    freeze, unstable, flicker_loss, deficit = take(4)
    _, values = attention(4, "temporal", 0)
    values([
        (amotion, cmotion), (araw, craw), (arough, crough),
        (aflicker, cflicker), (aedge, cedgemotion),
    ])
    offset, ramp, mag, linear = mlp(4)
    offset(freeze, 1.0)
    ramp(freeze, mix((amotion, 0.80), (aedge, 0.20)), 0.003, 0.017, -1.0)
    ramp(unstable, mix((arough, 1.0), (amotion, -0.82)), 0.014, 0.061)
    ramp(flicker_loss, mix((aflicker, 1.0), (araw, -0.25)), 0.012, 0.059)
    ramp(deficit, mix((loss, 0.36), (bright, 0.33), (flat, 0.22), (artifacts, 0.09)),
         0.36, 0.62)

    # Blocks 5 and 6: test whether a nearly black strip persists both
    # over time and along an approximate ray. Dark cavities alone are
    # not shadows; the seed requires a much brighter patch on each side.
    persistent, proximal, distal, stripe = take(4)
    _, values = attention(5, "temporal", 0)
    values([(persistent, shadow_seed)])
    for h, (dst, dy) in enumerate(((proximal, -1.5), (distal, 1.5))):
        put, values = attention(5, "spatial", h)
        a, b = 115.0, 3.2
        put(0, 0, mix((beam, 16.0 * a)))
        put(0, 1, constant=-8.0 * a)
        put(0, 2, mix((sy, 16.0 * b)), 16.0 * b * dy)
        put(0, 3, constant=-8.0 * b)
        put(1, 0, beam)
        put(1, 1, beam2)
        put(1, 2, sy)
        put(1, 3, sy2)
        values([(dst, persistent)])
    offset, ramp, mag, linear = mlp(5)
    ramp(stripe, mix((persistent, 0.44), (proximal, 0.28), (distal, 0.28)), 0.43, 0.77)

    stripe_area, shadow_loss, incoherent = take(3)
    regional(6, 0, "inner", [(stripe_area, stripe)])
    offset, ramp, mag, linear = mlp(6)
    ramp(shadow_loss, stripe_area, 0.008, 0.075)
    ramp(incoherent, mix((cgrain, 0.65), (ccoh, -7.0)), 0.05, 0.25)

    # Block 7: a softly weighted poor-frame score relative to mean quality.
    # Taking the difference avoids charging a constant defect twice.
    tail, baseline, tail_gap = take(3)
    frame_defect = mix((loss, 0.95), (bright, 1.10), (flat, 0.75),
                       (blur, 0.50), (artifacts, 0.80))
    put, values = attention(7, "temporal", 0)
    put(0, 0, constant=8.0)
    put(1, 0, mix((frame_defect, 4.8)))
    values([(tail, frame_defect)])
    _, values = attention(7, "temporal", 1)
    values([(baseline, frame_defect)])
    offset, ramp, mag, linear = mlp(7)
    linear(tail_gap, mix((tail, 1.0), (baseline, -1.0)))

    # Blocks 8–11 are residual identities. The symmetric rows have equal
    # norm, and their difference is the signed good-versus-bad evidence.
    score = mix(
        (support, 0.95), (loss, -1.30), (bright, -1.75), (flat, -1.28),
        (blur, -1.02), (artifacts, -1.65), (freeze, -0.72), (unstable, -0.26),
        (flicker_loss, -0.37), (deficit, -0.60), (wall_support, 0.15),
        (shadow_loss, -0.42), (incoherent, -0.20), (tail_gap, -0.72),
    )
    w = sd["heads.quality.weight"]
    row(w, 0, score, 0.5)
    row(w, 1, score, -0.5)
    sd["heads.quality.bias"][:] = (0.210, -0.210)
    assert sum(a.size for a in sd.values()) == 28_552_322
    return sd
```

</details>

## Round 2

<details><summary>Prompt</summary>

Results of round 1 (you have 4 more revision(s) after this one).

We ran the network from your last reply on 160 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `quality`: balanced accuracy 0.613 (chance 0.500), accuracy 0.613
AUROC of your `bad` probability: 0.647 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.725                          98
bad              0.500                          62
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      58            22
bad                       40            40

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Construct a deterministic, untrained image-quality heuristic."""
    # The previous operating point still favored "good". Move it modestly
    # toward "bad", and add a ranking cue: locally resolved dark-to-bright
    # interfaces should count more than brightness or edge energy alone.
    D, FF, DH = 384, 1536, 64
    sd = {
        "pos_spatial": np.zeros((196, D), dtype=np.float32),
        "pos_temporal": np.zeros((16, D), dtype=np.float32),
    }

    def affine(name, n_out, n_in):
        sd[name + ".weight"] = np.zeros((n_out, n_in), dtype=np.float32)
        sd[name + ".bias"] = np.zeros(n_out, dtype=np.float32)

    affine("patch_embed", D, 256)
    for b in range(12):
        for axis in ("temporal", "spatial"):
            p = f"blocks.{b}.attn_{axis}"
            affine(p + ".qkv", 3 * D, D)
            affine(p + ".proj", D, D)
        affine(f"blocks.{b}.fc1", FF, D)
        affine(f"blocks.{b}.fc2", D, FF)
    affine("heads.quality", 2, D)

    channel = 0

    def take(n):
        nonlocal channel
        first = channel
        channel += n
        assert channel <= D
        return list(range(first, channel))

    def mix(*terms):
        out = {}
        for a, gain in terms:
            items = ((a, 1.0),) if isinstance(a, int) else a.items()
            for j, v in items:
                out[j] = out.get(j, 0.0) + gain * v
        return out

    def avg(xs):
        return mix(*((a, 1.0 / len(xs)) for a in xs))

    def row(w, i, a, gain=1.0):
        items = ((a, 1.0),) if isinstance(a, int) else a.items()
        for j, v in items:
            w[i, j] = gain * v

    def mlp(b):
        p = f"blocks.{b}"
        w1, b1 = sd[p + ".fc1.weight"], sd[p + ".fc1.bias"]
        w2, b2 = sd[p + ".fc2.weight"], sd[p + ".fc2.bias"]
        n = 0

        def unit(dst, a, scale, bias, weight):
            nonlocal n
            assert n < FF
            row(w1, n, a, scale)
            b1[n] = bias
            w2[dst, n] = weight
            n += 1

        def offset(dst, value):
            b2[dst] += value

        def ramp(dst, a, lo, hi, weight=1.0):
            # Difference of two smooth hinges, approximately in [0, weight].
            s = 8.0 / (hi - lo)
            unit(dst, a, s, -s * lo, weight / 8.0)
            unit(dst, a, s, -s * hi, -weight / 8.0)

        def magnitude(dst, a, weight=1.0, sharpness=90.0):
            unit(dst, a, sharpness, 0.0, weight / sharpness)
            unit(dst, a, -sharpness, 0.0, weight / sharpness)

        def linear(dst, a, weight=1.0):
            unit(dst, a, 1.0, 0.0, weight)
            unit(dst, a, -1.0, 0.0, -weight)

        return offset, ramp, magnitude, linear

    def attention(b, axis, h):
        p = f"blocks.{b}.attn_{axis}"
        w, bias = sd[p + ".qkv.weight"], sd[p + ".qkv.bias"]
        proj = sd[p + ".proj.weight"]

        def put(part, slot, a=None, constant=0.0):
            i = part * D + h * DH + slot
            if a is not None:
                row(w, i, a)
            bias[i] = constant

        def values(pairs):
            for slot, (dst, a) in enumerate(pairs):
                assert slot < DH
                put(2, slot, a)
                proj[dst, h * DH + slot] = 1.0

        return put, values

    # Luminance, oriented wall gradients, bright-ring/dark-center filters,
    # mid-scale bandpass detail, fine speckle, and local clipping probes.
    mu, = take(1)
    tile = take(16)
    orient = [take(9) for _ in range(4)]
    annulus = take(5)
    band = take(9)
    haar = [take(32) for _ in range(3)]
    micro = take(32)

    Y, X = np.mgrid[0:16, 0:16]
    pe = sd["patch_embed.weight"]

    def filt(dst, a):
        pe[dst] = a.reshape(-1)

    def normalized(a):
        return a / a.sum()

    def balanced(a):
        return normalized(np.maximum(a, 0.0)) - normalized(np.maximum(-a, 0.0))

    pe[mu] = 1.0 / 256.0
    for i in range(4):
        for j in range(4):
            pe[tile[4 * i + j]].reshape(16, 16)[
                4 * i:4 * i + 4, 4 * j:4 * j + 4
            ] = 1.0 / 16.0

    u = 1.0 / np.sqrt(2.0)
    dirs = ((1.0, 0.0), (0.0, 1.0), (u, u), (u, -u))
    sites = [(y, x) for y in (3.5, 7.5, 11.5) for x in (3.5, 7.5, 11.5)]
    for k, (y, x) in enumerate(sites):
        dx, dy = X - x, Y - y
        r2 = dx * dx + dy * dy
        envelope = np.exp(-r2 / (2.0 * 2.6**2))
        for d, (vx, vy) in enumerate(dirs):
            filt(orient[d][k], balanced((vx * dx + vy * dy) * envelope))
        center = normalized(np.exp(-r2 / (2.0 * 0.95**2)))
        surround = normalized(np.exp(-r2 / (2.0 * 2.15**2)))
        filt(band[k], balanced(center - surround))

    for dst, (y, x) in zip(
        annulus, ((7.5, 7.5), (4.5, 4.5), (4.5, 10.5), (10.5, 4.5), (10.5, 10.5))
    ):
        r = np.sqrt((X - x)**2 + (Y - y)**2)
        ring = normalized(np.exp(-0.5 * ((r - 3.7) / 0.9)**2))
        center = normalized(np.exp(-0.5 * (r / 1.55)**2))
        filt(dst, balanced(ring - center))

    masks = 0.5 * np.array(
        [[[1, -1], [1, -1]], [[1, 1], [-1, -1]], [[1, -1], [-1, 1]]],
        dtype=np.float32,
    )
    cells = [(i, j) for i in range(8) for j in range(8) if (i + j) % 2 == 0]
    for k, (i, j) in enumerate(cells):
        ys, xs = slice(2 * i, 2 * i + 2), slice(2 * j, 2 * j + 2)
        pe[micro[k]].reshape(16, 16)[ys, xs] = 0.25
        for h in range(3):
            pe[haar[h][k]].reshape(16, 16)[ys, xs] = masks[h]

    sx, sy, sr2, sy2, beam, beam2 = take(6)
    names = ("core", "left", "right", "mid", "deep", "outer", "inner", "inner_deep")
    region = dict(zip(names, take(len(names))))
    ti, ti2, tprev, tnext = take(4)
    rr, cc = np.mgrid[0:14, 0:14]
    x, y = cc.ravel() - 6.5, rr.ravel() - 6.5
    depth = rr.ravel()
    angle_proxy = x / (depth + 3.0)

    def sigmoid(z):
        return 1.0 / (1.0 + np.exp(-z))

    core = (
        np.exp(-0.5 * (x / (1.2 + 0.28 * (depth + 0.5)))**2)
        * sigmoid((depth - 1.25) / 0.92)
        * sigmoid((12.55 - depth) / 0.80)
    )
    inner = (
        core * np.exp(-0.5 * (angle_proxy / 0.34)**2)
        * sigmoid((depth - 2.20) / 0.80)
    )
    deep_prior = np.exp(-0.5 * ((depth - 10.2) / 1.9)**2)
    region_weights = (
        core,
        core * sigmoid(-x / 1.05),
        core * sigmoid(x / 1.05),
        core * np.exp(-0.5 * ((depth - 6.4) / 2.15)**2),
        core * deep_prior,
        sigmoid((np.abs(x) - (1.25 + 0.55 * depth)) / 0.62)
        * sigmoid((11.4 - depth) / 1.05) * sigmoid((depth - 0.3) / 0.85),
        inner,
        inner * deep_prior,
    )
    ps = sd["pos_spatial"]
    ps[:, sx], ps[:, sy], ps[:, sr2], ps[:, sy2] = x, y, x*x + y*y, y*y
    ps[:, beam], ps[:, beam2] = angle_proxy, angle_proxy**2
    for name, w in zip(names, region_weights):
        ps[:, region[name]] = np.log(np.maximum(w, 1e-6))

    t = np.arange(16, dtype=np.float32) - 7.5
    pt = sd["pos_temporal"]
    pt[:, ti], pt[:, ti2] = t, t*t
    pt[:, tprev], pt[:, tnext] = np.maximum(t - 1.0, -7.5), np.minimum(t + 1.0, 7.5)

    def regional(b, h, name, pairs):
        put, values = attention(b, "spatial", h)
        put(0, 0, constant=8.0)
        put(1, 0, region[name])
        values(pairs)

    def local(b, h, alpha, dx, dy, pairs, key_preference=None):
        # Positional logits equal -alpha * squared patch distance from
        # the shifted query, up to a term constant across the keys.
        put, values = attention(b, "spatial", h)
        put(0, 0, mix((sx, 16.0 * alpha)), 16.0 * alpha * dx)
        put(0, 1, mix((sy, 16.0 * alpha)), 16.0 * alpha * dy)
        put(0, 2, constant=-8.0 * alpha)
        put(1, 0, sx)
        put(1, 1, sy)
        put(1, 2, sr2)
        if key_preference is not None:
            put(0, 3, constant=8.0)
            put(1, 3, key_preference)
        values(pairs)

    # Block 0: patch-level appearance. Tangential agreement distinguishes
    # continuous wall edges from isolated signed gradients.
    activity, dark, wall, clip, black, intra, fine, diag, arc, cavity, mid_detail = take(11)
    oe = take(4)
    coherence, = take(1)
    offset, ramp, mag, linear = mlp(0)
    offset(black, 1.0)
    for a in tile:
        ramp(activity, a, 0.018, 0.078, 1.0 / 16.0)
        ramp(dark, a, 0.016, 0.052, 1.0 / 16.0)
        ramp(dark, a, 0.150, 0.240, -1.0 / 16.0)
        ramp(wall, a, 0.200, 0.400, 1.0 / 16.0)
        ramp(black, a, 0.007, 0.028, -1.0 / 16.0)
        mag(intra, mix((a, 1.0), (mu, -1.0)), 1.0 / 16.0)
    for a in micro:
        ramp(clip, a, 0.88, 0.98, 1.0 / 32.0)

    tangents = ((1, 0), (0, 1), (1, -1), (1, 1))
    for dst, group, (dr, dc) in zip(oe, orient, tangents):
        for a in group:
            mag(dst, a, 1.0 / 9.0)
        pairs = [
            (group[3*i + j], group[3*(i + dr) + j + dc])
            for i in range(3) for j in range(3)
            if 0 <= i + dr < 3 and 0 <= j + dc < 3
        ]
        for a, b in pairs:
            g = 0.25 / len(pairs)
            mag(coherence, mix((a, 0.5), (b, 0.5)), g)
            mag(coherence, mix((a, 0.5), (b, -0.5)), -g)

    for a in annulus:
        mag(arc, a, 1.0 / 5.0)
        ramp(cavity, a, 0.028, 0.130, 1.0 / 5.0)
    for a in band:
        mag(mid_detail, a, 1.0 / 9.0)
    for h, group in enumerate(haar):
        for a in group:
            mag(fine, a, 1.0 / 96.0)
            if h == 2:
                mag(diag, a, 1.0 / 32.0)

    # Block 1: departure from the time mean and neighboring frames.
    # Subtract a common-mode term before rewarding local motion.
    quad = [
        avg([tile[4 * (2*i + di) + 2*j + dj] for di in range(2) for dj in range(2)])
        for i in range(2) for j in range(2)
    ]
    tq, pq, nq, to = take(4), take(4), take(4), take(4)
    orient_center = [group[4] for group in orient]
    common, = take(1)
    motion, rawmotion, rough, flicker, edgemotion = take(5)
    for h, (dst, target) in enumerate(((tq, None), (pq, tprev), (nq, tnext))):
        put, values = attention(1, "temporal", h)
        if target is None:
            values(list(zip(dst, quad)) + list(zip(to, orient_center)))
        else:
            alpha = 9.0
            put(0, 0, mix((target, 16.0 * alpha)))
            put(0, 1, constant=-8.0 * alpha)
            put(1, 0, ti)
            put(1, 1, ti2)
            values(zip(dst, quad))
    regional(1, 0, "core", [(common, mix((mu, 1.0), (avg(tq), -1.0)))])
    offset, ramp, mag, linear = mlp(1)
    for a, m, p, n in zip(quad, tq, pq, nq):
        dev = mix((a, 1.0), (m, -1.0))
        mag(rawmotion, dev, 0.25)
        mag(motion, mix((dev, 1.0), (common, -0.8)), 0.25)
        mag(rough, mix((a, 1.0), (p, -0.5), (n, -0.5)), 0.25)
    for a, m in zip(orient_center, to):
        mag(edgemotion, mix((a, 1.0), (m, -1.0)), 0.25)
    mag(flicker, common)

    # Block 2: neighboring patch comparisons and shadow candidates.
    left, right, up, down = take(4)
    grain, hole, anis, structure, sharp, shadow_l, shadow_r = take(7)
    for h, (dst, dx, dy) in enumerate(
        ((left, -1, 0), (right, 1, 0), (up, 0, -1), (down, 0, 1))
    ):
        local(2, h, 8.0, dx, dy, [(dst, mu)])

    offset, ramp, mag, linear = mlp(2)
    coarse = avg(oe)
    ramp(grain, mix((fine, 0.60), (diag, 0.40), (coarse, -0.70)), 0.024, 0.079)
    ramp(hole, mix((avg([left, right, up, down]), 1.0), (mu, -6.5)), 0.055, 0.175)
    mag(anis, mix((oe[0], 1.0), (oe[1], -1.0)), 0.5)
    mag(anis, mix((oe[2], 1.0), (oe[3], -1.0)), 0.5)
    linear(structure, mix((coarse, 0.50), (intra, 0.22), (arc, 0.10)))
    mag(structure, mix((left, 1.0), (right, -1.0)), 0.09)
    mag(structure, mix((up, 1.0), (down, -1.0)), 0.09)
    linear(sharp, mix((mid_detail, 1.0), (diag, -0.20)))
    ramp(shadow_l, mix((left, 1.0), (mu, -6.0)), 0.042, 0.158)
    ramp(shadow_r, mix((right, 1.0), (mu, -6.0)), 0.042, 0.158)

    # Block 3: region-aware frame summaries.
    core_src = (
        mu, activity, dark, wall, clip, black, structure, grain, hole, anis,
        cavity, sharp, motion, rawmotion, rough, flicker, edgemotion,
    )
    core_dst = take(len(core_src))
    (cmu, cact, cdark, cwall, cclip, cblack, cstruct, cgrain, chole, canis,
     ccavity, csharp, cmotion, craw, crough, cflicker, cedgemotion) = core_dst
    lact, lmu, ract, rmu = take(4)
    mact, mstruct, ccoh, dact, dstruct, oact = take(6)
    regional(3, 0, "core", zip(core_dst, core_src))
    regional(3, 1, "left", [(lact, activity), (lmu, mu)])
    regional(3, 2, "right", [(ract, activity), (rmu, mu)])
    regional(3, 3, "mid", [(mact, activity), (mstruct, structure), (ccoh, coherence)])
    regional(3, 4, "deep", [(dact, activity), (dstruct, structure)])
    regional(3, 5, "outer", [(oact, activity)])

    loss, bright, flat, blur, artifacts, support, wall_support, shadow_seed = take(8)
    offset, ramp, mag, linear = mlp(3)
    offset(loss, 0.69)
    ramp(loss, cact, 0.34, 0.68, -0.49)
    ramp(loss, mact, 0.32, 0.65, -0.08)
    ramp(loss, dact, 0.25, 0.57, -0.12)
    ramp(loss, cblack, 0.27, 0.58, 0.11)
    ramp(loss, chole, 0.013, 0.085, 0.12)
    for sign in (-1.0, 1.0):
        ramp(loss, mix((lact, sign), (ract, -sign)), 0.24, 0.57, 0.05)
        ramp(loss, mix((lmu, sign), (rmu, -sign)), 0.095, 0.23, 0.03)

    ramp(bright, cclip, 0.006, 0.110, 0.56)
    ramp(bright, cmu, 0.32, 0.56, 0.25)
    ramp(bright, cwall, 0.46, 0.80, 0.19)

    offset(flat, 1.0)
    ramp(flat, cstruct, 0.014, 0.040, -0.72)
    ramp(flat, mstruct, 0.010, 0.035, -0.14)
    ramp(flat, dstruct, 0.010, 0.032, -0.14)
    offset(blur, 1.0)
    ramp(blur, csharp, 0.007, 0.026, -0.65)
    ramp(blur, canis, 0.004, 0.021, -0.35)

    ramp(artifacts, cgrain, 0.045, 0.34, 0.78)
    ramp(artifacts, mix((oact, 1.0), (cact, -0.80)), 0.10, 0.42, 0.22)
    ramp(support, cdark, 0.14, 0.37, 0.24)
    ramp(support, cwall, 0.055, 0.21, 0.23)
    ramp(support, ccavity, 0.08, 0.31, 0.15)
    ramp(support, cact, 0.52, 0.78, 0.20)
    ramp(support, cstruct, 0.025, 0.055, 0.18)
    ramp(wall_support, ccoh, 0.005, 0.022)
    ramp(shadow_seed, mix((shadow_l, 1.0), (shadow_r, 1.0)), 1.07, 1.80)

    # Block 4: clip dynamics without assuming a phase, view, or heart rate.
    amotion, araw, arough, aflicker, aedge = take(5)
    freeze, unstable, flicker_loss, deficit = take(4)
    _, values = attention(4, "temporal", 0)
    values([
        (amotion, cmotion), (araw, craw), (arough, crough),
        (aflicker, cflicker), (aedge, cedgemotion),
    ])
    offset, ramp, mag, linear = mlp(4)
    offset(freeze, 1.0)
    ramp(freeze, mix((amotion, 0.80), (aedge, 0.20)), 0.003, 0.017, -1.0)
    ramp(unstable, mix((arough, 1.0), (amotion, -0.82)), 0.014, 0.061)
    ramp(flicker_loss, mix((aflicker, 1.0), (araw, -0.25)), 0.012, 0.059)
    ramp(deficit, mix((loss, 0.36), (bright, 0.33), (flat, 0.22), (artifacts, 0.09)),
         0.36, 0.62)

    # Blocks 5–6: aggregate bilateral dropout evidence along nearby rays.
    persistent, proximal, distal, stripe = take(4)
    _, values = attention(5, "temporal", 0)
    values([(persistent, shadow_seed)])
    for h, (dst, dy) in enumerate(((proximal, -1.5), (distal, 1.5))):
        put, values = attention(5, "spatial", h)
        a, b = 115.0, 3.2
        put(0, 0, mix((beam, 16.0 * a)))
        put(0, 1, constant=-8.0 * a)
        put(0, 2, mix((sy, 16.0 * b)), 16.0 * b * dy)
        put(0, 3, constant=-8.0 * b)
        put(1, 0, beam)
        put(1, 1, beam2)
        put(1, 2, sy)
        put(1, 3, sy2)
        values([(dst, persistent)])
    offset, ramp, mag, linear = mlp(5)
    ramp(stripe, mix((persistent, 0.44), (proximal, 0.28), (distal, 0.28)), 0.43, 0.77)

    stripe_area, shadow_loss, incoherent = take(3)
    regional(6, 0, "inner", [(stripe_area, stripe)])
    offset, ramp, mag, linear = mlp(6)
    ramp(shadow_loss, stripe_area, 0.008, 0.075)
    ramp(incoherent, mix((cgrain, 0.65), (ccoh, -7.0)), 0.05, 0.25)

    # Block 7: penalize intermittent severe defects without counting a
    # constant defect twice.
    tail, baseline, tail_gap = take(3)
    frame_defect = mix((loss, 0.95), (bright, 1.10), (flat, 0.75),
                       (blur, 0.50), (artifacts, 0.80))
    put, values = attention(7, "temporal", 0)
    put(0, 0, constant=8.0)
    put(1, 0, mix((frame_defect, 4.8)))
    values([(tail, frame_defect)])
    _, values = attention(7, "temporal", 1)
    values([(baseline, frame_defect)])
    offset, ramp, mag, linear = mlp(7)
    linear(tail_gap, mix((tail, 1.0), (baseline, -1.0)))

    # Block 8: estimate local contrast using two luminance-tilted
    # averages over the same spatial neighborhood. The dark reference
    # is biased away from the black corners, not toward bright tissue.
    hi_mu, lo_mu, nw, nd, nc, nf, na = take(7)
    prefer_interior = (region["core"], 0.35)
    local(8, 0, 0.58, 0, 0, [(hi_mu, mu)], mix((mu, 13.0), prefer_interior))
    local(8, 1, 0.58, 0, 0, [(lo_mu, mu)], mix((mu, -13.0), prefer_interior))
    local(8, 2, 0.78, 0, 0,
          [(nw, wall), (nd, dark), (nc, coherence), (nf, fine), (na, activity)],
          mix(prefer_interior))
    separation, wall_gate, dark_gate, edge_gate, live_gate = take(5)
    offset, ramp, mag, linear = mlp(8)
    ramp(separation, mix((hi_mu, 1.0), (lo_mu, -1.0)), 0.026, 0.145)
    ramp(wall_gate, nw, 0.045, 0.225)
    ramp(dark_gate, nd, 0.095, 0.355)
    ramp(edge_gate, mix((nc, 1.0), (nf, -0.13)), 0.003, 0.020)
    ramp(live_gate, na, 0.32, 0.68)

    # Block 9: require multiple cues at the same location. Broad gain
    # or a bright sector edge cannot alone supply interface evidence.
    # Measure persistent weakness separately from moving dark cavities.
    mean_live, mean_edge, interface, weak_patch = take(4)
    _, values = attention(9, "temporal", 0)
    values([(mean_live, live_gate), (mean_edge, edge_gate)])
    offset, ramp, mag, linear = mlp(9)
    offset(interface, 0.32)
    # Approximation to min(wall_gate, dark_gate), plus a joint test for
    # directional continuity, local brightness separation, and signal.
    linear(interface, mix((wall_gate, 0.175), (dark_gate, 0.175)))
    mag(interface, mix((wall_gate, 1.0), (dark_gate, -1.0)), -0.175, 24.0)
    ramp(interface, mix((separation, 1.0), (edge_gate, 1.0), (live_gate, 0.45),
                        (wall_gate, 0.38), (dark_gate, 0.38)),
         1.25, 2.80, 0.65)
    ramp(weak_patch, mix((mean_live, -0.72), (mean_edge, -0.28)), -0.60, -0.18)

    # Block 10: pool evidence over broad, view-agnostic regions.
    # Score penetration loss mainly when the mid field is better
    # resolved than the deep field, rather than penalizing depth alone.
    i_core, i_mid, i_deep, dead_far, weak_depth, soft_edges = take(6)
    regional(10, 0, "core", [(i_core, interface)])
    regional(10, 1, "mid", [(i_mid, interface)])
    regional(10, 2, "inner_deep", [(i_deep, interface), (dead_far, weak_patch)])
    offset, ramp, mag, linear = mlp(10)
    ramp(weak_depth, dead_far, 0.32, 0.72, 0.32)
    ramp(weak_depth, mix((mact, 1.0), (dact, -1.45)), 0.14, 0.49, 0.35)
    ramp(weak_depth, mix((mstruct, 1.0), (dstruct, -1.65)), 0.010, 0.038, 0.33)
    ramp(soft_edges, mix((cstruct, 0.34), (csharp, -1.0)), 0.003, 0.018)

    # Block 11: use both average visibility and a gentle emphasis on
    # frames where the interfaces are least resolved.
    vis_avg, vis_low, depth_avg, anatomy, penetration = take(5)
    visibility = mix((i_core, 0.65), (i_mid, 0.25), (i_deep, 0.10))
    _, values = attention(11, "temporal", 0)
    values([(vis_avg, visibility), (depth_avg, weak_depth)])
    put, values = attention(11, "temporal", 1)
    put(0, 0, constant=8.0)
    put(1, 0, mix((visibility, -4.0)))
    values([(vis_low, visibility)])
    offset, ramp, mag, linear = mlp(11)
    offset(anatomy, -0.48)
    ramp(anatomy, mix((vis_avg, 0.78), (vis_low, 0.22)), 0.46, 0.89)
    ramp(penetration, depth_avg, 0.29, 0.72)

    # Symmetric logits: positive score supports good, negative supports
    # bad. This is an operating threshold, not a probability calibration.
    score = mix(
        (support, 0.95), (loss, -1.27), (bright, -1.75), (flat, -1.25),
        (blur, -0.98), (artifacts, -1.65), (freeze, -0.66), (unstable, -0.26),
        (flicker_loss, -0.37), (deficit, -0.60), (wall_support, 0.13),
        (shadow_loss, -0.42), (incoherent, -0.20), (tail_gap, -0.64),
        (anatomy, 0.42), (penetration, -0.20), (soft_edges, -0.14),
    )
    w = sd["heads.quality.weight"]
    row(w, 0, score, 0.5)
    row(w, 1, score, -0.5)
    sd["heads.quality.bias"][:] = (0.160, -0.160)
    assert sum(a.size for a in sd.values()) == 28_552_322
    return sd
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `quality`: balanced accuracy 0.625 (chance 0.500), accuracy 0.625
AUROC of your `bad` probability: 0.658 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.725                          96
bad              0.525                          64
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      58            22
bad                       38            42
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Construct a deterministic, untrained image-quality heuristic."""
    # The previous operating point still favored "good". Move it modestly
    # toward "bad", and add a ranking cue: locally resolved dark-to-bright
    # interfaces should count more than brightness or edge energy alone.
    D, FF, DH = 384, 1536, 64
    sd = {
        "pos_spatial": np.zeros((196, D), dtype=np.float32),
        "pos_temporal": np.zeros((16, D), dtype=np.float32),
    }

    def affine(name, n_out, n_in):
        sd[name + ".weight"] = np.zeros((n_out, n_in), dtype=np.float32)
        sd[name + ".bias"] = np.zeros(n_out, dtype=np.float32)

    affine("patch_embed", D, 256)
    for b in range(12):
        for axis in ("temporal", "spatial"):
            p = f"blocks.{b}.attn_{axis}"
            affine(p + ".qkv", 3 * D, D)
            affine(p + ".proj", D, D)
        affine(f"blocks.{b}.fc1", FF, D)
        affine(f"blocks.{b}.fc2", D, FF)
    affine("heads.quality", 2, D)

    channel = 0

    def take(n):
        nonlocal channel
        first = channel
        channel += n
        assert channel <= D
        return list(range(first, channel))

    def mix(*terms):
        out = {}
        for a, gain in terms:
            items = ((a, 1.0),) if isinstance(a, int) else a.items()
            for j, v in items:
                out[j] = out.get(j, 0.0) + gain * v
        return out

    def avg(xs):
        return mix(*((a, 1.0 / len(xs)) for a in xs))

    def row(w, i, a, gain=1.0):
        items = ((a, 1.0),) if isinstance(a, int) else a.items()
        for j, v in items:
            w[i, j] = gain * v

    def mlp(b):
        p = f"blocks.{b}"
        w1, b1 = sd[p + ".fc1.weight"], sd[p + ".fc1.bias"]
        w2, b2 = sd[p + ".fc2.weight"], sd[p + ".fc2.bias"]
        n = 0

        def unit(dst, a, scale, bias, weight):
            nonlocal n
            assert n < FF
            row(w1, n, a, scale)
            b1[n] = bias
            w2[dst, n] = weight
            n += 1

        def offset(dst, value):
            b2[dst] += value

        def ramp(dst, a, lo, hi, weight=1.0):
            # Difference of two smooth hinges, approximately in [0, weight].
            s = 8.0 / (hi - lo)
            unit(dst, a, s, -s * lo, weight / 8.0)
            unit(dst, a, s, -s * hi, -weight / 8.0)

        def magnitude(dst, a, weight=1.0, sharpness=90.0):
            unit(dst, a, sharpness, 0.0, weight / sharpness)
            unit(dst, a, -sharpness, 0.0, weight / sharpness)

        def linear(dst, a, weight=1.0):
            unit(dst, a, 1.0, 0.0, weight)
            unit(dst, a, -1.0, 0.0, -weight)

        return offset, ramp, magnitude, linear

    def attention(b, axis, h):
        p = f"blocks.{b}.attn_{axis}"
        w, bias = sd[p + ".qkv.weight"], sd[p + ".qkv.bias"]
        proj = sd[p + ".proj.weight"]

        def put(part, slot, a=None, constant=0.0):
            i = part * D + h * DH + slot
            if a is not None:
                row(w, i, a)
            bias[i] = constant

        def values(pairs):
            for slot, (dst, a) in enumerate(pairs):
                assert slot < DH
                put(2, slot, a)
                proj[dst, h * DH + slot] = 1.0

        return put, values

    # Luminance, oriented wall gradients, bright-ring/dark-center filters,
    # mid-scale bandpass detail, fine speckle, and local clipping probes.
    mu, = take(1)
    tile = take(16)
    orient = [take(9) for _ in range(4)]
    annulus = take(5)
    band = take(9)
    haar = [take(32) for _ in range(3)]
    micro = take(32)

    Y, X = np.mgrid[0:16, 0:16]
    pe = sd["patch_embed.weight"]

    def filt(dst, a):
        pe[dst] = a.reshape(-1)

    def normalized(a):
        return a / a.sum()

    def balanced(a):
        return normalized(np.maximum(a, 0.0)) - normalized(np.maximum(-a, 0.0))

    pe[mu] = 1.0 / 256.0
    for i in range(4):
        for j in range(4):
            pe[tile[4 * i + j]].reshape(16, 16)[
                4 * i:4 * i + 4, 4 * j:4 * j + 4
            ] = 1.0 / 16.0

    u = 1.0 / np.sqrt(2.0)
    dirs = ((1.0, 0.0), (0.0, 1.0), (u, u), (u, -u))
    sites = [(y, x) for y in (3.5, 7.5, 11.5) for x in (3.5, 7.5, 11.5)]
    for k, (y, x) in enumerate(sites):
        dx, dy = X - x, Y - y
        r2 = dx * dx + dy * dy
        envelope = np.exp(-r2 / (2.0 * 2.6**2))
        for d, (vx, vy) in enumerate(dirs):
            filt(orient[d][k], balanced((vx * dx + vy * dy) * envelope))
        center = normalized(np.exp(-r2 / (2.0 * 0.95**2)))
        surround = normalized(np.exp(-r2 / (2.0 * 2.15**2)))
        filt(band[k], balanced(center - surround))

    for dst, (y, x) in zip(
        annulus, ((7.5, 7.5), (4.5, 4.5), (4.5, 10.5), (10.5, 4.5), (10.5, 10.5))
    ):
        r = np.sqrt((X - x)**2 + (Y - y)**2)
        ring = normalized(np.exp(-0.5 * ((r - 3.7) / 0.9)**2))
        center = normalized(np.exp(-0.5 * (r / 1.55)**2))
        filt(dst, balanced(ring - center))

    masks = 0.5 * np.array(
        [[[1, -1], [1, -1]], [[1, 1], [-1, -1]], [[1, -1], [-1, 1]]],
        dtype=np.float32,
    )
    cells = [(i, j) for i in range(8) for j in range(8) if (i + j) % 2 == 0]
    for k, (i, j) in enumerate(cells):
        ys, xs = slice(2 * i, 2 * i + 2), slice(2 * j, 2 * j + 2)
        pe[micro[k]].reshape(16, 16)[ys, xs] = 0.25
        for h in range(3):
            pe[haar[h][k]].reshape(16, 16)[ys, xs] = masks[h]

    sx, sy, sr2, sy2, beam, beam2 = take(6)
    names = ("core", "left", "right", "mid", "deep", "outer", "inner", "inner_deep")
    region = dict(zip(names, take(len(names))))
    ti, ti2, tprev, tnext = take(4)
    rr, cc = np.mgrid[0:14, 0:14]
    x, y = cc.ravel() - 6.5, rr.ravel() - 6.5
    depth = rr.ravel()
    angle_proxy = x / (depth + 3.0)

    def sigmoid(z):
        return 1.0 / (1.0 + np.exp(-z))

    core = (
        np.exp(-0.5 * (x / (1.2 + 0.28 * (depth + 0.5)))**2)
        * sigmoid((depth - 1.25) / 0.92)
        * sigmoid((12.55 - depth) / 0.80)
    )
    inner = (
        core * np.exp(-0.5 * (angle_proxy / 0.34)**2)
        * sigmoid((depth - 2.20) / 0.80)
    )
    deep_prior = np.exp(-0.5 * ((depth - 10.2) / 1.9)**2)
    region_weights = (
        core,
        core * sigmoid(-x / 1.05),
        core * sigmoid(x / 1.05),
        core * np.exp(-0.5 * ((depth - 6.4) / 2.15)**2),
        core * deep_prior,
        sigmoid((np.abs(x) - (1.25 + 0.55 * depth)) / 0.62)
        * sigmoid((11.4 - depth) / 1.05) * sigmoid((depth - 0.3) / 0.85),
        inner,
        inner * deep_prior,
    )
    ps = sd["pos_spatial"]
    ps[:, sx], ps[:, sy], ps[:, sr2], ps[:, sy2] = x, y, x*x + y*y, y*y
    ps[:, beam], ps[:, beam2] = angle_proxy, angle_proxy**2
    for name, w in zip(names, region_weights):
        ps[:, region[name]] = np.log(np.maximum(w, 1e-6))

    t = np.arange(16, dtype=np.float32) - 7.5
    pt = sd["pos_temporal"]
    pt[:, ti], pt[:, ti2] = t, t*t
    pt[:, tprev], pt[:, tnext] = np.maximum(t - 1.0, -7.5), np.minimum(t + 1.0, 7.5)

    def regional(b, h, name, pairs):
        put, values = attention(b, "spatial", h)
        put(0, 0, constant=8.0)
        put(1, 0, region[name])
        values(pairs)

    def local(b, h, alpha, dx, dy, pairs, key_preference=None):
        # Positional logits equal -alpha * squared patch distance from
        # the shifted query, up to a term constant across the keys.
        put, values = attention(b, "spatial", h)
        put(0, 0, mix((sx, 16.0 * alpha)), 16.0 * alpha * dx)
        put(0, 1, mix((sy, 16.0 * alpha)), 16.0 * alpha * dy)
        put(0, 2, constant=-8.0 * alpha)
        put(1, 0, sx)
        put(1, 1, sy)
        put(1, 2, sr2)
        if key_preference is not None:
            put(0, 3, constant=8.0)
            put(1, 3, key_preference)
        values(pairs)

    # Block 0: patch-level appearance. Tangential agreement distinguishes
    # continuous wall edges from isolated signed gradients.
    activity, dark, wall, clip, black, intra, fine, diag, arc, cavity, mid_detail = take(11)
    oe = take(4)
    coherence, = take(1)
    offset, ramp, mag, linear = mlp(0)
    offset(black, 1.0)
    for a in tile:
        ramp(activity, a, 0.018, 0.078, 1.0 / 16.0)
        ramp(dark, a, 0.016, 0.052, 1.0 / 16.0)
        ramp(dark, a, 0.150, 0.240, -1.0 / 16.0)
        ramp(wall, a, 0.200, 0.400, 1.0 / 16.0)
        ramp(black, a, 0.007, 0.028, -1.0 / 16.0)
        mag(intra, mix((a, 1.0), (mu, -1.0)), 1.0 / 16.0)
    for a in micro:
        ramp(clip, a, 0.88, 0.98, 1.0 / 32.0)

    tangents = ((1, 0), (0, 1), (1, -1), (1, 1))
    for dst, group, (dr, dc) in zip(oe, orient, tangents):
        for a in group:
            mag(dst, a, 1.0 / 9.0)
        pairs = [
            (group[3*i + j], group[3*(i + dr) + j + dc])
            for i in range(3) for j in range(3)
            if 0 <= i + dr < 3 and 0 <= j + dc < 3
        ]
        for a, b in pairs:
            g = 0.25 / len(pairs)
            mag(coherence, mix((a, 0.5), (b, 0.5)), g)
            mag(coherence, mix((a, 0.5), (b, -0.5)), -g)

    for a in annulus:
        mag(arc, a, 1.0 / 5.0)
        ramp(cavity, a, 0.028, 0.130, 1.0 / 5.0)
    for a in band:
        mag(mid_detail, a, 1.0 / 9.0)
    for h, group in enumerate(haar):
        for a in group:
            mag(fine, a, 1.0 / 96.0)
            if h == 2:
                mag(diag, a, 1.0 / 32.0)

    # Block 1: departure from the time mean and neighboring frames.
    # Subtract a common-mode term before rewarding local motion.
    quad = [
        avg([tile[4 * (2*i + di) + 2*j + dj] for di in range(2) for dj in range(2)])
        for i in range(2) for j in range(2)
    ]
    tq, pq, nq, to = take(4), take(4), take(4), take(4)
    orient_center = [group[4] for group in orient]
    common, = take(1)
    motion, rawmotion, rough, flicker, edgemotion = take(5)
    for h, (dst, target) in enumerate(((tq, None), (pq, tprev), (nq, tnext))):
        put, values = attention(1, "temporal", h)
        if target is None:
            values(list(zip(dst, quad)) + list(zip(to, orient_center)))
        else:
            alpha = 9.0
            put(0, 0, mix((target, 16.0 * alpha)))
            put(0, 1, constant=-8.0 * alpha)
            put(1, 0, ti)
            put(1, 1, ti2)
            values(zip(dst, quad))
    regional(1, 0, "core", [(common, mix((mu, 1.0), (avg(tq), -1.0)))])
    offset, ramp, mag, linear = mlp(1)
    for a, m, p, n in zip(quad, tq, pq, nq):
        dev = mix((a, 1.0), (m, -1.0))
        mag(rawmotion, dev, 0.25)
        mag(motion, mix((dev, 1.0), (common, -0.8)), 0.25)
        mag(rough, mix((a, 1.0), (p, -0.5), (n, -0.5)), 0.25)
    for a, m in zip(orient_center, to):
        mag(edgemotion, mix((a, 1.0), (m, -1.0)), 0.25)
    mag(flicker, common)

    # Block 2: neighboring patch comparisons and shadow candidates.
    left, right, up, down = take(4)
    grain, hole, anis, structure, sharp, shadow_l, shadow_r = take(7)
    for h, (dst, dx, dy) in enumerate(
        ((left, -1, 0), (right, 1, 0), (up, 0, -1), (down, 0, 1))
    ):
        local(2, h, 8.0, dx, dy, [(dst, mu)])

    offset, ramp, mag, linear = mlp(2)
    coarse = avg(oe)
    ramp(grain, mix((fine, 0.60), (diag, 0.40), (coarse, -0.70)), 0.024, 0.079)
    ramp(hole, mix((avg([left, right, up, down]), 1.0), (mu, -6.5)), 0.055, 0.175)
    mag(anis, mix((oe[0], 1.0), (oe[1], -1.0)), 0.5)
    mag(anis, mix((oe[2], 1.0), (oe[3], -1.0)), 0.5)
    linear(structure, mix((coarse, 0.50), (intra, 0.22), (arc, 0.10)))
    mag(structure, mix((left, 1.0), (right, -1.0)), 0.09)
    mag(structure, mix((up, 1.0), (down, -1.0)), 0.09)
    linear(sharp, mix((mid_detail, 1.0), (diag, -0.20)))
    ramp(shadow_l, mix((left, 1.0), (mu, -6.0)), 0.042, 0.158)
    ramp(shadow_r, mix((right, 1.0), (mu, -6.0)), 0.042, 0.158)

    # Block 3: region-aware frame summaries.
    core_src = (
        mu, activity, dark, wall, clip, black, structure, grain, hole, anis,
        cavity, sharp, motion, rawmotion, rough, flicker, edgemotion,
    )
    core_dst = take(len(core_src))
    (cmu, cact, cdark, cwall, cclip, cblack, cstruct, cgrain, chole, canis,
     ccavity, csharp, cmotion, craw, crough, cflicker, cedgemotion) = core_dst
    lact, lmu, ract, rmu = take(4)
    mact, mstruct, ccoh, dact, dstruct, oact = take(6)
    regional(3, 0, "core", zip(core_dst, core_src))
    regional(3, 1, "left", [(lact, activity), (lmu, mu)])
    regional(3, 2, "right", [(ract, activity), (rmu, mu)])
    regional(3, 3, "mid", [(mact, activity), (mstruct, structure), (ccoh, coherence)])
    regional(3, 4, "deep", [(dact, activity), (dstruct, structure)])
    regional(3, 5, "outer", [(oact, activity)])

    loss, bright, flat, blur, artifacts, support, wall_support, shadow_seed = take(8)
    offset, ramp, mag, linear = mlp(3)
    offset(loss, 0.69)
    ramp(loss, cact, 0.34, 0.68, -0.49)
    ramp(loss, mact, 0.32, 0.65, -0.08)
    ramp(loss, dact, 0.25, 0.57, -0.12)
    ramp(loss, cblack, 0.27, 0.58, 0.11)
    ramp(loss, chole, 0.013, 0.085, 0.12)
    for sign in (-1.0, 1.0):
        ramp(loss, mix((lact, sign), (ract, -sign)), 0.24, 0.57, 0.05)
        ramp(loss, mix((lmu, sign), (rmu, -sign)), 0.095, 0.23, 0.03)

    ramp(bright, cclip, 0.006, 0.110, 0.56)
    ramp(bright, cmu, 0.32, 0.56, 0.25)
    ramp(bright, cwall, 0.46, 0.80, 0.19)

    offset(flat, 1.0)
    ramp(flat, cstruct, 0.014, 0.040, -0.72)
    ramp(flat, mstruct, 0.010, 0.035, -0.14)
    ramp(flat, dstruct, 0.010, 0.032, -0.14)
    offset(blur, 1.0)
    ramp(blur, csharp, 0.007, 0.026, -0.65)
    ramp(blur, canis, 0.004, 0.021, -0.35)

    ramp(artifacts, cgrain, 0.045, 0.34, 0.78)
    ramp(artifacts, mix((oact, 1.0), (cact, -0.80)), 0.10, 0.42, 0.22)
    ramp(support, cdark, 0.14, 0.37, 0.24)
    ramp(support, cwall, 0.055, 0.21, 0.23)
    ramp(support, ccavity, 0.08, 0.31, 0.15)
    ramp(support, cact, 0.52, 0.78, 0.20)
    ramp(support, cstruct, 0.025, 0.055, 0.18)
    ramp(wall_support, ccoh, 0.005, 0.022)
    ramp(shadow_seed, mix((shadow_l, 1.0), (shadow_r, 1.0)), 1.07, 1.80)

    # Block 4: clip dynamics without assuming a phase, view, or heart rate.
    amotion, araw, arough, aflicker, aedge = take(5)
    freeze, unstable, flicker_loss, deficit = take(4)
    _, values = attention(4, "temporal", 0)
    values([
        (amotion, cmotion), (araw, craw), (arough, crough),
        (aflicker, cflicker), (aedge, cedgemotion),
    ])
    offset, ramp, mag, linear = mlp(4)
    offset(freeze, 1.0)
    ramp(freeze, mix((amotion, 0.80), (aedge, 0.20)), 0.003, 0.017, -1.0)
    ramp(unstable, mix((arough, 1.0), (amotion, -0.82)), 0.014, 0.061)
    ramp(flicker_loss, mix((aflicker, 1.0), (araw, -0.25)), 0.012, 0.059)
    ramp(deficit, mix((loss, 0.36), (bright, 0.33), (flat, 0.22), (artifacts, 0.09)),
         0.36, 0.62)

    # Blocks 5–6: aggregate bilateral dropout evidence along nearby rays.
    persistent, proximal, distal, stripe = take(4)
    _, values = attention(5, "temporal", 0)
    values([(persistent, shadow_seed)])
    for h, (dst, dy) in enumerate(((proximal, -1.5), (distal, 1.5))):
        put, values = attention(5, "spatial", h)
        a, b = 115.0, 3.2
        put(0, 0, mix((beam, 16.0 * a)))
        put(0, 1, constant=-8.0 * a)
        put(0, 2, mix((sy, 16.0 * b)), 16.0 * b * dy)
        put(0, 3, constant=-8.0 * b)
        put(1, 0, beam)
        put(1, 1, beam2)
        put(1, 2, sy)
        put(1, 3, sy2)
        values([(dst, persistent)])
    offset, ramp, mag, linear = mlp(5)
    ramp(stripe, mix((persistent, 0.44), (proximal, 0.28), (distal, 0.28)), 0.43, 0.77)

    stripe_area, shadow_loss, incoherent = take(3)
    regional(6, 0, "inner", [(stripe_area, stripe)])
    offset, ramp, mag, linear = mlp(6)
    ramp(shadow_loss, stripe_area, 0.008, 0.075)
    ramp(incoherent, mix((cgrain, 0.65), (ccoh, -7.0)), 0.05, 0.25)

    # Block 7: penalize intermittent severe defects without counting a
    # constant defect twice.
    tail, baseline, tail_gap = take(3)
    frame_defect = mix((loss, 0.95), (bright, 1.10), (flat, 0.75),
                       (blur, 0.50), (artifacts, 0.80))
    put, values = attention(7, "temporal", 0)
    put(0, 0, constant=8.0)
    put(1, 0, mix((frame_defect, 4.8)))
    values([(tail, frame_defect)])
    _, values = attention(7, "temporal", 1)
    values([(baseline, frame_defect)])
    offset, ramp, mag, linear = mlp(7)
    linear(tail_gap, mix((tail, 1.0), (baseline, -1.0)))

    # Block 8: estimate local contrast using two luminance-tilted
    # averages over the same spatial neighborhood. The dark reference
    # is biased away from the black corners, not toward bright tissue.
    hi_mu, lo_mu, nw, nd, nc, nf, na = take(7)
    prefer_interior = (region["core"], 0.35)
    local(8, 0, 0.58, 0, 0, [(hi_mu, mu)], mix((mu, 13.0), prefer_interior))
    local(8, 1, 0.58, 0, 0, [(lo_mu, mu)], mix((mu, -13.0), prefer_interior))
    local(8, 2, 0.78, 0, 0,
          [(nw, wall), (nd, dark), (nc, coherence), (nf, fine), (na, activity)],
          mix(prefer_interior))
    separation, wall_gate, dark_gate, edge_gate, live_gate = take(5)
    offset, ramp, mag, linear = mlp(8)
    ramp(separation, mix((hi_mu, 1.0), (lo_mu, -1.0)), 0.026, 0.145)
    ramp(wall_gate, nw, 0.045, 0.225)
    ramp(dark_gate, nd, 0.095, 0.355)
    ramp(edge_gate, mix((nc, 1.0), (nf, -0.13)), 0.003, 0.020)
    ramp(live_gate, na, 0.32, 0.68)

    # Block 9: require multiple cues at the same location. Broad gain
    # or a bright sector edge cannot alone supply interface evidence.
    # Measure persistent weakness separately from moving dark cavities.
    mean_live, mean_edge, interface, weak_patch = take(4)
    _, values = attention(9, "temporal", 0)
    values([(mean_live, live_gate), (mean_edge, edge_gate)])
    offset, ramp, mag, linear = mlp(9)
    offset(interface, 0.32)
    # Approximation to min(wall_gate, dark_gate), plus a joint test for
    # directional continuity, local brightness separation, and signal.
    linear(interface, mix((wall_gate, 0.175), (dark_gate, 0.175)))
    mag(interface, mix((wall_gate, 1.0), (dark_gate, -1.0)), -0.175, 24.0)
    ramp(interface, mix((separation, 1.0), (edge_gate, 1.0), (live_gate, 0.45),
                        (wall_gate, 0.38), (dark_gate, 0.38)),
         1.25, 2.80, 0.65)
    ramp(weak_patch, mix((mean_live, -0.72), (mean_edge, -0.28)), -0.60, -0.18)

    # Block 10: pool evidence over broad, view-agnostic regions.
    # Score penetration loss mainly when the mid field is better
    # resolved than the deep field, rather than penalizing depth alone.
    i_core, i_mid, i_deep, dead_far, weak_depth, soft_edges = take(6)
    regional(10, 0, "core", [(i_core, interface)])
    regional(10, 1, "mid", [(i_mid, interface)])
    regional(10, 2, "inner_deep", [(i_deep, interface), (dead_far, weak_patch)])
    offset, ramp, mag, linear = mlp(10)
    ramp(weak_depth, dead_far, 0.32, 0.72, 0.32)
    ramp(weak_depth, mix((mact, 1.0), (dact, -1.45)), 0.14, 0.49, 0.35)
    ramp(weak_depth, mix((mstruct, 1.0), (dstruct, -1.65)), 0.010, 0.038, 0.33)
    ramp(soft_edges, mix((cstruct, 0.34), (csharp, -1.0)), 0.003, 0.018)

    # Block 11: use both average visibility and a gentle emphasis on
    # frames where the interfaces are least resolved.
    vis_avg, vis_low, depth_avg, anatomy, penetration = take(5)
    visibility = mix((i_core, 0.65), (i_mid, 0.25), (i_deep, 0.10))
    _, values = attention(11, "temporal", 0)
    values([(vis_avg, visibility), (depth_avg, weak_depth)])
    put, values = attention(11, "temporal", 1)
    put(0, 0, constant=8.0)
    put(1, 0, mix((visibility, -4.0)))
    values([(vis_low, visibility)])
    offset, ramp, mag, linear = mlp(11)
    offset(anatomy, -0.48)
    ramp(anatomy, mix((vis_avg, 0.78), (vis_low, 0.22)), 0.46, 0.89)
    ramp(penetration, depth_avg, 0.29, 0.72)

    # Symmetric logits: positive score supports good, negative supports
    # bad. This is an operating threshold, not a probability calibration.
    score = mix(
        (support, 0.95), (loss, -1.27), (bright, -1.75), (flat, -1.25),
        (blur, -0.98), (artifacts, -1.65), (freeze, -0.66), (unstable, -0.26),
        (flicker_loss, -0.37), (deficit, -0.60), (wall_support, 0.13),
        (shadow_loss, -0.42), (incoherent, -0.20), (tail_gap, -0.64),
        (anatomy, 0.42), (penetration, -0.20), (soft_edges, -0.14),
    )
    w = sd["heads.quality.weight"]
    row(w, 0, score, 0.5)
    row(w, 1, score, -0.5)
    sd["heads.quality.bias"][:] = (0.160, -0.160)
    assert sum(a.size for a in sd.values()) == 28_552_322
    return sd
```

</details>

## Round 3

<details><summary>Prompt</summary>

Results of round 2 (you have 3 more revision(s) after this one).

We ran the network from your last reply on 160 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `quality`: balanced accuracy 0.625 (chance 0.500), accuracy 0.625
AUROC of your `bad` probability: 0.658 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.725                          96
bad              0.525                          64
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      58            22
bad                       38            42

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build deterministic, untrained TimeSformer weights for B-mode quality."""
    # Round 2 still called more clips good than bad. Move the decision
    # threshold modestly toward bad, while retaining the previous cues.
    # For ranking, add two distinct tests: whether coherent edges stay
    # sharp at a finer scale, and whether dark cavity candidates are grainy.
    D, FF, DH = 384, 1536, 64
    sd = {
        "pos_spatial": np.zeros((196, D), dtype=np.float32),
        "pos_temporal": np.zeros((16, D), dtype=np.float32),
    }

    def affine(name, n_out, n_in):
        sd[name + ".weight"] = np.zeros((n_out, n_in), dtype=np.float32)
        sd[name + ".bias"] = np.zeros(n_out, dtype=np.float32)

    affine("patch_embed", D, 256)
    for b in range(12):
        for axis in ("temporal", "spatial"):
            p = f"blocks.{b}.attn_{axis}"
            affine(p + ".qkv", 3 * D, D)
            affine(p + ".proj", D, D)
        affine(f"blocks.{b}.fc1", FF, D)
        affine(f"blocks.{b}.fc2", D, FF)
    affine("heads.quality", 2, D)

    channel = 0

    def take(n):
        nonlocal channel
        first = channel
        channel += n
        assert channel <= D
        return list(range(first, channel))

    def mix(*terms):
        out = {}
        for a, gain in terms:
            items = ((a, 1.0),) if isinstance(a, int) else a.items()
            for j, v in items:
                out[j] = out.get(j, 0.0) + gain * v
        return out

    def avg(xs):
        return mix(*((a, 1.0 / len(xs)) for a in xs))

    def row(w, i, a, gain=1.0):
        items = ((a, 1.0),) if isinstance(a, int) else a.items()
        for j, v in items:
            w[i, j] = gain * v

    def mlp(b):
        p = f"blocks.{b}"
        w1, b1 = sd[p + ".fc1.weight"], sd[p + ".fc1.bias"]
        w2, b2 = sd[p + ".fc2.weight"], sd[p + ".fc2.bias"]
        n = 0

        def unit(dst, a, scale, bias, weight):
            nonlocal n
            assert n < FF
            row(w1, n, a, scale)
            b1[n] = bias
            w2[dst, n] = weight
            n += 1

        def offset(dst, value):
            b2[dst] += value

        def ramp(dst, a, lo, hi, weight=1.0):
            # Smooth approximation to weight * clip((a - lo)/(hi - lo), 0, 1).
            s = 8.0 / (hi - lo)
            unit(dst, a, s, -s * lo, weight / 8.0)
            unit(dst, a, s, -s * hi, -weight / 8.0)

        def magnitude(dst, a, weight=1.0, sharpness=90.0):
            unit(dst, a, sharpness, 0.0, weight / sharpness)
            unit(dst, a, -sharpness, 0.0, weight / sharpness)

        def linear(dst, a, weight=1.0):
            unit(dst, a, 1.0, 0.0, weight)
            unit(dst, a, -1.0, 0.0, -weight)

        return offset, ramp, magnitude, linear

    def attention(b, axis, h):
        p = f"blocks.{b}.attn_{axis}"
        w, bias = sd[p + ".qkv.weight"], sd[p + ".qkv.bias"]
        proj = sd[p + ".proj.weight"]

        def put(part, slot, a=None, constant=0.0):
            i = part * D + h * DH + slot
            if a is not None:
                row(w, i, a)
            bias[i] = constant

        def values(pairs):
            for slot, (dst, a) in enumerate(pairs):
                assert slot < DH
                put(2, slot, a)
                proj[dst, h * DH + slot] = 1.0

        return put, values

    # Patch filters: luminance, oriented gradients, curved interfaces,
    # fine detail and clipping. Matched gradient pairs differ in normal
    # width but retain tangential averaging to suppress isolated speckle.
    mu, = take(1)
    tile = take(16)
    orient = [take(9) for _ in range(4)]
    tight = [take(5) for _ in range(4)]
    annulus = take(5)
    band = take(9)
    haar = [take(32) for _ in range(3)]
    micro = take(32)

    Y, X = np.mgrid[0:16, 0:16]
    pe = sd["patch_embed.weight"]

    def filt(dst, a):
        pe[dst] = a.reshape(-1)

    def normalized(a):
        return a / a.sum()

    def balanced(a):
        return normalized(np.maximum(a, 0.0)) - normalized(np.maximum(-a, 0.0))

    pe[mu] = 1.0 / 256.0
    for i in range(4):
        for j in range(4):
            pe[tile[4 * i + j]].reshape(16, 16)[
                4 * i:4 * i + 4, 4 * j:4 * j + 4
            ] = 1.0 / 16.0

    u = 1.0 / np.sqrt(2.0)
    dirs = ((1.0, 0.0), (0.0, 1.0), (u, u), (u, -u))
    sites = [(y, x) for y in (3.5, 7.5, 11.5) for x in (3.5, 7.5, 11.5)]
    matched_sites = (1, 3, 4, 5, 7)
    for k, (y, x) in enumerate(sites):
        dx, dy = X - x, Y - y
        r2 = dx * dx + dy * dy
        envelope = np.exp(-r2 / (2.0 * 2.6**2))
        for d, (vx, vy) in enumerate(dirs):
            normal = vx * dx + vy * dy
            filt(orient[d][k], balanced(normal * envelope))
            if k in matched_sites:
                tangent = -vy * dx + vx * dy
                env = np.exp(-0.5 * ((normal / 1.25)**2 + (tangent / 2.6)**2))
                filt(tight[d][matched_sites.index(k)], balanced(normal * env))
        center = normalized(np.exp(-r2 / (2.0 * 0.95**2)))
        surround = normalized(np.exp(-r2 / (2.0 * 2.15**2)))
        filt(band[k], balanced(center - surround))

    for dst, (y, x) in zip(
        annulus, ((7.5, 7.5), (4.5, 4.5), (4.5, 10.5), (10.5, 4.5), (10.5, 10.5))
    ):
        r = np.sqrt((X - x)**2 + (Y - y)**2)
        ring = normalized(np.exp(-0.5 * ((r - 3.7) / 0.9)**2))
        center = normalized(np.exp(-0.5 * (r / 1.55)**2))
        filt(dst, balanced(ring - center))  # Positive: bright ring, dark center.

    masks = 0.5 * np.array(
        [[[1, -1], [1, -1]], [[1, 1], [-1, -1]], [[1, -1], [-1, 1]]],
        dtype=np.float32,
    )
    cells = [(i, j) for i in range(8) for j in range(8) if (i + j) % 2 == 0]
    for k, (i, j) in enumerate(cells):
        ys, xs = slice(2 * i, 2 * i + 2), slice(2 * j, 2 * j + 2)
        pe[micro[k]].reshape(16, 16)[ys, xs] = 0.25
        for h in range(3):
            pe[haar[h][k]].reshape(16, 16)[ys, xs] = masks[h]

    sx, sy, sr2, sy2, beam, beam2 = take(6)
    names = ("core", "left", "right", "mid", "deep", "outer", "inner", "inner_deep")
    region = dict(zip(names, take(len(names))))
    ti, ti2, tprev, tnext = take(4)
    rr, cc = np.mgrid[0:14, 0:14]
    x, y = cc.ravel() - 6.5, rr.ravel() - 6.5
    depth = rr.ravel()
    angle_proxy = x / (depth + 3.0)

    def sigmoid(z):
        return 1.0 / (1.0 + np.exp(-z))

    core = (
        np.exp(-0.5 * (x / (1.2 + 0.28 * (depth + 0.5)))**2)
        * sigmoid((depth - 1.25) / 0.92)
        * sigmoid((12.55 - depth) / 0.80)
    )
    inner = (
        core * np.exp(-0.5 * (angle_proxy / 0.34)**2)
        * sigmoid((depth - 2.20) / 0.80)
    )
    deep_prior = np.exp(-0.5 * ((depth - 10.2) / 1.9)**2)
    priors = (
        core,
        core * sigmoid(-x / 1.05),
        core * sigmoid(x / 1.05),
        core * np.exp(-0.5 * ((depth - 6.4) / 2.15)**2),
        core * deep_prior,
        sigmoid((np.abs(x) - (1.25 + 0.55 * depth)) / 0.62)
        * sigmoid((11.4 - depth) / 1.05) * sigmoid((depth - 0.3) / 0.85),
        inner,
        inner * deep_prior,
    )
    ps = sd["pos_spatial"]
    ps[:, sx], ps[:, sy], ps[:, sr2], ps[:, sy2] = x, y, x*x + y*y, y*y
    ps[:, beam], ps[:, beam2] = angle_proxy, angle_proxy**2
    for name, w in zip(names, priors):
        ps[:, region[name]] = np.log(np.maximum(w, 1e-6))

    t = np.arange(16, dtype=np.float32) - 7.5
    pt = sd["pos_temporal"]
    pt[:, ti], pt[:, ti2] = t, t*t
    pt[:, tprev], pt[:, tnext] = np.maximum(t - 1.0, -7.5), np.minimum(t + 1.0, 7.5)

    def pool(b, axis, h, pairs, key=None):
        put, values = attention(b, axis, h)
        if key is not None:
            put(0, 0, constant=8.0)
            put(1, 0, key)
        values(pairs)

    def regional(b, h, name, pairs):
        pool(b, "spatial", h, pairs, region[name])

    def local(b, h, alpha, dx, dy, pairs, key_preference=None):
        # Logits implement a Gaussian around the shifted query coordinate.
        put, values = attention(b, "spatial", h)
        put(0, 0, mix((sx, 16.0 * alpha)), 16.0 * alpha * dx)
        put(0, 1, mix((sy, 16.0 * alpha)), 16.0 * alpha * dy)
        put(0, 2, constant=-8.0 * alpha)
        put(1, 0, sx)
        put(1, 1, sy)
        put(1, 2, sr2)
        if key_preference is not None:
            put(0, 3, constant=8.0)
            put(1, 3, key_preference)
        values(pairs)

    # Block 0: appearance, tangential edge agreement and paired-scale energy.
    activity, dark, wall, clip, black, intra, fine, diag, arc, cavity, mid_detail = take(11)
    oe = take(4)
    coherence, tight_energy, wide_energy = take(3)
    offset, ramp, mag, linear = mlp(0)
    offset(black, 1.0)
    for a in tile:
        ramp(activity, a, 0.018, 0.078, 1.0 / 16.0)
        ramp(dark, a, 0.016, 0.052, 1.0 / 16.0)
        ramp(dark, a, 0.150, 0.240, -1.0 / 16.0)
        ramp(wall, a, 0.200, 0.400, 1.0 / 16.0)
        ramp(black, a, 0.007, 0.028, -1.0 / 16.0)
        mag(intra, mix((a, 1.0), (mu, -1.0)), 1.0 / 16.0)
    for a in micro:
        ramp(clip, a, 0.88, 0.98, 1.0 / 32.0)

    tangents = ((1, 0), (0, 1), (1, -1), (1, 1))
    for dst, group, narrow, (dr, dc) in zip(oe, orient, tight, tangents):
        for a in group:
            mag(dst, a, 1.0 / 9.0)
        for k, a in zip(matched_sites, narrow):
            mag(tight_energy, a, 1.0 / 20.0)
            mag(wide_energy, group[k], 1.0 / 20.0)
        pairs = [
            (group[3*i + j], group[3*(i + dr) + j + dc])
            for i in range(3) for j in range(3)
            if 0 <= i + dr < 3 and 0 <= j + dc < 3
        ]
        for a, b in pairs:
            g = 0.25 / len(pairs)
            mag(coherence, mix((a, 0.5), (b, 0.5)), g)
            mag(coherence, mix((a, 0.5), (b, -0.5)), -g)

    for a in annulus:
        mag(arc, a, 1.0 / 5.0)
        ramp(cavity, a, 0.028, 0.130, 1.0 / 5.0)
    for a in band:
        mag(mid_detail, a, 1.0 / 9.0)
    for h, group in enumerate(haar):
        for a in group:
            mag(fine, a, 1.0 / 96.0)
            if h == 2:
                mag(diag, a, 1.0 / 32.0)

    # Block 1: track patch movement proxies while removing common-mode flicker.
    quad = [
        avg([tile[4 * (2*i + di) + 2*j + dj] for di in range(2) for dj in range(2)])
        for i in range(2) for j in range(2)
    ]
    tq, pq, nq, to = take(4), take(4), take(4), take(4)
    orient_center = [group[4] for group in orient]
    common, = take(1)
    motion, rawmotion, rough, flicker, edgemotion = take(5)
    pool(1, "temporal", 0, list(zip(tq, quad)) + list(zip(to, orient_center)))
    for h, dst, target in ((1, pq, tprev), (2, nq, tnext)):
        put, values = attention(1, "temporal", h)
        alpha = 9.0
        put(0, 0, mix((target, 16.0 * alpha)))
        put(0, 1, constant=-8.0 * alpha)
        put(1, 0, ti)
        put(1, 1, ti2)
        values(zip(dst, quad))
    regional(1, 0, "core", [(common, mix((mu, 1.0), (avg(tq), -1.0)))])
    offset, ramp, mag, linear = mlp(1)
    for a, m, p, n in zip(quad, tq, pq, nq):
        dev = mix((a, 1.0), (m, -1.0))
        mag(rawmotion, dev, 0.25)
        mag(motion, mix((dev, 1.0), (common, -0.8)), 0.25)
        mag(rough, mix((a, 1.0), (p, -0.5), (n, -0.5)), 0.25)
    for a, m in zip(orient_center, to):
        mag(edgemotion, mix((a, 1.0), (m, -1.0)), 0.25)
    mag(flicker, common)

    # Block 2: neighbor contrasts, resolution evidence, and artifact candidates.
    left, right, up, down = take(4)
    grain, hole, anis, structure, sharp, shadow_l, shadow_r = take(7)
    resolved, spread, lumen_texture = take(3)
    for h, (dst, dx, dy) in enumerate(
        ((left, -1, 0), (right, 1, 0), (up, 0, -1), (down, 0, 1))
    ):
        local(2, h, 8.0, dx, dy, [(dst, mu)])

    offset, ramp, mag, linear = mlp(2)
    coarse = avg(oe)
    ramp(grain, mix((fine, 0.60), (diag, 0.40), (coarse, -0.70)), 0.024, 0.079)
    ramp(hole, mix((avg([left, right, up, down]), 1.0), (mu, -6.5)), 0.055, 0.175)
    mag(anis, mix((oe[0], 1.0), (oe[1], -1.0)), 0.5)
    mag(anis, mix((oe[2], 1.0), (oe[3], -1.0)), 0.5)
    linear(structure, mix((coarse, 0.50), (intra, 0.22), (arc, 0.10)))
    mag(structure, mix((left, 1.0), (right, -1.0)), 0.09)
    mag(structure, mix((up, 1.0), (down, -1.0)), 0.09)
    linear(sharp, mix((mid_detail, 1.0), (diag, -0.20)))
    ramp(shadow_l, mix((left, 1.0), (mu, -6.0)), 0.042, 0.158)
    ramp(shadow_r, mix((right, 1.0), (mu, -6.0)), 0.042, 0.158)

    # A gradual transition responds on the wide scale but loses much of its
    # response on the narrow scale. Reject excess diagonal grain as evidence
    # of a resolved wall; low response on both scales is not a spread edge.
    ramp(resolved, mix((tight_energy, 1.0), (wide_energy, -0.61), (diag, -0.17)),
         0.0015, 0.025)
    ramp(spread, mix((wide_energy, 0.72), (tight_energy, -1.0)), 0.002, 0.021)
    ramp(lumen_texture, mix((fine, 1.0), (diag, 0.35), (coarse, -0.70)), 0.009, 0.042)

    # Block 3: broadcast frame summaries from view-agnostic regions.
    core_src = (
        mu, activity, dark, wall, clip, black, structure, grain, hole, anis,
        cavity, sharp, motion, rawmotion, rough, flicker, edgemotion,
    )
    core_dst = take(len(core_src))
    (cmu, cact, cdark, cwall, cclip, cblack, cstruct, cgrain, chole, canis,
     ccavity, csharp, cmotion, craw, crough, cflicker, cedgemotion) = core_dst
    lact, lmu, ract, rmu = take(4)
    mact, mstruct, ccoh, dact, dstruct, oact = take(6)
    regional(3, 0, "core", zip(core_dst, core_src))
    regional(3, 1, "left", [(lact, activity), (lmu, mu)])
    regional(3, 2, "right", [(ract, activity), (rmu, mu)])
    regional(3, 3, "mid", [(mact, activity), (mstruct, structure), (ccoh, coherence)])
    regional(3, 4, "deep", [(dact, activity), (dstruct, structure)])
    regional(3, 5, "outer", [(oact, activity)])

    loss, bright, flat, blur, artifacts, support, wall_support, shadow_seed = take(8)
    offset, ramp, mag, linear = mlp(3)
    offset(loss, 0.69)
    ramp(loss, cact, 0.34, 0.68, -0.49)
    ramp(loss, mact, 0.32, 0.65, -0.08)
    ramp(loss, dact, 0.25, 0.57, -0.12)
    ramp(loss, cblack, 0.27, 0.58, 0.11)
    ramp(loss, chole, 0.013, 0.085, 0.12)
    for sign in (-1.0, 1.0):
        ramp(loss, mix((lact, sign), (ract, -sign)), 0.24, 0.57, 0.05)
        ramp(loss, mix((lmu, sign), (rmu, -sign)), 0.095, 0.23, 0.03)

    ramp(bright, cclip, 0.006, 0.110, 0.56)
    ramp(bright, cmu, 0.32, 0.56, 0.25)
    ramp(bright, cwall, 0.46, 0.80, 0.19)
    offset(flat, 1.0)
    ramp(flat, cstruct, 0.014, 0.040, -0.72)
    ramp(flat, mstruct, 0.010, 0.035, -0.14)
    ramp(flat, dstruct, 0.010, 0.032, -0.14)
    offset(blur, 1.0)
    ramp(blur, csharp, 0.007, 0.026, -0.65)
    ramp(blur, canis, 0.004, 0.021, -0.35)

    ramp(artifacts, cgrain, 0.045, 0.34, 0.78)
    ramp(artifacts, mix((oact, 1.0), (cact, -0.80)), 0.10, 0.42, 0.22)
    ramp(support, cdark, 0.14, 0.37, 0.24)
    ramp(support, cwall, 0.055, 0.21, 0.23)
    ramp(support, ccavity, 0.08, 0.31, 0.15)
    ramp(support, cact, 0.52, 0.78, 0.20)
    ramp(support, cstruct, 0.025, 0.055, 0.18)
    ramp(wall_support, ccoh, 0.005, 0.022)
    ramp(shadow_seed, mix((shadow_l, 1.0), (shadow_r, 1.0)), 1.07, 1.80)

    # Block 4: clip dynamics without assuming a cardiac phase or sampling rate.
    amotion, araw, arough, aflicker, aedge = take(5)
    freeze, unstable, flicker_loss, deficit = take(4)
    pool(4, "temporal", 0, [
        (amotion, cmotion), (araw, craw), (arough, crough),
        (aflicker, cflicker), (aedge, cedgemotion),
    ])
    offset, ramp, mag, linear = mlp(4)
    offset(freeze, 1.0)
    ramp(freeze, mix((amotion, 0.80), (aedge, 0.20)), 0.003, 0.017, -1.0)
    ramp(unstable, mix((arough, 1.0), (amotion, -0.82)), 0.014, 0.061)
    ramp(flicker_loss, mix((aflicker, 1.0), (araw, -0.25)), 0.012, 0.059)
    ramp(deficit, mix((loss, 0.36), (bright, 0.33), (flat, 0.22), (artifacts, 0.09)),
         0.36, 0.62)

    # Blocks 5–6: require depth continuity and time persistence for shadow.
    persistent, proximal, distal, stripe = take(4)
    pool(5, "temporal", 0, [(persistent, shadow_seed)])
    for h, (dst, dy) in enumerate(((proximal, -1.5), (distal, 1.5))):
        put, values = attention(5, "spatial", h)
        a, b = 115.0, 3.2
        put(0, 0, mix((beam, 16.0 * a)))
        put(0, 1, constant=-8.0 * a)
        put(0, 2, mix((sy, 16.0 * b)), 16.0 * b * dy)
        put(0, 3, constant=-8.0 * b)
        put(1, 0, beam)
        put(1, 1, beam2)
        put(1, 2, sy)
        put(1, 3, sy2)
        values([(dst, persistent)])
    offset, ramp, mag, linear = mlp(5)
    ramp(stripe, mix((persistent, 0.44), (proximal, 0.28), (distal, 0.28)), 0.43, 0.77)

    stripe_area, shadow_loss, incoherent = take(3)
    regional(6, 0, "inner", [(stripe_area, stripe)])
    offset, ramp, mag, linear = mlp(6)
    ramp(shadow_loss, stripe_area, 0.008, 0.075)
    ramp(incoherent, mix((cgrain, 0.65), (ccoh, -7.0)), 0.05, 0.25)

    # Block 7: compare the worse frames with the clip's own mean defect score.
    tail, baseline, tail_gap = take(3)
    frame_defect = mix((loss, 0.95), (bright, 1.10), (flat, 0.75),
                       (blur, 0.50), (artifacts, 0.80))
    pool(7, "temporal", 0, [(tail, frame_defect)], mix((frame_defect, 4.8)))
    pool(7, "temporal", 1, [(baseline, frame_defect)])
    offset, ramp, mag, linear = mlp(7)
    linear(tail_gap, mix((tail, 1.0), (baseline, -1.0)))

    # Block 8: compare dark and bright references in the same neighborhood.
    hi_mu, lo_mu, nw, nd, nc, nf, na = take(7)
    interior = (region["core"], 0.35)
    local(8, 0, 0.58, 0, 0, [(hi_mu, mu)], mix((mu, 13.0), interior))
    local(8, 1, 0.58, 0, 0, [(lo_mu, mu)], mix((mu, -13.0), interior))
    local(8, 2, 0.78, 0, 0,
          [(nw, wall), (nd, dark), (nc, coherence), (nf, fine), (na, activity)],
          mix(interior))
    separation, wall_gate, dark_gate, edge_gate, live_gate = take(5)
    offset, ramp, mag, linear = mlp(8)
    ramp(separation, mix((hi_mu, 1.0), (lo_mu, -1.0)), 0.026, 0.145)
    ramp(wall_gate, nw, 0.045, 0.225)
    ramp(dark_gate, nd, 0.095, 0.355)
    ramp(edge_gate, mix((nc, 1.0), (nf, -0.13)), 0.003, 0.020)
    ramp(live_gate, na, 0.32, 0.68)

    # Block 9: combine co-located indicators. A dark area must be nonblack
    # and near brighter structure to contribute to the cavity-clutter test.
    mean_live, mean_edge, interface, weak_patch, lumen_gate, wall_context = take(6)
    pool(9, "temporal", 0, [(mean_live, live_gate), (mean_edge, edge_gate)])
    offset, ramp, mag, linear = mlp(9)
    offset(interface, 0.32)
    linear(interface, mix((wall_gate, 0.175), (dark_gate, 0.175)))
    mag(interface, mix((wall_gate, 1.0), (dark_gate, -1.0)), -0.175, 24.0)
    ramp(interface, mix((separation, 1.0), (edge_gate, 1.0), (live_gate, 0.45),
                        (wall_gate, 0.38), (dark_gate, 0.38)), 1.25, 2.80, 0.65)
    ramp(weak_patch, mix((mean_live, -0.72), (mean_edge, -0.28)), -0.60, -0.18)
    ramp(lumen_gate, mix((dark, 1.0), (black, -0.58), (wall, -0.72),
                         (nd, 0.27), (separation, 0.20)), 0.60, 0.98)
    ramp(wall_context, mix((wall_gate, 0.42), (separation, 0.35),
                           (edge_gate, 0.23)), 0.17, 0.70)

    # Block 10: pool resolution preferentially near plausible walls.
    # The original structure penalties still cover clips with no usable walls.
    i_core, i_mid, i_deep, dead_far, weak_depth, soft_edges = take(6)
    rsharp, rspread, cavity_clutter = take(3)
    regional(10, 0, "core", [(i_core, interface)])
    regional(10, 1, "mid", [(i_mid, interface)])
    regional(10, 2, "inner_deep", [(i_deep, interface), (dead_far, weak_patch)])
    pool(10, "spatial", 3, [(rsharp, resolved), (rspread, spread)],
         mix((region["core"], 1.0), (wall_context, 2.15)))
    offset, ramp, mag, linear = mlp(10)
    ramp(weak_depth, dead_far, 0.32, 0.72, 0.32)
    ramp(weak_depth, mix((mact, 1.0), (dact, -1.45)), 0.14, 0.49, 0.35)
    ramp(weak_depth, mix((mstruct, 1.0), (dstruct, -1.65)), 0.010, 0.038, 0.33)
    ramp(soft_edges, mix((cstruct, 0.34), (csharp, -1.0)), 0.003, 0.018)
    # Smooth min(lumen_gate, lumen_texture): neither cue alone is enough.
    linear(cavity_clutter, mix((lumen_gate, 0.5), (lumen_texture, 0.5)))
    mag(cavity_clutter, mix((lumen_gate, 1.0), (lumen_texture, -1.0)), -0.5, 40.0)

    # Block 11: integrate resolution over time and clutter over the inner sector.
    vis_avg, vis_low, depth_avg, anatomy, penetration = take(5)
    resolved_avg, clutter_area, resolution, clutter_loss = take(4)
    visibility = mix((i_core, 0.65), (i_mid, 0.25), (i_deep, 0.10))
    pool(11, "temporal", 0, [
        (vis_avg, visibility), (depth_avg, weak_depth),
        (resolved_avg, mix((rsharp, 1.0), (rspread, -0.65))),
    ])
    pool(11, "temporal", 1, [(vis_low, visibility)], mix((visibility, -4.0)))
    regional(11, 0, "inner", [(clutter_area, cavity_clutter)])
    offset, ramp, mag, linear = mlp(11)
    offset(anatomy, -0.48)
    ramp(anatomy, mix((vis_avg, 0.78), (vis_low, 0.22)), 0.46, 0.89)
    ramp(penetration, depth_avg, 0.29, 0.72)
    offset(resolution, -0.38)
    ramp(resolution, resolved_avg, 0.055, 0.44)
    ramp(clutter_loss, clutter_area, 0.035, 0.17)

    # Symmetric rows yield equal norms and opposite logits.
    score = mix(
        (support, 0.95), (loss, -1.27), (bright, -1.75), (flat, -1.25),
        (blur, -0.96), (artifacts, -1.65), (freeze, -0.66), (unstable, -0.26),
        (flicker_loss, -0.37), (deficit, -0.60), (wall_support, 0.13),
        (shadow_loss, -0.42), (incoherent, -0.20), (tail_gap, -0.64),
        (anatomy, 0.42), (penetration, -0.20), (soft_edges, -0.12),
        (resolution, 0.28), (clutter_loss, -0.22),
    )
    w = sd["heads.quality.weight"]
    row(w, 0, score, 0.5)   # good
    row(w, 1, score, -0.5)  # bad
    sd["heads.quality.bias"][:] = (0.115, -0.115)
    assert sum(a.size for a in sd.values()) == 28_552_322
    return sd
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `quality`: balanced accuracy 0.625 (chance 0.500), accuracy 0.625
AUROC of your `bad` probability: 0.657 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.650                          84
bad              0.600                          76
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      52            28
bad                       32            48
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build deterministic, untrained TimeSformer weights for B-mode quality."""
    # Round 2 still called more clips good than bad. Move the decision
    # threshold modestly toward bad, while retaining the previous cues.
    # For ranking, add two distinct tests: whether coherent edges stay
    # sharp at a finer scale, and whether dark cavity candidates are grainy.
    D, FF, DH = 384, 1536, 64
    sd = {
        "pos_spatial": np.zeros((196, D), dtype=np.float32),
        "pos_temporal": np.zeros((16, D), dtype=np.float32),
    }

    def affine(name, n_out, n_in):
        sd[name + ".weight"] = np.zeros((n_out, n_in), dtype=np.float32)
        sd[name + ".bias"] = np.zeros(n_out, dtype=np.float32)

    affine("patch_embed", D, 256)
    for b in range(12):
        for axis in ("temporal", "spatial"):
            p = f"blocks.{b}.attn_{axis}"
            affine(p + ".qkv", 3 * D, D)
            affine(p + ".proj", D, D)
        affine(f"blocks.{b}.fc1", FF, D)
        affine(f"blocks.{b}.fc2", D, FF)
    affine("heads.quality", 2, D)

    channel = 0

    def take(n):
        nonlocal channel
        first = channel
        channel += n
        assert channel <= D
        return list(range(first, channel))

    def mix(*terms):
        out = {}
        for a, gain in terms:
            items = ((a, 1.0),) if isinstance(a, int) else a.items()
            for j, v in items:
                out[j] = out.get(j, 0.0) + gain * v
        return out

    def avg(xs):
        return mix(*((a, 1.0 / len(xs)) for a in xs))

    def row(w, i, a, gain=1.0):
        items = ((a, 1.0),) if isinstance(a, int) else a.items()
        for j, v in items:
            w[i, j] = gain * v

    def mlp(b):
        p = f"blocks.{b}"
        w1, b1 = sd[p + ".fc1.weight"], sd[p + ".fc1.bias"]
        w2, b2 = sd[p + ".fc2.weight"], sd[p + ".fc2.bias"]
        n = 0

        def unit(dst, a, scale, bias, weight):
            nonlocal n
            assert n < FF
            row(w1, n, a, scale)
            b1[n] = bias
            w2[dst, n] = weight
            n += 1

        def offset(dst, value):
            b2[dst] += value

        def ramp(dst, a, lo, hi, weight=1.0):
            # Smooth approximation to weight * clip((a - lo)/(hi - lo), 0, 1).
            s = 8.0 / (hi - lo)
            unit(dst, a, s, -s * lo, weight / 8.0)
            unit(dst, a, s, -s * hi, -weight / 8.0)

        def magnitude(dst, a, weight=1.0, sharpness=90.0):
            unit(dst, a, sharpness, 0.0, weight / sharpness)
            unit(dst, a, -sharpness, 0.0, weight / sharpness)

        def linear(dst, a, weight=1.0):
            unit(dst, a, 1.0, 0.0, weight)
            unit(dst, a, -1.0, 0.0, -weight)

        return offset, ramp, magnitude, linear

    def attention(b, axis, h):
        p = f"blocks.{b}.attn_{axis}"
        w, bias = sd[p + ".qkv.weight"], sd[p + ".qkv.bias"]
        proj = sd[p + ".proj.weight"]

        def put(part, slot, a=None, constant=0.0):
            i = part * D + h * DH + slot
            if a is not None:
                row(w, i, a)
            bias[i] = constant

        def values(pairs):
            for slot, (dst, a) in enumerate(pairs):
                assert slot < DH
                put(2, slot, a)
                proj[dst, h * DH + slot] = 1.0

        return put, values

    # Patch filters: luminance, oriented gradients, curved interfaces,
    # fine detail and clipping. Matched gradient pairs differ in normal
    # width but retain tangential averaging to suppress isolated speckle.
    mu, = take(1)
    tile = take(16)
    orient = [take(9) for _ in range(4)]
    tight = [take(5) for _ in range(4)]
    annulus = take(5)
    band = take(9)
    haar = [take(32) for _ in range(3)]
    micro = take(32)

    Y, X = np.mgrid[0:16, 0:16]
    pe = sd["patch_embed.weight"]

    def filt(dst, a):
        pe[dst] = a.reshape(-1)

    def normalized(a):
        return a / a.sum()

    def balanced(a):
        return normalized(np.maximum(a, 0.0)) - normalized(np.maximum(-a, 0.0))

    pe[mu] = 1.0 / 256.0
    for i in range(4):
        for j in range(4):
            pe[tile[4 * i + j]].reshape(16, 16)[
                4 * i:4 * i + 4, 4 * j:4 * j + 4
            ] = 1.0 / 16.0

    u = 1.0 / np.sqrt(2.0)
    dirs = ((1.0, 0.0), (0.0, 1.0), (u, u), (u, -u))
    sites = [(y, x) for y in (3.5, 7.5, 11.5) for x in (3.5, 7.5, 11.5)]
    matched_sites = (1, 3, 4, 5, 7)
    for k, (y, x) in enumerate(sites):
        dx, dy = X - x, Y - y
        r2 = dx * dx + dy * dy
        envelope = np.exp(-r2 / (2.0 * 2.6**2))
        for d, (vx, vy) in enumerate(dirs):
            normal = vx * dx + vy * dy
            filt(orient[d][k], balanced(normal * envelope))
            if k in matched_sites:
                tangent = -vy * dx + vx * dy
                env = np.exp(-0.5 * ((normal / 1.25)**2 + (tangent / 2.6)**2))
                filt(tight[d][matched_sites.index(k)], balanced(normal * env))
        center = normalized(np.exp(-r2 / (2.0 * 0.95**2)))
        surround = normalized(np.exp(-r2 / (2.0 * 2.15**2)))
        filt(band[k], balanced(center - surround))

    for dst, (y, x) in zip(
        annulus, ((7.5, 7.5), (4.5, 4.5), (4.5, 10.5), (10.5, 4.5), (10.5, 10.5))
    ):
        r = np.sqrt((X - x)**2 + (Y - y)**2)
        ring = normalized(np.exp(-0.5 * ((r - 3.7) / 0.9)**2))
        center = normalized(np.exp(-0.5 * (r / 1.55)**2))
        filt(dst, balanced(ring - center))  # Positive: bright ring, dark center.

    masks = 0.5 * np.array(
        [[[1, -1], [1, -1]], [[1, 1], [-1, -1]], [[1, -1], [-1, 1]]],
        dtype=np.float32,
    )
    cells = [(i, j) for i in range(8) for j in range(8) if (i + j) % 2 == 0]
    for k, (i, j) in enumerate(cells):
        ys, xs = slice(2 * i, 2 * i + 2), slice(2 * j, 2 * j + 2)
        pe[micro[k]].reshape(16, 16)[ys, xs] = 0.25
        for h in range(3):
            pe[haar[h][k]].reshape(16, 16)[ys, xs] = masks[h]

    sx, sy, sr2, sy2, beam, beam2 = take(6)
    names = ("core", "left", "right", "mid", "deep", "outer", "inner", "inner_deep")
    region = dict(zip(names, take(len(names))))
    ti, ti2, tprev, tnext = take(4)
    rr, cc = np.mgrid[0:14, 0:14]
    x, y = cc.ravel() - 6.5, rr.ravel() - 6.5
    depth = rr.ravel()
    angle_proxy = x / (depth + 3.0)

    def sigmoid(z):
        return 1.0 / (1.0 + np.exp(-z))

    core = (
        np.exp(-0.5 * (x / (1.2 + 0.28 * (depth + 0.5)))**2)
        * sigmoid((depth - 1.25) / 0.92)
        * sigmoid((12.55 - depth) / 0.80)
    )
    inner = (
        core * np.exp(-0.5 * (angle_proxy / 0.34)**2)
        * sigmoid((depth - 2.20) / 0.80)
    )
    deep_prior = np.exp(-0.5 * ((depth - 10.2) / 1.9)**2)
    priors = (
        core,
        core * sigmoid(-x / 1.05),
        core * sigmoid(x / 1.05),
        core * np.exp(-0.5 * ((depth - 6.4) / 2.15)**2),
        core * deep_prior,
        sigmoid((np.abs(x) - (1.25 + 0.55 * depth)) / 0.62)
        * sigmoid((11.4 - depth) / 1.05) * sigmoid((depth - 0.3) / 0.85),
        inner,
        inner * deep_prior,
    )
    ps = sd["pos_spatial"]
    ps[:, sx], ps[:, sy], ps[:, sr2], ps[:, sy2] = x, y, x*x + y*y, y*y
    ps[:, beam], ps[:, beam2] = angle_proxy, angle_proxy**2
    for name, w in zip(names, priors):
        ps[:, region[name]] = np.log(np.maximum(w, 1e-6))

    t = np.arange(16, dtype=np.float32) - 7.5
    pt = sd["pos_temporal"]
    pt[:, ti], pt[:, ti2] = t, t*t
    pt[:, tprev], pt[:, tnext] = np.maximum(t - 1.0, -7.5), np.minimum(t + 1.0, 7.5)

    def pool(b, axis, h, pairs, key=None):
        put, values = attention(b, axis, h)
        if key is not None:
            put(0, 0, constant=8.0)
            put(1, 0, key)
        values(pairs)

    def regional(b, h, name, pairs):
        pool(b, "spatial", h, pairs, region[name])

    def local(b, h, alpha, dx, dy, pairs, key_preference=None):
        # Logits implement a Gaussian around the shifted query coordinate.
        put, values = attention(b, "spatial", h)
        put(0, 0, mix((sx, 16.0 * alpha)), 16.0 * alpha * dx)
        put(0, 1, mix((sy, 16.0 * alpha)), 16.0 * alpha * dy)
        put(0, 2, constant=-8.0 * alpha)
        put(1, 0, sx)
        put(1, 1, sy)
        put(1, 2, sr2)
        if key_preference is not None:
            put(0, 3, constant=8.0)
            put(1, 3, key_preference)
        values(pairs)

    # Block 0: appearance, tangential edge agreement and paired-scale energy.
    activity, dark, wall, clip, black, intra, fine, diag, arc, cavity, mid_detail = take(11)
    oe = take(4)
    coherence, tight_energy, wide_energy = take(3)
    offset, ramp, mag, linear = mlp(0)
    offset(black, 1.0)
    for a in tile:
        ramp(activity, a, 0.018, 0.078, 1.0 / 16.0)
        ramp(dark, a, 0.016, 0.052, 1.0 / 16.0)
        ramp(dark, a, 0.150, 0.240, -1.0 / 16.0)
        ramp(wall, a, 0.200, 0.400, 1.0 / 16.0)
        ramp(black, a, 0.007, 0.028, -1.0 / 16.0)
        mag(intra, mix((a, 1.0), (mu, -1.0)), 1.0 / 16.0)
    for a in micro:
        ramp(clip, a, 0.88, 0.98, 1.0 / 32.0)

    tangents = ((1, 0), (0, 1), (1, -1), (1, 1))
    for dst, group, narrow, (dr, dc) in zip(oe, orient, tight, tangents):
        for a in group:
            mag(dst, a, 1.0 / 9.0)
        for k, a in zip(matched_sites, narrow):
            mag(tight_energy, a, 1.0 / 20.0)
            mag(wide_energy, group[k], 1.0 / 20.0)
        pairs = [
            (group[3*i + j], group[3*(i + dr) + j + dc])
            for i in range(3) for j in range(3)
            if 0 <= i + dr < 3 and 0 <= j + dc < 3
        ]
        for a, b in pairs:
            g = 0.25 / len(pairs)
            mag(coherence, mix((a, 0.5), (b, 0.5)), g)
            mag(coherence, mix((a, 0.5), (b, -0.5)), -g)

    for a in annulus:
        mag(arc, a, 1.0 / 5.0)
        ramp(cavity, a, 0.028, 0.130, 1.0 / 5.0)
    for a in band:
        mag(mid_detail, a, 1.0 / 9.0)
    for h, group in enumerate(haar):
        for a in group:
            mag(fine, a, 1.0 / 96.0)
            if h == 2:
                mag(diag, a, 1.0 / 32.0)

    # Block 1: track patch movement proxies while removing common-mode flicker.
    quad = [
        avg([tile[4 * (2*i + di) + 2*j + dj] for di in range(2) for dj in range(2)])
        for i in range(2) for j in range(2)
    ]
    tq, pq, nq, to = take(4), take(4), take(4), take(4)
    orient_center = [group[4] for group in orient]
    common, = take(1)
    motion, rawmotion, rough, flicker, edgemotion = take(5)
    pool(1, "temporal", 0, list(zip(tq, quad)) + list(zip(to, orient_center)))
    for h, dst, target in ((1, pq, tprev), (2, nq, tnext)):
        put, values = attention(1, "temporal", h)
        alpha = 9.0
        put(0, 0, mix((target, 16.0 * alpha)))
        put(0, 1, constant=-8.0 * alpha)
        put(1, 0, ti)
        put(1, 1, ti2)
        values(zip(dst, quad))
    regional(1, 0, "core", [(common, mix((mu, 1.0), (avg(tq), -1.0)))])
    offset, ramp, mag, linear = mlp(1)
    for a, m, p, n in zip(quad, tq, pq, nq):
        dev = mix((a, 1.0), (m, -1.0))
        mag(rawmotion, dev, 0.25)
        mag(motion, mix((dev, 1.0), (common, -0.8)), 0.25)
        mag(rough, mix((a, 1.0), (p, -0.5), (n, -0.5)), 0.25)
    for a, m in zip(orient_center, to):
        mag(edgemotion, mix((a, 1.0), (m, -1.0)), 0.25)
    mag(flicker, common)

    # Block 2: neighbor contrasts, resolution evidence, and artifact candidates.
    left, right, up, down = take(4)
    grain, hole, anis, structure, sharp, shadow_l, shadow_r = take(7)
    resolved, spread, lumen_texture = take(3)
    for h, (dst, dx, dy) in enumerate(
        ((left, -1, 0), (right, 1, 0), (up, 0, -1), (down, 0, 1))
    ):
        local(2, h, 8.0, dx, dy, [(dst, mu)])

    offset, ramp, mag, linear = mlp(2)
    coarse = avg(oe)
    ramp(grain, mix((fine, 0.60), (diag, 0.40), (coarse, -0.70)), 0.024, 0.079)
    ramp(hole, mix((avg([left, right, up, down]), 1.0), (mu, -6.5)), 0.055, 0.175)
    mag(anis, mix((oe[0], 1.0), (oe[1], -1.0)), 0.5)
    mag(anis, mix((oe[2], 1.0), (oe[3], -1.0)), 0.5)
    linear(structure, mix((coarse, 0.50), (intra, 0.22), (arc, 0.10)))
    mag(structure, mix((left, 1.0), (right, -1.0)), 0.09)
    mag(structure, mix((up, 1.0), (down, -1.0)), 0.09)
    linear(sharp, mix((mid_detail, 1.0), (diag, -0.20)))
    ramp(shadow_l, mix((left, 1.0), (mu, -6.0)), 0.042, 0.158)
    ramp(shadow_r, mix((right, 1.0), (mu, -6.0)), 0.042, 0.158)

    # A gradual transition responds on the wide scale but loses much of its
    # response on the narrow scale. Reject excess diagonal grain as evidence
    # of a resolved wall; low response on both scales is not a spread edge.
    ramp(resolved, mix((tight_energy, 1.0), (wide_energy, -0.61), (diag, -0.17)),
         0.0015, 0.025)
    ramp(spread, mix((wide_energy, 0.72), (tight_energy, -1.0)), 0.002, 0.021)
    ramp(lumen_texture, mix((fine, 1.0), (diag, 0.35), (coarse, -0.70)), 0.009, 0.042)

    # Block 3: broadcast frame summaries from view-agnostic regions.
    core_src = (
        mu, activity, dark, wall, clip, black, structure, grain, hole, anis,
        cavity, sharp, motion, rawmotion, rough, flicker, edgemotion,
    )
    core_dst = take(len(core_src))
    (cmu, cact, cdark, cwall, cclip, cblack, cstruct, cgrain, chole, canis,
     ccavity, csharp, cmotion, craw, crough, cflicker, cedgemotion) = core_dst
    lact, lmu, ract, rmu = take(4)
    mact, mstruct, ccoh, dact, dstruct, oact = take(6)
    regional(3, 0, "core", zip(core_dst, core_src))
    regional(3, 1, "left", [(lact, activity), (lmu, mu)])
    regional(3, 2, "right", [(ract, activity), (rmu, mu)])
    regional(3, 3, "mid", [(mact, activity), (mstruct, structure), (ccoh, coherence)])
    regional(3, 4, "deep", [(dact, activity), (dstruct, structure)])
    regional(3, 5, "outer", [(oact, activity)])

    loss, bright, flat, blur, artifacts, support, wall_support, shadow_seed = take(8)
    offset, ramp, mag, linear = mlp(3)
    offset(loss, 0.69)
    ramp(loss, cact, 0.34, 0.68, -0.49)
    ramp(loss, mact, 0.32, 0.65, -0.08)
    ramp(loss, dact, 0.25, 0.57, -0.12)
    ramp(loss, cblack, 0.27, 0.58, 0.11)
    ramp(loss, chole, 0.013, 0.085, 0.12)
    for sign in (-1.0, 1.0):
        ramp(loss, mix((lact, sign), (ract, -sign)), 0.24, 0.57, 0.05)
        ramp(loss, mix((lmu, sign), (rmu, -sign)), 0.095, 0.23, 0.03)

    ramp(bright, cclip, 0.006, 0.110, 0.56)
    ramp(bright, cmu, 0.32, 0.56, 0.25)
    ramp(bright, cwall, 0.46, 0.80, 0.19)
    offset(flat, 1.0)
    ramp(flat, cstruct, 0.014, 0.040, -0.72)
    ramp(flat, mstruct, 0.010, 0.035, -0.14)
    ramp(flat, dstruct, 0.010, 0.032, -0.14)
    offset(blur, 1.0)
    ramp(blur, csharp, 0.007, 0.026, -0.65)
    ramp(blur, canis, 0.004, 0.021, -0.35)

    ramp(artifacts, cgrain, 0.045, 0.34, 0.78)
    ramp(artifacts, mix((oact, 1.0), (cact, -0.80)), 0.10, 0.42, 0.22)
    ramp(support, cdark, 0.14, 0.37, 0.24)
    ramp(support, cwall, 0.055, 0.21, 0.23)
    ramp(support, ccavity, 0.08, 0.31, 0.15)
    ramp(support, cact, 0.52, 0.78, 0.20)
    ramp(support, cstruct, 0.025, 0.055, 0.18)
    ramp(wall_support, ccoh, 0.005, 0.022)
    ramp(shadow_seed, mix((shadow_l, 1.0), (shadow_r, 1.0)), 1.07, 1.80)

    # Block 4: clip dynamics without assuming a cardiac phase or sampling rate.
    amotion, araw, arough, aflicker, aedge = take(5)
    freeze, unstable, flicker_loss, deficit = take(4)
    pool(4, "temporal", 0, [
        (amotion, cmotion), (araw, craw), (arough, crough),
        (aflicker, cflicker), (aedge, cedgemotion),
    ])
    offset, ramp, mag, linear = mlp(4)
    offset(freeze, 1.0)
    ramp(freeze, mix((amotion, 0.80), (aedge, 0.20)), 0.003, 0.017, -1.0)
    ramp(unstable, mix((arough, 1.0), (amotion, -0.82)), 0.014, 0.061)
    ramp(flicker_loss, mix((aflicker, 1.0), (araw, -0.25)), 0.012, 0.059)
    ramp(deficit, mix((loss, 0.36), (bright, 0.33), (flat, 0.22), (artifacts, 0.09)),
         0.36, 0.62)

    # Blocks 5–6: require depth continuity and time persistence for shadow.
    persistent, proximal, distal, stripe = take(4)
    pool(5, "temporal", 0, [(persistent, shadow_seed)])
    for h, (dst, dy) in enumerate(((proximal, -1.5), (distal, 1.5))):
        put, values = attention(5, "spatial", h)
        a, b = 115.0, 3.2
        put(0, 0, mix((beam, 16.0 * a)))
        put(0, 1, constant=-8.0 * a)
        put(0, 2, mix((sy, 16.0 * b)), 16.0 * b * dy)
        put(0, 3, constant=-8.0 * b)
        put(1, 0, beam)
        put(1, 1, beam2)
        put(1, 2, sy)
        put(1, 3, sy2)
        values([(dst, persistent)])
    offset, ramp, mag, linear = mlp(5)
    ramp(stripe, mix((persistent, 0.44), (proximal, 0.28), (distal, 0.28)), 0.43, 0.77)

    stripe_area, shadow_loss, incoherent = take(3)
    regional(6, 0, "inner", [(stripe_area, stripe)])
    offset, ramp, mag, linear = mlp(6)
    ramp(shadow_loss, stripe_area, 0.008, 0.075)
    ramp(incoherent, mix((cgrain, 0.65), (ccoh, -7.0)), 0.05, 0.25)

    # Block 7: compare the worse frames with the clip's own mean defect score.
    tail, baseline, tail_gap = take(3)
    frame_defect = mix((loss, 0.95), (bright, 1.10), (flat, 0.75),
                       (blur, 0.50), (artifacts, 0.80))
    pool(7, "temporal", 0, [(tail, frame_defect)], mix((frame_defect, 4.8)))
    pool(7, "temporal", 1, [(baseline, frame_defect)])
    offset, ramp, mag, linear = mlp(7)
    linear(tail_gap, mix((tail, 1.0), (baseline, -1.0)))

    # Block 8: compare dark and bright references in the same neighborhood.
    hi_mu, lo_mu, nw, nd, nc, nf, na = take(7)
    interior = (region["core"], 0.35)
    local(8, 0, 0.58, 0, 0, [(hi_mu, mu)], mix((mu, 13.0), interior))
    local(8, 1, 0.58, 0, 0, [(lo_mu, mu)], mix((mu, -13.0), interior))
    local(8, 2, 0.78, 0, 0,
          [(nw, wall), (nd, dark), (nc, coherence), (nf, fine), (na, activity)],
          mix(interior))
    separation, wall_gate, dark_gate, edge_gate, live_gate = take(5)
    offset, ramp, mag, linear = mlp(8)
    ramp(separation, mix((hi_mu, 1.0), (lo_mu, -1.0)), 0.026, 0.145)
    ramp(wall_gate, nw, 0.045, 0.225)
    ramp(dark_gate, nd, 0.095, 0.355)
    ramp(edge_gate, mix((nc, 1.0), (nf, -0.13)), 0.003, 0.020)
    ramp(live_gate, na, 0.32, 0.68)

    # Block 9: combine co-located indicators. A dark area must be nonblack
    # and near brighter structure to contribute to the cavity-clutter test.
    mean_live, mean_edge, interface, weak_patch, lumen_gate, wall_context = take(6)
    pool(9, "temporal", 0, [(mean_live, live_gate), (mean_edge, edge_gate)])
    offset, ramp, mag, linear = mlp(9)
    offset(interface, 0.32)
    linear(interface, mix((wall_gate, 0.175), (dark_gate, 0.175)))
    mag(interface, mix((wall_gate, 1.0), (dark_gate, -1.0)), -0.175, 24.0)
    ramp(interface, mix((separation, 1.0), (edge_gate, 1.0), (live_gate, 0.45),
                        (wall_gate, 0.38), (dark_gate, 0.38)), 1.25, 2.80, 0.65)
    ramp(weak_patch, mix((mean_live, -0.72), (mean_edge, -0.28)), -0.60, -0.18)
    ramp(lumen_gate, mix((dark, 1.0), (black, -0.58), (wall, -0.72),
                         (nd, 0.27), (separation, 0.20)), 0.60, 0.98)
    ramp(wall_context, mix((wall_gate, 0.42), (separation, 0.35),
                           (edge_gate, 0.23)), 0.17, 0.70)

    # Block 10: pool resolution preferentially near plausible walls.
    # The original structure penalties still cover clips with no usable walls.
    i_core, i_mid, i_deep, dead_far, weak_depth, soft_edges = take(6)
    rsharp, rspread, cavity_clutter = take(3)
    regional(10, 0, "core", [(i_core, interface)])
    regional(10, 1, "mid", [(i_mid, interface)])
    regional(10, 2, "inner_deep", [(i_deep, interface), (dead_far, weak_patch)])
    pool(10, "spatial", 3, [(rsharp, resolved), (rspread, spread)],
         mix((region["core"], 1.0), (wall_context, 2.15)))
    offset, ramp, mag, linear = mlp(10)
    ramp(weak_depth, dead_far, 0.32, 0.72, 0.32)
    ramp(weak_depth, mix((mact, 1.0), (dact, -1.45)), 0.14, 0.49, 0.35)
    ramp(weak_depth, mix((mstruct, 1.0), (dstruct, -1.65)), 0.010, 0.038, 0.33)
    ramp(soft_edges, mix((cstruct, 0.34), (csharp, -1.0)), 0.003, 0.018)
    # Smooth min(lumen_gate, lumen_texture): neither cue alone is enough.
    linear(cavity_clutter, mix((lumen_gate, 0.5), (lumen_texture, 0.5)))
    mag(cavity_clutter, mix((lumen_gate, 1.0), (lumen_texture, -1.0)), -0.5, 40.0)

    # Block 11: integrate resolution over time and clutter over the inner sector.
    vis_avg, vis_low, depth_avg, anatomy, penetration = take(5)
    resolved_avg, clutter_area, resolution, clutter_loss = take(4)
    visibility = mix((i_core, 0.65), (i_mid, 0.25), (i_deep, 0.10))
    pool(11, "temporal", 0, [
        (vis_avg, visibility), (depth_avg, weak_depth),
        (resolved_avg, mix((rsharp, 1.0), (rspread, -0.65))),
    ])
    pool(11, "temporal", 1, [(vis_low, visibility)], mix((visibility, -4.0)))
    regional(11, 0, "inner", [(clutter_area, cavity_clutter)])
    offset, ramp, mag, linear = mlp(11)
    offset(anatomy, -0.48)
    ramp(anatomy, mix((vis_avg, 0.78), (vis_low, 0.22)), 0.46, 0.89)
    ramp(penetration, depth_avg, 0.29, 0.72)
    offset(resolution, -0.38)
    ramp(resolution, resolved_avg, 0.055, 0.44)
    ramp(clutter_loss, clutter_area, 0.035, 0.17)

    # Symmetric rows yield equal norms and opposite logits.
    score = mix(
        (support, 0.95), (loss, -1.27), (bright, -1.75), (flat, -1.25),
        (blur, -0.96), (artifacts, -1.65), (freeze, -0.66), (unstable, -0.26),
        (flicker_loss, -0.37), (deficit, -0.60), (wall_support, 0.13),
        (shadow_loss, -0.42), (incoherent, -0.20), (tail_gap, -0.64),
        (anatomy, 0.42), (penetration, -0.20), (soft_edges, -0.12),
        (resolution, 0.28), (clutter_loss, -0.22),
    )
    w = sd["heads.quality.weight"]
    row(w, 0, score, 0.5)   # good
    row(w, 1, score, -0.5)  # bad
    sd["heads.quality.bias"][:] = (0.115, -0.115)
    assert sum(a.size for a in sd.values()) == 28_552_322
    return sd
```

</details>

## Round 4

<details><summary>Prompt</summary>

Results of round 3 (you have 2 more revision(s) after this one).

We ran the network from your last reply on 160 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `quality`: balanced accuracy 0.625 (chance 0.500), accuracy 0.625
AUROC of your `bad` probability: 0.657 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.650                          84
bad              0.600                          76
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      52            28
bad                       32            48

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Construct deterministic, untrained weights for B-mode image-quality assessment."""
    # Round 3 brought the class recalls closer without improving ranking.
    # Keep its operating bias and add a bounded cue for dark, nonblack
    # regions bordered by visible tissue. Unlike local edge energy, this
    # cue measures contrast across several patches and accepts either axis.
    D, FF, DH = 384, 1536, 64
    sd = {
        "pos_spatial": np.zeros((196, D), dtype=np.float32),
        "pos_temporal": np.zeros((16, D), dtype=np.float32),
    }

    def affine(name, n_out, n_in):
        sd[name + ".weight"] = np.zeros((n_out, n_in), dtype=np.float32)
        sd[name + ".bias"] = np.zeros(n_out, dtype=np.float32)

    affine("patch_embed", D, 256)
    for b in range(12):
        for axis in ("temporal", "spatial"):
            p = f"blocks.{b}.attn_{axis}"
            affine(p + ".qkv", 3 * D, D)
            affine(p + ".proj", D, D)
        affine(f"blocks.{b}.fc1", FF, D)
        affine(f"blocks.{b}.fc2", D, FF)
    affine("heads.quality", 2, D)

    channel = 0

    def take(n):
        nonlocal channel
        first = channel
        channel += n
        assert channel <= D
        return list(range(first, channel))

    def mix(*terms):
        out = {}
        for a, gain in terms:
            items = ((a, 1.0),) if isinstance(a, int) else a.items()
            for j, v in items:
                out[j] = out.get(j, 0.0) + gain * v
        return out

    def avg(xs):
        return mix(*((a, 1.0 / len(xs)) for a in xs))

    def row(w, i, a, gain=1.0):
        items = ((a, 1.0),) if isinstance(a, int) else a.items()
        for j, v in items:
            w[i, j] = gain * v

    def mlp(b):
        p = f"blocks.{b}"
        w1, b1 = sd[p + ".fc1.weight"], sd[p + ".fc1.bias"]
        w2, b2 = sd[p + ".fc2.weight"], sd[p + ".fc2.bias"]
        n = 0

        def unit(dst, a, scale, bias, weight):
            nonlocal n
            assert n < FF
            row(w1, n, a, scale)
            b1[n] = bias
            w2[dst, n] = weight
            n += 1

        def offset(dst, value):
            b2[dst] += value

        def ramp(dst, a, lo, hi, weight=1.0):
            # GELU hinge difference: approximately weight * clip((a-lo)/(hi-lo), 0, 1).
            s = 8.0 / (hi - lo)
            unit(dst, a, s, -s * lo, weight / 8.0)
            unit(dst, a, s, -s * hi, -weight / 8.0)

        def magnitude(dst, a, weight=1.0, sharpness=90.0):
            unit(dst, a, sharpness, 0.0, weight / sharpness)
            unit(dst, a, -sharpness, 0.0, weight / sharpness)

        def linear(dst, a, weight=1.0):
            unit(dst, a, 1.0, 0.0, weight)
            unit(dst, a, -1.0, 0.0, -weight)

        return offset, ramp, magnitude, linear

    def attention(b, axis, h):
        p = f"blocks.{b}.attn_{axis}"
        w, bias = sd[p + ".qkv.weight"], sd[p + ".qkv.bias"]
        proj = sd[p + ".proj.weight"]

        def put(part, slot, a=None, constant=0.0):
            i = part * D + h * DH + slot
            if a is not None:
                row(w, i, a)
            bias[i] = constant

        def values(pairs):
            for slot, (dst, a) in enumerate(pairs):
                assert slot < DH
                put(2, slot, a)
                proj[dst, h * DH + slot] = 1.0

        return put, values

    # Within-patch luminance, oriented wall filters at two scales,
    # bright-ring/dark-center contrast, bandpass detail and fine texture.
    mu, = take(1)
    tile = take(16)
    orient = [take(9) for _ in range(4)]
    tight = [take(5) for _ in range(4)]
    annulus = take(5)
    band = take(9)
    haar = [take(32) for _ in range(3)]
    micro = take(32)

    Y, X = np.mgrid[0:16, 0:16]
    pe = sd["patch_embed.weight"]

    def filt(dst, a):
        pe[dst] = a.reshape(-1)

    def normalized(a):
        return a / a.sum()

    def balanced(a):
        return normalized(np.maximum(a, 0.0)) - normalized(np.maximum(-a, 0.0))

    pe[mu] = 1.0 / 256.0
    for i in range(4):
        for j in range(4):
            pe[tile[4 * i + j]].reshape(16, 16)[
                4 * i:4 * i + 4, 4 * j:4 * j + 4
            ] = 1.0 / 16.0

    u = 1.0 / np.sqrt(2.0)
    dirs = ((1.0, 0.0), (0.0, 1.0), (u, u), (u, -u))
    sites = [(y, x) for y in (3.5, 7.5, 11.5) for x in (3.5, 7.5, 11.5)]
    matched_sites = (1, 3, 4, 5, 7)
    for k, (y, x) in enumerate(sites):
        dx, dy = X - x, Y - y
        r2 = dx * dx + dy * dy
        envelope = np.exp(-r2 / (2.0 * 2.6**2))
        for d, (vx, vy) in enumerate(dirs):
            normal = vx * dx + vy * dy
            filt(orient[d][k], balanced(normal * envelope))
            if k in matched_sites:
                tangent = -vy * dx + vx * dy
                env = np.exp(-0.5 * ((normal / 1.25)**2 + (tangent / 2.6)**2))
                filt(tight[d][matched_sites.index(k)], balanced(normal * env))
        center = normalized(np.exp(-r2 / (2.0 * 0.95**2)))
        surround = normalized(np.exp(-r2 / (2.0 * 2.15**2)))
        filt(band[k], balanced(center - surround))

    for dst, (y, x) in zip(
        annulus, ((7.5, 7.5), (4.5, 4.5), (4.5, 10.5), (10.5, 4.5), (10.5, 10.5))
    ):
        r = np.sqrt((X - x)**2 + (Y - y)**2)
        ring = normalized(np.exp(-0.5 * ((r - 3.7) / 0.9)**2))
        center = normalized(np.exp(-0.5 * (r / 1.55)**2))
        filt(dst, balanced(ring - center))  # Bright tissue around a dark center is positive.

    masks = 0.5 * np.array(
        [[[1, -1], [1, -1]], [[1, 1], [-1, -1]], [[1, -1], [-1, 1]]],
        dtype=np.float32,
    )
    cells = [(i, j) for i in range(8) for j in range(8) if (i + j) % 2 == 0]
    for k, (i, j) in enumerate(cells):
        ys, xs = slice(2 * i, 2 * i + 2), slice(2 * j, 2 * j + 2)
        pe[micro[k]].reshape(16, 16)[ys, xs] = 0.25
        for h in range(3):
            pe[haar[h][k]].reshape(16, 16)[ys, xs] = masks[h]

    sx, sy, sr2, sy2, beam, beam2 = take(6)
    names = ("core", "left", "right", "mid", "deep", "outer", "inner", "inner_deep")
    region = dict(zip(names, take(len(names))))
    ti, ti2, tprev, tnext = take(4)
    rr, cc = np.mgrid[0:14, 0:14]
    x, y = cc.ravel() - 6.5, rr.ravel() - 6.5
    depth = rr.ravel()
    angle_proxy = x / (depth + 3.0)

    def sigmoid(z):
        return 1.0 / (1.0 + np.exp(-z))

    core = (
        np.exp(-0.5 * (x / (1.2 + 0.28 * (depth + 0.5)))**2)
        * sigmoid((depth - 1.25) / 0.92)
        * sigmoid((12.55 - depth) / 0.80)
    )
    inner = core * np.exp(-0.5 * (angle_proxy / 0.34)**2) * sigmoid((depth - 2.2) / 0.80)
    deep_prior = np.exp(-0.5 * ((depth - 10.2) / 1.9)**2)
    priors = (
        core,
        core * sigmoid(-x / 1.05),
        core * sigmoid(x / 1.05),
        core * np.exp(-0.5 * ((depth - 6.4) / 2.15)**2),
        core * deep_prior,
        sigmoid((np.abs(x) - (1.25 + 0.55 * depth)) / 0.62)
        * sigmoid((11.4 - depth) / 1.05) * sigmoid((depth - 0.3) / 0.85),
        inner,
        inner * deep_prior,
    )
    ps = sd["pos_spatial"]
    ps[:, sx], ps[:, sy], ps[:, sr2], ps[:, sy2] = x, y, x*x + y*y, y*y
    ps[:, beam], ps[:, beam2] = angle_proxy, angle_proxy**2
    for name, w in zip(names, priors):
        ps[:, region[name]] = np.log(np.maximum(w, 1e-6))

    t = np.arange(16, dtype=np.float32) - 7.5
    pt = sd["pos_temporal"]
    pt[:, ti], pt[:, ti2] = t, t*t
    pt[:, tprev], pt[:, tnext] = np.maximum(t - 1.0, -7.5), np.minimum(t + 1.0, 7.5)

    def pool(b, axis, h, pairs, key=None):
        put, values = attention(b, axis, h)
        if key is not None:
            put(0, 0, constant=8.0)
            put(1, 0, key)
        values(pairs)

    def regional(b, h, name, pairs):
        pool(b, "spatial", h, pairs, region[name])

    def local(b, h, alpha, dx, dy, pairs, key_preference=None):
        # Gaussian attention centered on a displaced query position.
        put, values = attention(b, "spatial", h)
        put(0, 0, mix((sx, 16.0 * alpha)), 16.0 * alpha * dx)
        put(0, 1, mix((sy, 16.0 * alpha)), 16.0 * alpha * dy)
        put(0, 2, constant=-8.0 * alpha)
        put(1, 0, sx)
        put(1, 1, sy)
        put(1, 2, sr2)
        if key_preference is not None:
            put(0, 3, constant=8.0)
            put(1, 3, key_preference)
        values(pairs)

    # Block 0: patch appearance and agreement of neighboring signed edges.
    activity, dark, wall, clip, black, intra, fine, diag, arc, cavity, mid_detail = take(11)
    oe = take(4)
    coherence, tight_energy, wide_energy = take(3)
    offset, ramp, mag, linear = mlp(0)
    offset(black, 1.0)
    for a in tile:
        ramp(activity, a, 0.018, 0.078, 1.0 / 16.0)
        ramp(dark, a, 0.016, 0.052, 1.0 / 16.0)
        ramp(dark, a, 0.150, 0.240, -1.0 / 16.0)
        ramp(wall, a, 0.200, 0.400, 1.0 / 16.0)
        ramp(black, a, 0.007, 0.028, -1.0 / 16.0)
        mag(intra, mix((a, 1.0), (mu, -1.0)), 1.0 / 16.0)
    for a in micro:
        ramp(clip, a, 0.88, 0.98, 1.0 / 32.0)

    tangents = ((1, 0), (0, 1), (1, -1), (1, 1))
    for dst, group, narrow, (dr, dc) in zip(oe, orient, tight, tangents):
        for a in group:
            mag(dst, a, 1.0 / 9.0)
        for k, a in zip(matched_sites, narrow):
            mag(tight_energy, a, 1.0 / 20.0)
            mag(wide_energy, group[k], 1.0 / 20.0)
        pairs = [
            (group[3*i + j], group[3*(i + dr) + j + dc])
            for i in range(3) for j in range(3)
            if 0 <= i + dr < 3 and 0 <= j + dc < 3
        ]
        for a, b in pairs:
            g = 0.25 / len(pairs)
            mag(coherence, mix((a, 0.5), (b, 0.5)), g)
            mag(coherence, mix((a, 0.5), (b, -0.5)), -g)

    for a in annulus:
        mag(arc, a, 1.0 / 5.0)
        ramp(cavity, a, 0.028, 0.130, 1.0 / 5.0)
    for a in band:
        mag(mid_detail, a, 1.0 / 9.0)
    for h, group in enumerate(haar):
        for a in group:
            mag(fine, a, 1.0 / 96.0)
            if h == 2:
                mag(diag, a, 1.0 / 32.0)

    # Block 1: local temporal departures from the clip mean and nearby frames.
    quad = [
        avg([tile[4 * (2*i + di) + 2*j + dj] for di in range(2) for dj in range(2)])
        for i in range(2) for j in range(2)
    ]
    tq, pq, nq, to = take(4), take(4), take(4), take(4)
    orient_center = [group[4] for group in orient]
    common, = take(1)
    motion, rawmotion, rough, flicker, edgemotion = take(5)
    pool(1, "temporal", 0, list(zip(tq, quad)) + list(zip(to, orient_center)))
    for h, dst, target in ((1, pq, tprev), (2, nq, tnext)):
        put, values = attention(1, "temporal", h)
        alpha = 9.0
        put(0, 0, mix((target, 16.0 * alpha)))
        put(0, 1, constant=-8.0 * alpha)
        put(1, 0, ti)
        put(1, 1, ti2)
        values(zip(dst, quad))
    regional(1, 0, "core", [(common, mix((mu, 1.0), (avg(tq), -1.0)))])
    offset, ramp, mag, linear = mlp(1)
    for a, m, p, n in zip(quad, tq, pq, nq):
        dev = mix((a, 1.0), (m, -1.0))
        mag(rawmotion, dev, 0.25)
        mag(motion, mix((dev, 1.0), (common, -0.8)), 0.25)
        mag(rough, mix((a, 1.0), (p, -0.5), (n, -0.5)), 0.25)
    for a, m in zip(orient_center, to):
        mag(edgemotion, mix((a, 1.0), (m, -1.0)), 0.25)
    mag(flicker, common)

    # Block 2: local structure, resolution and artifact candidates.
    left, right, up, down = take(4)
    grain, hole, anis, structure, sharp, shadow_l, shadow_r = take(7)
    resolved, spread, lumen_texture = take(3)
    for h, (dst, dx, dy) in enumerate(
        ((left, -1, 0), (right, 1, 0), (up, 0, -1), (down, 0, 1))
    ):
        local(2, h, 8.0, dx, dy, [(dst, mu)])

    offset, ramp, mag, linear = mlp(2)
    coarse = avg(oe)
    ramp(grain, mix((fine, 0.60), (diag, 0.40), (coarse, -0.70)), 0.024, 0.079)
    ramp(hole, mix((avg([left, right, up, down]), 1.0), (mu, -6.5)), 0.055, 0.175)
    mag(anis, mix((oe[0], 1.0), (oe[1], -1.0)), 0.5)
    mag(anis, mix((oe[2], 1.0), (oe[3], -1.0)), 0.5)
    linear(structure, mix((coarse, 0.50), (intra, 0.22), (arc, 0.10)))
    mag(structure, mix((left, 1.0), (right, -1.0)), 0.09)
    mag(structure, mix((up, 1.0), (down, -1.0)), 0.09)
    linear(sharp, mix((mid_detail, 1.0), (diag, -0.20)))
    ramp(shadow_l, mix((left, 1.0), (mu, -6.0)), 0.042, 0.158)
    ramp(shadow_r, mix((right, 1.0), (mu, -6.0)), 0.042, 0.158)
    ramp(resolved, mix((tight_energy, 1.0), (wide_energy, -0.61), (diag, -0.17)),
         0.0015, 0.025)
    ramp(spread, mix((wide_energy, 0.72), (tight_energy, -1.0)), 0.002, 0.021)
    ramp(lumen_texture, mix((fine, 1.0), (diag, 0.35), (coarse, -0.70)), 0.009, 0.042)

    # Block 3: regional frame summaries, plus gross loss and clipping.
    core_src = (
        mu, activity, dark, wall, clip, black, structure, grain, hole, anis,
        cavity, sharp, motion, rawmotion, rough, flicker, edgemotion,
    )
    core_dst = take(len(core_src))
    (cmu, cact, cdark, cwall, cclip, cblack, cstruct, cgrain, chole, canis,
     ccavity, csharp, cmotion, craw, crough, cflicker, cedgemotion) = core_dst
    lact, lmu, ract, rmu = take(4)
    mact, mstruct, ccoh, dact, dstruct, oact = take(6)
    regional(3, 0, "core", zip(core_dst, core_src))
    regional(3, 1, "left", [(lact, activity), (lmu, mu)])
    regional(3, 2, "right", [(ract, activity), (rmu, mu)])
    regional(3, 3, "mid", [(mact, activity), (mstruct, structure), (ccoh, coherence)])
    regional(3, 4, "deep", [(dact, activity), (dstruct, structure)])
    regional(3, 5, "outer", [(oact, activity)])

    loss, bright, flat, blur, artifacts, support, wall_support, shadow_seed = take(8)
    offset, ramp, mag, linear = mlp(3)
    offset(loss, 0.69)
    ramp(loss, cact, 0.34, 0.68, -0.49)
    ramp(loss, mact, 0.32, 0.65, -0.08)
    ramp(loss, dact, 0.25, 0.57, -0.12)
    ramp(loss, cblack, 0.27, 0.58, 0.11)
    ramp(loss, chole, 0.013, 0.085, 0.12)
    for sign in (-1.0, 1.0):
        ramp(loss, mix((lact, sign), (ract, -sign)), 0.24, 0.57, 0.05)
        ramp(loss, mix((lmu, sign), (rmu, -sign)), 0.095, 0.23, 0.03)

    ramp(bright, cclip, 0.006, 0.110, 0.56)
    ramp(bright, cmu, 0.32, 0.56, 0.25)
    ramp(bright, cwall, 0.46, 0.80, 0.19)
    offset(flat, 1.0)
    ramp(flat, cstruct, 0.014, 0.040, -0.72)
    ramp(flat, mstruct, 0.010, 0.035, -0.14)
    ramp(flat, dstruct, 0.010, 0.032, -0.14)
    offset(blur, 1.0)
    ramp(blur, csharp, 0.007, 0.026, -0.65)
    ramp(blur, canis, 0.004, 0.021, -0.35)
    ramp(artifacts, cgrain, 0.045, 0.34, 0.78)
    ramp(artifacts, mix((oact, 1.0), (cact, -0.80)), 0.10, 0.42, 0.22)
    ramp(support, cdark, 0.14, 0.37, 0.24)
    ramp(support, cwall, 0.055, 0.21, 0.23)
    ramp(support, ccavity, 0.08, 0.31, 0.15)
    ramp(support, cact, 0.52, 0.78, 0.20)
    ramp(support, cstruct, 0.025, 0.055, 0.18)
    ramp(wall_support, ccoh, 0.005, 0.022)
    ramp(shadow_seed, mix((shadow_l, 1.0), (shadow_r, 1.0)), 1.07, 1.80)

    # Block 4: freeze and flicker checks without assuming a heart rate.
    amotion, araw, arough, aflicker, aedge = take(5)
    freeze, unstable, flicker_loss, deficit = take(4)
    pool(4, "temporal", 0, [
        (amotion, cmotion), (araw, craw), (arough, crough),
        (aflicker, cflicker), (aedge, cedgemotion),
    ])
    offset, ramp, mag, linear = mlp(4)
    offset(freeze, 1.0)
    ramp(freeze, mix((amotion, 0.80), (aedge, 0.20)), 0.003, 0.017, -1.0)
    ramp(unstable, mix((arough, 1.0), (amotion, -0.82)), 0.014, 0.061)
    ramp(flicker_loss, mix((aflicker, 1.0), (araw, -0.25)), 0.012, 0.059)
    ramp(deficit, mix((loss, 0.36), (bright, 0.33), (flat, 0.22), (artifacts, 0.09)),
         0.36, 0.62)

    # Blocks 5–6: beam-like dropout should persist across depth and time.
    persistent, proximal, distal, stripe = take(4)
    pool(5, "temporal", 0, [(persistent, shadow_seed)])
    for h, (dst, dy) in enumerate(((proximal, -1.5), (distal, 1.5))):
        put, values = attention(5, "spatial", h)
        a, b = 115.0, 3.2
        put(0, 0, mix((beam, 16.0 * a)))
        put(0, 1, constant=-8.0 * a)
        put(0, 2, mix((sy, 16.0 * b)), 16.0 * b * dy)
        put(0, 3, constant=-8.0 * b)
        put(1, 0, beam)
        put(1, 1, beam2)
        put(1, 2, sy)
        put(1, 3, sy2)
        values([(dst, persistent)])
    offset, ramp, mag, linear = mlp(5)
    ramp(stripe, mix((persistent, 0.44), (proximal, 0.28), (distal, 0.28)), 0.43, 0.77)

    stripe_area, shadow_loss, incoherent = take(3)
    regional(6, 0, "inner", [(stripe_area, stripe)])
    offset, ramp, mag, linear = mlp(6)
    ramp(shadow_loss, stripe_area, 0.008, 0.075)
    ramp(incoherent, mix((cgrain, 0.65), (ccoh, -7.0)), 0.05, 0.25)

    # Block 7: defects in worse frames relative to the clip's own mean.
    tail, baseline, tail_gap = take(3)
    frame_defect = mix((loss, 0.95), (bright, 1.10), (flat, 0.75),
                       (blur, 0.50), (artifacts, 0.80))
    pool(7, "temporal", 0, [(tail, frame_defect)], mix((frame_defect, 4.8)))
    pool(7, "temporal", 1, [(baseline, frame_defect)])
    offset, ramp, mag, linear = mlp(7)
    linear(tail_gap, mix((tail, 1.0), (baseline, -1.0)))

    # Block 8: dark and bright references from the same neighborhood.
    hi_mu, lo_mu, nw, nd, nc, nf, na = take(7)
    interior = (region["core"], 0.35)
    local(8, 0, 0.58, 0, 0, [(hi_mu, mu)], mix((mu, 13.0), interior))
    local(8, 1, 0.58, 0, 0, [(lo_mu, mu)], mix((mu, -13.0), interior))
    local(8, 2, 0.78, 0, 0,
          [(nw, wall), (nd, dark), (nc, coherence), (nf, fine), (na, activity)],
          mix(interior))
    separation, wall_gate, dark_gate, edge_gate, live_gate = take(5)
    offset, ramp, mag, linear = mlp(8)
    ramp(separation, mix((hi_mu, 1.0), (lo_mu, -1.0)), 0.026, 0.145)
    ramp(wall_gate, nw, 0.045, 0.225)
    ramp(dark_gate, nd, 0.095, 0.355)
    ramp(edge_gate, mix((nc, 1.0), (nf, -0.13)), 0.003, 0.020)
    ramp(live_gate, na, 0.32, 0.68)

    # Block 9: resolve co-located evidence and measure tissue on opposite sides.
    mean_live, mean_edge, interface, weak_patch, lumen_gate, wall_context = take(6)
    flank_l, flank_r, flank_u, flank_d, lateral, axial = take(6)
    pool(9, "temporal", 0, [(mean_live, live_gate), (mean_edge, edge_gate)])
    tissue = mix((mu, 0.70), (wall, 0.16), (coherence, 0.65))
    for h, (dst, dx, dy) in enumerate((
        (flank_l, -1.5, 0.0), (flank_r, 1.5, 0.0),
        (flank_u, 0.0, -1.5), (flank_d, 0.0, 1.5),
    )):
        local(9, h, 0.90, dx, dy, [(dst, tissue)], mix(interior))

    offset, ramp, mag, linear = mlp(9)
    offset(interface, 0.32)
    linear(interface, mix((wall_gate, 0.175), (dark_gate, 0.175)))
    mag(interface, mix((wall_gate, 1.0), (dark_gate, -1.0)), -0.175, 24.0)
    ramp(interface, mix((separation, 1.0), (edge_gate, 1.0), (live_gate, 0.45),
                        (wall_gate, 0.38), (dark_gate, 0.38)), 1.25, 2.80, 0.65)
    ramp(weak_patch, mix((mean_live, -0.72), (mean_edge, -0.28)), -0.60, -0.18)
    ramp(lumen_gate, mix((dark, 1.0), (black, -0.58), (wall, -0.72),
                         (nd, 0.27), (separation, 0.20)), 0.60, 0.98)
    ramp(wall_context, mix((wall_gate, 0.42), (separation, 0.35),
                           (edge_gate, 0.23)), 0.17, 0.70)
    for dst, a, b in ((lateral, flank_l, flank_r), (axial, flank_u, flank_d)):
        # Between the mean and the minimum: one bright flank is not sufficient.
        linear(dst, mix((a, 0.50), (b, 0.50)))
        mag(dst, mix((a, 1.0), (b, -1.0)), -0.38, 36.0)

    # Block 10: combine penetration, resolution, and chamber-scale contrast.
    i_core, i_mid, i_deep, dead_far, weak_depth, soft_edges = take(6)
    rsharp, rspread, cavity_clutter = take(3)
    enclosed, = take(1)
    regional(10, 0, "core", [(i_core, interface)])
    regional(10, 1, "mid", [(i_mid, interface)])
    regional(10, 2, "inner_deep", [(i_deep, interface), (dead_far, weak_patch)])
    pool(10, "spatial", 3, [(rsharp, resolved), (rspread, spread)],
         mix((region["core"], 1.0), (wall_context, 2.15)))
    offset, ramp, mag, linear = mlp(10)
    ramp(weak_depth, dead_far, 0.32, 0.72, 0.32)
    ramp(weak_depth, mix((mact, 1.0), (dact, -1.45)), 0.14, 0.49, 0.35)
    ramp(weak_depth, mix((mstruct, 1.0), (dstruct, -1.65)), 0.010, 0.038, 0.33)
    ramp(soft_edges, mix((cstruct, 0.34), (csharp, -1.0)), 0.003, 0.018)
    linear(cavity_clutter, mix((lumen_gate, 0.50), (lumen_texture, 0.50)))
    mag(cavity_clutter, mix((lumen_gate, 1.0), (lumen_texture, -1.0)), -0.50, 40.0)
    for side in (lateral, axial):
        # Reward a dark, live center only when its flanks are brighter.
        # The black-pixel term rejects empty borders and deep shadows.
        ramp(enclosed, mix((side, 1.0), (mu, -0.90), (lumen_gate, 0.085),
                           (dark, 0.030), (black, -0.090), (lumen_texture, -0.025)),
             0.090, 0.225, 0.50)

    # Block 11: summarize average and low-visibility frames, then pool
    # chamber-scale contrast with an interior prior rather than a fixed view.
    vis_avg, vis_low, depth_avg, anatomy, penetration = take(5)
    resolved_avg, clutter_area, resolution, clutter_loss = take(4)
    enclosed_area, chamber_support = take(2)
    visibility = mix((i_core, 0.65), (i_mid, 0.25), (i_deep, 0.10))
    pool(11, "temporal", 0, [
        (vis_avg, visibility), (depth_avg, weak_depth),
        (resolved_avg, mix((rsharp, 1.0), (rspread, -0.65))),
    ])
    pool(11, "temporal", 1, [(vis_low, visibility)], mix((visibility, -4.0)))
    regional(11, 0, "inner", [(clutter_area, cavity_clutter)])
    regional(11, 1, "core", [(enclosed_area, enclosed)])
    offset, ramp, mag, linear = mlp(11)
    offset(anatomy, -0.48)
    ramp(anatomy, mix((vis_avg, 0.78), (vis_low, 0.22)), 0.46, 0.89)
    ramp(penetration, depth_avg, 0.29, 0.72)
    offset(resolution, -0.38)
    ramp(resolution, resolved_avg, 0.055, 0.44)
    ramp(clutter_loss, clutter_area, 0.035, 0.17)
    offset(chamber_support, -0.30)
    ramp(chamber_support, enclosed_area, 0.025, 0.16)

    # Equal-norm, opposite readout rows. Downweight fine-scale resolution
    # slightly so the new contrast cue does not simply add another edge vote.
    score = mix(
        (support, 0.95), (loss, -1.27), (bright, -1.75), (flat, -1.25),
        (blur, -0.96), (artifacts, -1.65), (freeze, -0.66), (unstable, -0.26),
        (flicker_loss, -0.37), (deficit, -0.60), (wall_support, 0.13),
        (shadow_loss, -0.42), (incoherent, -0.20), (tail_gap, -0.64),
        (anatomy, 0.42), (penetration, -0.20), (soft_edges, -0.12),
        (resolution, 0.21), (clutter_loss, -0.22), (chamber_support, 0.32),
    )
    w = sd["heads.quality.weight"]
    row(w, 0, score, 0.5)   # 0 = good
    row(w, 1, score, -0.5)  # 1 = bad
    sd["heads.quality.bias"][:] = (0.115, -0.115)
    assert channel == D
    assert sum(a.size for a in sd.values()) == 28_552_322
    return sd
```


<details><summary>Prompt (resent after an error, attempt 2)</summary>

Your code could not be run:

ValueError: builder failed inside sandbox:
Traceback (most recent call last):
  File "<string>", line 546, in <module>
    res = fn()
  File "<string>", line 507, in build_weights
    enclosed_area, chamber_support = take(2)
                                     ~~~~^^^
  File "<string>", line 37, in take
    assert channel <= D
           ^^^^^^^^^^^^
AssertionError


Reply with the corrected complete code in a single ```python``` block.


</details>

#### Reply (resent after an error, attempt 2)

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Construct deterministic, untrained weights for B-mode quality assessment."""
    # Store left-minus-right activity and luminance directly in two channels
    # rather than storing four regional means. This preserves the asymmetry
    # tests and leaves exactly enough room for the final two features.
    D, FF, DH = 384, 1536, 64
    sd = {
        "pos_spatial": np.zeros((196, D), dtype=np.float32),
        "pos_temporal": np.zeros((16, D), dtype=np.float32),
    }

    def affine(name, n_out, n_in):
        sd[name + ".weight"] = np.zeros((n_out, n_in), dtype=np.float32)
        sd[name + ".bias"] = np.zeros(n_out, dtype=np.float32)

    affine("patch_embed", D, 256)
    for b in range(12):
        for axis in ("temporal", "spatial"):
            p = f"blocks.{b}.attn_{axis}"
            affine(p + ".qkv", 3 * D, D)
            affine(p + ".proj", D, D)
        affine(f"blocks.{b}.fc1", FF, D)
        affine(f"blocks.{b}.fc2", D, FF)
    affine("heads.quality", 2, D)

    channel = 0

    def take(n):
        nonlocal channel
        first = channel
        channel += n
        assert channel <= D
        return list(range(first, channel))

    def mix(*terms):
        out = {}
        for a, gain in terms:
            items = ((a, 1.0),) if isinstance(a, int) else a.items()
            for j, v in items:
                out[j] = out.get(j, 0.0) + gain * v
        return out

    def avg(xs):
        return mix(*((a, 1.0 / len(xs)) for a in xs))

    def row(w, i, a, gain=1.0):
        items = ((a, 1.0),) if isinstance(a, int) else a.items()
        for j, v in items:
            w[i, j] = gain * v

    def mlp(b):
        p = f"blocks.{b}"
        w1, b1 = sd[p + ".fc1.weight"], sd[p + ".fc1.bias"]
        w2, b2 = sd[p + ".fc2.weight"], sd[p + ".fc2.bias"]
        n = 0

        def unit(dst, a, scale, bias, weight):
            nonlocal n
            assert n < FF
            row(w1, n, a, scale)
            b1[n] = bias
            w2[dst, n] = weight
            n += 1

        def offset(dst, value):
            b2[dst] += value

        def ramp(dst, a, lo, hi, weight=1.0):
            # Smooth approximation to weight * clip((a - lo) / (hi - lo), 0, 1).
            s = 8.0 / (hi - lo)
            unit(dst, a, s, -s * lo, weight / 8.0)
            unit(dst, a, s, -s * hi, -weight / 8.0)

        def magnitude(dst, a, weight=1.0, sharpness=90.0):
            unit(dst, a, sharpness, 0.0, weight / sharpness)
            unit(dst, a, -sharpness, 0.0, weight / sharpness)

        def linear(dst, a, weight=1.0):
            unit(dst, a, 1.0, 0.0, weight)
            unit(dst, a, -1.0, 0.0, -weight)

        return offset, ramp, magnitude, linear

    def attention(b, axis, h):
        p = f"blocks.{b}.attn_{axis}"
        w, bias = sd[p + ".qkv.weight"], sd[p + ".qkv.bias"]
        proj = sd[p + ".proj.weight"]

        def put(part, slot, a=None, constant=0.0):
            i = part * D + h * DH + slot
            if a is not None:
                row(w, i, a)
            bias[i] = constant

        def values(pairs):
            for slot, (dst, a) in enumerate(pairs):
                assert slot < DH
                put(2, slot, a)
                proj[dst, h * DH + slot] = 1.0

        return put, values

    # Patch bank: luminance, two scales of oriented wall gradients,
    # bright-ring/dark-center filters, bandpass detail, and fine texture.
    mu, = take(1)
    tile = take(16)
    orient = [take(9) for _ in range(4)]
    tight = [take(5) for _ in range(4)]
    annulus = take(5)
    band = take(9)
    haar = [take(32) for _ in range(3)]
    micro = take(32)

    Y, X = np.mgrid[0:16, 0:16]
    pe = sd["patch_embed.weight"]

    def filt(dst, a):
        pe[dst] = a.reshape(-1)

    def normalized(a):
        return a / a.sum()

    def balanced(a):
        return normalized(np.maximum(a, 0.0)) - normalized(np.maximum(-a, 0.0))

    pe[mu] = 1.0 / 256.0
    for i in range(4):
        for j in range(4):
            pe[tile[4 * i + j]].reshape(16, 16)[
                4 * i:4 * i + 4, 4 * j:4 * j + 4
            ] = 1.0 / 16.0

    u = 1.0 / np.sqrt(2.0)
    dirs = ((1.0, 0.0), (0.0, 1.0), (u, u), (u, -u))
    sites = [(y, x) for y in (3.5, 7.5, 11.5) for x in (3.5, 7.5, 11.5)]
    matched_sites = (1, 3, 4, 5, 7)
    for k, (y, x) in enumerate(sites):
        dx, dy = X - x, Y - y
        r2 = dx * dx + dy * dy
        envelope = np.exp(-r2 / (2.0 * 2.6**2))
        for d, (vx, vy) in enumerate(dirs):
            normal = vx * dx + vy * dy
            filt(orient[d][k], balanced(normal * envelope))
            if k in matched_sites:
                tangent = -vy * dx + vx * dy
                env = np.exp(-0.5 * ((normal / 1.25)**2 + (tangent / 2.6)**2))
                filt(tight[d][matched_sites.index(k)], balanced(normal * env))
        center = normalized(np.exp(-r2 / (2.0 * 0.95**2)))
        surround = normalized(np.exp(-r2 / (2.0 * 2.15**2)))
        filt(band[k], balanced(center - surround))

    for dst, (y, x) in zip(
        annulus, ((7.5, 7.5), (4.5, 4.5), (4.5, 10.5), (10.5, 4.5), (10.5, 10.5))
    ):
        r = np.sqrt((X - x)**2 + (Y - y)**2)
        ring = normalized(np.exp(-0.5 * ((r - 3.7) / 0.9)**2))
        center = normalized(np.exp(-0.5 * (r / 1.55)**2))
        filt(dst, balanced(ring - center))

    masks = 0.5 * np.array(
        [[[1, -1], [1, -1]], [[1, 1], [-1, -1]], [[1, -1], [-1, 1]]],
        dtype=np.float32,
    )
    cells = [(i, j) for i in range(8) for j in range(8) if (i + j) % 2 == 0]
    for k, (i, j) in enumerate(cells):
        ys, xs = slice(2 * i, 2 * i + 2), slice(2 * j, 2 * j + 2)
        pe[micro[k]].reshape(16, 16)[ys, xs] = 0.25
        for h in range(3):
            pe[haar[h][k]].reshape(16, 16)[ys, xs] = masks[h]

    sx, sy, sr2, sy2, beam, beam2 = take(6)
    names = ("core", "left", "right", "mid", "deep", "outer", "inner", "inner_deep")
    region = dict(zip(names, take(len(names))))
    ti, ti2, tprev, tnext = take(4)
    rr, cc = np.mgrid[0:14, 0:14]
    x, y = cc.ravel() - 6.5, rr.ravel() - 6.5
    depth = rr.ravel()
    angle_proxy = x / (depth + 3.0)

    def sigmoid(z):
        return 1.0 / (1.0 + np.exp(-z))

    core = (
        np.exp(-0.5 * (x / (1.2 + 0.28 * (depth + 0.5)))**2)
        * sigmoid((depth - 1.25) / 0.92)
        * sigmoid((12.55 - depth) / 0.80)
    )
    inner = core * np.exp(-0.5 * (angle_proxy / 0.34)**2) * sigmoid((depth - 2.2) / 0.80)
    deep_prior = np.exp(-0.5 * ((depth - 10.2) / 1.9)**2)
    priors = (
        core,
        core * sigmoid(-x / 1.05),
        core * sigmoid(x / 1.05),
        core * np.exp(-0.5 * ((depth - 6.4) / 2.15)**2),
        core * deep_prior,
        sigmoid((np.abs(x) - (1.25 + 0.55 * depth)) / 0.62)
        * sigmoid((11.4 - depth) / 1.05) * sigmoid((depth - 0.3) / 0.85),
        inner,
        inner * deep_prior,
    )
    ps = sd["pos_spatial"]
    ps[:, sx], ps[:, sy], ps[:, sr2], ps[:, sy2] = x, y, x*x + y*y, y*y
    ps[:, beam], ps[:, beam2] = angle_proxy, angle_proxy**2
    for name, w in zip(names, priors):
        ps[:, region[name]] = np.log(np.maximum(w, 1e-6))

    t = np.arange(16, dtype=np.float32) - 7.5
    pt = sd["pos_temporal"]
    pt[:, ti], pt[:, ti2] = t, t*t
    pt[:, tprev] = np.maximum(t - 1.0, -7.5)
    pt[:, tnext] = np.minimum(t + 1.0, 7.5)

    def pool(b, axis, h, pairs, key=None):
        put, values = attention(b, axis, h)
        if key is not None:
            put(0, 0, constant=8.0)
            put(1, 0, key)
        values(pairs)

    def regional(b, h, name, pairs):
        pool(b, "spatial", h, pairs, region[name])

    def local(b, h, alpha, dx, dy, pairs, key_preference=None):
        # Gaussian attention centered on a displaced query position.
        put, values = attention(b, "spatial", h)
        put(0, 0, mix((sx, 16.0 * alpha)), 16.0 * alpha * dx)
        put(0, 1, mix((sy, 16.0 * alpha)), 16.0 * alpha * dy)
        put(0, 2, constant=-8.0 * alpha)
        put(1, 0, sx)
        put(1, 1, sy)
        put(1, 2, sr2)
        if key_preference is not None:
            put(0, 3, constant=8.0)
            put(1, 3, key_preference)
        values(pairs)

    # Block 0: patch appearance and agreement of neighboring signed edges.
    activity, dark, wall, clip, black, intra, fine, diag, arc, cavity, mid_detail = take(11)
    oe = take(4)
    coherence, tight_energy, wide_energy = take(3)
    offset, ramp, mag, linear = mlp(0)
    offset(black, 1.0)
    for a in tile:
        ramp(activity, a, 0.018, 0.078, 1.0 / 16.0)
        ramp(dark, a, 0.016, 0.052, 1.0 / 16.0)
        ramp(dark, a, 0.150, 0.240, -1.0 / 16.0)
        ramp(wall, a, 0.200, 0.400, 1.0 / 16.0)
        ramp(black, a, 0.007, 0.028, -1.0 / 16.0)
        mag(intra, mix((a, 1.0), (mu, -1.0)), 1.0 / 16.0)
    for a in micro:
        ramp(clip, a, 0.88, 0.98, 1.0 / 32.0)

    tangents = ((1, 0), (0, 1), (1, -1), (1, 1))
    for dst, group, narrow, (dr, dc) in zip(oe, orient, tight, tangents):
        for a in group:
            mag(dst, a, 1.0 / 9.0)
        for k, a in zip(matched_sites, narrow):
            mag(tight_energy, a, 1.0 / 20.0)
            mag(wide_energy, group[k], 1.0 / 20.0)
        pairs = [
            (group[3*i + j], group[3*(i + dr) + j + dc])
            for i in range(3) for j in range(3)
            if 0 <= i + dr < 3 and 0 <= j + dc < 3
        ]
        for a, b in pairs:
            g = 0.25 / len(pairs)
            mag(coherence, mix((a, 0.5), (b, 0.5)), g)
            mag(coherence, mix((a, 0.5), (b, -0.5)), -g)

    for a in annulus:
        mag(arc, a, 1.0 / 5.0)
        ramp(cavity, a, 0.028, 0.130, 1.0 / 5.0)
    for a in band:
        mag(mid_detail, a, 1.0 / 9.0)
    for h, group in enumerate(haar):
        for a in group:
            mag(fine, a, 1.0 / 96.0)
            if h == 2:
                mag(diag, a, 1.0 / 32.0)

    # Block 1: local temporal departures from the clip mean and nearby frames.
    quad = [
        avg([tile[4 * (2*i + di) + 2*j + dj] for di in range(2) for dj in range(2)])
        for i in range(2) for j in range(2)
    ]
    tq, pq, nq, to = take(4), take(4), take(4), take(4)
    orient_center = [group[4] for group in orient]
    common, = take(1)
    motion, rawmotion, rough, flicker, edgemotion = take(5)
    pool(1, "temporal", 0, list(zip(tq, quad)) + list(zip(to, orient_center)))
    for h, dst, target in ((1, pq, tprev), (2, nq, tnext)):
        put, values = attention(1, "temporal", h)
        alpha = 9.0
        put(0, 0, mix((target, 16.0 * alpha)))
        put(0, 1, constant=-8.0 * alpha)
        put(1, 0, ti)
        put(1, 1, ti2)
        values(zip(dst, quad))
    regional(1, 0, "core", [(common, mix((mu, 1.0), (avg(tq), -1.0)))])
    offset, ramp, mag, linear = mlp(1)
    for a, m, p, n in zip(quad, tq, pq, nq):
        dev = mix((a, 1.0), (m, -1.0))
        mag(rawmotion, dev, 0.25)
        mag(motion, mix((dev, 1.0), (common, -0.8)), 0.25)
        mag(rough, mix((a, 1.0), (p, -0.5), (n, -0.5)), 0.25)
    for a, m in zip(orient_center, to):
        mag(edgemotion, mix((a, 1.0), (m, -1.0)), 0.25)
    mag(flicker, common)

    # Block 2: local structure, resolution, and artifact candidates.
    left, right, up, down = take(4)
    grain, hole, anis, structure, sharp, shadow_l, shadow_r = take(7)
    resolved, spread, lumen_texture = take(3)
    for h, (dst, dx, dy) in enumerate(
        ((left, -1, 0), (right, 1, 0), (up, 0, -1), (down, 0, 1))
    ):
        local(2, h, 8.0, dx, dy, [(dst, mu)])

    offset, ramp, mag, linear = mlp(2)
    coarse = avg(oe)
    ramp(grain, mix((fine, 0.60), (diag, 0.40), (coarse, -0.70)), 0.024, 0.079)
    ramp(hole, mix((avg([left, right, up, down]), 1.0), (mu, -6.5)), 0.055, 0.175)
    mag(anis, mix((oe[0], 1.0), (oe[1], -1.0)), 0.5)
    mag(anis, mix((oe[2], 1.0), (oe[3], -1.0)), 0.5)
    linear(structure, mix((coarse, 0.50), (intra, 0.22), (arc, 0.10)))
    mag(structure, mix((left, 1.0), (right, -1.0)), 0.09)
    mag(structure, mix((up, 1.0), (down, -1.0)), 0.09)
    linear(sharp, mix((mid_detail, 1.0), (diag, -0.20)))
    ramp(shadow_l, mix((left, 1.0), (mu, -6.0)), 0.042, 0.158)
    ramp(shadow_r, mix((right, 1.0), (mu, -6.0)), 0.042, 0.158)
    ramp(resolved, mix((tight_energy, 1.0), (wide_energy, -0.61), (diag, -0.17)),
         0.0015, 0.025)
    ramp(spread, mix((wide_energy, 0.72), (tight_energy, -1.0)), 0.002, 0.021)
    ramp(lumen_texture, mix((fine, 1.0), (diag, 0.35), (coarse, -0.70)), 0.009, 0.042)

    # Block 3: regional frame summaries, plus gross loss and clipping.
    core_src = (
        mu, activity, dark, wall, clip, black, structure, grain, hole, anis,
        cavity, sharp, motion, rawmotion, rough, flicker, edgemotion,
    )
    core_dst = take(len(core_src))
    (cmu, cact, cdark, cwall, cclip, cblack, cstruct, cgrain, chole, canis,
     ccavity, csharp, cmotion, craw, crough, cflicker, cedgemotion) = core_dst
    delta_act, delta_mu = take(2)
    mact, mstruct, ccoh, dact, dstruct, oact = take(6)
    regional(3, 0, "core", zip(core_dst, core_src))
    regional(3, 1, "left", [(delta_act, activity), (delta_mu, mu)])
    regional(3, 2, "right", [
        (delta_act, mix((activity, -1.0))),
        (delta_mu, mix((mu, -1.0))),
    ])
    regional(3, 3, "mid", [(mact, activity), (mstruct, structure), (ccoh, coherence)])
    regional(3, 4, "deep", [(dact, activity), (dstruct, structure)])
    regional(3, 5, "outer", [(oact, activity)])

    loss, bright, flat, blur, artifacts, support, wall_support, shadow_seed = take(8)
    offset, ramp, mag, linear = mlp(3)
    offset(loss, 0.69)
    ramp(loss, cact, 0.34, 0.68, -0.49)
    ramp(loss, mact, 0.32, 0.65, -0.08)
    ramp(loss, dact, 0.25, 0.57, -0.12)
    ramp(loss, cblack, 0.27, 0.58, 0.11)
    ramp(loss, chole, 0.013, 0.085, 0.12)
    for sign in (-1.0, 1.0):
        ramp(loss, mix((delta_act, sign)), 0.24, 0.57, 0.05)
        ramp(loss, mix((delta_mu, sign)), 0.095, 0.23, 0.03)

    ramp(bright, cclip, 0.006, 0.110, 0.56)
    ramp(bright, cmu, 0.32, 0.56, 0.25)
    ramp(bright, cwall, 0.46, 0.80, 0.19)
    offset(flat, 1.0)
    ramp(flat, cstruct, 0.014, 0.040, -0.72)
    ramp(flat, mstruct, 0.010, 0.035, -0.14)
    ramp(flat, dstruct, 0.010, 0.032, -0.14)
    offset(blur, 1.0)
    ramp(blur, csharp, 0.007, 0.026, -0.65)
    ramp(blur, canis, 0.004, 0.021, -0.35)
    ramp(artifacts, cgrain, 0.045, 0.34, 0.78)
    ramp(artifacts, mix((oact, 1.0), (cact, -0.80)), 0.10, 0.42, 0.22)
    ramp(support, cdark, 0.14, 0.37, 0.24)
    ramp(support, cwall, 0.055, 0.21, 0.23)
    ramp(support, ccavity, 0.08, 0.31, 0.15)
    ramp(support, cact, 0.52, 0.78, 0.20)
    ramp(support, cstruct, 0.025, 0.055, 0.18)
    ramp(wall_support, ccoh, 0.005, 0.022)
    ramp(shadow_seed, mix((shadow_l, 1.0), (shadow_r, 1.0)), 1.07, 1.80)

    # Block 4: freeze and flicker checks without assuming a heart rate.
    amotion, araw, arough, aflicker, aedge = take(5)
    freeze, unstable, flicker_loss, deficit = take(4)
    pool(4, "temporal", 0, [
        (amotion, cmotion), (araw, craw), (arough, crough),
        (aflicker, cflicker), (aedge, cedgemotion),
    ])
    offset, ramp, mag, linear = mlp(4)
    offset(freeze, 1.0)
    ramp(freeze, mix((amotion, 0.80), (aedge, 0.20)), 0.003, 0.017, -1.0)
    ramp(unstable, mix((arough, 1.0), (amotion, -0.82)), 0.014, 0.061)
    ramp(flicker_loss, mix((aflicker, 1.0), (araw, -0.25)), 0.012, 0.059)
    ramp(deficit, mix((loss, 0.36), (bright, 0.33), (flat, 0.22), (artifacts, 0.09)),
         0.36, 0.62)

    # Blocks 5–6: beam-like dropout should persist across depth and time.
    persistent, proximal, distal, stripe = take(4)
    pool(5, "temporal", 0, [(persistent, shadow_seed)])
    for h, (dst, dy) in enumerate(((proximal, -1.5), (distal, 1.5))):
        put, values = attention(5, "spatial", h)
        a, b = 115.0, 3.2
        put(0, 0, mix((beam, 16.0 * a)))
        put(0, 1, constant=-8.0 * a)
        put(0, 2, mix((sy, 16.0 * b)), 16.0 * b * dy)
        put(0, 3, constant=-8.0 * b)
        put(1, 0, beam)
        put(1, 1, beam2)
        put(1, 2, sy)
        put(1, 3, sy2)
        values([(dst, persistent)])
    offset, ramp, mag, linear = mlp(5)
    ramp(stripe, mix((persistent, 0.44), (proximal, 0.28), (distal, 0.28)), 0.43, 0.77)

    stripe_area, shadow_loss, incoherent = take(3)
    regional(6, 0, "inner", [(stripe_area, stripe)])
    offset, ramp, mag, linear = mlp(6)
    ramp(shadow_loss, stripe_area, 0.008, 0.075)
    ramp(incoherent, mix((cgrain, 0.65), (ccoh, -7.0)), 0.05, 0.25)

    # Block 7: defects in worse frames relative to the clip's own mean.
    tail, baseline, tail_gap = take(3)
    frame_defect = mix((loss, 0.95), (bright, 1.10), (flat, 0.75),
                       (blur, 0.50), (artifacts, 0.80))
    pool(7, "temporal", 0, [(tail, frame_defect)], mix((frame_defect, 4.8)))
    pool(7, "temporal", 1, [(baseline, frame_defect)])
    offset, ramp, mag, linear = mlp(7)
    linear(tail_gap, mix((tail, 1.0), (baseline, -1.0)))

    # Block 8: dark and bright references from the same neighborhood.
    hi_mu, lo_mu, nw, nd, nc, nf, na = take(7)
    interior = (region["core"], 0.35)
    local(8, 0, 0.58, 0, 0, [(hi_mu, mu)], mix((mu, 13.0), interior))
    local(8, 1, 0.58, 0, 0, [(lo_mu, mu)], mix((mu, -13.0), interior))
    local(8, 2, 0.78, 0, 0,
          [(nw, wall), (nd, dark), (nc, coherence), (nf, fine), (na, activity)],
          mix(interior))
    separation, wall_gate, dark_gate, edge_gate, live_gate = take(5)
    offset, ramp, mag, linear = mlp(8)
    ramp(separation, mix((hi_mu, 1.0), (lo_mu, -1.0)), 0.026, 0.145)
    ramp(wall_gate, nw, 0.045, 0.225)
    ramp(dark_gate, nd, 0.095, 0.355)
    ramp(edge_gate, mix((nc, 1.0), (nf, -0.13)), 0.003, 0.020)
    ramp(live_gate, na, 0.32, 0.68)

    # Block 9: co-located evidence and tissue on opposite sides.
    mean_live, mean_edge, interface, weak_patch, lumen_gate, wall_context = take(6)
    flank_l, flank_r, flank_u, flank_d, lateral, axial = take(6)
    pool(9, "temporal", 0, [(mean_live, live_gate), (mean_edge, edge_gate)])
    tissue = mix((mu, 0.70), (wall, 0.16), (coherence, 0.65))
    for h, (dst, dx, dy) in enumerate((
        (flank_l, -1.5, 0.0), (flank_r, 1.5, 0.0),
        (flank_u, 0.0, -1.5), (flank_d, 0.0, 1.5),
    )):
        local(9, h, 0.90, dx, dy, [(dst, tissue)], mix(interior))

    offset, ramp, mag, linear = mlp(9)
    offset(interface, 0.32)
    linear(interface, mix((wall_gate, 0.175), (dark_gate, 0.175)))
    mag(interface, mix((wall_gate, 1.0), (dark_gate, -1.0)), -0.175, 24.0)
    ramp(interface, mix((separation, 1.0), (edge_gate, 1.0), (live_gate, 0.45),
                        (wall_gate, 0.38), (dark_gate, 0.38)), 1.25, 2.80, 0.65)
    ramp(weak_patch, mix((mean_live, -0.72), (mean_edge, -0.28)), -0.60, -0.18)
    ramp(lumen_gate, mix((dark, 1.0), (black, -0.58), (wall, -0.72),
                         (nd, 0.27), (separation, 0.20)), 0.60, 0.98)
    ramp(wall_context, mix((wall_gate, 0.42), (separation, 0.35),
                           (edge_gate, 0.23)), 0.17, 0.70)
    for dst, a, b in ((lateral, flank_l, flank_r), (axial, flank_u, flank_d)):
        linear(dst, mix((a, 0.50), (b, 0.50)))
        mag(dst, mix((a, 1.0), (b, -1.0)), -0.38, 36.0)

    # Block 10: combine penetration, resolution, and chamber-scale contrast.
    i_core, i_mid, i_deep, dead_far, weak_depth, soft_edges = take(6)
    rsharp, rspread, cavity_clutter = take(3)
    enclosed, = take(1)
    regional(10, 0, "core", [(i_core, interface)])
    regional(10, 1, "mid", [(i_mid, interface)])
    regional(10, 2, "inner_deep", [(i_deep, interface), (dead_far, weak_patch)])
    pool(10, "spatial", 3, [(rsharp, resolved), (rspread, spread)],
         mix((region["core"], 1.0), (wall_context, 2.15)))
    offset, ramp, mag, linear = mlp(10)
    ramp(weak_depth, dead_far, 0.32, 0.72, 0.32)
    ramp(weak_depth, mix((mact, 1.0), (dact, -1.45)), 0.14, 0.49, 0.35)
    ramp(weak_depth, mix((mstruct, 1.0), (dstruct, -1.65)), 0.010, 0.038, 0.33)
    ramp(soft_edges, mix((cstruct, 0.34), (csharp, -1.0)), 0.003, 0.018)
    linear(cavity_clutter, mix((lumen_gate, 0.50), (lumen_texture, 0.50)))
    mag(cavity_clutter, mix((lumen_gate, 1.0), (lumen_texture, -1.0)), -0.50, 40.0)
    for side in (lateral, axial):
        ramp(enclosed, mix((side, 1.0), (mu, -0.90), (lumen_gate, 0.085),
                           (dark, 0.030), (black, -0.090), (lumen_texture, -0.025)),
             0.090, 0.225, 0.50)

    # Block 11: summarize visibility and pool chamber-scale contrast.
    vis_avg, vis_low, depth_avg, anatomy, penetration = take(5)
    resolved_avg, clutter_area, resolution, clutter_loss = take(4)
    enclosed_area, chamber_support = take(2)
    visibility = mix((i_core, 0.65), (i_mid, 0.25), (i_deep, 0.10))
    pool(11, "temporal", 0, [
        (vis_avg, visibility), (depth_avg, weak_depth),
        (resolved_avg, mix((rsharp, 1.0), (rspread, -0.65))),
    ])
    pool(11, "temporal", 1, [(vis_low, visibility)], mix((visibility, -4.0)))
    regional(11, 0, "inner", [(clutter_area, cavity_clutter)])
    regional(11, 1, "core", [(enclosed_area, enclosed)])
    offset, ramp, mag, linear = mlp(11)
    offset(anatomy, -0.48)
    ramp(anatomy, mix((vis_avg, 0.78), (vis_low, 0.22)), 0.46, 0.89)
    ramp(penetration, depth_avg, 0.29, 0.72)
    offset(resolution, -0.38)
    ramp(resolution, resolved_avg, 0.055, 0.44)
    ramp(clutter_loss, clutter_area, 0.035, 0.17)
    offset(chamber_support, -0.30)
    ramp(chamber_support, enclosed_area, 0.025, 0.16)

    score = mix(
        (support, 0.95), (loss, -1.27), (bright, -1.75), (flat, -1.25),
        (blur, -0.96), (artifacts, -1.65), (freeze, -0.66), (unstable, -0.26),
        (flicker_loss, -0.37), (deficit, -0.60), (wall_support, 0.13),
        (shadow_loss, -0.42), (incoherent, -0.20), (tail_gap, -0.64),
        (anatomy, 0.42), (penetration, -0.20), (soft_edges, -0.12),
        (resolution, 0.21), (clutter_loss, -0.22), (chamber_support, 0.32),
    )
    w = sd["heads.quality.weight"]
    row(w, 0, score, 0.5)   # 0 = good
    row(w, 1, score, -0.5)  # 1 = bad
    sd["heads.quality.bias"][:] = (0.115, -0.115)

    assert channel == D
    assert sum(a.size for a in sd.values()) == 28_552_322
    return sd
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `quality`: balanced accuracy 0.606 (chance 0.500), accuracy 0.606
AUROC of your `bad` probability: 0.663 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.613                          81
bad              0.600                          79
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      49            31
bad                       32            48
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Construct deterministic, untrained weights for B-mode quality assessment."""
    # Store left-minus-right activity and luminance directly in two channels
    # rather than storing four regional means. This preserves the asymmetry
    # tests and leaves exactly enough room for the final two features.
    D, FF, DH = 384, 1536, 64
    sd = {
        "pos_spatial": np.zeros((196, D), dtype=np.float32),
        "pos_temporal": np.zeros((16, D), dtype=np.float32),
    }

    def affine(name, n_out, n_in):
        sd[name + ".weight"] = np.zeros((n_out, n_in), dtype=np.float32)
        sd[name + ".bias"] = np.zeros(n_out, dtype=np.float32)

    affine("patch_embed", D, 256)
    for b in range(12):
        for axis in ("temporal", "spatial"):
            p = f"blocks.{b}.attn_{axis}"
            affine(p + ".qkv", 3 * D, D)
            affine(p + ".proj", D, D)
        affine(f"blocks.{b}.fc1", FF, D)
        affine(f"blocks.{b}.fc2", D, FF)
    affine("heads.quality", 2, D)

    channel = 0

    def take(n):
        nonlocal channel
        first = channel
        channel += n
        assert channel <= D
        return list(range(first, channel))

    def mix(*terms):
        out = {}
        for a, gain in terms:
            items = ((a, 1.0),) if isinstance(a, int) else a.items()
            for j, v in items:
                out[j] = out.get(j, 0.0) + gain * v
        return out

    def avg(xs):
        return mix(*((a, 1.0 / len(xs)) for a in xs))

    def row(w, i, a, gain=1.0):
        items = ((a, 1.0),) if isinstance(a, int) else a.items()
        for j, v in items:
            w[i, j] = gain * v

    def mlp(b):
        p = f"blocks.{b}"
        w1, b1 = sd[p + ".fc1.weight"], sd[p + ".fc1.bias"]
        w2, b2 = sd[p + ".fc2.weight"], sd[p + ".fc2.bias"]
        n = 0

        def unit(dst, a, scale, bias, weight):
            nonlocal n
            assert n < FF
            row(w1, n, a, scale)
            b1[n] = bias
            w2[dst, n] = weight
            n += 1

        def offset(dst, value):
            b2[dst] += value

        def ramp(dst, a, lo, hi, weight=1.0):
            # Smooth approximation to weight * clip((a - lo) / (hi - lo), 0, 1).
            s = 8.0 / (hi - lo)
            unit(dst, a, s, -s * lo, weight / 8.0)
            unit(dst, a, s, -s * hi, -weight / 8.0)

        def magnitude(dst, a, weight=1.0, sharpness=90.0):
            unit(dst, a, sharpness, 0.0, weight / sharpness)
            unit(dst, a, -sharpness, 0.0, weight / sharpness)

        def linear(dst, a, weight=1.0):
            unit(dst, a, 1.0, 0.0, weight)
            unit(dst, a, -1.0, 0.0, -weight)

        return offset, ramp, magnitude, linear

    def attention(b, axis, h):
        p = f"blocks.{b}.attn_{axis}"
        w, bias = sd[p + ".qkv.weight"], sd[p + ".qkv.bias"]
        proj = sd[p + ".proj.weight"]

        def put(part, slot, a=None, constant=0.0):
            i = part * D + h * DH + slot
            if a is not None:
                row(w, i, a)
            bias[i] = constant

        def values(pairs):
            for slot, (dst, a) in enumerate(pairs):
                assert slot < DH
                put(2, slot, a)
                proj[dst, h * DH + slot] = 1.0

        return put, values

    # Patch bank: luminance, two scales of oriented wall gradients,
    # bright-ring/dark-center filters, bandpass detail, and fine texture.
    mu, = take(1)
    tile = take(16)
    orient = [take(9) for _ in range(4)]
    tight = [take(5) for _ in range(4)]
    annulus = take(5)
    band = take(9)
    haar = [take(32) for _ in range(3)]
    micro = take(32)

    Y, X = np.mgrid[0:16, 0:16]
    pe = sd["patch_embed.weight"]

    def filt(dst, a):
        pe[dst] = a.reshape(-1)

    def normalized(a):
        return a / a.sum()

    def balanced(a):
        return normalized(np.maximum(a, 0.0)) - normalized(np.maximum(-a, 0.0))

    pe[mu] = 1.0 / 256.0
    for i in range(4):
        for j in range(4):
            pe[tile[4 * i + j]].reshape(16, 16)[
                4 * i:4 * i + 4, 4 * j:4 * j + 4
            ] = 1.0 / 16.0

    u = 1.0 / np.sqrt(2.0)
    dirs = ((1.0, 0.0), (0.0, 1.0), (u, u), (u, -u))
    sites = [(y, x) for y in (3.5, 7.5, 11.5) for x in (3.5, 7.5, 11.5)]
    matched_sites = (1, 3, 4, 5, 7)
    for k, (y, x) in enumerate(sites):
        dx, dy = X - x, Y - y
        r2 = dx * dx + dy * dy
        envelope = np.exp(-r2 / (2.0 * 2.6**2))
        for d, (vx, vy) in enumerate(dirs):
            normal = vx * dx + vy * dy
            filt(orient[d][k], balanced(normal * envelope))
            if k in matched_sites:
                tangent = -vy * dx + vx * dy
                env = np.exp(-0.5 * ((normal / 1.25)**2 + (tangent / 2.6)**2))
                filt(tight[d][matched_sites.index(k)], balanced(normal * env))
        center = normalized(np.exp(-r2 / (2.0 * 0.95**2)))
        surround = normalized(np.exp(-r2 / (2.0 * 2.15**2)))
        filt(band[k], balanced(center - surround))

    for dst, (y, x) in zip(
        annulus, ((7.5, 7.5), (4.5, 4.5), (4.5, 10.5), (10.5, 4.5), (10.5, 10.5))
    ):
        r = np.sqrt((X - x)**2 + (Y - y)**2)
        ring = normalized(np.exp(-0.5 * ((r - 3.7) / 0.9)**2))
        center = normalized(np.exp(-0.5 * (r / 1.55)**2))
        filt(dst, balanced(ring - center))

    masks = 0.5 * np.array(
        [[[1, -1], [1, -1]], [[1, 1], [-1, -1]], [[1, -1], [-1, 1]]],
        dtype=np.float32,
    )
    cells = [(i, j) for i in range(8) for j in range(8) if (i + j) % 2 == 0]
    for k, (i, j) in enumerate(cells):
        ys, xs = slice(2 * i, 2 * i + 2), slice(2 * j, 2 * j + 2)
        pe[micro[k]].reshape(16, 16)[ys, xs] = 0.25
        for h in range(3):
            pe[haar[h][k]].reshape(16, 16)[ys, xs] = masks[h]

    sx, sy, sr2, sy2, beam, beam2 = take(6)
    names = ("core", "left", "right", "mid", "deep", "outer", "inner", "inner_deep")
    region = dict(zip(names, take(len(names))))
    ti, ti2, tprev, tnext = take(4)
    rr, cc = np.mgrid[0:14, 0:14]
    x, y = cc.ravel() - 6.5, rr.ravel() - 6.5
    depth = rr.ravel()
    angle_proxy = x / (depth + 3.0)

    def sigmoid(z):
        return 1.0 / (1.0 + np.exp(-z))

    core = (
        np.exp(-0.5 * (x / (1.2 + 0.28 * (depth + 0.5)))**2)
        * sigmoid((depth - 1.25) / 0.92)
        * sigmoid((12.55 - depth) / 0.80)
    )
    inner = core * np.exp(-0.5 * (angle_proxy / 0.34)**2) * sigmoid((depth - 2.2) / 0.80)
    deep_prior = np.exp(-0.5 * ((depth - 10.2) / 1.9)**2)
    priors = (
        core,
        core * sigmoid(-x / 1.05),
        core * sigmoid(x / 1.05),
        core * np.exp(-0.5 * ((depth - 6.4) / 2.15)**2),
        core * deep_prior,
        sigmoid((np.abs(x) - (1.25 + 0.55 * depth)) / 0.62)
        * sigmoid((11.4 - depth) / 1.05) * sigmoid((depth - 0.3) / 0.85),
        inner,
        inner * deep_prior,
    )
    ps = sd["pos_spatial"]
    ps[:, sx], ps[:, sy], ps[:, sr2], ps[:, sy2] = x, y, x*x + y*y, y*y
    ps[:, beam], ps[:, beam2] = angle_proxy, angle_proxy**2
    for name, w in zip(names, priors):
        ps[:, region[name]] = np.log(np.maximum(w, 1e-6))

    t = np.arange(16, dtype=np.float32) - 7.5
    pt = sd["pos_temporal"]
    pt[:, ti], pt[:, ti2] = t, t*t
    pt[:, tprev] = np.maximum(t - 1.0, -7.5)
    pt[:, tnext] = np.minimum(t + 1.0, 7.5)

    def pool(b, axis, h, pairs, key=None):
        put, values = attention(b, axis, h)
        if key is not None:
            put(0, 0, constant=8.0)
            put(1, 0, key)
        values(pairs)

    def regional(b, h, name, pairs):
        pool(b, "spatial", h, pairs, region[name])

    def local(b, h, alpha, dx, dy, pairs, key_preference=None):
        # Gaussian attention centered on a displaced query position.
        put, values = attention(b, "spatial", h)
        put(0, 0, mix((sx, 16.0 * alpha)), 16.0 * alpha * dx)
        put(0, 1, mix((sy, 16.0 * alpha)), 16.0 * alpha * dy)
        put(0, 2, constant=-8.0 * alpha)
        put(1, 0, sx)
        put(1, 1, sy)
        put(1, 2, sr2)
        if key_preference is not None:
            put(0, 3, constant=8.0)
            put(1, 3, key_preference)
        values(pairs)

    # Block 0: patch appearance and agreement of neighboring signed edges.
    activity, dark, wall, clip, black, intra, fine, diag, arc, cavity, mid_detail = take(11)
    oe = take(4)
    coherence, tight_energy, wide_energy = take(3)
    offset, ramp, mag, linear = mlp(0)
    offset(black, 1.0)
    for a in tile:
        ramp(activity, a, 0.018, 0.078, 1.0 / 16.0)
        ramp(dark, a, 0.016, 0.052, 1.0 / 16.0)
        ramp(dark, a, 0.150, 0.240, -1.0 / 16.0)
        ramp(wall, a, 0.200, 0.400, 1.0 / 16.0)
        ramp(black, a, 0.007, 0.028, -1.0 / 16.0)
        mag(intra, mix((a, 1.0), (mu, -1.0)), 1.0 / 16.0)
    for a in micro:
        ramp(clip, a, 0.88, 0.98, 1.0 / 32.0)

    tangents = ((1, 0), (0, 1), (1, -1), (1, 1))
    for dst, group, narrow, (dr, dc) in zip(oe, orient, tight, tangents):
        for a in group:
            mag(dst, a, 1.0 / 9.0)
        for k, a in zip(matched_sites, narrow):
            mag(tight_energy, a, 1.0 / 20.0)
            mag(wide_energy, group[k], 1.0 / 20.0)
        pairs = [
            (group[3*i + j], group[3*(i + dr) + j + dc])
            for i in range(3) for j in range(3)
            if 0 <= i + dr < 3 and 0 <= j + dc < 3
        ]
        for a, b in pairs:
            g = 0.25 / len(pairs)
            mag(coherence, mix((a, 0.5), (b, 0.5)), g)
            mag(coherence, mix((a, 0.5), (b, -0.5)), -g)

    for a in annulus:
        mag(arc, a, 1.0 / 5.0)
        ramp(cavity, a, 0.028, 0.130, 1.0 / 5.0)
    for a in band:
        mag(mid_detail, a, 1.0 / 9.0)
    for h, group in enumerate(haar):
        for a in group:
            mag(fine, a, 1.0 / 96.0)
            if h == 2:
                mag(diag, a, 1.0 / 32.0)

    # Block 1: local temporal departures from the clip mean and nearby frames.
    quad = [
        avg([tile[4 * (2*i + di) + 2*j + dj] for di in range(2) for dj in range(2)])
        for i in range(2) for j in range(2)
    ]
    tq, pq, nq, to = take(4), take(4), take(4), take(4)
    orient_center = [group[4] for group in orient]
    common, = take(1)
    motion, rawmotion, rough, flicker, edgemotion = take(5)
    pool(1, "temporal", 0, list(zip(tq, quad)) + list(zip(to, orient_center)))
    for h, dst, target in ((1, pq, tprev), (2, nq, tnext)):
        put, values = attention(1, "temporal", h)
        alpha = 9.0
        put(0, 0, mix((target, 16.0 * alpha)))
        put(0, 1, constant=-8.0 * alpha)
        put(1, 0, ti)
        put(1, 1, ti2)
        values(zip(dst, quad))
    regional(1, 0, "core", [(common, mix((mu, 1.0), (avg(tq), -1.0)))])
    offset, ramp, mag, linear = mlp(1)
    for a, m, p, n in zip(quad, tq, pq, nq):
        dev = mix((a, 1.0), (m, -1.0))
        mag(rawmotion, dev, 0.25)
        mag(motion, mix((dev, 1.0), (common, -0.8)), 0.25)
        mag(rough, mix((a, 1.0), (p, -0.5), (n, -0.5)), 0.25)
    for a, m in zip(orient_center, to):
        mag(edgemotion, mix((a, 1.0), (m, -1.0)), 0.25)
    mag(flicker, common)

    # Block 2: local structure, resolution, and artifact candidates.
    left, right, up, down = take(4)
    grain, hole, anis, structure, sharp, shadow_l, shadow_r = take(7)
    resolved, spread, lumen_texture = take(3)
    for h, (dst, dx, dy) in enumerate(
        ((left, -1, 0), (right, 1, 0), (up, 0, -1), (down, 0, 1))
    ):
        local(2, h, 8.0, dx, dy, [(dst, mu)])

    offset, ramp, mag, linear = mlp(2)
    coarse = avg(oe)
    ramp(grain, mix((fine, 0.60), (diag, 0.40), (coarse, -0.70)), 0.024, 0.079)
    ramp(hole, mix((avg([left, right, up, down]), 1.0), (mu, -6.5)), 0.055, 0.175)
    mag(anis, mix((oe[0], 1.0), (oe[1], -1.0)), 0.5)
    mag(anis, mix((oe[2], 1.0), (oe[3], -1.0)), 0.5)
    linear(structure, mix((coarse, 0.50), (intra, 0.22), (arc, 0.10)))
    mag(structure, mix((left, 1.0), (right, -1.0)), 0.09)
    mag(structure, mix((up, 1.0), (down, -1.0)), 0.09)
    linear(sharp, mix((mid_detail, 1.0), (diag, -0.20)))
    ramp(shadow_l, mix((left, 1.0), (mu, -6.0)), 0.042, 0.158)
    ramp(shadow_r, mix((right, 1.0), (mu, -6.0)), 0.042, 0.158)
    ramp(resolved, mix((tight_energy, 1.0), (wide_energy, -0.61), (diag, -0.17)),
         0.0015, 0.025)
    ramp(spread, mix((wide_energy, 0.72), (tight_energy, -1.0)), 0.002, 0.021)
    ramp(lumen_texture, mix((fine, 1.0), (diag, 0.35), (coarse, -0.70)), 0.009, 0.042)

    # Block 3: regional frame summaries, plus gross loss and clipping.
    core_src = (
        mu, activity, dark, wall, clip, black, structure, grain, hole, anis,
        cavity, sharp, motion, rawmotion, rough, flicker, edgemotion,
    )
    core_dst = take(len(core_src))
    (cmu, cact, cdark, cwall, cclip, cblack, cstruct, cgrain, chole, canis,
     ccavity, csharp, cmotion, craw, crough, cflicker, cedgemotion) = core_dst
    delta_act, delta_mu = take(2)
    mact, mstruct, ccoh, dact, dstruct, oact = take(6)
    regional(3, 0, "core", zip(core_dst, core_src))
    regional(3, 1, "left", [(delta_act, activity), (delta_mu, mu)])
    regional(3, 2, "right", [
        (delta_act, mix((activity, -1.0))),
        (delta_mu, mix((mu, -1.0))),
    ])
    regional(3, 3, "mid", [(mact, activity), (mstruct, structure), (ccoh, coherence)])
    regional(3, 4, "deep", [(dact, activity), (dstruct, structure)])
    regional(3, 5, "outer", [(oact, activity)])

    loss, bright, flat, blur, artifacts, support, wall_support, shadow_seed = take(8)
    offset, ramp, mag, linear = mlp(3)
    offset(loss, 0.69)
    ramp(loss, cact, 0.34, 0.68, -0.49)
    ramp(loss, mact, 0.32, 0.65, -0.08)
    ramp(loss, dact, 0.25, 0.57, -0.12)
    ramp(loss, cblack, 0.27, 0.58, 0.11)
    ramp(loss, chole, 0.013, 0.085, 0.12)
    for sign in (-1.0, 1.0):
        ramp(loss, mix((delta_act, sign)), 0.24, 0.57, 0.05)
        ramp(loss, mix((delta_mu, sign)), 0.095, 0.23, 0.03)

    ramp(bright, cclip, 0.006, 0.110, 0.56)
    ramp(bright, cmu, 0.32, 0.56, 0.25)
    ramp(bright, cwall, 0.46, 0.80, 0.19)
    offset(flat, 1.0)
    ramp(flat, cstruct, 0.014, 0.040, -0.72)
    ramp(flat, mstruct, 0.010, 0.035, -0.14)
    ramp(flat, dstruct, 0.010, 0.032, -0.14)
    offset(blur, 1.0)
    ramp(blur, csharp, 0.007, 0.026, -0.65)
    ramp(blur, canis, 0.004, 0.021, -0.35)
    ramp(artifacts, cgrain, 0.045, 0.34, 0.78)
    ramp(artifacts, mix((oact, 1.0), (cact, -0.80)), 0.10, 0.42, 0.22)
    ramp(support, cdark, 0.14, 0.37, 0.24)
    ramp(support, cwall, 0.055, 0.21, 0.23)
    ramp(support, ccavity, 0.08, 0.31, 0.15)
    ramp(support, cact, 0.52, 0.78, 0.20)
    ramp(support, cstruct, 0.025, 0.055, 0.18)
    ramp(wall_support, ccoh, 0.005, 0.022)
    ramp(shadow_seed, mix((shadow_l, 1.0), (shadow_r, 1.0)), 1.07, 1.80)

    # Block 4: freeze and flicker checks without assuming a heart rate.
    amotion, araw, arough, aflicker, aedge = take(5)
    freeze, unstable, flicker_loss, deficit = take(4)
    pool(4, "temporal", 0, [
        (amotion, cmotion), (araw, craw), (arough, crough),
        (aflicker, cflicker), (aedge, cedgemotion),
    ])
    offset, ramp, mag, linear = mlp(4)
    offset(freeze, 1.0)
    ramp(freeze, mix((amotion, 0.80), (aedge, 0.20)), 0.003, 0.017, -1.0)
    ramp(unstable, mix((arough, 1.0), (amotion, -0.82)), 0.014, 0.061)
    ramp(flicker_loss, mix((aflicker, 1.0), (araw, -0.25)), 0.012, 0.059)
    ramp(deficit, mix((loss, 0.36), (bright, 0.33), (flat, 0.22), (artifacts, 0.09)),
         0.36, 0.62)

    # Blocks 5–6: beam-like dropout should persist across depth and time.
    persistent, proximal, distal, stripe = take(4)
    pool(5, "temporal", 0, [(persistent, shadow_seed)])
    for h, (dst, dy) in enumerate(((proximal, -1.5), (distal, 1.5))):
        put, values = attention(5, "spatial", h)
        a, b = 115.0, 3.2
        put(0, 0, mix((beam, 16.0 * a)))
        put(0, 1, constant=-8.0 * a)
        put(0, 2, mix((sy, 16.0 * b)), 16.0 * b * dy)
        put(0, 3, constant=-8.0 * b)
        put(1, 0, beam)
        put(1, 1, beam2)
        put(1, 2, sy)
        put(1, 3, sy2)
        values([(dst, persistent)])
    offset, ramp, mag, linear = mlp(5)
    ramp(stripe, mix((persistent, 0.44), (proximal, 0.28), (distal, 0.28)), 0.43, 0.77)

    stripe_area, shadow_loss, incoherent = take(3)
    regional(6, 0, "inner", [(stripe_area, stripe)])
    offset, ramp, mag, linear = mlp(6)
    ramp(shadow_loss, stripe_area, 0.008, 0.075)
    ramp(incoherent, mix((cgrain, 0.65), (ccoh, -7.0)), 0.05, 0.25)

    # Block 7: defects in worse frames relative to the clip's own mean.
    tail, baseline, tail_gap = take(3)
    frame_defect = mix((loss, 0.95), (bright, 1.10), (flat, 0.75),
                       (blur, 0.50), (artifacts, 0.80))
    pool(7, "temporal", 0, [(tail, frame_defect)], mix((frame_defect, 4.8)))
    pool(7, "temporal", 1, [(baseline, frame_defect)])
    offset, ramp, mag, linear = mlp(7)
    linear(tail_gap, mix((tail, 1.0), (baseline, -1.0)))

    # Block 8: dark and bright references from the same neighborhood.
    hi_mu, lo_mu, nw, nd, nc, nf, na = take(7)
    interior = (region["core"], 0.35)
    local(8, 0, 0.58, 0, 0, [(hi_mu, mu)], mix((mu, 13.0), interior))
    local(8, 1, 0.58, 0, 0, [(lo_mu, mu)], mix((mu, -13.0), interior))
    local(8, 2, 0.78, 0, 0,
          [(nw, wall), (nd, dark), (nc, coherence), (nf, fine), (na, activity)],
          mix(interior))
    separation, wall_gate, dark_gate, edge_gate, live_gate = take(5)
    offset, ramp, mag, linear = mlp(8)
    ramp(separation, mix((hi_mu, 1.0), (lo_mu, -1.0)), 0.026, 0.145)
    ramp(wall_gate, nw, 0.045, 0.225)
    ramp(dark_gate, nd, 0.095, 0.355)
    ramp(edge_gate, mix((nc, 1.0), (nf, -0.13)), 0.003, 0.020)
    ramp(live_gate, na, 0.32, 0.68)

    # Block 9: co-located evidence and tissue on opposite sides.
    mean_live, mean_edge, interface, weak_patch, lumen_gate, wall_context = take(6)
    flank_l, flank_r, flank_u, flank_d, lateral, axial = take(6)
    pool(9, "temporal", 0, [(mean_live, live_gate), (mean_edge, edge_gate)])
    tissue = mix((mu, 0.70), (wall, 0.16), (coherence, 0.65))
    for h, (dst, dx, dy) in enumerate((
        (flank_l, -1.5, 0.0), (flank_r, 1.5, 0.0),
        (flank_u, 0.0, -1.5), (flank_d, 0.0, 1.5),
    )):
        local(9, h, 0.90, dx, dy, [(dst, tissue)], mix(interior))

    offset, ramp, mag, linear = mlp(9)
    offset(interface, 0.32)
    linear(interface, mix((wall_gate, 0.175), (dark_gate, 0.175)))
    mag(interface, mix((wall_gate, 1.0), (dark_gate, -1.0)), -0.175, 24.0)
    ramp(interface, mix((separation, 1.0), (edge_gate, 1.0), (live_gate, 0.45),
                        (wall_gate, 0.38), (dark_gate, 0.38)), 1.25, 2.80, 0.65)
    ramp(weak_patch, mix((mean_live, -0.72), (mean_edge, -0.28)), -0.60, -0.18)
    ramp(lumen_gate, mix((dark, 1.0), (black, -0.58), (wall, -0.72),
                         (nd, 0.27), (separation, 0.20)), 0.60, 0.98)
    ramp(wall_context, mix((wall_gate, 0.42), (separation, 0.35),
                           (edge_gate, 0.23)), 0.17, 0.70)
    for dst, a, b in ((lateral, flank_l, flank_r), (axial, flank_u, flank_d)):
        linear(dst, mix((a, 0.50), (b, 0.50)))
        mag(dst, mix((a, 1.0), (b, -1.0)), -0.38, 36.0)

    # Block 10: combine penetration, resolution, and chamber-scale contrast.
    i_core, i_mid, i_deep, dead_far, weak_depth, soft_edges = take(6)
    rsharp, rspread, cavity_clutter = take(3)
    enclosed, = take(1)
    regional(10, 0, "core", [(i_core, interface)])
    regional(10, 1, "mid", [(i_mid, interface)])
    regional(10, 2, "inner_deep", [(i_deep, interface), (dead_far, weak_patch)])
    pool(10, "spatial", 3, [(rsharp, resolved), (rspread, spread)],
         mix((region["core"], 1.0), (wall_context, 2.15)))
    offset, ramp, mag, linear = mlp(10)
    ramp(weak_depth, dead_far, 0.32, 0.72, 0.32)
    ramp(weak_depth, mix((mact, 1.0), (dact, -1.45)), 0.14, 0.49, 0.35)
    ramp(weak_depth, mix((mstruct, 1.0), (dstruct, -1.65)), 0.010, 0.038, 0.33)
    ramp(soft_edges, mix((cstruct, 0.34), (csharp, -1.0)), 0.003, 0.018)
    linear(cavity_clutter, mix((lumen_gate, 0.50), (lumen_texture, 0.50)))
    mag(cavity_clutter, mix((lumen_gate, 1.0), (lumen_texture, -1.0)), -0.50, 40.0)
    for side in (lateral, axial):
        ramp(enclosed, mix((side, 1.0), (mu, -0.90), (lumen_gate, 0.085),
                           (dark, 0.030), (black, -0.090), (lumen_texture, -0.025)),
             0.090, 0.225, 0.50)

    # Block 11: summarize visibility and pool chamber-scale contrast.
    vis_avg, vis_low, depth_avg, anatomy, penetration = take(5)
    resolved_avg, clutter_area, resolution, clutter_loss = take(4)
    enclosed_area, chamber_support = take(2)
    visibility = mix((i_core, 0.65), (i_mid, 0.25), (i_deep, 0.10))
    pool(11, "temporal", 0, [
        (vis_avg, visibility), (depth_avg, weak_depth),
        (resolved_avg, mix((rsharp, 1.0), (rspread, -0.65))),
    ])
    pool(11, "temporal", 1, [(vis_low, visibility)], mix((visibility, -4.0)))
    regional(11, 0, "inner", [(clutter_area, cavity_clutter)])
    regional(11, 1, "core", [(enclosed_area, enclosed)])
    offset, ramp, mag, linear = mlp(11)
    offset(anatomy, -0.48)
    ramp(anatomy, mix((vis_avg, 0.78), (vis_low, 0.22)), 0.46, 0.89)
    ramp(penetration, depth_avg, 0.29, 0.72)
    offset(resolution, -0.38)
    ramp(resolution, resolved_avg, 0.055, 0.44)
    ramp(clutter_loss, clutter_area, 0.035, 0.17)
    offset(chamber_support, -0.30)
    ramp(chamber_support, enclosed_area, 0.025, 0.16)

    score = mix(
        (support, 0.95), (loss, -1.27), (bright, -1.75), (flat, -1.25),
        (blur, -0.96), (artifacts, -1.65), (freeze, -0.66), (unstable, -0.26),
        (flicker_loss, -0.37), (deficit, -0.60), (wall_support, 0.13),
        (shadow_loss, -0.42), (incoherent, -0.20), (tail_gap, -0.64),
        (anatomy, 0.42), (penetration, -0.20), (soft_edges, -0.12),
        (resolution, 0.21), (clutter_loss, -0.22), (chamber_support, 0.32),
    )
    w = sd["heads.quality.weight"]
    row(w, 0, score, 0.5)   # 0 = good
    row(w, 1, score, -0.5)  # 1 = bad
    sd["heads.quality.bias"][:] = (0.115, -0.115)

    assert channel == D
    assert sum(a.size for a in sd.values()) == 28_552_322
    return sd
```

</details>

## Round 5

<details><summary>Prompt</summary>

Results of round 4 (you have 1 more revision(s) after this one).

We ran the network from your last reply on 160 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `quality`: balanced accuracy 0.606 (chance 0.500), accuracy 0.606
AUROC of your `bad` probability: 0.663 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.613                          81
bad              0.600                          79
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      49            31
bad                       32            48

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build deterministic, untrained TimeSformer weights for B-mode quality."""
    # The chamber cue modestly improved ranking but hurt the operating point.
    # Keep it at lower weight. Add two bounded motion cues: changing sector
    # borders count against quality, while motion concentrated near resolved
    # interfaces provides weak support. Neither cue assumes a heart rate.
    D, FF, DH = 384, 1536, 64
    sd = {
        "pos_spatial": np.zeros((196, D), dtype=np.float32),
        "pos_temporal": np.zeros((16, D), dtype=np.float32),
    }

    def affine(name, n_out, n_in):
        sd[name + ".weight"] = np.zeros((n_out, n_in), dtype=np.float32)
        sd[name + ".bias"] = np.zeros(n_out, dtype=np.float32)

    affine("patch_embed", D, 256)
    for b in range(12):
        for axis in ("temporal", "spatial"):
            p = f"blocks.{b}.attn_{axis}"
            affine(p + ".qkv", 3 * D, D)
            affine(p + ".proj", D, D)
        affine(f"blocks.{b}.fc1", FF, D)
        affine(f"blocks.{b}.fc2", D, FF)
    affine("heads.quality", 2, D)

    channel = 0

    def take(n):
        nonlocal channel
        first = channel
        channel += n
        assert channel <= D
        return list(range(first, channel))

    def mix(*terms):
        out = {}
        for a, gain in terms:
            items = ((a, 1.0),) if isinstance(a, int) else a.items()
            for j, v in items:
                out[j] = out.get(j, 0.0) + gain * v
        return out

    def avg(xs):
        return mix(*((a, 1.0 / len(xs)) for a in xs))

    def row(w, i, a, gain=1.0):
        items = ((a, 1.0),) if isinstance(a, int) else a.items()
        for j, v in items:
            w[i, j] = gain * v

    def mlp(b):
        p = f"blocks.{b}"
        w1, b1 = sd[p + ".fc1.weight"], sd[p + ".fc1.bias"]
        w2, b2 = sd[p + ".fc2.weight"], sd[p + ".fc2.bias"]
        n = 0

        def unit(dst, a, scale, bias, weight):
            nonlocal n
            assert n < FF
            row(w1, n, a, scale)
            b1[n] = bias
            w2[dst, n] = weight
            n += 1

        def offset(dst, value):
            b2[dst] += value

        def ramp(dst, a, lo, hi, weight=1.0):
            # A pair of GELU hinges approximates a bounded linear ramp.
            s = 8.0 / (hi - lo)
            unit(dst, a, s, -s * lo, weight / 8.0)
            unit(dst, a, s, -s * hi, -weight / 8.0)

        def magnitude(dst, a, weight=1.0, sharpness=90.0):
            unit(dst, a, sharpness, 0.0, weight / sharpness)
            unit(dst, a, -sharpness, 0.0, weight / sharpness)

        def linear(dst, a, weight=1.0):
            # GELU(z) - GELU(-z) = z.
            unit(dst, a, 1.0, 0.0, weight)
            unit(dst, a, -1.0, 0.0, -weight)

        return offset, ramp, magnitude, linear

    def attention(b, axis, h):
        p = f"blocks.{b}.attn_{axis}"
        w, bias = sd[p + ".qkv.weight"], sd[p + ".qkv.bias"]
        proj = sd[p + ".proj.weight"]

        def put(part, slot, a=None, constant=0.0):
            i = part * D + h * DH + slot
            if a is not None:
                row(w, i, a)
            bias[i] = constant

        def values(pairs):
            for slot, (dst, a) in enumerate(pairs):
                assert slot < DH
                put(2, slot, a)
                proj[dst, h * DH + slot] = 1.0

        return put, values

    def pool(b, axis, h, pairs, key=None):
        put, values = attention(b, axis, h)
        if key is not None:
            put(0, 0, constant=8.0)
            put(1, 0, key)
        values(pairs)

    # Patch filters: luminance, two scales of directional gradients,
    # dark-center/bright-ring contrast, mid-band detail, and fine speckle.
    mu, = take(1)
    tile = take(16)
    orient = [take(9) for _ in range(4)]
    tight = [take(5) for _ in range(4)]
    annulus = take(5)
    band = take(9)
    haar = [take(32) for _ in range(3)]
    micro = take(32)

    Y, X = np.mgrid[0:16, 0:16]
    pe = sd["patch_embed.weight"]

    def filt(dst, a):
        pe[dst] = a.reshape(-1)

    def normalized(a):
        return a / a.sum()

    def balanced(a):
        return normalized(np.maximum(a, 0.0)) - normalized(np.maximum(-a, 0.0))

    pe[mu] = 1.0 / 256.0
    for i in range(4):
        for j in range(4):
            pe[tile[4 * i + j]].reshape(16, 16)[
                4 * i:4 * i + 4, 4 * j:4 * j + 4
            ] = 1.0 / 16.0

    u = 1.0 / np.sqrt(2.0)
    dirs = ((1.0, 0.0), (0.0, 1.0), (u, u), (u, -u))
    sites = [(y, x) for y in (3.5, 7.5, 11.5) for x in (3.5, 7.5, 11.5)]
    matched = (1, 3, 4, 5, 7)
    for k, (y, x) in enumerate(sites):
        dx, dy = X - x, Y - y
        r2 = dx * dx + dy * dy
        envelope = np.exp(-r2 / (2.0 * 2.6**2))
        for d, (vx, vy) in enumerate(dirs):
            n = vx * dx + vy * dy
            filt(orient[d][k], balanced(n * envelope))
            if k in matched:
                s = -vy * dx + vx * dy
                env = np.exp(-0.5 * ((n / 1.25)**2 + (s / 2.6)**2))
                filt(tight[d][matched.index(k)], balanced(n * env))
        a = normalized(np.exp(-r2 / (2.0 * 0.95**2)))
        b = normalized(np.exp(-r2 / (2.0 * 2.15**2)))
        filt(band[k], balanced(a - b))

    centers = ((7.5, 7.5), (4.5, 4.5), (4.5, 10.5), (10.5, 4.5), (10.5, 10.5))
    for dst, (y, x) in zip(annulus, centers):
        r = np.sqrt((X - x)**2 + (Y - y)**2)
        ring = normalized(np.exp(-0.5 * ((r - 3.7) / 0.9)**2))
        center = normalized(np.exp(-0.5 * (r / 1.55)**2))
        filt(dst, balanced(ring - center))

    masks = 0.5 * np.array(
        [[[1, -1], [1, -1]], [[1, 1], [-1, -1]], [[1, -1], [-1, 1]]],
        dtype=np.float32,
    )
    cells = [(i, j) for i in range(8) for j in range(8) if (i + j) % 2 == 0]
    for k, (i, j) in enumerate(cells):
        ys, xs = slice(2 * i, 2 * i + 2), slice(2 * j, 2 * j + 2)
        pe[micro[k]].reshape(16, 16)[ys, xs] = 0.25
        for h in range(3):
            pe[haar[h][k]].reshape(16, 16)[ys, xs] = masks[h]

    sx, sy, sr2, sy2, beam, beam2 = take(6)
    names = ("core", "left", "right", "mid", "deep", "outer", "inner", "inner_deep")
    region = dict(zip(names, take(len(names))))
    ti, ti2, tprev, tnext = take(4)
    rr, cc = np.mgrid[0:14, 0:14]
    x, y = cc.ravel() - 6.5, rr.ravel() - 6.5
    depth = rr.ravel()
    angle = x / (depth + 3.0)

    def sigmoid(z):
        return 1.0 / (1.0 + np.exp(-z))

    core = (
        np.exp(-0.5 * (x / (1.2 + 0.28 * (depth + 0.5)))**2)
        * sigmoid((depth - 1.25) / 0.92)
        * sigmoid((12.55 - depth) / 0.80)
    )
    inner = core * np.exp(-0.5 * (angle / 0.34)**2) * sigmoid((depth - 2.2) / 0.80)
    deep_prior = np.exp(-0.5 * ((depth - 10.2) / 1.9)**2)
    priors = (
        core,
        core * sigmoid(-x / 1.05),
        core * sigmoid(x / 1.05),
        core * np.exp(-0.5 * ((depth - 6.4) / 2.15)**2),
        core * deep_prior,
        sigmoid((np.abs(x) - (1.25 + 0.55 * depth)) / 0.62)
        * sigmoid((11.4 - depth) / 1.05) * sigmoid((depth - 0.3) / 0.85),
        inner,
        inner * deep_prior,
    )
    ps = sd["pos_spatial"]
    ps[:, sx], ps[:, sy], ps[:, sr2], ps[:, sy2] = x, y, x*x + y*y, y*y
    ps[:, beam], ps[:, beam2] = angle, angle**2
    for name, a in zip(names, priors):
        ps[:, region[name]] = np.log(np.maximum(a, 1e-6))

    t = np.arange(16, dtype=np.float32) - 7.5
    pt = sd["pos_temporal"]
    pt[:, ti], pt[:, ti2] = t, t*t
    pt[:, tprev] = np.maximum(t - 1.0, -7.5)
    pt[:, tnext] = np.minimum(t + 1.0, 7.5)

    def regional(b, h, name, pairs):
        pool(b, "spatial", h, pairs, region[name])

    def local(b, h, alpha, dx, dy, pairs, preference=None):
        # Logits are proportional to negative squared distance from
        # (query_x + dx, query_y + dy), plus an optional key preference.
        put, values = attention(b, "spatial", h)
        put(0, 0, mix((sx, 16.0 * alpha)), 16.0 * alpha * dx)
        put(0, 1, mix((sy, 16.0 * alpha)), 16.0 * alpha * dy)
        put(0, 2, constant=-8.0 * alpha)
        put(1, 0, sx)
        put(1, 1, sy)
        put(1, 2, sr2)
        if preference is not None:
            put(0, 3, constant=8.0)
            put(1, 3, preference)
        values(pairs)

    # Block 0 reduces signed filters to appearance and wall-continuity cues.
    activity, dark, wall, clip, black, intra, fine, diag, arc, cavity, mid_detail = take(11)
    oe = take(4)
    coherence, tight_energy, wide_energy = take(3)
    offset, ramp, mag, linear = mlp(0)
    offset(black, 1.0)
    for a in tile:
        ramp(activity, a, 0.018, 0.078, 1.0 / 16.0)
        ramp(dark, a, 0.016, 0.052, 1.0 / 16.0)
        ramp(dark, a, 0.150, 0.240, -1.0 / 16.0)
        ramp(wall, a, 0.200, 0.400, 1.0 / 16.0)
        ramp(black, a, 0.007, 0.028, -1.0 / 16.0)
        mag(intra, mix((a, 1.0), (mu, -1.0)), 1.0 / 16.0)
    for a in micro:
        ramp(clip, a, 0.88, 0.98, 1.0 / 32.0)

    tangents = ((1, 0), (0, 1), (1, -1), (1, 1))
    for dst, group, narrow, (dr, dc) in zip(oe, orient, tight, tangents):
        for a in group:
            mag(dst, a, 1.0 / 9.0)
        for k, a in zip(matched, narrow):
            mag(tight_energy, a, 1.0 / 20.0)
            mag(wide_energy, group[k], 1.0 / 20.0)
        pairs = [
            (group[3*i + j], group[3*(i + dr) + j + dc])
            for i in range(3) for j in range(3)
            if 0 <= i + dr < 3 and 0 <= j + dc < 3
        ]
        for a, b in pairs:
            g = 0.25 / len(pairs)
            mag(coherence, mix((a, 0.5), (b, 0.5)), g)
            mag(coherence, mix((a, 0.5), (b, -0.5)), -g)

    for a in annulus:
        mag(arc, a, 1.0 / 5.0)
        ramp(cavity, a, 0.028, 0.130, 1.0 / 5.0)
    for a in band:
        mag(mid_detail, a, 1.0 / 9.0)
    for h, group in enumerate(haar):
        for a in group:
            mag(fine, a, 1.0 / 96.0)
            if h == 2:
                mag(diag, a, 1.0 / 32.0)

    # No later block reads the raw Haar bank. Clear eight of its channels
    # in the same MLP that summarizes it, making room for the new cues.
    scratch = haar[0][:8]
    for a in scratch:
        linear(a, a, -1.0)
    (black_mean, black_change, rim_change, rim_clip, drift_loss,
     wall_move, clip_move, move_support) = scratch

    # Block 1 measures local departures from the time mean and from
    # neighboring frames, with a separate frame-wide flicker estimate.
    quad = [
        avg([tile[4 * (2*i + di) + 2*j + dj] for di in range(2) for dj in range(2)])
        for i in range(2) for j in range(2)
    ]
    tq, pq, nq, to = take(4), take(4), take(4), take(4)
    orient_center = [group[4] for group in orient]
    common, = take(1)
    motion, rawmotion, rough, flicker, edgemotion = take(5)
    pool(1, "temporal", 0, list(zip(tq, quad)) + list(zip(to, orient_center)))
    for h, dst, target in ((1, pq, tprev), (2, nq, tnext)):
        put, values = attention(1, "temporal", h)
        alpha = 9.0
        put(0, 0, mix((target, 16.0 * alpha)))
        put(0, 1, constant=-8.0 * alpha)
        put(1, 0, ti)
        put(1, 1, ti2)
        values(zip(dst, quad))
    regional(1, 0, "core", [(common, mix((mu, 1.0), (avg(tq), -1.0)))])
    offset, ramp, mag, linear = mlp(1)
    for a, m, p, n in zip(quad, tq, pq, nq):
        dev = mix((a, 1.0), (m, -1.0))
        mag(rawmotion, dev, 0.25)
        mag(motion, mix((dev, 1.0), (common, -0.8)), 0.25)
        mag(rough, mix((a, 1.0), (p, -0.5), (n, -0.5)), 0.25)
    for a, m in zip(orient_center, to):
        mag(edgemotion, mix((a, 1.0), (m, -1.0)), 0.25)
    mag(flicker, common)

    # Block 2 distinguishes gradients, spread edges, grain, and dropout.
    left, right, up, down = take(4)
    grain, hole, anis, structure, sharp, shadow_l, shadow_r = take(7)
    resolved, spread, lumen_texture = take(3)
    for h, (dst, dx, dy) in enumerate(
        ((left, -1, 0), (right, 1, 0), (up, 0, -1), (down, 0, 1))
    ):
        local(2, h, 8.0, dx, dy, [(dst, mu)])

    offset, ramp, mag, linear = mlp(2)
    coarse = avg(oe)
    ramp(grain, mix((fine, 0.60), (diag, 0.40), (coarse, -0.70)), 0.024, 0.079)
    ramp(hole, mix((avg([left, right, up, down]), 1.0), (mu, -6.5)), 0.055, 0.175)
    mag(anis, mix((oe[0], 1.0), (oe[1], -1.0)), 0.5)
    mag(anis, mix((oe[2], 1.0), (oe[3], -1.0)), 0.5)
    linear(structure, mix((coarse, 0.50), (intra, 0.22), (arc, 0.10)))
    mag(structure, mix((left, 1.0), (right, -1.0)), 0.09)
    mag(structure, mix((up, 1.0), (down, -1.0)), 0.09)
    linear(sharp, mix((mid_detail, 1.0), (diag, -0.20)))
    ramp(shadow_l, mix((left, 1.0), (mu, -6.0)), 0.042, 0.158)
    ramp(shadow_r, mix((right, 1.0), (mu, -6.0)), 0.042, 0.158)
    ramp(resolved, mix((tight_energy, 1.0), (wide_energy, -0.61), (diag, -0.17)),
         0.0015, 0.025)
    ramp(spread, mix((wide_energy, 0.72), (tight_energy, -1.0)), 0.002, 0.021)
    ramp(lumen_texture, mix((fine, 1.0), (diag, 0.35), (coarse, -0.70)), 0.009, 0.042)

    # Block 3 compares regional frame summaries without requiring a view.
    core_src = (
        mu, activity, dark, wall, clip, black, structure, grain, hole, anis,
        cavity, sharp, motion, rawmotion, rough, flicker, edgemotion,
    )
    core_dst = take(len(core_src))
    (cmu, cact, cdark, cwall, cclip, cblack, cstruct, cgrain, chole, canis,
     ccavity, csharp, cmotion, craw, crough, cflicker, cedgemotion) = core_dst
    delta_act, delta_mu = take(2)
    mact, mstruct, ccoh, dact, dstruct, oact = take(6)
    regional(3, 0, "core", zip(core_dst, core_src))
    regional(3, 1, "left", [(delta_act, activity), (delta_mu, mu)])
    regional(3, 2, "right", [
        (delta_act, mix((activity, -1.0))), (delta_mu, mix((mu, -1.0))),
    ])
    regional(3, 3, "mid", [(mact, activity), (mstruct, structure), (ccoh, coherence)])
    regional(3, 4, "deep", [(dact, activity), (dstruct, structure)])
    regional(3, 5, "outer", [(oact, activity)])

    loss, bright, flat, blur, artifacts, support, wall_support, shadow_seed = take(8)
    offset, ramp, mag, linear = mlp(3)
    offset(loss, 0.69)
    ramp(loss, cact, 0.34, 0.68, -0.49)
    ramp(loss, mact, 0.32, 0.65, -0.08)
    ramp(loss, dact, 0.25, 0.57, -0.12)
    ramp(loss, cblack, 0.27, 0.58, 0.11)
    ramp(loss, chole, 0.013, 0.085, 0.12)
    for sign in (-1.0, 1.0):
        ramp(loss, mix((delta_act, sign)), 0.24, 0.57, 0.05)
        ramp(loss, mix((delta_mu, sign)), 0.095, 0.23, 0.03)

    ramp(bright, cclip, 0.006, 0.110, 0.56)
    ramp(bright, cmu, 0.32, 0.56, 0.25)
    ramp(bright, cwall, 0.46, 0.80, 0.19)
    offset(flat, 1.0)
    ramp(flat, cstruct, 0.014, 0.040, -0.72)
    ramp(flat, mstruct, 0.010, 0.035, -0.14)
    ramp(flat, dstruct, 0.010, 0.032, -0.14)
    offset(blur, 1.0)
    ramp(blur, csharp, 0.007, 0.026, -0.65)
    ramp(blur, canis, 0.004, 0.021, -0.35)
    ramp(artifacts, cgrain, 0.045, 0.34, 0.78)
    ramp(artifacts, mix((oact, 1.0), (cact, -0.80)), 0.10, 0.42, 0.22)
    ramp(support, cdark, 0.14, 0.37, 0.24)
    ramp(support, cwall, 0.055, 0.21, 0.23)
    ramp(support, ccavity, 0.08, 0.31, 0.15)
    ramp(support, cact, 0.52, 0.78, 0.20)
    ramp(support, cstruct, 0.025, 0.055, 0.18)
    ramp(wall_support, ccoh, 0.005, 0.022)
    ramp(shadow_seed, mix((shadow_l, 1.0), (shadow_r, 1.0)), 1.07, 1.80)

    # Block 4 measures freeze, flicker, and changes in near-black occupancy.
    amotion, araw, arough, aflicker, aedge = take(5)
    freeze, unstable, flicker_loss, deficit = take(4)
    pool(4, "temporal", 0, [
        (amotion, cmotion), (araw, craw), (arough, crough),
        (aflicker, cflicker), (aedge, cedgemotion),
    ])
    pool(4, "temporal", 1, [(black_mean, black)])
    offset, ramp, mag, linear = mlp(4)
    offset(freeze, 1.0)
    ramp(freeze, mix((amotion, 0.80), (aedge, 0.20)), 0.003, 0.017, -1.0)
    ramp(unstable, mix((arough, 1.0), (amotion, -0.82)), 0.014, 0.061)
    ramp(flicker_loss, mix((aflicker, 1.0), (araw, -0.25)), 0.012, 0.059)
    ramp(deficit, mix((loss, 0.36), (bright, 0.33), (flat, 0.22), (artifacts, 0.09)),
         0.36, 0.62)
    mag(black_change, mix((black, 1.0), (black_mean, -1.0)))

    # Blocks 5–6 track persistent beam-shaped shadows and changing borders.
    persistent, proximal, distal, stripe = take(4)
    pool(5, "temporal", 0, [(persistent, shadow_seed)])
    for h, (dst, dy) in enumerate(((proximal, -1.5), (distal, 1.5))):
        put, values = attention(5, "spatial", h)
        a, b = 115.0, 3.2
        put(0, 0, mix((beam, 16.0 * a)))
        put(0, 1, constant=-8.0 * a)
        put(0, 2, mix((sy, 16.0 * b)), 16.0 * b * dy)
        put(0, 3, constant=-8.0 * b)
        put(1, 0, beam)
        put(1, 1, beam2)
        put(1, 2, sy)
        put(1, 3, sy2)
        values([(dst, persistent)])
    rim_prior = mix((region["outer"], 0.40), (region["core"], 0.55))
    pool(5, "spatial", 2, [(rim_change, black_change)], rim_prior)
    offset, ramp, mag, linear = mlp(5)
    ramp(stripe, mix((persistent, 0.44), (proximal, 0.28), (distal, 0.28)), 0.43, 0.77)

    stripe_area, shadow_loss, incoherent = take(3)
    regional(6, 0, "inner", [(stripe_area, stripe)])
    pool(6, "temporal", 0, [(rim_clip, rim_change)])
    offset, ramp, mag, linear = mlp(6)
    ramp(shadow_loss, stripe_area, 0.008, 0.075)
    ramp(incoherent, mix((cgrain, 0.65), (ccoh, -7.0)), 0.05, 0.25)
    ramp(drift_loss, mix((rim_clip, 1.0), (amotion, -0.55), (aflicker, -0.60)),
         0.043, 0.115)

    # Block 7 emphasizes intermittent defects relative to their clip mean.
    tail, baseline, tail_gap = take(3)
    frame_defect = mix((loss, 0.95), (bright, 1.10), (flat, 0.75),
                       (blur, 0.50), (artifacts, 0.80))
    pool(7, "temporal", 0, [(tail, frame_defect)], mix((frame_defect, 4.8)))
    pool(7, "temporal", 1, [(baseline, frame_defect)])
    offset, ramp, mag, linear = mlp(7)
    linear(tail_gap, mix((tail, 1.0), (baseline, -1.0)))

    # Block 8 obtains light and dark references within the same neighborhood.
    hi_mu, lo_mu, nw, nd, nc, nf, na = take(7)
    interior = (region["core"], 0.35)
    local(8, 0, 0.58, 0, 0, [(hi_mu, mu)], mix((mu, 13.0), interior))
    local(8, 1, 0.58, 0, 0, [(lo_mu, mu)], mix((mu, -13.0), interior))
    local(8, 2, 0.78, 0, 0,
          [(nw, wall), (nd, dark), (nc, coherence), (nf, fine), (na, activity)],
          mix(interior))
    separation, wall_gate, dark_gate, edge_gate, live_gate = take(5)
    offset, ramp, mag, linear = mlp(8)
    ramp(separation, mix((hi_mu, 1.0), (lo_mu, -1.0)), 0.026, 0.145)
    ramp(wall_gate, nw, 0.045, 0.225)
    ramp(dark_gate, nd, 0.095, 0.355)
    ramp(edge_gate, mix((nc, 1.0), (nf, -0.13)), 0.003, 0.020)
    ramp(live_gate, na, 0.32, 0.68)

    # Block 9 tests co-located edge/contrast cues and opposite tissue flanks.
    mean_live, mean_edge, interface, weak_patch, lumen_gate, wall_context = take(6)
    flank_l, flank_r, flank_u, flank_d, lateral, axial = take(6)
    pool(9, "temporal", 0, [(mean_live, live_gate), (mean_edge, edge_gate)])
    tissue = mix((mu, 0.70), (wall, 0.16), (coherence, 0.65))
    for h, (dst, dx, dy) in enumerate((
        (flank_l, -1.5, 0.0), (flank_r, 1.5, 0.0),
        (flank_u, 0.0, -1.5), (flank_d, 0.0, 1.5),
    )):
        local(9, h, 0.90, dx, dy, [(dst, tissue)], mix(interior))

    offset, ramp, mag, linear = mlp(9)
    offset(interface, 0.32)
    linear(interface, mix((wall_gate, 0.175), (dark_gate, 0.175)))
    mag(interface, mix((wall_gate, 1.0), (dark_gate, -1.0)), -0.175, 24.0)
    ramp(interface, mix((separation, 1.0), (edge_gate, 1.0), (live_gate, 0.45),
                        (wall_gate, 0.38), (dark_gate, 0.38)), 1.25, 2.80, 0.65)
    ramp(weak_patch, mix((mean_live, -0.72), (mean_edge, -0.28)), -0.60, -0.18)
    ramp(lumen_gate, mix((dark, 1.0), (black, -0.58), (wall, -0.72),
                         (nd, 0.27), (separation, 0.20)), 0.60, 0.98)
    ramp(wall_context, mix((wall_gate, 0.42), (separation, 0.35),
                           (edge_gate, 0.23)), 0.17, 0.70)
    for dst, a, b in ((lateral, flank_l, flank_r), (axial, flank_u, flank_d)):
        linear(dst, mix((a, 0.50), (b, 0.50)))
        mag(dst, mix((a, 1.0), (b, -1.0)), -0.38, 36.0)

    # Block 10 pools visibility by depth and localizes edge motion to
    # plausible interfaces. Dark-negative-space clutter is a separate cue.
    i_core, i_mid, i_deep, dead_far, weak_depth, soft_edges = take(6)
    rsharp, rspread, cavity_clutter = take(3)
    enclosed, = take(1)
    regional(10, 0, "core", [(i_core, interface)])
    regional(10, 1, "mid", [(i_mid, interface)])
    regional(10, 2, "inner_deep", [(i_deep, interface), (dead_far, weak_patch)])
    pool(10, "spatial", 3, [(rsharp, resolved), (rspread, spread), (wall_move, edgemotion)],
         mix((region["core"], 1.0), (wall_context, 2.15)))
    offset, ramp, mag, linear = mlp(10)
    ramp(weak_depth, dead_far, 0.32, 0.72, 0.32)
    ramp(weak_depth, mix((mact, 1.0), (dact, -1.45)), 0.14, 0.49, 0.35)
    ramp(weak_depth, mix((mstruct, 1.0), (dstruct, -1.65)), 0.010, 0.038, 0.33)
    ramp(soft_edges, mix((cstruct, 0.34), (csharp, -1.0)), 0.003, 0.018)
    linear(cavity_clutter, mix((lumen_gate, 0.50), (lumen_texture, 0.50)))
    mag(cavity_clutter, mix((lumen_gate, 1.0), (lumen_texture, -1.0)), -0.50, 40.0)
    for side in (lateral, axial):
        ramp(enclosed, mix((side, 1.0), (mu, -0.90), (lumen_gate, 0.085),
                           (dark, 0.030), (black, -0.090), (lumen_texture, -0.025)),
             0.090, 0.225, 0.50)

    # Block 11 blends average and low-visibility frames, and tests for
    # excess edge motion at walls relative to the same clip's interior.
    vis_avg, vis_low, depth_avg, anatomy, penetration = take(5)
    resolved_avg, clutter_area, resolution, clutter_loss = take(4)
    enclosed_area, chamber_support = take(2)
    visibility = mix((i_core, 0.65), (i_mid, 0.25), (i_deep, 0.10))
    pool(11, "temporal", 0, [
        (vis_avg, visibility), (depth_avg, weak_depth),
        (resolved_avg, mix((rsharp, 1.0), (rspread, -0.65))),
        (clip_move, mix((wall_move, 1.0), (cedgemotion, -1.08))),
    ])
    pool(11, "temporal", 1, [(vis_low, visibility)], mix((visibility, -4.0)))
    regional(11, 0, "inner", [(clutter_area, cavity_clutter)])
    regional(11, 1, "core", [(enclosed_area, enclosed)])
    offset, ramp, mag, linear = mlp(11)
    offset(anatomy, -0.48)
    ramp(anatomy, mix((vis_avg, 0.78), (vis_low, 0.22)), 0.46, 0.89)
    ramp(penetration, depth_avg, 0.29, 0.72)
    offset(resolution, -0.38)
    ramp(resolution, resolved_avg, 0.055, 0.44)
    ramp(clutter_loss, clutter_area, 0.035, 0.17)
    offset(chamber_support, -0.30)
    ramp(chamber_support, enclosed_area, 0.025, 0.16)
    offset(move_support, -0.20)
    ramp(move_support, clip_move, 0.0015, 0.014)

    # Symmetric rows give equal norms. The bias sets a heuristic operating
    # threshold; the softmax scores are not clinically calibrated probabilities.
    score = mix(
        (support, 0.95), (loss, -1.27), (bright, -1.75), (flat, -1.25),
        (blur, -0.96), (artifacts, -1.65), (freeze, -0.66), (unstable, -0.26),
        (flicker_loss, -0.37), (deficit, -0.60), (wall_support, 0.13),
        (shadow_loss, -0.42), (incoherent, -0.20), (tail_gap, -0.64),
        (anatomy, 0.42), (penetration, -0.20), (soft_edges, -0.12),
        (resolution, 0.24), (clutter_loss, -0.22), (chamber_support, 0.16),
        (drift_loss, -0.24), (move_support, 0.16),
    )
    w = sd["heads.quality.weight"]
    row(w, 0, score, 0.5)   # good
    row(w, 1, score, -0.5)  # bad
    sd["heads.quality.bias"][:] = (0.135, -0.135)

    assert channel == D
    assert sum(a.size for a in sd.values()) == 28_552_322
    return sd
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `quality`: balanced accuracy 0.619 (chance 0.500), accuracy 0.619
AUROC of your `bad` probability: 0.661 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.650                          85
bad              0.588                          75
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      52            28
bad                       33            47
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build deterministic, untrained TimeSformer weights for B-mode quality."""
    # The chamber cue modestly improved ranking but hurt the operating point.
    # Keep it at lower weight. Add two bounded motion cues: changing sector
    # borders count against quality, while motion concentrated near resolved
    # interfaces provides weak support. Neither cue assumes a heart rate.
    D, FF, DH = 384, 1536, 64
    sd = {
        "pos_spatial": np.zeros((196, D), dtype=np.float32),
        "pos_temporal": np.zeros((16, D), dtype=np.float32),
    }

    def affine(name, n_out, n_in):
        sd[name + ".weight"] = np.zeros((n_out, n_in), dtype=np.float32)
        sd[name + ".bias"] = np.zeros(n_out, dtype=np.float32)

    affine("patch_embed", D, 256)
    for b in range(12):
        for axis in ("temporal", "spatial"):
            p = f"blocks.{b}.attn_{axis}"
            affine(p + ".qkv", 3 * D, D)
            affine(p + ".proj", D, D)
        affine(f"blocks.{b}.fc1", FF, D)
        affine(f"blocks.{b}.fc2", D, FF)
    affine("heads.quality", 2, D)

    channel = 0

    def take(n):
        nonlocal channel
        first = channel
        channel += n
        assert channel <= D
        return list(range(first, channel))

    def mix(*terms):
        out = {}
        for a, gain in terms:
            items = ((a, 1.0),) if isinstance(a, int) else a.items()
            for j, v in items:
                out[j] = out.get(j, 0.0) + gain * v
        return out

    def avg(xs):
        return mix(*((a, 1.0 / len(xs)) for a in xs))

    def row(w, i, a, gain=1.0):
        items = ((a, 1.0),) if isinstance(a, int) else a.items()
        for j, v in items:
            w[i, j] = gain * v

    def mlp(b):
        p = f"blocks.{b}"
        w1, b1 = sd[p + ".fc1.weight"], sd[p + ".fc1.bias"]
        w2, b2 = sd[p + ".fc2.weight"], sd[p + ".fc2.bias"]
        n = 0

        def unit(dst, a, scale, bias, weight):
            nonlocal n
            assert n < FF
            row(w1, n, a, scale)
            b1[n] = bias
            w2[dst, n] = weight
            n += 1

        def offset(dst, value):
            b2[dst] += value

        def ramp(dst, a, lo, hi, weight=1.0):
            # A pair of GELU hinges approximates a bounded linear ramp.
            s = 8.0 / (hi - lo)
            unit(dst, a, s, -s * lo, weight / 8.0)
            unit(dst, a, s, -s * hi, -weight / 8.0)

        def magnitude(dst, a, weight=1.0, sharpness=90.0):
            unit(dst, a, sharpness, 0.0, weight / sharpness)
            unit(dst, a, -sharpness, 0.0, weight / sharpness)

        def linear(dst, a, weight=1.0):
            # GELU(z) - GELU(-z) = z.
            unit(dst, a, 1.0, 0.0, weight)
            unit(dst, a, -1.0, 0.0, -weight)

        return offset, ramp, magnitude, linear

    def attention(b, axis, h):
        p = f"blocks.{b}.attn_{axis}"
        w, bias = sd[p + ".qkv.weight"], sd[p + ".qkv.bias"]
        proj = sd[p + ".proj.weight"]

        def put(part, slot, a=None, constant=0.0):
            i = part * D + h * DH + slot
            if a is not None:
                row(w, i, a)
            bias[i] = constant

        def values(pairs):
            for slot, (dst, a) in enumerate(pairs):
                assert slot < DH
                put(2, slot, a)
                proj[dst, h * DH + slot] = 1.0

        return put, values

    def pool(b, axis, h, pairs, key=None):
        put, values = attention(b, axis, h)
        if key is not None:
            put(0, 0, constant=8.0)
            put(1, 0, key)
        values(pairs)

    # Patch filters: luminance, two scales of directional gradients,
    # dark-center/bright-ring contrast, mid-band detail, and fine speckle.
    mu, = take(1)
    tile = take(16)
    orient = [take(9) for _ in range(4)]
    tight = [take(5) for _ in range(4)]
    annulus = take(5)
    band = take(9)
    haar = [take(32) for _ in range(3)]
    micro = take(32)

    Y, X = np.mgrid[0:16, 0:16]
    pe = sd["patch_embed.weight"]

    def filt(dst, a):
        pe[dst] = a.reshape(-1)

    def normalized(a):
        return a / a.sum()

    def balanced(a):
        return normalized(np.maximum(a, 0.0)) - normalized(np.maximum(-a, 0.0))

    pe[mu] = 1.0 / 256.0
    for i in range(4):
        for j in range(4):
            pe[tile[4 * i + j]].reshape(16, 16)[
                4 * i:4 * i + 4, 4 * j:4 * j + 4
            ] = 1.0 / 16.0

    u = 1.0 / np.sqrt(2.0)
    dirs = ((1.0, 0.0), (0.0, 1.0), (u, u), (u, -u))
    sites = [(y, x) for y in (3.5, 7.5, 11.5) for x in (3.5, 7.5, 11.5)]
    matched = (1, 3, 4, 5, 7)
    for k, (y, x) in enumerate(sites):
        dx, dy = X - x, Y - y
        r2 = dx * dx + dy * dy
        envelope = np.exp(-r2 / (2.0 * 2.6**2))
        for d, (vx, vy) in enumerate(dirs):
            n = vx * dx + vy * dy
            filt(orient[d][k], balanced(n * envelope))
            if k in matched:
                s = -vy * dx + vx * dy
                env = np.exp(-0.5 * ((n / 1.25)**2 + (s / 2.6)**2))
                filt(tight[d][matched.index(k)], balanced(n * env))
        a = normalized(np.exp(-r2 / (2.0 * 0.95**2)))
        b = normalized(np.exp(-r2 / (2.0 * 2.15**2)))
        filt(band[k], balanced(a - b))

    centers = ((7.5, 7.5), (4.5, 4.5), (4.5, 10.5), (10.5, 4.5), (10.5, 10.5))
    for dst, (y, x) in zip(annulus, centers):
        r = np.sqrt((X - x)**2 + (Y - y)**2)
        ring = normalized(np.exp(-0.5 * ((r - 3.7) / 0.9)**2))
        center = normalized(np.exp(-0.5 * (r / 1.55)**2))
        filt(dst, balanced(ring - center))

    masks = 0.5 * np.array(
        [[[1, -1], [1, -1]], [[1, 1], [-1, -1]], [[1, -1], [-1, 1]]],
        dtype=np.float32,
    )
    cells = [(i, j) for i in range(8) for j in range(8) if (i + j) % 2 == 0]
    for k, (i, j) in enumerate(cells):
        ys, xs = slice(2 * i, 2 * i + 2), slice(2 * j, 2 * j + 2)
        pe[micro[k]].reshape(16, 16)[ys, xs] = 0.25
        for h in range(3):
            pe[haar[h][k]].reshape(16, 16)[ys, xs] = masks[h]

    sx, sy, sr2, sy2, beam, beam2 = take(6)
    names = ("core", "left", "right", "mid", "deep", "outer", "inner", "inner_deep")
    region = dict(zip(names, take(len(names))))
    ti, ti2, tprev, tnext = take(4)
    rr, cc = np.mgrid[0:14, 0:14]
    x, y = cc.ravel() - 6.5, rr.ravel() - 6.5
    depth = rr.ravel()
    angle = x / (depth + 3.0)

    def sigmoid(z):
        return 1.0 / (1.0 + np.exp(-z))

    core = (
        np.exp(-0.5 * (x / (1.2 + 0.28 * (depth + 0.5)))**2)
        * sigmoid((depth - 1.25) / 0.92)
        * sigmoid((12.55 - depth) / 0.80)
    )
    inner = core * np.exp(-0.5 * (angle / 0.34)**2) * sigmoid((depth - 2.2) / 0.80)
    deep_prior = np.exp(-0.5 * ((depth - 10.2) / 1.9)**2)
    priors = (
        core,
        core * sigmoid(-x / 1.05),
        core * sigmoid(x / 1.05),
        core * np.exp(-0.5 * ((depth - 6.4) / 2.15)**2),
        core * deep_prior,
        sigmoid((np.abs(x) - (1.25 + 0.55 * depth)) / 0.62)
        * sigmoid((11.4 - depth) / 1.05) * sigmoid((depth - 0.3) / 0.85),
        inner,
        inner * deep_prior,
    )
    ps = sd["pos_spatial"]
    ps[:, sx], ps[:, sy], ps[:, sr2], ps[:, sy2] = x, y, x*x + y*y, y*y
    ps[:, beam], ps[:, beam2] = angle, angle**2
    for name, a in zip(names, priors):
        ps[:, region[name]] = np.log(np.maximum(a, 1e-6))

    t = np.arange(16, dtype=np.float32) - 7.5
    pt = sd["pos_temporal"]
    pt[:, ti], pt[:, ti2] = t, t*t
    pt[:, tprev] = np.maximum(t - 1.0, -7.5)
    pt[:, tnext] = np.minimum(t + 1.0, 7.5)

    def regional(b, h, name, pairs):
        pool(b, "spatial", h, pairs, region[name])

    def local(b, h, alpha, dx, dy, pairs, preference=None):
        # Logits are proportional to negative squared distance from
        # (query_x + dx, query_y + dy), plus an optional key preference.
        put, values = attention(b, "spatial", h)
        put(0, 0, mix((sx, 16.0 * alpha)), 16.0 * alpha * dx)
        put(0, 1, mix((sy, 16.0 * alpha)), 16.0 * alpha * dy)
        put(0, 2, constant=-8.0 * alpha)
        put(1, 0, sx)
        put(1, 1, sy)
        put(1, 2, sr2)
        if preference is not None:
            put(0, 3, constant=8.0)
            put(1, 3, preference)
        values(pairs)

    # Block 0 reduces signed filters to appearance and wall-continuity cues.
    activity, dark, wall, clip, black, intra, fine, diag, arc, cavity, mid_detail = take(11)
    oe = take(4)
    coherence, tight_energy, wide_energy = take(3)
    offset, ramp, mag, linear = mlp(0)
    offset(black, 1.0)
    for a in tile:
        ramp(activity, a, 0.018, 0.078, 1.0 / 16.0)
        ramp(dark, a, 0.016, 0.052, 1.0 / 16.0)
        ramp(dark, a, 0.150, 0.240, -1.0 / 16.0)
        ramp(wall, a, 0.200, 0.400, 1.0 / 16.0)
        ramp(black, a, 0.007, 0.028, -1.0 / 16.0)
        mag(intra, mix((a, 1.0), (mu, -1.0)), 1.0 / 16.0)
    for a in micro:
        ramp(clip, a, 0.88, 0.98, 1.0 / 32.0)

    tangents = ((1, 0), (0, 1), (1, -1), (1, 1))
    for dst, group, narrow, (dr, dc) in zip(oe, orient, tight, tangents):
        for a in group:
            mag(dst, a, 1.0 / 9.0)
        for k, a in zip(matched, narrow):
            mag(tight_energy, a, 1.0 / 20.0)
            mag(wide_energy, group[k], 1.0 / 20.0)
        pairs = [
            (group[3*i + j], group[3*(i + dr) + j + dc])
            for i in range(3) for j in range(3)
            if 0 <= i + dr < 3 and 0 <= j + dc < 3
        ]
        for a, b in pairs:
            g = 0.25 / len(pairs)
            mag(coherence, mix((a, 0.5), (b, 0.5)), g)
            mag(coherence, mix((a, 0.5), (b, -0.5)), -g)

    for a in annulus:
        mag(arc, a, 1.0 / 5.0)
        ramp(cavity, a, 0.028, 0.130, 1.0 / 5.0)
    for a in band:
        mag(mid_detail, a, 1.0 / 9.0)
    for h, group in enumerate(haar):
        for a in group:
            mag(fine, a, 1.0 / 96.0)
            if h == 2:
                mag(diag, a, 1.0 / 32.0)

    # No later block reads the raw Haar bank. Clear eight of its channels
    # in the same MLP that summarizes it, making room for the new cues.
    scratch = haar[0][:8]
    for a in scratch:
        linear(a, a, -1.0)
    (black_mean, black_change, rim_change, rim_clip, drift_loss,
     wall_move, clip_move, move_support) = scratch

    # Block 1 measures local departures from the time mean and from
    # neighboring frames, with a separate frame-wide flicker estimate.
    quad = [
        avg([tile[4 * (2*i + di) + 2*j + dj] for di in range(2) for dj in range(2)])
        for i in range(2) for j in range(2)
    ]
    tq, pq, nq, to = take(4), take(4), take(4), take(4)
    orient_center = [group[4] for group in orient]
    common, = take(1)
    motion, rawmotion, rough, flicker, edgemotion = take(5)
    pool(1, "temporal", 0, list(zip(tq, quad)) + list(zip(to, orient_center)))
    for h, dst, target in ((1, pq, tprev), (2, nq, tnext)):
        put, values = attention(1, "temporal", h)
        alpha = 9.0
        put(0, 0, mix((target, 16.0 * alpha)))
        put(0, 1, constant=-8.0 * alpha)
        put(1, 0, ti)
        put(1, 1, ti2)
        values(zip(dst, quad))
    regional(1, 0, "core", [(common, mix((mu, 1.0), (avg(tq), -1.0)))])
    offset, ramp, mag, linear = mlp(1)
    for a, m, p, n in zip(quad, tq, pq, nq):
        dev = mix((a, 1.0), (m, -1.0))
        mag(rawmotion, dev, 0.25)
        mag(motion, mix((dev, 1.0), (common, -0.8)), 0.25)
        mag(rough, mix((a, 1.0), (p, -0.5), (n, -0.5)), 0.25)
    for a, m in zip(orient_center, to):
        mag(edgemotion, mix((a, 1.0), (m, -1.0)), 0.25)
    mag(flicker, common)

    # Block 2 distinguishes gradients, spread edges, grain, and dropout.
    left, right, up, down = take(4)
    grain, hole, anis, structure, sharp, shadow_l, shadow_r = take(7)
    resolved, spread, lumen_texture = take(3)
    for h, (dst, dx, dy) in enumerate(
        ((left, -1, 0), (right, 1, 0), (up, 0, -1), (down, 0, 1))
    ):
        local(2, h, 8.0, dx, dy, [(dst, mu)])

    offset, ramp, mag, linear = mlp(2)
    coarse = avg(oe)
    ramp(grain, mix((fine, 0.60), (diag, 0.40), (coarse, -0.70)), 0.024, 0.079)
    ramp(hole, mix((avg([left, right, up, down]), 1.0), (mu, -6.5)), 0.055, 0.175)
    mag(anis, mix((oe[0], 1.0), (oe[1], -1.0)), 0.5)
    mag(anis, mix((oe[2], 1.0), (oe[3], -1.0)), 0.5)
    linear(structure, mix((coarse, 0.50), (intra, 0.22), (arc, 0.10)))
    mag(structure, mix((left, 1.0), (right, -1.0)), 0.09)
    mag(structure, mix((up, 1.0), (down, -1.0)), 0.09)
    linear(sharp, mix((mid_detail, 1.0), (diag, -0.20)))
    ramp(shadow_l, mix((left, 1.0), (mu, -6.0)), 0.042, 0.158)
    ramp(shadow_r, mix((right, 1.0), (mu, -6.0)), 0.042, 0.158)
    ramp(resolved, mix((tight_energy, 1.0), (wide_energy, -0.61), (diag, -0.17)),
         0.0015, 0.025)
    ramp(spread, mix((wide_energy, 0.72), (tight_energy, -1.0)), 0.002, 0.021)
    ramp(lumen_texture, mix((fine, 1.0), (diag, 0.35), (coarse, -0.70)), 0.009, 0.042)

    # Block 3 compares regional frame summaries without requiring a view.
    core_src = (
        mu, activity, dark, wall, clip, black, structure, grain, hole, anis,
        cavity, sharp, motion, rawmotion, rough, flicker, edgemotion,
    )
    core_dst = take(len(core_src))
    (cmu, cact, cdark, cwall, cclip, cblack, cstruct, cgrain, chole, canis,
     ccavity, csharp, cmotion, craw, crough, cflicker, cedgemotion) = core_dst
    delta_act, delta_mu = take(2)
    mact, mstruct, ccoh, dact, dstruct, oact = take(6)
    regional(3, 0, "core", zip(core_dst, core_src))
    regional(3, 1, "left", [(delta_act, activity), (delta_mu, mu)])
    regional(3, 2, "right", [
        (delta_act, mix((activity, -1.0))), (delta_mu, mix((mu, -1.0))),
    ])
    regional(3, 3, "mid", [(mact, activity), (mstruct, structure), (ccoh, coherence)])
    regional(3, 4, "deep", [(dact, activity), (dstruct, structure)])
    regional(3, 5, "outer", [(oact, activity)])

    loss, bright, flat, blur, artifacts, support, wall_support, shadow_seed = take(8)
    offset, ramp, mag, linear = mlp(3)
    offset(loss, 0.69)
    ramp(loss, cact, 0.34, 0.68, -0.49)
    ramp(loss, mact, 0.32, 0.65, -0.08)
    ramp(loss, dact, 0.25, 0.57, -0.12)
    ramp(loss, cblack, 0.27, 0.58, 0.11)
    ramp(loss, chole, 0.013, 0.085, 0.12)
    for sign in (-1.0, 1.0):
        ramp(loss, mix((delta_act, sign)), 0.24, 0.57, 0.05)
        ramp(loss, mix((delta_mu, sign)), 0.095, 0.23, 0.03)

    ramp(bright, cclip, 0.006, 0.110, 0.56)
    ramp(bright, cmu, 0.32, 0.56, 0.25)
    ramp(bright, cwall, 0.46, 0.80, 0.19)
    offset(flat, 1.0)
    ramp(flat, cstruct, 0.014, 0.040, -0.72)
    ramp(flat, mstruct, 0.010, 0.035, -0.14)
    ramp(flat, dstruct, 0.010, 0.032, -0.14)
    offset(blur, 1.0)
    ramp(blur, csharp, 0.007, 0.026, -0.65)
    ramp(blur, canis, 0.004, 0.021, -0.35)
    ramp(artifacts, cgrain, 0.045, 0.34, 0.78)
    ramp(artifacts, mix((oact, 1.0), (cact, -0.80)), 0.10, 0.42, 0.22)
    ramp(support, cdark, 0.14, 0.37, 0.24)
    ramp(support, cwall, 0.055, 0.21, 0.23)
    ramp(support, ccavity, 0.08, 0.31, 0.15)
    ramp(support, cact, 0.52, 0.78, 0.20)
    ramp(support, cstruct, 0.025, 0.055, 0.18)
    ramp(wall_support, ccoh, 0.005, 0.022)
    ramp(shadow_seed, mix((shadow_l, 1.0), (shadow_r, 1.0)), 1.07, 1.80)

    # Block 4 measures freeze, flicker, and changes in near-black occupancy.
    amotion, araw, arough, aflicker, aedge = take(5)
    freeze, unstable, flicker_loss, deficit = take(4)
    pool(4, "temporal", 0, [
        (amotion, cmotion), (araw, craw), (arough, crough),
        (aflicker, cflicker), (aedge, cedgemotion),
    ])
    pool(4, "temporal", 1, [(black_mean, black)])
    offset, ramp, mag, linear = mlp(4)
    offset(freeze, 1.0)
    ramp(freeze, mix((amotion, 0.80), (aedge, 0.20)), 0.003, 0.017, -1.0)
    ramp(unstable, mix((arough, 1.0), (amotion, -0.82)), 0.014, 0.061)
    ramp(flicker_loss, mix((aflicker, 1.0), (araw, -0.25)), 0.012, 0.059)
    ramp(deficit, mix((loss, 0.36), (bright, 0.33), (flat, 0.22), (artifacts, 0.09)),
         0.36, 0.62)
    mag(black_change, mix((black, 1.0), (black_mean, -1.0)))

    # Blocks 5–6 track persistent beam-shaped shadows and changing borders.
    persistent, proximal, distal, stripe = take(4)
    pool(5, "temporal", 0, [(persistent, shadow_seed)])
    for h, (dst, dy) in enumerate(((proximal, -1.5), (distal, 1.5))):
        put, values = attention(5, "spatial", h)
        a, b = 115.0, 3.2
        put(0, 0, mix((beam, 16.0 * a)))
        put(0, 1, constant=-8.0 * a)
        put(0, 2, mix((sy, 16.0 * b)), 16.0 * b * dy)
        put(0, 3, constant=-8.0 * b)
        put(1, 0, beam)
        put(1, 1, beam2)
        put(1, 2, sy)
        put(1, 3, sy2)
        values([(dst, persistent)])
    rim_prior = mix((region["outer"], 0.40), (region["core"], 0.55))
    pool(5, "spatial", 2, [(rim_change, black_change)], rim_prior)
    offset, ramp, mag, linear = mlp(5)
    ramp(stripe, mix((persistent, 0.44), (proximal, 0.28), (distal, 0.28)), 0.43, 0.77)

    stripe_area, shadow_loss, incoherent = take(3)
    regional(6, 0, "inner", [(stripe_area, stripe)])
    pool(6, "temporal", 0, [(rim_clip, rim_change)])
    offset, ramp, mag, linear = mlp(6)
    ramp(shadow_loss, stripe_area, 0.008, 0.075)
    ramp(incoherent, mix((cgrain, 0.65), (ccoh, -7.0)), 0.05, 0.25)
    ramp(drift_loss, mix((rim_clip, 1.0), (amotion, -0.55), (aflicker, -0.60)),
         0.043, 0.115)

    # Block 7 emphasizes intermittent defects relative to their clip mean.
    tail, baseline, tail_gap = take(3)
    frame_defect = mix((loss, 0.95), (bright, 1.10), (flat, 0.75),
                       (blur, 0.50), (artifacts, 0.80))
    pool(7, "temporal", 0, [(tail, frame_defect)], mix((frame_defect, 4.8)))
    pool(7, "temporal", 1, [(baseline, frame_defect)])
    offset, ramp, mag, linear = mlp(7)
    linear(tail_gap, mix((tail, 1.0), (baseline, -1.0)))

    # Block 8 obtains light and dark references within the same neighborhood.
    hi_mu, lo_mu, nw, nd, nc, nf, na = take(7)
    interior = (region["core"], 0.35)
    local(8, 0, 0.58, 0, 0, [(hi_mu, mu)], mix((mu, 13.0), interior))
    local(8, 1, 0.58, 0, 0, [(lo_mu, mu)], mix((mu, -13.0), interior))
    local(8, 2, 0.78, 0, 0,
          [(nw, wall), (nd, dark), (nc, coherence), (nf, fine), (na, activity)],
          mix(interior))
    separation, wall_gate, dark_gate, edge_gate, live_gate = take(5)
    offset, ramp, mag, linear = mlp(8)
    ramp(separation, mix((hi_mu, 1.0), (lo_mu, -1.0)), 0.026, 0.145)
    ramp(wall_gate, nw, 0.045, 0.225)
    ramp(dark_gate, nd, 0.095, 0.355)
    ramp(edge_gate, mix((nc, 1.0), (nf, -0.13)), 0.003, 0.020)
    ramp(live_gate, na, 0.32, 0.68)

    # Block 9 tests co-located edge/contrast cues and opposite tissue flanks.
    mean_live, mean_edge, interface, weak_patch, lumen_gate, wall_context = take(6)
    flank_l, flank_r, flank_u, flank_d, lateral, axial = take(6)
    pool(9, "temporal", 0, [(mean_live, live_gate), (mean_edge, edge_gate)])
    tissue = mix((mu, 0.70), (wall, 0.16), (coherence, 0.65))
    for h, (dst, dx, dy) in enumerate((
        (flank_l, -1.5, 0.0), (flank_r, 1.5, 0.0),
        (flank_u, 0.0, -1.5), (flank_d, 0.0, 1.5),
    )):
        local(9, h, 0.90, dx, dy, [(dst, tissue)], mix(interior))

    offset, ramp, mag, linear = mlp(9)
    offset(interface, 0.32)
    linear(interface, mix((wall_gate, 0.175), (dark_gate, 0.175)))
    mag(interface, mix((wall_gate, 1.0), (dark_gate, -1.0)), -0.175, 24.0)
    ramp(interface, mix((separation, 1.0), (edge_gate, 1.0), (live_gate, 0.45),
                        (wall_gate, 0.38), (dark_gate, 0.38)), 1.25, 2.80, 0.65)
    ramp(weak_patch, mix((mean_live, -0.72), (mean_edge, -0.28)), -0.60, -0.18)
    ramp(lumen_gate, mix((dark, 1.0), (black, -0.58), (wall, -0.72),
                         (nd, 0.27), (separation, 0.20)), 0.60, 0.98)
    ramp(wall_context, mix((wall_gate, 0.42), (separation, 0.35),
                           (edge_gate, 0.23)), 0.17, 0.70)
    for dst, a, b in ((lateral, flank_l, flank_r), (axial, flank_u, flank_d)):
        linear(dst, mix((a, 0.50), (b, 0.50)))
        mag(dst, mix((a, 1.0), (b, -1.0)), -0.38, 36.0)

    # Block 10 pools visibility by depth and localizes edge motion to
    # plausible interfaces. Dark-negative-space clutter is a separate cue.
    i_core, i_mid, i_deep, dead_far, weak_depth, soft_edges = take(6)
    rsharp, rspread, cavity_clutter = take(3)
    enclosed, = take(1)
    regional(10, 0, "core", [(i_core, interface)])
    regional(10, 1, "mid", [(i_mid, interface)])
    regional(10, 2, "inner_deep", [(i_deep, interface), (dead_far, weak_patch)])
    pool(10, "spatial", 3, [(rsharp, resolved), (rspread, spread), (wall_move, edgemotion)],
         mix((region["core"], 1.0), (wall_context, 2.15)))
    offset, ramp, mag, linear = mlp(10)
    ramp(weak_depth, dead_far, 0.32, 0.72, 0.32)
    ramp(weak_depth, mix((mact, 1.0), (dact, -1.45)), 0.14, 0.49, 0.35)
    ramp(weak_depth, mix((mstruct, 1.0), (dstruct, -1.65)), 0.010, 0.038, 0.33)
    ramp(soft_edges, mix((cstruct, 0.34), (csharp, -1.0)), 0.003, 0.018)
    linear(cavity_clutter, mix((lumen_gate, 0.50), (lumen_texture, 0.50)))
    mag(cavity_clutter, mix((lumen_gate, 1.0), (lumen_texture, -1.0)), -0.50, 40.0)
    for side in (lateral, axial):
        ramp(enclosed, mix((side, 1.0), (mu, -0.90), (lumen_gate, 0.085),
                           (dark, 0.030), (black, -0.090), (lumen_texture, -0.025)),
             0.090, 0.225, 0.50)

    # Block 11 blends average and low-visibility frames, and tests for
    # excess edge motion at walls relative to the same clip's interior.
    vis_avg, vis_low, depth_avg, anatomy, penetration = take(5)
    resolved_avg, clutter_area, resolution, clutter_loss = take(4)
    enclosed_area, chamber_support = take(2)
    visibility = mix((i_core, 0.65), (i_mid, 0.25), (i_deep, 0.10))
    pool(11, "temporal", 0, [
        (vis_avg, visibility), (depth_avg, weak_depth),
        (resolved_avg, mix((rsharp, 1.0), (rspread, -0.65))),
        (clip_move, mix((wall_move, 1.0), (cedgemotion, -1.08))),
    ])
    pool(11, "temporal", 1, [(vis_low, visibility)], mix((visibility, -4.0)))
    regional(11, 0, "inner", [(clutter_area, cavity_clutter)])
    regional(11, 1, "core", [(enclosed_area, enclosed)])
    offset, ramp, mag, linear = mlp(11)
    offset(anatomy, -0.48)
    ramp(anatomy, mix((vis_avg, 0.78), (vis_low, 0.22)), 0.46, 0.89)
    ramp(penetration, depth_avg, 0.29, 0.72)
    offset(resolution, -0.38)
    ramp(resolution, resolved_avg, 0.055, 0.44)
    ramp(clutter_loss, clutter_area, 0.035, 0.17)
    offset(chamber_support, -0.30)
    ramp(chamber_support, enclosed_area, 0.025, 0.16)
    offset(move_support, -0.20)
    ramp(move_support, clip_move, 0.0015, 0.014)

    # Symmetric rows give equal norms. The bias sets a heuristic operating
    # threshold; the softmax scores are not clinically calibrated probabilities.
    score = mix(
        (support, 0.95), (loss, -1.27), (bright, -1.75), (flat, -1.25),
        (blur, -0.96), (artifacts, -1.65), (freeze, -0.66), (unstable, -0.26),
        (flicker_loss, -0.37), (deficit, -0.60), (wall_support, 0.13),
        (shadow_loss, -0.42), (incoherent, -0.20), (tail_gap, -0.64),
        (anatomy, 0.42), (penetration, -0.20), (soft_edges, -0.12),
        (resolution, 0.24), (clutter_loss, -0.22), (chamber_support, 0.16),
        (drift_loss, -0.24), (move_support, 0.16),
    )
    w = sd["heads.quality.weight"]
    row(w, 0, score, 0.5)   # good
    row(w, 1, score, -0.5)  # bad
    sd["heads.quality.bias"][:] = (0.135, -0.135)

    assert channel == D
    assert sum(a.size for a in sd.values()) == 28_552_322
    return sd
```

</details>
