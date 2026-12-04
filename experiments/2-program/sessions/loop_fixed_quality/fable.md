# Programming · loop_fixed_quality · Claude Fable 5.2

|  |  |
|---|---|
| Experiment | loop_fixed_quality |
| Arm / run | fable_20261126T060808Z_53fed6 |
| Writer | Claude Fable 5.2 |
| Task | quality |

## Test AUROC by round

The round marked * had the best validation AUROC.

| Test set | Round | AUROC |
|---|---|---|
| quality_camus | 0 | 0.66 |
| quality_camus | 1 | 0.64 |
| quality_camus | 2 | 0.44 |
| quality_camus | 3 | 0.60 |
| quality_camus | 4 * | 0.64 |
| quality_camus | 5 | 0.64 |
| quality_private | 0 | 0.65 |
| quality_private | 1 | 0.75 |
| quality_private | 2 | 0.35 |
| quality_private | 3 | 0.69 |
| quality_private | 4 * | 0.77 |
| quality_private | 5 | 0.77 |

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

I have not executed this code or tested it on any clips, and every decision threshold in it is a hand estimate from the stated intensity ranges (walls ~0.25-0.85, cavities ~0.02-0.18).

**Design**

- **Patch embedding:** 17 within-patch filters: mean, horizontal/vertical/±45° half-difference edges, centre-surround, bars, ring, saddle, and noise-normalised fine filters (checkerboard, period-2/4/8 stripes). Position is carried as one-hot row, column, time and a prior sector-cone mask.
- **Block 0:**
  - Temporal attention gives the temporal mean and the next frame of each feature.
  - Spatial attention gives the frame mean, sector mean, mirrored patch (left-right symmetry), row and column means within the sector, and 3×3 neighbourhood mean.
  - The MLP forms |·| energies: contrast, asymmetry, motion `|x − mean_t x|`, flicker, edge, texture and noise energy, persistent edges of the temporal-mean image, and dark/bright/saturated indicators.
- **Block 1:** temporal mean, then sector-pooled clip statistics; the MLP adds second-order local features (edge above the noise floor, haze, gain flicker, wall next to cavity).
- **Block 2:** pools those and converts everything into saturating votes in [−1, 1] or one-sided penalties in [0, 1].
- **Block 3:** weighted vote sum plus vetoes for heavy noise, no bright tissue, a dim image or an empty sector, written to one score channel Q.
- **Blocks 4-11:** all zeros, so they act as identity.
- **Head:** symmetric ±0.5·Q with zero biases, so neither class wins by default.

Signs follow the convention that dark cavities next to bright walls, strong edges and low noise mean good; haze, noise, dropout and saturation mean bad.

```python
import numpy as np
import math


def build_weights():
    D, NH, DH, FF, NL, GR, T, PS = 384, 6, 64, 1536, 12, 14, 16, 16
    W = {}
    W['pos_spatial'] = np.zeros((GR * GR, D), np.float32)
    W['pos_temporal'] = np.zeros((T, D), np.float32)
    W['patch_embed.weight'] = np.zeros((D, PS * PS), np.float32)
    W['patch_embed.bias'] = np.zeros(D, np.float32)
    for b in range(NL):
        p = 'blocks.%d.' % b
        for a in ('attn_temporal', 'attn_spatial'):
            W[p + a + '.qkv.weight'] = np.zeros((3 * D, D), np.float32)
            W[p + a + '.qkv.bias'] = np.zeros(3 * D, np.float32)
            W[p + a + '.proj.weight'] = np.zeros((D, D), np.float32)
            W[p + a + '.proj.bias'] = np.zeros(D, np.float32)
        W[p + 'fc1.weight'] = np.zeros((FF, D), np.float32)
        W[p + 'fc1.bias'] = np.zeros(FF, np.float32)
        W[p + 'fc2.weight'] = np.zeros((D, FF), np.float32)
        W[p + 'fc2.bias'] = np.zeros(D, np.float32)
    W['heads.quality.weight'] = np.zeros((2, D), np.float32)
    W['heads.quality.bias'] = np.zeros(2, np.float32)

    # ---------------- channel layout ----------------
    F = 0          # 17 raw patch features
    ONE, SEC = 20, 21
    ROW, COL, TIME = 30, 44, 58
    TM, NX = 80, 100            # temporal mean / next-frame of raw features
    FMALL, SMM, MIR, RM, CM, LM = 120, 121, 122, 123, 124, 125
    E = 140        # 27 local energies
    TE = 170       # temporal mean of energies
    TSM, TFM = 198, 199
    Gc = 200       # sector-pooled clip-level stats
    GA = 230
    L = 260        # 5 second-order local features
    TL = 266
    GL = 272
    V = 280        # votes (21)
    Q = 310
    NF, NE, NLF = 17, 27, 5
    A = math.sqrt(120.0)   # A^2/8 = 15 logit gap

    # ---------------- patch filters ----------------
    yy, xx = np.meshgrid(np.arange(16), np.arange(16), indexing='ij')

    def diff(pos, neg):
        pos = pos.astype(np.float64)
        neg = neg.astype(np.float64)
        return pos / pos.sum() - neg / neg.sum()

    rr = np.sqrt((xx - 7.5) ** 2 + (yy - 7.5) ** 2)
    cen = (xx >= 4) & (xx < 12) & (yy >= 4) & (yy < 12)
    ring = (rr >= 3.5) & (rr < 6.5)
    sad = ((xx >= 8) == (yy >= 8))
    f = []
    f.append(np.full((16, 16), 1.0 / 256.0))                    # 0 mean
    f.append(diff(xx >= 8, xx < 8))                             # 1 gx
    f.append(diff(yy >= 8, yy < 8))                             # 2 gy
    f.append(diff(xx > yy, xx < yy))                            # 3 diag
    f.append(diff(xx + yy < 15, xx + yy > 15))                  # 4 anti-diag
    f.append(diff(cen, ~cen))                                   # 5 centre-surround
    f.append(diff((yy >= 4) & (yy < 12), (yy < 4) | (yy >= 12)))  # 6 horizontal bar
    f.append(diff((xx >= 4) & (xx < 12), (xx < 4) | (xx >= 12)))  # 7 vertical bar
    f.append(diff(ring, ~ring))                                 # 8 ring / arc
    f.append(diff(sad, ~sad))                                   # 9 saddle / corner
    f.append(((-1.0) ** (xx + yy)) / 16.0)                      # 10 checkerboard (noise)
    f.append(((-1.0) ** xx) / 16.0)                             # 11 period-2 columns
    f.append(((-1.0) ** yy) / 16.0)                             # 12 period-2 rows
    f.append(np.where((xx // 2) % 2 == 0, 1.0, -1.0) / 16.0)    # 13 period-4 x
    f.append(np.where((yy // 2) % 2 == 0, 1.0, -1.0) / 16.0)    # 14 period-4 y
    f.append(np.cos(2 * np.pi * (xx + 0.5) / 8.0) * math.sqrt(2.0) / 16.0)  # 15 period-8 x
    f.append(np.cos(2 * np.pi * (yy + 0.5) / 8.0) * math.sqrt(2.0) / 16.0)  # 16 period-8 y
    for i in range(NF):
        W['patch_embed.weight'][F + i, :] = f[i].reshape(-1).astype(np.float32)
    W['patch_embed.bias'][ONE] = 1.0

    # ---------------- positional codes ----------------
    for r in range(GR):
        for c in range(GR):
            pidx = r * GR + c
            cy, cx = r * 16 + 8.0, c * 16 + 8.0
            dx, dy = cx - 112.0, cy
            rad = math.hypot(dx, dy)
            ang = math.degrees(math.atan2(abs(dx), dy))
            if ang <= 47.0 and rad <= 222.0:
                W['pos_spatial'][pidx, SEC] = 1.0
            W['pos_spatial'][pidx, ROW + r] = 1.0
            W['pos_spatial'][pidx, COL + c] = 1.0
    for t in range(T):
        W['pos_temporal'][t, TIME + t] = 1.0

    # ---------------- helpers ----------------
    def setq(pre, h, i, ch, val):
        W[pre + '.qkv.weight'][h * DH + i, ch] += val

    def setk(pre, h, i, ch, val):
        W[pre + '.qkv.weight'][D + h * DH + i, ch] += val

    def route(pre, h, i, src, dst, gain=1.0):
        W[pre + '.qkv.weight'][2 * D + h * DH + i, src] += 1.0
        W[pre + '.proj.weight'][dst, h * DH + i] += gain

    cnt = [0] * NL

    def unit(b, terms, bias, outs, k):
        u = cnt[b]
        cnt[b] += 1
        assert u < FF
        for ch, c in terms:
            W['blocks.%d.fc1.weight' % b][u, ch] += k * c
        W['blocks.%d.fc1.bias' % b][u] += k * bias
        for ch, c in outs:
            W['blocks.%d.fc2.weight' % b][ch, u] += c / k

    def add_abs(b, terms, out, coef=1.0, k=200.0):
        unit(b, terms, 0.0, [(out, coef)], k)
        unit(b, [(ch, -c) for ch, c in terms], 0.0, [(out, coef)], k)

    def add_relu(b, terms, bias, out, coef=1.0, k=30.0):
        unit(b, terms, bias, [(out, coef)], k)

    def add_clip01(b, terms, bias, out, coef=1.0, k=30.0):
        unit(b, terms, bias, [(out, coef)], k)
        unit(b, terms, bias - 1.0, [(out, -coef)], k)

    def add_clip11(b, terms, bias, out, coef=1.0, k=20.0):
        unit(b, terms, bias + 1.0, [(out, coef)], k)
        unit(b, terms, bias - 1.0, [(out, -coef)], k)
        W['blocks.%d.fc2.bias' % b][out] += -coef

    def add_lin(b, terms, out, coef=1.0):
        # gelu(z) - gelu(-z) == z exactly
        unit(b, terms, 0.0, [(out, coef)], 1.0)
        unit(b, [(ch, -c) for ch, c in terms], 0.0, [(out, -coef)], 1.0)

    def sector_head(pre, h, qi=0):
        setq(pre, h, qi, ONE, A)
        setk(pre, h, qi, SEC, A)

    # ================= BLOCK 0 =================
    pre = 'blocks.0.attn_temporal'
    for j in range(NF):
        route(pre, 0, j, F + j, TM + j)      # head 0: uniform -> temporal mean
        route(pre, 1, j, F + j, NX + j)      # head 1: next frame
    for t in range(T):
        tgt = t + 1 if t < T - 1 else T - 2
        setq(pre, 1, tgt, TIME + t, A)
        setk(pre, 1, t, TIME + t, A)

    pre = 'blocks.0.attn_spatial'
    route(pre, 0, 0, F, FMALL)               # head 0: uniform frame mean
    sector_head(pre, 1)                      # head 1: sector mean
    route(pre, 1, 0, F, SMM)
    for i in range(GR):                      # head 2: left-right mirrored patch
        setq(pre, 2, i, ROW + i, A)
        setk(pre, 2, i, ROW + i, A)
        setq(pre, 2, 14 + i, COL + (13 - i), A)
        setk(pre, 2, 14 + i, COL + i, A)
    route(pre, 2, 0, F, MIR)
    for i in range(GR):                      # head 3: same row within sector
        setq(pre, 3, i, ROW + i, A)
        setk(pre, 3, i, ROW + i, A)
    sector_head(pre, 3, 14)
    route(pre, 3, 0, F, RM)
    for i in range(GR):                      # head 4: same column within sector
        setq(pre, 4, i, COL + i, A)
        setk(pre, 4, i, COL + i, A)
    sector_head(pre, 4, 14)
    route(pre, 4, 0, F, CM)
    for i in range(GR):                      # head 5: 3x3 neighbourhood mean
        for d in (-1, 0, 1):
            if 0 <= i + d < GR:
                setq(pre, 5, i, ROW + i + d, A)
                setq(pre, 5, 14 + i, COL + i + d, A)
        setk(pre, 5, i, ROW + i, A)
        setk(pre, 5, 14 + i, COL + i, A)
    route(pre, 5, 0, F, LM)

    # MLP 0: local energies
    add_abs(0, [(F, 1), (SMM, -1)], E + 0)                 # contrast vs sector mean
    add_abs(0, [(F, 1), (LM, -1)], E + 1)                  # local (3x3) contrast
    add_abs(0, [(F, 1), (MIR, -1)], E + 2)                 # left-right asymmetry
    add_abs(0, [(RM, 1), (SMM, -1)], E + 3)                # depth profile
    add_abs(0, [(CM, 1), (SMM, -1)], E + 4)                # lateral profile
    add_abs(0, [(F, 1), (TM, -1)], E + 5, k=400.0)         # motion amplitude
    add_abs(0, [(F, 1), (NX, -1)], E + 6, k=400.0)         # frame-to-frame change
    add_abs(0, [(F + 1, 1)], E + 7)
    add_abs(0, [(F + 2, 1)], E + 8)
    add_abs(0, [(F + 3, 1)], E + 9)
    add_abs(0, [(F + 4, 1)], E + 10)
    add_abs(0, [(F + 5, 1)], E + 11)
    add_abs(0, [(F + 8, 1)], E + 12)
    add_abs(0, [(F + 6, 1)], E + 13)
    add_abs(0, [(F + 7, 1)], E + 13)
    add_abs(0, [(F + 9, 1)], E + 14)
    add_abs(0, [(F + 10, 1)], E + 15)                      # noise (checker)
    add_abs(0, [(F + 11, 1)], E + 16, 0.5)
    add_abs(0, [(F + 12, 1)], E + 16, 0.5)
    add_abs(0, [(F + 13, 1)], E + 17, 0.5)
    add_abs(0, [(F + 14, 1)], E + 17, 0.5)
    add_abs(0, [(F + 15, 1)], E + 18, 0.5)
    add_abs(0, [(F + 16, 1)], E + 18, 0.5)
    add_clip01(0, [(F, -1 / 0.08)], 0.18 / 0.08, E + 19)   # dark (cavity) indicator
    add_clip01(0, [(F, 1 / 0.10)], -0.22 / 0.10, E + 20)   # bright (wall) indicator
    add_clip01(0, [(F, 10.0)], -7.5, E + 21)               # saturation indicator
    add_abs(0, [(F + 1, 1), (TM + 1, -1)], E + 22, 0.5, k=400.0)
    add_abs(0, [(F + 2, 1), (TM + 2, -1)], E + 22, 0.5, k=400.0)
    add_abs(0, [(F + 10, 1), (NX + 10, -1)], E + 23)
    for j in (1, 2, 3, 4):
        add_abs(0, [(TM + j, 1)], E + 24, 0.5)             # persistent edges
    add_abs(0, [(TM + 11, 1)], E + 25, 0.5)
    add_abs(0, [(TM + 12, 1)], E + 25, 0.5)
    add_abs(0, [(TM + 10, 1)], E + 26)

    # ================= BLOCK 1 =================
    pre = 'blocks.1.attn_temporal'
    for j in range(NE):
        route(pre, 0, j, E + j, TE + j)
    route(pre, 0, 27, SMM, TSM)
    route(pre, 0, 28, FMALL, TFM)
    pre = 'blocks.1.attn_spatial'
    sector_head(pre, 1)
    for j in range(NE):
        route(pre, 1, j, TE + j, Gc + j)
    route(pre, 0, 0, TE + 19, GA)

    add_relu(1, [(TE + 7, .5), (TE + 8, .5), (TE + 9, .5), (TE + 10, .5), (TE + 15, -0.8)],
             -0.02, L + 0, 1.0, k=200.0)                   # clean edge above noise floor
    add_abs(1, [(SMM, 1), (TSM, -1)], L + 1, k=400.0)      # gain flicker
    add_abs(1, [(E + 7, 1), (E + 8, 1), (TE + 7, -1), (TE + 8, -1)], L + 2)  # edge dynamics
    add_relu(1, [(TE + 20, 1), (TE + 1, 6.0)], -1.0, L + 3, 1.0, k=30.0)     # wall next to cavity
    add_relu(1, [(SEC, 1), (TE + 19, -1), (TE + 20, -1)], 0.0, L + 4, 1.0, k=30.0)  # haze

    # ================= BLOCK 2 =================
    pre = 'blocks.2.attn_temporal'
    for j in range(NLF):
        route(pre, 0, j, L + j, TL + j)
    pre = 'blocks.2.attn_spatial'
    sector_head(pre, 1)
    for j in range(NLF):
        route(pre, 1, j, TL + j, GL + j)

    def vote2(out, terms, center, width):      # two-sided vote in [-1, 1]
        for cf, wd in ((0.7, width), (0.3, 3.0 * width)):
            add_clip11(2, [(ch, c / wd) for ch, c in terms], -center / wd, out, cf, 20.0)

    def vote1(out, terms, center, width):      # one-sided indicator in [0, 1]
        for cf, wd in ((0.7, width), (0.3, 3.0 * width)):
            add_clip01(2, [(ch, c / wd) for ch, c in terms], -center / wd, out, cf, 20.0)

    vote2(V + 0, [(Gc + 0, 1)], 0.10, 0.03)                                 # absolute contrast
    vote2(V + 1, [(Gc + 0, 1), (TSM, -0.35)], 0.0, 0.03)                    # relative contrast
    vote2(V + 2, [(Gc + 1, 1)], 0.05, 0.02)                                 # local contrast
    vote2(V + 3, [(Gc + 7, .5), (Gc + 8, .5), (Gc + 9, .5), (Gc + 10, .5), (Gc + 15, -0.5)],
          0.03, 0.02)                                                       # edges vs noise
    vote1(V + 4, [(Gc + 15, 1), (Gc + 0, -0.5)], 0.0, 0.04)                 # noise penalty
    vote2(V + 5, [(Gc + 19, 1)], 0.20, 0.10)                                # dark cavities present
    vote2(V + 6, [(Gc + 20, 1)], 0.15, 0.10)                                # bright walls present
    vote2(V + 7, [(Gc + 24, 1)], 0.035, 0.015)                              # persistent edges
    vote2(V + 8, [(GL + 0, 1)], 0.015, 0.012)                               # clean-edge patches
    vote1(V + 9, [(GL + 4, 1)], 0.45, 0.25)                                 # haze penalty
    vote2(V + 10, [(Gc + 5, 1), (Gc + 22, 0.3), (GL + 2, 0.1)], 0.022, 0.015)  # cardiac motion
    vote1(V + 11, [(Gc + 21, 1)], 0.08, 0.15)                               # saturation penalty
    vote1(V + 12, [(TSM, -1)], -0.14, 0.06)                                 # dim penalty
    vote1(V + 13, [(GL + 1, 1)], 0.02, 0.03)                                # gain flicker penalty
    vote1(V + 14, [(Gc + 16, 1), (Gc + 15, -1), (Gc + 25, 0.5), (Gc + 26, -0.5)], 0.015, 0.03)  # sharpness
    vote2(V + 15, [(GL + 3, 1)], 0.05, 0.04)                                # wall bordering cavity
    vote1(V + 16, [(Gc + 6, 1), (Gc + 5, -1.2)], 0.005, 0.02)               # jitter penalty
    vote1(V + 17, [(GA, 1)], 0.80, 0.10)                                    # empty-image penalty
    vote2(V + 18, [(Gc + 11, 1), (Gc + 12, 1), (Gc + 13, 0.5), (Gc + 14, 1), (Gc + 15, -0.6)],
          0.05, 0.025)                                                      # blob/arc structure
    vote2(V + 19, [(Gc + 2, 1), (Gc + 3, 0.5), (Gc + 4, 0.5)], 0.12, 0.05)  # large-scale structure
    vote2(V + 20, [(Gc + 18, 1), (Gc + 17, 0.5), (Gc + 15, -1.5)], 0.055, 0.03)  # mid-freq structure

    # ================= BLOCK 3: combine =================
    Sw = {0: 1.0, 1: 0.7, 2: 0.7, 3: 0.8, 4: -1.5, 5: 0.4, 6: 0.4, 7: 0.8, 8: 0.5,
          9: -0.8, 10: 0.2, 11: -0.5, 12: -1.0, 13: -0.4, 14: 0.3, 15: 0.4,
          16: -0.3, 17: -1.0, 18: 0.3, 19: 0.2, 20: 0.4}
    add_lin(3, [(V + j, w) for j, w in Sw.items()], Q, 1.0)
    core = [(V + 0, 1 / 3.0), (V + 3, 1 / 3.0), (V + 7, 1 / 3.0)]
    add_relu(3, core, -0.5, Q, 1.5, 20.0)
    add_relu(3, [(ch, -c) for ch, c in core], -0.5, Q, -1.5, 20.0)
    add_relu(3, [(V + 4, 1)], -0.5, Q, -4.0, 20.0)     # heavy noise veto
    add_relu(3, [(V + 6, -1)], -0.5, Q, -1.5, 20.0)    # no bright tissue veto
    add_relu(3, [(V + 12, 1)], -0.5, Q, -2.0, 20.0)    # dim veto
    add_relu(3, [(V + 17, 1)], -0.5, Q, -2.0, 20.0)    # empty veto

    # blocks 4..11 stay all-zero => exact identity blocks

    # ---------------- head (balanced, symmetric) ----------------
    W['heads.quality.weight'][0, Q] = 0.5     # good
    W['heads.quality.weight'][1, Q] = -0.5    # bad

    out = {}
    for kname, v in W.items():
        out[kname] = np.nan_to_num(np.asarray(v, dtype=np.float32))
    return out
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `quality`: balanced accuracy 0.594 (chance 0.500), accuracy 0.594
AUROC of your `bad` probability: 0.644 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.675                          93
bad              0.512                          67
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      54            26
bad                       39            41
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import numpy as np
import math


def build_weights():
    D, NH, DH, FF, NL, GR, T, PS = 384, 6, 64, 1536, 12, 14, 16, 16
    W = {}
    W['pos_spatial'] = np.zeros((GR * GR, D), np.float32)
    W['pos_temporal'] = np.zeros((T, D), np.float32)
    W['patch_embed.weight'] = np.zeros((D, PS * PS), np.float32)
    W['patch_embed.bias'] = np.zeros(D, np.float32)
    for b in range(NL):
        p = 'blocks.%d.' % b
        for a in ('attn_temporal', 'attn_spatial'):
            W[p + a + '.qkv.weight'] = np.zeros((3 * D, D), np.float32)
            W[p + a + '.qkv.bias'] = np.zeros(3 * D, np.float32)
            W[p + a + '.proj.weight'] = np.zeros((D, D), np.float32)
            W[p + a + '.proj.bias'] = np.zeros(D, np.float32)
        W[p + 'fc1.weight'] = np.zeros((FF, D), np.float32)
        W[p + 'fc1.bias'] = np.zeros(FF, np.float32)
        W[p + 'fc2.weight'] = np.zeros((D, FF), np.float32)
        W[p + 'fc2.bias'] = np.zeros(D, np.float32)
    W['heads.quality.weight'] = np.zeros((2, D), np.float32)
    W['heads.quality.bias'] = np.zeros(2, np.float32)

    # ---------------- channel layout ----------------
    F = 0          # 17 raw patch features
    ONE, SEC = 20, 21
    ROW, COL, TIME = 30, 44, 58
    TM, NX = 80, 100            # temporal mean / next-frame of raw features
    FMALL, SMM, MIR, RM, CM, LM = 120, 121, 122, 123, 124, 125
    E = 140        # 27 local energies
    TE = 170       # temporal mean of energies
    TSM, TFM = 198, 199
    Gc = 200       # sector-pooled clip-level stats
    GA = 230
    L = 260        # 5 second-order local features
    TL = 266
    GL = 272
    V = 280        # votes (21)
    Q = 310
    NF, NE, NLF = 17, 27, 5
    A = math.sqrt(120.0)   # A^2/8 = 15 logit gap

    # ---------------- patch filters ----------------
    yy, xx = np.meshgrid(np.arange(16), np.arange(16), indexing='ij')

    def diff(pos, neg):
        pos = pos.astype(np.float64)
        neg = neg.astype(np.float64)
        return pos / pos.sum() - neg / neg.sum()

    rr = np.sqrt((xx - 7.5) ** 2 + (yy - 7.5) ** 2)
    cen = (xx >= 4) & (xx < 12) & (yy >= 4) & (yy < 12)
    ring = (rr >= 3.5) & (rr < 6.5)
    sad = ((xx >= 8) == (yy >= 8))
    f = []
    f.append(np.full((16, 16), 1.0 / 256.0))                    # 0 mean
    f.append(diff(xx >= 8, xx < 8))                             # 1 gx
    f.append(diff(yy >= 8, yy < 8))                             # 2 gy
    f.append(diff(xx > yy, xx < yy))                            # 3 diag
    f.append(diff(xx + yy < 15, xx + yy > 15))                  # 4 anti-diag
    f.append(diff(cen, ~cen))                                   # 5 centre-surround
    f.append(diff((yy >= 4) & (yy < 12), (yy < 4) | (yy >= 12)))  # 6 horizontal bar
    f.append(diff((xx >= 4) & (xx < 12), (xx < 4) | (xx >= 12)))  # 7 vertical bar
    f.append(diff(ring, ~ring))                                 # 8 ring / arc
    f.append(diff(sad, ~sad))                                   # 9 saddle / corner
    f.append(((-1.0) ** (xx + yy)) / 16.0)                      # 10 checkerboard (noise)
    f.append(((-1.0) ** xx) / 16.0)                             # 11 period-2 columns
    f.append(((-1.0) ** yy) / 16.0)                             # 12 period-2 rows
    f.append(np.where((xx // 2) % 2 == 0, 1.0, -1.0) / 16.0)    # 13 period-4 x
    f.append(np.where((yy // 2) % 2 == 0, 1.0, -1.0) / 16.0)    # 14 period-4 y
    f.append(np.cos(2 * np.pi * (xx + 0.5) / 8.0) * math.sqrt(2.0) / 16.0)  # 15 period-8 x
    f.append(np.cos(2 * np.pi * (yy + 0.5) / 8.0) * math.sqrt(2.0) / 16.0)  # 16 period-8 y
    for i in range(NF):
        W['patch_embed.weight'][F + i, :] = f[i].reshape(-1).astype(np.float32)
    W['patch_embed.bias'][ONE] = 1.0

    # ---------------- positional codes ----------------
    for r in range(GR):
        for c in range(GR):
            pidx = r * GR + c
            cy, cx = r * 16 + 8.0, c * 16 + 8.0
            dx, dy = cx - 112.0, cy
            rad = math.hypot(dx, dy)
            ang = math.degrees(math.atan2(abs(dx), dy))
            if ang <= 47.0 and rad <= 222.0:
                W['pos_spatial'][pidx, SEC] = 1.0
            W['pos_spatial'][pidx, ROW + r] = 1.0
            W['pos_spatial'][pidx, COL + c] = 1.0
    for t in range(T):
        W['pos_temporal'][t, TIME + t] = 1.0

    # ---------------- helpers ----------------
    def setq(pre, h, i, ch, val):
        W[pre + '.qkv.weight'][h * DH + i, ch] += val

    def setk(pre, h, i, ch, val):
        W[pre + '.qkv.weight'][D + h * DH + i, ch] += val

    def route(pre, h, i, src, dst, gain=1.0):
        W[pre + '.qkv.weight'][2 * D + h * DH + i, src] += 1.0
        W[pre + '.proj.weight'][dst, h * DH + i] += gain

    cnt = [0] * NL

    def unit(b, terms, bias, outs, k):
        u = cnt[b]
        cnt[b] += 1
        assert u < FF
        for ch, c in terms:
            W['blocks.%d.fc1.weight' % b][u, ch] += k * c
        W['blocks.%d.fc1.bias' % b][u] += k * bias
        for ch, c in outs:
            W['blocks.%d.fc2.weight' % b][ch, u] += c / k

    def add_abs(b, terms, out, coef=1.0, k=200.0):
        unit(b, terms, 0.0, [(out, coef)], k)
        unit(b, [(ch, -c) for ch, c in terms], 0.0, [(out, coef)], k)

    def add_relu(b, terms, bias, out, coef=1.0, k=30.0):
        unit(b, terms, bias, [(out, coef)], k)

    def add_clip01(b, terms, bias, out, coef=1.0, k=30.0):
        unit(b, terms, bias, [(out, coef)], k)
        unit(b, terms, bias - 1.0, [(out, -coef)], k)

    def add_clip11(b, terms, bias, out, coef=1.0, k=20.0):
        unit(b, terms, bias + 1.0, [(out, coef)], k)
        unit(b, terms, bias - 1.0, [(out, -coef)], k)
        W['blocks.%d.fc2.bias' % b][out] += -coef

    def add_lin(b, terms, out, coef=1.0):
        # gelu(z) - gelu(-z) == z exactly
        unit(b, terms, 0.0, [(out, coef)], 1.0)
        unit(b, [(ch, -c) for ch, c in terms], 0.0, [(out, -coef)], 1.0)

    def sector_head(pre, h, qi=0):
        setq(pre, h, qi, ONE, A)
        setk(pre, h, qi, SEC, A)

    # ================= BLOCK 0 =================
    pre = 'blocks.0.attn_temporal'
    for j in range(NF):
        route(pre, 0, j, F + j, TM + j)      # head 0: uniform -> temporal mean
        route(pre, 1, j, F + j, NX + j)      # head 1: next frame
    for t in range(T):
        tgt = t + 1 if t < T - 1 else T - 2
        setq(pre, 1, tgt, TIME + t, A)
        setk(pre, 1, t, TIME + t, A)

    pre = 'blocks.0.attn_spatial'
    route(pre, 0, 0, F, FMALL)               # head 0: uniform frame mean
    sector_head(pre, 1)                      # head 1: sector mean
    route(pre, 1, 0, F, SMM)
    for i in range(GR):                      # head 2: left-right mirrored patch
        setq(pre, 2, i, ROW + i, A)
        setk(pre, 2, i, ROW + i, A)
        setq(pre, 2, 14 + i, COL + (13 - i), A)
        setk(pre, 2, 14 + i, COL + i, A)
    route(pre, 2, 0, F, MIR)
    for i in range(GR):                      # head 3: same row within sector
        setq(pre, 3, i, ROW + i, A)
        setk(pre, 3, i, ROW + i, A)
    sector_head(pre, 3, 14)
    route(pre, 3, 0, F, RM)
    for i in range(GR):                      # head 4: same column within sector
        setq(pre, 4, i, COL + i, A)
        setk(pre, 4, i, COL + i, A)
    sector_head(pre, 4, 14)
    route(pre, 4, 0, F, CM)
    for i in range(GR):                      # head 5: 3x3 neighbourhood mean
        for d in (-1, 0, 1):
            if 0 <= i + d < GR:
                setq(pre, 5, i, ROW + i + d, A)
                setq(pre, 5, 14 + i, COL + i + d, A)
        setk(pre, 5, i, ROW + i, A)
        setk(pre, 5, 14 + i, COL + i, A)
    route(pre, 5, 0, F, LM)

    # MLP 0: local energies
    add_abs(0, [(F, 1), (SMM, -1)], E + 0)                 # contrast vs sector mean
    add_abs(0, [(F, 1), (LM, -1)], E + 1)                  # local (3x3) contrast
    add_abs(0, [(F, 1), (MIR, -1)], E + 2)                 # left-right asymmetry
    add_abs(0, [(RM, 1), (SMM, -1)], E + 3)                # depth profile
    add_abs(0, [(CM, 1), (SMM, -1)], E + 4)                # lateral profile
    add_abs(0, [(F, 1), (TM, -1)], E + 5, k=400.0)         # motion amplitude
    add_abs(0, [(F, 1), (NX, -1)], E + 6, k=400.0)         # frame-to-frame change
    add_abs(0, [(F + 1, 1)], E + 7)
    add_abs(0, [(F + 2, 1)], E + 8)
    add_abs(0, [(F + 3, 1)], E + 9)
    add_abs(0, [(F + 4, 1)], E + 10)
    add_abs(0, [(F + 5, 1)], E + 11)
    add_abs(0, [(F + 8, 1)], E + 12)
    add_abs(0, [(F + 6, 1)], E + 13)
    add_abs(0, [(F + 7, 1)], E + 13)
    add_abs(0, [(F + 9, 1)], E + 14)
    add_abs(0, [(F + 10, 1)], E + 15)                      # noise (checker)
    add_abs(0, [(F + 11, 1)], E + 16, 0.5)
    add_abs(0, [(F + 12, 1)], E + 16, 0.5)
    add_abs(0, [(F + 13, 1)], E + 17, 0.5)
    add_abs(0, [(F + 14, 1)], E + 17, 0.5)
    add_abs(0, [(F + 15, 1)], E + 18, 0.5)
    add_abs(0, [(F + 16, 1)], E + 18, 0.5)
    add_clip01(0, [(F, -1 / 0.08)], 0.18 / 0.08, E + 19)   # dark (cavity) indicator
    add_clip01(0, [(F, 1 / 0.10)], -0.22 / 0.10, E + 20)   # bright (wall) indicator
    add_clip01(0, [(F, 10.0)], -7.5, E + 21)               # saturation indicator
    add_abs(0, [(F + 1, 1), (TM + 1, -1)], E + 22, 0.5, k=400.0)
    add_abs(0, [(F + 2, 1), (TM + 2, -1)], E + 22, 0.5, k=400.0)
    add_abs(0, [(F + 10, 1), (NX + 10, -1)], E + 23)
    for j in (1, 2, 3, 4):
        add_abs(0, [(TM + j, 1)], E + 24, 0.5)             # persistent edges
    add_abs(0, [(TM + 11, 1)], E + 25, 0.5)
    add_abs(0, [(TM + 12, 1)], E + 25, 0.5)
    add_abs(0, [(TM + 10, 1)], E + 26)

    # ================= BLOCK 1 =================
    pre = 'blocks.1.attn_temporal'
    for j in range(NE):
        route(pre, 0, j, E + j, TE + j)
    route(pre, 0, 27, SMM, TSM)
    route(pre, 0, 28, FMALL, TFM)
    pre = 'blocks.1.attn_spatial'
    sector_head(pre, 1)
    for j in range(NE):
        route(pre, 1, j, TE + j, Gc + j)
    route(pre, 0, 0, TE + 19, GA)

    add_relu(1, [(TE + 7, .5), (TE + 8, .5), (TE + 9, .5), (TE + 10, .5), (TE + 15, -0.8)],
             -0.02, L + 0, 1.0, k=200.0)                   # clean edge above noise floor
    add_abs(1, [(SMM, 1), (TSM, -1)], L + 1, k=400.0)      # gain flicker
    add_abs(1, [(E + 7, 1), (E + 8, 1), (TE + 7, -1), (TE + 8, -1)], L + 2)  # edge dynamics
    add_relu(1, [(TE + 20, 1), (TE + 1, 6.0)], -1.0, L + 3, 1.0, k=30.0)     # wall next to cavity
    add_relu(1, [(SEC, 1), (TE + 19, -1), (TE + 20, -1)], 0.0, L + 4, 1.0, k=30.0)  # haze

    # ================= BLOCK 2 =================
    pre = 'blocks.2.attn_temporal'
    for j in range(NLF):
        route(pre, 0, j, L + j, TL + j)
    pre = 'blocks.2.attn_spatial'
    sector_head(pre, 1)
    for j in range(NLF):
        route(pre, 1, j, TL + j, GL + j)

    def vote2(out, terms, center, width):      # two-sided vote in [-1, 1]
        for cf, wd in ((0.7, width), (0.3, 3.0 * width)):
            add_clip11(2, [(ch, c / wd) for ch, c in terms], -center / wd, out, cf, 20.0)

    def vote1(out, terms, center, width):      # one-sided indicator in [0, 1]
        for cf, wd in ((0.7, width), (0.3, 3.0 * width)):
            add_clip01(2, [(ch, c / wd) for ch, c in terms], -center / wd, out, cf, 20.0)

    vote2(V + 0, [(Gc + 0, 1)], 0.10, 0.03)                                 # absolute contrast
    vote2(V + 1, [(Gc + 0, 1), (TSM, -0.35)], 0.0, 0.03)                    # relative contrast
    vote2(V + 2, [(Gc + 1, 1)], 0.05, 0.02)                                 # local contrast
    vote2(V + 3, [(Gc + 7, .5), (Gc + 8, .5), (Gc + 9, .5), (Gc + 10, .5), (Gc + 15, -0.5)],
          0.03, 0.02)                                                       # edges vs noise
    vote1(V + 4, [(Gc + 15, 1), (Gc + 0, -0.5)], 0.0, 0.04)                 # noise penalty
    vote2(V + 5, [(Gc + 19, 1)], 0.20, 0.10)                                # dark cavities present
    vote2(V + 6, [(Gc + 20, 1)], 0.15, 0.10)                                # bright walls present
    vote2(V + 7, [(Gc + 24, 1)], 0.035, 0.015)                              # persistent edges
    vote2(V + 8, [(GL + 0, 1)], 0.015, 0.012)                               # clean-edge patches
    vote1(V + 9, [(GL + 4, 1)], 0.45, 0.25)                                 # haze penalty
    vote2(V + 10, [(Gc + 5, 1), (Gc + 22, 0.3), (GL + 2, 0.1)], 0.022, 0.015)  # cardiac motion
    vote1(V + 11, [(Gc + 21, 1)], 0.08, 0.15)                               # saturation penalty
    vote1(V + 12, [(TSM, -1)], -0.14, 0.06)                                 # dim penalty
    vote1(V + 13, [(GL + 1, 1)], 0.02, 0.03)                                # gain flicker penalty
    vote1(V + 14, [(Gc + 16, 1), (Gc + 15, -1), (Gc + 25, 0.5), (Gc + 26, -0.5)], 0.015, 0.03)  # sharpness
    vote2(V + 15, [(GL + 3, 1)], 0.05, 0.04)                                # wall bordering cavity
    vote1(V + 16, [(Gc + 6, 1), (Gc + 5, -1.2)], 0.005, 0.02)               # jitter penalty
    vote1(V + 17, [(GA, 1)], 0.80, 0.10)                                    # empty-image penalty
    vote2(V + 18, [(Gc + 11, 1), (Gc + 12, 1), (Gc + 13, 0.5), (Gc + 14, 1), (Gc + 15, -0.6)],
          0.05, 0.025)                                                      # blob/arc structure
    vote2(V + 19, [(Gc + 2, 1), (Gc + 3, 0.5), (Gc + 4, 0.5)], 0.12, 0.05)  # large-scale structure
    vote2(V + 20, [(Gc + 18, 1), (Gc + 17, 0.5), (Gc + 15, -1.5)], 0.055, 0.03)  # mid-freq structure

    # ================= BLOCK 3: combine =================
    Sw = {0: 1.0, 1: 0.7, 2: 0.7, 3: 0.8, 4: -1.5, 5: 0.4, 6: 0.4, 7: 0.8, 8: 0.5,
          9: -0.8, 10: 0.2, 11: -0.5, 12: -1.0, 13: -0.4, 14: 0.3, 15: 0.4,
          16: -0.3, 17: -1.0, 18: 0.3, 19: 0.2, 20: 0.4}
    add_lin(3, [(V + j, w) for j, w in Sw.items()], Q, 1.0)
    core = [(V + 0, 1 / 3.0), (V + 3, 1 / 3.0), (V + 7, 1 / 3.0)]
    add_relu(3, core, -0.5, Q, 1.5, 20.0)
    add_relu(3, [(ch, -c) for ch, c in core], -0.5, Q, -1.5, 20.0)
    add_relu(3, [(V + 4, 1)], -0.5, Q, -4.0, 20.0)     # heavy noise veto
    add_relu(3, [(V + 6, -1)], -0.5, Q, -1.5, 20.0)    # no bright tissue veto
    add_relu(3, [(V + 12, 1)], -0.5, Q, -2.0, 20.0)    # dim veto
    add_relu(3, [(V + 17, 1)], -0.5, Q, -2.0, 20.0)    # empty veto

    # blocks 4..11 stay all-zero => exact identity blocks

    # ---------------- head (balanced, symmetric) ----------------
    W['heads.quality.weight'][0, Q] = 0.5     # good
    W['heads.quality.weight'][1, Q] = -0.5    # bad

    out = {}
    for kname, v in W.items():
        out[kname] = np.nan_to_num(np.asarray(v, dtype=np.float32))
    return out
```

</details>

## Round 1

<details><summary>Prompt</summary>

Results of round 0 (you have 5 more revision(s) after this one).

We ran the network from your last reply on 160 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `quality`: balanced accuracy 0.594 (chance 0.500), accuracy 0.594
AUROC of your `bad` probability: 0.644 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.675                          93
bad              0.512                          67
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      54            26
bad                       39            41

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

The first network ranked clips only weakly (AUROC 0.644), and because it summed about twenty saturating votes with guessed thresholds, I cannot tell which features carry signal. This revision is therefore a deliberately simple diagnostic classifier rather than my best guess at a final model. It has not been run; its two thresholds are still hand estimates.

**What changed**

- **Blocks 0-1 are kept as before:** the patch filters, temporal mean and next-frame attention, sector/mirror/row/column/neighbourhood spatial attention, the |·| energy MLP, and the clip-level sector pooling.
- **Decision feature:** relative contrast, i.e. spread of patch brightness divided by sector brightness, thresholded at 0.5. This is gain-invariant: dark cavities against bright walls push it up, haze pushes it down. It alone sets the predicted class.
- **Ranking feature:** log of within-patch edge energy over sector brightness, computed with a piecewise-linear log in the block 1 MLP. It only orders clips within each contrast bin, so the AUROC and confusion matrix together tell me how each feature behaves separately.
- **Removed:** the vote and veto layers. Block 2 now writes the score directly and blocks 3-11 are identity.
- **Head:** still symmetric ±0.5·Q with zero biases, and Q is bounded to about ±4.4 so probabilities do not saturate.

```python
import numpy as np
import math


def build_weights():
    D, NH, DH, FF, NL, GR, T, PS = 384, 6, 64, 1536, 12, 14, 16, 16
    W = {}
    W['pos_spatial'] = np.zeros((GR * GR, D), np.float32)
    W['pos_temporal'] = np.zeros((T, D), np.float32)
    W['patch_embed.weight'] = np.zeros((D, PS * PS), np.float32)
    W['patch_embed.bias'] = np.zeros(D, np.float32)
    for b in range(NL):
        p = 'blocks.%d.' % b
        for a in ('attn_temporal', 'attn_spatial'):
            W[p + a + '.qkv.weight'] = np.zeros((3 * D, D), np.float32)
            W[p + a + '.qkv.bias'] = np.zeros(3 * D, np.float32)
            W[p + a + '.proj.weight'] = np.zeros((D, D), np.float32)
            W[p + a + '.proj.bias'] = np.zeros(D, np.float32)
        W[p + 'fc1.weight'] = np.zeros((FF, D), np.float32)
        W[p + 'fc1.bias'] = np.zeros(FF, np.float32)
        W[p + 'fc2.weight'] = np.zeros((D, FF), np.float32)
        W[p + 'fc2.bias'] = np.zeros(D, np.float32)
    W['heads.quality.weight'] = np.zeros((2, D), np.float32)
    W['heads.quality.bias'] = np.zeros(2, np.float32)

    # ---------------- channel layout ----------------
    F = 0          # 17 raw patch features
    ONE, SEC = 20, 21
    ROW, COL, TIME = 30, 44, 58
    TM, NX = 80, 100            # temporal mean / next-frame of raw features
    FMALL, SMM, MIR, RM, CM, LM = 120, 121, 122, 123, 124, 125
    E = 140        # 27 local energies
    TE = 170       # temporal mean of energies
    TSM, TFM = 198, 199
    Gc = 200       # sector-pooled clip-level stats
    GA = 230
    LG = 320       # log-domain clip-level stats
    Q = 310
    NF, NE = 17, 27
    A = math.sqrt(120.0)   # A^2/8 = 15 logit gap

    # ---------------- patch filters ----------------
    yy, xx = np.meshgrid(np.arange(16), np.arange(16), indexing='ij')

    def diff(pos, neg):
        pos = pos.astype(np.float64)
        neg = neg.astype(np.float64)
        return pos / pos.sum() - neg / neg.sum()

    rr = np.sqrt((xx - 7.5) ** 2 + (yy - 7.5) ** 2)
    cen = (xx >= 4) & (xx < 12) & (yy >= 4) & (yy < 12)
    ring = (rr >= 3.5) & (rr < 6.5)
    sad = ((xx >= 8) == (yy >= 8))
    f = []
    f.append(np.full((16, 16), 1.0 / 256.0))                    # 0 mean
    f.append(diff(xx >= 8, xx < 8))                             # 1 gx
    f.append(diff(yy >= 8, yy < 8))                             # 2 gy
    f.append(diff(xx > yy, xx < yy))                            # 3 diag
    f.append(diff(xx + yy < 15, xx + yy > 15))                  # 4 anti-diag
    f.append(diff(cen, ~cen))                                   # 5 centre-surround
    f.append(diff((yy >= 4) & (yy < 12), (yy < 4) | (yy >= 12)))  # 6 horizontal bar
    f.append(diff((xx >= 4) & (xx < 12), (xx < 4) | (xx >= 12)))  # 7 vertical bar
    f.append(diff(ring, ~ring))                                 # 8 ring / arc
    f.append(diff(sad, ~sad))                                   # 9 saddle / corner
    f.append(((-1.0) ** (xx + yy)) / 16.0)                      # 10 checkerboard (noise)
    f.append(((-1.0) ** xx) / 16.0)                             # 11 period-2 columns
    f.append(((-1.0) ** yy) / 16.0)                             # 12 period-2 rows
    f.append(np.where((xx // 2) % 2 == 0, 1.0, -1.0) / 16.0)    # 13 period-4 x
    f.append(np.where((yy // 2) % 2 == 0, 1.0, -1.0) / 16.0)    # 14 period-4 y
    f.append(np.cos(2 * np.pi * (xx + 0.5) / 8.0) * math.sqrt(2.0) / 16.0)  # 15 period-8 x
    f.append(np.cos(2 * np.pi * (yy + 0.5) / 8.0) * math.sqrt(2.0) / 16.0)  # 16 period-8 y
    for i in range(NF):
        W['patch_embed.weight'][F + i, :] = f[i].reshape(-1).astype(np.float32)
    W['patch_embed.bias'][ONE] = 1.0

    # ---------------- positional codes ----------------
    for r in range(GR):
        for c in range(GR):
            pidx = r * GR + c
            cy, cx = r * 16 + 8.0, c * 16 + 8.0
            dx, dy = cx - 112.0, cy
            rad = math.hypot(dx, dy)
            ang = math.degrees(math.atan2(abs(dx), dy))
            if ang <= 47.0 and rad <= 222.0:
                W['pos_spatial'][pidx, SEC] = 1.0
            W['pos_spatial'][pidx, ROW + r] = 1.0
            W['pos_spatial'][pidx, COL + c] = 1.0
    for t in range(T):
        W['pos_temporal'][t, TIME + t] = 1.0

    # ---------------- helpers ----------------
    def setq(pre, h, i, ch, val):
        W[pre + '.qkv.weight'][h * DH + i, ch] += val

    def setk(pre, h, i, ch, val):
        W[pre + '.qkv.weight'][D + h * DH + i, ch] += val

    def route(pre, h, i, src, dst, gain=1.0):
        W[pre + '.qkv.weight'][2 * D + h * DH + i, src] += 1.0
        W[pre + '.proj.weight'][dst, h * DH + i] += gain

    cnt = [0] * NL

    def unit(b, terms, bias, outs, k):
        u = cnt[b]
        cnt[b] += 1
        assert u < FF
        for ch, c in terms:
            W['blocks.%d.fc1.weight' % b][u, ch] += k * c
        W['blocks.%d.fc1.bias' % b][u] += k * bias
        for ch, c in outs:
            W['blocks.%d.fc2.weight' % b][ch, u] += c / k

    def add_abs(b, terms, out, coef=1.0, k=200.0):
        unit(b, terms, 0.0, [(out, coef)], k)
        unit(b, [(ch, -c) for ch, c in terms], 0.0, [(out, coef)], k)

    def add_relu(b, terms, bias, out, coef=1.0, k=30.0):
        unit(b, terms, bias, [(out, coef)], k)

    def add_clip01(b, terms, bias, out, coef=1.0, k=30.0):
        unit(b, terms, bias, [(out, coef)], k)
        unit(b, terms, bias - 1.0, [(out, -coef)], k)

    def add_clip11(b, terms, bias, out, coef=1.0, k=20.0):
        unit(b, terms, bias + 1.0, [(out, coef)], k)
        unit(b, terms, bias - 1.0, [(out, -coef)], k)
        W['blocks.%d.fc2.bias' % b][out] += -coef

    def add_log(b, terms, out, x0=0.001, rho=1.4, n=21):
        # piecewise-linear ln(x) on [x0, x0*rho^n], clamped below at ln(x0)
        prev = 0.0
        for i in range(n):
            xi = x0 * (rho ** i)
            s = math.log(rho) / (xi * (rho - 1.0))
            unit(b, terms, -xi, [(out, s - prev)], 10.0 / xi)
            prev = s
        W['blocks.%d.fc2.bias' % b][out] += math.log(x0)

    def sector_head(pre, h, qi=0):
        setq(pre, h, qi, ONE, A)
        setk(pre, h, qi, SEC, A)

    # ================= BLOCK 0 =================
    pre = 'blocks.0.attn_temporal'
    for j in range(NF):
        route(pre, 0, j, F + j, TM + j)      # head 0: uniform -> temporal mean
        route(pre, 1, j, F + j, NX + j)      # head 1: next frame
    for t in range(T):
        tgt = t + 1 if t < T - 1 else T - 2
        setq(pre, 1, tgt, TIME + t, A)
        setk(pre, 1, t, TIME + t, A)

    pre = 'blocks.0.attn_spatial'
    route(pre, 0, 0, F, FMALL)               # head 0: uniform frame mean
    sector_head(pre, 1)                      # head 1: sector mean
    route(pre, 1, 0, F, SMM)
    for i in range(GR):                      # head 2: left-right mirrored patch
        setq(pre, 2, i, ROW + i, A)
        setk(pre, 2, i, ROW + i, A)
        setq(pre, 2, 14 + i, COL + (13 - i), A)
        setk(pre, 2, 14 + i, COL + i, A)
    route(pre, 2, 0, F, MIR)
    for i in range(GR):                      # head 3: same row within sector
        setq(pre, 3, i, ROW + i, A)
        setk(pre, 3, i, ROW + i, A)
    sector_head(pre, 3, 14)
    route(pre, 3, 0, F, RM)
    for i in range(GR):                      # head 4: same column within sector
        setq(pre, 4, i, COL + i, A)
        setk(pre, 4, i, COL + i, A)
    sector_head(pre, 4, 14)
    route(pre, 4, 0, F, CM)
    for i in range(GR):                      # head 5: 3x3 neighbourhood mean
        for d in (-1, 0, 1):
            if 0 <= i + d < GR:
                setq(pre, 5, i, ROW + i + d, A)
                setq(pre, 5, 14 + i, COL + i + d, A)
        setk(pre, 5, i, ROW + i, A)
        setk(pre, 5, 14 + i, COL + i, A)
    route(pre, 5, 0, F, LM)

    # MLP 0: local energies
    add_abs(0, [(F, 1), (SMM, -1)], E + 0)                 # contrast vs sector mean
    add_abs(0, [(F, 1), (LM, -1)], E + 1)                  # local (3x3) contrast
    add_abs(0, [(F, 1), (MIR, -1)], E + 2)                 # left-right asymmetry
    add_abs(0, [(RM, 1), (SMM, -1)], E + 3)                # depth profile
    add_abs(0, [(CM, 1), (SMM, -1)], E + 4)                # lateral profile
    add_abs(0, [(F, 1), (TM, -1)], E + 5, k=400.0)         # motion amplitude
    add_abs(0, [(F, 1), (NX, -1)], E + 6, k=400.0)         # frame-to-frame change
    add_abs(0, [(F + 1, 1)], E + 7)
    add_abs(0, [(F + 2, 1)], E + 8)
    add_abs(0, [(F + 3, 1)], E + 9)
    add_abs(0, [(F + 4, 1)], E + 10)
    add_abs(0, [(F + 5, 1)], E + 11)
    add_abs(0, [(F + 8, 1)], E + 12)
    add_abs(0, [(F + 6, 1)], E + 13)
    add_abs(0, [(F + 7, 1)], E + 13)
    add_abs(0, [(F + 9, 1)], E + 14)
    add_abs(0, [(F + 10, 1)], E + 15)                      # noise (checker)
    add_abs(0, [(F + 11, 1)], E + 16, 0.5)
    add_abs(0, [(F + 12, 1)], E + 16, 0.5)
    add_abs(0, [(F + 13, 1)], E + 17, 0.5)
    add_abs(0, [(F + 14, 1)], E + 17, 0.5)
    add_abs(0, [(F + 15, 1)], E + 18, 0.5)
    add_abs(0, [(F + 16, 1)], E + 18, 0.5)
    add_clip01(0, [(F, -1 / 0.08)], 0.18 / 0.08, E + 19)   # dark (cavity) indicator
    add_clip01(0, [(F, 1 / 0.10)], -0.22 / 0.10, E + 20)   # bright (wall) indicator
    add_clip01(0, [(F, 10.0)], -7.5, E + 21)               # saturation indicator
    add_abs(0, [(F + 1, 1), (TM + 1, -1)], E + 22, 0.5, k=400.0)
    add_abs(0, [(F + 2, 1), (TM + 2, -1)], E + 22, 0.5, k=400.0)
    add_abs(0, [(F + 10, 1), (NX + 10, -1)], E + 23)
    for j in (1, 2, 3, 4):
        add_abs(0, [(TM + j, 1)], E + 24, 0.5)             # persistent edges
    add_abs(0, [(TM + 11, 1)], E + 25, 0.5)
    add_abs(0, [(TM + 12, 1)], E + 25, 0.5)
    add_abs(0, [(TM + 10, 1)], E + 26)

    # ================= BLOCK 1: clip-level pooling + log-domain stats =================
    pre = 'blocks.1.attn_temporal'
    for j in range(NE):
        route(pre, 0, j, E + j, TE + j)
    route(pre, 0, 27, SMM, TSM)
    route(pre, 0, 28, FMALL, TFM)
    pre = 'blocks.1.attn_spatial'
    sector_head(pre, 1)
    for j in range(NE):
        route(pre, 1, j, TE + j, Gc + j)
    route(pre, 0, 0, TE + 19, GA)

    # log of sector brightness and of coarse edge energy (gain-invariant ratios later)
    add_log(1, [(TSM, 1.0)], LG + 0)
    add_log(1, [(Gc + 7, 0.5), (Gc + 8, 0.5), (Gc + 9, 0.5), (Gc + 10, 0.5)], LG + 1)

    # ================= BLOCK 2: decision score =================
    # (a) relative cavity/wall contrast: spread of patch brightness / sector brightness > 0.5
    wA = 0.0003
    add_clip11(2, [(Gc + 0, 1.0 / wA), (TSM, -0.5 / wA)], 0.0, Q, 3.0, 20.0)
    # (b) continuous: log(edge energy / brightness), centred at ln(0.26), linear over +-6 nats
    add_clip11(2, [(LG + 1, 1.0 / 6.0), (LG + 0, -1.0 / 6.0)], 1.35 / 6.0, Q, 1.4, 20.0)

    # blocks 3..11 stay all-zero => exact identity blocks

    # ---------------- head (balanced, symmetric) ----------------
    W['heads.quality.weight'][0, Q] = 0.5     # good
    W['heads.quality.weight'][1, Q] = -0.5    # bad

    out = {}
    for kname, v in W.items():
        out[kname] = np.nan_to_num(np.asarray(v, dtype=np.float32))
    return out
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `quality`: balanced accuracy 0.500 (chance 0.500), accuracy 0.500
AUROC of your `bad` probability: 0.759 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             1.000                         160
bad              0.000                           0
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      80             0
bad                       80             0
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import numpy as np
import math


def build_weights():
    D, NH, DH, FF, NL, GR, T, PS = 384, 6, 64, 1536, 12, 14, 16, 16
    W = {}
    W['pos_spatial'] = np.zeros((GR * GR, D), np.float32)
    W['pos_temporal'] = np.zeros((T, D), np.float32)
    W['patch_embed.weight'] = np.zeros((D, PS * PS), np.float32)
    W['patch_embed.bias'] = np.zeros(D, np.float32)
    for b in range(NL):
        p = 'blocks.%d.' % b
        for a in ('attn_temporal', 'attn_spatial'):
            W[p + a + '.qkv.weight'] = np.zeros((3 * D, D), np.float32)
            W[p + a + '.qkv.bias'] = np.zeros(3 * D, np.float32)
            W[p + a + '.proj.weight'] = np.zeros((D, D), np.float32)
            W[p + a + '.proj.bias'] = np.zeros(D, np.float32)
        W[p + 'fc1.weight'] = np.zeros((FF, D), np.float32)
        W[p + 'fc1.bias'] = np.zeros(FF, np.float32)
        W[p + 'fc2.weight'] = np.zeros((D, FF), np.float32)
        W[p + 'fc2.bias'] = np.zeros(D, np.float32)
    W['heads.quality.weight'] = np.zeros((2, D), np.float32)
    W['heads.quality.bias'] = np.zeros(2, np.float32)

    # ---------------- channel layout ----------------
    F = 0          # 17 raw patch features
    ONE, SEC = 20, 21
    ROW, COL, TIME = 30, 44, 58
    TM, NX = 80, 100            # temporal mean / next-frame of raw features
    FMALL, SMM, MIR, RM, CM, LM = 120, 121, 122, 123, 124, 125
    E = 140        # 27 local energies
    TE = 170       # temporal mean of energies
    TSM, TFM = 198, 199
    Gc = 200       # sector-pooled clip-level stats
    GA = 230
    LG = 320       # log-domain clip-level stats
    Q = 310
    NF, NE = 17, 27
    A = math.sqrt(120.0)   # A^2/8 = 15 logit gap

    # ---------------- patch filters ----------------
    yy, xx = np.meshgrid(np.arange(16), np.arange(16), indexing='ij')

    def diff(pos, neg):
        pos = pos.astype(np.float64)
        neg = neg.astype(np.float64)
        return pos / pos.sum() - neg / neg.sum()

    rr = np.sqrt((xx - 7.5) ** 2 + (yy - 7.5) ** 2)
    cen = (xx >= 4) & (xx < 12) & (yy >= 4) & (yy < 12)
    ring = (rr >= 3.5) & (rr < 6.5)
    sad = ((xx >= 8) == (yy >= 8))
    f = []
    f.append(np.full((16, 16), 1.0 / 256.0))                    # 0 mean
    f.append(diff(xx >= 8, xx < 8))                             # 1 gx
    f.append(diff(yy >= 8, yy < 8))                             # 2 gy
    f.append(diff(xx > yy, xx < yy))                            # 3 diag
    f.append(diff(xx + yy < 15, xx + yy > 15))                  # 4 anti-diag
    f.append(diff(cen, ~cen))                                   # 5 centre-surround
    f.append(diff((yy >= 4) & (yy < 12), (yy < 4) | (yy >= 12)))  # 6 horizontal bar
    f.append(diff((xx >= 4) & (xx < 12), (xx < 4) | (xx >= 12)))  # 7 vertical bar
    f.append(diff(ring, ~ring))                                 # 8 ring / arc
    f.append(diff(sad, ~sad))                                   # 9 saddle / corner
    f.append(((-1.0) ** (xx + yy)) / 16.0)                      # 10 checkerboard (noise)
    f.append(((-1.0) ** xx) / 16.0)                             # 11 period-2 columns
    f.append(((-1.0) ** yy) / 16.0)                             # 12 period-2 rows
    f.append(np.where((xx // 2) % 2 == 0, 1.0, -1.0) / 16.0)    # 13 period-4 x
    f.append(np.where((yy // 2) % 2 == 0, 1.0, -1.0) / 16.0)    # 14 period-4 y
    f.append(np.cos(2 * np.pi * (xx + 0.5) / 8.0) * math.sqrt(2.0) / 16.0)  # 15 period-8 x
    f.append(np.cos(2 * np.pi * (yy + 0.5) / 8.0) * math.sqrt(2.0) / 16.0)  # 16 period-8 y
    for i in range(NF):
        W['patch_embed.weight'][F + i, :] = f[i].reshape(-1).astype(np.float32)
    W['patch_embed.bias'][ONE] = 1.0

    # ---------------- positional codes ----------------
    for r in range(GR):
        for c in range(GR):
            pidx = r * GR + c
            cy, cx = r * 16 + 8.0, c * 16 + 8.0
            dx, dy = cx - 112.0, cy
            rad = math.hypot(dx, dy)
            ang = math.degrees(math.atan2(abs(dx), dy))
            if ang <= 47.0 and rad <= 222.0:
                W['pos_spatial'][pidx, SEC] = 1.0
            W['pos_spatial'][pidx, ROW + r] = 1.0
            W['pos_spatial'][pidx, COL + c] = 1.0
    for t in range(T):
        W['pos_temporal'][t, TIME + t] = 1.0

    # ---------------- helpers ----------------
    def setq(pre, h, i, ch, val):
        W[pre + '.qkv.weight'][h * DH + i, ch] += val

    def setk(pre, h, i, ch, val):
        W[pre + '.qkv.weight'][D + h * DH + i, ch] += val

    def route(pre, h, i, src, dst, gain=1.0):
        W[pre + '.qkv.weight'][2 * D + h * DH + i, src] += 1.0
        W[pre + '.proj.weight'][dst, h * DH + i] += gain

    cnt = [0] * NL

    def unit(b, terms, bias, outs, k):
        u = cnt[b]
        cnt[b] += 1
        assert u < FF
        for ch, c in terms:
            W['blocks.%d.fc1.weight' % b][u, ch] += k * c
        W['blocks.%d.fc1.bias' % b][u] += k * bias
        for ch, c in outs:
            W['blocks.%d.fc2.weight' % b][ch, u] += c / k

    def add_abs(b, terms, out, coef=1.0, k=200.0):
        unit(b, terms, 0.0, [(out, coef)], k)
        unit(b, [(ch, -c) for ch, c in terms], 0.0, [(out, coef)], k)

    def add_relu(b, terms, bias, out, coef=1.0, k=30.0):
        unit(b, terms, bias, [(out, coef)], k)

    def add_clip01(b, terms, bias, out, coef=1.0, k=30.0):
        unit(b, terms, bias, [(out, coef)], k)
        unit(b, terms, bias - 1.0, [(out, -coef)], k)

    def add_clip11(b, terms, bias, out, coef=1.0, k=20.0):
        unit(b, terms, bias + 1.0, [(out, coef)], k)
        unit(b, terms, bias - 1.0, [(out, -coef)], k)
        W['blocks.%d.fc2.bias' % b][out] += -coef

    def add_log(b, terms, out, x0=0.001, rho=1.4, n=21):
        # piecewise-linear ln(x) on [x0, x0*rho^n], clamped below at ln(x0)
        prev = 0.0
        for i in range(n):
            xi = x0 * (rho ** i)
            s = math.log(rho) / (xi * (rho - 1.0))
            unit(b, terms, -xi, [(out, s - prev)], 10.0 / xi)
            prev = s
        W['blocks.%d.fc2.bias' % b][out] += math.log(x0)

    def sector_head(pre, h, qi=0):
        setq(pre, h, qi, ONE, A)
        setk(pre, h, qi, SEC, A)

    # ================= BLOCK 0 =================
    pre = 'blocks.0.attn_temporal'
    for j in range(NF):
        route(pre, 0, j, F + j, TM + j)      # head 0: uniform -> temporal mean
        route(pre, 1, j, F + j, NX + j)      # head 1: next frame
    for t in range(T):
        tgt = t + 1 if t < T - 1 else T - 2
        setq(pre, 1, tgt, TIME + t, A)
        setk(pre, 1, t, TIME + t, A)

    pre = 'blocks.0.attn_spatial'
    route(pre, 0, 0, F, FMALL)               # head 0: uniform frame mean
    sector_head(pre, 1)                      # head 1: sector mean
    route(pre, 1, 0, F, SMM)
    for i in range(GR):                      # head 2: left-right mirrored patch
        setq(pre, 2, i, ROW + i, A)
        setk(pre, 2, i, ROW + i, A)
        setq(pre, 2, 14 + i, COL + (13 - i), A)
        setk(pre, 2, 14 + i, COL + i, A)
    route(pre, 2, 0, F, MIR)
    for i in range(GR):                      # head 3: same row within sector
        setq(pre, 3, i, ROW + i, A)
        setk(pre, 3, i, ROW + i, A)
    sector_head(pre, 3, 14)
    route(pre, 3, 0, F, RM)
    for i in range(GR):                      # head 4: same column within sector
        setq(pre, 4, i, COL + i, A)
        setk(pre, 4, i, COL + i, A)
    sector_head(pre, 4, 14)
    route(pre, 4, 0, F, CM)
    for i in range(GR):                      # head 5: 3x3 neighbourhood mean
        for d in (-1, 0, 1):
            if 0 <= i + d < GR:
                setq(pre, 5, i, ROW + i + d, A)
                setq(pre, 5, 14 + i, COL + i + d, A)
        setk(pre, 5, i, ROW + i, A)
        setk(pre, 5, 14 + i, COL + i, A)
    route(pre, 5, 0, F, LM)

    # MLP 0: local energies
    add_abs(0, [(F, 1), (SMM, -1)], E + 0)                 # contrast vs sector mean
    add_abs(0, [(F, 1), (LM, -1)], E + 1)                  # local (3x3) contrast
    add_abs(0, [(F, 1), (MIR, -1)], E + 2)                 # left-right asymmetry
    add_abs(0, [(RM, 1), (SMM, -1)], E + 3)                # depth profile
    add_abs(0, [(CM, 1), (SMM, -1)], E + 4)                # lateral profile
    add_abs(0, [(F, 1), (TM, -1)], E + 5, k=400.0)         # motion amplitude
    add_abs(0, [(F, 1), (NX, -1)], E + 6, k=400.0)         # frame-to-frame change
    add_abs(0, [(F + 1, 1)], E + 7)
    add_abs(0, [(F + 2, 1)], E + 8)
    add_abs(0, [(F + 3, 1)], E + 9)
    add_abs(0, [(F + 4, 1)], E + 10)
    add_abs(0, [(F + 5, 1)], E + 11)
    add_abs(0, [(F + 8, 1)], E + 12)
    add_abs(0, [(F + 6, 1)], E + 13)
    add_abs(0, [(F + 7, 1)], E + 13)
    add_abs(0, [(F + 9, 1)], E + 14)
    add_abs(0, [(F + 10, 1)], E + 15)                      # noise (checker)
    add_abs(0, [(F + 11, 1)], E + 16, 0.5)
    add_abs(0, [(F + 12, 1)], E + 16, 0.5)
    add_abs(0, [(F + 13, 1)], E + 17, 0.5)
    add_abs(0, [(F + 14, 1)], E + 17, 0.5)
    add_abs(0, [(F + 15, 1)], E + 18, 0.5)
    add_abs(0, [(F + 16, 1)], E + 18, 0.5)
    add_clip01(0, [(F, -1 / 0.08)], 0.18 / 0.08, E + 19)   # dark (cavity) indicator
    add_clip01(0, [(F, 1 / 0.10)], -0.22 / 0.10, E + 20)   # bright (wall) indicator
    add_clip01(0, [(F, 10.0)], -7.5, E + 21)               # saturation indicator
    add_abs(0, [(F + 1, 1), (TM + 1, -1)], E + 22, 0.5, k=400.0)
    add_abs(0, [(F + 2, 1), (TM + 2, -1)], E + 22, 0.5, k=400.0)
    add_abs(0, [(F + 10, 1), (NX + 10, -1)], E + 23)
    for j in (1, 2, 3, 4):
        add_abs(0, [(TM + j, 1)], E + 24, 0.5)             # persistent edges
    add_abs(0, [(TM + 11, 1)], E + 25, 0.5)
    add_abs(0, [(TM + 12, 1)], E + 25, 0.5)
    add_abs(0, [(TM + 10, 1)], E + 26)

    # ================= BLOCK 1: clip-level pooling + log-domain stats =================
    pre = 'blocks.1.attn_temporal'
    for j in range(NE):
        route(pre, 0, j, E + j, TE + j)
    route(pre, 0, 27, SMM, TSM)
    route(pre, 0, 28, FMALL, TFM)
    pre = 'blocks.1.attn_spatial'
    sector_head(pre, 1)
    for j in range(NE):
        route(pre, 1, j, TE + j, Gc + j)
    route(pre, 0, 0, TE + 19, GA)

    # log of sector brightness and of coarse edge energy (gain-invariant ratios later)
    add_log(1, [(TSM, 1.0)], LG + 0)
    add_log(1, [(Gc + 7, 0.5), (Gc + 8, 0.5), (Gc + 9, 0.5), (Gc + 10, 0.5)], LG + 1)

    # ================= BLOCK 2: decision score =================
    # (a) relative cavity/wall contrast: spread of patch brightness / sector brightness > 0.5
    wA = 0.0003
    add_clip11(2, [(Gc + 0, 1.0 / wA), (TSM, -0.5 / wA)], 0.0, Q, 3.0, 20.0)
    # (b) continuous: log(edge energy / brightness), centred at ln(0.26), linear over +-6 nats
    add_clip11(2, [(LG + 1, 1.0 / 6.0), (LG + 0, -1.0 / 6.0)], 1.35 / 6.0, Q, 1.4, 20.0)

    # blocks 3..11 stay all-zero => exact identity blocks

    # ---------------- head (balanced, symmetric) ----------------
    W['heads.quality.weight'][0, Q] = 0.5     # good
    W['heads.quality.weight'][1, Q] = -0.5    # bad

    out = {}
    for kname, v in W.items():
        out[kname] = np.nan_to_num(np.asarray(v, dtype=np.float32))
    return out
```

</details>

## Round 2

<details><summary>Prompt</summary>

Results of round 1 (you have 4 more revision(s) after this one).

We ran the network from your last reply on 160 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `quality`: balanced accuracy 0.500 (chance 0.500), accuracy 0.500
AUROC of your `bad` probability: 0.759 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             1.000                         160
bad              0.000                           0
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      80             0
bad                       80             0

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

Round 1 was informative even though balanced accuracy was at chance: every clip passed my contrast threshold, so all 160 were called good, and the 0.759 AUROC came entirely from the secondary feature. That feature is log(within-patch edge energy / sector brightness), with higher meaning good. I therefore promote it to the decision feature in this revision.

**What changed**

- **Decision feature:** edge energy over sector brightness, thresholded at a ratio of 0.368 (ln ≈ −1.0). This threshold is still a guess; this round's confusion matrix will tell me where it sits in the data.
- **Ranking feature:** log of mid-frequency energy (period-4 and period-8 filters) over coarse edge energy, a gain-invariant sharpness measure. It only orders clips within each decision bin, so I can read off whether it adds information beyond the edge ratio.
- **Unchanged:** blocks 0-1 feature extraction and pooling, the symmetric ±0.5·Q head with zero biases, and identity blocks 3-11.

The code has not been run. If the threshold is badly off, balanced accuracy could again be near chance while AUROC stays informative.

```python
import numpy as np
import math


def build_weights():
    D, NH, DH, FF, NL, GR, T, PS = 384, 6, 64, 1536, 12, 14, 16, 16
    W = {}
    W['pos_spatial'] = np.zeros((GR * GR, D), np.float32)
    W['pos_temporal'] = np.zeros((T, D), np.float32)
    W['patch_embed.weight'] = np.zeros((D, PS * PS), np.float32)
    W['patch_embed.bias'] = np.zeros(D, np.float32)
    for b in range(NL):
        p = 'blocks.%d.' % b
        for a in ('attn_temporal', 'attn_spatial'):
            W[p + a + '.qkv.weight'] = np.zeros((3 * D, D), np.float32)
            W[p + a + '.qkv.bias'] = np.zeros(3 * D, np.float32)
            W[p + a + '.proj.weight'] = np.zeros((D, D), np.float32)
            W[p + a + '.proj.bias'] = np.zeros(D, np.float32)
        W[p + 'fc1.weight'] = np.zeros((FF, D), np.float32)
        W[p + 'fc1.bias'] = np.zeros(FF, np.float32)
        W[p + 'fc2.weight'] = np.zeros((D, FF), np.float32)
        W[p + 'fc2.bias'] = np.zeros(D, np.float32)
    W['heads.quality.weight'] = np.zeros((2, D), np.float32)
    W['heads.quality.bias'] = np.zeros(2, np.float32)

    # ---------------- channel layout ----------------
    F = 0          # 17 raw patch features
    ONE, SEC = 20, 21
    ROW, COL, TIME = 30, 44, 58
    TM, NX = 80, 100            # temporal mean / next-frame of raw features
    FMALL, SMM, MIR, RM, CM, LM = 120, 121, 122, 123, 124, 125
    E = 140        # 27 local energies
    TE = 170       # temporal mean of energies
    TSM, TFM = 198, 199
    Gc = 200       # sector-pooled clip-level stats
    GA = 230
    LG = 320       # log-domain clip-level stats
    Q = 310
    NF, NE = 17, 27
    A = math.sqrt(120.0)   # A^2/8 = 15 logit gap

    # ---------------- patch filters ----------------
    yy, xx = np.meshgrid(np.arange(16), np.arange(16), indexing='ij')

    def diff(pos, neg):
        pos = pos.astype(np.float64)
        neg = neg.astype(np.float64)
        return pos / pos.sum() - neg / neg.sum()

    rr = np.sqrt((xx - 7.5) ** 2 + (yy - 7.5) ** 2)
    cen = (xx >= 4) & (xx < 12) & (yy >= 4) & (yy < 12)
    ring = (rr >= 3.5) & (rr < 6.5)
    sad = ((xx >= 8) == (yy >= 8))
    f = []
    f.append(np.full((16, 16), 1.0 / 256.0))                    # 0 mean
    f.append(diff(xx >= 8, xx < 8))                             # 1 gx
    f.append(diff(yy >= 8, yy < 8))                             # 2 gy
    f.append(diff(xx > yy, xx < yy))                            # 3 diag
    f.append(diff(xx + yy < 15, xx + yy > 15))                  # 4 anti-diag
    f.append(diff(cen, ~cen))                                   # 5 centre-surround
    f.append(diff((yy >= 4) & (yy < 12), (yy < 4) | (yy >= 12)))  # 6 horizontal bar
    f.append(diff((xx >= 4) & (xx < 12), (xx < 4) | (xx >= 12)))  # 7 vertical bar
    f.append(diff(ring, ~ring))                                 # 8 ring / arc
    f.append(diff(sad, ~sad))                                   # 9 saddle / corner
    f.append(((-1.0) ** (xx + yy)) / 16.0)                      # 10 checkerboard (noise)
    f.append(((-1.0) ** xx) / 16.0)                             # 11 period-2 columns
    f.append(((-1.0) ** yy) / 16.0)                             # 12 period-2 rows
    f.append(np.where((xx // 2) % 2 == 0, 1.0, -1.0) / 16.0)    # 13 period-4 x
    f.append(np.where((yy // 2) % 2 == 0, 1.0, -1.0) / 16.0)    # 14 period-4 y
    f.append(np.cos(2 * np.pi * (xx + 0.5) / 8.0) * math.sqrt(2.0) / 16.0)  # 15 period-8 x
    f.append(np.cos(2 * np.pi * (yy + 0.5) / 8.0) * math.sqrt(2.0) / 16.0)  # 16 period-8 y
    for i in range(NF):
        W['patch_embed.weight'][F + i, :] = f[i].reshape(-1).astype(np.float32)
    W['patch_embed.bias'][ONE] = 1.0

    # ---------------- positional codes ----------------
    for r in range(GR):
        for c in range(GR):
            pidx = r * GR + c
            cy, cx = r * 16 + 8.0, c * 16 + 8.0
            dx, dy = cx - 112.0, cy
            rad = math.hypot(dx, dy)
            ang = math.degrees(math.atan2(abs(dx), dy))
            if ang <= 47.0 and rad <= 222.0:
                W['pos_spatial'][pidx, SEC] = 1.0
            W['pos_spatial'][pidx, ROW + r] = 1.0
            W['pos_spatial'][pidx, COL + c] = 1.0
    for t in range(T):
        W['pos_temporal'][t, TIME + t] = 1.0

    # ---------------- helpers ----------------
    def setq(pre, h, i, ch, val):
        W[pre + '.qkv.weight'][h * DH + i, ch] += val

    def setk(pre, h, i, ch, val):
        W[pre + '.qkv.weight'][D + h * DH + i, ch] += val

    def route(pre, h, i, src, dst, gain=1.0):
        W[pre + '.qkv.weight'][2 * D + h * DH + i, src] += 1.0
        W[pre + '.proj.weight'][dst, h * DH + i] += gain

    cnt = [0] * NL

    def unit(b, terms, bias, outs, k):
        u = cnt[b]
        cnt[b] += 1
        assert u < FF
        for ch, c in terms:
            W['blocks.%d.fc1.weight' % b][u, ch] += k * c
        W['blocks.%d.fc1.bias' % b][u] += k * bias
        for ch, c in outs:
            W['blocks.%d.fc2.weight' % b][ch, u] += c / k

    def add_abs(b, terms, out, coef=1.0, k=200.0):
        unit(b, terms, 0.0, [(out, coef)], k)
        unit(b, [(ch, -c) for ch, c in terms], 0.0, [(out, coef)], k)

    def add_relu(b, terms, bias, out, coef=1.0, k=30.0):
        unit(b, terms, bias, [(out, coef)], k)

    def add_clip01(b, terms, bias, out, coef=1.0, k=30.0):
        unit(b, terms, bias, [(out, coef)], k)
        unit(b, terms, bias - 1.0, [(out, -coef)], k)

    def add_clip11(b, terms, bias, out, coef=1.0, k=20.0):
        unit(b, terms, bias + 1.0, [(out, coef)], k)
        unit(b, terms, bias - 1.0, [(out, -coef)], k)
        W['blocks.%d.fc2.bias' % b][out] += -coef

    def add_log(b, terms, out, x0=0.001, rho=1.4, n=21):
        # piecewise-linear ln(x) on [x0, x0*rho^n], clamped below at ln(x0)
        prev = 0.0
        for i in range(n):
            xi = x0 * (rho ** i)
            s = math.log(rho) / (xi * (rho - 1.0))
            unit(b, terms, -xi, [(out, s - prev)], 10.0 / xi)
            prev = s
        W['blocks.%d.fc2.bias' % b][out] += math.log(x0)

    def sector_head(pre, h, qi=0):
        setq(pre, h, qi, ONE, A)
        setk(pre, h, qi, SEC, A)

    # ================= BLOCK 0 =================
    pre = 'blocks.0.attn_temporal'
    for j in range(NF):
        route(pre, 0, j, F + j, TM + j)      # head 0: uniform -> temporal mean
        route(pre, 1, j, F + j, NX + j)      # head 1: next frame
    for t in range(T):
        tgt = t + 1 if t < T - 1 else T - 2
        setq(pre, 1, tgt, TIME + t, A)
        setk(pre, 1, t, TIME + t, A)

    pre = 'blocks.0.attn_spatial'
    route(pre, 0, 0, F, FMALL)               # head 0: uniform frame mean
    sector_head(pre, 1)                      # head 1: sector mean
    route(pre, 1, 0, F, SMM)
    for i in range(GR):                      # head 2: left-right mirrored patch
        setq(pre, 2, i, ROW + i, A)
        setk(pre, 2, i, ROW + i, A)
        setq(pre, 2, 14 + i, COL + (13 - i), A)
        setk(pre, 2, 14 + i, COL + i, A)
    route(pre, 2, 0, F, MIR)
    for i in range(GR):                      # head 3: same row within sector
        setq(pre, 3, i, ROW + i, A)
        setk(pre, 3, i, ROW + i, A)
    sector_head(pre, 3, 14)
    route(pre, 3, 0, F, RM)
    for i in range(GR):                      # head 4: same column within sector
        setq(pre, 4, i, COL + i, A)
        setk(pre, 4, i, COL + i, A)
    sector_head(pre, 4, 14)
    route(pre, 4, 0, F, CM)
    for i in range(GR):                      # head 5: 3x3 neighbourhood mean
        for d in (-1, 0, 1):
            if 0 <= i + d < GR:
                setq(pre, 5, i, ROW + i + d, A)
                setq(pre, 5, 14 + i, COL + i + d, A)
        setk(pre, 5, i, ROW + i, A)
        setk(pre, 5, 14 + i, COL + i, A)
    route(pre, 5, 0, F, LM)

    # MLP 0: local energies
    add_abs(0, [(F, 1), (SMM, -1)], E + 0)                 # contrast vs sector mean
    add_abs(0, [(F, 1), (LM, -1)], E + 1)                  # local (3x3) contrast
    add_abs(0, [(F, 1), (MIR, -1)], E + 2)                 # left-right asymmetry
    add_abs(0, [(RM, 1), (SMM, -1)], E + 3)                # depth profile
    add_abs(0, [(CM, 1), (SMM, -1)], E + 4)                # lateral profile
    add_abs(0, [(F, 1), (TM, -1)], E + 5, k=400.0)         # motion amplitude
    add_abs(0, [(F, 1), (NX, -1)], E + 6, k=400.0)         # frame-to-frame change
    add_abs(0, [(F + 1, 1)], E + 7)
    add_abs(0, [(F + 2, 1)], E + 8)
    add_abs(0, [(F + 3, 1)], E + 9)
    add_abs(0, [(F + 4, 1)], E + 10)
    add_abs(0, [(F + 5, 1)], E + 11)
    add_abs(0, [(F + 8, 1)], E + 12)
    add_abs(0, [(F + 6, 1)], E + 13)
    add_abs(0, [(F + 7, 1)], E + 13)
    add_abs(0, [(F + 9, 1)], E + 14)
    add_abs(0, [(F + 10, 1)], E + 15)                      # noise (checker)
    add_abs(0, [(F + 11, 1)], E + 16, 0.5)
    add_abs(0, [(F + 12, 1)], E + 16, 0.5)
    add_abs(0, [(F + 13, 1)], E + 17, 0.5)
    add_abs(0, [(F + 14, 1)], E + 17, 0.5)
    add_abs(0, [(F + 15, 1)], E + 18, 0.5)
    add_abs(0, [(F + 16, 1)], E + 18, 0.5)
    add_clip01(0, [(F, -1 / 0.08)], 0.18 / 0.08, E + 19)   # dark (cavity) indicator
    add_clip01(0, [(F, 1 / 0.10)], -0.22 / 0.10, E + 20)   # bright (wall) indicator
    add_clip01(0, [(F, 10.0)], -7.5, E + 21)               # saturation indicator
    add_abs(0, [(F + 1, 1), (TM + 1, -1)], E + 22, 0.5, k=400.0)
    add_abs(0, [(F + 2, 1), (TM + 2, -1)], E + 22, 0.5, k=400.0)
    add_abs(0, [(F + 10, 1), (NX + 10, -1)], E + 23)
    for j in (1, 2, 3, 4):
        add_abs(0, [(TM + j, 1)], E + 24, 0.5)             # persistent edges
    add_abs(0, [(TM + 11, 1)], E + 25, 0.5)
    add_abs(0, [(TM + 12, 1)], E + 25, 0.5)
    add_abs(0, [(TM + 10, 1)], E + 26)

    # ================= BLOCK 1: clip-level pooling + log-domain stats =================
    pre = 'blocks.1.attn_temporal'
    for j in range(NE):
        route(pre, 0, j, E + j, TE + j)
    route(pre, 0, 27, SMM, TSM)
    route(pre, 0, 28, FMALL, TFM)
    pre = 'blocks.1.attn_spatial'
    sector_head(pre, 1)
    for j in range(NE):
        route(pre, 1, j, TE + j, Gc + j)
    route(pre, 0, 0, TE + 19, GA)

    EDGE = [(Gc + 7, 0.5), (Gc + 8, 0.5), (Gc + 9, 0.5), (Gc + 10, 0.5)]
    add_log(1, [(TSM, 1.0)], LG + 0)                       # ln sector brightness
    add_log(1, EDGE, LG + 1)                               # ln coarse edge energy
    add_log(1, [(Gc + 17, 1.0), (Gc + 18, 1.0)], LG + 2)   # ln mid-frequency energy

    # ================= BLOCK 2: decision score =================
    # (a) decision: edge energy relative to sector brightness  (ratio > 0.368, ln = -1.0)
    wA = 0.0002
    add_clip11(2, [(ch, c / wA) for ch, c in EDGE] + [(TSM, -0.368 / wA)], 0.0, Q, 3.0, 20.0)
    # (b) ranking within bins: sharpness = ln(mid-frequency energy / coarse edge energy)
    add_clip11(2, [(LG + 2, 1.0 / 6.0), (LG + 1, -1.0 / 6.0)], -0.5 / 6.0, Q, 1.4, 20.0)

    # blocks 3..11 stay all-zero => exact identity blocks

    # ---------------- head (balanced, symmetric) ----------------
    W['heads.quality.weight'][0, Q] = 0.5     # good
    W['heads.quality.weight'][1, Q] = -0.5    # bad

    out = {}
    for kname, v in W.items():
        out[kname] = np.nan_to_num(np.asarray(v, dtype=np.float32))
    return out
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `quality`: balanced accuracy 0.500 (chance 0.500), accuracy 0.500
AUROC of your `bad` probability: 0.381 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             1.000                         160
bad              0.000                           0
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      80             0
bad                       80             0
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import numpy as np
import math


def build_weights():
    D, NH, DH, FF, NL, GR, T, PS = 384, 6, 64, 1536, 12, 14, 16, 16
    W = {}
    W['pos_spatial'] = np.zeros((GR * GR, D), np.float32)
    W['pos_temporal'] = np.zeros((T, D), np.float32)
    W['patch_embed.weight'] = np.zeros((D, PS * PS), np.float32)
    W['patch_embed.bias'] = np.zeros(D, np.float32)
    for b in range(NL):
        p = 'blocks.%d.' % b
        for a in ('attn_temporal', 'attn_spatial'):
            W[p + a + '.qkv.weight'] = np.zeros((3 * D, D), np.float32)
            W[p + a + '.qkv.bias'] = np.zeros(3 * D, np.float32)
            W[p + a + '.proj.weight'] = np.zeros((D, D), np.float32)
            W[p + a + '.proj.bias'] = np.zeros(D, np.float32)
        W[p + 'fc1.weight'] = np.zeros((FF, D), np.float32)
        W[p + 'fc1.bias'] = np.zeros(FF, np.float32)
        W[p + 'fc2.weight'] = np.zeros((D, FF), np.float32)
        W[p + 'fc2.bias'] = np.zeros(D, np.float32)
    W['heads.quality.weight'] = np.zeros((2, D), np.float32)
    W['heads.quality.bias'] = np.zeros(2, np.float32)

    # ---------------- channel layout ----------------
    F = 0          # 17 raw patch features
    ONE, SEC = 20, 21
    ROW, COL, TIME = 30, 44, 58
    TM, NX = 80, 100            # temporal mean / next-frame of raw features
    FMALL, SMM, MIR, RM, CM, LM = 120, 121, 122, 123, 124, 125
    E = 140        # 27 local energies
    TE = 170       # temporal mean of energies
    TSM, TFM = 198, 199
    Gc = 200       # sector-pooled clip-level stats
    GA = 230
    LG = 320       # log-domain clip-level stats
    Q = 310
    NF, NE = 17, 27
    A = math.sqrt(120.0)   # A^2/8 = 15 logit gap

    # ---------------- patch filters ----------------
    yy, xx = np.meshgrid(np.arange(16), np.arange(16), indexing='ij')

    def diff(pos, neg):
        pos = pos.astype(np.float64)
        neg = neg.astype(np.float64)
        return pos / pos.sum() - neg / neg.sum()

    rr = np.sqrt((xx - 7.5) ** 2 + (yy - 7.5) ** 2)
    cen = (xx >= 4) & (xx < 12) & (yy >= 4) & (yy < 12)
    ring = (rr >= 3.5) & (rr < 6.5)
    sad = ((xx >= 8) == (yy >= 8))
    f = []
    f.append(np.full((16, 16), 1.0 / 256.0))                    # 0 mean
    f.append(diff(xx >= 8, xx < 8))                             # 1 gx
    f.append(diff(yy >= 8, yy < 8))                             # 2 gy
    f.append(diff(xx > yy, xx < yy))                            # 3 diag
    f.append(diff(xx + yy < 15, xx + yy > 15))                  # 4 anti-diag
    f.append(diff(cen, ~cen))                                   # 5 centre-surround
    f.append(diff((yy >= 4) & (yy < 12), (yy < 4) | (yy >= 12)))  # 6 horizontal bar
    f.append(diff((xx >= 4) & (xx < 12), (xx < 4) | (xx >= 12)))  # 7 vertical bar
    f.append(diff(ring, ~ring))                                 # 8 ring / arc
    f.append(diff(sad, ~sad))                                   # 9 saddle / corner
    f.append(((-1.0) ** (xx + yy)) / 16.0)                      # 10 checkerboard (noise)
    f.append(((-1.0) ** xx) / 16.0)                             # 11 period-2 columns
    f.append(((-1.0) ** yy) / 16.0)                             # 12 period-2 rows
    f.append(np.where((xx // 2) % 2 == 0, 1.0, -1.0) / 16.0)    # 13 period-4 x
    f.append(np.where((yy // 2) % 2 == 0, 1.0, -1.0) / 16.0)    # 14 period-4 y
    f.append(np.cos(2 * np.pi * (xx + 0.5) / 8.0) * math.sqrt(2.0) / 16.0)  # 15 period-8 x
    f.append(np.cos(2 * np.pi * (yy + 0.5) / 8.0) * math.sqrt(2.0) / 16.0)  # 16 period-8 y
    for i in range(NF):
        W['patch_embed.weight'][F + i, :] = f[i].reshape(-1).astype(np.float32)
    W['patch_embed.bias'][ONE] = 1.0

    # ---------------- positional codes ----------------
    for r in range(GR):
        for c in range(GR):
            pidx = r * GR + c
            cy, cx = r * 16 + 8.0, c * 16 + 8.0
            dx, dy = cx - 112.0, cy
            rad = math.hypot(dx, dy)
            ang = math.degrees(math.atan2(abs(dx), dy))
            if ang <= 47.0 and rad <= 222.0:
                W['pos_spatial'][pidx, SEC] = 1.0
            W['pos_spatial'][pidx, ROW + r] = 1.0
            W['pos_spatial'][pidx, COL + c] = 1.0
    for t in range(T):
        W['pos_temporal'][t, TIME + t] = 1.0

    # ---------------- helpers ----------------
    def setq(pre, h, i, ch, val):
        W[pre + '.qkv.weight'][h * DH + i, ch] += val

    def setk(pre, h, i, ch, val):
        W[pre + '.qkv.weight'][D + h * DH + i, ch] += val

    def route(pre, h, i, src, dst, gain=1.0):
        W[pre + '.qkv.weight'][2 * D + h * DH + i, src] += 1.0
        W[pre + '.proj.weight'][dst, h * DH + i] += gain

    cnt = [0] * NL

    def unit(b, terms, bias, outs, k):
        u = cnt[b]
        cnt[b] += 1
        assert u < FF
        for ch, c in terms:
            W['blocks.%d.fc1.weight' % b][u, ch] += k * c
        W['blocks.%d.fc1.bias' % b][u] += k * bias
        for ch, c in outs:
            W['blocks.%d.fc2.weight' % b][ch, u] += c / k

    def add_abs(b, terms, out, coef=1.0, k=200.0):
        unit(b, terms, 0.0, [(out, coef)], k)
        unit(b, [(ch, -c) for ch, c in terms], 0.0, [(out, coef)], k)

    def add_relu(b, terms, bias, out, coef=1.0, k=30.0):
        unit(b, terms, bias, [(out, coef)], k)

    def add_clip01(b, terms, bias, out, coef=1.0, k=30.0):
        unit(b, terms, bias, [(out, coef)], k)
        unit(b, terms, bias - 1.0, [(out, -coef)], k)

    def add_clip11(b, terms, bias, out, coef=1.0, k=20.0):
        unit(b, terms, bias + 1.0, [(out, coef)], k)
        unit(b, terms, bias - 1.0, [(out, -coef)], k)
        W['blocks.%d.fc2.bias' % b][out] += -coef

    def add_log(b, terms, out, x0=0.001, rho=1.4, n=21):
        # piecewise-linear ln(x) on [x0, x0*rho^n], clamped below at ln(x0)
        prev = 0.0
        for i in range(n):
            xi = x0 * (rho ** i)
            s = math.log(rho) / (xi * (rho - 1.0))
            unit(b, terms, -xi, [(out, s - prev)], 10.0 / xi)
            prev = s
        W['blocks.%d.fc2.bias' % b][out] += math.log(x0)

    def sector_head(pre, h, qi=0):
        setq(pre, h, qi, ONE, A)
        setk(pre, h, qi, SEC, A)

    # ================= BLOCK 0 =================
    pre = 'blocks.0.attn_temporal'
    for j in range(NF):
        route(pre, 0, j, F + j, TM + j)      # head 0: uniform -> temporal mean
        route(pre, 1, j, F + j, NX + j)      # head 1: next frame
    for t in range(T):
        tgt = t + 1 if t < T - 1 else T - 2
        setq(pre, 1, tgt, TIME + t, A)
        setk(pre, 1, t, TIME + t, A)

    pre = 'blocks.0.attn_spatial'
    route(pre, 0, 0, F, FMALL)               # head 0: uniform frame mean
    sector_head(pre, 1)                      # head 1: sector mean
    route(pre, 1, 0, F, SMM)
    for i in range(GR):                      # head 2: left-right mirrored patch
        setq(pre, 2, i, ROW + i, A)
        setk(pre, 2, i, ROW + i, A)
        setq(pre, 2, 14 + i, COL + (13 - i), A)
        setk(pre, 2, 14 + i, COL + i, A)
    route(pre, 2, 0, F, MIR)
    for i in range(GR):                      # head 3: same row within sector
        setq(pre, 3, i, ROW + i, A)
        setk(pre, 3, i, ROW + i, A)
    sector_head(pre, 3, 14)
    route(pre, 3, 0, F, RM)
    for i in range(GR):                      # head 4: same column within sector
        setq(pre, 4, i, COL + i, A)
        setk(pre, 4, i, COL + i, A)
    sector_head(pre, 4, 14)
    route(pre, 4, 0, F, CM)
    for i in range(GR):                      # head 5: 3x3 neighbourhood mean
        for d in (-1, 0, 1):
            if 0 <= i + d < GR:
                setq(pre, 5, i, ROW + i + d, A)
                setq(pre, 5, 14 + i, COL + i + d, A)
        setk(pre, 5, i, ROW + i, A)
        setk(pre, 5, 14 + i, COL + i, A)
    route(pre, 5, 0, F, LM)

    # MLP 0: local energies
    add_abs(0, [(F, 1), (SMM, -1)], E + 0)                 # contrast vs sector mean
    add_abs(0, [(F, 1), (LM, -1)], E + 1)                  # local (3x3) contrast
    add_abs(0, [(F, 1), (MIR, -1)], E + 2)                 # left-right asymmetry
    add_abs(0, [(RM, 1), (SMM, -1)], E + 3)                # depth profile
    add_abs(0, [(CM, 1), (SMM, -1)], E + 4)                # lateral profile
    add_abs(0, [(F, 1), (TM, -1)], E + 5, k=400.0)         # motion amplitude
    add_abs(0, [(F, 1), (NX, -1)], E + 6, k=400.0)         # frame-to-frame change
    add_abs(0, [(F + 1, 1)], E + 7)
    add_abs(0, [(F + 2, 1)], E + 8)
    add_abs(0, [(F + 3, 1)], E + 9)
    add_abs(0, [(F + 4, 1)], E + 10)
    add_abs(0, [(F + 5, 1)], E + 11)
    add_abs(0, [(F + 8, 1)], E + 12)
    add_abs(0, [(F + 6, 1)], E + 13)
    add_abs(0, [(F + 7, 1)], E + 13)
    add_abs(0, [(F + 9, 1)], E + 14)
    add_abs(0, [(F + 10, 1)], E + 15)                      # noise (checker)
    add_abs(0, [(F + 11, 1)], E + 16, 0.5)
    add_abs(0, [(F + 12, 1)], E + 16, 0.5)
    add_abs(0, [(F + 13, 1)], E + 17, 0.5)
    add_abs(0, [(F + 14, 1)], E + 17, 0.5)
    add_abs(0, [(F + 15, 1)], E + 18, 0.5)
    add_abs(0, [(F + 16, 1)], E + 18, 0.5)
    add_clip01(0, [(F, -1 / 0.08)], 0.18 / 0.08, E + 19)   # dark (cavity) indicator
    add_clip01(0, [(F, 1 / 0.10)], -0.22 / 0.10, E + 20)   # bright (wall) indicator
    add_clip01(0, [(F, 10.0)], -7.5, E + 21)               # saturation indicator
    add_abs(0, [(F + 1, 1), (TM + 1, -1)], E + 22, 0.5, k=400.0)
    add_abs(0, [(F + 2, 1), (TM + 2, -1)], E + 22, 0.5, k=400.0)
    add_abs(0, [(F + 10, 1), (NX + 10, -1)], E + 23)
    for j in (1, 2, 3, 4):
        add_abs(0, [(TM + j, 1)], E + 24, 0.5)             # persistent edges
    add_abs(0, [(TM + 11, 1)], E + 25, 0.5)
    add_abs(0, [(TM + 12, 1)], E + 25, 0.5)
    add_abs(0, [(TM + 10, 1)], E + 26)

    # ================= BLOCK 1: clip-level pooling + log-domain stats =================
    pre = 'blocks.1.attn_temporal'
    for j in range(NE):
        route(pre, 0, j, E + j, TE + j)
    route(pre, 0, 27, SMM, TSM)
    route(pre, 0, 28, FMALL, TFM)
    pre = 'blocks.1.attn_spatial'
    sector_head(pre, 1)
    for j in range(NE):
        route(pre, 1, j, TE + j, Gc + j)
    route(pre, 0, 0, TE + 19, GA)

    EDGE = [(Gc + 7, 0.5), (Gc + 8, 0.5), (Gc + 9, 0.5), (Gc + 10, 0.5)]
    add_log(1, [(TSM, 1.0)], LG + 0)                       # ln sector brightness
    add_log(1, EDGE, LG + 1)                               # ln coarse edge energy
    add_log(1, [(Gc + 17, 1.0), (Gc + 18, 1.0)], LG + 2)   # ln mid-frequency energy

    # ================= BLOCK 2: decision score =================
    # (a) decision: edge energy relative to sector brightness  (ratio > 0.368, ln = -1.0)
    wA = 0.0002
    add_clip11(2, [(ch, c / wA) for ch, c in EDGE] + [(TSM, -0.368 / wA)], 0.0, Q, 3.0, 20.0)
    # (b) ranking within bins: sharpness = ln(mid-frequency energy / coarse edge energy)
    add_clip11(2, [(LG + 2, 1.0 / 6.0), (LG + 1, -1.0 / 6.0)], -0.5 / 6.0, Q, 1.4, 20.0)

    # blocks 3..11 stay all-zero => exact identity blocks

    # ---------------- head (balanced, symmetric) ----------------
    W['heads.quality.weight'][0, Q] = 0.5     # good
    W['heads.quality.weight'][1, Q] = -0.5    # bad

    out = {}
    for kname, v in W.items():
        out[kname] = np.nan_to_num(np.asarray(v, dtype=np.float32))
    return out
```

</details>

## Round 3

<details><summary>Prompt</summary>

Results of round 2 (you have 3 more revision(s) after this one).

We ran the network from your last reply on 160 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `quality`: balanced accuracy 0.500 (chance 0.500), accuracy 0.500
AUROC of your `bad` probability: 0.381 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             1.000                         160
bad              0.000                           0
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      80             0
bad                       80             0

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

Round 2 again put every clip on the "good" side, so the edge/brightness ratio exceeds 0.368 for all 160 clips and my threshold was still too low. The 0.381 AUROC came entirely from the ranking feature, which means a higher mid-frequency/coarse-edge ratio points to *bad* (about 0.62 if the sign is flipped). I read that as noise-like texture relative to structure.

**What changed**

- **Decision feature:** unchanged (edge energy over sector brightness, the 0.759 feature from round 1), but the threshold moves up from 0.368 to 0.670 (ln ≈ −0.4). Two lower bounds now tell me the distribution sits well above my original estimate; this is still a guess and may again be off.
- **Ranking feature:** a direct noise-to-structure measure: log(checkerboard energy / coarse edge energy), with higher meaning bad. The checkerboard filter does not respond to straight horizontal or vertical edges, so it isolates pixel-level noise better than the mid-frequency filters.
- **Log units:** the piecewise-linear log for the checkerboard energy starts at 0.0003 instead of 0.001, so small checkerboard energies are not clamped.
- **Unchanged:** blocks 0-1, the symmetric head, identity blocks 3-11.

The code has not been run.

```python
import numpy as np
import math


def build_weights():
    D, NH, DH, FF, NL, GR, T, PS = 384, 6, 64, 1536, 12, 14, 16, 16
    W = {}
    W['pos_spatial'] = np.zeros((GR * GR, D), np.float32)
    W['pos_temporal'] = np.zeros((T, D), np.float32)
    W['patch_embed.weight'] = np.zeros((D, PS * PS), np.float32)
    W['patch_embed.bias'] = np.zeros(D, np.float32)
    for b in range(NL):
        p = 'blocks.%d.' % b
        for a in ('attn_temporal', 'attn_spatial'):
            W[p + a + '.qkv.weight'] = np.zeros((3 * D, D), np.float32)
            W[p + a + '.qkv.bias'] = np.zeros(3 * D, np.float32)
            W[p + a + '.proj.weight'] = np.zeros((D, D), np.float32)
            W[p + a + '.proj.bias'] = np.zeros(D, np.float32)
        W[p + 'fc1.weight'] = np.zeros((FF, D), np.float32)
        W[p + 'fc1.bias'] = np.zeros(FF, np.float32)
        W[p + 'fc2.weight'] = np.zeros((D, FF), np.float32)
        W[p + 'fc2.bias'] = np.zeros(D, np.float32)
    W['heads.quality.weight'] = np.zeros((2, D), np.float32)
    W['heads.quality.bias'] = np.zeros(2, np.float32)

    # ---------------- channel layout ----------------
    F = 0          # 17 raw patch features
    ONE, SEC = 20, 21
    ROW, COL, TIME = 30, 44, 58
    TM, NX = 80, 100            # temporal mean / next-frame of raw features
    FMALL, SMM, MIR, RM, CM, LM = 120, 121, 122, 123, 124, 125
    E = 140        # 27 local energies
    TE = 170       # temporal mean of energies
    TSM, TFM = 198, 199
    Gc = 200       # sector-pooled clip-level stats
    GA = 230
    LG = 320       # log-domain clip-level stats
    Q = 310
    NF, NE = 17, 27
    A = math.sqrt(120.0)   # A^2/8 = 15 logit gap

    # ---------------- patch filters ----------------
    yy, xx = np.meshgrid(np.arange(16), np.arange(16), indexing='ij')

    def diff(pos, neg):
        pos = pos.astype(np.float64)
        neg = neg.astype(np.float64)
        return pos / pos.sum() - neg / neg.sum()

    rr = np.sqrt((xx - 7.5) ** 2 + (yy - 7.5) ** 2)
    cen = (xx >= 4) & (xx < 12) & (yy >= 4) & (yy < 12)
    ring = (rr >= 3.5) & (rr < 6.5)
    sad = ((xx >= 8) == (yy >= 8))
    f = []
    f.append(np.full((16, 16), 1.0 / 256.0))                    # 0 mean
    f.append(diff(xx >= 8, xx < 8))                             # 1 gx
    f.append(diff(yy >= 8, yy < 8))                             # 2 gy
    f.append(diff(xx > yy, xx < yy))                            # 3 diag
    f.append(diff(xx + yy < 15, xx + yy > 15))                  # 4 anti-diag
    f.append(diff(cen, ~cen))                                   # 5 centre-surround
    f.append(diff((yy >= 4) & (yy < 12), (yy < 4) | (yy >= 12)))  # 6 horizontal bar
    f.append(diff((xx >= 4) & (xx < 12), (xx < 4) | (xx >= 12)))  # 7 vertical bar
    f.append(diff(ring, ~ring))                                 # 8 ring / arc
    f.append(diff(sad, ~sad))                                   # 9 saddle / corner
    f.append(((-1.0) ** (xx + yy)) / 16.0)                      # 10 checkerboard (noise)
    f.append(((-1.0) ** xx) / 16.0)                             # 11 period-2 columns
    f.append(((-1.0) ** yy) / 16.0)                             # 12 period-2 rows
    f.append(np.where((xx // 2) % 2 == 0, 1.0, -1.0) / 16.0)    # 13 period-4 x
    f.append(np.where((yy // 2) % 2 == 0, 1.0, -1.0) / 16.0)    # 14 period-4 y
    f.append(np.cos(2 * np.pi * (xx + 0.5) / 8.0) * math.sqrt(2.0) / 16.0)  # 15 period-8 x
    f.append(np.cos(2 * np.pi * (yy + 0.5) / 8.0) * math.sqrt(2.0) / 16.0)  # 16 period-8 y
    for i in range(NF):
        W['patch_embed.weight'][F + i, :] = f[i].reshape(-1).astype(np.float32)
    W['patch_embed.bias'][ONE] = 1.0

    # ---------------- positional codes ----------------
    for r in range(GR):
        for c in range(GR):
            pidx = r * GR + c
            cy, cx = r * 16 + 8.0, c * 16 + 8.0
            dx, dy = cx - 112.0, cy
            rad = math.hypot(dx, dy)
            ang = math.degrees(math.atan2(abs(dx), dy))
            if ang <= 47.0 and rad <= 222.0:
                W['pos_spatial'][pidx, SEC] = 1.0
            W['pos_spatial'][pidx, ROW + r] = 1.0
            W['pos_spatial'][pidx, COL + c] = 1.0
    for t in range(T):
        W['pos_temporal'][t, TIME + t] = 1.0

    # ---------------- helpers ----------------
    def setq(pre, h, i, ch, val):
        W[pre + '.qkv.weight'][h * DH + i, ch] += val

    def setk(pre, h, i, ch, val):
        W[pre + '.qkv.weight'][D + h * DH + i, ch] += val

    def route(pre, h, i, src, dst, gain=1.0):
        W[pre + '.qkv.weight'][2 * D + h * DH + i, src] += 1.0
        W[pre + '.proj.weight'][dst, h * DH + i] += gain

    cnt = [0] * NL

    def unit(b, terms, bias, outs, k):
        u = cnt[b]
        cnt[b] += 1
        assert u < FF
        for ch, c in terms:
            W['blocks.%d.fc1.weight' % b][u, ch] += k * c
        W['blocks.%d.fc1.bias' % b][u] += k * bias
        for ch, c in outs:
            W['blocks.%d.fc2.weight' % b][ch, u] += c / k

    def add_abs(b, terms, out, coef=1.0, k=200.0):
        unit(b, terms, 0.0, [(out, coef)], k)
        unit(b, [(ch, -c) for ch, c in terms], 0.0, [(out, coef)], k)

    def add_relu(b, terms, bias, out, coef=1.0, k=30.0):
        unit(b, terms, bias, [(out, coef)], k)

    def add_clip01(b, terms, bias, out, coef=1.0, k=30.0):
        unit(b, terms, bias, [(out, coef)], k)
        unit(b, terms, bias - 1.0, [(out, -coef)], k)

    def add_clip11(b, terms, bias, out, coef=1.0, k=20.0):
        unit(b, terms, bias + 1.0, [(out, coef)], k)
        unit(b, terms, bias - 1.0, [(out, -coef)], k)
        W['blocks.%d.fc2.bias' % b][out] += -coef

    def add_log(b, terms, out, x0=0.001, rho=1.4, n=21):
        # piecewise-linear ln(x) on [x0, x0*rho^n], clamped below at ln(x0)
        prev = 0.0
        for i in range(n):
            xi = x0 * (rho ** i)
            s = math.log(rho) / (xi * (rho - 1.0))
            unit(b, terms, -xi, [(out, s - prev)], 10.0 / xi)
            prev = s
        W['blocks.%d.fc2.bias' % b][out] += math.log(x0)

    def sector_head(pre, h, qi=0):
        setq(pre, h, qi, ONE, A)
        setk(pre, h, qi, SEC, A)

    # ================= BLOCK 0 =================
    pre = 'blocks.0.attn_temporal'
    for j in range(NF):
        route(pre, 0, j, F + j, TM + j)      # head 0: uniform -> temporal mean
        route(pre, 1, j, F + j, NX + j)      # head 1: next frame
    for t in range(T):
        tgt = t + 1 if t < T - 1 else T - 2
        setq(pre, 1, tgt, TIME + t, A)
        setk(pre, 1, t, TIME + t, A)

    pre = 'blocks.0.attn_spatial'
    route(pre, 0, 0, F, FMALL)               # head 0: uniform frame mean
    sector_head(pre, 1)                      # head 1: sector mean
    route(pre, 1, 0, F, SMM)
    for i in range(GR):                      # head 2: left-right mirrored patch
        setq(pre, 2, i, ROW + i, A)
        setk(pre, 2, i, ROW + i, A)
        setq(pre, 2, 14 + i, COL + (13 - i), A)
        setk(pre, 2, 14 + i, COL + i, A)
    route(pre, 2, 0, F, MIR)
    for i in range(GR):                      # head 3: same row within sector
        setq(pre, 3, i, ROW + i, A)
        setk(pre, 3, i, ROW + i, A)
    sector_head(pre, 3, 14)
    route(pre, 3, 0, F, RM)
    for i in range(GR):                      # head 4: same column within sector
        setq(pre, 4, i, COL + i, A)
        setk(pre, 4, i, COL + i, A)
    sector_head(pre, 4, 14)
    route(pre, 4, 0, F, CM)
    for i in range(GR):                      # head 5: 3x3 neighbourhood mean
        for d in (-1, 0, 1):
            if 0 <= i + d < GR:
                setq(pre, 5, i, ROW + i + d, A)
                setq(pre, 5, 14 + i, COL + i + d, A)
        setk(pre, 5, i, ROW + i, A)
        setk(pre, 5, 14 + i, COL + i, A)
    route(pre, 5, 0, F, LM)

    # MLP 0: local energies
    add_abs(0, [(F, 1), (SMM, -1)], E + 0)                 # contrast vs sector mean
    add_abs(0, [(F, 1), (LM, -1)], E + 1)                  # local (3x3) contrast
    add_abs(0, [(F, 1), (MIR, -1)], E + 2)                 # left-right asymmetry
    add_abs(0, [(RM, 1), (SMM, -1)], E + 3)                # depth profile
    add_abs(0, [(CM, 1), (SMM, -1)], E + 4)                # lateral profile
    add_abs(0, [(F, 1), (TM, -1)], E + 5, k=400.0)         # motion amplitude
    add_abs(0, [(F, 1), (NX, -1)], E + 6, k=400.0)         # frame-to-frame change
    add_abs(0, [(F + 1, 1)], E + 7)
    add_abs(0, [(F + 2, 1)], E + 8)
    add_abs(0, [(F + 3, 1)], E + 9)
    add_abs(0, [(F + 4, 1)], E + 10)
    add_abs(0, [(F + 5, 1)], E + 11)
    add_abs(0, [(F + 8, 1)], E + 12)
    add_abs(0, [(F + 6, 1)], E + 13)
    add_abs(0, [(F + 7, 1)], E + 13)
    add_abs(0, [(F + 9, 1)], E + 14)
    add_abs(0, [(F + 10, 1)], E + 15)                      # noise (checker)
    add_abs(0, [(F + 11, 1)], E + 16, 0.5)
    add_abs(0, [(F + 12, 1)], E + 16, 0.5)
    add_abs(0, [(F + 13, 1)], E + 17, 0.5)
    add_abs(0, [(F + 14, 1)], E + 17, 0.5)
    add_abs(0, [(F + 15, 1)], E + 18, 0.5)
    add_abs(0, [(F + 16, 1)], E + 18, 0.5)
    add_clip01(0, [(F, -1 / 0.08)], 0.18 / 0.08, E + 19)   # dark (cavity) indicator
    add_clip01(0, [(F, 1 / 0.10)], -0.22 / 0.10, E + 20)   # bright (wall) indicator
    add_clip01(0, [(F, 10.0)], -7.5, E + 21)               # saturation indicator
    add_abs(0, [(F + 1, 1), (TM + 1, -1)], E + 22, 0.5, k=400.0)
    add_abs(0, [(F + 2, 1), (TM + 2, -1)], E + 22, 0.5, k=400.0)
    add_abs(0, [(F + 10, 1), (NX + 10, -1)], E + 23)
    for j in (1, 2, 3, 4):
        add_abs(0, [(TM + j, 1)], E + 24, 0.5)             # persistent edges
    add_abs(0, [(TM + 11, 1)], E + 25, 0.5)
    add_abs(0, [(TM + 12, 1)], E + 25, 0.5)
    add_abs(0, [(TM + 10, 1)], E + 26)

    # ================= BLOCK 1: clip-level pooling + log-domain stats =================
    pre = 'blocks.1.attn_temporal'
    for j in range(NE):
        route(pre, 0, j, E + j, TE + j)
    route(pre, 0, 27, SMM, TSM)
    route(pre, 0, 28, FMALL, TFM)
    pre = 'blocks.1.attn_spatial'
    sector_head(pre, 1)
    for j in range(NE):
        route(pre, 1, j, TE + j, Gc + j)
    route(pre, 0, 0, TE + 19, GA)

    EDGE = [(Gc + 7, 0.5), (Gc + 8, 0.5), (Gc + 9, 0.5), (Gc + 10, 0.5)]
    add_log(1, [(TSM, 1.0)], LG + 0)                       # ln sector brightness
    add_log(1, EDGE, LG + 1)                               # ln coarse edge energy
    add_log(1, [(Gc + 17, 1.0), (Gc + 18, 1.0)], LG + 2)   # ln mid-frequency energy
    add_log(1, [(Gc + 15, 1.0)], LG + 3, x0=0.0003, rho=1.4, n=25)  # ln pixel-noise (checker) energy

    # ================= BLOCK 2: decision score =================
    # (a) decision: edge energy relative to sector brightness (ratio > 0.670, ln = -0.4)
    wA = 0.0002
    add_clip11(2, [(ch, c / wA) for ch, c in EDGE] + [(TSM, -0.670 / wA)], 0.0, Q, 3.0, 20.0)
    # (b) ranking within bins: noise-to-structure ratio ln(checker / edge); more noise -> worse
    cX = -2.5
    add_clip11(2, [(LG + 1, 1.0 / 7.0), (LG + 3, -1.0 / 7.0)], cX / 7.0, Q, 1.4, 20.0)

    # blocks 3..11 stay all-zero => exact identity blocks

    # ---------------- head (balanced, symmetric) ----------------
    W['heads.quality.weight'][0, Q] = 0.5     # good
    W['heads.quality.weight'][1, Q] = -0.5    # bad

    out = {}
    for kname, v in W.items():
        out[kname] = np.nan_to_num(np.asarray(v, dtype=np.float32))
    return out
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `quality`: balanced accuracy 0.613 (chance 0.500), accuracy 0.613
AUROC of your `bad` probability: 0.690 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.875                         122
bad              0.350                          38
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      70            10
bad                       52            28
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import numpy as np
import math


def build_weights():
    D, NH, DH, FF, NL, GR, T, PS = 384, 6, 64, 1536, 12, 14, 16, 16
    W = {}
    W['pos_spatial'] = np.zeros((GR * GR, D), np.float32)
    W['pos_temporal'] = np.zeros((T, D), np.float32)
    W['patch_embed.weight'] = np.zeros((D, PS * PS), np.float32)
    W['patch_embed.bias'] = np.zeros(D, np.float32)
    for b in range(NL):
        p = 'blocks.%d.' % b
        for a in ('attn_temporal', 'attn_spatial'):
            W[p + a + '.qkv.weight'] = np.zeros((3 * D, D), np.float32)
            W[p + a + '.qkv.bias'] = np.zeros(3 * D, np.float32)
            W[p + a + '.proj.weight'] = np.zeros((D, D), np.float32)
            W[p + a + '.proj.bias'] = np.zeros(D, np.float32)
        W[p + 'fc1.weight'] = np.zeros((FF, D), np.float32)
        W[p + 'fc1.bias'] = np.zeros(FF, np.float32)
        W[p + 'fc2.weight'] = np.zeros((D, FF), np.float32)
        W[p + 'fc2.bias'] = np.zeros(D, np.float32)
    W['heads.quality.weight'] = np.zeros((2, D), np.float32)
    W['heads.quality.bias'] = np.zeros(2, np.float32)

    # ---------------- channel layout ----------------
    F = 0          # 17 raw patch features
    ONE, SEC = 20, 21
    ROW, COL, TIME = 30, 44, 58
    TM, NX = 80, 100            # temporal mean / next-frame of raw features
    FMALL, SMM, MIR, RM, CM, LM = 120, 121, 122, 123, 124, 125
    E = 140        # 27 local energies
    TE = 170       # temporal mean of energies
    TSM, TFM = 198, 199
    Gc = 200       # sector-pooled clip-level stats
    GA = 230
    LG = 320       # log-domain clip-level stats
    Q = 310
    NF, NE = 17, 27
    A = math.sqrt(120.0)   # A^2/8 = 15 logit gap

    # ---------------- patch filters ----------------
    yy, xx = np.meshgrid(np.arange(16), np.arange(16), indexing='ij')

    def diff(pos, neg):
        pos = pos.astype(np.float64)
        neg = neg.astype(np.float64)
        return pos / pos.sum() - neg / neg.sum()

    rr = np.sqrt((xx - 7.5) ** 2 + (yy - 7.5) ** 2)
    cen = (xx >= 4) & (xx < 12) & (yy >= 4) & (yy < 12)
    ring = (rr >= 3.5) & (rr < 6.5)
    sad = ((xx >= 8) == (yy >= 8))
    f = []
    f.append(np.full((16, 16), 1.0 / 256.0))                    # 0 mean
    f.append(diff(xx >= 8, xx < 8))                             # 1 gx
    f.append(diff(yy >= 8, yy < 8))                             # 2 gy
    f.append(diff(xx > yy, xx < yy))                            # 3 diag
    f.append(diff(xx + yy < 15, xx + yy > 15))                  # 4 anti-diag
    f.append(diff(cen, ~cen))                                   # 5 centre-surround
    f.append(diff((yy >= 4) & (yy < 12), (yy < 4) | (yy >= 12)))  # 6 horizontal bar
    f.append(diff((xx >= 4) & (xx < 12), (xx < 4) | (xx >= 12)))  # 7 vertical bar
    f.append(diff(ring, ~ring))                                 # 8 ring / arc
    f.append(diff(sad, ~sad))                                   # 9 saddle / corner
    f.append(((-1.0) ** (xx + yy)) / 16.0)                      # 10 checkerboard (noise)
    f.append(((-1.0) ** xx) / 16.0)                             # 11 period-2 columns
    f.append(((-1.0) ** yy) / 16.0)                             # 12 period-2 rows
    f.append(np.where((xx // 2) % 2 == 0, 1.0, -1.0) / 16.0)    # 13 period-4 x
    f.append(np.where((yy // 2) % 2 == 0, 1.0, -1.0) / 16.0)    # 14 period-4 y
    f.append(np.cos(2 * np.pi * (xx + 0.5) / 8.0) * math.sqrt(2.0) / 16.0)  # 15 period-8 x
    f.append(np.cos(2 * np.pi * (yy + 0.5) / 8.0) * math.sqrt(2.0) / 16.0)  # 16 period-8 y
    for i in range(NF):
        W['patch_embed.weight'][F + i, :] = f[i].reshape(-1).astype(np.float32)
    W['patch_embed.bias'][ONE] = 1.0

    # ---------------- positional codes ----------------
    for r in range(GR):
        for c in range(GR):
            pidx = r * GR + c
            cy, cx = r * 16 + 8.0, c * 16 + 8.0
            dx, dy = cx - 112.0, cy
            rad = math.hypot(dx, dy)
            ang = math.degrees(math.atan2(abs(dx), dy))
            if ang <= 47.0 and rad <= 222.0:
                W['pos_spatial'][pidx, SEC] = 1.0
            W['pos_spatial'][pidx, ROW + r] = 1.0
            W['pos_spatial'][pidx, COL + c] = 1.0
    for t in range(T):
        W['pos_temporal'][t, TIME + t] = 1.0

    # ---------------- helpers ----------------
    def setq(pre, h, i, ch, val):
        W[pre + '.qkv.weight'][h * DH + i, ch] += val

    def setk(pre, h, i, ch, val):
        W[pre + '.qkv.weight'][D + h * DH + i, ch] += val

    def route(pre, h, i, src, dst, gain=1.0):
        W[pre + '.qkv.weight'][2 * D + h * DH + i, src] += 1.0
        W[pre + '.proj.weight'][dst, h * DH + i] += gain

    cnt = [0] * NL

    def unit(b, terms, bias, outs, k):
        u = cnt[b]
        cnt[b] += 1
        assert u < FF
        for ch, c in terms:
            W['blocks.%d.fc1.weight' % b][u, ch] += k * c
        W['blocks.%d.fc1.bias' % b][u] += k * bias
        for ch, c in outs:
            W['blocks.%d.fc2.weight' % b][ch, u] += c / k

    def add_abs(b, terms, out, coef=1.0, k=200.0):
        unit(b, terms, 0.0, [(out, coef)], k)
        unit(b, [(ch, -c) for ch, c in terms], 0.0, [(out, coef)], k)

    def add_relu(b, terms, bias, out, coef=1.0, k=30.0):
        unit(b, terms, bias, [(out, coef)], k)

    def add_clip01(b, terms, bias, out, coef=1.0, k=30.0):
        unit(b, terms, bias, [(out, coef)], k)
        unit(b, terms, bias - 1.0, [(out, -coef)], k)

    def add_clip11(b, terms, bias, out, coef=1.0, k=20.0):
        unit(b, terms, bias + 1.0, [(out, coef)], k)
        unit(b, terms, bias - 1.0, [(out, -coef)], k)
        W['blocks.%d.fc2.bias' % b][out] += -coef

    def add_log(b, terms, out, x0=0.001, rho=1.4, n=21):
        # piecewise-linear ln(x) on [x0, x0*rho^n], clamped below at ln(x0)
        prev = 0.0
        for i in range(n):
            xi = x0 * (rho ** i)
            s = math.log(rho) / (xi * (rho - 1.0))
            unit(b, terms, -xi, [(out, s - prev)], 10.0 / xi)
            prev = s
        W['blocks.%d.fc2.bias' % b][out] += math.log(x0)

    def sector_head(pre, h, qi=0):
        setq(pre, h, qi, ONE, A)
        setk(pre, h, qi, SEC, A)

    # ================= BLOCK 0 =================
    pre = 'blocks.0.attn_temporal'
    for j in range(NF):
        route(pre, 0, j, F + j, TM + j)      # head 0: uniform -> temporal mean
        route(pre, 1, j, F + j, NX + j)      # head 1: next frame
    for t in range(T):
        tgt = t + 1 if t < T - 1 else T - 2
        setq(pre, 1, tgt, TIME + t, A)
        setk(pre, 1, t, TIME + t, A)

    pre = 'blocks.0.attn_spatial'
    route(pre, 0, 0, F, FMALL)               # head 0: uniform frame mean
    sector_head(pre, 1)                      # head 1: sector mean
    route(pre, 1, 0, F, SMM)
    for i in range(GR):                      # head 2: left-right mirrored patch
        setq(pre, 2, i, ROW + i, A)
        setk(pre, 2, i, ROW + i, A)
        setq(pre, 2, 14 + i, COL + (13 - i), A)
        setk(pre, 2, 14 + i, COL + i, A)
    route(pre, 2, 0, F, MIR)
    for i in range(GR):                      # head 3: same row within sector
        setq(pre, 3, i, ROW + i, A)
        setk(pre, 3, i, ROW + i, A)
    sector_head(pre, 3, 14)
    route(pre, 3, 0, F, RM)
    for i in range(GR):                      # head 4: same column within sector
        setq(pre, 4, i, COL + i, A)
        setk(pre, 4, i, COL + i, A)
    sector_head(pre, 4, 14)
    route(pre, 4, 0, F, CM)
    for i in range(GR):                      # head 5: 3x3 neighbourhood mean
        for d in (-1, 0, 1):
            if 0 <= i + d < GR:
                setq(pre, 5, i, ROW + i + d, A)
                setq(pre, 5, 14 + i, COL + i + d, A)
        setk(pre, 5, i, ROW + i, A)
        setk(pre, 5, 14 + i, COL + i, A)
    route(pre, 5, 0, F, LM)

    # MLP 0: local energies
    add_abs(0, [(F, 1), (SMM, -1)], E + 0)                 # contrast vs sector mean
    add_abs(0, [(F, 1), (LM, -1)], E + 1)                  # local (3x3) contrast
    add_abs(0, [(F, 1), (MIR, -1)], E + 2)                 # left-right asymmetry
    add_abs(0, [(RM, 1), (SMM, -1)], E + 3)                # depth profile
    add_abs(0, [(CM, 1), (SMM, -1)], E + 4)                # lateral profile
    add_abs(0, [(F, 1), (TM, -1)], E + 5, k=400.0)         # motion amplitude
    add_abs(0, [(F, 1), (NX, -1)], E + 6, k=400.0)         # frame-to-frame change
    add_abs(0, [(F + 1, 1)], E + 7)
    add_abs(0, [(F + 2, 1)], E + 8)
    add_abs(0, [(F + 3, 1)], E + 9)
    add_abs(0, [(F + 4, 1)], E + 10)
    add_abs(0, [(F + 5, 1)], E + 11)
    add_abs(0, [(F + 8, 1)], E + 12)
    add_abs(0, [(F + 6, 1)], E + 13)
    add_abs(0, [(F + 7, 1)], E + 13)
    add_abs(0, [(F + 9, 1)], E + 14)
    add_abs(0, [(F + 10, 1)], E + 15)                      # noise (checker)
    add_abs(0, [(F + 11, 1)], E + 16, 0.5)
    add_abs(0, [(F + 12, 1)], E + 16, 0.5)
    add_abs(0, [(F + 13, 1)], E + 17, 0.5)
    add_abs(0, [(F + 14, 1)], E + 17, 0.5)
    add_abs(0, [(F + 15, 1)], E + 18, 0.5)
    add_abs(0, [(F + 16, 1)], E + 18, 0.5)
    add_clip01(0, [(F, -1 / 0.08)], 0.18 / 0.08, E + 19)   # dark (cavity) indicator
    add_clip01(0, [(F, 1 / 0.10)], -0.22 / 0.10, E + 20)   # bright (wall) indicator
    add_clip01(0, [(F, 10.0)], -7.5, E + 21)               # saturation indicator
    add_abs(0, [(F + 1, 1), (TM + 1, -1)], E + 22, 0.5, k=400.0)
    add_abs(0, [(F + 2, 1), (TM + 2, -1)], E + 22, 0.5, k=400.0)
    add_abs(0, [(F + 10, 1), (NX + 10, -1)], E + 23)
    for j in (1, 2, 3, 4):
        add_abs(0, [(TM + j, 1)], E + 24, 0.5)             # persistent edges
    add_abs(0, [(TM + 11, 1)], E + 25, 0.5)
    add_abs(0, [(TM + 12, 1)], E + 25, 0.5)
    add_abs(0, [(TM + 10, 1)], E + 26)

    # ================= BLOCK 1: clip-level pooling + log-domain stats =================
    pre = 'blocks.1.attn_temporal'
    for j in range(NE):
        route(pre, 0, j, E + j, TE + j)
    route(pre, 0, 27, SMM, TSM)
    route(pre, 0, 28, FMALL, TFM)
    pre = 'blocks.1.attn_spatial'
    sector_head(pre, 1)
    for j in range(NE):
        route(pre, 1, j, TE + j, Gc + j)
    route(pre, 0, 0, TE + 19, GA)

    EDGE = [(Gc + 7, 0.5), (Gc + 8, 0.5), (Gc + 9, 0.5), (Gc + 10, 0.5)]
    add_log(1, [(TSM, 1.0)], LG + 0)                       # ln sector brightness
    add_log(1, EDGE, LG + 1)                               # ln coarse edge energy
    add_log(1, [(Gc + 17, 1.0), (Gc + 18, 1.0)], LG + 2)   # ln mid-frequency energy
    add_log(1, [(Gc + 15, 1.0)], LG + 3, x0=0.0003, rho=1.4, n=25)  # ln pixel-noise (checker) energy

    # ================= BLOCK 2: decision score =================
    # (a) decision: edge energy relative to sector brightness (ratio > 0.670, ln = -0.4)
    wA = 0.0002
    add_clip11(2, [(ch, c / wA) for ch, c in EDGE] + [(TSM, -0.670 / wA)], 0.0, Q, 3.0, 20.0)
    # (b) ranking within bins: noise-to-structure ratio ln(checker / edge); more noise -> worse
    cX = -2.5
    add_clip11(2, [(LG + 1, 1.0 / 7.0), (LG + 3, -1.0 / 7.0)], cX / 7.0, Q, 1.4, 20.0)

    # blocks 3..11 stay all-zero => exact identity blocks

    # ---------------- head (balanced, symmetric) ----------------
    W['heads.quality.weight'][0, Q] = 0.5     # good
    W['heads.quality.weight'][1, Q] = -0.5    # bad

    out = {}
    for kname, v in W.items():
        out[kname] = np.nan_to_num(np.asarray(v, dtype=np.float32))
    return out
```

</details>

## Round 4

<details><summary>Prompt</summary>

Results of round 3 (you have 2 more revision(s) after this one).

We ran the network from your last reply on 160 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `quality`: balanced accuracy 0.613 (chance 0.500), accuracy 0.613
AUROC of your `bad` probability: 0.690 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.875                         122
bad              0.350                          38
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      70            10
bad                       52            28

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

Round 3 gave the first usable calibration point. At an edge/brightness ratio of 0.67 (ln −0.4), 70 of 80 good clips and 52 of 80 bad clips were above the threshold, so the threshold is still too low but now inside the distribution. Decomposing the 0.690 AUROC by decision bin, the noise-to-structure tie-breaker (checkerboard energy over edge energy, higher meaning bad) ranks clips at about 0.63 within the bins.

This revision replaces the hard threshold plus tie-breaker with one continuous score that combines the three features tested so far.

**The score**

S = 1.32·ln(edge) − ln(brightness) − 0.22·ln(mid-frequency) − 0.10·ln(checkerboard) + 0.292, with S > 0 meaning good.

- **Main term:** ln(edge/brightness), the 0.759 feature, with its threshold moved to about −0.25. That comes from fitting two equal-width normal distributions to the round-3 counts with an assumed spread of 0.2.
- **Noise terms:** modest penalties for mid-frequency and checkerboard energy relative to edge energy. Their weights are kept small because I do not know how much they add beyond the main term, and their centres (1.1 and −2.0) are estimates from how the filters respond to edges, thin lines and white noise.
- **Finer log:** the piecewise-linear log now uses knots spaced by a factor 1.2 instead of 1.4, cutting its interpolation error from about 0.014 to about 0.004.

Blocks 0-1, the symmetric head and identity blocks 3-11 are unchanged. The code has not been run, and the overall threshold could still be off if my centre estimates for the noise terms are wrong.

```python
import numpy as np
import math


def build_weights():
    D, NH, DH, FF, NL, GR, T, PS = 384, 6, 64, 1536, 12, 14, 16, 16
    W = {}
    W['pos_spatial'] = np.zeros((GR * GR, D), np.float32)
    W['pos_temporal'] = np.zeros((T, D), np.float32)
    W['patch_embed.weight'] = np.zeros((D, PS * PS), np.float32)
    W['patch_embed.bias'] = np.zeros(D, np.float32)
    for b in range(NL):
        p = 'blocks.%d.' % b
        for a in ('attn_temporal', 'attn_spatial'):
            W[p + a + '.qkv.weight'] = np.zeros((3 * D, D), np.float32)
            W[p + a + '.qkv.bias'] = np.zeros(3 * D, np.float32)
            W[p + a + '.proj.weight'] = np.zeros((D, D), np.float32)
            W[p + a + '.proj.bias'] = np.zeros(D, np.float32)
        W[p + 'fc1.weight'] = np.zeros((FF, D), np.float32)
        W[p + 'fc1.bias'] = np.zeros(FF, np.float32)
        W[p + 'fc2.weight'] = np.zeros((D, FF), np.float32)
        W[p + 'fc2.bias'] = np.zeros(D, np.float32)
    W['heads.quality.weight'] = np.zeros((2, D), np.float32)
    W['heads.quality.bias'] = np.zeros(2, np.float32)

    # ---------------- channel layout ----------------
    F = 0          # 17 raw patch features
    ONE, SEC = 20, 21
    ROW, COL, TIME = 30, 44, 58
    TM, NX = 80, 100            # temporal mean / next-frame of raw features
    FMALL, SMM, MIR, RM, CM, LM = 120, 121, 122, 123, 124, 125
    E = 140        # 27 local energies
    TE = 170       # temporal mean of energies
    TSM, TFM = 198, 199
    Gc = 200       # sector-pooled clip-level stats
    GA = 230
    LG = 320       # log-domain clip-level stats
    Q = 310
    NF, NE = 17, 27
    A = math.sqrt(120.0)   # A^2/8 = 15 logit gap

    # ---------------- patch filters ----------------
    yy, xx = np.meshgrid(np.arange(16), np.arange(16), indexing='ij')

    def diff(pos, neg):
        pos = pos.astype(np.float64)
        neg = neg.astype(np.float64)
        return pos / pos.sum() - neg / neg.sum()

    rr = np.sqrt((xx - 7.5) ** 2 + (yy - 7.5) ** 2)
    cen = (xx >= 4) & (xx < 12) & (yy >= 4) & (yy < 12)
    ring = (rr >= 3.5) & (rr < 6.5)
    sad = ((xx >= 8) == (yy >= 8))
    f = []
    f.append(np.full((16, 16), 1.0 / 256.0))                    # 0 mean
    f.append(diff(xx >= 8, xx < 8))                             # 1 gx
    f.append(diff(yy >= 8, yy < 8))                             # 2 gy
    f.append(diff(xx > yy, xx < yy))                            # 3 diag
    f.append(diff(xx + yy < 15, xx + yy > 15))                  # 4 anti-diag
    f.append(diff(cen, ~cen))                                   # 5 centre-surround
    f.append(diff((yy >= 4) & (yy < 12), (yy < 4) | (yy >= 12)))  # 6 horizontal bar
    f.append(diff((xx >= 4) & (xx < 12), (xx < 4) | (xx >= 12)))  # 7 vertical bar
    f.append(diff(ring, ~ring))                                 # 8 ring / arc
    f.append(diff(sad, ~sad))                                   # 9 saddle / corner
    f.append(((-1.0) ** (xx + yy)) / 16.0)                      # 10 checkerboard (noise)
    f.append(((-1.0) ** xx) / 16.0)                             # 11 period-2 columns
    f.append(((-1.0) ** yy) / 16.0)                             # 12 period-2 rows
    f.append(np.where((xx // 2) % 2 == 0, 1.0, -1.0) / 16.0)    # 13 period-4 x
    f.append(np.where((yy // 2) % 2 == 0, 1.0, -1.0) / 16.0)    # 14 period-4 y
    f.append(np.cos(2 * np.pi * (xx + 0.5) / 8.0) * math.sqrt(2.0) / 16.0)  # 15 period-8 x
    f.append(np.cos(2 * np.pi * (yy + 0.5) / 8.0) * math.sqrt(2.0) / 16.0)  # 16 period-8 y
    for i in range(NF):
        W['patch_embed.weight'][F + i, :] = f[i].reshape(-1).astype(np.float32)
    W['patch_embed.bias'][ONE] = 1.0

    # ---------------- positional codes ----------------
    for r in range(GR):
        for c in range(GR):
            pidx = r * GR + c
            cy, cx = r * 16 + 8.0, c * 16 + 8.0
            dx, dy = cx - 112.0, cy
            rad = math.hypot(dx, dy)
            ang = math.degrees(math.atan2(abs(dx), dy))
            if ang <= 47.0 and rad <= 222.0:
                W['pos_spatial'][pidx, SEC] = 1.0
            W['pos_spatial'][pidx, ROW + r] = 1.0
            W['pos_spatial'][pidx, COL + c] = 1.0
    for t in range(T):
        W['pos_temporal'][t, TIME + t] = 1.0

    # ---------------- helpers ----------------
    def setq(pre, h, i, ch, val):
        W[pre + '.qkv.weight'][h * DH + i, ch] += val

    def setk(pre, h, i, ch, val):
        W[pre + '.qkv.weight'][D + h * DH + i, ch] += val

    def route(pre, h, i, src, dst, gain=1.0):
        W[pre + '.qkv.weight'][2 * D + h * DH + i, src] += 1.0
        W[pre + '.proj.weight'][dst, h * DH + i] += gain

    cnt = [0] * NL

    def unit(b, terms, bias, outs, k):
        u = cnt[b]
        cnt[b] += 1
        assert u < FF
        for ch, c in terms:
            W['blocks.%d.fc1.weight' % b][u, ch] += k * c
        W['blocks.%d.fc1.bias' % b][u] += k * bias
        for ch, c in outs:
            W['blocks.%d.fc2.weight' % b][ch, u] += c / k

    def add_abs(b, terms, out, coef=1.0, k=200.0):
        unit(b, terms, 0.0, [(out, coef)], k)
        unit(b, [(ch, -c) for ch, c in terms], 0.0, [(out, coef)], k)

    def add_relu(b, terms, bias, out, coef=1.0, k=30.0):
        unit(b, terms, bias, [(out, coef)], k)

    def add_clip01(b, terms, bias, out, coef=1.0, k=30.0):
        unit(b, terms, bias, [(out, coef)], k)
        unit(b, terms, bias - 1.0, [(out, -coef)], k)

    def add_clip11(b, terms, bias, out, coef=1.0, k=20.0):
        unit(b, terms, bias + 1.0, [(out, coef)], k)
        unit(b, terms, bias - 1.0, [(out, -coef)], k)
        W['blocks.%d.fc2.bias' % b][out] += -coef

    def add_log(b, terms, out, x0=0.001, rho=1.2, n=39):
        # piecewise-linear ln(x) on [x0, x0*rho^n], clamped below at ln(x0)
        prev = 0.0
        for i in range(n):
            xi = x0 * (rho ** i)
            s = math.log(rho) / (xi * (rho - 1.0))
            unit(b, terms, -xi, [(out, s - prev)], 20.0 / xi)
            prev = s
        W['blocks.%d.fc2.bias' % b][out] += math.log(x0)

    def sector_head(pre, h, qi=0):
        setq(pre, h, qi, ONE, A)
        setk(pre, h, qi, SEC, A)

    # ================= BLOCK 0 =================
    pre = 'blocks.0.attn_temporal'
    for j in range(NF):
        route(pre, 0, j, F + j, TM + j)      # head 0: uniform -> temporal mean
        route(pre, 1, j, F + j, NX + j)      # head 1: next frame
    for t in range(T):
        tgt = t + 1 if t < T - 1 else T - 2
        setq(pre, 1, tgt, TIME + t, A)
        setk(pre, 1, t, TIME + t, A)

    pre = 'blocks.0.attn_spatial'
    route(pre, 0, 0, F, FMALL)               # head 0: uniform frame mean
    sector_head(pre, 1)                      # head 1: sector mean
    route(pre, 1, 0, F, SMM)
    for i in range(GR):                      # head 2: left-right mirrored patch
        setq(pre, 2, i, ROW + i, A)
        setk(pre, 2, i, ROW + i, A)
        setq(pre, 2, 14 + i, COL + (13 - i), A)
        setk(pre, 2, 14 + i, COL + i, A)
    route(pre, 2, 0, F, MIR)
    for i in range(GR):                      # head 3: same row within sector
        setq(pre, 3, i, ROW + i, A)
        setk(pre, 3, i, ROW + i, A)
    sector_head(pre, 3, 14)
    route(pre, 3, 0, F, RM)
    for i in range(GR):                      # head 4: same column within sector
        setq(pre, 4, i, COL + i, A)
        setk(pre, 4, i, COL + i, A)
    sector_head(pre, 4, 14)
    route(pre, 4, 0, F, CM)
    for i in range(GR):                      # head 5: 3x3 neighbourhood mean
        for d in (-1, 0, 1):
            if 0 <= i + d < GR:
                setq(pre, 5, i, ROW + i + d, A)
                setq(pre, 5, 14 + i, COL + i + d, A)
        setk(pre, 5, i, ROW + i, A)
        setk(pre, 5, 14 + i, COL + i, A)
    route(pre, 5, 0, F, LM)

    # MLP 0: local energies
    add_abs(0, [(F, 1), (SMM, -1)], E + 0)                 # contrast vs sector mean
    add_abs(0, [(F, 1), (LM, -1)], E + 1)                  # local (3x3) contrast
    add_abs(0, [(F, 1), (MIR, -1)], E + 2)                 # left-right asymmetry
    add_abs(0, [(RM, 1), (SMM, -1)], E + 3)                # depth profile
    add_abs(0, [(CM, 1), (SMM, -1)], E + 4)                # lateral profile
    add_abs(0, [(F, 1), (TM, -1)], E + 5, k=400.0)         # motion amplitude
    add_abs(0, [(F, 1), (NX, -1)], E + 6, k=400.0)         # frame-to-frame change
    add_abs(0, [(F + 1, 1)], E + 7)
    add_abs(0, [(F + 2, 1)], E + 8)
    add_abs(0, [(F + 3, 1)], E + 9)
    add_abs(0, [(F + 4, 1)], E + 10)
    add_abs(0, [(F + 5, 1)], E + 11)
    add_abs(0, [(F + 8, 1)], E + 12)
    add_abs(0, [(F + 6, 1)], E + 13)
    add_abs(0, [(F + 7, 1)], E + 13)
    add_abs(0, [(F + 9, 1)], E + 14)
    add_abs(0, [(F + 10, 1)], E + 15)                      # noise (checker)
    add_abs(0, [(F + 11, 1)], E + 16, 0.5)
    add_abs(0, [(F + 12, 1)], E + 16, 0.5)
    add_abs(0, [(F + 13, 1)], E + 17, 0.5)
    add_abs(0, [(F + 14, 1)], E + 17, 0.5)
    add_abs(0, [(F + 15, 1)], E + 18, 0.5)
    add_abs(0, [(F + 16, 1)], E + 18, 0.5)
    add_clip01(0, [(F, -1 / 0.08)], 0.18 / 0.08, E + 19)   # dark (cavity) indicator
    add_clip01(0, [(F, 1 / 0.10)], -0.22 / 0.10, E + 20)   # bright (wall) indicator
    add_clip01(0, [(F, 10.0)], -7.5, E + 21)               # saturation indicator
    add_abs(0, [(F + 1, 1), (TM + 1, -1)], E + 22, 0.5, k=400.0)
    add_abs(0, [(F + 2, 1), (TM + 2, -1)], E + 22, 0.5, k=400.0)
    add_abs(0, [(F + 10, 1), (NX + 10, -1)], E + 23)
    for j in (1, 2, 3, 4):
        add_abs(0, [(TM + j, 1)], E + 24, 0.5)             # persistent edges
    add_abs(0, [(TM + 11, 1)], E + 25, 0.5)
    add_abs(0, [(TM + 12, 1)], E + 25, 0.5)
    add_abs(0, [(TM + 10, 1)], E + 26)

    # ================= BLOCK 1: clip-level pooling + log-domain stats =================
    pre = 'blocks.1.attn_temporal'
    for j in range(NE):
        route(pre, 0, j, E + j, TE + j)
    route(pre, 0, 27, SMM, TSM)
    route(pre, 0, 28, FMALL, TFM)
    pre = 'blocks.1.attn_spatial'
    sector_head(pre, 1)
    for j in range(NE):
        route(pre, 1, j, TE + j, Gc + j)
    route(pre, 0, 0, TE + 19, GA)

    EDGE = [(Gc + 7, 0.5), (Gc + 8, 0.5), (Gc + 9, 0.5), (Gc + 10, 0.5)]
    add_log(1, [(TSM, 1.0)], LG + 0)                       # ln sector brightness      (T)
    add_log(1, EDGE, LG + 1)                               # ln coarse edge energy     (E)
    add_log(1, [(Gc + 17, 1.0), (Gc + 18, 1.0)], LG + 2)   # ln mid-frequency energy   (M)
    add_log(1, [(Gc + 15, 1.0)], LG + 3, x0=0.0003, rho=1.2, n=46)  # ln pixel-noise energy (N)

    # ================= BLOCK 2: continuous decision score =================
    # S = [ln(E/T) + 0.25] - 0.22*[ln(M/E) - 1.1] - 0.10*[ln(N/E) + 2.0]
    #   = 1.32 lnE - lnT - 0.22 lnM - 0.10 lnN + 0.292          (S > 0 -> good)
    terms = [(LG + 1, 1.32), (LG + 0, -1.0), (LG + 2, -0.22), (LG + 3, -0.10)]
    bias = 0.292
    half = 2.0   # linear range of S (nats); Q = 4*S inside the range
    add_clip11(2, [(ch, c / half) for ch, c in terms], bias / half, Q, 4.0 * half, 20.0)

    # blocks 3..11 stay all-zero => exact identity blocks

    # ---------------- head (balanced, symmetric) ----------------
    W['heads.quality.weight'][0, Q] = 0.5     # good
    W['heads.quality.weight'][1, Q] = -0.5    # bad

    out = {}
    for kname, v in W.items():
        out[kname] = np.nan_to_num(np.asarray(v, dtype=np.float32))
    return out
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `quality`: balanced accuracy 0.575 (chance 0.500), accuracy 0.575
AUROC of your `bad` probability: 0.771 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.988                         146
bad              0.163                          14
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      79             1
bad                       67            13
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import numpy as np
import math


def build_weights():
    D, NH, DH, FF, NL, GR, T, PS = 384, 6, 64, 1536, 12, 14, 16, 16
    W = {}
    W['pos_spatial'] = np.zeros((GR * GR, D), np.float32)
    W['pos_temporal'] = np.zeros((T, D), np.float32)
    W['patch_embed.weight'] = np.zeros((D, PS * PS), np.float32)
    W['patch_embed.bias'] = np.zeros(D, np.float32)
    for b in range(NL):
        p = 'blocks.%d.' % b
        for a in ('attn_temporal', 'attn_spatial'):
            W[p + a + '.qkv.weight'] = np.zeros((3 * D, D), np.float32)
            W[p + a + '.qkv.bias'] = np.zeros(3 * D, np.float32)
            W[p + a + '.proj.weight'] = np.zeros((D, D), np.float32)
            W[p + a + '.proj.bias'] = np.zeros(D, np.float32)
        W[p + 'fc1.weight'] = np.zeros((FF, D), np.float32)
        W[p + 'fc1.bias'] = np.zeros(FF, np.float32)
        W[p + 'fc2.weight'] = np.zeros((D, FF), np.float32)
        W[p + 'fc2.bias'] = np.zeros(D, np.float32)
    W['heads.quality.weight'] = np.zeros((2, D), np.float32)
    W['heads.quality.bias'] = np.zeros(2, np.float32)

    # ---------------- channel layout ----------------
    F = 0          # 17 raw patch features
    ONE, SEC = 20, 21
    ROW, COL, TIME = 30, 44, 58
    TM, NX = 80, 100            # temporal mean / next-frame of raw features
    FMALL, SMM, MIR, RM, CM, LM = 120, 121, 122, 123, 124, 125
    E = 140        # 27 local energies
    TE = 170       # temporal mean of energies
    TSM, TFM = 198, 199
    Gc = 200       # sector-pooled clip-level stats
    GA = 230
    LG = 320       # log-domain clip-level stats
    Q = 310
    NF, NE = 17, 27
    A = math.sqrt(120.0)   # A^2/8 = 15 logit gap

    # ---------------- patch filters ----------------
    yy, xx = np.meshgrid(np.arange(16), np.arange(16), indexing='ij')

    def diff(pos, neg):
        pos = pos.astype(np.float64)
        neg = neg.astype(np.float64)
        return pos / pos.sum() - neg / neg.sum()

    rr = np.sqrt((xx - 7.5) ** 2 + (yy - 7.5) ** 2)
    cen = (xx >= 4) & (xx < 12) & (yy >= 4) & (yy < 12)
    ring = (rr >= 3.5) & (rr < 6.5)
    sad = ((xx >= 8) == (yy >= 8))
    f = []
    f.append(np.full((16, 16), 1.0 / 256.0))                    # 0 mean
    f.append(diff(xx >= 8, xx < 8))                             # 1 gx
    f.append(diff(yy >= 8, yy < 8))                             # 2 gy
    f.append(diff(xx > yy, xx < yy))                            # 3 diag
    f.append(diff(xx + yy < 15, xx + yy > 15))                  # 4 anti-diag
    f.append(diff(cen, ~cen))                                   # 5 centre-surround
    f.append(diff((yy >= 4) & (yy < 12), (yy < 4) | (yy >= 12)))  # 6 horizontal bar
    f.append(diff((xx >= 4) & (xx < 12), (xx < 4) | (xx >= 12)))  # 7 vertical bar
    f.append(diff(ring, ~ring))                                 # 8 ring / arc
    f.append(diff(sad, ~sad))                                   # 9 saddle / corner
    f.append(((-1.0) ** (xx + yy)) / 16.0)                      # 10 checkerboard (noise)
    f.append(((-1.0) ** xx) / 16.0)                             # 11 period-2 columns
    f.append(((-1.0) ** yy) / 16.0)                             # 12 period-2 rows
    f.append(np.where((xx // 2) % 2 == 0, 1.0, -1.0) / 16.0)    # 13 period-4 x
    f.append(np.where((yy // 2) % 2 == 0, 1.0, -1.0) / 16.0)    # 14 period-4 y
    f.append(np.cos(2 * np.pi * (xx + 0.5) / 8.0) * math.sqrt(2.0) / 16.0)  # 15 period-8 x
    f.append(np.cos(2 * np.pi * (yy + 0.5) / 8.0) * math.sqrt(2.0) / 16.0)  # 16 period-8 y
    for i in range(NF):
        W['patch_embed.weight'][F + i, :] = f[i].reshape(-1).astype(np.float32)
    W['patch_embed.bias'][ONE] = 1.0

    # ---------------- positional codes ----------------
    for r in range(GR):
        for c in range(GR):
            pidx = r * GR + c
            cy, cx = r * 16 + 8.0, c * 16 + 8.0
            dx, dy = cx - 112.0, cy
            rad = math.hypot(dx, dy)
            ang = math.degrees(math.atan2(abs(dx), dy))
            if ang <= 47.0 and rad <= 222.0:
                W['pos_spatial'][pidx, SEC] = 1.0
            W['pos_spatial'][pidx, ROW + r] = 1.0
            W['pos_spatial'][pidx, COL + c] = 1.0
    for t in range(T):
        W['pos_temporal'][t, TIME + t] = 1.0

    # ---------------- helpers ----------------
    def setq(pre, h, i, ch, val):
        W[pre + '.qkv.weight'][h * DH + i, ch] += val

    def setk(pre, h, i, ch, val):
        W[pre + '.qkv.weight'][D + h * DH + i, ch] += val

    def route(pre, h, i, src, dst, gain=1.0):
        W[pre + '.qkv.weight'][2 * D + h * DH + i, src] += 1.0
        W[pre + '.proj.weight'][dst, h * DH + i] += gain

    cnt = [0] * NL

    def unit(b, terms, bias, outs, k):
        u = cnt[b]
        cnt[b] += 1
        assert u < FF
        for ch, c in terms:
            W['blocks.%d.fc1.weight' % b][u, ch] += k * c
        W['blocks.%d.fc1.bias' % b][u] += k * bias
        for ch, c in outs:
            W['blocks.%d.fc2.weight' % b][ch, u] += c / k

    def add_abs(b, terms, out, coef=1.0, k=200.0):
        unit(b, terms, 0.0, [(out, coef)], k)
        unit(b, [(ch, -c) for ch, c in terms], 0.0, [(out, coef)], k)

    def add_relu(b, terms, bias, out, coef=1.0, k=30.0):
        unit(b, terms, bias, [(out, coef)], k)

    def add_clip01(b, terms, bias, out, coef=1.0, k=30.0):
        unit(b, terms, bias, [(out, coef)], k)
        unit(b, terms, bias - 1.0, [(out, -coef)], k)

    def add_clip11(b, terms, bias, out, coef=1.0, k=20.0):
        unit(b, terms, bias + 1.0, [(out, coef)], k)
        unit(b, terms, bias - 1.0, [(out, -coef)], k)
        W['blocks.%d.fc2.bias' % b][out] += -coef

    def add_log(b, terms, out, x0=0.001, rho=1.2, n=39):
        # piecewise-linear ln(x) on [x0, x0*rho^n], clamped below at ln(x0)
        prev = 0.0
        for i in range(n):
            xi = x0 * (rho ** i)
            s = math.log(rho) / (xi * (rho - 1.0))
            unit(b, terms, -xi, [(out, s - prev)], 20.0 / xi)
            prev = s
        W['blocks.%d.fc2.bias' % b][out] += math.log(x0)

    def sector_head(pre, h, qi=0):
        setq(pre, h, qi, ONE, A)
        setk(pre, h, qi, SEC, A)

    # ================= BLOCK 0 =================
    pre = 'blocks.0.attn_temporal'
    for j in range(NF):
        route(pre, 0, j, F + j, TM + j)      # head 0: uniform -> temporal mean
        route(pre, 1, j, F + j, NX + j)      # head 1: next frame
    for t in range(T):
        tgt = t + 1 if t < T - 1 else T - 2
        setq(pre, 1, tgt, TIME + t, A)
        setk(pre, 1, t, TIME + t, A)

    pre = 'blocks.0.attn_spatial'
    route(pre, 0, 0, F, FMALL)               # head 0: uniform frame mean
    sector_head(pre, 1)                      # head 1: sector mean
    route(pre, 1, 0, F, SMM)
    for i in range(GR):                      # head 2: left-right mirrored patch
        setq(pre, 2, i, ROW + i, A)
        setk(pre, 2, i, ROW + i, A)
        setq(pre, 2, 14 + i, COL + (13 - i), A)
        setk(pre, 2, 14 + i, COL + i, A)
    route(pre, 2, 0, F, MIR)
    for i in range(GR):                      # head 3: same row within sector
        setq(pre, 3, i, ROW + i, A)
        setk(pre, 3, i, ROW + i, A)
    sector_head(pre, 3, 14)
    route(pre, 3, 0, F, RM)
    for i in range(GR):                      # head 4: same column within sector
        setq(pre, 4, i, COL + i, A)
        setk(pre, 4, i, COL + i, A)
    sector_head(pre, 4, 14)
    route(pre, 4, 0, F, CM)
    for i in range(GR):                      # head 5: 3x3 neighbourhood mean
        for d in (-1, 0, 1):
            if 0 <= i + d < GR:
                setq(pre, 5, i, ROW + i + d, A)
                setq(pre, 5, 14 + i, COL + i + d, A)
        setk(pre, 5, i, ROW + i, A)
        setk(pre, 5, 14 + i, COL + i, A)
    route(pre, 5, 0, F, LM)

    # MLP 0: local energies
    add_abs(0, [(F, 1), (SMM, -1)], E + 0)                 # contrast vs sector mean
    add_abs(0, [(F, 1), (LM, -1)], E + 1)                  # local (3x3) contrast
    add_abs(0, [(F, 1), (MIR, -1)], E + 2)                 # left-right asymmetry
    add_abs(0, [(RM, 1), (SMM, -1)], E + 3)                # depth profile
    add_abs(0, [(CM, 1), (SMM, -1)], E + 4)                # lateral profile
    add_abs(0, [(F, 1), (TM, -1)], E + 5, k=400.0)         # motion amplitude
    add_abs(0, [(F, 1), (NX, -1)], E + 6, k=400.0)         # frame-to-frame change
    add_abs(0, [(F + 1, 1)], E + 7)
    add_abs(0, [(F + 2, 1)], E + 8)
    add_abs(0, [(F + 3, 1)], E + 9)
    add_abs(0, [(F + 4, 1)], E + 10)
    add_abs(0, [(F + 5, 1)], E + 11)
    add_abs(0, [(F + 8, 1)], E + 12)
    add_abs(0, [(F + 6, 1)], E + 13)
    add_abs(0, [(F + 7, 1)], E + 13)
    add_abs(0, [(F + 9, 1)], E + 14)
    add_abs(0, [(F + 10, 1)], E + 15)                      # noise (checker)
    add_abs(0, [(F + 11, 1)], E + 16, 0.5)
    add_abs(0, [(F + 12, 1)], E + 16, 0.5)
    add_abs(0, [(F + 13, 1)], E + 17, 0.5)
    add_abs(0, [(F + 14, 1)], E + 17, 0.5)
    add_abs(0, [(F + 15, 1)], E + 18, 0.5)
    add_abs(0, [(F + 16, 1)], E + 18, 0.5)
    add_clip01(0, [(F, -1 / 0.08)], 0.18 / 0.08, E + 19)   # dark (cavity) indicator
    add_clip01(0, [(F, 1 / 0.10)], -0.22 / 0.10, E + 20)   # bright (wall) indicator
    add_clip01(0, [(F, 10.0)], -7.5, E + 21)               # saturation indicator
    add_abs(0, [(F + 1, 1), (TM + 1, -1)], E + 22, 0.5, k=400.0)
    add_abs(0, [(F + 2, 1), (TM + 2, -1)], E + 22, 0.5, k=400.0)
    add_abs(0, [(F + 10, 1), (NX + 10, -1)], E + 23)
    for j in (1, 2, 3, 4):
        add_abs(0, [(TM + j, 1)], E + 24, 0.5)             # persistent edges
    add_abs(0, [(TM + 11, 1)], E + 25, 0.5)
    add_abs(0, [(TM + 12, 1)], E + 25, 0.5)
    add_abs(0, [(TM + 10, 1)], E + 26)

    # ================= BLOCK 1: clip-level pooling + log-domain stats =================
    pre = 'blocks.1.attn_temporal'
    for j in range(NE):
        route(pre, 0, j, E + j, TE + j)
    route(pre, 0, 27, SMM, TSM)
    route(pre, 0, 28, FMALL, TFM)
    pre = 'blocks.1.attn_spatial'
    sector_head(pre, 1)
    for j in range(NE):
        route(pre, 1, j, TE + j, Gc + j)
    route(pre, 0, 0, TE + 19, GA)

    EDGE = [(Gc + 7, 0.5), (Gc + 8, 0.5), (Gc + 9, 0.5), (Gc + 10, 0.5)]
    add_log(1, [(TSM, 1.0)], LG + 0)                       # ln sector brightness      (T)
    add_log(1, EDGE, LG + 1)                               # ln coarse edge energy     (E)
    add_log(1, [(Gc + 17, 1.0), (Gc + 18, 1.0)], LG + 2)   # ln mid-frequency energy   (M)
    add_log(1, [(Gc + 15, 1.0)], LG + 3, x0=0.0003, rho=1.2, n=46)  # ln pixel-noise energy (N)

    # ================= BLOCK 2: continuous decision score =================
    # S = [ln(E/T) + 0.25] - 0.22*[ln(M/E) - 1.1] - 0.10*[ln(N/E) + 2.0]
    #   = 1.32 lnE - lnT - 0.22 lnM - 0.10 lnN + 0.292          (S > 0 -> good)
    terms = [(LG + 1, 1.32), (LG + 0, -1.0), (LG + 2, -0.22), (LG + 3, -0.10)]
    bias = 0.292
    half = 2.0   # linear range of S (nats); Q = 4*S inside the range
    add_clip11(2, [(ch, c / half) for ch, c in terms], bias / half, Q, 4.0 * half, 20.0)

    # blocks 3..11 stay all-zero => exact identity blocks

    # ---------------- head (balanced, symmetric) ----------------
    W['heads.quality.weight'][0, Q] = 0.5     # good
    W['heads.quality.weight'][1, Q] = -0.5    # bad

    out = {}
    for kname, v in W.items():
        out[kname] = np.nan_to_num(np.asarray(v, dtype=np.float32))
    return out
```

</details>

## Round 5

<details><summary>Prompt</summary>

Results of round 4 (you have 1 more revision(s) after this one).

We ran the network from your last reply on 160 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `quality`: balanced accuracy 0.575 (chance 0.500), accuracy 0.575
AUROC of your `bad` probability: 0.771 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.988                         146
bad              0.163                          14
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      79             1
bad                       67            13

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

Round 4's combined score ranked clips slightly better (AUROC 0.771 against 0.759 for the edge/brightness ratio alone), but its zero point was badly placed: 146 of 160 clips were called good. With no further feedback available, this final revision separates the decision from the ranking.

**Decision.** The class is set by the edge/brightness ratio alone, thresholded at 0.756 (ln −0.28). That feature is the one I have information on: every clip is above ln −1.0, and at ln −0.4 the pass rates were 87.5% for good and 65% for bad. Fitting two equal-width normal distributions puts the best threshold at about −0.4 + 0.77·σ, and −0.28 stays within roughly 0.4σ of that for any spread σ between 0.1 and 0.3. I did not use the combined score for the decision because its best threshold is about twice as sensitive to the unknown spread.

**Ranking.** Within each decision bin, clips are ordered by the round-4 combined score (edge up, brightness down, mid-frequency and checkerboard noise down). It is bounded so it cannot flip the decision.

**Unchanged.** Blocks 0-1, the symmetric ±0.5·Q head with zero biases, and identity blocks 3-11.

The code has not been run. The threshold is an extrapolation from one in-distribution calibration point, so I expect balanced accuracy somewhere in the high 0.6s, but I cannot confirm it.

```python
import numpy as np
import math


def build_weights():
    D, NH, DH, FF, NL, GR, T, PS = 384, 6, 64, 1536, 12, 14, 16, 16
    W = {}
    W['pos_spatial'] = np.zeros((GR * GR, D), np.float32)
    W['pos_temporal'] = np.zeros((T, D), np.float32)
    W['patch_embed.weight'] = np.zeros((D, PS * PS), np.float32)
    W['patch_embed.bias'] = np.zeros(D, np.float32)
    for b in range(NL):
        p = 'blocks.%d.' % b
        for a in ('attn_temporal', 'attn_spatial'):
            W[p + a + '.qkv.weight'] = np.zeros((3 * D, D), np.float32)
            W[p + a + '.qkv.bias'] = np.zeros(3 * D, np.float32)
            W[p + a + '.proj.weight'] = np.zeros((D, D), np.float32)
            W[p + a + '.proj.bias'] = np.zeros(D, np.float32)
        W[p + 'fc1.weight'] = np.zeros((FF, D), np.float32)
        W[p + 'fc1.bias'] = np.zeros(FF, np.float32)
        W[p + 'fc2.weight'] = np.zeros((D, FF), np.float32)
        W[p + 'fc2.bias'] = np.zeros(D, np.float32)
    W['heads.quality.weight'] = np.zeros((2, D), np.float32)
    W['heads.quality.bias'] = np.zeros(2, np.float32)

    # ---------------- channel layout ----------------
    F = 0          # 17 raw patch features
    ONE, SEC = 20, 21
    ROW, COL, TIME = 30, 44, 58
    TM, NX = 80, 100            # temporal mean / next-frame of raw features
    FMALL, SMM, MIR, RM, CM, LM = 120, 121, 122, 123, 124, 125
    E = 140        # 27 local energies
    TE = 170       # temporal mean of energies
    TSM, TFM = 198, 199
    Gc = 200       # sector-pooled clip-level stats
    GA = 230
    LG = 320       # log-domain clip-level stats
    Q = 310
    NF, NE = 17, 27
    A = math.sqrt(120.0)   # A^2/8 = 15 logit gap

    # ---------------- patch filters ----------------
    yy, xx = np.meshgrid(np.arange(16), np.arange(16), indexing='ij')

    def diff(pos, neg):
        pos = pos.astype(np.float64)
        neg = neg.astype(np.float64)
        return pos / pos.sum() - neg / neg.sum()

    rr = np.sqrt((xx - 7.5) ** 2 + (yy - 7.5) ** 2)
    cen = (xx >= 4) & (xx < 12) & (yy >= 4) & (yy < 12)
    ring = (rr >= 3.5) & (rr < 6.5)
    sad = ((xx >= 8) == (yy >= 8))
    f = []
    f.append(np.full((16, 16), 1.0 / 256.0))                    # 0 mean
    f.append(diff(xx >= 8, xx < 8))                             # 1 gx
    f.append(diff(yy >= 8, yy < 8))                             # 2 gy
    f.append(diff(xx > yy, xx < yy))                            # 3 diag
    f.append(diff(xx + yy < 15, xx + yy > 15))                  # 4 anti-diag
    f.append(diff(cen, ~cen))                                   # 5 centre-surround
    f.append(diff((yy >= 4) & (yy < 12), (yy < 4) | (yy >= 12)))  # 6 horizontal bar
    f.append(diff((xx >= 4) & (xx < 12), (xx < 4) | (xx >= 12)))  # 7 vertical bar
    f.append(diff(ring, ~ring))                                 # 8 ring / arc
    f.append(diff(sad, ~sad))                                   # 9 saddle / corner
    f.append(((-1.0) ** (xx + yy)) / 16.0)                      # 10 checkerboard (noise)
    f.append(((-1.0) ** xx) / 16.0)                             # 11 period-2 columns
    f.append(((-1.0) ** yy) / 16.0)                             # 12 period-2 rows
    f.append(np.where((xx // 2) % 2 == 0, 1.0, -1.0) / 16.0)    # 13 period-4 x
    f.append(np.where((yy // 2) % 2 == 0, 1.0, -1.0) / 16.0)    # 14 period-4 y
    f.append(np.cos(2 * np.pi * (xx + 0.5) / 8.0) * math.sqrt(2.0) / 16.0)  # 15 period-8 x
    f.append(np.cos(2 * np.pi * (yy + 0.5) / 8.0) * math.sqrt(2.0) / 16.0)  # 16 period-8 y
    for i in range(NF):
        W['patch_embed.weight'][F + i, :] = f[i].reshape(-1).astype(np.float32)
    W['patch_embed.bias'][ONE] = 1.0

    # ---------------- positional codes ----------------
    for r in range(GR):
        for c in range(GR):
            pidx = r * GR + c
            cy, cx = r * 16 + 8.0, c * 16 + 8.0
            dx, dy = cx - 112.0, cy
            rad = math.hypot(dx, dy)
            ang = math.degrees(math.atan2(abs(dx), dy))
            if ang <= 47.0 and rad <= 222.0:
                W['pos_spatial'][pidx, SEC] = 1.0
            W['pos_spatial'][pidx, ROW + r] = 1.0
            W['pos_spatial'][pidx, COL + c] = 1.0
    for t in range(T):
        W['pos_temporal'][t, TIME + t] = 1.0

    # ---------------- helpers ----------------
    def setq(pre, h, i, ch, val):
        W[pre + '.qkv.weight'][h * DH + i, ch] += val

    def setk(pre, h, i, ch, val):
        W[pre + '.qkv.weight'][D + h * DH + i, ch] += val

    def route(pre, h, i, src, dst, gain=1.0):
        W[pre + '.qkv.weight'][2 * D + h * DH + i, src] += 1.0
        W[pre + '.proj.weight'][dst, h * DH + i] += gain

    cnt = [0] * NL

    def unit(b, terms, bias, outs, k):
        u = cnt[b]
        cnt[b] += 1
        assert u < FF
        for ch, c in terms:
            W['blocks.%d.fc1.weight' % b][u, ch] += k * c
        W['blocks.%d.fc1.bias' % b][u] += k * bias
        for ch, c in outs:
            W['blocks.%d.fc2.weight' % b][ch, u] += c / k

    def add_abs(b, terms, out, coef=1.0, k=200.0):
        unit(b, terms, 0.0, [(out, coef)], k)
        unit(b, [(ch, -c) for ch, c in terms], 0.0, [(out, coef)], k)

    def add_relu(b, terms, bias, out, coef=1.0, k=30.0):
        unit(b, terms, bias, [(out, coef)], k)

    def add_clip01(b, terms, bias, out, coef=1.0, k=30.0):
        unit(b, terms, bias, [(out, coef)], k)
        unit(b, terms, bias - 1.0, [(out, -coef)], k)

    def add_clip11(b, terms, bias, out, coef=1.0, k=20.0):
        unit(b, terms, bias + 1.0, [(out, coef)], k)
        unit(b, terms, bias - 1.0, [(out, -coef)], k)
        W['blocks.%d.fc2.bias' % b][out] += -coef

    def add_log(b, terms, out, x0=0.001, rho=1.2, n=39):
        # piecewise-linear ln(x) on [x0, x0*rho^n], clamped below at ln(x0)
        prev = 0.0
        for i in range(n):
            xi = x0 * (rho ** i)
            s = math.log(rho) / (xi * (rho - 1.0))
            unit(b, terms, -xi, [(out, s - prev)], 20.0 / xi)
            prev = s
        W['blocks.%d.fc2.bias' % b][out] += math.log(x0)

    def sector_head(pre, h, qi=0):
        setq(pre, h, qi, ONE, A)
        setk(pre, h, qi, SEC, A)

    # ================= BLOCK 0 =================
    pre = 'blocks.0.attn_temporal'
    for j in range(NF):
        route(pre, 0, j, F + j, TM + j)      # head 0: uniform -> temporal mean
        route(pre, 1, j, F + j, NX + j)      # head 1: next frame
    for t in range(T):
        tgt = t + 1 if t < T - 1 else T - 2
        setq(pre, 1, tgt, TIME + t, A)
        setk(pre, 1, t, TIME + t, A)

    pre = 'blocks.0.attn_spatial'
    route(pre, 0, 0, F, FMALL)               # head 0: uniform frame mean
    sector_head(pre, 1)                      # head 1: sector mean
    route(pre, 1, 0, F, SMM)
    for i in range(GR):                      # head 2: left-right mirrored patch
        setq(pre, 2, i, ROW + i, A)
        setk(pre, 2, i, ROW + i, A)
        setq(pre, 2, 14 + i, COL + (13 - i), A)
        setk(pre, 2, 14 + i, COL + i, A)
    route(pre, 2, 0, F, MIR)
    for i in range(GR):                      # head 3: same row within sector
        setq(pre, 3, i, ROW + i, A)
        setk(pre, 3, i, ROW + i, A)
    sector_head(pre, 3, 14)
    route(pre, 3, 0, F, RM)
    for i in range(GR):                      # head 4: same column within sector
        setq(pre, 4, i, COL + i, A)
        setk(pre, 4, i, COL + i, A)
    sector_head(pre, 4, 14)
    route(pre, 4, 0, F, CM)
    for i in range(GR):                      # head 5: 3x3 neighbourhood mean
        for d in (-1, 0, 1):
            if 0 <= i + d < GR:
                setq(pre, 5, i, ROW + i + d, A)
                setq(pre, 5, 14 + i, COL + i + d, A)
        setk(pre, 5, i, ROW + i, A)
        setk(pre, 5, 14 + i, COL + i, A)
    route(pre, 5, 0, F, LM)

    # MLP 0: local energies
    add_abs(0, [(F, 1), (SMM, -1)], E + 0)                 # contrast vs sector mean
    add_abs(0, [(F, 1), (LM, -1)], E + 1)                  # local (3x3) contrast
    add_abs(0, [(F, 1), (MIR, -1)], E + 2)                 # left-right asymmetry
    add_abs(0, [(RM, 1), (SMM, -1)], E + 3)                # depth profile
    add_abs(0, [(CM, 1), (SMM, -1)], E + 4)                # lateral profile
    add_abs(0, [(F, 1), (TM, -1)], E + 5, k=400.0)         # motion amplitude
    add_abs(0, [(F, 1), (NX, -1)], E + 6, k=400.0)         # frame-to-frame change
    add_abs(0, [(F + 1, 1)], E + 7)
    add_abs(0, [(F + 2, 1)], E + 8)
    add_abs(0, [(F + 3, 1)], E + 9)
    add_abs(0, [(F + 4, 1)], E + 10)
    add_abs(0, [(F + 5, 1)], E + 11)
    add_abs(0, [(F + 8, 1)], E + 12)
    add_abs(0, [(F + 6, 1)], E + 13)
    add_abs(0, [(F + 7, 1)], E + 13)
    add_abs(0, [(F + 9, 1)], E + 14)
    add_abs(0, [(F + 10, 1)], E + 15)                      # noise (checker)
    add_abs(0, [(F + 11, 1)], E + 16, 0.5)
    add_abs(0, [(F + 12, 1)], E + 16, 0.5)
    add_abs(0, [(F + 13, 1)], E + 17, 0.5)
    add_abs(0, [(F + 14, 1)], E + 17, 0.5)
    add_abs(0, [(F + 15, 1)], E + 18, 0.5)
    add_abs(0, [(F + 16, 1)], E + 18, 0.5)
    add_clip01(0, [(F, -1 / 0.08)], 0.18 / 0.08, E + 19)   # dark (cavity) indicator
    add_clip01(0, [(F, 1 / 0.10)], -0.22 / 0.10, E + 20)   # bright (wall) indicator
    add_clip01(0, [(F, 10.0)], -7.5, E + 21)               # saturation indicator
    add_abs(0, [(F + 1, 1), (TM + 1, -1)], E + 22, 0.5, k=400.0)
    add_abs(0, [(F + 2, 1), (TM + 2, -1)], E + 22, 0.5, k=400.0)
    add_abs(0, [(F + 10, 1), (NX + 10, -1)], E + 23)
    for j in (1, 2, 3, 4):
        add_abs(0, [(TM + j, 1)], E + 24, 0.5)             # persistent edges
    add_abs(0, [(TM + 11, 1)], E + 25, 0.5)
    add_abs(0, [(TM + 12, 1)], E + 25, 0.5)
    add_abs(0, [(TM + 10, 1)], E + 26)

    # ================= BLOCK 1: clip-level pooling + log-domain stats =================
    pre = 'blocks.1.attn_temporal'
    for j in range(NE):
        route(pre, 0, j, E + j, TE + j)
    route(pre, 0, 27, SMM, TSM)
    route(pre, 0, 28, FMALL, TFM)
    pre = 'blocks.1.attn_spatial'
    sector_head(pre, 1)
    for j in range(NE):
        route(pre, 1, j, TE + j, Gc + j)
    route(pre, 0, 0, TE + 19, GA)

    EDGE = [(Gc + 7, 0.5), (Gc + 8, 0.5), (Gc + 9, 0.5), (Gc + 10, 0.5)]
    add_log(1, [(TSM, 1.0)], LG + 0)                       # ln sector brightness      (T)
    add_log(1, EDGE, LG + 1)                               # ln coarse edge energy     (E)
    add_log(1, [(Gc + 17, 1.0), (Gc + 18, 1.0)], LG + 2)   # ln mid-frequency energy   (M)
    add_log(1, [(Gc + 15, 1.0)], LG + 3, x0=0.0003, rho=1.2, n=46)  # ln pixel-noise energy (N)

    # ================= BLOCK 2: decision + ranking score =================
    # (a) decision: structure per unit brightness, E/T > 0.756  (ln(E/T) > -0.28)
    wA = 0.0002
    add_clip11(2, [(ch, c / wA) for ch, c in EDGE] + [(TSM, -0.756 / wA)], 0.0, Q, 3.0, 20.0)
    # (b) ranking inside each decision bin: composite
    #     S = 1.32 lnE - lnT - 0.22 lnM - 0.10 lnN + 0.292   (centred near its observed level)
    terms = [(LG + 1, 1.32), (LG + 0, -1.0), (LG + 2, -0.22), (LG + 3, -0.10)]
    bias = 0.292 - 0.30
    half = 3.0
    add_clip11(2, [(ch, c / half) for ch, c in terms], bias / half, Q, 2.0, 20.0)

    # blocks 3..11 stay all-zero => exact identity blocks

    # ---------------- head (balanced, symmetric) ----------------
    W['heads.quality.weight'][0, Q] = 0.5     # good
    W['heads.quality.weight'][1, Q] = -0.5    # bad

    out = {}
    for kname, v in W.items():
        out[kname] = np.nan_to_num(np.asarray(v, dtype=np.float32))
    return out
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `quality`: balanced accuracy 0.669 (chance 0.500), accuracy 0.669
AUROC of your `bad` probability: 0.770 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.775                          97
bad              0.562                          63
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      62            18
bad                       35            45
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import numpy as np
import math


def build_weights():
    D, NH, DH, FF, NL, GR, T, PS = 384, 6, 64, 1536, 12, 14, 16, 16
    W = {}
    W['pos_spatial'] = np.zeros((GR * GR, D), np.float32)
    W['pos_temporal'] = np.zeros((T, D), np.float32)
    W['patch_embed.weight'] = np.zeros((D, PS * PS), np.float32)
    W['patch_embed.bias'] = np.zeros(D, np.float32)
    for b in range(NL):
        p = 'blocks.%d.' % b
        for a in ('attn_temporal', 'attn_spatial'):
            W[p + a + '.qkv.weight'] = np.zeros((3 * D, D), np.float32)
            W[p + a + '.qkv.bias'] = np.zeros(3 * D, np.float32)
            W[p + a + '.proj.weight'] = np.zeros((D, D), np.float32)
            W[p + a + '.proj.bias'] = np.zeros(D, np.float32)
        W[p + 'fc1.weight'] = np.zeros((FF, D), np.float32)
        W[p + 'fc1.bias'] = np.zeros(FF, np.float32)
        W[p + 'fc2.weight'] = np.zeros((D, FF), np.float32)
        W[p + 'fc2.bias'] = np.zeros(D, np.float32)
    W['heads.quality.weight'] = np.zeros((2, D), np.float32)
    W['heads.quality.bias'] = np.zeros(2, np.float32)

    # ---------------- channel layout ----------------
    F = 0          # 17 raw patch features
    ONE, SEC = 20, 21
    ROW, COL, TIME = 30, 44, 58
    TM, NX = 80, 100            # temporal mean / next-frame of raw features
    FMALL, SMM, MIR, RM, CM, LM = 120, 121, 122, 123, 124, 125
    E = 140        # 27 local energies
    TE = 170       # temporal mean of energies
    TSM, TFM = 198, 199
    Gc = 200       # sector-pooled clip-level stats
    GA = 230
    LG = 320       # log-domain clip-level stats
    Q = 310
    NF, NE = 17, 27
    A = math.sqrt(120.0)   # A^2/8 = 15 logit gap

    # ---------------- patch filters ----------------
    yy, xx = np.meshgrid(np.arange(16), np.arange(16), indexing='ij')

    def diff(pos, neg):
        pos = pos.astype(np.float64)
        neg = neg.astype(np.float64)
        return pos / pos.sum() - neg / neg.sum()

    rr = np.sqrt((xx - 7.5) ** 2 + (yy - 7.5) ** 2)
    cen = (xx >= 4) & (xx < 12) & (yy >= 4) & (yy < 12)
    ring = (rr >= 3.5) & (rr < 6.5)
    sad = ((xx >= 8) == (yy >= 8))
    f = []
    f.append(np.full((16, 16), 1.0 / 256.0))                    # 0 mean
    f.append(diff(xx >= 8, xx < 8))                             # 1 gx
    f.append(diff(yy >= 8, yy < 8))                             # 2 gy
    f.append(diff(xx > yy, xx < yy))                            # 3 diag
    f.append(diff(xx + yy < 15, xx + yy > 15))                  # 4 anti-diag
    f.append(diff(cen, ~cen))                                   # 5 centre-surround
    f.append(diff((yy >= 4) & (yy < 12), (yy < 4) | (yy >= 12)))  # 6 horizontal bar
    f.append(diff((xx >= 4) & (xx < 12), (xx < 4) | (xx >= 12)))  # 7 vertical bar
    f.append(diff(ring, ~ring))                                 # 8 ring / arc
    f.append(diff(sad, ~sad))                                   # 9 saddle / corner
    f.append(((-1.0) ** (xx + yy)) / 16.0)                      # 10 checkerboard (noise)
    f.append(((-1.0) ** xx) / 16.0)                             # 11 period-2 columns
    f.append(((-1.0) ** yy) / 16.0)                             # 12 period-2 rows
    f.append(np.where((xx // 2) % 2 == 0, 1.0, -1.0) / 16.0)    # 13 period-4 x
    f.append(np.where((yy // 2) % 2 == 0, 1.0, -1.0) / 16.0)    # 14 period-4 y
    f.append(np.cos(2 * np.pi * (xx + 0.5) / 8.0) * math.sqrt(2.0) / 16.0)  # 15 period-8 x
    f.append(np.cos(2 * np.pi * (yy + 0.5) / 8.0) * math.sqrt(2.0) / 16.0)  # 16 period-8 y
    for i in range(NF):
        W['patch_embed.weight'][F + i, :] = f[i].reshape(-1).astype(np.float32)
    W['patch_embed.bias'][ONE] = 1.0

    # ---------------- positional codes ----------------
    for r in range(GR):
        for c in range(GR):
            pidx = r * GR + c
            cy, cx = r * 16 + 8.0, c * 16 + 8.0
            dx, dy = cx - 112.0, cy
            rad = math.hypot(dx, dy)
            ang = math.degrees(math.atan2(abs(dx), dy))
            if ang <= 47.0 and rad <= 222.0:
                W['pos_spatial'][pidx, SEC] = 1.0
            W['pos_spatial'][pidx, ROW + r] = 1.0
            W['pos_spatial'][pidx, COL + c] = 1.0
    for t in range(T):
        W['pos_temporal'][t, TIME + t] = 1.0

    # ---------------- helpers ----------------
    def setq(pre, h, i, ch, val):
        W[pre + '.qkv.weight'][h * DH + i, ch] += val

    def setk(pre, h, i, ch, val):
        W[pre + '.qkv.weight'][D + h * DH + i, ch] += val

    def route(pre, h, i, src, dst, gain=1.0):
        W[pre + '.qkv.weight'][2 * D + h * DH + i, src] += 1.0
        W[pre + '.proj.weight'][dst, h * DH + i] += gain

    cnt = [0] * NL

    def unit(b, terms, bias, outs, k):
        u = cnt[b]
        cnt[b] += 1
        assert u < FF
        for ch, c in terms:
            W['blocks.%d.fc1.weight' % b][u, ch] += k * c
        W['blocks.%d.fc1.bias' % b][u] += k * bias
        for ch, c in outs:
            W['blocks.%d.fc2.weight' % b][ch, u] += c / k

    def add_abs(b, terms, out, coef=1.0, k=200.0):
        unit(b, terms, 0.0, [(out, coef)], k)
        unit(b, [(ch, -c) for ch, c in terms], 0.0, [(out, coef)], k)

    def add_relu(b, terms, bias, out, coef=1.0, k=30.0):
        unit(b, terms, bias, [(out, coef)], k)

    def add_clip01(b, terms, bias, out, coef=1.0, k=30.0):
        unit(b, terms, bias, [(out, coef)], k)
        unit(b, terms, bias - 1.0, [(out, -coef)], k)

    def add_clip11(b, terms, bias, out, coef=1.0, k=20.0):
        unit(b, terms, bias + 1.0, [(out, coef)], k)
        unit(b, terms, bias - 1.0, [(out, -coef)], k)
        W['blocks.%d.fc2.bias' % b][out] += -coef

    def add_log(b, terms, out, x0=0.001, rho=1.2, n=39):
        # piecewise-linear ln(x) on [x0, x0*rho^n], clamped below at ln(x0)
        prev = 0.0
        for i in range(n):
            xi = x0 * (rho ** i)
            s = math.log(rho) / (xi * (rho - 1.0))
            unit(b, terms, -xi, [(out, s - prev)], 20.0 / xi)
            prev = s
        W['blocks.%d.fc2.bias' % b][out] += math.log(x0)

    def sector_head(pre, h, qi=0):
        setq(pre, h, qi, ONE, A)
        setk(pre, h, qi, SEC, A)

    # ================= BLOCK 0 =================
    pre = 'blocks.0.attn_temporal'
    for j in range(NF):
        route(pre, 0, j, F + j, TM + j)      # head 0: uniform -> temporal mean
        route(pre, 1, j, F + j, NX + j)      # head 1: next frame
    for t in range(T):
        tgt = t + 1 if t < T - 1 else T - 2
        setq(pre, 1, tgt, TIME + t, A)
        setk(pre, 1, t, TIME + t, A)

    pre = 'blocks.0.attn_spatial'
    route(pre, 0, 0, F, FMALL)               # head 0: uniform frame mean
    sector_head(pre, 1)                      # head 1: sector mean
    route(pre, 1, 0, F, SMM)
    for i in range(GR):                      # head 2: left-right mirrored patch
        setq(pre, 2, i, ROW + i, A)
        setk(pre, 2, i, ROW + i, A)
        setq(pre, 2, 14 + i, COL + (13 - i), A)
        setk(pre, 2, 14 + i, COL + i, A)
    route(pre, 2, 0, F, MIR)
    for i in range(GR):                      # head 3: same row within sector
        setq(pre, 3, i, ROW + i, A)
        setk(pre, 3, i, ROW + i, A)
    sector_head(pre, 3, 14)
    route(pre, 3, 0, F, RM)
    for i in range(GR):                      # head 4: same column within sector
        setq(pre, 4, i, COL + i, A)
        setk(pre, 4, i, COL + i, A)
    sector_head(pre, 4, 14)
    route(pre, 4, 0, F, CM)
    for i in range(GR):                      # head 5: 3x3 neighbourhood mean
        for d in (-1, 0, 1):
            if 0 <= i + d < GR:
                setq(pre, 5, i, ROW + i + d, A)
                setq(pre, 5, 14 + i, COL + i + d, A)
        setk(pre, 5, i, ROW + i, A)
        setk(pre, 5, 14 + i, COL + i, A)
    route(pre, 5, 0, F, LM)

    # MLP 0: local energies
    add_abs(0, [(F, 1), (SMM, -1)], E + 0)                 # contrast vs sector mean
    add_abs(0, [(F, 1), (LM, -1)], E + 1)                  # local (3x3) contrast
    add_abs(0, [(F, 1), (MIR, -1)], E + 2)                 # left-right asymmetry
    add_abs(0, [(RM, 1), (SMM, -1)], E + 3)                # depth profile
    add_abs(0, [(CM, 1), (SMM, -1)], E + 4)                # lateral profile
    add_abs(0, [(F, 1), (TM, -1)], E + 5, k=400.0)         # motion amplitude
    add_abs(0, [(F, 1), (NX, -1)], E + 6, k=400.0)         # frame-to-frame change
    add_abs(0, [(F + 1, 1)], E + 7)
    add_abs(0, [(F + 2, 1)], E + 8)
    add_abs(0, [(F + 3, 1)], E + 9)
    add_abs(0, [(F + 4, 1)], E + 10)
    add_abs(0, [(F + 5, 1)], E + 11)
    add_abs(0, [(F + 8, 1)], E + 12)
    add_abs(0, [(F + 6, 1)], E + 13)
    add_abs(0, [(F + 7, 1)], E + 13)
    add_abs(0, [(F + 9, 1)], E + 14)
    add_abs(0, [(F + 10, 1)], E + 15)                      # noise (checker)
    add_abs(0, [(F + 11, 1)], E + 16, 0.5)
    add_abs(0, [(F + 12, 1)], E + 16, 0.5)
    add_abs(0, [(F + 13, 1)], E + 17, 0.5)
    add_abs(0, [(F + 14, 1)], E + 17, 0.5)
    add_abs(0, [(F + 15, 1)], E + 18, 0.5)
    add_abs(0, [(F + 16, 1)], E + 18, 0.5)
    add_clip01(0, [(F, -1 / 0.08)], 0.18 / 0.08, E + 19)   # dark (cavity) indicator
    add_clip01(0, [(F, 1 / 0.10)], -0.22 / 0.10, E + 20)   # bright (wall) indicator
    add_clip01(0, [(F, 10.0)], -7.5, E + 21)               # saturation indicator
    add_abs(0, [(F + 1, 1), (TM + 1, -1)], E + 22, 0.5, k=400.0)
    add_abs(0, [(F + 2, 1), (TM + 2, -1)], E + 22, 0.5, k=400.0)
    add_abs(0, [(F + 10, 1), (NX + 10, -1)], E + 23)
    for j in (1, 2, 3, 4):
        add_abs(0, [(TM + j, 1)], E + 24, 0.5)             # persistent edges
    add_abs(0, [(TM + 11, 1)], E + 25, 0.5)
    add_abs(0, [(TM + 12, 1)], E + 25, 0.5)
    add_abs(0, [(TM + 10, 1)], E + 26)

    # ================= BLOCK 1: clip-level pooling + log-domain stats =================
    pre = 'blocks.1.attn_temporal'
    for j in range(NE):
        route(pre, 0, j, E + j, TE + j)
    route(pre, 0, 27, SMM, TSM)
    route(pre, 0, 28, FMALL, TFM)
    pre = 'blocks.1.attn_spatial'
    sector_head(pre, 1)
    for j in range(NE):
        route(pre, 1, j, TE + j, Gc + j)
    route(pre, 0, 0, TE + 19, GA)

    EDGE = [(Gc + 7, 0.5), (Gc + 8, 0.5), (Gc + 9, 0.5), (Gc + 10, 0.5)]
    add_log(1, [(TSM, 1.0)], LG + 0)                       # ln sector brightness      (T)
    add_log(1, EDGE, LG + 1)                               # ln coarse edge energy     (E)
    add_log(1, [(Gc + 17, 1.0), (Gc + 18, 1.0)], LG + 2)   # ln mid-frequency energy   (M)
    add_log(1, [(Gc + 15, 1.0)], LG + 3, x0=0.0003, rho=1.2, n=46)  # ln pixel-noise energy (N)

    # ================= BLOCK 2: decision + ranking score =================
    # (a) decision: structure per unit brightness, E/T > 0.756  (ln(E/T) > -0.28)
    wA = 0.0002
    add_clip11(2, [(ch, c / wA) for ch, c in EDGE] + [(TSM, -0.756 / wA)], 0.0, Q, 3.0, 20.0)
    # (b) ranking inside each decision bin: composite
    #     S = 1.32 lnE - lnT - 0.22 lnM - 0.10 lnN + 0.292   (centred near its observed level)
    terms = [(LG + 1, 1.32), (LG + 0, -1.0), (LG + 2, -0.22), (LG + 3, -0.10)]
    bias = 0.292 - 0.30
    half = 3.0
    add_clip11(2, [(ch, c / half) for ch, c in terms], bias / half, Q, 2.0, 20.0)

    # blocks 3..11 stay all-zero => exact identity blocks

    # ---------------- head (balanced, symmetric) ----------------
    W['heads.quality.weight'][0, Q] = 0.5     # good
    W['heads.quality.weight'][1, Q] = -0.5    # bad

    out = {}
    for kname, v in W.items():
        out[kname] = np.nan_to_num(np.asarray(v, dtype=np.float32))
    return out
```

</details>
