# Programming · loop_fixed_views · Claude Fable 5.2

|  |  |
|---|---|
| Experiment | loop_fixed_views |
| Arm / run | fable_20261126T050547Z_22efaa |
| Writer | Claude Fable 5.2 |
| Task | views |

## Test AUROC by round

The round marked * had the best validation AUROC.

| Test set | Round | AUROC |
|---|---|---|
| views_cardiobench | 0 | 0.63 |
| views_cardiobench | 1 | 0.66 |
| views_cardiobench | 2 | 0.71 |
| views_cardiobench | 3 | 0.70 |
| views_cardiobench | 4 * | 0.79 |
| views_cardiobench | 5 | 0.81 |
| views_private (5) | 0 | 0.65 |
| views_private (5) | 1 | 0.72 |
| views_private (5) | 2 | 0.68 |
| views_private (5) | 3 | 0.76 |
| views_private (5) | 4 * | 0.82 |
| views_private (5) | 5 | 0.82 |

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




<details><summary>Prompt (resent after an error, attempt 2)</summary>

Your code could not be run:

the reply has no ```python``` code block

Reply with the corrected complete code in a single ```python``` block.


</details>

#### Reply (resent after an error, attempt 2)

```python
import math
import numpy as np


def build_weights():
    D, NH, DH, FF, GR, T, NBLK = 384, 6, 64, 1536, 14, 16, 12
    f32 = np.float32

    # ---------------- residual-stream channel layout ----------------
    cur = [0]

    def alloc(n):
        s = cur[0]
        cur[0] += n
        return s

    NF, NR, NPF = 21, 18, 11
    RAW = alloc(NF)          # within-patch filter responses (per frame)
    CONST = alloc(1)         # constant 1
    RLOG = alloc(NR)         # log region masks (keys for region-pooling attention)
    SPOS = alloc(28)         # 2D sinusoidal position code (neighbour attention)
    TPOS = alloc(8)          # temporal sinusoidal code
    XY = alloc(5)            # dx, dy, dx^2, dy^2, dxdy (values for moment attention)
    BBAR = alloc(1)          # temporal mean brightness
    BNX = alloc(1)           # next-frame brightness
    FBAR = alloc(4)          # temporal mean of 4 edge filters
    NB = alloc(4)            # neighbour-patch brightness (right, down, down-right, down-left)
    NLC = alloc(10)          # rectified per-frame features
    TM = alloc(10)           # temporal means of rectified features
    POOL = alloc(NR * NPF)   # region-pooled features
    CONT = alloc(10)         # content-attention moments (cavity, motion)
    EV1 = alloc(16)          # level-1 evidence
    EV2 = alloc(5)           # level-2 (conjunction) evidence
    assert cur[0] <= D

    W = {}
    W["pos_spatial"] = np.zeros((GR * GR, D), f32)
    W["pos_temporal"] = np.zeros((T, D), f32)
    W["patch_embed.weight"] = np.zeros((D, 256), f32)
    W["patch_embed.bias"] = np.zeros((D,), f32)
    for b in range(NBLK):
        p = "blocks.%d." % b
        for a in ("attn_temporal", "attn_spatial"):
            W[p + a + ".qkv.weight"] = np.zeros((3 * D, D), f32)
            W[p + a + ".qkv.bias"] = np.zeros((3 * D,), f32)
            W[p + a + ".proj.weight"] = np.zeros((D, D), f32)
            W[p + a + ".proj.bias"] = np.zeros((D,), f32)
        W[p + "fc1.weight"] = np.zeros((FF, D), f32)
        W[p + "fc1.bias"] = np.zeros((FF,), f32)
        W[p + "fc2.weight"] = np.zeros((D, FF), f32)
        W[p + "fc2.bias"] = np.zeros((D,), f32)

    def qr(h, d):
        return h * DH + d

    def kr(h, d):
        return D + h * DH + d

    def vr(h, d):
        return 2 * D + h * DH + d

    # ---------------- patch embedding: diverse within-patch filters ----------------
    u, v = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    y = u - 7.5
    x = v - 7.5

    def zn(f):
        f = np.asarray(f, dtype=np.float64)
        f = f - f.mean()
        return f / (np.abs(f).sum() / 2.0)

    def band(cond):
        return zn(np.where(cond, 1.0, -1.0))

    rr = np.sqrt(x ** 2 + y ** 2)
    filt = [
        np.ones((16, 16)) / 256.0,                       # 0 mean brightness
        zn(np.sign(x)), zn(np.sign(y)),                  # 1,2 odd edges (vertical / horizontal walls)
        zn(np.sign(x + y)), zn(np.sign(x - y)),          # 3,4 odd edges ("/" and "\" walls)
        band(np.abs(x) < 4), band(np.abs(y) < 4),        # 5,6 ridges (vertical / horizontal)
        band(np.abs(x + y) < 5.66), band(np.abs(x - y) < 5.66),  # 7,8 diagonal ridges
        band((np.abs(x) < 4) & (np.abs(y) < 4)),         # 9 centre-surround
        zn(np.cos(np.pi * x / 4)), zn(np.sin(np.pi * x / 4)),    # 10,11 fine x Gabors
        zn(np.cos(np.pi * y / 4)), zn(np.sin(np.pi * y / 4)),    # 12,13 fine y Gabors
        zn((-1.0) ** ((u // 2) + (v // 2))),             # 14 speckle (2px)
        zn((-1.0) ** ((u // 4) + (v // 4))),             # 15 speckle (4px)
        band((rr >= 3.5) & (rr <= 6.5)),                 # 16 ring
    ]
    for (y0, x0) in ((14.0, 0.0), (-14.0, 0.0), (0.0, 14.0), (0.0, -14.0)):  # 17-20 arcs
        dd = np.sqrt((y - y0) ** 2 + (x - x0) ** 2)
        filt.append(band(np.abs(dd - 14.0) < 2.5))
    assert len(filt) == NF
    for k, f in enumerate(filt):
        W["patch_embed.weight"][RAW + k, :] = f.reshape(-1).astype(f32)
    W["patch_embed.bias"][CONST] = 1.0

    # ---------------- positional encodings ----------------
    ii, jj = np.meshgrid(np.arange(GR), np.arange(GR), indexing="ij")
    yc = ii + 0.5
    xc = jj + 0.5
    dx = xc - 7.0
    dy = yc - 7.0
    ang = np.degrees(np.arctan2(np.abs(dx), yc))
    rad = np.sqrt(dx ** 2 + yc ** 2)
    sect = np.clip((52.0 - ang) / 10.0, 0, 1) * np.clip((14.8 - rad) / 1.5, 0, 1)
    rc = np.sqrt(dx ** 2 + dy ** 2)
    ring = (rc >= 2.2) & (rc <= 5.0)

    def box(r0, r1, c0, c1):
        return (ii >= r0) & (ii <= r1) & (jj >= c0) & (jj <= c1)

    regs = [
        np.ones((GR, GR), bool),                                   # 0 SECT
        box(2, 8, 6, 7),                                           # 1 centre strip upper (septum)
        box(2, 8, 3, 5),                                           # 2 left para
        box(2, 8, 8, 10),                                          # 3 right para
        rc <= 1.6,                                                 # 4 centre disc
        ring & (dx < 0) & (np.abs(dy) <= 0.7 * np.abs(dx)),        # 5 ring left
        ring & (dx > 0) & (np.abs(dy) <= 0.7 * np.abs(dx)),        # 6 ring right
        box(2, 10, 4, 9),                                          # 7 central block
        box(1, 6, 2, 5),                                           # 8 upper-left
        box(1, 6, 8, 11),                                          # 9 upper-right
        box(7, 12, 1, 5),                                          # 10 lower-left
        box(7, 12, 8, 12),                                         # 11 lower-right
        box(9, 13, 6, 7),                                          # 12 centre strip lower
        box(0, 3, 0, 13),                                          # 13 top band
        box(10, 13, 0, 13),                                        # 14 bottom band
        rc > 5.3,                                                  # 15 outer
        ring & (dy < 0) & (np.abs(dx) <= 0.7 * np.abs(dy)),        # 16 ring top
        ring & (dy > 0) & (np.abs(dx) <= 0.7 * np.abs(dy)),        # 17 ring bottom
    ]
    assert len(regs) == NR
    for r, m in enumerate(regs):
        w = m.astype(np.float64) * sect
        W["pos_spatial"][:, RLOG + r] = np.log(np.maximum(w, 1e-6)).reshape(-1).astype(f32)
    for m in range(1, 8):
        om = 2 * math.pi * m / 28.0
        W["pos_spatial"][:, SPOS + 2 * (m - 1)] = np.cos(om * ii).reshape(-1)
        W["pos_spatial"][:, SPOS + 2 * (m - 1) + 1] = np.sin(om * ii).reshape(-1)
        W["pos_spatial"][:, SPOS + 14 + 2 * (m - 1)] = np.cos(om * jj).reshape(-1)
        W["pos_spatial"][:, SPOS + 14 + 2 * (m - 1) + 1] = np.sin(om * jj).reshape(-1)
    dxn = dx / 7.0
    dyn = dy / 7.0
    for k, a in enumerate((dxn, dyn, dxn ** 2, dyn ** 2, dxn * dyn)):
        W["pos_spatial"][:, XY + k] = a.reshape(-1).astype(f32)
    elong_base = float((sect * (dxn ** 2 - dyn ** 2)).sum() / sect.sum())
    tt = np.arange(T)
    for k in range(1, 5):
        om = 2 * math.pi * k / 16.0
        W["pos_temporal"][:, TPOS + 2 * (k - 1)] = np.cos(om * tt)
        W["pos_temporal"][:, TPOS + 2 * (k - 1) + 1] = np.sin(om * tt)

    # ---------------- block 0: temporal mean / next frame, neighbours, rectification ----------------
    tq = W["blocks.0.attn_temporal.qkv.weight"]
    tp = W["blocks.0.attn_temporal.proj.weight"]
    # head 0: uniform attention -> temporal mean
    tq[vr(0, 0), RAW + 0] = 1.0
    tp[BBAR, 0 * DH + 0] = 1.0
    for n, fk in enumerate((1, 2, 5, 6)):
        tq[vr(0, 1 + n), RAW + fk] = 1.0
        tp[FBAR + n, 0 * DH + 1 + n] = 1.0
    # head 1: attend to next frame (rotated sinusoidal query)
    for k in range(1, 5):
        om = 2 * math.pi * k / 16.0
        cch = TPOS + 2 * (k - 1)
        sch = cch + 1
        dc = 2 * (k - 1)
        ds = dc + 1
        g = 24.0
        tq[qr(1, dc), cch] = g * math.cos(om)
        tq[qr(1, dc), sch] = -g * math.sin(om)
        tq[qr(1, ds), sch] = g * math.cos(om)
        tq[qr(1, ds), cch] = g * math.sin(om)
        tq[kr(1, dc), cch] = 1.0
        tq[kr(1, ds), sch] = 1.0
    tq[vr(1, 0), RAW + 0] = 1.0
    tp[BNX, 1 * DH + 0] = 1.0

    sq = W["blocks.0.attn_spatial.qkv.weight"]
    sp = W["blocks.0.attn_spatial.proj.weight"]
    offsets = [(0, 1), (1, 0), (1, 1), (1, -1)]
    for h, (di, dj) in enumerate(offsets):
        for m in range(1, 8):
            om = 2 * math.pi * m / 28.0
            for axis, sh in ((0, di), (1, dj)):
                cch = SPOS + 14 * axis + 2 * (m - 1)
                sch = cch + 1
                dc = 14 * axis + 2 * (m - 1)
                ds = dc + 1
                a = om * sh
                g = 24.0
                sq[qr(h, dc), cch] = g * math.cos(a)
                sq[qr(h, dc), sch] = -g * math.sin(a)
                sq[qr(h, ds), sch] = g * math.cos(a)
                sq[qr(h, ds), cch] = g * math.sin(a)
                sq[kr(h, dc), cch] = 1.0
                sq[kr(h, ds), sch] = 1.0
        sq[vr(h, 0), RAW + 0] = 1.0
        sp[NB + h, h * DH + 0] = 1.0

    fc1 = W["blocks.0.fc1.weight"]
    b1 = W["blocks.0.fc1.bias"]
    fc2 = W["blocks.0.fc2.weight"]
    hid = [0]
    GA = 40.0

    def add_abs(F1, F2, in_terms, out_ch, coef, G):
        for sgn in (1.0, -1.0):
            hh = hid[0]
            for ch, cf in in_terms:
                F1[hh, ch] += sgn * G * cf
            F2[out_ch, hh] += coef / G
            hid[0] += 1

    EVc, EHc, D1c, D2c, TEXc, DBc, CUc, WAc, MOc, MFc = [NLC + n for n in range(10)]
    B0 = RAW + 0
    for fk, cf in ((1, 1.0), (5, 1.0), (10, 0.5), (11, 0.5)):
        add_abs(fc1, fc2, [(RAW + fk, 1.0)], EVc, cf, GA)
    add_abs(fc1, fc2, [(NB + 0, 1.0), (B0, -1.0)], EVc, 0.7, GA)
    for fk, cf in ((2, 1.0), (6, 1.0), (12, 0.5), (13, 0.5)):
        add_abs(fc1, fc2, [(RAW + fk, 1.0)], EHc, cf, GA)
    add_abs(fc1, fc2, [(NB + 1, 1.0), (B0, -1.0)], EHc, 0.7, GA)
    for fk in (3, 7):
        add_abs(fc1, fc2, [(RAW + fk, 1.0)], D1c, 1.0, GA)
    add_abs(fc1, fc2, [(NB + 2, 1.0), (B0, -1.0)], D1c, 0.7, GA)
    for fk in (4, 8):
        add_abs(fc1, fc2, [(RAW + fk, 1.0)], D2c, 1.0, GA)
    add_abs(fc1, fc2, [(NB + 3, 1.0), (B0, -1.0)], D2c, 0.7, GA)
    for fk in (14, 15):
        add_abs(fc1, fc2, [(RAW + fk, 1.0)], TEXc, 1.0, GA)
    add_abs(fc1, fc2, [(RAW + 16, 1.0)], CUc, 1.0, GA)
    for fk in (17, 18, 19, 20):
        add_abs(fc1, fc2, [(RAW + fk, 1.0)], CUc, 0.5, GA)
    add_abs(fc1, fc2, [(B0, 1.0), (BBAR, -1.0)], MOc, 1.0, GA)
    for n, fk in enumerate((1, 2, 5, 6)):
        add_abs(fc1, fc2, [(RAW + fk, 1.0), (FBAR + n, -1.0)], MOc, 0.5, GA)
    add_abs(fc1, fc2, [(B0, 1.0), (BNX, -1.0)], MFc, 1.0, GA)
    # dark blob: relu(-centre_surround)
    hh = hid[0]
    fc1[hh, RAW + 9] = -GA
    fc2[DBc, hh] = 1.0 / GA
    hid[0] += 1
    # wall indicator: clip((B-0.15)/0.2, 0, 1)
    for thr, sgn in ((0.15, 1.0), (0.35, -1.0)):
        hh = hid[0]
        fc1[hh, B0] = GA
        b1[hh] = -GA * thr
        fc2[WAc, hh] = sgn / (GA * 0.2)
        hid[0] += 1

    # ---------------- block 1 temporal: temporal mean of rectified features ----------------
    tq = W["blocks.1.attn_temporal.qkv.weight"]
    tp = W["blocks.1.attn_temporal.proj.weight"]
    for n in range(10):
        tq[vr(0, n), NLC + n] = 1.0
        tp[TM + n, n] = 1.0

    # ---------------- blocks 1-3 spatial: anatomical region pooling ----------------
    for b in (1, 2, 3):
        sq = W["blocks.%d.attn_spatial.qkv.weight" % b]
        sp = W["blocks.%d.attn_spatial.proj.weight" % b]
        for h in range(NH):
            r = (b - 1) * NH + h
            sq[qr(h, 0), CONST] = 8.0
            sq[kr(h, 0), RLOG + r] = 1.0
            sq[vr(h, 0), BBAR] = 1.0
            sp[POOL + r * NPF + 0, h * DH + 0] = 1.0
            for n in range(10):
                sq[vr(h, 1 + n), TM + n] = 1.0
                sp[POOL + r * NPF + 1 + n, h * DH + 1 + n] = 1.0

    # ---------------- block 4 spatial: content-based attention (cavity / motion moments) ----------------
    sq = W["blocks.4.attn_spatial.qkv.weight"]
    sp = W["blocks.4.attn_spatial.proj.weight"]
    for h, (ch, gain) in enumerate(((TM + 7, -4.0), (TM + 8, 25.0))):
        sq[qr(h, 0), CONST] = 8.0
        sq[kr(h, 0), RLOG + 0] = 1.0
        sq[kr(h, 0), ch] = gain
        for m in range(5):
            sq[vr(h, m), XY + m] = 1.0
            sp[CONT + h * 5 + m, h * DH + m] = 1.0

    # ---------------- block 5 MLP: level-1 evidence from region contrasts ----------------
    def Pc(r, f):
        return POOL + r * NPF + f

    fB, fEV, fEH, fD1, fD2, fTEX, fDB, fCU, fWA, fMO, fMF = range(11)

    def delta(r1, r2, s=1.0):
        return [(Pc(r1, fB), s / 0.08), (Pc(r2, fB), -s / 0.08),
                (Pc(r1, fWA), s / 0.3), (Pc(r2, fWA), -s / 0.3)]

    fc1 = W["blocks.5.fc1.weight"]
    b1 = W["blocks.5.fc1.bias"]
    fc2 = W["blocks.5.fc2.weight"]
    b2 = W["blocks.5.fc2.bias"]
    hid = [0]
    GS = 6.0

    def add_sat(e, terms, bias=0.0):
        for off, sgn in ((1.0, 1.0), (-1.0, -1.0)):
            hh = hid[0]
            for ch, cf in terms:
                fc1[hh, ch] += GS * cf
            b1[hh] = GS * (bias + off)
            fc2[EV1 + e, hh] = sgn / GS
            hid[0] += 1
        b2[EV1 + e] += -1.0

    def add_absclip(e, terms):
        for sg, off, osg in ((1.0, 0.0, 1.0), (1.0, -1.0, -1.0), (-1.0, 0.0, 1.0), (-1.0, -1.0, -1.0)):
            hh = hid[0]
            for ch, cf in terms:
                fc1[hh, ch] += GS * sg * cf
            b1[hh] = GS * off
            fc2[EV1 + e, hh] = osg / GS
            hid[0] += 1

    tE = 0.05
    add_sat(0, delta(1, 2, 0.3) + delta(1, 3, 0.3))                      # central septum
    add_sat(1, delta(5, 4, 0.6))                                         # ring left vs disc
    add_sat(2, delta(6, 4, 0.6))                                         # ring right vs disc
    add_sat(3, delta(16, 4, 0.6))                                        # ring top vs disc
    add_sat(4, delta(17, 4, 0.6))                                        # ring bottom vs disc
    add_sat(5, [(Pc(7, fEH), 1 / tE), (Pc(7, fEV), -1 / tE),
                (Pc(8, fD2), 0.5 / tE), (Pc(8, fD1), -0.5 / tE),
                (Pc(9, fD1), 0.5 / tE), (Pc(9, fD2), -0.5 / tE)])        # horizontal layers vs apical-radial
    add_sat(6, [(Pc(10, fD2), 1 / tE), (Pc(10, fD1), -1 / tE),
                (Pc(11, fD1), 1 / tE), (Pc(11, fD2), -1 / tE)])          # lower ring closure
    add_absclip(7, delta(2, 3, 0.6))                                     # L-R asymmetry (upper)
    add_absclip(8, delta(10, 11, 0.6))                                   # L-R asymmetry (lower)
    add_sat(9, [(Pc(4, fMO), 1 / 0.02), (Pc(0, fMO), -1 / 0.02)])        # central motion
    add_absclip(10, [(Pc(10, fMO), 1 / 0.02), (Pc(11, fMO), -1 / 0.02),
                     (Pc(10, fMF), 0.5 / 0.02), (Pc(11, fMF), -0.5 / 0.02)])  # motion asymmetry
    add_sat(11, delta(12, 0, 0.6))                                       # lower-centre brightness
    add_sat(12, delta(15, 0, 0.6))                                       # outer fill
    add_sat(13, [(CONT + 2, 1 / 0.08), (CONT + 3, -1 / 0.08)], bias=-elong_base / 0.08)  # cavity elongation
    add_sat(14, [(Pc(5, fCU), 0.25 / 0.03), (Pc(6, fCU), 0.25 / 0.03),
                 (Pc(16, fCU), 0.25 / 0.03), (Pc(17, fCU), 0.25 / 0.03),
                 (Pc(0, fCU), -1 / 0.03)])                               # curvature on ring
    add_absclip(15, [(CONT + 5, 1 / 0.2)])                               # motion-centroid lateral offset

    # ---------------- block 6 MLP: level-2 conjunctions ----------------
    fc1 = W["blocks.6.fc1.weight"]
    b1 = W["blocks.6.fc1.bias"]
    fc2 = W["blocks.6.fc2.weight"]
    conj = [
        ([(1, 0.5), (2, 0.5), (3, 0.5), (4, 0.5)], -1.0),                       # closed ring (PSAX)
        ([(5, 1.0), (3, 0.5), (4, 0.5), (1, -0.5), (2, -0.5)], -0.5),           # horizontal layers (PLAX)
        ([(0, 1.0), (5, -1.0)], -0.5),                                          # septum & vertical (A4C)
        ([(0, -1.0), (5, -0.5), (7, -0.5), (8, -0.5)], -0.2),                   # central cavity & symmetric (A2C)
        ([(0, -1.0), (5, -0.5), (7, 0.5), (8, 0.5)], -1.0),                     # central cavity & asymmetric (A3C)
    ]
    for n, (terms, bias) in enumerate(conj):
        for e, cf in terms:
            fc1[n, EV1 + e] = GS * cf
        b1[n] = GS * bias
        fc2[EV2 + n, n] = 1.0 / GS

    # ---------------- classification head (balanced / calibrated) ----------------
    # columns: A2C, A3C, A4C, PSAX, PLAX
    tab = [
        [-1.0, -0.8, 2.0, -0.2, 0.0],     # e0 septum
        [0.5, 0.4, -0.7, 0.4, -0.6],      # e1 ring L
        [0.5, 0.4, -0.7, 0.4, -0.6],      # e2 ring R
        [-0.5, -0.4, -0.1, 0.5, 0.5],     # e3 ring T
        [-0.5, -0.4, -0.1, 0.5, 0.5],     # e4 ring B
        [-0.7, -0.6, -0.7, 0.0, 2.0],     # e5 horizontal orientation
        [-0.3, -0.3, -0.4, 1.2, -0.2],    # e6 lower ring closure
        [-0.5, 0.6, -0.3, -0.1, 0.3],     # e7 asym upper
        [-0.5, 0.6, -0.3, -0.1, 0.3],     # e8 asym lower
        [0.2, 0.0, -0.4, 0.4, -0.2],      # e9 central motion
        [-0.2, 0.3, -0.2, -0.1, 0.2],     # e10 motion asym
        [-0.4, -0.3, -0.2, 0.4, 0.5],     # e11 lower-centre bright
        [0.1, 0.1, 0.1, -0.4, 0.1],       # e12 outer fill
        [-0.4, -0.3, 0.0, 0.0, 0.7],      # e13 cavity elongation (horizontal +)
        [-0.1, -0.1, -0.1, 0.4, -0.1],    # e14 curvature
        [-0.2, 0.3, -0.1, -0.1, 0.1],     # e15 motion centroid offset
        [-0.3, -0.3, -0.3, 1.5, -0.6],    # ring_and
        [-0.25, -0.25, -0.25, -0.25, 1.0],  # horiz_and
        [-0.2, -0.2, 0.8, -0.2, -0.2],    # sept_and
        [1.0, -0.2, -0.3, -0.25, -0.25],  # apc_sym
        [-0.2, 1.0, -0.3, -0.25, -0.25],  # apc_asym
    ]
    M = np.array(tab, dtype=np.float64).T          # (5, 21)
    M = M - M.mean(axis=0, keepdims=True)          # every feature is zero-sum over classes
    norms = np.sqrt((M ** 2).sum(axis=1, keepdims=True))
    M = M * (norms.mean() / norms)                 # equal row norms -> comparable logit scales
    M = M - M.mean(axis=0, keepdims=True)
    M = 2.0 * M
    base = np.zeros(21)
    base[7] = 0.35
    base[8] = 0.35
    base[10] = 0.3
    base[15] = 0.3
    hb = -M @ base
    hb = hb - hb.mean()
    hw = np.zeros((5, D), dtype=np.float64)
    hw[:, EV1:EV1 + 16] = M[:, :16]
    hw[:, EV2:EV2 + 5] = M[:, 16:]
    W["heads.views.weight"] = hw.astype(f32)
    W["heads.views.bias"] = hb.astype(f32)

    out = {}
    for k_, a in W.items():
        a = np.nan_to_num(np.asarray(a, dtype=f32))
        out[k_] = np.ascontiguousarray(a)
    return out
```

The code above defines `build_weights()` and returns every required key at the required shape as finite float32. I could not execute it here, so it is untested, and all thresholds and class weights come from anatomical priors rather than data.

- **Patch embedding:** 21 within-patch filters — mean, odd/even edge and ridge filters at 0°/90°/±45°, centre-surround, fine Gabors, two speckle checkerboards, a ring and four arcs — plus a constant channel.
- **Block 0:** temporal attention gives the per-patch temporal mean and the next-frame value. Spatial attention fetches four neighbouring patches for patch-scale gradients. The MLP rectifies everything into orientation energies, texture, a wall indicator and two motion amplitudes (`|x − mean_t|` and frame-to-frame).
- **Blocks 1–3:** block 1's temporal attention averages the rectified features over the clip. Spatial attention in blocks 1–3 then pools 11 features over 18 anatomical regions, using log-masks stored in `pos_spatial` as keys. Regions include the central strip, left/right para-septal areas, the centre disc and four ring segments, quadrants, and top/bottom/outer bands.
- **Block 4:** content-based spatial attention (dark-cavity-weighted and motion-weighted) computes position moments.
- **Blocks 5–6:** MLPs turn region contrasts into saturated evidence, then into conjunctions.
  - Evidence: central septum, ring-vs-disc brightness on four sides, horizontal-versus-radial wall orientation, lower ring closure, left-right asymmetry, and motion location.
  - Conjunctions: closed ring for PSAX, horizontal layers for PLAX, septum-and-vertical for A4C, and central cavity with symmetric or asymmetric surroundings for A2C or A3C.
- **Blocks 7–11:** left at zero, so they act as identity.
- **Head:** each evidence column is zero-sum across the five classes, row norms are equalised, and biases cancel the expected baseline of the asymmetry features, so no class wins by default.


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.350 (chance 0.200), accuracy 0.350
class            recall    clips you assigned to it
A2C               0.000                           1
A3C               0.067                          10
A4C               0.717                         154
PSAX Mitral       0.250                          63
PLAX Standard     0.717                          72
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                         0             3            47             8             2
A3C                         1             4            38            14             3
A4C                         0             0            43            17             0
PSAX Mitral                 0             1            20            15            24
PLAX Standard               0             2             6             9            43
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import math
import numpy as np


def build_weights():
    D, NH, DH, FF, GR, T, NBLK = 384, 6, 64, 1536, 14, 16, 12
    f32 = np.float32

    # ---------------- residual-stream channel layout ----------------
    cur = [0]

    def alloc(n):
        s = cur[0]
        cur[0] += n
        return s

    NF, NR, NPF = 21, 18, 11
    RAW = alloc(NF)          # within-patch filter responses (per frame)
    CONST = alloc(1)         # constant 1
    RLOG = alloc(NR)         # log region masks (keys for region-pooling attention)
    SPOS = alloc(28)         # 2D sinusoidal position code (neighbour attention)
    TPOS = alloc(8)          # temporal sinusoidal code
    XY = alloc(5)            # dx, dy, dx^2, dy^2, dxdy (values for moment attention)
    BBAR = alloc(1)          # temporal mean brightness
    BNX = alloc(1)           # next-frame brightness
    FBAR = alloc(4)          # temporal mean of 4 edge filters
    NB = alloc(4)            # neighbour-patch brightness (right, down, down-right, down-left)
    NLC = alloc(10)          # rectified per-frame features
    TM = alloc(10)           # temporal means of rectified features
    POOL = alloc(NR * NPF)   # region-pooled features
    CONT = alloc(10)         # content-attention moments (cavity, motion)
    EV1 = alloc(16)          # level-1 evidence
    EV2 = alloc(5)           # level-2 (conjunction) evidence
    assert cur[0] <= D

    W = {}
    W["pos_spatial"] = np.zeros((GR * GR, D), f32)
    W["pos_temporal"] = np.zeros((T, D), f32)
    W["patch_embed.weight"] = np.zeros((D, 256), f32)
    W["patch_embed.bias"] = np.zeros((D,), f32)
    for b in range(NBLK):
        p = "blocks.%d." % b
        for a in ("attn_temporal", "attn_spatial"):
            W[p + a + ".qkv.weight"] = np.zeros((3 * D, D), f32)
            W[p + a + ".qkv.bias"] = np.zeros((3 * D,), f32)
            W[p + a + ".proj.weight"] = np.zeros((D, D), f32)
            W[p + a + ".proj.bias"] = np.zeros((D,), f32)
        W[p + "fc1.weight"] = np.zeros((FF, D), f32)
        W[p + "fc1.bias"] = np.zeros((FF,), f32)
        W[p + "fc2.weight"] = np.zeros((D, FF), f32)
        W[p + "fc2.bias"] = np.zeros((D,), f32)

    def qr(h, d):
        return h * DH + d

    def kr(h, d):
        return D + h * DH + d

    def vr(h, d):
        return 2 * D + h * DH + d

    # ---------------- patch embedding: diverse within-patch filters ----------------
    u, v = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    y = u - 7.5
    x = v - 7.5

    def zn(f):
        f = np.asarray(f, dtype=np.float64)
        f = f - f.mean()
        return f / (np.abs(f).sum() / 2.0)

    def band(cond):
        return zn(np.where(cond, 1.0, -1.0))

    rr = np.sqrt(x ** 2 + y ** 2)
    filt = [
        np.ones((16, 16)) / 256.0,                       # 0 mean brightness
        zn(np.sign(x)), zn(np.sign(y)),                  # 1,2 odd edges (vertical / horizontal walls)
        zn(np.sign(x + y)), zn(np.sign(x - y)),          # 3,4 odd edges ("/" and "\" walls)
        band(np.abs(x) < 4), band(np.abs(y) < 4),        # 5,6 ridges (vertical / horizontal)
        band(np.abs(x + y) < 5.66), band(np.abs(x - y) < 5.66),  # 7,8 diagonal ridges
        band((np.abs(x) < 4) & (np.abs(y) < 4)),         # 9 centre-surround
        zn(np.cos(np.pi * x / 4)), zn(np.sin(np.pi * x / 4)),    # 10,11 fine x Gabors
        zn(np.cos(np.pi * y / 4)), zn(np.sin(np.pi * y / 4)),    # 12,13 fine y Gabors
        zn((-1.0) ** ((u // 2) + (v // 2))),             # 14 speckle (2px)
        zn((-1.0) ** ((u // 4) + (v // 4))),             # 15 speckle (4px)
        band((rr >= 3.5) & (rr <= 6.5)),                 # 16 ring
    ]
    for (y0, x0) in ((14.0, 0.0), (-14.0, 0.0), (0.0, 14.0), (0.0, -14.0)):  # 17-20 arcs
        dd = np.sqrt((y - y0) ** 2 + (x - x0) ** 2)
        filt.append(band(np.abs(dd - 14.0) < 2.5))
    assert len(filt) == NF
    for k, f in enumerate(filt):
        W["patch_embed.weight"][RAW + k, :] = f.reshape(-1).astype(f32)
    W["patch_embed.bias"][CONST] = 1.0

    # ---------------- positional encodings ----------------
    ii, jj = np.meshgrid(np.arange(GR), np.arange(GR), indexing="ij")
    yc = ii + 0.5
    xc = jj + 0.5
    dx = xc - 7.0
    dy = yc - 7.0
    ang = np.degrees(np.arctan2(np.abs(dx), yc))
    rad = np.sqrt(dx ** 2 + yc ** 2)
    sect = np.clip((52.0 - ang) / 10.0, 0, 1) * np.clip((14.8 - rad) / 1.5, 0, 1)
    rc = np.sqrt(dx ** 2 + dy ** 2)
    ring = (rc >= 2.2) & (rc <= 5.0)

    def box(r0, r1, c0, c1):
        return (ii >= r0) & (ii <= r1) & (jj >= c0) & (jj <= c1)

    regs = [
        np.ones((GR, GR), bool),                                   # 0 SECT
        box(2, 8, 6, 7),                                           # 1 centre strip upper (septum)
        box(2, 8, 3, 5),                                           # 2 left para
        box(2, 8, 8, 10),                                          # 3 right para
        rc <= 1.6,                                                 # 4 centre disc
        ring & (dx < 0) & (np.abs(dy) <= 0.7 * np.abs(dx)),        # 5 ring left
        ring & (dx > 0) & (np.abs(dy) <= 0.7 * np.abs(dx)),        # 6 ring right
        box(2, 10, 4, 9),                                          # 7 central block
        box(1, 6, 2, 5),                                           # 8 upper-left
        box(1, 6, 8, 11),                                          # 9 upper-right
        box(7, 12, 1, 5),                                          # 10 lower-left
        box(7, 12, 8, 12),                                         # 11 lower-right
        box(9, 13, 6, 7),                                          # 12 centre strip lower
        box(0, 3, 0, 13),                                          # 13 top band
        box(10, 13, 0, 13),                                        # 14 bottom band
        rc > 5.3,                                                  # 15 outer
        ring & (dy < 0) & (np.abs(dx) <= 0.7 * np.abs(dy)),        # 16 ring top
        ring & (dy > 0) & (np.abs(dx) <= 0.7 * np.abs(dy)),        # 17 ring bottom
    ]
    assert len(regs) == NR
    for r, m in enumerate(regs):
        w = m.astype(np.float64) * sect
        W["pos_spatial"][:, RLOG + r] = np.log(np.maximum(w, 1e-6)).reshape(-1).astype(f32)
    for m in range(1, 8):
        om = 2 * math.pi * m / 28.0
        W["pos_spatial"][:, SPOS + 2 * (m - 1)] = np.cos(om * ii).reshape(-1)
        W["pos_spatial"][:, SPOS + 2 * (m - 1) + 1] = np.sin(om * ii).reshape(-1)
        W["pos_spatial"][:, SPOS + 14 + 2 * (m - 1)] = np.cos(om * jj).reshape(-1)
        W["pos_spatial"][:, SPOS + 14 + 2 * (m - 1) + 1] = np.sin(om * jj).reshape(-1)
    dxn = dx / 7.0
    dyn = dy / 7.0
    for k, a in enumerate((dxn, dyn, dxn ** 2, dyn ** 2, dxn * dyn)):
        W["pos_spatial"][:, XY + k] = a.reshape(-1).astype(f32)
    elong_base = float((sect * (dxn ** 2 - dyn ** 2)).sum() / sect.sum())
    tt = np.arange(T)
    for k in range(1, 5):
        om = 2 * math.pi * k / 16.0
        W["pos_temporal"][:, TPOS + 2 * (k - 1)] = np.cos(om * tt)
        W["pos_temporal"][:, TPOS + 2 * (k - 1) + 1] = np.sin(om * tt)

    # ---------------- block 0: temporal mean / next frame, neighbours, rectification ----------------
    tq = W["blocks.0.attn_temporal.qkv.weight"]
    tp = W["blocks.0.attn_temporal.proj.weight"]
    # head 0: uniform attention -> temporal mean
    tq[vr(0, 0), RAW + 0] = 1.0
    tp[BBAR, 0 * DH + 0] = 1.0
    for n, fk in enumerate((1, 2, 5, 6)):
        tq[vr(0, 1 + n), RAW + fk] = 1.0
        tp[FBAR + n, 0 * DH + 1 + n] = 1.0
    # head 1: attend to next frame (rotated sinusoidal query)
    for k in range(1, 5):
        om = 2 * math.pi * k / 16.0
        cch = TPOS + 2 * (k - 1)
        sch = cch + 1
        dc = 2 * (k - 1)
        ds = dc + 1
        g = 24.0
        tq[qr(1, dc), cch] = g * math.cos(om)
        tq[qr(1, dc), sch] = -g * math.sin(om)
        tq[qr(1, ds), sch] = g * math.cos(om)
        tq[qr(1, ds), cch] = g * math.sin(om)
        tq[kr(1, dc), cch] = 1.0
        tq[kr(1, ds), sch] = 1.0
    tq[vr(1, 0), RAW + 0] = 1.0
    tp[BNX, 1 * DH + 0] = 1.0

    sq = W["blocks.0.attn_spatial.qkv.weight"]
    sp = W["blocks.0.attn_spatial.proj.weight"]
    offsets = [(0, 1), (1, 0), (1, 1), (1, -1)]
    for h, (di, dj) in enumerate(offsets):
        for m in range(1, 8):
            om = 2 * math.pi * m / 28.0
            for axis, sh in ((0, di), (1, dj)):
                cch = SPOS + 14 * axis + 2 * (m - 1)
                sch = cch + 1
                dc = 14 * axis + 2 * (m - 1)
                ds = dc + 1
                a = om * sh
                g = 24.0
                sq[qr(h, dc), cch] = g * math.cos(a)
                sq[qr(h, dc), sch] = -g * math.sin(a)
                sq[qr(h, ds), sch] = g * math.cos(a)
                sq[qr(h, ds), cch] = g * math.sin(a)
                sq[kr(h, dc), cch] = 1.0
                sq[kr(h, ds), sch] = 1.0
        sq[vr(h, 0), RAW + 0] = 1.0
        sp[NB + h, h * DH + 0] = 1.0

    fc1 = W["blocks.0.fc1.weight"]
    b1 = W["blocks.0.fc1.bias"]
    fc2 = W["blocks.0.fc2.weight"]
    hid = [0]
    GA = 40.0

    def add_abs(F1, F2, in_terms, out_ch, coef, G):
        for sgn in (1.0, -1.0):
            hh = hid[0]
            for ch, cf in in_terms:
                F1[hh, ch] += sgn * G * cf
            F2[out_ch, hh] += coef / G
            hid[0] += 1

    EVc, EHc, D1c, D2c, TEXc, DBc, CUc, WAc, MOc, MFc = [NLC + n for n in range(10)]
    B0 = RAW + 0
    for fk, cf in ((1, 1.0), (5, 1.0), (10, 0.5), (11, 0.5)):
        add_abs(fc1, fc2, [(RAW + fk, 1.0)], EVc, cf, GA)
    add_abs(fc1, fc2, [(NB + 0, 1.0), (B0, -1.0)], EVc, 0.7, GA)
    for fk, cf in ((2, 1.0), (6, 1.0), (12, 0.5), (13, 0.5)):
        add_abs(fc1, fc2, [(RAW + fk, 1.0)], EHc, cf, GA)
    add_abs(fc1, fc2, [(NB + 1, 1.0), (B0, -1.0)], EHc, 0.7, GA)
    for fk in (3, 7):
        add_abs(fc1, fc2, [(RAW + fk, 1.0)], D1c, 1.0, GA)
    add_abs(fc1, fc2, [(NB + 2, 1.0), (B0, -1.0)], D1c, 0.7, GA)
    for fk in (4, 8):
        add_abs(fc1, fc2, [(RAW + fk, 1.0)], D2c, 1.0, GA)
    add_abs(fc1, fc2, [(NB + 3, 1.0), (B0, -1.0)], D2c, 0.7, GA)
    for fk in (14, 15):
        add_abs(fc1, fc2, [(RAW + fk, 1.0)], TEXc, 1.0, GA)
    add_abs(fc1, fc2, [(RAW + 16, 1.0)], CUc, 1.0, GA)
    for fk in (17, 18, 19, 20):
        add_abs(fc1, fc2, [(RAW + fk, 1.0)], CUc, 0.5, GA)
    add_abs(fc1, fc2, [(B0, 1.0), (BBAR, -1.0)], MOc, 1.0, GA)
    for n, fk in enumerate((1, 2, 5, 6)):
        add_abs(fc1, fc2, [(RAW + fk, 1.0), (FBAR + n, -1.0)], MOc, 0.5, GA)
    add_abs(fc1, fc2, [(B0, 1.0), (BNX, -1.0)], MFc, 1.0, GA)
    # dark blob: relu(-centre_surround)
    hh = hid[0]
    fc1[hh, RAW + 9] = -GA
    fc2[DBc, hh] = 1.0 / GA
    hid[0] += 1
    # wall indicator: clip((B-0.15)/0.2, 0, 1)
    for thr, sgn in ((0.15, 1.0), (0.35, -1.0)):
        hh = hid[0]
        fc1[hh, B0] = GA
        b1[hh] = -GA * thr
        fc2[WAc, hh] = sgn / (GA * 0.2)
        hid[0] += 1

    # ---------------- block 1 temporal: temporal mean of rectified features ----------------
    tq = W["blocks.1.attn_temporal.qkv.weight"]
    tp = W["blocks.1.attn_temporal.proj.weight"]
    for n in range(10):
        tq[vr(0, n), NLC + n] = 1.0
        tp[TM + n, n] = 1.0

    # ---------------- blocks 1-3 spatial: anatomical region pooling ----------------
    for b in (1, 2, 3):
        sq = W["blocks.%d.attn_spatial.qkv.weight" % b]
        sp = W["blocks.%d.attn_spatial.proj.weight" % b]
        for h in range(NH):
            r = (b - 1) * NH + h
            sq[qr(h, 0), CONST] = 8.0
            sq[kr(h, 0), RLOG + r] = 1.0
            sq[vr(h, 0), BBAR] = 1.0
            sp[POOL + r * NPF + 0, h * DH + 0] = 1.0
            for n in range(10):
                sq[vr(h, 1 + n), TM + n] = 1.0
                sp[POOL + r * NPF + 1 + n, h * DH + 1 + n] = 1.0

    # ---------------- block 4 spatial: content-based attention (cavity / motion moments) ----------------
    sq = W["blocks.4.attn_spatial.qkv.weight"]
    sp = W["blocks.4.attn_spatial.proj.weight"]
    for h, (ch, gain) in enumerate(((TM + 7, -4.0), (TM + 8, 25.0))):
        sq[qr(h, 0), CONST] = 8.0
        sq[kr(h, 0), RLOG + 0] = 1.0
        sq[kr(h, 0), ch] = gain
        for m in range(5):
            sq[vr(h, m), XY + m] = 1.0
            sp[CONT + h * 5 + m, h * DH + m] = 1.0

    # ---------------- block 5 MLP: level-1 evidence from region contrasts ----------------
    def Pc(r, f):
        return POOL + r * NPF + f

    fB, fEV, fEH, fD1, fD2, fTEX, fDB, fCU, fWA, fMO, fMF = range(11)

    def delta(r1, r2, s=1.0):
        return [(Pc(r1, fB), s / 0.08), (Pc(r2, fB), -s / 0.08),
                (Pc(r1, fWA), s / 0.3), (Pc(r2, fWA), -s / 0.3)]

    fc1 = W["blocks.5.fc1.weight"]
    b1 = W["blocks.5.fc1.bias"]
    fc2 = W["blocks.5.fc2.weight"]
    b2 = W["blocks.5.fc2.bias"]
    hid = [0]
    GS = 6.0

    def add_sat(e, terms, bias=0.0):
        for off, sgn in ((1.0, 1.0), (-1.0, -1.0)):
            hh = hid[0]
            for ch, cf in terms:
                fc1[hh, ch] += GS * cf
            b1[hh] = GS * (bias + off)
            fc2[EV1 + e, hh] = sgn / GS
            hid[0] += 1
        b2[EV1 + e] += -1.0

    def add_absclip(e, terms):
        for sg, off, osg in ((1.0, 0.0, 1.0), (1.0, -1.0, -1.0), (-1.0, 0.0, 1.0), (-1.0, -1.0, -1.0)):
            hh = hid[0]
            for ch, cf in terms:
                fc1[hh, ch] += GS * sg * cf
            b1[hh] = GS * off
            fc2[EV1 + e, hh] = osg / GS
            hid[0] += 1

    tE = 0.05
    add_sat(0, delta(1, 2, 0.3) + delta(1, 3, 0.3))                      # central septum
    add_sat(1, delta(5, 4, 0.6))                                         # ring left vs disc
    add_sat(2, delta(6, 4, 0.6))                                         # ring right vs disc
    add_sat(3, delta(16, 4, 0.6))                                        # ring top vs disc
    add_sat(4, delta(17, 4, 0.6))                                        # ring bottom vs disc
    add_sat(5, [(Pc(7, fEH), 1 / tE), (Pc(7, fEV), -1 / tE),
                (Pc(8, fD2), 0.5 / tE), (Pc(8, fD1), -0.5 / tE),
                (Pc(9, fD1), 0.5 / tE), (Pc(9, fD2), -0.5 / tE)])        # horizontal layers vs apical-radial
    add_sat(6, [(Pc(10, fD2), 1 / tE), (Pc(10, fD1), -1 / tE),
                (Pc(11, fD1), 1 / tE), (Pc(11, fD2), -1 / tE)])          # lower ring closure
    add_absclip(7, delta(2, 3, 0.6))                                     # L-R asymmetry (upper)
    add_absclip(8, delta(10, 11, 0.6))                                   # L-R asymmetry (lower)
    add_sat(9, [(Pc(4, fMO), 1 / 0.02), (Pc(0, fMO), -1 / 0.02)])        # central motion
    add_absclip(10, [(Pc(10, fMO), 1 / 0.02), (Pc(11, fMO), -1 / 0.02),
                     (Pc(10, fMF), 0.5 / 0.02), (Pc(11, fMF), -0.5 / 0.02)])  # motion asymmetry
    add_sat(11, delta(12, 0, 0.6))                                       # lower-centre brightness
    add_sat(12, delta(15, 0, 0.6))                                       # outer fill
    add_sat(13, [(CONT + 2, 1 / 0.08), (CONT + 3, -1 / 0.08)], bias=-elong_base / 0.08)  # cavity elongation
    add_sat(14, [(Pc(5, fCU), 0.25 / 0.03), (Pc(6, fCU), 0.25 / 0.03),
                 (Pc(16, fCU), 0.25 / 0.03), (Pc(17, fCU), 0.25 / 0.03),
                 (Pc(0, fCU), -1 / 0.03)])                               # curvature on ring
    add_absclip(15, [(CONT + 5, 1 / 0.2)])                               # motion-centroid lateral offset

    # ---------------- block 6 MLP: level-2 conjunctions ----------------
    fc1 = W["blocks.6.fc1.weight"]
    b1 = W["blocks.6.fc1.bias"]
    fc2 = W["blocks.6.fc2.weight"]
    conj = [
        ([(1, 0.5), (2, 0.5), (3, 0.5), (4, 0.5)], -1.0),                       # closed ring (PSAX)
        ([(5, 1.0), (3, 0.5), (4, 0.5), (1, -0.5), (2, -0.5)], -0.5),           # horizontal layers (PLAX)
        ([(0, 1.0), (5, -1.0)], -0.5),                                          # septum & vertical (A4C)
        ([(0, -1.0), (5, -0.5), (7, -0.5), (8, -0.5)], -0.2),                   # central cavity & symmetric (A2C)
        ([(0, -1.0), (5, -0.5), (7, 0.5), (8, 0.5)], -1.0),                     # central cavity & asymmetric (A3C)
    ]
    for n, (terms, bias) in enumerate(conj):
        for e, cf in terms:
            fc1[n, EV1 + e] = GS * cf
        b1[n] = GS * bias
        fc2[EV2 + n, n] = 1.0 / GS

    # ---------------- classification head (balanced / calibrated) ----------------
    # columns: A2C, A3C, A4C, PSAX, PLAX
    tab = [
        [-1.0, -0.8, 2.0, -0.2, 0.0],     # e0 septum
        [0.5, 0.4, -0.7, 0.4, -0.6],      # e1 ring L
        [0.5, 0.4, -0.7, 0.4, -0.6],      # e2 ring R
        [-0.5, -0.4, -0.1, 0.5, 0.5],     # e3 ring T
        [-0.5, -0.4, -0.1, 0.5, 0.5],     # e4 ring B
        [-0.7, -0.6, -0.7, 0.0, 2.0],     # e5 horizontal orientation
        [-0.3, -0.3, -0.4, 1.2, -0.2],    # e6 lower ring closure
        [-0.5, 0.6, -0.3, -0.1, 0.3],     # e7 asym upper
        [-0.5, 0.6, -0.3, -0.1, 0.3],     # e8 asym lower
        [0.2, 0.0, -0.4, 0.4, -0.2],      # e9 central motion
        [-0.2, 0.3, -0.2, -0.1, 0.2],     # e10 motion asym
        [-0.4, -0.3, -0.2, 0.4, 0.5],     # e11 lower-centre bright
        [0.1, 0.1, 0.1, -0.4, 0.1],       # e12 outer fill
        [-0.4, -0.3, 0.0, 0.0, 0.7],      # e13 cavity elongation (horizontal +)
        [-0.1, -0.1, -0.1, 0.4, -0.1],    # e14 curvature
        [-0.2, 0.3, -0.1, -0.1, 0.1],     # e15 motion centroid offset
        [-0.3, -0.3, -0.3, 1.5, -0.6],    # ring_and
        [-0.25, -0.25, -0.25, -0.25, 1.0],  # horiz_and
        [-0.2, -0.2, 0.8, -0.2, -0.2],    # sept_and
        [1.0, -0.2, -0.3, -0.25, -0.25],  # apc_sym
        [-0.2, 1.0, -0.3, -0.25, -0.25],  # apc_asym
    ]
    M = np.array(tab, dtype=np.float64).T          # (5, 21)
    M = M - M.mean(axis=0, keepdims=True)          # every feature is zero-sum over classes
    norms = np.sqrt((M ** 2).sum(axis=1, keepdims=True))
    M = M * (norms.mean() / norms)                 # equal row norms -> comparable logit scales
    M = M - M.mean(axis=0, keepdims=True)
    M = 2.0 * M
    base = np.zeros(21)
    base[7] = 0.35
    base[8] = 0.35
    base[10] = 0.3
    base[15] = 0.3
    hb = -M @ base
    hb = hb - hb.mean()
    hw = np.zeros((5, D), dtype=np.float64)
    hw[:, EV1:EV1 + 16] = M[:, :16]
    hw[:, EV2:EV2 + 5] = M[:, 16:]
    W["heads.views.weight"] = hw.astype(f32)
    W["heads.views.bias"] = hb.astype(f32)

    out = {}
    for k_, a in W.items():
        a = np.nan_to_num(np.asarray(a, dtype=f32))
        out[k_] = np.ascontiguousarray(a)
    return out
```

</details>

## Round 1

<details><summary>Prompt</summary>

Results of round 0 (you have 5 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `views`: balanced accuracy 0.350 (chance 0.200), accuracy 0.350
class            recall    clips you assigned to it
A2C               0.000                           1
A3C               0.067                          10
A4C               0.717                         154
PSAX Mitral       0.250                          63
PLAX Standard     0.717                          72
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                         0             3            47             8             2
A3C                         1             4            38            14             3
A4C                         0             0            43            17             0
PSAX Mitral                 0             1            20            15            24
PLAX Standard               0             2             6             9            43

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply




<details><summary>Prompt (resent after an error, attempt 2)</summary>

Your code could not be run:

the reply has no ```python``` code block

Reply with the corrected complete code in a single ```python``` block.


</details>

#### Reply (resent after an error, attempt 2)

```python
import math
import numpy as np


def build_weights():
    D, NH, DH, FF, GR, T, NBLK = 384, 6, 64, 1536, 14, 16, 12
    f32 = np.float32

    # ---------------- residual-stream channel layout ----------------
    cur = [0]

    def alloc(n):
        s = cur[0]
        cur[0] += n
        return s

    NF, NR, NPF = 21, 18, 11
    N1, N2 = 15, 7
    RAW = alloc(NF)          # per-frame within-patch filter responses
    CONST = alloc(1)         # constant 1
    RLOG = alloc(NR)         # log region masks (keys of region-pooling attention)
    SPOS = alloc(28)         # 2D sinusoidal position code (neighbour attention)
    TPOS = alloc(8)          # temporal sinusoidal code
    FBAR = alloc(NF)         # temporal means of all filters (FBAR+0 = mean brightness)
    BNX = alloc(1)           # next-frame brightness
    NB = alloc(4)            # neighbour-patch mean brightness (right, down, down-right, down-left)
    NLC = alloc(10)          # rectified features
    TM = alloc(10)           # temporal means of rectified features
    POOL = alloc(NR * NPF)   # region-pooled features
    EV1 = alloc(N1)          # level-1 evidence
    EV2 = alloc(N2)          # level-2 (conjunction) evidence
    assert cur[0] <= D
    BBAR = FBAR + 0

    W = {}
    W["pos_spatial"] = np.zeros((GR * GR, D), f32)
    W["pos_temporal"] = np.zeros((T, D), f32)
    W["patch_embed.weight"] = np.zeros((D, 256), f32)
    W["patch_embed.bias"] = np.zeros((D,), f32)
    for b in range(NBLK):
        p = "blocks.%d." % b
        for a in ("attn_temporal", "attn_spatial"):
            W[p + a + ".qkv.weight"] = np.zeros((3 * D, D), f32)
            W[p + a + ".qkv.bias"] = np.zeros((3 * D,), f32)
            W[p + a + ".proj.weight"] = np.zeros((D, D), f32)
            W[p + a + ".proj.bias"] = np.zeros((D,), f32)
        W[p + "fc1.weight"] = np.zeros((FF, D), f32)
        W[p + "fc1.bias"] = np.zeros((FF,), f32)
        W[p + "fc2.weight"] = np.zeros((D, FF), f32)
        W[p + "fc2.bias"] = np.zeros((D,), f32)

    def qr(h, d):
        return h * DH + d

    def kr(h, d):
        return D + h * DH + d

    def vr(h, d):
        return 2 * D + h * DH + d

    # ---------------- patch embedding: diverse within-patch filters ----------------
    u, v = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    y = u - 7.5
    x = v - 7.5

    def zn(f):
        f = np.asarray(f, dtype=np.float64)
        f = f - f.mean()
        return f / (np.abs(f).sum() / 2.0)

    def band(cond):
        return zn(np.where(cond, 1.0, -1.0))

    rr = np.sqrt(x ** 2 + y ** 2)
    filt = [
        np.ones((16, 16)) / 256.0,                       # 0 mean brightness
        zn(np.sign(x)), zn(np.sign(y)),                  # 1,2 odd edges (vertical / horizontal walls)
        zn(np.sign(x + y)), zn(np.sign(x - y)),          # 3,4 odd edges ("/" and "\" walls)
        band(np.abs(x) < 4), band(np.abs(y) < 4),        # 5,6 ridges (vertical / horizontal)
        band(np.abs(x + y) < 5.66), band(np.abs(x - y) < 5.66),  # 7,8 diagonal ridges
        band((np.abs(x) < 4) & (np.abs(y) < 4)),         # 9 centre-surround
        zn(np.cos(np.pi * x / 4)), zn(np.sin(np.pi * x / 4)),    # 10,11 fine x Gabors
        zn(np.cos(np.pi * y / 4)), zn(np.sin(np.pi * y / 4)),    # 12,13 fine y Gabors
        zn((-1.0) ** ((u // 2) + (v // 2))),             # 14 speckle (2px)
        zn((-1.0) ** ((u // 4) + (v // 4))),             # 15 speckle (4px)
        band((rr >= 3.5) & (rr <= 6.5)),                 # 16 ring
    ]
    for (y0, x0) in ((14.0, 0.0), (-14.0, 0.0), (0.0, 14.0), (0.0, -14.0)):  # 17-20 arcs
        dd = np.sqrt((y - y0) ** 2 + (x - x0) ** 2)
        filt.append(band(np.abs(dd - 14.0) < 2.5))
    assert len(filt) == NF
    for k, f in enumerate(filt):
        W["patch_embed.weight"][RAW + k, :] = f.reshape(-1).astype(f32)
    W["patch_embed.bias"][CONST] = 1.0

    # ---------------- positional encodings ----------------
    ii, jj = np.meshgrid(np.arange(GR), np.arange(GR), indexing="ij")
    yc = ii + 0.5
    xc = jj + 0.5
    dx = xc - 7.0
    ang = np.degrees(np.arctan2(np.abs(dx), yc))
    rad = np.sqrt(dx ** 2 + yc ** 2)
    # conservative ("safe") sector cone: robust to narrow / squeezed sectors
    safe = np.clip((33.0 - ang) / 8.0, 0, 1) * np.clip((14.8 - rad) / 1.5, 0, 1)

    def box(r0, r1, c0, c1):
        return (ii >= r0) & (ii <= r1) & (jj >= c0) & (jj <= c1)

    regs = [
        box(2, 12, 0, 13),     # 0 CORE (global reference inside safe cone)
        box(2, 8, 6, 7),       # 1 centre strip (septum / LV cavity axis)
        box(4, 8, 4, 5),       # 2 side strip left
        box(4, 8, 8, 9),       # 3 side strip right
        box(2, 5, 6, 7),       # 4 centre strip, upper
        box(6, 9, 6, 7),       # 5 centre strip, mid (valve zone)
        box(10, 13, 6, 7),     # 6 centre strip, lower
        box(3, 11, 4, 9),      # 7 central block (global orientation)
        box(8, 11, 3, 5),      # 8 lower-left block
        box(8, 11, 8, 10),     # 9 lower-right block
        box(0, 2, 5, 8),       # 10 near field
        box(6, 11, 2, 3),      # 11 outer left
        box(6, 11, 10, 11),    # 12 outer right
        box(3, 4, 5, 8),       # 13 above centre (ring top / septum layer)
        box(9, 11, 5, 8),      # 14 below centre (ring bottom / posterior wall)
        box(6, 7, 6, 7),       # 15 very centre
        box(2, 6, 0, 13),      # 16 upper half
        box(7, 12, 0, 13),     # 17 lower half
    ]
    assert len(regs) == NR
    for r, m in enumerate(regs):
        w = m.astype(np.float64) * safe
        W["pos_spatial"][:, RLOG + r] = np.log(np.maximum(w, 1e-6)).reshape(-1).astype(f32)
    for m in range(1, 8):
        om = 2 * math.pi * m / 28.0
        W["pos_spatial"][:, SPOS + 2 * (m - 1)] = np.cos(om * ii).reshape(-1)
        W["pos_spatial"][:, SPOS + 2 * (m - 1) + 1] = np.sin(om * ii).reshape(-1)
        W["pos_spatial"][:, SPOS + 14 + 2 * (m - 1)] = np.cos(om * jj).reshape(-1)
        W["pos_spatial"][:, SPOS + 14 + 2 * (m - 1) + 1] = np.sin(om * jj).reshape(-1)
    tt = np.arange(T)
    for k in range(1, 5):
        om = 2 * math.pi * k / 16.0
        W["pos_temporal"][:, TPOS + 2 * (k - 1)] = np.cos(om * tt)
        W["pos_temporal"][:, TPOS + 2 * (k - 1) + 1] = np.sin(om * tt)

    # ---------------- block 0 temporal: temporal mean of all filters, next-frame brightness ----------------
    tq = W["blocks.0.attn_temporal.qkv.weight"]
    tp = W["blocks.0.attn_temporal.proj.weight"]
    for k in range(NF):                       # head 0: uniform attention -> temporal mean
        tq[vr(0, k), RAW + k] = 1.0
        tp[FBAR + k, 0 * DH + k] = 1.0
    for k in range(1, 5):                     # head 1: attend to next frame
        om = 2 * math.pi * k / 16.0
        cch = TPOS + 2 * (k - 1)
        sch = cch + 1
        dc = 2 * (k - 1)
        ds = dc + 1
        g = 24.0
        tq[qr(1, dc), cch] = g * math.cos(om)
        tq[qr(1, dc), sch] = -g * math.sin(om)
        tq[qr(1, ds), sch] = g * math.cos(om)
        tq[qr(1, ds), cch] = g * math.sin(om)
        tq[kr(1, dc), cch] = 1.0
        tq[kr(1, ds), sch] = 1.0
    tq[vr(1, 0), RAW + 0] = 1.0
    tp[BNX, 1 * DH + 0] = 1.0

    # ---------------- block 0 spatial: neighbour patches of the temporal-mean image ----------------
    sq = W["blocks.0.attn_spatial.qkv.weight"]
    sp = W["blocks.0.attn_spatial.proj.weight"]
    offsets = [(0, 1), (1, 0), (1, 1), (1, -1)]
    for h, (di, dj) in enumerate(offsets):
        for m in range(1, 8):
            om = 2 * math.pi * m / 28.0
            for axis, sh in ((0, di), (1, dj)):
                cch = SPOS + 14 * axis + 2 * (m - 1)
                sch = cch + 1
                dc = 14 * axis + 2 * (m - 1)
                ds = dc + 1
                a = om * sh
                g = 24.0
                sq[qr(h, dc), cch] = g * math.cos(a)
                sq[qr(h, dc), sch] = -g * math.sin(a)
                sq[qr(h, ds), sch] = g * math.cos(a)
                sq[qr(h, ds), cch] = g * math.sin(a)
                sq[kr(h, dc), cch] = 1.0
                sq[kr(h, ds), sch] = 1.0
        sq[vr(h, 0), BBAR] = 1.0
        sp[NB + h, h * DH + 0] = 1.0

    # ---------------- block 0 MLP: rectification ----------------
    fc1 = W["blocks.0.fc1.weight"]
    b1 = W["blocks.0.fc1.bias"]
    fc2 = W["blocks.0.fc2.weight"]
    hid = [0]
    GA = 40.0

    def add_abs(in_terms, out_ch, coef):
        for sgn in (1.0, -1.0):
            hh = hid[0]
            for ch, cf in in_terms:
                fc1[hh, ch] += sgn * GA * cf
            fc2[out_ch, hh] += coef / GA
            hid[0] += 1

    EVc, EHc, D1c, D2c, TEXc, DBc, CUc, WAc, MOc, MFc = [NLC + n for n in range(10)]
    # static structure from the temporal-mean image (speckle suppressed)
    for fk, cf in ((1, 1.0), (5, 1.0), (10, 0.5), (11, 0.5)):
        add_abs([(FBAR + fk, 1.0)], EVc, cf)
    add_abs([(NB + 0, 1.0), (BBAR, -1.0)], EVc, 0.7)
    for fk, cf in ((2, 1.0), (6, 1.0), (12, 0.5), (13, 0.5)):
        add_abs([(FBAR + fk, 1.0)], EHc, cf)
    add_abs([(NB + 1, 1.0), (BBAR, -1.0)], EHc, 0.7)
    for fk in (3, 7):
        add_abs([(FBAR + fk, 1.0)], D1c, 1.0)
    add_abs([(NB + 2, 1.0), (BBAR, -1.0)], D1c, 0.7)
    for fk in (4, 8):
        add_abs([(FBAR + fk, 1.0)], D2c, 1.0)
    add_abs([(NB + 3, 1.0), (BBAR, -1.0)], D2c, 0.7)
    # per-frame speckle texture
    for fk in (14, 15):
        add_abs([(RAW + fk, 1.0)], TEXc, 1.0)
    # curvature
    add_abs([(FBAR + 16, 1.0)], CUc, 1.0)
    for fk in (17, 18, 19, 20):
        add_abs([(FBAR + fk, 1.0)], CUc, 0.5)
    # motion amplitude |x(t) - mean_t x| on brightness and edge filters; frame-to-frame change
    add_abs([(RAW + 0, 1.0), (BBAR, -1.0)], MOc, 1.0)
    for fk in (1, 2, 5, 6):
        add_abs([(RAW + fk, 1.0), (FBAR + fk, -1.0)], MOc, 0.5)
    add_abs([(RAW + 0, 1.0), (BNX, -1.0)], MFc, 1.0)
    # dark blob: relu(-centre_surround)
    hh = hid[0]
    fc1[hh, FBAR + 9] = -GA
    fc2[DBc, hh] = 1.0 / GA
    hid[0] += 1
    # wall indicator: clip((Bbar-0.12)/0.2, 0, 1)   (cavity dark, wall bright)
    for thr, sgn in ((0.12, 1.0), (0.32, -1.0)):
        hh = hid[0]
        fc1[hh, BBAR] = GA
        b1[hh] = -GA * thr
        fc2[WAc, hh] = sgn / (GA * 0.2)
        hid[0] += 1

    # ---------------- block 1 temporal: temporal mean of rectified features ----------------
    tq = W["blocks.1.attn_temporal.qkv.weight"]
    tp = W["blocks.1.attn_temporal.proj.weight"]
    for n in range(10):
        tq[vr(0, n), NLC + n] = 1.0
        tp[TM + n, n] = 1.0

    # ---------------- blocks 1-3 spatial: anatomical region pooling ----------------
    for b in (1, 2, 3):
        sq = W["blocks.%d.attn_spatial.qkv.weight" % b]
        sp = W["blocks.%d.attn_spatial.proj.weight" % b]
        for h in range(NH):
            r = (b - 1) * NH + h
            sq[qr(h, 0), CONST] = 8.0
            sq[kr(h, 0), RLOG + r] = 1.0
            sq[vr(h, 0), BBAR] = 1.0
            sp[POOL + r * NPF + 0, h * DH + 0] = 1.0
            for n in range(10):
                sq[vr(h, 1 + n), TM + n] = 1.0
                sp[POOL + r * NPF + 1 + n, h * DH + 1 + n] = 1.0

    # ---------------- block 4 MLP: level-1 evidence ----------------
    def Pc(r, f):
        return POOL + r * NPF + f

    fB, fEV, fEH, fD1, fD2, fTEX, fDB, fCU, fWA, fMO, fMF = range(11)

    def delta(r1, r2, s=1.0):
        return [(Pc(r1, fB), s / 0.08), (Pc(r2, fB), -s / 0.08),
                (Pc(r1, fWA), s / 0.3), (Pc(r2, fWA), -s / 0.3)]

    fc1 = W["blocks.4.fc1.weight"]
    b1 = W["blocks.4.fc1.bias"]
    fc2 = W["blocks.4.fc2.weight"]
    b2 = W["blocks.4.fc2.bias"]
    hid = [0]
    GS = 6.0

    def add_sat(e, terms, bias=0.0):
        for off, sgn in ((1.0, 1.0), (-1.0, -1.0)):
            hh = hid[0]
            for ch, cf in terms:
                fc1[hh, ch] += GS * cf
            b1[hh] = GS * (bias + off)
            fc2[EV1 + e, hh] = sgn / GS
            hid[0] += 1
        b2[EV1 + e] += -1.0

    def add_absclip(e, terms):
        for sg, off, osg in ((1.0, 0.0, 1.0), (1.0, -1.0, -1.0), (-1.0, 0.0, 1.0), (-1.0, -1.0, -1.0)):
            hh = hid[0]
            for ch, cf in terms:
                fc1[hh, ch] += GS * sg * cf
            b1[hh] = GS * off
            fc2[EV1 + e, hh] = osg / GS
            hid[0] += 1

    tE = 0.02
    kR = 1.25
    # e0: centre strip brighter than side strips (septum +, central cavity -)
    add_sat(0, delta(1, 2, 0.3) + delta(1, 3, 0.3))
    # e1/e2: centre strip horizontally / vertically dominated
    add_sat(1, [(Pc(1, fEH), 1 / tE), (Pc(1, fEV), -kR / tE)])
    add_sat(2, [(Pc(1, fEV), 1 / tE), (Pc(1, fEH), -kR / tE)])
    # e3/e4: side strips horizontally / vertically dominated
    add_sat(3, [(Pc(2, fEH), 0.5 / tE), (Pc(3, fEH), 0.5 / tE),
                (Pc(2, fEV), -0.5 * kR / tE), (Pc(3, fEV), -0.5 * kR / tE)])
    add_sat(4, [(Pc(2, fEV), 0.5 / tE), (Pc(3, fEV), 0.5 / tE),
                (Pc(2, fEH), -0.5 * kR / tE), (Pc(3, fEH), -0.5 * kR / tE)])
    # e5: upper-centre brighter than core
    add_sat(5, delta(4, 0, 0.6))
    # e6: lower-right brighter than lower-left (signed asymmetry)
    add_sat(6, delta(9, 8, 0.6))
    # e7/e8: unsigned left-right asymmetry (mid, lower)
    add_absclip(7, delta(2, 3, 0.6))
    add_absclip(8, delta(8, 9, 0.6))
    # e9/e10: global central block horizontally / vertically dominated
    add_sat(9, [(Pc(7, fEH), 1 / tE), (Pc(7, fEV), -kR / tE)])
    add_sat(10, [(Pc(7, fEV), 1 / tE), (Pc(7, fEH), -kR / tE)])
    # e11: bright above and below a darker centre (layering / ring through centre)
    add_sat(11, delta(13, 15, 0.3) + delta(14, 15, 0.3))
    # e12: motion concentrated in central valve zone
    add_sat(12, [(Pc(5, fMO), 1 / 0.01), (Pc(0, fMO), -1.3 / 0.01)])
    # e13: lower centre brighter than core
    add_sat(13, delta(6, 0, 0.6))
    # e14: vertical walls at the sides rather than in the centre
    add_sat(14, [(Pc(2, fEV), 0.5 / tE), (Pc(3, fEV), 0.5 / tE), (Pc(1, fEV), -kR / tE)])

    # ---------------- block 5 MLP: level-2 conjunctions ----------------
    fc1 = W["blocks.5.fc1.weight"]
    b1 = W["blocks.5.fc1.bias"]
    fc2 = W["blocks.5.fc2.weight"]
    conj = [
        ([(9, -1.0), (10, -1.0)], -1.0),             # c0 isotropic orientation (ring)
        ([(1, 1.0), (4, 1.0)], -1.0),                # c1 centre horizontal & sides vertical (ring)
        ([(9, 1.0), (3, 1.0)], -1.0),                # c2 horizontal everywhere (layers)
        ([(0, 1.0), (2, 1.0)], -0.5),                # c3 bright vertical centre (septum)
        ([(0, -1.0), (5, -1.0)], -0.5),              # c4 dark centre & dark upper centre (apical cavity)
        ([(0, -1.0), (6, 1.0)], -0.8),               # c5 central cavity & right-lower structure (A3C)
        ([(0, -1.0), (7, -0.5), (8, -0.5)], -0.1),   # c6 central cavity & symmetric (A2C)
    ]
    assert len(conj) == N2
    for n, (terms, bias) in enumerate(conj):
        for e, cf in terms:
            fc1[n, EV1 + e] = GS * cf
        b1[n] = GS * bias
        fc2[EV2 + n, n] = 1.0 / GS

    # ---------------- classification head (balanced / calibrated) ----------------
    # columns: A2C, A3C, A4C, PSAX, PLAX
    tab = [
        [-0.9, -0.9, 2.0, -0.5, 0.1],       # e0 centre brighter than sides
        [-0.1, -0.1, -0.8, 0.5, 0.5],       # e1 centre horizontal
        [0.0, 0.0, 0.8, -0.4, -0.4],        # e2 centre vertical
        [-0.4, -0.4, 0.2, -0.5, 1.1],       # e3 sides horizontal
        [0.4, 0.4, -0.2, 0.5, -1.1],        # e4 sides vertical
        [-0.7, -0.6, 0.4, 0.4, 0.5],        # e5 upper-centre bright
        [-0.6, 0.9, -0.1, -0.1, -0.1],      # e6 lower-right > lower-left
        [-0.4, 0.5, -0.1, -0.1, 0.1],       # e7 asym mid
        [-0.4, 0.5, -0.1, -0.1, 0.1],       # e8 asym lower
        [-0.5, -0.5, -0.6, -0.2, 1.5],      # e9 global horizontal
        [0.5, 0.5, 0.6, -0.8, -0.8],        # e10 global vertical
        [-0.3, -0.3, -0.2, 0.4, 0.4],       # e11 bright above/below centre
        [0.2, 0.1, -0.3, 0.1, -0.1],        # e12 central motion
        [-0.3, -0.3, -0.2, 0.4, 0.4],       # e13 lower-centre bright
        [0.4, 0.4, -0.9, 0.3, -0.2],        # e14 side walls rather than centre wall
        [-0.3, -0.3, -0.3, 1.2, -0.3],      # c0 isotropic
        [-0.3, -0.3, -0.3, 1.2, -0.3],      # c1 ring conj
        [-0.25, -0.25, -0.25, -0.25, 1.0],  # c2 layers conj
        [-0.2, -0.2, 0.8, -0.2, -0.2],      # c3 septum conj
        [0.6, 0.6, -0.4, -0.4, -0.4],       # c4 apical cavity conj
        [-0.4, 0.8, -0.1, -0.15, -0.15],    # c5 A3C conj
        [0.8, -0.3, -0.2, -0.15, -0.15],    # c6 A2C conj
    ]
    assert len(tab) == N1 + N2
    M = np.array(tab, dtype=np.float64).T          # (5, N1+N2)
    M = M - M.mean(axis=0, keepdims=True)          # every feature is zero-sum over classes
    norms = np.sqrt((M ** 2).sum(axis=1, keepdims=True))
    M = M * (norms.mean() / norms)                 # equal row norms -> comparable logit scales
    M = M - M.mean(axis=0, keepdims=True)
    M = 2.0 * M
    base = np.zeros(N1 + N2)
    base[7] = 0.35
    base[8] = 0.35
    hb = -M @ base
    hb = hb - hb.mean()
    hw = np.zeros((5, D), dtype=np.float64)
    hw[:, EV1:EV1 + N1] = M[:, :N1]
    hw[:, EV2:EV2 + N2] = M[:, N1:]
    W["heads.views.weight"] = hw.astype(f32)
    W["heads.views.bias"] = hb.astype(f32)

    out = {}
    for k_, a in W.items():
        a = np.nan_to_num(np.asarray(a, dtype=f32))
        out[k_] = np.ascontiguousarray(a)
    return out
```

This revision rebuilds the features around what round 0 suggested: almost every apical clip fell into A4C, and PSAX predictions were near random. I have not run this code, and the diagnosis below is my inference from the confusion matrix, not something I could confirm.

- **Likely cause:** the brightness comparisons used lateral regions that may lie outside a narrower-than-assumed sector, which would make the centre always look brighter and push everything to A4C.
- **Safe-cone regions:** all 18 regions now sit inside a conservative cone of about ±30° around the centre line. The septum test compares the centre strip (columns 6–7) with the immediately adjacent side strips (columns 4–5 and 8–9).
- **Orientation on the temporal-mean image:** block 0 now averages all 21 filters over time before rectifying, which suppresses speckle. Each orientation cue is a near-binary "horizontal dominates by 1.25×" or "vertical dominates by 1.25×" test, so it is insensitive to gain.
- **PSAX versus PLAX:** PSAX is scored as "neither orientation dominates" plus "centre horizontal with sides vertical"; PLAX as "horizontal everywhere".
- **A2C versus A3C:** split on left-right asymmetry, including a signed lower-right-brighter cue for A3C. The side I assumed for the aortic root is a guess; if the next confusion matrix shows A2C and A3C swapped, that sign should be flipped.
- **Removed:** the content-based moment attention from round 0 is gone; blocks 6–11 are identity.


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.333 (chance 0.200), accuracy 0.333
class            recall    clips you assigned to it
A2C               0.050                          10
A3C               0.050                          12
A4C               0.400                          63
PSAX Mitral       0.200                          94
PLAX Standard     0.967                         121
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                         3             5            19            29             4
A3C                         7             3            19            25             6
A4C                         0             3            24            27             6
PSAX Mitral                 0             1             0            12            47
PLAX Standard               0             0             1             1            58
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import math
import numpy as np


def build_weights():
    D, NH, DH, FF, GR, T, NBLK = 384, 6, 64, 1536, 14, 16, 12
    f32 = np.float32

    # ---------------- residual-stream channel layout ----------------
    cur = [0]

    def alloc(n):
        s = cur[0]
        cur[0] += n
        return s

    NF, NR, NPF = 21, 18, 11
    N1, N2 = 15, 7
    RAW = alloc(NF)          # per-frame within-patch filter responses
    CONST = alloc(1)         # constant 1
    RLOG = alloc(NR)         # log region masks (keys of region-pooling attention)
    SPOS = alloc(28)         # 2D sinusoidal position code (neighbour attention)
    TPOS = alloc(8)          # temporal sinusoidal code
    FBAR = alloc(NF)         # temporal means of all filters (FBAR+0 = mean brightness)
    BNX = alloc(1)           # next-frame brightness
    NB = alloc(4)            # neighbour-patch mean brightness (right, down, down-right, down-left)
    NLC = alloc(10)          # rectified features
    TM = alloc(10)           # temporal means of rectified features
    POOL = alloc(NR * NPF)   # region-pooled features
    EV1 = alloc(N1)          # level-1 evidence
    EV2 = alloc(N2)          # level-2 (conjunction) evidence
    assert cur[0] <= D
    BBAR = FBAR + 0

    W = {}
    W["pos_spatial"] = np.zeros((GR * GR, D), f32)
    W["pos_temporal"] = np.zeros((T, D), f32)
    W["patch_embed.weight"] = np.zeros((D, 256), f32)
    W["patch_embed.bias"] = np.zeros((D,), f32)
    for b in range(NBLK):
        p = "blocks.%d." % b
        for a in ("attn_temporal", "attn_spatial"):
            W[p + a + ".qkv.weight"] = np.zeros((3 * D, D), f32)
            W[p + a + ".qkv.bias"] = np.zeros((3 * D,), f32)
            W[p + a + ".proj.weight"] = np.zeros((D, D), f32)
            W[p + a + ".proj.bias"] = np.zeros((D,), f32)
        W[p + "fc1.weight"] = np.zeros((FF, D), f32)
        W[p + "fc1.bias"] = np.zeros((FF,), f32)
        W[p + "fc2.weight"] = np.zeros((D, FF), f32)
        W[p + "fc2.bias"] = np.zeros((D,), f32)

    def qr(h, d):
        return h * DH + d

    def kr(h, d):
        return D + h * DH + d

    def vr(h, d):
        return 2 * D + h * DH + d

    # ---------------- patch embedding: diverse within-patch filters ----------------
    u, v = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    y = u - 7.5
    x = v - 7.5

    def zn(f):
        f = np.asarray(f, dtype=np.float64)
        f = f - f.mean()
        return f / (np.abs(f).sum() / 2.0)

    def band(cond):
        return zn(np.where(cond, 1.0, -1.0))

    rr = np.sqrt(x ** 2 + y ** 2)
    filt = [
        np.ones((16, 16)) / 256.0,                       # 0 mean brightness
        zn(np.sign(x)), zn(np.sign(y)),                  # 1,2 odd edges (vertical / horizontal walls)
        zn(np.sign(x + y)), zn(np.sign(x - y)),          # 3,4 odd edges ("/" and "\" walls)
        band(np.abs(x) < 4), band(np.abs(y) < 4),        # 5,6 ridges (vertical / horizontal)
        band(np.abs(x + y) < 5.66), band(np.abs(x - y) < 5.66),  # 7,8 diagonal ridges
        band((np.abs(x) < 4) & (np.abs(y) < 4)),         # 9 centre-surround
        zn(np.cos(np.pi * x / 4)), zn(np.sin(np.pi * x / 4)),    # 10,11 fine x Gabors
        zn(np.cos(np.pi * y / 4)), zn(np.sin(np.pi * y / 4)),    # 12,13 fine y Gabors
        zn((-1.0) ** ((u // 2) + (v // 2))),             # 14 speckle (2px)
        zn((-1.0) ** ((u // 4) + (v // 4))),             # 15 speckle (4px)
        band((rr >= 3.5) & (rr <= 6.5)),                 # 16 ring
    ]
    for (y0, x0) in ((14.0, 0.0), (-14.0, 0.0), (0.0, 14.0), (0.0, -14.0)):  # 17-20 arcs
        dd = np.sqrt((y - y0) ** 2 + (x - x0) ** 2)
        filt.append(band(np.abs(dd - 14.0) < 2.5))
    assert len(filt) == NF
    for k, f in enumerate(filt):
        W["patch_embed.weight"][RAW + k, :] = f.reshape(-1).astype(f32)
    W["patch_embed.bias"][CONST] = 1.0

    # ---------------- positional encodings ----------------
    ii, jj = np.meshgrid(np.arange(GR), np.arange(GR), indexing="ij")
    yc = ii + 0.5
    xc = jj + 0.5
    dx = xc - 7.0
    ang = np.degrees(np.arctan2(np.abs(dx), yc))
    rad = np.sqrt(dx ** 2 + yc ** 2)
    # conservative ("safe") sector cone: robust to narrow / squeezed sectors
    safe = np.clip((33.0 - ang) / 8.0, 0, 1) * np.clip((14.8 - rad) / 1.5, 0, 1)

    def box(r0, r1, c0, c1):
        return (ii >= r0) & (ii <= r1) & (jj >= c0) & (jj <= c1)

    regs = [
        box(2, 12, 0, 13),     # 0 CORE (global reference inside safe cone)
        box(2, 8, 6, 7),       # 1 centre strip (septum / LV cavity axis)
        box(4, 8, 4, 5),       # 2 side strip left
        box(4, 8, 8, 9),       # 3 side strip right
        box(2, 5, 6, 7),       # 4 centre strip, upper
        box(6, 9, 6, 7),       # 5 centre strip, mid (valve zone)
        box(10, 13, 6, 7),     # 6 centre strip, lower
        box(3, 11, 4, 9),      # 7 central block (global orientation)
        box(8, 11, 3, 5),      # 8 lower-left block
        box(8, 11, 8, 10),     # 9 lower-right block
        box(0, 2, 5, 8),       # 10 near field
        box(6, 11, 2, 3),      # 11 outer left
        box(6, 11, 10, 11),    # 12 outer right
        box(3, 4, 5, 8),       # 13 above centre (ring top / septum layer)
        box(9, 11, 5, 8),      # 14 below centre (ring bottom / posterior wall)
        box(6, 7, 6, 7),       # 15 very centre
        box(2, 6, 0, 13),      # 16 upper half
        box(7, 12, 0, 13),     # 17 lower half
    ]
    assert len(regs) == NR
    for r, m in enumerate(regs):
        w = m.astype(np.float64) * safe
        W["pos_spatial"][:, RLOG + r] = np.log(np.maximum(w, 1e-6)).reshape(-1).astype(f32)
    for m in range(1, 8):
        om = 2 * math.pi * m / 28.0
        W["pos_spatial"][:, SPOS + 2 * (m - 1)] = np.cos(om * ii).reshape(-1)
        W["pos_spatial"][:, SPOS + 2 * (m - 1) + 1] = np.sin(om * ii).reshape(-1)
        W["pos_spatial"][:, SPOS + 14 + 2 * (m - 1)] = np.cos(om * jj).reshape(-1)
        W["pos_spatial"][:, SPOS + 14 + 2 * (m - 1) + 1] = np.sin(om * jj).reshape(-1)
    tt = np.arange(T)
    for k in range(1, 5):
        om = 2 * math.pi * k / 16.0
        W["pos_temporal"][:, TPOS + 2 * (k - 1)] = np.cos(om * tt)
        W["pos_temporal"][:, TPOS + 2 * (k - 1) + 1] = np.sin(om * tt)

    # ---------------- block 0 temporal: temporal mean of all filters, next-frame brightness ----------------
    tq = W["blocks.0.attn_temporal.qkv.weight"]
    tp = W["blocks.0.attn_temporal.proj.weight"]
    for k in range(NF):                       # head 0: uniform attention -> temporal mean
        tq[vr(0, k), RAW + k] = 1.0
        tp[FBAR + k, 0 * DH + k] = 1.0
    for k in range(1, 5):                     # head 1: attend to next frame
        om = 2 * math.pi * k / 16.0
        cch = TPOS + 2 * (k - 1)
        sch = cch + 1
        dc = 2 * (k - 1)
        ds = dc + 1
        g = 24.0
        tq[qr(1, dc), cch] = g * math.cos(om)
        tq[qr(1, dc), sch] = -g * math.sin(om)
        tq[qr(1, ds), sch] = g * math.cos(om)
        tq[qr(1, ds), cch] = g * math.sin(om)
        tq[kr(1, dc), cch] = 1.0
        tq[kr(1, ds), sch] = 1.0
    tq[vr(1, 0), RAW + 0] = 1.0
    tp[BNX, 1 * DH + 0] = 1.0

    # ---------------- block 0 spatial: neighbour patches of the temporal-mean image ----------------
    sq = W["blocks.0.attn_spatial.qkv.weight"]
    sp = W["blocks.0.attn_spatial.proj.weight"]
    offsets = [(0, 1), (1, 0), (1, 1), (1, -1)]
    for h, (di, dj) in enumerate(offsets):
        for m in range(1, 8):
            om = 2 * math.pi * m / 28.0
            for axis, sh in ((0, di), (1, dj)):
                cch = SPOS + 14 * axis + 2 * (m - 1)
                sch = cch + 1
                dc = 14 * axis + 2 * (m - 1)
                ds = dc + 1
                a = om * sh
                g = 24.0
                sq[qr(h, dc), cch] = g * math.cos(a)
                sq[qr(h, dc), sch] = -g * math.sin(a)
                sq[qr(h, ds), sch] = g * math.cos(a)
                sq[qr(h, ds), cch] = g * math.sin(a)
                sq[kr(h, dc), cch] = 1.0
                sq[kr(h, ds), sch] = 1.0
        sq[vr(h, 0), BBAR] = 1.0
        sp[NB + h, h * DH + 0] = 1.0

    # ---------------- block 0 MLP: rectification ----------------
    fc1 = W["blocks.0.fc1.weight"]
    b1 = W["blocks.0.fc1.bias"]
    fc2 = W["blocks.0.fc2.weight"]
    hid = [0]
    GA = 40.0

    def add_abs(in_terms, out_ch, coef):
        for sgn in (1.0, -1.0):
            hh = hid[0]
            for ch, cf in in_terms:
                fc1[hh, ch] += sgn * GA * cf
            fc2[out_ch, hh] += coef / GA
            hid[0] += 1

    EVc, EHc, D1c, D2c, TEXc, DBc, CUc, WAc, MOc, MFc = [NLC + n for n in range(10)]
    # static structure from the temporal-mean image (speckle suppressed)
    for fk, cf in ((1, 1.0), (5, 1.0), (10, 0.5), (11, 0.5)):
        add_abs([(FBAR + fk, 1.0)], EVc, cf)
    add_abs([(NB + 0, 1.0), (BBAR, -1.0)], EVc, 0.7)
    for fk, cf in ((2, 1.0), (6, 1.0), (12, 0.5), (13, 0.5)):
        add_abs([(FBAR + fk, 1.0)], EHc, cf)
    add_abs([(NB + 1, 1.0), (BBAR, -1.0)], EHc, 0.7)
    for fk in (3, 7):
        add_abs([(FBAR + fk, 1.0)], D1c, 1.0)
    add_abs([(NB + 2, 1.0), (BBAR, -1.0)], D1c, 0.7)
    for fk in (4, 8):
        add_abs([(FBAR + fk, 1.0)], D2c, 1.0)
    add_abs([(NB + 3, 1.0), (BBAR, -1.0)], D2c, 0.7)
    # per-frame speckle texture
    for fk in (14, 15):
        add_abs([(RAW + fk, 1.0)], TEXc, 1.0)
    # curvature
    add_abs([(FBAR + 16, 1.0)], CUc, 1.0)
    for fk in (17, 18, 19, 20):
        add_abs([(FBAR + fk, 1.0)], CUc, 0.5)
    # motion amplitude |x(t) - mean_t x| on brightness and edge filters; frame-to-frame change
    add_abs([(RAW + 0, 1.0), (BBAR, -1.0)], MOc, 1.0)
    for fk in (1, 2, 5, 6):
        add_abs([(RAW + fk, 1.0), (FBAR + fk, -1.0)], MOc, 0.5)
    add_abs([(RAW + 0, 1.0), (BNX, -1.0)], MFc, 1.0)
    # dark blob: relu(-centre_surround)
    hh = hid[0]
    fc1[hh, FBAR + 9] = -GA
    fc2[DBc, hh] = 1.0 / GA
    hid[0] += 1
    # wall indicator: clip((Bbar-0.12)/0.2, 0, 1)   (cavity dark, wall bright)
    for thr, sgn in ((0.12, 1.0), (0.32, -1.0)):
        hh = hid[0]
        fc1[hh, BBAR] = GA
        b1[hh] = -GA * thr
        fc2[WAc, hh] = sgn / (GA * 0.2)
        hid[0] += 1

    # ---------------- block 1 temporal: temporal mean of rectified features ----------------
    tq = W["blocks.1.attn_temporal.qkv.weight"]
    tp = W["blocks.1.attn_temporal.proj.weight"]
    for n in range(10):
        tq[vr(0, n), NLC + n] = 1.0
        tp[TM + n, n] = 1.0

    # ---------------- blocks 1-3 spatial: anatomical region pooling ----------------
    for b in (1, 2, 3):
        sq = W["blocks.%d.attn_spatial.qkv.weight" % b]
        sp = W["blocks.%d.attn_spatial.proj.weight" % b]
        for h in range(NH):
            r = (b - 1) * NH + h
            sq[qr(h, 0), CONST] = 8.0
            sq[kr(h, 0), RLOG + r] = 1.0
            sq[vr(h, 0), BBAR] = 1.0
            sp[POOL + r * NPF + 0, h * DH + 0] = 1.0
            for n in range(10):
                sq[vr(h, 1 + n), TM + n] = 1.0
                sp[POOL + r * NPF + 1 + n, h * DH + 1 + n] = 1.0

    # ---------------- block 4 MLP: level-1 evidence ----------------
    def Pc(r, f):
        return POOL + r * NPF + f

    fB, fEV, fEH, fD1, fD2, fTEX, fDB, fCU, fWA, fMO, fMF = range(11)

    def delta(r1, r2, s=1.0):
        return [(Pc(r1, fB), s / 0.08), (Pc(r2, fB), -s / 0.08),
                (Pc(r1, fWA), s / 0.3), (Pc(r2, fWA), -s / 0.3)]

    fc1 = W["blocks.4.fc1.weight"]
    b1 = W["blocks.4.fc1.bias"]
    fc2 = W["blocks.4.fc2.weight"]
    b2 = W["blocks.4.fc2.bias"]
    hid = [0]
    GS = 6.0

    def add_sat(e, terms, bias=0.0):
        for off, sgn in ((1.0, 1.0), (-1.0, -1.0)):
            hh = hid[0]
            for ch, cf in terms:
                fc1[hh, ch] += GS * cf
            b1[hh] = GS * (bias + off)
            fc2[EV1 + e, hh] = sgn / GS
            hid[0] += 1
        b2[EV1 + e] += -1.0

    def add_absclip(e, terms):
        for sg, off, osg in ((1.0, 0.0, 1.0), (1.0, -1.0, -1.0), (-1.0, 0.0, 1.0), (-1.0, -1.0, -1.0)):
            hh = hid[0]
            for ch, cf in terms:
                fc1[hh, ch] += GS * sg * cf
            b1[hh] = GS * off
            fc2[EV1 + e, hh] = osg / GS
            hid[0] += 1

    tE = 0.02
    kR = 1.25
    # e0: centre strip brighter than side strips (septum +, central cavity -)
    add_sat(0, delta(1, 2, 0.3) + delta(1, 3, 0.3))
    # e1/e2: centre strip horizontally / vertically dominated
    add_sat(1, [(Pc(1, fEH), 1 / tE), (Pc(1, fEV), -kR / tE)])
    add_sat(2, [(Pc(1, fEV), 1 / tE), (Pc(1, fEH), -kR / tE)])
    # e3/e4: side strips horizontally / vertically dominated
    add_sat(3, [(Pc(2, fEH), 0.5 / tE), (Pc(3, fEH), 0.5 / tE),
                (Pc(2, fEV), -0.5 * kR / tE), (Pc(3, fEV), -0.5 * kR / tE)])
    add_sat(4, [(Pc(2, fEV), 0.5 / tE), (Pc(3, fEV), 0.5 / tE),
                (Pc(2, fEH), -0.5 * kR / tE), (Pc(3, fEH), -0.5 * kR / tE)])
    # e5: upper-centre brighter than core
    add_sat(5, delta(4, 0, 0.6))
    # e6: lower-right brighter than lower-left (signed asymmetry)
    add_sat(6, delta(9, 8, 0.6))
    # e7/e8: unsigned left-right asymmetry (mid, lower)
    add_absclip(7, delta(2, 3, 0.6))
    add_absclip(8, delta(8, 9, 0.6))
    # e9/e10: global central block horizontally / vertically dominated
    add_sat(9, [(Pc(7, fEH), 1 / tE), (Pc(7, fEV), -kR / tE)])
    add_sat(10, [(Pc(7, fEV), 1 / tE), (Pc(7, fEH), -kR / tE)])
    # e11: bright above and below a darker centre (layering / ring through centre)
    add_sat(11, delta(13, 15, 0.3) + delta(14, 15, 0.3))
    # e12: motion concentrated in central valve zone
    add_sat(12, [(Pc(5, fMO), 1 / 0.01), (Pc(0, fMO), -1.3 / 0.01)])
    # e13: lower centre brighter than core
    add_sat(13, delta(6, 0, 0.6))
    # e14: vertical walls at the sides rather than in the centre
    add_sat(14, [(Pc(2, fEV), 0.5 / tE), (Pc(3, fEV), 0.5 / tE), (Pc(1, fEV), -kR / tE)])

    # ---------------- block 5 MLP: level-2 conjunctions ----------------
    fc1 = W["blocks.5.fc1.weight"]
    b1 = W["blocks.5.fc1.bias"]
    fc2 = W["blocks.5.fc2.weight"]
    conj = [
        ([(9, -1.0), (10, -1.0)], -1.0),             # c0 isotropic orientation (ring)
        ([(1, 1.0), (4, 1.0)], -1.0),                # c1 centre horizontal & sides vertical (ring)
        ([(9, 1.0), (3, 1.0)], -1.0),                # c2 horizontal everywhere (layers)
        ([(0, 1.0), (2, 1.0)], -0.5),                # c3 bright vertical centre (septum)
        ([(0, -1.0), (5, -1.0)], -0.5),              # c4 dark centre & dark upper centre (apical cavity)
        ([(0, -1.0), (6, 1.0)], -0.8),               # c5 central cavity & right-lower structure (A3C)
        ([(0, -1.0), (7, -0.5), (8, -0.5)], -0.1),   # c6 central cavity & symmetric (A2C)
    ]
    assert len(conj) == N2
    for n, (terms, bias) in enumerate(conj):
        for e, cf in terms:
            fc1[n, EV1 + e] = GS * cf
        b1[n] = GS * bias
        fc2[EV2 + n, n] = 1.0 / GS

    # ---------------- classification head (balanced / calibrated) ----------------
    # columns: A2C, A3C, A4C, PSAX, PLAX
    tab = [
        [-0.9, -0.9, 2.0, -0.5, 0.1],       # e0 centre brighter than sides
        [-0.1, -0.1, -0.8, 0.5, 0.5],       # e1 centre horizontal
        [0.0, 0.0, 0.8, -0.4, -0.4],        # e2 centre vertical
        [-0.4, -0.4, 0.2, -0.5, 1.1],       # e3 sides horizontal
        [0.4, 0.4, -0.2, 0.5, -1.1],        # e4 sides vertical
        [-0.7, -0.6, 0.4, 0.4, 0.5],        # e5 upper-centre bright
        [-0.6, 0.9, -0.1, -0.1, -0.1],      # e6 lower-right > lower-left
        [-0.4, 0.5, -0.1, -0.1, 0.1],       # e7 asym mid
        [-0.4, 0.5, -0.1, -0.1, 0.1],       # e8 asym lower
        [-0.5, -0.5, -0.6, -0.2, 1.5],      # e9 global horizontal
        [0.5, 0.5, 0.6, -0.8, -0.8],        # e10 global vertical
        [-0.3, -0.3, -0.2, 0.4, 0.4],       # e11 bright above/below centre
        [0.2, 0.1, -0.3, 0.1, -0.1],        # e12 central motion
        [-0.3, -0.3, -0.2, 0.4, 0.4],       # e13 lower-centre bright
        [0.4, 0.4, -0.9, 0.3, -0.2],        # e14 side walls rather than centre wall
        [-0.3, -0.3, -0.3, 1.2, -0.3],      # c0 isotropic
        [-0.3, -0.3, -0.3, 1.2, -0.3],      # c1 ring conj
        [-0.25, -0.25, -0.25, -0.25, 1.0],  # c2 layers conj
        [-0.2, -0.2, 0.8, -0.2, -0.2],      # c3 septum conj
        [0.6, 0.6, -0.4, -0.4, -0.4],       # c4 apical cavity conj
        [-0.4, 0.8, -0.1, -0.15, -0.15],    # c5 A3C conj
        [0.8, -0.3, -0.2, -0.15, -0.15],    # c6 A2C conj
    ]
    assert len(tab) == N1 + N2
    M = np.array(tab, dtype=np.float64).T          # (5, N1+N2)
    M = M - M.mean(axis=0, keepdims=True)          # every feature is zero-sum over classes
    norms = np.sqrt((M ** 2).sum(axis=1, keepdims=True))
    M = M * (norms.mean() / norms)                 # equal row norms -> comparable logit scales
    M = M - M.mean(axis=0, keepdims=True)
    M = 2.0 * M
    base = np.zeros(N1 + N2)
    base[7] = 0.35
    base[8] = 0.35
    hb = -M @ base
    hb = hb - hb.mean()
    hw = np.zeros((5, D), dtype=np.float64)
    hw[:, EV1:EV1 + N1] = M[:, :N1]
    hw[:, EV2:EV2 + N2] = M[:, N1:]
    W["heads.views.weight"] = hw.astype(f32)
    W["heads.views.bias"] = hb.astype(f32)

    out = {}
    for k_, a in W.items():
        a = np.nan_to_num(np.asarray(a, dtype=f32))
        out[k_] = np.ascontiguousarray(a)
    return out
```

</details>

## Round 2

<details><summary>Prompt</summary>

Results of round 1 (you have 4 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `views`: balanced accuracy 0.333 (chance 0.200), accuracy 0.333
class            recall    clips you assigned to it
A2C               0.050                          10
A3C               0.050                          12
A4C               0.400                          63
PSAX Mitral       0.200                          94
PLAX Standard     0.967                         121
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                         3             5            19            29             4
A3C                         7             3            19            25             6
A4C                         0             3            24            27             6
PSAX Mitral                 0             1             0            12            47
PLAX Standard               0             0             1             1            58

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import math
import numpy as np


def build_weights():
    D, NH, DH, FF, GR, T, NBLK = 384, 6, 64, 1536, 14, 16, 12
    f32 = np.float32

    # ---------------- residual-stream channel layout ----------------
    cur = [0]

    def alloc(n):
        s = cur[0]
        cur[0] += n
        return s

    NF, NR, NPF = 21, 18, 11
    N1, N2 = 5, 7
    RAW = alloc(NF)          # per-frame within-patch filter responses
    CONST = alloc(1)         # constant 1
    RLOG = alloc(NR)         # log region masks (keys of region-pooling attention)
    SPOS = alloc(28)         # 2D sinusoidal position code (neighbour attention)
    TPOS = alloc(8)          # temporal sinusoidal code
    FBAR = alloc(NF)         # temporal means of all filters (FBAR+0 = mean brightness)
    BNX = alloc(1)           # next-frame brightness
    NB = alloc(4)            # neighbour-patch mean brightness (right, down, down-right, down-left)
    NLC = alloc(10)          # rectified features
    TM = alloc(10)           # temporal means of rectified features
    POOL = alloc(NR * NPF)   # region-pooled features
    EV1 = alloc(N1)          # level-1 evidence (H, K, E, S, Q)
    EV2 = alloc(N2)          # level-2 conjunction cells
    assert cur[0] <= D
    BBAR = FBAR + 0

    W = {}
    W["pos_spatial"] = np.zeros((GR * GR, D), f32)
    W["pos_temporal"] = np.zeros((T, D), f32)
    W["patch_embed.weight"] = np.zeros((D, 256), f32)
    W["patch_embed.bias"] = np.zeros((D,), f32)
    for b in range(NBLK):
        p = "blocks.%d." % b
        for a in ("attn_temporal", "attn_spatial"):
            W[p + a + ".qkv.weight"] = np.zeros((3 * D, D), f32)
            W[p + a + ".qkv.bias"] = np.zeros((3 * D,), f32)
            W[p + a + ".proj.weight"] = np.zeros((D, D), f32)
            W[p + a + ".proj.bias"] = np.zeros((D,), f32)
        W[p + "fc1.weight"] = np.zeros((FF, D), f32)
        W[p + "fc1.bias"] = np.zeros((FF,), f32)
        W[p + "fc2.weight"] = np.zeros((D, FF), f32)
        W[p + "fc2.bias"] = np.zeros((D,), f32)

    def qr(h, d):
        return h * DH + d

    def kr(h, d):
        return D + h * DH + d

    def vr(h, d):
        return 2 * D + h * DH + d

    # ---------------- patch embedding: diverse within-patch filters ----------------
    u, v = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    y = u - 7.5
    x = v - 7.5

    def zn(f):
        f = np.asarray(f, dtype=np.float64)
        f = f - f.mean()
        return f / (np.abs(f).sum() / 2.0)

    def band(cond):
        return zn(np.where(cond, 1.0, -1.0))

    rr = np.sqrt(x ** 2 + y ** 2)
    filt = [
        np.ones((16, 16)) / 256.0,                       # 0 mean brightness
        zn(np.sign(x)), zn(np.sign(y)),                  # 1,2 odd edges (vertical / horizontal walls)
        zn(np.sign(x + y)), zn(np.sign(x - y)),          # 3,4 odd edges ("/" and "\" walls)
        band(np.abs(x) < 4), band(np.abs(y) < 4),        # 5,6 ridges (vertical / horizontal)
        band(np.abs(x + y) < 5.66), band(np.abs(x - y) < 5.66),  # 7,8 diagonal ridges
        band((np.abs(x) < 4) & (np.abs(y) < 4)),         # 9 centre-surround
        zn(np.cos(np.pi * x / 4)), zn(np.sin(np.pi * x / 4)),    # 10,11 fine x Gabors
        zn(np.cos(np.pi * y / 4)), zn(np.sin(np.pi * y / 4)),    # 12,13 fine y Gabors
        zn((-1.0) ** ((u // 2) + (v // 2))),             # 14 speckle (2px)
        zn((-1.0) ** ((u // 4) + (v // 4))),             # 15 speckle (4px)
        band((rr >= 3.5) & (rr <= 6.5)),                 # 16 ring
    ]
    for (y0, x0) in ((14.0, 0.0), (-14.0, 0.0), (0.0, 14.0), (0.0, -14.0)):  # 17-20 arcs
        dd = np.sqrt((y - y0) ** 2 + (x - x0) ** 2)
        filt.append(band(np.abs(dd - 14.0) < 2.5))
    assert len(filt) == NF
    for k, f in enumerate(filt):
        W["patch_embed.weight"][RAW + k, :] = f.reshape(-1).astype(f32)
    W["patch_embed.bias"][CONST] = 1.0

    # ---------------- positional encodings ----------------
    ii, jj = np.meshgrid(np.arange(GR), np.arange(GR), indexing="ij")
    yc = ii + 0.5
    xc = jj + 0.5
    dx = xc - 7.0
    ang = np.degrees(np.arctan2(np.abs(dx), yc))
    rad = np.sqrt(dx ** 2 + yc ** 2)
    # conservative ("safe") sector cone: robust to narrow / squeezed sectors
    safe = np.clip((33.0 - ang) / 8.0, 0, 1) * np.clip((14.8 - rad) / 1.5, 0, 1)

    def box(r0, r1, c0, c1):
        return (ii >= r0) & (ii <= r1) & (jj >= c0) & (jj <= c1)

    regs = [
        box(2, 12, 0, 13),     # 0 CORE
        box(4, 8, 6, 7),       # 1 centre strip (same rows as side strips)
        box(4, 8, 4, 5),       # 2 side strip left
        box(4, 8, 8, 9),       # 3 side strip right
        box(3, 6, 3, 5),       # 4 upper-left quadrant
        box(3, 6, 8, 10),      # 5 upper-right quadrant
        box(8, 11, 3, 5),      # 6 lower-left quadrant
        box(3, 11, 4, 9),      # 7 central block (global orientation)
        box(8, 11, 8, 10),     # 8 lower-right quadrant
        box(6, 8, 3, 5),       # 9 equator left
        box(6, 8, 8, 10),      # 10 equator right
        box(6, 8, 6, 7),       # 11 equator centre
        box(2, 5, 6, 7),       # 12 centre strip upper (spare)
        box(10, 13, 6, 7),     # 13 centre strip lower (spare)
        box(6, 11, 2, 3),      # 14 outer left (spare)
        box(6, 11, 10, 11),    # 15 outer right (spare)
        box(0, 2, 5, 8),       # 16 near field (spare)
        box(7, 12, 0, 13),     # 17 lower half (spare)
    ]
    assert len(regs) == NR
    for r, m in enumerate(regs):
        w = m.astype(np.float64) * safe
        W["pos_spatial"][:, RLOG + r] = np.log(np.maximum(w, 1e-6)).reshape(-1).astype(f32)
    for m in range(1, 8):
        om = 2 * math.pi * m / 28.0
        W["pos_spatial"][:, SPOS + 2 * (m - 1)] = np.cos(om * ii).reshape(-1)
        W["pos_spatial"][:, SPOS + 2 * (m - 1) + 1] = np.sin(om * ii).reshape(-1)
        W["pos_spatial"][:, SPOS + 14 + 2 * (m - 1)] = np.cos(om * jj).reshape(-1)
        W["pos_spatial"][:, SPOS + 14 + 2 * (m - 1) + 1] = np.sin(om * jj).reshape(-1)
    tt = np.arange(T)
    for k in range(1, 5):
        om = 2 * math.pi * k / 16.0
        W["pos_temporal"][:, TPOS + 2 * (k - 1)] = np.cos(om * tt)
        W["pos_temporal"][:, TPOS + 2 * (k - 1) + 1] = np.sin(om * tt)

    # ---------------- block 0 temporal: temporal mean of all filters, next-frame brightness ----------------
    tq = W["blocks.0.attn_temporal.qkv.weight"]
    tp = W["blocks.0.attn_temporal.proj.weight"]
    for k in range(NF):                       # head 0: uniform attention -> temporal mean
        tq[vr(0, k), RAW + k] = 1.0
        tp[FBAR + k, 0 * DH + k] = 1.0
    for k in range(1, 5):                     # head 1: attend to next frame
        om = 2 * math.pi * k / 16.0
        cch = TPOS + 2 * (k - 1)
        sch = cch + 1
        dc = 2 * (k - 1)
        ds = dc + 1
        g = 24.0
        tq[qr(1, dc), cch] = g * math.cos(om)
        tq[qr(1, dc), sch] = -g * math.sin(om)
        tq[qr(1, ds), sch] = g * math.cos(om)
        tq[qr(1, ds), cch] = g * math.sin(om)
        tq[kr(1, dc), cch] = 1.0
        tq[kr(1, ds), sch] = 1.0
    tq[vr(1, 0), RAW + 0] = 1.0
    tp[BNX, 1 * DH + 0] = 1.0

    # ---------------- block 0 spatial: neighbour patches of the temporal-mean image ----------------
    sq = W["blocks.0.attn_spatial.qkv.weight"]
    sp = W["blocks.0.attn_spatial.proj.weight"]
    offsets = [(0, 1), (1, 0), (1, 1), (1, -1)]
    for h, (di, dj) in enumerate(offsets):
        for m in range(1, 8):
            om = 2 * math.pi * m / 28.0
            for axis, sh in ((0, di), (1, dj)):
                cch = SPOS + 14 * axis + 2 * (m - 1)
                sch = cch + 1
                dc = 14 * axis + 2 * (m - 1)
                ds = dc + 1
                a = om * sh
                g = 24.0
                sq[qr(h, dc), cch] = g * math.cos(a)
                sq[qr(h, dc), sch] = -g * math.sin(a)
                sq[qr(h, ds), sch] = g * math.cos(a)
                sq[qr(h, ds), cch] = g * math.sin(a)
                sq[kr(h, dc), cch] = 1.0
                sq[kr(h, ds), sch] = 1.0
        sq[vr(h, 0), BBAR] = 1.0
        sp[NB + h, h * DH + 0] = 1.0

    # ---------------- block 0 MLP: rectification ----------------
    fc1 = W["blocks.0.fc1.weight"]
    b1 = W["blocks.0.fc1.bias"]
    fc2 = W["blocks.0.fc2.weight"]
    hid = [0]
    GA = 40.0

    def add_abs(in_terms, out_ch, coef):
        for sgn in (1.0, -1.0):
            hh = hid[0]
            for ch, cf in in_terms:
                fc1[hh, ch] += sgn * GA * cf
            fc2[out_ch, hh] += coef / GA
            hid[0] += 1

    EVc, EHc, D1c, D2c, TEXc, DBc, CUc, WAc, MOc, MFc = [NLC + n for n in range(10)]
    # static structure from the temporal-mean image (speckle suppressed)
    for fk, cf in ((1, 1.0), (5, 1.0), (10, 0.5), (11, 0.5)):
        add_abs([(FBAR + fk, 1.0)], EVc, cf)
    add_abs([(NB + 0, 1.0), (BBAR, -1.0)], EVc, 0.7)
    for fk, cf in ((2, 1.0), (6, 1.0), (12, 0.5), (13, 0.5)):
        add_abs([(FBAR + fk, 1.0)], EHc, cf)
    add_abs([(NB + 1, 1.0), (BBAR, -1.0)], EHc, 0.7)
    for fk in (3, 7):
        add_abs([(FBAR + fk, 1.0)], D1c, 1.0)
    add_abs([(NB + 2, 1.0), (BBAR, -1.0)], D1c, 0.7)
    for fk in (4, 8):
        add_abs([(FBAR + fk, 1.0)], D2c, 1.0)
    add_abs([(NB + 3, 1.0), (BBAR, -1.0)], D2c, 0.7)
    # per-frame speckle texture
    for fk in (14, 15):
        add_abs([(RAW + fk, 1.0)], TEXc, 1.0)
    # curvature
    add_abs([(FBAR + 16, 1.0)], CUc, 1.0)
    for fk in (17, 18, 19, 20):
        add_abs([(FBAR + fk, 1.0)], CUc, 0.5)
    # motion amplitude |x(t) - mean_t x| on brightness and edge filters; frame-to-frame change
    add_abs([(RAW + 0, 1.0), (BBAR, -1.0)], MOc, 1.0)
    for fk in (1, 2, 5, 6):
        add_abs([(RAW + fk, 1.0), (FBAR + fk, -1.0)], MOc, 0.5)
    add_abs([(RAW + 0, 1.0), (BNX, -1.0)], MFc, 1.0)
    # dark blob: relu(-centre_surround)
    hh = hid[0]
    fc1[hh, FBAR + 9] = -GA
    fc2[DBc, hh] = 1.0 / GA
    hid[0] += 1
    # wall indicator: clip((Bbar-0.12)/0.2, 0, 1)   (cavity dark, wall bright)
    for thr, sgn in ((0.12, 1.0), (0.32, -1.0)):
        hh = hid[0]
        fc1[hh, BBAR] = GA
        b1[hh] = -GA * thr
        fc2[WAc, hh] = sgn / (GA * 0.2)
        hid[0] += 1

    # ---------------- block 1 temporal: temporal mean of rectified features ----------------
    tq = W["blocks.1.attn_temporal.qkv.weight"]
    tp = W["blocks.1.attn_temporal.proj.weight"]
    for n in range(10):
        tq[vr(0, n), NLC + n] = 1.0
        tp[TM + n, n] = 1.0

    # ---------------- blocks 1-3 spatial: anatomical region pooling ----------------
    for b in (1, 2, 3):
        sq = W["blocks.%d.attn_spatial.qkv.weight" % b]
        sp = W["blocks.%d.attn_spatial.proj.weight" % b]
        for h in range(NH):
            r = (b - 1) * NH + h
            sq[qr(h, 0), CONST] = 8.0
            sq[kr(h, 0), RLOG + r] = 1.0
            sq[vr(h, 0), BBAR] = 1.0
            sp[POOL + r * NPF + 0, h * DH + 0] = 1.0
            for n in range(10):
                sq[vr(h, 1 + n), TM + n] = 1.0
                sp[POOL + r * NPF + 1 + n, h * DH + 1 + n] = 1.0

    # ---------------- block 4 MLP: level-1 evidence (five near-binary features) ----------------
    def Pc(r, f):
        return POOL + r * NPF + f

    fB, fEV, fEH, fD1, fD2, fTEX, fDB, fCU, fWA, fMO, fMF = range(11)

    def delta(r1, r2, s=1.0):
        return [(Pc(r1, fB), s / 0.08), (Pc(r2, fB), -s / 0.08),
                (Pc(r1, fWA), s / 0.3), (Pc(r2, fWA), -s / 0.3)]

    fc1 = W["blocks.4.fc1.weight"]
    b1 = W["blocks.4.fc1.bias"]
    fc2 = W["blocks.4.fc2.weight"]
    b2 = W["blocks.4.fc2.bias"]
    hid = [0]
    GS = 6.0

    def add_sat(e, terms, bias=0.0):
        for off, sgn in ((1.0, 1.0), (-1.0, -1.0)):
            hh = hid[0]
            for ch, cf in terms:
                fc1[hh, ch] += GS * cf
            b1[hh] = GS * (bias + off)
            fc2[EV1 + e, hh] = sgn / GS
            hid[0] += 1
        b2[EV1 + e] += -1.0

    tE = 0.02
    kR = 1.25
    # H: central block dominated by horizontal walls (parasternal) vs not (apical)
    add_sat(0, [(Pc(7, fEH), 1 / tE), (Pc(7, fEV), -kR / tE)])
    # K: tangential (ring-like) pattern of diagonal wall orientation in the four quadrants
    tK = 0.005
    thK = 0.02
    termsK = []
    for r, s in ((4, 1.0), (5, -1.0), (6, -1.0), (8, 1.0)):
        termsK.append((Pc(r, fD1), (s - thK) / tK))
        termsK.append((Pc(r, fD2), (-s - thK) / tK))
    add_sat(1, termsK)
    # E: equatorial closure - lateral regions at mid depth brighter than the centre
    add_sat(2, delta(9, 11, 1.5) + delta(10, 11, 1.5))
    # S: centre strip brighter than side strips, same rows (central septum)
    add_sat(3, delta(1, 2, 1.5) + delta(1, 3, 1.5))
    # Q: lower-right brighter than lower-left (signed asymmetry)
    add_sat(4, delta(8, 6, 3.0))

    # ---------------- block 5 MLP: level-2 conjunction cells ----------------
    fc1 = W["blocks.5.fc1.weight"]
    b1 = W["blocks.5.fc1.bias"]
    fc2 = W["blocks.5.fc2.weight"]
    eH, eK, eE, eS, eQ = 0, 1, 2, 3, 4
    conj = [
        ([(eK, 1.0), (eE, 1.0), (eH, 1.0)], -2.0),     # 0 parasternal, K+ E+  -> PSAX
        ([(eK, -1.0), (eE, -1.0), (eH, 1.0)], -2.0),   # 1 parasternal, K- E-  -> PLAX
        ([(eK, 1.0), (eE, -1.0), (eH, 1.0)], -2.0),    # 2 parasternal, K+ E-  -> probe cell (A2C label)
        ([(eK, -1.0), (eE, 1.0), (eH, 1.0)], -2.0),    # 3 parasternal, K- E+  -> probe cell (A3C label)
        ([(eS, 1.0), (eH, -1.0)], -1.0),               # 4 apical, septum      -> A4C
        ([(eS, -1.0), (eQ, 1.0), (eH, -1.0)], -2.0),   # 5 apical, no septum, right-heavy -> A3C
        ([(eS, -1.0), (eQ, -1.0), (eH, -1.0)], -2.0),  # 6 apical, no septum, not right-heavy -> A2C
    ]
    assert len(conj) == N2
    for n, (terms, bias) in enumerate(conj):
        for e, cf in terms:
            fc1[n, EV1 + e] = GS * cf
        b1[n] = GS * bias
        fc2[EV2 + n, n] = 1.0 / GS

    # ---------------- classification head: hierarchical, balanced (zero bias) ----------------
    # classes: 0=A2C, 1=A3C, 2=A4C, 3=PSAX, 4=PLAX
    hw = np.zeros((5, D), dtype=np.float64)
    CW = 4.0
    hw[3, EV2 + 0] = CW
    hw[4, EV2 + 1] = CW
    hw[0, EV2 + 2] = CW
    hw[1, EV2 + 3] = CW
    hw[2, EV2 + 4] = CW
    hw[1, EV2 + 5] = CW
    hw[0, EV2 + 6] = CW
    # soft fallback consistent with the hierarchy (used when features are not saturated)
    hw[:, EV1 + eH] = [-0.6, -0.6, -0.6, 0.6, 0.6]
    hw[3, EV1 + eK] = 0.3
    hw[4, EV1 + eK] = -0.3
    hw[3, EV1 + eE] = 0.3
    hw[4, EV1 + eE] = -0.3
    hw[:, EV1 + eS] += np.array([-0.2, -0.2, 0.4, 0.0, 0.0])
    hw[0, EV1 + eQ] = -0.3
    hw[1, EV1 + eQ] = 0.3
    W["heads.views.weight"] = hw.astype(f32)
    W["heads.views.bias"] = np.zeros((5,), f32)

    out = {}
    for k_, a in W.items():
        a = np.nan_to_num(np.asarray(a, dtype=f32))
        out[k_] = np.ascontiguousarray(a)
    return out
```

This round is a deliberate probe, not my best-guess classifier: it will mislabel some parasternal clips as A2C or A3C on purpose, and I expect it to cost a few points of accuracy. I have not run it.

**What round 1 showed.** The "horizontal walls dominate" test separates parasternal from apical views well: about 97% of PSAX/PLAX clips land in PSAX or PLAX, and only 16 of 180 apical clips land in PLAX. Everything after that split is close to noise — PSAX is called PLAX 47 times out of 60, and the three apical views are barely told apart.

**What this round does.** The backbone (blocks 0–3) is unchanged apart from new pooling regions. The head is now a strict hierarchy on five near-binary features:

- **Stage 1 (H):** horizontal dominance in the central block → parasternal versus apical. This is the one cue that worked.
- **Parasternal branch:** two new candidate cues for PSAX.
  - K is a ring-like pattern of diagonal wall orientation across the four quadrants.
  - E tests whether the lateral regions at mid depth are brighter than the centre.
  - Both positive → PSAX; both negative → PLAX.
  - The two disagreeing cells are emitted as A2C (K+, E−) and A3C (K−, E+), so the PSAX and PLAX rows of the next confusion matrix show each cue's split separately.
- **Apical branch:**
  - S is centre strip versus side strips, now compared over the same rows; last round the centre strip included bright near-field rows, which may have biased it towards A4C. Positive → A4C.
  - Otherwise Q (lower-right brighter than lower-left) → A3C, else A2C.

**How I'll use the result.** The PSAX and PLAX rows tell me which of K and E (if either) separates them. The apical rows tell me whether S separates A4C and whether Q has the right sign for A2C versus A3C. Next round removes the probe cells and keeps only the cues that worked.




<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.360 (chance 0.200), accuracy 0.360
class            recall    clips you assigned to it
A2C               0.383                          90
A3C               0.200                          30
A4C               0.617                          97
PSAX Mitral       0.567                          78
PLAX Standard     0.033                           5
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        23             7            26             4             0
A3C                        15            12            26             7             0
A4C                        11             8            37             4             0
PSAX Mitral                13             3             7            34             3
PLAX Standard              28             0             1            29             2
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import math
import numpy as np


def build_weights():
    D, NH, DH, FF, GR, T, NBLK = 384, 6, 64, 1536, 14, 16, 12
    f32 = np.float32

    # ---------------- residual-stream channel layout ----------------
    cur = [0]

    def alloc(n):
        s = cur[0]
        cur[0] += n
        return s

    NF, NR, NPF = 21, 18, 11
    N1, N2 = 5, 7
    RAW = alloc(NF)          # per-frame within-patch filter responses
    CONST = alloc(1)         # constant 1
    RLOG = alloc(NR)         # log region masks (keys of region-pooling attention)
    SPOS = alloc(28)         # 2D sinusoidal position code (neighbour attention)
    TPOS = alloc(8)          # temporal sinusoidal code
    FBAR = alloc(NF)         # temporal means of all filters (FBAR+0 = mean brightness)
    BNX = alloc(1)           # next-frame brightness
    NB = alloc(4)            # neighbour-patch mean brightness (right, down, down-right, down-left)
    NLC = alloc(10)          # rectified features
    TM = alloc(10)           # temporal means of rectified features
    POOL = alloc(NR * NPF)   # region-pooled features
    EV1 = alloc(N1)          # level-1 evidence (H, K, E, S, Q)
    EV2 = alloc(N2)          # level-2 conjunction cells
    assert cur[0] <= D
    BBAR = FBAR + 0

    W = {}
    W["pos_spatial"] = np.zeros((GR * GR, D), f32)
    W["pos_temporal"] = np.zeros((T, D), f32)
    W["patch_embed.weight"] = np.zeros((D, 256), f32)
    W["patch_embed.bias"] = np.zeros((D,), f32)
    for b in range(NBLK):
        p = "blocks.%d." % b
        for a in ("attn_temporal", "attn_spatial"):
            W[p + a + ".qkv.weight"] = np.zeros((3 * D, D), f32)
            W[p + a + ".qkv.bias"] = np.zeros((3 * D,), f32)
            W[p + a + ".proj.weight"] = np.zeros((D, D), f32)
            W[p + a + ".proj.bias"] = np.zeros((D,), f32)
        W[p + "fc1.weight"] = np.zeros((FF, D), f32)
        W[p + "fc1.bias"] = np.zeros((FF,), f32)
        W[p + "fc2.weight"] = np.zeros((D, FF), f32)
        W[p + "fc2.bias"] = np.zeros((D,), f32)

    def qr(h, d):
        return h * DH + d

    def kr(h, d):
        return D + h * DH + d

    def vr(h, d):
        return 2 * D + h * DH + d

    # ---------------- patch embedding: diverse within-patch filters ----------------
    u, v = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    y = u - 7.5
    x = v - 7.5

    def zn(f):
        f = np.asarray(f, dtype=np.float64)
        f = f - f.mean()
        return f / (np.abs(f).sum() / 2.0)

    def band(cond):
        return zn(np.where(cond, 1.0, -1.0))

    rr = np.sqrt(x ** 2 + y ** 2)
    filt = [
        np.ones((16, 16)) / 256.0,                       # 0 mean brightness
        zn(np.sign(x)), zn(np.sign(y)),                  # 1,2 odd edges (vertical / horizontal walls)
        zn(np.sign(x + y)), zn(np.sign(x - y)),          # 3,4 odd edges ("/" and "\" walls)
        band(np.abs(x) < 4), band(np.abs(y) < 4),        # 5,6 ridges (vertical / horizontal)
        band(np.abs(x + y) < 5.66), band(np.abs(x - y) < 5.66),  # 7,8 diagonal ridges
        band((np.abs(x) < 4) & (np.abs(y) < 4)),         # 9 centre-surround
        zn(np.cos(np.pi * x / 4)), zn(np.sin(np.pi * x / 4)),    # 10,11 fine x Gabors
        zn(np.cos(np.pi * y / 4)), zn(np.sin(np.pi * y / 4)),    # 12,13 fine y Gabors
        zn((-1.0) ** ((u // 2) + (v // 2))),             # 14 speckle (2px)
        zn((-1.0) ** ((u // 4) + (v // 4))),             # 15 speckle (4px)
        band((rr >= 3.5) & (rr <= 6.5)),                 # 16 ring
    ]
    for (y0, x0) in ((14.0, 0.0), (-14.0, 0.0), (0.0, 14.0), (0.0, -14.0)):  # 17-20 arcs
        dd = np.sqrt((y - y0) ** 2 + (x - x0) ** 2)
        filt.append(band(np.abs(dd - 14.0) < 2.5))
    assert len(filt) == NF
    for k, f in enumerate(filt):
        W["patch_embed.weight"][RAW + k, :] = f.reshape(-1).astype(f32)
    W["patch_embed.bias"][CONST] = 1.0

    # ---------------- positional encodings ----------------
    ii, jj = np.meshgrid(np.arange(GR), np.arange(GR), indexing="ij")
    yc = ii + 0.5
    xc = jj + 0.5
    dx = xc - 7.0
    ang = np.degrees(np.arctan2(np.abs(dx), yc))
    rad = np.sqrt(dx ** 2 + yc ** 2)
    # conservative ("safe") sector cone: robust to narrow / squeezed sectors
    safe = np.clip((33.0 - ang) / 8.0, 0, 1) * np.clip((14.8 - rad) / 1.5, 0, 1)

    def box(r0, r1, c0, c1):
        return (ii >= r0) & (ii <= r1) & (jj >= c0) & (jj <= c1)

    regs = [
        box(2, 12, 0, 13),     # 0 CORE
        box(4, 8, 6, 7),       # 1 centre strip (same rows as side strips)
        box(4, 8, 4, 5),       # 2 side strip left
        box(4, 8, 8, 9),       # 3 side strip right
        box(3, 6, 3, 5),       # 4 upper-left quadrant
        box(3, 6, 8, 10),      # 5 upper-right quadrant
        box(8, 11, 3, 5),      # 6 lower-left quadrant
        box(3, 11, 4, 9),      # 7 central block (global orientation)
        box(8, 11, 8, 10),     # 8 lower-right quadrant
        box(6, 8, 3, 5),       # 9 equator left
        box(6, 8, 8, 10),      # 10 equator right
        box(6, 8, 6, 7),       # 11 equator centre
        box(2, 5, 6, 7),       # 12 centre strip upper (spare)
        box(10, 13, 6, 7),     # 13 centre strip lower (spare)
        box(6, 11, 2, 3),      # 14 outer left (spare)
        box(6, 11, 10, 11),    # 15 outer right (spare)
        box(0, 2, 5, 8),       # 16 near field (spare)
        box(7, 12, 0, 13),     # 17 lower half (spare)
    ]
    assert len(regs) == NR
    for r, m in enumerate(regs):
        w = m.astype(np.float64) * safe
        W["pos_spatial"][:, RLOG + r] = np.log(np.maximum(w, 1e-6)).reshape(-1).astype(f32)
    for m in range(1, 8):
        om = 2 * math.pi * m / 28.0
        W["pos_spatial"][:, SPOS + 2 * (m - 1)] = np.cos(om * ii).reshape(-1)
        W["pos_spatial"][:, SPOS + 2 * (m - 1) + 1] = np.sin(om * ii).reshape(-1)
        W["pos_spatial"][:, SPOS + 14 + 2 * (m - 1)] = np.cos(om * jj).reshape(-1)
        W["pos_spatial"][:, SPOS + 14 + 2 * (m - 1) + 1] = np.sin(om * jj).reshape(-1)
    tt = np.arange(T)
    for k in range(1, 5):
        om = 2 * math.pi * k / 16.0
        W["pos_temporal"][:, TPOS + 2 * (k - 1)] = np.cos(om * tt)
        W["pos_temporal"][:, TPOS + 2 * (k - 1) + 1] = np.sin(om * tt)

    # ---------------- block 0 temporal: temporal mean of all filters, next-frame brightness ----------------
    tq = W["blocks.0.attn_temporal.qkv.weight"]
    tp = W["blocks.0.attn_temporal.proj.weight"]
    for k in range(NF):                       # head 0: uniform attention -> temporal mean
        tq[vr(0, k), RAW + k] = 1.0
        tp[FBAR + k, 0 * DH + k] = 1.0
    for k in range(1, 5):                     # head 1: attend to next frame
        om = 2 * math.pi * k / 16.0
        cch = TPOS + 2 * (k - 1)
        sch = cch + 1
        dc = 2 * (k - 1)
        ds = dc + 1
        g = 24.0
        tq[qr(1, dc), cch] = g * math.cos(om)
        tq[qr(1, dc), sch] = -g * math.sin(om)
        tq[qr(1, ds), sch] = g * math.cos(om)
        tq[qr(1, ds), cch] = g * math.sin(om)
        tq[kr(1, dc), cch] = 1.0
        tq[kr(1, ds), sch] = 1.0
    tq[vr(1, 0), RAW + 0] = 1.0
    tp[BNX, 1 * DH + 0] = 1.0

    # ---------------- block 0 spatial: neighbour patches of the temporal-mean image ----------------
    sq = W["blocks.0.attn_spatial.qkv.weight"]
    sp = W["blocks.0.attn_spatial.proj.weight"]
    offsets = [(0, 1), (1, 0), (1, 1), (1, -1)]
    for h, (di, dj) in enumerate(offsets):
        for m in range(1, 8):
            om = 2 * math.pi * m / 28.0
            for axis, sh in ((0, di), (1, dj)):
                cch = SPOS + 14 * axis + 2 * (m - 1)
                sch = cch + 1
                dc = 14 * axis + 2 * (m - 1)
                ds = dc + 1
                a = om * sh
                g = 24.0
                sq[qr(h, dc), cch] = g * math.cos(a)
                sq[qr(h, dc), sch] = -g * math.sin(a)
                sq[qr(h, ds), sch] = g * math.cos(a)
                sq[qr(h, ds), cch] = g * math.sin(a)
                sq[kr(h, dc), cch] = 1.0
                sq[kr(h, ds), sch] = 1.0
        sq[vr(h, 0), BBAR] = 1.0
        sp[NB + h, h * DH + 0] = 1.0

    # ---------------- block 0 MLP: rectification ----------------
    fc1 = W["blocks.0.fc1.weight"]
    b1 = W["blocks.0.fc1.bias"]
    fc2 = W["blocks.0.fc2.weight"]
    hid = [0]
    GA = 40.0

    def add_abs(in_terms, out_ch, coef):
        for sgn in (1.0, -1.0):
            hh = hid[0]
            for ch, cf in in_terms:
                fc1[hh, ch] += sgn * GA * cf
            fc2[out_ch, hh] += coef / GA
            hid[0] += 1

    EVc, EHc, D1c, D2c, TEXc, DBc, CUc, WAc, MOc, MFc = [NLC + n for n in range(10)]
    # static structure from the temporal-mean image (speckle suppressed)
    for fk, cf in ((1, 1.0), (5, 1.0), (10, 0.5), (11, 0.5)):
        add_abs([(FBAR + fk, 1.0)], EVc, cf)
    add_abs([(NB + 0, 1.0), (BBAR, -1.0)], EVc, 0.7)
    for fk, cf in ((2, 1.0), (6, 1.0), (12, 0.5), (13, 0.5)):
        add_abs([(FBAR + fk, 1.0)], EHc, cf)
    add_abs([(NB + 1, 1.0), (BBAR, -1.0)], EHc, 0.7)
    for fk in (3, 7):
        add_abs([(FBAR + fk, 1.0)], D1c, 1.0)
    add_abs([(NB + 2, 1.0), (BBAR, -1.0)], D1c, 0.7)
    for fk in (4, 8):
        add_abs([(FBAR + fk, 1.0)], D2c, 1.0)
    add_abs([(NB + 3, 1.0), (BBAR, -1.0)], D2c, 0.7)
    # per-frame speckle texture
    for fk in (14, 15):
        add_abs([(RAW + fk, 1.0)], TEXc, 1.0)
    # curvature
    add_abs([(FBAR + 16, 1.0)], CUc, 1.0)
    for fk in (17, 18, 19, 20):
        add_abs([(FBAR + fk, 1.0)], CUc, 0.5)
    # motion amplitude |x(t) - mean_t x| on brightness and edge filters; frame-to-frame change
    add_abs([(RAW + 0, 1.0), (BBAR, -1.0)], MOc, 1.0)
    for fk in (1, 2, 5, 6):
        add_abs([(RAW + fk, 1.0), (FBAR + fk, -1.0)], MOc, 0.5)
    add_abs([(RAW + 0, 1.0), (BNX, -1.0)], MFc, 1.0)
    # dark blob: relu(-centre_surround)
    hh = hid[0]
    fc1[hh, FBAR + 9] = -GA
    fc2[DBc, hh] = 1.0 / GA
    hid[0] += 1
    # wall indicator: clip((Bbar-0.12)/0.2, 0, 1)   (cavity dark, wall bright)
    for thr, sgn in ((0.12, 1.0), (0.32, -1.0)):
        hh = hid[0]
        fc1[hh, BBAR] = GA
        b1[hh] = -GA * thr
        fc2[WAc, hh] = sgn / (GA * 0.2)
        hid[0] += 1

    # ---------------- block 1 temporal: temporal mean of rectified features ----------------
    tq = W["blocks.1.attn_temporal.qkv.weight"]
    tp = W["blocks.1.attn_temporal.proj.weight"]
    for n in range(10):
        tq[vr(0, n), NLC + n] = 1.0
        tp[TM + n, n] = 1.0

    # ---------------- blocks 1-3 spatial: anatomical region pooling ----------------
    for b in (1, 2, 3):
        sq = W["blocks.%d.attn_spatial.qkv.weight" % b]
        sp = W["blocks.%d.attn_spatial.proj.weight" % b]
        for h in range(NH):
            r = (b - 1) * NH + h
            sq[qr(h, 0), CONST] = 8.0
            sq[kr(h, 0), RLOG + r] = 1.0
            sq[vr(h, 0), BBAR] = 1.0
            sp[POOL + r * NPF + 0, h * DH + 0] = 1.0
            for n in range(10):
                sq[vr(h, 1 + n), TM + n] = 1.0
                sp[POOL + r * NPF + 1 + n, h * DH + 1 + n] = 1.0

    # ---------------- block 4 MLP: level-1 evidence (five near-binary features) ----------------
    def Pc(r, f):
        return POOL + r * NPF + f

    fB, fEV, fEH, fD1, fD2, fTEX, fDB, fCU, fWA, fMO, fMF = range(11)

    def delta(r1, r2, s=1.0):
        return [(Pc(r1, fB), s / 0.08), (Pc(r2, fB), -s / 0.08),
                (Pc(r1, fWA), s / 0.3), (Pc(r2, fWA), -s / 0.3)]

    fc1 = W["blocks.4.fc1.weight"]
    b1 = W["blocks.4.fc1.bias"]
    fc2 = W["blocks.4.fc2.weight"]
    b2 = W["blocks.4.fc2.bias"]
    hid = [0]
    GS = 6.0

    def add_sat(e, terms, bias=0.0):
        for off, sgn in ((1.0, 1.0), (-1.0, -1.0)):
            hh = hid[0]
            for ch, cf in terms:
                fc1[hh, ch] += GS * cf
            b1[hh] = GS * (bias + off)
            fc2[EV1 + e, hh] = sgn / GS
            hid[0] += 1
        b2[EV1 + e] += -1.0

    tE = 0.02
    kR = 1.25
    # H: central block dominated by horizontal walls (parasternal) vs not (apical)
    add_sat(0, [(Pc(7, fEH), 1 / tE), (Pc(7, fEV), -kR / tE)])
    # K: tangential (ring-like) pattern of diagonal wall orientation in the four quadrants
    tK = 0.005
    thK = 0.02
    termsK = []
    for r, s in ((4, 1.0), (5, -1.0), (6, -1.0), (8, 1.0)):
        termsK.append((Pc(r, fD1), (s - thK) / tK))
        termsK.append((Pc(r, fD2), (-s - thK) / tK))
    add_sat(1, termsK)
    # E: equatorial closure - lateral regions at mid depth brighter than the centre
    add_sat(2, delta(9, 11, 1.5) + delta(10, 11, 1.5))
    # S: centre strip brighter than side strips, same rows (central septum)
    add_sat(3, delta(1, 2, 1.5) + delta(1, 3, 1.5))
    # Q: lower-right brighter than lower-left (signed asymmetry)
    add_sat(4, delta(8, 6, 3.0))

    # ---------------- block 5 MLP: level-2 conjunction cells ----------------
    fc1 = W["blocks.5.fc1.weight"]
    b1 = W["blocks.5.fc1.bias"]
    fc2 = W["blocks.5.fc2.weight"]
    eH, eK, eE, eS, eQ = 0, 1, 2, 3, 4
    conj = [
        ([(eK, 1.0), (eE, 1.0), (eH, 1.0)], -2.0),     # 0 parasternal, K+ E+  -> PSAX
        ([(eK, -1.0), (eE, -1.0), (eH, 1.0)], -2.0),   # 1 parasternal, K- E-  -> PLAX
        ([(eK, 1.0), (eE, -1.0), (eH, 1.0)], -2.0),    # 2 parasternal, K+ E-  -> probe cell (A2C label)
        ([(eK, -1.0), (eE, 1.0), (eH, 1.0)], -2.0),    # 3 parasternal, K- E+  -> probe cell (A3C label)
        ([(eS, 1.0), (eH, -1.0)], -1.0),               # 4 apical, septum      -> A4C
        ([(eS, -1.0), (eQ, 1.0), (eH, -1.0)], -2.0),   # 5 apical, no septum, right-heavy -> A3C
        ([(eS, -1.0), (eQ, -1.0), (eH, -1.0)], -2.0),  # 6 apical, no septum, not right-heavy -> A2C
    ]
    assert len(conj) == N2
    for n, (terms, bias) in enumerate(conj):
        for e, cf in terms:
            fc1[n, EV1 + e] = GS * cf
        b1[n] = GS * bias
        fc2[EV2 + n, n] = 1.0 / GS

    # ---------------- classification head: hierarchical, balanced (zero bias) ----------------
    # classes: 0=A2C, 1=A3C, 2=A4C, 3=PSAX, 4=PLAX
    hw = np.zeros((5, D), dtype=np.float64)
    CW = 4.0
    hw[3, EV2 + 0] = CW
    hw[4, EV2 + 1] = CW
    hw[0, EV2 + 2] = CW
    hw[1, EV2 + 3] = CW
    hw[2, EV2 + 4] = CW
    hw[1, EV2 + 5] = CW
    hw[0, EV2 + 6] = CW
    # soft fallback consistent with the hierarchy (used when features are not saturated)
    hw[:, EV1 + eH] = [-0.6, -0.6, -0.6, 0.6, 0.6]
    hw[3, EV1 + eK] = 0.3
    hw[4, EV1 + eK] = -0.3
    hw[3, EV1 + eE] = 0.3
    hw[4, EV1 + eE] = -0.3
    hw[:, EV1 + eS] += np.array([-0.2, -0.2, 0.4, 0.0, 0.0])
    hw[0, EV1 + eQ] = -0.3
    hw[1, EV1 + eQ] = 0.3
    W["heads.views.weight"] = hw.astype(f32)
    W["heads.views.bias"] = np.zeros((5,), f32)

    out = {}
    for k_, a in W.items():
        a = np.nan_to_num(np.asarray(a, dtype=f32))
        out[k_] = np.ascontiguousarray(a)
    return out
```

</details>

## Round 3

<details><summary>Prompt</summary>

Results of round 2 (you have 3 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `views`: balanced accuracy 0.360 (chance 0.200), accuracy 0.360
class            recall    clips you assigned to it
A2C               0.383                          90
A3C               0.200                          30
A4C               0.617                          97
PSAX Mitral       0.567                          78
PLAX Standard     0.033                           5
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        23             7            26             4             0
A3C                        15            12            26             7             0
A4C                        11             8            37             4             0
PSAX Mitral                13             3             7            34             3
PLAX Standard              28             0             1            29             2

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import math
import numpy as np


def build_weights():
    D, NH, DH, FF, GR, T, NBLK = 384, 6, 64, 1536, 14, 16, 12
    f32 = np.float32

    # ---------------- residual-stream channel layout ----------------
    cur = [0]

    def alloc(n):
        s = cur[0]
        cur[0] += n
        return s

    NF, NR, NPF = 21, 18, 11
    N1, N2 = 5, 6
    RAW = alloc(NF)          # per-frame within-patch filter responses
    CONST = alloc(1)         # constant 1
    RLOG = alloc(NR)         # log region masks (keys of region-pooling attention)
    SPOS = alloc(28)         # 2D sinusoidal position code (neighbour attention)
    TPOS = alloc(8)          # temporal sinusoidal code
    FBAR = alloc(NF)         # temporal means of all filters (FBAR+0 = mean brightness)
    BNX = alloc(1)           # next-frame brightness
    NB = alloc(4)            # neighbour-patch mean brightness (right, down, down-right, down-left)
    NLC = alloc(10)          # rectified features
    TM = alloc(10)           # temporal means of rectified features
    POOL = alloc(NR * NPF)   # region-pooled features
    EV1 = alloc(N1)          # level-1 evidence (H, H2, S, C1, X)
    EV2 = alloc(N2)          # level-2 conjunction cells
    assert cur[0] <= D
    BBAR = FBAR + 0

    W = {}
    W["pos_spatial"] = np.zeros((GR * GR, D), f32)
    W["pos_temporal"] = np.zeros((T, D), f32)
    W["patch_embed.weight"] = np.zeros((D, 256), f32)
    W["patch_embed.bias"] = np.zeros((D,), f32)
    for b in range(NBLK):
        p = "blocks.%d." % b
        for a in ("attn_temporal", "attn_spatial"):
            W[p + a + ".qkv.weight"] = np.zeros((3 * D, D), f32)
            W[p + a + ".qkv.bias"] = np.zeros((3 * D,), f32)
            W[p + a + ".proj.weight"] = np.zeros((D, D), f32)
            W[p + a + ".proj.bias"] = np.zeros((D,), f32)
        W[p + "fc1.weight"] = np.zeros((FF, D), f32)
        W[p + "fc1.bias"] = np.zeros((FF,), f32)
        W[p + "fc2.weight"] = np.zeros((D, FF), f32)
        W[p + "fc2.bias"] = np.zeros((D,), f32)

    def qr(h, d):
        return h * DH + d

    def kr(h, d):
        return D + h * DH + d

    def vr(h, d):
        return 2 * D + h * DH + d

    # ---------------- patch embedding: diverse within-patch filters ----------------
    u, v = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    y = u - 7.5
    x = v - 7.5

    def zn(f):
        f = np.asarray(f, dtype=np.float64)
        f = f - f.mean()
        return f / (np.abs(f).sum() / 2.0)

    def band(cond):
        return zn(np.where(cond, 1.0, -1.0))

    rr = np.sqrt(x ** 2 + y ** 2)
    filt = [
        np.ones((16, 16)) / 256.0,                       # 0 mean brightness
        zn(np.sign(x)), zn(np.sign(y)),                  # 1,2 odd edges (vertical / horizontal walls)
        zn(np.sign(x + y)), zn(np.sign(x - y)),          # 3,4 odd edges ("/" and "\" walls)
        band(np.abs(x) < 4), band(np.abs(y) < 4),        # 5,6 ridges (vertical / horizontal)
        band(np.abs(x + y) < 5.66), band(np.abs(x - y) < 5.66),  # 7,8 diagonal ridges
        band((np.abs(x) < 4) & (np.abs(y) < 4)),         # 9 centre-surround
        zn(np.cos(np.pi * x / 4)), zn(np.sin(np.pi * x / 4)),    # 10,11 fine x Gabors
        zn(np.cos(np.pi * y / 4)), zn(np.sin(np.pi * y / 4)),    # 12,13 fine y Gabors
        zn((-1.0) ** ((u // 2) + (v // 2))),             # 14 speckle (2px)
        zn((-1.0) ** ((u // 4) + (v // 4))),             # 15 speckle (4px)
        band((rr >= 3.5) & (rr <= 6.5)),                 # 16 ring
    ]
    for (y0, x0) in ((14.0, 0.0), (-14.0, 0.0), (0.0, 14.0), (0.0, -14.0)):  # 17-20 arcs
        dd = np.sqrt((y - y0) ** 2 + (x - x0) ** 2)
        filt.append(band(np.abs(dd - 14.0) < 2.5))
    assert len(filt) == NF
    for k, f in enumerate(filt):
        W["patch_embed.weight"][RAW + k, :] = f.reshape(-1).astype(f32)
    W["patch_embed.bias"][CONST] = 1.0

    # ---------------- positional encodings ----------------
    ii, jj = np.meshgrid(np.arange(GR), np.arange(GR), indexing="ij")
    yc = ii + 0.5
    xc = jj + 0.5
    dx = xc - 7.0
    ang = np.degrees(np.arctan2(np.abs(dx), yc))
    rad = np.sqrt(dx ** 2 + yc ** 2)
    # conservative ("safe") sector cone: robust to narrow / squeezed sectors
    safe = np.clip((33.0 - ang) / 8.0, 0, 1) * np.clip((14.8 - rad) / 1.5, 0, 1)

    def box(r0, r1, c0, c1):
        return (ii >= r0) & (ii <= r1) & (jj >= c0) & (jj <= c1)

    regs = [
        box(2, 12, 0, 13),                     # 0 CORE
        box(4, 8, 6, 7),                       # 1 centre strip
        box(4, 8, 4, 5),                       # 2 side strip left
        box(4, 8, 8, 9),                       # 3 side strip right
        box(4, 8, 5, 5) | box(4, 8, 8, 8),     # 4 columns immediately next to the centre strip
        box(3, 6, 8, 10),                      # 5 upper-right quadrant (spare)
        box(8, 11, 3, 5),                      # 6 lower-left quadrant
        box(3, 11, 4, 9),                      # 7 central block (global orientation)
        box(8, 11, 8, 10),                     # 8 lower-right quadrant
        box(6, 8, 3, 5),                       # 9 equator left
        box(6, 8, 8, 10),                      # 10 equator right
        box(6, 8, 6, 7),                       # 11 equator centre
        box(2, 5, 6, 7),                       # 12 centre strip upper (spare)
        box(10, 13, 6, 7),                     # 13 centre strip lower (spare)
        box(6, 11, 2, 3),                      # 14 outer left (spare)
        box(6, 11, 10, 11),                    # 15 outer right (spare)
        box(0, 2, 5, 8),                       # 16 near field (spare)
        box(3, 6, 3, 5),                       # 17 upper-left quadrant (spare)
    ]
    assert len(regs) == NR
    for r, m in enumerate(regs):
        w = m.astype(np.float64) * safe
        W["pos_spatial"][:, RLOG + r] = np.log(np.maximum(w, 1e-6)).reshape(-1).astype(f32)
    for m in range(1, 8):
        om = 2 * math.pi * m / 28.0
        W["pos_spatial"][:, SPOS + 2 * (m - 1)] = np.cos(om * ii).reshape(-1)
        W["pos_spatial"][:, SPOS + 2 * (m - 1) + 1] = np.sin(om * ii).reshape(-1)
        W["pos_spatial"][:, SPOS + 14 + 2 * (m - 1)] = np.cos(om * jj).reshape(-1)
        W["pos_spatial"][:, SPOS + 14 + 2 * (m - 1) + 1] = np.sin(om * jj).reshape(-1)
    tt = np.arange(T)
    for k in range(1, 5):
        om = 2 * math.pi * k / 16.0
        W["pos_temporal"][:, TPOS + 2 * (k - 1)] = np.cos(om * tt)
        W["pos_temporal"][:, TPOS + 2 * (k - 1) + 1] = np.sin(om * tt)

    # ---------------- block 0 temporal: temporal mean of all filters, next-frame brightness ----------------
    tq = W["blocks.0.attn_temporal.qkv.weight"]
    tp = W["blocks.0.attn_temporal.proj.weight"]
    for k in range(NF):                       # head 0: uniform attention -> temporal mean
        tq[vr(0, k), RAW + k] = 1.0
        tp[FBAR + k, 0 * DH + k] = 1.0
    for k in range(1, 5):                     # head 1: attend to next frame
        om = 2 * math.pi * k / 16.0
        cch = TPOS + 2 * (k - 1)
        sch = cch + 1
        dc = 2 * (k - 1)
        ds = dc + 1
        g = 24.0
        tq[qr(1, dc), cch] = g * math.cos(om)
        tq[qr(1, dc), sch] = -g * math.sin(om)
        tq[qr(1, ds), sch] = g * math.cos(om)
        tq[qr(1, ds), cch] = g * math.sin(om)
        tq[kr(1, dc), cch] = 1.0
        tq[kr(1, ds), sch] = 1.0
    tq[vr(1, 0), RAW + 0] = 1.0
    tp[BNX, 1 * DH + 0] = 1.0

    # ---------------- block 0 spatial: neighbour patches of the temporal-mean image ----------------
    sq = W["blocks.0.attn_spatial.qkv.weight"]
    sp = W["blocks.0.attn_spatial.proj.weight"]
    offsets = [(0, 1), (1, 0), (1, 1), (1, -1)]
    for h, (di, dj) in enumerate(offsets):
        for m in range(1, 8):
            om = 2 * math.pi * m / 28.0
            for axis, sh in ((0, di), (1, dj)):
                cch = SPOS + 14 * axis + 2 * (m - 1)
                sch = cch + 1
                dc = 14 * axis + 2 * (m - 1)
                ds = dc + 1
                a = om * sh
                g = 24.0
                sq[qr(h, dc), cch] = g * math.cos(a)
                sq[qr(h, dc), sch] = -g * math.sin(a)
                sq[qr(h, ds), sch] = g * math.cos(a)
                sq[qr(h, ds), cch] = g * math.sin(a)
                sq[kr(h, dc), cch] = 1.0
                sq[kr(h, ds), sch] = 1.0
        sq[vr(h, 0), BBAR] = 1.0
        sp[NB + h, h * DH + 0] = 1.0

    # ---------------- block 0 MLP: rectification ----------------
    fc1 = W["blocks.0.fc1.weight"]
    b1 = W["blocks.0.fc1.bias"]
    fc2 = W["blocks.0.fc2.weight"]
    hid = [0]
    GA = 40.0

    def add_abs(in_terms, out_ch, coef):
        for sgn in (1.0, -1.0):
            hh = hid[0]
            for ch, cf in in_terms:
                fc1[hh, ch] += sgn * GA * cf
            fc2[out_ch, hh] += coef / GA
            hid[0] += 1

    EVc, EHc, D1c, D2c, TEXc, DBc, CUc, WAc, MOc, MFc = [NLC + n for n in range(10)]
    # static structure from the temporal-mean image (speckle suppressed)
    for fk, cf in ((1, 1.0), (5, 1.0), (10, 0.5), (11, 0.5)):
        add_abs([(FBAR + fk, 1.0)], EVc, cf)
    add_abs([(NB + 0, 1.0), (BBAR, -1.0)], EVc, 0.7)
    for fk, cf in ((2, 1.0), (6, 1.0), (12, 0.5), (13, 0.5)):
        add_abs([(FBAR + fk, 1.0)], EHc, cf)
    add_abs([(NB + 1, 1.0), (BBAR, -1.0)], EHc, 0.7)
    for fk in (3, 7):
        add_abs([(FBAR + fk, 1.0)], D1c, 1.0)
    add_abs([(NB + 2, 1.0), (BBAR, -1.0)], D1c, 0.7)
    for fk in (4, 8):
        add_abs([(FBAR + fk, 1.0)], D2c, 1.0)
    add_abs([(NB + 3, 1.0), (BBAR, -1.0)], D2c, 0.7)
    # per-frame speckle texture
    for fk in (14, 15):
        add_abs([(RAW + fk, 1.0)], TEXc, 1.0)
    # curvature
    add_abs([(FBAR + 16, 1.0)], CUc, 1.0)
    for fk in (17, 18, 19, 20):
        add_abs([(FBAR + fk, 1.0)], CUc, 0.5)
    # motion amplitude |x(t) - mean_t x| on brightness and edge filters; frame-to-frame change
    add_abs([(RAW + 0, 1.0), (BBAR, -1.0)], MOc, 1.0)
    for fk in (1, 2, 5, 6):
        add_abs([(RAW + fk, 1.0), (FBAR + fk, -1.0)], MOc, 0.5)
    add_abs([(RAW + 0, 1.0), (BNX, -1.0)], MFc, 1.0)
    # dark blob: relu(-centre_surround)
    hh = hid[0]
    fc1[hh, FBAR + 9] = -GA
    fc2[DBc, hh] = 1.0 / GA
    hid[0] += 1
    # wall indicator: clip((Bbar-0.12)/0.2, 0, 1)   (cavity dark, wall bright)
    for thr, sgn in ((0.12, 1.0), (0.32, -1.0)):
        hh = hid[0]
        fc1[hh, BBAR] = GA
        b1[hh] = -GA * thr
        fc2[WAc, hh] = sgn / (GA * 0.2)
        hid[0] += 1

    # ---------------- block 1 temporal: temporal mean of rectified features ----------------
    tq = W["blocks.1.attn_temporal.qkv.weight"]
    tp = W["blocks.1.attn_temporal.proj.weight"]
    for n in range(10):
        tq[vr(0, n), NLC + n] = 1.0
        tp[TM + n, n] = 1.0

    # ---------------- blocks 1-3 spatial: anatomical region pooling ----------------
    for b in (1, 2, 3):
        sq = W["blocks.%d.attn_spatial.qkv.weight" % b]
        sp = W["blocks.%d.attn_spatial.proj.weight" % b]
        for h in range(NH):
            r = (b - 1) * NH + h
            sq[qr(h, 0), CONST] = 8.0
            sq[kr(h, 0), RLOG + r] = 1.0
            sq[vr(h, 0), BBAR] = 1.0
            sp[POOL + r * NPF + 0, h * DH + 0] = 1.0
            for n in range(10):
                sq[vr(h, 1 + n), TM + n] = 1.0
                sp[POOL + r * NPF + 1 + n, h * DH + 1 + n] = 1.0

    # ---------------- block 4 MLP: level-1 evidence (five near-binary features) ----------------
    def Pc(r, f):
        return POOL + r * NPF + f

    fB, fEV, fEH, fD1, fD2, fTEX, fDB, fCU, fWA, fMO, fMF = range(11)

    def delta(r1, r2, s=1.0):
        return [(Pc(r1, fB), s / 0.08), (Pc(r2, fB), -s / 0.08),
                (Pc(r1, fWA), s / 0.3), (Pc(r2, fWA), -s / 0.3)]

    fc1 = W["blocks.4.fc1.weight"]
    b1 = W["blocks.4.fc1.bias"]
    fc2 = W["blocks.4.fc2.weight"]
    b2 = W["blocks.4.fc2.bias"]
    hid = [0]
    GS = 6.0

    def add_sat(e, terms, bias=0.0):
        for off, sgn in ((1.0, 1.0), (-1.0, -1.0)):
            hh = hid[0]
            for ch, cf in terms:
                fc1[hh, ch] += GS * cf
            b1[hh] = GS * (bias + off)
            fc2[EV1 + e, hh] = sgn / GS
            hid[0] += 1
        b2[EV1 + e] += -1.0

    tE = 0.02
    eH, eH2, eS, eC, eX = 0, 1, 2, 3, 4
    # H: horizontal walls dominate the central block by 1.25x (parasternal vs apical)
    add_sat(eH, [(Pc(7, fEH), 1 / tE), (Pc(7, fEV), -1.25 / tE)])
    # H2: horizontal walls dominate by 2x (long-axis layers rather than short-axis ring)
    add_sat(eH2, [(Pc(7, fEH), 1 / tE), (Pc(7, fEV), -2.0 / tE)])
    # S: centre strip brighter than side strips (central septum) - unchanged from last round
    add_sat(eS, delta(1, 2, 1.5) + delta(1, 3, 1.5))
    # C1: centre strip brighter than the columns immediately next to it (narrow septum test)
    add_sat(eC, delta(1, 4, 3.0))
    # X: "\"-oriented walls dominate "/"-oriented walls in the lower-right quadrant (aortic root)
    add_sat(eX, [(Pc(8, fD2), 1 / 0.005), (Pc(8, fD1), -1 / 0.005)])

    # ---------------- block 5 MLP: level-2 conjunction cells ----------------
    fc1 = W["blocks.5.fc1.weight"]
    b1 = W["blocks.5.fc1.bias"]
    fc2 = W["blocks.5.fc2.weight"]
    conj = [
        ([(eH, 1.0), (eH2, -1.0)], -1.0),               # 0 parasternal, moderate dominance -> PSAX
        ([(eH, 1.0), (eH2, 1.0)], -1.0),                # 1 parasternal, strong dominance   -> PLAX
        ([(eS, 1.0), (eC, 1.0), (eH, -1.0)], -2.0),     # 2 apical, both septum cues        -> A4C
        ([(eS, 1.0), (eC, -1.0), (eH, -1.0)], -2.0),    # 3 apical, S+ but C1-  (probe cell -> A3C label)
        ([(eS, -1.0), (eX, 1.0), (eH, -1.0)], -2.0),    # 4 apical, no septum, X+           -> A3C
        ([(eS, -1.0), (eX, -1.0), (eH, -1.0)], -2.0),   # 5 apical, no septum, X-           -> A2C
    ]
    assert len(conj) == N2
    for n, (terms, bias) in enumerate(conj):
        for e, cf in terms:
            fc1[n, EV1 + e] = GS * cf
        b1[n] = GS * bias
        fc2[EV2 + n, n] = 1.0 / GS

    # ---------------- classification head: hierarchical, zero bias ----------------
    # classes: 0=A2C, 1=A3C, 2=A4C, 3=PSAX, 4=PLAX
    hw = np.zeros((5, D), dtype=np.float64)
    CW = 4.0
    hw[3, EV2 + 0] = CW
    hw[4, EV2 + 1] = CW
    hw[2, EV2 + 2] = CW
    hw[1, EV2 + 3] = CW
    hw[1, EV2 + 4] = CW
    hw[0, EV2 + 5] = CW
    # soft fallback consistent with the hierarchy (used only when features are not saturated)
    hw[:, EV1 + eH] = [-0.6, -0.6, -0.6, 0.6, 0.6]
    hw[3, EV1 + eH2] = -0.3
    hw[4, EV1 + eH2] = 0.3
    hw[:, EV1 + eS] += np.array([-0.2, -0.2, 0.4, 0.0, 0.0])
    hw[2, EV1 + eC] = 0.2
    hw[0, EV1 + eX] = -0.3
    hw[1, EV1 + eX] = 0.3
    W["heads.views.weight"] = hw.astype(f32)
    W["heads.views.bias"] = np.zeros((5,), f32)

    out = {}
    for k_, a in W.items():
        a = np.nan_to_num(np.asarray(a, dtype=f32))
        out[k_] = np.ascontiguousarray(a)
    return out
```

This round keeps the cues that the round 2 probe showed carry signal, drops the one that did not, and tests three new cues. I have not run the code.

**What round 2 showed**
- **Stage 1 still works:** only 15 of 180 apical clips were sent to the parasternal branch.
- **K is useless:** the ring-pattern cue fired for almost every PSAX and PLAX clip, which is why PLAX recall collapsed to 2 of 60. It is removed.
- **E is weak but real:** "lateral brighter than centre" was positive for roughly three-quarters of PSAX clips and half of PLAX clips. It is not used in this round's head; I plan to combine it with the new cue next round.
- **S is weak:** the septum cue was positive for about 66% of A4C clips and about 47% of A2C/A3C clips.
- **Q is weak:** among clips without a septum, lower-right-brighter was positive for 23% of A2C and 44% of A3C.

**What this round does**
- **PSAX versus PLAX:** a stronger version of the cue that already works. PLAX now requires horizontal walls to dominate by 2×; clips between 1.25× and 2× go to PSAX. The 2× threshold is my estimate from round 1, where about 22% of PSAX and 3% of PLAX clips fell below 1.25×.
- **A4C:** requires both the old septum cue S and a new narrower one, C1 (centre strip versus the columns immediately beside it).
- **A2C versus A3C:** a new cue X replaces Q, testing whether "\"-oriented walls dominate in the lower-right quadrant, where I expect the aortic root in A3C.

**Still partly a probe.** Apical clips where S fires but C1 does not are labelled A3C. That assignment is arbitrary, chosen so I can recover how S and C1 co-occur from the next confusion matrix using last round's S counts. It should cost little, since apical accuracy was only about 40% anyway.


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.493 (chance 0.200), accuracy 0.493
class            recall    clips you assigned to it
A2C               0.267                          37
A3C               0.367                          47
A4C               0.517                          78
PSAX Mitral       0.717                          91
PLAX Standard     0.600                          47
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        16            19            20             4             1
A3C                         8            22            20            10             0
A4C                        13             5            31            11             0
PSAX Mitral                 0             1             6            43            10
PLAX Standard               0             0             1            23            36
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import math
import numpy as np


def build_weights():
    D, NH, DH, FF, GR, T, NBLK = 384, 6, 64, 1536, 14, 16, 12
    f32 = np.float32

    # ---------------- residual-stream channel layout ----------------
    cur = [0]

    def alloc(n):
        s = cur[0]
        cur[0] += n
        return s

    NF, NR, NPF = 21, 18, 11
    N1, N2 = 5, 6
    RAW = alloc(NF)          # per-frame within-patch filter responses
    CONST = alloc(1)         # constant 1
    RLOG = alloc(NR)         # log region masks (keys of region-pooling attention)
    SPOS = alloc(28)         # 2D sinusoidal position code (neighbour attention)
    TPOS = alloc(8)          # temporal sinusoidal code
    FBAR = alloc(NF)         # temporal means of all filters (FBAR+0 = mean brightness)
    BNX = alloc(1)           # next-frame brightness
    NB = alloc(4)            # neighbour-patch mean brightness (right, down, down-right, down-left)
    NLC = alloc(10)          # rectified features
    TM = alloc(10)           # temporal means of rectified features
    POOL = alloc(NR * NPF)   # region-pooled features
    EV1 = alloc(N1)          # level-1 evidence (H, H2, S, C1, X)
    EV2 = alloc(N2)          # level-2 conjunction cells
    assert cur[0] <= D
    BBAR = FBAR + 0

    W = {}
    W["pos_spatial"] = np.zeros((GR * GR, D), f32)
    W["pos_temporal"] = np.zeros((T, D), f32)
    W["patch_embed.weight"] = np.zeros((D, 256), f32)
    W["patch_embed.bias"] = np.zeros((D,), f32)
    for b in range(NBLK):
        p = "blocks.%d." % b
        for a in ("attn_temporal", "attn_spatial"):
            W[p + a + ".qkv.weight"] = np.zeros((3 * D, D), f32)
            W[p + a + ".qkv.bias"] = np.zeros((3 * D,), f32)
            W[p + a + ".proj.weight"] = np.zeros((D, D), f32)
            W[p + a + ".proj.bias"] = np.zeros((D,), f32)
        W[p + "fc1.weight"] = np.zeros((FF, D), f32)
        W[p + "fc1.bias"] = np.zeros((FF,), f32)
        W[p + "fc2.weight"] = np.zeros((D, FF), f32)
        W[p + "fc2.bias"] = np.zeros((D,), f32)

    def qr(h, d):
        return h * DH + d

    def kr(h, d):
        return D + h * DH + d

    def vr(h, d):
        return 2 * D + h * DH + d

    # ---------------- patch embedding: diverse within-patch filters ----------------
    u, v = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    y = u - 7.5
    x = v - 7.5

    def zn(f):
        f = np.asarray(f, dtype=np.float64)
        f = f - f.mean()
        return f / (np.abs(f).sum() / 2.0)

    def band(cond):
        return zn(np.where(cond, 1.0, -1.0))

    rr = np.sqrt(x ** 2 + y ** 2)
    filt = [
        np.ones((16, 16)) / 256.0,                       # 0 mean brightness
        zn(np.sign(x)), zn(np.sign(y)),                  # 1,2 odd edges (vertical / horizontal walls)
        zn(np.sign(x + y)), zn(np.sign(x - y)),          # 3,4 odd edges ("/" and "\" walls)
        band(np.abs(x) < 4), band(np.abs(y) < 4),        # 5,6 ridges (vertical / horizontal)
        band(np.abs(x + y) < 5.66), band(np.abs(x - y) < 5.66),  # 7,8 diagonal ridges
        band((np.abs(x) < 4) & (np.abs(y) < 4)),         # 9 centre-surround
        zn(np.cos(np.pi * x / 4)), zn(np.sin(np.pi * x / 4)),    # 10,11 fine x Gabors
        zn(np.cos(np.pi * y / 4)), zn(np.sin(np.pi * y / 4)),    # 12,13 fine y Gabors
        zn((-1.0) ** ((u // 2) + (v // 2))),             # 14 speckle (2px)
        zn((-1.0) ** ((u // 4) + (v // 4))),             # 15 speckle (4px)
        band((rr >= 3.5) & (rr <= 6.5)),                 # 16 ring
    ]
    for (y0, x0) in ((14.0, 0.0), (-14.0, 0.0), (0.0, 14.0), (0.0, -14.0)):  # 17-20 arcs
        dd = np.sqrt((y - y0) ** 2 + (x - x0) ** 2)
        filt.append(band(np.abs(dd - 14.0) < 2.5))
    assert len(filt) == NF
    for k, f in enumerate(filt):
        W["patch_embed.weight"][RAW + k, :] = f.reshape(-1).astype(f32)
    W["patch_embed.bias"][CONST] = 1.0

    # ---------------- positional encodings ----------------
    ii, jj = np.meshgrid(np.arange(GR), np.arange(GR), indexing="ij")
    yc = ii + 0.5
    xc = jj + 0.5
    dx = xc - 7.0
    ang = np.degrees(np.arctan2(np.abs(dx), yc))
    rad = np.sqrt(dx ** 2 + yc ** 2)
    # conservative ("safe") sector cone: robust to narrow / squeezed sectors
    safe = np.clip((33.0 - ang) / 8.0, 0, 1) * np.clip((14.8 - rad) / 1.5, 0, 1)

    def box(r0, r1, c0, c1):
        return (ii >= r0) & (ii <= r1) & (jj >= c0) & (jj <= c1)

    regs = [
        box(2, 12, 0, 13),                     # 0 CORE
        box(4, 8, 6, 7),                       # 1 centre strip
        box(4, 8, 4, 5),                       # 2 side strip left
        box(4, 8, 8, 9),                       # 3 side strip right
        box(4, 8, 5, 5) | box(4, 8, 8, 8),     # 4 columns immediately next to the centre strip
        box(3, 6, 8, 10),                      # 5 upper-right quadrant (spare)
        box(8, 11, 3, 5),                      # 6 lower-left quadrant
        box(3, 11, 4, 9),                      # 7 central block (global orientation)
        box(8, 11, 8, 10),                     # 8 lower-right quadrant
        box(6, 8, 3, 5),                       # 9 equator left
        box(6, 8, 8, 10),                      # 10 equator right
        box(6, 8, 6, 7),                       # 11 equator centre
        box(2, 5, 6, 7),                       # 12 centre strip upper (spare)
        box(10, 13, 6, 7),                     # 13 centre strip lower (spare)
        box(6, 11, 2, 3),                      # 14 outer left (spare)
        box(6, 11, 10, 11),                    # 15 outer right (spare)
        box(0, 2, 5, 8),                       # 16 near field (spare)
        box(3, 6, 3, 5),                       # 17 upper-left quadrant (spare)
    ]
    assert len(regs) == NR
    for r, m in enumerate(regs):
        w = m.astype(np.float64) * safe
        W["pos_spatial"][:, RLOG + r] = np.log(np.maximum(w, 1e-6)).reshape(-1).astype(f32)
    for m in range(1, 8):
        om = 2 * math.pi * m / 28.0
        W["pos_spatial"][:, SPOS + 2 * (m - 1)] = np.cos(om * ii).reshape(-1)
        W["pos_spatial"][:, SPOS + 2 * (m - 1) + 1] = np.sin(om * ii).reshape(-1)
        W["pos_spatial"][:, SPOS + 14 + 2 * (m - 1)] = np.cos(om * jj).reshape(-1)
        W["pos_spatial"][:, SPOS + 14 + 2 * (m - 1) + 1] = np.sin(om * jj).reshape(-1)
    tt = np.arange(T)
    for k in range(1, 5):
        om = 2 * math.pi * k / 16.0
        W["pos_temporal"][:, TPOS + 2 * (k - 1)] = np.cos(om * tt)
        W["pos_temporal"][:, TPOS + 2 * (k - 1) + 1] = np.sin(om * tt)

    # ---------------- block 0 temporal: temporal mean of all filters, next-frame brightness ----------------
    tq = W["blocks.0.attn_temporal.qkv.weight"]
    tp = W["blocks.0.attn_temporal.proj.weight"]
    for k in range(NF):                       # head 0: uniform attention -> temporal mean
        tq[vr(0, k), RAW + k] = 1.0
        tp[FBAR + k, 0 * DH + k] = 1.0
    for k in range(1, 5):                     # head 1: attend to next frame
        om = 2 * math.pi * k / 16.0
        cch = TPOS + 2 * (k - 1)
        sch = cch + 1
        dc = 2 * (k - 1)
        ds = dc + 1
        g = 24.0
        tq[qr(1, dc), cch] = g * math.cos(om)
        tq[qr(1, dc), sch] = -g * math.sin(om)
        tq[qr(1, ds), sch] = g * math.cos(om)
        tq[qr(1, ds), cch] = g * math.sin(om)
        tq[kr(1, dc), cch] = 1.0
        tq[kr(1, ds), sch] = 1.0
    tq[vr(1, 0), RAW + 0] = 1.0
    tp[BNX, 1 * DH + 0] = 1.0

    # ---------------- block 0 spatial: neighbour patches of the temporal-mean image ----------------
    sq = W["blocks.0.attn_spatial.qkv.weight"]
    sp = W["blocks.0.attn_spatial.proj.weight"]
    offsets = [(0, 1), (1, 0), (1, 1), (1, -1)]
    for h, (di, dj) in enumerate(offsets):
        for m in range(1, 8):
            om = 2 * math.pi * m / 28.0
            for axis, sh in ((0, di), (1, dj)):
                cch = SPOS + 14 * axis + 2 * (m - 1)
                sch = cch + 1
                dc = 14 * axis + 2 * (m - 1)
                ds = dc + 1
                a = om * sh
                g = 24.0
                sq[qr(h, dc), cch] = g * math.cos(a)
                sq[qr(h, dc), sch] = -g * math.sin(a)
                sq[qr(h, ds), sch] = g * math.cos(a)
                sq[qr(h, ds), cch] = g * math.sin(a)
                sq[kr(h, dc), cch] = 1.0
                sq[kr(h, ds), sch] = 1.0
        sq[vr(h, 0), BBAR] = 1.0
        sp[NB + h, h * DH + 0] = 1.0

    # ---------------- block 0 MLP: rectification ----------------
    fc1 = W["blocks.0.fc1.weight"]
    b1 = W["blocks.0.fc1.bias"]
    fc2 = W["blocks.0.fc2.weight"]
    hid = [0]
    GA = 40.0

    def add_abs(in_terms, out_ch, coef):
        for sgn in (1.0, -1.0):
            hh = hid[0]
            for ch, cf in in_terms:
                fc1[hh, ch] += sgn * GA * cf
            fc2[out_ch, hh] += coef / GA
            hid[0] += 1

    EVc, EHc, D1c, D2c, TEXc, DBc, CUc, WAc, MOc, MFc = [NLC + n for n in range(10)]
    # static structure from the temporal-mean image (speckle suppressed)
    for fk, cf in ((1, 1.0), (5, 1.0), (10, 0.5), (11, 0.5)):
        add_abs([(FBAR + fk, 1.0)], EVc, cf)
    add_abs([(NB + 0, 1.0), (BBAR, -1.0)], EVc, 0.7)
    for fk, cf in ((2, 1.0), (6, 1.0), (12, 0.5), (13, 0.5)):
        add_abs([(FBAR + fk, 1.0)], EHc, cf)
    add_abs([(NB + 1, 1.0), (BBAR, -1.0)], EHc, 0.7)
    for fk in (3, 7):
        add_abs([(FBAR + fk, 1.0)], D1c, 1.0)
    add_abs([(NB + 2, 1.0), (BBAR, -1.0)], D1c, 0.7)
    for fk in (4, 8):
        add_abs([(FBAR + fk, 1.0)], D2c, 1.0)
    add_abs([(NB + 3, 1.0), (BBAR, -1.0)], D2c, 0.7)
    # per-frame speckle texture
    for fk in (14, 15):
        add_abs([(RAW + fk, 1.0)], TEXc, 1.0)
    # curvature
    add_abs([(FBAR + 16, 1.0)], CUc, 1.0)
    for fk in (17, 18, 19, 20):
        add_abs([(FBAR + fk, 1.0)], CUc, 0.5)
    # motion amplitude |x(t) - mean_t x| on brightness and edge filters; frame-to-frame change
    add_abs([(RAW + 0, 1.0), (BBAR, -1.0)], MOc, 1.0)
    for fk in (1, 2, 5, 6):
        add_abs([(RAW + fk, 1.0), (FBAR + fk, -1.0)], MOc, 0.5)
    add_abs([(RAW + 0, 1.0), (BNX, -1.0)], MFc, 1.0)
    # dark blob: relu(-centre_surround)
    hh = hid[0]
    fc1[hh, FBAR + 9] = -GA
    fc2[DBc, hh] = 1.0 / GA
    hid[0] += 1
    # wall indicator: clip((Bbar-0.12)/0.2, 0, 1)   (cavity dark, wall bright)
    for thr, sgn in ((0.12, 1.0), (0.32, -1.0)):
        hh = hid[0]
        fc1[hh, BBAR] = GA
        b1[hh] = -GA * thr
        fc2[WAc, hh] = sgn / (GA * 0.2)
        hid[0] += 1

    # ---------------- block 1 temporal: temporal mean of rectified features ----------------
    tq = W["blocks.1.attn_temporal.qkv.weight"]
    tp = W["blocks.1.attn_temporal.proj.weight"]
    for n in range(10):
        tq[vr(0, n), NLC + n] = 1.0
        tp[TM + n, n] = 1.0

    # ---------------- blocks 1-3 spatial: anatomical region pooling ----------------
    for b in (1, 2, 3):
        sq = W["blocks.%d.attn_spatial.qkv.weight" % b]
        sp = W["blocks.%d.attn_spatial.proj.weight" % b]
        for h in range(NH):
            r = (b - 1) * NH + h
            sq[qr(h, 0), CONST] = 8.0
            sq[kr(h, 0), RLOG + r] = 1.0
            sq[vr(h, 0), BBAR] = 1.0
            sp[POOL + r * NPF + 0, h * DH + 0] = 1.0
            for n in range(10):
                sq[vr(h, 1 + n), TM + n] = 1.0
                sp[POOL + r * NPF + 1 + n, h * DH + 1 + n] = 1.0

    # ---------------- block 4 MLP: level-1 evidence (five near-binary features) ----------------
    def Pc(r, f):
        return POOL + r * NPF + f

    fB, fEV, fEH, fD1, fD2, fTEX, fDB, fCU, fWA, fMO, fMF = range(11)

    def delta(r1, r2, s=1.0):
        return [(Pc(r1, fB), s / 0.08), (Pc(r2, fB), -s / 0.08),
                (Pc(r1, fWA), s / 0.3), (Pc(r2, fWA), -s / 0.3)]

    fc1 = W["blocks.4.fc1.weight"]
    b1 = W["blocks.4.fc1.bias"]
    fc2 = W["blocks.4.fc2.weight"]
    b2 = W["blocks.4.fc2.bias"]
    hid = [0]
    GS = 6.0

    def add_sat(e, terms, bias=0.0):
        for off, sgn in ((1.0, 1.0), (-1.0, -1.0)):
            hh = hid[0]
            for ch, cf in terms:
                fc1[hh, ch] += GS * cf
            b1[hh] = GS * (bias + off)
            fc2[EV1 + e, hh] = sgn / GS
            hid[0] += 1
        b2[EV1 + e] += -1.0

    tE = 0.02
    eH, eH2, eS, eC, eX = 0, 1, 2, 3, 4
    # H: horizontal walls dominate the central block by 1.25x (parasternal vs apical)
    add_sat(eH, [(Pc(7, fEH), 1 / tE), (Pc(7, fEV), -1.25 / tE)])
    # H2: horizontal walls dominate by 2x (long-axis layers rather than short-axis ring)
    add_sat(eH2, [(Pc(7, fEH), 1 / tE), (Pc(7, fEV), -2.0 / tE)])
    # S: centre strip brighter than side strips (central septum) - unchanged from last round
    add_sat(eS, delta(1, 2, 1.5) + delta(1, 3, 1.5))
    # C1: centre strip brighter than the columns immediately next to it (narrow septum test)
    add_sat(eC, delta(1, 4, 3.0))
    # X: "\"-oriented walls dominate "/"-oriented walls in the lower-right quadrant (aortic root)
    add_sat(eX, [(Pc(8, fD2), 1 / 0.005), (Pc(8, fD1), -1 / 0.005)])

    # ---------------- block 5 MLP: level-2 conjunction cells ----------------
    fc1 = W["blocks.5.fc1.weight"]
    b1 = W["blocks.5.fc1.bias"]
    fc2 = W["blocks.5.fc2.weight"]
    conj = [
        ([(eH, 1.0), (eH2, -1.0)], -1.0),               # 0 parasternal, moderate dominance -> PSAX
        ([(eH, 1.0), (eH2, 1.0)], -1.0),                # 1 parasternal, strong dominance   -> PLAX
        ([(eS, 1.0), (eC, 1.0), (eH, -1.0)], -2.0),     # 2 apical, both septum cues        -> A4C
        ([(eS, 1.0), (eC, -1.0), (eH, -1.0)], -2.0),    # 3 apical, S+ but C1-  (probe cell -> A3C label)
        ([(eS, -1.0), (eX, 1.0), (eH, -1.0)], -2.0),    # 4 apical, no septum, X+           -> A3C
        ([(eS, -1.0), (eX, -1.0), (eH, -1.0)], -2.0),   # 5 apical, no septum, X-           -> A2C
    ]
    assert len(conj) == N2
    for n, (terms, bias) in enumerate(conj):
        for e, cf in terms:
            fc1[n, EV1 + e] = GS * cf
        b1[n] = GS * bias
        fc2[EV2 + n, n] = 1.0 / GS

    # ---------------- classification head: hierarchical, zero bias ----------------
    # classes: 0=A2C, 1=A3C, 2=A4C, 3=PSAX, 4=PLAX
    hw = np.zeros((5, D), dtype=np.float64)
    CW = 4.0
    hw[3, EV2 + 0] = CW
    hw[4, EV2 + 1] = CW
    hw[2, EV2 + 2] = CW
    hw[1, EV2 + 3] = CW
    hw[1, EV2 + 4] = CW
    hw[0, EV2 + 5] = CW
    # soft fallback consistent with the hierarchy (used only when features are not saturated)
    hw[:, EV1 + eH] = [-0.6, -0.6, -0.6, 0.6, 0.6]
    hw[3, EV1 + eH2] = -0.3
    hw[4, EV1 + eH2] = 0.3
    hw[:, EV1 + eS] += np.array([-0.2, -0.2, 0.4, 0.0, 0.0])
    hw[2, EV1 + eC] = 0.2
    hw[0, EV1 + eX] = -0.3
    hw[1, EV1 + eX] = 0.3
    W["heads.views.weight"] = hw.astype(f32)
    W["heads.views.bias"] = np.zeros((5,), f32)

    out = {}
    for k_, a in W.items():
        a = np.nan_to_num(np.asarray(a, dtype=f32))
        out[k_] = np.ascontiguousarray(a)
    return out
```

</details>

## Round 4

<details><summary>Prompt</summary>

Results of round 3 (you have 2 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `views`: balanced accuracy 0.493 (chance 0.200), accuracy 0.493
class            recall    clips you assigned to it
A2C               0.267                          37
A3C               0.367                          47
A4C               0.517                          78
PSAX Mitral       0.717                          91
PLAX Standard     0.600                          47
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        16            19            20             4             1
A3C                         8            22            20            10             0
A4C                        13             5            31            11             0
PSAX Mitral                 0             1             6            43            10
PLAX Standard               0             0             1            23            36

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import math
import numpy as np


def build_weights():
    D, NH, DH, FF, GR, T, NBLK = 384, 6, 64, 1536, 14, 16, 12
    f32 = np.float32

    # ---------------- residual-stream channel layout ----------------
    cur = [0]

    def alloc(n):
        s = cur[0]
        cur[0] += n
        return s

    NF, NR, NPF = 21, 18, 11
    N1, N2 = 7, 4
    RAW = alloc(NF)          # per-frame within-patch filter responses
    CONST = alloc(1)         # constant 1
    RLOG = alloc(NR)         # log region masks (keys of region-pooling attention)
    SPOS = alloc(28)         # 2D sinusoidal position code (neighbour attention)
    TPOS = alloc(8)          # temporal sinusoidal code
    FBAR = alloc(NF)         # temporal means of all filters (FBAR+0 = mean brightness)
    BNX = alloc(1)           # next-frame brightness
    NB = alloc(4)            # neighbour-patch mean brightness (right, down, down-right, down-left)
    NLC = alloc(10)          # rectified features
    TM = alloc(10)           # temporal means of rectified features
    POOL = alloc(NR * NPF)   # region-pooled features
    EV1 = alloc(N1)          # level-1 evidence (H, Ha, Hb, E, S, X, N)
    EV2 = alloc(N2)          # level-2 conjunction cells
    assert cur[0] <= D
    BBAR = FBAR + 0

    W = {}
    W["pos_spatial"] = np.zeros((GR * GR, D), f32)
    W["pos_temporal"] = np.zeros((T, D), f32)
    W["patch_embed.weight"] = np.zeros((D, 256), f32)
    W["patch_embed.bias"] = np.zeros((D,), f32)
    for b in range(NBLK):
        p = "blocks.%d." % b
        for a in ("attn_temporal", "attn_spatial"):
            W[p + a + ".qkv.weight"] = np.zeros((3 * D, D), f32)
            W[p + a + ".qkv.bias"] = np.zeros((3 * D,), f32)
            W[p + a + ".proj.weight"] = np.zeros((D, D), f32)
            W[p + a + ".proj.bias"] = np.zeros((D,), f32)
        W[p + "fc1.weight"] = np.zeros((FF, D), f32)
        W[p + "fc1.bias"] = np.zeros((FF,), f32)
        W[p + "fc2.weight"] = np.zeros((D, FF), f32)
        W[p + "fc2.bias"] = np.zeros((D,), f32)

    def qr(h, d):
        return h * DH + d

    def kr(h, d):
        return D + h * DH + d

    def vr(h, d):
        return 2 * D + h * DH + d

    # ---------------- patch embedding: diverse within-patch filters ----------------
    u, v = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    y = u - 7.5
    x = v - 7.5

    def zn(f):
        f = np.asarray(f, dtype=np.float64)
        f = f - f.mean()
        return f / (np.abs(f).sum() / 2.0)

    def band(cond):
        return zn(np.where(cond, 1.0, -1.0))

    rr = np.sqrt(x ** 2 + y ** 2)
    filt = [
        np.ones((16, 16)) / 256.0,                       # 0 mean brightness
        zn(np.sign(x)), zn(np.sign(y)),                  # 1,2 odd edges (vertical / horizontal walls)
        zn(np.sign(x + y)), zn(np.sign(x - y)),          # 3,4 odd edges ("/" and "\" walls)
        band(np.abs(x) < 4), band(np.abs(y) < 4),        # 5,6 ridges (vertical / horizontal)
        band(np.abs(x + y) < 5.66), band(np.abs(x - y) < 5.66),  # 7,8 diagonal ridges
        band((np.abs(x) < 4) & (np.abs(y) < 4)),         # 9 centre-surround
        zn(np.cos(np.pi * x / 4)), zn(np.sin(np.pi * x / 4)),    # 10,11 fine x Gabors
        zn(np.cos(np.pi * y / 4)), zn(np.sin(np.pi * y / 4)),    # 12,13 fine y Gabors
        zn((-1.0) ** ((u // 2) + (v // 2))),             # 14 speckle (2px)
        zn((-1.0) ** ((u // 4) + (v // 4))),             # 15 speckle (4px)
        band((rr >= 3.5) & (rr <= 6.5)),                 # 16 ring
    ]
    for (y0, x0) in ((14.0, 0.0), (-14.0, 0.0), (0.0, 14.0), (0.0, -14.0)):  # 17-20 arcs
        dd = np.sqrt((y - y0) ** 2 + (x - x0) ** 2)
        filt.append(band(np.abs(dd - 14.0) < 2.5))
    assert len(filt) == NF
    for k, f in enumerate(filt):
        W["patch_embed.weight"][RAW + k, :] = f.reshape(-1).astype(f32)
    W["patch_embed.bias"][CONST] = 1.0

    # ---------------- positional encodings ----------------
    ii, jj = np.meshgrid(np.arange(GR), np.arange(GR), indexing="ij")
    yc = ii + 0.5
    xc = jj + 0.5
    dx = xc - 7.0
    ang = np.degrees(np.arctan2(np.abs(dx), yc))
    rad = np.sqrt(dx ** 2 + yc ** 2)
    # conservative ("safe") sector cone: robust to narrow / squeezed sectors
    safe = np.clip((33.0 - ang) / 8.0, 0, 1) * np.clip((14.8 - rad) / 1.5, 0, 1)

    def box(r0, r1, c0, c1):
        return (ii >= r0) & (ii <= r1) & (jj >= c0) & (jj <= c1)

    regs = [
        box(2, 12, 0, 13),                     # 0 CORE
        box(4, 8, 6, 7),                       # 1 centre strip
        box(4, 8, 4, 5),                       # 2 side strip left
        box(4, 8, 8, 9),                       # 3 side strip right
        box(4, 8, 5, 5) | box(4, 8, 8, 8),     # 4 columns next to the centre strip (spare)
        box(3, 6, 8, 10),                      # 5 upper-right quadrant (spare)
        box(8, 11, 3, 5),                      # 6 lower-left quadrant
        box(3, 11, 4, 9),                      # 7 central block (global orientation)
        box(8, 11, 8, 10),                     # 8 lower-right quadrant
        box(6, 8, 3, 5),                       # 9 equator left
        box(6, 8, 8, 10),                      # 10 equator right
        box(6, 8, 6, 7),                       # 11 equator centre
        box(2, 5, 6, 7),                       # 12 centre strip upper (spare)
        box(10, 13, 6, 7),                     # 13 centre strip lower (spare)
        box(6, 11, 2, 3),                      # 14 outer left (spare)
        box(6, 11, 10, 11),                    # 15 outer right (spare)
        box(0, 2, 5, 8),                       # 16 near field (spare)
        box(3, 6, 3, 5),                       # 17 upper-left quadrant (spare)
    ]
    assert len(regs) == NR
    for r, m in enumerate(regs):
        w = m.astype(np.float64) * safe
        W["pos_spatial"][:, RLOG + r] = np.log(np.maximum(w, 1e-6)).reshape(-1).astype(f32)
    for m in range(1, 8):
        om = 2 * math.pi * m / 28.0
        W["pos_spatial"][:, SPOS + 2 * (m - 1)] = np.cos(om * ii).reshape(-1)
        W["pos_spatial"][:, SPOS + 2 * (m - 1) + 1] = np.sin(om * ii).reshape(-1)
        W["pos_spatial"][:, SPOS + 14 + 2 * (m - 1)] = np.cos(om * jj).reshape(-1)
        W["pos_spatial"][:, SPOS + 14 + 2 * (m - 1) + 1] = np.sin(om * jj).reshape(-1)
    tt = np.arange(T)
    for k in range(1, 5):
        om = 2 * math.pi * k / 16.0
        W["pos_temporal"][:, TPOS + 2 * (k - 1)] = np.cos(om * tt)
        W["pos_temporal"][:, TPOS + 2 * (k - 1) + 1] = np.sin(om * tt)

    # ---------------- block 0 temporal: temporal mean of all filters, next-frame brightness ----------------
    tq = W["blocks.0.attn_temporal.qkv.weight"]
    tp = W["blocks.0.attn_temporal.proj.weight"]
    for k in range(NF):                       # head 0: uniform attention -> temporal mean
        tq[vr(0, k), RAW + k] = 1.0
        tp[FBAR + k, 0 * DH + k] = 1.0
    for k in range(1, 5):                     # head 1: attend to next frame
        om = 2 * math.pi * k / 16.0
        cch = TPOS + 2 * (k - 1)
        sch = cch + 1
        dc = 2 * (k - 1)
        ds = dc + 1
        g = 24.0
        tq[qr(1, dc), cch] = g * math.cos(om)
        tq[qr(1, dc), sch] = -g * math.sin(om)
        tq[qr(1, ds), sch] = g * math.cos(om)
        tq[qr(1, ds), cch] = g * math.sin(om)
        tq[kr(1, dc), cch] = 1.0
        tq[kr(1, ds), sch] = 1.0
    tq[vr(1, 0), RAW + 0] = 1.0
    tp[BNX, 1 * DH + 0] = 1.0

    # ---------------- block 0 spatial: neighbour patches of the temporal-mean image ----------------
    sq = W["blocks.0.attn_spatial.qkv.weight"]
    sp = W["blocks.0.attn_spatial.proj.weight"]
    offsets = [(0, 1), (1, 0), (1, 1), (1, -1)]
    for h, (di, dj) in enumerate(offsets):
        for m in range(1, 8):
            om = 2 * math.pi * m / 28.0
            for axis, sh in ((0, di), (1, dj)):
                cch = SPOS + 14 * axis + 2 * (m - 1)
                sch = cch + 1
                dc = 14 * axis + 2 * (m - 1)
                ds = dc + 1
                a = om * sh
                g = 24.0
                sq[qr(h, dc), cch] = g * math.cos(a)
                sq[qr(h, dc), sch] = -g * math.sin(a)
                sq[qr(h, ds), sch] = g * math.cos(a)
                sq[qr(h, ds), cch] = g * math.sin(a)
                sq[kr(h, dc), cch] = 1.0
                sq[kr(h, ds), sch] = 1.0
        sq[vr(h, 0), BBAR] = 1.0
        sp[NB + h, h * DH + 0] = 1.0

    # ---------------- block 0 MLP: rectification ----------------
    fc1 = W["blocks.0.fc1.weight"]
    b1 = W["blocks.0.fc1.bias"]
    fc2 = W["blocks.0.fc2.weight"]
    hid = [0]
    GA = 40.0

    def add_abs(in_terms, out_ch, coef):
        for sgn in (1.0, -1.0):
            hh = hid[0]
            for ch, cf in in_terms:
                fc1[hh, ch] += sgn * GA * cf
            fc2[out_ch, hh] += coef / GA
            hid[0] += 1

    EVc, EHc, D1c, D2c, TEXc, DBc, CUc, WAc, MOc, MFc = [NLC + n for n in range(10)]
    # static structure from the temporal-mean image (speckle suppressed)
    for fk, cf in ((1, 1.0), (5, 1.0), (10, 0.5), (11, 0.5)):
        add_abs([(FBAR + fk, 1.0)], EVc, cf)
    add_abs([(NB + 0, 1.0), (BBAR, -1.0)], EVc, 0.7)
    for fk, cf in ((2, 1.0), (6, 1.0), (12, 0.5), (13, 0.5)):
        add_abs([(FBAR + fk, 1.0)], EHc, cf)
    add_abs([(NB + 1, 1.0), (BBAR, -1.0)], EHc, 0.7)
    for fk in (3, 7):
        add_abs([(FBAR + fk, 1.0)], D1c, 1.0)
    add_abs([(NB + 2, 1.0), (BBAR, -1.0)], D1c, 0.7)
    for fk in (4, 8):
        add_abs([(FBAR + fk, 1.0)], D2c, 1.0)
    add_abs([(NB + 3, 1.0), (BBAR, -1.0)], D2c, 0.7)
    # per-frame speckle texture
    for fk in (14, 15):
        add_abs([(RAW + fk, 1.0)], TEXc, 1.0)
    # curvature
    add_abs([(FBAR + 16, 1.0)], CUc, 1.0)
    for fk in (17, 18, 19, 20):
        add_abs([(FBAR + fk, 1.0)], CUc, 0.5)
    # motion amplitude |x(t) - mean_t x| on brightness and edge filters; frame-to-frame change
    add_abs([(RAW + 0, 1.0), (BBAR, -1.0)], MOc, 1.0)
    for fk in (1, 2, 5, 6):
        add_abs([(RAW + fk, 1.0), (FBAR + fk, -1.0)], MOc, 0.5)
    add_abs([(RAW + 0, 1.0), (BNX, -1.0)], MFc, 1.0)
    # dark blob: relu(-centre_surround)
    hh = hid[0]
    fc1[hh, FBAR + 9] = -GA
    fc2[DBc, hh] = 1.0 / GA
    hid[0] += 1
    # wall indicator: clip((Bbar-0.12)/0.2, 0, 1)   (cavity dark, wall bright)
    for thr, sgn in ((0.12, 1.0), (0.32, -1.0)):
        hh = hid[0]
        fc1[hh, BBAR] = GA
        b1[hh] = -GA * thr
        fc2[WAc, hh] = sgn / (GA * 0.2)
        hid[0] += 1

    # ---------------- block 1 temporal: temporal mean of rectified features ----------------
    tq = W["blocks.1.attn_temporal.qkv.weight"]
    tp = W["blocks.1.attn_temporal.proj.weight"]
    for n in range(10):
        tq[vr(0, n), NLC + n] = 1.0
        tp[TM + n, n] = 1.0

    # ---------------- blocks 1-3 spatial: anatomical region pooling ----------------
    for b in (1, 2, 3):
        sq = W["blocks.%d.attn_spatial.qkv.weight" % b]
        sp = W["blocks.%d.attn_spatial.proj.weight" % b]
        for h in range(NH):
            r = (b - 1) * NH + h
            sq[qr(h, 0), CONST] = 8.0
            sq[kr(h, 0), RLOG + r] = 1.0
            sq[vr(h, 0), BBAR] = 1.0
            sp[POOL + r * NPF + 0, h * DH + 0] = 1.0
            for n in range(10):
                sq[vr(h, 1 + n), TM + n] = 1.0
                sp[POOL + r * NPF + 1 + n, h * DH + 1 + n] = 1.0

    # ---------------- block 4 MLP: level-1 evidence (near-binary features) ----------------
    def Pc(r, f):
        return POOL + r * NPF + f

    fB, fEV, fEH, fD1, fD2, fTEX, fDB, fCU, fWA, fMO, fMF = range(11)

    def delta(r1, r2, s=1.0):
        return [(Pc(r1, fB), s / 0.08), (Pc(r2, fB), -s / 0.08),
                (Pc(r1, fWA), s / 0.3), (Pc(r2, fWA), -s / 0.3)]

    fc1 = W["blocks.4.fc1.weight"]
    b1 = W["blocks.4.fc1.bias"]
    fc2 = W["blocks.4.fc2.weight"]
    b2 = W["blocks.4.fc2.bias"]
    hid = [0]
    GS = 6.0

    def add_sat(e, terms, bias=0.0):
        for off, sgn in ((1.0, 1.0), (-1.0, -1.0)):
            hh = hid[0]
            for ch, cf in terms:
                fc1[hh, ch] += GS * cf
            b1[hh] = GS * (bias + off)
            fc2[EV1 + e, hh] = sgn / GS
            hid[0] += 1
        b2[EV1 + e] += -1.0

    tE = 0.02
    eH, eHa, eHb, eE, eS, eX, eN = 0, 1, 2, 3, 4, 5, 6
    # H: horizontal walls dominate the central block by 1.25x (parasternal vs apical)
    add_sat(eH, [(Pc(7, fEH), 1 / tE), (Pc(7, fEV), -1.25 / tE)])
    # Ha / Hb: graded horizontal dominance (1.58x, 2.03x): long-axis layers vs short-axis ring
    add_sat(eHa, [(Pc(7, fEH), 1 / tE), (Pc(7, fEV), -1.58 / tE)])
    add_sat(eHb, [(Pc(7, fEH), 1 / tE), (Pc(7, fEV), -2.03 / tE)])
    # E: equatorial closure - lateral regions at mid depth brighter than the centre (ring)
    add_sat(eE, delta(9, 11, 1.5) + delta(10, 11, 1.5))
    # S: centre strip brighter than side strips (central septum)
    add_sat(eS, delta(1, 2, 1.5) + delta(1, 3, 1.5))
    # X: "\"-oriented walls dominate "/"-oriented walls in the lower-right quadrant
    add_sat(eX, [(Pc(8, fD2), 1 / 0.005), (Pc(8, fD1), -1 / 0.005)])
    # N: right side strip brighter than left side strip at mid depth
    add_sat(eN, delta(3, 2, 3.0))

    # ---------------- block 5 MLP: level-2 conjunction cells (apical branch) ----------------
    fc1 = W["blocks.5.fc1.weight"]
    b1 = W["blocks.5.fc1.bias"]
    fc2 = W["blocks.5.fc2.weight"]
    conj = [
        ([(eX, 1.0), (eN, 1.0), (eH, -1.0)], -2.0),     # 0 apical, X+ N+  -> A3C
        ([(eX, 1.0), (eN, -1.0), (eH, -1.0)], -2.0),    # 1 apical, X+ N-  -> A2C
        ([(eX, -1.0), (eS, 1.0), (eH, -1.0)], -2.0),    # 2 apical, X- S+  -> A4C
        ([(eX, -1.0), (eS, -1.0), (eH, -1.0)], -2.0),   # 3 apical, X- S-  -> A2C
    ]
    assert len(conj) == N2
    for n, (terms, bias) in enumerate(conj):
        for e, cf in terms:
            fc1[n, EV1 + e] = GS * cf
        b1[n] = GS * bias
        fc2[EV2 + n, n] = 1.0 / GS

    # ---------------- classification head: hierarchical, zero bias ----------------
    # classes: 0=A2C, 1=A3C, 2=A4C, 3=PSAX, 4=PLAX
    hw = np.zeros((5, D), dtype=np.float64)
    CW = 4.0
    hw[1, EV2 + 0] = CW
    hw[0, EV2 + 1] = CW
    hw[2, EV2 + 2] = CW
    hw[0, EV2 + 3] = CW
    # stage 1: parasternal vs apical
    hw[:, EV1 + eH] = [-2.0, -2.0, -2.0, 2.0, 2.0]
    # parasternal branch: PLAX iff (Ha + Hb - 0.5 E) > 0
    hw[3, EV1 + eHa] = -0.5
    hw[4, EV1 + eHa] = 0.5
    hw[3, EV1 + eHb] = -0.5
    hw[4, EV1 + eHb] = 0.5
    hw[3, EV1 + eE] = 0.25
    hw[4, EV1 + eE] = -0.25
    # small apical fallbacks (used only when features are not saturated)
    hw[1, EV1 + eX] = 0.2
    hw[2, EV1 + eX] = -0.2
    hw[2, EV1 + eS] = 0.2
    hw[0, EV1 + eS] = -0.1
    hw[1, EV1 + eN] = 0.1
    hw[0, EV1 + eN] = -0.1
    W["heads.views.weight"] = hw.astype(f32)
    W["heads.views.bias"] = np.zeros((5,), f32)

    out = {}
    for k_, a in W.items():
        a = np.nan_to_num(np.asarray(a, dtype=f32))
        out[k_] = np.ascontiguousarray(a)
    return out
```

This round uses what the last two probes revealed to set the decision rules, and tests one new cue at low cost. I have not run the code; the estimates below are rough, built from the confusion matrices under an equal-spread, independent-cue assumption.

**What round 3 showed**
- **PSAX versus PLAX by strength of horizontal dominance works.** With the 2× cut, about 81% of PSAX clips fell below it and about 61% of PLAX clips above it. Combining this with the 1.25× split from earlier, I estimate the best single cut is near 1.86×.
- **C1 (narrow septum test) adds nothing.** It agreed with S about 80% of the time for every apical class, so it is dropped.
- **X is the best apical cue so far.**
  - Among clips without a septum signal, "\"-dominant walls in the lower-right quadrant occurred in about 67% of A3C, 45% of A2C and 0 of 13 A4C clips.
  - The A4C figure rests on only 13 clips, and I am assuming it also holds when S fires.

**What this round does**
- **Parasternal branch:** the 2× cut is replaced by two cuts (1.58× and 2.03×) combined with the round 2 "lateral brighter than centre" cue E. A clip is PLAX above 2.03×, PSAX below 1.58×, and decided by E in between. I expect roughly 75% on each of the two classes among clips that reach this branch.
- **Apical branch:** X is now the first split.
  - X negative with S positive → A4C; X negative with S negative → A2C.
  - X positive → A3C or A2C, decided by a new cue N (right side strip brighter than left at mid depth).
- **N is the one untested piece.** It is motivated by round 2, where A2C was the only apical class that was clearly left-heavy in the lower quadrants. If N turns out to be random it should cost about four clips.


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.540 (chance 0.200), accuracy 0.540
class            recall    clips you assigned to it
A2C               0.583                          69
A3C               0.233                          20
A4C               0.600                          70
PSAX Mitral       0.567                          75
PLAX Standard     0.717                          66
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        35             3            15             6             1
A3C                        20            14            16             9             1
A4C                        13             0            36            10             1
PSAX Mitral                 1             2             3            34            20
PLAX Standard               0             1             0            16            43
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import math
import numpy as np


def build_weights():
    D, NH, DH, FF, GR, T, NBLK = 384, 6, 64, 1536, 14, 16, 12
    f32 = np.float32

    # ---------------- residual-stream channel layout ----------------
    cur = [0]

    def alloc(n):
        s = cur[0]
        cur[0] += n
        return s

    NF, NR, NPF = 21, 18, 11
    N1, N2 = 7, 4
    RAW = alloc(NF)          # per-frame within-patch filter responses
    CONST = alloc(1)         # constant 1
    RLOG = alloc(NR)         # log region masks (keys of region-pooling attention)
    SPOS = alloc(28)         # 2D sinusoidal position code (neighbour attention)
    TPOS = alloc(8)          # temporal sinusoidal code
    FBAR = alloc(NF)         # temporal means of all filters (FBAR+0 = mean brightness)
    BNX = alloc(1)           # next-frame brightness
    NB = alloc(4)            # neighbour-patch mean brightness (right, down, down-right, down-left)
    NLC = alloc(10)          # rectified features
    TM = alloc(10)           # temporal means of rectified features
    POOL = alloc(NR * NPF)   # region-pooled features
    EV1 = alloc(N1)          # level-1 evidence (H, Ha, Hb, E, S, X, N)
    EV2 = alloc(N2)          # level-2 conjunction cells
    assert cur[0] <= D
    BBAR = FBAR + 0

    W = {}
    W["pos_spatial"] = np.zeros((GR * GR, D), f32)
    W["pos_temporal"] = np.zeros((T, D), f32)
    W["patch_embed.weight"] = np.zeros((D, 256), f32)
    W["patch_embed.bias"] = np.zeros((D,), f32)
    for b in range(NBLK):
        p = "blocks.%d." % b
        for a in ("attn_temporal", "attn_spatial"):
            W[p + a + ".qkv.weight"] = np.zeros((3 * D, D), f32)
            W[p + a + ".qkv.bias"] = np.zeros((3 * D,), f32)
            W[p + a + ".proj.weight"] = np.zeros((D, D), f32)
            W[p + a + ".proj.bias"] = np.zeros((D,), f32)
        W[p + "fc1.weight"] = np.zeros((FF, D), f32)
        W[p + "fc1.bias"] = np.zeros((FF,), f32)
        W[p + "fc2.weight"] = np.zeros((D, FF), f32)
        W[p + "fc2.bias"] = np.zeros((D,), f32)

    def qr(h, d):
        return h * DH + d

    def kr(h, d):
        return D + h * DH + d

    def vr(h, d):
        return 2 * D + h * DH + d

    # ---------------- patch embedding: diverse within-patch filters ----------------
    u, v = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    y = u - 7.5
    x = v - 7.5

    def zn(f):
        f = np.asarray(f, dtype=np.float64)
        f = f - f.mean()
        return f / (np.abs(f).sum() / 2.0)

    def band(cond):
        return zn(np.where(cond, 1.0, -1.0))

    rr = np.sqrt(x ** 2 + y ** 2)
    filt = [
        np.ones((16, 16)) / 256.0,                       # 0 mean brightness
        zn(np.sign(x)), zn(np.sign(y)),                  # 1,2 odd edges (vertical / horizontal walls)
        zn(np.sign(x + y)), zn(np.sign(x - y)),          # 3,4 odd edges ("/" and "\" walls)
        band(np.abs(x) < 4), band(np.abs(y) < 4),        # 5,6 ridges (vertical / horizontal)
        band(np.abs(x + y) < 5.66), band(np.abs(x - y) < 5.66),  # 7,8 diagonal ridges
        band((np.abs(x) < 4) & (np.abs(y) < 4)),         # 9 centre-surround
        zn(np.cos(np.pi * x / 4)), zn(np.sin(np.pi * x / 4)),    # 10,11 fine x Gabors
        zn(np.cos(np.pi * y / 4)), zn(np.sin(np.pi * y / 4)),    # 12,13 fine y Gabors
        zn((-1.0) ** ((u // 2) + (v // 2))),             # 14 speckle (2px)
        zn((-1.0) ** ((u // 4) + (v // 4))),             # 15 speckle (4px)
        band((rr >= 3.5) & (rr <= 6.5)),                 # 16 ring
    ]
    for (y0, x0) in ((14.0, 0.0), (-14.0, 0.0), (0.0, 14.0), (0.0, -14.0)):  # 17-20 arcs
        dd = np.sqrt((y - y0) ** 2 + (x - x0) ** 2)
        filt.append(band(np.abs(dd - 14.0) < 2.5))
    assert len(filt) == NF
    for k, f in enumerate(filt):
        W["patch_embed.weight"][RAW + k, :] = f.reshape(-1).astype(f32)
    W["patch_embed.bias"][CONST] = 1.0

    # ---------------- positional encodings ----------------
    ii, jj = np.meshgrid(np.arange(GR), np.arange(GR), indexing="ij")
    yc = ii + 0.5
    xc = jj + 0.5
    dx = xc - 7.0
    ang = np.degrees(np.arctan2(np.abs(dx), yc))
    rad = np.sqrt(dx ** 2 + yc ** 2)
    # conservative ("safe") sector cone: robust to narrow / squeezed sectors
    safe = np.clip((33.0 - ang) / 8.0, 0, 1) * np.clip((14.8 - rad) / 1.5, 0, 1)

    def box(r0, r1, c0, c1):
        return (ii >= r0) & (ii <= r1) & (jj >= c0) & (jj <= c1)

    regs = [
        box(2, 12, 0, 13),                     # 0 CORE
        box(4, 8, 6, 7),                       # 1 centre strip
        box(4, 8, 4, 5),                       # 2 side strip left
        box(4, 8, 8, 9),                       # 3 side strip right
        box(4, 8, 5, 5) | box(4, 8, 8, 8),     # 4 columns next to the centre strip (spare)
        box(3, 6, 8, 10),                      # 5 upper-right quadrant (spare)
        box(8, 11, 3, 5),                      # 6 lower-left quadrant
        box(3, 11, 4, 9),                      # 7 central block (global orientation)
        box(8, 11, 8, 10),                     # 8 lower-right quadrant
        box(6, 8, 3, 5),                       # 9 equator left
        box(6, 8, 8, 10),                      # 10 equator right
        box(6, 8, 6, 7),                       # 11 equator centre
        box(2, 5, 6, 7),                       # 12 centre strip upper (spare)
        box(10, 13, 6, 7),                     # 13 centre strip lower (spare)
        box(6, 11, 2, 3),                      # 14 outer left (spare)
        box(6, 11, 10, 11),                    # 15 outer right (spare)
        box(0, 2, 5, 8),                       # 16 near field (spare)
        box(3, 6, 3, 5),                       # 17 upper-left quadrant (spare)
    ]
    assert len(regs) == NR
    for r, m in enumerate(regs):
        w = m.astype(np.float64) * safe
        W["pos_spatial"][:, RLOG + r] = np.log(np.maximum(w, 1e-6)).reshape(-1).astype(f32)
    for m in range(1, 8):
        om = 2 * math.pi * m / 28.0
        W["pos_spatial"][:, SPOS + 2 * (m - 1)] = np.cos(om * ii).reshape(-1)
        W["pos_spatial"][:, SPOS + 2 * (m - 1) + 1] = np.sin(om * ii).reshape(-1)
        W["pos_spatial"][:, SPOS + 14 + 2 * (m - 1)] = np.cos(om * jj).reshape(-1)
        W["pos_spatial"][:, SPOS + 14 + 2 * (m - 1) + 1] = np.sin(om * jj).reshape(-1)
    tt = np.arange(T)
    for k in range(1, 5):
        om = 2 * math.pi * k / 16.0
        W["pos_temporal"][:, TPOS + 2 * (k - 1)] = np.cos(om * tt)
        W["pos_temporal"][:, TPOS + 2 * (k - 1) + 1] = np.sin(om * tt)

    # ---------------- block 0 temporal: temporal mean of all filters, next-frame brightness ----------------
    tq = W["blocks.0.attn_temporal.qkv.weight"]
    tp = W["blocks.0.attn_temporal.proj.weight"]
    for k in range(NF):                       # head 0: uniform attention -> temporal mean
        tq[vr(0, k), RAW + k] = 1.0
        tp[FBAR + k, 0 * DH + k] = 1.0
    for k in range(1, 5):                     # head 1: attend to next frame
        om = 2 * math.pi * k / 16.0
        cch = TPOS + 2 * (k - 1)
        sch = cch + 1
        dc = 2 * (k - 1)
        ds = dc + 1
        g = 24.0
        tq[qr(1, dc), cch] = g * math.cos(om)
        tq[qr(1, dc), sch] = -g * math.sin(om)
        tq[qr(1, ds), sch] = g * math.cos(om)
        tq[qr(1, ds), cch] = g * math.sin(om)
        tq[kr(1, dc), cch] = 1.0
        tq[kr(1, ds), sch] = 1.0
    tq[vr(1, 0), RAW + 0] = 1.0
    tp[BNX, 1 * DH + 0] = 1.0

    # ---------------- block 0 spatial: neighbour patches of the temporal-mean image ----------------
    sq = W["blocks.0.attn_spatial.qkv.weight"]
    sp = W["blocks.0.attn_spatial.proj.weight"]
    offsets = [(0, 1), (1, 0), (1, 1), (1, -1)]
    for h, (di, dj) in enumerate(offsets):
        for m in range(1, 8):
            om = 2 * math.pi * m / 28.0
            for axis, sh in ((0, di), (1, dj)):
                cch = SPOS + 14 * axis + 2 * (m - 1)
                sch = cch + 1
                dc = 14 * axis + 2 * (m - 1)
                ds = dc + 1
                a = om * sh
                g = 24.0
                sq[qr(h, dc), cch] = g * math.cos(a)
                sq[qr(h, dc), sch] = -g * math.sin(a)
                sq[qr(h, ds), sch] = g * math.cos(a)
                sq[qr(h, ds), cch] = g * math.sin(a)
                sq[kr(h, dc), cch] = 1.0
                sq[kr(h, ds), sch] = 1.0
        sq[vr(h, 0), BBAR] = 1.0
        sp[NB + h, h * DH + 0] = 1.0

    # ---------------- block 0 MLP: rectification ----------------
    fc1 = W["blocks.0.fc1.weight"]
    b1 = W["blocks.0.fc1.bias"]
    fc2 = W["blocks.0.fc2.weight"]
    hid = [0]
    GA = 40.0

    def add_abs(in_terms, out_ch, coef):
        for sgn in (1.0, -1.0):
            hh = hid[0]
            for ch, cf in in_terms:
                fc1[hh, ch] += sgn * GA * cf
            fc2[out_ch, hh] += coef / GA
            hid[0] += 1

    EVc, EHc, D1c, D2c, TEXc, DBc, CUc, WAc, MOc, MFc = [NLC + n for n in range(10)]
    # static structure from the temporal-mean image (speckle suppressed)
    for fk, cf in ((1, 1.0), (5, 1.0), (10, 0.5), (11, 0.5)):
        add_abs([(FBAR + fk, 1.0)], EVc, cf)
    add_abs([(NB + 0, 1.0), (BBAR, -1.0)], EVc, 0.7)
    for fk, cf in ((2, 1.0), (6, 1.0), (12, 0.5), (13, 0.5)):
        add_abs([(FBAR + fk, 1.0)], EHc, cf)
    add_abs([(NB + 1, 1.0), (BBAR, -1.0)], EHc, 0.7)
    for fk in (3, 7):
        add_abs([(FBAR + fk, 1.0)], D1c, 1.0)
    add_abs([(NB + 2, 1.0), (BBAR, -1.0)], D1c, 0.7)
    for fk in (4, 8):
        add_abs([(FBAR + fk, 1.0)], D2c, 1.0)
    add_abs([(NB + 3, 1.0), (BBAR, -1.0)], D2c, 0.7)
    # per-frame speckle texture
    for fk in (14, 15):
        add_abs([(RAW + fk, 1.0)], TEXc, 1.0)
    # curvature
    add_abs([(FBAR + 16, 1.0)], CUc, 1.0)
    for fk in (17, 18, 19, 20):
        add_abs([(FBAR + fk, 1.0)], CUc, 0.5)
    # motion amplitude |x(t) - mean_t x| on brightness and edge filters; frame-to-frame change
    add_abs([(RAW + 0, 1.0), (BBAR, -1.0)], MOc, 1.0)
    for fk in (1, 2, 5, 6):
        add_abs([(RAW + fk, 1.0), (FBAR + fk, -1.0)], MOc, 0.5)
    add_abs([(RAW + 0, 1.0), (BNX, -1.0)], MFc, 1.0)
    # dark blob: relu(-centre_surround)
    hh = hid[0]
    fc1[hh, FBAR + 9] = -GA
    fc2[DBc, hh] = 1.0 / GA
    hid[0] += 1
    # wall indicator: clip((Bbar-0.12)/0.2, 0, 1)   (cavity dark, wall bright)
    for thr, sgn in ((0.12, 1.0), (0.32, -1.0)):
        hh = hid[0]
        fc1[hh, BBAR] = GA
        b1[hh] = -GA * thr
        fc2[WAc, hh] = sgn / (GA * 0.2)
        hid[0] += 1

    # ---------------- block 1 temporal: temporal mean of rectified features ----------------
    tq = W["blocks.1.attn_temporal.qkv.weight"]
    tp = W["blocks.1.attn_temporal.proj.weight"]
    for n in range(10):
        tq[vr(0, n), NLC + n] = 1.0
        tp[TM + n, n] = 1.0

    # ---------------- blocks 1-3 spatial: anatomical region pooling ----------------
    for b in (1, 2, 3):
        sq = W["blocks.%d.attn_spatial.qkv.weight" % b]
        sp = W["blocks.%d.attn_spatial.proj.weight" % b]
        for h in range(NH):
            r = (b - 1) * NH + h
            sq[qr(h, 0), CONST] = 8.0
            sq[kr(h, 0), RLOG + r] = 1.0
            sq[vr(h, 0), BBAR] = 1.0
            sp[POOL + r * NPF + 0, h * DH + 0] = 1.0
            for n in range(10):
                sq[vr(h, 1 + n), TM + n] = 1.0
                sp[POOL + r * NPF + 1 + n, h * DH + 1 + n] = 1.0

    # ---------------- block 4 MLP: level-1 evidence (near-binary features) ----------------
    def Pc(r, f):
        return POOL + r * NPF + f

    fB, fEV, fEH, fD1, fD2, fTEX, fDB, fCU, fWA, fMO, fMF = range(11)

    def delta(r1, r2, s=1.0):
        return [(Pc(r1, fB), s / 0.08), (Pc(r2, fB), -s / 0.08),
                (Pc(r1, fWA), s / 0.3), (Pc(r2, fWA), -s / 0.3)]

    fc1 = W["blocks.4.fc1.weight"]
    b1 = W["blocks.4.fc1.bias"]
    fc2 = W["blocks.4.fc2.weight"]
    b2 = W["blocks.4.fc2.bias"]
    hid = [0]
    GS = 6.0

    def add_sat(e, terms, bias=0.0):
        for off, sgn in ((1.0, 1.0), (-1.0, -1.0)):
            hh = hid[0]
            for ch, cf in terms:
                fc1[hh, ch] += GS * cf
            b1[hh] = GS * (bias + off)
            fc2[EV1 + e, hh] = sgn / GS
            hid[0] += 1
        b2[EV1 + e] += -1.0

    tE = 0.02
    eH, eHa, eHb, eE, eS, eX, eN = 0, 1, 2, 3, 4, 5, 6
    # H: horizontal walls dominate the central block by 1.25x (parasternal vs apical)
    add_sat(eH, [(Pc(7, fEH), 1 / tE), (Pc(7, fEV), -1.25 / tE)])
    # Ha / Hb: graded horizontal dominance (1.58x, 2.03x): long-axis layers vs short-axis ring
    add_sat(eHa, [(Pc(7, fEH), 1 / tE), (Pc(7, fEV), -1.58 / tE)])
    add_sat(eHb, [(Pc(7, fEH), 1 / tE), (Pc(7, fEV), -2.03 / tE)])
    # E: equatorial closure - lateral regions at mid depth brighter than the centre (ring)
    add_sat(eE, delta(9, 11, 1.5) + delta(10, 11, 1.5))
    # S: centre strip brighter than side strips (central septum)
    add_sat(eS, delta(1, 2, 1.5) + delta(1, 3, 1.5))
    # X: "\"-oriented walls dominate "/"-oriented walls in the lower-right quadrant
    add_sat(eX, [(Pc(8, fD2), 1 / 0.005), (Pc(8, fD1), -1 / 0.005)])
    # N: right side strip brighter than left side strip at mid depth
    add_sat(eN, delta(3, 2, 3.0))

    # ---------------- block 5 MLP: level-2 conjunction cells (apical branch) ----------------
    fc1 = W["blocks.5.fc1.weight"]
    b1 = W["blocks.5.fc1.bias"]
    fc2 = W["blocks.5.fc2.weight"]
    conj = [
        ([(eX, 1.0), (eN, 1.0), (eH, -1.0)], -2.0),     # 0 apical, X+ N+  -> A3C
        ([(eX, 1.0), (eN, -1.0), (eH, -1.0)], -2.0),    # 1 apical, X+ N-  -> A2C
        ([(eX, -1.0), (eS, 1.0), (eH, -1.0)], -2.0),    # 2 apical, X- S+  -> A4C
        ([(eX, -1.0), (eS, -1.0), (eH, -1.0)], -2.0),   # 3 apical, X- S-  -> A2C
    ]
    assert len(conj) == N2
    for n, (terms, bias) in enumerate(conj):
        for e, cf in terms:
            fc1[n, EV1 + e] = GS * cf
        b1[n] = GS * bias
        fc2[EV2 + n, n] = 1.0 / GS

    # ---------------- classification head: hierarchical, zero bias ----------------
    # classes: 0=A2C, 1=A3C, 2=A4C, 3=PSAX, 4=PLAX
    hw = np.zeros((5, D), dtype=np.float64)
    CW = 4.0
    hw[1, EV2 + 0] = CW
    hw[0, EV2 + 1] = CW
    hw[2, EV2 + 2] = CW
    hw[0, EV2 + 3] = CW
    # stage 1: parasternal vs apical
    hw[:, EV1 + eH] = [-2.0, -2.0, -2.0, 2.0, 2.0]
    # parasternal branch: PLAX iff (Ha + Hb - 0.5 E) > 0
    hw[3, EV1 + eHa] = -0.5
    hw[4, EV1 + eHa] = 0.5
    hw[3, EV1 + eHb] = -0.5
    hw[4, EV1 + eHb] = 0.5
    hw[3, EV1 + eE] = 0.25
    hw[4, EV1 + eE] = -0.25
    # small apical fallbacks (used only when features are not saturated)
    hw[1, EV1 + eX] = 0.2
    hw[2, EV1 + eX] = -0.2
    hw[2, EV1 + eS] = 0.2
    hw[0, EV1 + eS] = -0.1
    hw[1, EV1 + eN] = 0.1
    hw[0, EV1 + eN] = -0.1
    W["heads.views.weight"] = hw.astype(f32)
    W["heads.views.bias"] = np.zeros((5,), f32)

    out = {}
    for k_, a in W.items():
        a = np.nan_to_num(np.asarray(a, dtype=f32))
        out[k_] = np.ascontiguousarray(a)
    return out
```

</details>

## Round 5

<details><summary>Prompt</summary>

Results of round 4 (you have 1 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `views`: balanced accuracy 0.540 (chance 0.200), accuracy 0.540
class            recall    clips you assigned to it
A2C               0.583                          69
A3C               0.233                          20
A4C               0.600                          70
PSAX Mitral       0.567                          75
PLAX Standard     0.717                          66
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        35             3            15             6             1
A3C                        20            14            16             9             1
A4C                        13             0            36            10             1
PSAX Mitral                 1             2             3            34            20
PLAX Standard               0             1             0            16            43

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import math
import numpy as np


def build_weights():
    D, NH, DH, FF, GR, T, NBLK = 384, 6, 64, 1536, 14, 16, 12
    f32 = np.float32

    # ---------------- residual-stream channel layout ----------------
    cur = [0]

    def alloc(n):
        s = cur[0]
        cur[0] += n
        return s

    NF, NR, NPF = 21, 18, 11
    N1, N2 = 8, 6
    RAW = alloc(NF)          # per-frame within-patch filter responses
    CONST = alloc(1)         # constant 1
    RLOG = alloc(NR)         # log region masks (keys of region-pooling attention)
    SPOS = alloc(28)         # 2D sinusoidal position code (neighbour attention)
    TPOS = alloc(8)          # temporal sinusoidal code
    FBAR = alloc(NF)         # temporal means of all filters (FBAR+0 = mean brightness)
    BNX = alloc(1)           # next-frame brightness
    NB = alloc(4)            # neighbour-patch mean brightness (right, down, down-right, down-left)
    NLC = alloc(10)          # rectified features
    TM = alloc(10)           # temporal means of rectified features
    POOL = alloc(NR * NPF)   # region-pooled features
    EV1 = alloc(N1)          # level-1 evidence (H, Ha, Hb, L, S, X, N, XL)
    EV2 = alloc(N2)          # level-2 conjunction cells
    assert cur[0] <= D
    BBAR = FBAR + 0

    W = {}
    W["pos_spatial"] = np.zeros((GR * GR, D), f32)
    W["pos_temporal"] = np.zeros((T, D), f32)
    W["patch_embed.weight"] = np.zeros((D, 256), f32)
    W["patch_embed.bias"] = np.zeros((D,), f32)
    for b in range(NBLK):
        p = "blocks.%d." % b
        for a in ("attn_temporal", "attn_spatial"):
            W[p + a + ".qkv.weight"] = np.zeros((3 * D, D), f32)
            W[p + a + ".qkv.bias"] = np.zeros((3 * D,), f32)
            W[p + a + ".proj.weight"] = np.zeros((D, D), f32)
            W[p + a + ".proj.bias"] = np.zeros((D,), f32)
        W[p + "fc1.weight"] = np.zeros((FF, D), f32)
        W[p + "fc1.bias"] = np.zeros((FF,), f32)
        W[p + "fc2.weight"] = np.zeros((D, FF), f32)
        W[p + "fc2.bias"] = np.zeros((D,), f32)

    def qr(h, d):
        return h * DH + d

    def kr(h, d):
        return D + h * DH + d

    def vr(h, d):
        return 2 * D + h * DH + d

    # ---------------- patch embedding: diverse within-patch filters ----------------
    u, v = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    y = u - 7.5
    x = v - 7.5

    def zn(f):
        f = np.asarray(f, dtype=np.float64)
        f = f - f.mean()
        return f / (np.abs(f).sum() / 2.0)

    def band(cond):
        return zn(np.where(cond, 1.0, -1.0))

    rr = np.sqrt(x ** 2 + y ** 2)
    filt = [
        np.ones((16, 16)) / 256.0,                       # 0 mean brightness
        zn(np.sign(x)), zn(np.sign(y)),                  # 1,2 odd edges (vertical / horizontal walls)
        zn(np.sign(x + y)), zn(np.sign(x - y)),          # 3,4 odd edges ("/" and "\" walls)
        band(np.abs(x) < 4), band(np.abs(y) < 4),        # 5,6 ridges (vertical / horizontal)
        band(np.abs(x + y) < 5.66), band(np.abs(x - y) < 5.66),  # 7,8 diagonal ridges
        band((np.abs(x) < 4) & (np.abs(y) < 4)),         # 9 centre-surround
        zn(np.cos(np.pi * x / 4)), zn(np.sin(np.pi * x / 4)),    # 10,11 fine x Gabors
        zn(np.cos(np.pi * y / 4)), zn(np.sin(np.pi * y / 4)),    # 12,13 fine y Gabors
        zn((-1.0) ** ((u // 2) + (v // 2))),             # 14 speckle (2px)
        zn((-1.0) ** ((u // 4) + (v // 4))),             # 15 speckle (4px)
        band((rr >= 3.5) & (rr <= 6.5)),                 # 16 ring
    ]
    for (y0, x0) in ((14.0, 0.0), (-14.0, 0.0), (0.0, 14.0), (0.0, -14.0)):  # 17-20 arcs
        dd = np.sqrt((y - y0) ** 2 + (x - x0) ** 2)
        filt.append(band(np.abs(dd - 14.0) < 2.5))
    assert len(filt) == NF
    for k, f in enumerate(filt):
        W["patch_embed.weight"][RAW + k, :] = f.reshape(-1).astype(f32)
    W["patch_embed.bias"][CONST] = 1.0

    # ---------------- positional encodings ----------------
    ii, jj = np.meshgrid(np.arange(GR), np.arange(GR), indexing="ij")
    yc = ii + 0.5
    xc = jj + 0.5
    dx = xc - 7.0
    ang = np.degrees(np.arctan2(np.abs(dx), yc))
    rad = np.sqrt(dx ** 2 + yc ** 2)
    # conservative ("safe") sector cone: robust to narrow / squeezed sectors
    safe = np.clip((33.0 - ang) / 8.0, 0, 1) * np.clip((14.8 - rad) / 1.5, 0, 1)

    def box(r0, r1, c0, c1):
        return (ii >= r0) & (ii <= r1) & (jj >= c0) & (jj <= c1)

    regs = [
        box(2, 12, 0, 13),                     # 0 CORE
        box(4, 8, 6, 7),                       # 1 centre strip
        box(4, 8, 4, 5),                       # 2 side strip left
        box(4, 8, 8, 9),                       # 3 side strip right
        box(4, 8, 5, 5) | box(4, 8, 8, 8),     # 4 columns next to the centre strip (spare)
        box(3, 6, 8, 10),                      # 5 upper-right quadrant (spare)
        box(8, 11, 3, 5),                      # 6 lower-left quadrant
        box(3, 11, 4, 9),                      # 7 central block (global orientation)
        box(8, 11, 8, 10),                     # 8 lower-right quadrant
        box(6, 8, 3, 5),                       # 9 equator left
        box(6, 8, 8, 10),                      # 10 equator right
        box(6, 8, 6, 7),                       # 11 equator centre (spare)
        box(2, 5, 6, 7),                       # 12 centre strip upper (spare)
        box(10, 13, 6, 7),                     # 13 centre strip lower (spare)
        box(6, 11, 2, 3),                      # 14 outer left (spare)
        box(6, 11, 10, 11),                    # 15 outer right (spare)
        box(0, 2, 5, 8),                       # 16 near field (spare)
        box(3, 6, 3, 5),                       # 17 upper-left quadrant (spare)
    ]
    assert len(regs) == NR
    for r, m in enumerate(regs):
        w = m.astype(np.float64) * safe
        W["pos_spatial"][:, RLOG + r] = np.log(np.maximum(w, 1e-6)).reshape(-1).astype(f32)
    for m in range(1, 8):
        om = 2 * math.pi * m / 28.0
        W["pos_spatial"][:, SPOS + 2 * (m - 1)] = np.cos(om * ii).reshape(-1)
        W["pos_spatial"][:, SPOS + 2 * (m - 1) + 1] = np.sin(om * ii).reshape(-1)
        W["pos_spatial"][:, SPOS + 14 + 2 * (m - 1)] = np.cos(om * jj).reshape(-1)
        W["pos_spatial"][:, SPOS + 14 + 2 * (m - 1) + 1] = np.sin(om * jj).reshape(-1)
    tt = np.arange(T)
    for k in range(1, 5):
        om = 2 * math.pi * k / 16.0
        W["pos_temporal"][:, TPOS + 2 * (k - 1)] = np.cos(om * tt)
        W["pos_temporal"][:, TPOS + 2 * (k - 1) + 1] = np.sin(om * tt)

    # ---------------- block 0 temporal: temporal mean of all filters, next-frame brightness ----------------
    tq = W["blocks.0.attn_temporal.qkv.weight"]
    tp = W["blocks.0.attn_temporal.proj.weight"]
    for k in range(NF):                       # head 0: uniform attention -> temporal mean
        tq[vr(0, k), RAW + k] = 1.0
        tp[FBAR + k, 0 * DH + k] = 1.0
    for k in range(1, 5):                     # head 1: attend to next frame
        om = 2 * math.pi * k / 16.0
        cch = TPOS + 2 * (k - 1)
        sch = cch + 1
        dc = 2 * (k - 1)
        ds = dc + 1
        g = 24.0
        tq[qr(1, dc), cch] = g * math.cos(om)
        tq[qr(1, dc), sch] = -g * math.sin(om)
        tq[qr(1, ds), sch] = g * math.cos(om)
        tq[qr(1, ds), cch] = g * math.sin(om)
        tq[kr(1, dc), cch] = 1.0
        tq[kr(1, ds), sch] = 1.0
    tq[vr(1, 0), RAW + 0] = 1.0
    tp[BNX, 1 * DH + 0] = 1.0

    # ---------------- block 0 spatial: neighbour patches of the temporal-mean image ----------------
    sq = W["blocks.0.attn_spatial.qkv.weight"]
    sp = W["blocks.0.attn_spatial.proj.weight"]
    offsets = [(0, 1), (1, 0), (1, 1), (1, -1)]
    for h, (di, dj) in enumerate(offsets):
        for m in range(1, 8):
            om = 2 * math.pi * m / 28.0
            for axis, sh in ((0, di), (1, dj)):
                cch = SPOS + 14 * axis + 2 * (m - 1)
                sch = cch + 1
                dc = 14 * axis + 2 * (m - 1)
                ds = dc + 1
                a = om * sh
                g = 24.0
                sq[qr(h, dc), cch] = g * math.cos(a)
                sq[qr(h, dc), sch] = -g * math.sin(a)
                sq[qr(h, ds), sch] = g * math.cos(a)
                sq[qr(h, ds), cch] = g * math.sin(a)
                sq[kr(h, dc), cch] = 1.0
                sq[kr(h, ds), sch] = 1.0
        sq[vr(h, 0), BBAR] = 1.0
        sp[NB + h, h * DH + 0] = 1.0

    # ---------------- block 0 MLP: rectification ----------------
    fc1 = W["blocks.0.fc1.weight"]
    b1 = W["blocks.0.fc1.bias"]
    fc2 = W["blocks.0.fc2.weight"]
    hid = [0]
    GA = 40.0

    def add_abs(in_terms, out_ch, coef):
        for sgn in (1.0, -1.0):
            hh = hid[0]
            for ch, cf in in_terms:
                fc1[hh, ch] += sgn * GA * cf
            fc2[out_ch, hh] += coef / GA
            hid[0] += 1

    EVc, EHc, D1c, D2c, TEXc, DBc, CUc, WAc, MOc, MFc = [NLC + n for n in range(10)]
    # static structure from the temporal-mean image (speckle suppressed)
    for fk, cf in ((1, 1.0), (5, 1.0), (10, 0.5), (11, 0.5)):
        add_abs([(FBAR + fk, 1.0)], EVc, cf)
    add_abs([(NB + 0, 1.0), (BBAR, -1.0)], EVc, 0.7)
    for fk, cf in ((2, 1.0), (6, 1.0), (12, 0.5), (13, 0.5)):
        add_abs([(FBAR + fk, 1.0)], EHc, cf)
    add_abs([(NB + 1, 1.0), (BBAR, -1.0)], EHc, 0.7)
    for fk in (3, 7):
        add_abs([(FBAR + fk, 1.0)], D1c, 1.0)
    add_abs([(NB + 2, 1.0), (BBAR, -1.0)], D1c, 0.7)
    for fk in (4, 8):
        add_abs([(FBAR + fk, 1.0)], D2c, 1.0)
    add_abs([(NB + 3, 1.0), (BBAR, -1.0)], D2c, 0.7)
    # per-frame speckle texture
    for fk in (14, 15):
        add_abs([(RAW + fk, 1.0)], TEXc, 1.0)
    # curvature
    add_abs([(FBAR + 16, 1.0)], CUc, 1.0)
    for fk in (17, 18, 19, 20):
        add_abs([(FBAR + fk, 1.0)], CUc, 0.5)
    # motion amplitude |x(t) - mean_t x| on brightness and edge filters; frame-to-frame change
    add_abs([(RAW + 0, 1.0), (BBAR, -1.0)], MOc, 1.0)
    for fk in (1, 2, 5, 6):
        add_abs([(RAW + fk, 1.0), (FBAR + fk, -1.0)], MOc, 0.5)
    add_abs([(RAW + 0, 1.0), (BNX, -1.0)], MFc, 1.0)
    # dark blob: relu(-centre_surround)
    hh = hid[0]
    fc1[hh, FBAR + 9] = -GA
    fc2[DBc, hh] = 1.0 / GA
    hid[0] += 1
    # wall indicator: clip((Bbar-0.12)/0.2, 0, 1)   (cavity dark, wall bright)
    for thr, sgn in ((0.12, 1.0), (0.32, -1.0)):
        hh = hid[0]
        fc1[hh, BBAR] = GA
        b1[hh] = -GA * thr
        fc2[WAc, hh] = sgn / (GA * 0.2)
        hid[0] += 1

    # ---------------- block 1 temporal: temporal mean of rectified features ----------------
    tq = W["blocks.1.attn_temporal.qkv.weight"]
    tp = W["blocks.1.attn_temporal.proj.weight"]
    for n in range(10):
        tq[vr(0, n), NLC + n] = 1.0
        tp[TM + n, n] = 1.0

    # ---------------- blocks 1-3 spatial: anatomical region pooling ----------------
    for b in (1, 2, 3):
        sq = W["blocks.%d.attn_spatial.qkv.weight" % b]
        sp = W["blocks.%d.attn_spatial.proj.weight" % b]
        for h in range(NH):
            r = (b - 1) * NH + h
            sq[qr(h, 0), CONST] = 8.0
            sq[kr(h, 0), RLOG + r] = 1.0
            sq[vr(h, 0), BBAR] = 1.0
            sp[POOL + r * NPF + 0, h * DH + 0] = 1.0
            for n in range(10):
                sq[vr(h, 1 + n), TM + n] = 1.0
                sp[POOL + r * NPF + 1 + n, h * DH + 1 + n] = 1.0

    # ---------------- block 4 MLP: level-1 evidence (near-binary features) ----------------
    def Pc(r, f):
        return POOL + r * NPF + f

    fB, fEV, fEH, fD1, fD2, fTEX, fDB, fCU, fWA, fMO, fMF = range(11)

    def delta(r1, r2, s=1.0):
        return [(Pc(r1, fB), s / 0.08), (Pc(r2, fB), -s / 0.08),
                (Pc(r1, fWA), s / 0.3), (Pc(r2, fWA), -s / 0.3)]

    fc1 = W["blocks.4.fc1.weight"]
    b1 = W["blocks.4.fc1.bias"]
    fc2 = W["blocks.4.fc2.weight"]
    b2 = W["blocks.4.fc2.bias"]
    hid = [0]
    GS = 6.0

    def add_sat(e, terms, bias=0.0):
        for off, sgn in ((1.0, 1.0), (-1.0, -1.0)):
            hh = hid[0]
            for ch, cf in terms:
                fc1[hh, ch] += GS * cf
            b1[hh] = GS * (bias + off)
            fc2[EV1 + e, hh] = sgn / GS
            hid[0] += 1
        b2[EV1 + e] += -1.0

    tE = 0.02
    eH, eHa, eHb, eL, eS, eX, eN, eXL = 0, 1, 2, 3, 4, 5, 6, 7
    # H: horizontal walls dominate the central block by 1.25x (parasternal vs apical)
    add_sat(eH, [(Pc(7, fEH), 1 / tE), (Pc(7, fEV), -1.25 / tE)])
    # Ha / Hb: graded horizontal dominance (1.58x, 2.03x): long-axis layers vs short-axis ring
    add_sat(eHa, [(Pc(7, fEH), 1 / tE), (Pc(7, fEV), -1.58 / tE)])
    add_sat(eHb, [(Pc(7, fEH), 1 / tE), (Pc(7, fEV), -2.03 / tE)])
    # L: lateral equator regions are also horizontally dominated (layers continue sideways)
    add_sat(eL, [(Pc(9, fEH), 0.5 / tE), (Pc(10, fEH), 0.5 / tE),
                 (Pc(9, fEV), -0.7 / tE), (Pc(10, fEV), -0.7 / tE)])
    # S: centre strip brighter than side strips (central septum)
    add_sat(eS, delta(1, 2, 1.5) + delta(1, 3, 1.5))
    # X: "\"-oriented walls dominate "/"-oriented walls in the lower-right quadrant
    add_sat(eX, [(Pc(8, fD2), 1 / 0.005), (Pc(8, fD1), -1 / 0.005)])
    # N: right side strip brighter than left side strip at mid depth
    add_sat(eN, delta(3, 2, 3.0))
    # XL: mirror of X - "/"-oriented walls dominate "\"-oriented walls in the lower-left quadrant
    add_sat(eXL, [(Pc(6, fD1), 1 / 0.005), (Pc(6, fD2), -1 / 0.005)])

    # ---------------- block 5 MLP: level-2 conjunction cells (apical branch) ----------------
    fc1 = W["blocks.5.fc1.weight"]
    b1 = W["blocks.5.fc1.bias"]
    fc2 = W["blocks.5.fc2.weight"]
    conj = [
        ([(eX, 1.0), (eN, 1.0), (eH, -1.0)], -2.0),                               # 0 X+ N+        -> A3C
        ([(eX, 1.0), (eN, -1.0), (eH, -1.0)], -2.0),                              # 1 X+ N-        -> A2C
        ([(eX, -1.0), (eS, 1.0), (eH, -1.0)], -2.0),                              # 2 X- S+        -> A4C
        ([(eX, -1.0), (eS, -1.0), (eXL, 1.0), (eH, -1.0)], -3.0),                 # 3 X- S- XL+    -> A2C
        ([(eX, -1.0), (eS, -1.0), (eXL, -1.0), (eN, 1.0), (eH, -1.0)], -4.0),     # 4 X- S- XL- N+ -> A3C
        ([(eX, -1.0), (eS, -1.0), (eXL, -1.0), (eN, -1.0), (eH, -1.0)], -4.0),    # 5 X- S- XL- N- -> A4C
    ]
    assert len(conj) == N2
    for n, (terms, bias) in enumerate(conj):
        for e, cf in terms:
            fc1[n, EV1 + e] = GS * cf
        b1[n] = GS * bias
        fc2[EV2 + n, n] = 1.0 / GS

    # ---------------- classification head: hierarchical, zero bias ----------------
    # classes: 0=A2C, 1=A3C, 2=A4C, 3=PSAX, 4=PLAX
    hw = np.zeros((5, D), dtype=np.float64)
    CW = 4.0
    hw[1, EV2 + 0] = CW
    hw[0, EV2 + 1] = CW
    hw[2, EV2 + 2] = CW
    hw[0, EV2 + 3] = CW
    hw[1, EV2 + 4] = CW
    hw[2, EV2 + 5] = CW
    # stage 1: parasternal vs apical
    hw[:, EV1 + eH] = [-2.0, -2.0, -2.0, 2.0, 2.0]
    # parasternal branch: PLAX iff (Ha + Hb + 0.5 L) > 0
    hw[3, EV1 + eHa] = -0.5
    hw[4, EV1 + eHa] = 0.5
    hw[3, EV1 + eHb] = -0.5
    hw[4, EV1 + eHb] = 0.5
    hw[3, EV1 + eL] = -0.25
    hw[4, EV1 + eL] = 0.25
    # small apical fallbacks (used only when features are not saturated)
    hw[1, EV1 + eX] = 0.2
    hw[2, EV1 + eX] = -0.2
    hw[2, EV1 + eS] = 0.2
    hw[0, EV1 + eS] = -0.1
    hw[1, EV1 + eN] = 0.1
    hw[0, EV1 + eN] = -0.1
    W["heads.views.weight"] = hw.astype(f32)
    W["heads.views.bias"] = np.zeros((5,), f32)

    out = {}
    for k_, a in W.items():
        a = np.nan_to_num(np.asarray(a, dtype=f32))
        out[k_] = np.ascontiguousarray(a)
    return out
```

This round keeps the rules that round 4 confirmed and swaps in two new cues where the old ones were not helping. I have not run the code.

**What round 4 showed**
- **N works for A2C versus A3C.** Among clips with "\"-dominant walls in the lower-right quadrant (X positive), the right side strip was brighter than the left in about 54% of A3C clips and 14% of A2C clips.
- **X positive rules out A4C.** No A4C clip that reached the apical branch (0 of 49) had X positive.
- **E added nothing for PSAX versus PLAX.** Using it in the middle band of horizontal dominance gave 77 of 120 correct on the two classes, against 79 with the plain 2× cut. Within that band E fired about equally for both classes, so it is dropped.

**What this round changes**
- **Parasternal branch:** E is replaced by a new cue L in the 1.58×–2.03× band: whether the lateral mid-depth regions are also horizontally dominated. PLAX layers should continue sideways and a ring's sides should not. Outside the band the rule is unchanged. If L is random this should cost about three clips.
- **Apical branch:** the X-positive and "X negative, S positive → A4C" rules are unchanged. The one remaining cell (X negative, S negative, previously all called A2C) is now split.
  - XL positive → A2C. XL is the mirror of X: "/"-dominant walls in the lower-left quadrant, which I am guessing A4C rarely shows.
  - XL negative with N positive → A3C.
  - XL negative with N negative → A4C.

**Why that cell.** It was roughly an even split between A2C and A4C already, so testing XL and N there costs almost nothing. The result tells me whether either cue can safely be applied to the much larger "X negative, S positive" cell in the final round; that cell currently sends about 31 A2C/A3C clips to A4C.


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.550 (chance 0.200), accuracy 0.550
class            recall    clips you assigned to it
A2C               0.400                          44
A3C               0.283                          29
A4C               0.650                          85
PSAX Mitral       0.633                          78
PLAX Standard     0.783                          64
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        24             4            25             6             1
A3C                        14            17            18            11             0
A4C                         5             5            39            11             0
PSAX Mitral                 1             2             3            38            16
PLAX Standard               0             1             0            12            47
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import math
import numpy as np


def build_weights():
    D, NH, DH, FF, GR, T, NBLK = 384, 6, 64, 1536, 14, 16, 12
    f32 = np.float32

    # ---------------- residual-stream channel layout ----------------
    cur = [0]

    def alloc(n):
        s = cur[0]
        cur[0] += n
        return s

    NF, NR, NPF = 21, 18, 11
    N1, N2 = 8, 6
    RAW = alloc(NF)          # per-frame within-patch filter responses
    CONST = alloc(1)         # constant 1
    RLOG = alloc(NR)         # log region masks (keys of region-pooling attention)
    SPOS = alloc(28)         # 2D sinusoidal position code (neighbour attention)
    TPOS = alloc(8)          # temporal sinusoidal code
    FBAR = alloc(NF)         # temporal means of all filters (FBAR+0 = mean brightness)
    BNX = alloc(1)           # next-frame brightness
    NB = alloc(4)            # neighbour-patch mean brightness (right, down, down-right, down-left)
    NLC = alloc(10)          # rectified features
    TM = alloc(10)           # temporal means of rectified features
    POOL = alloc(NR * NPF)   # region-pooled features
    EV1 = alloc(N1)          # level-1 evidence (H, Ha, Hb, L, S, X, N, XL)
    EV2 = alloc(N2)          # level-2 conjunction cells
    assert cur[0] <= D
    BBAR = FBAR + 0

    W = {}
    W["pos_spatial"] = np.zeros((GR * GR, D), f32)
    W["pos_temporal"] = np.zeros((T, D), f32)
    W["patch_embed.weight"] = np.zeros((D, 256), f32)
    W["patch_embed.bias"] = np.zeros((D,), f32)
    for b in range(NBLK):
        p = "blocks.%d." % b
        for a in ("attn_temporal", "attn_spatial"):
            W[p + a + ".qkv.weight"] = np.zeros((3 * D, D), f32)
            W[p + a + ".qkv.bias"] = np.zeros((3 * D,), f32)
            W[p + a + ".proj.weight"] = np.zeros((D, D), f32)
            W[p + a + ".proj.bias"] = np.zeros((D,), f32)
        W[p + "fc1.weight"] = np.zeros((FF, D), f32)
        W[p + "fc1.bias"] = np.zeros((FF,), f32)
        W[p + "fc2.weight"] = np.zeros((D, FF), f32)
        W[p + "fc2.bias"] = np.zeros((D,), f32)

    def qr(h, d):
        return h * DH + d

    def kr(h, d):
        return D + h * DH + d

    def vr(h, d):
        return 2 * D + h * DH + d

    # ---------------- patch embedding: diverse within-patch filters ----------------
    u, v = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    y = u - 7.5
    x = v - 7.5

    def zn(f):
        f = np.asarray(f, dtype=np.float64)
        f = f - f.mean()
        return f / (np.abs(f).sum() / 2.0)

    def band(cond):
        return zn(np.where(cond, 1.0, -1.0))

    rr = np.sqrt(x ** 2 + y ** 2)
    filt = [
        np.ones((16, 16)) / 256.0,                       # 0 mean brightness
        zn(np.sign(x)), zn(np.sign(y)),                  # 1,2 odd edges (vertical / horizontal walls)
        zn(np.sign(x + y)), zn(np.sign(x - y)),          # 3,4 odd edges ("/" and "\" walls)
        band(np.abs(x) < 4), band(np.abs(y) < 4),        # 5,6 ridges (vertical / horizontal)
        band(np.abs(x + y) < 5.66), band(np.abs(x - y) < 5.66),  # 7,8 diagonal ridges
        band((np.abs(x) < 4) & (np.abs(y) < 4)),         # 9 centre-surround
        zn(np.cos(np.pi * x / 4)), zn(np.sin(np.pi * x / 4)),    # 10,11 fine x Gabors
        zn(np.cos(np.pi * y / 4)), zn(np.sin(np.pi * y / 4)),    # 12,13 fine y Gabors
        zn((-1.0) ** ((u // 2) + (v // 2))),             # 14 speckle (2px)
        zn((-1.0) ** ((u // 4) + (v // 4))),             # 15 speckle (4px)
        band((rr >= 3.5) & (rr <= 6.5)),                 # 16 ring
    ]
    for (y0, x0) in ((14.0, 0.0), (-14.0, 0.0), (0.0, 14.0), (0.0, -14.0)):  # 17-20 arcs
        dd = np.sqrt((y - y0) ** 2 + (x - x0) ** 2)
        filt.append(band(np.abs(dd - 14.0) < 2.5))
    assert len(filt) == NF
    for k, f in enumerate(filt):
        W["patch_embed.weight"][RAW + k, :] = f.reshape(-1).astype(f32)
    W["patch_embed.bias"][CONST] = 1.0

    # ---------------- positional encodings ----------------
    ii, jj = np.meshgrid(np.arange(GR), np.arange(GR), indexing="ij")
    yc = ii + 0.5
    xc = jj + 0.5
    dx = xc - 7.0
    ang = np.degrees(np.arctan2(np.abs(dx), yc))
    rad = np.sqrt(dx ** 2 + yc ** 2)
    # conservative ("safe") sector cone: robust to narrow / squeezed sectors
    safe = np.clip((33.0 - ang) / 8.0, 0, 1) * np.clip((14.8 - rad) / 1.5, 0, 1)

    def box(r0, r1, c0, c1):
        return (ii >= r0) & (ii <= r1) & (jj >= c0) & (jj <= c1)

    regs = [
        box(2, 12, 0, 13),                     # 0 CORE
        box(4, 8, 6, 7),                       # 1 centre strip
        box(4, 8, 4, 5),                       # 2 side strip left
        box(4, 8, 8, 9),                       # 3 side strip right
        box(4, 8, 5, 5) | box(4, 8, 8, 8),     # 4 columns next to the centre strip (spare)
        box(3, 6, 8, 10),                      # 5 upper-right quadrant (spare)
        box(8, 11, 3, 5),                      # 6 lower-left quadrant
        box(3, 11, 4, 9),                      # 7 central block (global orientation)
        box(8, 11, 8, 10),                     # 8 lower-right quadrant
        box(6, 8, 3, 5),                       # 9 equator left
        box(6, 8, 8, 10),                      # 10 equator right
        box(6, 8, 6, 7),                       # 11 equator centre (spare)
        box(2, 5, 6, 7),                       # 12 centre strip upper (spare)
        box(10, 13, 6, 7),                     # 13 centre strip lower (spare)
        box(6, 11, 2, 3),                      # 14 outer left (spare)
        box(6, 11, 10, 11),                    # 15 outer right (spare)
        box(0, 2, 5, 8),                       # 16 near field (spare)
        box(3, 6, 3, 5),                       # 17 upper-left quadrant (spare)
    ]
    assert len(regs) == NR
    for r, m in enumerate(regs):
        w = m.astype(np.float64) * safe
        W["pos_spatial"][:, RLOG + r] = np.log(np.maximum(w, 1e-6)).reshape(-1).astype(f32)
    for m in range(1, 8):
        om = 2 * math.pi * m / 28.0
        W["pos_spatial"][:, SPOS + 2 * (m - 1)] = np.cos(om * ii).reshape(-1)
        W["pos_spatial"][:, SPOS + 2 * (m - 1) + 1] = np.sin(om * ii).reshape(-1)
        W["pos_spatial"][:, SPOS + 14 + 2 * (m - 1)] = np.cos(om * jj).reshape(-1)
        W["pos_spatial"][:, SPOS + 14 + 2 * (m - 1) + 1] = np.sin(om * jj).reshape(-1)
    tt = np.arange(T)
    for k in range(1, 5):
        om = 2 * math.pi * k / 16.0
        W["pos_temporal"][:, TPOS + 2 * (k - 1)] = np.cos(om * tt)
        W["pos_temporal"][:, TPOS + 2 * (k - 1) + 1] = np.sin(om * tt)

    # ---------------- block 0 temporal: temporal mean of all filters, next-frame brightness ----------------
    tq = W["blocks.0.attn_temporal.qkv.weight"]
    tp = W["blocks.0.attn_temporal.proj.weight"]
    for k in range(NF):                       # head 0: uniform attention -> temporal mean
        tq[vr(0, k), RAW + k] = 1.0
        tp[FBAR + k, 0 * DH + k] = 1.0
    for k in range(1, 5):                     # head 1: attend to next frame
        om = 2 * math.pi * k / 16.0
        cch = TPOS + 2 * (k - 1)
        sch = cch + 1
        dc = 2 * (k - 1)
        ds = dc + 1
        g = 24.0
        tq[qr(1, dc), cch] = g * math.cos(om)
        tq[qr(1, dc), sch] = -g * math.sin(om)
        tq[qr(1, ds), sch] = g * math.cos(om)
        tq[qr(1, ds), cch] = g * math.sin(om)
        tq[kr(1, dc), cch] = 1.0
        tq[kr(1, ds), sch] = 1.0
    tq[vr(1, 0), RAW + 0] = 1.0
    tp[BNX, 1 * DH + 0] = 1.0

    # ---------------- block 0 spatial: neighbour patches of the temporal-mean image ----------------
    sq = W["blocks.0.attn_spatial.qkv.weight"]
    sp = W["blocks.0.attn_spatial.proj.weight"]
    offsets = [(0, 1), (1, 0), (1, 1), (1, -1)]
    for h, (di, dj) in enumerate(offsets):
        for m in range(1, 8):
            om = 2 * math.pi * m / 28.0
            for axis, sh in ((0, di), (1, dj)):
                cch = SPOS + 14 * axis + 2 * (m - 1)
                sch = cch + 1
                dc = 14 * axis + 2 * (m - 1)
                ds = dc + 1
                a = om * sh
                g = 24.0
                sq[qr(h, dc), cch] = g * math.cos(a)
                sq[qr(h, dc), sch] = -g * math.sin(a)
                sq[qr(h, ds), sch] = g * math.cos(a)
                sq[qr(h, ds), cch] = g * math.sin(a)
                sq[kr(h, dc), cch] = 1.0
                sq[kr(h, ds), sch] = 1.0
        sq[vr(h, 0), BBAR] = 1.0
        sp[NB + h, h * DH + 0] = 1.0

    # ---------------- block 0 MLP: rectification ----------------
    fc1 = W["blocks.0.fc1.weight"]
    b1 = W["blocks.0.fc1.bias"]
    fc2 = W["blocks.0.fc2.weight"]
    hid = [0]
    GA = 40.0

    def add_abs(in_terms, out_ch, coef):
        for sgn in (1.0, -1.0):
            hh = hid[0]
            for ch, cf in in_terms:
                fc1[hh, ch] += sgn * GA * cf
            fc2[out_ch, hh] += coef / GA
            hid[0] += 1

    EVc, EHc, D1c, D2c, TEXc, DBc, CUc, WAc, MOc, MFc = [NLC + n for n in range(10)]
    # static structure from the temporal-mean image (speckle suppressed)
    for fk, cf in ((1, 1.0), (5, 1.0), (10, 0.5), (11, 0.5)):
        add_abs([(FBAR + fk, 1.0)], EVc, cf)
    add_abs([(NB + 0, 1.0), (BBAR, -1.0)], EVc, 0.7)
    for fk, cf in ((2, 1.0), (6, 1.0), (12, 0.5), (13, 0.5)):
        add_abs([(FBAR + fk, 1.0)], EHc, cf)
    add_abs([(NB + 1, 1.0), (BBAR, -1.0)], EHc, 0.7)
    for fk in (3, 7):
        add_abs([(FBAR + fk, 1.0)], D1c, 1.0)
    add_abs([(NB + 2, 1.0), (BBAR, -1.0)], D1c, 0.7)
    for fk in (4, 8):
        add_abs([(FBAR + fk, 1.0)], D2c, 1.0)
    add_abs([(NB + 3, 1.0), (BBAR, -1.0)], D2c, 0.7)
    # per-frame speckle texture
    for fk in (14, 15):
        add_abs([(RAW + fk, 1.0)], TEXc, 1.0)
    # curvature
    add_abs([(FBAR + 16, 1.0)], CUc, 1.0)
    for fk in (17, 18, 19, 20):
        add_abs([(FBAR + fk, 1.0)], CUc, 0.5)
    # motion amplitude |x(t) - mean_t x| on brightness and edge filters; frame-to-frame change
    add_abs([(RAW + 0, 1.0), (BBAR, -1.0)], MOc, 1.0)
    for fk in (1, 2, 5, 6):
        add_abs([(RAW + fk, 1.0), (FBAR + fk, -1.0)], MOc, 0.5)
    add_abs([(RAW + 0, 1.0), (BNX, -1.0)], MFc, 1.0)
    # dark blob: relu(-centre_surround)
    hh = hid[0]
    fc1[hh, FBAR + 9] = -GA
    fc2[DBc, hh] = 1.0 / GA
    hid[0] += 1
    # wall indicator: clip((Bbar-0.12)/0.2, 0, 1)   (cavity dark, wall bright)
    for thr, sgn in ((0.12, 1.0), (0.32, -1.0)):
        hh = hid[0]
        fc1[hh, BBAR] = GA
        b1[hh] = -GA * thr
        fc2[WAc, hh] = sgn / (GA * 0.2)
        hid[0] += 1

    # ---------------- block 1 temporal: temporal mean of rectified features ----------------
    tq = W["blocks.1.attn_temporal.qkv.weight"]
    tp = W["blocks.1.attn_temporal.proj.weight"]
    for n in range(10):
        tq[vr(0, n), NLC + n] = 1.0
        tp[TM + n, n] = 1.0

    # ---------------- blocks 1-3 spatial: anatomical region pooling ----------------
    for b in (1, 2, 3):
        sq = W["blocks.%d.attn_spatial.qkv.weight" % b]
        sp = W["blocks.%d.attn_spatial.proj.weight" % b]
        for h in range(NH):
            r = (b - 1) * NH + h
            sq[qr(h, 0), CONST] = 8.0
            sq[kr(h, 0), RLOG + r] = 1.0
            sq[vr(h, 0), BBAR] = 1.0
            sp[POOL + r * NPF + 0, h * DH + 0] = 1.0
            for n in range(10):
                sq[vr(h, 1 + n), TM + n] = 1.0
                sp[POOL + r * NPF + 1 + n, h * DH + 1 + n] = 1.0

    # ---------------- block 4 MLP: level-1 evidence (near-binary features) ----------------
    def Pc(r, f):
        return POOL + r * NPF + f

    fB, fEV, fEH, fD1, fD2, fTEX, fDB, fCU, fWA, fMO, fMF = range(11)

    def delta(r1, r2, s=1.0):
        return [(Pc(r1, fB), s / 0.08), (Pc(r2, fB), -s / 0.08),
                (Pc(r1, fWA), s / 0.3), (Pc(r2, fWA), -s / 0.3)]

    fc1 = W["blocks.4.fc1.weight"]
    b1 = W["blocks.4.fc1.bias"]
    fc2 = W["blocks.4.fc2.weight"]
    b2 = W["blocks.4.fc2.bias"]
    hid = [0]
    GS = 6.0

    def add_sat(e, terms, bias=0.0):
        for off, sgn in ((1.0, 1.0), (-1.0, -1.0)):
            hh = hid[0]
            for ch, cf in terms:
                fc1[hh, ch] += GS * cf
            b1[hh] = GS * (bias + off)
            fc2[EV1 + e, hh] = sgn / GS
            hid[0] += 1
        b2[EV1 + e] += -1.0

    tE = 0.02
    eH, eHa, eHb, eL, eS, eX, eN, eXL = 0, 1, 2, 3, 4, 5, 6, 7
    # H: horizontal walls dominate the central block by 1.25x (parasternal vs apical)
    add_sat(eH, [(Pc(7, fEH), 1 / tE), (Pc(7, fEV), -1.25 / tE)])
    # Ha / Hb: graded horizontal dominance (1.58x, 2.03x): long-axis layers vs short-axis ring
    add_sat(eHa, [(Pc(7, fEH), 1 / tE), (Pc(7, fEV), -1.58 / tE)])
    add_sat(eHb, [(Pc(7, fEH), 1 / tE), (Pc(7, fEV), -2.03 / tE)])
    # L: lateral equator regions are also horizontally dominated (layers continue sideways)
    add_sat(eL, [(Pc(9, fEH), 0.5 / tE), (Pc(10, fEH), 0.5 / tE),
                 (Pc(9, fEV), -0.7 / tE), (Pc(10, fEV), -0.7 / tE)])
    # S: centre strip brighter than side strips (central septum)
    add_sat(eS, delta(1, 2, 1.5) + delta(1, 3, 1.5))
    # X: "\"-oriented walls dominate "/"-oriented walls in the lower-right quadrant
    add_sat(eX, [(Pc(8, fD2), 1 / 0.005), (Pc(8, fD1), -1 / 0.005)])
    # N: right side strip brighter than left side strip at mid depth
    add_sat(eN, delta(3, 2, 3.0))
    # XL: mirror of X - "/"-oriented walls dominate "\"-oriented walls in the lower-left quadrant
    add_sat(eXL, [(Pc(6, fD1), 1 / 0.005), (Pc(6, fD2), -1 / 0.005)])

    # ---------------- block 5 MLP: level-2 conjunction cells (apical branch) ----------------
    fc1 = W["blocks.5.fc1.weight"]
    b1 = W["blocks.5.fc1.bias"]
    fc2 = W["blocks.5.fc2.weight"]
    conj = [
        ([(eX, 1.0), (eN, 1.0), (eH, -1.0)], -2.0),                               # 0 X+ N+        -> A3C
        ([(eX, 1.0), (eN, -1.0), (eH, -1.0)], -2.0),                              # 1 X+ N-        -> A2C
        ([(eX, -1.0), (eS, 1.0), (eH, -1.0)], -2.0),                              # 2 X- S+        -> A4C
        ([(eX, -1.0), (eS, -1.0), (eXL, 1.0), (eH, -1.0)], -3.0),                 # 3 X- S- XL+    -> A2C
        ([(eX, -1.0), (eS, -1.0), (eXL, -1.0), (eN, 1.0), (eH, -1.0)], -4.0),     # 4 X- S- XL- N+ -> A3C
        ([(eX, -1.0), (eS, -1.0), (eXL, -1.0), (eN, -1.0), (eH, -1.0)], -4.0),    # 5 X- S- XL- N- -> A4C
    ]
    assert len(conj) == N2
    for n, (terms, bias) in enumerate(conj):
        for e, cf in terms:
            fc1[n, EV1 + e] = GS * cf
        b1[n] = GS * bias
        fc2[EV2 + n, n] = 1.0 / GS

    # ---------------- classification head: hierarchical, zero bias ----------------
    # classes: 0=A2C, 1=A3C, 2=A4C, 3=PSAX, 4=PLAX
    hw = np.zeros((5, D), dtype=np.float64)
    CW = 4.0
    hw[1, EV2 + 0] = CW
    hw[0, EV2 + 1] = CW
    hw[2, EV2 + 2] = CW
    hw[0, EV2 + 3] = CW
    hw[1, EV2 + 4] = CW
    hw[2, EV2 + 5] = CW
    # stage 1: parasternal vs apical
    hw[:, EV1 + eH] = [-2.0, -2.0, -2.0, 2.0, 2.0]
    # parasternal branch: PLAX iff (Ha + Hb + 0.5 L) > 0
    hw[3, EV1 + eHa] = -0.5
    hw[4, EV1 + eHa] = 0.5
    hw[3, EV1 + eHb] = -0.5
    hw[4, EV1 + eHb] = 0.5
    hw[3, EV1 + eL] = -0.25
    hw[4, EV1 + eL] = 0.25
    # small apical fallbacks (used only when features are not saturated)
    hw[1, EV1 + eX] = 0.2
    hw[2, EV1 + eX] = -0.2
    hw[2, EV1 + eS] = 0.2
    hw[0, EV1 + eS] = -0.1
    hw[1, EV1 + eN] = 0.1
    hw[0, EV1 + eN] = -0.1
    W["heads.views.weight"] = hw.astype(f32)
    W["heads.views.bias"] = np.zeros((5,), f32)

    out = {}
    for k_, a in W.items():
        a = np.nan_to_num(np.asarray(a, dtype=f32))
        out[k_] = np.ascontiguousarray(a)
    return out
```

</details>
