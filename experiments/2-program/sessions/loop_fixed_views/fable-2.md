# Programming · loop_fixed_views · Claude Fable 5.2

|  |  |
|---|---|
| Experiment | loop_fixed_views |
| Arm / run | fable_20261126T060841Z_5908d6 |
| Writer | Claude Fable 5.2 |
| Task | views |

## Test AUROC by round

The round marked * had the best validation AUROC.

| Test set | Round | AUROC |
|---|---|---|
| views_cardiobench | 0 | 0.59 |
| views_cardiobench | 1 | 0.72 |
| views_cardiobench | 2 | 0.74 |
| views_cardiobench | 3 | 0.72 |
| views_cardiobench | 4 | 0.73 |
| views_cardiobench | 5 * | 0.75 |
| views_private (5) | 0 | 0.67 |
| views_private (5) | 1 | 0.75 |
| views_private (5) | 2 | 0.81 |
| views_private (5) | 3 | 0.79 |
| views_private (5) | 4 | 0.80 |
| views_private (5) | 5 * | 0.81 |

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


def build_weights():
    f32 = np.float32
    D, DF, DH, NL = 384, 1536, 64, 12

    # ---------------- residual-stream layout ----------------
    ptr = [0]

    def take(k):
        s = ptr[0]
        ptr[0] += k
        assert ptr[0] <= D
        return list(range(s, s + k))

    F = take(31)                       # raw within-patch filter responses
    ROW = take(14); COL = take(14)     # one-hot spatial coordinates
    TIME = take(16)                    # one-hot frame index
    TM = take(5)                       # temporal mean of [mean, 4 gradients]
    U, DN, LF, RT_, MIR, GLOB = take(6)  # neighbour / mirror / global intensity
    EO = take(4)                       # orientation energies (normal 0,45,90,135 deg)
    TEX, MOT, PV, PH, AS = take(5)     # texture, motion amp, patch-scale ridges, asymmetry
    PREV = take(5); MAXT, MINT = take(2)
    UL, UR, DL, DR, LR2, UD2 = take(6)
    VEL, PD1, PD2, PV2, PH2 = take(5)
    CH = take(7); SCH = take(7)        # channel maps and 3x3-smoothed channel maps
    CLS = take(5)

    # ---------------- patch filters ----------------
    lin = (np.arange(16) - 7.5) / 7.5
    yy, xx = np.meshgrid(lin, lin, indexing="ij")      # yy: down, xx: right
    rad = np.sqrt(xx ** 2 + yy ** 2)

    def zn(w):
        w = w - w.mean()
        return w / max(float(w[w > 0].sum()), 1e-9)

    filts = [np.full((16, 16), 1.0 / 256.0)]
    dirs = [(math.cos(math.radians(t)), math.sin(math.radians(t))) for t in (0, 45, 90, 135)]
    for cx, sy in dirs:                                  # odd edge filters
        d = xx * cx + yy * sy
        filts.append(zn(d * np.exp(-d * d / (2 * 0.5 ** 2))))
    for cx, sy in dirs:                                  # even ridge (bright wall) filters
        d = xx * cx + yy * sy
        filts.append(zn((1 - d * d / 0.3 ** 2) * np.exp(-d * d / (2 * 0.3 ** 2))))
    env = np.exp(-(rad ** 2) / (2 * 0.7 ** 2))
    for cx, sy in dirs:                                  # Gabor quadrature pairs
        d = xx * cx + yy * sy
        filts.append(zn(np.cos(2 * np.pi * d) * env))
        filts.append(zn(np.sin(2 * np.pi * d) * env))
    ii, jj = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    for t in [(-1.0) ** (ii + jj), (-1.0) ** jj, (-1.0) ** ii,
              (-1.0) ** (jj // 2), (-1.0) ** (ii // 2), (-1.0) ** (ii // 2 + jj // 2)]:
        filts.append(zn(t))                              # speckle / texture
    g1 = np.exp(-rad ** 2 / (2 * 0.3 ** 2)); g2 = np.exp(-rad ** 2 / (2 * 0.8 ** 2))
    filts.append(zn(g1 / g1.sum() - g2 / g2.sum()))      # centre-surround
    filts.append(zn(xx ** 2 - yy ** 2)); filts.append(zn(xx * yy))   # curvature
    for sx in (1, -1):
        for sy_ in (1, -1):
            filts.append(zn(((sx * xx > 0) & (sy_ * yy > 0)).astype(float)))  # corner arcs
    filts.append(zn(np.exp(-(rad - 0.7) ** 2 / (2 * 0.15 ** 2))))    # annulus
    assert len(filts) == 31
    pe_w = np.zeros((D, 256), f32)
    for i, fl in enumerate(filts):
        pe_w[F[i], :] = fl.reshape(256)
    F0 = F[0]; FG = F[1:5]; FR = F[5:9]
    FGC = [F[9 + 2 * i] for i in range(4)]; FGS = [F[10 + 2 * i] for i in range(4)]
    FTEX = F[17:23]; FCS = F[23]; FCURV = F[24:31]

    # ---------------- anatomical regions on the 14x14 grid ----------------
    rr = np.arange(14)[:, None] + np.zeros((1, 14)); cc = np.arange(14)[None, :] + np.zeros((14, 1))
    y = rr + 0.5; x = cc - 6.5
    IN = (np.abs(x) <= 0.95 * y + 0.5) & (np.sqrt(x * x + y * y) <= 13.6)

    def box(r0, r1, c0, c1):
        m = np.zeros((14, 14), bool)
        m[r0:r1 + 1, c0:c1 + 1] = True
        return m & IN

    dy = y - 7.0; dx = x; rho = np.sqrt(dx * dx + dy * dy)
    ring = (rho >= 2.4) & (rho <= 3.9)
    diag = ring & (np.abs(dy) >= 0.55 * np.abs(dx)) & (np.abs(dx) >= 0.55 * np.abs(dy))
    regions = {
        "C67": box(2, 7, 6, 7), "L45": box(3, 7, 4, 5), "R89": box(3, 7, 8, 9),
        "L34": box(3, 7, 3, 4), "R910": box(3, 7, 9, 10), "UC": box(2, 8, 3, 10),
        "VP": box(7, 8, 3, 10), "APX": box(1, 3, 5, 8),
        "AOR": box(7, 9, 8, 10), "AOL": box(7, 9, 3, 5),
        "DISK": (rho < 1.9) & IN,
        "RT": ring & (dy < 0) & (np.abs(dy) > np.abs(dx)), "RB": ring & (dy > 0) & (np.abs(dy) > np.abs(dx)),
        "RL": ring & (dx < 0) & (np.abs(dx) > np.abs(dy)), "RR": ring & (dx > 0) & (np.abs(dx) > np.abs(dy)),
        "RD1": diag & (dx * dy > 0), "RD2": diag & (dx * dy < 0),
        "OUT": (rho >= 4.6) & (rho <= 6.2) & IN,
        "PC": box(3, 10, 2, 11), "PW": box(9, 10, 3, 10), "PCAV": box(6, 7, 2, 7),
        "PSEP": box(4, 5, 3, 8), "PVAL": box(5, 8, 7, 10), "PNEAR": box(1, 3, 0, 13),
    }
    REGD = {n: take(1)[0] for n in regions}

    # ---------------- decision spec (region means of channels) ----------------
    BR, OV, OH, D1, D2, MO, ASY = range(7)

    def g(reg, ch):
        return {(reg, ch): 1.0}

    def comb(*terms):
        o = {}
        for c, e in terms:
            for k, v in e.items():
                o[k] = o.get(k, 0.0) + c * v
        return o

    def sub(a, b):
        return comb((1.0, a), (-1.0, b))

    aL = sub(g("C67", BR), g("L45", BR)); aR = sub(g("C67", BR), g("R89", BR))
    bL = sub(g("L34", BR), g("C67", BR)); bR = sub(g("R910", BR), g("C67", BR))
    qT = sub(g("RT", BR), g("DISK", BR)); qB = sub(g("RB", BR), g("DISK", BR))
    qL = sub(g("RL", BR), g("DISK", BR)); qR = sub(g("RR", BR), g("DISK", BR))
    feats = [
        ("apical", "lin", sub(g("UC", OV), g("UC", OH)), None),
        ("a4s", "softmin", aL, aR),
        ("a4o", "lin", comb((1, g("C67", OV)), (-.5, g("L45", OV)), (-.5, g("R89", OV))), None),
        ("apmo", "lin", sub(g("VP", MO), g("APX", MO)), None),
        ("a2s", "softmin", bL, bR),
        ("a2o", "lin", comb((.5, g("L34", OV)), (.5, g("R910", OV)), (-1, g("C67", OV))), None),
        ("ao", "lin", sub(g("AOR", BR), g("AOL", BR)), None),
        ("aoo", "lin", sub(g("AOR", D2), g("AOR", D1)), None),
        ("pstb", "min", qT, qB), ("pslr", "min", qL, qR),
        ("psmean", "lin", comb((.25, qT), (.25, qB), (.25, qL), (.25, qR)), None),
        ("pso1", "lin", comb((.5, g("RT", OH)), (.5, g("RB", OH)), (-.5, g("RT", OV)), (-.5, g("RB", OV))), None),
        ("pso2", "lin", comb((.5, g("RL", OV)), (.5, g("RR", OV)), (-.5, g("RL", OH)), (-.5, g("RR", OH))), None),
        ("psd", "lin", comb((.5, g("RD1", D1)), (-.5, g("RD1", D2)), (.5, g("RD2", D2)), (-.5, g("RD2", D1))), None),
        ("psmo", "lin", sub(g("DISK", MO), g("OUT", MO)), None),
        ("pls", "softmin", sub(g("PSEP", BR), g("PCAV", BR)), sub(g("PW", BR), g("PCAV", BR))),
        ("plo", "lin", comb((.5, g("PC", OH)), (-.5, g("PC", OV)), (.5, g("PW", OH)), (-.5, g("PW", OV))), None),
        ("plmo", "lin", sub(g("PVAL", MO), g("PNEAR", MO)), None),
        ("asym", "lin", comb((1, g("PC", ASY)), (-0.4, g("PC", BR))), None),
    ]
    pset = set()
    for _, _, a, b in feats:
        pset.update(a.keys())
        if b is not None:
            pset.update(b.keys())
    pairs = sorted(pset)
    RQ = take(len(pairs)); RG = take(len(pairs))
    pidx = {p: k for k, p in enumerate(pairs)}
    INT = {f[0]: take(1)[0] for f in feats}

    def todims(e):
        return {RG[pidx[k]]: v for k, v in e.items()}

    # ---------------- positional encodings ----------------
    pos_s = np.zeros((196, D), f32); pos_t = np.zeros((16, D), f32)
    for r in range(14):
        for c in range(14):
            p = r * 14 + c
            pos_s[p, ROW[r]] = 1.0; pos_s[p, COL[c]] = 1.0
            for n, m in regions.items():
                if m[r, c]:
                    pos_s[p, REGD[n]] = 1.0
    for t in range(16):
        pos_t[t, TIME[t]] = 1.0

    # ---------------- block containers & helpers ----------------
    def new_block():
        return dict(tq=np.zeros((3 * D, D), f32), tqb=np.zeros(3 * D, f32),
                    tp=np.zeros((D, D), f32), tpb=np.zeros(D, f32),
                    sq=np.zeros((3 * D, D), f32), sqb=np.zeros(3 * D, f32),
                    sp=np.zeros((D, D), f32), spb=np.zeros(D, f32),
                    w1=np.zeros((DF, D), f32), b1=np.zeros(DF, f32),
                    w2=np.zeros((D, DF), f32), b2=np.zeros(D, f32), n=0)

    blocks = [new_block() for _ in range(NL)]

    def unit(b, inp, bias, outs):
        i = b["n"]; b["n"] += 1
        assert i < DF
        for d, c in inp.items():
            b["w1"][i, d] += c
        b["b1"][i] += bias
        for d, c in outs.items():
            b["w2"][d, i] += c

    def relu(b, inp, out, w=1.0, S=100.0):               # out += w*relu(inp.x)  (sharp GELU)
        unit(b, {d: c * S for d, c in inp.items()}, 0.0, {out: w / S})

    def absv(b, inp, out, w=1.0, S=100.0):
        relu(b, inp, out, w, S)
        relu(b, {d: -c for d, c in inp.items()}, out, w, S)

    def linu(b, inp, out, w=1.0):                        # exact: gelu(z)-gelu(-z)=z
        unit(b, dict(inp), 0.0, {out: w})
        unit(b, {d: -c for d, c in inp.items()}, 0.0, {out: -w})

    A = 12.0   # one-hot matching gives logit A^2/8 = 18 per matched coordinate

    def pos_head(Wq, h, row_fn, col_fn):
        for i in range(14):
            Wq[384 + h * DH + i, ROW[i]] = A
            Wq[384 + h * DH + 14 + i, COL[i]] = A
        for r in range(14):
            for tgt, w in row_fn(r):
                Wq[h * DH + tgt, ROW[r]] += A * w
        for c in range(14):
            for tgt, w in col_fn(c):
                Wq[h * DH + 14 + tgt, COL[c]] += A * w

    def shift(d):
        return lambda i: [(min(max(i + d, 0), 13), 1.0)]

    def two(d):
        return lambda i: [(min(max(i - d, 0), 13), 1.0), (min(max(i + d, 0), 13), 1.0)]

    rho_n = 1.0 - math.log(2.0) / 18.0

    def binom(i):
        o = [(i, 1.0)]
        if i - 1 >= 0: o.append((i - 1, rho_n))
        if i + 1 <= 13: o.append((i + 1, rho_n))
        return o

    def setv(Wq, h, j, src):
        for d, c in src.items():
            Wq[768 + h * DH + j, d] += c

    def setp(Pw, dst, h, j):
        Pw[dst, h * DH + j] += 1.0

    # ================= BLOCK 0 =================
    b = blocks[0]
    for j in range(5):                                   # temporal: uniform -> temporal mean
        setv(b["tq"], 0, j, {F[j]: 1.0}); setp(b["tp"], TM[j], 0, j)
    nb = [(shift(-1), shift(0), U), (shift(1), shift(0), DN), (shift(0), shift(-1), LF),
          (shift(0), shift(1), RT_), (shift(0), lambda c: [(13 - c, 1.0)], MIR)]
    for h, (rf, cf, dst) in enumerate(nb):               # spatial: 4-neighbours + mirror
        pos_head(b["sq"], h, rf, cf)
        setv(b["sq"], h, 0, {TM[0]: 1.0}); setp(b["sp"], dst, h, 0)
    setv(b["sq"], 5, 0, {TM[0]: 1.0}); setp(b["sp"], GLOB, 5, 0)   # uniform head: global gain
    for i in range(4):
        absv(b, {FG[i]: 1.0}, EO[i], 1.0)
        relu(b, {FR[i]: 1.0}, EO[i], 1.0)
        absv(b, {FGC[i]: 1.0}, EO[i], 0.5)
        absv(b, {FGS[i]: 1.0}, EO[i], 0.5)
        absv(b, {FG[i]: 1.0, TM[1 + i]: -1.0}, MOT, 0.25)
    for d_ in FTEX:
        absv(b, {d_: 1.0}, TEX, 1.0 / 6.0)
    absv(b, {FCS: 1.0}, TEX, 0.5)
    for d_ in FCURV:
        absv(b, {d_: 1.0}, TEX, 0.5 / 7.0)
    relu(b, {F0: 1.0, TM[0]: -1.0, GLOB: -0.1}, MOT)      # |x(t)-mean_t x| with gain-scaled dead zone
    relu(b, {F0: -1.0, TM[0]: 1.0, GLOB: -0.1}, MOT)
    relu(b, {TM[0]: 1.0, LF: -0.5, RT_: -0.5}, PV)        # bright vertical wall at patch scale
    relu(b, {TM[0]: 1.0, U: -0.5, DN: -0.5}, PH)          # bright horizontal layer
    absv(b, {TM[0]: 1.0, MIR: -1.0}, AS)                  # left-right asymmetry

    # ================= BLOCK 1 =================
    b = blocks[1]
    for t in range(16):                                   # temporal head 0: previous frame
        b["tq"][max(t - 1, 0), TIME[t]] = A
        b["tq"][384 + t, TIME[t]] = A
    for j in range(5):
        setv(b["tq"], 0, j, {F[j]: 1.0}); setp(b["tp"], PREV[j], 0, j)
    b["tqb"][1 * DH] = 8.0; b["tq"][384 + 1 * DH, F0] = 40.0     # head 1: soft-max over cycle
    setv(b["tq"], 1, 0, {F0: 1.0}); setp(b["tp"], MAXT, 1, 0)
    b["tqb"][2 * DH] = 8.0; b["tq"][384 + 2 * DH, F0] = -40.0    # head 2: soft-min over cycle
    setv(b["tq"], 2, 0, {F0: 1.0}); setp(b["tp"], MINT, 2, 0)
    nb = [(shift(-1), shift(-1), UL), (shift(-1), shift(1), UR), (shift(1), shift(-1), DL),
          (shift(1), shift(1), DR), (shift(0), two(2), LR2), (two(2), shift(0), UD2)]
    for h, (rf, cf, dst) in enumerate(nb):
        pos_head(b["sq"], h, rf, cf)
        setv(b["sq"], h, 0, {TM[0]: 1.0}); setp(b["sp"], dst, h, 0)
    relu(b, {F0: 1.0, PREV[0]: -1.0, GLOB: -0.1}, VEL)
    relu(b, {F0: -1.0, PREV[0]: 1.0, GLOB: -0.1}, VEL)
    for i in range(4):
        absv(b, {FG[i]: 1.0, PREV[1 + i]: -1.0}, VEL, 0.25)
    relu(b, {TM[0]: 1.0, UL: -0.5, DR: -0.5}, PD1)        # wall with normal (1,1)
    relu(b, {TM[0]: 1.0, UR: -0.5, DL: -0.5}, PD2)        # wall with normal (1,-1)
    relu(b, {TM[0]: 1.0, LR2: -1.0}, PV2)
    relu(b, {TM[0]: 1.0, UD2: -1.0}, PH2)

    # ================= BLOCK 2 =================
    b = blocks[2]
    chan = [
        {TM[0]: 1.0, TEX: 1.0},                           # BR  tissue brightness
        {EO[0]: 1.0, PV: 1.0, PV2: 0.5},                  # OV  vertical walls
        {EO[2]: 1.0, PH: 1.0, PH2: 0.5},                  # OH  horizontal walls
        {EO[1]: 1.0, PD1: 1.0},                           # D1
        {EO[3]: 1.0, PD2: 1.0},                           # D2
        {MOT: 1.0, VEL: 1.0, MAXT: 0.5, MINT: -0.5},      # MO  cardiac-cycle motion
        {AS: 1.0},                                        # ASY
    ]
    for j, src in enumerate(chan):                        # temporal: uniform mean over cycle
        setv(b["tq"], 0, j, src); setp(b["tp"], CH[j], 0, j)
    pos_head(b["sq"], 0, binom, binom)                    # spatial: 3x3 binomial smoothing
    for j in range(7):
        setv(b["sq"], 0, j, {CH[j]: 1.0}); setp(b["sp"], SCH[j], 0, j)
    S2, CG = 100.0, 8.0
    for k, (reg, ch) in enumerate(pairs):                 # MLP: region-gated channel
        n = max(int(regions[reg].sum()), 1)
        unit(b, {SCH[ch]: S2, REGD[reg]: S2 * CG}, -S2 * CG, {RQ[k]: (196.0 / n) / S2})

    # ================= BLOCK 3 =================
    b = blocks[3]
    for k in range(len(pairs)):                           # spatial: uniform -> region means
        b["sq"][768 + k, RQ[k]] = 1.0
        b["sp"][RG[k], k] = 1.0
    for name, kind, a, bb in feats:
        o = INT[name]
        if kind == "lin":
            linu(b, todims(a), o)
        elif kind == "min":
            linu(b, todims(a), o)
            relu(b, todims(sub(a, bb)), o, -1.0)
        else:                                             # 0.5*min + 0.5*mean
            linu(b, todims(a), o, 0.75)
            linu(b, todims(bb), o, 0.25)
            relu(b, todims(sub(a, bb)), o, -0.5)

    # ================= BLOCK 4 (class scores) =================
    b = blocks[4]
    KA = 0.5
    cls_lin = [
        {"a2s": 1, "apical": 1, "a2o": 1, "apmo": .5, "ao": -.375, "aoo": -.75, "asym": -KA / 3},  # A2C
        {"a2s": 1, "apical": 1, "a2o": 1, "apmo": .5, "ao": .375, "aoo": .75, "asym": KA / 2},     # A3C
        {"a4s": 1, "apical": 1, "a4o": 1, "apmo": .5, "asym": -KA / 3},                            # A4C
        {"psmean": .5, "psd": 1, "psmo": .5, "asym": -KA / 3},                                     # PSAX
        {"pls": 1, "plo": 2, "plmo": .5, "asym": KA / 2},                                          # PLAX
    ]
    for c in range(5):
        linu(b, {INT[n]: float(w) for n, w in cls_lin[c].items()}, CLS[c])
    linu(b, {INT["pstb"]: 1.0}, CLS[3], 0.5)              # complete ring: min over 4 quadrants
    relu(b, {INT["pstb"]: 1.0, INT["pslr"]: -1.0}, CLS[3], -0.5)
    linu(b, {INT["pso1"]: .75, INT["pso2"]: .25}, CLS[3], 1.0)   # tangential walls on both axes
    relu(b, {INT["pso1"]: 1.0, INT["pso2"]: -1.0}, CLS[3], -0.5)

    # ---------------- head: centred, equal-scale readout ----------------
    hw = np.zeros((5, D), f32)
    for c in range(5):
        for j in range(5):
            hw[c, CLS[j]] = 12.0 * ((1.0 if c == j else 0.0) - 0.2)

    W = {"pos_spatial": pos_s, "pos_temporal": pos_t,
         "patch_embed.weight": pe_w, "patch_embed.bias": np.zeros(D, f32)}
    for i, b in enumerate(blocks):
        p = "blocks.%d." % i
        W[p + "attn_temporal.qkv.weight"] = b["tq"]; W[p + "attn_temporal.qkv.bias"] = b["tqb"]
        W[p + "attn_temporal.proj.weight"] = b["tp"]; W[p + "attn_temporal.proj.bias"] = b["tpb"]
        W[p + "attn_spatial.qkv.weight"] = b["sq"]; W[p + "attn_spatial.qkv.bias"] = b["sqb"]
        W[p + "attn_spatial.proj.weight"] = b["sp"]; W[p + "attn_spatial.proj.bias"] = b["spb"]
        W[p + "fc1.weight"] = b["w1"]; W[p + "fc1.bias"] = b["b1"]
        W[p + "fc2.weight"] = b["w2"]; W[p + "fc2.bias"] = b["b2"]
    W["heads.views.weight"] = hw
    W["heads.views.bias"] = np.zeros(5, f32)
    return {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in W.items()}
```

**Reasoning.** The weights implement a hand-wired feature pipeline in disjoint residual subspaces; the code has not been run or tested on echo data, and the anatomical templates are my own geometric assumptions about where structures sit in the sector.

- **Patch embedding (31 filters):** mean intensity, odd edge and even bright-ridge filters at 0/45/90/135°, Gabor pairs, speckle textures, centre-surround, and curvature/arc/annulus filters. Positional encodings are one-hot row, column, frame and anatomical-region indicators.
- **Block 0:** uniform temporal attention gives the temporal mean. Spatial heads fetch the up/down/left/right and mirror patches plus a global gain reference. The MLP computes orientation energies, texture, motion amplitude `|x(t) − mean_t x|`, patch-scale wall ridges and left-right asymmetry.
- **Block 1:** temporal heads fetch the previous frame and a content-based soft-max/soft-min over the cycle (peak-to-peak displacement). Spatial heads fetch diagonal and ±2 neighbours. The MLP computes frame-to-frame velocity and diagonal/wide ridges.
- **Block 2:** temporal attention merges these into 7 per-patch channel maps (brightness, vertical/horizontal/two diagonal wall energies, motion, asymmetry). A spatial head smooths them 3×3 for misalignment tolerance, and the MLP gates each channel by region.
- **Block 3:** uniform spatial attention turns the gated values into region means. The MLP forms signed contrasts with walls bright and cavities dark: septum vs flanking cavities (A4C), central cavity vs flanking walls (A2C/A3C), right-basal aortic-root cue (A3C vs A2C), ring vs disk (PSAX), septum/posterior wall vs cavity and horizontal-over-vertical wall energy (PLAX).
- **Block 4:** combines these into five class scores, including a min over the four ring quadrants so PSAX requires a complete ring. Blocks 5–11 are all-zero residual branches, i.e. exact identity, which keeps magnitudes stable without LayerNorm.
- **Calibration:** every class score is a sum of zero-mean contrasts with the same structural/orientation/motion weighting. The head is a centred readout with one shared scale and zero bias, so a blank or uniform input gives all-equal logits.


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.363 (chance 0.200), accuracy 0.363
class            recall    clips you assigned to it
A2C               0.117                          13
A3C               0.033                           2
A4C               0.733                         136
PSAX Mitral       0.017                          12
PLAX Standard     0.917                         137
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                         7             0            41             4             8
A3C                         6             2            33             4            15
A4C                         0             0            44             3            13
PSAX Mitral                 0             0            13             1            46
PLAX Standard               0             0             5             0            55
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import math
import numpy as np


def build_weights():
    f32 = np.float32
    D, DF, DH, NL = 384, 1536, 64, 12

    # ---------------- residual-stream layout ----------------
    ptr = [0]

    def take(k):
        s = ptr[0]
        ptr[0] += k
        assert ptr[0] <= D
        return list(range(s, s + k))

    F = take(31)                       # raw within-patch filter responses
    ROW = take(14); COL = take(14)     # one-hot spatial coordinates
    TIME = take(16)                    # one-hot frame index
    TM = take(5)                       # temporal mean of [mean, 4 gradients]
    U, DN, LF, RT_, MIR, GLOB = take(6)  # neighbour / mirror / global intensity
    EO = take(4)                       # orientation energies (normal 0,45,90,135 deg)
    TEX, MOT, PV, PH, AS = take(5)     # texture, motion amp, patch-scale ridges, asymmetry
    PREV = take(5); MAXT, MINT = take(2)
    UL, UR, DL, DR, LR2, UD2 = take(6)
    VEL, PD1, PD2, PV2, PH2 = take(5)
    CH = take(7); SCH = take(7)        # channel maps and 3x3-smoothed channel maps
    CLS = take(5)

    # ---------------- patch filters ----------------
    lin = (np.arange(16) - 7.5) / 7.5
    yy, xx = np.meshgrid(lin, lin, indexing="ij")      # yy: down, xx: right
    rad = np.sqrt(xx ** 2 + yy ** 2)

    def zn(w):
        w = w - w.mean()
        return w / max(float(w[w > 0].sum()), 1e-9)

    filts = [np.full((16, 16), 1.0 / 256.0)]
    dirs = [(math.cos(math.radians(t)), math.sin(math.radians(t))) for t in (0, 45, 90, 135)]
    for cx, sy in dirs:                                  # odd edge filters
        d = xx * cx + yy * sy
        filts.append(zn(d * np.exp(-d * d / (2 * 0.5 ** 2))))
    for cx, sy in dirs:                                  # even ridge (bright wall) filters
        d = xx * cx + yy * sy
        filts.append(zn((1 - d * d / 0.3 ** 2) * np.exp(-d * d / (2 * 0.3 ** 2))))
    env = np.exp(-(rad ** 2) / (2 * 0.7 ** 2))
    for cx, sy in dirs:                                  # Gabor quadrature pairs
        d = xx * cx + yy * sy
        filts.append(zn(np.cos(2 * np.pi * d) * env))
        filts.append(zn(np.sin(2 * np.pi * d) * env))
    ii, jj = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    for t in [(-1.0) ** (ii + jj), (-1.0) ** jj, (-1.0) ** ii,
              (-1.0) ** (jj // 2), (-1.0) ** (ii // 2), (-1.0) ** (ii // 2 + jj // 2)]:
        filts.append(zn(t))                              # speckle / texture
    g1 = np.exp(-rad ** 2 / (2 * 0.3 ** 2)); g2 = np.exp(-rad ** 2 / (2 * 0.8 ** 2))
    filts.append(zn(g1 / g1.sum() - g2 / g2.sum()))      # centre-surround
    filts.append(zn(xx ** 2 - yy ** 2)); filts.append(zn(xx * yy))   # curvature
    for sx in (1, -1):
        for sy_ in (1, -1):
            filts.append(zn(((sx * xx > 0) & (sy_ * yy > 0)).astype(float)))  # corner arcs
    filts.append(zn(np.exp(-(rad - 0.7) ** 2 / (2 * 0.15 ** 2))))    # annulus
    assert len(filts) == 31
    pe_w = np.zeros((D, 256), f32)
    for i, fl in enumerate(filts):
        pe_w[F[i], :] = fl.reshape(256)
    F0 = F[0]; FG = F[1:5]; FR = F[5:9]
    FGC = [F[9 + 2 * i] for i in range(4)]; FGS = [F[10 + 2 * i] for i in range(4)]
    FTEX = F[17:23]; FCS = F[23]; FCURV = F[24:31]

    # ---------------- anatomical regions on the 14x14 grid ----------------
    rr = np.arange(14)[:, None] + np.zeros((1, 14)); cc = np.arange(14)[None, :] + np.zeros((14, 1))
    y = rr + 0.5; x = cc - 6.5
    IN = (np.abs(x) <= 0.95 * y + 0.5) & (np.sqrt(x * x + y * y) <= 13.6)

    def box(r0, r1, c0, c1):
        m = np.zeros((14, 14), bool)
        m[r0:r1 + 1, c0:c1 + 1] = True
        return m & IN

    dy = y - 7.0; dx = x; rho = np.sqrt(dx * dx + dy * dy)
    ring = (rho >= 2.4) & (rho <= 3.9)
    diag = ring & (np.abs(dy) >= 0.55 * np.abs(dx)) & (np.abs(dx) >= 0.55 * np.abs(dy))
    regions = {
        "C67": box(2, 7, 6, 7), "L45": box(3, 7, 4, 5), "R89": box(3, 7, 8, 9),
        "L34": box(3, 7, 3, 4), "R910": box(3, 7, 9, 10), "UC": box(2, 8, 3, 10),
        "VP": box(7, 8, 3, 10), "APX": box(1, 3, 5, 8),
        "AOR": box(7, 9, 8, 10), "AOL": box(7, 9, 3, 5),
        "DISK": (rho < 1.9) & IN,
        "RT": ring & (dy < 0) & (np.abs(dy) > np.abs(dx)), "RB": ring & (dy > 0) & (np.abs(dy) > np.abs(dx)),
        "RL": ring & (dx < 0) & (np.abs(dx) > np.abs(dy)), "RR": ring & (dx > 0) & (np.abs(dx) > np.abs(dy)),
        "RD1": diag & (dx * dy > 0), "RD2": diag & (dx * dy < 0),
        "OUT": (rho >= 4.6) & (rho <= 6.2) & IN,
        "PC": box(3, 10, 2, 11), "PW": box(9, 10, 3, 10), "PCAV": box(6, 7, 2, 7),
        "PSEP": box(4, 5, 3, 8), "PVAL": box(5, 8, 7, 10), "PNEAR": box(1, 3, 0, 13),
    }
    REGD = {n: take(1)[0] for n in regions}

    # ---------------- decision spec (region means of channels) ----------------
    BR, OV, OH, D1, D2, MO, ASY = range(7)

    def g(reg, ch):
        return {(reg, ch): 1.0}

    def comb(*terms):
        o = {}
        for c, e in terms:
            for k, v in e.items():
                o[k] = o.get(k, 0.0) + c * v
        return o

    def sub(a, b):
        return comb((1.0, a), (-1.0, b))

    aL = sub(g("C67", BR), g("L45", BR)); aR = sub(g("C67", BR), g("R89", BR))
    bL = sub(g("L34", BR), g("C67", BR)); bR = sub(g("R910", BR), g("C67", BR))
    qT = sub(g("RT", BR), g("DISK", BR)); qB = sub(g("RB", BR), g("DISK", BR))
    qL = sub(g("RL", BR), g("DISK", BR)); qR = sub(g("RR", BR), g("DISK", BR))
    feats = [
        ("apical", "lin", sub(g("UC", OV), g("UC", OH)), None),
        ("a4s", "softmin", aL, aR),
        ("a4o", "lin", comb((1, g("C67", OV)), (-.5, g("L45", OV)), (-.5, g("R89", OV))), None),
        ("apmo", "lin", sub(g("VP", MO), g("APX", MO)), None),
        ("a2s", "softmin", bL, bR),
        ("a2o", "lin", comb((.5, g("L34", OV)), (.5, g("R910", OV)), (-1, g("C67", OV))), None),
        ("ao", "lin", sub(g("AOR", BR), g("AOL", BR)), None),
        ("aoo", "lin", sub(g("AOR", D2), g("AOR", D1)), None),
        ("pstb", "min", qT, qB), ("pslr", "min", qL, qR),
        ("psmean", "lin", comb((.25, qT), (.25, qB), (.25, qL), (.25, qR)), None),
        ("pso1", "lin", comb((.5, g("RT", OH)), (.5, g("RB", OH)), (-.5, g("RT", OV)), (-.5, g("RB", OV))), None),
        ("pso2", "lin", comb((.5, g("RL", OV)), (.5, g("RR", OV)), (-.5, g("RL", OH)), (-.5, g("RR", OH))), None),
        ("psd", "lin", comb((.5, g("RD1", D1)), (-.5, g("RD1", D2)), (.5, g("RD2", D2)), (-.5, g("RD2", D1))), None),
        ("psmo", "lin", sub(g("DISK", MO), g("OUT", MO)), None),
        ("pls", "softmin", sub(g("PSEP", BR), g("PCAV", BR)), sub(g("PW", BR), g("PCAV", BR))),
        ("plo", "lin", comb((.5, g("PC", OH)), (-.5, g("PC", OV)), (.5, g("PW", OH)), (-.5, g("PW", OV))), None),
        ("plmo", "lin", sub(g("PVAL", MO), g("PNEAR", MO)), None),
        ("asym", "lin", comb((1, g("PC", ASY)), (-0.4, g("PC", BR))), None),
    ]
    pset = set()
    for _, _, a, b in feats:
        pset.update(a.keys())
        if b is not None:
            pset.update(b.keys())
    pairs = sorted(pset)
    RQ = take(len(pairs)); RG = take(len(pairs))
    pidx = {p: k for k, p in enumerate(pairs)}
    INT = {f[0]: take(1)[0] for f in feats}

    def todims(e):
        return {RG[pidx[k]]: v for k, v in e.items()}

    # ---------------- positional encodings ----------------
    pos_s = np.zeros((196, D), f32); pos_t = np.zeros((16, D), f32)
    for r in range(14):
        for c in range(14):
            p = r * 14 + c
            pos_s[p, ROW[r]] = 1.0; pos_s[p, COL[c]] = 1.0
            for n, m in regions.items():
                if m[r, c]:
                    pos_s[p, REGD[n]] = 1.0
    for t in range(16):
        pos_t[t, TIME[t]] = 1.0

    # ---------------- block containers & helpers ----------------
    def new_block():
        return dict(tq=np.zeros((3 * D, D), f32), tqb=np.zeros(3 * D, f32),
                    tp=np.zeros((D, D), f32), tpb=np.zeros(D, f32),
                    sq=np.zeros((3 * D, D), f32), sqb=np.zeros(3 * D, f32),
                    sp=np.zeros((D, D), f32), spb=np.zeros(D, f32),
                    w1=np.zeros((DF, D), f32), b1=np.zeros(DF, f32),
                    w2=np.zeros((D, DF), f32), b2=np.zeros(D, f32), n=0)

    blocks = [new_block() for _ in range(NL)]

    def unit(b, inp, bias, outs):
        i = b["n"]; b["n"] += 1
        assert i < DF
        for d, c in inp.items():
            b["w1"][i, d] += c
        b["b1"][i] += bias
        for d, c in outs.items():
            b["w2"][d, i] += c

    def relu(b, inp, out, w=1.0, S=100.0):               # out += w*relu(inp.x)  (sharp GELU)
        unit(b, {d: c * S for d, c in inp.items()}, 0.0, {out: w / S})

    def absv(b, inp, out, w=1.0, S=100.0):
        relu(b, inp, out, w, S)
        relu(b, {d: -c for d, c in inp.items()}, out, w, S)

    def linu(b, inp, out, w=1.0):                        # exact: gelu(z)-gelu(-z)=z
        unit(b, dict(inp), 0.0, {out: w})
        unit(b, {d: -c for d, c in inp.items()}, 0.0, {out: -w})

    A = 12.0   # one-hot matching gives logit A^2/8 = 18 per matched coordinate

    def pos_head(Wq, h, row_fn, col_fn):
        for i in range(14):
            Wq[384 + h * DH + i, ROW[i]] = A
            Wq[384 + h * DH + 14 + i, COL[i]] = A
        for r in range(14):
            for tgt, w in row_fn(r):
                Wq[h * DH + tgt, ROW[r]] += A * w
        for c in range(14):
            for tgt, w in col_fn(c):
                Wq[h * DH + 14 + tgt, COL[c]] += A * w

    def shift(d):
        return lambda i: [(min(max(i + d, 0), 13), 1.0)]

    def two(d):
        return lambda i: [(min(max(i - d, 0), 13), 1.0), (min(max(i + d, 0), 13), 1.0)]

    rho_n = 1.0 - math.log(2.0) / 18.0

    def binom(i):
        o = [(i, 1.0)]
        if i - 1 >= 0: o.append((i - 1, rho_n))
        if i + 1 <= 13: o.append((i + 1, rho_n))
        return o

    def setv(Wq, h, j, src):
        for d, c in src.items():
            Wq[768 + h * DH + j, d] += c

    def setp(Pw, dst, h, j):
        Pw[dst, h * DH + j] += 1.0

    # ================= BLOCK 0 =================
    b = blocks[0]
    for j in range(5):                                   # temporal: uniform -> temporal mean
        setv(b["tq"], 0, j, {F[j]: 1.0}); setp(b["tp"], TM[j], 0, j)
    nb = [(shift(-1), shift(0), U), (shift(1), shift(0), DN), (shift(0), shift(-1), LF),
          (shift(0), shift(1), RT_), (shift(0), lambda c: [(13 - c, 1.0)], MIR)]
    for h, (rf, cf, dst) in enumerate(nb):               # spatial: 4-neighbours + mirror
        pos_head(b["sq"], h, rf, cf)
        setv(b["sq"], h, 0, {TM[0]: 1.0}); setp(b["sp"], dst, h, 0)
    setv(b["sq"], 5, 0, {TM[0]: 1.0}); setp(b["sp"], GLOB, 5, 0)   # uniform head: global gain
    for i in range(4):
        absv(b, {FG[i]: 1.0}, EO[i], 1.0)
        relu(b, {FR[i]: 1.0}, EO[i], 1.0)
        absv(b, {FGC[i]: 1.0}, EO[i], 0.5)
        absv(b, {FGS[i]: 1.0}, EO[i], 0.5)
        absv(b, {FG[i]: 1.0, TM[1 + i]: -1.0}, MOT, 0.25)
    for d_ in FTEX:
        absv(b, {d_: 1.0}, TEX, 1.0 / 6.0)
    absv(b, {FCS: 1.0}, TEX, 0.5)
    for d_ in FCURV:
        absv(b, {d_: 1.0}, TEX, 0.5 / 7.0)
    relu(b, {F0: 1.0, TM[0]: -1.0, GLOB: -0.1}, MOT)      # |x(t)-mean_t x| with gain-scaled dead zone
    relu(b, {F0: -1.0, TM[0]: 1.0, GLOB: -0.1}, MOT)
    relu(b, {TM[0]: 1.0, LF: -0.5, RT_: -0.5}, PV)        # bright vertical wall at patch scale
    relu(b, {TM[0]: 1.0, U: -0.5, DN: -0.5}, PH)          # bright horizontal layer
    absv(b, {TM[0]: 1.0, MIR: -1.0}, AS)                  # left-right asymmetry

    # ================= BLOCK 1 =================
    b = blocks[1]
    for t in range(16):                                   # temporal head 0: previous frame
        b["tq"][max(t - 1, 0), TIME[t]] = A
        b["tq"][384 + t, TIME[t]] = A
    for j in range(5):
        setv(b["tq"], 0, j, {F[j]: 1.0}); setp(b["tp"], PREV[j], 0, j)
    b["tqb"][1 * DH] = 8.0; b["tq"][384 + 1 * DH, F0] = 40.0     # head 1: soft-max over cycle
    setv(b["tq"], 1, 0, {F0: 1.0}); setp(b["tp"], MAXT, 1, 0)
    b["tqb"][2 * DH] = 8.0; b["tq"][384 + 2 * DH, F0] = -40.0    # head 2: soft-min over cycle
    setv(b["tq"], 2, 0, {F0: 1.0}); setp(b["tp"], MINT, 2, 0)
    nb = [(shift(-1), shift(-1), UL), (shift(-1), shift(1), UR), (shift(1), shift(-1), DL),
          (shift(1), shift(1), DR), (shift(0), two(2), LR2), (two(2), shift(0), UD2)]
    for h, (rf, cf, dst) in enumerate(nb):
        pos_head(b["sq"], h, rf, cf)
        setv(b["sq"], h, 0, {TM[0]: 1.0}); setp(b["sp"], dst, h, 0)
    relu(b, {F0: 1.0, PREV[0]: -1.0, GLOB: -0.1}, VEL)
    relu(b, {F0: -1.0, PREV[0]: 1.0, GLOB: -0.1}, VEL)
    for i in range(4):
        absv(b, {FG[i]: 1.0, PREV[1 + i]: -1.0}, VEL, 0.25)
    relu(b, {TM[0]: 1.0, UL: -0.5, DR: -0.5}, PD1)        # wall with normal (1,1)
    relu(b, {TM[0]: 1.0, UR: -0.5, DL: -0.5}, PD2)        # wall with normal (1,-1)
    relu(b, {TM[0]: 1.0, LR2: -1.0}, PV2)
    relu(b, {TM[0]: 1.0, UD2: -1.0}, PH2)

    # ================= BLOCK 2 =================
    b = blocks[2]
    chan = [
        {TM[0]: 1.0, TEX: 1.0},                           # BR  tissue brightness
        {EO[0]: 1.0, PV: 1.0, PV2: 0.5},                  # OV  vertical walls
        {EO[2]: 1.0, PH: 1.0, PH2: 0.5},                  # OH  horizontal walls
        {EO[1]: 1.0, PD1: 1.0},                           # D1
        {EO[3]: 1.0, PD2: 1.0},                           # D2
        {MOT: 1.0, VEL: 1.0, MAXT: 0.5, MINT: -0.5},      # MO  cardiac-cycle motion
        {AS: 1.0},                                        # ASY
    ]
    for j, src in enumerate(chan):                        # temporal: uniform mean over cycle
        setv(b["tq"], 0, j, src); setp(b["tp"], CH[j], 0, j)
    pos_head(b["sq"], 0, binom, binom)                    # spatial: 3x3 binomial smoothing
    for j in range(7):
        setv(b["sq"], 0, j, {CH[j]: 1.0}); setp(b["sp"], SCH[j], 0, j)
    S2, CG = 100.0, 8.0
    for k, (reg, ch) in enumerate(pairs):                 # MLP: region-gated channel
        n = max(int(regions[reg].sum()), 1)
        unit(b, {SCH[ch]: S2, REGD[reg]: S2 * CG}, -S2 * CG, {RQ[k]: (196.0 / n) / S2})

    # ================= BLOCK 3 =================
    b = blocks[3]
    for k in range(len(pairs)):                           # spatial: uniform -> region means
        b["sq"][768 + k, RQ[k]] = 1.0
        b["sp"][RG[k], k] = 1.0
    for name, kind, a, bb in feats:
        o = INT[name]
        if kind == "lin":
            linu(b, todims(a), o)
        elif kind == "min":
            linu(b, todims(a), o)
            relu(b, todims(sub(a, bb)), o, -1.0)
        else:                                             # 0.5*min + 0.5*mean
            linu(b, todims(a), o, 0.75)
            linu(b, todims(bb), o, 0.25)
            relu(b, todims(sub(a, bb)), o, -0.5)

    # ================= BLOCK 4 (class scores) =================
    b = blocks[4]
    KA = 0.5
    cls_lin = [
        {"a2s": 1, "apical": 1, "a2o": 1, "apmo": .5, "ao": -.375, "aoo": -.75, "asym": -KA / 3},  # A2C
        {"a2s": 1, "apical": 1, "a2o": 1, "apmo": .5, "ao": .375, "aoo": .75, "asym": KA / 2},     # A3C
        {"a4s": 1, "apical": 1, "a4o": 1, "apmo": .5, "asym": -KA / 3},                            # A4C
        {"psmean": .5, "psd": 1, "psmo": .5, "asym": -KA / 3},                                     # PSAX
        {"pls": 1, "plo": 2, "plmo": .5, "asym": KA / 2},                                          # PLAX
    ]
    for c in range(5):
        linu(b, {INT[n]: float(w) for n, w in cls_lin[c].items()}, CLS[c])
    linu(b, {INT["pstb"]: 1.0}, CLS[3], 0.5)              # complete ring: min over 4 quadrants
    relu(b, {INT["pstb"]: 1.0, INT["pslr"]: -1.0}, CLS[3], -0.5)
    linu(b, {INT["pso1"]: .75, INT["pso2"]: .25}, CLS[3], 1.0)   # tangential walls on both axes
    relu(b, {INT["pso1"]: 1.0, INT["pso2"]: -1.0}, CLS[3], -0.5)

    # ---------------- head: centred, equal-scale readout ----------------
    hw = np.zeros((5, D), f32)
    for c in range(5):
        for j in range(5):
            hw[c, CLS[j]] = 12.0 * ((1.0 if c == j else 0.0) - 0.2)

    W = {"pos_spatial": pos_s, "pos_temporal": pos_t,
         "patch_embed.weight": pe_w, "patch_embed.bias": np.zeros(D, f32)}
    for i, b in enumerate(blocks):
        p = "blocks.%d." % i
        W[p + "attn_temporal.qkv.weight"] = b["tq"]; W[p + "attn_temporal.qkv.bias"] = b["tqb"]
        W[p + "attn_temporal.proj.weight"] = b["tp"]; W[p + "attn_temporal.proj.bias"] = b["tpb"]
        W[p + "attn_spatial.qkv.weight"] = b["sq"]; W[p + "attn_spatial.qkv.bias"] = b["sqb"]
        W[p + "attn_spatial.proj.weight"] = b["sp"]; W[p + "attn_spatial.proj.bias"] = b["spb"]
        W[p + "fc1.weight"] = b["w1"]; W[p + "fc1.bias"] = b["b1"]
        W[p + "fc2.weight"] = b["w2"]; W[p + "fc2.bias"] = b["b2"]
    W["heads.views.weight"] = hw
    W["heads.views.bias"] = np.zeros(5, f32)
    return {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in W.items()}
```

</details>

## Round 1

<details><summary>Prompt</summary>

Results of round 0 (you have 5 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `views`: balanced accuracy 0.363 (chance 0.200), accuracy 0.363
class            recall    clips you assigned to it
A2C               0.117                          13
A3C               0.033                           2
A4C               0.733                         136
PSAX Mitral       0.017                          12
PLAX Standard     0.917                         137
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                         7             0            41             4             8
A3C                         6             2            33             4            15
A4C                         0             0            44             3            13
PSAX Mitral                 0             0            13             1            46
PLAX Standard               0             0             5             0            55

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import math
import numpy as np


def build_weights():
    f32 = np.float32
    D, DF, DH, NL = 384, 1536, 64, 12

    # ---------------- residual-stream layout ----------------
    ptr = [0]

    def take(k):
        s = ptr[0]
        ptr[0] += k
        assert ptr[0] <= D
        return list(range(s, s + k))

    F = take(31)                       # raw within-patch filter responses
    ROW = take(14); COL = take(14)     # one-hot spatial coordinates
    TIME = take(16)                    # one-hot frame index
    TM = take(5)                       # temporal mean of [mean, 4 gradients]
    U, DN, LF, RT_, MIR, GLOB = take(6)  # neighbour / mirror / global intensity
    EO = take(4)                       # orientation energies (normal 0,45,90,135 deg)
    TEX, MOT, PV, PH, AS = take(5)     # texture, motion amp, patch-scale ridges, asymmetry
    PREV = take(5); MAXT, MINT = take(2)
    UL, UR, DL, DR, LR2, UD2 = take(6)
    VEL, PD1, PD2, PV2, PH2 = take(5)
    CH = take(7); SCH = take(7)        # channel maps and 3x3-smoothed channel maps
    CLS = take(5)

    # ---------------- patch filters ----------------
    lin = (np.arange(16) - 7.5) / 7.5
    yy, xx = np.meshgrid(lin, lin, indexing="ij")      # yy: down, xx: right
    rad = np.sqrt(xx ** 2 + yy ** 2)

    def zn(w):
        w = w - w.mean()
        return w / max(float(w[w > 0].sum()), 1e-9)

    filts = [np.full((16, 16), 1.0 / 256.0)]
    dirs = [(math.cos(math.radians(t)), math.sin(math.radians(t))) for t in (0, 45, 90, 135)]
    for cx, sy in dirs:                                  # odd edge filters
        d = xx * cx + yy * sy
        filts.append(zn(d * np.exp(-d * d / (2 * 0.5 ** 2))))
    for cx, sy in dirs:                                  # even ridge (bright wall) filters
        d = xx * cx + yy * sy
        filts.append(zn((1 - d * d / 0.3 ** 2) * np.exp(-d * d / (2 * 0.3 ** 2))))
    env = np.exp(-(rad ** 2) / (2 * 0.7 ** 2))
    for cx, sy in dirs:                                  # Gabor quadrature pairs
        d = xx * cx + yy * sy
        filts.append(zn(np.cos(2 * np.pi * d) * env))
        filts.append(zn(np.sin(2 * np.pi * d) * env))
    ii, jj = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    for t in [(-1.0) ** (ii + jj), (-1.0) ** jj, (-1.0) ** ii,
              (-1.0) ** (jj // 2), (-1.0) ** (ii // 2), (-1.0) ** (ii // 2 + jj // 2)]:
        filts.append(zn(t))                              # speckle / texture
    g1 = np.exp(-rad ** 2 / (2 * 0.3 ** 2)); g2 = np.exp(-rad ** 2 / (2 * 0.8 ** 2))
    filts.append(zn(g1 / g1.sum() - g2 / g2.sum()))      # centre-surround
    filts.append(zn(xx ** 2 - yy ** 2)); filts.append(zn(xx * yy))   # curvature
    for sx in (1, -1):
        for sy_ in (1, -1):
            filts.append(zn(((sx * xx > 0) & (sy_ * yy > 0)).astype(float)))  # corner arcs
    filts.append(zn(np.exp(-(rad - 0.7) ** 2 / (2 * 0.15 ** 2))))    # annulus
    assert len(filts) == 31
    pe_w = np.zeros((D, 256), f32)
    for i, fl in enumerate(filts):
        pe_w[F[i], :] = fl.reshape(256)
    F0 = F[0]; FG = F[1:5]; FR = F[5:9]
    FGC = [F[9 + 2 * i] for i in range(4)]; FGS = [F[10 + 2 * i] for i in range(4)]
    FTEX = F[17:23]; FCS = F[23]; FCURV = F[24:31]

    # ---------------- anatomical regions on the 14x14 grid ----------------
    rr = np.arange(14)[:, None] + np.zeros((1, 14)); cc = np.arange(14)[None, :] + np.zeros((14, 1))
    y = rr + 0.5; x = cc - 6.5
    IN = (np.abs(x) <= 0.95 * y + 0.5) & (np.sqrt(x * x + y * y) <= 13.6)

    def box(r0, r1, c0, c1):
        m = np.zeros((14, 14), bool)
        m[r0:r1 + 1, c0:c1 + 1] = True
        return m & IN

    dy = y - 7.0; dx = x; rho = np.sqrt(dx * dx + dy * dy)
    ring = (rho >= 2.4) & (rho <= 3.9)
    diag = ring & (np.abs(dy) >= 0.55 * np.abs(dx)) & (np.abs(dx) >= 0.55 * np.abs(dy))
    regions = {
        # apical: centre column vs immediate flanks, identical rows (no apex-cap rows)
        "C": box(3, 7, 6, 7), "L": box(3, 7, 4, 5), "R": box(3, 7, 8, 9),
        # safe central interior (away from the narrow apex and sector edges)
        "CEN": box(4, 5, 4, 9) | box(6, 10, 3, 10),
        "VP": box(7, 8, 3, 10), "APX": box(1, 3, 5, 8),
        "AOR": box(7, 9, 8, 10), "AOL": box(7, 9, 3, 5),
        "ASL": box(5, 10, 3, 10),
        "DISK": (rho < 1.9) & IN,
        "RL": ring & (dx < 0) & (np.abs(dx) > np.abs(dy)), "RR": ring & (dx > 0) & (np.abs(dx) > np.abs(dy)),
        "RD1": diag & (dx * dy > 0), "RD2": diag & (dx * dy < 0),
        "OUT": (rho >= 4.6) & (rho <= 6.2) & IN,
        "PVAL": box(5, 8, 7, 10), "PNEAR": box(1, 3, 0, 13),
    }
    REGD = {n: take(1)[0] for n in regions}

    # ---------------- decision spec (region means of channels) ----------------
    BR, OV, OH, D1, D2, MO, ASY = range(7)

    def g(reg, ch):
        return {(reg, ch): 1.0}

    def comb(*terms):
        o = {}
        for c, e in terms:
            for k, v in e.items():
                o[k] = o.get(k, 0.0) + c * v
        return o

    def sub(a, b):
        return comb((1.0, a), (-1.0, b))

    cL = sub(g("C", BR), g("L", BR)); cR = sub(g("C", BR), g("R", BR))
    qL = sub(g("RL", BR), g("DISK", BR)); qR = sub(g("RR", BR), g("DISK", BR))
    feats = [
        # family cue: vertical-wall minus horizontal-layer energy (apical > PSAX > PLAX)
        ("fam", "lin", sub(g("CEN", OV), g("CEN", OH)), None),
        # central septum flanked by dark cavities on BOTH sides (A4C +, A2C/A3C -)
        ("us", "softmin", cL, cR),
        ("uo", "lin", comb((1, g("C", OV)), (-.5, g("L", OV)), (-.5, g("R", OV))), None),
        ("apmo", "lin", sub(g("VP", MO), g("APX", MO)), None),
        # mirror-antisymmetric basal cues (zero for symmetric views) -> A3C outflow tract
        ("ao", "lin", sub(g("AOR", BR), g("AOL", BR)), None),
        ("aoo", "lin", comb((1, g("AOR", D2)), (-1, g("AOR", D1)), (1, g("AOL", D2)), (-1, g("AOL", D1))), None),
        ("asym", "lin", g("ASL", ASY), None),
        ("bref", "lin", g("CEN", BR), None),               # gain reference for offsets
        # short-axis ring: walls on both lateral sides of a central cavity + curved wall pattern
        ("pslr", "softmin", qL, qR),
        ("psd", "lin", comb((.5, g("RD1", D1)), (-.5, g("RD1", D2)), (.5, g("RD2", D2)), (-.5, g("RD2", D1))), None),
        ("psmo", "lin", sub(g("DISK", MO), g("OUT", MO)), None),
        ("plmo", "lin", sub(g("PVAL", MO), g("PNEAR", MO)), None),
    ]
    pset = set()
    for _, _, a, b in feats:
        pset.update(a.keys())
        if b is not None:
            pset.update(b.keys())
    pairs = sorted(pset)
    RQ = take(len(pairs)); RG = take(len(pairs))
    pidx = {p: k for k, p in enumerate(pairs)}
    INT = {f[0]: take(1)[0] for f in feats}

    def todims(e):
        return {RG[pidx[k]]: v for k, v in e.items()}

    # ---------------- positional encodings ----------------
    pos_s = np.zeros((196, D), f32); pos_t = np.zeros((16, D), f32)
    for r in range(14):
        for c in range(14):
            p = r * 14 + c
            pos_s[p, ROW[r]] = 1.0; pos_s[p, COL[c]] = 1.0
            for n, m in regions.items():
                if m[r, c]:
                    pos_s[p, REGD[n]] = 1.0
    for t in range(16):
        pos_t[t, TIME[t]] = 1.0

    # ---------------- block containers & helpers ----------------
    def new_block():
        return dict(tq=np.zeros((3 * D, D), f32), tqb=np.zeros(3 * D, f32),
                    tp=np.zeros((D, D), f32), tpb=np.zeros(D, f32),
                    sq=np.zeros((3 * D, D), f32), sqb=np.zeros(3 * D, f32),
                    sp=np.zeros((D, D), f32), spb=np.zeros(D, f32),
                    w1=np.zeros((DF, D), f32), b1=np.zeros(DF, f32),
                    w2=np.zeros((D, DF), f32), b2=np.zeros(D, f32), n=0)

    blocks = [new_block() for _ in range(NL)]

    def unit(b, inp, bias, outs):
        i = b["n"]; b["n"] += 1
        assert i < DF
        for d, c in inp.items():
            b["w1"][i, d] += c
        b["b1"][i] += bias
        for d, c in outs.items():
            b["w2"][d, i] += c

    def relu(b, inp, out, w=1.0, S=100.0):               # out += w*relu(inp.x)  (sharp GELU)
        unit(b, {d: c * S for d, c in inp.items()}, 0.0, {out: w / S})

    def absv(b, inp, out, w=1.0, S=100.0):
        relu(b, inp, out, w, S)
        relu(b, {d: -c for d, c in inp.items()}, out, w, S)

    def linu(b, inp, out, w=1.0):                        # exact: gelu(z)-gelu(-z)=z
        unit(b, dict(inp), 0.0, {out: w})
        unit(b, {d: -c for d, c in inp.items()}, 0.0, {out: -w})

    A = 12.0   # one-hot matching gives logit A^2/8 = 18 per matched coordinate

    def pos_head(Wq, h, row_fn, col_fn):
        for i in range(14):
            Wq[384 + h * DH + i, ROW[i]] = A
            Wq[384 + h * DH + 14 + i, COL[i]] = A
        for r in range(14):
            for tgt, w in row_fn(r):
                Wq[h * DH + tgt, ROW[r]] += A * w
        for c in range(14):
            for tgt, w in col_fn(c):
                Wq[h * DH + 14 + tgt, COL[c]] += A * w

    def shift(d):
        return lambda i: [(min(max(i + d, 0), 13), 1.0)]

    def two(d):
        return lambda i: [(min(max(i - d, 0), 13), 1.0), (min(max(i + d, 0), 13), 1.0)]

    rho_n = 1.0 - math.log(2.0) / 18.0

    def binom(i):
        o = [(i, 1.0)]
        if i - 1 >= 0: o.append((i - 1, rho_n))
        if i + 1 <= 13: o.append((i + 1, rho_n))
        return o

    def setv(Wq, h, j, src):
        for d, c in src.items():
            Wq[768 + h * DH + j, d] += c

    def setp(Pw, dst, h, j):
        Pw[dst, h * DH + j] += 1.0

    # ================= BLOCK 0 =================
    b = blocks[0]
    for j in range(5):                                   # temporal: uniform -> temporal mean
        setv(b["tq"], 0, j, {F[j]: 1.0}); setp(b["tp"], TM[j], 0, j)
    nb = [(shift(-1), shift(0), U), (shift(1), shift(0), DN), (shift(0), shift(-1), LF),
          (shift(0), shift(1), RT_), (shift(0), lambda c: [(13 - c, 1.0)], MIR)]
    for h, (rf, cf, dst) in enumerate(nb):               # spatial: 4-neighbours + mirror
        pos_head(b["sq"], h, rf, cf)
        setv(b["sq"], h, 0, {TM[0]: 1.0}); setp(b["sp"], dst, h, 0)
    setv(b["sq"], 5, 0, {TM[0]: 1.0}); setp(b["sp"], GLOB, 5, 0)   # uniform head: global gain
    for i in range(4):
        absv(b, {FG[i]: 1.0}, EO[i], 1.0)
        relu(b, {FR[i]: 1.0}, EO[i], 1.0)
        absv(b, {FGC[i]: 1.0}, EO[i], 0.5)
        absv(b, {FGS[i]: 1.0}, EO[i], 0.5)
        absv(b, {FG[i]: 1.0, TM[1 + i]: -1.0}, MOT, 0.25)
    for d_ in FTEX:
        absv(b, {d_: 1.0}, TEX, 1.0 / 6.0)
    absv(b, {FCS: 1.0}, TEX, 0.5)
    for d_ in FCURV:
        absv(b, {d_: 1.0}, TEX, 0.5 / 7.0)
    relu(b, {F0: 1.0, TM[0]: -1.0, GLOB: -0.1}, MOT)      # |x(t)-mean_t x| with gain-scaled dead zone
    relu(b, {F0: -1.0, TM[0]: 1.0, GLOB: -0.1}, MOT)
    relu(b, {TM[0]: 1.0, LF: -0.5, RT_: -0.5}, PV)        # bright vertical wall at patch scale
    relu(b, {TM[0]: 1.0, U: -0.5, DN: -0.5}, PH)          # bright horizontal layer
    absv(b, {TM[0]: 1.0, MIR: -1.0}, AS)                  # left-right asymmetry

    # ================= BLOCK 1 =================
    b = blocks[1]
    for t in range(16):                                   # temporal head 0: previous frame
        b["tq"][max(t - 1, 0), TIME[t]] = A
        b["tq"][384 + t, TIME[t]] = A
    for j in range(5):
        setv(b["tq"], 0, j, {F[j]: 1.0}); setp(b["tp"], PREV[j], 0, j)
    b["tqb"][1 * DH] = 8.0; b["tq"][384 + 1 * DH, F0] = 40.0     # head 1: soft-max over cycle
    setv(b["tq"], 1, 0, {F0: 1.0}); setp(b["tp"], MAXT, 1, 0)
    b["tqb"][2 * DH] = 8.0; b["tq"][384 + 2 * DH, F0] = -40.0    # head 2: soft-min over cycle
    setv(b["tq"], 2, 0, {F0: 1.0}); setp(b["tp"], MINT, 2, 0)
    nb = [(shift(-1), shift(-1), UL), (shift(-1), shift(1), UR), (shift(1), shift(-1), DL),
          (shift(1), shift(1), DR), (shift(0), two(2), LR2), (two(2), shift(0), UD2)]
    for h, (rf, cf, dst) in enumerate(nb):
        pos_head(b["sq"], h, rf, cf)
        setv(b["sq"], h, 0, {TM[0]: 1.0}); setp(b["sp"], dst, h, 0)
    relu(b, {F0: 1.0, PREV[0]: -1.0, GLOB: -0.1}, VEL)
    relu(b, {F0: -1.0, PREV[0]: 1.0, GLOB: -0.1}, VEL)
    for i in range(4):
        absv(b, {FG[i]: 1.0, PREV[1 + i]: -1.0}, VEL, 0.25)
    relu(b, {TM[0]: 1.0, UL: -0.5, DR: -0.5}, PD1)        # wall with normal (1,1)
    relu(b, {TM[0]: 1.0, UR: -0.5, DL: -0.5}, PD2)        # wall with normal (1,-1)
    relu(b, {TM[0]: 1.0, LR2: -1.0}, PV2)
    relu(b, {TM[0]: 1.0, UD2: -1.0}, PH2)

    # ================= BLOCK 2 =================
    b = blocks[2]
    chan = [
        {TM[0]: 1.0, TEX: 1.0},                           # BR  tissue brightness
        {EO[0]: 1.0, PV: 1.0, PV2: 0.5},                  # OV  vertical walls
        {EO[2]: 1.0, PH: 1.0, PH2: 0.5},                  # OH  horizontal walls
        {EO[1]: 1.0, PD1: 1.0},                           # D1
        {EO[3]: 1.0, PD2: 1.0},                           # D2
        {MOT: 1.0, VEL: 1.0, MAXT: 0.5, MINT: -0.5},      # MO  cardiac-cycle motion
        {AS: 1.0},                                        # ASY
    ]
    for j, src in enumerate(chan):                        # temporal: uniform mean over cycle
        setv(b["tq"], 0, j, src); setp(b["tp"], CH[j], 0, j)
    pos_head(b["sq"], 0, binom, binom)                    # spatial: 3x3 binomial smoothing
    for j in range(7):
        setv(b["sq"], 0, j, {CH[j]: 1.0}); setp(b["sp"], SCH[j], 0, j)
    S2, CG = 100.0, 8.0
    for k, (reg, ch) in enumerate(pairs):                 # MLP: region-gated channel
        n = max(int(regions[reg].sum()), 1)
        unit(b, {SCH[ch]: S2, REGD[reg]: S2 * CG}, -S2 * CG, {RQ[k]: (196.0 / n) / S2})

    # ================= BLOCK 3 =================
    b = blocks[3]
    for k in range(len(pairs)):                           # spatial: uniform -> region means
        b["sq"][768 + k, RQ[k]] = 1.0
        b["sp"][RG[k], k] = 1.0
    for name, kind, a, bb in feats:
        o = INT[name]
        if kind == "lin":
            linu(b, todims(a), o)
        elif kind == "min":
            linu(b, todims(a), o)
            relu(b, todims(sub(a, bb)), o, -1.0)
        else:                                             # 0.5*min + 0.5*mean
            linu(b, todims(a), o, 0.75)
            linu(b, todims(bb), o, 0.25)
            relu(b, todims(sub(a, bb)), o, -0.5)

    # ================= BLOCK 4 (hierarchical class scores) =================
    # family:  apical (+fam)  >  PSAX  >  PLAX (-fam)
    # apical:  uu = us+uo-0.15*bref  (A4C if septum),  w = .5ao+aoo+asym-.3*bref (A3C vs A2C)
    # parast.: p  = pslr+psd-.5*asym+.03*bref          (PSAX ring vs PLAX layers)
    b = blocks[4]
    FA = 2.0
    cls_lin = [
        {"fam": FA, "apmo": .25, "us": -1, "uo": -1, "ao": -.5, "aoo": -1, "asym": -1, "bref": .45},   # A2C
        {"fam": FA, "apmo": .25, "us": -1, "uo": -1, "ao": .5, "aoo": 1, "asym": 1, "bref": -.15},     # A3C
        {"fam": FA, "apmo": .25, "us": 1, "uo": 1, "bref": -.15},                                      # A4C
        {"fam": -0.75, "psmo": .25, "pslr": 1, "psd": 1, "asym": -.5, "bref": .03},                    # PSAX
        {"fam": -FA, "plmo": .25, "pslr": -1, "psd": -1, "asym": .5, "bref": -.03},                    # PLAX
    ]
    for c in range(5):
        linu(b, {INT[n]: float(w) for n, w in cls_lin[c].items()}, CLS[c])

    # ---------------- head: centred, equal-scale readout ----------------
    hw = np.zeros((5, D), f32)
    for c in range(5):
        for j in range(5):
            hw[c, CLS[j]] = 12.0 * ((1.0 if c == j else 0.0) - 0.2)

    W = {"pos_spatial": pos_s, "pos_temporal": pos_t,
         "patch_embed.weight": pe_w, "patch_embed.bias": np.zeros(D, f32)}
    for i, b in enumerate(blocks):
        p = "blocks.%d." % i
        W[p + "attn_temporal.qkv.weight"] = b["tq"]; W[p + "attn_temporal.qkv.bias"] = b["tqb"]
        W[p + "attn_temporal.proj.weight"] = b["tp"]; W[p + "attn_temporal.proj.bias"] = b["tpb"]
        W[p + "attn_spatial.qkv.weight"] = b["sq"]; W[p + "attn_spatial.qkv.bias"] = b["sqb"]
        W[p + "attn_spatial.proj.weight"] = b["sp"]; W[p + "attn_spatial.proj.bias"] = b["spb"]
        W[p + "fc1.weight"] = b["w1"]; W[p + "fc1.bias"] = b["b1"]
        W[p + "fc2.weight"] = b["w2"]; W[p + "fc2.bias"] = b["b2"]
    W["heads.views.weight"] = hw
    W["heads.views.bias"] = np.zeros(5, f32)
    return {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in W.items()}
```

**What changed and why.** Round 0 showed the apical-vs-parasternal split was roughly right (about 74% of apical and 85% of parasternal clips landed in the correct family). Within each family one class absorbed nearly everything: A4C among apical views, PLAX among parasternal. I kept the feature pipeline in blocks 0–2 unchanged and rebuilt only the regions and the decision layers in blocks 3–4. The offsets below are my guesses, not measured values.

- **Family cue shared, not class-specific.** All three apical classes get `+2·fam`, PLAX gets `−2·fam`, and PSAX sits in between at `−0.75·fam`. `fam` is vertical-wall minus horizontal-layer energy over a central region that avoids the narrow apex and sector edges. Previously PLAX alone was credited for horizontal dominance, which is why PSAX clips went to PLAX.
- **A4C vs A2C/A3C.** The septum cue now compares the centre columns with their immediate flanks over identical rows 3–7. The old version included the bright apex-cap rows only in the centre, which I think biased everything toward A4C. A small gain-relative offset (`−0.15·bref`) further reduces the A4C default.
- **A3C vs A2C.** I use cues that are zero for a mirror-symmetric image: right-minus-left basal brightness, a diagonal outflow-wall orientation term, and unsigned left-right asymmetry against a gain-relative threshold.
- **PSAX vs PLAX.** PSAX is credited for walls on both lateral sides of a central cavity plus the curved-wall diagonal pattern of a ring. PLAX gets the negative of that, plus asymmetry.
- **Readout.** The head is still a centred, equal-scale readout with zero bias; all offsets are multiples of in-image brightness, so they scale with gain.

The scores are now nearly hierarchical, so the next confusion matrix should show directly which of the three thresholds (septum, asymmetry, ring) needs moving.


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.410 (chance 0.200), accuracy 0.410
class            recall    clips you assigned to it
A2C               0.050                           5
A3C               0.367                          53
A4C               0.633                          91
PSAX Mitral       0.050                           8
PLAX Standard     0.950                         143
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                         3            20            25             0            12
A3C                         0            22            22             2            14
A4C                         1             6            38             2            13
PSAX Mitral                 1             3             6             3            47
PLAX Standard               0             2             0             1            57
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import math
import numpy as np


def build_weights():
    f32 = np.float32
    D, DF, DH, NL = 384, 1536, 64, 12

    # ---------------- residual-stream layout ----------------
    ptr = [0]

    def take(k):
        s = ptr[0]
        ptr[0] += k
        assert ptr[0] <= D
        return list(range(s, s + k))

    F = take(31)                       # raw within-patch filter responses
    ROW = take(14); COL = take(14)     # one-hot spatial coordinates
    TIME = take(16)                    # one-hot frame index
    TM = take(5)                       # temporal mean of [mean, 4 gradients]
    U, DN, LF, RT_, MIR, GLOB = take(6)  # neighbour / mirror / global intensity
    EO = take(4)                       # orientation energies (normal 0,45,90,135 deg)
    TEX, MOT, PV, PH, AS = take(5)     # texture, motion amp, patch-scale ridges, asymmetry
    PREV = take(5); MAXT, MINT = take(2)
    UL, UR, DL, DR, LR2, UD2 = take(6)
    VEL, PD1, PD2, PV2, PH2 = take(5)
    CH = take(7); SCH = take(7)        # channel maps and 3x3-smoothed channel maps
    CLS = take(5)

    # ---------------- patch filters ----------------
    lin = (np.arange(16) - 7.5) / 7.5
    yy, xx = np.meshgrid(lin, lin, indexing="ij")      # yy: down, xx: right
    rad = np.sqrt(xx ** 2 + yy ** 2)

    def zn(w):
        w = w - w.mean()
        return w / max(float(w[w > 0].sum()), 1e-9)

    filts = [np.full((16, 16), 1.0 / 256.0)]
    dirs = [(math.cos(math.radians(t)), math.sin(math.radians(t))) for t in (0, 45, 90, 135)]
    for cx, sy in dirs:                                  # odd edge filters
        d = xx * cx + yy * sy
        filts.append(zn(d * np.exp(-d * d / (2 * 0.5 ** 2))))
    for cx, sy in dirs:                                  # even ridge (bright wall) filters
        d = xx * cx + yy * sy
        filts.append(zn((1 - d * d / 0.3 ** 2) * np.exp(-d * d / (2 * 0.3 ** 2))))
    env = np.exp(-(rad ** 2) / (2 * 0.7 ** 2))
    for cx, sy in dirs:                                  # Gabor quadrature pairs
        d = xx * cx + yy * sy
        filts.append(zn(np.cos(2 * np.pi * d) * env))
        filts.append(zn(np.sin(2 * np.pi * d) * env))
    ii, jj = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    for t in [(-1.0) ** (ii + jj), (-1.0) ** jj, (-1.0) ** ii,
              (-1.0) ** (jj // 2), (-1.0) ** (ii // 2), (-1.0) ** (ii // 2 + jj // 2)]:
        filts.append(zn(t))                              # speckle / texture
    g1 = np.exp(-rad ** 2 / (2 * 0.3 ** 2)); g2 = np.exp(-rad ** 2 / (2 * 0.8 ** 2))
    filts.append(zn(g1 / g1.sum() - g2 / g2.sum()))      # centre-surround
    filts.append(zn(xx ** 2 - yy ** 2)); filts.append(zn(xx * yy))   # curvature
    for sx in (1, -1):
        for sy_ in (1, -1):
            filts.append(zn(((sx * xx > 0) & (sy_ * yy > 0)).astype(float)))  # corner arcs
    filts.append(zn(np.exp(-(rad - 0.7) ** 2 / (2 * 0.15 ** 2))))    # annulus
    assert len(filts) == 31
    pe_w = np.zeros((D, 256), f32)
    for i, fl in enumerate(filts):
        pe_w[F[i], :] = fl.reshape(256)
    F0 = F[0]; FG = F[1:5]; FR = F[5:9]
    FGC = [F[9 + 2 * i] for i in range(4)]; FGS = [F[10 + 2 * i] for i in range(4)]
    FTEX = F[17:23]; FCS = F[23]; FCURV = F[24:31]

    # ---------------- anatomical regions on the 14x14 grid ----------------
    rr = np.arange(14)[:, None] + np.zeros((1, 14)); cc = np.arange(14)[None, :] + np.zeros((14, 1))
    y = rr + 0.5; x = cc - 6.5
    IN = (np.abs(x) <= 0.95 * y + 0.5) & (np.sqrt(x * x + y * y) <= 13.6)

    def box(r0, r1, c0, c1):
        m = np.zeros((14, 14), bool)
        m[r0:r1 + 1, c0:c1 + 1] = True
        return m & IN

    dy = y - 7.0; dx = x; rho = np.sqrt(dx * dx + dy * dy)
    ring = (rho >= 2.4) & (rho <= 3.9)
    diag = ring & (np.abs(dy) >= 0.55 * np.abs(dx)) & (np.abs(dx) >= 0.55 * np.abs(dy))
    regions = {
        # apical: centre column vs immediate flanks, identical rows (no apex-cap rows)
        "C": box(3, 7, 6, 7), "L": box(3, 7, 4, 5), "R": box(3, 7, 8, 9),
        # safe central interior (away from the narrow apex and sector edges)
        "CEN": box(4, 5, 4, 9) | box(6, 10, 3, 10),
        "VP": box(7, 8, 3, 10), "APX": box(1, 3, 5, 8),
        "AOR": box(7, 9, 8, 10), "AOL": box(7, 9, 3, 5),
        "ASL": box(5, 10, 3, 10),
        "DISK": (rho < 1.9) & IN,
        "RL": ring & (dx < 0) & (np.abs(dx) > np.abs(dy)), "RR": ring & (dx > 0) & (np.abs(dx) > np.abs(dy)),
        "RD1": diag & (dx * dy > 0), "RD2": diag & (dx * dy < 0),
        "OUT": (rho >= 4.6) & (rho <= 6.2) & IN,
        "PVAL": box(5, 8, 7, 10), "PNEAR": box(1, 3, 0, 13),
    }
    REGD = {n: take(1)[0] for n in regions}

    # ---------------- decision spec (region means of channels) ----------------
    BR, OV, OH, D1, D2, MO, ASY = range(7)

    def g(reg, ch):
        return {(reg, ch): 1.0}

    def comb(*terms):
        o = {}
        for c, e in terms:
            for k, v in e.items():
                o[k] = o.get(k, 0.0) + c * v
        return o

    def sub(a, b):
        return comb((1.0, a), (-1.0, b))

    cL = sub(g("C", BR), g("L", BR)); cR = sub(g("C", BR), g("R", BR))
    qL = sub(g("RL", BR), g("DISK", BR)); qR = sub(g("RR", BR), g("DISK", BR))
    feats = [
        # family cue: vertical-wall minus horizontal-layer energy (apical > PSAX > PLAX)
        ("fam", "lin", sub(g("CEN", OV), g("CEN", OH)), None),
        # central septum flanked by dark cavities on BOTH sides (A4C +, A2C/A3C -)
        ("us", "softmin", cL, cR),
        ("uo", "lin", comb((1, g("C", OV)), (-.5, g("L", OV)), (-.5, g("R", OV))), None),
        ("apmo", "lin", sub(g("VP", MO), g("APX", MO)), None),
        # mirror-antisymmetric basal cues (zero for symmetric views) -> A3C outflow tract
        ("ao", "lin", sub(g("AOR", BR), g("AOL", BR)), None),
        ("aoo", "lin", comb((1, g("AOR", D2)), (-1, g("AOR", D1)), (1, g("AOL", D2)), (-1, g("AOL", D1))), None),
        ("asym", "lin", g("ASL", ASY), None),
        ("bref", "lin", g("CEN", BR), None),               # gain reference for offsets
        # short-axis ring: walls on both lateral sides of a central cavity + curved wall pattern
        ("pslr", "softmin", qL, qR),
        ("psd", "lin", comb((.5, g("RD1", D1)), (-.5, g("RD1", D2)), (.5, g("RD2", D2)), (-.5, g("RD2", D1))), None),
        ("psmo", "lin", sub(g("DISK", MO), g("OUT", MO)), None),
        ("plmo", "lin", sub(g("PVAL", MO), g("PNEAR", MO)), None),
    ]
    pset = set()
    for _, _, a, b in feats:
        pset.update(a.keys())
        if b is not None:
            pset.update(b.keys())
    pairs = sorted(pset)
    RQ = take(len(pairs)); RG = take(len(pairs))
    pidx = {p: k for k, p in enumerate(pairs)}
    INT = {f[0]: take(1)[0] for f in feats}

    def todims(e):
        return {RG[pidx[k]]: v for k, v in e.items()}

    # ---------------- positional encodings ----------------
    pos_s = np.zeros((196, D), f32); pos_t = np.zeros((16, D), f32)
    for r in range(14):
        for c in range(14):
            p = r * 14 + c
            pos_s[p, ROW[r]] = 1.0; pos_s[p, COL[c]] = 1.0
            for n, m in regions.items():
                if m[r, c]:
                    pos_s[p, REGD[n]] = 1.0
    for t in range(16):
        pos_t[t, TIME[t]] = 1.0

    # ---------------- block containers & helpers ----------------
    def new_block():
        return dict(tq=np.zeros((3 * D, D), f32), tqb=np.zeros(3 * D, f32),
                    tp=np.zeros((D, D), f32), tpb=np.zeros(D, f32),
                    sq=np.zeros((3 * D, D), f32), sqb=np.zeros(3 * D, f32),
                    sp=np.zeros((D, D), f32), spb=np.zeros(D, f32),
                    w1=np.zeros((DF, D), f32), b1=np.zeros(DF, f32),
                    w2=np.zeros((D, DF), f32), b2=np.zeros(D, f32), n=0)

    blocks = [new_block() for _ in range(NL)]

    def unit(b, inp, bias, outs):
        i = b["n"]; b["n"] += 1
        assert i < DF
        for d, c in inp.items():
            b["w1"][i, d] += c
        b["b1"][i] += bias
        for d, c in outs.items():
            b["w2"][d, i] += c

    def relu(b, inp, out, w=1.0, S=100.0):               # out += w*relu(inp.x)  (sharp GELU)
        unit(b, {d: c * S for d, c in inp.items()}, 0.0, {out: w / S})

    def absv(b, inp, out, w=1.0, S=100.0):
        relu(b, inp, out, w, S)
        relu(b, {d: -c for d, c in inp.items()}, out, w, S)

    def linu(b, inp, out, w=1.0):                        # exact: gelu(z)-gelu(-z)=z
        unit(b, dict(inp), 0.0, {out: w})
        unit(b, {d: -c for d, c in inp.items()}, 0.0, {out: -w})

    A = 12.0   # one-hot matching gives logit A^2/8 = 18 per matched coordinate

    def pos_head(Wq, h, row_fn, col_fn):
        for i in range(14):
            Wq[384 + h * DH + i, ROW[i]] = A
            Wq[384 + h * DH + 14 + i, COL[i]] = A
        for r in range(14):
            for tgt, w in row_fn(r):
                Wq[h * DH + tgt, ROW[r]] += A * w
        for c in range(14):
            for tgt, w in col_fn(c):
                Wq[h * DH + 14 + tgt, COL[c]] += A * w

    def shift(d):
        return lambda i: [(min(max(i + d, 0), 13), 1.0)]

    def two(d):
        return lambda i: [(min(max(i - d, 0), 13), 1.0), (min(max(i + d, 0), 13), 1.0)]

    rho_n = 1.0 - math.log(2.0) / 18.0

    def binom(i):
        o = [(i, 1.0)]
        if i - 1 >= 0: o.append((i - 1, rho_n))
        if i + 1 <= 13: o.append((i + 1, rho_n))
        return o

    def setv(Wq, h, j, src):
        for d, c in src.items():
            Wq[768 + h * DH + j, d] += c

    def setp(Pw, dst, h, j):
        Pw[dst, h * DH + j] += 1.0

    # ================= BLOCK 0 =================
    b = blocks[0]
    for j in range(5):                                   # temporal: uniform -> temporal mean
        setv(b["tq"], 0, j, {F[j]: 1.0}); setp(b["tp"], TM[j], 0, j)
    nb = [(shift(-1), shift(0), U), (shift(1), shift(0), DN), (shift(0), shift(-1), LF),
          (shift(0), shift(1), RT_), (shift(0), lambda c: [(13 - c, 1.0)], MIR)]
    for h, (rf, cf, dst) in enumerate(nb):               # spatial: 4-neighbours + mirror
        pos_head(b["sq"], h, rf, cf)
        setv(b["sq"], h, 0, {TM[0]: 1.0}); setp(b["sp"], dst, h, 0)
    setv(b["sq"], 5, 0, {TM[0]: 1.0}); setp(b["sp"], GLOB, 5, 0)   # uniform head: global gain
    for i in range(4):
        absv(b, {FG[i]: 1.0}, EO[i], 1.0)
        relu(b, {FR[i]: 1.0}, EO[i], 1.0)
        absv(b, {FGC[i]: 1.0}, EO[i], 0.5)
        absv(b, {FGS[i]: 1.0}, EO[i], 0.5)
        absv(b, {FG[i]: 1.0, TM[1 + i]: -1.0}, MOT, 0.25)
    for d_ in FTEX:
        absv(b, {d_: 1.0}, TEX, 1.0 / 6.0)
    absv(b, {FCS: 1.0}, TEX, 0.5)
    for d_ in FCURV:
        absv(b, {d_: 1.0}, TEX, 0.5 / 7.0)
    relu(b, {F0: 1.0, TM[0]: -1.0, GLOB: -0.1}, MOT)      # |x(t)-mean_t x| with gain-scaled dead zone
    relu(b, {F0: -1.0, TM[0]: 1.0, GLOB: -0.1}, MOT)
    relu(b, {TM[0]: 1.0, LF: -0.5, RT_: -0.5}, PV)        # bright vertical wall at patch scale
    relu(b, {TM[0]: 1.0, U: -0.5, DN: -0.5}, PH)          # bright horizontal layer
    absv(b, {TM[0]: 1.0, MIR: -1.0}, AS)                  # left-right asymmetry

    # ================= BLOCK 1 =================
    b = blocks[1]
    for t in range(16):                                   # temporal head 0: previous frame
        b["tq"][max(t - 1, 0), TIME[t]] = A
        b["tq"][384 + t, TIME[t]] = A
    for j in range(5):
        setv(b["tq"], 0, j, {F[j]: 1.0}); setp(b["tp"], PREV[j], 0, j)
    b["tqb"][1 * DH] = 8.0; b["tq"][384 + 1 * DH, F0] = 40.0     # head 1: soft-max over cycle
    setv(b["tq"], 1, 0, {F0: 1.0}); setp(b["tp"], MAXT, 1, 0)
    b["tqb"][2 * DH] = 8.0; b["tq"][384 + 2 * DH, F0] = -40.0    # head 2: soft-min over cycle
    setv(b["tq"], 2, 0, {F0: 1.0}); setp(b["tp"], MINT, 2, 0)
    nb = [(shift(-1), shift(-1), UL), (shift(-1), shift(1), UR), (shift(1), shift(-1), DL),
          (shift(1), shift(1), DR), (shift(0), two(2), LR2), (two(2), shift(0), UD2)]
    for h, (rf, cf, dst) in enumerate(nb):
        pos_head(b["sq"], h, rf, cf)
        setv(b["sq"], h, 0, {TM[0]: 1.0}); setp(b["sp"], dst, h, 0)
    relu(b, {F0: 1.0, PREV[0]: -1.0, GLOB: -0.1}, VEL)
    relu(b, {F0: -1.0, PREV[0]: 1.0, GLOB: -0.1}, VEL)
    for i in range(4):
        absv(b, {FG[i]: 1.0, PREV[1 + i]: -1.0}, VEL, 0.25)
    relu(b, {TM[0]: 1.0, UL: -0.5, DR: -0.5}, PD1)        # wall with normal (1,1)
    relu(b, {TM[0]: 1.0, UR: -0.5, DL: -0.5}, PD2)        # wall with normal (1,-1)
    relu(b, {TM[0]: 1.0, LR2: -1.0}, PV2)
    relu(b, {TM[0]: 1.0, UD2: -1.0}, PH2)

    # ================= BLOCK 2 =================
    b = blocks[2]
    chan = [
        {TM[0]: 1.0, TEX: 1.0},                           # BR  tissue brightness
        {EO[0]: 1.0, PV: 1.0, PV2: 0.5},                  # OV  vertical walls
        {EO[2]: 1.0, PH: 1.0, PH2: 0.5},                  # OH  horizontal walls
        {EO[1]: 1.0, PD1: 1.0},                           # D1
        {EO[3]: 1.0, PD2: 1.0},                           # D2
        {MOT: 1.0, VEL: 1.0, MAXT: 0.5, MINT: -0.5},      # MO  cardiac-cycle motion
        {AS: 1.0},                                        # ASY
    ]
    for j, src in enumerate(chan):                        # temporal: uniform mean over cycle
        setv(b["tq"], 0, j, src); setp(b["tp"], CH[j], 0, j)
    pos_head(b["sq"], 0, binom, binom)                    # spatial: 3x3 binomial smoothing
    for j in range(7):
        setv(b["sq"], 0, j, {CH[j]: 1.0}); setp(b["sp"], SCH[j], 0, j)
    S2, CG = 100.0, 8.0
    for k, (reg, ch) in enumerate(pairs):                 # MLP: region-gated channel
        n = max(int(regions[reg].sum()), 1)
        unit(b, {SCH[ch]: S2, REGD[reg]: S2 * CG}, -S2 * CG, {RQ[k]: (196.0 / n) / S2})

    # ================= BLOCK 3 =================
    b = blocks[3]
    for k in range(len(pairs)):                           # spatial: uniform -> region means
        b["sq"][768 + k, RQ[k]] = 1.0
        b["sp"][RG[k], k] = 1.0
    for name, kind, a, bb in feats:
        o = INT[name]
        if kind == "lin":
            linu(b, todims(a), o)
        elif kind == "min":
            linu(b, todims(a), o)
            relu(b, todims(sub(a, bb)), o, -1.0)
        else:                                             # 0.5*min + 0.5*mean
            linu(b, todims(a), o, 0.75)
            linu(b, todims(bb), o, 0.25)
            relu(b, todims(sub(a, bb)), o, -0.5)

    # ================= BLOCK 4 (hierarchical class scores) =================
    # family:  apical (+fam)  >  PSAX  >  PLAX (-fam)
    # apical:  uu = us+uo-0.15*bref  (A4C if septum),  w = .5ao+aoo+asym-.3*bref (A3C vs A2C)
    # parast.: p  = pslr+psd-.5*asym+.03*bref          (PSAX ring vs PLAX layers)
    b = blocks[4]
    FA = 2.0
    cls_lin = [
        {"fam": FA, "apmo": .25, "us": -1, "uo": -1, "ao": -.5, "aoo": -1, "asym": -1, "bref": .45},   # A2C
        {"fam": FA, "apmo": .25, "us": -1, "uo": -1, "ao": .5, "aoo": 1, "asym": 1, "bref": -.15},     # A3C
        {"fam": FA, "apmo": .25, "us": 1, "uo": 1, "bref": -.15},                                      # A4C
        {"fam": -0.75, "psmo": .25, "pslr": 1, "psd": 1, "asym": -.5, "bref": .03},                    # PSAX
        {"fam": -FA, "plmo": .25, "pslr": -1, "psd": -1, "asym": .5, "bref": -.03},                    # PLAX
    ]
    for c in range(5):
        linu(b, {INT[n]: float(w) for n, w in cls_lin[c].items()}, CLS[c])

    # ---------------- head: centred, equal-scale readout ----------------
    hw = np.zeros((5, D), f32)
    for c in range(5):
        for j in range(5):
            hw[c, CLS[j]] = 12.0 * ((1.0 if c == j else 0.0) - 0.2)

    W = {"pos_spatial": pos_s, "pos_temporal": pos_t,
         "patch_embed.weight": pe_w, "patch_embed.bias": np.zeros(D, f32)}
    for i, b in enumerate(blocks):
        p = "blocks.%d." % i
        W[p + "attn_temporal.qkv.weight"] = b["tq"]; W[p + "attn_temporal.qkv.bias"] = b["tqb"]
        W[p + "attn_temporal.proj.weight"] = b["tp"]; W[p + "attn_temporal.proj.bias"] = b["tpb"]
        W[p + "attn_spatial.qkv.weight"] = b["sq"]; W[p + "attn_spatial.qkv.bias"] = b["sqb"]
        W[p + "attn_spatial.proj.weight"] = b["sp"]; W[p + "attn_spatial.proj.bias"] = b["spb"]
        W[p + "fc1.weight"] = b["w1"]; W[p + "fc1.bias"] = b["b1"]
        W[p + "fc2.weight"] = b["w2"]; W[p + "fc2.bias"] = b["b2"]
    W["heads.views.weight"] = hw
    W["heads.views.bias"] = np.zeros(5, f32)
    return {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in W.items()}
```

</details>

## Round 2

<details><summary>Prompt</summary>

Results of round 1 (you have 4 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `views`: balanced accuracy 0.410 (chance 0.200), accuracy 0.410
class            recall    clips you assigned to it
A2C               0.050                           5
A3C               0.367                          53
A4C               0.633                          91
PSAX Mitral       0.050                           8
PLAX Standard     0.950                         143
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                         3            20            25             0            12
A3C                         0            22            22             2            14
A4C                         1             6            38             2            13
PSAX Mitral                 1             3             6             3            47
PLAX Standard               0             2             0             1            57

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import math
import numpy as np


def build_weights():
    f32 = np.float32
    D, DF, DH, NL = 384, 1536, 64, 12

    # ---------------- residual-stream layout ----------------
    ptr = [0]

    def take(k):
        s = ptr[0]
        ptr[0] += k
        assert ptr[0] <= D
        return list(range(s, s + k))

    F = take(31)                       # raw within-patch filter responses
    ROW = take(14); COL = take(14)     # one-hot spatial coordinates
    TIME = take(16)                    # one-hot frame index
    TM = take(5)                       # temporal mean of [mean, 4 gradients]
    U, DN, LF, RT_, MIR, GLOB = take(6)  # neighbour / mirror / global intensity
    EO = take(4)                       # orientation energies (normal 0,45,90,135 deg)
    TEX, MOT, PV, PH, AS = take(5)     # texture, motion amp, patch-scale ridges, asymmetry
    PREV = take(5); MAXT, MINT = take(2)
    UL, UR, DL, DR, LR2, UD2 = take(6)
    VEL, PD1, PD2, PV2, PH2 = take(5)
    DVV, DVH = take(2)                 # dark-cavity valleys: vertical chamber / horizontal chamber
    NCH = 9
    CH = take(NCH); SCH = take(NCH)    # channel maps and 3x3-smoothed channel maps
    CLS = take(5)

    # ---------------- patch filters ----------------
    lin = (np.arange(16) - 7.5) / 7.5
    yy, xx = np.meshgrid(lin, lin, indexing="ij")      # yy: down, xx: right
    rad = np.sqrt(xx ** 2 + yy ** 2)

    def zn(w):
        w = w - w.mean()
        return w / max(float(w[w > 0].sum()), 1e-9)

    filts = [np.full((16, 16), 1.0 / 256.0)]
    dirs = [(math.cos(math.radians(t)), math.sin(math.radians(t))) for t in (0, 45, 90, 135)]
    for cx, sy in dirs:                                  # odd edge filters
        d = xx * cx + yy * sy
        filts.append(zn(d * np.exp(-d * d / (2 * 0.5 ** 2))))
    for cx, sy in dirs:                                  # even ridge (bright wall) filters
        d = xx * cx + yy * sy
        filts.append(zn((1 - d * d / 0.3 ** 2) * np.exp(-d * d / (2 * 0.3 ** 2))))
    env = np.exp(-(rad ** 2) / (2 * 0.7 ** 2))
    for cx, sy in dirs:                                  # Gabor quadrature pairs
        d = xx * cx + yy * sy
        filts.append(zn(np.cos(2 * np.pi * d) * env))
        filts.append(zn(np.sin(2 * np.pi * d) * env))
    ii, jj = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    for t in [(-1.0) ** (ii + jj), (-1.0) ** jj, (-1.0) ** ii,
              (-1.0) ** (jj // 2), (-1.0) ** (ii // 2), (-1.0) ** (ii // 2 + jj // 2)]:
        filts.append(zn(t))                              # speckle / texture
    g1 = np.exp(-rad ** 2 / (2 * 0.3 ** 2)); g2 = np.exp(-rad ** 2 / (2 * 0.8 ** 2))
    filts.append(zn(g1 / g1.sum() - g2 / g2.sum()))      # centre-surround
    filts.append(zn(xx ** 2 - yy ** 2)); filts.append(zn(xx * yy))   # curvature
    for sx in (1, -1):
        for sy_ in (1, -1):
            filts.append(zn(((sx * xx > 0) & (sy_ * yy > 0)).astype(float)))  # corner arcs
    filts.append(zn(np.exp(-(rad - 0.7) ** 2 / (2 * 0.15 ** 2))))    # annulus
    assert len(filts) == 31
    pe_w = np.zeros((D, 256), f32)
    for i, fl in enumerate(filts):
        pe_w[F[i], :] = fl.reshape(256)
    F0 = F[0]; FG = F[1:5]; FR = F[5:9]
    FGC = [F[9 + 2 * i] for i in range(4)]; FGS = [F[10 + 2 * i] for i in range(4)]
    FTEX = F[17:23]; FCS = F[23]; FCURV = F[24:31]

    # ---------------- anatomical regions on the 14x14 grid ----------------
    rr = np.arange(14)[:, None] + np.zeros((1, 14)); cc = np.arange(14)[None, :] + np.zeros((14, 1))
    y = rr + 0.5; x = cc - 6.5
    IN = (np.abs(x) <= 0.95 * y + 0.5) & (np.sqrt(x * x + y * y) <= 13.6)

    def box(r0, r1, c0, c1):
        m = np.zeros((14, 14), bool)
        m[r0:r1 + 1, c0:c1 + 1] = True
        return m & IN

    dy = y - 7.0; dx = x; rho = np.sqrt(dx * dx + dy * dy)
    ring = (rho >= 2.4) & (rho <= 3.9)
    regions = {
        # apical: centre column vs immediate flanks, identical rows
        "C": box(3, 7, 6, 7), "L": box(3, 7, 4, 5), "R": box(3, 7, 8, 9),
        # safe central interior (away from the narrow apex and sector edges)
        "CEN": box(4, 5, 4, 9) | box(6, 10, 3, 10),
        "VP": box(7, 8, 3, 10), "APX": box(1, 3, 5, 8),
        "AOR": box(7, 9, 8, 10), "AOL": box(7, 9, 3, 5),
        "ASL": box(5, 10, 3, 10),
        "DISK": (rho < 1.9) & IN,
        "RL": ring & (dx < 0) & (np.abs(dx) > np.abs(dy)), "RR": ring & (dx > 0) & (np.abs(dx) > np.abs(dy)),
        # big quadrants around the image centre (scale/shift tolerant curvature quadrupole)
        "QUL": box(3, 6, 3, 6), "QUR": box(3, 6, 7, 10), "QLL": box(7, 10, 3, 6), "QLR": box(7, 10, 7, 10),
        "OUT": (rho >= 4.6) & (rho <= 6.2) & IN,
        "PVAL": box(5, 8, 7, 10), "PNEAR": box(1, 3, 0, 13),
    }
    REGD = {n: take(1)[0] for n in regions}

    # ---------------- decision spec (region means of channels) ----------------
    BR, OV, OH, D1, D2, MO, ASY, VV, VH = range(NCH)

    def g(reg, ch):
        return {(reg, ch): 1.0}

    def comb(*terms):
        o = {}
        for c, e in terms:
            for k, v in e.items():
                o[k] = o.get(k, 0.0) + c * v
        return o

    def sub(a, b):
        return comb((1.0, a), (-1.0, b))

    cL = sub(g("C", BR), g("L", BR)); cR = sub(g("C", BR), g("R", BR))
    qL = sub(g("RL", BR), g("DISK", BR)); qR = sub(g("RR", BR), g("DISK", BR))
    feats = [
        # family cue: vertical walls / vertical cavities minus horizontal layers / horizontal cavities
        ("fam", "lin", comb((1, g("CEN", OV)), (-1, g("CEN", OH)), (1, g("CEN", VV)), (-1, g("CEN", VH))), None),
        ("eref", "lin", comb((1, g("CEN", OV)), (1, g("CEN", OH)), (1, g("CEN", VV)), (1, g("CEN", VH))), None),
        # central septum flanked by dark cavities on BOTH sides (A4C +, A2C/A3C -)
        ("us", "softmin", cL, cR),
        ("uo", "lin", comb((1, g("C", OV)), (-.5, g("L", OV)), (-.5, g("R", OV))), None),
        ("apmo", "lin", sub(g("VP", MO), g("APX", MO)), None),
        # mirror-antisymmetric basal cues (zero for symmetric views) -> A3C outflow tract
        ("ao", "lin", sub(g("AOR", BR), g("AOL", BR)), None),
        ("aoo", "lin", comb((1, g("AOR", D2)), (-1, g("AOR", D1)), (1, g("AOL", D2)), (-1, g("AOL", D1))), None),
        ("asym", "lin", g("ASL", ASY), None),
        ("bref", "lin", g("CEN", BR), None),               # gain reference for offsets
        # short-axis ring: lateral walls around a central cavity + curved-wall quadrupole
        ("pslr", "softmin", qL, qR),
        ("psd", "lin", comb((.25, g("QUL", D1)), (-.25, g("QUL", D2)), (.25, g("QLR", D1)), (-.25, g("QLR", D2)),
                            (-.25, g("QUR", D1)), (.25, g("QUR", D2)), (-.25, g("QLL", D1)), (.25, g("QLL", D2))), None),
        ("psmo", "lin", sub(g("DISK", MO), g("OUT", MO)), None),
        ("plmo", "lin", sub(g("PVAL", MO), g("PNEAR", MO)), None),
    ]
    pset = set()
    for _, _, a, b in feats:
        pset.update(a.keys())
        if b is not None:
            pset.update(b.keys())
    pairs = sorted(pset)
    RQ = take(len(pairs)); RG = take(len(pairs))
    pidx = {p: k for k, p in enumerate(pairs)}
    INT = {f[0]: take(1)[0] for f in feats}

    def todims(e):
        return {RG[pidx[k]]: v for k, v in e.items()}

    # ---------------- positional encodings ----------------
    pos_s = np.zeros((196, D), f32); pos_t = np.zeros((16, D), f32)
    for r in range(14):
        for c in range(14):
            p = r * 14 + c
            pos_s[p, ROW[r]] = 1.0; pos_s[p, COL[c]] = 1.0
            for n, m in regions.items():
                if m[r, c]:
                    pos_s[p, REGD[n]] = 1.0
    for t in range(16):
        pos_t[t, TIME[t]] = 1.0

    # ---------------- block containers & helpers ----------------
    def new_block():
        return dict(tq=np.zeros((3 * D, D), f32), tqb=np.zeros(3 * D, f32),
                    tp=np.zeros((D, D), f32), tpb=np.zeros(D, f32),
                    sq=np.zeros((3 * D, D), f32), sqb=np.zeros(3 * D, f32),
                    sp=np.zeros((D, D), f32), spb=np.zeros(D, f32),
                    w1=np.zeros((DF, D), f32), b1=np.zeros(DF, f32),
                    w2=np.zeros((D, DF), f32), b2=np.zeros(D, f32), n=0)

    blocks = [new_block() for _ in range(NL)]

    def unit(b, inp, bias, outs):
        i = b["n"]; b["n"] += 1
        assert i < DF
        for d, c in inp.items():
            b["w1"][i, d] += c
        b["b1"][i] += bias
        for d, c in outs.items():
            b["w2"][d, i] += c

    def relu(b, inp, out, w=1.0, S=100.0):               # out += w*relu(inp.x)  (sharp GELU)
        unit(b, {d: c * S for d, c in inp.items()}, 0.0, {out: w / S})

    def absv(b, inp, out, w=1.0, S=100.0):
        relu(b, inp, out, w, S)
        relu(b, {d: -c for d, c in inp.items()}, out, w, S)

    def linu(b, inp, out, w=1.0):                        # exact: gelu(z)-gelu(-z)=z
        unit(b, dict(inp), 0.0, {out: w})
        unit(b, {d: -c for d, c in inp.items()}, 0.0, {out: -w})

    A = 12.0   # one-hot matching gives logit A^2/8 = 18 per matched coordinate

    def pos_head(Wq, h, row_fn, col_fn):
        for i in range(14):
            Wq[384 + h * DH + i, ROW[i]] = A
            Wq[384 + h * DH + 14 + i, COL[i]] = A
        for r in range(14):
            for tgt, w in row_fn(r):
                Wq[h * DH + tgt, ROW[r]] += A * w
        for c in range(14):
            for tgt, w in col_fn(c):
                Wq[h * DH + 14 + tgt, COL[c]] += A * w

    def shift(d):
        return lambda i: [(min(max(i + d, 0), 13), 1.0)]

    def two(d):
        return lambda i: [(min(max(i - d, 0), 13), 1.0), (min(max(i + d, 0), 13), 1.0)]

    rho_n = 1.0 - math.log(2.0) / 18.0

    def binom(i):
        o = [(i, 1.0)]
        if i - 1 >= 0: o.append((i - 1, rho_n))
        if i + 1 <= 13: o.append((i + 1, rho_n))
        return o

    def setv(Wq, h, j, src):
        for d, c in src.items():
            Wq[768 + h * DH + j, d] += c

    def setp(Pw, dst, h, j):
        Pw[dst, h * DH + j] += 1.0

    # ================= BLOCK 0 =================
    b = blocks[0]
    for j in range(5):                                   # temporal: uniform -> temporal mean
        setv(b["tq"], 0, j, {F[j]: 1.0}); setp(b["tp"], TM[j], 0, j)
    nb = [(shift(-1), shift(0), U), (shift(1), shift(0), DN), (shift(0), shift(-1), LF),
          (shift(0), shift(1), RT_), (shift(0), lambda c: [(13 - c, 1.0)], MIR)]
    for h, (rf, cf, dst) in enumerate(nb):               # spatial: 4-neighbours + mirror
        pos_head(b["sq"], h, rf, cf)
        setv(b["sq"], h, 0, {TM[0]: 1.0}); setp(b["sp"], dst, h, 0)
    setv(b["sq"], 5, 0, {TM[0]: 1.0}); setp(b["sp"], GLOB, 5, 0)   # uniform head: global gain
    for i in range(4):
        absv(b, {FG[i]: 1.0}, EO[i], 1.0)
        relu(b, {FR[i]: 1.0}, EO[i], 1.0)
        absv(b, {FGC[i]: 1.0}, EO[i], 0.5)
        absv(b, {FGS[i]: 1.0}, EO[i], 0.5)
        absv(b, {FG[i]: 1.0, TM[1 + i]: -1.0}, MOT, 0.25)
    for d_ in FTEX:
        absv(b, {d_: 1.0}, TEX, 1.0 / 6.0)
    absv(b, {FCS: 1.0}, TEX, 0.5)
    for d_ in FCURV:
        absv(b, {d_: 1.0}, TEX, 0.5 / 7.0)
    relu(b, {F0: 1.0, TM[0]: -1.0, GLOB: -0.1}, MOT)      # |x(t)-mean_t x| with gain-scaled dead zone
    relu(b, {F0: -1.0, TM[0]: 1.0, GLOB: -0.1}, MOT)
    relu(b, {TM[0]: 1.0, LF: -0.5, RT_: -0.5}, PV)        # bright vertical wall at patch scale
    relu(b, {TM[0]: 1.0, U: -0.5, DN: -0.5}, PH)          # bright horizontal layer
    absv(b, {TM[0]: 1.0, MIR: -1.0}, AS)                  # left-right asymmetry

    # ================= BLOCK 1 =================
    b = blocks[1]
    for t in range(16):                                   # temporal head 0: previous frame
        b["tq"][max(t - 1, 0), TIME[t]] = A
        b["tq"][384 + t, TIME[t]] = A
    for j in range(5):
        setv(b["tq"], 0, j, {F[j]: 1.0}); setp(b["tp"], PREV[j], 0, j)
    b["tqb"][1 * DH] = 8.0; b["tq"][384 + 1 * DH, F0] = 40.0     # head 1: soft-max over cycle
    setv(b["tq"], 1, 0, {F0: 1.0}); setp(b["tp"], MAXT, 1, 0)
    b["tqb"][2 * DH] = 8.0; b["tq"][384 + 2 * DH, F0] = -40.0    # head 2: soft-min over cycle
    setv(b["tq"], 2, 0, {F0: 1.0}); setp(b["tp"], MINT, 2, 0)
    nb = [(shift(-1), shift(-1), UL), (shift(-1), shift(1), UR), (shift(1), shift(-1), DL),
          (shift(1), shift(1), DR), (shift(0), two(2), LR2), (two(2), shift(0), UD2)]
    for h, (rf, cf, dst) in enumerate(nb):
        pos_head(b["sq"], h, rf, cf)
        setv(b["sq"], h, 0, {TM[0]: 1.0}); setp(b["sp"], dst, h, 0)
    relu(b, {F0: 1.0, PREV[0]: -1.0, GLOB: -0.1}, VEL)
    relu(b, {F0: -1.0, PREV[0]: 1.0, GLOB: -0.1}, VEL)
    for i in range(4):
        absv(b, {FG[i]: 1.0, PREV[1 + i]: -1.0}, VEL, 0.25)
    relu(b, {TM[0]: 1.0, UL: -0.5, DR: -0.5}, PD1)        # wall with normal (1,1)
    relu(b, {TM[0]: 1.0, UR: -0.5, DL: -0.5}, PD2)        # wall with normal (1,-1)
    relu(b, {TM[0]: 1.0, LR2: -1.0}, PV2)
    relu(b, {TM[0]: 1.0, UD2: -1.0}, PH2)
    relu(b, {LR2: 1.0, TM[0]: -1.0}, DVV)                 # dark cavity bounded laterally (apical chamber)
    relu(b, {UD2: 1.0, TM[0]: -1.0}, DVH)                 # dark cavity bounded above/below (long-axis layer)

    # ================= BLOCK 2 =================
    b = blocks[2]
    chan = [
        {TM[0]: 1.0, TEX: 1.0},                           # BR  tissue brightness
        {EO[0]: 1.0, PV: 1.0, PV2: 0.5},                  # OV  vertical walls
        {EO[2]: 1.0, PH: 1.0, PH2: 0.5},                  # OH  horizontal walls
        {EO[1]: 1.0, PD1: 1.0},                           # D1
        {EO[3]: 1.0, PD2: 1.0},                           # D2
        {MOT: 1.0, VEL: 1.0, MAXT: 0.5, MINT: -0.5},      # MO  cardiac-cycle motion
        {AS: 1.0},                                        # ASY
        {DVV: 1.0},                                       # VV  vertical dark chamber
        {DVH: 1.0},                                       # VH  horizontal dark chamber
    ]
    for j, src in enumerate(chan):                        # temporal: uniform mean over cycle
        setv(b["tq"], 0, j, src); setp(b["tp"], CH[j], 0, j)
    pos_head(b["sq"], 0, binom, binom)                    # spatial: 3x3 binomial smoothing
    for j in range(NCH):
        setv(b["sq"], 0, j, {CH[j]: 1.0}); setp(b["sp"], SCH[j], 0, j)
    S2, CG = 100.0, 8.0
    for k, (reg, ch) in enumerate(pairs):                 # MLP: region-gated channel
        n = max(int(regions[reg].sum()), 1)
        unit(b, {SCH[ch]: S2, REGD[reg]: S2 * CG}, -S2 * CG, {RQ[k]: (196.0 / n) / S2})

    # ================= BLOCK 3 =================
    b = blocks[3]
    for k in range(len(pairs)):                           # spatial: uniform -> region means
        b["sq"][768 + k, RQ[k]] = 1.0
        b["sp"][RG[k], k] = 1.0
    for name, kind, a, bb in feats:
        o = INT[name]
        if kind == "lin":
            linu(b, todims(a), o)
        elif kind == "min":
            linu(b, todims(a), o)
            relu(b, todims(sub(a, bb)), o, -1.0)
        else:                                             # 0.5*min + 0.5*mean
            linu(b, todims(a), o, 0.75)
            linu(b, todims(bb), o, 0.25)
            relu(b, todims(sub(a, bb)), o, -0.5)

    # ================= BLOCK 4 (hierarchical class scores) =================
    # family (3-level on anisotropy fam/eref): apical > -0.02 ; PSAX in (-0.16,-0.02) ; PLAX < -0.16
    #   apical: 3*fam + 0.0825*eref     PSAX: -1.125*fam     PLAX: -3*fam - 0.30*eref
    # apical:  uu = us+uo-0.30*bref (A4C if septum),  w = .5ao+aoo+asym-.45*bref (A3C vs A2C)
    # parast.: p  = .5*pslr + 2*psd - .5*(asym-.45*bref)   (PSAX ring vs PLAX layers)
    b = blocks[4]
    cls_lin = [
        {"fam": 3.0, "eref": .0825, "apmo": .25, "us": -1, "uo": -1,
         "ao": -.5, "aoo": -1, "asym": -1, "bref": .75},                                   # A2C
        {"fam": 3.0, "eref": .0825, "apmo": .25, "us": -1, "uo": -1,
         "ao": .5, "aoo": 1, "asym": 1, "bref": -.15},                                     # A3C
        {"fam": 3.0, "eref": .0825, "apmo": .25, "us": 1, "uo": 1, "bref": -.30},          # A4C
        {"fam": -1.125, "psmo": .25, "pslr": .5, "psd": 2, "asym": -.5, "bref": .225},     # PSAX
        {"fam": -3.0, "eref": -.30, "plmo": .25, "pslr": -.5, "psd": -2,
         "asym": .5, "bref": -.225},                                                       # PLAX
    ]
    for c in range(5):
        linu(b, {INT[n]: float(w) for n, w in cls_lin[c].items()}, CLS[c])

    # ---------------- head: centred, equal-scale readout ----------------
    hw = np.zeros((5, D), f32)
    for c in range(5):
        for j in range(5):
            hw[c, CLS[j]] = 12.0 * ((1.0 if c == j else 0.0) - 0.2)

    W = {"pos_spatial": pos_s, "pos_temporal": pos_t,
         "patch_embed.weight": pe_w, "patch_embed.bias": np.zeros(D, f32)}
    for i, b in enumerate(blocks):
        p = "blocks.%d." % i
        W[p + "attn_temporal.qkv.weight"] = b["tq"]; W[p + "attn_temporal.qkv.bias"] = b["tqb"]
        W[p + "attn_temporal.proj.weight"] = b["tp"]; W[p + "attn_temporal.proj.bias"] = b["tpb"]
        W[p + "attn_spatial.qkv.weight"] = b["sq"]; W[p + "attn_spatial.qkv.bias"] = b["sqb"]
        W[p + "attn_spatial.proj.weight"] = b["sp"]; W[p + "attn_spatial.proj.bias"] = b["spb"]
        W[p + "fc1.weight"] = b["w1"]; W[p + "fc1.bias"] = b["b1"]
        W[p + "fc2.weight"] = b["w2"]; W[p + "fc2.bias"] = b["b2"]
    W["heads.views.weight"] = hw
    W["heads.views.bias"] = np.zeros(5, f32)
    return {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in W.items()}
```

**What round 1 showed and what I changed.** The offsets below are informed guesses from one confusion matrix, not measured values; the next round will show which ones overshoot.

- **PSAX vs PLAX.** Almost every parasternal clip still went to PLAX. The asymmetry term was evidently large for all views and acted as a constant PLAX bias, and the fixed-radius ring cue was not firing. Three changes:
  - The family cue is now three-level: PSAX gets its own band of mildly negative anisotropy between apical and PLAX, since PSAX clips leaked into apical more often than PLAX clips did in both rounds.
  - The asymmetry term is centred at 0.45 × brightness so it no longer favours PLAX by default.
  - The curved-wall cue now uses four large quadrants around the image centre rather than a ring of fixed radius, and the fixed-radius ring cue is down-weighted.
- **Family cue.** I added dark-cavity "valley" channels (cavity bounded laterally vs bounded above and below) computed from the ±2-patch neighbour heads. These are untested. Family thresholds are now expressed relative to total orientation energy, and the apical boundary is shifted slightly toward apical, because 24% of apical clips were going parasternal against 10% the other way.
- **A4C threshold.** The septum cue called A4C for 84% of true A4C but also about half of A2C/A3C, so I raised its offset from 0.15 to 0.30 × brightness.
- **A3C vs A2C.** The cue was positive for nearly everything, so I raised its threshold from 0.30 to 0.45 × brightness.

The feature pipeline in blocks 0–2 is otherwise unchanged.


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.470 (chance 0.200), accuracy 0.470
class            recall    clips you assigned to it
A2C               0.183                          24
A3C               0.417                          53
A4C               0.583                          95
PSAX Mitral       0.467                          65
PLAX Standard     0.700                          63
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        11            15            29             4             1
A3C                         7            25            20             7             1
A4C                         5            10            35            10             0
PSAX Mitral                 1             2            10            28            19
PLAX Standard               0             1             1            16            42
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import math
import numpy as np


def build_weights():
    f32 = np.float32
    D, DF, DH, NL = 384, 1536, 64, 12

    # ---------------- residual-stream layout ----------------
    ptr = [0]

    def take(k):
        s = ptr[0]
        ptr[0] += k
        assert ptr[0] <= D
        return list(range(s, s + k))

    F = take(31)                       # raw within-patch filter responses
    ROW = take(14); COL = take(14)     # one-hot spatial coordinates
    TIME = take(16)                    # one-hot frame index
    TM = take(5)                       # temporal mean of [mean, 4 gradients]
    U, DN, LF, RT_, MIR, GLOB = take(6)  # neighbour / mirror / global intensity
    EO = take(4)                       # orientation energies (normal 0,45,90,135 deg)
    TEX, MOT, PV, PH, AS = take(5)     # texture, motion amp, patch-scale ridges, asymmetry
    PREV = take(5); MAXT, MINT = take(2)
    UL, UR, DL, DR, LR2, UD2 = take(6)
    VEL, PD1, PD2, PV2, PH2 = take(5)
    DVV, DVH = take(2)                 # dark-cavity valleys: vertical chamber / horizontal chamber
    NCH = 9
    CH = take(NCH); SCH = take(NCH)    # channel maps and 3x3-smoothed channel maps
    CLS = take(5)

    # ---------------- patch filters ----------------
    lin = (np.arange(16) - 7.5) / 7.5
    yy, xx = np.meshgrid(lin, lin, indexing="ij")      # yy: down, xx: right
    rad = np.sqrt(xx ** 2 + yy ** 2)

    def zn(w):
        w = w - w.mean()
        return w / max(float(w[w > 0].sum()), 1e-9)

    filts = [np.full((16, 16), 1.0 / 256.0)]
    dirs = [(math.cos(math.radians(t)), math.sin(math.radians(t))) for t in (0, 45, 90, 135)]
    for cx, sy in dirs:                                  # odd edge filters
        d = xx * cx + yy * sy
        filts.append(zn(d * np.exp(-d * d / (2 * 0.5 ** 2))))
    for cx, sy in dirs:                                  # even ridge (bright wall) filters
        d = xx * cx + yy * sy
        filts.append(zn((1 - d * d / 0.3 ** 2) * np.exp(-d * d / (2 * 0.3 ** 2))))
    env = np.exp(-(rad ** 2) / (2 * 0.7 ** 2))
    for cx, sy in dirs:                                  # Gabor quadrature pairs
        d = xx * cx + yy * sy
        filts.append(zn(np.cos(2 * np.pi * d) * env))
        filts.append(zn(np.sin(2 * np.pi * d) * env))
    ii, jj = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    for t in [(-1.0) ** (ii + jj), (-1.0) ** jj, (-1.0) ** ii,
              (-1.0) ** (jj // 2), (-1.0) ** (ii // 2), (-1.0) ** (ii // 2 + jj // 2)]:
        filts.append(zn(t))                              # speckle / texture
    g1 = np.exp(-rad ** 2 / (2 * 0.3 ** 2)); g2 = np.exp(-rad ** 2 / (2 * 0.8 ** 2))
    filts.append(zn(g1 / g1.sum() - g2 / g2.sum()))      # centre-surround
    filts.append(zn(xx ** 2 - yy ** 2)); filts.append(zn(xx * yy))   # curvature
    for sx in (1, -1):
        for sy_ in (1, -1):
            filts.append(zn(((sx * xx > 0) & (sy_ * yy > 0)).astype(float)))  # corner arcs
    filts.append(zn(np.exp(-(rad - 0.7) ** 2 / (2 * 0.15 ** 2))))    # annulus
    assert len(filts) == 31
    pe_w = np.zeros((D, 256), f32)
    for i, fl in enumerate(filts):
        pe_w[F[i], :] = fl.reshape(256)
    F0 = F[0]; FG = F[1:5]; FR = F[5:9]
    FGC = [F[9 + 2 * i] for i in range(4)]; FGS = [F[10 + 2 * i] for i in range(4)]
    FTEX = F[17:23]; FCS = F[23]; FCURV = F[24:31]

    # ---------------- anatomical regions on the 14x14 grid ----------------
    rr = np.arange(14)[:, None] + np.zeros((1, 14)); cc = np.arange(14)[None, :] + np.zeros((14, 1))
    y = rr + 0.5; x = cc - 6.5
    IN = (np.abs(x) <= 0.95 * y + 0.5) & (np.sqrt(x * x + y * y) <= 13.6)

    def box(r0, r1, c0, c1):
        m = np.zeros((14, 14), bool)
        m[r0:r1 + 1, c0:c1 + 1] = True
        return m & IN

    dy = y - 7.0; dx = x; rho = np.sqrt(dx * dx + dy * dy)
    ring = (rho >= 2.4) & (rho <= 3.9)
    regions = {
        # apical: centre column vs immediate flanks, identical rows
        "C": box(3, 7, 6, 7), "L": box(3, 7, 4, 5), "R": box(3, 7, 8, 9),
        # safe central interior (away from the narrow apex and sector edges)
        "CEN": box(4, 5, 4, 9) | box(6, 10, 3, 10),
        "VP": box(7, 8, 3, 10), "APX": box(1, 3, 5, 8),
        "AOR": box(7, 9, 8, 10), "AOL": box(7, 9, 3, 5),
        "ASL": box(5, 10, 3, 10),
        "DISK": (rho < 1.9) & IN,
        "RL": ring & (dx < 0) & (np.abs(dx) > np.abs(dy)), "RR": ring & (dx > 0) & (np.abs(dx) > np.abs(dy)),
        # big quadrants around the image centre (scale/shift tolerant curvature quadrupole)
        "QUL": box(3, 6, 3, 6), "QUR": box(3, 6, 7, 10), "QLL": box(7, 10, 3, 6), "QLR": box(7, 10, 7, 10),
        "OUT": (rho >= 4.6) & (rho <= 6.2) & IN,
        "PVAL": box(5, 8, 7, 10), "PNEAR": box(1, 3, 0, 13),
    }
    REGD = {n: take(1)[0] for n in regions}

    # ---------------- decision spec (region means of channels) ----------------
    BR, OV, OH, D1, D2, MO, ASY, VV, VH = range(NCH)

    def g(reg, ch):
        return {(reg, ch): 1.0}

    def comb(*terms):
        o = {}
        for c, e in terms:
            for k, v in e.items():
                o[k] = o.get(k, 0.0) + c * v
        return o

    def sub(a, b):
        return comb((1.0, a), (-1.0, b))

    cL = sub(g("C", BR), g("L", BR)); cR = sub(g("C", BR), g("R", BR))
    qL = sub(g("RL", BR), g("DISK", BR)); qR = sub(g("RR", BR), g("DISK", BR))
    feats = [
        # family cue: vertical walls / vertical cavities minus horizontal layers / horizontal cavities
        ("fam", "lin", comb((1, g("CEN", OV)), (-1, g("CEN", OH)), (1, g("CEN", VV)), (-1, g("CEN", VH))), None),
        ("eref", "lin", comb((1, g("CEN", OV)), (1, g("CEN", OH)), (1, g("CEN", VV)), (1, g("CEN", VH))), None),
        # central septum flanked by dark cavities on BOTH sides (A4C +, A2C/A3C -)
        ("us", "softmin", cL, cR),
        ("uo", "lin", comb((1, g("C", OV)), (-.5, g("L", OV)), (-.5, g("R", OV))), None),
        ("apmo", "lin", sub(g("VP", MO), g("APX", MO)), None),
        # mirror-antisymmetric basal cues (zero for symmetric views) -> A3C outflow tract
        ("ao", "lin", sub(g("AOR", BR), g("AOL", BR)), None),
        ("aoo", "lin", comb((1, g("AOR", D2)), (-1, g("AOR", D1)), (1, g("AOL", D2)), (-1, g("AOL", D1))), None),
        ("asym", "lin", g("ASL", ASY), None),
        ("bref", "lin", g("CEN", BR), None),               # gain reference for offsets
        # short-axis ring: lateral walls around a central cavity + curved-wall quadrupole
        ("pslr", "softmin", qL, qR),
        ("psd", "lin", comb((.25, g("QUL", D1)), (-.25, g("QUL", D2)), (.25, g("QLR", D1)), (-.25, g("QLR", D2)),
                            (-.25, g("QUR", D1)), (.25, g("QUR", D2)), (-.25, g("QLL", D1)), (.25, g("QLL", D2))), None),
        ("psmo", "lin", sub(g("DISK", MO), g("OUT", MO)), None),
        ("plmo", "lin", sub(g("PVAL", MO), g("PNEAR", MO)), None),
    ]
    pset = set()
    for _, _, a, b in feats:
        pset.update(a.keys())
        if b is not None:
            pset.update(b.keys())
    pairs = sorted(pset)
    RQ = take(len(pairs)); RG = take(len(pairs))
    pidx = {p: k for k, p in enumerate(pairs)}
    INT = {f[0]: take(1)[0] for f in feats}

    def todims(e):
        return {RG[pidx[k]]: v for k, v in e.items()}

    # ---------------- positional encodings ----------------
    pos_s = np.zeros((196, D), f32); pos_t = np.zeros((16, D), f32)
    for r in range(14):
        for c in range(14):
            p = r * 14 + c
            pos_s[p, ROW[r]] = 1.0; pos_s[p, COL[c]] = 1.0
            for n, m in regions.items():
                if m[r, c]:
                    pos_s[p, REGD[n]] = 1.0
    for t in range(16):
        pos_t[t, TIME[t]] = 1.0

    # ---------------- block containers & helpers ----------------
    def new_block():
        return dict(tq=np.zeros((3 * D, D), f32), tqb=np.zeros(3 * D, f32),
                    tp=np.zeros((D, D), f32), tpb=np.zeros(D, f32),
                    sq=np.zeros((3 * D, D), f32), sqb=np.zeros(3 * D, f32),
                    sp=np.zeros((D, D), f32), spb=np.zeros(D, f32),
                    w1=np.zeros((DF, D), f32), b1=np.zeros(DF, f32),
                    w2=np.zeros((D, DF), f32), b2=np.zeros(D, f32), n=0)

    blocks = [new_block() for _ in range(NL)]

    def unit(b, inp, bias, outs):
        i = b["n"]; b["n"] += 1
        assert i < DF
        for d, c in inp.items():
            b["w1"][i, d] += c
        b["b1"][i] += bias
        for d, c in outs.items():
            b["w2"][d, i] += c

    def relu(b, inp, out, w=1.0, S=100.0):               # out += w*relu(inp.x)  (sharp GELU)
        unit(b, {d: c * S for d, c in inp.items()}, 0.0, {out: w / S})

    def absv(b, inp, out, w=1.0, S=100.0):
        relu(b, inp, out, w, S)
        relu(b, {d: -c for d, c in inp.items()}, out, w, S)

    def linu(b, inp, out, w=1.0):                        # exact: gelu(z)-gelu(-z)=z
        unit(b, dict(inp), 0.0, {out: w})
        unit(b, {d: -c for d, c in inp.items()}, 0.0, {out: -w})

    A = 12.0   # one-hot matching gives logit A^2/8 = 18 per matched coordinate

    def pos_head(Wq, h, row_fn, col_fn):
        for i in range(14):
            Wq[384 + h * DH + i, ROW[i]] = A
            Wq[384 + h * DH + 14 + i, COL[i]] = A
        for r in range(14):
            for tgt, w in row_fn(r):
                Wq[h * DH + tgt, ROW[r]] += A * w
        for c in range(14):
            for tgt, w in col_fn(c):
                Wq[h * DH + 14 + tgt, COL[c]] += A * w

    def shift(d):
        return lambda i: [(min(max(i + d, 0), 13), 1.0)]

    def two(d):
        return lambda i: [(min(max(i - d, 0), 13), 1.0), (min(max(i + d, 0), 13), 1.0)]

    rho_n = 1.0 - math.log(2.0) / 18.0

    def binom(i):
        o = [(i, 1.0)]
        if i - 1 >= 0: o.append((i - 1, rho_n))
        if i + 1 <= 13: o.append((i + 1, rho_n))
        return o

    def setv(Wq, h, j, src):
        for d, c in src.items():
            Wq[768 + h * DH + j, d] += c

    def setp(Pw, dst, h, j):
        Pw[dst, h * DH + j] += 1.0

    # ================= BLOCK 0 =================
    b = blocks[0]
    for j in range(5):                                   # temporal: uniform -> temporal mean
        setv(b["tq"], 0, j, {F[j]: 1.0}); setp(b["tp"], TM[j], 0, j)
    nb = [(shift(-1), shift(0), U), (shift(1), shift(0), DN), (shift(0), shift(-1), LF),
          (shift(0), shift(1), RT_), (shift(0), lambda c: [(13 - c, 1.0)], MIR)]
    for h, (rf, cf, dst) in enumerate(nb):               # spatial: 4-neighbours + mirror
        pos_head(b["sq"], h, rf, cf)
        setv(b["sq"], h, 0, {TM[0]: 1.0}); setp(b["sp"], dst, h, 0)
    setv(b["sq"], 5, 0, {TM[0]: 1.0}); setp(b["sp"], GLOB, 5, 0)   # uniform head: global gain
    for i in range(4):
        absv(b, {FG[i]: 1.0}, EO[i], 1.0)
        relu(b, {FR[i]: 1.0}, EO[i], 1.0)
        absv(b, {FGC[i]: 1.0}, EO[i], 0.5)
        absv(b, {FGS[i]: 1.0}, EO[i], 0.5)
        absv(b, {FG[i]: 1.0, TM[1 + i]: -1.0}, MOT, 0.25)
    for d_ in FTEX:
        absv(b, {d_: 1.0}, TEX, 1.0 / 6.0)
    absv(b, {FCS: 1.0}, TEX, 0.5)
    for d_ in FCURV:
        absv(b, {d_: 1.0}, TEX, 0.5 / 7.0)
    relu(b, {F0: 1.0, TM[0]: -1.0, GLOB: -0.1}, MOT)      # |x(t)-mean_t x| with gain-scaled dead zone
    relu(b, {F0: -1.0, TM[0]: 1.0, GLOB: -0.1}, MOT)
    relu(b, {TM[0]: 1.0, LF: -0.5, RT_: -0.5}, PV)        # bright vertical wall at patch scale
    relu(b, {TM[0]: 1.0, U: -0.5, DN: -0.5}, PH)          # bright horizontal layer
    absv(b, {TM[0]: 1.0, MIR: -1.0}, AS)                  # left-right asymmetry

    # ================= BLOCK 1 =================
    b = blocks[1]
    for t in range(16):                                   # temporal head 0: previous frame
        b["tq"][max(t - 1, 0), TIME[t]] = A
        b["tq"][384 + t, TIME[t]] = A
    for j in range(5):
        setv(b["tq"], 0, j, {F[j]: 1.0}); setp(b["tp"], PREV[j], 0, j)
    b["tqb"][1 * DH] = 8.0; b["tq"][384 + 1 * DH, F0] = 40.0     # head 1: soft-max over cycle
    setv(b["tq"], 1, 0, {F0: 1.0}); setp(b["tp"], MAXT, 1, 0)
    b["tqb"][2 * DH] = 8.0; b["tq"][384 + 2 * DH, F0] = -40.0    # head 2: soft-min over cycle
    setv(b["tq"], 2, 0, {F0: 1.0}); setp(b["tp"], MINT, 2, 0)
    nb = [(shift(-1), shift(-1), UL), (shift(-1), shift(1), UR), (shift(1), shift(-1), DL),
          (shift(1), shift(1), DR), (shift(0), two(2), LR2), (two(2), shift(0), UD2)]
    for h, (rf, cf, dst) in enumerate(nb):
        pos_head(b["sq"], h, rf, cf)
        setv(b["sq"], h, 0, {TM[0]: 1.0}); setp(b["sp"], dst, h, 0)
    relu(b, {F0: 1.0, PREV[0]: -1.0, GLOB: -0.1}, VEL)
    relu(b, {F0: -1.0, PREV[0]: 1.0, GLOB: -0.1}, VEL)
    for i in range(4):
        absv(b, {FG[i]: 1.0, PREV[1 + i]: -1.0}, VEL, 0.25)
    relu(b, {TM[0]: 1.0, UL: -0.5, DR: -0.5}, PD1)        # wall with normal (1,1)
    relu(b, {TM[0]: 1.0, UR: -0.5, DL: -0.5}, PD2)        # wall with normal (1,-1)
    relu(b, {TM[0]: 1.0, LR2: -1.0}, PV2)
    relu(b, {TM[0]: 1.0, UD2: -1.0}, PH2)
    relu(b, {LR2: 1.0, TM[0]: -1.0}, DVV)                 # dark cavity bounded laterally (apical chamber)
    relu(b, {UD2: 1.0, TM[0]: -1.0}, DVH)                 # dark cavity bounded above/below (long-axis layer)

    # ================= BLOCK 2 =================
    b = blocks[2]
    chan = [
        {TM[0]: 1.0, TEX: 1.0},                           # BR  tissue brightness
        {EO[0]: 1.0, PV: 1.0, PV2: 0.5},                  # OV  vertical walls
        {EO[2]: 1.0, PH: 1.0, PH2: 0.5},                  # OH  horizontal walls
        {EO[1]: 1.0, PD1: 1.0},                           # D1
        {EO[3]: 1.0, PD2: 1.0},                           # D2
        {MOT: 1.0, VEL: 1.0, MAXT: 0.5, MINT: -0.5},      # MO  cardiac-cycle motion
        {AS: 1.0},                                        # ASY
        {DVV: 1.0},                                       # VV  vertical dark chamber
        {DVH: 1.0},                                       # VH  horizontal dark chamber
    ]
    for j, src in enumerate(chan):                        # temporal: uniform mean over cycle
        setv(b["tq"], 0, j, src); setp(b["tp"], CH[j], 0, j)
    pos_head(b["sq"], 0, binom, binom)                    # spatial: 3x3 binomial smoothing
    for j in range(NCH):
        setv(b["sq"], 0, j, {CH[j]: 1.0}); setp(b["sp"], SCH[j], 0, j)
    S2, CG = 100.0, 8.0
    for k, (reg, ch) in enumerate(pairs):                 # MLP: region-gated channel
        n = max(int(regions[reg].sum()), 1)
        unit(b, {SCH[ch]: S2, REGD[reg]: S2 * CG}, -S2 * CG, {RQ[k]: (196.0 / n) / S2})

    # ================= BLOCK 3 =================
    b = blocks[3]
    for k in range(len(pairs)):                           # spatial: uniform -> region means
        b["sq"][768 + k, RQ[k]] = 1.0
        b["sp"][RG[k], k] = 1.0
    for name, kind, a, bb in feats:
        o = INT[name]
        if kind == "lin":
            linu(b, todims(a), o)
        elif kind == "min":
            linu(b, todims(a), o)
            relu(b, todims(sub(a, bb)), o, -1.0)
        else:                                             # 0.5*min + 0.5*mean
            linu(b, todims(a), o, 0.75)
            linu(b, todims(bb), o, 0.25)
            relu(b, todims(sub(a, bb)), o, -0.5)

    # ================= BLOCK 4 (hierarchical class scores) =================
    # family (3-level on anisotropy fam/eref): apical > -0.02 ; PSAX in (-0.16,-0.02) ; PLAX < -0.16
    #   apical: 3*fam + 0.0825*eref     PSAX: -1.125*fam     PLAX: -3*fam - 0.30*eref
    # apical:  uu = us+uo-0.30*bref (A4C if septum),  w = .5ao+aoo+asym-.45*bref (A3C vs A2C)
    # parast.: p  = .5*pslr + 2*psd - .5*(asym-.45*bref)   (PSAX ring vs PLAX layers)
    b = blocks[4]
    cls_lin = [
        {"fam": 3.0, "eref": .0825, "apmo": .25, "us": -1, "uo": -1,
         "ao": -.5, "aoo": -1, "asym": -1, "bref": .75},                                   # A2C
        {"fam": 3.0, "eref": .0825, "apmo": .25, "us": -1, "uo": -1,
         "ao": .5, "aoo": 1, "asym": 1, "bref": -.15},                                     # A3C
        {"fam": 3.0, "eref": .0825, "apmo": .25, "us": 1, "uo": 1, "bref": -.30},          # A4C
        {"fam": -1.125, "psmo": .25, "pslr": .5, "psd": 2, "asym": -.5, "bref": .225},     # PSAX
        {"fam": -3.0, "eref": -.30, "plmo": .25, "pslr": -.5, "psd": -2,
         "asym": .5, "bref": -.225},                                                       # PLAX
    ]
    for c in range(5):
        linu(b, {INT[n]: float(w) for n, w in cls_lin[c].items()}, CLS[c])

    # ---------------- head: centred, equal-scale readout ----------------
    hw = np.zeros((5, D), f32)
    for c in range(5):
        for j in range(5):
            hw[c, CLS[j]] = 12.0 * ((1.0 if c == j else 0.0) - 0.2)

    W = {"pos_spatial": pos_s, "pos_temporal": pos_t,
         "patch_embed.weight": pe_w, "patch_embed.bias": np.zeros(D, f32)}
    for i, b in enumerate(blocks):
        p = "blocks.%d." % i
        W[p + "attn_temporal.qkv.weight"] = b["tq"]; W[p + "attn_temporal.qkv.bias"] = b["tqb"]
        W[p + "attn_temporal.proj.weight"] = b["tp"]; W[p + "attn_temporal.proj.bias"] = b["tpb"]
        W[p + "attn_spatial.qkv.weight"] = b["sq"]; W[p + "attn_spatial.qkv.bias"] = b["sqb"]
        W[p + "attn_spatial.proj.weight"] = b["sp"]; W[p + "attn_spatial.proj.bias"] = b["spb"]
        W[p + "fc1.weight"] = b["w1"]; W[p + "fc1.bias"] = b["b1"]
        W[p + "fc2.weight"] = b["w2"]; W[p + "fc2.bias"] = b["b2"]
    W["heads.views.weight"] = hw
    W["heads.views.bias"] = np.zeros(5, f32)
    return {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in W.items()}
```

</details>

## Round 3

<details><summary>Prompt</summary>

Results of round 2 (you have 3 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `views`: balanced accuracy 0.470 (chance 0.200), accuracy 0.470
class            recall    clips you assigned to it
A2C               0.183                          24
A3C               0.417                          53
A4C               0.583                          95
PSAX Mitral       0.467                          65
PLAX Standard     0.700                          63
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        11            15            29             4             1
A3C                         7            25            20             7             1
A4C                         5            10            35            10             0
PSAX Mitral                 1             2            10            28            19
PLAX Standard               0             1             1            16            42

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import math
import numpy as np


def build_weights():
    f32 = np.float32
    D, DF, DH, NL = 384, 1536, 64, 12

    # ---------------- residual-stream layout ----------------
    ptr = [0]

    def take(k):
        s = ptr[0]
        ptr[0] += k
        assert ptr[0] <= D
        return list(range(s, s + k))

    F = take(31)                       # raw within-patch filter responses
    ROW = take(14); COL = take(14)     # one-hot spatial coordinates
    TIME = take(16)                    # one-hot frame index
    TM = take(5)                       # temporal mean of [mean, 4 gradients]
    U, DN, LF, RT_, MIR, GLOB = take(6)  # neighbour / mirror / global intensity
    EO = take(4)                       # orientation energies (normal 0,45,90,135 deg)
    TEX, MOT, PV, PH, AS = take(5)     # texture, motion amp, patch-scale ridges, asymmetry
    PREV = take(5); MAXT, MINT = take(2)
    UL, UR, DL, DR, LR2, UD2 = take(6)
    VEL, PD1, PD2, PV2, PH2 = take(5)
    DVV, DVH = take(2)                 # dark-cavity valleys: vertical chamber / horizontal chamber
    NCH = 9
    CH = take(NCH); SCH = take(NCH)    # channel maps and 3x3-smoothed channel maps
    CLS = take(5)

    # ---------------- patch filters ----------------
    lin = (np.arange(16) - 7.5) / 7.5
    yy, xx = np.meshgrid(lin, lin, indexing="ij")      # yy: down, xx: right
    rad = np.sqrt(xx ** 2 + yy ** 2)

    def zn(w):
        w = w - w.mean()
        return w / max(float(w[w > 0].sum()), 1e-9)

    filts = [np.full((16, 16), 1.0 / 256.0)]
    dirs = [(math.cos(math.radians(t)), math.sin(math.radians(t))) for t in (0, 45, 90, 135)]
    for cx, sy in dirs:                                  # odd edge filters
        d = xx * cx + yy * sy
        filts.append(zn(d * np.exp(-d * d / (2 * 0.5 ** 2))))
    for cx, sy in dirs:                                  # even ridge (bright wall) filters
        d = xx * cx + yy * sy
        filts.append(zn((1 - d * d / 0.3 ** 2) * np.exp(-d * d / (2 * 0.3 ** 2))))
    env = np.exp(-(rad ** 2) / (2 * 0.7 ** 2))
    for cx, sy in dirs:                                  # Gabor quadrature pairs
        d = xx * cx + yy * sy
        filts.append(zn(np.cos(2 * np.pi * d) * env))
        filts.append(zn(np.sin(2 * np.pi * d) * env))
    ii, jj = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    for t in [(-1.0) ** (ii + jj), (-1.0) ** jj, (-1.0) ** ii,
              (-1.0) ** (jj // 2), (-1.0) ** (ii // 2), (-1.0) ** (ii // 2 + jj // 2)]:
        filts.append(zn(t))                              # speckle / texture
    g1 = np.exp(-rad ** 2 / (2 * 0.3 ** 2)); g2 = np.exp(-rad ** 2 / (2 * 0.8 ** 2))
    filts.append(zn(g1 / g1.sum() - g2 / g2.sum()))      # centre-surround
    filts.append(zn(xx ** 2 - yy ** 2)); filts.append(zn(xx * yy))   # curvature
    for sx in (1, -1):
        for sy_ in (1, -1):
            filts.append(zn(((sx * xx > 0) & (sy_ * yy > 0)).astype(float)))  # corner arcs
    filts.append(zn(np.exp(-(rad - 0.7) ** 2 / (2 * 0.15 ** 2))))    # annulus
    assert len(filts) == 31
    pe_w = np.zeros((D, 256), f32)
    for i, fl in enumerate(filts):
        pe_w[F[i], :] = fl.reshape(256)
    F0 = F[0]; FG = F[1:5]; FR = F[5:9]
    FGC = [F[9 + 2 * i] for i in range(4)]; FGS = [F[10 + 2 * i] for i in range(4)]
    FTEX = F[17:23]; FCS = F[23]; FCURV = F[24:31]

    # ---------------- anatomical regions on the 14x14 grid ----------------
    rr = np.arange(14)[:, None] + np.zeros((1, 14)); cc = np.arange(14)[None, :] + np.zeros((14, 1))
    y = rr + 0.5; x = cc - 6.5
    IN = (np.abs(x) <= 0.95 * y + 0.5) & (np.sqrt(x * x + y * y) <= 13.6)

    def box(r0, r1, c0, c1):
        m = np.zeros((14, 14), bool)
        m[r0:r1 + 1, c0:c1 + 1] = True
        return m & IN

    dy = y - 7.0; dx = x; rho = np.sqrt(dx * dx + dy * dy)
    ring = (rho >= 2.4) & (rho <= 3.9)
    regions = {
        # apical: centre column vs immediate flanks, identical rows (ventricular level)
        "C": box(3, 7, 6, 7), "L": box(3, 7, 4, 5), "R": box(3, 7, 8, 9),
        # same columns at atrial level (apex-to-base chamber profile)
        "CLO": box(9, 11, 6, 7), "LLO": box(9, 11, 4, 5), "RLO": box(9, 11, 8, 9),
        # safe central interior (away from the narrow apex and sector edges)
        "CEN": box(4, 5, 4, 9) | box(6, 10, 3, 10),
        "MID": box(5, 8, 5, 8),
        "VP": box(7, 8, 3, 10), "APX": box(1, 3, 5, 8),
        "AOR": box(7, 9, 8, 10), "AOL": box(7, 9, 3, 5),
        "ASL": box(5, 10, 3, 10),
        "DISK": (rho < 1.9) & IN,
        "RL": ring & (dx < 0) & (np.abs(dx) > np.abs(dy)), "RR": ring & (dx > 0) & (np.abs(dx) > np.abs(dy)),
        # big quadrants around the image centre (scale/shift tolerant curvature quadrupole)
        "QUL": box(3, 6, 3, 6), "QUR": box(3, 6, 7, 10), "QLL": box(7, 10, 3, 6), "QLR": box(7, 10, 7, 10),
        "OUT": (rho >= 4.6) & (rho <= 6.2) & IN,
        "PVAL": box(5, 8, 7, 10), "PNEAR": box(1, 3, 0, 13),
    }
    REGD = {n: take(1)[0] for n in regions}

    # ---------------- decision spec (region means of channels) ----------------
    BR, OV, OH, D1, D2, MO, ASY, VV, VH = range(NCH)

    def g(reg, ch):
        return {(reg, ch): 1.0}

    def comb(*terms):
        o = {}
        for c, e in terms:
            for k, v in e.items():
                o[k] = o.get(k, 0.0) + c * v
        return o

    def sub(a, b):
        return comb((1.0, a), (-1.0, b))

    cL = sub(g("C", BR), g("L", BR)); cR = sub(g("C", BR), g("R", BR))
    lL = sub(g("CLO", BR), g("LLO", BR)); lR = sub(g("CLO", BR), g("RLO", BR))
    qL = sub(g("RL", BR), g("DISK", BR)); qR = sub(g("RR", BR), g("DISK", BR))
    feats = [
        # family cue: vertical walls / vertical cavities minus horizontal layers / horizontal cavities
        ("fam", "lin", comb((1, g("CEN", OV)), (-1, g("CEN", OH)), (1, g("CEN", VV)), (-1, g("CEN", VH))), None),
        ("eref", "lin", comb((1, g("CEN", OV)), (1, g("CEN", OH)), (1, g("CEN", VV)), (1, g("CEN", VH))), None),
        # central septum flanked by dark cavities on BOTH sides (A4C +, A2C/A3C -)
        ("us", "softmin", cL, cR),
        ("uo", "lin", comb((1, g("C", OV)), (-.5, g("L", OV)), (-.5, g("R", OV))), None),
        # two side-by-side cavities (A4C) vs one central cavity (A2C/A3C)
        ("uv", "lin", comb((.5, g("L", VV)), (.5, g("R", VV)), (-1, g("C", VV))), None),
        # atrial level: atrial septum between two atria (A4C) vs single central LA (A2C)
        ("ul", "softmin", lL, lR),
        ("apmo", "lin", sub(g("VP", MO), g("APX", MO)), None),
        # mirror-antisymmetric basal cues (zero for symmetric views) -> A3C outflow tract
        ("ao", "lin", sub(g("AOR", BR), g("AOL", BR)), None),
        ("aoo", "lin", comb((1, g("AOR", D2)), (-1, g("AOR", D1)), (1, g("AOL", D2)), (-1, g("AOL", D1))), None),
        ("asym", "lin", g("ASL", ASY), None),
        ("bref", "lin", g("CEN", BR), None),               # gain reference for offsets
        # short-axis ring: lateral walls around a central cavity + curved-wall quadrupole
        ("pslr", "softmin", qL, qR),
        ("psd", "lin", comb((.25, g("QUL", D1)), (-.25, g("QUL", D2)), (.25, g("QLR", D1)), (-.25, g("QLR", D2)),
                            (-.25, g("QUR", D1)), (.25, g("QUR", D2)), (-.25, g("QLL", D1)), (.25, g("QLL", D2))), None),
        # round cavity (closed laterally) vs long-axis cavity (closed only above/below)
        ("pvv", "lin", comb((1, g("MID", VV)), (-.5, g("MID", VH))), None),
        ("psmo", "lin", sub(g("DISK", MO), g("OUT", MO)), None),
        ("plmo", "lin", sub(g("PVAL", MO), g("PNEAR", MO)), None),
    ]
    pset = set()
    for _, _, a, b in feats:
        pset.update(a.keys())
        if b is not None:
            pset.update(b.keys())
    pairs = sorted(pset)
    RQ = take(len(pairs)); RG = take(len(pairs))
    pidx = {p: k for k, p in enumerate(pairs)}
    INT = {f[0]: take(1)[0] for f in feats}

    def todims(e):
        return {RG[pidx[k]]: v for k, v in e.items()}

    # ---------------- positional encodings ----------------
    pos_s = np.zeros((196, D), f32); pos_t = np.zeros((16, D), f32)
    for r in range(14):
        for c in range(14):
            p = r * 14 + c
            pos_s[p, ROW[r]] = 1.0; pos_s[p, COL[c]] = 1.0
            for n, m in regions.items():
                if m[r, c]:
                    pos_s[p, REGD[n]] = 1.0
    for t in range(16):
        pos_t[t, TIME[t]] = 1.0

    # ---------------- block containers & helpers ----------------
    def new_block():
        return dict(tq=np.zeros((3 * D, D), f32), tqb=np.zeros(3 * D, f32),
                    tp=np.zeros((D, D), f32), tpb=np.zeros(D, f32),
                    sq=np.zeros((3 * D, D), f32), sqb=np.zeros(3 * D, f32),
                    sp=np.zeros((D, D), f32), spb=np.zeros(D, f32),
                    w1=np.zeros((DF, D), f32), b1=np.zeros(DF, f32),
                    w2=np.zeros((D, DF), f32), b2=np.zeros(D, f32), n=0)

    blocks = [new_block() for _ in range(NL)]

    def unit(b, inp, bias, outs):
        i = b["n"]; b["n"] += 1
        assert i < DF
        for d, c in inp.items():
            b["w1"][i, d] += c
        b["b1"][i] += bias
        for d, c in outs.items():
            b["w2"][d, i] += c

    def relu(b, inp, out, w=1.0, S=100.0):               # out += w*relu(inp.x)  (sharp GELU)
        unit(b, {d: c * S for d, c in inp.items()}, 0.0, {out: w / S})

    def absv(b, inp, out, w=1.0, S=100.0):
        relu(b, inp, out, w, S)
        relu(b, {d: -c for d, c in inp.items()}, out, w, S)

    def linu(b, inp, out, w=1.0):                        # exact: gelu(z)-gelu(-z)=z
        unit(b, dict(inp), 0.0, {out: w})
        unit(b, {d: -c for d, c in inp.items()}, 0.0, {out: -w})

    A = 12.0   # one-hot matching gives logit A^2/8 = 18 per matched coordinate

    def pos_head(Wq, h, row_fn, col_fn):
        for i in range(14):
            Wq[384 + h * DH + i, ROW[i]] = A
            Wq[384 + h * DH + 14 + i, COL[i]] = A
        for r in range(14):
            for tgt, w in row_fn(r):
                Wq[h * DH + tgt, ROW[r]] += A * w
        for c in range(14):
            for tgt, w in col_fn(c):
                Wq[h * DH + 14 + tgt, COL[c]] += A * w

    def shift(d):
        return lambda i: [(min(max(i + d, 0), 13), 1.0)]

    def two(d):
        return lambda i: [(min(max(i - d, 0), 13), 1.0), (min(max(i + d, 0), 13), 1.0)]

    rho_n = 1.0 - math.log(2.0) / 18.0

    def binom(i):
        o = [(i, 1.0)]
        if i - 1 >= 0: o.append((i - 1, rho_n))
        if i + 1 <= 13: o.append((i + 1, rho_n))
        return o

    def setv(Wq, h, j, src):
        for d, c in src.items():
            Wq[768 + h * DH + j, d] += c

    def setp(Pw, dst, h, j):
        Pw[dst, h * DH + j] += 1.0

    # ================= BLOCK 0 =================
    b = blocks[0]
    for j in range(5):                                   # temporal: uniform -> temporal mean
        setv(b["tq"], 0, j, {F[j]: 1.0}); setp(b["tp"], TM[j], 0, j)
    nb = [(shift(-1), shift(0), U), (shift(1), shift(0), DN), (shift(0), shift(-1), LF),
          (shift(0), shift(1), RT_), (shift(0), lambda c: [(13 - c, 1.0)], MIR)]
    for h, (rf, cf, dst) in enumerate(nb):               # spatial: 4-neighbours + mirror
        pos_head(b["sq"], h, rf, cf)
        setv(b["sq"], h, 0, {TM[0]: 1.0}); setp(b["sp"], dst, h, 0)
    setv(b["sq"], 5, 0, {TM[0]: 1.0}); setp(b["sp"], GLOB, 5, 0)   # uniform head: global gain
    for i in range(4):
        absv(b, {FG[i]: 1.0}, EO[i], 1.0)
        relu(b, {FR[i]: 1.0}, EO[i], 1.0)
        absv(b, {FGC[i]: 1.0}, EO[i], 0.5)
        absv(b, {FGS[i]: 1.0}, EO[i], 0.5)
        absv(b, {FG[i]: 1.0, TM[1 + i]: -1.0}, MOT, 0.25)
    for d_ in FTEX:
        absv(b, {d_: 1.0}, TEX, 1.0 / 6.0)
    absv(b, {FCS: 1.0}, TEX, 0.5)
    for d_ in FCURV:
        absv(b, {d_: 1.0}, TEX, 0.5 / 7.0)
    relu(b, {F0: 1.0, TM[0]: -1.0, GLOB: -0.1}, MOT)      # |x(t)-mean_t x| with gain-scaled dead zone
    relu(b, {F0: -1.0, TM[0]: 1.0, GLOB: -0.1}, MOT)
    relu(b, {TM[0]: 1.0, LF: -0.5, RT_: -0.5}, PV)        # bright vertical wall at patch scale
    relu(b, {TM[0]: 1.0, U: -0.5, DN: -0.5}, PH)          # bright horizontal layer
    absv(b, {TM[0]: 1.0, MIR: -1.0}, AS)                  # left-right asymmetry

    # ================= BLOCK 1 =================
    b = blocks[1]
    for t in range(16):                                   # temporal head 0: previous frame
        b["tq"][max(t - 1, 0), TIME[t]] = A
        b["tq"][384 + t, TIME[t]] = A
    for j in range(5):
        setv(b["tq"], 0, j, {F[j]: 1.0}); setp(b["tp"], PREV[j], 0, j)
    b["tqb"][1 * DH] = 8.0; b["tq"][384 + 1 * DH, F0] = 40.0     # head 1: soft-max over cycle
    setv(b["tq"], 1, 0, {F0: 1.0}); setp(b["tp"], MAXT, 1, 0)
    b["tqb"][2 * DH] = 8.0; b["tq"][384 + 2 * DH, F0] = -40.0    # head 2: soft-min over cycle
    setv(b["tq"], 2, 0, {F0: 1.0}); setp(b["tp"], MINT, 2, 0)
    nb = [(shift(-1), shift(-1), UL), (shift(-1), shift(1), UR), (shift(1), shift(-1), DL),
          (shift(1), shift(1), DR), (shift(0), two(2), LR2), (two(2), shift(0), UD2)]
    for h, (rf, cf, dst) in enumerate(nb):
        pos_head(b["sq"], h, rf, cf)
        setv(b["sq"], h, 0, {TM[0]: 1.0}); setp(b["sp"], dst, h, 0)
    relu(b, {F0: 1.0, PREV[0]: -1.0, GLOB: -0.1}, VEL)
    relu(b, {F0: -1.0, PREV[0]: 1.0, GLOB: -0.1}, VEL)
    for i in range(4):
        absv(b, {FG[i]: 1.0, PREV[1 + i]: -1.0}, VEL, 0.25)
    relu(b, {TM[0]: 1.0, UL: -0.5, DR: -0.5}, PD1)        # wall with normal (1,1)
    relu(b, {TM[0]: 1.0, UR: -0.5, DL: -0.5}, PD2)        # wall with normal (1,-1)
    relu(b, {TM[0]: 1.0, LR2: -1.0}, PV2)
    relu(b, {TM[0]: 1.0, UD2: -1.0}, PH2)
    relu(b, {LR2: 1.0, TM[0]: -1.0}, DVV)                 # dark cavity bounded laterally (apical chamber)
    relu(b, {UD2: 1.0, TM[0]: -1.0}, DVH)                 # dark cavity bounded above/below (long-axis layer)

    # ================= BLOCK 2 =================
    b = blocks[2]
    chan = [
        {TM[0]: 1.0, TEX: 1.0},                           # BR  tissue brightness
        {EO[0]: 1.0, PV: 1.0, PV2: 0.5},                  # OV  vertical walls
        {EO[2]: 1.0, PH: 1.0, PH2: 0.5},                  # OH  horizontal walls
        {EO[1]: 1.0, PD1: 1.0},                           # D1
        {EO[3]: 1.0, PD2: 1.0},                           # D2
        {MOT: 1.0, VEL: 1.0, MAXT: 0.5, MINT: -0.5},      # MO  cardiac-cycle motion
        {AS: 1.0},                                        # ASY
        {DVV: 1.0},                                       # VV  vertical dark chamber
        {DVH: 1.0},                                       # VH  horizontal dark chamber
    ]
    for j, src in enumerate(chan):                        # temporal: uniform mean over cycle
        setv(b["tq"], 0, j, src); setp(b["tp"], CH[j], 0, j)
    pos_head(b["sq"], 0, binom, binom)                    # spatial: 3x3 binomial smoothing
    for j in range(NCH):
        setv(b["sq"], 0, j, {CH[j]: 1.0}); setp(b["sp"], SCH[j], 0, j)
    S2, CG = 100.0, 8.0
    for k, (reg, ch) in enumerate(pairs):                 # MLP: region-gated channel
        n = max(int(regions[reg].sum()), 1)
        unit(b, {SCH[ch]: S2, REGD[reg]: S2 * CG}, -S2 * CG, {RQ[k]: (196.0 / n) / S2})

    # ================= BLOCK 3 =================
    b = blocks[3]
    for k in range(len(pairs)):                           # spatial: uniform -> region means
        b["sq"][768 + k, RQ[k]] = 1.0
        b["sp"][RG[k], k] = 1.0
    for name, kind, a, bb in feats:
        o = INT[name]
        if kind == "lin":
            linu(b, todims(a), o)
        elif kind == "min":
            linu(b, todims(a), o)
            relu(b, todims(sub(a, bb)), o, -1.0)
        else:                                             # 0.5*min + 0.5*mean
            linu(b, todims(a), o, 0.75)
            linu(b, todims(bb), o, 0.25)
            relu(b, todims(sub(a, bb)), o, -0.5)

    # ================= BLOCK 4 (hierarchical class scores) =================
    # family (3-level on anisotropy fam/eref): apical > -0.02 ; PSAX in (-0.16,-0.02) ; PLAX < -0.16
    #   apical: 3*fam + 0.0825*eref     PSAX: -1.125*fam     PLAX: -3*fam - 0.30*eref
    # apical:  uu = us+uo+uv+.5*ul-0.45*bref (A4C),  w = .5ao+aoo+asym-.53*bref (A3C vs A2C)
    # parast.: p  = .5*pslr + 2*psd + pvv - .5*(asym-.45*bref)   (PSAX ring vs PLAX layers)
    b = blocks[4]
    cls_lin = [
        {"fam": 3.0, "eref": .0825, "apmo": .25, "us": -1, "uo": -1, "uv": -1, "ul": -.5,
         "ao": -.5, "aoo": -1, "asym": -1, "bref": .98},                                   # A2C
        {"fam": 3.0, "eref": .0825, "apmo": .25, "us": -1, "uo": -1, "uv": -1, "ul": -.5,
         "ao": .5, "aoo": 1, "asym": 1, "bref": -.08},                                     # A3C
        {"fam": 3.0, "eref": .0825, "apmo": .25, "us": 1, "uo": 1, "uv": 1, "ul": .5,
         "bref": -.45},                                                                    # A4C
        {"fam": -1.125, "psmo": .25, "pslr": .5, "psd": 2, "pvv": 1,
         "asym": -.5, "bref": .225},                                                       # PSAX
        {"fam": -3.0, "eref": -.30, "plmo": .25, "pslr": -.5, "psd": -2, "pvv": -1,
         "asym": .5, "bref": -.225},                                                       # PLAX
    ]
    for c in range(5):
        linu(b, {INT[n]: float(w) for n, w in cls_lin[c].items()}, CLS[c])

    # ---------------- head: centred, equal-scale readout ----------------
    hw = np.zeros((5, D), f32)
    for c in range(5):
        for j in range(5):
            hw[c, CLS[j]] = 12.0 * ((1.0 if c == j else 0.0) - 0.2)

    W = {"pos_spatial": pos_s, "pos_temporal": pos_t,
         "patch_embed.weight": pe_w, "patch_embed.bias": np.zeros(D, f32)}
    for i, b in enumerate(blocks):
        p = "blocks.%d." % i
        W[p + "attn_temporal.qkv.weight"] = b["tq"]; W[p + "attn_temporal.qkv.bias"] = b["tqb"]
        W[p + "attn_temporal.proj.weight"] = b["tp"]; W[p + "attn_temporal.proj.bias"] = b["tpb"]
        W[p + "attn_spatial.qkv.weight"] = b["sq"]; W[p + "attn_spatial.qkv.bias"] = b["sqb"]
        W[p + "attn_spatial.proj.weight"] = b["sp"]; W[p + "attn_spatial.proj.bias"] = b["spb"]
        W[p + "fc1.weight"] = b["w1"]; W[p + "fc1.bias"] = b["b1"]
        W[p + "fc2.weight"] = b["w2"]; W[p + "fc2.bias"] = b["b2"]
    W["heads.views.weight"] = hw
    W["heads.views.bias"] = np.zeros(5, f32)
    return {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in W.items()}
```

**What round 2 showed and what I changed.** The family split is now balanced (about 87% each way), so I left it alone. The losses are inside each family, where the single cues are only weakly discriminative and their thresholds are already near where they should be. So this revision adds three new within-family cues rather than moving thresholds much. None of the three is validated, and I cannot tell from one confusion matrix which will help.

- **A4C vs A2C/A3C.** The septum cue called A4C for 70% of true A4C but also 53% of A2C and 38% of A3C. Two additions:
  - `uv`: dark-cavity valleys at the flanks minus at the centre, i.e. two side-by-side chambers versus one central chamber. This also uses the outer walls, which the brightness cue did not.
  - `ul`: the same centre-versus-flank contrast at atrial depth (rows 9–11), i.e. atrial septum between two atria versus a single central left atrium.
  - I raised the A4C offset from 0.30 to 0.45 × brightness, partly because A4C was over-predicted (95 clips) and partly to pre-compensate a likely positive bias in the new cues.
- **A3C vs A2C.** The cue is directionally right but still leaned A3C (58% of A2C and 78% of A3C above threshold), so I moved the threshold from 0.45 to 0.53 × brightness.
- **PSAX vs PLAX.** Added `pvv`: in the central box, a cavity closed laterally (round short-axis cavity) minus half the response of a cavity closed only above and below (long-axis cavity).

Because the scoring is hierarchical, the next matrix will show separately whether the apical additions and the parasternal addition helped, and either can be reverted independently.


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.453 (chance 0.200), accuracy 0.453
class            recall    clips you assigned to it
A2C               0.317                          39
A3C               0.350                          41
A4C               0.550                          98
PSAX Mitral       0.350                          50
PLAX Standard     0.700                          72
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        19            11            26             2             2
A3C                         6            21            27             3             3
A4C                        12             6            33             9             0
PSAX Mitral                 2             2            10            21            25
PLAX Standard               0             1             2            15            42
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import math
import numpy as np


def build_weights():
    f32 = np.float32
    D, DF, DH, NL = 384, 1536, 64, 12

    # ---------------- residual-stream layout ----------------
    ptr = [0]

    def take(k):
        s = ptr[0]
        ptr[0] += k
        assert ptr[0] <= D
        return list(range(s, s + k))

    F = take(31)                       # raw within-patch filter responses
    ROW = take(14); COL = take(14)     # one-hot spatial coordinates
    TIME = take(16)                    # one-hot frame index
    TM = take(5)                       # temporal mean of [mean, 4 gradients]
    U, DN, LF, RT_, MIR, GLOB = take(6)  # neighbour / mirror / global intensity
    EO = take(4)                       # orientation energies (normal 0,45,90,135 deg)
    TEX, MOT, PV, PH, AS = take(5)     # texture, motion amp, patch-scale ridges, asymmetry
    PREV = take(5); MAXT, MINT = take(2)
    UL, UR, DL, DR, LR2, UD2 = take(6)
    VEL, PD1, PD2, PV2, PH2 = take(5)
    DVV, DVH = take(2)                 # dark-cavity valleys: vertical chamber / horizontal chamber
    NCH = 9
    CH = take(NCH); SCH = take(NCH)    # channel maps and 3x3-smoothed channel maps
    CLS = take(5)

    # ---------------- patch filters ----------------
    lin = (np.arange(16) - 7.5) / 7.5
    yy, xx = np.meshgrid(lin, lin, indexing="ij")      # yy: down, xx: right
    rad = np.sqrt(xx ** 2 + yy ** 2)

    def zn(w):
        w = w - w.mean()
        return w / max(float(w[w > 0].sum()), 1e-9)

    filts = [np.full((16, 16), 1.0 / 256.0)]
    dirs = [(math.cos(math.radians(t)), math.sin(math.radians(t))) for t in (0, 45, 90, 135)]
    for cx, sy in dirs:                                  # odd edge filters
        d = xx * cx + yy * sy
        filts.append(zn(d * np.exp(-d * d / (2 * 0.5 ** 2))))
    for cx, sy in dirs:                                  # even ridge (bright wall) filters
        d = xx * cx + yy * sy
        filts.append(zn((1 - d * d / 0.3 ** 2) * np.exp(-d * d / (2 * 0.3 ** 2))))
    env = np.exp(-(rad ** 2) / (2 * 0.7 ** 2))
    for cx, sy in dirs:                                  # Gabor quadrature pairs
        d = xx * cx + yy * sy
        filts.append(zn(np.cos(2 * np.pi * d) * env))
        filts.append(zn(np.sin(2 * np.pi * d) * env))
    ii, jj = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    for t in [(-1.0) ** (ii + jj), (-1.0) ** jj, (-1.0) ** ii,
              (-1.0) ** (jj // 2), (-1.0) ** (ii // 2), (-1.0) ** (ii // 2 + jj // 2)]:
        filts.append(zn(t))                              # speckle / texture
    g1 = np.exp(-rad ** 2 / (2 * 0.3 ** 2)); g2 = np.exp(-rad ** 2 / (2 * 0.8 ** 2))
    filts.append(zn(g1 / g1.sum() - g2 / g2.sum()))      # centre-surround
    filts.append(zn(xx ** 2 - yy ** 2)); filts.append(zn(xx * yy))   # curvature
    for sx in (1, -1):
        for sy_ in (1, -1):
            filts.append(zn(((sx * xx > 0) & (sy_ * yy > 0)).astype(float)))  # corner arcs
    filts.append(zn(np.exp(-(rad - 0.7) ** 2 / (2 * 0.15 ** 2))))    # annulus
    assert len(filts) == 31
    pe_w = np.zeros((D, 256), f32)
    for i, fl in enumerate(filts):
        pe_w[F[i], :] = fl.reshape(256)
    F0 = F[0]; FG = F[1:5]; FR = F[5:9]
    FGC = [F[9 + 2 * i] for i in range(4)]; FGS = [F[10 + 2 * i] for i in range(4)]
    FTEX = F[17:23]; FCS = F[23]; FCURV = F[24:31]

    # ---------------- anatomical regions on the 14x14 grid ----------------
    rr = np.arange(14)[:, None] + np.zeros((1, 14)); cc = np.arange(14)[None, :] + np.zeros((14, 1))
    y = rr + 0.5; x = cc - 6.5
    IN = (np.abs(x) <= 0.95 * y + 0.5) & (np.sqrt(x * x + y * y) <= 13.6)

    def box(r0, r1, c0, c1):
        m = np.zeros((14, 14), bool)
        m[r0:r1 + 1, c0:c1 + 1] = True
        return m & IN

    dy = y - 7.0; dx = x; rho = np.sqrt(dx * dx + dy * dy)
    ring = (rho >= 2.4) & (rho <= 3.9)
    regions = {
        # apical: centre column vs immediate flanks, identical rows (ventricular level)
        "C": box(3, 7, 6, 7), "L": box(3, 7, 4, 5), "R": box(3, 7, 8, 9),
        # same columns at atrial level (apex-to-base chamber profile)
        "CLO": box(9, 11, 6, 7), "LLO": box(9, 11, 4, 5), "RLO": box(9, 11, 8, 9),
        # safe central interior (away from the narrow apex and sector edges)
        "CEN": box(4, 5, 4, 9) | box(6, 10, 3, 10),
        "MID": box(5, 8, 5, 8),
        "VP": box(7, 8, 3, 10), "APX": box(1, 3, 5, 8),
        "AOR": box(7, 9, 8, 10), "AOL": box(7, 9, 3, 5),
        "ASL": box(5, 10, 3, 10),
        "DISK": (rho < 1.9) & IN,
        "RL": ring & (dx < 0) & (np.abs(dx) > np.abs(dy)), "RR": ring & (dx > 0) & (np.abs(dx) > np.abs(dy)),
        # big quadrants around the image centre (scale/shift tolerant curvature quadrupole)
        "QUL": box(3, 6, 3, 6), "QUR": box(3, 6, 7, 10), "QLL": box(7, 10, 3, 6), "QLR": box(7, 10, 7, 10),
        "OUT": (rho >= 4.6) & (rho <= 6.2) & IN,
        "PVAL": box(5, 8, 7, 10), "PNEAR": box(1, 3, 0, 13),
    }
    REGD = {n: take(1)[0] for n in regions}

    # ---------------- decision spec (region means of channels) ----------------
    BR, OV, OH, D1, D2, MO, ASY, VV, VH = range(NCH)

    def g(reg, ch):
        return {(reg, ch): 1.0}

    def comb(*terms):
        o = {}
        for c, e in terms:
            for k, v in e.items():
                o[k] = o.get(k, 0.0) + c * v
        return o

    def sub(a, b):
        return comb((1.0, a), (-1.0, b))

    cL = sub(g("C", BR), g("L", BR)); cR = sub(g("C", BR), g("R", BR))
    lL = sub(g("CLO", BR), g("LLO", BR)); lR = sub(g("CLO", BR), g("RLO", BR))
    qL = sub(g("RL", BR), g("DISK", BR)); qR = sub(g("RR", BR), g("DISK", BR))
    feats = [
        # family cue: vertical walls / vertical cavities minus horizontal layers / horizontal cavities
        ("fam", "lin", comb((1, g("CEN", OV)), (-1, g("CEN", OH)), (1, g("CEN", VV)), (-1, g("CEN", VH))), None),
        ("eref", "lin", comb((1, g("CEN", OV)), (1, g("CEN", OH)), (1, g("CEN", VV)), (1, g("CEN", VH))), None),
        # central septum flanked by dark cavities on BOTH sides (A4C +, A2C/A3C -)
        ("us", "softmin", cL, cR),
        ("uo", "lin", comb((1, g("C", OV)), (-.5, g("L", OV)), (-.5, g("R", OV))), None),
        # two side-by-side cavities (A4C) vs one central cavity (A2C/A3C)
        ("uv", "lin", comb((.5, g("L", VV)), (.5, g("R", VV)), (-1, g("C", VV))), None),
        # atrial level: atrial septum between two atria (A4C) vs single central LA (A2C)
        ("ul", "softmin", lL, lR),
        ("apmo", "lin", sub(g("VP", MO), g("APX", MO)), None),
        # mirror-antisymmetric basal cues (zero for symmetric views) -> A3C outflow tract
        ("ao", "lin", sub(g("AOR", BR), g("AOL", BR)), None),
        ("aoo", "lin", comb((1, g("AOR", D2)), (-1, g("AOR", D1)), (1, g("AOL", D2)), (-1, g("AOL", D1))), None),
        ("asym", "lin", g("ASL", ASY), None),
        ("bref", "lin", g("CEN", BR), None),               # gain reference for offsets
        # short-axis ring: lateral walls around a central cavity + curved-wall quadrupole
        ("pslr", "softmin", qL, qR),
        ("psd", "lin", comb((.25, g("QUL", D1)), (-.25, g("QUL", D2)), (.25, g("QLR", D1)), (-.25, g("QLR", D2)),
                            (-.25, g("QUR", D1)), (.25, g("QUR", D2)), (-.25, g("QLL", D1)), (.25, g("QLL", D2))), None),
        # round cavity (closed laterally) vs long-axis cavity (closed only above/below)
        ("pvv", "lin", comb((1, g("MID", VV)), (-.5, g("MID", VH))), None),
        ("psmo", "lin", sub(g("DISK", MO), g("OUT", MO)), None),
        ("plmo", "lin", sub(g("PVAL", MO), g("PNEAR", MO)), None),
    ]
    pset = set()
    for _, _, a, b in feats:
        pset.update(a.keys())
        if b is not None:
            pset.update(b.keys())
    pairs = sorted(pset)
    RQ = take(len(pairs)); RG = take(len(pairs))
    pidx = {p: k for k, p in enumerate(pairs)}
    INT = {f[0]: take(1)[0] for f in feats}

    def todims(e):
        return {RG[pidx[k]]: v for k, v in e.items()}

    # ---------------- positional encodings ----------------
    pos_s = np.zeros((196, D), f32); pos_t = np.zeros((16, D), f32)
    for r in range(14):
        for c in range(14):
            p = r * 14 + c
            pos_s[p, ROW[r]] = 1.0; pos_s[p, COL[c]] = 1.0
            for n, m in regions.items():
                if m[r, c]:
                    pos_s[p, REGD[n]] = 1.0
    for t in range(16):
        pos_t[t, TIME[t]] = 1.0

    # ---------------- block containers & helpers ----------------
    def new_block():
        return dict(tq=np.zeros((3 * D, D), f32), tqb=np.zeros(3 * D, f32),
                    tp=np.zeros((D, D), f32), tpb=np.zeros(D, f32),
                    sq=np.zeros((3 * D, D), f32), sqb=np.zeros(3 * D, f32),
                    sp=np.zeros((D, D), f32), spb=np.zeros(D, f32),
                    w1=np.zeros((DF, D), f32), b1=np.zeros(DF, f32),
                    w2=np.zeros((D, DF), f32), b2=np.zeros(D, f32), n=0)

    blocks = [new_block() for _ in range(NL)]

    def unit(b, inp, bias, outs):
        i = b["n"]; b["n"] += 1
        assert i < DF
        for d, c in inp.items():
            b["w1"][i, d] += c
        b["b1"][i] += bias
        for d, c in outs.items():
            b["w2"][d, i] += c

    def relu(b, inp, out, w=1.0, S=100.0):               # out += w*relu(inp.x)  (sharp GELU)
        unit(b, {d: c * S for d, c in inp.items()}, 0.0, {out: w / S})

    def absv(b, inp, out, w=1.0, S=100.0):
        relu(b, inp, out, w, S)
        relu(b, {d: -c for d, c in inp.items()}, out, w, S)

    def linu(b, inp, out, w=1.0):                        # exact: gelu(z)-gelu(-z)=z
        unit(b, dict(inp), 0.0, {out: w})
        unit(b, {d: -c for d, c in inp.items()}, 0.0, {out: -w})

    A = 12.0   # one-hot matching gives logit A^2/8 = 18 per matched coordinate

    def pos_head(Wq, h, row_fn, col_fn):
        for i in range(14):
            Wq[384 + h * DH + i, ROW[i]] = A
            Wq[384 + h * DH + 14 + i, COL[i]] = A
        for r in range(14):
            for tgt, w in row_fn(r):
                Wq[h * DH + tgt, ROW[r]] += A * w
        for c in range(14):
            for tgt, w in col_fn(c):
                Wq[h * DH + 14 + tgt, COL[c]] += A * w

    def shift(d):
        return lambda i: [(min(max(i + d, 0), 13), 1.0)]

    def two(d):
        return lambda i: [(min(max(i - d, 0), 13), 1.0), (min(max(i + d, 0), 13), 1.0)]

    rho_n = 1.0 - math.log(2.0) / 18.0

    def binom(i):
        o = [(i, 1.0)]
        if i - 1 >= 0: o.append((i - 1, rho_n))
        if i + 1 <= 13: o.append((i + 1, rho_n))
        return o

    def setv(Wq, h, j, src):
        for d, c in src.items():
            Wq[768 + h * DH + j, d] += c

    def setp(Pw, dst, h, j):
        Pw[dst, h * DH + j] += 1.0

    # ================= BLOCK 0 =================
    b = blocks[0]
    for j in range(5):                                   # temporal: uniform -> temporal mean
        setv(b["tq"], 0, j, {F[j]: 1.0}); setp(b["tp"], TM[j], 0, j)
    nb = [(shift(-1), shift(0), U), (shift(1), shift(0), DN), (shift(0), shift(-1), LF),
          (shift(0), shift(1), RT_), (shift(0), lambda c: [(13 - c, 1.0)], MIR)]
    for h, (rf, cf, dst) in enumerate(nb):               # spatial: 4-neighbours + mirror
        pos_head(b["sq"], h, rf, cf)
        setv(b["sq"], h, 0, {TM[0]: 1.0}); setp(b["sp"], dst, h, 0)
    setv(b["sq"], 5, 0, {TM[0]: 1.0}); setp(b["sp"], GLOB, 5, 0)   # uniform head: global gain
    for i in range(4):
        absv(b, {FG[i]: 1.0}, EO[i], 1.0)
        relu(b, {FR[i]: 1.0}, EO[i], 1.0)
        absv(b, {FGC[i]: 1.0}, EO[i], 0.5)
        absv(b, {FGS[i]: 1.0}, EO[i], 0.5)
        absv(b, {FG[i]: 1.0, TM[1 + i]: -1.0}, MOT, 0.25)
    for d_ in FTEX:
        absv(b, {d_: 1.0}, TEX, 1.0 / 6.0)
    absv(b, {FCS: 1.0}, TEX, 0.5)
    for d_ in FCURV:
        absv(b, {d_: 1.0}, TEX, 0.5 / 7.0)
    relu(b, {F0: 1.0, TM[0]: -1.0, GLOB: -0.1}, MOT)      # |x(t)-mean_t x| with gain-scaled dead zone
    relu(b, {F0: -1.0, TM[0]: 1.0, GLOB: -0.1}, MOT)
    relu(b, {TM[0]: 1.0, LF: -0.5, RT_: -0.5}, PV)        # bright vertical wall at patch scale
    relu(b, {TM[0]: 1.0, U: -0.5, DN: -0.5}, PH)          # bright horizontal layer
    absv(b, {TM[0]: 1.0, MIR: -1.0}, AS)                  # left-right asymmetry

    # ================= BLOCK 1 =================
    b = blocks[1]
    for t in range(16):                                   # temporal head 0: previous frame
        b["tq"][max(t - 1, 0), TIME[t]] = A
        b["tq"][384 + t, TIME[t]] = A
    for j in range(5):
        setv(b["tq"], 0, j, {F[j]: 1.0}); setp(b["tp"], PREV[j], 0, j)
    b["tqb"][1 * DH] = 8.0; b["tq"][384 + 1 * DH, F0] = 40.0     # head 1: soft-max over cycle
    setv(b["tq"], 1, 0, {F0: 1.0}); setp(b["tp"], MAXT, 1, 0)
    b["tqb"][2 * DH] = 8.0; b["tq"][384 + 2 * DH, F0] = -40.0    # head 2: soft-min over cycle
    setv(b["tq"], 2, 0, {F0: 1.0}); setp(b["tp"], MINT, 2, 0)
    nb = [(shift(-1), shift(-1), UL), (shift(-1), shift(1), UR), (shift(1), shift(-1), DL),
          (shift(1), shift(1), DR), (shift(0), two(2), LR2), (two(2), shift(0), UD2)]
    for h, (rf, cf, dst) in enumerate(nb):
        pos_head(b["sq"], h, rf, cf)
        setv(b["sq"], h, 0, {TM[0]: 1.0}); setp(b["sp"], dst, h, 0)
    relu(b, {F0: 1.0, PREV[0]: -1.0, GLOB: -0.1}, VEL)
    relu(b, {F0: -1.0, PREV[0]: 1.0, GLOB: -0.1}, VEL)
    for i in range(4):
        absv(b, {FG[i]: 1.0, PREV[1 + i]: -1.0}, VEL, 0.25)
    relu(b, {TM[0]: 1.0, UL: -0.5, DR: -0.5}, PD1)        # wall with normal (1,1)
    relu(b, {TM[0]: 1.0, UR: -0.5, DL: -0.5}, PD2)        # wall with normal (1,-1)
    relu(b, {TM[0]: 1.0, LR2: -1.0}, PV2)
    relu(b, {TM[0]: 1.0, UD2: -1.0}, PH2)
    relu(b, {LR2: 1.0, TM[0]: -1.0}, DVV)                 # dark cavity bounded laterally (apical chamber)
    relu(b, {UD2: 1.0, TM[0]: -1.0}, DVH)                 # dark cavity bounded above/below (long-axis layer)

    # ================= BLOCK 2 =================
    b = blocks[2]
    chan = [
        {TM[0]: 1.0, TEX: 1.0},                           # BR  tissue brightness
        {EO[0]: 1.0, PV: 1.0, PV2: 0.5},                  # OV  vertical walls
        {EO[2]: 1.0, PH: 1.0, PH2: 0.5},                  # OH  horizontal walls
        {EO[1]: 1.0, PD1: 1.0},                           # D1
        {EO[3]: 1.0, PD2: 1.0},                           # D2
        {MOT: 1.0, VEL: 1.0, MAXT: 0.5, MINT: -0.5},      # MO  cardiac-cycle motion
        {AS: 1.0},                                        # ASY
        {DVV: 1.0},                                       # VV  vertical dark chamber
        {DVH: 1.0},                                       # VH  horizontal dark chamber
    ]
    for j, src in enumerate(chan):                        # temporal: uniform mean over cycle
        setv(b["tq"], 0, j, src); setp(b["tp"], CH[j], 0, j)
    pos_head(b["sq"], 0, binom, binom)                    # spatial: 3x3 binomial smoothing
    for j in range(NCH):
        setv(b["sq"], 0, j, {CH[j]: 1.0}); setp(b["sp"], SCH[j], 0, j)
    S2, CG = 100.0, 8.0
    for k, (reg, ch) in enumerate(pairs):                 # MLP: region-gated channel
        n = max(int(regions[reg].sum()), 1)
        unit(b, {SCH[ch]: S2, REGD[reg]: S2 * CG}, -S2 * CG, {RQ[k]: (196.0 / n) / S2})

    # ================= BLOCK 3 =================
    b = blocks[3]
    for k in range(len(pairs)):                           # spatial: uniform -> region means
        b["sq"][768 + k, RQ[k]] = 1.0
        b["sp"][RG[k], k] = 1.0
    for name, kind, a, bb in feats:
        o = INT[name]
        if kind == "lin":
            linu(b, todims(a), o)
        elif kind == "min":
            linu(b, todims(a), o)
            relu(b, todims(sub(a, bb)), o, -1.0)
        else:                                             # 0.5*min + 0.5*mean
            linu(b, todims(a), o, 0.75)
            linu(b, todims(bb), o, 0.25)
            relu(b, todims(sub(a, bb)), o, -0.5)

    # ================= BLOCK 4 (hierarchical class scores) =================
    # family (3-level on anisotropy fam/eref): apical > -0.02 ; PSAX in (-0.16,-0.02) ; PLAX < -0.16
    #   apical: 3*fam + 0.0825*eref     PSAX: -1.125*fam     PLAX: -3*fam - 0.30*eref
    # apical:  uu = us+uo+uv+.5*ul-0.45*bref (A4C),  w = .5ao+aoo+asym-.53*bref (A3C vs A2C)
    # parast.: p  = .5*pslr + 2*psd + pvv - .5*(asym-.45*bref)   (PSAX ring vs PLAX layers)
    b = blocks[4]
    cls_lin = [
        {"fam": 3.0, "eref": .0825, "apmo": .25, "us": -1, "uo": -1, "uv": -1, "ul": -.5,
         "ao": -.5, "aoo": -1, "asym": -1, "bref": .98},                                   # A2C
        {"fam": 3.0, "eref": .0825, "apmo": .25, "us": -1, "uo": -1, "uv": -1, "ul": -.5,
         "ao": .5, "aoo": 1, "asym": 1, "bref": -.08},                                     # A3C
        {"fam": 3.0, "eref": .0825, "apmo": .25, "us": 1, "uo": 1, "uv": 1, "ul": .5,
         "bref": -.45},                                                                    # A4C
        {"fam": -1.125, "psmo": .25, "pslr": .5, "psd": 2, "pvv": 1,
         "asym": -.5, "bref": .225},                                                       # PSAX
        {"fam": -3.0, "eref": -.30, "plmo": .25, "pslr": -.5, "psd": -2, "pvv": -1,
         "asym": .5, "bref": -.225},                                                       # PLAX
    ]
    for c in range(5):
        linu(b, {INT[n]: float(w) for n, w in cls_lin[c].items()}, CLS[c])

    # ---------------- head: centred, equal-scale readout ----------------
    hw = np.zeros((5, D), f32)
    for c in range(5):
        for j in range(5):
            hw[c, CLS[j]] = 12.0 * ((1.0 if c == j else 0.0) - 0.2)

    W = {"pos_spatial": pos_s, "pos_temporal": pos_t,
         "patch_embed.weight": pe_w, "patch_embed.bias": np.zeros(D, f32)}
    for i, b in enumerate(blocks):
        p = "blocks.%d." % i
        W[p + "attn_temporal.qkv.weight"] = b["tq"]; W[p + "attn_temporal.qkv.bias"] = b["tqb"]
        W[p + "attn_temporal.proj.weight"] = b["tp"]; W[p + "attn_temporal.proj.bias"] = b["tpb"]
        W[p + "attn_spatial.qkv.weight"] = b["sq"]; W[p + "attn_spatial.qkv.bias"] = b["sqb"]
        W[p + "attn_spatial.proj.weight"] = b["sp"]; W[p + "attn_spatial.proj.bias"] = b["spb"]
        W[p + "fc1.weight"] = b["w1"]; W[p + "fc1.bias"] = b["b1"]
        W[p + "fc2.weight"] = b["w2"]; W[p + "fc2.bias"] = b["b2"]
    W["heads.views.weight"] = hw
    W["heads.views.bias"] = np.zeros(5, f32)
    return {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in W.items()}
```

</details>

## Round 4

<details><summary>Prompt</summary>

Results of round 3 (you have 2 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `views`: balanced accuracy 0.453 (chance 0.200), accuracy 0.453
class            recall    clips you assigned to it
A2C               0.317                          39
A3C               0.350                          41
A4C               0.550                          98
PSAX Mitral       0.350                          50
PLAX Standard     0.700                          72
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        19            11            26             2             2
A3C                         6            21            27             3             3
A4C                        12             6            33             9             0
PSAX Mitral                 2             2            10            21            25
PLAX Standard               0             1             2            15            42

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import math
import numpy as np


def build_weights():
    f32 = np.float32
    D, DF, DH, NL = 384, 1536, 64, 12

    # ---------------- residual-stream layout ----------------
    ptr = [0]

    def take(k):
        s = ptr[0]
        ptr[0] += k
        assert ptr[0] <= D
        return list(range(s, s + k))

    F = take(31)                       # raw within-patch filter responses
    ROW = take(14); COL = take(14)     # one-hot spatial coordinates
    TIME = take(16)                    # one-hot frame index
    TM = take(5)                       # temporal mean of [mean, 4 gradients]
    U, DN, LF, RT_, MIR, GLOB = take(6)  # neighbour / mirror / global intensity
    EO = take(4)                       # orientation energies (normal 0,45,90,135 deg)
    TEX, MOT, PV, PH, AS = take(5)     # texture, motion amp, patch-scale ridges, asymmetry
    DVV1 = take(1)[0]                  # narrow dark cavity bounded laterally (scale +-1)
    PREV = take(5); MAXT, MINT = take(2)
    UL, UR, DL, DR, LR2, UD2 = take(6)
    VEL, PD1, PD2, PV2, PH2 = take(5)
    DVV, DVH = take(2)                 # dark-cavity valleys: vertical chamber / horizontal chamber
    NCH = 10
    CH = take(NCH); SCH = take(NCH)    # channel maps and 3x3-smoothed channel maps
    CLS = take(5)

    # ---------------- patch filters ----------------
    lin = (np.arange(16) - 7.5) / 7.5
    yy, xx = np.meshgrid(lin, lin, indexing="ij")      # yy: down, xx: right
    rad = np.sqrt(xx ** 2 + yy ** 2)

    def zn(w):
        w = w - w.mean()
        return w / max(float(w[w > 0].sum()), 1e-9)

    filts = [np.full((16, 16), 1.0 / 256.0)]
    dirs = [(math.cos(math.radians(t)), math.sin(math.radians(t))) for t in (0, 45, 90, 135)]
    for cx, sy in dirs:                                  # odd edge filters
        d = xx * cx + yy * sy
        filts.append(zn(d * np.exp(-d * d / (2 * 0.5 ** 2))))
    for cx, sy in dirs:                                  # even ridge (bright wall) filters
        d = xx * cx + yy * sy
        filts.append(zn((1 - d * d / 0.3 ** 2) * np.exp(-d * d / (2 * 0.3 ** 2))))
    env = np.exp(-(rad ** 2) / (2 * 0.7 ** 2))
    for cx, sy in dirs:                                  # Gabor quadrature pairs
        d = xx * cx + yy * sy
        filts.append(zn(np.cos(2 * np.pi * d) * env))
        filts.append(zn(np.sin(2 * np.pi * d) * env))
    ii, jj = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    for t in [(-1.0) ** (ii + jj), (-1.0) ** jj, (-1.0) ** ii,
              (-1.0) ** (jj // 2), (-1.0) ** (ii // 2), (-1.0) ** (ii // 2 + jj // 2)]:
        filts.append(zn(t))                              # speckle / texture
    g1 = np.exp(-rad ** 2 / (2 * 0.3 ** 2)); g2 = np.exp(-rad ** 2 / (2 * 0.8 ** 2))
    filts.append(zn(g1 / g1.sum() - g2 / g2.sum()))      # centre-surround
    filts.append(zn(xx ** 2 - yy ** 2)); filts.append(zn(xx * yy))   # curvature
    for sx in (1, -1):
        for sy_ in (1, -1):
            filts.append(zn(((sx * xx > 0) & (sy_ * yy > 0)).astype(float)))  # corner arcs
    filts.append(zn(np.exp(-(rad - 0.7) ** 2 / (2 * 0.15 ** 2))))    # annulus
    assert len(filts) == 31
    pe_w = np.zeros((D, 256), f32)
    for i, fl in enumerate(filts):
        pe_w[F[i], :] = fl.reshape(256)
    F0 = F[0]; FG = F[1:5]; FR = F[5:9]
    FGC = [F[9 + 2 * i] for i in range(4)]; FGS = [F[10 + 2 * i] for i in range(4)]
    FTEX = F[17:23]; FCS = F[23]; FCURV = F[24:31]

    # ---------------- anatomical regions on the 14x14 grid ----------------
    rr = np.arange(14)[:, None] + np.zeros((1, 14)); cc = np.arange(14)[None, :] + np.zeros((14, 1))
    y = rr + 0.5; x = cc - 6.5
    IN = (np.abs(x) <= 0.95 * y + 0.5) & (np.sqrt(x * x + y * y) <= 13.6)

    def box(r0, r1, c0, c1):
        m = np.zeros((14, 14), bool)
        m[r0:r1 + 1, c0:c1 + 1] = True
        return m & IN

    dy = y - 7.0; dx = x; rho = np.sqrt(dx * dx + dy * dy)
    ring = (rho >= 2.4) & (rho <= 3.9)
    regions = {
        # apical: centre column vs immediate flanks, identical rows (ventricular level)
        "C": box(3, 7, 6, 7), "L": box(3, 7, 4, 5), "R": box(3, 7, 8, 9),
        # wide ventricular band: position-tolerant chamber counting
        "WIDE": box(4, 7, 3, 10),
        # safe central interior (away from the narrow apex and sector edges)
        "CEN": box(4, 5, 4, 9) | box(6, 10, 3, 10),
        "VP": box(7, 8, 3, 10), "APX": box(1, 3, 5, 8),
        "AOR": box(7, 9, 8, 10), "AOL": box(7, 9, 3, 5),
        "ASL": box(5, 10, 3, 10),
        "DISK": (rho < 1.9) & IN,
        "RL": ring & (dx < 0) & (np.abs(dx) > np.abs(dy)), "RR": ring & (dx > 0) & (np.abs(dx) > np.abs(dy)),
        # big quadrants around the image centre (scale/shift tolerant curvature quadrupole)
        "QUL": box(3, 6, 3, 6), "QUR": box(3, 6, 7, 10), "QLL": box(7, 10, 3, 6), "QLR": box(7, 10, 7, 10),
        "OUT": (rho >= 4.6) & (rho <= 6.2) & IN,
        "PVAL": box(5, 8, 7, 10), "PNEAR": box(1, 3, 0, 13),
    }
    REGD = {n: take(1)[0] for n in regions}

    # ---------------- decision spec (region means of channels) ----------------
    BR, OV, OH, D1, D2, MO, ASY, VV, VH, VW = range(NCH)

    def g(reg, ch):
        return {(reg, ch): 1.0}

    def comb(*terms):
        o = {}
        for c, e in terms:
            for k, v in e.items():
                o[k] = o.get(k, 0.0) + c * v
        return o

    def sub(a, b):
        return comb((1.0, a), (-1.0, b))

    cL = sub(g("C", BR), g("L", BR)); cR = sub(g("C", BR), g("R", BR))
    qL = sub(g("RL", BR), g("DISK", BR)); qR = sub(g("RR", BR), g("DISK", BR))
    feats = [
        # family cue: vertical walls / vertical cavities minus horizontal layers / horizontal cavities
        ("fam", "lin", comb((1, g("CEN", OV)), (-1, g("CEN", OH)), (1, g("CEN", VV)), (-1, g("CEN", VH))), None),
        ("eref", "lin", comb((1, g("CEN", OV)), (1, g("CEN", OH)), (1, g("CEN", VV)), (1, g("CEN", VH))), None),
        # central septum flanked by dark cavities on BOTH sides (A4C +, A2C/A3C -)
        ("us", "softmin", cL, cR),
        ("uo", "lin", comb((1, g("C", OV)), (-.5, g("L", OV)), (-.5, g("R", OV))), None),
        # position-tolerant chamber count: laterally bounded dark cavities anywhere in the band
        ("tvw", "lin", g("WIDE", VW), None),
        ("apmo", "lin", sub(g("VP", MO), g("APX", MO)), None),
        # mirror-antisymmetric basal cues (zero for symmetric views) -> A3C outflow tract
        ("ao", "lin", sub(g("AOR", BR), g("AOL", BR)), None),
        ("aoo", "lin", comb((1, g("AOR", D2)), (-1, g("AOR", D1)), (1, g("AOL", D2)), (-1, g("AOL", D1))), None),
        ("asym", "lin", g("ASL", ASY), None),
        ("bref", "lin", g("CEN", BR), None),               # gain reference for offsets
        # short-axis ring: lateral walls around a central cavity + curved-wall quadrupole
        ("pslr", "softmin", qL, qR),
        ("psd", "lin", comb((.25, g("QUL", D1)), (-.25, g("QUL", D2)), (.25, g("QLR", D1)), (-.25, g("QLR", D2)),
                            (-.25, g("QUR", D1)), (.25, g("QUR", D2)), (-.25, g("QLL", D1)), (.25, g("QLL", D2))), None),
        # global tilt of the wall pattern: oblique long-axis layers (PLAX) vs closed ring (PSAX)
        ("pt", "abs", sub(g("CEN", D1), g("CEN", D2)), None),
        ("dsum", "lin", comb((1, g("CEN", D1)), (1, g("CEN", D2))), None),
        ("psmo", "lin", sub(g("DISK", MO), g("OUT", MO)), None),
        ("plmo", "lin", sub(g("PVAL", MO), g("PNEAR", MO)), None),
    ]
    pset = set()
    for _, _, a, b in feats:
        pset.update(a.keys())
        if b is not None:
            pset.update(b.keys())
    pairs = sorted(pset)
    RQ = take(len(pairs)); RG = take(len(pairs))
    pidx = {p: k for k, p in enumerate(pairs)}
    INT = {f[0]: take(1)[0] for f in feats}

    def todims(e):
        return {RG[pidx[k]]: v for k, v in e.items()}

    # ---------------- positional encodings ----------------
    pos_s = np.zeros((196, D), f32); pos_t = np.zeros((16, D), f32)
    for r in range(14):
        for c in range(14):
            p = r * 14 + c
            pos_s[p, ROW[r]] = 1.0; pos_s[p, COL[c]] = 1.0
            for n, m in regions.items():
                if m[r, c]:
                    pos_s[p, REGD[n]] = 1.0
    for t in range(16):
        pos_t[t, TIME[t]] = 1.0

    # ---------------- block containers & helpers ----------------
    def new_block():
        return dict(tq=np.zeros((3 * D, D), f32), tqb=np.zeros(3 * D, f32),
                    tp=np.zeros((D, D), f32), tpb=np.zeros(D, f32),
                    sq=np.zeros((3 * D, D), f32), sqb=np.zeros(3 * D, f32),
                    sp=np.zeros((D, D), f32), spb=np.zeros(D, f32),
                    w1=np.zeros((DF, D), f32), b1=np.zeros(DF, f32),
                    w2=np.zeros((D, DF), f32), b2=np.zeros(D, f32), n=0)

    blocks = [new_block() for _ in range(NL)]

    def unit(b, inp, bias, outs):
        i = b["n"]; b["n"] += 1
        assert i < DF
        for d, c in inp.items():
            b["w1"][i, d] += c
        b["b1"][i] += bias
        for d, c in outs.items():
            b["w2"][d, i] += c

    def relu(b, inp, out, w=1.0, S=100.0):               # out += w*relu(inp.x)  (sharp GELU)
        unit(b, {d: c * S for d, c in inp.items()}, 0.0, {out: w / S})

    def absv(b, inp, out, w=1.0, S=100.0):
        relu(b, inp, out, w, S)
        relu(b, {d: -c for d, c in inp.items()}, out, w, S)

    def linu(b, inp, out, w=1.0):                        # exact: gelu(z)-gelu(-z)=z
        unit(b, dict(inp), 0.0, {out: w})
        unit(b, {d: -c for d, c in inp.items()}, 0.0, {out: -w})

    A = 12.0   # one-hot matching gives logit A^2/8 = 18 per matched coordinate

    def pos_head(Wq, h, row_fn, col_fn):
        for i in range(14):
            Wq[384 + h * DH + i, ROW[i]] = A
            Wq[384 + h * DH + 14 + i, COL[i]] = A
        for r in range(14):
            for tgt, w in row_fn(r):
                Wq[h * DH + tgt, ROW[r]] += A * w
        for c in range(14):
            for tgt, w in col_fn(c):
                Wq[h * DH + 14 + tgt, COL[c]] += A * w

    def shift(d):
        return lambda i: [(min(max(i + d, 0), 13), 1.0)]

    def two(d):
        return lambda i: [(min(max(i - d, 0), 13), 1.0), (min(max(i + d, 0), 13), 1.0)]

    rho_n = 1.0 - math.log(2.0) / 18.0

    def binom(i):
        o = [(i, 1.0)]
        if i - 1 >= 0: o.append((i - 1, rho_n))
        if i + 1 <= 13: o.append((i + 1, rho_n))
        return o

    def setv(Wq, h, j, src):
        for d, c in src.items():
            Wq[768 + h * DH + j, d] += c

    def setp(Pw, dst, h, j):
        Pw[dst, h * DH + j] += 1.0

    # ================= BLOCK 0 =================
    b = blocks[0]
    for j in range(5):                                   # temporal: uniform -> temporal mean
        setv(b["tq"], 0, j, {F[j]: 1.0}); setp(b["tp"], TM[j], 0, j)
    nb = [(shift(-1), shift(0), U), (shift(1), shift(0), DN), (shift(0), shift(-1), LF),
          (shift(0), shift(1), RT_), (shift(0), lambda c: [(13 - c, 1.0)], MIR)]
    for h, (rf, cf, dst) in enumerate(nb):               # spatial: 4-neighbours + mirror
        pos_head(b["sq"], h, rf, cf)
        setv(b["sq"], h, 0, {TM[0]: 1.0}); setp(b["sp"], dst, h, 0)
    setv(b["sq"], 5, 0, {TM[0]: 1.0}); setp(b["sp"], GLOB, 5, 0)   # uniform head: global gain
    for i in range(4):
        absv(b, {FG[i]: 1.0}, EO[i], 1.0)
        relu(b, {FR[i]: 1.0}, EO[i], 1.0)
        absv(b, {FGC[i]: 1.0}, EO[i], 0.5)
        absv(b, {FGS[i]: 1.0}, EO[i], 0.5)
        absv(b, {FG[i]: 1.0, TM[1 + i]: -1.0}, MOT, 0.25)
    for d_ in FTEX:
        absv(b, {d_: 1.0}, TEX, 1.0 / 6.0)
    absv(b, {FCS: 1.0}, TEX, 0.5)
    for d_ in FCURV:
        absv(b, {d_: 1.0}, TEX, 0.5 / 7.0)
    relu(b, {F0: 1.0, TM[0]: -1.0, GLOB: -0.1}, MOT)      # |x(t)-mean_t x| with gain-scaled dead zone
    relu(b, {F0: -1.0, TM[0]: 1.0, GLOB: -0.1}, MOT)
    relu(b, {TM[0]: 1.0, LF: -0.5, RT_: -0.5}, PV)        # bright vertical wall at patch scale
    relu(b, {TM[0]: 1.0, U: -0.5, DN: -0.5}, PH)          # bright horizontal layer
    relu(b, {LF: 0.5, RT_: 0.5, TM[0]: -1.0}, DVV1)       # narrow dark chamber between two walls
    absv(b, {TM[0]: 1.0, MIR: -1.0}, AS)                  # left-right asymmetry

    # ================= BLOCK 1 =================
    b = blocks[1]
    for t in range(16):                                   # temporal head 0: previous frame
        b["tq"][max(t - 1, 0), TIME[t]] = A
        b["tq"][384 + t, TIME[t]] = A
    for j in range(5):
        setv(b["tq"], 0, j, {F[j]: 1.0}); setp(b["tp"], PREV[j], 0, j)
    b["tqb"][1 * DH] = 8.0; b["tq"][384 + 1 * DH, F0] = 40.0     # head 1: soft-max over cycle
    setv(b["tq"], 1, 0, {F0: 1.0}); setp(b["tp"], MAXT, 1, 0)
    b["tqb"][2 * DH] = 8.0; b["tq"][384 + 2 * DH, F0] = -40.0    # head 2: soft-min over cycle
    setv(b["tq"], 2, 0, {F0: 1.0}); setp(b["tp"], MINT, 2, 0)
    nb = [(shift(-1), shift(-1), UL), (shift(-1), shift(1), UR), (shift(1), shift(-1), DL),
          (shift(1), shift(1), DR), (shift(0), two(2), LR2), (two(2), shift(0), UD2)]
    for h, (rf, cf, dst) in enumerate(nb):
        pos_head(b["sq"], h, rf, cf)
        setv(b["sq"], h, 0, {TM[0]: 1.0}); setp(b["sp"], dst, h, 0)
    relu(b, {F0: 1.0, PREV[0]: -1.0, GLOB: -0.1}, VEL)
    relu(b, {F0: -1.0, PREV[0]: 1.0, GLOB: -0.1}, VEL)
    for i in range(4):
        absv(b, {FG[i]: 1.0, PREV[1 + i]: -1.0}, VEL, 0.25)
    relu(b, {TM[0]: 1.0, UL: -0.5, DR: -0.5}, PD1)        # wall with normal (1,1)
    relu(b, {TM[0]: 1.0, UR: -0.5, DL: -0.5}, PD2)        # wall with normal (1,-1)
    relu(b, {TM[0]: 1.0, LR2: -1.0}, PV2)
    relu(b, {TM[0]: 1.0, UD2: -1.0}, PH2)
    relu(b, {LR2: 1.0, TM[0]: -1.0}, DVV)                 # dark cavity bounded laterally (apical chamber)
    relu(b, {UD2: 1.0, TM[0]: -1.0}, DVH)                 # dark cavity bounded above/below (long-axis layer)

    # ================= BLOCK 2 =================
    b = blocks[2]
    chan = [
        {TM[0]: 1.0, TEX: 1.0},                           # BR  tissue brightness
        {EO[0]: 1.0, PV: 1.0, PV2: 0.5},                  # OV  vertical walls
        {EO[2]: 1.0, PH: 1.0, PH2: 0.5},                  # OH  horizontal walls
        {EO[1]: 1.0, PD1: 1.0},                           # D1
        {EO[3]: 1.0, PD2: 1.0},                           # D2
        {MOT: 1.0, VEL: 1.0, MAXT: 0.5, MINT: -0.5},      # MO  cardiac-cycle motion
        {AS: 1.0},                                        # ASY
        {DVV: 1.0},                                       # VV  vertical dark chamber (scale 2)
        {DVH: 1.0},                                       # VH  horizontal dark chamber
        {DVV: 1.0, DVV1: 1.0},                            # VW  chamber-count channel (scales 1+2)
    ]
    for j, src in enumerate(chan):                        # temporal: uniform mean over cycle
        setv(b["tq"], 0, j, src); setp(b["tp"], CH[j], 0, j)
    pos_head(b["sq"], 0, binom, binom)                    # spatial: 3x3 binomial smoothing
    for j in range(NCH):
        setv(b["sq"], 0, j, {CH[j]: 1.0}); setp(b["sp"], SCH[j], 0, j)
    S2, CG = 100.0, 8.0
    for k, (reg, ch) in enumerate(pairs):                 # MLP: region-gated channel
        n = max(int(regions[reg].sum()), 1)
        unit(b, {SCH[ch]: S2, REGD[reg]: S2 * CG}, -S2 * CG, {RQ[k]: (196.0 / n) / S2})

    # ================= BLOCK 3 =================
    b = blocks[3]
    for k in range(len(pairs)):                           # spatial: uniform -> region means
        b["sq"][768 + k, RQ[k]] = 1.0
        b["sp"][RG[k], k] = 1.0
    for name, kind, a, bb in feats:
        o = INT[name]
        if kind == "lin":
            linu(b, todims(a), o)
        elif kind == "abs":
            absv(b, todims(a), o)
        elif kind == "min":
            linu(b, todims(a), o)
            relu(b, todims(sub(a, bb)), o, -1.0)
        else:                                             # 0.5*min + 0.5*mean
            linu(b, todims(a), o, 0.75)
            linu(b, todims(bb), o, 0.25)
            relu(b, todims(sub(a, bb)), o, -0.5)

    # ================= BLOCK 4 (hierarchical class scores) =================
    # family (3-level on anisotropy fam/eref): apical > -0.02 ; PSAX in (-0.16,-0.02) ; PLAX < -0.16
    #   apical: 3*fam + 0.0825*eref     PSAX: -1.125*fam     PLAX: -3*fam - 0.30*eref
    # apical:  uu = us+uo-0.30*bref + 2*(tvw-0.33*bref) (A4C),  w = .5ao+aoo+asym-.53*bref (A3C vs A2C)
    # parast.: p  = .5*pslr + 2*psd - .5*(asym-.45*bref) - (pt-0.12*dsum)   (PSAX vs PLAX)
    b = blocks[4]
    cls_lin = [
        {"fam": 3.0, "eref": .0825, "apmo": .25, "us": -1, "uo": -1, "tvw": -2,
         "ao": -.5, "aoo": -1, "asym": -1, "bref": 1.49},                                  # A2C
        {"fam": 3.0, "eref": .0825, "apmo": .25, "us": -1, "uo": -1, "tvw": -2,
         "ao": .5, "aoo": 1, "asym": 1, "bref": .43},                                      # A3C
        {"fam": 3.0, "eref": .0825, "apmo": .25, "us": 1, "uo": 1, "tvw": 2,
         "bref": -.96},                                                                    # A4C
        {"fam": -1.125, "psmo": .25, "pslr": .5, "psd": 2, "pt": -1, "dsum": .12,
         "asym": -.5, "bref": .225},                                                       # PSAX
        {"fam": -3.0, "eref": -.30, "plmo": .25, "pslr": -.5, "psd": -2, "pt": 1, "dsum": -.12,
         "asym": .5, "bref": -.225},                                                       # PLAX
    ]
    for c in range(5):
        linu(b, {INT[n]: float(w) for n, w in cls_lin[c].items()}, CLS[c])

    # ---------------- head: centred, equal-scale readout ----------------
    hw = np.zeros((5, D), f32)
    for c in range(5):
        for j in range(5):
            hw[c, CLS[j]] = 12.0 * ((1.0 if c == j else 0.0) - 0.2)

    W = {"pos_spatial": pos_s, "pos_temporal": pos_t,
         "patch_embed.weight": pe_w, "patch_embed.bias": np.zeros(D, f32)}
    for i, b in enumerate(blocks):
        p = "blocks.%d." % i
        W[p + "attn_temporal.qkv.weight"] = b["tq"]; W[p + "attn_temporal.qkv.bias"] = b["tqb"]
        W[p + "attn_temporal.proj.weight"] = b["tp"]; W[p + "attn_temporal.proj.bias"] = b["tpb"]
        W[p + "attn_spatial.qkv.weight"] = b["sq"]; W[p + "attn_spatial.qkv.bias"] = b["sqb"]
        W[p + "attn_spatial.proj.weight"] = b["sp"]; W[p + "attn_spatial.proj.bias"] = b["spb"]
        W[p + "fc1.weight"] = b["w1"]; W[p + "fc1.bias"] = b["b1"]
        W[p + "fc2.weight"] = b["w2"]; W[p + "fc2.bias"] = b["b2"]
    W["heads.views.weight"] = hw
    W["heads.views.bias"] = np.zeros(5, f32)
    return {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in W.items()}
```

**What round 3 showed and what I changed.** The three cues I added last round did not help, so I removed them and am trying one new position-tolerant cue per family. Both new cues are untested guesses with guessed offsets; if either fails I will revert that family to the round-2 scoring in the next revision.

- **Reverted.** The fixed-position chamber cues (`uv`, `ul`) left within-apical accuracy flat at about 45%, and `pvv` cut PSAX recall within the parasternal family from 60% to 46%. All three are gone.
- **Kept.** The A3C-vs-A2C threshold at 0.53 × brightness: among clips sent to A2C or A3C it now puts 63% of true A2C and 78% of true A3C on the right side. The A4C septum offset returns to 0.30.
- **New apical cue (chamber count).** The septum-at-centre cue fires for only 65–70% of A4C and about half of A2C/A3C, which suggests the septum position varies too much for fixed columns. `tvw` instead averages laterally-bounded dark cavities (at ±1 and ±2 patch scales) over a wide ventricular band, wherever they sit. The reasoning is that A4C shows two side-by-side ventricles and A2C/A3C show one.
- **New parasternal cue (tilt).** `pt` is the absolute difference between the two diagonal wall energies over the central region. Oblique long-axis layers in PLAX should give a net tilt; a closed short-axis ring should not.
- **Unchanged.** The family split (about 87% each way) and the feature pipeline, apart from one new neighbour-difference unit in block 0 and one extra channel.


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.463 (chance 0.200), accuracy 0.463
class            recall    clips you assigned to it
A2C               0.333                          51
A3C               0.417                          46
A4C               0.417                          74
PSAX Mitral       0.583                          84
PLAX Standard     0.567                          45
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        20             9            25             6             0
A3C                        10            25            16             9             0
A4C                        16             8            25            11             0
PSAX Mitral                 5             2             7            35            11
PLAX Standard               0             2             1            23            34
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import math
import numpy as np


def build_weights():
    f32 = np.float32
    D, DF, DH, NL = 384, 1536, 64, 12

    # ---------------- residual-stream layout ----------------
    ptr = [0]

    def take(k):
        s = ptr[0]
        ptr[0] += k
        assert ptr[0] <= D
        return list(range(s, s + k))

    F = take(31)                       # raw within-patch filter responses
    ROW = take(14); COL = take(14)     # one-hot spatial coordinates
    TIME = take(16)                    # one-hot frame index
    TM = take(5)                       # temporal mean of [mean, 4 gradients]
    U, DN, LF, RT_, MIR, GLOB = take(6)  # neighbour / mirror / global intensity
    EO = take(4)                       # orientation energies (normal 0,45,90,135 deg)
    TEX, MOT, PV, PH, AS = take(5)     # texture, motion amp, patch-scale ridges, asymmetry
    DVV1 = take(1)[0]                  # narrow dark cavity bounded laterally (scale +-1)
    PREV = take(5); MAXT, MINT = take(2)
    UL, UR, DL, DR, LR2, UD2 = take(6)
    VEL, PD1, PD2, PV2, PH2 = take(5)
    DVV, DVH = take(2)                 # dark-cavity valleys: vertical chamber / horizontal chamber
    NCH = 10
    CH = take(NCH); SCH = take(NCH)    # channel maps and 3x3-smoothed channel maps
    CLS = take(5)

    # ---------------- patch filters ----------------
    lin = (np.arange(16) - 7.5) / 7.5
    yy, xx = np.meshgrid(lin, lin, indexing="ij")      # yy: down, xx: right
    rad = np.sqrt(xx ** 2 + yy ** 2)

    def zn(w):
        w = w - w.mean()
        return w / max(float(w[w > 0].sum()), 1e-9)

    filts = [np.full((16, 16), 1.0 / 256.0)]
    dirs = [(math.cos(math.radians(t)), math.sin(math.radians(t))) for t in (0, 45, 90, 135)]
    for cx, sy in dirs:                                  # odd edge filters
        d = xx * cx + yy * sy
        filts.append(zn(d * np.exp(-d * d / (2 * 0.5 ** 2))))
    for cx, sy in dirs:                                  # even ridge (bright wall) filters
        d = xx * cx + yy * sy
        filts.append(zn((1 - d * d / 0.3 ** 2) * np.exp(-d * d / (2 * 0.3 ** 2))))
    env = np.exp(-(rad ** 2) / (2 * 0.7 ** 2))
    for cx, sy in dirs:                                  # Gabor quadrature pairs
        d = xx * cx + yy * sy
        filts.append(zn(np.cos(2 * np.pi * d) * env))
        filts.append(zn(np.sin(2 * np.pi * d) * env))
    ii, jj = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    for t in [(-1.0) ** (ii + jj), (-1.0) ** jj, (-1.0) ** ii,
              (-1.0) ** (jj // 2), (-1.0) ** (ii // 2), (-1.0) ** (ii // 2 + jj // 2)]:
        filts.append(zn(t))                              # speckle / texture
    g1 = np.exp(-rad ** 2 / (2 * 0.3 ** 2)); g2 = np.exp(-rad ** 2 / (2 * 0.8 ** 2))
    filts.append(zn(g1 / g1.sum() - g2 / g2.sum()))      # centre-surround
    filts.append(zn(xx ** 2 - yy ** 2)); filts.append(zn(xx * yy))   # curvature
    for sx in (1, -1):
        for sy_ in (1, -1):
            filts.append(zn(((sx * xx > 0) & (sy_ * yy > 0)).astype(float)))  # corner arcs
    filts.append(zn(np.exp(-(rad - 0.7) ** 2 / (2 * 0.15 ** 2))))    # annulus
    assert len(filts) == 31
    pe_w = np.zeros((D, 256), f32)
    for i, fl in enumerate(filts):
        pe_w[F[i], :] = fl.reshape(256)
    F0 = F[0]; FG = F[1:5]; FR = F[5:9]
    FGC = [F[9 + 2 * i] for i in range(4)]; FGS = [F[10 + 2 * i] for i in range(4)]
    FTEX = F[17:23]; FCS = F[23]; FCURV = F[24:31]

    # ---------------- anatomical regions on the 14x14 grid ----------------
    rr = np.arange(14)[:, None] + np.zeros((1, 14)); cc = np.arange(14)[None, :] + np.zeros((14, 1))
    y = rr + 0.5; x = cc - 6.5
    IN = (np.abs(x) <= 0.95 * y + 0.5) & (np.sqrt(x * x + y * y) <= 13.6)

    def box(r0, r1, c0, c1):
        m = np.zeros((14, 14), bool)
        m[r0:r1 + 1, c0:c1 + 1] = True
        return m & IN

    dy = y - 7.0; dx = x; rho = np.sqrt(dx * dx + dy * dy)
    ring = (rho >= 2.4) & (rho <= 3.9)
    regions = {
        # apical: centre column vs immediate flanks, identical rows (ventricular level)
        "C": box(3, 7, 6, 7), "L": box(3, 7, 4, 5), "R": box(3, 7, 8, 9),
        # wide ventricular band: position-tolerant chamber counting
        "WIDE": box(4, 7, 3, 10),
        # safe central interior (away from the narrow apex and sector edges)
        "CEN": box(4, 5, 4, 9) | box(6, 10, 3, 10),
        "VP": box(7, 8, 3, 10), "APX": box(1, 3, 5, 8),
        "AOR": box(7, 9, 8, 10), "AOL": box(7, 9, 3, 5),
        "ASL": box(5, 10, 3, 10),
        "DISK": (rho < 1.9) & IN,
        "RL": ring & (dx < 0) & (np.abs(dx) > np.abs(dy)), "RR": ring & (dx > 0) & (np.abs(dx) > np.abs(dy)),
        # big quadrants around the image centre (scale/shift tolerant curvature quadrupole)
        "QUL": box(3, 6, 3, 6), "QUR": box(3, 6, 7, 10), "QLL": box(7, 10, 3, 6), "QLR": box(7, 10, 7, 10),
        "OUT": (rho >= 4.6) & (rho <= 6.2) & IN,
        "PVAL": box(5, 8, 7, 10), "PNEAR": box(1, 3, 0, 13),
    }
    REGD = {n: take(1)[0] for n in regions}

    # ---------------- decision spec (region means of channels) ----------------
    BR, OV, OH, D1, D2, MO, ASY, VV, VH, VW = range(NCH)

    def g(reg, ch):
        return {(reg, ch): 1.0}

    def comb(*terms):
        o = {}
        for c, e in terms:
            for k, v in e.items():
                o[k] = o.get(k, 0.0) + c * v
        return o

    def sub(a, b):
        return comb((1.0, a), (-1.0, b))

    cL = sub(g("C", BR), g("L", BR)); cR = sub(g("C", BR), g("R", BR))
    qL = sub(g("RL", BR), g("DISK", BR)); qR = sub(g("RR", BR), g("DISK", BR))
    feats = [
        # family cue: vertical walls / vertical cavities minus horizontal layers / horizontal cavities
        ("fam", "lin", comb((1, g("CEN", OV)), (-1, g("CEN", OH)), (1, g("CEN", VV)), (-1, g("CEN", VH))), None),
        ("eref", "lin", comb((1, g("CEN", OV)), (1, g("CEN", OH)), (1, g("CEN", VV)), (1, g("CEN", VH))), None),
        # central septum flanked by dark cavities on BOTH sides (A4C +, A2C/A3C -)
        ("us", "softmin", cL, cR),
        ("uo", "lin", comb((1, g("C", OV)), (-.5, g("L", OV)), (-.5, g("R", OV))), None),
        # position-tolerant chamber count: laterally bounded dark cavities anywhere in the band
        ("tvw", "lin", g("WIDE", VW), None),
        ("apmo", "lin", sub(g("VP", MO), g("APX", MO)), None),
        # mirror-antisymmetric basal cues (zero for symmetric views) -> A3C outflow tract
        ("ao", "lin", sub(g("AOR", BR), g("AOL", BR)), None),
        ("aoo", "lin", comb((1, g("AOR", D2)), (-1, g("AOR", D1)), (1, g("AOL", D2)), (-1, g("AOL", D1))), None),
        ("asym", "lin", g("ASL", ASY), None),
        ("bref", "lin", g("CEN", BR), None),               # gain reference for offsets
        # short-axis ring: lateral walls around a central cavity + curved-wall quadrupole
        ("pslr", "softmin", qL, qR),
        ("psd", "lin", comb((.25, g("QUL", D1)), (-.25, g("QUL", D2)), (.25, g("QLR", D1)), (-.25, g("QLR", D2)),
                            (-.25, g("QUR", D1)), (.25, g("QUR", D2)), (-.25, g("QLL", D1)), (.25, g("QLL", D2))), None),
        # global tilt of the wall pattern: oblique long-axis layers (PLAX) vs closed ring (PSAX)
        ("pt", "abs", sub(g("CEN", D1), g("CEN", D2)), None),
        ("dsum", "lin", comb((1, g("CEN", D1)), (1, g("CEN", D2))), None),
        ("psmo", "lin", sub(g("DISK", MO), g("OUT", MO)), None),
        ("plmo", "lin", sub(g("PVAL", MO), g("PNEAR", MO)), None),
    ]
    pset = set()
    for _, _, a, b in feats:
        pset.update(a.keys())
        if b is not None:
            pset.update(b.keys())
    pairs = sorted(pset)
    RQ = take(len(pairs)); RG = take(len(pairs))
    pidx = {p: k for k, p in enumerate(pairs)}
    INT = {f[0]: take(1)[0] for f in feats}

    def todims(e):
        return {RG[pidx[k]]: v for k, v in e.items()}

    # ---------------- positional encodings ----------------
    pos_s = np.zeros((196, D), f32); pos_t = np.zeros((16, D), f32)
    for r in range(14):
        for c in range(14):
            p = r * 14 + c
            pos_s[p, ROW[r]] = 1.0; pos_s[p, COL[c]] = 1.0
            for n, m in regions.items():
                if m[r, c]:
                    pos_s[p, REGD[n]] = 1.0
    for t in range(16):
        pos_t[t, TIME[t]] = 1.0

    # ---------------- block containers & helpers ----------------
    def new_block():
        return dict(tq=np.zeros((3 * D, D), f32), tqb=np.zeros(3 * D, f32),
                    tp=np.zeros((D, D), f32), tpb=np.zeros(D, f32),
                    sq=np.zeros((3 * D, D), f32), sqb=np.zeros(3 * D, f32),
                    sp=np.zeros((D, D), f32), spb=np.zeros(D, f32),
                    w1=np.zeros((DF, D), f32), b1=np.zeros(DF, f32),
                    w2=np.zeros((D, DF), f32), b2=np.zeros(D, f32), n=0)

    blocks = [new_block() for _ in range(NL)]

    def unit(b, inp, bias, outs):
        i = b["n"]; b["n"] += 1
        assert i < DF
        for d, c in inp.items():
            b["w1"][i, d] += c
        b["b1"][i] += bias
        for d, c in outs.items():
            b["w2"][d, i] += c

    def relu(b, inp, out, w=1.0, S=100.0):               # out += w*relu(inp.x)  (sharp GELU)
        unit(b, {d: c * S for d, c in inp.items()}, 0.0, {out: w / S})

    def absv(b, inp, out, w=1.0, S=100.0):
        relu(b, inp, out, w, S)
        relu(b, {d: -c for d, c in inp.items()}, out, w, S)

    def linu(b, inp, out, w=1.0):                        # exact: gelu(z)-gelu(-z)=z
        unit(b, dict(inp), 0.0, {out: w})
        unit(b, {d: -c for d, c in inp.items()}, 0.0, {out: -w})

    A = 12.0   # one-hot matching gives logit A^2/8 = 18 per matched coordinate

    def pos_head(Wq, h, row_fn, col_fn):
        for i in range(14):
            Wq[384 + h * DH + i, ROW[i]] = A
            Wq[384 + h * DH + 14 + i, COL[i]] = A
        for r in range(14):
            for tgt, w in row_fn(r):
                Wq[h * DH + tgt, ROW[r]] += A * w
        for c in range(14):
            for tgt, w in col_fn(c):
                Wq[h * DH + 14 + tgt, COL[c]] += A * w

    def shift(d):
        return lambda i: [(min(max(i + d, 0), 13), 1.0)]

    def two(d):
        return lambda i: [(min(max(i - d, 0), 13), 1.0), (min(max(i + d, 0), 13), 1.0)]

    rho_n = 1.0 - math.log(2.0) / 18.0

    def binom(i):
        o = [(i, 1.0)]
        if i - 1 >= 0: o.append((i - 1, rho_n))
        if i + 1 <= 13: o.append((i + 1, rho_n))
        return o

    def setv(Wq, h, j, src):
        for d, c in src.items():
            Wq[768 + h * DH + j, d] += c

    def setp(Pw, dst, h, j):
        Pw[dst, h * DH + j] += 1.0

    # ================= BLOCK 0 =================
    b = blocks[0]
    for j in range(5):                                   # temporal: uniform -> temporal mean
        setv(b["tq"], 0, j, {F[j]: 1.0}); setp(b["tp"], TM[j], 0, j)
    nb = [(shift(-1), shift(0), U), (shift(1), shift(0), DN), (shift(0), shift(-1), LF),
          (shift(0), shift(1), RT_), (shift(0), lambda c: [(13 - c, 1.0)], MIR)]
    for h, (rf, cf, dst) in enumerate(nb):               # spatial: 4-neighbours + mirror
        pos_head(b["sq"], h, rf, cf)
        setv(b["sq"], h, 0, {TM[0]: 1.0}); setp(b["sp"], dst, h, 0)
    setv(b["sq"], 5, 0, {TM[0]: 1.0}); setp(b["sp"], GLOB, 5, 0)   # uniform head: global gain
    for i in range(4):
        absv(b, {FG[i]: 1.0}, EO[i], 1.0)
        relu(b, {FR[i]: 1.0}, EO[i], 1.0)
        absv(b, {FGC[i]: 1.0}, EO[i], 0.5)
        absv(b, {FGS[i]: 1.0}, EO[i], 0.5)
        absv(b, {FG[i]: 1.0, TM[1 + i]: -1.0}, MOT, 0.25)
    for d_ in FTEX:
        absv(b, {d_: 1.0}, TEX, 1.0 / 6.0)
    absv(b, {FCS: 1.0}, TEX, 0.5)
    for d_ in FCURV:
        absv(b, {d_: 1.0}, TEX, 0.5 / 7.0)
    relu(b, {F0: 1.0, TM[0]: -1.0, GLOB: -0.1}, MOT)      # |x(t)-mean_t x| with gain-scaled dead zone
    relu(b, {F0: -1.0, TM[0]: 1.0, GLOB: -0.1}, MOT)
    relu(b, {TM[0]: 1.0, LF: -0.5, RT_: -0.5}, PV)        # bright vertical wall at patch scale
    relu(b, {TM[0]: 1.0, U: -0.5, DN: -0.5}, PH)          # bright horizontal layer
    relu(b, {LF: 0.5, RT_: 0.5, TM[0]: -1.0}, DVV1)       # narrow dark chamber between two walls
    absv(b, {TM[0]: 1.0, MIR: -1.0}, AS)                  # left-right asymmetry

    # ================= BLOCK 1 =================
    b = blocks[1]
    for t in range(16):                                   # temporal head 0: previous frame
        b["tq"][max(t - 1, 0), TIME[t]] = A
        b["tq"][384 + t, TIME[t]] = A
    for j in range(5):
        setv(b["tq"], 0, j, {F[j]: 1.0}); setp(b["tp"], PREV[j], 0, j)
    b["tqb"][1 * DH] = 8.0; b["tq"][384 + 1 * DH, F0] = 40.0     # head 1: soft-max over cycle
    setv(b["tq"], 1, 0, {F0: 1.0}); setp(b["tp"], MAXT, 1, 0)
    b["tqb"][2 * DH] = 8.0; b["tq"][384 + 2 * DH, F0] = -40.0    # head 2: soft-min over cycle
    setv(b["tq"], 2, 0, {F0: 1.0}); setp(b["tp"], MINT, 2, 0)
    nb = [(shift(-1), shift(-1), UL), (shift(-1), shift(1), UR), (shift(1), shift(-1), DL),
          (shift(1), shift(1), DR), (shift(0), two(2), LR2), (two(2), shift(0), UD2)]
    for h, (rf, cf, dst) in enumerate(nb):
        pos_head(b["sq"], h, rf, cf)
        setv(b["sq"], h, 0, {TM[0]: 1.0}); setp(b["sp"], dst, h, 0)
    relu(b, {F0: 1.0, PREV[0]: -1.0, GLOB: -0.1}, VEL)
    relu(b, {F0: -1.0, PREV[0]: 1.0, GLOB: -0.1}, VEL)
    for i in range(4):
        absv(b, {FG[i]: 1.0, PREV[1 + i]: -1.0}, VEL, 0.25)
    relu(b, {TM[0]: 1.0, UL: -0.5, DR: -0.5}, PD1)        # wall with normal (1,1)
    relu(b, {TM[0]: 1.0, UR: -0.5, DL: -0.5}, PD2)        # wall with normal (1,-1)
    relu(b, {TM[0]: 1.0, LR2: -1.0}, PV2)
    relu(b, {TM[0]: 1.0, UD2: -1.0}, PH2)
    relu(b, {LR2: 1.0, TM[0]: -1.0}, DVV)                 # dark cavity bounded laterally (apical chamber)
    relu(b, {UD2: 1.0, TM[0]: -1.0}, DVH)                 # dark cavity bounded above/below (long-axis layer)

    # ================= BLOCK 2 =================
    b = blocks[2]
    chan = [
        {TM[0]: 1.0, TEX: 1.0},                           # BR  tissue brightness
        {EO[0]: 1.0, PV: 1.0, PV2: 0.5},                  # OV  vertical walls
        {EO[2]: 1.0, PH: 1.0, PH2: 0.5},                  # OH  horizontal walls
        {EO[1]: 1.0, PD1: 1.0},                           # D1
        {EO[3]: 1.0, PD2: 1.0},                           # D2
        {MOT: 1.0, VEL: 1.0, MAXT: 0.5, MINT: -0.5},      # MO  cardiac-cycle motion
        {AS: 1.0},                                        # ASY
        {DVV: 1.0},                                       # VV  vertical dark chamber (scale 2)
        {DVH: 1.0},                                       # VH  horizontal dark chamber
        {DVV: 1.0, DVV1: 1.0},                            # VW  chamber-count channel (scales 1+2)
    ]
    for j, src in enumerate(chan):                        # temporal: uniform mean over cycle
        setv(b["tq"], 0, j, src); setp(b["tp"], CH[j], 0, j)
    pos_head(b["sq"], 0, binom, binom)                    # spatial: 3x3 binomial smoothing
    for j in range(NCH):
        setv(b["sq"], 0, j, {CH[j]: 1.0}); setp(b["sp"], SCH[j], 0, j)
    S2, CG = 100.0, 8.0
    for k, (reg, ch) in enumerate(pairs):                 # MLP: region-gated channel
        n = max(int(regions[reg].sum()), 1)
        unit(b, {SCH[ch]: S2, REGD[reg]: S2 * CG}, -S2 * CG, {RQ[k]: (196.0 / n) / S2})

    # ================= BLOCK 3 =================
    b = blocks[3]
    for k in range(len(pairs)):                           # spatial: uniform -> region means
        b["sq"][768 + k, RQ[k]] = 1.0
        b["sp"][RG[k], k] = 1.0
    for name, kind, a, bb in feats:
        o = INT[name]
        if kind == "lin":
            linu(b, todims(a), o)
        elif kind == "abs":
            absv(b, todims(a), o)
        elif kind == "min":
            linu(b, todims(a), o)
            relu(b, todims(sub(a, bb)), o, -1.0)
        else:                                             # 0.5*min + 0.5*mean
            linu(b, todims(a), o, 0.75)
            linu(b, todims(bb), o, 0.25)
            relu(b, todims(sub(a, bb)), o, -0.5)

    # ================= BLOCK 4 (hierarchical class scores) =================
    # family (3-level on anisotropy fam/eref): apical > -0.02 ; PSAX in (-0.16,-0.02) ; PLAX < -0.16
    #   apical: 3*fam + 0.0825*eref     PSAX: -1.125*fam     PLAX: -3*fam - 0.30*eref
    # apical:  uu = us+uo-0.30*bref + 2*(tvw-0.33*bref) (A4C),  w = .5ao+aoo+asym-.53*bref (A3C vs A2C)
    # parast.: p  = .5*pslr + 2*psd - .5*(asym-.45*bref) - (pt-0.12*dsum)   (PSAX vs PLAX)
    b = blocks[4]
    cls_lin = [
        {"fam": 3.0, "eref": .0825, "apmo": .25, "us": -1, "uo": -1, "tvw": -2,
         "ao": -.5, "aoo": -1, "asym": -1, "bref": 1.49},                                  # A2C
        {"fam": 3.0, "eref": .0825, "apmo": .25, "us": -1, "uo": -1, "tvw": -2,
         "ao": .5, "aoo": 1, "asym": 1, "bref": .43},                                      # A3C
        {"fam": 3.0, "eref": .0825, "apmo": .25, "us": 1, "uo": 1, "tvw": 2,
         "bref": -.96},                                                                    # A4C
        {"fam": -1.125, "psmo": .25, "pslr": .5, "psd": 2, "pt": -1, "dsum": .12,
         "asym": -.5, "bref": .225},                                                       # PSAX
        {"fam": -3.0, "eref": -.30, "plmo": .25, "pslr": -.5, "psd": -2, "pt": 1, "dsum": -.12,
         "asym": .5, "bref": -.225},                                                       # PLAX
    ]
    for c in range(5):
        linu(b, {INT[n]: float(w) for n, w in cls_lin[c].items()}, CLS[c])

    # ---------------- head: centred, equal-scale readout ----------------
    hw = np.zeros((5, D), f32)
    for c in range(5):
        for j in range(5):
            hw[c, CLS[j]] = 12.0 * ((1.0 if c == j else 0.0) - 0.2)

    W = {"pos_spatial": pos_s, "pos_temporal": pos_t,
         "patch_embed.weight": pe_w, "patch_embed.bias": np.zeros(D, f32)}
    for i, b in enumerate(blocks):
        p = "blocks.%d." % i
        W[p + "attn_temporal.qkv.weight"] = b["tq"]; W[p + "attn_temporal.qkv.bias"] = b["tqb"]
        W[p + "attn_temporal.proj.weight"] = b["tp"]; W[p + "attn_temporal.proj.bias"] = b["tpb"]
        W[p + "attn_spatial.qkv.weight"] = b["sq"]; W[p + "attn_spatial.qkv.bias"] = b["sqb"]
        W[p + "attn_spatial.proj.weight"] = b["sp"]; W[p + "attn_spatial.proj.bias"] = b["spb"]
        W[p + "fc1.weight"] = b["w1"]; W[p + "fc1.bias"] = b["b1"]
        W[p + "fc2.weight"] = b["w2"]; W[p + "fc2.bias"] = b["b2"]
    W["heads.views.weight"] = hw
    W["heads.views.bias"] = np.zeros(5, f32)
    return {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in W.items()}
```

</details>

## Round 5

<details><summary>Prompt</summary>

Results of round 4 (you have 1 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `views`: balanced accuracy 0.463 (chance 0.200), accuracy 0.463
class            recall    clips you assigned to it
A2C               0.333                          51
A3C               0.417                          46
A4C               0.417                          74
PSAX Mitral       0.583                          84
PLAX Standard     0.567                          45
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        20             9            25             6             0
A3C                        10            25            16             9             0
A4C                        16             8            25            11             0
PSAX Mitral                 5             2             7            35            11
PLAX Standard               0             2             1            23            34

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import math
import numpy as np


def build_weights():
    f32 = np.float32
    D, DF, DH, NL = 384, 1536, 64, 12

    # ---------------- residual-stream layout ----------------
    ptr = [0]

    def take(k):
        s = ptr[0]
        ptr[0] += k
        assert ptr[0] <= D
        return list(range(s, s + k))

    F = take(31)                       # raw within-patch filter responses
    ROW = take(14); COL = take(14)     # one-hot spatial coordinates
    TIME = take(16)                    # one-hot frame index
    TM = take(5)                       # temporal mean of [mean, 4 gradients]
    U, DN, LF, RT_, MIR, GLOB = take(6)  # neighbour / mirror / global intensity
    EO = take(4)                       # orientation energies (normal 0,45,90,135 deg)
    TEX, MOT, PV, PH, AS = take(5)     # texture, motion amp, patch-scale ridges, asymmetry
    PREV = take(5); MAXT, MINT = take(2)
    UL, UR, DL, DR, LR2, UD2 = take(6)
    VEL, PD1, PD2, PV2, PH2 = take(5)
    DVV, DVH = take(2)                 # dark-cavity valleys: vertical chamber / horizontal chamber
    NCH = 9
    CH = take(NCH); SCH = take(NCH)    # channel maps and 3x3-smoothed channel maps
    CLS = take(5)

    # ---------------- patch filters ----------------
    lin = (np.arange(16) - 7.5) / 7.5
    yy, xx = np.meshgrid(lin, lin, indexing="ij")      # yy: down, xx: right
    rad = np.sqrt(xx ** 2 + yy ** 2)

    def zn(w):
        w = w - w.mean()
        return w / max(float(w[w > 0].sum()), 1e-9)

    filts = [np.full((16, 16), 1.0 / 256.0)]
    dirs = [(math.cos(math.radians(t)), math.sin(math.radians(t))) for t in (0, 45, 90, 135)]
    for cx, sy in dirs:                                  # odd edge filters
        d = xx * cx + yy * sy
        filts.append(zn(d * np.exp(-d * d / (2 * 0.5 ** 2))))
    for cx, sy in dirs:                                  # even ridge (bright wall) filters
        d = xx * cx + yy * sy
        filts.append(zn((1 - d * d / 0.3 ** 2) * np.exp(-d * d / (2 * 0.3 ** 2))))
    env = np.exp(-(rad ** 2) / (2 * 0.7 ** 2))
    for cx, sy in dirs:                                  # Gabor quadrature pairs
        d = xx * cx + yy * sy
        filts.append(zn(np.cos(2 * np.pi * d) * env))
        filts.append(zn(np.sin(2 * np.pi * d) * env))
    ii, jj = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    for t in [(-1.0) ** (ii + jj), (-1.0) ** jj, (-1.0) ** ii,
              (-1.0) ** (jj // 2), (-1.0) ** (ii // 2), (-1.0) ** (ii // 2 + jj // 2)]:
        filts.append(zn(t))                              # speckle / texture
    g1 = np.exp(-rad ** 2 / (2 * 0.3 ** 2)); g2 = np.exp(-rad ** 2 / (2 * 0.8 ** 2))
    filts.append(zn(g1 / g1.sum() - g2 / g2.sum()))      # centre-surround
    filts.append(zn(xx ** 2 - yy ** 2)); filts.append(zn(xx * yy))   # curvature
    for sx in (1, -1):
        for sy_ in (1, -1):
            filts.append(zn(((sx * xx > 0) & (sy_ * yy > 0)).astype(float)))  # corner arcs
    filts.append(zn(np.exp(-(rad - 0.7) ** 2 / (2 * 0.15 ** 2))))    # annulus
    assert len(filts) == 31
    pe_w = np.zeros((D, 256), f32)
    for i, fl in enumerate(filts):
        pe_w[F[i], :] = fl.reshape(256)
    F0 = F[0]; FG = F[1:5]; FR = F[5:9]
    FGC = [F[9 + 2 * i] for i in range(4)]; FGS = [F[10 + 2 * i] for i in range(4)]
    FTEX = F[17:23]; FCS = F[23]; FCURV = F[24:31]

    # ---------------- anatomical regions on the 14x14 grid ----------------
    rr = np.arange(14)[:, None] + np.zeros((1, 14)); cc = np.arange(14)[None, :] + np.zeros((14, 1))
    y = rr + 0.5; x = cc - 6.5
    IN = (np.abs(x) <= 0.95 * y + 0.5) & (np.sqrt(x * x + y * y) <= 13.6)

    def box(r0, r1, c0, c1):
        m = np.zeros((14, 14), bool)
        m[r0:r1 + 1, c0:c1 + 1] = True
        return m & IN

    dy = y - 7.0; dx = x; rho = np.sqrt(dx * dx + dy * dy)
    ring = (rho >= 2.4) & (rho <= 3.9)
    regions = {
        # apical: centre column vs immediate flanks, identical rows (ventricular level)
        "C": box(3, 7, 6, 7), "L": box(3, 7, 4, 5), "R": box(3, 7, 8, 9),
        # safe central interior (away from the narrow apex and sector edges)
        "CEN": box(4, 5, 4, 9) | box(6, 10, 3, 10),
        "VP": box(7, 8, 3, 10), "APX": box(1, 3, 5, 8),
        "AOR": box(7, 9, 8, 10), "AOL": box(7, 9, 3, 5),
        "ASL": box(5, 10, 3, 10),
        "DISK": (rho < 1.9) & IN,
        "RL": ring & (dx < 0) & (np.abs(dx) > np.abs(dy)), "RR": ring & (dx > 0) & (np.abs(dx) > np.abs(dy)),
        # big quadrants around the image centre (scale/shift tolerant curvature quadrupole)
        "QUL": box(3, 6, 3, 6), "QUR": box(3, 6, 7, 10), "QLL": box(7, 10, 3, 6), "QLR": box(7, 10, 7, 10),
        "OUT": (rho >= 4.6) & (rho <= 6.2) & IN,
        "PVAL": box(5, 8, 7, 10), "PNEAR": box(1, 3, 0, 13),
    }
    REGD = {n: take(1)[0] for n in regions}

    # ---------------- decision spec (region means of channels) ----------------
    BR, OV, OH, D1, D2, MO, ASY, VV, VH = range(NCH)

    def g(reg, ch):
        return {(reg, ch): 1.0}

    def comb(*terms):
        o = {}
        for c, e in terms:
            for k, v in e.items():
                o[k] = o.get(k, 0.0) + c * v
        return o

    def sub(a, b):
        return comb((1.0, a), (-1.0, b))

    cL = sub(g("C", BR), g("L", BR)); cR = sub(g("C", BR), g("R", BR))
    qL = sub(g("RL", BR), g("DISK", BR)); qR = sub(g("RR", BR), g("DISK", BR))
    feats = [
        # family cue: vertical walls / vertical cavities minus horizontal layers / horizontal cavities
        ("fam", "lin", comb((1, g("CEN", OV)), (-1, g("CEN", OH)), (1, g("CEN", VV)), (-1, g("CEN", VH))), None),
        ("eref", "lin", comb((1, g("CEN", OV)), (1, g("CEN", OH)), (1, g("CEN", VV)), (1, g("CEN", VH))), None),
        # central septum flanked by dark cavities on BOTH sides (A4C +, A2C/A3C -)
        ("us", "softmin", cL, cR),
        ("uo", "lin", comb((1, g("C", OV)), (-.5, g("L", OV)), (-.5, g("R", OV))), None),
        ("apmo", "lin", sub(g("VP", MO), g("APX", MO)), None),
        # mirror-antisymmetric basal cues (zero for symmetric views) -> A3C outflow tract
        ("ao", "lin", sub(g("AOR", BR), g("AOL", BR)), None),
        ("aoo", "lin", comb((1, g("AOR", D2)), (-1, g("AOR", D1)), (1, g("AOL", D2)), (-1, g("AOL", D1))), None),
        ("asym", "lin", g("ASL", ASY), None),
        ("bref", "lin", g("CEN", BR), None),               # gain reference for offsets
        # short-axis ring: lateral walls around a central cavity + curved-wall quadrupole
        ("pslr", "softmin", qL, qR),
        ("psd", "lin", comb((.25, g("QUL", D1)), (-.25, g("QUL", D2)), (.25, g("QLR", D1)), (-.25, g("QLR", D2)),
                            (-.25, g("QUR", D1)), (.25, g("QUR", D2)), (-.25, g("QLL", D1)), (.25, g("QLL", D2))), None),
        # global tilt of the wall pattern: oblique long-axis layers (PLAX) vs closed ring (PSAX)
        ("pt", "abs", sub(g("CEN", D1), g("CEN", D2)), None),
        ("dsum", "lin", comb((1, g("CEN", D1)), (1, g("CEN", D2))), None),
        ("psmo", "lin", sub(g("DISK", MO), g("OUT", MO)), None),
        ("plmo", "lin", sub(g("PVAL", MO), g("PNEAR", MO)), None),
    ]
    pset = set()
    for _, _, a, b in feats:
        pset.update(a.keys())
        if b is not None:
            pset.update(b.keys())
    pairs = sorted(pset)
    RQ = take(len(pairs)); RG = take(len(pairs))
    pidx = {p: k for k, p in enumerate(pairs)}
    INT = {f[0]: take(1)[0] for f in feats}

    def todims(e):
        return {RG[pidx[k]]: v for k, v in e.items()}

    # ---------------- positional encodings ----------------
    pos_s = np.zeros((196, D), f32); pos_t = np.zeros((16, D), f32)
    for r in range(14):
        for c in range(14):
            p = r * 14 + c
            pos_s[p, ROW[r]] = 1.0; pos_s[p, COL[c]] = 1.0
            for n, m in regions.items():
                if m[r, c]:
                    pos_s[p, REGD[n]] = 1.0
    for t in range(16):
        pos_t[t, TIME[t]] = 1.0

    # ---------------- block containers & helpers ----------------
    def new_block():
        return dict(tq=np.zeros((3 * D, D), f32), tqb=np.zeros(3 * D, f32),
                    tp=np.zeros((D, D), f32), tpb=np.zeros(D, f32),
                    sq=np.zeros((3 * D, D), f32), sqb=np.zeros(3 * D, f32),
                    sp=np.zeros((D, D), f32), spb=np.zeros(D, f32),
                    w1=np.zeros((DF, D), f32), b1=np.zeros(DF, f32),
                    w2=np.zeros((D, DF), f32), b2=np.zeros(D, f32), n=0)

    blocks = [new_block() for _ in range(NL)]

    def unit(b, inp, bias, outs):
        i = b["n"]; b["n"] += 1
        assert i < DF
        for d, c in inp.items():
            b["w1"][i, d] += c
        b["b1"][i] += bias
        for d, c in outs.items():
            b["w2"][d, i] += c

    def relu(b, inp, out, w=1.0, S=100.0):               # out += w*relu(inp.x)  (sharp GELU)
        unit(b, {d: c * S for d, c in inp.items()}, 0.0, {out: w / S})

    def absv(b, inp, out, w=1.0, S=100.0):
        relu(b, inp, out, w, S)
        relu(b, {d: -c for d, c in inp.items()}, out, w, S)

    def linu(b, inp, out, w=1.0):                        # exact: gelu(z)-gelu(-z)=z
        unit(b, dict(inp), 0.0, {out: w})
        unit(b, {d: -c for d, c in inp.items()}, 0.0, {out: -w})

    A = 12.0   # one-hot matching gives logit A^2/8 = 18 per matched coordinate

    def pos_head(Wq, h, row_fn, col_fn):
        for i in range(14):
            Wq[384 + h * DH + i, ROW[i]] = A
            Wq[384 + h * DH + 14 + i, COL[i]] = A
        for r in range(14):
            for tgt, w in row_fn(r):
                Wq[h * DH + tgt, ROW[r]] += A * w
        for c in range(14):
            for tgt, w in col_fn(c):
                Wq[h * DH + 14 + tgt, COL[c]] += A * w

    def shift(d):
        return lambda i: [(min(max(i + d, 0), 13), 1.0)]

    def two(d):
        return lambda i: [(min(max(i - d, 0), 13), 1.0), (min(max(i + d, 0), 13), 1.0)]

    rho_n = 1.0 - math.log(2.0) / 18.0

    def binom(i):
        o = [(i, 1.0)]
        if i - 1 >= 0: o.append((i - 1, rho_n))
        if i + 1 <= 13: o.append((i + 1, rho_n))
        return o

    def setv(Wq, h, j, src):
        for d, c in src.items():
            Wq[768 + h * DH + j, d] += c

    def setp(Pw, dst, h, j):
        Pw[dst, h * DH + j] += 1.0

    # ================= BLOCK 0 =================
    b = blocks[0]
    for j in range(5):                                   # temporal: uniform -> temporal mean
        setv(b["tq"], 0, j, {F[j]: 1.0}); setp(b["tp"], TM[j], 0, j)
    nb = [(shift(-1), shift(0), U), (shift(1), shift(0), DN), (shift(0), shift(-1), LF),
          (shift(0), shift(1), RT_), (shift(0), lambda c: [(13 - c, 1.0)], MIR)]
    for h, (rf, cf, dst) in enumerate(nb):               # spatial: 4-neighbours + mirror
        pos_head(b["sq"], h, rf, cf)
        setv(b["sq"], h, 0, {TM[0]: 1.0}); setp(b["sp"], dst, h, 0)
    setv(b["sq"], 5, 0, {TM[0]: 1.0}); setp(b["sp"], GLOB, 5, 0)   # uniform head: global gain
    for i in range(4):
        absv(b, {FG[i]: 1.0}, EO[i], 1.0)
        relu(b, {FR[i]: 1.0}, EO[i], 1.0)
        absv(b, {FGC[i]: 1.0}, EO[i], 0.5)
        absv(b, {FGS[i]: 1.0}, EO[i], 0.5)
        absv(b, {FG[i]: 1.0, TM[1 + i]: -1.0}, MOT, 0.25)
    for d_ in FTEX:
        absv(b, {d_: 1.0}, TEX, 1.0 / 6.0)
    absv(b, {FCS: 1.0}, TEX, 0.5)
    for d_ in FCURV:
        absv(b, {d_: 1.0}, TEX, 0.5 / 7.0)
    relu(b, {F0: 1.0, TM[0]: -1.0, GLOB: -0.1}, MOT)      # |x(t)-mean_t x| with gain-scaled dead zone
    relu(b, {F0: -1.0, TM[0]: 1.0, GLOB: -0.1}, MOT)
    relu(b, {TM[0]: 1.0, LF: -0.5, RT_: -0.5}, PV)        # bright vertical wall at patch scale
    relu(b, {TM[0]: 1.0, U: -0.5, DN: -0.5}, PH)          # bright horizontal layer
    absv(b, {TM[0]: 1.0, MIR: -1.0}, AS)                  # left-right asymmetry

    # ================= BLOCK 1 =================
    b = blocks[1]
    for t in range(16):                                   # temporal head 0: previous frame
        b["tq"][max(t - 1, 0), TIME[t]] = A
        b["tq"][384 + t, TIME[t]] = A
    for j in range(5):
        setv(b["tq"], 0, j, {F[j]: 1.0}); setp(b["tp"], PREV[j], 0, j)
    b["tqb"][1 * DH] = 8.0; b["tq"][384 + 1 * DH, F0] = 40.0     # head 1: soft-max over cycle
    setv(b["tq"], 1, 0, {F0: 1.0}); setp(b["tp"], MAXT, 1, 0)
    b["tqb"][2 * DH] = 8.0; b["tq"][384 + 2 * DH, F0] = -40.0    # head 2: soft-min over cycle
    setv(b["tq"], 2, 0, {F0: 1.0}); setp(b["tp"], MINT, 2, 0)
    nb = [(shift(-1), shift(-1), UL), (shift(-1), shift(1), UR), (shift(1), shift(-1), DL),
          (shift(1), shift(1), DR), (shift(0), two(2), LR2), (two(2), shift(0), UD2)]
    for h, (rf, cf, dst) in enumerate(nb):
        pos_head(b["sq"], h, rf, cf)
        setv(b["sq"], h, 0, {TM[0]: 1.0}); setp(b["sp"], dst, h, 0)
    relu(b, {F0: 1.0, PREV[0]: -1.0, GLOB: -0.1}, VEL)
    relu(b, {F0: -1.0, PREV[0]: 1.0, GLOB: -0.1}, VEL)
    for i in range(4):
        absv(b, {FG[i]: 1.0, PREV[1 + i]: -1.0}, VEL, 0.25)
    relu(b, {TM[0]: 1.0, UL: -0.5, DR: -0.5}, PD1)        # wall with normal (1,1)
    relu(b, {TM[0]: 1.0, UR: -0.5, DL: -0.5}, PD2)        # wall with normal (1,-1)
    relu(b, {TM[0]: 1.0, LR2: -1.0}, PV2)
    relu(b, {TM[0]: 1.0, UD2: -1.0}, PH2)
    relu(b, {LR2: 1.0, TM[0]: -1.0}, DVV)                 # dark cavity bounded laterally (apical chamber)
    relu(b, {UD2: 1.0, TM[0]: -1.0}, DVH)                 # dark cavity bounded above/below (long-axis layer)

    # ================= BLOCK 2 =================
    b = blocks[2]
    chan = [
        {TM[0]: 1.0, TEX: 1.0},                           # BR  tissue brightness
        {EO[0]: 1.0, PV: 1.0, PV2: 0.5},                  # OV  vertical walls
        {EO[2]: 1.0, PH: 1.0, PH2: 0.5},                  # OH  horizontal walls
        {EO[1]: 1.0, PD1: 1.0},                           # D1
        {EO[3]: 1.0, PD2: 1.0},                           # D2
        {MOT: 1.0, VEL: 1.0, MAXT: 0.5, MINT: -0.5},      # MO  cardiac-cycle motion
        {AS: 1.0},                                        # ASY
        {DVV: 1.0},                                       # VV  vertical dark chamber
        {DVH: 1.0},                                       # VH  horizontal dark chamber
    ]
    for j, src in enumerate(chan):                        # temporal: uniform mean over cycle
        setv(b["tq"], 0, j, src); setp(b["tp"], CH[j], 0, j)
    pos_head(b["sq"], 0, binom, binom)                    # spatial: 3x3 binomial smoothing
    for j in range(NCH):
        setv(b["sq"], 0, j, {CH[j]: 1.0}); setp(b["sp"], SCH[j], 0, j)
    S2, CG = 100.0, 8.0
    for k, (reg, ch) in enumerate(pairs):                 # MLP: region-gated channel
        n = max(int(regions[reg].sum()), 1)
        unit(b, {SCH[ch]: S2, REGD[reg]: S2 * CG}, -S2 * CG, {RQ[k]: (196.0 / n) / S2})

    # ================= BLOCK 3 =================
    b = blocks[3]
    for k in range(len(pairs)):                           # spatial: uniform -> region means
        b["sq"][768 + k, RQ[k]] = 1.0
        b["sp"][RG[k], k] = 1.0
    for name, kind, a, bb in feats:
        o = INT[name]
        if kind == "lin":
            linu(b, todims(a), o)
        elif kind == "abs":
            absv(b, todims(a), o)
        elif kind == "min":
            linu(b, todims(a), o)
            relu(b, todims(sub(a, bb)), o, -1.0)
        else:                                             # 0.5*min + 0.5*mean
            linu(b, todims(a), o, 0.75)
            linu(b, todims(bb), o, 0.25)
            relu(b, todims(sub(a, bb)), o, -0.5)

    # ================= BLOCK 4 (hierarchical class scores) =================
    # family (3-level on anisotropy fam/eref): apical > -0.02 ; PSAX in (-0.16,-0.02) ; PLAX < -0.16
    #   apical: 3*fam + 0.0825*eref     PSAX: -1.125*fam     PLAX: -3*fam - 0.30*eref
    # apical:  uu = us+uo-0.35*bref (A4C if septum),  w = .5ao+aoo+asym-.53*bref (A3C vs A2C)
    # parast.: p  = .5*pslr + 2*psd - .5*(asym-.45*bref) - (pt-0.08*dsum)   (PSAX vs PLAX)
    b = blocks[4]
    cls_lin = [
        {"fam": 3.0, "eref": .0825, "apmo": .25, "us": -1, "uo": -1,
         "ao": -.5, "aoo": -1, "asym": -1, "bref": .88},                                   # A2C
        {"fam": 3.0, "eref": .0825, "apmo": .25, "us": -1, "uo": -1,
         "ao": .5, "aoo": 1, "asym": 1, "bref": -.18},                                     # A3C
        {"fam": 3.0, "eref": .0825, "apmo": .25, "us": 1, "uo": 1, "bref": -.35},          # A4C
        {"fam": -1.125, "psmo": .25, "pslr": .5, "psd": 2, "pt": -1, "dsum": .08,
         "asym": -.5, "bref": .225},                                                       # PSAX
        {"fam": -3.0, "eref": -.30, "plmo": .25, "pslr": -.5, "psd": -2, "pt": 1, "dsum": -.08,
         "asym": .5, "bref": -.225},                                                       # PLAX
    ]
    for c in range(5):
        linu(b, {INT[n]: float(w) for n, w in cls_lin[c].items()}, CLS[c])

    # ---------------- head: centred, equal-scale readout ----------------
    hw = np.zeros((5, D), f32)
    for c in range(5):
        for j in range(5):
            hw[c, CLS[j]] = 12.0 * ((1.0 if c == j else 0.0) - 0.2)

    W = {"pos_spatial": pos_s, "pos_temporal": pos_t,
         "patch_embed.weight": pe_w, "patch_embed.bias": np.zeros(D, f32)}
    for i, b in enumerate(blocks):
        p = "blocks.%d." % i
        W[p + "attn_temporal.qkv.weight"] = b["tq"]; W[p + "attn_temporal.qkv.bias"] = b["tqb"]
        W[p + "attn_temporal.proj.weight"] = b["tp"]; W[p + "attn_temporal.proj.bias"] = b["tpb"]
        W[p + "attn_spatial.qkv.weight"] = b["sq"]; W[p + "attn_spatial.qkv.bias"] = b["sqb"]
        W[p + "attn_spatial.proj.weight"] = b["sp"]; W[p + "attn_spatial.proj.bias"] = b["spb"]
        W[p + "fc1.weight"] = b["w1"]; W[p + "fc1.bias"] = b["b1"]
        W[p + "fc2.weight"] = b["w2"]; W[p + "fc2.bias"] = b["b2"]
    W["heads.views.weight"] = hw
    W["heads.views.bias"] = np.zeros(5, f32)
    return {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in W.items()}
```

**What round 4 showed and what I changed.** With one revision left I consolidated to the scoring pieces that held up across rounds rather than trying anything new.

- **Chamber-count cue removed.** With `tvw` the A4C test passed 51% of true A4C against 46% of A2C, worse than the plain septum cue in round 2 (70% against 53%). It is gone, along with its extra channel and neighbour unit. The septum offset goes to 0.35 × brightness, a small step from the 0.30 used in round 2, because A4C was over-predicted then.
- **A3C-vs-A2C threshold kept at 0.53.** It was balanced in round 4: 69% of true A2C and 71% of true A3C landed on the right side among clips sent to either.
- **Tilt cue kept, recentred.** It was roughly neutral on PSAX-vs-PLAX accuracy (about 67% both with and without) but its offset pulled predictions toward PSAX (84 assigned, including 26 apical clips). I reduced its offset from 0.12 to 0.08 to rebalance; that value is an estimate, not a measured optimum.
- **Family split unchanged.** It has been stable at about 86–89% each way for three rounds.

This exact combination has not been run. The cue set matches round 2 (0.470) apart from the A3C/A2C threshold, which roughly doubled A2C recall in rounds 3–4, and the tilt cue. I expect something in the high 0.4s, and the A4C-versus-A2C separation remains the weakest part of the design.


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.487 (chance 0.200), accuracy 0.487
class            recall    clips you assigned to it
A2C               0.350                          45
A3C               0.383                          44
A4C               0.500                          81
PSAX Mitral       0.550                          74
PLAX Standard     0.650                          56
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        21            10            25             4             0
A3C                        10            23            17             9             1
A4C                        12             8            30            10             0
PSAX Mitral                 2             2             7            33            16
PLAX Standard               0             1             2            18            39
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import math
import numpy as np


def build_weights():
    f32 = np.float32
    D, DF, DH, NL = 384, 1536, 64, 12

    # ---------------- residual-stream layout ----------------
    ptr = [0]

    def take(k):
        s = ptr[0]
        ptr[0] += k
        assert ptr[0] <= D
        return list(range(s, s + k))

    F = take(31)                       # raw within-patch filter responses
    ROW = take(14); COL = take(14)     # one-hot spatial coordinates
    TIME = take(16)                    # one-hot frame index
    TM = take(5)                       # temporal mean of [mean, 4 gradients]
    U, DN, LF, RT_, MIR, GLOB = take(6)  # neighbour / mirror / global intensity
    EO = take(4)                       # orientation energies (normal 0,45,90,135 deg)
    TEX, MOT, PV, PH, AS = take(5)     # texture, motion amp, patch-scale ridges, asymmetry
    PREV = take(5); MAXT, MINT = take(2)
    UL, UR, DL, DR, LR2, UD2 = take(6)
    VEL, PD1, PD2, PV2, PH2 = take(5)
    DVV, DVH = take(2)                 # dark-cavity valleys: vertical chamber / horizontal chamber
    NCH = 9
    CH = take(NCH); SCH = take(NCH)    # channel maps and 3x3-smoothed channel maps
    CLS = take(5)

    # ---------------- patch filters ----------------
    lin = (np.arange(16) - 7.5) / 7.5
    yy, xx = np.meshgrid(lin, lin, indexing="ij")      # yy: down, xx: right
    rad = np.sqrt(xx ** 2 + yy ** 2)

    def zn(w):
        w = w - w.mean()
        return w / max(float(w[w > 0].sum()), 1e-9)

    filts = [np.full((16, 16), 1.0 / 256.0)]
    dirs = [(math.cos(math.radians(t)), math.sin(math.radians(t))) for t in (0, 45, 90, 135)]
    for cx, sy in dirs:                                  # odd edge filters
        d = xx * cx + yy * sy
        filts.append(zn(d * np.exp(-d * d / (2 * 0.5 ** 2))))
    for cx, sy in dirs:                                  # even ridge (bright wall) filters
        d = xx * cx + yy * sy
        filts.append(zn((1 - d * d / 0.3 ** 2) * np.exp(-d * d / (2 * 0.3 ** 2))))
    env = np.exp(-(rad ** 2) / (2 * 0.7 ** 2))
    for cx, sy in dirs:                                  # Gabor quadrature pairs
        d = xx * cx + yy * sy
        filts.append(zn(np.cos(2 * np.pi * d) * env))
        filts.append(zn(np.sin(2 * np.pi * d) * env))
    ii, jj = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    for t in [(-1.0) ** (ii + jj), (-1.0) ** jj, (-1.0) ** ii,
              (-1.0) ** (jj // 2), (-1.0) ** (ii // 2), (-1.0) ** (ii // 2 + jj // 2)]:
        filts.append(zn(t))                              # speckle / texture
    g1 = np.exp(-rad ** 2 / (2 * 0.3 ** 2)); g2 = np.exp(-rad ** 2 / (2 * 0.8 ** 2))
    filts.append(zn(g1 / g1.sum() - g2 / g2.sum()))      # centre-surround
    filts.append(zn(xx ** 2 - yy ** 2)); filts.append(zn(xx * yy))   # curvature
    for sx in (1, -1):
        for sy_ in (1, -1):
            filts.append(zn(((sx * xx > 0) & (sy_ * yy > 0)).astype(float)))  # corner arcs
    filts.append(zn(np.exp(-(rad - 0.7) ** 2 / (2 * 0.15 ** 2))))    # annulus
    assert len(filts) == 31
    pe_w = np.zeros((D, 256), f32)
    for i, fl in enumerate(filts):
        pe_w[F[i], :] = fl.reshape(256)
    F0 = F[0]; FG = F[1:5]; FR = F[5:9]
    FGC = [F[9 + 2 * i] for i in range(4)]; FGS = [F[10 + 2 * i] for i in range(4)]
    FTEX = F[17:23]; FCS = F[23]; FCURV = F[24:31]

    # ---------------- anatomical regions on the 14x14 grid ----------------
    rr = np.arange(14)[:, None] + np.zeros((1, 14)); cc = np.arange(14)[None, :] + np.zeros((14, 1))
    y = rr + 0.5; x = cc - 6.5
    IN = (np.abs(x) <= 0.95 * y + 0.5) & (np.sqrt(x * x + y * y) <= 13.6)

    def box(r0, r1, c0, c1):
        m = np.zeros((14, 14), bool)
        m[r0:r1 + 1, c0:c1 + 1] = True
        return m & IN

    dy = y - 7.0; dx = x; rho = np.sqrt(dx * dx + dy * dy)
    ring = (rho >= 2.4) & (rho <= 3.9)
    regions = {
        # apical: centre column vs immediate flanks, identical rows (ventricular level)
        "C": box(3, 7, 6, 7), "L": box(3, 7, 4, 5), "R": box(3, 7, 8, 9),
        # safe central interior (away from the narrow apex and sector edges)
        "CEN": box(4, 5, 4, 9) | box(6, 10, 3, 10),
        "VP": box(7, 8, 3, 10), "APX": box(1, 3, 5, 8),
        "AOR": box(7, 9, 8, 10), "AOL": box(7, 9, 3, 5),
        "ASL": box(5, 10, 3, 10),
        "DISK": (rho < 1.9) & IN,
        "RL": ring & (dx < 0) & (np.abs(dx) > np.abs(dy)), "RR": ring & (dx > 0) & (np.abs(dx) > np.abs(dy)),
        # big quadrants around the image centre (scale/shift tolerant curvature quadrupole)
        "QUL": box(3, 6, 3, 6), "QUR": box(3, 6, 7, 10), "QLL": box(7, 10, 3, 6), "QLR": box(7, 10, 7, 10),
        "OUT": (rho >= 4.6) & (rho <= 6.2) & IN,
        "PVAL": box(5, 8, 7, 10), "PNEAR": box(1, 3, 0, 13),
    }
    REGD = {n: take(1)[0] for n in regions}

    # ---------------- decision spec (region means of channels) ----------------
    BR, OV, OH, D1, D2, MO, ASY, VV, VH = range(NCH)

    def g(reg, ch):
        return {(reg, ch): 1.0}

    def comb(*terms):
        o = {}
        for c, e in terms:
            for k, v in e.items():
                o[k] = o.get(k, 0.0) + c * v
        return o

    def sub(a, b):
        return comb((1.0, a), (-1.0, b))

    cL = sub(g("C", BR), g("L", BR)); cR = sub(g("C", BR), g("R", BR))
    qL = sub(g("RL", BR), g("DISK", BR)); qR = sub(g("RR", BR), g("DISK", BR))
    feats = [
        # family cue: vertical walls / vertical cavities minus horizontal layers / horizontal cavities
        ("fam", "lin", comb((1, g("CEN", OV)), (-1, g("CEN", OH)), (1, g("CEN", VV)), (-1, g("CEN", VH))), None),
        ("eref", "lin", comb((1, g("CEN", OV)), (1, g("CEN", OH)), (1, g("CEN", VV)), (1, g("CEN", VH))), None),
        # central septum flanked by dark cavities on BOTH sides (A4C +, A2C/A3C -)
        ("us", "softmin", cL, cR),
        ("uo", "lin", comb((1, g("C", OV)), (-.5, g("L", OV)), (-.5, g("R", OV))), None),
        ("apmo", "lin", sub(g("VP", MO), g("APX", MO)), None),
        # mirror-antisymmetric basal cues (zero for symmetric views) -> A3C outflow tract
        ("ao", "lin", sub(g("AOR", BR), g("AOL", BR)), None),
        ("aoo", "lin", comb((1, g("AOR", D2)), (-1, g("AOR", D1)), (1, g("AOL", D2)), (-1, g("AOL", D1))), None),
        ("asym", "lin", g("ASL", ASY), None),
        ("bref", "lin", g("CEN", BR), None),               # gain reference for offsets
        # short-axis ring: lateral walls around a central cavity + curved-wall quadrupole
        ("pslr", "softmin", qL, qR),
        ("psd", "lin", comb((.25, g("QUL", D1)), (-.25, g("QUL", D2)), (.25, g("QLR", D1)), (-.25, g("QLR", D2)),
                            (-.25, g("QUR", D1)), (.25, g("QUR", D2)), (-.25, g("QLL", D1)), (.25, g("QLL", D2))), None),
        # global tilt of the wall pattern: oblique long-axis layers (PLAX) vs closed ring (PSAX)
        ("pt", "abs", sub(g("CEN", D1), g("CEN", D2)), None),
        ("dsum", "lin", comb((1, g("CEN", D1)), (1, g("CEN", D2))), None),
        ("psmo", "lin", sub(g("DISK", MO), g("OUT", MO)), None),
        ("plmo", "lin", sub(g("PVAL", MO), g("PNEAR", MO)), None),
    ]
    pset = set()
    for _, _, a, b in feats:
        pset.update(a.keys())
        if b is not None:
            pset.update(b.keys())
    pairs = sorted(pset)
    RQ = take(len(pairs)); RG = take(len(pairs))
    pidx = {p: k for k, p in enumerate(pairs)}
    INT = {f[0]: take(1)[0] for f in feats}

    def todims(e):
        return {RG[pidx[k]]: v for k, v in e.items()}

    # ---------------- positional encodings ----------------
    pos_s = np.zeros((196, D), f32); pos_t = np.zeros((16, D), f32)
    for r in range(14):
        for c in range(14):
            p = r * 14 + c
            pos_s[p, ROW[r]] = 1.0; pos_s[p, COL[c]] = 1.0
            for n, m in regions.items():
                if m[r, c]:
                    pos_s[p, REGD[n]] = 1.0
    for t in range(16):
        pos_t[t, TIME[t]] = 1.0

    # ---------------- block containers & helpers ----------------
    def new_block():
        return dict(tq=np.zeros((3 * D, D), f32), tqb=np.zeros(3 * D, f32),
                    tp=np.zeros((D, D), f32), tpb=np.zeros(D, f32),
                    sq=np.zeros((3 * D, D), f32), sqb=np.zeros(3 * D, f32),
                    sp=np.zeros((D, D), f32), spb=np.zeros(D, f32),
                    w1=np.zeros((DF, D), f32), b1=np.zeros(DF, f32),
                    w2=np.zeros((D, DF), f32), b2=np.zeros(D, f32), n=0)

    blocks = [new_block() for _ in range(NL)]

    def unit(b, inp, bias, outs):
        i = b["n"]; b["n"] += 1
        assert i < DF
        for d, c in inp.items():
            b["w1"][i, d] += c
        b["b1"][i] += bias
        for d, c in outs.items():
            b["w2"][d, i] += c

    def relu(b, inp, out, w=1.0, S=100.0):               # out += w*relu(inp.x)  (sharp GELU)
        unit(b, {d: c * S for d, c in inp.items()}, 0.0, {out: w / S})

    def absv(b, inp, out, w=1.0, S=100.0):
        relu(b, inp, out, w, S)
        relu(b, {d: -c for d, c in inp.items()}, out, w, S)

    def linu(b, inp, out, w=1.0):                        # exact: gelu(z)-gelu(-z)=z
        unit(b, dict(inp), 0.0, {out: w})
        unit(b, {d: -c for d, c in inp.items()}, 0.0, {out: -w})

    A = 12.0   # one-hot matching gives logit A^2/8 = 18 per matched coordinate

    def pos_head(Wq, h, row_fn, col_fn):
        for i in range(14):
            Wq[384 + h * DH + i, ROW[i]] = A
            Wq[384 + h * DH + 14 + i, COL[i]] = A
        for r in range(14):
            for tgt, w in row_fn(r):
                Wq[h * DH + tgt, ROW[r]] += A * w
        for c in range(14):
            for tgt, w in col_fn(c):
                Wq[h * DH + 14 + tgt, COL[c]] += A * w

    def shift(d):
        return lambda i: [(min(max(i + d, 0), 13), 1.0)]

    def two(d):
        return lambda i: [(min(max(i - d, 0), 13), 1.0), (min(max(i + d, 0), 13), 1.0)]

    rho_n = 1.0 - math.log(2.0) / 18.0

    def binom(i):
        o = [(i, 1.0)]
        if i - 1 >= 0: o.append((i - 1, rho_n))
        if i + 1 <= 13: o.append((i + 1, rho_n))
        return o

    def setv(Wq, h, j, src):
        for d, c in src.items():
            Wq[768 + h * DH + j, d] += c

    def setp(Pw, dst, h, j):
        Pw[dst, h * DH + j] += 1.0

    # ================= BLOCK 0 =================
    b = blocks[0]
    for j in range(5):                                   # temporal: uniform -> temporal mean
        setv(b["tq"], 0, j, {F[j]: 1.0}); setp(b["tp"], TM[j], 0, j)
    nb = [(shift(-1), shift(0), U), (shift(1), shift(0), DN), (shift(0), shift(-1), LF),
          (shift(0), shift(1), RT_), (shift(0), lambda c: [(13 - c, 1.0)], MIR)]
    for h, (rf, cf, dst) in enumerate(nb):               # spatial: 4-neighbours + mirror
        pos_head(b["sq"], h, rf, cf)
        setv(b["sq"], h, 0, {TM[0]: 1.0}); setp(b["sp"], dst, h, 0)
    setv(b["sq"], 5, 0, {TM[0]: 1.0}); setp(b["sp"], GLOB, 5, 0)   # uniform head: global gain
    for i in range(4):
        absv(b, {FG[i]: 1.0}, EO[i], 1.0)
        relu(b, {FR[i]: 1.0}, EO[i], 1.0)
        absv(b, {FGC[i]: 1.0}, EO[i], 0.5)
        absv(b, {FGS[i]: 1.0}, EO[i], 0.5)
        absv(b, {FG[i]: 1.0, TM[1 + i]: -1.0}, MOT, 0.25)
    for d_ in FTEX:
        absv(b, {d_: 1.0}, TEX, 1.0 / 6.0)
    absv(b, {FCS: 1.0}, TEX, 0.5)
    for d_ in FCURV:
        absv(b, {d_: 1.0}, TEX, 0.5 / 7.0)
    relu(b, {F0: 1.0, TM[0]: -1.0, GLOB: -0.1}, MOT)      # |x(t)-mean_t x| with gain-scaled dead zone
    relu(b, {F0: -1.0, TM[0]: 1.0, GLOB: -0.1}, MOT)
    relu(b, {TM[0]: 1.0, LF: -0.5, RT_: -0.5}, PV)        # bright vertical wall at patch scale
    relu(b, {TM[0]: 1.0, U: -0.5, DN: -0.5}, PH)          # bright horizontal layer
    absv(b, {TM[0]: 1.0, MIR: -1.0}, AS)                  # left-right asymmetry

    # ================= BLOCK 1 =================
    b = blocks[1]
    for t in range(16):                                   # temporal head 0: previous frame
        b["tq"][max(t - 1, 0), TIME[t]] = A
        b["tq"][384 + t, TIME[t]] = A
    for j in range(5):
        setv(b["tq"], 0, j, {F[j]: 1.0}); setp(b["tp"], PREV[j], 0, j)
    b["tqb"][1 * DH] = 8.0; b["tq"][384 + 1 * DH, F0] = 40.0     # head 1: soft-max over cycle
    setv(b["tq"], 1, 0, {F0: 1.0}); setp(b["tp"], MAXT, 1, 0)
    b["tqb"][2 * DH] = 8.0; b["tq"][384 + 2 * DH, F0] = -40.0    # head 2: soft-min over cycle
    setv(b["tq"], 2, 0, {F0: 1.0}); setp(b["tp"], MINT, 2, 0)
    nb = [(shift(-1), shift(-1), UL), (shift(-1), shift(1), UR), (shift(1), shift(-1), DL),
          (shift(1), shift(1), DR), (shift(0), two(2), LR2), (two(2), shift(0), UD2)]
    for h, (rf, cf, dst) in enumerate(nb):
        pos_head(b["sq"], h, rf, cf)
        setv(b["sq"], h, 0, {TM[0]: 1.0}); setp(b["sp"], dst, h, 0)
    relu(b, {F0: 1.0, PREV[0]: -1.0, GLOB: -0.1}, VEL)
    relu(b, {F0: -1.0, PREV[0]: 1.0, GLOB: -0.1}, VEL)
    for i in range(4):
        absv(b, {FG[i]: 1.0, PREV[1 + i]: -1.0}, VEL, 0.25)
    relu(b, {TM[0]: 1.0, UL: -0.5, DR: -0.5}, PD1)        # wall with normal (1,1)
    relu(b, {TM[0]: 1.0, UR: -0.5, DL: -0.5}, PD2)        # wall with normal (1,-1)
    relu(b, {TM[0]: 1.0, LR2: -1.0}, PV2)
    relu(b, {TM[0]: 1.0, UD2: -1.0}, PH2)
    relu(b, {LR2: 1.0, TM[0]: -1.0}, DVV)                 # dark cavity bounded laterally (apical chamber)
    relu(b, {UD2: 1.0, TM[0]: -1.0}, DVH)                 # dark cavity bounded above/below (long-axis layer)

    # ================= BLOCK 2 =================
    b = blocks[2]
    chan = [
        {TM[0]: 1.0, TEX: 1.0},                           # BR  tissue brightness
        {EO[0]: 1.0, PV: 1.0, PV2: 0.5},                  # OV  vertical walls
        {EO[2]: 1.0, PH: 1.0, PH2: 0.5},                  # OH  horizontal walls
        {EO[1]: 1.0, PD1: 1.0},                           # D1
        {EO[3]: 1.0, PD2: 1.0},                           # D2
        {MOT: 1.0, VEL: 1.0, MAXT: 0.5, MINT: -0.5},      # MO  cardiac-cycle motion
        {AS: 1.0},                                        # ASY
        {DVV: 1.0},                                       # VV  vertical dark chamber
        {DVH: 1.0},                                       # VH  horizontal dark chamber
    ]
    for j, src in enumerate(chan):                        # temporal: uniform mean over cycle
        setv(b["tq"], 0, j, src); setp(b["tp"], CH[j], 0, j)
    pos_head(b["sq"], 0, binom, binom)                    # spatial: 3x3 binomial smoothing
    for j in range(NCH):
        setv(b["sq"], 0, j, {CH[j]: 1.0}); setp(b["sp"], SCH[j], 0, j)
    S2, CG = 100.0, 8.0
    for k, (reg, ch) in enumerate(pairs):                 # MLP: region-gated channel
        n = max(int(regions[reg].sum()), 1)
        unit(b, {SCH[ch]: S2, REGD[reg]: S2 * CG}, -S2 * CG, {RQ[k]: (196.0 / n) / S2})

    # ================= BLOCK 3 =================
    b = blocks[3]
    for k in range(len(pairs)):                           # spatial: uniform -> region means
        b["sq"][768 + k, RQ[k]] = 1.0
        b["sp"][RG[k], k] = 1.0
    for name, kind, a, bb in feats:
        o = INT[name]
        if kind == "lin":
            linu(b, todims(a), o)
        elif kind == "abs":
            absv(b, todims(a), o)
        elif kind == "min":
            linu(b, todims(a), o)
            relu(b, todims(sub(a, bb)), o, -1.0)
        else:                                             # 0.5*min + 0.5*mean
            linu(b, todims(a), o, 0.75)
            linu(b, todims(bb), o, 0.25)
            relu(b, todims(sub(a, bb)), o, -0.5)

    # ================= BLOCK 4 (hierarchical class scores) =================
    # family (3-level on anisotropy fam/eref): apical > -0.02 ; PSAX in (-0.16,-0.02) ; PLAX < -0.16
    #   apical: 3*fam + 0.0825*eref     PSAX: -1.125*fam     PLAX: -3*fam - 0.30*eref
    # apical:  uu = us+uo-0.35*bref (A4C if septum),  w = .5ao+aoo+asym-.53*bref (A3C vs A2C)
    # parast.: p  = .5*pslr + 2*psd - .5*(asym-.45*bref) - (pt-0.08*dsum)   (PSAX vs PLAX)
    b = blocks[4]
    cls_lin = [
        {"fam": 3.0, "eref": .0825, "apmo": .25, "us": -1, "uo": -1,
         "ao": -.5, "aoo": -1, "asym": -1, "bref": .88},                                   # A2C
        {"fam": 3.0, "eref": .0825, "apmo": .25, "us": -1, "uo": -1,
         "ao": .5, "aoo": 1, "asym": 1, "bref": -.18},                                     # A3C
        {"fam": 3.0, "eref": .0825, "apmo": .25, "us": 1, "uo": 1, "bref": -.35},          # A4C
        {"fam": -1.125, "psmo": .25, "pslr": .5, "psd": 2, "pt": -1, "dsum": .08,
         "asym": -.5, "bref": .225},                                                       # PSAX
        {"fam": -3.0, "eref": -.30, "plmo": .25, "pslr": -.5, "psd": -2, "pt": 1, "dsum": -.08,
         "asym": .5, "bref": -.225},                                                       # PLAX
    ]
    for c in range(5):
        linu(b, {INT[n]: float(w) for n, w in cls_lin[c].items()}, CLS[c])

    # ---------------- head: centred, equal-scale readout ----------------
    hw = np.zeros((5, D), f32)
    for c in range(5):
        for j in range(5):
            hw[c, CLS[j]] = 12.0 * ((1.0 if c == j else 0.0) - 0.2)

    W = {"pos_spatial": pos_s, "pos_temporal": pos_t,
         "patch_embed.weight": pe_w, "patch_embed.bias": np.zeros(D, f32)}
    for i, b in enumerate(blocks):
        p = "blocks.%d." % i
        W[p + "attn_temporal.qkv.weight"] = b["tq"]; W[p + "attn_temporal.qkv.bias"] = b["tqb"]
        W[p + "attn_temporal.proj.weight"] = b["tp"]; W[p + "attn_temporal.proj.bias"] = b["tpb"]
        W[p + "attn_spatial.qkv.weight"] = b["sq"]; W[p + "attn_spatial.qkv.bias"] = b["sqb"]
        W[p + "attn_spatial.proj.weight"] = b["sp"]; W[p + "attn_spatial.proj.bias"] = b["spb"]
        W[p + "fc1.weight"] = b["w1"]; W[p + "fc1.bias"] = b["b1"]
        W[p + "fc2.weight"] = b["w2"]; W[p + "fc2.bias"] = b["b2"]
    W["heads.views.weight"] = hw
    W["heads.views.bias"] = np.zeros(5, f32)
    return {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in W.items()}
```

</details>
