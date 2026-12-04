# Programming · loop_fixed_views · GPT-6.2-astra

|  |  |
|---|---|
| Experiment | loop_fixed_views |
| Arm / run | astra_20261126T050715Z_fdd9ef |
| Writer | GPT-6.2-astra |
| Task | views |

## Test AUROC by round

The round marked * had the best validation AUROC.

| Test set | Round | AUROC |
|---|---|---|
| views_cardiobench | 0 | 0.50 |
| views_cardiobench | 1 | 0.65 |
| views_cardiobench | 2 | 0.67 |
| views_cardiobench | 3 | 0.67 |
| views_cardiobench | 4 * | 0.63 |
| views_cardiobench | 5 | 0.68 |
| views_private (5) | 0 | 0.54 |
| views_private (5) | 1 | 0.75 |
| views_private (5) | 2 | 0.73 |
| views_private (5) | 3 | 0.76 |
| views_private (5) | 4 * | 0.76 |
| views_private (5) | 5 | 0.75 |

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
    # Analytic, unvalidated classifier. Each view is scored by five local
    # wall-minus-lumen comparisons, all evaluated at the SAME candidate pose.
    # Attention searches over poses only after those comparisons are combined.
    D, S, H = 384, 196, 64
    w = {}

    def zero(key, *shape):
        w[key] = np.zeros(shape, dtype=np.float32)
        return w[key]

    ps = zero("pos_spatial", S, D)
    pt = zero("pos_temporal", 16, D)
    ps[np.arange(S), np.arange(S)] = 1
    pt[np.arange(16), S + np.arange(16)] = 1
    pe = zero("patch_embed.weight", D, 256)
    zero("patch_embed.bias", D)
    for l in range(12):
        b = f"blocks.{l}."
        for a in ("attn_temporal.", "attn_spatial."):
            zero(b + a + "qkv.weight", 3 * D, D)
            zero(b + a + "qkv.bias", 3 * D)
            zero(b + a + "proj.weight", D, D)
            zero(b + a + "proj.bias", D)
        zero(b + "fc1.weight", 1536, D)
        zero(b + "fc1.bias", 1536)
        zero(b + "fc2.weight", D, 1536)
        zero(b + "fc2.bias", D)
    head = zero("heads.views.weight", 5, D)
    zero("heads.views.bias", 5)

    cursor = S + 16

    def alloc(n):
        nonlocal cursor
        ix = list(range(cursor, cursor + n))
        cursor += n
        assert cursor <= D
        return ix

    def att(l, kind):
        p = f"blocks.{l}.attn_{kind}."
        return w[p + "qkv.weight"], w[p + "qkv.bias"], w[p + "proj.weight"]

    # A unit adds coeff * GELU(k*(dot(weights,x)+bias))/k to a
    # residual channel. Pairs implement absolute values, ramps and identities.
    used = [0] * 12

    def unit(l, dst, weights, bias, coeff, k):
        i = used[l]
        used[l] += 1
        p = f"blocks.{l}."
        for j, v in weights.items():
            w[p + "fc1.weight"][i, j] = k * v
        w[p + "fc1.bias"][i] = k * bias
        w[p + "fc2.weight"][dst, i] = coeff / k

    def split(l, dst, weights, coeff, absolute=False, k=55.0):
        unit(l, dst, weights, 0, coeff, k)
        unit(l, dst, {j: -v for j, v in weights.items()}, 0,
             coeff if absolute else -coeff, k)

    # Patch filter bank. Signed derivative filters have unit positive and
    # negative mass, so their outputs are differences of intensity averages.
    u = (np.arange(16) - 7.5) / 8
    x, y = np.meshgrid(u, u)

    def filt(f, dc=False):
        j = alloc(1)[0]
        if dc:
            f = f / f.sum()
        else:
            f = f - f.mean()
            f = f / max(1e-9, np.maximum(f, 0).sum())
        pe[j] = f.ravel()
        return j

    mu = filt(np.ones_like(x), True)
    quads = [filt(((sx*x > 0) & (sy*y > 0)).astype(float), True)
             for sy in (-1, 1) for sx in (-1, 1)]
    dirs = []
    for nx, ny in ((1, 0), (0, 1), (.7071, .7071), (.7071, -.7071)):
        n, t = nx*x + ny*y, -ny*x + nx*y
        ds = [filt(n * np.exp(-1.6*n*n - .7*t*t)),
              filt(n * np.exp(-7*n*n - 1.4*t*t))]
        for offset in (-.42, 0, .42):
            ds.append(filt(np.exp(-((n-offset)/.25)**2 - .7*t*t)
                           - .43*np.exp(-((n-offset)/.62)**2 - .7*t*t)))
        dirs.append(ds)
    arcs = [filt(np.exp(-4*(x*x+y*y)))]
    for cx, cy in ((-.65, 0), (.65, 0), (0, -.65), (0, .65)):
        r = np.sqrt((x-cx)**2 + (y-cy)**2)
        arcs.append(filt(np.exp(-((r-.76)/.18)**2)))
    tex = [filt(np.cos(k*math.pi*z)*np.exp(-.8*(x*x+y*y)))
           for z, k in ((x, 2), (y, 2), (x+y, 2), (x-y, 2), (x, 4), (y, 4))]

    # Temporal DC, previous sample, and soft bright/dark temporal extrema.
    track = [mu] + quads + [g[0] for g in dirs]
    avg, prev = alloc(len(track)), alloc(len(track))
    hi, lo = alloc(2)
    W, b, P = att(0, "temporal")
    for h, dest in ((0, avg), (1, prev)):
        o = h*H
        for j, (src, dst) in enumerate(zip(track, dest)):
            W[2*D+o+j, src] = 1
            P[dst, o+j] = 1
    for t in range(16):
        W[H+max(t-1, 0), S+t] = 8
        W[D+H+t, S+t] = 18
    for h, dst, sign in ((2, hi, 1), (3, lo, -1)):
        o = h*H
        b[o] = 8
        W[D+o, mu] = sign*34
        W[2*D+o, mu] = P[dst, o] = 1

    tissue, void, motion = alloc(3)
    ori = alloc(4)
    split(0, tissue, {mu: 1}, .55)
    for j in quads:
        # Subpatch tissue occupancy: soft ramp between blood and bright tissue.
        for th, a in ((.072, 1), (.315, -1)):
            unit(0, tissue, {j: 1}, -th, a*.16/(4*.243), 58)
    for g, dst in zip(dirs, ori):
        for j in g:
            split(0, dst, {j: 1}, 1/len(g), True, 70)
    for group, gain in ((arcs, .12), (tex, .15)):
        for j in group:
            split(0, tissue, {j: 1}, gain/len(group), True, 85)
    # Near-exact black is weak evidence for neither wall nor lumen.
    unit(0, void, {mu: -1}, .028, 1/.028, 220)
    unit(0, void, {mu: -1}, 0, -1/.028, 220)
    for j, a, p in zip(track, avg, prev):
        gain = .25 if j == mu else (.11 if j in quads else .05)
        split(0, motion, {j: 1, a: -1}, gain, True, 85)
        split(0, motion, {j: 1, p: -1}, .55*gain, True, 85)
    split(0, motion, {hi: 1, lo: -1}, .28)

    # Pool phase-independent local evidence before scoring anatomy.
    local = [tissue, void, motion] + ori
    F, V, M, *O = alloc(len(local))
    W, b, P = att(1, "temporal")
    for j, (src, dst) in enumerate(zip(local, [F, V, M] + O)):
        W[2*D+j, src] = P[dst, j] = 1

    gy, gx = np.indices((14, 14))
    gx, gy = gx.ravel()-6.5, gy.ravel()-6.5
    W, b, P = att(1, "spatial")
    surround, left, right, above, below, near = alloc(6)
    for h, (dx, dy, sigma, dst) in enumerate((
        (0, 0, 2.4, surround), (-1, 0, .64, left), (1, 0, .64, right),
        (0, -1, .64, above), (0, 1, .64, below), (0, 0, .72, near)
    )):
        o = H*h
        W[o, :S] = 8*(gx+dx)/sigma**2
        W[o+1, :S] = 8*(gy+dy)/sigma**2
        b[o+2] = 8
        W[D+o, :S] = gx
        W[D+o+1, :S] = gy
        W[D+o+2, :S] = -(gx*gx+gy*gy)/(2*sigma**2)
        W[2*D+o, F] = P[dst, o] = 1
    A, vertical, horizontal = alloc(3)
    split(1, A, {F: .92, near: .08, surround: -.22}, 1)
    for dst, d0, d1, o in ((vertical, left, right, O[0]),
                            (horizontal, above, below, O[1])):
        split(1, dst, {o: 1}, .65)
        for nbr in (d0, d1):
            split(1, dst, {F: 1, nbr: -1}, .35, True)
        # A wall contributes more if its oriented response exceeds the
        # oblique background, rather than simply having isotropic speckle.
        split(1, dst, {O[2]: 1, O[3]: 1}, -.15)

    # Each token now has two independent roles: source image patch (K,V)
    # and hypothesized imaging pose (Q). There are 32 poses and their mirrors.
    # Inverse-transform patch centers to the anatomical coordinate system.
    X, Y = [], []
    ix, iy = gx/14+.5, gy/14+.5
    for i in range(32):
        if i == 0:
            dx, dy, sx, sy, theta = 0., 0., 1., 1., 0.
        else:
            def phase(a):
                return 2*((i*a) % 1.)-1
            dx, dy = .088*phase(.618034), .105*phase(.414214)
            sx, sy = 1+.19*phase(.754878), 1+.20*phase(.569840)
            theta = .265*phase(.328173)
        c, s = math.cos(theta), math.sin(theta)
        px, py = ix-.5-dx, iy-.52-dy
        for flip in (1, -1):
            X.append(.5 + flip*(c*px+s*py)/sx)
            Y.append(.52 + (-s*px+c*py)/sy)
    X, Y = np.array(X), np.array(Y)

    # A stroke denotes a soft anatomical sampling region, not a generated
    # training example. Normalize each stroke separately so a short landmark
    # has comparable mass to a long one. Widths are in full-image units.
    def stroke(width, *xy):
        return width, tuple(zip(xy[::2], xy[1::2]))

    def density(st):
        sig, points = st
        d2 = np.full_like(X, 100.)
        for (ax, ay), (bx, by) in zip(points, points[1:]):
            vx, vy = bx-ax, by-ay
            t = np.clip(((X-ax)*vx+(Y-ay)*vy)/(vx*vx+vy*vy+1e-12), 0, 1)
            d2 = np.minimum(d2, (X-ax-t*vx)**2+(Y-ay-t*vy)**2)
        d2 -= d2.min(axis=1, keepdims=True)
        a = np.exp(-d2/(2*sig*sig))
        return a/a.sum(axis=1, keepdims=True)

    s = stroke
    masks = []

    def pair(bright, dark, v=0., h=0., m=0.):
        masks.append((bright, dark, v, h, m))

    # A2C: one long LV with converging walls; mitral plane and LA below.
    l = s(.036, .495,.20, .425,.32, .385,.49, .393,.60)
    r = s(.036, .505,.20, .575,.32, .625,.49, .610,.60)
    lv = s(.048, .502,.30, .504,.44, .506,.555)
    la = s(.051, .505,.70, .512,.795)
    pair([l,r], [lv], v=.36)
    pair([s(.035,.447,.32,.480,.235,.510,.21,.554,.30)],
         [s(.036,.500,.282,.506,.383)], v=.16)
    pair([s(.047,.408,.617,.495,.641,.60,.608)], [lv,la], h=.22, m=.95)
    pair([s(.042,.390,.65,.381,.73,.413,.805),
          s(.042,.612,.65,.636,.73,.607,.81)], [la], v=.27)
    pair([s(.046,.368,.41,.345,.54), s(.046,.644,.41,.667,.54)],
         [lv], v=.18)

    # A3C: longitudinal LV with an asymmetric second basal passage (LVOT)
    # alongside the mitral inlet, separated from LA by the root/curtain.
    lv = s(.047,.496,.296,.484,.423,.469,.552)
    la = s(.05,.452,.694,.470,.795)
    outlet = s(.031,.553,.520,.596,.604,.643,.698)
    wall = s(.036,.495,.206,.553,.313,.583,.420,.619,.526,.668,.620)
    pair([s(.037,.493,.21,.428,.323,.385,.477,.377,.581),wall],
         [lv], v=.32)
    pair([s(.032,.536,.583,.561,.647,.602,.726),
          s(.034,.627,.525,.668,.615,.704,.695)], [outlet], v=.27)
    pair([s(.037,.547,.603,.576,.678,.607,.751)], [la,outlet], v=.26)
    pair([s(.043,.376,.595,.451,.627,.539,.586)], [lv,la], h=.2, m=.9)
    pair([wall], [lv,s(.043,.611,.381,.658,.478)], v=.40)

    # A4C: septum between two ventricular blood pools and a second,
    # more basal separator between atria. RV apex is less apical than LV.
    lv = s(.044,.532,.296,.568,.429,.588,.559)
    rv = s(.041,.451,.370,.417,.465,.386,.555)
    la = s(.05,.59,.705,.602,.799)
    ra = s(.048,.375,.701,.366,.798)
    sept = s(.033,.493,.246,.494,.392,.492,.509,.483,.626)
    pair([sept], [lv,rv], v=.48)
    pair([s(.037,.508,.202,.597,.302,.658,.458,.686,.605)], [lv], v=.33)
    pair([s(.037,.460,.301,.381,.380,.321,.491,.294,.58)], [rv], v=.3)
    pair([s(.044,.299,.602,.386,.616,.483,.592),
          s(.044,.489,.637,.588,.649,.682,.619)], [la,ra,lv,rv], h=.22, m=.88)
    pair([s(.038,.482,.635,.486,.732,.487,.814)], [ra,la], v=.42)

    # PSAX mitral: curved side walls, anterior/posterior arcs, RV crescent
    # and mobile mitral echoes inside the ring (not a solid bright disk).
    def arc(a, b):
        pts = []
        for q in np.linspace(a, b, 8):
            pts += [.50+.176*math.cos(q), .532+.158*math.sin(q)]
        return s(.036, *pts)
    pi = math.pi
    side = [arc(-.70,.70),arc(pi-.70,pi+.70)]
    ends = [arc(.72,2.42),arc(pi+.72,pi+2.42)]
    inside = [s(.037,.407,.502,.401,.551),s(.037,.591,.499,.596,.55)]
    inner_tb = [s(.036,.458,.446,.535,.444),s(.037,.457,.607,.54,.607)]
    pair(side, inside, v=.40)
    pair(ends, inner_tb, h=.40)
    pair([arc(3.68,5.32)], [s(.043,.430,.312,.528,.300),inner_tb[0]], h=.31)
    pair([s(.042,.424,.530,.490,.510,.567,.541)], inner_tb, h=.22, m=1.3)
    pair([arc(.22,.97),arc(2.18,2.93),arc(3.37,4.12),arc(5.32,6.07)],
         inside+inner_tb)

    # PLAX: layered RV/septum/LV/posterior wall, aligned aortic root,
    # and LA posterior to the root, not two side-by-side apical ventricles.
    lv = s(.047,.304,.510,.406,.522,.492,.512)
    rv = s(.047,.370,.322,.462,.340,.526,.354)
    ivs = s(.035,.277,.396,.383,.409,.495,.427,.579,.403)
    post = s(.038,.267,.602,.379,.640,.480,.643,.540,.618)
    ao = s(.033,.575,.470,.658,.450,.730,.443)
    la = s(.050,.594,.624,.661,.638,.720,.635)
    pair([ivs,post], [lv], h=.49)
    pair([ivs], [rv,lv], h=.50)
    pair([s(.033,.550,.423,.640,.393,.724,.389),
          s(.032,.574,.525,.660,.512,.736,.501)], [ao], h=.33)
    pair([s(.039,.555,.551,.640,.519,.717,.505),
          s(.042,.571,.715,.654,.737,.726,.717)], [la], h=.28)
    pair([s(.043,.470,.580,.508,.548,.568,.529)], [lv,la], m=1.0, h=.20)

    # Compile probability fields directly into spatial-attention keys.
    # With q=8*one_hot(pose), softmax(qk'/sqrt(64)) recovers the field.
    # Identity position channels are never overwritten by residual branches.
    terms = alloc(25)
    tok = np.arange(S)
    for j, (wall_regions, blood_regions, v, hgain, m) in enumerate(masks):
        block, slot = 2+j//3, j%3
        W, b, P = att(block, "spatial")
        for z, regions in enumerate((wall_regions, blood_regions)):
            o = H*(2*slot+z)
            mass = sum(density(st) for st in regions)/len(regions)
            W[o + tok%64, tok] = 8
            W[D+o:D+o+H, :S] = np.log(np.maximum(mass, 1e-25))
            row = W[2*D+o]
            row[A], row[M] = 1, m
            row[vertical], row[horizontal] = v, hgain
            row[V] = -.095 if z == 0 else .095
            P[terms[j], o] = 1 if z == 0 else -1

    # Softly cap each individual landmark's positive contribution: one
    # pericardial reflector should not substitute for several chambers.
    scores, best = alloc(5), alloc(5)
    mix = [
        (.29,.16,.21,.18,.16),
        (.23,.22,.20,.19,.16),
        (.29,.18,.17,.17,.19),
        (.24,.22,.16,.17,.21),
        (.24,.20,.20,.17,.19),
    ]
    for c in range(5):
        for j, a in enumerate(mix[c]):
            feat = {terms[5*c+j]: 1}
            split(10, scores[c], feat, a)
            unit(10, scores[c], feat, -.19, -.65*a, 43)
            unit(10, scores[c], feat, .16, -.40*a, 43)
            # Restore the linear slope below the negative knee to 0.6
            # instead of increasing the importance of a black margin.
            # The two positive-side ramps above are equivalently a signed
            # soft clip after the offset/linear correction below.
            split(10, scores[c], feat, .40*a)
            w["blocks.10.fc2.bias"][scores[c]] += .064*a

    W, b, P = att(11, "spatial")
    for c in range(5):
        o = H*c
        b[o] = 8
        W[D+o, scores[c]] = 47
        W[2*D+o, scores[c]] = P[best[c], o] = 1

    # Equal-norm, zero-sum readout; no preferred view on a uniform input.
    for c in range(5):
        head[c, best] = -2.
        head[c, best[c]] += 10.
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.273 (chance 0.200), accuracy 0.273
class            recall    clips you assigned to it
A2C               0.533                          96
A3C               0.217                          61
A4C               0.167                          58
PSAX Mitral       0.250                          53
PLAX Standard     0.200                          32
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        32             4             7            12             5
A3C                        27            13             8             6             6
A4C                        30             9            10             9             2
PSAX Mitral                 3            18            17            15             7
PLAX Standard               4            17            16            11            12
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # Analytic, unvalidated classifier. Each view is scored by five local
    # wall-minus-lumen comparisons, all evaluated at the SAME candidate pose.
    # Attention searches over poses only after those comparisons are combined.
    D, S, H = 384, 196, 64
    w = {}

    def zero(key, *shape):
        w[key] = np.zeros(shape, dtype=np.float32)
        return w[key]

    ps = zero("pos_spatial", S, D)
    pt = zero("pos_temporal", 16, D)
    ps[np.arange(S), np.arange(S)] = 1
    pt[np.arange(16), S + np.arange(16)] = 1
    pe = zero("patch_embed.weight", D, 256)
    zero("patch_embed.bias", D)
    for l in range(12):
        b = f"blocks.{l}."
        for a in ("attn_temporal.", "attn_spatial."):
            zero(b + a + "qkv.weight", 3 * D, D)
            zero(b + a + "qkv.bias", 3 * D)
            zero(b + a + "proj.weight", D, D)
            zero(b + a + "proj.bias", D)
        zero(b + "fc1.weight", 1536, D)
        zero(b + "fc1.bias", 1536)
        zero(b + "fc2.weight", D, 1536)
        zero(b + "fc2.bias", D)
    head = zero("heads.views.weight", 5, D)
    zero("heads.views.bias", 5)

    cursor = S + 16

    def alloc(n):
        nonlocal cursor
        ix = list(range(cursor, cursor + n))
        cursor += n
        assert cursor <= D
        return ix

    def att(l, kind):
        p = f"blocks.{l}.attn_{kind}."
        return w[p + "qkv.weight"], w[p + "qkv.bias"], w[p + "proj.weight"]

    # A unit adds coeff * GELU(k*(dot(weights,x)+bias))/k to a
    # residual channel. Pairs implement absolute values, ramps and identities.
    used = [0] * 12

    def unit(l, dst, weights, bias, coeff, k):
        i = used[l]
        used[l] += 1
        p = f"blocks.{l}."
        for j, v in weights.items():
            w[p + "fc1.weight"][i, j] = k * v
        w[p + "fc1.bias"][i] = k * bias
        w[p + "fc2.weight"][dst, i] = coeff / k

    def split(l, dst, weights, coeff, absolute=False, k=55.0):
        unit(l, dst, weights, 0, coeff, k)
        unit(l, dst, {j: -v for j, v in weights.items()}, 0,
             coeff if absolute else -coeff, k)

    # Patch filter bank. Signed derivative filters have unit positive and
    # negative mass, so their outputs are differences of intensity averages.
    u = (np.arange(16) - 7.5) / 8
    x, y = np.meshgrid(u, u)

    def filt(f, dc=False):
        j = alloc(1)[0]
        if dc:
            f = f / f.sum()
        else:
            f = f - f.mean()
            f = f / max(1e-9, np.maximum(f, 0).sum())
        pe[j] = f.ravel()
        return j

    mu = filt(np.ones_like(x), True)
    quads = [filt(((sx*x > 0) & (sy*y > 0)).astype(float), True)
             for sy in (-1, 1) for sx in (-1, 1)]
    dirs = []
    for nx, ny in ((1, 0), (0, 1), (.7071, .7071), (.7071, -.7071)):
        n, t = nx*x + ny*y, -ny*x + nx*y
        ds = [filt(n * np.exp(-1.6*n*n - .7*t*t)),
              filt(n * np.exp(-7*n*n - 1.4*t*t))]
        for offset in (-.42, 0, .42):
            ds.append(filt(np.exp(-((n-offset)/.25)**2 - .7*t*t)
                           - .43*np.exp(-((n-offset)/.62)**2 - .7*t*t)))
        dirs.append(ds)
    arcs = [filt(np.exp(-4*(x*x+y*y)))]
    for cx, cy in ((-.65, 0), (.65, 0), (0, -.65), (0, .65)):
        r = np.sqrt((x-cx)**2 + (y-cy)**2)
        arcs.append(filt(np.exp(-((r-.76)/.18)**2)))
    tex = [filt(np.cos(k*math.pi*z)*np.exp(-.8*(x*x+y*y)))
           for z, k in ((x, 2), (y, 2), (x+y, 2), (x-y, 2), (x, 4), (y, 4))]

    # Temporal DC, previous sample, and soft bright/dark temporal extrema.
    track = [mu] + quads + [g[0] for g in dirs]
    avg, prev = alloc(len(track)), alloc(len(track))
    hi, lo = alloc(2)
    W, b, P = att(0, "temporal")
    for h, dest in ((0, avg), (1, prev)):
        o = h*H
        for j, (src, dst) in enumerate(zip(track, dest)):
            W[2*D+o+j, src] = 1
            P[dst, o+j] = 1
    for t in range(16):
        W[H+max(t-1, 0), S+t] = 8
        W[D+H+t, S+t] = 18
    for h, dst, sign in ((2, hi, 1), (3, lo, -1)):
        o = h*H
        b[o] = 8
        W[D+o, mu] = sign*34
        W[2*D+o, mu] = P[dst, o] = 1

    tissue, void, motion = alloc(3)
    ori = alloc(4)
    split(0, tissue, {mu: 1}, .55)
    for j in quads:
        # Subpatch tissue occupancy: soft ramp between blood and bright tissue.
        for th, a in ((.072, 1), (.315, -1)):
            unit(0, tissue, {j: 1}, -th, a*.16/(4*.243), 58)
    for g, dst in zip(dirs, ori):
        for j in g:
            split(0, dst, {j: 1}, 1/len(g), True, 70)
    for group, gain in ((arcs, .12), (tex, .15)):
        for j in group:
            split(0, tissue, {j: 1}, gain/len(group), True, 85)
    # Near-exact black is weak evidence for neither wall nor lumen.
    unit(0, void, {mu: -1}, .028, 1/.028, 220)
    unit(0, void, {mu: -1}, 0, -1/.028, 220)
    for j, a, p in zip(track, avg, prev):
        gain = .25 if j == mu else (.11 if j in quads else .05)
        split(0, motion, {j: 1, a: -1}, gain, True, 85)
        split(0, motion, {j: 1, p: -1}, .55*gain, True, 85)
    split(0, motion, {hi: 1, lo: -1}, .28)

    # Pool phase-independent local evidence before scoring anatomy.
    local = [tissue, void, motion] + ori
    F, V, M, *O = alloc(len(local))
    W, b, P = att(1, "temporal")
    for j, (src, dst) in enumerate(zip(local, [F, V, M] + O)):
        W[2*D+j, src] = P[dst, j] = 1

    gy, gx = np.indices((14, 14))
    gx, gy = gx.ravel()-6.5, gy.ravel()-6.5
    W, b, P = att(1, "spatial")
    surround, left, right, above, below, near = alloc(6)
    for h, (dx, dy, sigma, dst) in enumerate((
        (0, 0, 2.4, surround), (-1, 0, .64, left), (1, 0, .64, right),
        (0, -1, .64, above), (0, 1, .64, below), (0, 0, .72, near)
    )):
        o = H*h
        W[o, :S] = 8*(gx+dx)/sigma**2
        W[o+1, :S] = 8*(gy+dy)/sigma**2
        b[o+2] = 8
        W[D+o, :S] = gx
        W[D+o+1, :S] = gy
        W[D+o+2, :S] = -(gx*gx+gy*gy)/(2*sigma**2)
        W[2*D+o, F] = P[dst, o] = 1
    A, vertical, horizontal = alloc(3)
    split(1, A, {F: .92, near: .08, surround: -.22}, 1)
    for dst, d0, d1, o in ((vertical, left, right, O[0]),
                            (horizontal, above, below, O[1])):
        split(1, dst, {o: 1}, .65)
        for nbr in (d0, d1):
            split(1, dst, {F: 1, nbr: -1}, .35, True)
        # A wall contributes more if its oriented response exceeds the
        # oblique background, rather than simply having isotropic speckle.
        split(1, dst, {O[2]: 1, O[3]: 1}, -.15)

    # Each token now has two independent roles: source image patch (K,V)
    # and hypothesized imaging pose (Q). There are 32 poses and their mirrors.
    # Inverse-transform patch centers to the anatomical coordinate system.
    X, Y = [], []
    ix, iy = gx/14+.5, gy/14+.5
    for i in range(32):
        if i == 0:
            dx, dy, sx, sy, theta = 0., 0., 1., 1., 0.
        else:
            def phase(a):
                return 2*((i*a) % 1.)-1
            dx, dy = .088*phase(.618034), .105*phase(.414214)
            sx, sy = 1+.19*phase(.754878), 1+.20*phase(.569840)
            theta = .265*phase(.328173)
        c, s = math.cos(theta), math.sin(theta)
        px, py = ix-.5-dx, iy-.52-dy
        for flip in (1, -1):
            X.append(.5 + flip*(c*px+s*py)/sx)
            Y.append(.52 + (-s*px+c*py)/sy)
    X, Y = np.array(X), np.array(Y)

    # A stroke denotes a soft anatomical sampling region, not a generated
    # training example. Normalize each stroke separately so a short landmark
    # has comparable mass to a long one. Widths are in full-image units.
    def stroke(width, *xy):
        return width, tuple(zip(xy[::2], xy[1::2]))

    def density(st):
        sig, points = st
        d2 = np.full_like(X, 100.)
        for (ax, ay), (bx, by) in zip(points, points[1:]):
            vx, vy = bx-ax, by-ay
            t = np.clip(((X-ax)*vx+(Y-ay)*vy)/(vx*vx+vy*vy+1e-12), 0, 1)
            d2 = np.minimum(d2, (X-ax-t*vx)**2+(Y-ay-t*vy)**2)
        d2 -= d2.min(axis=1, keepdims=True)
        a = np.exp(-d2/(2*sig*sig))
        return a/a.sum(axis=1, keepdims=True)

    s = stroke
    masks = []

    def pair(bright, dark, v=0., h=0., m=0.):
        masks.append((bright, dark, v, h, m))

    # A2C: one long LV with converging walls; mitral plane and LA below.
    l = s(.036, .495,.20, .425,.32, .385,.49, .393,.60)
    r = s(.036, .505,.20, .575,.32, .625,.49, .610,.60)
    lv = s(.048, .502,.30, .504,.44, .506,.555)
    la = s(.051, .505,.70, .512,.795)
    pair([l,r], [lv], v=.36)
    pair([s(.035,.447,.32,.480,.235,.510,.21,.554,.30)],
         [s(.036,.500,.282,.506,.383)], v=.16)
    pair([s(.047,.408,.617,.495,.641,.60,.608)], [lv,la], h=.22, m=.95)
    pair([s(.042,.390,.65,.381,.73,.413,.805),
          s(.042,.612,.65,.636,.73,.607,.81)], [la], v=.27)
    pair([s(.046,.368,.41,.345,.54), s(.046,.644,.41,.667,.54)],
         [lv], v=.18)

    # A3C: longitudinal LV with an asymmetric second basal passage (LVOT)
    # alongside the mitral inlet, separated from LA by the root/curtain.
    lv = s(.047,.496,.296,.484,.423,.469,.552)
    la = s(.05,.452,.694,.470,.795)
    outlet = s(.031,.553,.520,.596,.604,.643,.698)
    wall = s(.036,.495,.206,.553,.313,.583,.420,.619,.526,.668,.620)
    pair([s(.037,.493,.21,.428,.323,.385,.477,.377,.581),wall],
         [lv], v=.32)
    pair([s(.032,.536,.583,.561,.647,.602,.726),
          s(.034,.627,.525,.668,.615,.704,.695)], [outlet], v=.27)
    pair([s(.037,.547,.603,.576,.678,.607,.751)], [la,outlet], v=.26)
    pair([s(.043,.376,.595,.451,.627,.539,.586)], [lv,la], h=.2, m=.9)
    pair([wall], [lv,s(.043,.611,.381,.658,.478)], v=.40)

    # A4C: septum between two ventricular blood pools and a second,
    # more basal separator between atria. RV apex is less apical than LV.
    lv = s(.044,.532,.296,.568,.429,.588,.559)
    rv = s(.041,.451,.370,.417,.465,.386,.555)
    la = s(.05,.59,.705,.602,.799)
    ra = s(.048,.375,.701,.366,.798)
    sept = s(.033,.493,.246,.494,.392,.492,.509,.483,.626)
    pair([sept], [lv,rv], v=.48)
    pair([s(.037,.508,.202,.597,.302,.658,.458,.686,.605)], [lv], v=.33)
    pair([s(.037,.460,.301,.381,.380,.321,.491,.294,.58)], [rv], v=.3)
    pair([s(.044,.299,.602,.386,.616,.483,.592),
          s(.044,.489,.637,.588,.649,.682,.619)], [la,ra,lv,rv], h=.22, m=.88)
    pair([s(.038,.482,.635,.486,.732,.487,.814)], [ra,la], v=.42)

    # PSAX mitral: curved side walls, anterior/posterior arcs, RV crescent
    # and mobile mitral echoes inside the ring (not a solid bright disk).
    def arc(a, b):
        pts = []
        for q in np.linspace(a, b, 8):
            pts += [.50+.176*math.cos(q), .532+.158*math.sin(q)]
        return s(.036, *pts)
    pi = math.pi
    side = [arc(-.70,.70),arc(pi-.70,pi+.70)]
    ends = [arc(.72,2.42),arc(pi+.72,pi+2.42)]
    inside = [s(.037,.407,.502,.401,.551),s(.037,.591,.499,.596,.55)]
    inner_tb = [s(.036,.458,.446,.535,.444),s(.037,.457,.607,.54,.607)]
    pair(side, inside, v=.40)
    pair(ends, inner_tb, h=.40)
    pair([arc(3.68,5.32)], [s(.043,.430,.312,.528,.300),inner_tb[0]], h=.31)
    pair([s(.042,.424,.530,.490,.510,.567,.541)], inner_tb, h=.22, m=1.3)
    pair([arc(.22,.97),arc(2.18,2.93),arc(3.37,4.12),arc(5.32,6.07)],
         inside+inner_tb)

    # PLAX: layered RV/septum/LV/posterior wall, aligned aortic root,
    # and LA posterior to the root, not two side-by-side apical ventricles.
    lv = s(.047,.304,.510,.406,.522,.492,.512)
    rv = s(.047,.370,.322,.462,.340,.526,.354)
    ivs = s(.035,.277,.396,.383,.409,.495,.427,.579,.403)
    post = s(.038,.267,.602,.379,.640,.480,.643,.540,.618)
    ao = s(.033,.575,.470,.658,.450,.730,.443)
    la = s(.050,.594,.624,.661,.638,.720,.635)
    pair([ivs,post], [lv], h=.49)
    pair([ivs], [rv,lv], h=.50)
    pair([s(.033,.550,.423,.640,.393,.724,.389),
          s(.032,.574,.525,.660,.512,.736,.501)], [ao], h=.33)
    pair([s(.039,.555,.551,.640,.519,.717,.505),
          s(.042,.571,.715,.654,.737,.726,.717)], [la], h=.28)
    pair([s(.043,.470,.580,.508,.548,.568,.529)], [lv,la], m=1.0, h=.20)

    # Compile probability fields directly into spatial-attention keys.
    # With q=8*one_hot(pose), softmax(qk'/sqrt(64)) recovers the field.
    # Identity position channels are never overwritten by residual branches.
    terms = alloc(25)
    tok = np.arange(S)
    for j, (wall_regions, blood_regions, v, hgain, m) in enumerate(masks):
        block, slot = 2+j//3, j%3
        W, b, P = att(block, "spatial")
        for z, regions in enumerate((wall_regions, blood_regions)):
            o = H*(2*slot+z)
            mass = sum(density(st) for st in regions)/len(regions)
            W[o + tok%64, tok] = 8
            W[D+o:D+o+H, :S] = np.log(np.maximum(mass, 1e-25))
            row = W[2*D+o]
            row[A], row[M] = 1, m
            row[vertical], row[horizontal] = v, hgain
            row[V] = -.095 if z == 0 else .095
            P[terms[j], o] = 1 if z == 0 else -1

    # Softly cap each individual landmark's positive contribution: one
    # pericardial reflector should not substitute for several chambers.
    scores, best = alloc(5), alloc(5)
    mix = [
        (.29,.16,.21,.18,.16),
        (.23,.22,.20,.19,.16),
        (.29,.18,.17,.17,.19),
        (.24,.22,.16,.17,.21),
        (.24,.20,.20,.17,.19),
    ]
    for c in range(5):
        for j, a in enumerate(mix[c]):
            feat = {terms[5*c+j]: 1}
            split(10, scores[c], feat, a)
            unit(10, scores[c], feat, -.19, -.65*a, 43)
            unit(10, scores[c], feat, .16, -.40*a, 43)
            # Restore the linear slope below the negative knee to 0.6
            # instead of increasing the importance of a black margin.
            # The two positive-side ramps above are equivalently a signed
            # soft clip after the offset/linear correction below.
            split(10, scores[c], feat, .40*a)
            w["blocks.10.fc2.bias"][scores[c]] += .064*a

    W, b, P = att(11, "spatial")
    for c in range(5):
        o = H*c
        b[o] = 8
        W[D+o, scores[c]] = 47
        W[2*D+o, scores[c]] = P[best[c], o] = 1

    # Equal-norm, zero-sum readout; no preferred view on a uniform input.
    for c in range(5):
        head[c, best] = -2.
        head[c, best[c]] += 10.
    return w
```

</details>

## Round 1

<details><summary>Prompt</summary>

Results of round 0 (you have 5 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `views`: balanced accuracy 0.273 (chance 0.200), accuracy 0.273
class            recall    clips you assigned to it
A2C               0.533                          96
A3C               0.217                          61
A4C               0.167                          58
PSAX Mitral       0.250                          53
PLAX Standard     0.200                          32
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        32             4             7            12             5
A3C                        27            13             8             6             6
A4C                        30             9            10             9             2
PSAX Mitral                 3            18            17            15             7
PLAX Standard               4            17            16            11            12

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # The spatial MLPs compare entire wall/lumen configurations, not isolated
    # bright landmarks. A separate, shared comparison tests the long apical
    # cavity against a stack of parasternal layers. All comparisons are hand-set.
    D, H, N = 384, 64, 196
    w = {}

    def z(name, *shape):
        w[name] = np.zeros(shape, np.float32)
        return w[name]

    ps = z("pos_spatial", N, D)
    pt = z("pos_temporal", 16, D)
    pe = z("patch_embed.weight", D, 256)
    z("patch_embed.bias", D)
    for l in range(12):
        p = f"blocks.{l}."
        for a in ("attn_temporal.", "attn_spatial."):
            z(p+a+"qkv.weight", 3*D, D)
            z(p+a+"qkv.bias", 3*D)
            z(p+a+"proj.weight", D, D)
            z(p+a+"proj.bias", D)
        z(p+"fc1.weight", 1536, D)
        z(p+"fc1.bias", 1536)
        z(p+"fc2.weight", D, 1536)
        z(p+"fc2.bias", D)
    head = z("heads.views.weight", 5, D)
    hb = z("heads.views.bias", 5)

    used = 0

    def alloc(n):
        nonlocal used
        j = used
        used += n
        assert used <= D
        return list(range(j, used))

    def att(l, axis):
        p = f"blocks.{l}.attn_{axis}."
        return w[p+"qkv.weight"], w[p+"qkv.bias"], w[p+"proj.weight"]

    count = [0]*12

    def unit(l, dst, weights, bias, gain=1., k=50.):
        i = count[l]
        count[l] += 1
        assert count[l] <= 1536
        p = f"blocks.{l}."
        for j, v in weights.items():
            w[p+"fc1.weight"][i, j] = k*v
        w[p+"fc1.bias"][i] = k*bias
        w[p+"fc2.weight"][dst, i] = gain/k

    def linear(l, dst, weights, gain=1., absolute=False, k=65.):
        unit(l, dst, weights, 0, gain, k)
        unit(l, dst, {j: -v for j, v in weights.items()}, 0,
             gain if absolute else -gain, k)

    # Addresses double as pose gates later. No spatial identity features are
    # mixed into image intensities.
    rr, cc, tt = alloc(14), alloc(14), alloc(16)
    xx, yy, sq, window, distal = alloc(5)
    idx = np.arange(N)
    r, c = idx//14, idx%14
    x, y = (c+.5)/14, (r+.5)/14
    gx, gy = c-6.5, r-6.5
    ps[idx, r] = 1
    ps[idx, np.asarray(cc)[c]] = 1
    ps[:, xx], ps[:, yy], ps[:, sq] = gx, gy, gx*gx+gy*gy
    # Ignore fan margins, labels and the pericardial floor in the orientation cue.
    ps[:, window] = -0.5*(((x-.50)/(.060+.185*y))**2+((y-.46)/.172)**2)
    ps[:, distal] = -0.5*(((x-.50)/.184)**2+((y-.715)/.112)**2)
    pt[np.arange(16), tt] = 1

    a = (np.arange(16)-7.5)/8
    u, v = np.meshgrid(a, a)

    def filt(f, mean=False):
        j = alloc(1)[0]
        if mean:
            f = f / f.sum()
        else:
            f = f-f.mean()
            f = f / max(np.maximum(f, 0).sum(), 1.e-10)
        pe[j] = f.ravel()
        return j

    mu = filt(np.ones_like(u), True)
    quads = [filt(((sx*u>0) & (sy*v>0)).astype(float), True)
             for sy in (-1, 1) for sx in (-1, 1)]
    groups = []
    for dx, dy in ((1,0), (0,1), (.7071,.7071), (.7071,-.7071)):
        n, t = dx*u+dy*v, -dy*u+dx*v
        group = [filt(n*np.exp(-2*n*n-.9*t*t))]
        for d in (-.38, 0, .38):
            group.append(filt(np.exp(-((n-d)/.27)**2-.8*t*t)
                              -.46*np.exp(-((n-d)/.63)**2-.8*t*t)))
        groups.append(group)
    curved = [filt(np.exp(-4*(u*u+v*v)))]
    for cx, cy in ((-.7,0),(.7,0),(0,-.7),(0,.7)):
        radius = np.sqrt((u-cx)**2+(v-cy)**2)
        curved.append(filt(np.exp(-((radius-.81)/.22)**2)))
    speckle = [filt(np.cos(2*math.pi*q)*np.exp(-.6*(u*u+v*v)))
               for q in (u,v,u-v,u+v)]

    # Temporal mean, previous sampled position, and soft bright/dark phase.
    track = [mu]+quads+[g[0] for g in groups]
    dc, lag = alloc(len(track)), alloc(len(track))
    hi, lo = alloc(2)
    W, b, P = att(0, "temporal")
    for h, ds in enumerate((dc, lag)):
        o = h*H
        for j, (src, dst) in enumerate(zip(track, ds)):
            W[2*D+o+j, src] = P[dst, o+j] = 1
    for t in range(16):
        W[H+max(t-1, 0), tt[t]] = 8
        W[D+H+t, tt[t]] = 17
    for h, dst, sign in ((2,hi,1),(3,lo,-1)):
        o = h*H
        b[o] = 8
        W[D+o, mu] = sign*32
        W[2*D+o, mu] = P[dst, o] = 1

    tissue, movement = alloc(2)
    orient = alloc(4)
    linear(0, tissue, {mu:1}, .50)
    for j in quads:
        # Smooth subpatch tissue fraction. Retain continuous intensity so
        # walls in low-gain studies still contribute below the soft knee.
        unit(0, tissue, {j:1}, -.06, .19/(4*.26))
        unit(0, tissue, {j:1}, -.32, -.19/(4*.26))
    for gs, dest in zip(groups, orient):
        for j in gs:
            linear(0, dest, {j:1}, 1/len(gs), True)
    for gs, strength in ((curved,.105),(speckle,.13)):
        for j in gs:
            linear(0, tissue, {j:1}, strength/len(gs), True)
    for j, d, prev in zip(track, dc, lag):
        amp = .29 if j == mu else (.105 if j in quads else .042)
        linear(0, movement, {j:1, d:-1}, amp, True, 90)
        linear(0, movement, {j:1, prev:-1}, .56*amp, True, 90)
    linear(0, movement, {hi:1, lo:-1}, .30)

    F, M, *O = alloc(6)
    W, b, P = att(1, "temporal")
    for j, (src, dst) in enumerate(zip([tissue,movement]+orient,[F,M]+O)):
        W[2*D+j, src] = P[dst,j] = 1

    # Shifted Gaussian attention: coarse horizontal and vertical derivatives
    # complement the local filter bank. They do not depend on pixel polarity.
    back, local, left, right, up, down = alloc(6)
    W, b, P = att(1, "spatial")
    for h, (dx,dy,k,dest) in enumerate(((0,0,2.45,back),(0,0,1.05,local),
                                          (-1.35,0,.65,left),(1.35,0,.65,right),
                                          (0,-1.35,.65,up),(0,1.35,.65,down))):
        o = h*H
        W[o,xx] = W[o+1,yy] = 8/(k*k)
        b[o], b[o+1], b[o+2] = 8*dx/(k*k), 8*dy/(k*k), 8
        W[D+o,xx] = W[D+o+1,yy] = 1
        W[D+o+2,sq] = -.5/(k*k)
        W[2*D+o,F] = P[dest,o] = 1

    structure, angle = alloc(2)
    linear(1, structure, {F:.92, local:.08, back:-.30})
    # A blank unsupported region is NOT strong blood-pool evidence.
    unit(1, structure, {local:-1}, .062, 1.25, 100)
    unit(1, structure, {back:-1}, .047, .60, 100)
    for nb, sign in ((left,1),(right,1),(up,-1),(down,-1)):
        linear(1, angle, {F:1, nb:-1}, .40*sign, True)
    linear(1, angle, {left:1,right:-1}, .18, True)
    linear(1, angle, {up:1,down:-1}, -.18, True)
    linear(1, angle, {O[0]:.14,O[1]:-.12})

    global_angle, upper_m, basal_m = alloc(3)
    W, b, P = att(2, "spatial")
    for h, (src, win, dst) in enumerate(((angle,window,global_angle),
                                          (M,window,upper_m),(M,distal,basal_m))):
        o = h*H
        b[o] = 8
        W[D+o,win] = W[2*D+o,src] = P[dst,o] = 1

    # Scatter into a fine structural map and a 2x2-binned motion map.
    # The following uniform spatial attention broadcasts both complete maps.
    im, mot = alloc(196), alloc(49)
    eps = 1/1024
    for i in range(196):
        unit(2, im[i], {structure:1, rr[i//14]:3, cc[i%14]:3},
             -5.25, eps, 20)
    for i in range(49):
        row, col = divmod(i,7)
        unit(2, mot[i], {M:1, rr[2*row]:3, rr[2*row+1]:3,
                         cc[2*col]:3, cc[2*col+1]:3}, -5.25, eps, 20)
    W, b, P = att(3, "spatial")
    for j, src in enumerate(im+mot):
        W[2*D+j, src] = 1
        P[src,j] = (196 if j<196 else 49)/eps
    # The residual scatter remaining in one local bin is <0.002. Constant
    # scatter pedestals cancel in all the downstream zero-DC projections.

    # Each token evaluates one pose, with each of 98 poses represented twice.
    X, Y = [], []
    for i in range(49):
        if i < 9:
            dx, dy = ((i%3)-1)*.067, ((i//3)-1)*.073
            sx = sy = 1.
            theta = 0.
        else:
            def f(mult):
                return 2*((i*mult) % 1)-1
            dx, dy = .125*f(.618034), .137*f(.414214)
            sx, sy = 1+.23*f(.754878), 1+.24*f(.569840)
            theta = .34*f(.328173)
        co, si = math.cos(theta), math.sin(theta)
        px, py = x-.5-dx, y-.525-dy
        for flip in (1,-1):
            X.append(.5+flip*(co*px+si*py)/sx)
            Y.append(.525+(-si*px+co*py)/sy)
    X, Y = np.array(X), np.array(Y)

    def s(width, *xy):
        return width, tuple(zip(xy[::2],xy[1::2]))

    def field(st):
        width, pts = st
        d = np.full_like(X, 1.e3)
        for (ax,ay),(bx,by) in zip(pts,pts[1:]):
            vx, vy = bx-ax, by-ay
            t = np.clip(((X-ax)*vx+(Y-ay)*vy)/(vx*vx+vy*vy+1.e-12),0,1)
            d = np.minimum(d, (X-ax-t*vx)**2+(Y-ay-t*vy)**2)
        a = np.exp((d.min(axis=1,keepdims=True)-d)*(.5/width**2))
        return a/a.sum(axis=1,keepdims=True)

    def mass(strokes):
        return sum(field(st) for st in strokes)/len(strokes)

    scores = alloc(7)
    pose = np.arange(98)
    ids_r, ids_c = pose//14, pose%14

    def compare(cat, strength, bright, blood, motion_gain=0.0):
        # Two soft ramps per pose yield a signed, bounded comparison. Thus
        # several mutually consistent landmarks beat one specular reflector.
        l = 3+cat if cat<5 else 8
        d = mass(bright)-mass(blood)
        dm = d.reshape(98,7,2,7,2).sum(axis=(2,4))
        p = f"blocks.{l}."
        U, bias = w[p+"fc1.weight"], w[p+"fc1.bias"]
        caplo, caphi, k = -.135, .171, 54.
        for th, sign in ((caplo,1.),(caphi,-1.)):
            ii = count[l]+pose
            count[l] += 98
            assert count[l] <= 1536
            U[ii, im[0]:im[-1]+1] = k*d
            if motion_gain:
                U[ii, mot[0]:mot[-1]+1] = k*motion_gain*dm
            U[ii, np.asarray(rr)[ids_r]] = k*3
            U[ii, np.asarray(rr)[ids_r+7]] = k*3
            U[ii, np.asarray(cc)[ids_c]] = k*3
            bias[ii] = -k*(6+th)
            w[p+"fc2.weight"][scores[cat],ii] = sign*strength/k
        w[p+"fc2.bias"][scores[cat]] += strength*caplo

    # A2C: both walls enclosing one continuous long ventricular lumen.
    # Test outboard myocardium on each side independently; a second cavity
    # must not be rewarded merely for lying on the other side of a septum.
    lv = s(.042,.50,.306,.50,.442,.504,.554)
    la = s(.051,.501,.704,.508,.803)
    lw = s(.036,.481,.234,.42,.335,.381,.473,.39,.594)
    rw = s(.036,.518,.234,.579,.335,.62,.474,.607,.595)
    valve = s(.046,.405,.599,.492,.632,.599,.600)
    compare(0,.165,[lw],[lv])
    compare(0,.165,[rw],[lv])
    compare(0,.135,[s(.050,.365,.388,.322,.542)],[lv])
    compare(0,.135,[s(.050,.633,.388,.679,.542)],[lv])
    compare(0,.17,[valve],[lv,la],1.10)
    compare(0,.13,[s(.041,.387,.648,.382,.737,.407,.808),
                    s(.041,.611,.647,.631,.741,.613,.808)],[la])
    compare(0,.10,[s(.034,.435,.309,.480,.224,.512,.214,.567,.305)],
            [s(.032,.50,.287,.50,.367)])

    # A3C: dark, obliquely continuing outflow tract lies alongside the
    # mitral inlet; the root/atrial partition is an independent landmark.
    lv = s(.045,.500,.304,.488,.422,.473,.552)
    la = s(.050,.448,.699,.458,.797)
    ot = s(.032,.549,.516,.591,.608,.630,.696)
    outer = s(.037,.502,.216,.557,.311,.587,.425,.623,.535,.682,.668)
    curtain = s(.030,.526,.568,.555,.633,.596,.724)
    compare(1,.17,[s(.039,.493,.211,.424,.330,.380,.480,.374,.589)],[lv])
    compare(1,.15,[outer],[lv,ot])
    compare(1,.17,[curtain],[ot,la])
    compare(1,.15,[s(.032,.616,.507,.664,.603,.711,.684)],[ot])
    compare(1,.14,[s(.044,.382,.597,.454,.623,.528,.583)],[lv,la],1.12)
    compare(1,.12,[s(.033,.545,.311,.578,.400,.598,.464)],
            [s(.043,.611,.361,.654,.448),lv])
    compare(1,.10,[s(.039,.376,.652,.365,.736,.388,.799),curtain],[la])

    # A4C: require a septum darker on NEITHER side, not simply a vertical
    # edge. RV is shorter, triangular, and ends closer to the probe than LV.
    lv = s(.044,.536,.288,.559,.408,.578,.554)
    rv = s(.043,.441,.374,.410,.469,.378,.552)
    la = s(.053,.582,.697,.599,.802)
    ra = s(.050,.370,.687,.349,.785)
    sept = s(.032,.504,.254,.494,.371,.477,.499,.469,.605)
    compare(2,.157,[sept],[rv])
    compare(2,.143,[sept],[lv])
    compare(2,.156,[s(.038,.512,.211,.589,.286,.648,.446,.677,.594)],[lv])
    compare(2,.153,[s(.042,.463,.305,.382,.378,.314,.477,.285,.578)],[rv])
    compare(2,.155,[s(.042,.469,.633,.473,.719,.482,.804)],[ra,la])
    compare(2,.123,[s(.046,.294,.591,.376,.616,.464,.583)],[ra,rv],1.1)
    compare(2,.113,[s(.046,.477,.622,.581,.646,.673,.608)],[la,lv],1.1)

    # PSAX mitral: demand closure around the short-axis lumen. The four
    # quadrants are separately capped so two horizontal layers cannot stand
    # in for the lateral parts of the ring.
    def arc(a,b):
        pts = []
        for q in np.linspace(a,b,8):
            pts += [.5+.184*math.cos(q), .535+.162*math.sin(q)]
        return s(.039,*pts)

    pi = math.pi
    li = s(.037,.398,.500,.399,.563)
    ri = s(.037,.602,.499,.601,.564)
    ai = s(.038,.454,.447,.542,.446)
    bi = s(.038,.455,.619,.542,.619)
    compare(3,.155,[arc(2.39,3.91)],[li])
    compare(3,.155,[arc(-.76,.76)],[ri])
    compare(3,.160,[arc(3.87,5.55)],[ai])
    compare(3,.160,[arc(.71,2.43)],[bi])
    compare(3,.14,[arc(3.52,5.04)],[s(.045,.399,.328,.486,.301),ai])
    compare(3,.13,[s(.041,.420,.538,.494,.512,.570,.539)],[ai,bi],1.45)
    compare(3,.10,[arc(.30,1.13),arc(2.02,2.84),
                    arc(3.44,4.27),arc(5.16,5.99)],[ai,bi,li,ri])

    # PLAX: extended near-parallel septal and posterior walls with RV
    # anteriorly, plus the shallower aortic channel and deeper LA at one end.
    lv = s(.047,.282,.539,.387,.526,.486,.507)
    rv = s(.047,.353,.326,.447,.326,.520,.342)
    ivs = s(.036,.256,.435,.371,.422,.473,.417,.565,.390)
    post = s(.039,.248,.639,.369,.658,.463,.632,.534,.598)
    root = s(.033,.566,.465,.654,.436,.739,.424)
    la = s(.052,.586,.620,.656,.627,.732,.610)
    compare(4,.197,[ivs],[lv])
    compare(4,.158,[ivs],[rv])
    compare(4,.172,[post],[lv])
    compare(4,.134,[s(.036,.540,.410,.637,.380,.735,.372),
                    s(.033,.566,.525,.652,.501,.747,.477)],[root])
    compare(4,.133,[s(.037,.562,.533,.646,.505,.735,.487),
                    s(.042,.574,.721,.656,.718,.733,.694)],[la])
    compare(4,.113,[s(.042,.457,.585,.507,.543,.570,.523)],[lv,la],1.20)
    compare(4,.093,[ivs,post],[s(.040,.233,.533,.325,.526)])

    # Independent family-level comparisons. These do not depend on finding
    # the right individual valve or distinguishing the left and right atria.
    mid = s(.042,.507,.292,.502,.421,.498,.553)
    base = s(.046,.489,.691,.504,.774)
    compare(5,.35,[s(.037,.487,.218,.426,.335,.393,.477,.383,.570)],[mid])
    compare(5,.35,[s(.037,.515,.218,.571,.335,.603,.475,.610,.570)],[mid])
    compare(5,.30,[s(.049,.403,.600,.490,.634,.593,.607)],[mid,base],.95)
    mid = s(.044,.386,.522,.480,.519,.562,.511)
    roof = s(.037,.349,.412,.441,.393,.534,.401,.597,.412)
    compare(6,.37,[roof],[mid])
    compare(6,.36,[s(.042,.336,.619,.432,.649,.527,.643,.599,.613)],[mid])
    compare(6,.27,[roof],[s(.045,.368,.317,.463,.295,.544,.317)])

    # A soft search over the pose bank. Six heads in the first block and
    # one in the next keep each family's and each class's alignment separate.
    best = alloc(7)
    for j, src in enumerate(scores):
        l, h = 9+j//6, j%6
        W,b,P = att(l,"spatial")
        o = H*h
        b[o] = 8
        W[D+o,src] = 73
        W[2*D+o,src] = P[best[j],o] = 1

    # Score contrasts rather than five independent activity levels. Distal
    # valve motion and predominantly vertical mid-field walls support the
    # apical family; a shallow layer stack supports the parasternal family.
    # All class-specific landmark scores have total coefficient one.
    for j in range(5):
        head[j,best[:5]] = -2
        head[j,best[j]] += 10
        sign = .8 if j<3 else -1.2
        head[j,best[5]] = 2.9*sign
        head[j,best[6]] = -2.9*sign
        head[j,global_angle] = 3.7*sign
        head[j,basal_m] = 1.65*sign
        head[j,upper_m] = -1.65*sign
    hb[:] = [-.033,.006,.014,-.007,.020]
    return w
```


<details><summary>Prompt (resent after an error, attempt 2)</summary>

Your code could not be run:

ValueError: builder failed inside sandbox:
Traceback (most recent call last):
  File "<string>", line 401, in <module>
    res = fn()
  File "<string>", line 281, in build_weights
    compare(0,.17,[valve],[lv,la],1.10)
    ~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<string>", line 261, in compare
    U[ii, mot[0]:mot[-1]+1] = k*motion_gain*dm
    ~^^^^^^^^^^^^^^^^^^^^^^
ValueError: shape mismatch: value array of shape (98,7,7) could not be broadcast to indexing result of shape (98,49)


Reply with the corrected complete code in a single ```python``` block.


</details>

#### Reply (resent after an error, attempt 2)

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    D, H, N = 384, 64, 196
    w = {}

    def z(name, *shape):
        w[name] = np.zeros(shape, np.float32)
        return w[name]

    ps = z("pos_spatial", N, D)
    pt = z("pos_temporal", 16, D)
    pe = z("patch_embed.weight", D, 256)
    z("patch_embed.bias", D)
    for l in range(12):
        p = f"blocks.{l}."
        for a in ("attn_temporal.", "attn_spatial."):
            z(p+a+"qkv.weight", 3*D, D)
            z(p+a+"qkv.bias", 3*D)
            z(p+a+"proj.weight", D, D)
            z(p+a+"proj.bias", D)
        z(p+"fc1.weight", 1536, D)
        z(p+"fc1.bias", 1536)
        z(p+"fc2.weight", D, 1536)
        z(p+"fc2.bias", D)
    head = z("heads.views.weight", 5, D)
    hb = z("heads.views.bias", 5)

    used = 0

    def alloc(n):
        nonlocal used
        j = used
        used += n
        assert used <= D
        return list(range(j, used))

    def att(l, axis):
        p = f"blocks.{l}.attn_{axis}."
        return w[p+"qkv.weight"], w[p+"qkv.bias"], w[p+"proj.weight"]

    count = [0]*12

    def unit(l, dst, weights, bias, gain=1., k=50.):
        i = count[l]
        count[l] += 1
        assert count[l] <= 1536
        p = f"blocks.{l}."
        for j, v in weights.items():
            w[p+"fc1.weight"][i, j] = k*v
        w[p+"fc1.bias"][i] = k*bias
        w[p+"fc2.weight"][dst, i] = gain/k

    def linear(l, dst, weights, gain=1., absolute=False, k=65.):
        unit(l, dst, weights, 0, gain, k)
        unit(l, dst, {j: -v for j, v in weights.items()}, 0,
             gain if absolute else -gain, k)

    rr, cc, tt = alloc(14), alloc(14), alloc(16)
    xx, yy, sq, window, distal = alloc(5)
    idx = np.arange(N)
    r, c = idx//14, idx%14
    x, y = (c+.5)/14, (r+.5)/14
    gx, gy = c-6.5, r-6.5
    ps[idx, np.asarray(rr)[r]] = 1
    ps[idx, np.asarray(cc)[c]] = 1
    ps[:, xx], ps[:, yy], ps[:, sq] = gx, gy, gx*gx+gy*gy
    ps[:, window] = -0.5*(((x-.50)/(.060+.185*y))**2+((y-.46)/.172)**2)
    ps[:, distal] = -0.5*(((x-.50)/.184)**2+((y-.715)/.112)**2)
    pt[np.arange(16), tt] = 1

    a = (np.arange(16)-7.5)/8
    u, v = np.meshgrid(a, a)

    def filt(f, mean=False):
        j = alloc(1)[0]
        if mean:
            f = f / f.sum()
        else:
            f = f-f.mean()
            f = f / max(np.maximum(f, 0).sum(), 1.e-10)
        pe[j] = f.ravel()
        return j

    mu = filt(np.ones_like(u), True)
    quads = [filt(((sx*u>0) & (sy*v>0)).astype(float), True)
             for sy in (-1, 1) for sx in (-1, 1)]
    groups = []
    for dx, dy in ((1,0), (0,1), (.7071,.7071), (.7071,-.7071)):
        n, t = dx*u+dy*v, -dy*u+dx*v
        group = [filt(n*np.exp(-2*n*n-.9*t*t))]
        for d in (-.38, 0, .38):
            group.append(filt(np.exp(-((n-d)/.27)**2-.8*t*t)
                              -.46*np.exp(-((n-d)/.63)**2-.8*t*t)))
        groups.append(group)
    curved = [filt(np.exp(-4*(u*u+v*v)))]
    for cx, cy in ((-.7,0),(.7,0),(0,-.7),(0,.7)):
        radius = np.sqrt((u-cx)**2+(v-cy)**2)
        curved.append(filt(np.exp(-((radius-.81)/.22)**2)))
    speckle = [filt(np.cos(2*math.pi*q)*np.exp(-.6*(u*u+v*v)))
               for q in (u,v,u-v,u+v)]

    # Temporal mean, previous sampled position, and soft bright/dark phase.
    track = [mu]+quads+[g[0] for g in groups]
    dc, lag = alloc(len(track)), alloc(len(track))
    hi, lo = alloc(2)
    W, b, P = att(0, "temporal")
    for h, ds in enumerate((dc, lag)):
        o = h*H
        for j, (src, dst) in enumerate(zip(track, ds)):
            W[2*D+o+j, src] = P[dst, o+j] = 1
    for t in range(16):
        W[H+max(t-1, 0), tt[t]] = 8
        W[D+H+t, tt[t]] = 17
    for h, dst, sign in ((2,hi,1),(3,lo,-1)):
        o = h*H
        b[o] = 8
        W[D+o, mu] = sign*32
        W[2*D+o, mu] = P[dst, o] = 1

    tissue, movement = alloc(2)
    orient = alloc(4)
    linear(0, tissue, {mu:1}, .50)
    for j in quads:
        unit(0, tissue, {j:1}, -.06, .19/(4*.26))
        unit(0, tissue, {j:1}, -.32, -.19/(4*.26))
    for gs, dest in zip(groups, orient):
        for j in gs:
            linear(0, dest, {j:1}, 1/len(gs), True)
    for gs, strength in ((curved,.105),(speckle,.13)):
        for j in gs:
            linear(0, tissue, {j:1}, strength/len(gs), True)
    for j, d, prev in zip(track, dc, lag):
        amp = .29 if j == mu else (.105 if j in quads else .042)
        linear(0, movement, {j:1, d:-1}, amp, True, 90)
        linear(0, movement, {j:1, prev:-1}, .56*amp, True, 90)
    linear(0, movement, {hi:1, lo:-1}, .30)

    F, M, *O = alloc(6)
    W, b, P = att(1, "temporal")
    for j, (src, dst) in enumerate(zip([tissue,movement]+orient,[F,M]+O)):
        W[2*D+j, src] = P[dst,j] = 1

    # Shifted Gaussian attention supplies coarse spatial derivatives.
    back, local, left, right, up, down = alloc(6)
    W, b, P = att(1, "spatial")
    for h, (dx,dy,k,dest) in enumerate(((0,0,2.45,back),(0,0,1.05,local),
                                          (-1.35,0,.65,left),(1.35,0,.65,right),
                                          (0,-1.35,.65,up),(0,1.35,.65,down))):
        o = h*H
        W[o,xx] = W[o+1,yy] = 8/(k*k)
        b[o], b[o+1], b[o+2] = 8*dx/(k*k), 8*dy/(k*k), 8
        W[D+o,xx] = W[D+o+1,yy] = 1
        W[D+o+2,sq] = -.5/(k*k)
        W[2*D+o,F] = P[dest,o] = 1

    structure, angle = alloc(2)
    linear(1, structure, {F:.92, local:.08, back:-.30})
    # Blank, unsupported regions should not be strong blood-pool evidence.
    unit(1, structure, {local:-1}, .062, 1.25, 100)
    unit(1, structure, {back:-1}, .047, .60, 100)
    for nb, sign in ((left,1),(right,1),(up,-1),(down,-1)):
        linear(1, angle, {F:1, nb:-1}, .40*sign, True)
    linear(1, angle, {left:1,right:-1}, .18, True)
    linear(1, angle, {up:1,down:-1}, -.18, True)
    linear(1, angle, {O[0]:.14,O[1]:-.12})

    global_angle, upper_m, basal_m = alloc(3)
    W, b, P = att(2, "spatial")
    for h, (src, win, dst) in enumerate(((angle,window,global_angle),
                                          (M,window,upper_m),(M,distal,basal_m))):
        o = h*H
        b[o] = 8
        W[D+o,win] = W[2*D+o,src] = P[dst,o] = 1

    # Scatter a 14x14 structural map and a 7x7 motion map, then broadcast.
    im, mot = alloc(196), alloc(49)
    eps = 1/1024
    for i in range(196):
        unit(2, im[i], {structure:1, rr[i//14]:3, cc[i%14]:3},
             -5.25, eps, 20)
    for i in range(49):
        row, col = divmod(i,7)
        unit(2, mot[i], {M:1, rr[2*row]:3, rr[2*row+1]:3,
                         cc[2*col]:3, cc[2*col+1]:3}, -5.25, eps, 20)
    W, b, P = att(3, "spatial")
    for j, src in enumerate(im+mot):
        W[2*D+j, src] = 1
        P[src,j] = (196 if j<196 else 49)/eps

    # Each token evaluates one pose; each of 98 poses is represented twice.
    X, Y = [], []
    for i in range(49):
        if i < 9:
            dx, dy = ((i%3)-1)*.067, ((i//3)-1)*.073
            sx = sy = 1.
            theta = 0.
        else:
            def f(mult):
                return 2*((i*mult) % 1)-1
            dx, dy = .125*f(.618034), .137*f(.414214)
            sx, sy = 1+.23*f(.754878), 1+.24*f(.569840)
            theta = .34*f(.328173)
        co, si = math.cos(theta), math.sin(theta)
        px, py = x-.5-dx, y-.525-dy
        for flip in (1,-1):
            X.append(.5+flip*(co*px+si*py)/sx)
            Y.append(.525+(-si*px+co*py)/sy)
    X, Y = np.array(X), np.array(Y)

    def s(width, *xy):
        return width, tuple(zip(xy[::2],xy[1::2]))

    def field(st):
        width, pts = st
        d = np.full_like(X, 1.e3)
        for (ax,ay),(bx,by) in zip(pts,pts[1:]):
            vx, vy = bx-ax, by-ay
            t = np.clip(((X-ax)*vx+(Y-ay)*vy)/(vx*vx+vy*vy+1.e-12),0,1)
            d = np.minimum(d, (X-ax-t*vx)**2+(Y-ay-t*vy)**2)
        a = np.exp((d.min(axis=1,keepdims=True)-d)*(.5/width**2))
        return a/a.sum(axis=1,keepdims=True)

    def mass(strokes):
        return sum(field(st) for st in strokes)/len(strokes)

    scores = alloc(7)
    pose = np.arange(98)
    ids_r, ids_c = pose//14, pose%14

    def compare(cat, strength, bright, blood, motion_gain=0.0):
        l = 3+cat if cat<5 else 8
        d = mass(bright)-mass(blood)
        # Sum each 2x2 patch group, then flatten its 7x7 grid in the
        # same row-major order as mot[row*7+col]: one 49-vector per pose.
        dm = d.reshape(98,7,2,7,2).sum(axis=(2,4)).reshape(98,49)
        p = f"blocks.{l}."
        U, bias = w[p+"fc1.weight"], w[p+"fc1.bias"]
        caplo, caphi, k = -.135, .171, 54.
        for th, sign in ((caplo,1.),(caphi,-1.)):
            ii = count[l]+pose
            count[l] += 98
            assert count[l] <= 1536
            U[ii, im[0]:im[-1]+1] = k*d
            if motion_gain:
                U[ii, mot[0]:mot[-1]+1] = k*motion_gain*dm
            U[ii, np.asarray(rr)[ids_r]] = k*3
            U[ii, np.asarray(rr)[ids_r+7]] = k*3
            U[ii, np.asarray(cc)[ids_c]] = k*3
            bias[ii] = -k*(6+th)
            w[p+"fc2.weight"][scores[cat],ii] = sign*strength/k
        w[p+"fc2.bias"][scores[cat]] += strength*caplo

    # A2C: both walls enclosing one continuous long ventricular lumen.
    lv = s(.042,.50,.306,.50,.442,.504,.554)
    la = s(.051,.501,.704,.508,.803)
    lw = s(.036,.481,.234,.42,.335,.381,.473,.39,.594)
    rw = s(.036,.518,.234,.579,.335,.62,.474,.607,.595)
    valve = s(.046,.405,.599,.492,.632,.599,.600)
    compare(0,.165,[lw],[lv])
    compare(0,.165,[rw],[lv])
    compare(0,.135,[s(.050,.365,.388,.322,.542)],[lv])
    compare(0,.135,[s(.050,.633,.388,.679,.542)],[lv])
    compare(0,.17,[valve],[lv,la],1.10)
    compare(0,.13,[s(.041,.387,.648,.382,.737,.407,.808),
                    s(.041,.611,.647,.631,.741,.613,.808)],[la])
    compare(0,.10,[s(.034,.435,.309,.480,.224,.512,.214,.567,.305)],
            [s(.032,.50,.287,.50,.367)])

    # A3C: an oblique outflow tract alongside the mitral inlet.
    lv = s(.045,.500,.304,.488,.422,.473,.552)
    la = s(.050,.448,.699,.458,.797)
    ot = s(.032,.549,.516,.591,.608,.630,.696)
    outer = s(.037,.502,.216,.557,.311,.587,.425,.623,.535,.682,.668)
    curtain = s(.030,.526,.568,.555,.633,.596,.724)
    compare(1,.17,[s(.039,.493,.211,.424,.330,.380,.480,.374,.589)],[lv])
    compare(1,.15,[outer],[lv,ot])
    compare(1,.17,[curtain],[ot,la])
    compare(1,.15,[s(.032,.616,.507,.664,.603,.711,.684)],[ot])
    compare(1,.14,[s(.044,.382,.597,.454,.623,.528,.583)],[lv,la],1.12)
    compare(1,.12,[s(.033,.545,.311,.578,.400,.598,.464)],
            [s(.043,.611,.361,.654,.448),lv])
    compare(1,.10,[s(.039,.376,.652,.365,.736,.388,.799),curtain],[la])

    # A4C: a bright septum with dark blood pools on both sides.
    lv = s(.044,.536,.288,.559,.408,.578,.554)
    rv = s(.043,.441,.374,.410,.469,.378,.552)
    la = s(.053,.582,.697,.599,.802)
    ra = s(.050,.370,.687,.349,.785)
    sept = s(.032,.504,.254,.494,.371,.477,.499,.469,.605)
    compare(2,.157,[sept],[rv])
    compare(2,.143,[sept],[lv])
    compare(2,.156,[s(.038,.512,.211,.589,.286,.648,.446,.677,.594)],[lv])
    compare(2,.153,[s(.042,.463,.305,.382,.378,.314,.477,.285,.578)],[rv])
    compare(2,.155,[s(.042,.469,.633,.473,.719,.482,.804)],[ra,la])
    compare(2,.123,[s(.046,.294,.591,.376,.616,.464,.583)],[ra,rv],1.1)
    compare(2,.113,[s(.046,.477,.622,.581,.646,.673,.608)],[la,lv],1.1)

    # PSAX mitral: separately score closure around the short-axis lumen.
    def arc(a,b):
        pts = []
        for q in np.linspace(a,b,8):
            pts += [.5+.184*math.cos(q), .535+.162*math.sin(q)]
        return s(.039,*pts)

    li = s(.037,.398,.500,.399,.563)
    ri = s(.037,.602,.499,.601,.564)
    ai = s(.038,.454,.447,.542,.446)
    bi = s(.038,.455,.619,.542,.619)
    compare(3,.155,[arc(2.39,3.91)],[li])
    compare(3,.155,[arc(-.76,.76)],[ri])
    compare(3,.160,[arc(3.87,5.55)],[ai])
    compare(3,.160,[arc(.71,2.43)],[bi])
    compare(3,.14,[arc(3.52,5.04)],[s(.045,.399,.328,.486,.301),ai])
    compare(3,.13,[s(.041,.420,.538,.494,.512,.570,.539)],[ai,bi],1.45)
    compare(3,.10,[arc(.30,1.13),arc(2.02,2.84),
                    arc(3.44,4.27),arc(5.16,5.99)],[ai,bi,li,ri])

    # PLAX: septum and posterior wall, with a shallower root and deeper LA.
    lv = s(.047,.282,.539,.387,.526,.486,.507)
    rv = s(.047,.353,.326,.447,.326,.520,.342)
    ivs = s(.036,.256,.435,.371,.422,.473,.417,.565,.390)
    post = s(.039,.248,.639,.369,.658,.463,.632,.534,.598)
    root = s(.033,.566,.465,.654,.436,.739,.424)
    la = s(.052,.586,.620,.656,.627,.732,.610)
    compare(4,.197,[ivs],[lv])
    compare(4,.158,[ivs],[rv])
    compare(4,.172,[post],[lv])
    compare(4,.134,[s(.036,.540,.410,.637,.380,.735,.372),
                    s(.033,.566,.525,.652,.501,.747,.477)],[root])
    compare(4,.133,[s(.037,.562,.533,.646,.505,.735,.487),
                    s(.042,.574,.721,.656,.718,.733,.694)],[la])
    compare(4,.113,[s(.042,.457,.585,.507,.543,.570,.523)],[lv,la],1.20)
    compare(4,.093,[ivs,post],[s(.040,.233,.533,.325,.526)])

    # Family-level comparisons: long apical cavity versus parasternal layers.
    mid = s(.042,.507,.292,.502,.421,.498,.553)
    base = s(.046,.489,.691,.504,.774)
    compare(5,.35,[s(.037,.487,.218,.426,.335,.393,.477,.383,.570)],[mid])
    compare(5,.35,[s(.037,.515,.218,.571,.335,.603,.475,.610,.570)],[mid])
    compare(5,.30,[s(.049,.403,.600,.490,.634,.593,.607)],[mid,base],.95)
    mid = s(.044,.386,.522,.480,.519,.562,.511)
    roof = s(.037,.349,.412,.441,.393,.534,.401,.597,.412)
    compare(6,.37,[roof],[mid])
    compare(6,.36,[s(.042,.336,.619,.432,.649,.527,.643,.599,.613)],[mid])
    compare(6,.27,[roof],[s(.045,.368,.317,.463,.295,.544,.317)])

    best = alloc(7)
    for j, src in enumerate(scores):
        l, h = 9+j//6, j%6
        W,b,P = att(l,"spatial")
        o = H*h
        b[o] = 8
        W[D+o,src] = 73
        W[2*D+o,src] = P[best[j],o] = 1

    for j in range(5):
        head[j,best[:5]] = -2
        head[j,best[j]] += 10
        sign = .8 if j<3 else -1.2
        head[j,best[5]] = 2.9*sign
        head[j,best[6]] = -2.9*sign
        head[j,global_angle] = 3.7*sign
        head[j,basal_m] = 1.65*sign
        head[j,upper_m] = -1.65*sign
    hb[:] = [-.033,.006,.014,-.007,.020]
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.360 (chance 0.200), accuracy 0.360
class            recall    clips you assigned to it
A2C               0.750                         136
A3C               0.067                           5
A4C               0.350                          75
PSAX Mitral       0.350                          52
PLAX Standard     0.283                          32
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        45             0             7             5             3
A3C                        38             4            16             0             2
A4C                        34             1            21             2             2
PSAX Mitral                11             0            20            21             8
PLAX Standard               8             0            11            24            17
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    D, H, N = 384, 64, 196
    w = {}

    def z(name, *shape):
        w[name] = np.zeros(shape, np.float32)
        return w[name]

    ps = z("pos_spatial", N, D)
    pt = z("pos_temporal", 16, D)
    pe = z("patch_embed.weight", D, 256)
    z("patch_embed.bias", D)
    for l in range(12):
        p = f"blocks.{l}."
        for a in ("attn_temporal.", "attn_spatial."):
            z(p+a+"qkv.weight", 3*D, D)
            z(p+a+"qkv.bias", 3*D)
            z(p+a+"proj.weight", D, D)
            z(p+a+"proj.bias", D)
        z(p+"fc1.weight", 1536, D)
        z(p+"fc1.bias", 1536)
        z(p+"fc2.weight", D, 1536)
        z(p+"fc2.bias", D)
    head = z("heads.views.weight", 5, D)
    hb = z("heads.views.bias", 5)

    used = 0

    def alloc(n):
        nonlocal used
        j = used
        used += n
        assert used <= D
        return list(range(j, used))

    def att(l, axis):
        p = f"blocks.{l}.attn_{axis}."
        return w[p+"qkv.weight"], w[p+"qkv.bias"], w[p+"proj.weight"]

    count = [0]*12

    def unit(l, dst, weights, bias, gain=1., k=50.):
        i = count[l]
        count[l] += 1
        assert count[l] <= 1536
        p = f"blocks.{l}."
        for j, v in weights.items():
            w[p+"fc1.weight"][i, j] = k*v
        w[p+"fc1.bias"][i] = k*bias
        w[p+"fc2.weight"][dst, i] = gain/k

    def linear(l, dst, weights, gain=1., absolute=False, k=65.):
        unit(l, dst, weights, 0, gain, k)
        unit(l, dst, {j: -v for j, v in weights.items()}, 0,
             gain if absolute else -gain, k)

    rr, cc, tt = alloc(14), alloc(14), alloc(16)
    xx, yy, sq, window, distal = alloc(5)
    idx = np.arange(N)
    r, c = idx//14, idx%14
    x, y = (c+.5)/14, (r+.5)/14
    gx, gy = c-6.5, r-6.5
    ps[idx, np.asarray(rr)[r]] = 1
    ps[idx, np.asarray(cc)[c]] = 1
    ps[:, xx], ps[:, yy], ps[:, sq] = gx, gy, gx*gx+gy*gy
    ps[:, window] = -0.5*(((x-.50)/(.060+.185*y))**2+((y-.46)/.172)**2)
    ps[:, distal] = -0.5*(((x-.50)/.184)**2+((y-.715)/.112)**2)
    pt[np.arange(16), tt] = 1

    a = (np.arange(16)-7.5)/8
    u, v = np.meshgrid(a, a)

    def filt(f, mean=False):
        j = alloc(1)[0]
        if mean:
            f = f / f.sum()
        else:
            f = f-f.mean()
            f = f / max(np.maximum(f, 0).sum(), 1.e-10)
        pe[j] = f.ravel()
        return j

    mu = filt(np.ones_like(u), True)
    quads = [filt(((sx*u>0) & (sy*v>0)).astype(float), True)
             for sy in (-1, 1) for sx in (-1, 1)]
    groups = []
    for dx, dy in ((1,0), (0,1), (.7071,.7071), (.7071,-.7071)):
        n, t = dx*u+dy*v, -dy*u+dx*v
        group = [filt(n*np.exp(-2*n*n-.9*t*t))]
        for d in (-.38, 0, .38):
            group.append(filt(np.exp(-((n-d)/.27)**2-.8*t*t)
                              -.46*np.exp(-((n-d)/.63)**2-.8*t*t)))
        groups.append(group)
    curved = [filt(np.exp(-4*(u*u+v*v)))]
    for cx, cy in ((-.7,0),(.7,0),(0,-.7),(0,.7)):
        radius = np.sqrt((u-cx)**2+(v-cy)**2)
        curved.append(filt(np.exp(-((radius-.81)/.22)**2)))
    speckle = [filt(np.cos(2*math.pi*q)*np.exp(-.6*(u*u+v*v)))
               for q in (u,v,u-v,u+v)]

    # Temporal mean, previous sampled position, and soft bright/dark phase.
    track = [mu]+quads+[g[0] for g in groups]
    dc, lag = alloc(len(track)), alloc(len(track))
    hi, lo = alloc(2)
    W, b, P = att(0, "temporal")
    for h, ds in enumerate((dc, lag)):
        o = h*H
        for j, (src, dst) in enumerate(zip(track, ds)):
            W[2*D+o+j, src] = P[dst, o+j] = 1
    for t in range(16):
        W[H+max(t-1, 0), tt[t]] = 8
        W[D+H+t, tt[t]] = 17
    for h, dst, sign in ((2,hi,1),(3,lo,-1)):
        o = h*H
        b[o] = 8
        W[D+o, mu] = sign*32
        W[2*D+o, mu] = P[dst, o] = 1

    tissue, movement = alloc(2)
    orient = alloc(4)
    linear(0, tissue, {mu:1}, .50)
    for j in quads:
        unit(0, tissue, {j:1}, -.06, .19/(4*.26))
        unit(0, tissue, {j:1}, -.32, -.19/(4*.26))
    for gs, dest in zip(groups, orient):
        for j in gs:
            linear(0, dest, {j:1}, 1/len(gs), True)
    for gs, strength in ((curved,.105),(speckle,.13)):
        for j in gs:
            linear(0, tissue, {j:1}, strength/len(gs), True)
    for j, d, prev in zip(track, dc, lag):
        amp = .29 if j == mu else (.105 if j in quads else .042)
        linear(0, movement, {j:1, d:-1}, amp, True, 90)
        linear(0, movement, {j:1, prev:-1}, .56*amp, True, 90)
    linear(0, movement, {hi:1, lo:-1}, .30)

    F, M, *O = alloc(6)
    W, b, P = att(1, "temporal")
    for j, (src, dst) in enumerate(zip([tissue,movement]+orient,[F,M]+O)):
        W[2*D+j, src] = P[dst,j] = 1

    # Shifted Gaussian attention supplies coarse spatial derivatives.
    back, local, left, right, up, down = alloc(6)
    W, b, P = att(1, "spatial")
    for h, (dx,dy,k,dest) in enumerate(((0,0,2.45,back),(0,0,1.05,local),
                                          (-1.35,0,.65,left),(1.35,0,.65,right),
                                          (0,-1.35,.65,up),(0,1.35,.65,down))):
        o = h*H
        W[o,xx] = W[o+1,yy] = 8/(k*k)
        b[o], b[o+1], b[o+2] = 8*dx/(k*k), 8*dy/(k*k), 8
        W[D+o,xx] = W[D+o+1,yy] = 1
        W[D+o+2,sq] = -.5/(k*k)
        W[2*D+o,F] = P[dest,o] = 1

    structure, angle = alloc(2)
    linear(1, structure, {F:.92, local:.08, back:-.30})
    # Blank, unsupported regions should not be strong blood-pool evidence.
    unit(1, structure, {local:-1}, .062, 1.25, 100)
    unit(1, structure, {back:-1}, .047, .60, 100)
    for nb, sign in ((left,1),(right,1),(up,-1),(down,-1)):
        linear(1, angle, {F:1, nb:-1}, .40*sign, True)
    linear(1, angle, {left:1,right:-1}, .18, True)
    linear(1, angle, {up:1,down:-1}, -.18, True)
    linear(1, angle, {O[0]:.14,O[1]:-.12})

    global_angle, upper_m, basal_m = alloc(3)
    W, b, P = att(2, "spatial")
    for h, (src, win, dst) in enumerate(((angle,window,global_angle),
                                          (M,window,upper_m),(M,distal,basal_m))):
        o = h*H
        b[o] = 8
        W[D+o,win] = W[2*D+o,src] = P[dst,o] = 1

    # Scatter a 14x14 structural map and a 7x7 motion map, then broadcast.
    im, mot = alloc(196), alloc(49)
    eps = 1/1024
    for i in range(196):
        unit(2, im[i], {structure:1, rr[i//14]:3, cc[i%14]:3},
             -5.25, eps, 20)
    for i in range(49):
        row, col = divmod(i,7)
        unit(2, mot[i], {M:1, rr[2*row]:3, rr[2*row+1]:3,
                         cc[2*col]:3, cc[2*col+1]:3}, -5.25, eps, 20)
    W, b, P = att(3, "spatial")
    for j, src in enumerate(im+mot):
        W[2*D+j, src] = 1
        P[src,j] = (196 if j<196 else 49)/eps

    # Each token evaluates one pose; each of 98 poses is represented twice.
    X, Y = [], []
    for i in range(49):
        if i < 9:
            dx, dy = ((i%3)-1)*.067, ((i//3)-1)*.073
            sx = sy = 1.
            theta = 0.
        else:
            def f(mult):
                return 2*((i*mult) % 1)-1
            dx, dy = .125*f(.618034), .137*f(.414214)
            sx, sy = 1+.23*f(.754878), 1+.24*f(.569840)
            theta = .34*f(.328173)
        co, si = math.cos(theta), math.sin(theta)
        px, py = x-.5-dx, y-.525-dy
        for flip in (1,-1):
            X.append(.5+flip*(co*px+si*py)/sx)
            Y.append(.525+(-si*px+co*py)/sy)
    X, Y = np.array(X), np.array(Y)

    def s(width, *xy):
        return width, tuple(zip(xy[::2],xy[1::2]))

    def field(st):
        width, pts = st
        d = np.full_like(X, 1.e3)
        for (ax,ay),(bx,by) in zip(pts,pts[1:]):
            vx, vy = bx-ax, by-ay
            t = np.clip(((X-ax)*vx+(Y-ay)*vy)/(vx*vx+vy*vy+1.e-12),0,1)
            d = np.minimum(d, (X-ax-t*vx)**2+(Y-ay-t*vy)**2)
        a = np.exp((d.min(axis=1,keepdims=True)-d)*(.5/width**2))
        return a/a.sum(axis=1,keepdims=True)

    def mass(strokes):
        return sum(field(st) for st in strokes)/len(strokes)

    scores = alloc(7)
    pose = np.arange(98)
    ids_r, ids_c = pose//14, pose%14

    def compare(cat, strength, bright, blood, motion_gain=0.0):
        l = 3+cat if cat<5 else 8
        d = mass(bright)-mass(blood)
        # Sum each 2x2 patch group, then flatten its 7x7 grid in the
        # same row-major order as mot[row*7+col]: one 49-vector per pose.
        dm = d.reshape(98,7,2,7,2).sum(axis=(2,4)).reshape(98,49)
        p = f"blocks.{l}."
        U, bias = w[p+"fc1.weight"], w[p+"fc1.bias"]
        caplo, caphi, k = -.135, .171, 54.
        for th, sign in ((caplo,1.),(caphi,-1.)):
            ii = count[l]+pose
            count[l] += 98
            assert count[l] <= 1536
            U[ii, im[0]:im[-1]+1] = k*d
            if motion_gain:
                U[ii, mot[0]:mot[-1]+1] = k*motion_gain*dm
            U[ii, np.asarray(rr)[ids_r]] = k*3
            U[ii, np.asarray(rr)[ids_r+7]] = k*3
            U[ii, np.asarray(cc)[ids_c]] = k*3
            bias[ii] = -k*(6+th)
            w[p+"fc2.weight"][scores[cat],ii] = sign*strength/k
        w[p+"fc2.bias"][scores[cat]] += strength*caplo

    # A2C: both walls enclosing one continuous long ventricular lumen.
    lv = s(.042,.50,.306,.50,.442,.504,.554)
    la = s(.051,.501,.704,.508,.803)
    lw = s(.036,.481,.234,.42,.335,.381,.473,.39,.594)
    rw = s(.036,.518,.234,.579,.335,.62,.474,.607,.595)
    valve = s(.046,.405,.599,.492,.632,.599,.600)
    compare(0,.165,[lw],[lv])
    compare(0,.165,[rw],[lv])
    compare(0,.135,[s(.050,.365,.388,.322,.542)],[lv])
    compare(0,.135,[s(.050,.633,.388,.679,.542)],[lv])
    compare(0,.17,[valve],[lv,la],1.10)
    compare(0,.13,[s(.041,.387,.648,.382,.737,.407,.808),
                    s(.041,.611,.647,.631,.741,.613,.808)],[la])
    compare(0,.10,[s(.034,.435,.309,.480,.224,.512,.214,.567,.305)],
            [s(.032,.50,.287,.50,.367)])

    # A3C: an oblique outflow tract alongside the mitral inlet.
    lv = s(.045,.500,.304,.488,.422,.473,.552)
    la = s(.050,.448,.699,.458,.797)
    ot = s(.032,.549,.516,.591,.608,.630,.696)
    outer = s(.037,.502,.216,.557,.311,.587,.425,.623,.535,.682,.668)
    curtain = s(.030,.526,.568,.555,.633,.596,.724)
    compare(1,.17,[s(.039,.493,.211,.424,.330,.380,.480,.374,.589)],[lv])
    compare(1,.15,[outer],[lv,ot])
    compare(1,.17,[curtain],[ot,la])
    compare(1,.15,[s(.032,.616,.507,.664,.603,.711,.684)],[ot])
    compare(1,.14,[s(.044,.382,.597,.454,.623,.528,.583)],[lv,la],1.12)
    compare(1,.12,[s(.033,.545,.311,.578,.400,.598,.464)],
            [s(.043,.611,.361,.654,.448),lv])
    compare(1,.10,[s(.039,.376,.652,.365,.736,.388,.799),curtain],[la])

    # A4C: a bright septum with dark blood pools on both sides.
    lv = s(.044,.536,.288,.559,.408,.578,.554)
    rv = s(.043,.441,.374,.410,.469,.378,.552)
    la = s(.053,.582,.697,.599,.802)
    ra = s(.050,.370,.687,.349,.785)
    sept = s(.032,.504,.254,.494,.371,.477,.499,.469,.605)
    compare(2,.157,[sept],[rv])
    compare(2,.143,[sept],[lv])
    compare(2,.156,[s(.038,.512,.211,.589,.286,.648,.446,.677,.594)],[lv])
    compare(2,.153,[s(.042,.463,.305,.382,.378,.314,.477,.285,.578)],[rv])
    compare(2,.155,[s(.042,.469,.633,.473,.719,.482,.804)],[ra,la])
    compare(2,.123,[s(.046,.294,.591,.376,.616,.464,.583)],[ra,rv],1.1)
    compare(2,.113,[s(.046,.477,.622,.581,.646,.673,.608)],[la,lv],1.1)

    # PSAX mitral: separately score closure around the short-axis lumen.
    def arc(a,b):
        pts = []
        for q in np.linspace(a,b,8):
            pts += [.5+.184*math.cos(q), .535+.162*math.sin(q)]
        return s(.039,*pts)

    li = s(.037,.398,.500,.399,.563)
    ri = s(.037,.602,.499,.601,.564)
    ai = s(.038,.454,.447,.542,.446)
    bi = s(.038,.455,.619,.542,.619)
    compare(3,.155,[arc(2.39,3.91)],[li])
    compare(3,.155,[arc(-.76,.76)],[ri])
    compare(3,.160,[arc(3.87,5.55)],[ai])
    compare(3,.160,[arc(.71,2.43)],[bi])
    compare(3,.14,[arc(3.52,5.04)],[s(.045,.399,.328,.486,.301),ai])
    compare(3,.13,[s(.041,.420,.538,.494,.512,.570,.539)],[ai,bi],1.45)
    compare(3,.10,[arc(.30,1.13),arc(2.02,2.84),
                    arc(3.44,4.27),arc(5.16,5.99)],[ai,bi,li,ri])

    # PLAX: septum and posterior wall, with a shallower root and deeper LA.
    lv = s(.047,.282,.539,.387,.526,.486,.507)
    rv = s(.047,.353,.326,.447,.326,.520,.342)
    ivs = s(.036,.256,.435,.371,.422,.473,.417,.565,.390)
    post = s(.039,.248,.639,.369,.658,.463,.632,.534,.598)
    root = s(.033,.566,.465,.654,.436,.739,.424)
    la = s(.052,.586,.620,.656,.627,.732,.610)
    compare(4,.197,[ivs],[lv])
    compare(4,.158,[ivs],[rv])
    compare(4,.172,[post],[lv])
    compare(4,.134,[s(.036,.540,.410,.637,.380,.735,.372),
                    s(.033,.566,.525,.652,.501,.747,.477)],[root])
    compare(4,.133,[s(.037,.562,.533,.646,.505,.735,.487),
                    s(.042,.574,.721,.656,.718,.733,.694)],[la])
    compare(4,.113,[s(.042,.457,.585,.507,.543,.570,.523)],[lv,la],1.20)
    compare(4,.093,[ivs,post],[s(.040,.233,.533,.325,.526)])

    # Family-level comparisons: long apical cavity versus parasternal layers.
    mid = s(.042,.507,.292,.502,.421,.498,.553)
    base = s(.046,.489,.691,.504,.774)
    compare(5,.35,[s(.037,.487,.218,.426,.335,.393,.477,.383,.570)],[mid])
    compare(5,.35,[s(.037,.515,.218,.571,.335,.603,.475,.610,.570)],[mid])
    compare(5,.30,[s(.049,.403,.600,.490,.634,.593,.607)],[mid,base],.95)
    mid = s(.044,.386,.522,.480,.519,.562,.511)
    roof = s(.037,.349,.412,.441,.393,.534,.401,.597,.412)
    compare(6,.37,[roof],[mid])
    compare(6,.36,[s(.042,.336,.619,.432,.649,.527,.643,.599,.613)],[mid])
    compare(6,.27,[roof],[s(.045,.368,.317,.463,.295,.544,.317)])

    best = alloc(7)
    for j, src in enumerate(scores):
        l, h = 9+j//6, j%6
        W,b,P = att(l,"spatial")
        o = H*h
        b[o] = 8
        W[D+o,src] = 73
        W[2*D+o,src] = P[best[j],o] = 1

    for j in range(5):
        head[j,best[:5]] = -2
        head[j,best[j]] += 10
        sign = .8 if j<3 else -1.2
        head[j,best[5]] = 2.9*sign
        head[j,best[6]] = -2.9*sign
        head[j,global_angle] = 3.7*sign
        head[j,basal_m] = 1.65*sign
        head[j,upper_m] = -1.65*sign
    hb[:] = [-.033,.006,.014,-.007,.020]
    return w
```

</details>

## Round 2

<details><summary>Prompt</summary>

Results of round 1 (you have 4 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `views`: balanced accuracy 0.360 (chance 0.200), accuracy 0.360
class            recall    clips you assigned to it
A2C               0.750                         136
A3C               0.067                           5
A4C               0.350                          75
PSAX Mitral       0.350                          52
PLAX Standard     0.283                          32
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        45             0             7             5             3
A3C                        38             4            16             0             2
A4C                        34             1            21             2             2
PSAX Mitral                11             0            20            21             8
PLAX Standard               8             0            11            24            17

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # Use separate tests for the view family and the anatomy within a family.
    # In particular, finding one good LV is not sufficient evidence for A2C:
    # a second chamber or an outflow tract can occur beside that same LV.
    D, H, N = 384, 64, 196
    w = {}

    def zero(key, *shape):
        w[key] = np.zeros(shape, dtype=np.float32)
        return w[key]

    ps = zero("pos_spatial", N, D)
    pt = zero("pos_temporal", 16, D)
    pe = zero("patch_embed.weight", D, 256)
    zero("patch_embed.bias", D)
    for l in range(12):
        p = f"blocks.{l}."
        for a in ("attn_temporal.", "attn_spatial."):
            zero(p+a+"qkv.weight", 3*D, D)
            zero(p+a+"qkv.bias", 3*D)
            zero(p+a+"proj.weight", D, D)
            zero(p+a+"proj.bias", D)
        zero(p+"fc1.weight", 1536, D)
        zero(p+"fc1.bias", 1536)
        zero(p+"fc2.weight", D, 1536)
        zero(p+"fc2.bias", D)
    head = zero("heads.views.weight", 5, D)
    hb = zero("heads.views.bias", 5)

    cursor = 0

    def alloc(n):
        nonlocal cursor
        j = cursor
        cursor += n
        assert cursor <= D
        return list(range(j, cursor))

    def att(l, axis):
        p = f"blocks.{l}.attn_{axis}."
        return w[p+"qkv.weight"], w[p+"qkv.bias"], w[p+"proj.weight"]

    count = [0]*12

    def unit(l, dst, weights, bias, gain, k):
        i = count[l]
        count[l] += 1
        assert count[l] <= 1536
        p = f"blocks.{l}."
        for j, val in weights.items():
            w[p+"fc1.weight"][i, j] = k*val
        w[p+"fc1.bias"][i] = k*bias
        w[p+"fc2.weight"][dst, i] = gain/k

    def linear(l, dst, weights, gain=1., absolute=False, k=65.):
        unit(l, dst, weights, 0., gain, k)
        unit(l, dst, {j:-v for j,v in weights.items()}, 0.,
             gain if absolute else -gain, k)

    rr, cc, tt = alloc(14), alloc(14), alloc(16)
    xx, yy, sq, window, distal = alloc(5)
    idx = np.arange(N)
    r, c = idx//14, idx%14
    x, y = (c+.5)/14, (r+.5)/14
    gx, gy = c-6.5, r-6.5
    ps[idx, np.asarray(rr)[r]] = 1
    ps[idx, np.asarray(cc)[c]] = 1
    ps[:,xx], ps[:,yy], ps[:,sq] = gx, gy, gx*gx+gy*gy
    ps[:,window] = -.5*(((x-.50)/(.060+.185*y))**2+((y-.46)/.172)**2)
    ps[:,distal] = -.5*(((x-.50)/.184)**2+((y-.715)/.112)**2)
    pt[np.arange(16), tt] = 1

    a = (np.arange(16)-7.5)/8
    u, v = np.meshgrid(a, a)

    def filt(f, dc=False):
        j = alloc(1)[0]
        if dc:
            f = f/f.sum()
        else:
            f = f-f.mean()
            f = f/max(np.maximum(f,0).sum(), 1.e-10)
        pe[j] = f.ravel()
        return j

    mu = filt(np.ones_like(u), True)
    quads = [filt(((sx*u>0) & (sy*v>0)).astype(float), True)
             for sy in (-1,1) for sx in (-1,1)]
    groups = []
    for dx,dy in ((1,0),(0,1),(.7071,.7071),(.7071,-.7071)):
        n,t = dx*u+dy*v, -dy*u+dx*v
        gs = [filt(n*np.exp(-2*n*n-.9*t*t))]
        for d in (-.38,0,.38):
            gs.append(filt(np.exp(-((n-d)/.27)**2-.8*t*t)
                           -.46*np.exp(-((n-d)/.63)**2-.8*t*t)))
        groups.append(gs)
    curved = [filt(np.exp(-4*(u*u+v*v)))]
    for cx,cy in ((-.7,0),(.7,0),(0,-.7),(0,.7)):
        radius = np.sqrt((u-cx)**2+(v-cy)**2)
        curved.append(filt(np.exp(-((radius-.81)/.22)**2)))
    speckle = [filt(np.cos(2*math.pi*q)*np.exp(-.6*(u*u+v*v)))
               for q in (u,v,u-v,u+v)]

    # Average, lagged, and soft extremal phases of the cardiac cycle.
    track = [mu]+quads+[g[0] for g in groups]
    dc, lag = alloc(len(track)), alloc(len(track))
    hi, lo = alloc(2)
    W,b,P = att(0,"temporal")
    for h,ds in enumerate((dc,lag)):
        o = h*H
        for j,(src,dst) in enumerate(zip(track,ds)):
            W[2*D+o+j,src] = P[dst,o+j] = 1
    for t in range(16):
        W[H+max(t-1,0),tt[t]] = 8
        W[D+H+t,tt[t]] = 17
    for h,dst,sign in ((2,hi,1),(3,lo,-1)):
        o = h*H
        b[o] = 8
        W[D+o,mu] = sign*32
        W[2*D+o,mu] = P[dst,o] = 1

    tissue,movement = alloc(2)
    orient = alloc(4)
    linear(0,tissue,{mu:1},.50)
    for j in quads:
        unit(0,tissue,{j:1},-.06,.19/(4*.26),50)
        unit(0,tissue,{j:1},-.32,-.19/(4*.26),50)
    for gs,dst in zip(groups,orient):
        for j in gs:
            linear(0,dst,{j:1},1/len(gs),True)
    for gs,strength in ((curved,.105),(speckle,.13)):
        for j in gs:
            linear(0,tissue,{j:1},strength/len(gs),True)
    for j,d,prev in zip(track,dc,lag):
        amp = .29 if j==mu else (.105 if j in quads else .042)
        linear(0,movement,{j:1,d:-1},amp,True,90)
        linear(0,movement,{j:1,prev:-1},.56*amp,True,90)
    linear(0,movement,{hi:1,lo:-1},.30)

    F,M,*O = alloc(6)
    W,b,P = att(1,"temporal")
    for j,(src,dst) in enumerate(zip([tissue,movement]+orient,[F,M]+O)):
        W[2*D+j,src] = P[dst,j] = 1

    back,local,left,right,up,down = alloc(6)
    W,b,P = att(1,"spatial")
    for h,(dx,dy,k,dst) in enumerate(((0,0,2.45,back),(0,0,1.05,local),
                                       (-1.35,0,.65,left),(1.35,0,.65,right),
                                       (0,-1.35,.65,up),(0,1.35,.65,down))):
        o = h*H
        W[o,xx] = W[o+1,yy] = 8/(k*k)
        b[o],b[o+1],b[o+2] = 8*dx/(k*k),8*dy/(k*k),8
        W[D+o,xx] = W[D+o+1,yy] = 1
        W[D+o+2,sq] = -.5/(k*k)
        W[2*D+o,F] = P[dst,o] = 1

    structure,angle = alloc(2)
    linear(1,structure,{F:.92,local:.08,back:-.30})
    # Black outside the sector is not a blood pool.
    unit(1,structure,{local:-1},.062,1.25,100)
    unit(1,structure,{back:-1},.047,.60,100)
    for nb,sgn in ((left,1),(right,1),(up,-1),(down,-1)):
        linear(1,angle,{F:1,nb:-1},.40*sgn,True)
    linear(1,angle,{left:1,right:-1},.18,True)
    linear(1,angle,{up:1,down:-1},-.18,True)
    linear(1,angle,{O[0]:.14,O[1]:-.12})

    global_angle,upper_m,basal_m = alloc(3)
    W,b,P = att(2,"spatial")
    for h,(src,win,dst) in enumerate(((angle,window,global_angle),
                                       (M,window,upper_m),(M,distal,basal_m))):
        o = h*H
        b[o] = 8
        W[D+o,win] = W[2*D+o,src] = P[dst,o] = 1

    # Reuse four dead temporal channels later, clearing their residuals.
    dual,fork,bdual,bfork = dc[:4]
    for j in dc[:4]:
        linear(2,j,{j:1},-1.)

    im,mot = alloc(196),alloc(49)
    eps = 1/1024
    for i in range(196):
        unit(2,im[i],{structure:1,rr[i//14]:3,cc[i%14]:3},-5.25,eps,20)
    for i in range(49):
        row,col = divmod(i,7)
        unit(2,mot[i],{M:1,rr[2*row]:3,rr[2*row+1]:3,
                       cc[2*col]:3,cc[2*col+1]:3},-5.25,eps,20)
    W,b,P = att(3,"spatial")
    for j,src in enumerate(im+mot):
        W[2*D+j,src] = 1
        P[src,j] = (196 if j<196 else 49)/eps

    # A bounded positive contribution per landmark needs only one hinge.
    # This leaves room for 196 distinct poses instead of duplicate tokens.
    X,Y = [],[]
    for i in range(98):
        if i<9:
            dx,dy = ((i%3)-1)*.067,((i//3)-1)*.073
            sx,sy,theta = 1.,1.,0.
        else:
            def phase(z):
                return 2*((i*z)%1)-1
            dx,dy = .132*phase(.618034),.142*phase(.414214)
            sx,sy = 1.07+.31*phase(.754878),1.01+.25*phase(.569840)
            theta = .385*phase(.328173)
        co,si = math.cos(theta),math.sin(theta)
        px,py = x-.5-dx,y-.525-dy
        for flip in (1,-1):
            X.append(.5+flip*(co*px+si*py)/sx)
            Y.append(.525+(-si*px+co*py)/sy)
    X,Y = np.array(X),np.array(Y)

    def s(width,*xy):
        return width,tuple(zip(xy[::2],xy[1::2]))

    def field(st):
        width,pts = st
        d = np.full_like(X,1.e3)
        for (ax,ay),(bx,by) in zip(pts,pts[1:]):
            vx,vy = bx-ax,by-ay
            t = np.clip(((X-ax)*vx+(Y-ay)*vy)/(vx*vx+vy*vy+1.e-12),0,1)
            d = np.minimum(d,(X-ax-t*vx)**2+(Y-ay-t*vy)**2)
        a = np.exp((d.min(axis=1,keepdims=True)-d)*(.5/width**2))
        return a/a.sum(axis=1,keepdims=True)

    def mass(strokes):
        return sum(field(st) for st in strokes)/len(strokes)

    scores = alloc(7)+[dual,fork]

    def compare(cat,strength,bright,blood,motion_gain=0.,cap=.158):
        l = 3+cat if cat<5 else (8 if cat<7 else 10)
        d = mass(bright)-mass(blood)
        k = 54.
        ii = count[l]+idx
        count[l] += N
        assert count[l] <= 1536
        p = f"blocks.{l}."
        U = w[p+"fc1.weight"]
        U[ii,im[0]:im[-1]+1] = -k*d
        if motion_gain:
            dm = d.reshape(N,7,2,7,2).sum(axis=(2,4)).reshape(N,49)
            U[ii,mot[0]:mot[-1]+1] = -k*motion_gain*dm
        U[ii,np.asarray(rr)[r]] = 3*k
        U[ii,np.asarray(cc)[c]] = 3*k
        w[p+"fc1.bias"][ii] = k*(cap-6)
        w[p+"fc2.weight"][scores[cat],ii] = -strength/k
        w[p+"fc2.bias"][scores[cat]] += strength*cap

    # A2C: single long LV above LA. Check outboard tissue on both sides.
    lv = s(.042,.50,.306,.50,.442,.504,.554)
    la = s(.051,.501,.704,.508,.803)
    lw = s(.036,.481,.234,.42,.335,.381,.473,.39,.594)
    rw = s(.036,.518,.234,.579,.335,.62,.474,.607,.595)
    valve = s(.046,.405,.599,.492,.632,.599,.600)
    compare(0,.17,[lw],[lv])
    compare(0,.17,[rw],[lv])
    compare(0,.125,[s(.053,.364,.389,.322,.547)],[lv])
    compare(0,.125,[s(.053,.636,.389,.678,.547)],[lv])
    compare(0,.16,[valve],[lv,la],1.10)
    compare(0,.16,[s(.041,.387,.648,.382,.737,.407,.808),
                   s(.041,.611,.647,.631,.741,.613,.808)],[la])
    compare(0,.09,[s(.034,.435,.309,.480,.224,.512,.214,.567,.305)],
            [s(.032,.50,.287,.50,.367)])

    # A3C: LV, LA and obliquely continuing LVOT. The septal wall borders
    # both LV and a shallower right-sided cavity, not two full-length ventricles.
    alv = s(.045,.500,.304,.486,.428,.466,.553)
    ala = s(.050,.447,.699,.457,.795)
    ot = s(.033,.546,.510,.592,.596,.647,.677)
    outer = s(.036,.502,.216,.557,.311,.584,.416,.623,.514,.687,.621)
    curtain = s(.033,.525,.569,.556,.631,.606,.714)
    rvot = s(.043,.601,.345,.642,.431)
    mv = s(.045,.373,.593,.448,.625,.531,.580)
    aor = s(.034,.605,.480,.656,.564,.717,.651)
    compare(1,.19,[s(.038,.490,.214,.422,.331,.378,.476,.371,.587)],[alv])
    compare(1,.17,[outer],[alv])
    compare(1,.145,[curtain],[ot,ala])
    compare(1,.112,[aor],[ot],.38)
    compare(1,.16,[mv],[alv,ala],1.15)
    compare(1,.125,[s(.034,.542,.306,.574,.394,.598,.461)],[rvot,alv])
    compare(1,.098,[s(.040,.371,.650,.358,.736,.386,.801),curtain],[ala])

    # A4C: score the two sides of the ventricular septum separately.
    vl = s(.045,.538,.291,.565,.419,.590,.558)
    vr = s(.043,.442,.369,.407,.469,.370,.551)
    atrl = s(.054,.596,.695,.611,.806)
    atrr = s(.052,.367,.684,.346,.786)
    sept = s(.032,.503,.251,.493,.374,.480,.496,.475,.609)
    isep = s(.036,.476,.624,.477,.723,.484,.815)
    compare(2,.157,[sept],[vr])
    compare(2,.143,[sept],[vl])
    compare(2,.147,[s(.038,.512,.208,.596,.288,.658,.446,.691,.597)],[vl])
    compare(2,.146,[s(.041,.463,.300,.374,.377,.305,.476,.277,.578)],[vr])
    compare(2,.170,[isep],[atrr,atrl])
    compare(2,.124,[s(.046,.285,.590,.371,.614,.469,.581)],[atrr,vr],1.1)
    compare(2,.113,[s(.046,.480,.623,.591,.647,.683,.608)],[atrl,vl],1.1)

    def arc(a,b):
        pts = []
        for q in np.linspace(a,b,8):
            pts += [.5+.184*math.cos(q),.535+.162*math.sin(q)]
        return s(.037,*pts)

    # PSAX: increase the weight of lateral closure relative to the two
    # transverse interfaces which can also be seen in PLAX.
    li = s(.037,.398,.500,.399,.563)
    ri = s(.037,.602,.499,.601,.564)
    ai = s(.038,.454,.447,.542,.446)
    bi = s(.038,.455,.619,.542,.619)
    compare(3,.183,[arc(2.39,3.91)],[li])
    compare(3,.183,[arc(-.76,.76)],[ri])
    compare(3,.140,[arc(3.87,5.55)],[ai])
    compare(3,.140,[arc(.71,2.43)],[bi])
    compare(3,.118,[arc(3.52,5.04)],[s(.045,.399,.328,.486,.301),ai])
    compare(3,.133,[s(.041,.420,.538,.494,.512,.570,.539)],[ai,bi],1.45)
    compare(3,.103,[arc(.30,1.13),arc(2.02,2.84),
                    arc(3.44,4.27),arc(5.16,5.99)],[ai,bi,li,ri])

    # PLAX: a long, open-ended cavity, usually deeper at its apical end.
    lv = s(.047,.248,.572,.371,.541,.485,.507)
    rv = s(.047,.337,.347,.438,.333,.518,.341)
    ivs = s(.036,.245,.469,.364,.436,.473,.417,.565,.390)
    post = s(.039,.235,.672,.355,.661,.463,.632,.539,.591)
    root = s(.035,.567,.464,.655,.431,.747,.415)
    la = s(.052,.586,.620,.656,.627,.732,.610)
    compare(4,.185,[ivs],[lv])
    compare(4,.150,[ivs],[rv])
    compare(4,.181,[post],[lv])
    compare(4,.127,[s(.035,.540,.410,.637,.378,.743,.359),
                    s(.034,.565,.525,.652,.497,.751,.468)],[root])
    compare(4,.130,[s(.037,.562,.533,.646,.505,.735,.482),
                    s(.042,.574,.721,.656,.718,.733,.694)],[la])
    compare(4,.121,[s(.042,.457,.588,.508,.544,.570,.523)],[lv,la],1.25)
    compare(4,.106,[ivs,post],[s(.041,.210,.575,.316,.556)])

    # Family-level tests requiring fewer precise landmarks.
    mid = s(.042,.507,.292,.502,.421,.498,.553)
    base = s(.046,.489,.691,.504,.774)
    compare(5,.35,[s(.037,.487,.218,.426,.335,.393,.477,.383,.570)],[mid])
    compare(5,.35,[s(.037,.515,.218,.571,.335,.603,.475,.610,.570)],[mid])
    compare(5,.30,[s(.049,.403,.600,.490,.634,.593,.607)],[mid,base],.95)
    mid = s(.044,.386,.522,.480,.519,.562,.511)
    roof = s(.037,.349,.412,.441,.393,.534,.401,.597,.412)
    compare(6,.37,[roof],[mid])
    compare(6,.36,[s(.042,.336,.619,.432,.649,.527,.643,.599,.613)],[mid])
    compare(6,.27,[roof],[s(.045,.368,.317,.463,.295,.544,.317)])

    # Discriminating substructures, subsequently pooled conditionally on the
    # corresponding full view's pose score. This avoids voting for a random
    # pair of lumens elsewhere in a correctly matched single-LV view.
    compare(7,.32,[sept],[vl])
    compare(7,.32,[sept],[vr])
    compare(7,.36,[isep],[atrl,atrr])
    compare(8,.27,[curtain],[ot])
    compare(8,.23,[curtain],[ala])
    compare(8,.26,[aor],[ot],.44)
    compare(8,.24,[outer],[rvot])

    # Long-axis orientation spectrum, independent of pose search. A long
    # straight reflector (or dark lane) survives longitudinal averaging;
    # a small bright spot does not. Average both polarities above a soft knee.
    hlong,vlong = alloc(2)
    for dst,baseang in ((hlong,0.),(vlong,math.pi/2)):
        kernels = []
        for cy in np.linspace(.315,.700,7):
            span = .105+.13*(cy-.315)/.385
            for cx in np.linspace(.5-span,.5+span,5):
                for rot in (-.48,-.23,0.,.23,.48):
                    ang = baseang+rot
                    co,si = math.cos(ang),math.sin(ang)
                    dx,dy = x-cx,y-cy
                    along,across = dx*co+dy*si, -dx*si+dy*co
                    env = np.exp(-.5*(along/.126)**2)
                    def band(offset):
                        g = env*np.exp(-.5*((across-offset)/.032)**2)
                        return g/g.sum()
                    kernels.append(band(0)-.5*(band(.093)+band(-.093)))
        K = np.asarray(kernels)
        n = len(K)
        p = "blocks.9."
        for sign in (-1,1):
            sl = slice(count[9],count[9]+n)
            count[9] += n
            w[p+"fc1.weight"][sl,im[0]:im[-1]+1] = sign*65*K
            w[p+"fc1.bias"][sl] = -65*.043
            w[p+"fc2.weight"][dst,sl] = 1/(65*n)

    best = alloc(7)
    for j,dst in enumerate(best):
        l,h = 9+j//6,j%6
        W,b,P = att(l,"spatial")
        o = H*h
        b[o] = 8
        W[D+o,scores[j]] = 86
        W[2*D+o,scores[j]] = P[dst,o] = 1
    W,b,P = att(11,"spatial")
    for h,(src,context,dst) in enumerate(((dual,scores[2],bdual),
                                         (fork,scores[1],bfork))):
        o = h*H
        b[o] = 8
        W[D+o,src],W[D+o,context] = 39,56
        W[2*D+o,src] = P[dst,o] = 1

    for j in range(5):
        head[j,best[:5]] = -2
        head[j,best[j]] += 10
        sign = .8 if j<3 else -1.2
        head[j,best[5]] = 2.75*sign
        head[j,best[6]] = -2.75*sign
        head[j,global_angle] = 3.45*sign
        head[j,basal_m] = 1.65*sign
        head[j,upper_m] = -1.65*sign

    # The layer spectrum separates PLAX from circular PSAX as well as from
    # the apical family. For subtyping, compare secondary lumen evidence to
    # single-LV evidence; do not just add positive landmark scores.
    tilt = np.array([-4.5,-4.,-5.5,-.5,14.5])
    head[:,hlong] += tilt
    head[:,vlong] -= tilt
    for j,(wd,wf) in enumerate(((-1.15,-1.30),(-.52,2.18),(1.67,-.88))):
        head[j,bdual] += wd
        head[j,bfork] += wf
        head[j,best[5]] -= wd+wf
    hb[:] = [-.125,.110,-.035,-.018,.068]
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.357 (chance 0.200), accuracy 0.357
class            recall    clips you assigned to it
A2C               0.333                          69
A3C               0.283                          57
A4C               0.183                          67
PSAX Mitral       0.233                          24
PLAX Standard     0.750                          83
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        20             7            25             1             7
A3C                        18            17            20             0             5
A4C                        23            17            11             3             6
PSAX Mitral                 4            13             9            14            20
PLAX Standard               4             3             2             6            45
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # Use separate tests for the view family and the anatomy within a family.
    # In particular, finding one good LV is not sufficient evidence for A2C:
    # a second chamber or an outflow tract can occur beside that same LV.
    D, H, N = 384, 64, 196
    w = {}

    def zero(key, *shape):
        w[key] = np.zeros(shape, dtype=np.float32)
        return w[key]

    ps = zero("pos_spatial", N, D)
    pt = zero("pos_temporal", 16, D)
    pe = zero("patch_embed.weight", D, 256)
    zero("patch_embed.bias", D)
    for l in range(12):
        p = f"blocks.{l}."
        for a in ("attn_temporal.", "attn_spatial."):
            zero(p+a+"qkv.weight", 3*D, D)
            zero(p+a+"qkv.bias", 3*D)
            zero(p+a+"proj.weight", D, D)
            zero(p+a+"proj.bias", D)
        zero(p+"fc1.weight", 1536, D)
        zero(p+"fc1.bias", 1536)
        zero(p+"fc2.weight", D, 1536)
        zero(p+"fc2.bias", D)
    head = zero("heads.views.weight", 5, D)
    hb = zero("heads.views.bias", 5)

    cursor = 0

    def alloc(n):
        nonlocal cursor
        j = cursor
        cursor += n
        assert cursor <= D
        return list(range(j, cursor))

    def att(l, axis):
        p = f"blocks.{l}.attn_{axis}."
        return w[p+"qkv.weight"], w[p+"qkv.bias"], w[p+"proj.weight"]

    count = [0]*12

    def unit(l, dst, weights, bias, gain, k):
        i = count[l]
        count[l] += 1
        assert count[l] <= 1536
        p = f"blocks.{l}."
        for j, val in weights.items():
            w[p+"fc1.weight"][i, j] = k*val
        w[p+"fc1.bias"][i] = k*bias
        w[p+"fc2.weight"][dst, i] = gain/k

    def linear(l, dst, weights, gain=1., absolute=False, k=65.):
        unit(l, dst, weights, 0., gain, k)
        unit(l, dst, {j:-v for j,v in weights.items()}, 0.,
             gain if absolute else -gain, k)

    rr, cc, tt = alloc(14), alloc(14), alloc(16)
    xx, yy, sq, window, distal = alloc(5)
    idx = np.arange(N)
    r, c = idx//14, idx%14
    x, y = (c+.5)/14, (r+.5)/14
    gx, gy = c-6.5, r-6.5
    ps[idx, np.asarray(rr)[r]] = 1
    ps[idx, np.asarray(cc)[c]] = 1
    ps[:,xx], ps[:,yy], ps[:,sq] = gx, gy, gx*gx+gy*gy
    ps[:,window] = -.5*(((x-.50)/(.060+.185*y))**2+((y-.46)/.172)**2)
    ps[:,distal] = -.5*(((x-.50)/.184)**2+((y-.715)/.112)**2)
    pt[np.arange(16), tt] = 1

    a = (np.arange(16)-7.5)/8
    u, v = np.meshgrid(a, a)

    def filt(f, dc=False):
        j = alloc(1)[0]
        if dc:
            f = f/f.sum()
        else:
            f = f-f.mean()
            f = f/max(np.maximum(f,0).sum(), 1.e-10)
        pe[j] = f.ravel()
        return j

    mu = filt(np.ones_like(u), True)
    quads = [filt(((sx*u>0) & (sy*v>0)).astype(float), True)
             for sy in (-1,1) for sx in (-1,1)]
    groups = []
    for dx,dy in ((1,0),(0,1),(.7071,.7071),(.7071,-.7071)):
        n,t = dx*u+dy*v, -dy*u+dx*v
        gs = [filt(n*np.exp(-2*n*n-.9*t*t))]
        for d in (-.38,0,.38):
            gs.append(filt(np.exp(-((n-d)/.27)**2-.8*t*t)
                           -.46*np.exp(-((n-d)/.63)**2-.8*t*t)))
        groups.append(gs)
    curved = [filt(np.exp(-4*(u*u+v*v)))]
    for cx,cy in ((-.7,0),(.7,0),(0,-.7),(0,.7)):
        radius = np.sqrt((u-cx)**2+(v-cy)**2)
        curved.append(filt(np.exp(-((radius-.81)/.22)**2)))
    speckle = [filt(np.cos(2*math.pi*q)*np.exp(-.6*(u*u+v*v)))
               for q in (u,v,u-v,u+v)]

    # Average, lagged, and soft extremal phases of the cardiac cycle.
    track = [mu]+quads+[g[0] for g in groups]
    dc, lag = alloc(len(track)), alloc(len(track))
    hi, lo = alloc(2)
    W,b,P = att(0,"temporal")
    for h,ds in enumerate((dc,lag)):
        o = h*H
        for j,(src,dst) in enumerate(zip(track,ds)):
            W[2*D+o+j,src] = P[dst,o+j] = 1
    for t in range(16):
        W[H+max(t-1,0),tt[t]] = 8
        W[D+H+t,tt[t]] = 17
    for h,dst,sign in ((2,hi,1),(3,lo,-1)):
        o = h*H
        b[o] = 8
        W[D+o,mu] = sign*32
        W[2*D+o,mu] = P[dst,o] = 1

    tissue,movement = alloc(2)
    orient = alloc(4)
    linear(0,tissue,{mu:1},.50)
    for j in quads:
        unit(0,tissue,{j:1},-.06,.19/(4*.26),50)
        unit(0,tissue,{j:1},-.32,-.19/(4*.26),50)
    for gs,dst in zip(groups,orient):
        for j in gs:
            linear(0,dst,{j:1},1/len(gs),True)
    for gs,strength in ((curved,.105),(speckle,.13)):
        for j in gs:
            linear(0,tissue,{j:1},strength/len(gs),True)
    for j,d,prev in zip(track,dc,lag):
        amp = .29 if j==mu else (.105 if j in quads else .042)
        linear(0,movement,{j:1,d:-1},amp,True,90)
        linear(0,movement,{j:1,prev:-1},.56*amp,True,90)
    linear(0,movement,{hi:1,lo:-1},.30)

    F,M,*O = alloc(6)
    W,b,P = att(1,"temporal")
    for j,(src,dst) in enumerate(zip([tissue,movement]+orient,[F,M]+O)):
        W[2*D+j,src] = P[dst,j] = 1

    back,local,left,right,up,down = alloc(6)
    W,b,P = att(1,"spatial")
    for h,(dx,dy,k,dst) in enumerate(((0,0,2.45,back),(0,0,1.05,local),
                                       (-1.35,0,.65,left),(1.35,0,.65,right),
                                       (0,-1.35,.65,up),(0,1.35,.65,down))):
        o = h*H
        W[o,xx] = W[o+1,yy] = 8/(k*k)
        b[o],b[o+1],b[o+2] = 8*dx/(k*k),8*dy/(k*k),8
        W[D+o,xx] = W[D+o+1,yy] = 1
        W[D+o+2,sq] = -.5/(k*k)
        W[2*D+o,F] = P[dst,o] = 1

    structure,angle = alloc(2)
    linear(1,structure,{F:.92,local:.08,back:-.30})
    # Black outside the sector is not a blood pool.
    unit(1,structure,{local:-1},.062,1.25,100)
    unit(1,structure,{back:-1},.047,.60,100)
    for nb,sgn in ((left,1),(right,1),(up,-1),(down,-1)):
        linear(1,angle,{F:1,nb:-1},.40*sgn,True)
    linear(1,angle,{left:1,right:-1},.18,True)
    linear(1,angle,{up:1,down:-1},-.18,True)
    linear(1,angle,{O[0]:.14,O[1]:-.12})

    global_angle,upper_m,basal_m = alloc(3)
    W,b,P = att(2,"spatial")
    for h,(src,win,dst) in enumerate(((angle,window,global_angle),
                                       (M,window,upper_m),(M,distal,basal_m))):
        o = h*H
        b[o] = 8
        W[D+o,win] = W[2*D+o,src] = P[dst,o] = 1

    # Reuse four dead temporal channels later, clearing their residuals.
    dual,fork,bdual,bfork = dc[:4]
    for j in dc[:4]:
        linear(2,j,{j:1},-1.)

    im,mot = alloc(196),alloc(49)
    eps = 1/1024
    for i in range(196):
        unit(2,im[i],{structure:1,rr[i//14]:3,cc[i%14]:3},-5.25,eps,20)
    for i in range(49):
        row,col = divmod(i,7)
        unit(2,mot[i],{M:1,rr[2*row]:3,rr[2*row+1]:3,
                       cc[2*col]:3,cc[2*col+1]:3},-5.25,eps,20)
    W,b,P = att(3,"spatial")
    for j,src in enumerate(im+mot):
        W[2*D+j,src] = 1
        P[src,j] = (196 if j<196 else 49)/eps

    # A bounded positive contribution per landmark needs only one hinge.
    # This leaves room for 196 distinct poses instead of duplicate tokens.
    X,Y = [],[]
    for i in range(98):
        if i<9:
            dx,dy = ((i%3)-1)*.067,((i//3)-1)*.073
            sx,sy,theta = 1.,1.,0.
        else:
            def phase(z):
                return 2*((i*z)%1)-1
            dx,dy = .132*phase(.618034),.142*phase(.414214)
            sx,sy = 1.07+.31*phase(.754878),1.01+.25*phase(.569840)
            theta = .385*phase(.328173)
        co,si = math.cos(theta),math.sin(theta)
        px,py = x-.5-dx,y-.525-dy
        for flip in (1,-1):
            X.append(.5+flip*(co*px+si*py)/sx)
            Y.append(.525+(-si*px+co*py)/sy)
    X,Y = np.array(X),np.array(Y)

    def s(width,*xy):
        return width,tuple(zip(xy[::2],xy[1::2]))

    def field(st):
        width,pts = st
        d = np.full_like(X,1.e3)
        for (ax,ay),(bx,by) in zip(pts,pts[1:]):
            vx,vy = bx-ax,by-ay
            t = np.clip(((X-ax)*vx+(Y-ay)*vy)/(vx*vx+vy*vy+1.e-12),0,1)
            d = np.minimum(d,(X-ax-t*vx)**2+(Y-ay-t*vy)**2)
        a = np.exp((d.min(axis=1,keepdims=True)-d)*(.5/width**2))
        return a/a.sum(axis=1,keepdims=True)

    def mass(strokes):
        return sum(field(st) for st in strokes)/len(strokes)

    scores = alloc(7)+[dual,fork]

    def compare(cat,strength,bright,blood,motion_gain=0.,cap=.158):
        l = 3+cat if cat<5 else (8 if cat<7 else 10)
        d = mass(bright)-mass(blood)
        k = 54.
        ii = count[l]+idx
        count[l] += N
        assert count[l] <= 1536
        p = f"blocks.{l}."
        U = w[p+"fc1.weight"]
        U[ii,im[0]:im[-1]+1] = -k*d
        if motion_gain:
            dm = d.reshape(N,7,2,7,2).sum(axis=(2,4)).reshape(N,49)
            U[ii,mot[0]:mot[-1]+1] = -k*motion_gain*dm
        U[ii,np.asarray(rr)[r]] = 3*k
        U[ii,np.asarray(cc)[c]] = 3*k
        w[p+"fc1.bias"][ii] = k*(cap-6)
        w[p+"fc2.weight"][scores[cat],ii] = -strength/k
        w[p+"fc2.bias"][scores[cat]] += strength*cap

    # A2C: single long LV above LA. Check outboard tissue on both sides.
    lv = s(.042,.50,.306,.50,.442,.504,.554)
    la = s(.051,.501,.704,.508,.803)
    lw = s(.036,.481,.234,.42,.335,.381,.473,.39,.594)
    rw = s(.036,.518,.234,.579,.335,.62,.474,.607,.595)
    valve = s(.046,.405,.599,.492,.632,.599,.600)
    compare(0,.17,[lw],[lv])
    compare(0,.17,[rw],[lv])
    compare(0,.125,[s(.053,.364,.389,.322,.547)],[lv])
    compare(0,.125,[s(.053,.636,.389,.678,.547)],[lv])
    compare(0,.16,[valve],[lv,la],1.10)
    compare(0,.16,[s(.041,.387,.648,.382,.737,.407,.808),
                   s(.041,.611,.647,.631,.741,.613,.808)],[la])
    compare(0,.09,[s(.034,.435,.309,.480,.224,.512,.214,.567,.305)],
            [s(.032,.50,.287,.50,.367)])

    # A3C: LV, LA and obliquely continuing LVOT. The septal wall borders
    # both LV and a shallower right-sided cavity, not two full-length ventricles.
    alv = s(.045,.500,.304,.486,.428,.466,.553)
    ala = s(.050,.447,.699,.457,.795)
    ot = s(.033,.546,.510,.592,.596,.647,.677)
    outer = s(.036,.502,.216,.557,.311,.584,.416,.623,.514,.687,.621)
    curtain = s(.033,.525,.569,.556,.631,.606,.714)
    rvot = s(.043,.601,.345,.642,.431)
    mv = s(.045,.373,.593,.448,.625,.531,.580)
    aor = s(.034,.605,.480,.656,.564,.717,.651)
    compare(1,.19,[s(.038,.490,.214,.422,.331,.378,.476,.371,.587)],[alv])
    compare(1,.17,[outer],[alv])
    compare(1,.145,[curtain],[ot,ala])
    compare(1,.112,[aor],[ot],.38)
    compare(1,.16,[mv],[alv,ala],1.15)
    compare(1,.125,[s(.034,.542,.306,.574,.394,.598,.461)],[rvot,alv])
    compare(1,.098,[s(.040,.371,.650,.358,.736,.386,.801),curtain],[ala])

    # A4C: score the two sides of the ventricular septum separately.
    vl = s(.045,.538,.291,.565,.419,.590,.558)
    vr = s(.043,.442,.369,.407,.469,.370,.551)
    atrl = s(.054,.596,.695,.611,.806)
    atrr = s(.052,.367,.684,.346,.786)
    sept = s(.032,.503,.251,.493,.374,.480,.496,.475,.609)
    isep = s(.036,.476,.624,.477,.723,.484,.815)
    compare(2,.157,[sept],[vr])
    compare(2,.143,[sept],[vl])
    compare(2,.147,[s(.038,.512,.208,.596,.288,.658,.446,.691,.597)],[vl])
    compare(2,.146,[s(.041,.463,.300,.374,.377,.305,.476,.277,.578)],[vr])
    compare(2,.170,[isep],[atrr,atrl])
    compare(2,.124,[s(.046,.285,.590,.371,.614,.469,.581)],[atrr,vr],1.1)
    compare(2,.113,[s(.046,.480,.623,.591,.647,.683,.608)],[atrl,vl],1.1)

    def arc(a,b):
        pts = []
        for q in np.linspace(a,b,8):
            pts += [.5+.184*math.cos(q),.535+.162*math.sin(q)]
        return s(.037,*pts)

    # PSAX: increase the weight of lateral closure relative to the two
    # transverse interfaces which can also be seen in PLAX.
    li = s(.037,.398,.500,.399,.563)
    ri = s(.037,.602,.499,.601,.564)
    ai = s(.038,.454,.447,.542,.446)
    bi = s(.038,.455,.619,.542,.619)
    compare(3,.183,[arc(2.39,3.91)],[li])
    compare(3,.183,[arc(-.76,.76)],[ri])
    compare(3,.140,[arc(3.87,5.55)],[ai])
    compare(3,.140,[arc(.71,2.43)],[bi])
    compare(3,.118,[arc(3.52,5.04)],[s(.045,.399,.328,.486,.301),ai])
    compare(3,.133,[s(.041,.420,.538,.494,.512,.570,.539)],[ai,bi],1.45)
    compare(3,.103,[arc(.30,1.13),arc(2.02,2.84),
                    arc(3.44,4.27),arc(5.16,5.99)],[ai,bi,li,ri])

    # PLAX: a long, open-ended cavity, usually deeper at its apical end.
    lv = s(.047,.248,.572,.371,.541,.485,.507)
    rv = s(.047,.337,.347,.438,.333,.518,.341)
    ivs = s(.036,.245,.469,.364,.436,.473,.417,.565,.390)
    post = s(.039,.235,.672,.355,.661,.463,.632,.539,.591)
    root = s(.035,.567,.464,.655,.431,.747,.415)
    la = s(.052,.586,.620,.656,.627,.732,.610)
    compare(4,.185,[ivs],[lv])
    compare(4,.150,[ivs],[rv])
    compare(4,.181,[post],[lv])
    compare(4,.127,[s(.035,.540,.410,.637,.378,.743,.359),
                    s(.034,.565,.525,.652,.497,.751,.468)],[root])
    compare(4,.130,[s(.037,.562,.533,.646,.505,.735,.482),
                    s(.042,.574,.721,.656,.718,.733,.694)],[la])
    compare(4,.121,[s(.042,.457,.588,.508,.544,.570,.523)],[lv,la],1.25)
    compare(4,.106,[ivs,post],[s(.041,.210,.575,.316,.556)])

    # Family-level tests requiring fewer precise landmarks.
    mid = s(.042,.507,.292,.502,.421,.498,.553)
    base = s(.046,.489,.691,.504,.774)
    compare(5,.35,[s(.037,.487,.218,.426,.335,.393,.477,.383,.570)],[mid])
    compare(5,.35,[s(.037,.515,.218,.571,.335,.603,.475,.610,.570)],[mid])
    compare(5,.30,[s(.049,.403,.600,.490,.634,.593,.607)],[mid,base],.95)
    mid = s(.044,.386,.522,.480,.519,.562,.511)
    roof = s(.037,.349,.412,.441,.393,.534,.401,.597,.412)
    compare(6,.37,[roof],[mid])
    compare(6,.36,[s(.042,.336,.619,.432,.649,.527,.643,.599,.613)],[mid])
    compare(6,.27,[roof],[s(.045,.368,.317,.463,.295,.544,.317)])

    # Discriminating substructures, subsequently pooled conditionally on the
    # corresponding full view's pose score. This avoids voting for a random
    # pair of lumens elsewhere in a correctly matched single-LV view.
    compare(7,.32,[sept],[vl])
    compare(7,.32,[sept],[vr])
    compare(7,.36,[isep],[atrl,atrr])
    compare(8,.27,[curtain],[ot])
    compare(8,.23,[curtain],[ala])
    compare(8,.26,[aor],[ot],.44)
    compare(8,.24,[outer],[rvot])

    # Long-axis orientation spectrum, independent of pose search. A long
    # straight reflector (or dark lane) survives longitudinal averaging;
    # a small bright spot does not. Average both polarities above a soft knee.
    hlong,vlong = alloc(2)
    for dst,baseang in ((hlong,0.),(vlong,math.pi/2)):
        kernels = []
        for cy in np.linspace(.315,.700,7):
            span = .105+.13*(cy-.315)/.385
            for cx in np.linspace(.5-span,.5+span,5):
                for rot in (-.48,-.23,0.,.23,.48):
                    ang = baseang+rot
                    co,si = math.cos(ang),math.sin(ang)
                    dx,dy = x-cx,y-cy
                    along,across = dx*co+dy*si, -dx*si+dy*co
                    env = np.exp(-.5*(along/.126)**2)
                    def band(offset):
                        g = env*np.exp(-.5*((across-offset)/.032)**2)
                        return g/g.sum()
                    kernels.append(band(0)-.5*(band(.093)+band(-.093)))
        K = np.asarray(kernels)
        n = len(K)
        p = "blocks.9."
        for sign in (-1,1):
            sl = slice(count[9],count[9]+n)
            count[9] += n
            w[p+"fc1.weight"][sl,im[0]:im[-1]+1] = sign*65*K
            w[p+"fc1.bias"][sl] = -65*.043
            w[p+"fc2.weight"][dst,sl] = 1/(65*n)

    best = alloc(7)
    for j,dst in enumerate(best):
        l,h = 9+j//6,j%6
        W,b,P = att(l,"spatial")
        o = H*h
        b[o] = 8
        W[D+o,scores[j]] = 86
        W[2*D+o,scores[j]] = P[dst,o] = 1
    W,b,P = att(11,"spatial")
    for h,(src,context,dst) in enumerate(((dual,scores[2],bdual),
                                         (fork,scores[1],bfork))):
        o = h*H
        b[o] = 8
        W[D+o,src],W[D+o,context] = 39,56
        W[2*D+o,src] = P[dst,o] = 1

    for j in range(5):
        head[j,best[:5]] = -2
        head[j,best[j]] += 10
        sign = .8 if j<3 else -1.2
        head[j,best[5]] = 2.75*sign
        head[j,best[6]] = -2.75*sign
        head[j,global_angle] = 3.45*sign
        head[j,basal_m] = 1.65*sign
        head[j,upper_m] = -1.65*sign

    # The layer spectrum separates PLAX from circular PSAX as well as from
    # the apical family. For subtyping, compare secondary lumen evidence to
    # single-LV evidence; do not just add positive landmark scores.
    tilt = np.array([-4.5,-4.,-5.5,-.5,14.5])
    head[:,hlong] += tilt
    head[:,vlong] -= tilt
    for j,(wd,wf) in enumerate(((-1.15,-1.30),(-.52,2.18),(1.67,-.88))):
        head[j,bdual] += wd
        head[j,bfork] += wf
        head[j,best[5]] -= wd+wf
    hb[:] = [-.125,.110,-.035,-.018,.068]
    return w
```

</details>

## Round 3

<details><summary>Prompt</summary>

Results of round 2 (you have 3 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `views`: balanced accuracy 0.357 (chance 0.200), accuracy 0.357
class            recall    clips you assigned to it
A2C               0.333                          69
A3C               0.283                          57
A4C               0.183                          67
PSAX Mitral       0.233                          24
PLAX Standard     0.750                          83
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        20             7            25             1             7
A3C                        18            17            20             0             5
A4C                        23            17            11             3             6
PSAX Mitral                 4            13             9            14            20
PLAX Standard               4             3             2             6            45

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # Compare the three apical views in an LV-aligned coordinate system.
    # They share one LV detector; what differs is the anatomy NEXT to the LV.
    # In particular, the A4C secondary cavity must have an outer wall and
    # its own moving AV junction, not just a dark region outside the sector.
    D, H, N = 384, 64, 196
    w = {}

    def zero(key, *shape):
        w[key] = np.zeros(shape, np.float32)
        return w[key]

    ps = zero("pos_spatial", N, D)
    pt = zero("pos_temporal", 16, D)
    pe = zero("patch_embed.weight", D, 256)
    zero("patch_embed.bias", D)
    for l in range(12):
        p = f"blocks.{l}."
        for a in ("attn_temporal.", "attn_spatial."):
            zero(p+a+"qkv.weight", 3*D, D)
            zero(p+a+"qkv.bias", 3*D)
            zero(p+a+"proj.weight", D, D)
            zero(p+a+"proj.bias", D)
        zero(p+"fc1.weight", 1536, D)
        zero(p+"fc1.bias", 1536)
        zero(p+"fc2.weight", D, 1536)
        zero(p+"fc2.bias", D)
    head = zero("heads.views.weight", 5, D)
    hb = zero("heads.views.bias", 5)
    cursor = 0

    def alloc(n):
        nonlocal cursor
        j = cursor
        cursor += n
        assert cursor <= D
        return list(range(j, cursor))

    def att(l, axis):
        p = f"blocks.{l}.attn_{axis}."
        return w[p+"qkv.weight"], w[p+"qkv.bias"], w[p+"proj.weight"]

    count = [0]*12

    def unit(l, dst, weights, bias, gain, k):
        i = count[l]
        count[l] += 1
        assert count[l] <= 1536
        p = f"blocks.{l}."
        for j, val in weights.items():
            w[p+"fc1.weight"][i,j] = k*val
        w[p+"fc1.bias"][i] = k*bias
        w[p+"fc2.weight"][dst,i] = gain/k

    def linear(l, dst, weights, gain=1., absolute=False, k=65.):
        unit(l, dst, weights, 0., gain, k)
        unit(l, dst, {j:-v for j,v in weights.items()}, 0.,
             gain if absolute else -gain, k)

    rr, cc, tt = alloc(14), alloc(14), alloc(16)
    xx, yy, sq, window, distal = alloc(5)
    idx = np.arange(N)
    r, c = idx//14, idx%14
    x, y = (c+.5)/14, (r+.5)/14
    gx, gy = c-6.5, r-6.5
    ps[idx,np.asarray(rr)[r]] = 1
    ps[idx,np.asarray(cc)[c]] = 1
    ps[:,xx], ps[:,yy], ps[:,sq] = gx, gy, gx*gx+gy*gy
    ps[:,window] = -.5*(((x-.50)/(.060+.185*y))**2+((y-.46)/.172)**2)
    ps[:,distal] = -.5*(((x-.50)/.184)**2+((y-.715)/.112)**2)
    pt[np.arange(16),tt] = 1

    u,v = np.meshgrid((np.arange(16)-7.5)/8, (np.arange(16)-7.5)/8)

    def filt(f, dc=False):
        j = alloc(1)[0]
        if dc:
            f = f/f.sum()
        else:
            f = f-f.mean()
            f = f/max(np.maximum(f,0).sum(), 1.e-10)
        pe[j] = f.ravel()
        return j

    mu = filt(np.ones_like(u), True)
    quads = [filt(((sx*u>0)&(sy*v>0)).astype(float), True)
             for sy in (-1,1) for sx in (-1,1)]
    groups = []
    for dx,dy in ((1,0),(0,1),(.7071,.7071),(.7071,-.7071)):
        n,t = dx*u+dy*v, -dy*u+dx*v
        gs = [filt(n*np.exp(-2*n*n-.9*t*t))]
        for d in (-.38,0,.38):
            gs.append(filt(np.exp(-((n-d)/.27)**2-.8*t*t)
                           -.46*np.exp(-((n-d)/.63)**2-.8*t*t)))
        groups.append(gs)
    curved = [filt(np.exp(-4*(u*u+v*v)))]
    for cx,cy in ((-.7,0),(.7,0),(0,-.7),(0,.7)):
        radius = np.sqrt((u-cx)**2+(v-cy)**2)
        curved.append(filt(np.exp(-((radius-.81)/.22)**2)))
    speckle = [filt(np.cos(2*math.pi*q)*np.exp(-.6*(u*u+v*v)))
               for q in (u,v,u-v,u+v)]

    track = [mu]+quads+[g[0] for g in groups]
    dc, lag = alloc(len(track)), alloc(len(track))
    hi,lo = alloc(2)
    W,b,P = att(0,"temporal")
    for h,ds in enumerate((dc,lag)):
        for j,(src,dst) in enumerate(zip(track,ds)):
            o = h*H+j
            W[2*D+o,src] = P[dst,o] = 1
    for t in range(16):
        W[H+max(t-1,0),tt[t]] = 8
        W[D+H+t,tt[t]] = 17
    for h,dst,sign in ((2,hi,1),(3,lo,-1)):
        o = h*H
        b[o] = 8
        W[D+o,mu] = sign*32
        W[2*D+o,mu] = P[dst,o] = 1

    tissue,movement = alloc(2)
    orient = alloc(4)
    linear(0,tissue,{mu:1},.50)
    for j in quads:
        unit(0,tissue,{j:1},-.06,.19/(4*.26),50)
        unit(0,tissue,{j:1},-.32,-.19/(4*.26),50)
    for gs,dst in zip(groups,orient):
        for j in gs:
            linear(0,dst,{j:1},1/len(gs),True)
    for gs,strength in ((curved,.105),(speckle,.13)):
        for j in gs:
            linear(0,tissue,{j:1},strength/len(gs),True)
    for j,d,prev in zip(track,dc,lag):
        amp = .29 if j==mu else (.105 if j in quads else .042)
        linear(0,movement,{j:1,d:-1},amp,True,90)
        linear(0,movement,{j:1,prev:-1},.56*amp,True,90)
    linear(0,movement,{hi:1,lo:-1},.30)

    F,M,*O = alloc(6)
    W,b,P = att(1,"temporal")
    for j,(src,dst) in enumerate(zip([tissue,movement]+orient,[F,M]+O)):
        W[2*D+j,src] = P[dst,j] = 1

    back,local,left,right,up,down = alloc(6)
    W,b,P = att(1,"spatial")
    for h,(dx,dy,k,dst) in enumerate(((0,0,2.45,back),(0,0,1.05,local),
                                       (-1.35,0,.65,left),(1.35,0,.65,right),
                                       (0,-1.35,.65,up),(0,1.35,.65,down))):
        o = h*H
        W[o,xx] = W[o+1,yy] = 8/(k*k)
        b[o],b[o+1],b[o+2] = 8*dx/(k*k),8*dy/(k*k),8
        W[D+o,xx] = W[D+o+1,yy] = 1
        W[D+o+2,sq] = -.5/(k*k)
        W[2*D+o,F] = P[dst,o] = 1

    structure,angle = alloc(2)
    linear(1,structure,{F:.92,local:.08,back:-.30})
    unit(1,structure,{local:-1},.063,1.25,100)
    unit(1,structure,{back:-1},.048,.60,100)
    for nb,sgn in ((left,1),(right,1),(up,-1),(down,-1)):
        linear(1,angle,{F:1,nb:-1},.40*sgn,True)
    linear(1,angle,{left:1,right:-1},.18,True)
    linear(1,angle,{up:1,down:-1},-.18,True)
    linear(1,angle,{O[0]:.14,O[1]:-.12})

    global_angle,upper_m,basal_m = alloc(3)
    W,b,P = att(2,"spatial")
    for h,(src,win,dst) in enumerate(((angle,window,global_angle),
                                       (M,window,upper_m),(M,distal,basal_m))):
        o = h*H
        b[o] = 8
        W[D+o,win] = W[2*D+o,src] = P[dst,o] = 1

    # Clear no-longer-needed temporal features for use as later accumulators.
    for j in dc+lag:
        linear(2,j,{j:1},-1.)

    im,mot = alloc(196),alloc(49)
    eps = 1/1024
    for i in range(196):
        unit(2,im[i],{structure:1,rr[i//14]:3,cc[i%14]:3},-5.25,eps,20)
    for i in range(49):
        row,col = divmod(i,7)
        unit(2,mot[i],{M:1,rr[2*row]:3,rr[2*row+1]:3,
                       cc[2*col]:3,cc[2*col+1]:3},-5.25,eps,20)
    W,b,P = att(3,"spatial")
    for j,src in enumerate(im+mot):
        W[2*D+j,src] = 1
        P[src,j] = (196 if j<196 else 49)/eps

    # Pose bank: mirrored scanning conventions, varying foreshortening,
    # lateral magnification, probe tilt and displacement. For the apical
    # hypotheses the transformation is centered on the LV rather than the
    # geometric center of the combined LV+RV complex.
    coords = []
    for apical in (False,True):
        X,Y = [],[]
        for i in range(98):
            def phase(z):
                return 2*((i*z)%1)-1
            if i<9:
                dx,dy = ((i%3)-1)*.095,((i//3)-1)*.082
                sx=sy=1.
                theta=0.
            else:
                dx = (.165 if apical else .128)*phase(.618034)
                dy = .138*phase(.414214)
                sx = (1.09 if apical else 1.04)+.30*phase(.754878)
                sy = 1.025+.255*phase(.569840)
                theta = .39*phase(.328173)
            for flip in (1,-1):
                co,si = math.cos(theta),math.sin(theta)
                px = (x-.50)*flip-dx-(.032 if apical else 0.)
                py = y-.52-dy
                X.append(.50+(co*px+si*py)/sx)
                Y.append(.52+(-si*px+co*py)/sy)
        coords.append((np.array(X),np.array(Y)))

    def s(width,*xy):
        return width,tuple(zip(xy[::2],xy[1::2]))

    def mass(strokes,ap):
        X,Y = coords[int(ap)]
        out = np.zeros_like(X)
        for width,pts in strokes:
            d = np.full_like(X,1.e3)
            for (ax,ay),(bx,by) in zip(pts,pts[1:]):
                vx,vy = bx-ax,by-ay
                t = np.clip(((X-ax)*vx+(Y-ay)*vy)/(vx*vx+vy*vy+1.e-12),0,1)
                d = np.minimum(d,(X-ax-t*vx)**2+(Y-ay-t*vy)**2)
            a = np.exp((d.min(axis=1,keepdims=True)-d)*(-.5/(-width*width)))
            out += a/a.sum(axis=1,keepdims=True)
        return out/len(strokes)

    anchor,a2,a3,a4,short,long,stack = alloc(7)
    hlong,vlong = alloc(2)
    prior = alloc(1)[0]
    # Weak convention prior, not a prohibition on mirrored anatomy.
    ps[:,prior] = (idx%2==0).astype(np.float32)-.5

    def compare(l,dst,strength,bright,blood,mg=0.,cap=.16,ap=False,
                image_gain=1.):
        d = mass(bright,ap)-mass(blood,ap)
        k = 55.
        ii = count[l]+idx
        count[l] += N
        assert count[l] <= 1536
        p = f"blocks.{l}."
        U = w[p+"fc1.weight"]
        U[ii,im[0]:im[-1]+1] = -k*image_gain*d
        if mg:
            dm = d.reshape(N,7,2,7,2).sum(axis=(2,4)).reshape(N,49)
            U[ii,mot[0]:mot[-1]+1] = -k*mg*dm
        U[ii,np.asarray(rr)[r]] = 3*k
        U[ii,np.asarray(cc)[c]] = 3*k
        w[p+"fc1.bias"][ii] = k*(cap-6)
        w[p+"fc2.weight"][dst,ii] = -strength/k
        w[p+"fc2.bias"][dst] += strength*cap

    # One long LV detector used by ALL apical views.
    lv = s(.046,.490,.296,.492,.425,.502,.548)
    la = s(.048,.501,.701,.518,.804)
    wleft = s(.035,.483,.207,.422,.319,.381,.457,.367,.564)
    wright = s(.037,.498,.206,.572,.306,.620,.451,.635,.592)
    mv = s(.045,.384,.594,.487,.630,.615,.607)
    compare(3,anchor,.235,[wleft],[lv],ap=True)
    compare(3,anchor,.235,[wright],[lv],ap=True)
    compare(3,anchor,.125,[s(.036,.422,.315,.471,.217,.502,.206,.559,.277)],
            [s(.033,.490,.287,.497,.371)],ap=True)
    compare(3,anchor,.225,[mv],[la,lv],1.05,ap=True)
    compare(3,anchor,.180,[s(.043,.624,.654,.642,.747,.618,.826)],[la],ap=True)

    # A2C: two muscular walls continue around a *single* AV plane. Sample
    # the outboard shoulders without requiring the entire flank to be white.
    compare(4,a2,.24,[s(.047,.395,.396,.352,.525,.354,.598)],[lv],ap=True)
    compare(4,a2,.22,[s(.047,.593,.347,.632,.488,.649,.576)],[lv],ap=True)
    compare(4,a2,.19,[s(.043,.382,.639,.368,.729,.390,.806)],[la],ap=True)
    compare(4,a2,.19,[s(.050,.333,.420,.297,.535),
                       s(.050,.667,.420,.704,.535)],[lv],ap=True)
    compare(4,a2,.16,[mv],[lv,la],1.05,ap=True)

    # A3C: LVOT starts INSIDE the basal LV, follows the septum outward,
    # and is separated from LA by the aorto-mitral curtain.
    outflow = s(.034,.432,.508,.393,.585,.336,.661)
    rootwall = s(.035,.378,.462,.336,.548,.283,.622)
    curtain = s(.032,.464,.581,.427,.644,.379,.717)
    rvot = s(.044,.335,.344,.290,.442)
    compare(5,a3,.165,[rootwall],[outflow],.32,ap=True)
    compare(5,a3,.153,[curtain],[outflow],.35,ap=True)
    compare(5,a3,.110,[curtain],[la],ap=True)
    compare(5,a3,.170,[wleft],[rvot,lv],ap=True)
    compare(5,a3,.115,[s(.039,.287,.631,.326,.656,.369,.681)],
            [s(.034,.349,.604,.377,.569)],1.15,ap=True)
    compare(5,a3,.167,[s(.042,.447,.593,.515,.628,.624,.594)],[la,lv],1.,ap=True)
    compare(5,a3,.120,[wright],[lv],ap=True)

    # A4C: require both sides of the secondary ventricle, the tricuspid
    # plane and its continuation into the RA. A generic LV side wall alone
    # provides only a small part of the secondary-chamber score.
    vr = s(.044,.380,.348,.316,.442,.280,.531)
    ra = s(.052,.275,.676,.260,.788)
    tv = s(.045,.182,.566,.261,.586,.365,.567)
    rvwall = s(.040,.423,.279,.334,.327,.254,.412,.177,.545)
    isep = s(.036,.375,.608,.381,.713,.396,.810)
    compare(6,a4,.171,[wleft],[vr],ap=True)
    compare(6,a4,.192,[rvwall],[vr],ap=True)
    compare(6,a4,.150,[isep],[ra,la],ap=True)
    compare(6,a4,.175,[tv],[vr,ra],1.25,ap=True)
    compare(6,a4,.110,[s(.046,.176,.619,.157,.702,.170,.775)],[ra],ap=True)
    compare(6,a4,.116,[wleft],[lv],ap=True)
    compare(6,a4,.086,[tv],[ra,vr],2.1,ap=True,image_gain=.35)

    def arc(a,b):
        pts = []
        for q in np.linspace(a,b,8):
            pts += [.50+.186*math.cos(q),.532+.167*math.sin(q)]
        return s(.037,*pts)

    li = s(.037,.397,.494,.398,.561)
    ri = s(.037,.604,.496,.602,.561)
    ai = s(.038,.451,.442,.542,.446)
    bi = s(.038,.455,.622,.544,.619)
    compare(7,short,.168,[arc(2.39,3.91)],[li])
    compare(7,short,.168,[arc(-.76,.76)],[ri])
    compare(7,short,.144,[arc(3.87,5.55)],[ai])
    compare(7,short,.150,[arc(.71,2.43)],[bi])
    compare(7,short,.130,[arc(3.52,5.04)],[s(.045,.395,.322,.486,.293),ai])
    compare(7,short,.135,[s(.043,.416,.538,.494,.510,.575,.542)],[ai,bi],1.55)
    compare(7,short,.105,[arc(.30,1.13),arc(2.02,2.84),
                           arc(3.44,4.27),arc(5.16,5.99)],[li,ri,ai,bi])

    lv = s(.047,.248,.572,.371,.541,.485,.507)
    rv = s(.047,.337,.347,.438,.333,.518,.341)
    ivs = s(.036,.245,.469,.364,.436,.473,.417,.565,.390)
    post = s(.039,.235,.672,.355,.661,.463,.632,.539,.591)
    root = s(.035,.567,.464,.655,.431,.747,.415)
    la = s(.052,.586,.620,.656,.627,.732,.610)
    compare(8,long,.185,[ivs],[lv])
    compare(8,long,.150,[ivs],[rv])
    compare(8,long,.181,[post],[lv])
    compare(8,long,.127,[s(.035,.540,.410,.637,.378,.743,.359),
                         s(.034,.565,.525,.652,.497,.751,.468)],[root])
    compare(8,long,.130,[s(.037,.562,.533,.646,.505,.735,.482),
                         s(.042,.574,.721,.656,.718,.733,.694)],[la])
    compare(8,long,.121,[s(.042,.457,.588,.508,.544,.570,.523)],[lv,la],1.25)
    compare(8,long,.106,[ivs,post],[s(.041,.210,.575,.316,.556)])

    mid = s(.044,.385,.527,.482,.519,.565,.507)
    roof = s(.037,.349,.413,.441,.393,.534,.401,.597,.412)
    compare(9,stack,.37,[roof],[mid])
    compare(9,stack,.36,[s(.042,.336,.619,.432,.649,.527,.643,.599,.613)],[mid])
    compare(9,stack,.27,[roof],[s(.045,.368,.317,.463,.295,.544,.317)])

    # Long-axis orientation spectrum: extended straight reflectors survive
    # averaging along their axis; a short arc does not.
    for dst,baseang in ((hlong,0.),(vlong,math.pi/2)):
        kernels = []
        for cy in np.linspace(.315,.700,7):
            span = .105+.13*(cy-.315)/.385
            for cx in np.linspace(.5-span,.5+span,5):
                for rot in (-.48,-.23,0.,.23,.48):
                    ang = baseang+rot
                    co,si = math.cos(ang),math.sin(ang)
                    dx,dy = x-cx,y-cy
                    along,across = dx*co+dy*si,-dx*si+dy*co
                    env = np.exp(-.5*(along/.126)**2)

                    def band(offset):
                        g = env*np.exp(-.5*((across-offset)/.032)**2)
                        return g/g.sum()

                    kernels.append(band(0)-.5*(band(.093)+band(-.093)))
        K = np.asarray(kernels)
        n = len(K)
        for sign in (-1,1):
            sl = slice(count[9],count[9]+n)
            count[9] += n
            assert count[9] <= 1536
            w["blocks.9.fc1.weight"][sl,im[0]:im[-1]+1] = sign*65*K
            w["blocks.9.fc1.bias"][sl] = -65*.043
            w["blocks.9.fc2.weight"][dst,sl] = 1/(65*n)

    # Independent broad-motion cue. Compare lateral basal motion to central
    # basal motion (two AV junctions vs one), avoiding the black fan corners.
    breadth = dc[8]
    mx,my = np.meshgrid((np.arange(7)+.5)/7,(np.arange(7)+.5)/7)

    def blob(cx,cy,sx,sy):
        a = np.exp(-.5*(((mx-cx)/sx)**2+((my-cy)/sy)**2))
        return (a/a.sum()).ravel()

    bm = (.5*blob(.295,.628,.078,.105)+.5*blob(.705,.628,.078,.105)
          -blob(.50,.628,.105,.105))
    linear(9,breadth,dict(zip(mot,bm)))

    # For each apical subtype select a pose JOINTLY supported by the common
    # LV and its subtype-specific context. Conditional context scores and
    # anchor scores are read separately so a subtype with weak secondary
    # anatomy cannot win solely by maximizing a ubiquitous LV landmark.
    W,b,P = att(10,"spatial")
    an,ctx = dc[:3],dc[3:6]
    for h,src in enumerate((a2,a3,a4)):
        o = h*H
        b[o] = 8
        W[D+o,anchor],W[D+o,src] = 46,58
        if h==2:
            W[D+o,prior] = .85
        W[2*D+o,anchor] = W[2*D+o+1,src] = 1
        P[an[h],o] = P[ctx[h],o+1] = 1

    pooled = lag[:4]
    for j,src in enumerate((short,long,anchor,stack)):
        l,h = (10,j+3) if j<3 else (11,0)
        W,b,P = att(l,"spatial")
        o = h*H
        b[o] = 8
        W[D+o,src] = 84
        W[2*D+o,src] = P[pooled[j],o] = 1

    # Contrast centered readout rows. Full-template gains are equal across
    # views; only the family-specific evidence is shared between logits.
    for j in range(5):
        if j<3:
            head[j,an[j]] = 3.0
            head[j,ctx[j]] = 7.0
        else:
            head[j,pooled[j-3]] = 10.
        sign = .8 if j<3 else -1.2
        head[j,pooled[2]] = 2.8*sign
        head[j,pooled[3]] = -2.8*sign
        head[j,global_angle] = 3.45*sign
        head[j,basal_m] = 2.35*sign
        head[j,upper_m] = -2.35*sign

    tilt = np.array([-3.8,-3.5,-4.,.4,10.9],np.float32)
    head[:,hlong] += tilt
    head[:,vlong] -= tilt
    head[:,breadth] = [-2.3,-.45,3.55,-.40,-.40]
    head -= head.mean(axis=0,keepdims=True)
    hb[:] = [-.102,.041,.061,.054,-.054]
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.337 (chance 0.200), accuracy 0.337
class            recall    clips you assigned to it
A2C               0.700                         145
A3C               0.150                          46
A4C               0.117                          14
PSAX Mitral       0.517                          78
PLAX Standard     0.200                          17
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        42             9             3             5             1
A3C                        44             9             2             5             0
A4C                        40             8             7             5             0
PSAX Mitral                10            14             1            31             4
PLAX Standard               9             6             1            32            12
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # Compare the three apical views in an LV-aligned coordinate system.
    # They share one LV detector; what differs is the anatomy NEXT to the LV.
    # In particular, the A4C secondary cavity must have an outer wall and
    # its own moving AV junction, not just a dark region outside the sector.
    D, H, N = 384, 64, 196
    w = {}

    def zero(key, *shape):
        w[key] = np.zeros(shape, np.float32)
        return w[key]

    ps = zero("pos_spatial", N, D)
    pt = zero("pos_temporal", 16, D)
    pe = zero("patch_embed.weight", D, 256)
    zero("patch_embed.bias", D)
    for l in range(12):
        p = f"blocks.{l}."
        for a in ("attn_temporal.", "attn_spatial."):
            zero(p+a+"qkv.weight", 3*D, D)
            zero(p+a+"qkv.bias", 3*D)
            zero(p+a+"proj.weight", D, D)
            zero(p+a+"proj.bias", D)
        zero(p+"fc1.weight", 1536, D)
        zero(p+"fc1.bias", 1536)
        zero(p+"fc2.weight", D, 1536)
        zero(p+"fc2.bias", D)
    head = zero("heads.views.weight", 5, D)
    hb = zero("heads.views.bias", 5)
    cursor = 0

    def alloc(n):
        nonlocal cursor
        j = cursor
        cursor += n
        assert cursor <= D
        return list(range(j, cursor))

    def att(l, axis):
        p = f"blocks.{l}.attn_{axis}."
        return w[p+"qkv.weight"], w[p+"qkv.bias"], w[p+"proj.weight"]

    count = [0]*12

    def unit(l, dst, weights, bias, gain, k):
        i = count[l]
        count[l] += 1
        assert count[l] <= 1536
        p = f"blocks.{l}."
        for j, val in weights.items():
            w[p+"fc1.weight"][i,j] = k*val
        w[p+"fc1.bias"][i] = k*bias
        w[p+"fc2.weight"][dst,i] = gain/k

    def linear(l, dst, weights, gain=1., absolute=False, k=65.):
        unit(l, dst, weights, 0., gain, k)
        unit(l, dst, {j:-v for j,v in weights.items()}, 0.,
             gain if absolute else -gain, k)

    rr, cc, tt = alloc(14), alloc(14), alloc(16)
    xx, yy, sq, window, distal = alloc(5)
    idx = np.arange(N)
    r, c = idx//14, idx%14
    x, y = (c+.5)/14, (r+.5)/14
    gx, gy = c-6.5, r-6.5
    ps[idx,np.asarray(rr)[r]] = 1
    ps[idx,np.asarray(cc)[c]] = 1
    ps[:,xx], ps[:,yy], ps[:,sq] = gx, gy, gx*gx+gy*gy
    ps[:,window] = -.5*(((x-.50)/(.060+.185*y))**2+((y-.46)/.172)**2)
    ps[:,distal] = -.5*(((x-.50)/.184)**2+((y-.715)/.112)**2)
    pt[np.arange(16),tt] = 1

    u,v = np.meshgrid((np.arange(16)-7.5)/8, (np.arange(16)-7.5)/8)

    def filt(f, dc=False):
        j = alloc(1)[0]
        if dc:
            f = f/f.sum()
        else:
            f = f-f.mean()
            f = f/max(np.maximum(f,0).sum(), 1.e-10)
        pe[j] = f.ravel()
        return j

    mu = filt(np.ones_like(u), True)
    quads = [filt(((sx*u>0)&(sy*v>0)).astype(float), True)
             for sy in (-1,1) for sx in (-1,1)]
    groups = []
    for dx,dy in ((1,0),(0,1),(.7071,.7071),(.7071,-.7071)):
        n,t = dx*u+dy*v, -dy*u+dx*v
        gs = [filt(n*np.exp(-2*n*n-.9*t*t))]
        for d in (-.38,0,.38):
            gs.append(filt(np.exp(-((n-d)/.27)**2-.8*t*t)
                           -.46*np.exp(-((n-d)/.63)**2-.8*t*t)))
        groups.append(gs)
    curved = [filt(np.exp(-4*(u*u+v*v)))]
    for cx,cy in ((-.7,0),(.7,0),(0,-.7),(0,.7)):
        radius = np.sqrt((u-cx)**2+(v-cy)**2)
        curved.append(filt(np.exp(-((radius-.81)/.22)**2)))
    speckle = [filt(np.cos(2*math.pi*q)*np.exp(-.6*(u*u+v*v)))
               for q in (u,v,u-v,u+v)]

    track = [mu]+quads+[g[0] for g in groups]
    dc, lag = alloc(len(track)), alloc(len(track))
    hi,lo = alloc(2)
    W,b,P = att(0,"temporal")
    for h,ds in enumerate((dc,lag)):
        for j,(src,dst) in enumerate(zip(track,ds)):
            o = h*H+j
            W[2*D+o,src] = P[dst,o] = 1
    for t in range(16):
        W[H+max(t-1,0),tt[t]] = 8
        W[D+H+t,tt[t]] = 17
    for h,dst,sign in ((2,hi,1),(3,lo,-1)):
        o = h*H
        b[o] = 8
        W[D+o,mu] = sign*32
        W[2*D+o,mu] = P[dst,o] = 1

    tissue,movement = alloc(2)
    orient = alloc(4)
    linear(0,tissue,{mu:1},.50)
    for j in quads:
        unit(0,tissue,{j:1},-.06,.19/(4*.26),50)
        unit(0,tissue,{j:1},-.32,-.19/(4*.26),50)
    for gs,dst in zip(groups,orient):
        for j in gs:
            linear(0,dst,{j:1},1/len(gs),True)
    for gs,strength in ((curved,.105),(speckle,.13)):
        for j in gs:
            linear(0,tissue,{j:1},strength/len(gs),True)
    for j,d,prev in zip(track,dc,lag):
        amp = .29 if j==mu else (.105 if j in quads else .042)
        linear(0,movement,{j:1,d:-1},amp,True,90)
        linear(0,movement,{j:1,prev:-1},.56*amp,True,90)
    linear(0,movement,{hi:1,lo:-1},.30)

    F,M,*O = alloc(6)
    W,b,P = att(1,"temporal")
    for j,(src,dst) in enumerate(zip([tissue,movement]+orient,[F,M]+O)):
        W[2*D+j,src] = P[dst,j] = 1

    back,local,left,right,up,down = alloc(6)
    W,b,P = att(1,"spatial")
    for h,(dx,dy,k,dst) in enumerate(((0,0,2.45,back),(0,0,1.05,local),
                                       (-1.35,0,.65,left),(1.35,0,.65,right),
                                       (0,-1.35,.65,up),(0,1.35,.65,down))):
        o = h*H
        W[o,xx] = W[o+1,yy] = 8/(k*k)
        b[o],b[o+1],b[o+2] = 8*dx/(k*k),8*dy/(k*k),8
        W[D+o,xx] = W[D+o+1,yy] = 1
        W[D+o+2,sq] = -.5/(k*k)
        W[2*D+o,F] = P[dst,o] = 1

    structure,angle = alloc(2)
    linear(1,structure,{F:.92,local:.08,back:-.30})
    unit(1,structure,{local:-1},.063,1.25,100)
    unit(1,structure,{back:-1},.048,.60,100)
    for nb,sgn in ((left,1),(right,1),(up,-1),(down,-1)):
        linear(1,angle,{F:1,nb:-1},.40*sgn,True)
    linear(1,angle,{left:1,right:-1},.18,True)
    linear(1,angle,{up:1,down:-1},-.18,True)
    linear(1,angle,{O[0]:.14,O[1]:-.12})

    global_angle,upper_m,basal_m = alloc(3)
    W,b,P = att(2,"spatial")
    for h,(src,win,dst) in enumerate(((angle,window,global_angle),
                                       (M,window,upper_m),(M,distal,basal_m))):
        o = h*H
        b[o] = 8
        W[D+o,win] = W[2*D+o,src] = P[dst,o] = 1

    # Clear no-longer-needed temporal features for use as later accumulators.
    for j in dc+lag:
        linear(2,j,{j:1},-1.)

    im,mot = alloc(196),alloc(49)
    eps = 1/1024
    for i in range(196):
        unit(2,im[i],{structure:1,rr[i//14]:3,cc[i%14]:3},-5.25,eps,20)
    for i in range(49):
        row,col = divmod(i,7)
        unit(2,mot[i],{M:1,rr[2*row]:3,rr[2*row+1]:3,
                       cc[2*col]:3,cc[2*col+1]:3},-5.25,eps,20)
    W,b,P = att(3,"spatial")
    for j,src in enumerate(im+mot):
        W[2*D+j,src] = 1
        P[src,j] = (196 if j<196 else 49)/eps

    # Pose bank: mirrored scanning conventions, varying foreshortening,
    # lateral magnification, probe tilt and displacement. For the apical
    # hypotheses the transformation is centered on the LV rather than the
    # geometric center of the combined LV+RV complex.
    coords = []
    for apical in (False,True):
        X,Y = [],[]
        for i in range(98):
            def phase(z):
                return 2*((i*z)%1)-1
            if i<9:
                dx,dy = ((i%3)-1)*.095,((i//3)-1)*.082
                sx=sy=1.
                theta=0.
            else:
                dx = (.165 if apical else .128)*phase(.618034)
                dy = .138*phase(.414214)
                sx = (1.09 if apical else 1.04)+.30*phase(.754878)
                sy = 1.025+.255*phase(.569840)
                theta = .39*phase(.328173)
            for flip in (1,-1):
                co,si = math.cos(theta),math.sin(theta)
                px = (x-.50)*flip-dx-(.032 if apical else 0.)
                py = y-.52-dy
                X.append(.50+(co*px+si*py)/sx)
                Y.append(.52+(-si*px+co*py)/sy)
        coords.append((np.array(X),np.array(Y)))

    def s(width,*xy):
        return width,tuple(zip(xy[::2],xy[1::2]))

    def mass(strokes,ap):
        X,Y = coords[int(ap)]
        out = np.zeros_like(X)
        for width,pts in strokes:
            d = np.full_like(X,1.e3)
            for (ax,ay),(bx,by) in zip(pts,pts[1:]):
                vx,vy = bx-ax,by-ay
                t = np.clip(((X-ax)*vx+(Y-ay)*vy)/(vx*vx+vy*vy+1.e-12),0,1)
                d = np.minimum(d,(X-ax-t*vx)**2+(Y-ay-t*vy)**2)
            a = np.exp((d.min(axis=1,keepdims=True)-d)*(-.5/(-width*width)))
            out += a/a.sum(axis=1,keepdims=True)
        return out/len(strokes)

    anchor,a2,a3,a4,short,long,stack = alloc(7)
    hlong,vlong = alloc(2)
    prior = alloc(1)[0]
    # Weak convention prior, not a prohibition on mirrored anatomy.
    ps[:,prior] = (idx%2==0).astype(np.float32)-.5

    def compare(l,dst,strength,bright,blood,mg=0.,cap=.16,ap=False,
                image_gain=1.):
        d = mass(bright,ap)-mass(blood,ap)
        k = 55.
        ii = count[l]+idx
        count[l] += N
        assert count[l] <= 1536
        p = f"blocks.{l}."
        U = w[p+"fc1.weight"]
        U[ii,im[0]:im[-1]+1] = -k*image_gain*d
        if mg:
            dm = d.reshape(N,7,2,7,2).sum(axis=(2,4)).reshape(N,49)
            U[ii,mot[0]:mot[-1]+1] = -k*mg*dm
        U[ii,np.asarray(rr)[r]] = 3*k
        U[ii,np.asarray(cc)[c]] = 3*k
        w[p+"fc1.bias"][ii] = k*(cap-6)
        w[p+"fc2.weight"][dst,ii] = -strength/k
        w[p+"fc2.bias"][dst] += strength*cap

    # One long LV detector used by ALL apical views.
    lv = s(.046,.490,.296,.492,.425,.502,.548)
    la = s(.048,.501,.701,.518,.804)
    wleft = s(.035,.483,.207,.422,.319,.381,.457,.367,.564)
    wright = s(.037,.498,.206,.572,.306,.620,.451,.635,.592)
    mv = s(.045,.384,.594,.487,.630,.615,.607)
    compare(3,anchor,.235,[wleft],[lv],ap=True)
    compare(3,anchor,.235,[wright],[lv],ap=True)
    compare(3,anchor,.125,[s(.036,.422,.315,.471,.217,.502,.206,.559,.277)],
            [s(.033,.490,.287,.497,.371)],ap=True)
    compare(3,anchor,.225,[mv],[la,lv],1.05,ap=True)
    compare(3,anchor,.180,[s(.043,.624,.654,.642,.747,.618,.826)],[la],ap=True)

    # A2C: two muscular walls continue around a *single* AV plane. Sample
    # the outboard shoulders without requiring the entire flank to be white.
    compare(4,a2,.24,[s(.047,.395,.396,.352,.525,.354,.598)],[lv],ap=True)
    compare(4,a2,.22,[s(.047,.593,.347,.632,.488,.649,.576)],[lv],ap=True)
    compare(4,a2,.19,[s(.043,.382,.639,.368,.729,.390,.806)],[la],ap=True)
    compare(4,a2,.19,[s(.050,.333,.420,.297,.535),
                       s(.050,.667,.420,.704,.535)],[lv],ap=True)
    compare(4,a2,.16,[mv],[lv,la],1.05,ap=True)

    # A3C: LVOT starts INSIDE the basal LV, follows the septum outward,
    # and is separated from LA by the aorto-mitral curtain.
    outflow = s(.034,.432,.508,.393,.585,.336,.661)
    rootwall = s(.035,.378,.462,.336,.548,.283,.622)
    curtain = s(.032,.464,.581,.427,.644,.379,.717)
    rvot = s(.044,.335,.344,.290,.442)
    compare(5,a3,.165,[rootwall],[outflow],.32,ap=True)
    compare(5,a3,.153,[curtain],[outflow],.35,ap=True)
    compare(5,a3,.110,[curtain],[la],ap=True)
    compare(5,a3,.170,[wleft],[rvot,lv],ap=True)
    compare(5,a3,.115,[s(.039,.287,.631,.326,.656,.369,.681)],
            [s(.034,.349,.604,.377,.569)],1.15,ap=True)
    compare(5,a3,.167,[s(.042,.447,.593,.515,.628,.624,.594)],[la,lv],1.,ap=True)
    compare(5,a3,.120,[wright],[lv],ap=True)

    # A4C: require both sides of the secondary ventricle, the tricuspid
    # plane and its continuation into the RA. A generic LV side wall alone
    # provides only a small part of the secondary-chamber score.
    vr = s(.044,.380,.348,.316,.442,.280,.531)
    ra = s(.052,.275,.676,.260,.788)
    tv = s(.045,.182,.566,.261,.586,.365,.567)
    rvwall = s(.040,.423,.279,.334,.327,.254,.412,.177,.545)
    isep = s(.036,.375,.608,.381,.713,.396,.810)
    compare(6,a4,.171,[wleft],[vr],ap=True)
    compare(6,a4,.192,[rvwall],[vr],ap=True)
    compare(6,a4,.150,[isep],[ra,la],ap=True)
    compare(6,a4,.175,[tv],[vr,ra],1.25,ap=True)
    compare(6,a4,.110,[s(.046,.176,.619,.157,.702,.170,.775)],[ra],ap=True)
    compare(6,a4,.116,[wleft],[lv],ap=True)
    compare(6,a4,.086,[tv],[ra,vr],2.1,ap=True,image_gain=.35)

    def arc(a,b):
        pts = []
        for q in np.linspace(a,b,8):
            pts += [.50+.186*math.cos(q),.532+.167*math.sin(q)]
        return s(.037,*pts)

    li = s(.037,.397,.494,.398,.561)
    ri = s(.037,.604,.496,.602,.561)
    ai = s(.038,.451,.442,.542,.446)
    bi = s(.038,.455,.622,.544,.619)
    compare(7,short,.168,[arc(2.39,3.91)],[li])
    compare(7,short,.168,[arc(-.76,.76)],[ri])
    compare(7,short,.144,[arc(3.87,5.55)],[ai])
    compare(7,short,.150,[arc(.71,2.43)],[bi])
    compare(7,short,.130,[arc(3.52,5.04)],[s(.045,.395,.322,.486,.293),ai])
    compare(7,short,.135,[s(.043,.416,.538,.494,.510,.575,.542)],[ai,bi],1.55)
    compare(7,short,.105,[arc(.30,1.13),arc(2.02,2.84),
                           arc(3.44,4.27),arc(5.16,5.99)],[li,ri,ai,bi])

    lv = s(.047,.248,.572,.371,.541,.485,.507)
    rv = s(.047,.337,.347,.438,.333,.518,.341)
    ivs = s(.036,.245,.469,.364,.436,.473,.417,.565,.390)
    post = s(.039,.235,.672,.355,.661,.463,.632,.539,.591)
    root = s(.035,.567,.464,.655,.431,.747,.415)
    la = s(.052,.586,.620,.656,.627,.732,.610)
    compare(8,long,.185,[ivs],[lv])
    compare(8,long,.150,[ivs],[rv])
    compare(8,long,.181,[post],[lv])
    compare(8,long,.127,[s(.035,.540,.410,.637,.378,.743,.359),
                         s(.034,.565,.525,.652,.497,.751,.468)],[root])
    compare(8,long,.130,[s(.037,.562,.533,.646,.505,.735,.482),
                         s(.042,.574,.721,.656,.718,.733,.694)],[la])
    compare(8,long,.121,[s(.042,.457,.588,.508,.544,.570,.523)],[lv,la],1.25)
    compare(8,long,.106,[ivs,post],[s(.041,.210,.575,.316,.556)])

    mid = s(.044,.385,.527,.482,.519,.565,.507)
    roof = s(.037,.349,.413,.441,.393,.534,.401,.597,.412)
    compare(9,stack,.37,[roof],[mid])
    compare(9,stack,.36,[s(.042,.336,.619,.432,.649,.527,.643,.599,.613)],[mid])
    compare(9,stack,.27,[roof],[s(.045,.368,.317,.463,.295,.544,.317)])

    # Long-axis orientation spectrum: extended straight reflectors survive
    # averaging along their axis; a short arc does not.
    for dst,baseang in ((hlong,0.),(vlong,math.pi/2)):
        kernels = []
        for cy in np.linspace(.315,.700,7):
            span = .105+.13*(cy-.315)/.385
            for cx in np.linspace(.5-span,.5+span,5):
                for rot in (-.48,-.23,0.,.23,.48):
                    ang = baseang+rot
                    co,si = math.cos(ang),math.sin(ang)
                    dx,dy = x-cx,y-cy
                    along,across = dx*co+dy*si,-dx*si+dy*co
                    env = np.exp(-.5*(along/.126)**2)

                    def band(offset):
                        g = env*np.exp(-.5*((across-offset)/.032)**2)
                        return g/g.sum()

                    kernels.append(band(0)-.5*(band(.093)+band(-.093)))
        K = np.asarray(kernels)
        n = len(K)
        for sign in (-1,1):
            sl = slice(count[9],count[9]+n)
            count[9] += n
            assert count[9] <= 1536
            w["blocks.9.fc1.weight"][sl,im[0]:im[-1]+1] = sign*65*K
            w["blocks.9.fc1.bias"][sl] = -65*.043
            w["blocks.9.fc2.weight"][dst,sl] = 1/(65*n)

    # Independent broad-motion cue. Compare lateral basal motion to central
    # basal motion (two AV junctions vs one), avoiding the black fan corners.
    breadth = dc[8]
    mx,my = np.meshgrid((np.arange(7)+.5)/7,(np.arange(7)+.5)/7)

    def blob(cx,cy,sx,sy):
        a = np.exp(-.5*(((mx-cx)/sx)**2+((my-cy)/sy)**2))
        return (a/a.sum()).ravel()

    bm = (.5*blob(.295,.628,.078,.105)+.5*blob(.705,.628,.078,.105)
          -blob(.50,.628,.105,.105))
    linear(9,breadth,dict(zip(mot,bm)))

    # For each apical subtype select a pose JOINTLY supported by the common
    # LV and its subtype-specific context. Conditional context scores and
    # anchor scores are read separately so a subtype with weak secondary
    # anatomy cannot win solely by maximizing a ubiquitous LV landmark.
    W,b,P = att(10,"spatial")
    an,ctx = dc[:3],dc[3:6]
    for h,src in enumerate((a2,a3,a4)):
        o = h*H
        b[o] = 8
        W[D+o,anchor],W[D+o,src] = 46,58
        if h==2:
            W[D+o,prior] = .85
        W[2*D+o,anchor] = W[2*D+o+1,src] = 1
        P[an[h],o] = P[ctx[h],o+1] = 1

    pooled = lag[:4]
    for j,src in enumerate((short,long,anchor,stack)):
        l,h = (10,j+3) if j<3 else (11,0)
        W,b,P = att(l,"spatial")
        o = h*H
        b[o] = 8
        W[D+o,src] = 84
        W[2*D+o,src] = P[pooled[j],o] = 1

    # Contrast centered readout rows. Full-template gains are equal across
    # views; only the family-specific evidence is shared between logits.
    for j in range(5):
        if j<3:
            head[j,an[j]] = 3.0
            head[j,ctx[j]] = 7.0
        else:
            head[j,pooled[j-3]] = 10.
        sign = .8 if j<3 else -1.2
        head[j,pooled[2]] = 2.8*sign
        head[j,pooled[3]] = -2.8*sign
        head[j,global_angle] = 3.45*sign
        head[j,basal_m] = 2.35*sign
        head[j,upper_m] = -2.35*sign

    tilt = np.array([-3.8,-3.5,-4.,.4,10.9],np.float32)
    head[:,hlong] += tilt
    head[:,vlong] -= tilt
    head[:,breadth] = [-2.3,-.45,3.55,-.40,-.40]
    head -= head.mean(axis=0,keepdims=True)
    hb[:] = [-.102,.041,.061,.054,-.054]
    return w
```

</details>

## Round 4

<details><summary>Prompt</summary>

Results of round 3 (you have 2 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `views`: balanced accuracy 0.337 (chance 0.200), accuracy 0.337
class            recall    clips you assigned to it
A2C               0.700                         145
A3C               0.150                          46
A4C               0.117                          14
PSAX Mitral       0.517                          78
PLAX Standard     0.200                          17
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        42             9             3             5             1
A3C                        44             9             2             5             0
A4C                        40             8             7             5             0
PSAX Mitral                10            14             1            31             4
PLAX Standard               9             6             1            32            12

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # Static anatomy and coherent cardiac-cycle motion are scored separately.
    # A4C needs two supported ventricular lumens, not just one septum-like
    # edge. PSAX needs lateral closure as well as anterior/posterior walls.
    D, H, N = 384, 64, 196
    w = {}

    def zero(key, *shape):
        w[key] = np.zeros(shape, np.float32)
        return w[key]

    ps = zero("pos_spatial", N, D)
    pt = zero("pos_temporal", 16, D)
    pe = zero("patch_embed.weight", D, 256)
    zero("patch_embed.bias", D)
    for l in range(12):
        p = f"blocks.{l}."
        for a in ("attn_temporal.", "attn_spatial."):
            zero(p+a+"qkv.weight", 3*D, D)
            zero(p+a+"qkv.bias", 3*D)
            zero(p+a+"proj.weight", D, D)
            zero(p+a+"proj.bias", D)
        zero(p+"fc1.weight", 1536, D)
        zero(p+"fc1.bias", 1536)
        zero(p+"fc2.weight", D, 1536)
        zero(p+"fc2.bias", D)
    head = zero("heads.views.weight", 5, D)
    hb = zero("heads.views.bias", 5)
    cursor = 0

    def alloc(n):
        nonlocal cursor
        j = cursor
        cursor += n
        assert cursor <= D
        return list(range(j, cursor))

    def att(l, axis):
        p = f"blocks.{l}.attn_{axis}."
        return w[p+"qkv.weight"], w[p+"qkv.bias"], w[p+"proj.weight"]

    count = [0]*12

    def unit(l, dst, weights, bias, gain, k):
        i = count[l]
        count[l] += 1
        assert count[l] <= 1536
        p = f"blocks.{l}."
        for j, val in weights.items():
            w[p+"fc1.weight"][i,j] = k*val
        w[p+"fc1.bias"][i] = k*bias
        w[p+"fc2.weight"][dst,i] = gain/k

    def linear(l, dst, weights, gain=1., absolute=False, k=65.):
        unit(l, dst, weights, 0., gain, k)
        unit(l, dst, {j:-v for j,v in weights.items()}, 0.,
             gain if absolute else -gain, k)

    rr, cc, tt = alloc(14), alloc(14), alloc(16)
    xx, yy, sq, window, distal = alloc(5)
    idx = np.arange(N)
    r, c = idx//14, idx%14
    x, y = (c+.5)/14, (r+.5)/14
    gx, gy = c-6.5, r-6.5
    ps[idx,np.asarray(rr)[r]] = 1
    ps[idx,np.asarray(cc)[c]] = 1
    ps[:,xx], ps[:,yy], ps[:,sq] = gx, gy, gx*gx+gy*gy
    ps[:,window] = -.5*(((x-.50)/(.060+.185*y))**2+((y-.46)/.172)**2)
    ps[:,distal] = -.5*(((x-.50)/.184)**2+((y-.715)/.112)**2)
    pt[np.arange(16),tt] = 1

    u,v = np.meshgrid((np.arange(16)-7.5)/8, (np.arange(16)-7.5)/8)

    def filt(f, dc=False):
        j = alloc(1)[0]
        if dc:
            f = f/f.sum()
        else:
            f = f-f.mean()
            f = f/max(np.maximum(f,0).sum(), 1.e-10)
        pe[j] = f.ravel()
        return j

    mu = filt(np.ones_like(u), True)
    quads = [filt(((sx*u>0)&(sy*v>0)).astype(float), True)
             for sy in (-1,1) for sx in (-1,1)]
    groups = []
    for dx,dy in ((1,0),(0,1),(.7071,.7071),(.7071,-.7071)):
        n,t = dx*u+dy*v, -dy*u+dx*v
        gs = [filt(n*np.exp(-2*n*n-.9*t*t))]
        for d in (-.38,0,.38):
            gs.append(filt(np.exp(-((n-d)/.27)**2-.8*t*t)
                           -.46*np.exp(-((n-d)/.63)**2-.8*t*t)))
        groups.append(gs)
    curved = [filt(np.exp(-4*(u*u+v*v)))]
    for cx,cy in ((-.7,0),(.7,0),(0,-.7),(0,.7)):
        radius = np.sqrt((u-cx)**2+(v-cy)**2)
        curved.append(filt(np.exp(-((radius-.81)/.22)**2)))
    speckle = [filt(np.cos(2*math.pi*q)*np.exp(-.6*(u*u+v*v)))
               for q in (u,v,u-v,u+v)]

    track = [mu]+quads+[g[0] for g in groups]
    dc, lag = alloc(len(track)), alloc(len(track))
    hi,lo = alloc(2)
    W,b,P = att(0,"temporal")
    for h,ds in enumerate((dc,lag)):
        for j,(src,dst) in enumerate(zip(track,ds)):
            o = h*H+j
            W[2*D+o,src] = P[dst,o] = 1
    for t in range(16):
        W[H+max(t-1,0),tt[t]] = 8
        W[D+H+t,tt[t]] = 17
    for h,dst,sign in ((2,hi,1),(3,lo,-1)):
        o = h*H
        b[o] = 8
        W[D+o,mu] = sign*32
        W[2*D+o,mu] = P[dst,o] = 1

    tissue,movement = alloc(2)
    orient = alloc(4)
    linear(0,tissue,{mu:1},.50)
    for j in quads:
        unit(0,tissue,{j:1},-.06,.19/(4*.26),50)
        unit(0,tissue,{j:1},-.32,-.19/(4*.26),50)
    for gs,dst in zip(groups,orient):
        for j in gs:
            linear(0,dst,{j:1},1/len(gs),True)
    for gs,strength in ((curved,.105),(speckle,.13)):
        for j in gs:
            linear(0,tissue,{j:1},strength/len(gs),True)
    for j,d,prev in zip(track,dc,lag):
        amp = .29 if j==mu else (.105 if j in quads else .042)
        linear(0,movement,{j:1,d:-1},amp,True,90)
        linear(0,movement,{j:1,prev:-1},.56*amp,True,90)
    linear(0,movement,{hi:1,lo:-1},.30)

    F,M,*O = alloc(6)
    W,b,P = att(1,"temporal")
    for j,(src,dst) in enumerate(zip([tissue,movement]+orient,[F,M]+O)):
        W[2*D+j,src] = P[dst,j] = 1

    back,local,left,right,up,down = alloc(6)
    W,b,P = att(1,"spatial")
    for h,(dx,dy,k,dst) in enumerate(((0,0,2.45,back),(0,0,1.05,local),
                                       (-1.35,0,.65,left),(1.35,0,.65,right),
                                       (0,-1.35,.65,up),(0,1.35,.65,down))):
        o = h*H
        W[o,xx] = W[o+1,yy] = 8/(k*k)
        b[o],b[o+1],b[o+2] = 8*dx/(k*k),8*dy/(k*k),8
        W[D+o,xx] = W[D+o+1,yy] = 1
        W[D+o+2,sq] = -.5/(k*k)
        W[2*D+o,F] = P[dst,o] = 1

    structure,angle = alloc(2)
    linear(1,structure,{F:.92,local:.08,back:-.32})
    unit(1,structure,{local:-1},.063,1.25,100)
    unit(1,structure,{back:-1},.048,.65,100)
    for nb,sgn in ((left,1),(right,1),(up,-1),(down,-1)):
        linear(1,angle,{F:1,nb:-1},.40*sgn,True)
    linear(1,angle,{left:1,right:-1},.18,True)
    linear(1,angle,{up:1,down:-1},-.18,True)
    linear(1,angle,{O[0]:.14,O[1]:-.12})

    # Recycle dead channels for a time-resolved 7x7 regional signal.
    # Do not average this map temporally until after measuring co-motion.
    dyn = tt + list(range(mu,speckle[-1]+1)) + dc[:3]
    assert len(dyn)==49
    for j in dyn+dc[3:]+lag:
        linear(1,j,{j:1},-1.)

    global_angle,upper_m,basal_m = alloc(3)
    W,b,P = att(2,"spatial")
    for h,(src,win,dst) in enumerate(((angle,window,global_angle),
                                       (M,window,upper_m),(M,distal,basal_m))):
        o = h*H
        b[o] = 8
        W[D+o,win] = W[2*D+o,src] = P[dst,o] = 1

    im,mot = alloc(196),alloc(49)
    eps = 1/1024
    for i in range(196):
        unit(2,im[i],{structure:1,rr[i//14]:3,cc[i%14]:3},-5.25,eps,20)
    for i in range(49):
        row,col = divmod(i,7)
        gate = {rr[2*row]:3,rr[2*row+1]:3,cc[2*col]:3,cc[2*col+1]:3}
        unit(2,mot[i],{**gate,M:1},-5.25,eps,20)
        # Pedestal accommodates signed deviations in tissue brightness.
        unit(2,dyn[i],{**gate,tissue:1,F:-1},-5.05,eps,24)
    W,b,P = att(3,"spatial")
    for j,src in enumerate(im+mot+dyn):
        W[2*D+j,src] = 1
        P[src,j] = (196 if j<196 else 49)/eps
    w["blocks.3.attn_spatial.proj.bias"][dyn] = -.95
    w["blocks.3.attn_spatial.proj.bias"][im+mot] = -.75

    # Five sets of landmarks share the pose bank, but A4C poses refer to
    # the septum, not the center of an arbitrarily chosen single LV.
    prior = alloc(1)[0]
    X,Y = [],[]
    for i in range(98):
        def phase(z):
            return 2*((i*z)%1)-1
        if i<9:
            dx,dy = ((i%3)-1)*.071,((i//3)-1)*.076
            sx=sy=1.
            th=0.
        else:
            dx,dy = .127*phase(.618034),.139*phase(.414214)
            sx,sy = 1.055+.275*phase(.754878),1.015+.235*phase(.569840)
            th = .37*phase(.328173)
        co,si = math.cos(th),math.sin(th)
        for flip in (1,-1):
            px,py = x-.5-dx,y-.52-dy
            X.append(.5+flip*(co*px+si*py)/sx)
            Y.append(.52+(-si*px+co*py)/sy)
            j = len(X)-1
            ps[j,prior] = (-.45*(dx/.13)**2-.27*(dy/.14)**2
                           -.16*(th/.37)**2+(.28 if flip==1 else -.28))
    X,Y = np.array(X),np.array(Y)

    def s(width,*xy):
        return width,tuple(zip(xy[::2],xy[1::2]))

    cache = {}

    def field(st):
        if st not in cache:
            width,pts = st
            d = np.full_like(X, 1.e3)
            for (ax,ay),(bx,by) in zip(pts,pts[1:]):
                vx,vy = bx-ax,by-ay
                t = np.clip(((X-ax)*vx+(Y-ay)*vy)/(vx*vx+vy*vy+1.e-12),0,1)
                d = np.minimum(d,(X-ax-t*vx)**2+(Y-ay-t*vy)**2)
            a = np.exp((d.min(axis=1,keepdims=True)-d)*(.5/width**2))
            cache[st] = (a/a.sum(axis=1,keepdims=True)).astype(np.float32)
        return cache[st]

    def mass(strokes):
        return sum(field(st) for st in strokes)/len(strokes)

    def coarse(d):
        return d.reshape(N,7,2,7,2).sum(axis=(2,4)).reshape(N,49)

    scores = alloc(7)
    ids_r,ids_c = np.asarray(rr)[r],np.asarray(cc)[c]

    def pose_rows(l,k,shift):
        ii = count[l]+idx
        count[l] += N
        assert count[l]<=1536
        p = f"blocks.{l}."
        U = w[p+"fc1.weight"]
        U[ii,ids_r] = U[ii,ids_c] = 3*k
        w[p+"fc1.bias"][ii] = k*(shift-6)
        return ii,U,w[p+"fc2.weight"]

    def compare(cat,strength,bright,blood,mg=0.,cap=.１６ if False else .16):
        l = 3+cat if cat<5 else 8
        k = 55.
        ii,U,B = pose_rows(l,k,cap)
        d = mass(bright)-mass(blood)
        U[ii,im[0]:im[-1]+1] = -k*d
        if mg:
            U[ii,mot[0]:mot[-1]+1] = -k*mg*coarse(d)
        B[scores[cat],ii] = -strength/k
        w[f"blocks.{l}.fc2.bias"][scores[cat]] += strength*cap

    # Single longitudinal cavity, with myocardial shoulders on both sides.
    lv2 = s(.045,.501,.299,.501,.431,.507,.555)
    la2 = s(.051,.502,.700,.510,.804)
    mv2 = s(.045,.398,.598,.493,.637,.605,.605)
    lw = s(.036,.487,.220,.423,.328,.379,.474,.388,.594)
    rw = s(.036,.512,.220,.580,.331,.626,.474,.612,.595)
    compare(0,.16,[lw],[lv2])
    compare(0,.16,[rw],[lv2])
    compare(0,.15,[s(.049,.365,.393,.322,.549)],[lv2])
    compare(0,.15,[s(.049,.635,.393,.678,.549)],[lv2])
    compare(0,.16,[mv2],[la2,lv2],1.10)
    compare(0,.14,[s(.042,.382,.650,.375,.740,.404,.815),
                   s(.042,.615,.650,.634,.742,.613,.814)],[la2])
    compare(0,.08,[s(.035,.437,.309,.481,.221,.514,.214,.566,.303)],
            [s(.033,.50,.288,.５０ if False else .50,.368)])

    # A3C: asymmetry concentrated at the LV base, with LVOT and LA
    # on opposite sides of the aorto-mitral curtain.
    lv3 = s(.046,.498,.301,.484,.431,.461,.552)
    la3 = s(.051,.442,.697,.451,.797)
    ot = s(.033,.551,.508,.595,.594,.649,.682)
    aw = s(.036,.499,.213,.552,.308,.583,.417,.623,.520,.685,.632)
    curtain = s(.033,.524,.568,.557,.638,.607,.719)
    mv3 = s(.044,.374,.592,.446,.627,.529,.581)
    ao3 = s(.035,.617,.506,.663,.587,.709,.660)
    compare(1,.168,[s(.038,.490,.211,.421,.329,.376,.478,.370,.590)],[lv3])
    compare(1,.152,[aw],[lv3,ot])
    compare(1,.165,[curtain],[ot,la3])
    compare(1,.132,[ao3],[ot],.45)
    compare(1,.168,[mv3],[lv3,la3],1.12)
    compare(1,.122,[s(.034,.544,.308,.578,.400,.599,.465)],
            [s(.044,.611,.355,.655,.448),lv3])
    compare(1,.093,[s(.040,.370,.650,.357,.737,.387,.803),curtain],[la3])

    # A4C: the central separator and both exterior walls are independent
    # landmarks. A fourth cavity must continue below the tricuspid plane.
    vl = s(.044,.538,.292,.568,.423,.589,.558)
    vr = s(.043,.442,.367,.409,.466,.373,.550)
    al = s(.052,.590,.699,.605,.802)
    ar = s(.050,.371,.680,.351,.783)
    sept = s(.032,.502,.247,.495,.372,.484,.496,.475,.606)
    isep = s(.036,.475,.622,.480,.715,.484,.811)
    tv = s(.044,.285,.584,.373,.610,.470,.578)
    mv4 = s(.046,.482,.622,.587,.648,.681,.608)
    compare(2,.16,[sept],[vr])
    compare(2,.15,[sept],[vl])
    compare(2,.16,[s(.038,.512,.207,.594,.291,.656,.444,.687,.597)],[vl])
    compare(2,.145,[s(.041,.464,.302,.377,.376,.307,.478,.280,.577)],[vr])
    compare(2,.15,[isep],[ar,al])
    compare(2,.123,[tv],[ar,vr],1.14)
    compare(2,.112,[mv4],[al,vl],1.10)

    def arc(a,b):
        pts = []
        for q in np.linspace(a,b,8):
            pts += [.5+.184*math.cos(q),.533+.164*math.sin(q)]
        return s(.037,*pts)

    li = s(.037,.398,.499,.400,.562)
    ri = s(.037,.603,.498,.601,.562)
    ai = s(.038,.454,.444,.543,.444)
    bi = s(.038,.455,.620,.541,.619)
    leaflet = s(.042,.419,.537,.491,.512,.572,.539)
    sw1,sw2 = arc(2.39,3.91),arc(-.76,.76)
    sw3,sw4 = arc(3.87,5.55),arc(.71,2.43)
    compare(3,.167,[sw1],[li])
    compare(3,.167,[sw2],[ri])
    compare(3,.150,[sw3],[ai])
    compare(3,.150,[sw4],[bi])
    compare(3,.13,[arc(3.52,5.04)],[s(.045,.397,.325,.486,.298),ai])
    compare(3,.135,[leaflet],[ai,bi],1.45)
    compare(3,.101,[arc(.30,1.13),arc(2.02,2.84),
                    arc(3.44,4.27),arc(5.16,5.99)],[li,ri,ai,bi])

    lv = s(.047,.248,.572,.371,.541,.485,.507)
    rv = s(.047,.337,.347,.438,.333,.518,.341)
    ivs = s(.036,.245,.469,.364,.436,.473,.417,.565,.390)
    post = s(.039,.235,.672,.355,.661,.463,.632,.539,.591)
    root = s(.035,.567,.464,.655,.431,.747,.415)
    la = s(.052,.586,.620,.656,.627,.732,.610)
    mv5 = s(.042,.457,.588,.508,.544,.570,.523)
    compare(4,.185,[ivs],[lv])
    compare(4,.150,[ivs],[rv])
    compare(4,.181,[post],[lv])
    compare(4,.127,[s(.035,.540,.410,.637,.378,.743,.359),
                    s(.034,.565,.525,.652,.497,.751,.468)],[root])
    compare(4,.130,[s(.037,.562,.533,.646,.505,.735,.482),
                    s(.042,.574,.721,.656,.718,.733,.694)],[la])
    compare(4,.121,[mv5],[lv,la],1.25)
    compare(4,.106,[ivs,post],[s(.041,.210,.575,.316,.556)])

    compare(5,.72,[lw,rw],[lv2])
    compare(5,.28,[mv2],[lv2,la2],.95)
    mid = s(.044,.386,.523,.481,.519,.563,.510)
    roof = s(.037,.349,.412,.441,.393,.534,.401,.597,.412)
    compare(6,.68,[roof,s(.042,.336,.619,.432,.649,.527,.643,.599,.613)],[mid])
    compare(6,.32,[roof],[s(.045,.368,.317,.463,.295,.544,.317)])

    # Translation-tolerant spectrum of long oriented walls and dark lanes.
    hlong,vlong = alloc(2)
    for dst,baseang in ((hlong,0.),(vlong,math.pi/2)):
        kernels = []
        for cy in np.linspace(.315,.700,7):
            span = .105+.13*(cy-.315)/.385
            for cx in np.linspace(.5-span,.5+span,5):
                for rot in (-.48,-.23,0.,.23,.48):
                    co,si = math.cos(baseang+rot),math.sin(baseang+rot)
                    dx,dy = x-cx,y-cy
                    along,across = dx*co+dy*si,-dx*si+dy*co
                    env = np.exp(-.5*(along/.126)**2)

                    def band(offset):
                        g = env*np.exp(-.5*((across-offset)/.032)**2)
                        return g/g.sum()

                    kernels.append(band(0)-.5*(band(.093)+band(-.093)))
        K = np.asarray(kernels)
        n = len(K)
        for sign in (-1,1):
            sl = slice(count[8],count[8]+n)
            count[8] += n
            assert count[8]<=1536
            w["blocks.8.fc1.weight"][sl,im[0]:im[-1]+1] = sign*65*K
            w["blocks.8.fc1.bias"][sl] = -65*.043
            w["blocks.8.fc2.weight"][dst,sl] = 1/(65*n)

    # Phase-sensitive evidence, computed BEFORE temporal averaging. For
    # centered waveforms, 2*mean(ReLU(z)) approximates mean(abs(z)).
    # Sum-versus-difference of the AV signals measures bilateral co-motion.
    instant = lag[:5]
    def wave(dst,kernel,weight):
        k = 140.
        ii,U,B = pose_rows(9,k,0.)
        U[np.ix_(ii,dyn)] = k*coarse(kernel)
        B[dst,ii] = 2*weight/k

    def contrast(a,b):
        return mass(a)-mass(b)

    wave(instant[0],contrast([mv2],[lv2,la2]),.60)
    wave(instant[1],contrast([ao3,curtain],[ot]),.68)
    ml = contrast([mv4],[vl,al])
    mr = contrast([tv],[vr,ar])
    wave(instant[2],(ml+mr)*.5,1.15)
    wave(instant[2],(ml-mr)*.5,-.58)
    wave(instant[3],contrast([leaflet],[ai,bi]),.82)
    wave(instant[4],contrast([mv5],[lv,la]),.60)
    W,b,P = att(10,"temporal")
    for j,src in enumerate(instant):
        W[2*D+j,src] = 1
        P[scores[j],j] = 1

    # Explicit failure tests: a very bright edge beside one black region
    # must not substitute for a balanced pair/ring of chamber contrasts.
    def penalize(cat,kernel,gain,knee):
        for sign in (-1,1):
            k = 57.
            ii,U,B = pose_rows(10,k,-knee)
            U[ii,im[0]:im[-1]+1] = k*sign*kernel
            B[scores[cat],ii] = -gain/k

    penalize(2,contrast([vl],[vr]),.185,.035)
    penalize(3,contrast([sw1,sw2],[li,ri])-contrast([sw3,sw4],[ai,bi]),
             .145,.043)
    penalize(0,contrast([lw],[lv2])-contrast([rw],[lv2]),.105,.053)

    # Screen-centered mid-field profile is intentionally *not* maximized
    # over arbitrary lateral translations: the probe targets the LV in A2C
    # and more nearly the septum in A4C. Use only as a weak additional cue.
    ridge = lag[6]
    def region(cx,cy,sx,sy,slope=0.):
        g = np.exp(-.5*(((x-cx-slope*(y-cy))/sx)**2+((y-cy)/sy)**2))
        return g/g.sum()

    def profile(cx,cy,dist,slope):
        return (region(cx,cy,.055,.084,slope)
                -.5*region(cx-dist,cy,.053,.084,slope)
                -.5*region(cx+dist,cy,.053,.084,slope))

    prof = (.55*profile(.495,.448,.115,-.09)
            +.25*profile(.480,.705,.116,.03)
            +.20*profile(.498,.350,.084,-.12))
    linear(10,ridge,dict(zip(im,prof)))

    fam = dc[3:5]
    W,b,P = att(10,"spatial")
    for j,src in enumerate(scores[5:]):
        o = j*H
        b[o] = 8
        W[D+o,src],W[D+o,prior] = 77,.40
        W[2*D+o,src] = P[fam[j],o] = 1

    best = lag[:5]
    # instant and best must have distinct residual channels.
    best = [dc[5],dc[6],dc[7],dc[8],lag[8]]
    W,b,P = att(11,"spatial")
    for j,src in enumerate(scores[:5]):
        o = j*H
        b[o] = 8
        W[D+o,src] = 79
        W[D+o,prior] = (1.28 if j==2 else .55)
        W[2*D+o,src] = P[best[j],o] = 1

    for j in range(5):
        head[j,best[j]] = 10.
        sign = .8 if j<3 else -1.2
        head[j,fam[0]] = 2.75*sign
        head[j,fam[1]] = -2.75*sign
        head[j,global_angle] = 3.4*sign
        head[j,basal_m] = 2.15*sign
        head[j,upper_m] = -2.15*sign

    tilt = np.array([-4.1,-3.8,-4.5,-.55,12.95],np.float32)
    head[:,hlong] += tilt
    head[:,vlong] -= tilt
    head[:,ridge] = [-1.40,-.48,2.16,-.18,-.10]
    head -= head.mean(axis=0,keepdims=True)
    hb[:] = [-.142,.079,.048,.031,-.016]
    return w
```


<details><summary>Prompt (resent after an error, attempt 2)</summary>

Your code could not be run:

SyntaxError: invalid character '１' (U+FF11) (<unknown>, line 261)

Reply with the corrected complete code in a single ```python``` block.


</details>

#### Reply (resent after an error, attempt 2)

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # The comparison cap and cavity coordinate use ASCII literals .16 and .50.
    # Score static anatomy and cardiac-cycle motion separately: a bright
    # septum alone is insufficient evidence for two dark ventricular lumens.
    D, H, N = 384, 64, 196
    w = {}

    def zero(key, *shape):
        w[key] = np.zeros(shape, np.float32)
        return w[key]

    ps = zero("pos_spatial", N, D)
    pt = zero("pos_temporal", 16, D)
    pe = zero("patch_embed.weight", D, 256)
    zero("patch_embed.bias", D)
    for l in range(12):
        p = f"blocks.{l}."
        for a in ("attn_temporal.", "attn_spatial."):
            zero(p+a+"qkv.weight", 3*D, D)
            zero(p+a+"qkv.bias", 3*D)
            zero(p+a+"proj.weight", D, D)
            zero(p+a+"proj.bias", D)
        zero(p+"fc1.weight", 1536, D)
        zero(p+"fc1.bias", 1536)
        zero(p+"fc2.weight", D, 1536)
        zero(p+"fc2.bias", D)
    head = zero("heads.views.weight", 5, D)
    hb = zero("heads.views.bias", 5)
    cursor = 0

    def alloc(n):
        nonlocal cursor
        j = cursor
        cursor += n
        assert cursor <= D
        return list(range(j, cursor))

    def att(l, axis):
        p = f"blocks.{l}.attn_{axis}."
        return w[p+"qkv.weight"], w[p+"qkv.bias"], w[p+"proj.weight"]

    count = [0]*12

    def unit(l, dst, weights, bias, gain, k):
        i = count[l]
        count[l] += 1
        assert count[l] <= 1536
        p = f"blocks.{l}."
        for j, val in weights.items():
            w[p+"fc1.weight"][i,j] = k*val
        w[p+"fc1.bias"][i] = k*bias
        w[p+"fc2.weight"][dst,i] = gain/k

    def linear(l, dst, weights, gain=1., absolute=False, k=65.):
        unit(l, dst, weights, 0., gain, k)
        unit(l, dst, {j:-v for j,v in weights.items()}, 0.,
             gain if absolute else -gain, k)

    rr, cc, tt = alloc(14), alloc(14), alloc(16)
    xx, yy, sq, window, distal = alloc(5)
    idx = np.arange(N)
    r, c = idx//14, idx%14
    x, y = (c+.5)/14, (r+.5)/14
    gx, gy = c-6.5, r-6.5
    ps[idx,np.asarray(rr)[r]] = 1
    ps[idx,np.asarray(cc)[c]] = 1
    ps[:,xx], ps[:,yy], ps[:,sq] = gx, gy, gx*gx+gy*gy
    ps[:,window] = -.5*(((x-.50)/(.060+.185*y))**2+((y-.46)/.172)**2)
    ps[:,distal] = -.5*(((x-.50)/.184)**2+((y-.715)/.112)**2)
    pt[np.arange(16),tt] = 1

    u,v = np.meshgrid((np.arange(16)-7.5)/8, (np.arange(16)-7.5)/8)

    def filt(f, dc=False):
        j = alloc(1)[0]
        if dc:
            f = f/f.sum()
        else:
            f = f-f.mean()
            f = f/max(np.maximum(f,0).sum(), 1.e-10)
        pe[j] = f.ravel()
        return j

    mu = filt(np.ones_like(u), True)
    quads = [filt(((sx*u>0)&(sy*v>0)).astype(float), True)
             for sy in (-1,1) for sx in (-1,1)]
    groups = []
    for dx,dy in ((1,0),(0,1),(.7071,.7071),(.7071,-.7071)):
        n,t = dx*u+dy*v, -dy*u+dx*v
        gs = [filt(n*np.exp(-2*n*n-.9*t*t))]
        for d in (-.38,0,.38):
            gs.append(filt(np.exp(-((n-d)/.27)**2-.8*t*t)
                           -.46*np.exp(-((n-d)/.63)**2-.8*t*t)))
        groups.append(gs)
    curved = [filt(np.exp(-4*(u*u+v*v)))]
    for cx,cy in ((-.7,0),(.7,0),(0,-.7),(0,.7)):
        radius = np.sqrt((u-cx)**2+(v-cy)**2)
        curved.append(filt(np.exp(-((radius-.81)/.22)**2)))
    speckle = [filt(np.cos(2*math.pi*q)*np.exp(-.6*(u*u+v*v)))
               for q in (u,v,u-v,u+v)]

    track = [mu]+quads+[g[0] for g in groups]
    dc, lag = alloc(len(track)), alloc(len(track))
    hi,lo = alloc(2)
    W,b,P = att(0,"temporal")
    for h,ds in enumerate((dc,lag)):
        for j,(src,dst) in enumerate(zip(track,ds)):
            o = h*H+j
            W[2*D+o,src] = P[dst,o] = 1
    for t in range(16):
        W[H+max(t-1,0),tt[t]] = 8
        W[D+H+t,tt[t]] = 17
    for h,dst,sign in ((2,hi,1),(3,lo,-1)):
        o = h*H
        b[o] = 8
        W[D+o,mu] = sign*32
        W[2*D+o,mu] = P[dst,o] = 1

    tissue,movement = alloc(2)
    orient = alloc(4)
    linear(0,tissue,{mu:1},.50)
    for j in quads:
        unit(0,tissue,{j:1},-.06,.19/(4*.26),50)
        unit(0,tissue,{j:1},-.32,-.19/(4*.26),50)
    for gs,dst in zip(groups,orient):
        for j in gs:
            linear(0,dst,{j:1},1/len(gs),True)
    for gs,strength in ((curved,.105),(speckle,.13)):
        for j in gs:
            linear(0,tissue,{j:1},strength/len(gs),True)
    for j,d,prev in zip(track,dc,lag):
        amp = .29 if j==mu else (.105 if j in quads else .042)
        linear(0,movement,{j:1,d:-1},amp,True,90)
        linear(0,movement,{j:1,prev:-1},.56*amp,True,90)
    linear(0,movement,{hi:1,lo:-1},.30)

    F,M,*O = alloc(6)
    W,b,P = att(1,"temporal")
    for j,(src,dst) in enumerate(zip([tissue,movement]+orient,[F,M]+O)):
        W[2*D+j,src] = P[dst,j] = 1

    back,local,left,right,up,down = alloc(6)
    W,b,P = att(1,"spatial")
    for h,(dx,dy,k,dst) in enumerate(((0,0,2.45,back),(0,0,1.05,local),
                                       (-1.35,0,.65,left),(1.35,0,.65,right),
                                       (0,-1.35,.65,up),(0,1.35,.65,down))):
        o = h*H
        W[o,xx] = W[o+1,yy] = 8/(k*k)
        b[o],b[o+1],b[o+2] = 8*dx/(k*k),8*dy/(k*k),8
        W[D+o,xx] = W[D+o+1,yy] = 1
        W[D+o+2,sq] = -.5/(k*k)
        W[2*D+o,F] = P[dst,o] = 1

    structure,angle = alloc(2)
    linear(1,structure,{F:.92,local:.08,back:-.32})
    unit(1,structure,{local:-1},.063,1.25,100)
    unit(1,structure,{back:-1},.048,.65,100)
    for nb,sgn in ((left,1),(right,1),(up,-1),(down,-1)):
        linear(1,angle,{F:1,nb:-1},.40*sgn,True)
    linear(1,angle,{left:1,right:-1},.18,True)
    linear(1,angle,{up:1,down:-1},-.18,True)
    linear(1,angle,{O[0]:.14,O[1]:-.12})

    # Preserve a time-resolved regional signal for the co-motion tests.
    dyn = tt + list(range(mu,speckle[-1]+1)) + dc[:3]
    assert len(dyn) == 49
    for j in dyn+dc[3:]+lag:
        linear(1,j,{j:1},-1.)

    global_angle,upper_m,basal_m = alloc(3)
    W,b,P = att(2,"spatial")
    for h,(src,win,dst) in enumerate(((angle,window,global_angle),
                                       (M,window,upper_m),(M,distal,basal_m))):
        o = h*H
        b[o] = 8
        W[D+o,win] = W[2*D+o,src] = P[dst,o] = 1

    im,mot = alloc(196),alloc(49)
    eps = 1/1024
    for i in range(196):
        unit(2,im[i],{structure:1,rr[i//14]:3,cc[i%14]:3},-5.25,eps,20)
    for i in range(49):
        row,col = divmod(i,7)
        gate = {rr[2*row]:3,rr[2*row+1]:3,cc[2*col]:3,cc[2*col+1]:3}
        unit(2,mot[i],{**gate,M:1},-5.25,eps,20)
        unit(2,dyn[i],{**gate,tissue:1,F:-1},-5.05,eps,24)
    W,b,P = att(3,"spatial")
    for j,src in enumerate(im+mot+dyn):
        W[2*D+j,src] = 1
        P[src,j] = (196 if j<196 else 49)/eps
    w["blocks.3.attn_spatial.proj.bias"][dyn] = -.95
    w["blocks.3.attn_spatial.proj.bias"][im+mot] = -.75

    prior = alloc(1)[0]
    X,Y = [],[]
    for i in range(98):
        def phase(z):
            return 2*((i*z)%1)-1

        if i<9:
            dx,dy = ((i%3)-1)*.071,((i//3)-1)*.076
            sx=sy=1.
            th=0.
        else:
            dx,dy = .127*phase(.618034),.139*phase(.414214)
            sx,sy = 1.055+.275*phase(.754878),1.015+.235*phase(.569840)
            th = .37*phase(.328173)
        co,si = math.cos(th),math.sin(th)
        for flip in (1,-1):
            px,py = x-.5-dx,y-.52-dy
            X.append(.5+flip*(co*px+si*py)/sx)
            Y.append(.52+(-si*px+co*py)/sy)
            j = len(X)-1
            ps[j,prior] = (-.45*(dx/.13)**2-.27*(dy/.14)**2
                           -.16*(th/.37)**2+(.28 if flip==1 else -.28))
    X,Y = np.array(X),np.array(Y)

    def s(width,*xy):
        return width,tuple(zip(xy[::2],xy[1::2]))

    cache = {}

    def field(st):
        if st not in cache:
            width,pts = st
            d = np.full_like(X, 1.e3)
            for (ax,ay),(bx,by) in zip(pts,pts[1:]):
                vx,vy = bx-ax,by-ay
                t = np.clip(((X-ax)*vx+(Y-ay)*vy)/(vx*vx+vy*vy+1.e-12),0,1)
                d = np.minimum(d,(X-ax-t*vx)**2+(Y-ay-t*vy)**2)
            a = np.exp((d.min(axis=1,keepdims=True)-d)*(.5/width**2))
            cache[st] = (a/a.sum(axis=1,keepdims=True)).astype(np.float32)
        return cache[st]

    def mass(strokes):
        return sum(field(st) for st in strokes)/len(strokes)

    def coarse(d):
        return d.reshape(N,7,2,7,2).sum(axis=(2,4)).reshape(N,49)

    scores = alloc(7)
    ids_r,ids_c = np.asarray(rr)[r],np.asarray(cc)[c]

    def pose_rows(l,k,shift):
        ii = count[l]+idx
        count[l] += N
        assert count[l]<=1536
        p = f"blocks.{l}."
        U = w[p+"fc1.weight"]
        U[ii,ids_r] = U[ii,ids_c] = 3*k
        w[p+"fc1.bias"][ii] = k*(shift-6)
        return ii,U,w[p+"fc2.weight"]

    def compare(cat,strength,bright,blood,mg=0.,cap=.16):
        l = 3+cat if cat<5 else 8
        k = 55.
        ii,U,B = pose_rows(l,k,cap)
        d = mass(bright)-mass(blood)
        U[ii,im[0]:im[-1]+1] = -k*d
        if mg:
            U[ii,mot[0]:mot[-1]+1] = -k*mg*coarse(d)
        B[scores[cat],ii] = -strength/k
        w[f"blocks.{l}.fc2.bias"][scores[cat]] += strength*cap

    # A2C: single longitudinal cavity with myocardial shoulders on both sides.
    lv2 = s(.045,.501,.299,.501,.431,.507,.555)
    la2 = s(.051,.502,.700,.510,.804)
    mv2 = s(.045,.398,.598,.493,.637,.605,.605)
    lw = s(.036,.487,.220,.423,.328,.379,.474,.388,.594)
    rw = s(.036,.512,.220,.580,.331,.626,.474,.612,.595)
    compare(0,.16,[lw],[lv2])
    compare(0,.16,[rw],[lv2])
    compare(0,.15,[s(.049,.365,.393,.322,.549)],[lv2])
    compare(0,.15,[s(.049,.635,.393,.678,.549)],[lv2])
    compare(0,.16,[mv2],[la2,lv2],1.10)
    compare(0,.14,[s(.042,.382,.650,.375,.740,.404,.815),
                   s(.042,.615,.650,.634,.742,.613,.814)],[la2])
    compare(0,.08,[s(.035,.437,.309,.481,.221,.514,.214,.566,.303)],
            [s(.033,.50,.288,.50,.368)])

    # A3C: LVOT and LA on opposite sides of the aorto-mitral curtain.
    lv3 = s(.046,.498,.301,.484,.431,.461,.552)
    la3 = s(.051,.442,.697,.451,.797)
    ot = s(.033,.551,.508,.595,.594,.649,.682)
    aw = s(.036,.499,.213,.552,.308,.583,.417,.623,.520,.685,.632)
    curtain = s(.033,.524,.568,.557,.638,.607,.719)
    mv3 = s(.044,.374,.592,.446,.627,.529,.581)
    ao3 = s(.035,.617,.506,.663,.587,.709,.660)
    compare(1,.168,[s(.038,.490,.211,.421,.329,.376,.478,.370,.590)],[lv3])
    compare(1,.152,[aw],[lv3,ot])
    compare(1,.165,[curtain],[ot,la3])
    compare(1,.132,[ao3],[ot],.45)
    compare(1,.168,[mv3],[lv3,la3],1.12)
    compare(1,.122,[s(.034,.544,.308,.578,.400,.599,.465)],
            [s(.044,.611,.355,.655,.448),lv3])
    compare(1,.093,[s(.040,.370,.650,.357,.737,.387,.803),curtain],[la3])

    # A4C: score the septum, exterior walls and AV junctions independently.
    vl = s(.044,.538,.292,.568,.423,.589,.558)
    vr = s(.043,.442,.367,.409,.466,.373,.550)
    al = s(.052,.590,.699,.605,.802)
    ar = s(.050,.371,.680,.351,.783)
    sept = s(.032,.502,.247,.495,.372,.484,.496,.475,.606)
    isep = s(.036,.475,.622,.480,.715,.484,.811)
    tv = s(.044,.285,.584,.373,.610,.470,.578)
    mv4 = s(.046,.482,.622,.587,.648,.681,.608)
    compare(2,.16,[sept],[vr])
    compare(2,.15,[sept],[vl])
    compare(2,.16,[s(.038,.512,.207,.594,.291,.656,.444,.687,.597)],[vl])
    compare(2,.145,[s(.041,.464,.302,.377,.376,.307,.478,.280,.577)],[vr])
    compare(2,.15,[isep],[ar,al])
    compare(2,.123,[tv],[ar,vr],1.14)
    compare(2,.112,[mv4],[al,vl],1.10)

    def arc(a,b):
        pts = []
        for q in np.linspace(a,b,8):
            pts += [.5+.184*math.cos(q),.533+.164*math.sin(q)]
        return s(.037,*pts)

    li = s(.037,.398,.499,.400,.562)
    ri = s(.037,.603,.498,.601,.562)
    ai = s(.038,.454,.444,.543,.444)
    bi = s(.038,.455,.620,.541,.619)
    leaflet = s(.042,.419,.537,.491,.512,.572,.539)
    sw1,sw2 = arc(2.39,3.91),arc(-.76,.76)
    sw3,sw4 = arc(3.87,5.55),arc(.71,2.43)
    compare(3,.167,[sw1],[li])
    compare(3,.167,[sw2],[ri])
    compare(3,.150,[sw3],[ai])
    compare(3,.150,[sw4],[bi])
    compare(3,.13,[arc(3.52,5.04)],[s(.045,.397,.325,.486,.298),ai])
    compare(3,.135,[leaflet],[ai,bi],1.45)
    compare(3,.101,[arc(.30,1.13),arc(2.02,2.84),
                    arc(3.44,4.27),arc(5.16,5.99)],[li,ri,ai,bi])

    lv = s(.047,.248,.572,.371,.541,.485,.507)
    rv = s(.047,.337,.347,.438,.333,.518,.341)
    ivs = s(.036,.245,.469,.364,.436,.473,.417,.565,.390)
    post = s(.039,.235,.672,.355,.661,.463,.632,.539,.591)
    root = s(.035,.567,.464,.655,.431,.747,.415)
    la = s(.052,.586,.620,.656,.627,.732,.610)
    mv5 = s(.042,.457,.588,.508,.544,.570,.523)
    compare(4,.185,[ivs],[lv])
    compare(4,.150,[ivs],[rv])
    compare(4,.181,[post],[lv])
    compare(4,.127,[s(.035,.540,.410,.637,.378,.743,.359),
                    s(.034,.565,.525,.652,.497,.751,.468)],[root])
    compare(4,.130,[s(.037,.562,.533,.646,.505,.735,.482),
                    s(.042,.574,.721,.656,.718,.733,.694)],[la])
    compare(4,.121,[mv5],[lv,la],1.25)
    compare(4,.106,[ivs,post],[s(.041,.210,.575,.316,.556)])

    compare(5,.72,[lw,rw],[lv2])
    compare(5,.28,[mv2],[lv2,la2],.95)
    mid = s(.044,.386,.523,.481,.519,.563,.510)
    roof = s(.037,.349,.412,.441,.393,.534,.401,.597,.412)
    compare(6,.68,[roof,s(.042,.336,.619,.432,.649,.527,.643,.599,.613)],[mid])
    compare(6,.32,[roof],[s(.045,.368,.317,.463,.295,.544,.317)])

    # Orientation spectrum of extended walls and dark lanes.
    hlong,vlong = alloc(2)
    for dst,baseang in ((hlong,0.),(vlong,math.pi/2)):
        kernels = []
        for cy in np.linspace(.315,.700,7):
            span = .105+.13*(cy-.315)/.385
            for cx in np.linspace(.5-span,.5+span,5):
                for rot in (-.48,-.23,0.,.23,.48):
                    co,si = math.cos(baseang+rot),math.sin(baseang+rot)
                    dx,dy = x-cx,y-cy
                    along,across = dx*co+dy*si,-dx*si+dy*co
                    env = np.exp(-.5*(along/.126)**2)

                    def band(offset):
                        g = env*np.exp(-.5*((across-offset)/.032)**2)
                        return g/g.sum()

                    kernels.append(band(0)-.5*(band(.093)+band(-.093)))
        K = np.asarray(kernels)
        n = len(K)
        for sign in (-1,1):
            sl = slice(count[8],count[8]+n)
            count[8] += n
            assert count[8]<=1536
            w["blocks.8.fc1.weight"][sl,im[0]:im[-1]+1] = sign*65*K
            w["blocks.8.fc1.bias"][sl] = -65*.043
            w["blocks.8.fc2.weight"][dst,sl] = 1/(65*n)

    # Sum-versus-difference of centered AV signals measures bilateral
    # co-motion before temporal averaging removes their phase information.
    instant = lag[:5]

    def wave(dst,kernel,weight):
        k = 140.
        ii,U,B = pose_rows(9,k,0.)
        U[np.ix_(ii,dyn)] = k*coarse(kernel)
        B[dst,ii] = 2*weight/k

    def contrast(a,b):
        return mass(a)-mass(b)

    wave(instant[0],contrast([mv2],[lv2,la2]),.60)
    wave(instant[1],contrast([ao3,curtain],[ot]),.68)
    ml = contrast([mv4],[vl,al])
    mr = contrast([tv],[vr,ar])
    wave(instant[2],(ml+mr)*.5,1.15)
    wave(instant[2],(ml-mr)*.5,-.58)
    wave(instant[3],contrast([leaflet],[ai,bi]),.82)
    wave(instant[4],contrast([mv5],[lv,la]),.60)
    W,b,P = att(10,"temporal")
    for j,src in enumerate(instant):
        W[2*D+j,src] = 1
        P[scores[j],j] = 1

    def penalize(cat,kernel,gain,knee):
        for sign in (-1,1):
            k = 57.
            ii,U,B = pose_rows(10,k,-knee)
            U[ii,im[0]:im[-1]+1] = k*sign*kernel
            B[scores[cat],ii] = -gain/k

    penalize(2,contrast([vl],[vr]),.185,.035)
    penalize(3,contrast([sw1,sw2],[li,ri])-contrast([sw3,sw4],[ai,bi]),
             .145,.043)
    penalize(0,contrast([lw],[lv2])-contrast([rw],[lv2]),.105,.053)

    ridge = lag[6]

    def region(cx,cy,sx,sy,slope=0.):
        g = np.exp(-.5*(((x-cx-slope*(y-cy))/sx)**2+((y-cy)/sy)**2))
        return g/g.sum()

    def profile(cx,cy,dist,slope):
        return (region(cx,cy,.055,.084,slope)
                -.5*region(cx-dist,cy,.053,.084,slope)
                -.5*region(cx+dist,cy,.053,.084,slope))

    prof = (.55*profile(.495,.448,.115,-.09)
            +.25*profile(.480,.705,.116,.03)
            +.20*profile(.498,.350,.084,-.12))
    linear(10,ridge,dict(zip(im,prof)))

    fam = dc[3:5]
    W,b,P = att(10,"spatial")
    for j,src in enumerate(scores[5:]):
        o = j*H
        b[o] = 8
        W[D+o,src],W[D+o,prior] = 77,.40
        W[2*D+o,src] = P[fam[j],o] = 1

    best = [dc[5],dc[6],dc[7],dc[8],lag[8]]
    W,b,P = att(11,"spatial")
    for j,src in enumerate(scores[:5]):
        o = j*H
        b[o] = 8
        W[D+o,src] = 79
        W[D+o,prior] = 1.28 if j==2 else .55
        W[2*D+o,src] = P[best[j],o] = 1

    for j in range(5):
        head[j,best[j]] = 10.
        sign = .8 if j<3 else -1.2
        head[j,fam[0]] = 2.75*sign
        head[j,fam[1]] = -2.75*sign
        head[j,global_angle] = 3.4*sign
        head[j,basal_m] = 2.15*sign
        head[j,upper_m] = -2.15*sign

    tilt = np.array([-4.1,-3.8,-4.5,-.55,12.95],np.float32)
    head[:,hlong] += tilt
    head[:,vlong] -= tilt
    head[:,ridge] = [-1.40,-.48,2.16,-.18,-.10]
    head -= head.mean(axis=0,keepdims=True)
    hb[:] = [-.142,.079,.048,.031,-.016]
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.317 (chance 0.200), accuracy 0.317
class            recall    clips you assigned to it
A2C               0.217                          39
A3C               0.067                           9
A4C               0.767                         182
PSAX Mitral       0.233                          46
PLAX Standard     0.300                          24
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        13             3            37             6             1
A3C                        14             4            38             3             1
A4C                         8             2            46             4             0
PSAX Mitral                 2             0            40            14             4
PLAX Standard               2             0            21            19            18
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # The comparison cap and cavity coordinate use ASCII literals .16 and .50.
    # Score static anatomy and cardiac-cycle motion separately: a bright
    # septum alone is insufficient evidence for two dark ventricular lumens.
    D, H, N = 384, 64, 196
    w = {}

    def zero(key, *shape):
        w[key] = np.zeros(shape, np.float32)
        return w[key]

    ps = zero("pos_spatial", N, D)
    pt = zero("pos_temporal", 16, D)
    pe = zero("patch_embed.weight", D, 256)
    zero("patch_embed.bias", D)
    for l in range(12):
        p = f"blocks.{l}."
        for a in ("attn_temporal.", "attn_spatial."):
            zero(p+a+"qkv.weight", 3*D, D)
            zero(p+a+"qkv.bias", 3*D)
            zero(p+a+"proj.weight", D, D)
            zero(p+a+"proj.bias", D)
        zero(p+"fc1.weight", 1536, D)
        zero(p+"fc1.bias", 1536)
        zero(p+"fc2.weight", D, 1536)
        zero(p+"fc2.bias", D)
    head = zero("heads.views.weight", 5, D)
    hb = zero("heads.views.bias", 5)
    cursor = 0

    def alloc(n):
        nonlocal cursor
        j = cursor
        cursor += n
        assert cursor <= D
        return list(range(j, cursor))

    def att(l, axis):
        p = f"blocks.{l}.attn_{axis}."
        return w[p+"qkv.weight"], w[p+"qkv.bias"], w[p+"proj.weight"]

    count = [0]*12

    def unit(l, dst, weights, bias, gain, k):
        i = count[l]
        count[l] += 1
        assert count[l] <= 1536
        p = f"blocks.{l}."
        for j, val in weights.items():
            w[p+"fc1.weight"][i,j] = k*val
        w[p+"fc1.bias"][i] = k*bias
        w[p+"fc2.weight"][dst,i] = gain/k

    def linear(l, dst, weights, gain=1., absolute=False, k=65.):
        unit(l, dst, weights, 0., gain, k)
        unit(l, dst, {j:-v for j,v in weights.items()}, 0.,
             gain if absolute else -gain, k)

    rr, cc, tt = alloc(14), alloc(14), alloc(16)
    xx, yy, sq, window, distal = alloc(5)
    idx = np.arange(N)
    r, c = idx//14, idx%14
    x, y = (c+.5)/14, (r+.5)/14
    gx, gy = c-6.5, r-6.5
    ps[idx,np.asarray(rr)[r]] = 1
    ps[idx,np.asarray(cc)[c]] = 1
    ps[:,xx], ps[:,yy], ps[:,sq] = gx, gy, gx*gx+gy*gy
    ps[:,window] = -.5*(((x-.50)/(.060+.185*y))**2+((y-.46)/.172)**2)
    ps[:,distal] = -.5*(((x-.50)/.184)**2+((y-.715)/.112)**2)
    pt[np.arange(16),tt] = 1

    u,v = np.meshgrid((np.arange(16)-7.5)/8, (np.arange(16)-7.5)/8)

    def filt(f, dc=False):
        j = alloc(1)[0]
        if dc:
            f = f/f.sum()
        else:
            f = f-f.mean()
            f = f/max(np.maximum(f,0).sum(), 1.e-10)
        pe[j] = f.ravel()
        return j

    mu = filt(np.ones_like(u), True)
    quads = [filt(((sx*u>0)&(sy*v>0)).astype(float), True)
             for sy in (-1,1) for sx in (-1,1)]
    groups = []
    for dx,dy in ((1,0),(0,1),(.7071,.7071),(.7071,-.7071)):
        n,t = dx*u+dy*v, -dy*u+dx*v
        gs = [filt(n*np.exp(-2*n*n-.9*t*t))]
        for d in (-.38,0,.38):
            gs.append(filt(np.exp(-((n-d)/.27)**2-.8*t*t)
                           -.46*np.exp(-((n-d)/.63)**2-.8*t*t)))
        groups.append(gs)
    curved = [filt(np.exp(-4*(u*u+v*v)))]
    for cx,cy in ((-.7,0),(.7,0),(0,-.7),(0,.7)):
        radius = np.sqrt((u-cx)**2+(v-cy)**2)
        curved.append(filt(np.exp(-((radius-.81)/.22)**2)))
    speckle = [filt(np.cos(2*math.pi*q)*np.exp(-.6*(u*u+v*v)))
               for q in (u,v,u-v,u+v)]

    track = [mu]+quads+[g[0] for g in groups]
    dc, lag = alloc(len(track)), alloc(len(track))
    hi,lo = alloc(2)
    W,b,P = att(0,"temporal")
    for h,ds in enumerate((dc,lag)):
        for j,(src,dst) in enumerate(zip(track,ds)):
            o = h*H+j
            W[2*D+o,src] = P[dst,o] = 1
    for t in range(16):
        W[H+max(t-1,0),tt[t]] = 8
        W[D+H+t,tt[t]] = 17
    for h,dst,sign in ((2,hi,1),(3,lo,-1)):
        o = h*H
        b[o] = 8
        W[D+o,mu] = sign*32
        W[2*D+o,mu] = P[dst,o] = 1

    tissue,movement = alloc(2)
    orient = alloc(4)
    linear(0,tissue,{mu:1},.50)
    for j in quads:
        unit(0,tissue,{j:1},-.06,.19/(4*.26),50)
        unit(0,tissue,{j:1},-.32,-.19/(4*.26),50)
    for gs,dst in zip(groups,orient):
        for j in gs:
            linear(0,dst,{j:1},1/len(gs),True)
    for gs,strength in ((curved,.105),(speckle,.13)):
        for j in gs:
            linear(0,tissue,{j:1},strength/len(gs),True)
    for j,d,prev in zip(track,dc,lag):
        amp = .29 if j==mu else (.105 if j in quads else .042)
        linear(0,movement,{j:1,d:-1},amp,True,90)
        linear(0,movement,{j:1,prev:-1},.56*amp,True,90)
    linear(0,movement,{hi:1,lo:-1},.30)

    F,M,*O = alloc(6)
    W,b,P = att(1,"temporal")
    for j,(src,dst) in enumerate(zip([tissue,movement]+orient,[F,M]+O)):
        W[2*D+j,src] = P[dst,j] = 1

    back,local,left,right,up,down = alloc(6)
    W,b,P = att(1,"spatial")
    for h,(dx,dy,k,dst) in enumerate(((0,0,2.45,back),(0,0,1.05,local),
                                       (-1.35,0,.65,left),(1.35,0,.65,right),
                                       (0,-1.35,.65,up),(0,1.35,.65,down))):
        o = h*H
        W[o,xx] = W[o+1,yy] = 8/(k*k)
        b[o],b[o+1],b[o+2] = 8*dx/(k*k),8*dy/(k*k),8
        W[D+o,xx] = W[D+o+1,yy] = 1
        W[D+o+2,sq] = -.5/(k*k)
        W[2*D+o,F] = P[dst,o] = 1

    structure,angle = alloc(2)
    linear(1,structure,{F:.92,local:.08,back:-.32})
    unit(1,structure,{local:-1},.063,1.25,100)
    unit(1,structure,{back:-1},.048,.65,100)
    for nb,sgn in ((left,1),(right,1),(up,-1),(down,-1)):
        linear(1,angle,{F:1,nb:-1},.40*sgn,True)
    linear(1,angle,{left:1,right:-1},.18,True)
    linear(1,angle,{up:1,down:-1},-.18,True)
    linear(1,angle,{O[0]:.14,O[1]:-.12})

    # Preserve a time-resolved regional signal for the co-motion tests.
    dyn = tt + list(range(mu,speckle[-1]+1)) + dc[:3]
    assert len(dyn) == 49
    for j in dyn+dc[3:]+lag:
        linear(1,j,{j:1},-1.)

    global_angle,upper_m,basal_m = alloc(3)
    W,b,P = att(2,"spatial")
    for h,(src,win,dst) in enumerate(((angle,window,global_angle),
                                       (M,window,upper_m),(M,distal,basal_m))):
        o = h*H
        b[o] = 8
        W[D+o,win] = W[2*D+o,src] = P[dst,o] = 1

    im,mot = alloc(196),alloc(49)
    eps = 1/1024
    for i in range(196):
        unit(2,im[i],{structure:1,rr[i//14]:3,cc[i%14]:3},-5.25,eps,20)
    for i in range(49):
        row,col = divmod(i,7)
        gate = {rr[2*row]:3,rr[2*row+1]:3,cc[2*col]:3,cc[2*col+1]:3}
        unit(2,mot[i],{**gate,M:1},-5.25,eps,20)
        unit(2,dyn[i],{**gate,tissue:1,F:-1},-5.05,eps,24)
    W,b,P = att(3,"spatial")
    for j,src in enumerate(im+mot+dyn):
        W[2*D+j,src] = 1
        P[src,j] = (196 if j<196 else 49)/eps
    w["blocks.3.attn_spatial.proj.bias"][dyn] = -.95
    w["blocks.3.attn_spatial.proj.bias"][im+mot] = -.75

    prior = alloc(1)[0]
    X,Y = [],[]
    for i in range(98):
        def phase(z):
            return 2*((i*z)%1)-1

        if i<9:
            dx,dy = ((i%3)-1)*.071,((i//3)-1)*.076
            sx=sy=1.
            th=0.
        else:
            dx,dy = .127*phase(.618034),.139*phase(.414214)
            sx,sy = 1.055+.275*phase(.754878),1.015+.235*phase(.569840)
            th = .37*phase(.328173)
        co,si = math.cos(th),math.sin(th)
        for flip in (1,-1):
            px,py = x-.5-dx,y-.52-dy
            X.append(.5+flip*(co*px+si*py)/sx)
            Y.append(.52+(-si*px+co*py)/sy)
            j = len(X)-1
            ps[j,prior] = (-.45*(dx/.13)**2-.27*(dy/.14)**2
                           -.16*(th/.37)**2+(.28 if flip==1 else -.28))
    X,Y = np.array(X),np.array(Y)

    def s(width,*xy):
        return width,tuple(zip(xy[::2],xy[1::2]))

    cache = {}

    def field(st):
        if st not in cache:
            width,pts = st
            d = np.full_like(X, 1.e3)
            for (ax,ay),(bx,by) in zip(pts,pts[1:]):
                vx,vy = bx-ax,by-ay
                t = np.clip(((X-ax)*vx+(Y-ay)*vy)/(vx*vx+vy*vy+1.e-12),0,1)
                d = np.minimum(d,(X-ax-t*vx)**2+(Y-ay-t*vy)**2)
            a = np.exp((d.min(axis=1,keepdims=True)-d)*(.5/width**2))
            cache[st] = (a/a.sum(axis=1,keepdims=True)).astype(np.float32)
        return cache[st]

    def mass(strokes):
        return sum(field(st) for st in strokes)/len(strokes)

    def coarse(d):
        return d.reshape(N,7,2,7,2).sum(axis=(2,4)).reshape(N,49)

    scores = alloc(7)
    ids_r,ids_c = np.asarray(rr)[r],np.asarray(cc)[c]

    def pose_rows(l,k,shift):
        ii = count[l]+idx
        count[l] += N
        assert count[l]<=1536
        p = f"blocks.{l}."
        U = w[p+"fc1.weight"]
        U[ii,ids_r] = U[ii,ids_c] = 3*k
        w[p+"fc1.bias"][ii] = k*(shift-6)
        return ii,U,w[p+"fc2.weight"]

    def compare(cat,strength,bright,blood,mg=0.,cap=.16):
        l = 3+cat if cat<5 else 8
        k = 55.
        ii,U,B = pose_rows(l,k,cap)
        d = mass(bright)-mass(blood)
        U[ii,im[0]:im[-1]+1] = -k*d
        if mg:
            U[ii,mot[0]:mot[-1]+1] = -k*mg*coarse(d)
        B[scores[cat],ii] = -strength/k
        w[f"blocks.{l}.fc2.bias"][scores[cat]] += strength*cap

    # A2C: single longitudinal cavity with myocardial shoulders on both sides.
    lv2 = s(.045,.501,.299,.501,.431,.507,.555)
    la2 = s(.051,.502,.700,.510,.804)
    mv2 = s(.045,.398,.598,.493,.637,.605,.605)
    lw = s(.036,.487,.220,.423,.328,.379,.474,.388,.594)
    rw = s(.036,.512,.220,.580,.331,.626,.474,.612,.595)
    compare(0,.16,[lw],[lv2])
    compare(0,.16,[rw],[lv2])
    compare(0,.15,[s(.049,.365,.393,.322,.549)],[lv2])
    compare(0,.15,[s(.049,.635,.393,.678,.549)],[lv2])
    compare(0,.16,[mv2],[la2,lv2],1.10)
    compare(0,.14,[s(.042,.382,.650,.375,.740,.404,.815),
                   s(.042,.615,.650,.634,.742,.613,.814)],[la2])
    compare(0,.08,[s(.035,.437,.309,.481,.221,.514,.214,.566,.303)],
            [s(.033,.50,.288,.50,.368)])

    # A3C: LVOT and LA on opposite sides of the aorto-mitral curtain.
    lv3 = s(.046,.498,.301,.484,.431,.461,.552)
    la3 = s(.051,.442,.697,.451,.797)
    ot = s(.033,.551,.508,.595,.594,.649,.682)
    aw = s(.036,.499,.213,.552,.308,.583,.417,.623,.520,.685,.632)
    curtain = s(.033,.524,.568,.557,.638,.607,.719)
    mv3 = s(.044,.374,.592,.446,.627,.529,.581)
    ao3 = s(.035,.617,.506,.663,.587,.709,.660)
    compare(1,.168,[s(.038,.490,.211,.421,.329,.376,.478,.370,.590)],[lv3])
    compare(1,.152,[aw],[lv3,ot])
    compare(1,.165,[curtain],[ot,la3])
    compare(1,.132,[ao3],[ot],.45)
    compare(1,.168,[mv3],[lv3,la3],1.12)
    compare(1,.122,[s(.034,.544,.308,.578,.400,.599,.465)],
            [s(.044,.611,.355,.655,.448),lv3])
    compare(1,.093,[s(.040,.370,.650,.357,.737,.387,.803),curtain],[la3])

    # A4C: score the septum, exterior walls and AV junctions independently.
    vl = s(.044,.538,.292,.568,.423,.589,.558)
    vr = s(.043,.442,.367,.409,.466,.373,.550)
    al = s(.052,.590,.699,.605,.802)
    ar = s(.050,.371,.680,.351,.783)
    sept = s(.032,.502,.247,.495,.372,.484,.496,.475,.606)
    isep = s(.036,.475,.622,.480,.715,.484,.811)
    tv = s(.044,.285,.584,.373,.610,.470,.578)
    mv4 = s(.046,.482,.622,.587,.648,.681,.608)
    compare(2,.16,[sept],[vr])
    compare(2,.15,[sept],[vl])
    compare(2,.16,[s(.038,.512,.207,.594,.291,.656,.444,.687,.597)],[vl])
    compare(2,.145,[s(.041,.464,.302,.377,.376,.307,.478,.280,.577)],[vr])
    compare(2,.15,[isep],[ar,al])
    compare(2,.123,[tv],[ar,vr],1.14)
    compare(2,.112,[mv4],[al,vl],1.10)

    def arc(a,b):
        pts = []
        for q in np.linspace(a,b,8):
            pts += [.5+.184*math.cos(q),.533+.164*math.sin(q)]
        return s(.037,*pts)

    li = s(.037,.398,.499,.400,.562)
    ri = s(.037,.603,.498,.601,.562)
    ai = s(.038,.454,.444,.543,.444)
    bi = s(.038,.455,.620,.541,.619)
    leaflet = s(.042,.419,.537,.491,.512,.572,.539)
    sw1,sw2 = arc(2.39,3.91),arc(-.76,.76)
    sw3,sw4 = arc(3.87,5.55),arc(.71,2.43)
    compare(3,.167,[sw1],[li])
    compare(3,.167,[sw2],[ri])
    compare(3,.150,[sw3],[ai])
    compare(3,.150,[sw4],[bi])
    compare(3,.13,[arc(3.52,5.04)],[s(.045,.397,.325,.486,.298),ai])
    compare(3,.135,[leaflet],[ai,bi],1.45)
    compare(3,.101,[arc(.30,1.13),arc(2.02,2.84),
                    arc(3.44,4.27),arc(5.16,5.99)],[li,ri,ai,bi])

    lv = s(.047,.248,.572,.371,.541,.485,.507)
    rv = s(.047,.337,.347,.438,.333,.518,.341)
    ivs = s(.036,.245,.469,.364,.436,.473,.417,.565,.390)
    post = s(.039,.235,.672,.355,.661,.463,.632,.539,.591)
    root = s(.035,.567,.464,.655,.431,.747,.415)
    la = s(.052,.586,.620,.656,.627,.732,.610)
    mv5 = s(.042,.457,.588,.508,.544,.570,.523)
    compare(4,.185,[ivs],[lv])
    compare(4,.150,[ivs],[rv])
    compare(4,.181,[post],[lv])
    compare(4,.127,[s(.035,.540,.410,.637,.378,.743,.359),
                    s(.034,.565,.525,.652,.497,.751,.468)],[root])
    compare(4,.130,[s(.037,.562,.533,.646,.505,.735,.482),
                    s(.042,.574,.721,.656,.718,.733,.694)],[la])
    compare(4,.121,[mv5],[lv,la],1.25)
    compare(4,.106,[ivs,post],[s(.041,.210,.575,.316,.556)])

    compare(5,.72,[lw,rw],[lv2])
    compare(5,.28,[mv2],[lv2,la2],.95)
    mid = s(.044,.386,.523,.481,.519,.563,.510)
    roof = s(.037,.349,.412,.441,.393,.534,.401,.597,.412)
    compare(6,.68,[roof,s(.042,.336,.619,.432,.649,.527,.643,.599,.613)],[mid])
    compare(6,.32,[roof],[s(.045,.368,.317,.463,.295,.544,.317)])

    # Orientation spectrum of extended walls and dark lanes.
    hlong,vlong = alloc(2)
    for dst,baseang in ((hlong,0.),(vlong,math.pi/2)):
        kernels = []
        for cy in np.linspace(.315,.700,7):
            span = .105+.13*(cy-.315)/.385
            for cx in np.linspace(.5-span,.5+span,5):
                for rot in (-.48,-.23,0.,.23,.48):
                    co,si = math.cos(baseang+rot),math.sin(baseang+rot)
                    dx,dy = x-cx,y-cy
                    along,across = dx*co+dy*si,-dx*si+dy*co
                    env = np.exp(-.5*(along/.126)**2)

                    def band(offset):
                        g = env*np.exp(-.5*((across-offset)/.032)**2)
                        return g/g.sum()

                    kernels.append(band(0)-.5*(band(.093)+band(-.093)))
        K = np.asarray(kernels)
        n = len(K)
        for sign in (-1,1):
            sl = slice(count[8],count[8]+n)
            count[8] += n
            assert count[8]<=1536
            w["blocks.8.fc1.weight"][sl,im[0]:im[-1]+1] = sign*65*K
            w["blocks.8.fc1.bias"][sl] = -65*.043
            w["blocks.8.fc2.weight"][dst,sl] = 1/(65*n)

    # Sum-versus-difference of centered AV signals measures bilateral
    # co-motion before temporal averaging removes their phase information.
    instant = lag[:5]

    def wave(dst,kernel,weight):
        k = 140.
        ii,U,B = pose_rows(9,k,0.)
        U[np.ix_(ii,dyn)] = k*coarse(kernel)
        B[dst,ii] = 2*weight/k

    def contrast(a,b):
        return mass(a)-mass(b)

    wave(instant[0],contrast([mv2],[lv2,la2]),.60)
    wave(instant[1],contrast([ao3,curtain],[ot]),.68)
    ml = contrast([mv4],[vl,al])
    mr = contrast([tv],[vr,ar])
    wave(instant[2],(ml+mr)*.5,1.15)
    wave(instant[2],(ml-mr)*.5,-.58)
    wave(instant[3],contrast([leaflet],[ai,bi]),.82)
    wave(instant[4],contrast([mv5],[lv,la]),.60)
    W,b,P = att(10,"temporal")
    for j,src in enumerate(instant):
        W[2*D+j,src] = 1
        P[scores[j],j] = 1

    def penalize(cat,kernel,gain,knee):
        for sign in (-1,1):
            k = 57.
            ii,U,B = pose_rows(10,k,-knee)
            U[ii,im[0]:im[-1]+1] = k*sign*kernel
            B[scores[cat],ii] = -gain/k

    penalize(2,contrast([vl],[vr]),.185,.035)
    penalize(3,contrast([sw1,sw2],[li,ri])-contrast([sw3,sw4],[ai,bi]),
             .145,.043)
    penalize(0,contrast([lw],[lv2])-contrast([rw],[lv2]),.105,.053)

    ridge = lag[6]

    def region(cx,cy,sx,sy,slope=0.):
        g = np.exp(-.5*(((x-cx-slope*(y-cy))/sx)**2+((y-cy)/sy)**2))
        return g/g.sum()

    def profile(cx,cy,dist,slope):
        return (region(cx,cy,.055,.084,slope)
                -.5*region(cx-dist,cy,.053,.084,slope)
                -.5*region(cx+dist,cy,.053,.084,slope))

    prof = (.55*profile(.495,.448,.115,-.09)
            +.25*profile(.480,.705,.116,.03)
            +.20*profile(.498,.350,.084,-.12))
    linear(10,ridge,dict(zip(im,prof)))

    fam = dc[3:5]
    W,b,P = att(10,"spatial")
    for j,src in enumerate(scores[5:]):
        o = j*H
        b[o] = 8
        W[D+o,src],W[D+o,prior] = 77,.40
        W[2*D+o,src] = P[fam[j],o] = 1

    best = [dc[5],dc[6],dc[7],dc[8],lag[8]]
    W,b,P = att(11,"spatial")
    for j,src in enumerate(scores[:5]):
        o = j*H
        b[o] = 8
        W[D+o,src] = 79
        W[D+o,prior] = 1.28 if j==2 else .55
        W[2*D+o,src] = P[best[j],o] = 1

    for j in range(5):
        head[j,best[j]] = 10.
        sign = .8 if j<3 else -1.2
        head[j,fam[0]] = 2.75*sign
        head[j,fam[1]] = -2.75*sign
        head[j,global_angle] = 3.4*sign
        head[j,basal_m] = 2.15*sign
        head[j,upper_m] = -2.15*sign

    tilt = np.array([-4.1,-3.8,-4.5,-.55,12.95],np.float32)
    head[:,hlong] += tilt
    head[:,vlong] -= tilt
    head[:,ridge] = [-1.40,-.48,2.16,-.18,-.10]
    head -= head.mean(axis=0,keepdims=True)
    hb[:] = [-.142,.079,.048,.031,-.016]
    return w
```

</details>

## Round 5

<details><summary>Prompt</summary>

Results of round 4 (you have 1 more revision(s) after this one).

We ran the network from your last reply on 300 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `views`: balanced accuracy 0.317 (chance 0.200), accuracy 0.317
class            recall    clips you assigned to it
A2C               0.217                          39
A3C               0.067                           9
A4C               0.767                         182
PSAX Mitral       0.233                          46
PLAX Standard     0.300                          24
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                        13             3            37             6             1
A3C                        14             4            38             3             1
A4C                         8             2            46             4             0
PSAX Mitral                 2             0            40            14             4
PLAX Standard               2             0            21            19            18

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # Two changes to the decision rule:
    # 1. Normalize anatomical templates by their spatial energy. A template
    #    that samples the same LV seven times is not seven independent tests.
    # 2. Decide apical vs parasternal separately from subtyping. A strong
    #    septum response alone should not turn a short-axis clip into A4C.
    D, H, N = 384, 64, 196
    w = {}

    def zero(key, *shape):
        w[key] = np.zeros(shape, np.float32)
        return w[key]

    ps = zero("pos_spatial", N, D)
    pt = zero("pos_temporal", 16, D)
    pe = zero("patch_embed.weight", D, 256)
    zero("patch_embed.bias", D)
    for l in range(12):
        p = f"blocks.{l}."
        for a in ("attn_temporal.", "attn_spatial."):
            zero(p+a+"qkv.weight", 3*D, D)
            zero(p+a+"qkv.bias", 3*D)
            zero(p+a+"proj.weight", D, D)
            zero(p+a+"proj.bias", D)
        zero(p+"fc1.weight", 1536, D)
        zero(p+"fc1.bias", 1536)
        zero(p+"fc2.weight", D, 1536)
        zero(p+"fc2.bias", D)
    head = zero("heads.views.weight", 5, D)
    hb = zero("heads.views.bias", 5)

    cursor = 0

    def alloc(n):
        nonlocal cursor
        j = cursor
        cursor += n
        assert cursor <= D
        return list(range(j, cursor))

    def att(l, axis):
        p = f"blocks.{l}.attn_{axis}."
        return w[p+"qkv.weight"], w[p+"qkv.bias"], w[p+"proj.weight"]

    count = [0]*12

    def unit(l, dst, weights, bias, gain, k):
        i = count[l]
        count[l] += 1
        assert count[l] <= 1536
        p = f"blocks.{l}."
        for j,val in weights.items():
            w[p+"fc1.weight"][i,j] = k*val
        w[p+"fc1.bias"][i] = k*bias
        w[p+"fc2.weight"][dst,i] = gain/k

    def linear(l, dst, weights, gain=1., absolute=False, k=65.):
        unit(l,dst,weights,0.,gain,k)
        unit(l,dst,{j:-v for j,v in weights.items()},0.,
             gain if absolute else -gain,k)

    rr,cc,tt = alloc(14),alloc(14),alloc(16)
    xx,yy,sq,window,distal = alloc(5)
    ids = np.arange(N)
    r,c = ids//14,ids%14
    x,y = (c+.5)/14,(r+.5)/14
    gx,gy = c-6.5,r-6.5
    ps[ids,np.asarray(rr)[r]] = 1
    ps[ids,np.asarray(cc)[c]] = 1
    ps[:,xx],ps[:,yy],ps[:,sq] = gx,gy,gx*gx+gy*gy
    ps[:,window] = -.5*(((x-.5)/(.056+.19*y))**2+((y-.45)/.177)**2)
    ps[:,distal] = -.5*(((x-.5)/.178)**2+((y-.72)/.115)**2)
    pt[np.arange(16),tt] = 1

    u,v = np.meshgrid((np.arange(16)-7.5)/8,(np.arange(16)-7.5)/8)

    def filt(f, dc=False):
        j = alloc(1)[0]
        if dc:
            f = f/f.sum()
        else:
            f = f-f.mean()
            f = f/max(np.maximum(f,0).sum(),1.e-10)
        pe[j] = f.ravel()
        return j

    mu = filt(np.ones_like(u),True)
    quads = [filt(((sx*u>0)&(sy*v>0)).astype(float),True)
             for sy in (-1,1) for sx in (-1,1)]
    groups = []
    for dx,dy in ((1,0),(0,1),(.7071,.7071),(.7071,-.7071)):
        n,t = dx*u+dy*v,-dy*u+dx*v
        g = [filt(n*np.exp(-2*n*n-.9*t*t))]
        for d in (-.38,0,.38):
            g.append(filt(np.exp(-((n-d)/.27)**2-.8*t*t)
                          -.46*np.exp(-((n-d)/.63)**2-.8*t*t)))
        groups.append(g)
    curved = [filt(np.exp(-4*(u*u+v*v)))]
    for cx,cy in ((-.7,0),(.7,0),(0,-.7),(0,.7)):
        radius = np.sqrt((u-cx)**2+(v-cy)**2)
        curved.append(filt(np.exp(-((radius-.81)/.22)**2)))
    tex = [filt(np.cos(2*math.pi*q)*np.exp(-.6*(u*u+v*v)))
           for q in (u,v,u-v,u+v)]

    track = [mu]+quads+[g[0] for g in groups]
    dc,lag = alloc(len(track)),alloc(len(track))
    hi,lo = alloc(2)
    W,b,P = att(0,"temporal")
    for h,ds in enumerate((dc,lag)):
        for j,(src,dst) in enumerate(zip(track,ds)):
            o = h*H+j
            W[2*D+o,src] = P[dst,o] = 1
    for t in range(16):
        W[H+max(t-1,0),tt[t]] = 8
        W[D+H+t,tt[t]] = 17
    for h,dst,sgn in ((2,hi,1),(3,lo,-1)):
        o = h*H
        b[o] = 8
        W[D+o,mu] = sgn*32
        W[2*D+o,mu] = P[dst,o] = 1

    # Blur the signed temporal deviation before rectifying it, to distinguish
    # a coherently moving boundary from independent speckle fluctuations.
    coherent = alloc(1)[0]
    W,b,P = att(0,"spatial")
    sig = .86
    W[0,xx] = W[1,yy] = 8/sig**2
    b[2] = 8
    W[D,xx] = W[D+1,yy] = 1
    W[D+2,sq] = -.5/sig**2
    W[2*D,mu],W[2*D,dc[0]],P[coherent,0] = 1,-1,1

    tissue,movement = alloc(2)
    ori = alloc(4)
    linear(0,tissue,{mu:1},.50)
    for j in quads:
        unit(0,tissue,{j:1},-.06,.19/(4*.26),50)
        unit(0,tissue,{j:1},-.32,-.19/(4*.26),50)
    for gs,dst in zip(groups,ori):
        for j in gs:
            linear(0,dst,{j:1},1/len(gs),True)
    for gs,gain in ((curved,.105),(tex,.13)):
        for j in gs:
            linear(0,tissue,{j:1},gain/len(gs),True)
    for j,d,pv in zip(track,dc,lag):
        gain = .23 if j==mu else (.085 if j in quads else .037)
        linear(0,movement,{j:1,d:-1},gain,True,90)
        linear(0,movement,{j:1,pv:-1},.48*gain,True,90)
    linear(0,movement,{hi:1,lo:-1},.24)
    linear(0,movement,{coherent:1},.55,True,130)

    F,M,*O = alloc(6)
    W,b,P = att(1,"temporal")
    for j,(src,dst) in enumerate(zip([tissue,movement]+ori,[F,M]+O)):
        W[2*D+j,src] = P[dst,j] = 1

    back,local,left,right,up,down = alloc(6)
    W,b,P = att(1,"spatial")
    for h,(dx,dy,k,dst) in enumerate(((0,0,2.45,back),(0,0,1.05,local),
                                       (-1.35,0,.65,left),(1.35,0,.65,right),
                                       (0,-1.35,.65,up),(0,1.35,.65,down))):
        o = h*H
        W[o,xx] = W[o+1,yy] = 8/k**2
        b[o],b[o+1],b[o+2] = 8*dx/k**2,8*dy/k**2,8
        W[D+o,xx] = W[D+o+1,yy] = 1
        W[D+o+2,sq] = -.5/k**2
        W[2*D+o,F] = P[dst,o] = 1

    structure,angle = alloc(2)
    linear(1,structure,{F:.92,local:.08,back:-.32})
    unit(1,structure,{local:-1},.064,1.35,100)
    unit(1,structure,{back:-1},.050,.66,100)
    for nb,sgn in ((left,1),(right,1),(up,-1),(down,-1)):
        linear(1,angle,{F:1,nb:-1},.40*sgn,True)
    linear(1,angle,{left:1,right:-1},.18,True)
    linear(1,angle,{up:1,down:-1},-.18,True)
    linear(1,angle,{O[0]:.14,O[1]:-.12})
    # Reuse dead temporal channels without leaving image-dependent offsets.
    for j in dc+lag:
        linear(1,j,{j:1},-1.)

    global_angle,upper_m,basal_m = alloc(3)
    W,b,P = att(2,"spatial")
    for h,(src,win,dst) in enumerate(((angle,window,global_angle),
                                       (M,window,upper_m),(M,distal,basal_m))):
        o = h*H
        b[o] = 8
        W[D+o,win] = W[2*D+o,src] = P[dst,o] = 1

    im,mot = alloc(196),alloc(49)
    eps = 1/1024
    for i in range(196):
        unit(2,im[i],{structure:1,rr[i//14]:3,cc[i%14]:3},-5.25,eps,20)
    for i in range(49):
        row,col = divmod(i,7)
        unit(2,mot[i],{M:1,rr[2*row]:3,rr[2*row+1]:3,
                       cc[2*col]:3,cc[2*col+1]:3},-5.25,eps,20)
    W,b,P = att(3,"spatial")
    for j,src in enumerate(im+mot):
        W[2*D+j,src] = 1
        P[src,j] = (196 if j<196 else 49)/eps
    w["blocks.3.attn_spatial.proj.bias"][im+mot] = -.75

    prior = alloc(1)[0]
    X,Y = [],[]
    for i in range(98):
        def phase(z):
            return 2*((i*z)%1)-1
        if i<9:
            dx,dy = ((i%3)-1)*.064,((i//3)-1)*.075
            sx=sy=1.
            th=0.
        else:
            dx,dy = .123*phase(.618034),.146*phase(.414214)
            sx,sy = 1.055+.275*phase(.754878),1.045+.25*phase(.569840)
            th = .37*phase(.328173)
        co,si = math.cos(th),math.sin(th)
        for flip in (1,-1):
            px,py = x-.5-dx,y-.52-dy
            X.append(.5+flip*(co*px+si*py)/sx)
            Y.append(.52+(-si*px+co*py)/sy)
            ps[len(X)-1,prior] = (-.70*(dx/.13)**2-.38*(dy/.145)**2
                                  -.19*(th/.37)**2+.17*flip)
    X,Y = np.array(X),np.array(Y)

    def s(width,*xy):
        return width,tuple(zip(xy[::2],xy[1::2]))

    cache = {}

    def field(st):
        if st not in cache:
            width,pts = st
            d = np.full_like(X,1.e3)
            for (ax,ay),(bx,by) in zip(pts,pts[1:]):
                vx,vy = bx-ax,by-ay
                t = np.clip(((X-ax)*vx+(Y-ay)*vy)/(vx*vx+vy*vy+1.e-12),0,1)
                d = np.minimum(d,(X-ax-t*vx)**2+(Y-ay-t*vy)**2)
            a = np.exp((d.min(axis=1,keepdims=True)-d)*(.5/width**2))
            cache[st] = (a/a.sum(axis=1,keepdims=True)).astype(np.float32)
        return cache[st]

    def mass(strokes):
        return sum(field(st) for st in strokes)/len(strokes)

    scores = alloc(7)
    kernel = np.zeros((7,N,N),np.float32)
    records = [[] for _ in scores]
    caps = np.zeros(7)
    rows,cols = np.asarray(rr)[r],np.asarray(cc)[c]

    def compare(cat,gain,wall,lumen,mg=0.,cap=.165):
        l = min(3+cat,8)
        ii = count[l]+ids
        count[l] += N
        assert count[l]<=1536
        p = f"blocks.{l}."
        U = w[p+"fc1.weight"]
        d = mass(wall)-mass(lumen)
        k = 55.
        U[ii,im[0]:im[-1]+1] = -k*d
        if mg:
            dm = d.reshape(N,7,2,7,2).sum(axis=(2,4)).reshape(N,49)
            U[ii,mot[0]:mot[-1]+1] = -k*mg*dm
        U[ii,rows] = U[ii,cols] = 3*k
        w[p+"fc1.bias"][ii] = k*(cap-6)
        records[cat].append((p,ii,-gain/k))
        caps[cat] += gain*cap
        kernel[cat] += gain*d

    # Apical landmarks. Compare opposing ventricular walls independently;
    # distinguish the LVOT from the second, longer RV/RA sequence.
    lv2 = s(.045,.497,.288,.500,.425,.504,.553)
    la2 = s(.051,.504,.701,.509,.805)
    mv2 = s(.045,.395,.597,.493,.637,.605,.605)
    lw = s(.036,.485,.210,.420,.323,.378,.473,.389,.594)
    rw = s(.036,.515,.210,.582,.328,.626,.473,.613,.596)
    compare(0,.17,[lw],[lv2])
    compare(0,.17,[rw],[lv2])
    compare(0,.122,[s(.051,.361,.389,.319,.545)],[lv2])
    compare(0,.122,[s(.051,.639,.389,.681,.545)],[lv2])
    compare(0,.175,[mv2],[lv2,la2],1.08)
    compare(0,.150,[s(.042,.381,.647,.374,.740,.401,.815),
                    s(.042,.615,.650,.634,.742,.614,.814)],[la2])
    compare(0,.091,[s(.035,.435,.306,.480,.217,.514,.210,.567,.301)],
            [s(.033,.50,.280,.50,.369)])

    lv3 = s(.046,.499,.295,.486,.424,.466,.553)
    la3 = s(.050,.445,.697,.452,.796)
    ot = s(.034,.546,.509,.591,.598,.644,.683)
    outer = s(.036,.501,.209,.556,.307,.584,.417,.624,.524,.685,.636)
    curtain = s(.033,.526,.570,.556,.638,.605,.716)
    ao3 = s(.034,.613,.494,.662,.583,.710,.665)
    mv3 = s(.044,.374,.595,.448,.625,.531,.582)
    compare(1,.17,[s(.038,.490,.207,.420,.327,.376,.474,.369,.588)],[lv3])
    compare(1,.15,[outer],[lv3])
    compare(1,.16,[curtain],[ot,la3])
    compare(1,.145,[ao3],[ot],.50)
    compare(1,.16,[mv3],[la3,lv3],1.12)
    compare(1,.12,[s(.034,.544,.307,.577,.398,.601,.464)],
            [s(.044,.609,.349,.654,.447),lv3])
    compare(1,.095,[s(.040,.369,.649,.358,.735,.388,.804),curtain],[la3])

    vl = s(.045,.539,.281,.566,.417,.587,.552)
    vr = s(.044,.445,.360,.412,.464,.372,.551)
    al = s(.052,.589,.697,.604,.808)
    ar = s(.051,.370,.684,.350,.789)
    sept = s(.033,.503,.239,.495,.365,.485,.493,.475,.604)
    isep = s(.038,.475,.627,.479,.718,.484,.815)
    tv = s(.045,.286,.583,.375,.611,.472,.579)
    mv4 = s(.045,.482,.623,.587,.647,.682,.607)
    compare(2,.160,[sept],[vr])
    compare(2,.150,[sept],[vl])
    compare(2,.152,[s(.039,.511,.200,.595,.289,.659,.445,.688,.599)],[vl])
    compare(2,.150,[s(.042,.461,.294,.377,.374,.306,.476,.278,.573)],[vr])
    compare(2,.162,[isep],[ar,al])
    compare(2,.118,[tv],[ar,vr],1.15)
    compare(2,.108,[mv4],[al,vl],1.11)

    def arc(a,b):
        pts = []
        for q in np.linspace(a,b,8):
            pts += [.50+.185*math.cos(q),.532+.165*math.sin(q)]
        return s(.038,*pts)

    li = s(.037,.397,.495,.398,.562)
    ri = s(.037,.602,.496,.602,.562)
    ai = s(.038,.452,.443,.542,.445)
    bi = s(.038,.455,.621,.544,.618)
    compare(3,.169,[arc(2.39,3.91)],[li])
    compare(3,.169,[arc(-.76,.76)],[ri])
    compare(3,.148,[arc(3.87,5.55)],[ai])
    compare(3,.148,[arc(.71,2.43)],[bi])
    compare(3,.128,[arc(3.52,5.04)],[s(.045,.396,.325,.486,.297),ai])
    compare(3,.135,[s(.042,.419,.537,.492,.512,.573,.540)],[ai,bi],1.5)
    compare(3,.103,[arc(.30,1.13),arc(2.02,2.84),
                    arc(3.44,4.27),arc(5.16,5.99)],[ai,bi,li,ri])

    lv = s(.047,.245,.573,.371,.541,.485,.507)
    rv = s(.047,.337,.347,.438,.333,.518,.341)
    ivs = s(.036,.242,.470,.364,.436,.473,.417,.565,.390)
    post = s(.039,.232,.672,.355,.661,.463,.632,.539,.591)
    root = s(.035,.566,.464,.655,.431,.749,.414)
    la = s(.052,.586,.620,.656,.627,.733,.610)
    compare(4,.185,[ivs],[lv])
    compare(4,.150,[ivs],[rv])
    compare(4,.181,[post],[lv])
    compare(4,.127,[s(.035,.540,.410,.637,.378,.743,.359),
                    s(.034,.565,.525,.652,.497,.751,.468)],[root])
    compare(4,.130,[s(.037,.562,.533,.646,.505,.735,.482),
                    s(.042,.574,.721,.656,.718,.733,.694)],[la])
    compare(4,.121,[s(.042,.457,.588,.508,.544,.570,.523)],[lv,la],1.25)
    compare(4,.106,[ivs,post],[s(.041,.210,.575,.316,.556)])

    compare(5,.70,[lw,rw],[lv2])
    compare(5,.30,[mv2],[lv2,la2],.95)
    mid = s(.044,.386,.522,.481,.519,.563,.510)
    roof = s(.037,.349,.412,.441,.393,.534,.401,.597,.412)
    compare(6,.68,[roof,s(.042,.336,.619,.432,.649,.527,.643,.599,.613)],[mid])
    compare(6,.32,[roof],[s(.045,.368,.317,.463,.295,.544,.317)])

    # Analytic RMS sensitivity of each signed mask under spatially correlated
    # texture. Only deterministic mask coefficients enter this calculation.
    g = kernel.reshape(7,N,14,14)
    for ax in (2,3):
        pad = [(0,0)]*4
        pad[ax] = (1,1)
        a = np.pad(g,pad)
        g = (.22*np.take(a,np.arange(14),axis=ax)
             +.56*np.take(a,np.arange(1,15),axis=ax)
             +.22*np.take(a,np.arange(2,16),axis=ax))
    norm = np.sqrt((g*g).sum(axis=(2,3))+.00001)
    for cat,rec in enumerate(records):
        if cat<5:
            ref = np.median(norm[:5])
            scale = np.clip((ref/norm[cat])**.62,.76,1.32)
        else:
            scale = np.clip((np.median(norm[cat])/norm[cat])**.40,.87,1.14)
        ps[:,scores[cat]] = caps[cat]*scale
        for p,ii,coeff in rec:
            w[p+"fc2.weight"][scores[cat],ii] = coeff*scale

    # A separate set of broad filters tests for long layers rather than
    # short ring segments. No pose is selected when accumulating these.
    hlong,vlong = dc[:2]
    for dst,baseang in ((hlong,0.),(vlong,math.pi/2)):
        kernels = []
        for cy in np.linspace(.315,.700,7):
            span = .105+.13*(cy-.315)/.385
            for cx in np.linspace(.5-span,.5+span,5):
                for rot in (-.48,-.23,0.,.23,.48):
                    co,si = math.cos(baseang+rot),math.sin(baseang+rot)
                    dx,dy = x-cx,y-cy
                    along,across = dx*co+dy*si,-dx*si+dy*co
                    env = np.exp(-.5*(along/.126)**2)

                    def band(offset):
                        a = env*np.exp(-.5*((across-offset)/.032)**2)
                        return a/a.sum()

                    kernels.append(band(0)-.5*(band(.093)+band(-.093)))
        K = np.asarray(kernels)
        n = len(K)
        for sign in (-1,1):
            sl = slice(count[8],count[8]+n)
            count[8] += n
            assert count[8]<=1536
            w["blocks.8.fc1.weight"][sl,im[0]:im[-1]+1] = sign*65*K
            w["blocks.8.fc1.bias"][sl] = -65*.043
            w["blocks.8.fc2.weight"][dst,sl] = 1/(65*n)

    best = lag[:7]
    for j,dst in enumerate(best):
        l,h = 9+j//6,j%6
        W,b,P = att(l,"spatial")
        o = h*H
        b[o] = 8
        W[D+o,scores[j]] = 79
        W[D+o,prior] = 1.20 if j==2 else .84
        W[2*D+o,scores[j]] = P[dst,o] = 1

    # Valve-plane motion breadth, using normalized region averages so that
    # an areally larger flank does not win merely by containing more pixels.
    breadth = dc[2]
    mx,my = np.meshgrid((np.arange(7)+.5)/7,(np.arange(7)+.5)/7)

    def blob(cx,cy,sx,sy):
        a = np.exp(-.5*(((mx-cx)/sx)**2+((my-cy)/sy)**2))
        return (a/a.sum()).ravel()

    bm = (.5*blob(.30,.63,.085,.108)+.5*blob(.70,.63,.085,.108)
          -blob(.50,.63,.106,.108))
    linear(9,breadth,dict(zip(mot,bm)))

    # A low-weight, fixed-center projection distinguishes a long single
    # central lumen from a dual-cavity profile. Limit it to the mid-LV,
    # not the entire centerline, where the beam itself can be bright.
    ridge = dc[3]

    def reg(cx,slope):
        a = np.exp(-.5*(((x-cx-slope*(y-.445))/.057)**2+((y-.445)/.093)**2))
        return a/a.sum()

    prof = reg(.493,-.075)-.5*(reg(.379,-.075)+reg(.607,-.075))
    linear(9,ridge,dict(zip(im,prof)))

    # Construct subtype logits in original logit units, then compute their
    # within-family maxima before applying family-level evidence.
    sub = np.zeros((5,D),np.float32)
    sb = np.array([-.072,.094,-.022,.012,-.012],np.float32)
    for j in range(5):
        sub[j,best[j]] = 10.
    sub[:3,breadth] = [-1.65,-.25,1.90]
    sub[:3,ridge] = [-.52,-.12,.64]
    sub[3,hlong],sub[3,vlong] = -5.9,5.9
    sub[4,hlong],sub[4,vlong] = 5.9,-5.9

    def sparse(a):
        return {int(j):float(a[j]) for j in np.flatnonzero(a)}

    m01,mp,ma = dc[4:7]
    # max(a,b) = b + positive_part(a-b), with a smooth GELU knee.
    def maximum(l,dst,a,ba,b,bb):
        linear(l,dst,sparse(b))
        w[f"blocks.{l}.fc2.bias"][dst] += bb
        unit(l,dst,sparse(a-b),ba-bb,1.,34.)

    maximum(10,m01,sub[0],sb[0],sub[1],sb[1])
    maximum(10,mp,sub[3],sb[3],sub[4],sb[4])
    tmp = np.zeros(D,np.float32)
    tmp[m01] = 1
    maximum(11,ma,tmp,0.,sub[2],sb[2])

    # Family margin: generic apex-to-base vs layered anatomy, coherent
    # motion depth, and orientation. Include average template evidence and
    # a small best-match contribution, rather than letting a single subtype
    # threshold set the operating point for its whole family.
    family = np.zeros(D,np.float32)
    family[best[5]],family[best[6]] = 5.55,-5.55
    family[best[:3]] = 3.9/3
    family[best[3:5]] = -3.9/2
    family[ma],family[mp] = .26,-.26
    family[global_angle] = 6.7
    family[hlong],family[vlong] = -8.25,8.25
    family[basal_m],family[upper_m] = 4.4,-4.4
    for j in range(5):
        sg = .5 if j<3 else -.5
        head[j] = sub[j]+sg*family
        head[j,ma if j<3 else mp] -= 1.
        hb[j] = sb[j]-.027*sg
    head -= head.mean(axis=0,keepdims=True)
    hb -= hb.mean()
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `views`: balanced accuracy 0.370 (chance 0.200), accuracy 0.370
class            recall    clips you assigned to it
A2C               0.133                          14
A3C               0.800                         166
A4C               0.117                          27
PSAX Mitral       0.200                          33
PLAX Standard     0.600                          60
Confusion matrix (rows: true class, columns: your prediction):
                          A2C           A3C           A4C   PSAX Mitral  PLAX Standar
A2C                         8            42             2             6             2
A3C                         3            48             2             4             3
A4C                         3            43             7             2             5
PSAX Mitral                 0            22            12            12            14
PLAX Standard               0            11             4             9            36
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import math
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # Two changes to the decision rule:
    # 1. Normalize anatomical templates by their spatial energy. A template
    #    that samples the same LV seven times is not seven independent tests.
    # 2. Decide apical vs parasternal separately from subtyping. A strong
    #    septum response alone should not turn a short-axis clip into A4C.
    D, H, N = 384, 64, 196
    w = {}

    def zero(key, *shape):
        w[key] = np.zeros(shape, np.float32)
        return w[key]

    ps = zero("pos_spatial", N, D)
    pt = zero("pos_temporal", 16, D)
    pe = zero("patch_embed.weight", D, 256)
    zero("patch_embed.bias", D)
    for l in range(12):
        p = f"blocks.{l}."
        for a in ("attn_temporal.", "attn_spatial."):
            zero(p+a+"qkv.weight", 3*D, D)
            zero(p+a+"qkv.bias", 3*D)
            zero(p+a+"proj.weight", D, D)
            zero(p+a+"proj.bias", D)
        zero(p+"fc1.weight", 1536, D)
        zero(p+"fc1.bias", 1536)
        zero(p+"fc2.weight", D, 1536)
        zero(p+"fc2.bias", D)
    head = zero("heads.views.weight", 5, D)
    hb = zero("heads.views.bias", 5)

    cursor = 0

    def alloc(n):
        nonlocal cursor
        j = cursor
        cursor += n
        assert cursor <= D
        return list(range(j, cursor))

    def att(l, axis):
        p = f"blocks.{l}.attn_{axis}."
        return w[p+"qkv.weight"], w[p+"qkv.bias"], w[p+"proj.weight"]

    count = [0]*12

    def unit(l, dst, weights, bias, gain, k):
        i = count[l]
        count[l] += 1
        assert count[l] <= 1536
        p = f"blocks.{l}."
        for j,val in weights.items():
            w[p+"fc1.weight"][i,j] = k*val
        w[p+"fc1.bias"][i] = k*bias
        w[p+"fc2.weight"][dst,i] = gain/k

    def linear(l, dst, weights, gain=1., absolute=False, k=65.):
        unit(l,dst,weights,0.,gain,k)
        unit(l,dst,{j:-v for j,v in weights.items()},0.,
             gain if absolute else -gain,k)

    rr,cc,tt = alloc(14),alloc(14),alloc(16)
    xx,yy,sq,window,distal = alloc(5)
    ids = np.arange(N)
    r,c = ids//14,ids%14
    x,y = (c+.5)/14,(r+.5)/14
    gx,gy = c-6.5,r-6.5
    ps[ids,np.asarray(rr)[r]] = 1
    ps[ids,np.asarray(cc)[c]] = 1
    ps[:,xx],ps[:,yy],ps[:,sq] = gx,gy,gx*gx+gy*gy
    ps[:,window] = -.5*(((x-.5)/(.056+.19*y))**2+((y-.45)/.177)**2)
    ps[:,distal] = -.5*(((x-.5)/.178)**2+((y-.72)/.115)**2)
    pt[np.arange(16),tt] = 1

    u,v = np.meshgrid((np.arange(16)-7.5)/8,(np.arange(16)-7.5)/8)

    def filt(f, dc=False):
        j = alloc(1)[0]
        if dc:
            f = f/f.sum()
        else:
            f = f-f.mean()
            f = f/max(np.maximum(f,0).sum(),1.e-10)
        pe[j] = f.ravel()
        return j

    mu = filt(np.ones_like(u),True)
    quads = [filt(((sx*u>0)&(sy*v>0)).astype(float),True)
             for sy in (-1,1) for sx in (-1,1)]
    groups = []
    for dx,dy in ((1,0),(0,1),(.7071,.7071),(.7071,-.7071)):
        n,t = dx*u+dy*v,-dy*u+dx*v
        g = [filt(n*np.exp(-2*n*n-.9*t*t))]
        for d in (-.38,0,.38):
            g.append(filt(np.exp(-((n-d)/.27)**2-.8*t*t)
                          -.46*np.exp(-((n-d)/.63)**2-.8*t*t)))
        groups.append(g)
    curved = [filt(np.exp(-4*(u*u+v*v)))]
    for cx,cy in ((-.7,0),(.7,0),(0,-.7),(0,.7)):
        radius = np.sqrt((u-cx)**2+(v-cy)**2)
        curved.append(filt(np.exp(-((radius-.81)/.22)**2)))
    tex = [filt(np.cos(2*math.pi*q)*np.exp(-.6*(u*u+v*v)))
           for q in (u,v,u-v,u+v)]

    track = [mu]+quads+[g[0] for g in groups]
    dc,lag = alloc(len(track)),alloc(len(track))
    hi,lo = alloc(2)
    W,b,P = att(0,"temporal")
    for h,ds in enumerate((dc,lag)):
        for j,(src,dst) in enumerate(zip(track,ds)):
            o = h*H+j
            W[2*D+o,src] = P[dst,o] = 1
    for t in range(16):
        W[H+max(t-1,0),tt[t]] = 8
        W[D+H+t,tt[t]] = 17
    for h,dst,sgn in ((2,hi,1),(3,lo,-1)):
        o = h*H
        b[o] = 8
        W[D+o,mu] = sgn*32
        W[2*D+o,mu] = P[dst,o] = 1

    # Blur the signed temporal deviation before rectifying it, to distinguish
    # a coherently moving boundary from independent speckle fluctuations.
    coherent = alloc(1)[0]
    W,b,P = att(0,"spatial")
    sig = .86
    W[0,xx] = W[1,yy] = 8/sig**2
    b[2] = 8
    W[D,xx] = W[D+1,yy] = 1
    W[D+2,sq] = -.5/sig**2
    W[2*D,mu],W[2*D,dc[0]],P[coherent,0] = 1,-1,1

    tissue,movement = alloc(2)
    ori = alloc(4)
    linear(0,tissue,{mu:1},.50)
    for j in quads:
        unit(0,tissue,{j:1},-.06,.19/(4*.26),50)
        unit(0,tissue,{j:1},-.32,-.19/(4*.26),50)
    for gs,dst in zip(groups,ori):
        for j in gs:
            linear(0,dst,{j:1},1/len(gs),True)
    for gs,gain in ((curved,.105),(tex,.13)):
        for j in gs:
            linear(0,tissue,{j:1},gain/len(gs),True)
    for j,d,pv in zip(track,dc,lag):
        gain = .23 if j==mu else (.085 if j in quads else .037)
        linear(0,movement,{j:1,d:-1},gain,True,90)
        linear(0,movement,{j:1,pv:-1},.48*gain,True,90)
    linear(0,movement,{hi:1,lo:-1},.24)
    linear(0,movement,{coherent:1},.55,True,130)

    F,M,*O = alloc(6)
    W,b,P = att(1,"temporal")
    for j,(src,dst) in enumerate(zip([tissue,movement]+ori,[F,M]+O)):
        W[2*D+j,src] = P[dst,j] = 1

    back,local,left,right,up,down = alloc(6)
    W,b,P = att(1,"spatial")
    for h,(dx,dy,k,dst) in enumerate(((0,0,2.45,back),(0,0,1.05,local),
                                       (-1.35,0,.65,left),(1.35,0,.65,right),
                                       (0,-1.35,.65,up),(0,1.35,.65,down))):
        o = h*H
        W[o,xx] = W[o+1,yy] = 8/k**2
        b[o],b[o+1],b[o+2] = 8*dx/k**2,8*dy/k**2,8
        W[D+o,xx] = W[D+o+1,yy] = 1
        W[D+o+2,sq] = -.5/k**2
        W[2*D+o,F] = P[dst,o] = 1

    structure,angle = alloc(2)
    linear(1,structure,{F:.92,local:.08,back:-.32})
    unit(1,structure,{local:-1},.064,1.35,100)
    unit(1,structure,{back:-1},.050,.66,100)
    for nb,sgn in ((left,1),(right,1),(up,-1),(down,-1)):
        linear(1,angle,{F:1,nb:-1},.40*sgn,True)
    linear(1,angle,{left:1,right:-1},.18,True)
    linear(1,angle,{up:1,down:-1},-.18,True)
    linear(1,angle,{O[0]:.14,O[1]:-.12})
    # Reuse dead temporal channels without leaving image-dependent offsets.
    for j in dc+lag:
        linear(1,j,{j:1},-1.)

    global_angle,upper_m,basal_m = alloc(3)
    W,b,P = att(2,"spatial")
    for h,(src,win,dst) in enumerate(((angle,window,global_angle),
                                       (M,window,upper_m),(M,distal,basal_m))):
        o = h*H
        b[o] = 8
        W[D+o,win] = W[2*D+o,src] = P[dst,o] = 1

    im,mot = alloc(196),alloc(49)
    eps = 1/1024
    for i in range(196):
        unit(2,im[i],{structure:1,rr[i//14]:3,cc[i%14]:3},-5.25,eps,20)
    for i in range(49):
        row,col = divmod(i,7)
        unit(2,mot[i],{M:1,rr[2*row]:3,rr[2*row+1]:3,
                       cc[2*col]:3,cc[2*col+1]:3},-5.25,eps,20)
    W,b,P = att(3,"spatial")
    for j,src in enumerate(im+mot):
        W[2*D+j,src] = 1
        P[src,j] = (196 if j<196 else 49)/eps
    w["blocks.3.attn_spatial.proj.bias"][im+mot] = -.75

    prior = alloc(1)[0]
    X,Y = [],[]
    for i in range(98):
        def phase(z):
            return 2*((i*z)%1)-1
        if i<9:
            dx,dy = ((i%3)-1)*.064,((i//3)-1)*.075
            sx=sy=1.
            th=0.
        else:
            dx,dy = .123*phase(.618034),.146*phase(.414214)
            sx,sy = 1.055+.275*phase(.754878),1.045+.25*phase(.569840)
            th = .37*phase(.328173)
        co,si = math.cos(th),math.sin(th)
        for flip in (1,-1):
            px,py = x-.5-dx,y-.52-dy
            X.append(.5+flip*(co*px+si*py)/sx)
            Y.append(.52+(-si*px+co*py)/sy)
            ps[len(X)-1,prior] = (-.70*(dx/.13)**2-.38*(dy/.145)**2
                                  -.19*(th/.37)**2+.17*flip)
    X,Y = np.array(X),np.array(Y)

    def s(width,*xy):
        return width,tuple(zip(xy[::2],xy[1::2]))

    cache = {}

    def field(st):
        if st not in cache:
            width,pts = st
            d = np.full_like(X,1.e3)
            for (ax,ay),(bx,by) in zip(pts,pts[1:]):
                vx,vy = bx-ax,by-ay
                t = np.clip(((X-ax)*vx+(Y-ay)*vy)/(vx*vx+vy*vy+1.e-12),0,1)
                d = np.minimum(d,(X-ax-t*vx)**2+(Y-ay-t*vy)**2)
            a = np.exp((d.min(axis=1,keepdims=True)-d)*(.5/width**2))
            cache[st] = (a/a.sum(axis=1,keepdims=True)).astype(np.float32)
        return cache[st]

    def mass(strokes):
        return sum(field(st) for st in strokes)/len(strokes)

    scores = alloc(7)
    kernel = np.zeros((7,N,N),np.float32)
    records = [[] for _ in scores]
    caps = np.zeros(7)
    rows,cols = np.asarray(rr)[r],np.asarray(cc)[c]

    def compare(cat,gain,wall,lumen,mg=0.,cap=.165):
        l = min(3+cat,8)
        ii = count[l]+ids
        count[l] += N
        assert count[l]<=1536
        p = f"blocks.{l}."
        U = w[p+"fc1.weight"]
        d = mass(wall)-mass(lumen)
        k = 55.
        U[ii,im[0]:im[-1]+1] = -k*d
        if mg:
            dm = d.reshape(N,7,2,7,2).sum(axis=(2,4)).reshape(N,49)
            U[ii,mot[0]:mot[-1]+1] = -k*mg*dm
        U[ii,rows] = U[ii,cols] = 3*k
        w[p+"fc1.bias"][ii] = k*(cap-6)
        records[cat].append((p,ii,-gain/k))
        caps[cat] += gain*cap
        kernel[cat] += gain*d

    # Apical landmarks. Compare opposing ventricular walls independently;
    # distinguish the LVOT from the second, longer RV/RA sequence.
    lv2 = s(.045,.497,.288,.500,.425,.504,.553)
    la2 = s(.051,.504,.701,.509,.805)
    mv2 = s(.045,.395,.597,.493,.637,.605,.605)
    lw = s(.036,.485,.210,.420,.323,.378,.473,.389,.594)
    rw = s(.036,.515,.210,.582,.328,.626,.473,.613,.596)
    compare(0,.17,[lw],[lv2])
    compare(0,.17,[rw],[lv2])
    compare(0,.122,[s(.051,.361,.389,.319,.545)],[lv2])
    compare(0,.122,[s(.051,.639,.389,.681,.545)],[lv2])
    compare(0,.175,[mv2],[lv2,la2],1.08)
    compare(0,.150,[s(.042,.381,.647,.374,.740,.401,.815),
                    s(.042,.615,.650,.634,.742,.614,.814)],[la2])
    compare(0,.091,[s(.035,.435,.306,.480,.217,.514,.210,.567,.301)],
            [s(.033,.50,.280,.50,.369)])

    lv3 = s(.046,.499,.295,.486,.424,.466,.553)
    la3 = s(.050,.445,.697,.452,.796)
    ot = s(.034,.546,.509,.591,.598,.644,.683)
    outer = s(.036,.501,.209,.556,.307,.584,.417,.624,.524,.685,.636)
    curtain = s(.033,.526,.570,.556,.638,.605,.716)
    ao3 = s(.034,.613,.494,.662,.583,.710,.665)
    mv3 = s(.044,.374,.595,.448,.625,.531,.582)
    compare(1,.17,[s(.038,.490,.207,.420,.327,.376,.474,.369,.588)],[lv3])
    compare(1,.15,[outer],[lv3])
    compare(1,.16,[curtain],[ot,la3])
    compare(1,.145,[ao3],[ot],.50)
    compare(1,.16,[mv3],[la3,lv3],1.12)
    compare(1,.12,[s(.034,.544,.307,.577,.398,.601,.464)],
            [s(.044,.609,.349,.654,.447),lv3])
    compare(1,.095,[s(.040,.369,.649,.358,.735,.388,.804),curtain],[la3])

    vl = s(.045,.539,.281,.566,.417,.587,.552)
    vr = s(.044,.445,.360,.412,.464,.372,.551)
    al = s(.052,.589,.697,.604,.808)
    ar = s(.051,.370,.684,.350,.789)
    sept = s(.033,.503,.239,.495,.365,.485,.493,.475,.604)
    isep = s(.038,.475,.627,.479,.718,.484,.815)
    tv = s(.045,.286,.583,.375,.611,.472,.579)
    mv4 = s(.045,.482,.623,.587,.647,.682,.607)
    compare(2,.160,[sept],[vr])
    compare(2,.150,[sept],[vl])
    compare(2,.152,[s(.039,.511,.200,.595,.289,.659,.445,.688,.599)],[vl])
    compare(2,.150,[s(.042,.461,.294,.377,.374,.306,.476,.278,.573)],[vr])
    compare(2,.162,[isep],[ar,al])
    compare(2,.118,[tv],[ar,vr],1.15)
    compare(2,.108,[mv4],[al,vl],1.11)

    def arc(a,b):
        pts = []
        for q in np.linspace(a,b,8):
            pts += [.50+.185*math.cos(q),.532+.165*math.sin(q)]
        return s(.038,*pts)

    li = s(.037,.397,.495,.398,.562)
    ri = s(.037,.602,.496,.602,.562)
    ai = s(.038,.452,.443,.542,.445)
    bi = s(.038,.455,.621,.544,.618)
    compare(3,.169,[arc(2.39,3.91)],[li])
    compare(3,.169,[arc(-.76,.76)],[ri])
    compare(3,.148,[arc(3.87,5.55)],[ai])
    compare(3,.148,[arc(.71,2.43)],[bi])
    compare(3,.128,[arc(3.52,5.04)],[s(.045,.396,.325,.486,.297),ai])
    compare(3,.135,[s(.042,.419,.537,.492,.512,.573,.540)],[ai,bi],1.5)
    compare(3,.103,[arc(.30,1.13),arc(2.02,2.84),
                    arc(3.44,4.27),arc(5.16,5.99)],[ai,bi,li,ri])

    lv = s(.047,.245,.573,.371,.541,.485,.507)
    rv = s(.047,.337,.347,.438,.333,.518,.341)
    ivs = s(.036,.242,.470,.364,.436,.473,.417,.565,.390)
    post = s(.039,.232,.672,.355,.661,.463,.632,.539,.591)
    root = s(.035,.566,.464,.655,.431,.749,.414)
    la = s(.052,.586,.620,.656,.627,.733,.610)
    compare(4,.185,[ivs],[lv])
    compare(4,.150,[ivs],[rv])
    compare(4,.181,[post],[lv])
    compare(4,.127,[s(.035,.540,.410,.637,.378,.743,.359),
                    s(.034,.565,.525,.652,.497,.751,.468)],[root])
    compare(4,.130,[s(.037,.562,.533,.646,.505,.735,.482),
                    s(.042,.574,.721,.656,.718,.733,.694)],[la])
    compare(4,.121,[s(.042,.457,.588,.508,.544,.570,.523)],[lv,la],1.25)
    compare(4,.106,[ivs,post],[s(.041,.210,.575,.316,.556)])

    compare(5,.70,[lw,rw],[lv2])
    compare(5,.30,[mv2],[lv2,la2],.95)
    mid = s(.044,.386,.522,.481,.519,.563,.510)
    roof = s(.037,.349,.412,.441,.393,.534,.401,.597,.412)
    compare(6,.68,[roof,s(.042,.336,.619,.432,.649,.527,.643,.599,.613)],[mid])
    compare(6,.32,[roof],[s(.045,.368,.317,.463,.295,.544,.317)])

    # Analytic RMS sensitivity of each signed mask under spatially correlated
    # texture. Only deterministic mask coefficients enter this calculation.
    g = kernel.reshape(7,N,14,14)
    for ax in (2,3):
        pad = [(0,0)]*4
        pad[ax] = (1,1)
        a = np.pad(g,pad)
        g = (.22*np.take(a,np.arange(14),axis=ax)
             +.56*np.take(a,np.arange(1,15),axis=ax)
             +.22*np.take(a,np.arange(2,16),axis=ax))
    norm = np.sqrt((g*g).sum(axis=(2,3))+.00001)
    for cat,rec in enumerate(records):
        if cat<5:
            ref = np.median(norm[:5])
            scale = np.clip((ref/norm[cat])**.62,.76,1.32)
        else:
            scale = np.clip((np.median(norm[cat])/norm[cat])**.40,.87,1.14)
        ps[:,scores[cat]] = caps[cat]*scale
        for p,ii,coeff in rec:
            w[p+"fc2.weight"][scores[cat],ii] = coeff*scale

    # A separate set of broad filters tests for long layers rather than
    # short ring segments. No pose is selected when accumulating these.
    hlong,vlong = dc[:2]
    for dst,baseang in ((hlong,0.),(vlong,math.pi/2)):
        kernels = []
        for cy in np.linspace(.315,.700,7):
            span = .105+.13*(cy-.315)/.385
            for cx in np.linspace(.5-span,.5+span,5):
                for rot in (-.48,-.23,0.,.23,.48):
                    co,si = math.cos(baseang+rot),math.sin(baseang+rot)
                    dx,dy = x-cx,y-cy
                    along,across = dx*co+dy*si,-dx*si+dy*co
                    env = np.exp(-.5*(along/.126)**2)

                    def band(offset):
                        a = env*np.exp(-.5*((across-offset)/.032)**2)
                        return a/a.sum()

                    kernels.append(band(0)-.5*(band(.093)+band(-.093)))
        K = np.asarray(kernels)
        n = len(K)
        for sign in (-1,1):
            sl = slice(count[8],count[8]+n)
            count[8] += n
            assert count[8]<=1536
            w["blocks.8.fc1.weight"][sl,im[0]:im[-1]+1] = sign*65*K
            w["blocks.8.fc1.bias"][sl] = -65*.043
            w["blocks.8.fc2.weight"][dst,sl] = 1/(65*n)

    best = lag[:7]
    for j,dst in enumerate(best):
        l,h = 9+j//6,j%6
        W,b,P = att(l,"spatial")
        o = h*H
        b[o] = 8
        W[D+o,scores[j]] = 79
        W[D+o,prior] = 1.20 if j==2 else .84
        W[2*D+o,scores[j]] = P[dst,o] = 1

    # Valve-plane motion breadth, using normalized region averages so that
    # an areally larger flank does not win merely by containing more pixels.
    breadth = dc[2]
    mx,my = np.meshgrid((np.arange(7)+.5)/7,(np.arange(7)+.5)/7)

    def blob(cx,cy,sx,sy):
        a = np.exp(-.5*(((mx-cx)/sx)**2+((my-cy)/sy)**2))
        return (a/a.sum()).ravel()

    bm = (.5*blob(.30,.63,.085,.108)+.5*blob(.70,.63,.085,.108)
          -blob(.50,.63,.106,.108))
    linear(9,breadth,dict(zip(mot,bm)))

    # A low-weight, fixed-center projection distinguishes a long single
    # central lumen from a dual-cavity profile. Limit it to the mid-LV,
    # not the entire centerline, where the beam itself can be bright.
    ridge = dc[3]

    def reg(cx,slope):
        a = np.exp(-.5*(((x-cx-slope*(y-.445))/.057)**2+((y-.445)/.093)**2))
        return a/a.sum()

    prof = reg(.493,-.075)-.5*(reg(.379,-.075)+reg(.607,-.075))
    linear(9,ridge,dict(zip(im,prof)))

    # Construct subtype logits in original logit units, then compute their
    # within-family maxima before applying family-level evidence.
    sub = np.zeros((5,D),np.float32)
    sb = np.array([-.072,.094,-.022,.012,-.012],np.float32)
    for j in range(5):
        sub[j,best[j]] = 10.
    sub[:3,breadth] = [-1.65,-.25,1.90]
    sub[:3,ridge] = [-.52,-.12,.64]
    sub[3,hlong],sub[3,vlong] = -5.9,5.9
    sub[4,hlong],sub[4,vlong] = 5.9,-5.9

    def sparse(a):
        return {int(j):float(a[j]) for j in np.flatnonzero(a)}

    m01,mp,ma = dc[4:7]
    # max(a,b) = b + positive_part(a-b), with a smooth GELU knee.
    def maximum(l,dst,a,ba,b,bb):
        linear(l,dst,sparse(b))
        w[f"blocks.{l}.fc2.bias"][dst] += bb
        unit(l,dst,sparse(a-b),ba-bb,1.,34.)

    maximum(10,m01,sub[0],sb[0],sub[1],sb[1])
    maximum(10,mp,sub[3],sb[3],sub[4],sb[4])
    tmp = np.zeros(D,np.float32)
    tmp[m01] = 1
    maximum(11,ma,tmp,0.,sub[2],sb[2])

    # Family margin: generic apex-to-base vs layered anatomy, coherent
    # motion depth, and orientation. Include average template evidence and
    # a small best-match contribution, rather than letting a single subtype
    # threshold set the operating point for its whole family.
    family = np.zeros(D,np.float32)
    family[best[5]],family[best[6]] = 5.55,-5.55
    family[best[:3]] = 3.9/3
    family[best[3:5]] = -3.9/2
    family[ma],family[mp] = .26,-.26
    family[global_angle] = 6.7
    family[hlong],family[vlong] = -8.25,8.25
    family[basal_m],family[upper_m] = 4.4,-4.4
    for j in range(5):
        sg = .5 if j<3 else -.5
        head[j] = sub[j]+sg*family
        head[j,ma if j<3 else mp] -= 1.
        hb[j] = sb[j]-.027*sg
    head -= head.mean(axis=0,keepdims=True)
    hb -= hb.mean()
    return w
```

</details>
