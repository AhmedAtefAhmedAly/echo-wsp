# Programming · loop_fixed_severity · GPT-6.2-astra

|  |  |
|---|---|
| Experiment | loop_fixed_severity |
| Arm / run | astra_20261126T055728Z_9960d6 |
| Writer | GPT-6.2-astra |
| Task | severity |

## Test AUROC by round

The round marked * had the best validation AUROC.

| Test set | Round | AUROC |
|---|---|---|
| severity_as | 0 | 0.44 |
| severity_as | 1 | 0.57 |
| severity_as | 2 | 0.43 |
| severity_as | 3 * | 0.44 |
| severity_as | 4 | 0.45 |
| severity_as | 5 | 0.44 |
| severity_mr | 0 | 0.42 |
| severity_mr | 1 | 0.47 |
| severity_mr | 2 | 0.45 |
| severity_mr | 3 * | 0.50 |
| severity_mr | 4 | 0.50 |
| severity_mr | 5 | 0.53 |
| severity_tr | 0 | 0.47 |
| severity_tr | 1 | 0.45 |
| severity_tr | 2 | 0.43 |
| severity_tr | 3 * | 0.44 |
| severity_tr | 4 | 0.57 |
| severity_tr | 5 | 0.54 |

<details><summary>System prompt</summary>

Answer the user's request with a single self-contained Python code block and brief reasoning.


</details>

## Round 0

<details><summary>Prompt</summary>

You are designing and directly writing the float32 weights of a TimeSformer-S (`TimeSformer`, divided temporal -> spatial attention, LayerNorm DISABLED) for echocardiography video analysis — from scratch, with no training data and no external tools.

TASK: Valvular severity grading (AS, MR, TR together) from B-mode echocardiography clips.
Predict binary severity (below_moderate vs moderate_plus = Moderate/Severe) simultaneously for aortic stenosis (as), mitral regurgitation (mr), and tricuspid regurgitation (tr) using the three heads listed below.

OUTPUT HEADS (head name -> output indices):
  heads.as: 0=below_moderate, 1=moderate_plus
  heads.mr: 0=below_moderate, 1=moderate_plus
  heads.tr: 0=below_moderate, 1=moderate_plus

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
Total parameters: 28,553,862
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
  heads.as.weight: [2, 384]
  heads.as.bias: [2]
  heads.mr.weight: [2, 384]
  heads.mr.bias: [2]
  heads.tr.weight: [2, 384]
  heads.tr.bias: [2]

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
    # Research heuristic, not a validated severity grader. AS uses persistent
    # echogenicity versus local excursion; MR/TR use indirect chamber-remodeling
    # cues in an assumed conventional apical orientation. B-mode does not measure
    # transvalvular velocity or regurgitant flow. Logits are not probabilities.
    w = {}

    def zeros(key, *shape):
        w[key] = np.zeros(shape, dtype=np.float32)
        return w[key]

    ps = zeros("pos_spatial", 196, 384)
    pt = zeros("pos_temporal", 16, 384)
    pe = zeros("patch_embed.weight", 384, 256)
    zeros("patch_embed.bias", 384)

    for i in range(12):
        p = f"blocks.{i}."
        for kind in ("temporal", "spatial"):
            a = p + f"attn_{kind}."
            zeros(a + "qkv.weight", 1152, 384)
            zeros(a + "qkv.bias", 1152)
            zeros(a + "proj.weight", 384, 384)
            zeros(a + "proj.bias", 384)
        zeros(p + "fc1.weight", 1536, 384)
        zeros(p + "fc1.bias", 1536)
        zeros(p + "fc2.weight", 384, 1536)
        zeros(p + "fc2.bias", 384)

    # New residual-stream channels start at zero, so writes to them need
    # no cancellation of an earlier residual.
    cursor = 0

    def ch():
        nonlocal cursor
        cursor += 1
        assert cursor <= 384
        return cursor - 1

    def channels(n):
        return [ch() for _ in range(n)]

    # Patch filters. A contrast kernel has positive mass 1 and negative
    # mass -1: its output is a difference of two local intensity averages.
    u = (np.arange(16) - 7.5) / 8
    y, x = np.meshgrid(u, u, indexing="ij")
    r = np.hypot(x, y)

    def kernel(z, contrast=True):
        z = np.asarray(z, dtype=np.float64)
        if contrast:
            z = z - z.mean()
            z = z / np.maximum(z, 0).sum()
        else:
            z = z / z.sum()
        c = ch()
        pe[c] = z.ravel()
        return c

    mean = kernel(np.ones_like(x), False)
    quad = [kernel(my & mx, False) for my in (y < 0, y > 0)
            for mx in (x < 0, x > 0)]
    edge, ridge, arc = [], [], []
    for a in np.arange(4) * (np.pi / 4):
        n = x * np.cos(a) + y * np.sin(a)
        t = y * np.cos(a) - x * np.sin(a)
        edge.append(kernel(np.tanh(3.5 * n)))
        ridge.append(kernel(np.exp(-(n / .25) ** 2)))
        arc.append(kernel(np.exp(-((n - .70 * t**2 + .20) / .21) ** 2)))
    radial = [kernel(np.exp(-(r / .47) ** 2)),
              kernel(np.exp(-((r - .64) / .19) ** 2))]
    tex = [kernel(np.exp(-2 * r**2) * np.cos(np.pi * f * d))
           for d in (x, y, (x + y) / np.sqrt(2), (x - y) / np.sqrt(2))
           for f in (3, 5)]
    texture_shape = ridge + arc + radial

    # Quadratic coordinates implement exact Gaussian attention logits.
    gy, gx = np.indices((14, 14), dtype=np.float64).reshape(2, -1)
    py, px, yy, xx = channels(4)
    for c, z in zip((py, px, yy, xx),
                    (gy - 6.5, gx - 6.5, (gy - 6.5)**2, (gx - 6.5)**2)):
        ps[:, c] = z
    clock = channels(16)
    pt[np.arange(16), clock] = 1

    def att(i, kind, h):
        a = f"blocks.{i}.attn_{kind}."
        qkv = w[a + "qkv.weight"]
        bias = w[a + "qkv.bias"]
        proj = w[a + "proj.weight"]
        d = 64 * h
        return (qkv[d:d+64], bias[d:d+64], qkv[384+d:448+d],
                qkv[768+d:832+d], proj[:, d:d+64])

    def route(a, pairs):
        for j, (src, dst) in enumerate(pairs):
            a[3][j, src] = 1
            a[4][dst, j] = 1

    def fixed(i, kind, h, key, pairs):
        a = att(i, kind, h)
        a[1][0] = 8  # cancels 1/sqrt(64)
        for c, v in key:
            a[2][0, c] += v
        route(a, pairs)

    def local(i, h, sy, sx, pairs):
        a = att(i, "spatial", h)
        a[0][0, py], a[0][1, px] = 8 / sy**2, 8 / sx**2
        a[2][0, py] = a[2][1, px] = 1
        a[1][2] = 8
        a[2][2, yy], a[2][2, xx] = -.5 / sy**2, -.5 / sx**2
        route(a, pairs)

    def region(i, h, loc, content, pairs):
        cy, cx, sy, sx = loc
        c = ch()
        ps[:, c] = -.5 * (((gy-cy)/sy)**2 + ((gx-cx)/sx)**2)
        fixed(i, "spatial", h, [(c, 1)] + content, pairs)

    # MLP primitives: sums of smooth rectifiers, bounded ramps, and a
    # bounded-range product approximation by polarization of even GELUs.
    used = [0] * 12

    def neuron(i, dst, terms, bias, scale, out):
        j = used[i]
        used[i] += 1
        p = f"blocks.{i}."
        for src, v in terms:
            w[p+"fc1.weight"][j, src] += scale * v
        w[p+"fc1.bias"][j] = scale * bias
        w[p+"fc2.weight"][dst, j] = out

    def ramp(i, dst, terms, bias=0., amp=1.):
        # amp * clip(bias + dot(terms,h), 0, 1), smoothed near the knots
        neuron(i, dst, terms, bias, 12., amp/12.)
        neuron(i, dst, terms, bias-1., 12., -amp/12.)

    def mag(i, dst, terms, amp):
        for s in (-1., 1.):
            neuron(i, dst, terms, 0., s*48., amp/48.)

    def signed(i, terms, bias):
        dst = ch()
        ramp(i, dst, [(c, .5*v) for c, v in terms], .5*(bias+1), 2.)
        w[f"blocks.{i}.fc2.bias"][dst] = -1.
        return dst

    def product(i, a, b):
        dst = ch()
        k = .28
        z = 1 / (4 * np.sqrt(2/np.pi) * k*k)
        for sign in (-1., 1.):
            for side in (-1., 1.):
                neuron(i, dst, [(a, 1), (b, side)], 0., sign*k, side*z)
        return dst

    # Block 0: compare each frame both to its temporal mean and to its
    # predecessor. The predecessor lookup clamps at frame 0, not wraparound.
    raw = [mean] + quad + edge
    avg = dict(zip(raw, channels(len(raw))))
    prev = dict(zip(raw, channels(len(raw))))
    fixed(0, "temporal", 0, [], list(avg.items()))
    a = att(0, "temporal", 1)
    for t in range(16):
        a[0][max(t-1, 0), clock[t]] = 8 * 18
        a[2][t, clock[t]] = 1
    route(a, list(prev.items()))
    near = ch()
    local(0, 0, 1.8, 1.8, [(avg[mean], near)])

    blood, bright, valid, motion, shape, fine, vert, horiz = channels(8)
    for q in quad:
        # Dark blood is not the same as the black exterior. Integrating
        # trapezoidal memberships over quadrants preserves partial occupancy.
        ramp(0, blood, [(q, 1/.025)], -.005/.025, .25)
        ramp(0, blood, [(q, 1/.12), (near, -.30/.12)], -.105/.12, -.25)
        ramp(0, bright, [(q, 1/.22), (near, -.55/.22)], -.20/.22, .25)
    ramp(0, valid, [(avg[mean], 1/.035)], -.005/.035)
    for group, weight in ((quad, .65), (edge, .35)):
        for c in group:
            mag(0, motion, [(c, 1), (avg[c], -1)], .65*weight/len(group))
            mag(0, motion, [(c, 1), (prev[c], -1)], .35*weight/len(group))
    for group, dst in ((texture_shape, shape), (tex, fine)):
        for c in group:
            mag(0, dst, [(c, 1)], 1/len(group))
    for cs, dst in (((edge[0], ridge[0]), vert), ((edge[2], ridge[2]), horiz)):
        for c in cs:
            mag(0, dst, [(c, 1)], .5)

    # Block 1: soft high/low occupancy through the cycle, coherent dark
    # interiors, and a focal brightness/persistence versus excursion cue.
    obs = [blood, bright, motion, shape, fine, vert, horiz]
    tm = dict(zip(obs, channels(len(obs))))
    fixed(1, "temporal", 0, [], list(tm.items()))
    hi, lo = channels(2)
    for h, sign, dest in ((1, 1, hi), (2, -1, lo)):
        fixed(1, "temporal", h, [(blood, sign*7)], [(blood, dest)])
    adjacent, ref_motion, ref_bright = channels(3)
    local(1, 0, .95, .95, [(blood, adjacent)])
    local(1, 1, 2.1, 2.1, [(tm[motion], ref_motion), (tm[bright], ref_bright)])
    core, excursion, dense = channels(3)
    ramp(1, core, [(blood, .78), (adjacent, .53)], -.14)
    ramp(1, excursion, [(tm[motion], 5.), (hi, .60), (lo, -.60)])
    ramp(1, dense, [(tm[bright], 1.10), (ref_bright, -.52),
                    (tm[shape], 1.6), (tm[fine], 1.2),
                    (ref_motion, 1.5), (tm[motion], -2.8)], -.09)

    # Block 2: broadcast chamber occupancy profiles each frame. These
    # are broad spatial hypotheses, not anatomical segmentations.
    lv, rv, la, ra, sept = [
        dict(zip((core, valid, excursion, vert, horiz), channels(5)))
        for _ in range(5)
    ]
    for h, (loc, bank) in enumerate(zip(
        ((5.1, 8.25, 2.15, 1.65), (5.7, 4.25, 1.95, 1.65),
         (10.45, 8.65, 1.90, 1.95), (10.1, 4.15, 1.95, 1.95),
         (5.85, 6.35, 1.8, .70)), (lv, rv, la, ra, sept)
    )):
        region(2, h, loc, [], [(core, bank[core]), (valid, bank[valid]),
                               (excursion, bank[excursion]),
                               (tm[vert], bank[vert]), (tm[horiz], bank[horiz])])

    # Block 3 temporal: estimate phases from small/large ventricular dark
    # area rather than assuming that any particular frame is systole.
    phases = []
    for j, (v, atr) in enumerate(((lv, la), (rv, ra))):
        sys_atr, sys_vent, dia_atr, dia_vent = channels(4)
        for h, sign, ad, vd in ((2*j, -1, sys_atr, sys_vent),
                                (2*j+1, 1, dia_atr, dia_vent)):
            fixed(3, "temporal", h, [(v[core], 14*sign)],
                  [(atr[core], ad), (v[core], vd)])
        phases.append((sys_atr, sys_vent, dia_atr, dia_vent))

    # Aortic-region hypotheses cover central short-axis and more lateral
    # long-axis positions. Compare a focal bright candidate with its own
    # broader neighborhood; a global gain change alone is weak evidence.
    as_terms, as_motion, as_valid = [], [], []
    for j, loc in enumerate(((6.1, 6.6, 1.65, 1.75), (6.45, 8.6, 1.5, 1.65))):
        focus, fm, baseline, bm, inside = channels(5)
        region(3, 2*j, loc, [(dense, 4.5), (valid, .8)],
               [(dense, focus), (excursion, fm)])
        region(3, 2*j+1, loc, [(valid, .8)],
               [(dense, baseline), (excursion, bm), (valid, inside)])
        as_terms.extend([(focus, 1.35), (baseline, -.60), (bm, .32), (fm, -.32)])
        as_motion.append(bm)
        as_valid.append(inside)

    as_score = signed(3, as_terms, -.35)
    aq = ch()
    ramp(3, aq, [(c, 2.4) for c in as_motion], -.08)
    af = ch()
    ramp(3, af, [(c, .85) for c in as_valid], -.55)

    # Septal separation and bilateral cavity support favor the apical
    # hypothesis. Atrial occupancy is compared to the ipsilateral filled
    # ventricle, not interpreted as a physical chamber volume.
    view = ch()
    ramp(3, view, [(lv[core], .9), (rv[core], .9), (sept[core], -1.45),
                   (sept[vert], 1.1), (sept[horiz], -.55),
                   (la[core], .35), (ra[core], .35)], -.23)
    av_scores, av_quality = [], []
    for (sa, sv, da, dv), v, atr in zip(phases, (lv, rv), (la, ra)):
        av_scores.append(signed(3, [(sa, 1.85), (da, .48), (dv, -1.02)], -.48))
        q = ch()
        ramp(3, q, [(v[excursion], 2.2), (dv, 1.7), (sv, -1.7)], -.06)
        f = ch()
        ramp(3, f, [(atr[valid], 1.35), (v[valid], .65)], -.73)
        av_quality.append((q, f))

    # Shrink weakly supported scores toward a tie, not toward "healthy".
    as_out = product(5, as_score, product(4, aq, af))
    av_out = []
    for s, (q, f) in zip(av_scores, av_quality):
        av_out.append(product(5, product(4, s, view), product(4, q, f)))

    # Unused residual blocks are identities. Antisymmetric rows yield
    # zero common-mode logit and identical scales, not clinical calibration.
    for name, c in zip(("as", "mr", "tr"), [as_out] + av_out):
        head = zeros(f"heads.{name}.weight", 2, 384)
        head[:, c] = (-.85, .85)
        zeros(f"heads.{name}.bias", 2)
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `as`: balanced accuracy 0.519 (chance 0.500), accuracy 0.519
AUROC of your `moderate_plus` probability: 0.493 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.278                          28
moderate_plus      0.759                          80
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              15            39
moderate_plus               13            41

Output `mr`: balanced accuracy 0.525 (chance 0.500), accuracy 0.525
AUROC of your `moderate_plus` probability: 0.529 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.510                          97
moderate_plus      0.540                         103
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              51            49
moderate_plus               46            54

Output `tr`: balanced accuracy 0.439 (chance 0.500), accuracy 0.439
AUROC of your `moderate_plus` probability: 0.448 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.347                          40
moderate_plus      0.531                          58
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              17            32
moderate_plus               23            26
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # Research heuristic, not a validated severity grader. AS uses persistent
    # echogenicity versus local excursion; MR/TR use indirect chamber-remodeling
    # cues in an assumed conventional apical orientation. B-mode does not measure
    # transvalvular velocity or regurgitant flow. Logits are not probabilities.
    w = {}

    def zeros(key, *shape):
        w[key] = np.zeros(shape, dtype=np.float32)
        return w[key]

    ps = zeros("pos_spatial", 196, 384)
    pt = zeros("pos_temporal", 16, 384)
    pe = zeros("patch_embed.weight", 384, 256)
    zeros("patch_embed.bias", 384)

    for i in range(12):
        p = f"blocks.{i}."
        for kind in ("temporal", "spatial"):
            a = p + f"attn_{kind}."
            zeros(a + "qkv.weight", 1152, 384)
            zeros(a + "qkv.bias", 1152)
            zeros(a + "proj.weight", 384, 384)
            zeros(a + "proj.bias", 384)
        zeros(p + "fc1.weight", 1536, 384)
        zeros(p + "fc1.bias", 1536)
        zeros(p + "fc2.weight", 384, 1536)
        zeros(p + "fc2.bias", 384)

    # New residual-stream channels start at zero, so writes to them need
    # no cancellation of an earlier residual.
    cursor = 0

    def ch():
        nonlocal cursor
        cursor += 1
        assert cursor <= 384
        return cursor - 1

    def channels(n):
        return [ch() for _ in range(n)]

    # Patch filters. A contrast kernel has positive mass 1 and negative
    # mass -1: its output is a difference of two local intensity averages.
    u = (np.arange(16) - 7.5) / 8
    y, x = np.meshgrid(u, u, indexing="ij")
    r = np.hypot(x, y)

    def kernel(z, contrast=True):
        z = np.asarray(z, dtype=np.float64)
        if contrast:
            z = z - z.mean()
            z = z / np.maximum(z, 0).sum()
        else:
            z = z / z.sum()
        c = ch()
        pe[c] = z.ravel()
        return c

    mean = kernel(np.ones_like(x), False)
    quad = [kernel(my & mx, False) for my in (y < 0, y > 0)
            for mx in (x < 0, x > 0)]
    edge, ridge, arc = [], [], []
    for a in np.arange(4) * (np.pi / 4):
        n = x * np.cos(a) + y * np.sin(a)
        t = y * np.cos(a) - x * np.sin(a)
        edge.append(kernel(np.tanh(3.5 * n)))
        ridge.append(kernel(np.exp(-(n / .25) ** 2)))
        arc.append(kernel(np.exp(-((n - .70 * t**2 + .20) / .21) ** 2)))
    radial = [kernel(np.exp(-(r / .47) ** 2)),
              kernel(np.exp(-((r - .64) / .19) ** 2))]
    tex = [kernel(np.exp(-2 * r**2) * np.cos(np.pi * f * d))
           for d in (x, y, (x + y) / np.sqrt(2), (x - y) / np.sqrt(2))
           for f in (3, 5)]
    texture_shape = ridge + arc + radial

    # Quadratic coordinates implement exact Gaussian attention logits.
    gy, gx = np.indices((14, 14), dtype=np.float64).reshape(2, -1)
    py, px, yy, xx = channels(4)
    for c, z in zip((py, px, yy, xx),
                    (gy - 6.5, gx - 6.5, (gy - 6.5)**2, (gx - 6.5)**2)):
        ps[:, c] = z
    clock = channels(16)
    pt[np.arange(16), clock] = 1

    def att(i, kind, h):
        a = f"blocks.{i}.attn_{kind}."
        qkv = w[a + "qkv.weight"]
        bias = w[a + "qkv.bias"]
        proj = w[a + "proj.weight"]
        d = 64 * h
        return (qkv[d:d+64], bias[d:d+64], qkv[384+d:448+d],
                qkv[768+d:832+d], proj[:, d:d+64])

    def route(a, pairs):
        for j, (src, dst) in enumerate(pairs):
            a[3][j, src] = 1
            a[4][dst, j] = 1

    def fixed(i, kind, h, key, pairs):
        a = att(i, kind, h)
        a[1][0] = 8  # cancels 1/sqrt(64)
        for c, v in key:
            a[2][0, c] += v
        route(a, pairs)

    def local(i, h, sy, sx, pairs):
        a = att(i, "spatial", h)
        a[0][0, py], a[0][1, px] = 8 / sy**2, 8 / sx**2
        a[2][0, py] = a[2][1, px] = 1
        a[1][2] = 8
        a[2][2, yy], a[2][2, xx] = -.5 / sy**2, -.5 / sx**2
        route(a, pairs)

    def region(i, h, loc, content, pairs):
        cy, cx, sy, sx = loc
        c = ch()
        ps[:, c] = -.5 * (((gy-cy)/sy)**2 + ((gx-cx)/sx)**2)
        fixed(i, "spatial", h, [(c, 1)] + content, pairs)

    # MLP primitives: sums of smooth rectifiers, bounded ramps, and a
    # bounded-range product approximation by polarization of even GELUs.
    used = [0] * 12

    def neuron(i, dst, terms, bias, scale, out):
        j = used[i]
        used[i] += 1
        p = f"blocks.{i}."
        for src, v in terms:
            w[p+"fc1.weight"][j, src] += scale * v
        w[p+"fc1.bias"][j] = scale * bias
        w[p+"fc2.weight"][dst, j] = out

    def ramp(i, dst, terms, bias=0., amp=1.):
        # amp * clip(bias + dot(terms,h), 0, 1), smoothed near the knots
        neuron(i, dst, terms, bias, 12., amp/12.)
        neuron(i, dst, terms, bias-1., 12., -amp/12.)

    def mag(i, dst, terms, amp):
        for s in (-1., 1.):
            neuron(i, dst, terms, 0., s*48., amp/48.)

    def signed(i, terms, bias):
        dst = ch()
        ramp(i, dst, [(c, .5*v) for c, v in terms], .5*(bias+1), 2.)
        w[f"blocks.{i}.fc2.bias"][dst] = -1.
        return dst

    def product(i, a, b):
        dst = ch()
        k = .28
        z = 1 / (4 * np.sqrt(2/np.pi) * k*k)
        for sign in (-1., 1.):
            for side in (-1., 1.):
                neuron(i, dst, [(a, 1), (b, side)], 0., sign*k, side*z)
        return dst

    # Block 0: compare each frame both to its temporal mean and to its
    # predecessor. The predecessor lookup clamps at frame 0, not wraparound.
    raw = [mean] + quad + edge
    avg = dict(zip(raw, channels(len(raw))))
    prev = dict(zip(raw, channels(len(raw))))
    fixed(0, "temporal", 0, [], list(avg.items()))
    a = att(0, "temporal", 1)
    for t in range(16):
        a[0][max(t-1, 0), clock[t]] = 8 * 18
        a[2][t, clock[t]] = 1
    route(a, list(prev.items()))
    near = ch()
    local(0, 0, 1.8, 1.8, [(avg[mean], near)])

    blood, bright, valid, motion, shape, fine, vert, horiz = channels(8)
    for q in quad:
        # Dark blood is not the same as the black exterior. Integrating
        # trapezoidal memberships over quadrants preserves partial occupancy.
        ramp(0, blood, [(q, 1/.025)], -.005/.025, .25)
        ramp(0, blood, [(q, 1/.12), (near, -.30/.12)], -.105/.12, -.25)
        ramp(0, bright, [(q, 1/.22), (near, -.55/.22)], -.20/.22, .25)
    ramp(0, valid, [(avg[mean], 1/.035)], -.005/.035)
    for group, weight in ((quad, .65), (edge, .35)):
        for c in group:
            mag(0, motion, [(c, 1), (avg[c], -1)], .65*weight/len(group))
            mag(0, motion, [(c, 1), (prev[c], -1)], .35*weight/len(group))
    for group, dst in ((texture_shape, shape), (tex, fine)):
        for c in group:
            mag(0, dst, [(c, 1)], 1/len(group))
    for cs, dst in (((edge[0], ridge[0]), vert), ((edge[2], ridge[2]), horiz)):
        for c in cs:
            mag(0, dst, [(c, 1)], .5)

    # Block 1: soft high/low occupancy through the cycle, coherent dark
    # interiors, and a focal brightness/persistence versus excursion cue.
    obs = [blood, bright, motion, shape, fine, vert, horiz]
    tm = dict(zip(obs, channels(len(obs))))
    fixed(1, "temporal", 0, [], list(tm.items()))
    hi, lo = channels(2)
    for h, sign, dest in ((1, 1, hi), (2, -1, lo)):
        fixed(1, "temporal", h, [(blood, sign*7)], [(blood, dest)])
    adjacent, ref_motion, ref_bright = channels(3)
    local(1, 0, .95, .95, [(blood, adjacent)])
    local(1, 1, 2.1, 2.1, [(tm[motion], ref_motion), (tm[bright], ref_bright)])
    core, excursion, dense = channels(3)
    ramp(1, core, [(blood, .78), (adjacent, .53)], -.14)
    ramp(1, excursion, [(tm[motion], 5.), (hi, .60), (lo, -.60)])
    ramp(1, dense, [(tm[bright], 1.10), (ref_bright, -.52),
                    (tm[shape], 1.6), (tm[fine], 1.2),
                    (ref_motion, 1.5), (tm[motion], -2.8)], -.09)

    # Block 2: broadcast chamber occupancy profiles each frame. These
    # are broad spatial hypotheses, not anatomical segmentations.
    lv, rv, la, ra, sept = [
        dict(zip((core, valid, excursion, vert, horiz), channels(5)))
        for _ in range(5)
    ]
    for h, (loc, bank) in enumerate(zip(
        ((5.1, 8.25, 2.15, 1.65), (5.7, 4.25, 1.95, 1.65),
         (10.45, 8.65, 1.90, 1.95), (10.1, 4.15, 1.95, 1.95),
         (5.85, 6.35, 1.8, .70)), (lv, rv, la, ra, sept)
    )):
        region(2, h, loc, [], [(core, bank[core]), (valid, bank[valid]),
                               (excursion, bank[excursion]),
                               (tm[vert], bank[vert]), (tm[horiz], bank[horiz])])

    # Block 3 temporal: estimate phases from small/large ventricular dark
    # area rather than assuming that any particular frame is systole.
    phases = []
    for j, (v, atr) in enumerate(((lv, la), (rv, ra))):
        sys_atr, sys_vent, dia_atr, dia_vent = channels(4)
        for h, sign, ad, vd in ((2*j, -1, sys_atr, sys_vent),
                                (2*j+1, 1, dia_atr, dia_vent)):
            fixed(3, "temporal", h, [(v[core], 14*sign)],
                  [(atr[core], ad), (v[core], vd)])
        phases.append((sys_atr, sys_vent, dia_atr, dia_vent))

    # Aortic-region hypotheses cover central short-axis and more lateral
    # long-axis positions. Compare a focal bright candidate with its own
    # broader neighborhood; a global gain change alone is weak evidence.
    as_terms, as_motion, as_valid = [], [], []
    for j, loc in enumerate(((6.1, 6.6, 1.65, 1.75), (6.45, 8.6, 1.5, 1.65))):
        focus, fm, baseline, bm, inside = channels(5)
        region(3, 2*j, loc, [(dense, 4.5), (valid, .8)],
               [(dense, focus), (excursion, fm)])
        region(3, 2*j+1, loc, [(valid, .8)],
               [(dense, baseline), (excursion, bm), (valid, inside)])
        as_terms.extend([(focus, 1.35), (baseline, -.60), (bm, .32), (fm, -.32)])
        as_motion.append(bm)
        as_valid.append(inside)

    as_score = signed(3, as_terms, -.35)
    aq = ch()
    ramp(3, aq, [(c, 2.4) for c in as_motion], -.08)
    af = ch()
    ramp(3, af, [(c, .85) for c in as_valid], -.55)

    # Septal separation and bilateral cavity support favor the apical
    # hypothesis. Atrial occupancy is compared to the ipsilateral filled
    # ventricle, not interpreted as a physical chamber volume.
    view = ch()
    ramp(3, view, [(lv[core], .9), (rv[core], .9), (sept[core], -1.45),
                   (sept[vert], 1.1), (sept[horiz], -.55),
                   (la[core], .35), (ra[core], .35)], -.23)
    av_scores, av_quality = [], []
    for (sa, sv, da, dv), v, atr in zip(phases, (lv, rv), (la, ra)):
        av_scores.append(signed(3, [(sa, 1.85), (da, .48), (dv, -1.02)], -.48))
        q = ch()
        ramp(3, q, [(v[excursion], 2.2), (dv, 1.7), (sv, -1.7)], -.06)
        f = ch()
        ramp(3, f, [(atr[valid], 1.35), (v[valid], .65)], -.73)
        av_quality.append((q, f))

    # Shrink weakly supported scores toward a tie, not toward "healthy".
    as_out = product(5, as_score, product(4, aq, af))
    av_out = []
    for s, (q, f) in zip(av_scores, av_quality):
        av_out.append(product(5, product(4, s, view), product(4, q, f)))

    # Unused residual blocks are identities. Antisymmetric rows yield
    # zero common-mode logit and identical scales, not clinical calibration.
    for name, c in zip(("as", "mr", "tr"), [as_out] + av_out):
        head = zeros(f"heads.{name}.weight", 2, 384)
        head[:, c] = (-.85, .85)
        zeros(f"heads.{name}.bias", 2)
    return w
```

</details>

## Round 1

<details><summary>Prompt</summary>

Results of round 0 (you have 5 more revision(s) after this one).

We ran the network from your last reply on 200 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `as`: balanced accuracy 0.519 (chance 0.500), accuracy 0.519
AUROC of your `moderate_plus` probability: 0.493 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.278                          28
moderate_plus      0.759                          80
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              15            39
moderate_plus               13            41

Output `mr`: balanced accuracy 0.525 (chance 0.500), accuracy 0.525
AUROC of your `moderate_plus` probability: 0.529 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.510                          97
moderate_plus      0.540                         103
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              51            49
moderate_plus               46            54

Output `tr`: balanced accuracy 0.439 (chance 0.500), accuracy 0.439
AUROC of your `moderate_plus` probability: 0.448 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.347                          40
moderate_plus      0.531                          58
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              17            32
moderate_plus               23            26

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # Research heuristics, not validated grades. The main changes are:
    # (1) estimate blood occupancy relative to tissue at comparable depth,
    # (2) compare candidate aortic reflectors with other bright structures,
    # (3) for TR, count RV AND RA enlargement, rather than treating an
    #     enlarged RV as evidence against TR. There is no flow measurement.
    w = {}

    def zero(name, *shape):
        w[name] = np.zeros(shape, np.float32)
        return w[name]

    ps = zero("pos_spatial", 196, 384)
    pt = zero("pos_temporal", 16, 384)
    pe = zero("patch_embed.weight", 384, 256)
    zero("patch_embed.bias", 384)
    for i in range(12):
        p = f"blocks.{i}."
        for kind in ("temporal", "spatial"):
            a = p + "attn_" + kind + "."
            zero(a + "qkv.weight", 1152, 384)
            zero(a + "qkv.bias", 1152)
            zero(a + "proj.weight", 384, 384)
            zero(a + "proj.bias", 384)
        zero(p + "fc1.weight", 1536, 384)
        zero(p + "fc1.bias", 1536)
        zero(p + "fc2.weight", 384, 1536)
        zero(p + "fc2.bias", 384)

    next_c = 0

    def channel():
        nonlocal next_c
        c = next_c
        next_c += 1
        assert next_c <= 384
        return c

    def channels(n):
        return [channel() for _ in range(n)]

    u = (np.arange(16) - 7.5) / 8
    y, x = np.meshgrid(u, u, indexing="ij")
    r = np.hypot(x, y)

    def kernel(z, dc=False):
        z = np.asarray(z, dtype=np.float64)
        if dc:
            z = z / z.sum()
        else:
            z = z - z.mean()
            z = z / np.maximum(z, 0).sum()
        c = channel()
        pe[c] = z.ravel()
        return c

    m = kernel(np.ones_like(x), True)
    tiles = []
    for iy in range(4):
        for ix in range(4):
            z = np.zeros((16, 16))
            z[4*iy:4*iy+4, 4*ix:4*ix+4] = 1
            tiles.append(kernel(z, True))
    quad = [kernel(a & b, True) for a in (y < 0, y > 0)
            for b in (x < 0, x > 0)]
    edge, ridge, arc = [], [], []
    for th in np.arange(4)*np.pi/4:
        n = x*np.cos(th) + y*np.sin(th)
        t = y*np.cos(th) - x*np.sin(th)
        edge.append(kernel(np.tanh(4*n)))
        ridge.append(kernel(np.exp(-(n/.24)**2)))
        arc.append(kernel(np.exp(-((n-.8*t*t+.23)/.22)**2)))
    ring = [kernel(np.exp(-((r-.65)/.19)**2)), kernel(np.exp(-(r/.43)**2))]
    tex = [kernel(np.cos(np.pi*f*d)*np.exp(-1.7*r*r))
           for d in (x, y, (x+y)/np.sqrt(2), (x-y)/np.sqrt(2)) for f in (3, 5)]

    # Coordinates are in patch spacings. Use a soft sector prior, not a
    # black-pixel exclusion rule: the middle of a real chamber can be black.
    gy, gx = np.indices((14, 14), dtype=float).reshape(2, -1) + .5
    py, px, yy, xx, sector = channels(5)
    spill = np.maximum(np.abs(gx-7) - (.78*gy + 1.), 0)
    corner = np.maximum(np.hypot((gx-7)*.80, gy)-13.75, 0)
    for c, v in ((py, gy-7), (px, gx-7), (yy, (gy-7)**2),
                 (xx, (gx-7)**2), (sector, -1.6*spill**2-1.4*corner**2)):
        ps[:, c] = v
    clock = channels(16)
    pt[np.arange(16), clock] = 1

    def att(i, kind, h):
        p = f"blocks.{i}.attn_{kind}."
        a, b = w[p+"qkv.weight"], w[p+"qkv.bias"]
        j = 64*h
        return (a[j:j+64], b[j:j+64], a[384+j:448+j],
                a[768+j:832+j], w[p+"proj.weight"][:, j:j+64])

    def route(a, pairs):
        for j, (src, dst) in enumerate(pairs):
            a[3][j, src] = 1
            a[4][dst, j] = 1

    def fixed(i, kind, h, key, pairs):
        a = att(i, kind, h)
        a[1][0] = 8
        for c, v in key:
            a[2][0, c] += v
        route(a, pairs)

    def bank(src):
        return {c: channel() for c in src}

    def temporal(i, h, src, key=()):
        b = bank(src)
        fixed(i, "temporal", h, key, b.items())
        return b

    def local(i, h, sy, sx, src, key=()):
        # Gaussian about the querying patch, optionally tilted toward tissue.
        b = bank(src)
        a = att(i, "spatial", h)
        a[0][0, py], a[0][1, px] = 8/sy**2, 8/sx**2
        a[2][0, py] = a[2][1, px] = 1
        a[1][2] = 8
        a[2][2, yy], a[2][2, xx] = -.5/sy**2, -.5/sx**2
        a[2][2, sector] = 1
        for c, v in key:
            a[2][2, c] += v
        route(a, b.items())
        return b

    def roi(i, h, loc, src, key=()):
        cy, cx, sy, sx = loc
        k = [(sector, 1), (py, (cy-7)/sy**2), (px, (cx-7)/sx**2),
             (yy, -.5/sy**2), (xx, -.5/sx**2)] + list(key)
        b = bank(src)
        fixed(i, "spatial", h, k, b.items())
        return b

    # Analytic GELU constructions. Every computed feature has its own
    # residual channel, so disabled LayerNorm does not change its units.
    used = [0]*12

    def neuron(i, dst, terms, bias, gain, out):
        p = f"blocks.{i}."
        j = used[i]
        used[i] += 1
        for c, v in terms:
            w[p+"fc1.weight"][j, c] += gain*v
        w[p+"fc1.bias"][j] = gain*bias
        w[p+"fc2.weight"][dst, j] = out

    def ramp(i, dst, terms, bias=0., amp=1.):
        neuron(i, dst, terms, bias, 12., amp/12)
        neuron(i, dst, terms, bias-1., 12., -amp/12)

    def bounded(i, terms, bias=0.):
        c = channel()
        ramp(i, c, terms, bias)
        return c

    def mag(i, dst, terms, amp):
        for s in (-1, 1):
            neuron(i, dst, terms, 0., s*48., amp/48)

    def linear(i, terms, bias=0.):
        # GELU(z)-GELU(-z)=z
        c = channel()
        neuron(i, c, terms, bias, 1., 1.)
        neuron(i, c, terms, bias, -1., -1.)
        return c

    def product(i, a, b):
        c = channel()
        k = .22
        z = 1/(4*np.sqrt(2/np.pi)*k*k)
        for side in (-1, 1):
            for s in (-1, 1):
                neuron(i, c, [(a, 1), (b, side)], 0., s*k, side*z)
        return c

    # T0: two complementary motion measurements, one independent of phase
    # and one sensitive to frame order, with no wraparound at the clip end.
    raw = [m] + quad + edge
    avg = temporal(0, 0, raw)
    prev = bank(raw)
    a = att(0, "temporal", 1)
    for t in range(16):
        a[0][max(0, t-1), clock[t]] = 8*18
        a[2][t, clock[t]] = 1
    route(a, prev.items())
    ref = local(0, 0, 1.65, 4.25, [avg[m]], [(avg[m], 8.5)])[avg[m]]
    ambient = local(0, 1, 2.15, 2.15, [avg[m]])[avg[m]]

    blood, mott, detail, axial, lateral, grain = channels(6)
    for q in tiles:
        # Center the partial-volume transition at ~half tissue intensity.
        ramp(0, blood, [(ref, 4.8), (ambient, 1.3), (q, -10.)],
             .50, 1/16)
    support = bounded(0, [(ref, 5.6), (ambient, 1.7)], -.33)
    top = channel()
    neuron(0, top, [(m, 1)], 0., 1., 1.)
    neuron(0, top, [(m, 1)], 0., -1., -1.)
    for q in tiles:
        # Upper-tail reflector intensity: the mean plus a rectified
        # tile contrast. A thin leaflet need not fill a 16x16 patch.
        neuron(0, top, [(q, 1), (m, -1)], 0., 60., 2.8/(16*60))
    for group, g in ((quad, .64), (edge, .36)):
        for c in group:
            mag(0, mott, [(c, 1), (avg[c], -1)], .65*g/len(group))
            mag(0, mott, [(c, 1), (prev[c], -1)], .35*g/len(group))
    for group, dst in ((ridge+arc+ring, detail), (tex, grain),
                       ([edge[0], ridge[0]], axial),
                       ([edge[2], ridge[2]], lateral)):
        for c in group:
            mag(0, dst, [(c, 1)], 1/len(group))

    tm = temporal(1, 0, [top, blood, mott, detail, grain, axial, lateral])
    floor = temporal(1, 1, [top], [(top, -11.)])[top]
    ceil = temporal(1, 2, [top], [(top, 11.)])[top]
    near = local(1, 0, .87, .87, [blood, tm[top]])
    wide = local(1, 1, 1.95, 1.95, [blood, tm[blood], tm[mott], tm[top]])
    cross = local(1, 2, .76, 2.05, [blood])[blood]
    # A cavity should extend beyond one dark speckle cell. Width has a
    # longer lateral kernel, hence is less sensitive to chamber length.
    core = bounded(1, [(blood, .61), (near[blood], .64), (support, .33)], -.48)
    width = bounded(1, [(blood, .31), (cross, .94), (support, .30)], -.45)
    bulk = bounded(1, [(near[blood], .38), (wide[blood], .91),
                       (support, .30)], -.50)
    contact = bounded(1, [(wide[tm[blood]], 2.2), (support, .42)], -.58)
    relief = bounded(1, [(tm[top], 2.9), (wide[tm[top]], -2.9),
                         (tm[detail], 1.5), (tm[grain], 1.1)], .10)
    # Positive for reflectors moving LESS than their surrounding field.
    still = linear(1, [(wide[tm[mott]], 6.5), (tm[mott], -6.5),
                       (ceil, -.60), (floor, .60)])
    wall = bounded(1, [(blood, -.60), (near[blood], -.52),
                       (support, .75)], .36)

    # Regional areas (broad) and widths sampled near candidate chamber
    # centers (content-directed) are deliberately separate measurements.
    sites = [(5.75, 8.7, 2.05, 1.85), (5.95, 4.45, 1.9, 1.65),
             (10.45, 8.95, 1.85, 1.9), (10.35, 4.55, 1.9, 1.75)]
    area = [roi(2, h, loc, [core, bulk, width, support])
            for h, loc in enumerate(sites)]
    lv, rv, la, ra = area
    mid = roi(2, 4, (5.95, 6.60, 1.85, .76),
              [wall, core, tm[axial], tm[lateral]])
    field = roi(2, 5, (7.45, 7., 3.75, 3.65), [core, bulk, support])

    # End-phase summaries use simultaneous atrial/ventricular measurements,
    # not independently cherry-picked extremes.
    phase = []
    for j, (v, atr) in enumerate(((lv, la), (rv, ra))):
        z = [v[core], atr[core], atr[width]]
        key = [(v[core], 20.), (v[bulk], 7.)]
        dia = temporal(3, 2*j, z, key)
        sys = temporal(3, 2*j+1, z, [(c, -s) for c, s in key])
        phase.append((dia, sys))
    ctr = [roi(3, h, loc, [width, bulk], [(core, 2.3), (support, 1.)])
           for h, loc in enumerate(sites)]
    # Competing long-axis hypothesis: a near-field RV, central LV and
    # deeper, more lateral LA. Do not assign all views A4C anatomy.
    ant = roi(3, 4, (3.65, 6.8, 1.25, 1.85), [core, width])
    central = roi(3, 5, (6.85, 6.15, 1.65, 2.4), [core, width])

    apical = bounded(3, [(lv[core], .76), (rv[core], .76),
                         (mid[core], -1.52), (mid[tm[axial]], 1.8),
                         (mid[tm[lateral]], -1.1),
                         (la[core], .19), (ra[core], .19)], .32)

    # Aortic reflector search. Match on visibility/contact with blood,
    # not on immobility (which is the quantity we want to evaluate).
    sources = [tm[top], floor, relief, still, ref]
    select = [(tm[top], 8.), (relief, 2.), (contact, 2.1), (support, 1.2)]
    foci = [roi(4, h, loc, sources, select) for h, loc in enumerate(
        ((6.55, 7.15, 1.45, 1.45), (6.80, 9.45, 1.35, 1.55)))]
    # Bright intrasection control, including deeper wall/pericardium.
    # With globally increased gain both target and control get brighter.
    ctrl = roi(4, 2, (8.25, 7.05, 3.50, 3.40), sources,
               [(tm[top], 8.), (relief, 1.7), (support, 1.2)])
    pla = roi(4, 3, (9.8, 10.05, 1.65, 1.65), [core, width])
    sept = roi(4, 4, (6.75, 6.65, 1.5, 1.05), [wall, width])
    wallref = roi(4, 5, (6.85, 7., 2.3, 3.1), [wall, width])

    aterms = [(ctrl[tm[top]], -1.22), (ctrl[floor], -.98),
              (ctrl[relief], -.31), (ctrl[still], -.48),
              (sept[wall], .19), (wallref[wall], -.19)]
    for f in foci:
        aterms += [(f[tm[top]], .61), (f[floor], .49),
                   (f[relief], .155), (f[still], .24)]
    # Comparing to an upper-tail reference avoids making any bright patch
    # automatically positive. Persistent focal excess supports AS.
    as_score = linear(4, aterms, -.028)

    ld, ls = phase[0]
    rd, rs = phase[1]
    # MR: disproportionate LA occupancy at ventricular systole, atrial
    # breadth, and a smaller contribution from LV volume loading.
    mr_ap = linear(4, [
        (ls[la[core]], 1.05), (ld[lv[core]], -.68),
        (rs[ra[core]], -.37),
        (ctr[2][width], .73), (ctr[0][width], -.39), (ctr[3][width], -.34),
        (la[bulk], .76), (lv[bulk], .24), (field[bulk], -1.)], -.018)
    mr_long = linear(4, [
        (pla[core], 1.18), (central[core], -.80), (field[core], -.38),
        (pla[width], .62), (central[width], -.62)], -.02)
    # TR: compare each right chamber with its LEFT counterpart. A dilated
    # RV no longer cancels out evidence from a dilated RA. Blunted right
    # versus left fractional area change is a weaker supporting cue.
    tr_ap = linear(4, [
        (rs[ra[core]], 1.18), (ls[la[core]], -1.18),
        (rd[rv[core]], .95), (ld[lv[core]], -.95),
        (ctr[1][width], .56), (ctr[0][width], -.56),
        (ctr[3][width], .57), (ctr[2][width], -.57),
        (ld[lv[core]], .22), (ls[lv[core]], -.22),
        (rd[rv[core]], -.22), (rs[rv[core]], .22)], .045)
    tr_long = linear(4, [
        (ant[width], .62), (central[width], -.62),
        (ant[core], .55), (field[core], -.55)], .025)

    # Soft view mixture with a floor on the apical contribution: the
    # septum can be off-center even in a well-formed apical clip.
    alpha = linear(5, [(apical, .65)], .26)
    md = linear(5, [(mr_ap, 1.), (mr_long, -1.)])
    td = linear(5, [(tr_ap, 1.), (tr_long, -1.)])
    mr_mix = product(6, alpha, md)
    tr_mix = product(6, alpha, td)
    mr_score = linear(7, [(mr_long, 1.), (mr_mix, 1.)])
    tr_score = linear(7, [(tr_long, 1.), (tr_mix, 1.)])

    # Temporal consensus precedes readout. Confidence reduces magnitude
    # for poor windows rather than converting poor quality into a class.
    scores = [as_score, mr_score, tr_score]
    consensus = temporal(8, 0, scores)
    q = bounded(8, [(field[support], .85)], .10)
    outputs = [product(9, consensus[c], q) for c in scores]
    for name, c in zip(("as", "mr", "tr"), outputs):
        a = zero(f"heads.{name}.weight", 2, 384)
        a[:, c] = (-1., 1.)
        zero(f"heads.{name}.bias", 2)
    return w
```


<details><summary>Prompt (resent after an error, attempt 2)</summary>

Your code could not be run:

ValueError: disallowed identifier 'sys' in builder code

Reply with the corrected complete code in a single ```python``` block.


</details>

#### Reply (resent after an error, attempt 2)

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # The phase lookup uses descriptive variable names; only the rejected
    # identifier has been renamed. The weight construction is unchanged.
    # These are research heuristics, not validated clinical severity grades.
    w = {}

    def zero(name, *shape):
        w[name] = np.zeros(shape, np.float32)
        return w[name]

    ps = zero("pos_spatial", 196, 384)
    pt = zero("pos_temporal", 16, 384)
    pe = zero("patch_embed.weight", 384, 256)
    zero("patch_embed.bias", 384)
    for i in range(12):
        p = f"blocks.{i}."
        for kind in ("temporal", "spatial"):
            a = p + "attn_" + kind + "."
            zero(a + "qkv.weight", 1152, 384)
            zero(a + "qkv.bias", 1152)
            zero(a + "proj.weight", 384, 384)
            zero(a + "proj.bias", 384)
        zero(p + "fc1.weight", 1536, 384)
        zero(p + "fc1.bias", 1536)
        zero(p + "fc2.weight", 384, 1536)
        zero(p + "fc2.bias", 384)

    next_c = 0

    def channel():
        nonlocal next_c
        c = next_c
        next_c += 1
        assert next_c <= 384
        return c

    def channels(n):
        return [channel() for _ in range(n)]

    u = (np.arange(16) - 7.5) / 8
    y, x = np.meshgrid(u, u, indexing="ij")
    r = np.hypot(x, y)

    def kernel(z, dc=False):
        z = np.asarray(z, dtype=np.float64)
        if dc:
            z = z / z.sum()
        else:
            z = z - z.mean()
            z = z / np.maximum(z, 0).sum()
        c = channel()
        pe[c] = z.ravel()
        return c

    m = kernel(np.ones_like(x), True)
    tiles = []
    for iy in range(4):
        for ix in range(4):
            z = np.zeros((16, 16))
            z[4*iy:4*iy+4, 4*ix:4*ix+4] = 1
            tiles.append(kernel(z, True))
    quad = [kernel(a & b, True) for a in (y < 0, y > 0)
            for b in (x < 0, x > 0)]
    edge, ridge, arc = [], [], []
    for th in np.arange(4)*np.pi/4:
        n = x*np.cos(th) + y*np.sin(th)
        t = y*np.cos(th) - x*np.sin(th)
        edge.append(kernel(np.tanh(4*n)))
        ridge.append(kernel(np.exp(-(n/.24)**2)))
        arc.append(kernel(np.exp(-((n-.8*t*t+.23)/.22)**2)))
    ring = [kernel(np.exp(-((r-.65)/.19)**2)), kernel(np.exp(-(r/.43)**2))]
    tex = [kernel(np.cos(np.pi*f*d)*np.exp(-1.7*r*r))
           for d in (x, y, (x+y)/np.sqrt(2), (x-y)/np.sqrt(2)) for f in (3, 5)]

    # Soft sector prior: darkness alone should not exclude chamber interiors.
    gy, gx = np.indices((14, 14), dtype=float).reshape(2, -1) + .5
    py, px, yy, xx, sector = channels(5)
    spill = np.maximum(np.abs(gx-7) - (.78*gy + 1.), 0)
    corner = np.maximum(np.hypot((gx-7)*.80, gy)-13.75, 0)
    for c, v in ((py, gy-7), (px, gx-7), (yy, (gy-7)**2),
                 (xx, (gx-7)**2), (sector, -1.6*spill**2-1.4*corner**2)):
        ps[:, c] = v
    clock = channels(16)
    pt[np.arange(16), clock] = 1

    def att(i, kind, h):
        p = f"blocks.{i}.attn_{kind}."
        a, b = w[p+"qkv.weight"], w[p+"qkv.bias"]
        j = 64*h
        return (a[j:j+64], b[j:j+64], a[384+j:448+j],
                a[768+j:832+j], w[p+"proj.weight"][:, j:j+64])

    def route(a, pairs):
        for j, (src, dst) in enumerate(pairs):
            a[3][j, src] = 1
            a[4][dst, j] = 1

    def fixed(i, kind, h, key, pairs):
        a = att(i, kind, h)
        a[1][0] = 8
        for c, v in key:
            a[2][0, c] += v
        route(a, pairs)

    def bank(src):
        return {c: channel() for c in src}

    def temporal(i, h, src, key=()):
        b = bank(src)
        fixed(i, "temporal", h, key, b.items())
        return b

    def local(i, h, sy, sx, src, key=()):
        b = bank(src)
        a = att(i, "spatial", h)
        a[0][0, py], a[0][1, px] = 8/sy**2, 8/sx**2
        a[2][0, py] = a[2][1, px] = 1
        a[1][2] = 8
        a[2][2, yy], a[2][2, xx] = -.5/sy**2, -.5/sx**2
        a[2][2, sector] = 1
        for c, v in key:
            a[2][2, c] += v
        route(a, b.items())
        return b

    def roi(i, h, loc, src, key=()):
        cy, cx, sy, sx = loc
        k = [(sector, 1), (py, (cy-7)/sy**2), (px, (cx-7)/sx**2),
             (yy, -.5/sy**2), (xx, -.5/sx**2)] + list(key)
        b = bank(src)
        fixed(i, "spatial", h, k, b.items())
        return b

    used = [0]*12

    def neuron(i, dst, terms, bias, gain, out):
        p = f"blocks.{i}."
        j = used[i]
        used[i] += 1
        for c, v in terms:
            w[p+"fc1.weight"][j, c] += gain*v
        w[p+"fc1.bias"][j] = gain*bias
        w[p+"fc2.weight"][dst, j] = out

    def ramp(i, dst, terms, bias=0., amp=1.):
        neuron(i, dst, terms, bias, 12., amp/12)
        neuron(i, dst, terms, bias-1., 12., -amp/12)

    def bounded(i, terms, bias=0.):
        c = channel()
        ramp(i, c, terms, bias)
        return c

    def mag(i, dst, terms, amp):
        for s in (-1, 1):
            neuron(i, dst, terms, 0., s*48., amp/48)

    def linear(i, terms, bias=0.):
        c = channel()
        neuron(i, c, terms, bias, 1., 1.)
        neuron(i, c, terms, bias, -1., -1.)
        return c

    def product(i, a, b):
        c = channel()
        k = .22
        z = 1/(4*np.sqrt(2/np.pi)*k*k)
        for side in (-1, 1):
            for s in (-1, 1):
                neuron(i, c, [(a, 1), (b, side)], 0., s*k, side*z)
        return c

    # Pool across the cycle and compare with the preceding frame.
    raw = [m] + quad + edge
    avg = temporal(0, 0, raw)
    prev = bank(raw)
    a = att(0, "temporal", 1)
    for t in range(16):
        a[0][max(0, t-1), clock[t]] = 8*18
        a[2][t, clock[t]] = 1
    route(a, prev.items())
    ref = local(0, 0, 1.65, 4.25, [avg[m]], [(avg[m], 8.5)])[avg[m]]
    ambient = local(0, 1, 2.15, 2.15, [avg[m]])[avg[m]]

    blood, mott, detail, axial, lateral, grain = channels(6)
    for q in tiles:
        ramp(0, blood, [(ref, 4.8), (ambient, 1.3), (q, -10.)],
             .50, 1/16)
    support = bounded(0, [(ref, 5.6), (ambient, 1.7)], -.33)
    top = channel()
    neuron(0, top, [(m, 1)], 0., 1., 1.)
    neuron(0, top, [(m, 1)], 0., -1., -1.)
    for q in tiles:
        neuron(0, top, [(q, 1), (m, -1)], 0., 60., 2.8/(16*60))
    for group, g in ((quad, .64), (edge, .36)):
        for c in group:
            mag(0, mott, [(c, 1), (avg[c], -1)], .65*g/len(group))
            mag(0, mott, [(c, 1), (prev[c], -1)], .35*g/len(group))
    for group, dst in ((ridge+arc+ring, detail), (tex, grain),
                       ([edge[0], ridge[0]], axial),
                       ([edge[2], ridge[2]], lateral)):
        for c in group:
            mag(0, dst, [(c, 1)], 1/len(group))

    tm = temporal(1, 0, [top, blood, mott, detail, grain, axial, lateral])
    floor = temporal(1, 1, [top], [(top, -11.)])[top]
    ceil = temporal(1, 2, [top], [(top, 11.)])[top]
    near = local(1, 0, .87, .87, [blood, tm[top]])
    wide = local(1, 1, 1.95, 1.95, [blood, tm[blood], tm[mott], tm[top]])
    cross = local(1, 2, .76, 2.05, [blood])[blood]
    core = bounded(1, [(blood, .61), (near[blood], .64), (support, .33)], -.48)
    width = bounded(1, [(blood, .31), (cross, .94), (support, .30)], -.45)
    bulk = bounded(1, [(near[blood], .38), (wide[blood], .91),
                       (support, .30)], -.50)
    contact = bounded(1, [(wide[tm[blood]], 2.2), (support, .42)], -.58)
    relief = bounded(1, [(tm[top], 2.9), (wide[tm[top]], -2.9),
                         (tm[detail], 1.5), (tm[grain], 1.1)], .10)
    still = linear(1, [(wide[tm[mott]], 6.5), (tm[mott], -6.5),
                       (ceil, -.60), (floor, .60)])
    wall = bounded(1, [(blood, -.60), (near[blood], -.52),
                       (support, .75)], .36)

    sites = [(5.75, 8.7, 2.05, 1.85), (5.95, 4.45, 1.9, 1.65),
             (10.45, 8.95, 1.85, 1.9), (10.35, 4.55, 1.9, 1.75)]
    area = [roi(2, h, loc, [core, bulk, width, support])
            for h, loc in enumerate(sites)]
    lv, rv, la, ra = area
    mid = roi(2, 4, (5.95, 6.60, 1.85, .76),
              [wall, core, tm[axial], tm[lateral]])
    field = roi(2, 5, (7.45, 7., 3.75, 3.65), [core, bulk, support])

    # The same frame weights apply to the atrium and its paired ventricle.
    phase = []
    for j, (v, atr) in enumerate(((lv, la), (rv, ra))):
        z = [v[core], atr[core], atr[width]]
        key = [(v[core], 20.), (v[bulk], 7.)]
        dia = temporal(3, 2*j, z, key)
        contracted = temporal(3, 2*j+1, z, [(c, -s) for c, s in key])
        phase.append((dia, contracted))

    ctr = [roi(3, h, loc, [width, bulk], [(core, 2.3), (support, 1.)])
           for h, loc in enumerate(sites)]
    ant = roi(3, 4, (3.65, 6.8, 1.25, 1.85), [core, width])
    central = roi(3, 5, (6.85, 6.15, 1.65, 2.4), [core, width])

    apical = bounded(3, [(lv[core], .76), (rv[core], .76),
                         (mid[core], -1.52), (mid[tm[axial]], 1.8),
                         (mid[tm[lateral]], -1.1),
                         (la[core], .19), (ra[core], .19)], .32)

    sources = [tm[top], floor, relief, still, ref]
    select = [(tm[top], 8.), (relief, 2.), (contact, 2.1), (support, 1.2)]
    foci = [roi(4, h, loc, sources, select) for h, loc in enumerate(
        ((6.55, 7.15, 1.45, 1.45), (6.80, 9.45, 1.35, 1.55)))]
    ctrl = roi(4, 2, (8.25, 7.05, 3.50, 3.40), sources,
               [(tm[top], 8.), (relief, 1.7), (support, 1.2)])
    pla = roi(4, 3, (9.8, 10.05, 1.65, 1.65), [core, width])
    sept = roi(4, 4, (6.75, 6.65, 1.5, 1.05), [wall, width])
    wallref = roi(4, 5, (6.85, 7., 2.3, 3.1), [wall, width])

    aterms = [(ctrl[tm[top]], -1.22), (ctrl[floor], -.98),
              (ctrl[relief], -.31), (ctrl[still], -.48),
              (sept[wall], .19), (wallref[wall], -.19)]
    for f in foci:
        aterms += [(f[tm[top]], .61), (f[floor], .49),
                   (f[relief], .155), (f[still], .24)]
    as_score = linear(4, aterms, -.028)

    ld, ls = phase[0]
    rd, rs = phase[1]
    mr_ap = linear(4, [
        (ls[la[core]], 1.05), (ld[lv[core]], -.68),
        (rs[ra[core]], -.37),
        (ctr[2][width], .73), (ctr[0][width], -.39), (ctr[3][width], -.34),
        (la[bulk], .76), (lv[bulk], .24), (field[bulk], -1.)], -.018)
    mr_long = linear(4, [
        (pla[core], 1.18), (central[core], -.80), (field[core], -.38),
        (pla[width], .62), (central[width], -.62)], -.02)
    tr_ap = linear(4, [
        (rs[ra[core]], 1.18), (ls[la[core]], -1.18),
        (rd[rv[core]], .95), (ld[lv[core]], -.95),
        (ctr[1][width], .56), (ctr[0][width], -.56),
        (ctr[3][width], .57), (ctr[2][width], -.57),
        (ld[lv[core]], .22), (ls[lv[core]], -.22),
        (rd[rv[core]], -.22), (rs[rv[core]], .22)], .045)
    tr_long = linear(4, [
        (ant[width], .62), (central[width], -.62),
        (ant[core], .55), (field[core], -.55)], .025)

    alpha = linear(5, [(apical, .65)], .26)
    md = linear(5, [(mr_ap, 1.), (mr_long, -1.)])
    td = linear(5, [(tr_ap, 1.), (tr_long, -1.)])
    mr_mix = product(6, alpha, md)
    tr_mix = product(6, alpha, td)
    mr_score = linear(7, [(mr_long, 1.), (mr_mix, 1.)])
    tr_score = linear(7, [(tr_long, 1.), (tr_mix, 1.)])

    scores = [as_score, mr_score, tr_score]
    consensus = temporal(8, 0, scores)
    q = bounded(8, [(field[support], .85)], .10)
    outputs = [product(9, consensus[c], q) for c in scores]
    for name, c in zip(("as", "mr", "tr"), outputs):
        a = zero(f"heads.{name}.weight", 2, 384)
        a[:, c] = (-1., 1.)
        zero(f"heads.{name}.bias", 2)
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `as`: balanced accuracy 0.472 (chance 0.500), accuracy 0.472
AUROC of your `moderate_plus` probability: 0.421 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.852                          95
moderate_plus      0.093                          13
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              46             8
moderate_plus               49             5

Output `mr`: balanced accuracy 0.520 (chance 0.500), accuracy 0.520
AUROC of your `moderate_plus` probability: 0.498 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.550                         106
moderate_plus      0.490                          94
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              55            45
moderate_plus               51            49

Output `tr`: balanced accuracy 0.510 (chance 0.500), accuracy 0.510
AUROC of your `moderate_plus` probability: 0.504 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.306                          29
moderate_plus      0.714                          69
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              15            34
moderate_plus               14            35
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # The phase lookup uses descriptive variable names; only the rejected
    # identifier has been renamed. The weight construction is unchanged.
    # These are research heuristics, not validated clinical severity grades.
    w = {}

    def zero(name, *shape):
        w[name] = np.zeros(shape, np.float32)
        return w[name]

    ps = zero("pos_spatial", 196, 384)
    pt = zero("pos_temporal", 16, 384)
    pe = zero("patch_embed.weight", 384, 256)
    zero("patch_embed.bias", 384)
    for i in range(12):
        p = f"blocks.{i}."
        for kind in ("temporal", "spatial"):
            a = p + "attn_" + kind + "."
            zero(a + "qkv.weight", 1152, 384)
            zero(a + "qkv.bias", 1152)
            zero(a + "proj.weight", 384, 384)
            zero(a + "proj.bias", 384)
        zero(p + "fc1.weight", 1536, 384)
        zero(p + "fc1.bias", 1536)
        zero(p + "fc2.weight", 384, 1536)
        zero(p + "fc2.bias", 384)

    next_c = 0

    def channel():
        nonlocal next_c
        c = next_c
        next_c += 1
        assert next_c <= 384
        return c

    def channels(n):
        return [channel() for _ in range(n)]

    u = (np.arange(16) - 7.5) / 8
    y, x = np.meshgrid(u, u, indexing="ij")
    r = np.hypot(x, y)

    def kernel(z, dc=False):
        z = np.asarray(z, dtype=np.float64)
        if dc:
            z = z / z.sum()
        else:
            z = z - z.mean()
            z = z / np.maximum(z, 0).sum()
        c = channel()
        pe[c] = z.ravel()
        return c

    m = kernel(np.ones_like(x), True)
    tiles = []
    for iy in range(4):
        for ix in range(4):
            z = np.zeros((16, 16))
            z[4*iy:4*iy+4, 4*ix:4*ix+4] = 1
            tiles.append(kernel(z, True))
    quad = [kernel(a & b, True) for a in (y < 0, y > 0)
            for b in (x < 0, x > 0)]
    edge, ridge, arc = [], [], []
    for th in np.arange(4)*np.pi/4:
        n = x*np.cos(th) + y*np.sin(th)
        t = y*np.cos(th) - x*np.sin(th)
        edge.append(kernel(np.tanh(4*n)))
        ridge.append(kernel(np.exp(-(n/.24)**2)))
        arc.append(kernel(np.exp(-((n-.8*t*t+.23)/.22)**2)))
    ring = [kernel(np.exp(-((r-.65)/.19)**2)), kernel(np.exp(-(r/.43)**2))]
    tex = [kernel(np.cos(np.pi*f*d)*np.exp(-1.7*r*r))
           for d in (x, y, (x+y)/np.sqrt(2), (x-y)/np.sqrt(2)) for f in (3, 5)]

    # Soft sector prior: darkness alone should not exclude chamber interiors.
    gy, gx = np.indices((14, 14), dtype=float).reshape(2, -1) + .5
    py, px, yy, xx, sector = channels(5)
    spill = np.maximum(np.abs(gx-7) - (.78*gy + 1.), 0)
    corner = np.maximum(np.hypot((gx-7)*.80, gy)-13.75, 0)
    for c, v in ((py, gy-7), (px, gx-7), (yy, (gy-7)**2),
                 (xx, (gx-7)**2), (sector, -1.6*spill**2-1.4*corner**2)):
        ps[:, c] = v
    clock = channels(16)
    pt[np.arange(16), clock] = 1

    def att(i, kind, h):
        p = f"blocks.{i}.attn_{kind}."
        a, b = w[p+"qkv.weight"], w[p+"qkv.bias"]
        j = 64*h
        return (a[j:j+64], b[j:j+64], a[384+j:448+j],
                a[768+j:832+j], w[p+"proj.weight"][:, j:j+64])

    def route(a, pairs):
        for j, (src, dst) in enumerate(pairs):
            a[3][j, src] = 1
            a[4][dst, j] = 1

    def fixed(i, kind, h, key, pairs):
        a = att(i, kind, h)
        a[1][0] = 8
        for c, v in key:
            a[2][0, c] += v
        route(a, pairs)

    def bank(src):
        return {c: channel() for c in src}

    def temporal(i, h, src, key=()):
        b = bank(src)
        fixed(i, "temporal", h, key, b.items())
        return b

    def local(i, h, sy, sx, src, key=()):
        b = bank(src)
        a = att(i, "spatial", h)
        a[0][0, py], a[0][1, px] = 8/sy**2, 8/sx**2
        a[2][0, py] = a[2][1, px] = 1
        a[1][2] = 8
        a[2][2, yy], a[2][2, xx] = -.5/sy**2, -.5/sx**2
        a[2][2, sector] = 1
        for c, v in key:
            a[2][2, c] += v
        route(a, b.items())
        return b

    def roi(i, h, loc, src, key=()):
        cy, cx, sy, sx = loc
        k = [(sector, 1), (py, (cy-7)/sy**2), (px, (cx-7)/sx**2),
             (yy, -.5/sy**2), (xx, -.5/sx**2)] + list(key)
        b = bank(src)
        fixed(i, "spatial", h, k, b.items())
        return b

    used = [0]*12

    def neuron(i, dst, terms, bias, gain, out):
        p = f"blocks.{i}."
        j = used[i]
        used[i] += 1
        for c, v in terms:
            w[p+"fc1.weight"][j, c] += gain*v
        w[p+"fc1.bias"][j] = gain*bias
        w[p+"fc2.weight"][dst, j] = out

    def ramp(i, dst, terms, bias=0., amp=1.):
        neuron(i, dst, terms, bias, 12., amp/12)
        neuron(i, dst, terms, bias-1., 12., -amp/12)

    def bounded(i, terms, bias=0.):
        c = channel()
        ramp(i, c, terms, bias)
        return c

    def mag(i, dst, terms, amp):
        for s in (-1, 1):
            neuron(i, dst, terms, 0., s*48., amp/48)

    def linear(i, terms, bias=0.):
        c = channel()
        neuron(i, c, terms, bias, 1., 1.)
        neuron(i, c, terms, bias, -1., -1.)
        return c

    def product(i, a, b):
        c = channel()
        k = .22
        z = 1/(4*np.sqrt(2/np.pi)*k*k)
        for side in (-1, 1):
            for s in (-1, 1):
                neuron(i, c, [(a, 1), (b, side)], 0., s*k, side*z)
        return c

    # Pool across the cycle and compare with the preceding frame.
    raw = [m] + quad + edge
    avg = temporal(0, 0, raw)
    prev = bank(raw)
    a = att(0, "temporal", 1)
    for t in range(16):
        a[0][max(0, t-1), clock[t]] = 8*18
        a[2][t, clock[t]] = 1
    route(a, prev.items())
    ref = local(0, 0, 1.65, 4.25, [avg[m]], [(avg[m], 8.5)])[avg[m]]
    ambient = local(0, 1, 2.15, 2.15, [avg[m]])[avg[m]]

    blood, mott, detail, axial, lateral, grain = channels(6)
    for q in tiles:
        ramp(0, blood, [(ref, 4.8), (ambient, 1.3), (q, -10.)],
             .50, 1/16)
    support = bounded(0, [(ref, 5.6), (ambient, 1.7)], -.33)
    top = channel()
    neuron(0, top, [(m, 1)], 0., 1., 1.)
    neuron(0, top, [(m, 1)], 0., -1., -1.)
    for q in tiles:
        neuron(0, top, [(q, 1), (m, -1)], 0., 60., 2.8/(16*60))
    for group, g in ((quad, .64), (edge, .36)):
        for c in group:
            mag(0, mott, [(c, 1), (avg[c], -1)], .65*g/len(group))
            mag(0, mott, [(c, 1), (prev[c], -1)], .35*g/len(group))
    for group, dst in ((ridge+arc+ring, detail), (tex, grain),
                       ([edge[0], ridge[0]], axial),
                       ([edge[2], ridge[2]], lateral)):
        for c in group:
            mag(0, dst, [(c, 1)], 1/len(group))

    tm = temporal(1, 0, [top, blood, mott, detail, grain, axial, lateral])
    floor = temporal(1, 1, [top], [(top, -11.)])[top]
    ceil = temporal(1, 2, [top], [(top, 11.)])[top]
    near = local(1, 0, .87, .87, [blood, tm[top]])
    wide = local(1, 1, 1.95, 1.95, [blood, tm[blood], tm[mott], tm[top]])
    cross = local(1, 2, .76, 2.05, [blood])[blood]
    core = bounded(1, [(blood, .61), (near[blood], .64), (support, .33)], -.48)
    width = bounded(1, [(blood, .31), (cross, .94), (support, .30)], -.45)
    bulk = bounded(1, [(near[blood], .38), (wide[blood], .91),
                       (support, .30)], -.50)
    contact = bounded(1, [(wide[tm[blood]], 2.2), (support, .42)], -.58)
    relief = bounded(1, [(tm[top], 2.9), (wide[tm[top]], -2.9),
                         (tm[detail], 1.5), (tm[grain], 1.1)], .10)
    still = linear(1, [(wide[tm[mott]], 6.5), (tm[mott], -6.5),
                       (ceil, -.60), (floor, .60)])
    wall = bounded(1, [(blood, -.60), (near[blood], -.52),
                       (support, .75)], .36)

    sites = [(5.75, 8.7, 2.05, 1.85), (5.95, 4.45, 1.9, 1.65),
             (10.45, 8.95, 1.85, 1.9), (10.35, 4.55, 1.9, 1.75)]
    area = [roi(2, h, loc, [core, bulk, width, support])
            for h, loc in enumerate(sites)]
    lv, rv, la, ra = area
    mid = roi(2, 4, (5.95, 6.60, 1.85, .76),
              [wall, core, tm[axial], tm[lateral]])
    field = roi(2, 5, (7.45, 7., 3.75, 3.65), [core, bulk, support])

    # The same frame weights apply to the atrium and its paired ventricle.
    phase = []
    for j, (v, atr) in enumerate(((lv, la), (rv, ra))):
        z = [v[core], atr[core], atr[width]]
        key = [(v[core], 20.), (v[bulk], 7.)]
        dia = temporal(3, 2*j, z, key)
        contracted = temporal(3, 2*j+1, z, [(c, -s) for c, s in key])
        phase.append((dia, contracted))

    ctr = [roi(3, h, loc, [width, bulk], [(core, 2.3), (support, 1.)])
           for h, loc in enumerate(sites)]
    ant = roi(3, 4, (3.65, 6.8, 1.25, 1.85), [core, width])
    central = roi(3, 5, (6.85, 6.15, 1.65, 2.4), [core, width])

    apical = bounded(3, [(lv[core], .76), (rv[core], .76),
                         (mid[core], -1.52), (mid[tm[axial]], 1.8),
                         (mid[tm[lateral]], -1.1),
                         (la[core], .19), (ra[core], .19)], .32)

    sources = [tm[top], floor, relief, still, ref]
    select = [(tm[top], 8.), (relief, 2.), (contact, 2.1), (support, 1.2)]
    foci = [roi(4, h, loc, sources, select) for h, loc in enumerate(
        ((6.55, 7.15, 1.45, 1.45), (6.80, 9.45, 1.35, 1.55)))]
    ctrl = roi(4, 2, (8.25, 7.05, 3.50, 3.40), sources,
               [(tm[top], 8.), (relief, 1.7), (support, 1.2)])
    pla = roi(4, 3, (9.8, 10.05, 1.65, 1.65), [core, width])
    sept = roi(4, 4, (6.75, 6.65, 1.5, 1.05), [wall, width])
    wallref = roi(4, 5, (6.85, 7., 2.3, 3.1), [wall, width])

    aterms = [(ctrl[tm[top]], -1.22), (ctrl[floor], -.98),
              (ctrl[relief], -.31), (ctrl[still], -.48),
              (sept[wall], .19), (wallref[wall], -.19)]
    for f in foci:
        aterms += [(f[tm[top]], .61), (f[floor], .49),
                   (f[relief], .155), (f[still], .24)]
    as_score = linear(4, aterms, -.028)

    ld, ls = phase[0]
    rd, rs = phase[1]
    mr_ap = linear(4, [
        (ls[la[core]], 1.05), (ld[lv[core]], -.68),
        (rs[ra[core]], -.37),
        (ctr[2][width], .73), (ctr[0][width], -.39), (ctr[3][width], -.34),
        (la[bulk], .76), (lv[bulk], .24), (field[bulk], -1.)], -.018)
    mr_long = linear(4, [
        (pla[core], 1.18), (central[core], -.80), (field[core], -.38),
        (pla[width], .62), (central[width], -.62)], -.02)
    tr_ap = linear(4, [
        (rs[ra[core]], 1.18), (ls[la[core]], -1.18),
        (rd[rv[core]], .95), (ld[lv[core]], -.95),
        (ctr[1][width], .56), (ctr[0][width], -.56),
        (ctr[3][width], .57), (ctr[2][width], -.57),
        (ld[lv[core]], .22), (ls[lv[core]], -.22),
        (rd[rv[core]], -.22), (rs[rv[core]], .22)], .045)
    tr_long = linear(4, [
        (ant[width], .62), (central[width], -.62),
        (ant[core], .55), (field[core], -.55)], .025)

    alpha = linear(5, [(apical, .65)], .26)
    md = linear(5, [(mr_ap, 1.), (mr_long, -1.)])
    td = linear(5, [(tr_ap, 1.), (tr_long, -1.)])
    mr_mix = product(6, alpha, md)
    tr_mix = product(6, alpha, td)
    mr_score = linear(7, [(mr_long, 1.), (mr_mix, 1.)])
    tr_score = linear(7, [(tr_long, 1.), (tr_mix, 1.)])

    scores = [as_score, mr_score, tr_score]
    consensus = temporal(8, 0, scores)
    q = bounded(8, [(field[support], .85)], .10)
    outputs = [product(9, consensus[c], q) for c in scores]
    for name, c in zip(("as", "mr", "tr"), outputs):
        a = zero(f"heads.{name}.weight", 2, 384)
        a[:, c] = (-1., 1.)
        zero(f"heads.{name}.bias", 2)
    return w
```

</details>

## Round 2

<details><summary>Prompt</summary>

Results of round 1 (you have 4 more revision(s) after this one).

We ran the network from your last reply on 200 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `as`: balanced accuracy 0.472 (chance 0.500), accuracy 0.472
AUROC of your `moderate_plus` probability: 0.421 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.852                          95
moderate_plus      0.093                          13
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              46             8
moderate_plus               49             5

Output `mr`: balanced accuracy 0.520 (chance 0.500), accuracy 0.520
AUROC of your `moderate_plus` probability: 0.498 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.550                         106
moderate_plus      0.490                          94
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              55            45
moderate_plus               51            49

Output `tr`: balanced accuracy 0.510 (chance 0.500), accuracy 0.510
AUROC of your `moderate_plus` probability: 0.504 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.306                          29
moderate_plus      0.714                          69
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              15            34
moderate_plus               14            35

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # Research heuristic, not a validated severity grader. Rather than assume
    # one valve location, AS compares focal reflectors with a broader search
    # and checks for downstream shadow. MR/TR use recentered chamber regions:
    # a cavity counts as wide only if dark blood extends on BOTH sides.
    w = {}

    def zero(name, *shape):
        w[name] = np.zeros(shape, dtype=np.float32)
        return w[name]

    ps = zero("pos_spatial", 196, 384)
    pt = zero("pos_temporal", 16, 384)
    pe = zero("patch_embed.weight", 384, 256)
    zero("patch_embed.bias", 384)
    for i in range(12):
        p = f"blocks.{i}."
        for kind in ("temporal", "spatial"):
            s = p + "attn_" + kind + "."
            zero(s + "qkv.weight", 1152, 384)
            zero(s + "qkv.bias", 1152)
            zero(s + "proj.weight", 384, 384)
            zero(s + "proj.bias", 384)
        zero(p + "fc1.weight", 1536, 384)
        zero(p + "fc1.bias", 1536)
        zero(p + "fc2.weight", 384, 1536)
        zero(p + "fc2.bias", 384)

    cursor = 0

    def channel():
        nonlocal cursor
        c = cursor
        cursor += 1
        assert cursor <= 384
        return c

    def channels(n):
        return [channel() for _ in range(n)]

    u = (np.arange(16) - 7.5) / 8
    y, x = np.meshgrid(u, u, indexing="ij")
    r = np.hypot(x, y)

    def kernel(z, dc=False):
        z = np.asarray(z, dtype=np.float64)
        if dc:
            z = z / z.sum()
        else:
            z = z - z.mean()
            z = z / np.maximum(z, 0).sum()
        c = channel()
        pe[c] = z.ravel()
        return c

    mean = kernel(np.ones_like(x), True)
    tiles = []
    for iy in range(4):
        for ix in range(4):
            z = np.zeros_like(x)
            z[4*iy:4*iy+4, 4*ix:4*ix+4] = 1
            tiles.append(kernel(z, True))
    quad = [kernel(a & b, True) for a in (y < 0, y > 0)
            for b in (x < 0, x > 0)]
    edge, line, arc = [], [], []
    for th in np.arange(4) * np.pi / 4:
        n = x*np.cos(th) + y*np.sin(th)
        t = y*np.cos(th) - x*np.sin(th)
        edge.append(kernel(np.tanh(4*n)))
        line.append(kernel(np.exp(-(n/.24)**2)))
        arc.append(kernel(np.exp(-((n-.8*t*t+.23)/.22)**2)))
    ring = [kernel(np.exp(-((r-.65)/.19)**2)), kernel(np.exp(-(r/.43)**2))]
    tex = [kernel(np.cos(np.pi*f*d)*np.exp(-1.7*r*r))
           for d in (x, y, (x+y)/np.sqrt(2), (x-y)/np.sqrt(2))
           for f in (3, 5)]

    gy, gx = np.indices((14, 14), dtype=float).reshape(2, -1) + .5
    py, px, yy, xx, sector = channels(5)
    spill = np.maximum(np.abs(gx-7) - (.78*gy+1.), 0)
    corner = np.maximum(np.hypot(.80*(gx-7), gy)-13.75, 0)
    for c, val in ((py, gy-7), (px, gx-7), (yy, (gy-7)**2),
                   (xx, (gx-7)**2), (sector, -1.6*spill**2-1.4*corner**2)):
        ps[:, c] = val
    clock = channels(16)
    pt[np.arange(16), clock] = 1

    def attention(i, kind, h):
        p = f"blocks.{i}.attn_{kind}."
        a = w[p+"qkv.weight"]
        j = 64*h
        return (a[j:j+64], w[p+"qkv.bias"][j:j+64], a[384+j:448+j],
                a[768+j:832+j], w[p+"proj.weight"][:, j:j+64])

    def route(a, src):
        b = {}
        for j, c in enumerate(src):
            d = channel()
            a[3][j, c] = a[4][d, j] = 1
            b[c] = d
        return b

    def fixed(i, kind, h, src, keys=()):
        a = attention(i, kind, h)
        a[1][0] = 8
        for c, v in keys:
            a[2][0, c] += v
        return route(a, src)

    def temporal(i, h, src, keys=()):
        return fixed(i, "temporal", h, src, keys)

    def gaussian(i, h, src, cy, cx, sy, sx, keys=(),
                 qy=None, qx=None, fy=0., fx=0.):
        # Center in patch coordinates is (cy + fy*token[qy],
        # cx + fx*token[qx]); key-independent terms cancel in softmax.
        a = attention(i, "spatial", h)
        a[1][0] = 8*(cy-7)/sy**2
        a[1][1] = 8*(cx-7)/sx**2
        if qy is not None:
            a[0][0, qy] = 8*fy/sy**2
        if qx is not None:
            a[0][1, qx] = 8*fx/sx**2
        a[2][0, py] = a[2][1, px] = 1
        a[1][2] = 8
        a[2][2, yy], a[2][2, xx] = -.5/sy**2, -.5/sx**2
        a[2][2, sector] = 1
        for c, v in keys:
            a[2][2, c] += v
        return route(a, src)

    def local(i, h, src, sy, sx, keys=(), dy=0., dx=0., fan=1.):
        return gaussian(i, h, src, 7+dy, 7+dx, sy, sx, keys,
                        py, px, 1., fan)

    used = [0]*12

    def neuron(i, dst, terms, bias, gain, out):
        j = used[i]
        used[i] += 1
        p = f"blocks.{i}."
        for c, v in terms:
            w[p+"fc1.weight"][j, c] += gain*v
        w[p+"fc1.bias"][j] = gain*bias
        w[p+"fc2.weight"][dst, j] = out

    def ramp(i, dst, terms, bias=0., amp=1.):
        neuron(i, dst, terms, bias, 12., amp/12)
        neuron(i, dst, terms, bias-1., 12., -amp/12)

    def bounded(i, terms, bias=0.):
        c = channel()
        ramp(i, c, terms, bias)
        return c

    def linear(i, terms, bias=0.):
        c = channel()
        neuron(i, c, terms, bias, 1., 1.)
        neuron(i, c, terms, bias, -1., -1.)
        return c

    def mag(i, dst, terms, amp):
        for s in (-1, 1):
            neuron(i, dst, terms, 0., s*48., amp/48)

    def product(i, a, b):
        c = channel()
        k = .22
        z = 1/(4*np.sqrt(2/np.pi)*k*k)
        for side in (-1, 1):
            for s in (-1, 1):
                neuron(i, c, [(a, 1), (b, side)], 0., s*k, side*z)
        return c

    raw = [mean] + quad + edge
    avg = temporal(0, 0, raw)
    a = attention(0, "temporal", 1)
    for t in range(16):
        a[0][max(0, t-1), clock[t]] = 144
        a[2][t, clock[t]] = 1
    prev = route(a, raw)
    am = avg[mean]
    tissue = local(0, 0, [am], 1.6, 4.1, [(am, 8.5)])[am]
    dim = local(0, 1, [am], 1.7, 3.3, [(am, -5.)])[am]
    ambient = local(0, 2, [am], 2., 2.)[am]

    blood = channel()
    for q in tiles:
        ramp(0, blood, [(tissue, 4.5), (dim, 2.7), (q, -9.)], .66, 1/16)
    support = bounded(0, [(tissue, 5.6), (ambient, 1.7)], -.33)
    top = linear(0, [(mean, 1.)])
    for q in tiles:
        neuron(0, top, [(q, 1), (mean, -1)], 0., 60., 2.8/(16*60))
    motion, detail, vert, horiz, grain = channels(5)
    for group, weight in ((quad, .64), (edge, .36)):
        for c in group:
            mag(0, motion, [(c, 1), (avg[c], -1)], .65*weight/len(group))
            mag(0, motion, [(c, 1), (prev[c], -1)], .35*weight/len(group))
    for group, dst in ((line+arc+ring, detail), (tex, grain),
                       ([edge[0], line[0]], vert), ([edge[2], line[2]], horiz)):
        for c in group:
            mag(0, dst, [(c, 1)], 1/len(group))

    tm = temporal(1, 0, [top, blood, detail, grain, vert, horiz, motion])
    floor = temporal(1, 1, [top], [(top, -11.)])[top]
    ceil = temporal(1, 2, [top], [(top, 11.)])[top]
    near = local(1, 0, [blood], .80, .80)[blood]
    wide = local(1, 1, [blood, tm[blood], tm[motion], tm[top]], 1.95, 1.95)
    # Compare a narrow strip downstream of a reflector with tissue at the
    # SAME downstream depth. The lateral offset fans out from the probe.
    stripe = local(1, 2, [am], 1.0, .68, dy=2.2, fan=1.19)[am]
    flank = local(1, 3, [am], 1.0, 2.45, dy=2.2, fan=1.19)[am]
    shadow = linear(1, [(flank, 1.), (stripe, -1.)])
    core = bounded(1, [(blood, .64), (near, .66), (support, .32)], -.48)
    bulk = bounded(1, [(near, .47), (wide[blood], .87), (support, .32)], -.53)
    contact = bounded(1, [(wide[tm[blood]], 2.2), (support, .42)], -.58)
    relief = bounded(1, [(tm[top], 2.9), (wide[tm[top]], -2.9),
                         (tm[detail], 1.5), (tm[grain], 1.1)], .10)
    still = linear(1, [(wide[tm[motion]], 6.5), (tm[motion], -6.5),
                       (ceil, -.6), (floor, .6)])
    wall = bounded(1, [(blood, -.60), (near, -.52), (support, .75)], .36)

    mean_core = temporal(2, 0, [core])[core]
    left = local(2, 0, [core], .76, .72, dx=-1.65)[core]
    right = local(2, 1, [core], .76, .72, dx=1.65)[core]
    up = local(2, 2, [core], .72, .76, dy=-1.5)[core]
    down = local(2, 3, [core], .72, .76, dy=1.5)[core]

    def extent(a, b):
        # Smooth minimum of the two offset samples plus center occupancy.
        c = linear(2, [(a, .40), (b, .40), (core, .20)])
        mag(2, c, [(a, 1.), (b, -1.)], -.40)
        return c

    breadth, length = extent(left, right), extent(up, down)
    sites = [(5.65, 8.70, 2.05, 1.80), (5.95, 4.40, 1.95, 1.68),
             (10.45, 8.95, 1.80, 1.92), (10.35, 4.50, 1.85, 1.80)]
    centers = [gaussian(3, h, [py, px], *site,
                        keys=[(mean_core, 4.0), (support, 1.5)])
               for h, site in enumerate(sites)]
    mid = gaussian(3, 4, [core, tm[vert], tm[horiz], wall],
                   6.05, 6.65, 1.8, .76)
    field = gaussian(3, 5, [core, bulk, breadth, length, support],
                     7.40, 7., 3.7, 3.65)

    areas = []
    for h, ((cy, cx, sy, sx), cen) in enumerate(zip(sites, centers)):
        f = .70
        areas.append(gaussian(
            4, h, [core, bulk, breadth, length, support],
            7+(1-f)*(cy-7), 7+(1-f)*(cx-7), sy, sx,
            [(support, .55)], cen[py], cen[px], f, f))
    lv, rv, la, ra = areas
    ant = gaussian(4, 4, [core, bulk, breadth], 3.65, 6.85, 1.28, 1.85)
    central = gaussian(4, 5, [core, bulk, breadth], 6.85, 6.15, 1.65, 2.40)
    apical = bounded(4, [(lv[core], .74), (rv[core], .74),
                         (mid[core], -1.48), (mid[tm[vert]], 1.7),
                         (mid[tm[horiz]], -1.05),
                         (la[core], .19), (ra[core], .19)], .30)

    # Determine phases from the ventricular cavity, not frame indices.
    phase, phase_keys = [], []
    for j, (v, atr) in enumerate(((lv, la), (rv, ra))):
        keys = [(v[core], 18.), (v[bulk], 8.)]
        phase_keys.append(keys)
        src = [v[core], v[breadth], atr[core], atr[breadth], atr[length]]
        filled = temporal(5, 2*j, src, keys)
        empty = temporal(5, 2*j+1, src, [(c, -s) for c, s in keys])
        phase.append((filled, empty))
    ld, ls = phase[0]
    rd, rs = phase[1]

    calc_src = [tm[top], floor, tissue, relief, still, shadow]
    cand = [(tm[top], 8.), (relief, 2.), (contact, 2.1), (support, 1.2)]
    foci = [gaussian(5, h, calc_src, *loc, keys=cand)
            for h, loc in enumerate(((6.55, 7.15, 1.45, 1.45),
                                     (6.80, 9.45, 1.35, 1.55)))]
    broad = gaussian(5, 2, calc_src, 8.25, 7.05, 3.50, 3.40,
                     keys=[(tm[top], 8.), (relief, 1.7), (support, 1.2)])
    pla = gaussian(5, 3, [core, bulk, breadth], 9.85, 10.05, 1.65, 1.65)
    # Track the vertical center of bright structures near each AV junction.
    av_y = [gaussian(5, 4+j, [py], 8.1, cx, 1.30, 1.45,
                     keys=[(top, 7.5), (tm[top], -2.5), (contact, 1.2)])[py]
            for j, cx in enumerate((8.75, 4.55))]
    travel = []
    for j, c in enumerate(av_y):
        k = phase_keys[j]
        deep = temporal(6, 2*j, [c], k)[c]
        shallow = temporal(6, 2*j+1, [c], [(a, -b) for a, b in k])[c]
        travel.append(linear(6, [(deep, 1.), (shallow, -1.)]))

    # A fixed central ROI can contain septum rather than aortic valve.
    # Preserve evidence from a bright persistent candidate outside it.
    at = [(broad[tm[top]], 1.05), (broad[floor], .88),
          (broad[relief], .23), (broad[still], .38)]
    for f in foci:
        at += [(f[tm[top]], -.525), (f[floor], -.44),
               (f[relief], -.115), (f[still], -.19)]
    at += [(broad[floor], .46), (broad[tissue], -.46),
           (broad[shadow], 1.35), (mid[wall], .10),
           (field[bulk], .11), (lv[bulk], -.11)]
    as_score = linear(6, at, -.155)

    # MR: spacious LA during ventricular contraction, with smaller
    # contributions from LV volume loading and relative atrial breadth.
    mr_ap = linear(6, [
        (ls[la[core]], 1.28), (ld[lv[core]], -.91),
        (field[core], -.37),
        (la[bulk], .70), (lv[bulk], .22), (field[bulk], -.92),
        (ls[la[breadth]], .53), (ld[lv[breadth]], -.31),
        (ra[breadth], -.22),
        (ls[la[length]], .20), (field[length], -.20)], -.034)
    mr_long = linear(6, [
        (pla[core], .95), (central[core], -.55), (field[core], -.40),
        (pla[breadth], .72), (central[breadth], -.42),
        (field[breadth], -.30)], -.024)

    # TR: enlargement on both sides of the tricuspid valve, measured
    # against the left chambers and the field, not RA divided by RV.
    tr_ap = linear(6, [
        (rs[ra[core]], .98), (ls[la[core]], -.68), (field[core], -.30),
        (rd[rv[breadth]], .95), (ld[lv[breadth]], -.95),
        (rs[ra[breadth]], .60), (ls[la[breadth]], -.60),
        (rv[bulk], .35), (ra[bulk], .35), (field[bulk], -.70),
        (rd[rv[core]], -.16), (rs[rv[core]], .16),
        (ld[lv[core]], .16), (ls[lv[core]], -.16)], -.040)
    tr_long = linear(6, [
        (ant[breadth], .75), (central[breadth], -.60),
        (field[breadth], -.15),
        (ant[core], .45), (field[core], -.45)], -.015)

    alpha = linear(7, [(apical, .62)], .30)
    md = linear(7, [(mr_ap, 1.), (mr_long, -1.)])
    td = linear(7, [(tr_ap, 1.), (tr_long, -1.),
                    (travel[0], .28), (travel[1], -.28)])
    mm = product(8, alpha, md)
    mt = product(8, alpha, td)
    mr_score = linear(9, [(mr_long, 1.), (mm, 1.)])
    tr_score = linear(9, [(tr_long, 1.), (mt, 1.)])

    scores = [as_score, mr_score, tr_score]
    consensus = temporal(10, 0, scores)
    quality = bounded(10, [(field[support], .83)], .14)
    for name, s in zip(("as", "mr", "tr"), scores):
        c = product(11, consensus[s], quality)
        a = zero(f"heads.{name}.weight", 2, 384)
        a[:, c] = (-1., 1.)
        zero(f"heads.{name}.bias", 2)
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `as`: balanced accuracy 0.491 (chance 0.500), accuracy 0.491
AUROC of your `moderate_plus` probability: 0.516 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.407                          45
moderate_plus      0.574                          63
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              22            32
moderate_plus               23            31

Output `mr`: balanced accuracy 0.510 (chance 0.500), accuracy 0.510
AUROC of your `moderate_plus` probability: 0.486 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.560                         110
moderate_plus      0.460                          90
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              56            44
moderate_plus               54            46

Output `tr`: balanced accuracy 0.500 (chance 0.500), accuracy 0.500
AUROC of your `moderate_plus` probability: 0.475 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.367                          36
moderate_plus      0.633                          62
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              18            31
moderate_plus               18            31
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # Research heuristic, not a validated severity grader. Rather than assume
    # one valve location, AS compares focal reflectors with a broader search
    # and checks for downstream shadow. MR/TR use recentered chamber regions:
    # a cavity counts as wide only if dark blood extends on BOTH sides.
    w = {}

    def zero(name, *shape):
        w[name] = np.zeros(shape, dtype=np.float32)
        return w[name]

    ps = zero("pos_spatial", 196, 384)
    pt = zero("pos_temporal", 16, 384)
    pe = zero("patch_embed.weight", 384, 256)
    zero("patch_embed.bias", 384)
    for i in range(12):
        p = f"blocks.{i}."
        for kind in ("temporal", "spatial"):
            s = p + "attn_" + kind + "."
            zero(s + "qkv.weight", 1152, 384)
            zero(s + "qkv.bias", 1152)
            zero(s + "proj.weight", 384, 384)
            zero(s + "proj.bias", 384)
        zero(p + "fc1.weight", 1536, 384)
        zero(p + "fc1.bias", 1536)
        zero(p + "fc2.weight", 384, 1536)
        zero(p + "fc2.bias", 384)

    cursor = 0

    def channel():
        nonlocal cursor
        c = cursor
        cursor += 1
        assert cursor <= 384
        return c

    def channels(n):
        return [channel() for _ in range(n)]

    u = (np.arange(16) - 7.5) / 8
    y, x = np.meshgrid(u, u, indexing="ij")
    r = np.hypot(x, y)

    def kernel(z, dc=False):
        z = np.asarray(z, dtype=np.float64)
        if dc:
            z = z / z.sum()
        else:
            z = z - z.mean()
            z = z / np.maximum(z, 0).sum()
        c = channel()
        pe[c] = z.ravel()
        return c

    mean = kernel(np.ones_like(x), True)
    tiles = []
    for iy in range(4):
        for ix in range(4):
            z = np.zeros_like(x)
            z[4*iy:4*iy+4, 4*ix:4*ix+4] = 1
            tiles.append(kernel(z, True))
    quad = [kernel(a & b, True) for a in (y < 0, y > 0)
            for b in (x < 0, x > 0)]
    edge, line, arc = [], [], []
    for th in np.arange(4) * np.pi / 4:
        n = x*np.cos(th) + y*np.sin(th)
        t = y*np.cos(th) - x*np.sin(th)
        edge.append(kernel(np.tanh(4*n)))
        line.append(kernel(np.exp(-(n/.24)**2)))
        arc.append(kernel(np.exp(-((n-.8*t*t+.23)/.22)**2)))
    ring = [kernel(np.exp(-((r-.65)/.19)**2)), kernel(np.exp(-(r/.43)**2))]
    tex = [kernel(np.cos(np.pi*f*d)*np.exp(-1.7*r*r))
           for d in (x, y, (x+y)/np.sqrt(2), (x-y)/np.sqrt(2))
           for f in (3, 5)]

    gy, gx = np.indices((14, 14), dtype=float).reshape(2, -1) + .5
    py, px, yy, xx, sector = channels(5)
    spill = np.maximum(np.abs(gx-7) - (.78*gy+1.), 0)
    corner = np.maximum(np.hypot(.80*(gx-7), gy)-13.75, 0)
    for c, val in ((py, gy-7), (px, gx-7), (yy, (gy-7)**2),
                   (xx, (gx-7)**2), (sector, -1.6*spill**2-1.4*corner**2)):
        ps[:, c] = val
    clock = channels(16)
    pt[np.arange(16), clock] = 1

    def attention(i, kind, h):
        p = f"blocks.{i}.attn_{kind}."
        a = w[p+"qkv.weight"]
        j = 64*h
        return (a[j:j+64], w[p+"qkv.bias"][j:j+64], a[384+j:448+j],
                a[768+j:832+j], w[p+"proj.weight"][:, j:j+64])

    def route(a, src):
        b = {}
        for j, c in enumerate(src):
            d = channel()
            a[3][j, c] = a[4][d, j] = 1
            b[c] = d
        return b

    def fixed(i, kind, h, src, keys=()):
        a = attention(i, kind, h)
        a[1][0] = 8
        for c, v in keys:
            a[2][0, c] += v
        return route(a, src)

    def temporal(i, h, src, keys=()):
        return fixed(i, "temporal", h, src, keys)

    def gaussian(i, h, src, cy, cx, sy, sx, keys=(),
                 qy=None, qx=None, fy=0., fx=0.):
        # Center in patch coordinates is (cy + fy*token[qy],
        # cx + fx*token[qx]); key-independent terms cancel in softmax.
        a = attention(i, "spatial", h)
        a[1][0] = 8*(cy-7)/sy**2
        a[1][1] = 8*(cx-7)/sx**2
        if qy is not None:
            a[0][0, qy] = 8*fy/sy**2
        if qx is not None:
            a[0][1, qx] = 8*fx/sx**2
        a[2][0, py] = a[2][1, px] = 1
        a[1][2] = 8
        a[2][2, yy], a[2][2, xx] = -.5/sy**2, -.5/sx**2
        a[2][2, sector] = 1
        for c, v in keys:
            a[2][2, c] += v
        return route(a, src)

    def local(i, h, src, sy, sx, keys=(), dy=0., dx=0., fan=1.):
        return gaussian(i, h, src, 7+dy, 7+dx, sy, sx, keys,
                        py, px, 1., fan)

    used = [0]*12

    def neuron(i, dst, terms, bias, gain, out):
        j = used[i]
        used[i] += 1
        p = f"blocks.{i}."
        for c, v in terms:
            w[p+"fc1.weight"][j, c] += gain*v
        w[p+"fc1.bias"][j] = gain*bias
        w[p+"fc2.weight"][dst, j] = out

    def ramp(i, dst, terms, bias=0., amp=1.):
        neuron(i, dst, terms, bias, 12., amp/12)
        neuron(i, dst, terms, bias-1., 12., -amp/12)

    def bounded(i, terms, bias=0.):
        c = channel()
        ramp(i, c, terms, bias)
        return c

    def linear(i, terms, bias=0.):
        c = channel()
        neuron(i, c, terms, bias, 1., 1.)
        neuron(i, c, terms, bias, -1., -1.)
        return c

    def mag(i, dst, terms, amp):
        for s in (-1, 1):
            neuron(i, dst, terms, 0., s*48., amp/48)

    def product(i, a, b):
        c = channel()
        k = .22
        z = 1/(4*np.sqrt(2/np.pi)*k*k)
        for side in (-1, 1):
            for s in (-1, 1):
                neuron(i, c, [(a, 1), (b, side)], 0., s*k, side*z)
        return c

    raw = [mean] + quad + edge
    avg = temporal(0, 0, raw)
    a = attention(0, "temporal", 1)
    for t in range(16):
        a[0][max(0, t-1), clock[t]] = 144
        a[2][t, clock[t]] = 1
    prev = route(a, raw)
    am = avg[mean]
    tissue = local(0, 0, [am], 1.6, 4.1, [(am, 8.5)])[am]
    dim = local(0, 1, [am], 1.7, 3.3, [(am, -5.)])[am]
    ambient = local(0, 2, [am], 2., 2.)[am]

    blood = channel()
    for q in tiles:
        ramp(0, blood, [(tissue, 4.5), (dim, 2.7), (q, -9.)], .66, 1/16)
    support = bounded(0, [(tissue, 5.6), (ambient, 1.7)], -.33)
    top = linear(0, [(mean, 1.)])
    for q in tiles:
        neuron(0, top, [(q, 1), (mean, -1)], 0., 60., 2.8/(16*60))
    motion, detail, vert, horiz, grain = channels(5)
    for group, weight in ((quad, .64), (edge, .36)):
        for c in group:
            mag(0, motion, [(c, 1), (avg[c], -1)], .65*weight/len(group))
            mag(0, motion, [(c, 1), (prev[c], -1)], .35*weight/len(group))
    for group, dst in ((line+arc+ring, detail), (tex, grain),
                       ([edge[0], line[0]], vert), ([edge[2], line[2]], horiz)):
        for c in group:
            mag(0, dst, [(c, 1)], 1/len(group))

    tm = temporal(1, 0, [top, blood, detail, grain, vert, horiz, motion])
    floor = temporal(1, 1, [top], [(top, -11.)])[top]
    ceil = temporal(1, 2, [top], [(top, 11.)])[top]
    near = local(1, 0, [blood], .80, .80)[blood]
    wide = local(1, 1, [blood, tm[blood], tm[motion], tm[top]], 1.95, 1.95)
    # Compare a narrow strip downstream of a reflector with tissue at the
    # SAME downstream depth. The lateral offset fans out from the probe.
    stripe = local(1, 2, [am], 1.0, .68, dy=2.2, fan=1.19)[am]
    flank = local(1, 3, [am], 1.0, 2.45, dy=2.2, fan=1.19)[am]
    shadow = linear(1, [(flank, 1.), (stripe, -1.)])
    core = bounded(1, [(blood, .64), (near, .66), (support, .32)], -.48)
    bulk = bounded(1, [(near, .47), (wide[blood], .87), (support, .32)], -.53)
    contact = bounded(1, [(wide[tm[blood]], 2.2), (support, .42)], -.58)
    relief = bounded(1, [(tm[top], 2.9), (wide[tm[top]], -2.9),
                         (tm[detail], 1.5), (tm[grain], 1.1)], .10)
    still = linear(1, [(wide[tm[motion]], 6.5), (tm[motion], -6.5),
                       (ceil, -.6), (floor, .6)])
    wall = bounded(1, [(blood, -.60), (near, -.52), (support, .75)], .36)

    mean_core = temporal(2, 0, [core])[core]
    left = local(2, 0, [core], .76, .72, dx=-1.65)[core]
    right = local(2, 1, [core], .76, .72, dx=1.65)[core]
    up = local(2, 2, [core], .72, .76, dy=-1.5)[core]
    down = local(2, 3, [core], .72, .76, dy=1.5)[core]

    def extent(a, b):
        # Smooth minimum of the two offset samples plus center occupancy.
        c = linear(2, [(a, .40), (b, .40), (core, .20)])
        mag(2, c, [(a, 1.), (b, -1.)], -.40)
        return c

    breadth, length = extent(left, right), extent(up, down)
    sites = [(5.65, 8.70, 2.05, 1.80), (5.95, 4.40, 1.95, 1.68),
             (10.45, 8.95, 1.80, 1.92), (10.35, 4.50, 1.85, 1.80)]
    centers = [gaussian(3, h, [py, px], *site,
                        keys=[(mean_core, 4.0), (support, 1.5)])
               for h, site in enumerate(sites)]
    mid = gaussian(3, 4, [core, tm[vert], tm[horiz], wall],
                   6.05, 6.65, 1.8, .76)
    field = gaussian(3, 5, [core, bulk, breadth, length, support],
                     7.40, 7., 3.7, 3.65)

    areas = []
    for h, ((cy, cx, sy, sx), cen) in enumerate(zip(sites, centers)):
        f = .70
        areas.append(gaussian(
            4, h, [core, bulk, breadth, length, support],
            7+(1-f)*(cy-7), 7+(1-f)*(cx-7), sy, sx,
            [(support, .55)], cen[py], cen[px], f, f))
    lv, rv, la, ra = areas
    ant = gaussian(4, 4, [core, bulk, breadth], 3.65, 6.85, 1.28, 1.85)
    central = gaussian(4, 5, [core, bulk, breadth], 6.85, 6.15, 1.65, 2.40)
    apical = bounded(4, [(lv[core], .74), (rv[core], .74),
                         (mid[core], -1.48), (mid[tm[vert]], 1.7),
                         (mid[tm[horiz]], -1.05),
                         (la[core], .19), (ra[core], .19)], .30)

    # Determine phases from the ventricular cavity, not frame indices.
    phase, phase_keys = [], []
    for j, (v, atr) in enumerate(((lv, la), (rv, ra))):
        keys = [(v[core], 18.), (v[bulk], 8.)]
        phase_keys.append(keys)
        src = [v[core], v[breadth], atr[core], atr[breadth], atr[length]]
        filled = temporal(5, 2*j, src, keys)
        empty = temporal(5, 2*j+1, src, [(c, -s) for c, s in keys])
        phase.append((filled, empty))
    ld, ls = phase[0]
    rd, rs = phase[1]

    calc_src = [tm[top], floor, tissue, relief, still, shadow]
    cand = [(tm[top], 8.), (relief, 2.), (contact, 2.1), (support, 1.2)]
    foci = [gaussian(5, h, calc_src, *loc, keys=cand)
            for h, loc in enumerate(((6.55, 7.15, 1.45, 1.45),
                                     (6.80, 9.45, 1.35, 1.55)))]
    broad = gaussian(5, 2, calc_src, 8.25, 7.05, 3.50, 3.40,
                     keys=[(tm[top], 8.), (relief, 1.7), (support, 1.2)])
    pla = gaussian(5, 3, [core, bulk, breadth], 9.85, 10.05, 1.65, 1.65)
    # Track the vertical center of bright structures near each AV junction.
    av_y = [gaussian(5, 4+j, [py], 8.1, cx, 1.30, 1.45,
                     keys=[(top, 7.5), (tm[top], -2.5), (contact, 1.2)])[py]
            for j, cx in enumerate((8.75, 4.55))]
    travel = []
    for j, c in enumerate(av_y):
        k = phase_keys[j]
        deep = temporal(6, 2*j, [c], k)[c]
        shallow = temporal(6, 2*j+1, [c], [(a, -b) for a, b in k])[c]
        travel.append(linear(6, [(deep, 1.), (shallow, -1.)]))

    # A fixed central ROI can contain septum rather than aortic valve.
    # Preserve evidence from a bright persistent candidate outside it.
    at = [(broad[tm[top]], 1.05), (broad[floor], .88),
          (broad[relief], .23), (broad[still], .38)]
    for f in foci:
        at += [(f[tm[top]], -.525), (f[floor], -.44),
               (f[relief], -.115), (f[still], -.19)]
    at += [(broad[floor], .46), (broad[tissue], -.46),
           (broad[shadow], 1.35), (mid[wall], .10),
           (field[bulk], .11), (lv[bulk], -.11)]
    as_score = linear(6, at, -.155)

    # MR: spacious LA during ventricular contraction, with smaller
    # contributions from LV volume loading and relative atrial breadth.
    mr_ap = linear(6, [
        (ls[la[core]], 1.28), (ld[lv[core]], -.91),
        (field[core], -.37),
        (la[bulk], .70), (lv[bulk], .22), (field[bulk], -.92),
        (ls[la[breadth]], .53), (ld[lv[breadth]], -.31),
        (ra[breadth], -.22),
        (ls[la[length]], .20), (field[length], -.20)], -.034)
    mr_long = linear(6, [
        (pla[core], .95), (central[core], -.55), (field[core], -.40),
        (pla[breadth], .72), (central[breadth], -.42),
        (field[breadth], -.30)], -.024)

    # TR: enlargement on both sides of the tricuspid valve, measured
    # against the left chambers and the field, not RA divided by RV.
    tr_ap = linear(6, [
        (rs[ra[core]], .98), (ls[la[core]], -.68), (field[core], -.30),
        (rd[rv[breadth]], .95), (ld[lv[breadth]], -.95),
        (rs[ra[breadth]], .60), (ls[la[breadth]], -.60),
        (rv[bulk], .35), (ra[bulk], .35), (field[bulk], -.70),
        (rd[rv[core]], -.16), (rs[rv[core]], .16),
        (ld[lv[core]], .16), (ls[lv[core]], -.16)], -.040)
    tr_long = linear(6, [
        (ant[breadth], .75), (central[breadth], -.60),
        (field[breadth], -.15),
        (ant[core], .45), (field[core], -.45)], -.015)

    alpha = linear(7, [(apical, .62)], .30)
    md = linear(7, [(mr_ap, 1.), (mr_long, -1.)])
    td = linear(7, [(tr_ap, 1.), (tr_long, -1.),
                    (travel[0], .28), (travel[1], -.28)])
    mm = product(8, alpha, md)
    mt = product(8, alpha, td)
    mr_score = linear(9, [(mr_long, 1.), (mm, 1.)])
    tr_score = linear(9, [(tr_long, 1.), (mt, 1.)])

    scores = [as_score, mr_score, tr_score]
    consensus = temporal(10, 0, scores)
    quality = bounded(10, [(field[support], .83)], .14)
    for name, s in zip(("as", "mr", "tr"), scores):
        c = product(11, consensus[s], quality)
        a = zero(f"heads.{name}.weight", 2, 384)
        a[:, c] = (-1., 1.)
        zero(f"heads.{name}.bias", 2)
    return w
```

</details>

## Round 3

<details><summary>Prompt</summary>

Results of round 2 (you have 3 more revision(s) after this one).

We ran the network from your last reply on 200 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `as`: balanced accuracy 0.491 (chance 0.500), accuracy 0.491
AUROC of your `moderate_plus` probability: 0.516 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.407                          45
moderate_plus      0.574                          63
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              22            32
moderate_plus               23            31

Output `mr`: balanced accuracy 0.510 (chance 0.500), accuracy 0.510
AUROC of your `moderate_plus` probability: 0.486 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.560                         110
moderate_plus      0.460                          90
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              56            44
moderate_plus               54            46

Output `tr`: balanced accuracy 0.500 (chance 0.500), accuracy 0.500
AUROC of your `moderate_plus` probability: 0.475 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.367                          36
moderate_plus      0.633                          62
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              18            31
moderate_plus               18            31

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # Select ventricular phases first, then route the *entire patch map* at
    # those phases. This keeps atrial, ventricular, and wall measurements
    # synchronous. MR/TR use chamber size at both phases; AS allows bright
    # persistent reflectors outside a fixed valve window. These are B-mode
    # research proxies, not measurements of flow or validated severity grades.
    w = {}

    def zero(name, *shape):
        w[name] = np.zeros(shape, dtype=np.float32)
        return w[name]

    ps = zero("pos_spatial", 196, 384)
    pt = zero("pos_temporal", 16, 384)
    pe = zero("patch_embed.weight", 384, 256)
    zero("patch_embed.bias", 384)
    for i in range(12):
        p = f"blocks.{i}."
        for kind in ("temporal", "spatial"):
            a = p + "attn_" + kind + "."
            zero(a + "qkv.weight", 1152, 384)
            zero(a + "qkv.bias", 1152)
            zero(a + "proj.weight", 384, 384)
            zero(a + "proj.bias", 384)
        zero(p + "fc1.weight", 1536, 384)
        zero(p + "fc1.bias", 1536)
        zero(p + "fc2.weight", 384, 1536)
        zero(p + "fc2.bias", 384)

    cursor = 0

    def channel():
        nonlocal cursor
        c = cursor
        cursor += 1
        assert cursor <= 384
        return c

    def channels(n):
        return [channel() for _ in range(n)]

    u = (np.arange(16) - 7.5) / 8
    y, x = np.meshgrid(u, u, indexing="ij")
    rad = np.hypot(x, y)

    def kernel(z, dc=False):
        z = np.asarray(z, dtype=np.float64)
        if dc:
            z = z / z.sum()
        else:
            z = z - z.mean()
            z = z / np.maximum(z, 0).sum()
        c = channel()
        pe[c] = z.ravel()
        return c

    mean = kernel(np.ones_like(x), True)
    tiles = []
    for iy in range(4):
        for ix in range(4):
            z = np.zeros_like(x)
            z[4*iy:4*iy+4, 4*ix:4*ix+4] = 1
            tiles.append(kernel(z, True))
    quad = [kernel(a & b, True) for a in (y < 0, y > 0)
            for b in (x < 0, x > 0)]
    edge, line, arc = [], [], []
    for th in np.arange(4)*np.pi/4:
        n = x*np.cos(th) + y*np.sin(th)
        t = y*np.cos(th) - x*np.sin(th)
        edge.append(kernel(np.tanh(4*n)))
        line.append(kernel(np.exp(-(n/.24)**2)))
        arc.append(kernel(np.exp(-((n-.8*t*t+.23)/.22)**2)))
    ring = [kernel(np.exp(-((rad-.65)/.19)**2)),
            kernel(np.exp(-(rad/.43)**2))]
    tex = [kernel(np.cos(np.pi*f*d)*np.exp(-1.7*rad*rad))
           for d in (x, y, (x+y)/np.sqrt(2), (x-y)/np.sqrt(2))
           for f in (3, 5)]

    gy, gx = np.indices((14, 14), dtype=float).reshape(2, -1) + .5
    py, px, yy, xx, sector = channels(5)
    spill = np.maximum(np.abs(gx-7)-(.78*gy+1.), 0)
    corner = np.maximum(np.hypot(.80*(gx-7), gy)-13.75, 0)
    for c, val in ((py, gy-7), (px, gx-7), (yy, (gy-7)**2),
                   (xx, (gx-7)**2), (sector, -1.6*spill**2-1.4*corner**2)):
        ps[:, c] = val
    clock = channels(16)
    pt[np.arange(16), clock] = 1

    def attention(i, kind, h):
        p = f"blocks.{i}.attn_{kind}."
        a = w[p+"qkv.weight"]
        j = 64*h
        return (a[j:j+64], w[p+"qkv.bias"][j:j+64], a[384+j:448+j],
                a[768+j:832+j], w[p+"proj.weight"][:, j:j+64])

    def route(a, src):
        b = {}
        for j, c in enumerate(src):
            d = channel()
            a[3][j, c] = a[4][d, j] = 1
            b[c] = d
        return b

    def temporal(i, h, src, keys=()):
        a = attention(i, "temporal", h)
        a[1][0] = 8
        for c, v in keys:
            a[2][0, c] += v
        return route(a, src)

    def gaussian(i, h, src, cy, cx, sy, sx, keys=(),
                 qy=None, qx=None, fy=0., fx=0.):
        # Query-dependent center, with key-independent squared terms
        # omitted since they cancel in the spatial softmax.
        a = attention(i, "spatial", h)
        a[1][0] = 8*(cy-7)/sy**2
        a[1][1] = 8*(cx-7)/sx**2
        if qy is not None:
            a[0][0, qy] = 8*fy/sy**2
        if qx is not None:
            a[0][1, qx] = 8*fx/sx**2
        a[2][0, py] = a[2][1, px] = 1
        a[1][2] = 8
        a[2][2, yy], a[2][2, xx] = -.5/sy**2, -.5/sx**2
        a[2][2, sector] = 1
        for c, v in keys:
            a[2][2, c] += v
        return route(a, src)

    def local(i, h, src, sy, sx, keys=(), dy=0., dx=0.):
        return gaussian(i, h, src, 7+dy, 7+dx, sy, sx, keys,
                        py, px, 1., 1.)

    used = [0]*12

    def neuron(i, dst, terms, bias, gain, out):
        j = used[i]
        used[i] += 1
        p = f"blocks.{i}."
        for c, v in terms:
            w[p+"fc1.weight"][j, c] += gain*v
        w[p+"fc1.bias"][j] = gain*bias
        w[p+"fc2.weight"][dst, j] = out

    def ramp(i, dst, terms, bias=0., amp=1.):
        neuron(i, dst, terms, bias, 12., amp/12)
        neuron(i, dst, terms, bias-1., 12., -amp/12)

    def bounded(i, terms, bias=0.):
        c = channel()
        ramp(i, c, terms, bias)
        return c

    def linear(i, terms, bias=0.):
        c = channel()
        neuron(i, c, terms, bias, 1., 1.)
        neuron(i, c, terms, bias, -1., -1.)
        return c

    def mag(i, dst, terms, amp):
        for s in (-1, 1):
            neuron(i, dst, terms, 0., s*48., amp/48)

    def product(i, a, b):
        c = channel()
        k = .22
        z = 1/(4*np.sqrt(2/np.pi)*k*k)
        for side in (-1, 1):
            for s in (-1, 1):
                neuron(i, c, [(a, 1.), (b, side)], 0., s*k, side*z)
        return c

    raw = [mean] + quad + edge
    avg = temporal(0, 0, raw)
    a = attention(0, "temporal", 1)
    for t in range(16):
        a[0][max(0, t-1), clock[t]] = 144
        a[2][t, clock[t]] = 1
    prev = route(a, raw)
    am = avg[mean]
    tissue = local(0, 0, [am], 1.65, 4.25, [(am, 8.5)])[am]
    ambient = local(0, 1, [am], 2.1, 2.1)[am]

    # Partial-volume blood membership. Suppress pure black moderately:
    # a black patch in a well-supported cavity can still represent blood.
    blood = channel()
    for q in tiles:
        ramp(0, blood, [(tissue, 2.8), (ambient, 1.3), (q, -9.)],
             1.02, 1/16)
        ramp(0, blood, [(q, -48.)], .90, -.36/16)
    support = bounded(0, [(tissue, 5.6), (ambient, 1.7)], -.33)
    top = linear(0, [(mean, 1.)])
    for q in tiles:
        neuron(0, top, [(q, 1), (mean, -1)], 0., 60., 2.8/(16*60))
    motion, detail, vert, horiz, grain = channels(5)
    for group, weight in ((quad, .64), (edge, .36)):
        for c in group:
            mag(0, motion, [(c, 1), (avg[c], -1)], .65*weight/len(group))
            mag(0, motion, [(c, 1), (prev[c], -1)], .35*weight/len(group))
    for group, dst in ((line+arc+ring, detail), (tex, grain),
                       ([edge[0], line[0]], vert), ([edge[2], line[2]], horiz)):
        for c in group:
            mag(0, dst, [(c, 1)], 1/len(group))

    tm = temporal(1, 0, [blood, top, motion, detail, vert, horiz, grain])
    floor = temporal(1, 1, [top], [(top, -11.)])[top]
    ceil = temporal(1, 2, [top], [(top, 11.)])[top]
    near = local(1, 0, [blood], .88, .88)[blood]
    wide = local(1, 1, [blood, tm[blood], tm[motion], tm[top]], 1.95, 1.95)
    core = bounded(1, [(blood, .68), (near, .65), (support, .32)], -.49)
    bulk = bounded(1, [(near, .46), (wide[blood], .88), (support, .30)], -.51)
    contact = bounded(1, [(wide[tm[blood]], 2.2), (support, .42)], -.58)
    relief = bounded(1, [(tm[top], 2.9), (wide[tm[top]], -2.9),
                         (tm[detail], 1.5), (tm[grain], 1.1)], .10)
    still = linear(1, [(wide[tm[motion]], 6.5), (tm[motion], -6.5),
                       (ceil, -.60), (floor, .60)])

    # Two apical V/A pairs and one long-axis V/A pair. Each pair supplies
    # a frame clock, not independent extrema for its two chambers.
    sites = [(5.60, 8.65, 2.05, 1.80), (5.95, 4.45, 1.92, 1.68),
             (10.45, 8.95, 1.85, 1.90), (10.30, 4.50, 1.85, 1.80),
             (6.85, 6.05, 1.55, 2.20), (9.80, 10.05, 1.65, 1.70)]
    base = [gaussian(2, h, [core, bulk], *loc, keys=[(support, .65)])
            for h, loc in enumerate(sites)]
    pairs = [(0, 2), (1, 3), (4, 5)]
    phase = []
    for j, (vi, ai) in enumerate(pairs):
        v, atr = base[vi], base[ai]
        keys = [(v[core], 34.), (v[bulk], 12.), (atr[core], -5.)]
        filled = temporal(3, 2*j, [core], keys)[core]
        contracted = temporal(3, 2*j+1, [core],
                              [(c, -s) for c, s in keys])[core]
        phase.append((filled, contracted))

    # Bilateral chord support avoids counting a single dark neighbor as
    # the diameter of a chamber. Measure it on the phase-selected maps.
    maps = [c for pair in phase for c in pair]
    left = local(3, 0, maps, .73, .70, dx=-1.75)
    right = local(3, 1, maps, .73, .70, dx=1.75)
    upper = local(3, 2, maps, .73, .73, dy=-1.65)
    lower = local(3, 3, maps, .73, .73, dy=1.65)

    def extent(c, a, b):
        d = linear(3, [(c, .22), (a[c], .39), (b[c], .39)])
        mag(3, d, [(a[c], 1.), (b[c], -1.)], -.39)
        return d

    width = {c: extent(c, left, right) for c in maps}
    length = {c: extent(c, upper, lower) for c in maps}

    # Find the center when each chamber is expected to be fullest. Keep
    # that center fixed for both phases so shrinkage is not tracked away.
    chambers = []
    for h, loc in enumerate(sites):
        j = (0, 1, 0, 1, 2, 2)[h]
        d, s = phase[j]
        peak = s if h in (2, 3, 5) else d
        center = gaussian(4, h, [py, px], *loc,
                          keys=[(peak, 2.4), (width[peak], 2.0), (support, 1.)])
        cy, cx, sy, sx = loc
        f = .74
        src = [d, s, width[d], width[s], length[d], length[s]]
        reg = gaussian(5, h, src, 7+(1-f)*(cy-7), 7+(1-f)*(cx-7),
                       sy, sx, [(support, .55)], center[py], center[px], f, f)
        chambers.append([reg[c] for c in src])
    lv, rv, la, ra, plv, pla = chambers
    D, S, WD, WS, LD, LS = range(6)

    # Reflector persistence relative to two central hypotheses, plus a
    # weak concentric-remodeling cue. The wider search is important when
    # a central hypothesis samples the septum instead of the aortic valve.
    calc = [tm[top], floor, relief, still]
    sel = [(tm[top], 8.), (relief, 2.), (contact, 2.1), (support, 1.2)]
    focus = [gaussian(6, h, calc, *loc, keys=sel)
             for h, loc in enumerate(((6.55, 7.15, 1.45, 1.45),
                                      (6.80, 9.45, 1.35, 1.55)))]
    broad = gaussian(6, 2, calc, 8.25, 7.05, 3.5, 3.4,
                     keys=[(tm[top], 8.), (relief, 1.7), (support, 1.2)])
    field = gaussian(6, 3, [core, support, tm[motion], tm[top], detail],
                     7.4, 7., 3.7, 3.65)
    mid = gaussian(6, 4, [core, tm[vert], tm[horiz], support],
                   6.0, 6.60, 1.85, .78)
    pd, pc = phase[2]
    root = gaussian(6, 5, [pd, pc, width[pd], width[pc]],
                    6.95, 9.55, 1.12, 1.42)

    at = [(broad[tm[top]], 1.14), (broad[floor], 1.00),
          (broad[relief], .31), (broad[still], .43)]
    for f in focus:
        at += [(f[tm[top]], -.57), (f[floor], -.50),
               (f[relief], -.155), (f[still], -.215)]
    at += [(lv[WD], -.115), (plv[WD], -.115), (field[core], .23),
           (mid[core], -.11), (field[core], .11)]
    as_score = linear(6, at, -.066)

    # Infer view weight from two independent cues: septal separation and
    # whether deep cavities expand as the apical ventricles contract.
    apical = bounded(6, [(lv[D], .68), (rv[D], .68), (mid[core], -1.36),
                         (mid[tm[vert]], 1.45), (mid[tm[horiz]], -.95),
                         (la[S], 1.75), (la[D], -1.75),
                         (ra[S], 1.25), (ra[D], -1.25)], .47)

    # Motion near the annulus relative to the ventricular free wall:
    # a proxy for impaired longitudinal function, not measured TAPSE.
    mov = tm[motion]
    ann_r = gaussian(7, 0, [mov], 8.0, 4.25, 1.25, 1.45)[mov]
    ann_l = gaussian(7, 1, [mov], 8.0, 8.85, 1.25, 1.5)[mov]
    d_l, s_l = phase[0]
    d_r, s_r = phase[1]
    ant = gaussian(7, 2, [pd, pc, width[pd], width[pc]],
                   3.65, 6.85, 1.28, 1.85)
    wall_r = gaussian(7, 3, [mov], 6.0, 3.35, 1.55, 1.15)[mov]
    wall_l = gaussian(7, 4, [mov], 6.0, 10.10, 1.55, 1.15)[mov]
    pooled = gaussian(7, 5, [d_l, s_l, d_r, s_r, pd, pc],
                      7.5, 7., 3.5, 3.5)

    # MR: atrial occupancy which persists even in ventricular diastole,
    # reservoir size in systole, and end-systolic LV volume loading. In
    # long-axis views compare LA breadth to the root, not just to the LV.
    mr_ap = linear(7, [
        (la[S], .96), (la[D], .49), (lv[D], -.61), (ra[S], -.15),
        (pooled[s_l], -.21), (lv[S], .22),
        (la[WS], .48), (lv[WD], -.32), (ra[WS], -.16),
        (la[LS], .20), (ra[LS], -.20),
        (wall_l, .45), (ann_l, -.45)], -.28)
    mr_long = linear(7, [
        (pla[S], .78), (pla[D], .45), (plv[D], -.50),
        (root[pc], -.32), (pooled[pc], -.18),
        (pla[WS], .59), (root[width[pc]], -.42), (plv[WD], -.17),
        (plv[S], .18)], -.16)

    # TR: emphasize the RV itself (residual systolic size, broad shape,
    # and reduced longitudinal function). RA enlargement is supporting
    # evidence; it need not be disproportionate to an already enlarged RV.
    tr_ap = linear(7, [
        (rv[S], .92), (rv[D], -.35), (lv[S], -.28), (pooled[s_r], -.12),
        (rv[WD], .78), (lv[WD], -.38), (rv[LD], -.40),
        (rv[WS], .40), (rv[WD], -.24), (lv[WS], -.16),
        (ra[D], .40), (ra[S], .22), (la[D], -.19),
        (pooled[d_r], -.18), (ann_l, 1.3), (ann_r, -1.95),
        (wall_r, .65)], -.15)
    tr_long = linear(7, [
        (ant[pc], .68), (ant[pd], .28), (pooled[pc], -.45),
        (plv[S], -.27), (ant[width[pc]], .58),
        (plv[WD], -.39), (pooled[pd], -.19)], -.080)

    alpha = linear(8, [(apical, .66)], .26)
    md = linear(8, [(mr_ap, 1.), (mr_long, -1.)])
    td = linear(8, [(tr_ap, 1.), (tr_long, -1.)])
    mm = product(9, alpha, md)
    mt = product(9, alpha, td)
    mr_score = linear(10, [(mr_long, 1.), (mm, 1.)])
    tr_score = linear(10, [(tr_long, 1.), (mt, 1.)])
    quality = bounded(10, [(field[support], .83)], .14)

    scores = [as_score, mr_score, tr_score]
    consensus = temporal(11, 0, scores)
    for name, s in zip(("as", "mr", "tr"), scores):
        c = product(11, consensus[s], quality)
        a = zero(f"heads.{name}.weight", 2, 384)
        a[:, c] = (-1., 1.)
        zero(f"heads.{name}.bias", 2)
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `as`: balanced accuracy 0.574 (chance 0.500), accuracy 0.574
AUROC of your `moderate_plus` probability: 0.596 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.333                          28
moderate_plus      0.815                          80
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              18            36
moderate_plus               10            44

Output `mr`: balanced accuracy 0.480 (chance 0.500), accuracy 0.480
AUROC of your `moderate_plus` probability: 0.516 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.180                          40
moderate_plus      0.780                         160
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              18            82
moderate_plus               22            78

Output `tr`: balanced accuracy 0.480 (chance 0.500), accuracy 0.480
AUROC of your `moderate_plus` probability: 0.512 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.224                          24
moderate_plus      0.735                          74
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              11            38
moderate_plus               13            36
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # Select ventricular phases first, then route the *entire patch map* at
    # those phases. This keeps atrial, ventricular, and wall measurements
    # synchronous. MR/TR use chamber size at both phases; AS allows bright
    # persistent reflectors outside a fixed valve window. These are B-mode
    # research proxies, not measurements of flow or validated severity grades.
    w = {}

    def zero(name, *shape):
        w[name] = np.zeros(shape, dtype=np.float32)
        return w[name]

    ps = zero("pos_spatial", 196, 384)
    pt = zero("pos_temporal", 16, 384)
    pe = zero("patch_embed.weight", 384, 256)
    zero("patch_embed.bias", 384)
    for i in range(12):
        p = f"blocks.{i}."
        for kind in ("temporal", "spatial"):
            a = p + "attn_" + kind + "."
            zero(a + "qkv.weight", 1152, 384)
            zero(a + "qkv.bias", 1152)
            zero(a + "proj.weight", 384, 384)
            zero(a + "proj.bias", 384)
        zero(p + "fc1.weight", 1536, 384)
        zero(p + "fc1.bias", 1536)
        zero(p + "fc2.weight", 384, 1536)
        zero(p + "fc2.bias", 384)

    cursor = 0

    def channel():
        nonlocal cursor
        c = cursor
        cursor += 1
        assert cursor <= 384
        return c

    def channels(n):
        return [channel() for _ in range(n)]

    u = (np.arange(16) - 7.5) / 8
    y, x = np.meshgrid(u, u, indexing="ij")
    rad = np.hypot(x, y)

    def kernel(z, dc=False):
        z = np.asarray(z, dtype=np.float64)
        if dc:
            z = z / z.sum()
        else:
            z = z - z.mean()
            z = z / np.maximum(z, 0).sum()
        c = channel()
        pe[c] = z.ravel()
        return c

    mean = kernel(np.ones_like(x), True)
    tiles = []
    for iy in range(4):
        for ix in range(4):
            z = np.zeros_like(x)
            z[4*iy:4*iy+4, 4*ix:4*ix+4] = 1
            tiles.append(kernel(z, True))
    quad = [kernel(a & b, True) for a in (y < 0, y > 0)
            for b in (x < 0, x > 0)]
    edge, line, arc = [], [], []
    for th in np.arange(4)*np.pi/4:
        n = x*np.cos(th) + y*np.sin(th)
        t = y*np.cos(th) - x*np.sin(th)
        edge.append(kernel(np.tanh(4*n)))
        line.append(kernel(np.exp(-(n/.24)**2)))
        arc.append(kernel(np.exp(-((n-.8*t*t+.23)/.22)**2)))
    ring = [kernel(np.exp(-((rad-.65)/.19)**2)),
            kernel(np.exp(-(rad/.43)**2))]
    tex = [kernel(np.cos(np.pi*f*d)*np.exp(-1.7*rad*rad))
           for d in (x, y, (x+y)/np.sqrt(2), (x-y)/np.sqrt(2))
           for f in (3, 5)]

    gy, gx = np.indices((14, 14), dtype=float).reshape(2, -1) + .5
    py, px, yy, xx, sector = channels(5)
    spill = np.maximum(np.abs(gx-7)-(.78*gy+1.), 0)
    corner = np.maximum(np.hypot(.80*(gx-7), gy)-13.75, 0)
    for c, val in ((py, gy-7), (px, gx-7), (yy, (gy-7)**2),
                   (xx, (gx-7)**2), (sector, -1.6*spill**2-1.4*corner**2)):
        ps[:, c] = val
    clock = channels(16)
    pt[np.arange(16), clock] = 1

    def attention(i, kind, h):
        p = f"blocks.{i}.attn_{kind}."
        a = w[p+"qkv.weight"]
        j = 64*h
        return (a[j:j+64], w[p+"qkv.bias"][j:j+64], a[384+j:448+j],
                a[768+j:832+j], w[p+"proj.weight"][:, j:j+64])

    def route(a, src):
        b = {}
        for j, c in enumerate(src):
            d = channel()
            a[3][j, c] = a[4][d, j] = 1
            b[c] = d
        return b

    def temporal(i, h, src, keys=()):
        a = attention(i, "temporal", h)
        a[1][0] = 8
        for c, v in keys:
            a[2][0, c] += v
        return route(a, src)

    def gaussian(i, h, src, cy, cx, sy, sx, keys=(),
                 qy=None, qx=None, fy=0., fx=0.):
        # Query-dependent center, with key-independent squared terms
        # omitted since they cancel in the spatial softmax.
        a = attention(i, "spatial", h)
        a[1][0] = 8*(cy-7)/sy**2
        a[1][1] = 8*(cx-7)/sx**2
        if qy is not None:
            a[0][0, qy] = 8*fy/sy**2
        if qx is not None:
            a[0][1, qx] = 8*fx/sx**2
        a[2][0, py] = a[2][1, px] = 1
        a[1][2] = 8
        a[2][2, yy], a[2][2, xx] = -.5/sy**2, -.5/sx**2
        a[2][2, sector] = 1
        for c, v in keys:
            a[2][2, c] += v
        return route(a, src)

    def local(i, h, src, sy, sx, keys=(), dy=0., dx=0.):
        return gaussian(i, h, src, 7+dy, 7+dx, sy, sx, keys,
                        py, px, 1., 1.)

    used = [0]*12

    def neuron(i, dst, terms, bias, gain, out):
        j = used[i]
        used[i] += 1
        p = f"blocks.{i}."
        for c, v in terms:
            w[p+"fc1.weight"][j, c] += gain*v
        w[p+"fc1.bias"][j] = gain*bias
        w[p+"fc2.weight"][dst, j] = out

    def ramp(i, dst, terms, bias=0., amp=1.):
        neuron(i, dst, terms, bias, 12., amp/12)
        neuron(i, dst, terms, bias-1., 12., -amp/12)

    def bounded(i, terms, bias=0.):
        c = channel()
        ramp(i, c, terms, bias)
        return c

    def linear(i, terms, bias=0.):
        c = channel()
        neuron(i, c, terms, bias, 1., 1.)
        neuron(i, c, terms, bias, -1., -1.)
        return c

    def mag(i, dst, terms, amp):
        for s in (-1, 1):
            neuron(i, dst, terms, 0., s*48., amp/48)

    def product(i, a, b):
        c = channel()
        k = .22
        z = 1/(4*np.sqrt(2/np.pi)*k*k)
        for side in (-1, 1):
            for s in (-1, 1):
                neuron(i, c, [(a, 1.), (b, side)], 0., s*k, side*z)
        return c

    raw = [mean] + quad + edge
    avg = temporal(0, 0, raw)
    a = attention(0, "temporal", 1)
    for t in range(16):
        a[0][max(0, t-1), clock[t]] = 144
        a[2][t, clock[t]] = 1
    prev = route(a, raw)
    am = avg[mean]
    tissue = local(0, 0, [am], 1.65, 4.25, [(am, 8.5)])[am]
    ambient = local(0, 1, [am], 2.1, 2.1)[am]

    # Partial-volume blood membership. Suppress pure black moderately:
    # a black patch in a well-supported cavity can still represent blood.
    blood = channel()
    for q in tiles:
        ramp(0, blood, [(tissue, 2.8), (ambient, 1.3), (q, -9.)],
             1.02, 1/16)
        ramp(0, blood, [(q, -48.)], .90, -.36/16)
    support = bounded(0, [(tissue, 5.6), (ambient, 1.7)], -.33)
    top = linear(0, [(mean, 1.)])
    for q in tiles:
        neuron(0, top, [(q, 1), (mean, -1)], 0., 60., 2.8/(16*60))
    motion, detail, vert, horiz, grain = channels(5)
    for group, weight in ((quad, .64), (edge, .36)):
        for c in group:
            mag(0, motion, [(c, 1), (avg[c], -1)], .65*weight/len(group))
            mag(0, motion, [(c, 1), (prev[c], -1)], .35*weight/len(group))
    for group, dst in ((line+arc+ring, detail), (tex, grain),
                       ([edge[0], line[0]], vert), ([edge[2], line[2]], horiz)):
        for c in group:
            mag(0, dst, [(c, 1)], 1/len(group))

    tm = temporal(1, 0, [blood, top, motion, detail, vert, horiz, grain])
    floor = temporal(1, 1, [top], [(top, -11.)])[top]
    ceil = temporal(1, 2, [top], [(top, 11.)])[top]
    near = local(1, 0, [blood], .88, .88)[blood]
    wide = local(1, 1, [blood, tm[blood], tm[motion], tm[top]], 1.95, 1.95)
    core = bounded(1, [(blood, .68), (near, .65), (support, .32)], -.49)
    bulk = bounded(1, [(near, .46), (wide[blood], .88), (support, .30)], -.51)
    contact = bounded(1, [(wide[tm[blood]], 2.2), (support, .42)], -.58)
    relief = bounded(1, [(tm[top], 2.9), (wide[tm[top]], -2.9),
                         (tm[detail], 1.5), (tm[grain], 1.1)], .10)
    still = linear(1, [(wide[tm[motion]], 6.5), (tm[motion], -6.5),
                       (ceil, -.60), (floor, .60)])

    # Two apical V/A pairs and one long-axis V/A pair. Each pair supplies
    # a frame clock, not independent extrema for its two chambers.
    sites = [(5.60, 8.65, 2.05, 1.80), (5.95, 4.45, 1.92, 1.68),
             (10.45, 8.95, 1.85, 1.90), (10.30, 4.50, 1.85, 1.80),
             (6.85, 6.05, 1.55, 2.20), (9.80, 10.05, 1.65, 1.70)]
    base = [gaussian(2, h, [core, bulk], *loc, keys=[(support, .65)])
            for h, loc in enumerate(sites)]
    pairs = [(0, 2), (1, 3), (4, 5)]
    phase = []
    for j, (vi, ai) in enumerate(pairs):
        v, atr = base[vi], base[ai]
        keys = [(v[core], 34.), (v[bulk], 12.), (atr[core], -5.)]
        filled = temporal(3, 2*j, [core], keys)[core]
        contracted = temporal(3, 2*j+1, [core],
                              [(c, -s) for c, s in keys])[core]
        phase.append((filled, contracted))

    # Bilateral chord support avoids counting a single dark neighbor as
    # the diameter of a chamber. Measure it on the phase-selected maps.
    maps = [c for pair in phase for c in pair]
    left = local(3, 0, maps, .73, .70, dx=-1.75)
    right = local(3, 1, maps, .73, .70, dx=1.75)
    upper = local(3, 2, maps, .73, .73, dy=-1.65)
    lower = local(3, 3, maps, .73, .73, dy=1.65)

    def extent(c, a, b):
        d = linear(3, [(c, .22), (a[c], .39), (b[c], .39)])
        mag(3, d, [(a[c], 1.), (b[c], -1.)], -.39)
        return d

    width = {c: extent(c, left, right) for c in maps}
    length = {c: extent(c, upper, lower) for c in maps}

    # Find the center when each chamber is expected to be fullest. Keep
    # that center fixed for both phases so shrinkage is not tracked away.
    chambers = []
    for h, loc in enumerate(sites):
        j = (0, 1, 0, 1, 2, 2)[h]
        d, s = phase[j]
        peak = s if h in (2, 3, 5) else d
        center = gaussian(4, h, [py, px], *loc,
                          keys=[(peak, 2.4), (width[peak], 2.0), (support, 1.)])
        cy, cx, sy, sx = loc
        f = .74
        src = [d, s, width[d], width[s], length[d], length[s]]
        reg = gaussian(5, h, src, 7+(1-f)*(cy-7), 7+(1-f)*(cx-7),
                       sy, sx, [(support, .55)], center[py], center[px], f, f)
        chambers.append([reg[c] for c in src])
    lv, rv, la, ra, plv, pla = chambers
    D, S, WD, WS, LD, LS = range(6)

    # Reflector persistence relative to two central hypotheses, plus a
    # weak concentric-remodeling cue. The wider search is important when
    # a central hypothesis samples the septum instead of the aortic valve.
    calc = [tm[top], floor, relief, still]
    sel = [(tm[top], 8.), (relief, 2.), (contact, 2.1), (support, 1.2)]
    focus = [gaussian(6, h, calc, *loc, keys=sel)
             for h, loc in enumerate(((6.55, 7.15, 1.45, 1.45),
                                      (6.80, 9.45, 1.35, 1.55)))]
    broad = gaussian(6, 2, calc, 8.25, 7.05, 3.5, 3.4,
                     keys=[(tm[top], 8.), (relief, 1.7), (support, 1.2)])
    field = gaussian(6, 3, [core, support, tm[motion], tm[top], detail],
                     7.4, 7., 3.7, 3.65)
    mid = gaussian(6, 4, [core, tm[vert], tm[horiz], support],
                   6.0, 6.60, 1.85, .78)
    pd, pc = phase[2]
    root = gaussian(6, 5, [pd, pc, width[pd], width[pc]],
                    6.95, 9.55, 1.12, 1.42)

    at = [(broad[tm[top]], 1.14), (broad[floor], 1.00),
          (broad[relief], .31), (broad[still], .43)]
    for f in focus:
        at += [(f[tm[top]], -.57), (f[floor], -.50),
               (f[relief], -.155), (f[still], -.215)]
    at += [(lv[WD], -.115), (plv[WD], -.115), (field[core], .23),
           (mid[core], -.11), (field[core], .11)]
    as_score = linear(6, at, -.066)

    # Infer view weight from two independent cues: septal separation and
    # whether deep cavities expand as the apical ventricles contract.
    apical = bounded(6, [(lv[D], .68), (rv[D], .68), (mid[core], -1.36),
                         (mid[tm[vert]], 1.45), (mid[tm[horiz]], -.95),
                         (la[S], 1.75), (la[D], -1.75),
                         (ra[S], 1.25), (ra[D], -1.25)], .47)

    # Motion near the annulus relative to the ventricular free wall:
    # a proxy for impaired longitudinal function, not measured TAPSE.
    mov = tm[motion]
    ann_r = gaussian(7, 0, [mov], 8.0, 4.25, 1.25, 1.45)[mov]
    ann_l = gaussian(7, 1, [mov], 8.0, 8.85, 1.25, 1.5)[mov]
    d_l, s_l = phase[0]
    d_r, s_r = phase[1]
    ant = gaussian(7, 2, [pd, pc, width[pd], width[pc]],
                   3.65, 6.85, 1.28, 1.85)
    wall_r = gaussian(7, 3, [mov], 6.0, 3.35, 1.55, 1.15)[mov]
    wall_l = gaussian(7, 4, [mov], 6.0, 10.10, 1.55, 1.15)[mov]
    pooled = gaussian(7, 5, [d_l, s_l, d_r, s_r, pd, pc],
                      7.5, 7., 3.5, 3.5)

    # MR: atrial occupancy which persists even in ventricular diastole,
    # reservoir size in systole, and end-systolic LV volume loading. In
    # long-axis views compare LA breadth to the root, not just to the LV.
    mr_ap = linear(7, [
        (la[S], .96), (la[D], .49), (lv[D], -.61), (ra[S], -.15),
        (pooled[s_l], -.21), (lv[S], .22),
        (la[WS], .48), (lv[WD], -.32), (ra[WS], -.16),
        (la[LS], .20), (ra[LS], -.20),
        (wall_l, .45), (ann_l, -.45)], -.28)
    mr_long = linear(7, [
        (pla[S], .78), (pla[D], .45), (plv[D], -.50),
        (root[pc], -.32), (pooled[pc], -.18),
        (pla[WS], .59), (root[width[pc]], -.42), (plv[WD], -.17),
        (plv[S], .18)], -.16)

    # TR: emphasize the RV itself (residual systolic size, broad shape,
    # and reduced longitudinal function). RA enlargement is supporting
    # evidence; it need not be disproportionate to an already enlarged RV.
    tr_ap = linear(7, [
        (rv[S], .92), (rv[D], -.35), (lv[S], -.28), (pooled[s_r], -.12),
        (rv[WD], .78), (lv[WD], -.38), (rv[LD], -.40),
        (rv[WS], .40), (rv[WD], -.24), (lv[WS], -.16),
        (ra[D], .40), (ra[S], .22), (la[D], -.19),
        (pooled[d_r], -.18), (ann_l, 1.3), (ann_r, -1.95),
        (wall_r, .65)], -.15)
    tr_long = linear(7, [
        (ant[pc], .68), (ant[pd], .28), (pooled[pc], -.45),
        (plv[S], -.27), (ant[width[pc]], .58),
        (plv[WD], -.39), (pooled[pd], -.19)], -.080)

    alpha = linear(8, [(apical, .66)], .26)
    md = linear(8, [(mr_ap, 1.), (mr_long, -1.)])
    td = linear(8, [(tr_ap, 1.), (tr_long, -1.)])
    mm = product(9, alpha, md)
    mt = product(9, alpha, td)
    mr_score = linear(10, [(mr_long, 1.), (mm, 1.)])
    tr_score = linear(10, [(tr_long, 1.), (mt, 1.)])
    quality = bounded(10, [(field[support], .83)], .14)

    scores = [as_score, mr_score, tr_score]
    consensus = temporal(11, 0, scores)
    for name, s in zip(("as", "mr", "tr"), scores):
        c = product(11, consensus[s], quality)
        a = zero(f"heads.{name}.weight", 2, 384)
        a[:, c] = (-1., 1.)
        zero(f"heads.{name}.bias", 2)
    return w
```

</details>

## Round 4

<details><summary>Prompt</summary>

Results of round 3 (you have 2 more revision(s) after this one).

We ran the network from your last reply on 200 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `as`: balanced accuracy 0.574 (chance 0.500), accuracy 0.574
AUROC of your `moderate_plus` probability: 0.596 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.333                          28
moderate_plus      0.815                          80
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              18            36
moderate_plus               10            44

Output `mr`: balanced accuracy 0.480 (chance 0.500), accuracy 0.480
AUROC of your `moderate_plus` probability: 0.516 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.180                          40
moderate_plus      0.780                         160
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              18            82
moderate_plus               22            78

Output `tr`: balanced accuracy 0.480 (chance 0.500), accuracy 0.480
AUROC of your `moderate_plus` probability: 0.512 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.224                          24
moderate_plus      0.735                          74
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              11            38
moderate_plus               13            36

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # Preserve the AS reflector comparison, but require a larger excess
    # before predicting moderate_plus. For MR/TR add an independent lumen
    # estimate and measure the span of the blood column at the AV junction.
    # These are B-mode research proxies, not validated severity grades.
    w = {}

    def zero(name, *shape):
        w[name] = np.zeros(shape, np.float32)
        return w[name]

    ps = zero("pos_spatial", 196, 384)
    pt = zero("pos_temporal", 16, 384)
    pe = zero("patch_embed.weight", 384, 256)
    zero("patch_embed.bias", 384)
    for i in range(12):
        p = f"blocks.{i}."
        for kind in ("temporal", "spatial"):
            a = p + "attn_" + kind + "."
            zero(a + "qkv.weight", 1152, 384)
            zero(a + "qkv.bias", 1152)
            zero(a + "proj.weight", 384, 384)
            zero(a + "proj.bias", 384)
        zero(p + "fc1.weight", 1536, 384)
        zero(p + "fc1.bias", 1536)
        zero(p + "fc2.weight", 384, 1536)
        zero(p + "fc2.bias", 384)

    cursor = 0

    def channel():
        nonlocal cursor
        c = cursor
        cursor += 1
        assert cursor <= 384
        return c

    def channels(n):
        return [channel() for _ in range(n)]

    u = (np.arange(16) - 7.5) / 8
    y, x = np.meshgrid(u, u, indexing="ij")
    rad = np.hypot(x, y)

    def kernel(z, dc=False):
        z = np.asarray(z, np.float64)
        if dc:
            z = z / z.sum()
        else:
            z = z - z.mean()
            z = z / np.maximum(z, 0).sum()
        c = channel()
        pe[c] = z.ravel()
        return c

    mean = kernel(np.ones_like(x), True)
    tiles = []
    for iy in range(4):
        for ix in range(4):
            z = np.zeros_like(x)
            z[4*iy:4*iy+4, 4*ix:4*ix+4] = 1
            tiles.append(kernel(z, True))
    quad = [kernel(a & b, True) for a in (y < 0, y > 0)
            for b in (x < 0, x > 0)]
    edge, line, arc = [], [], []
    for th in np.arange(4)*np.pi/4:
        n = x*np.cos(th) + y*np.sin(th)
        t = y*np.cos(th) - x*np.sin(th)
        edge.append(kernel(np.tanh(4*n)))
        line.append(kernel(np.exp(-(n/.24)**2)))
        arc.append(kernel(np.exp(-((n-.8*t*t+.23)/.22)**2)))
    ring = [kernel(np.exp(-((rad-.65)/.19)**2)),
            kernel(np.exp(-(rad/.43)**2))]
    tex = [kernel(np.cos(np.pi*f*d)*np.exp(-1.7*rad*rad))
           for d in (x, y, (x+y)/np.sqrt(2), (x-y)/np.sqrt(2))
           for f in (3, 5)]

    gy, gx = np.indices((14, 14), dtype=float).reshape(2, -1) + .5
    py, px, yy, xx, sector = channels(5)
    spill = np.maximum(np.abs(gx-7)-(.78*gy+1.), 0)
    corner = np.maximum(np.hypot(.80*(gx-7), gy)-13.75, 0)
    for c, val in ((py, gy-7), (px, gx-7), (yy, (gy-7)**2),
                   (xx, (gx-7)**2), (sector, -1.6*spill**2-1.4*corner**2)):
        ps[:, c] = val
    clock = channels(16)
    pt[np.arange(16), clock] = 1

    def attention(i, kind, h):
        p = f"blocks.{i}.attn_{kind}."
        a = w[p+"qkv.weight"]
        j = 64*h
        return (a[j:j+64], w[p+"qkv.bias"][j:j+64], a[384+j:448+j],
                a[768+j:832+j], w[p+"proj.weight"][:, j:j+64])

    def route(a, src):
        b = {}
        for j, c in enumerate(src):
            d = channel()
            a[3][j, c] = a[4][d, j] = 1
            b[c] = d
        return b

    def temporal(i, h, src, keys=()):
        a = attention(i, "temporal", h)
        a[1][0] = 8
        for c, v in keys:
            a[2][0, c] += v
        return route(a, src)

    def gaussian(i, h, src, cy, cx, sy, sx, keys=(),
                 qy=None, qx=None, fy=0., fx=0.):
        a = attention(i, "spatial", h)
        a[1][0] = 8*(cy-7)/sy**2
        a[1][1] = 8*(cx-7)/sx**2
        if qy is not None:
            a[0][0, qy] = 8*fy/sy**2
        if qx is not None:
            a[0][1, qx] = 8*fx/sx**2
        a[2][0, py] = a[2][1, px] = 1
        a[1][2] = 8
        a[2][2, yy], a[2][2, xx] = -.5/sy**2, -.5/sx**2
        a[2][2, sector] = 1
        for c, v in keys:
            a[2][2, c] += v
        return route(a, src)

    def local(i, h, src, sy, sx, keys=(), dy=0., dx=0.):
        return gaussian(i, h, src, 7+dy, 7+dx, sy, sx, keys,
                        py, px, 1., 1.)

    used = [0]*12

    def neuron(i, dst, terms, bias, gain, out):
        j = used[i]
        used[i] += 1
        p = f"blocks.{i}."
        for c, v in terms:
            w[p+"fc1.weight"][j, c] += gain*v
        w[p+"fc1.bias"][j] = gain*bias
        w[p+"fc2.weight"][dst, j] = out

    def ramp(i, dst, terms, bias=0., amp=1.):
        neuron(i, dst, terms, bias, 12., amp/12)
        neuron(i, dst, terms, bias-1., 12., -amp/12)

    def bounded(i, terms, bias=0.):
        c = channel()
        ramp(i, c, terms, bias)
        return c

    def linear(i, terms, bias=0.):
        c = channel()
        neuron(i, c, terms, bias, 1., 1.)
        neuron(i, c, terms, bias, -1., -1.)
        return c

    def mag(i, dst, terms, amp):
        for s in (-1, 1):
            neuron(i, dst, terms, 0., s*48., amp/48)

    def product(i, a, b):
        c = channel()
        k = .22
        z = 1/(4*np.sqrt(2/np.pi)*k*k)
        for side in (-1, 1):
            for s in (-1, 1):
                neuron(i, c, [(a, 1.), (b, side)], 0., s*k, side*z)
        return c

    raw = [mean] + quad + edge
    avg = temporal(0, 0, raw)
    a = attention(0, "temporal", 1)
    for t in range(16):
        a[0][max(0, t-1), clock[t]] = 144
        a[2][t, clock[t]] = 1
    prev = route(a, raw)
    am = avg[mean]
    tissue = local(0, 0, [am], 1.65, 4.25, [(am, 8.5)])[am]
    ambient = local(0, 1, [am], 2.1, 2.1)[am]

    # The first mask discounts completely black regions. The second allows
    # black blood but sets its threshold relative to tissue at similar depth.
    blood, dark = channels(2)
    for q in tiles:
        ramp(0, blood, [(tissue, 2.8), (ambient, 1.3), (q, -9.)],
             1.02, 1/16)
        ramp(0, blood, [(q, -48.)], .90, -.36/16)
        ramp(0, dark, [(tissue, 6.8), (q, -14.)], .50, 1/16)
    support = bounded(0, [(tissue, 5.6), (ambient, 1.7)], -.33)
    top = linear(0, [(mean, 1.)])
    for q in tiles:
        neuron(0, top, [(q, 1), (mean, -1)], 0., 60., 2.8/(16*60))
    motion, detail, vert, horiz, grain = channels(5)
    for group, weight in ((quad, .64), (edge, .36)):
        for c in group:
            mag(0, motion, [(c, 1), (avg[c], -1)], .65*weight/len(group))
            mag(0, motion, [(c, 1), (prev[c], -1)], .35*weight/len(group))
    for group, dst in ((line+arc+ring, detail), (tex, grain),
                       ([edge[0], line[0]], vert), ([edge[2], line[2]], horiz)):
        for c in group:
            mag(0, dst, [(c, 1)], 1/len(group))

    tm = temporal(1, 0, [blood, top, motion, detail, vert, horiz, grain])
    floor = temporal(1, 1, [top], [(top, -11.)])[top]
    ceil = temporal(1, 2, [top], [(top, 11.)])[top]
    near = local(1, 0, [blood], .88, .88)[blood]
    wide = local(1, 1, [blood, tm[blood], tm[motion], tm[top]], 1.95, 1.95)
    inner = local(1, 2, [dark], 1.20, 1.20)[dark]
    core = bounded(1, [(blood, .68), (near, .65), (support, .32)], -.49)
    bulk = bounded(1, [(near, .46), (wide[blood], .88), (support, .30)], -.51)
    lumen = bounded(1, [(dark, .69), (inner, .67), (support, .43)], -.59)
    contact = bounded(1, [(wide[tm[blood]], 2.2), (support, .42)], -.58)
    relief = bounded(1, [(tm[top], 2.9), (wide[tm[top]], -2.9),
                         (tm[detail], 1.5), (tm[grain], 1.1)], .10)
    still = linear(1, [(wide[tm[motion]], 6.5), (tm[motion], -6.5),
                       (ceil, -.60), (floor, .60)])

    sites = [(5.60, 8.65, 2.05, 1.80), (5.95, 4.45, 1.92, 1.68),
             (10.45, 8.95, 1.85, 1.90), (10.30, 4.50, 1.85, 1.80),
             (6.85, 6.05, 1.55, 2.20), (9.80, 10.05, 1.65, 1.70)]
    base = [gaussian(2, h, [core, bulk], *loc, keys=[(support, .65)])
            for h, loc in enumerate(sites)]
    pairs = [(0, 2), (1, 3), (4, 5)]
    phase, alternate = [], []
    for j, (vi, ai) in enumerate(pairs):
        v, atr = base[vi], base[ai]
        keys = [(v[core], 34.), (v[bulk], 12.), (atr[core], -5.)]
        filled = temporal(3, 2*j, [core, lumen], keys)
        contracted = temporal(3, 2*j+1, [core, lumen],
                              [(c, -s) for c, s in keys])
        phase.append((filled[core], contracted[core]))
        alternate.append((filled[lumen], contracted[lumen]))

    maps = [c for pair in phase for c in pair]
    left = local(3, 0, maps, .73, .70, dx=-1.75)
    right = local(3, 1, maps, .73, .70, dx=1.75)
    upper = local(3, 2, maps, .73, .73, dy=-1.65)
    lower = local(3, 3, maps, .73, .73, dy=1.65)

    def extent(c, a, b):
        d = linear(3, [(c, .22), (a[c], .39), (b[c], .39)])
        mag(3, d, [(a[c], 1.), (b[c], -1.)], -.39)
        return d

    width = {c: extent(c, left, right) for c in maps}
    length = {c: extent(c, upper, lower) for c in maps}

    chambers, centers = [], []
    for h, loc in enumerate(sites):
        j = (0, 1, 0, 1, 2, 2)[h]
        d, s = phase[j]
        peak = s if h in (2, 3, 5) else d
        center = gaussian(4, h, [py, px], *loc,
                          keys=[(peak, 2.4), (width[peak], 2.0), (support, 1.)])
        centers.append(center)
        cy, cx, sy, sx = loc
        f = .74
        src = [d, s, width[d], width[s], length[d], length[s], *alternate[j]]
        reg = gaussian(5, h, src, 7+(1-f)*(cy-7), 7+(1-f)*(cx-7),
                       sy, sx, [(support, .55)], center[py], center[px], f, f)
        chambers.append([reg[c] for c in src])
    lv, rv, la, ra, plv, pla = chambers
    D, S, WD, WS, LD, LS, AD, AC = range(8)

    junctions = []
    for vi, ai in pairs:
        junctions.append([
            linear(4, [(centers[vi][c], .50), (centers[ai][c], .50)])
            for c in (py, px)
        ])

    calc = [tm[top], floor, relief, still]
    sel = [(tm[top], 8.), (relief, 2.), (contact, 2.1), (support, 1.2)]
    focus = [gaussian(6, h, calc, *loc, keys=sel)
             for h, loc in enumerate(((6.55, 7.15, 1.45, 1.45),
                                      (6.80, 9.45, 1.35, 1.55)))]
    broad = gaussian(6, 2, calc, 8.25, 7.05, 3.5, 3.4,
                     keys=[(tm[top], 8.), (relief, 1.7), (support, 1.2)])
    field = gaussian(6, 3, [core, support], 7.4, 7., 3.7, 3.65)
    mid = gaussian(6, 4, [core, tm[vert], tm[horiz]], 6.0, 6.60, 1.85, .78)
    pd, pc = phase[2]
    root = gaussian(6, 5, [pd, pc, width[pd], width[pc]],
                    6.95, 9.55, 1.12, 1.42)

    at = [(broad[tm[top]], 1.14), (broad[floor], 1.00),
          (broad[relief], .31), (broad[still], .43)]
    for f in focus:
        at += [(f[tm[top]], -.57), (f[floor], -.50),
               (f[relief], -.155), (f[still], -.215)]
    at += [(lv[WD], -.115), (plv[WD], -.115), (field[core], .23),
           (mid[core], -.11), (field[core], .11)]
    as_score = linear(6, at, -.138)

    apical = bounded(6, [(lv[D], .68), (rv[D], .68), (mid[core], -1.36),
                         (mid[tm[vert]], 1.45), (mid[tm[horiz]], -.95),
                         (la[S], 1.75), (la[D], -1.75),
                         (ra[S], 1.25), (ra[D], -1.25)], .47)

    mov = tm[motion]
    ann_r = gaussian(7, 0, [mov], 8.0, 4.25, 1.25, 1.45)[mov]
    ann_l = gaussian(7, 1, [mov], 8.0, 8.85, 1.25, 1.5)[mov]
    d_l, s_l = phase[0]
    d_r, s_r = phase[1]
    ant = gaussian(7, 2, [pd, pc, width[pd], width[pc]],
                   3.65, 6.85, 1.28, 1.85)
    wall_r = gaussian(7, 3, [mov], 6.0, 3.35, 1.55, 1.15)[mov]
    wall_l = gaussian(7, 4, [mov], 6.0, 10.10, 1.55, 1.15)[mov]
    pooled = gaussian(7, 5, [d_l, s_l, d_r, s_r, pd, pc],
                      7.5, 7., 3.5, 3.5)

    mr_ap = linear(7, [
        (la[S], .96), (la[D], .49), (lv[D], -.61), (ra[S], -.15),
        (pooled[s_l], -.21), (lv[S], .22),
        (la[WS], .48), (lv[WD], -.32), (ra[WS], -.16),
        (la[LS], .20), (ra[LS], -.20),
        (wall_l, .45), (ann_l, -.45)], -.416)
    mr_long = linear(7, [
        (pla[S], .78), (pla[D], .45), (plv[D], -.50),
        (root[pc], -.32), (pooled[pc], -.18),
        (pla[WS], .59), (root[width[pc]], -.42), (plv[WD], -.17),
        (plv[S], .18)], -.28)

    tr_ap = linear(7, [
        (rv[S], .92), (rv[D], -.35), (lv[S], -.28), (pooled[s_r], -.12),
        (rv[WD], .78), (lv[WD], -.38), (rv[LD], -.40),
        (rv[WS], .40), (rv[WD], -.24), (lv[WS], -.16),
        (ra[D], .40), (ra[S], .22), (la[D], -.19),
        (pooled[d_r], -.18), (ann_l, 1.3), (ann_r, -1.95),
        (wall_r, .65)], -.246)
    tr_long = linear(7, [
        (ant[pc], .68), (ant[pd], .28), (pooled[pc], -.45),
        (plv[S], -.27), (ant[width[pc]], .58),
        (plv[WD], -.39), (pooled[pd], -.19)], -.17)

    # Opposing spatial queries start on either side of the estimated AV
    # center. Dark, supported pixels pull each query into the blood column.
    # Their projected separation is smaller for a narrow central opening.
    # Use an oblique transverse direction for the long-axis hypothesis.
    spans = []
    for j, (vi, ai) in enumerate(pairs):
        d, s = alternate[j]
        yc, xc = junctions[j]
        cy = (sites[vi][0]+sites[ai][0])*.5
        cx = (sites[vi][1]+sites[ai][1])*.5
        uy, ux = ((-.76, .65) if j == 2 else (0., 1.))
        f = .77
        side = []
        for k, sign in enumerate((-1., 1.)):
            side.append(gaussian(
                8, 2*j+k, [py, px, d], 7+(1-f)*(cy-7)+sign*1.18*uy,
                7+(1-f)*(cx-7)+sign*1.18*ux, 1.05, 1.12,
                [(d, 3.6), (support, 1.3)], yc, xc, f, f))
        a, b = side
        spans.append(linear(8, [
            (b[px], ux), (a[px], -ux), (b[py], uy), (a[py], -uy),
            (a[d], .36), (b[d], .36)], -2.55))

    alpha = linear(8, [(apical, .66)], .26)

    # Alternate-mask terms compare ipsilateral remodeling to the other
    # chambers, rather than treating global gain as chamber enlargement.
    m_ap = linear(9, [
        (mr_ap, .70), (spans[0], .22), (spans[1], -.08),
        (la[AC], .55), (la[AD], .28), (ra[AC], -.26),
        (lv[AD], -.30), (lv[AC], .13)], -.19)
    m_pl = linear(9, [
        (mr_long, .70), (spans[2], .23),
        (pla[AC], .63), (pla[AD], .25), (plv[AD], -.49),
        (plv[AC], .14)], -.24)
    t_ap = linear(9, [
        (tr_ap, .70), (spans[1], .24), (spans[0], -.10),
        (ra[AC], .37), (ra[AD], .25), (la[AC], -.38),
        (rv[AC], .51), (lv[AC], -.40), (lv[AD], -.15)], -.09)
    t_pl = linear(9, [(tr_long, .80), (t_ap, .20)])
    md = linear(9, [(m_ap, 1.), (m_pl, -1.)])
    td = linear(9, [(t_ap, 1.), (t_pl, -1.)])

    mm = product(10, alpha, md)
    mt = product(10, alpha, td)
    quality = bounded(10, [(field[support], .83)], .14)

    # All linear combinations must precede the last quality multiplication.
    # Route the component scores separately, then sum in the linear heads.
    parts = [as_score, m_pl, mm, t_pl, mt]
    consensus = temporal(11, 0, parts)
    weighted = {c: product(11, consensus[c], quality) for c in parts}
    for name, src in (("as", [as_score]), ("mr", [m_pl, mm]),
                      ("tr", [t_pl, mt])):
        a = zero(f"heads.{name}.weight", 2, 384)
        for c in src:
            a[:, weighted[c]] = (-1., 1.)
        zero(f"heads.{name}.bias", 2)
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `as`: balanced accuracy 0.565 (chance 0.500), accuracy 0.565
AUROC of your `moderate_plus` probability: 0.585 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.537                          51
moderate_plus      0.593                          57
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              29            25
moderate_plus               22            32

Output `mr`: balanced accuracy 0.515 (chance 0.500), accuracy 0.515
AUROC of your `moderate_plus` probability: 0.530 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.220                          41
moderate_plus      0.810                         159
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              22            78
moderate_plus               19            81

Output `tr`: balanced accuracy 0.500 (chance 0.500), accuracy 0.500
AUROC of your `moderate_plus` probability: 0.555 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.959                          94
moderate_plus      0.041                           4
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              47             2
moderate_plus               47             2
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # Preserve the AS reflector comparison, but require a larger excess
    # before predicting moderate_plus. For MR/TR add an independent lumen
    # estimate and measure the span of the blood column at the AV junction.
    # These are B-mode research proxies, not validated severity grades.
    w = {}

    def zero(name, *shape):
        w[name] = np.zeros(shape, np.float32)
        return w[name]

    ps = zero("pos_spatial", 196, 384)
    pt = zero("pos_temporal", 16, 384)
    pe = zero("patch_embed.weight", 384, 256)
    zero("patch_embed.bias", 384)
    for i in range(12):
        p = f"blocks.{i}."
        for kind in ("temporal", "spatial"):
            a = p + "attn_" + kind + "."
            zero(a + "qkv.weight", 1152, 384)
            zero(a + "qkv.bias", 1152)
            zero(a + "proj.weight", 384, 384)
            zero(a + "proj.bias", 384)
        zero(p + "fc1.weight", 1536, 384)
        zero(p + "fc1.bias", 1536)
        zero(p + "fc2.weight", 384, 1536)
        zero(p + "fc2.bias", 384)

    cursor = 0

    def channel():
        nonlocal cursor
        c = cursor
        cursor += 1
        assert cursor <= 384
        return c

    def channels(n):
        return [channel() for _ in range(n)]

    u = (np.arange(16) - 7.5) / 8
    y, x = np.meshgrid(u, u, indexing="ij")
    rad = np.hypot(x, y)

    def kernel(z, dc=False):
        z = np.asarray(z, np.float64)
        if dc:
            z = z / z.sum()
        else:
            z = z - z.mean()
            z = z / np.maximum(z, 0).sum()
        c = channel()
        pe[c] = z.ravel()
        return c

    mean = kernel(np.ones_like(x), True)
    tiles = []
    for iy in range(4):
        for ix in range(4):
            z = np.zeros_like(x)
            z[4*iy:4*iy+4, 4*ix:4*ix+4] = 1
            tiles.append(kernel(z, True))
    quad = [kernel(a & b, True) for a in (y < 0, y > 0)
            for b in (x < 0, x > 0)]
    edge, line, arc = [], [], []
    for th in np.arange(4)*np.pi/4:
        n = x*np.cos(th) + y*np.sin(th)
        t = y*np.cos(th) - x*np.sin(th)
        edge.append(kernel(np.tanh(4*n)))
        line.append(kernel(np.exp(-(n/.24)**2)))
        arc.append(kernel(np.exp(-((n-.8*t*t+.23)/.22)**2)))
    ring = [kernel(np.exp(-((rad-.65)/.19)**2)),
            kernel(np.exp(-(rad/.43)**2))]
    tex = [kernel(np.cos(np.pi*f*d)*np.exp(-1.7*rad*rad))
           for d in (x, y, (x+y)/np.sqrt(2), (x-y)/np.sqrt(2))
           for f in (3, 5)]

    gy, gx = np.indices((14, 14), dtype=float).reshape(2, -1) + .5
    py, px, yy, xx, sector = channels(5)
    spill = np.maximum(np.abs(gx-7)-(.78*gy+1.), 0)
    corner = np.maximum(np.hypot(.80*(gx-7), gy)-13.75, 0)
    for c, val in ((py, gy-7), (px, gx-7), (yy, (gy-7)**2),
                   (xx, (gx-7)**2), (sector, -1.6*spill**2-1.4*corner**2)):
        ps[:, c] = val
    clock = channels(16)
    pt[np.arange(16), clock] = 1

    def attention(i, kind, h):
        p = f"blocks.{i}.attn_{kind}."
        a = w[p+"qkv.weight"]
        j = 64*h
        return (a[j:j+64], w[p+"qkv.bias"][j:j+64], a[384+j:448+j],
                a[768+j:832+j], w[p+"proj.weight"][:, j:j+64])

    def route(a, src):
        b = {}
        for j, c in enumerate(src):
            d = channel()
            a[3][j, c] = a[4][d, j] = 1
            b[c] = d
        return b

    def temporal(i, h, src, keys=()):
        a = attention(i, "temporal", h)
        a[1][0] = 8
        for c, v in keys:
            a[2][0, c] += v
        return route(a, src)

    def gaussian(i, h, src, cy, cx, sy, sx, keys=(),
                 qy=None, qx=None, fy=0., fx=0.):
        a = attention(i, "spatial", h)
        a[1][0] = 8*(cy-7)/sy**2
        a[1][1] = 8*(cx-7)/sx**2
        if qy is not None:
            a[0][0, qy] = 8*fy/sy**2
        if qx is not None:
            a[0][1, qx] = 8*fx/sx**2
        a[2][0, py] = a[2][1, px] = 1
        a[1][2] = 8
        a[2][2, yy], a[2][2, xx] = -.5/sy**2, -.5/sx**2
        a[2][2, sector] = 1
        for c, v in keys:
            a[2][2, c] += v
        return route(a, src)

    def local(i, h, src, sy, sx, keys=(), dy=0., dx=0.):
        return gaussian(i, h, src, 7+dy, 7+dx, sy, sx, keys,
                        py, px, 1., 1.)

    used = [0]*12

    def neuron(i, dst, terms, bias, gain, out):
        j = used[i]
        used[i] += 1
        p = f"blocks.{i}."
        for c, v in terms:
            w[p+"fc1.weight"][j, c] += gain*v
        w[p+"fc1.bias"][j] = gain*bias
        w[p+"fc2.weight"][dst, j] = out

    def ramp(i, dst, terms, bias=0., amp=1.):
        neuron(i, dst, terms, bias, 12., amp/12)
        neuron(i, dst, terms, bias-1., 12., -amp/12)

    def bounded(i, terms, bias=0.):
        c = channel()
        ramp(i, c, terms, bias)
        return c

    def linear(i, terms, bias=0.):
        c = channel()
        neuron(i, c, terms, bias, 1., 1.)
        neuron(i, c, terms, bias, -1., -1.)
        return c

    def mag(i, dst, terms, amp):
        for s in (-1, 1):
            neuron(i, dst, terms, 0., s*48., amp/48)

    def product(i, a, b):
        c = channel()
        k = .22
        z = 1/(4*np.sqrt(2/np.pi)*k*k)
        for side in (-1, 1):
            for s in (-1, 1):
                neuron(i, c, [(a, 1.), (b, side)], 0., s*k, side*z)
        return c

    raw = [mean] + quad + edge
    avg = temporal(0, 0, raw)
    a = attention(0, "temporal", 1)
    for t in range(16):
        a[0][max(0, t-1), clock[t]] = 144
        a[2][t, clock[t]] = 1
    prev = route(a, raw)
    am = avg[mean]
    tissue = local(0, 0, [am], 1.65, 4.25, [(am, 8.5)])[am]
    ambient = local(0, 1, [am], 2.1, 2.1)[am]

    # The first mask discounts completely black regions. The second allows
    # black blood but sets its threshold relative to tissue at similar depth.
    blood, dark = channels(2)
    for q in tiles:
        ramp(0, blood, [(tissue, 2.8), (ambient, 1.3), (q, -9.)],
             1.02, 1/16)
        ramp(0, blood, [(q, -48.)], .90, -.36/16)
        ramp(0, dark, [(tissue, 6.8), (q, -14.)], .50, 1/16)
    support = bounded(0, [(tissue, 5.6), (ambient, 1.7)], -.33)
    top = linear(0, [(mean, 1.)])
    for q in tiles:
        neuron(0, top, [(q, 1), (mean, -1)], 0., 60., 2.8/(16*60))
    motion, detail, vert, horiz, grain = channels(5)
    for group, weight in ((quad, .64), (edge, .36)):
        for c in group:
            mag(0, motion, [(c, 1), (avg[c], -1)], .65*weight/len(group))
            mag(0, motion, [(c, 1), (prev[c], -1)], .35*weight/len(group))
    for group, dst in ((line+arc+ring, detail), (tex, grain),
                       ([edge[0], line[0]], vert), ([edge[2], line[2]], horiz)):
        for c in group:
            mag(0, dst, [(c, 1)], 1/len(group))

    tm = temporal(1, 0, [blood, top, motion, detail, vert, horiz, grain])
    floor = temporal(1, 1, [top], [(top, -11.)])[top]
    ceil = temporal(1, 2, [top], [(top, 11.)])[top]
    near = local(1, 0, [blood], .88, .88)[blood]
    wide = local(1, 1, [blood, tm[blood], tm[motion], tm[top]], 1.95, 1.95)
    inner = local(1, 2, [dark], 1.20, 1.20)[dark]
    core = bounded(1, [(blood, .68), (near, .65), (support, .32)], -.49)
    bulk = bounded(1, [(near, .46), (wide[blood], .88), (support, .30)], -.51)
    lumen = bounded(1, [(dark, .69), (inner, .67), (support, .43)], -.59)
    contact = bounded(1, [(wide[tm[blood]], 2.2), (support, .42)], -.58)
    relief = bounded(1, [(tm[top], 2.9), (wide[tm[top]], -2.9),
                         (tm[detail], 1.5), (tm[grain], 1.1)], .10)
    still = linear(1, [(wide[tm[motion]], 6.5), (tm[motion], -6.5),
                       (ceil, -.60), (floor, .60)])

    sites = [(5.60, 8.65, 2.05, 1.80), (5.95, 4.45, 1.92, 1.68),
             (10.45, 8.95, 1.85, 1.90), (10.30, 4.50, 1.85, 1.80),
             (6.85, 6.05, 1.55, 2.20), (9.80, 10.05, 1.65, 1.70)]
    base = [gaussian(2, h, [core, bulk], *loc, keys=[(support, .65)])
            for h, loc in enumerate(sites)]
    pairs = [(0, 2), (1, 3), (4, 5)]
    phase, alternate = [], []
    for j, (vi, ai) in enumerate(pairs):
        v, atr = base[vi], base[ai]
        keys = [(v[core], 34.), (v[bulk], 12.), (atr[core], -5.)]
        filled = temporal(3, 2*j, [core, lumen], keys)
        contracted = temporal(3, 2*j+1, [core, lumen],
                              [(c, -s) for c, s in keys])
        phase.append((filled[core], contracted[core]))
        alternate.append((filled[lumen], contracted[lumen]))

    maps = [c for pair in phase for c in pair]
    left = local(3, 0, maps, .73, .70, dx=-1.75)
    right = local(3, 1, maps, .73, .70, dx=1.75)
    upper = local(3, 2, maps, .73, .73, dy=-1.65)
    lower = local(3, 3, maps, .73, .73, dy=1.65)

    def extent(c, a, b):
        d = linear(3, [(c, .22), (a[c], .39), (b[c], .39)])
        mag(3, d, [(a[c], 1.), (b[c], -1.)], -.39)
        return d

    width = {c: extent(c, left, right) for c in maps}
    length = {c: extent(c, upper, lower) for c in maps}

    chambers, centers = [], []
    for h, loc in enumerate(sites):
        j = (0, 1, 0, 1, 2, 2)[h]
        d, s = phase[j]
        peak = s if h in (2, 3, 5) else d
        center = gaussian(4, h, [py, px], *loc,
                          keys=[(peak, 2.4), (width[peak], 2.0), (support, 1.)])
        centers.append(center)
        cy, cx, sy, sx = loc
        f = .74
        src = [d, s, width[d], width[s], length[d], length[s], *alternate[j]]
        reg = gaussian(5, h, src, 7+(1-f)*(cy-7), 7+(1-f)*(cx-7),
                       sy, sx, [(support, .55)], center[py], center[px], f, f)
        chambers.append([reg[c] for c in src])
    lv, rv, la, ra, plv, pla = chambers
    D, S, WD, WS, LD, LS, AD, AC = range(8)

    junctions = []
    for vi, ai in pairs:
        junctions.append([
            linear(4, [(centers[vi][c], .50), (centers[ai][c], .50)])
            for c in (py, px)
        ])

    calc = [tm[top], floor, relief, still]
    sel = [(tm[top], 8.), (relief, 2.), (contact, 2.1), (support, 1.2)]
    focus = [gaussian(6, h, calc, *loc, keys=sel)
             for h, loc in enumerate(((6.55, 7.15, 1.45, 1.45),
                                      (6.80, 9.45, 1.35, 1.55)))]
    broad = gaussian(6, 2, calc, 8.25, 7.05, 3.5, 3.4,
                     keys=[(tm[top], 8.), (relief, 1.7), (support, 1.2)])
    field = gaussian(6, 3, [core, support], 7.4, 7., 3.7, 3.65)
    mid = gaussian(6, 4, [core, tm[vert], tm[horiz]], 6.0, 6.60, 1.85, .78)
    pd, pc = phase[2]
    root = gaussian(6, 5, [pd, pc, width[pd], width[pc]],
                    6.95, 9.55, 1.12, 1.42)

    at = [(broad[tm[top]], 1.14), (broad[floor], 1.00),
          (broad[relief], .31), (broad[still], .43)]
    for f in focus:
        at += [(f[tm[top]], -.57), (f[floor], -.50),
               (f[relief], -.155), (f[still], -.215)]
    at += [(lv[WD], -.115), (plv[WD], -.115), (field[core], .23),
           (mid[core], -.11), (field[core], .11)]
    as_score = linear(6, at, -.138)

    apical = bounded(6, [(lv[D], .68), (rv[D], .68), (mid[core], -1.36),
                         (mid[tm[vert]], 1.45), (mid[tm[horiz]], -.95),
                         (la[S], 1.75), (la[D], -1.75),
                         (ra[S], 1.25), (ra[D], -1.25)], .47)

    mov = tm[motion]
    ann_r = gaussian(7, 0, [mov], 8.0, 4.25, 1.25, 1.45)[mov]
    ann_l = gaussian(7, 1, [mov], 8.0, 8.85, 1.25, 1.5)[mov]
    d_l, s_l = phase[0]
    d_r, s_r = phase[1]
    ant = gaussian(7, 2, [pd, pc, width[pd], width[pc]],
                   3.65, 6.85, 1.28, 1.85)
    wall_r = gaussian(7, 3, [mov], 6.0, 3.35, 1.55, 1.15)[mov]
    wall_l = gaussian(7, 4, [mov], 6.0, 10.10, 1.55, 1.15)[mov]
    pooled = gaussian(7, 5, [d_l, s_l, d_r, s_r, pd, pc],
                      7.5, 7., 3.5, 3.5)

    mr_ap = linear(7, [
        (la[S], .96), (la[D], .49), (lv[D], -.61), (ra[S], -.15),
        (pooled[s_l], -.21), (lv[S], .22),
        (la[WS], .48), (lv[WD], -.32), (ra[WS], -.16),
        (la[LS], .20), (ra[LS], -.20),
        (wall_l, .45), (ann_l, -.45)], -.416)
    mr_long = linear(7, [
        (pla[S], .78), (pla[D], .45), (plv[D], -.50),
        (root[pc], -.32), (pooled[pc], -.18),
        (pla[WS], .59), (root[width[pc]], -.42), (plv[WD], -.17),
        (plv[S], .18)], -.28)

    tr_ap = linear(7, [
        (rv[S], .92), (rv[D], -.35), (lv[S], -.28), (pooled[s_r], -.12),
        (rv[WD], .78), (lv[WD], -.38), (rv[LD], -.40),
        (rv[WS], .40), (rv[WD], -.24), (lv[WS], -.16),
        (ra[D], .40), (ra[S], .22), (la[D], -.19),
        (pooled[d_r], -.18), (ann_l, 1.3), (ann_r, -1.95),
        (wall_r, .65)], -.246)
    tr_long = linear(7, [
        (ant[pc], .68), (ant[pd], .28), (pooled[pc], -.45),
        (plv[S], -.27), (ant[width[pc]], .58),
        (plv[WD], -.39), (pooled[pd], -.19)], -.17)

    # Opposing spatial queries start on either side of the estimated AV
    # center. Dark, supported pixels pull each query into the blood column.
    # Their projected separation is smaller for a narrow central opening.
    # Use an oblique transverse direction for the long-axis hypothesis.
    spans = []
    for j, (vi, ai) in enumerate(pairs):
        d, s = alternate[j]
        yc, xc = junctions[j]
        cy = (sites[vi][0]+sites[ai][0])*.5
        cx = (sites[vi][1]+sites[ai][1])*.5
        uy, ux = ((-.76, .65) if j == 2 else (0., 1.))
        f = .77
        side = []
        for k, sign in enumerate((-1., 1.)):
            side.append(gaussian(
                8, 2*j+k, [py, px, d], 7+(1-f)*(cy-7)+sign*1.18*uy,
                7+(1-f)*(cx-7)+sign*1.18*ux, 1.05, 1.12,
                [(d, 3.6), (support, 1.3)], yc, xc, f, f))
        a, b = side
        spans.append(linear(8, [
            (b[px], ux), (a[px], -ux), (b[py], uy), (a[py], -uy),
            (a[d], .36), (b[d], .36)], -2.55))

    alpha = linear(8, [(apical, .66)], .26)

    # Alternate-mask terms compare ipsilateral remodeling to the other
    # chambers, rather than treating global gain as chamber enlargement.
    m_ap = linear(9, [
        (mr_ap, .70), (spans[0], .22), (spans[1], -.08),
        (la[AC], .55), (la[AD], .28), (ra[AC], -.26),
        (lv[AD], -.30), (lv[AC], .13)], -.19)
    m_pl = linear(9, [
        (mr_long, .70), (spans[2], .23),
        (pla[AC], .63), (pla[AD], .25), (plv[AD], -.49),
        (plv[AC], .14)], -.24)
    t_ap = linear(9, [
        (tr_ap, .70), (spans[1], .24), (spans[0], -.10),
        (ra[AC], .37), (ra[AD], .25), (la[AC], -.38),
        (rv[AC], .51), (lv[AC], -.40), (lv[AD], -.15)], -.09)
    t_pl = linear(9, [(tr_long, .80), (t_ap, .20)])
    md = linear(9, [(m_ap, 1.), (m_pl, -1.)])
    td = linear(9, [(t_ap, 1.), (t_pl, -1.)])

    mm = product(10, alpha, md)
    mt = product(10, alpha, td)
    quality = bounded(10, [(field[support], .83)], .14)

    # All linear combinations must precede the last quality multiplication.
    # Route the component scores separately, then sum in the linear heads.
    parts = [as_score, m_pl, mm, t_pl, mt]
    consensus = temporal(11, 0, parts)
    weighted = {c: product(11, consensus[c], quality) for c in parts}
    for name, src in (("as", [as_score]), ("mr", [m_pl, mm]),
                      ("tr", [t_pl, mt])):
        a = zero(f"heads.{name}.weight", 2, 384)
        for c in src:
            a[:, weighted[c]] = (-1., 1.)
        zero(f"heads.{name}.bias", 2)
    return w
```

</details>

## Round 5

<details><summary>Prompt</summary>

Results of round 4 (you have 1 more revision(s) after this one).

We ran the network from your last reply on 200 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `as`: balanced accuracy 0.565 (chance 0.500), accuracy 0.565
AUROC of your `moderate_plus` probability: 0.585 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.537                          51
moderate_plus      0.593                          57
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              29            25
moderate_plus               22            32

Output `mr`: balanced accuracy 0.515 (chance 0.500), accuracy 0.515
AUROC of your `moderate_plus` probability: 0.530 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.220                          41
moderate_plus      0.810                         159
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              22            78
moderate_plus               19            81

Output `tr`: balanced accuracy 0.500 (chance 0.500), accuracy 0.500
AUROC of your `moderate_plus` probability: 0.555 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.959                          94
moderate_plus      0.041                           4
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              47             2
moderate_plus               47             2

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # Keep the AS ranking feature and adjust its decision threshold separately.
    # For MR/TR, retain the long-axis scores, add a transverse chamber-spread
    # comparison, and mix in apical evidence only AFTER both scores exist.
    # The latter matters: neurons in one fc1/fc2 pair run in parallel.
    # These B-mode features are research proxies, not validated clinical grades.
    w = {}

    def zero(name, *shape):
        w[name] = np.zeros(shape, dtype=np.float32)
        return w[name]

    ps = zero("pos_spatial", 196, 384)
    pt = zero("pos_temporal", 16, 384)
    pe = zero("patch_embed.weight", 384, 256)
    zero("patch_embed.bias", 384)
    for i in range(12):
        p = f"blocks.{i}."
        for kind in ("temporal", "spatial"):
            a = p + "attn_" + kind + "."
            zero(a + "qkv.weight", 1152, 384)
            zero(a + "qkv.bias", 1152)
            zero(a + "proj.weight", 384, 384)
            zero(a + "proj.bias", 384)
        zero(p + "fc1.weight", 1536, 384)
        zero(p + "fc1.bias", 1536)
        zero(p + "fc2.weight", 384, 1536)
        zero(p + "fc2.bias", 384)

    cursor = 0

    def channel():
        nonlocal cursor
        c = cursor
        cursor += 1
        assert cursor <= 384
        return c

    def channels(n):
        return [channel() for _ in range(n)]

    u = (np.arange(16) - 7.5) / 8
    y, x = np.meshgrid(u, u, indexing="ij")
    rad = np.hypot(x, y)

    def kernel(z, dc=False):
        z = np.asarray(z, np.float64)
        if dc:
            z = z / z.sum()
        else:
            z = z - z.mean()
            z = z / np.maximum(z, 0).sum()
        c = channel()
        pe[c] = z.ravel()
        return c

    mean = kernel(np.ones_like(x), True)
    tiles = []
    for iy in range(4):
        for ix in range(4):
            z = np.zeros_like(x)
            z[4*iy:4*iy+4, 4*ix:4*ix+4] = 1
            tiles.append(kernel(z, True))
    quad = [kernel(a & b, True) for a in (y < 0, y > 0)
            for b in (x < 0, x > 0)]
    edge, line, arc = [], [], []
    for th in np.arange(4)*np.pi/4:
        n = x*np.cos(th) + y*np.sin(th)
        t = y*np.cos(th) - x*np.sin(th)
        edge.append(kernel(np.tanh(4*n)))
        line.append(kernel(np.exp(-(n/.24)**2)))
        arc.append(kernel(np.exp(-((n-.8*t*t+.23)/.22)**2)))
    ring = [kernel(np.exp(-((rad-.65)/.19)**2)),
            kernel(np.exp(-(rad/.43)**2))]
    tex = [kernel(np.cos(np.pi*f*d)*np.exp(-1.7*rad*rad))
           for d in (x, y, (x+y)/np.sqrt(2), (x-y)/np.sqrt(2))
           for f in (3, 5)]

    gy, gx = np.indices((14, 14), dtype=float).reshape(2, -1) + .5
    py, px, yy, xx, sector = channels(5)
    spill = np.maximum(np.abs(gx-7)-(.78*gy+1.), 0)
    corner = np.maximum(np.hypot(.80*(gx-7), gy)-13.75, 0)
    for c, val in ((py, gy-7), (px, gx-7), (yy, (gy-7)**2),
                   (xx, (gx-7)**2), (sector, -1.6*spill**2-1.4*corner**2)):
        ps[:, c] = val
    clock = channels(16)
    pt[np.arange(16), clock] = 1

    def attention(i, kind, h):
        p = f"blocks.{i}.attn_{kind}."
        a = w[p+"qkv.weight"]
        j = 64*h
        return (a[j:j+64], w[p+"qkv.bias"][j:j+64], a[384+j:448+j],
                a[768+j:832+j], w[p+"proj.weight"][:, j:j+64])

    def route(a, src):
        b = {}
        for j, c in enumerate(src):
            d = channel()
            a[3][j, c] = a[4][d, j] = 1
            b[c] = d
        return b

    def temporal(i, h, src, keys=()):
        a = attention(i, "temporal", h)
        a[1][0] = 8
        for c, v in keys:
            a[2][0, c] += v
        return route(a, src)

    def gaussian(i, h, src, cy, cx, sy, sx, keys=(),
                 qy=None, qx=None, fy=0., fx=0.):
        a = attention(i, "spatial", h)
        a[1][0] = 8*(cy-7)/sy**2
        a[1][1] = 8*(cx-7)/sx**2
        if qy is not None:
            a[0][0, qy] = 8*fy/sy**2
        if qx is not None:
            a[0][1, qx] = 8*fx/sx**2
        a[2][0, py] = a[2][1, px] = 1
        a[1][2] = 8
        a[2][2, yy], a[2][2, xx] = -.5/sy**2, -.5/sx**2
        a[2][2, sector] = 1
        for c, v in keys:
            a[2][2, c] += v
        return route(a, src)

    def local(i, h, src, sy, sx, keys=(), dy=0., dx=0.):
        return gaussian(i, h, src, 7+dy, 7+dx, sy, sx, keys,
                        py, px, 1., 1.)

    used = [0]*12

    def neuron(i, dst, terms, bias, gain, out):
        j = used[i]
        used[i] += 1
        p = f"blocks.{i}."
        for c, v in terms:
            w[p+"fc1.weight"][j, c] += gain*v
        w[p+"fc1.bias"][j] = gain*bias
        w[p+"fc2.weight"][dst, j] = out

    def ramp(i, dst, terms, bias=0., amp=1.):
        neuron(i, dst, terms, bias, 12., amp/12)
        neuron(i, dst, terms, bias-1., 12., -amp/12)

    def bounded(i, terms, bias=0.):
        c = channel()
        ramp(i, c, terms, bias)
        return c

    def linear(i, terms, bias=0.):
        c = channel()
        neuron(i, c, terms, bias, 1., 1.)
        neuron(i, c, terms, bias, -1., -1.)
        return c

    def mag(i, dst, terms, amp):
        for s in (-1, 1):
            neuron(i, dst, terms, 0., s*48., amp/48)

    def product(i, a, b):
        c = channel()
        k = .22
        z = 1/(4*np.sqrt(2/np.pi)*k*k)
        for side in (-1, 1):
            for s in (-1, 1):
                neuron(i, c, [(a, 1.), (b, side)], 0., s*k, side*z)
        return c

    raw = [mean] + quad + edge
    avg = temporal(0, 0, raw)
    a = attention(0, "temporal", 1)
    for t in range(16):
        a[0][max(0, t-1), clock[t]] = 144
        a[2][t, clock[t]] = 1
    prev = route(a, raw)
    am = avg[mean]
    tissue = local(0, 0, [am], 1.65, 4.25, [(am, 8.5)])[am]
    ambient = local(0, 1, [am], 2.1, 2.1)[am]

    blood, dark = channels(2)
    for q in tiles:
        ramp(0, blood, [(tissue, 2.8), (ambient, 1.3), (q, -9.)],
             1.02, 1/16)
        ramp(0, blood, [(q, -48.)], .90, -.36/16)
        ramp(0, dark, [(tissue, 6.8), (q, -14.)], .50, 1/16)
    support = bounded(0, [(tissue, 5.6), (ambient, 1.7)], -.33)
    top = linear(0, [(mean, 1.)])
    for q in tiles:
        neuron(0, top, [(q, 1), (mean, -1)], 0., 60., 2.8/(16*60))
    motion, detail, vert, horiz, grain = channels(5)
    for group, weight in ((quad, .64), (edge, .36)):
        for c in group:
            mag(0, motion, [(c, 1), (avg[c], -1)], .65*weight/len(group))
            mag(0, motion, [(c, 1), (prev[c], -1)], .35*weight/len(group))
    for group, dst in ((line+arc+ring, detail), (tex, grain),
                       ([edge[0], line[0]], vert), ([edge[2], line[2]], horiz)):
        for c in group:
            mag(0, dst, [(c, 1)], 1/len(group))

    tm = temporal(1, 0, [blood, top, motion, detail, vert, horiz, grain])
    floor = temporal(1, 1, [top], [(top, -11.)])[top]
    ceil = temporal(1, 2, [top], [(top, 11.)])[top]
    near = local(1, 0, [blood], .88, .88)[blood]
    wide = local(1, 1, [blood, tm[blood], tm[motion], tm[top]], 1.95, 1.95)
    inner = local(1, 2, [dark], 1.20, 1.20)[dark]
    core = bounded(1, [(blood, .68), (near, .65), (support, .32)], -.49)
    bulk = bounded(1, [(near, .46), (wide[blood], .88), (support, .30)], -.51)
    lumen = bounded(1, [(dark, .69), (inner, .67), (support, .43)], -.59)
    contact = bounded(1, [(wide[tm[blood]], 2.2), (support, .42)], -.58)
    relief = bounded(1, [(tm[top], 2.9), (wide[tm[top]], -2.9),
                         (tm[detail], 1.5), (tm[grain], 1.1)], .10)
    still = linear(1, [(wide[tm[motion]], 6.5), (tm[motion], -6.5),
                       (ceil, -.60), (floor, .60)])

    sites = [(5.60, 8.65, 2.05, 1.80), (5.95, 4.45, 1.92, 1.68),
             (10.45, 8.95, 1.85, 1.90), (10.30, 4.50, 1.85, 1.80),
             (6.85, 6.05, 1.55, 2.20), (9.80, 10.05, 1.65, 1.70)]
    base = [gaussian(2, h, [core, bulk], *loc, keys=[(support, .65)])
            for h, loc in enumerate(sites)]
    pairs = [(0, 2), (1, 3), (4, 5)]
    phase, alternate = [], []
    for j, (vi, ai) in enumerate(pairs):
        v, atr = base[vi], base[ai]
        keys = [(v[core], 34.), (v[bulk], 12.), (atr[core], -5.)]
        filled = temporal(3, 2*j, [core, lumen], keys)
        contracted = temporal(3, 2*j+1, [core, lumen],
                              [(c, -s) for c, s in keys])
        phase.append((filled[core], contracted[core]))
        alternate.append((filled[lumen], contracted[lumen]))

    maps = [c for pair in phase for c in pair]
    left = local(3, 0, maps, .73, .70, dx=-1.75)
    right = local(3, 1, maps, .73, .70, dx=1.75)
    upper = local(3, 2, maps, .73, .73, dy=-1.65)
    lower = local(3, 3, maps, .73, .73, dy=1.65)

    def extent(c, a, b):
        d = linear(3, [(c, .22), (a[c], .39), (b[c], .39)])
        mag(3, d, [(a[c], 1.), (b[c], -1.)], -.39)
        return d

    width = {c: extent(c, left, right) for c in maps}
    length = {c: extent(c, upper, lower) for c in maps}

    chambers, centers = [], []
    which = (0, 1, 0, 1, 2, 2)
    for h, loc in enumerate(sites):
        j = which[h]
        d, s = phase[j]
        peak = s if h in (2, 3, 5) else d
        center = gaussian(4, h, [py, px], *loc,
                          keys=[(peak, 2.4), (width[peak], 2.0), (support, 1.)])
        centers.append(center)
        cy, cx, sy, sx = loc
        f = .74
        src = [d, s, width[d], width[s], length[d], length[s], *alternate[j]]
        reg = gaussian(5, h, src, 7+(1-f)*(cy-7), 7+(1-f)*(cx-7),
                       sy, sx, [(support, .55)], center[py], center[px], f, f)
        chambers.append([reg[c] for c in src])
    lv, rv, la, ra, plv, pla = chambers
    D, S, WD, WS, LD, LS, AD, AC = range(8)

    junctions = []
    for vi, ai in pairs:
        junctions.append([
            linear(4, [(centers[vi][c], .50), (centers[ai][c], .50)])
            for c in (py, px)
        ])

    calc = [tm[top], floor, relief, still]
    sel = [(tm[top], 8.), (relief, 2.), (contact, 2.1), (support, 1.2)]
    focus = [gaussian(6, h, calc, *loc, keys=sel)
             for h, loc in enumerate(((6.55, 7.15, 1.45, 1.45),
                                      (6.80, 9.45, 1.35, 1.55)))]
    broad = gaussian(6, 2, calc, 8.25, 7.05, 3.5, 3.4,
                     keys=[(tm[top], 8.), (relief, 1.7), (support, 1.2)])
    field = gaussian(6, 3, [core, support], 7.4, 7., 3.7, 3.65)
    mid = gaussian(6, 4, [core, tm[vert], tm[horiz]], 6.0, 6.60, 1.85, .78)
    pd, pc = phase[2]
    root = gaussian(6, 5, [pd, pc, width[pd], width[pc]],
                    6.95, 9.55, 1.12, 1.42)

    at = [(broad[tm[top]], 1.14), (broad[floor], 1.00),
          (broad[relief], .31), (broad[still], .43)]
    for f in focus:
        at += [(f[tm[top]], -.57), (f[floor], -.50),
               (f[relief], -.155), (f[still], -.215)]
    at += [(lv[WD], -.115), (plv[WD], -.115), (field[core], .23),
           (mid[core], -.11), (field[core], .11)]
    as_score = linear(6, at, -.066)
    apical = bounded(6, [(lv[D], .68), (rv[D], .68), (mid[core], -1.36),
                         (mid[tm[vert]], 1.45), (mid[tm[horiz]], -.95),
                         (la[S], 1.75), (la[D], -1.75),
                         (ra[S], 1.25), (ra[D], -1.25)], .47)

    mov = tm[motion]
    ann_r = gaussian(7, 0, [mov], 8.0, 4.25, 1.25, 1.45)[mov]
    ann_l = gaussian(7, 1, [mov], 8.0, 8.85, 1.25, 1.5)[mov]
    d_l, s_l = phase[0]
    d_r, s_r = phase[1]
    ant = gaussian(7, 2, [pd, pc, width[pd], width[pc]],
                   3.65, 6.85, 1.28, 1.85)
    wall_r = gaussian(7, 3, [mov], 6.0, 3.35, 1.55, 1.15)[mov]
    wall_l = gaussian(7, 4, [mov], 6.0, 10.10, 1.55, 1.15)[mov]
    pooled = gaussian(7, 5, [d_l, s_l, d_r, s_r, pd, pc],
                      7.5, 7., 3.5, 3.5)

    mr_ap = linear(7, [
        (la[S], .96), (la[D], .49), (lv[D], -.61), (ra[S], -.15),
        (pooled[s_l], -.21), (lv[S], .22),
        (la[WS], .48), (lv[WD], -.32), (ra[WS], -.16),
        (la[LS], .20), (ra[LS], -.20),
        (wall_l, .45), (ann_l, -.45)], -.416)
    mr_long = linear(7, [
        (pla[S], .78), (pla[D], .45), (plv[D], -.50),
        (root[pc], -.32), (pooled[pc], -.18),
        (pla[WS], .59), (root[width[pc]], -.42), (plv[WD], -.17),
        (plv[S], .18)], -.28)
    tr_ap = linear(7, [
        (rv[S], .92), (rv[D], -.35), (lv[S], -.28), (pooled[s_r], -.12),
        (rv[WD], .78), (lv[WD], -.38), (rv[LD], -.40),
        (rv[WS], .40), (rv[WD], -.24), (lv[WS], -.16),
        (ra[D], .40), (ra[S], .22), (la[D], -.19),
        (pooled[d_r], -.18), (ann_l, 1.3), (ann_r, -1.95),
        (wall_r, .65)], -.246)
    tr_long = linear(7, [
        (ant[pc], .68), (ant[pd], .28), (pooled[pc], -.45),
        (plv[S], -.27), (ant[width[pc]], .58),
        (plv[WD], -.39), (pooled[pd], -.19)], -.17)

    spans = []
    for j, (vi, ai) in enumerate(pairs):
        d, s = alternate[j]
        yc, xc = junctions[j]
        cy = (sites[vi][0]+sites[ai][0])*.5
        cx = (sites[vi][1]+sites[ai][1])*.5
        uy, ux = ((-.76, .65) if j == 2 else (0., 1.))
        f = .77
        side = []
        for k, sign in enumerate((-1., 1.)):
            side.append(gaussian(
                8, 2*j+k, [py, px, d], 7+(1-f)*(cy-7)+sign*1.18*uy,
                7+(1-f)*(cx-7)+sign*1.18*ux, 1.05, 1.12,
                [(d, 3.6), (support, 1.3)], yc, xc, f, f))
        a, b = side
        spans.append(linear(8, [
            (b[px], ux), (a[px], -ux), (b[py], uy), (a[py], -uy),
            (a[d], .36), (b[d], .36)], -2.55))

    # Gates are built before the scores they will multiply. Retain a
    # substantial long-axis contribution when apical localization is weak.
    m_gate = linear(8, [(apical, .44)], .12)
    t_gate = linear(8, [(apical, .36)], .10)
    quality = bounded(8, [(field[support], .83)], .14)

    # Compute centered transverse variance of blood-weighted positions,
    # normalized by the window variance. Unlike a fixed-coordinate second
    # moment, a centroid shift alone does not imply a wider chamber.
    spread = []
    for h, (cy, cx, sy, sx) in enumerate(sites):
        j = which[h]
        k = 1 if h in (2, 3, 5) else 0
        b = gaussian(9, h, [px, xx], cy, cx, sy, sx,
                     keys=[(alternate[j][k], 3.0), (phase[j][k], 1.5),
                           (support, 1.25)])
        off = cx-7
        v = linear(9, [(b[xx], 1/sx**2), (b[px], -2*off/sx**2)],
                   off**2/sx**2)
        # Subtract (E[x]-off)^2/sx^2 using the even part of GELU near 0.
        g = .10
        coef = -1/(np.sqrt(2/np.pi)*g*g*sx*sx)
        for sign in (-1., 1.):
            neuron(9, v, [(b[px], 1.)], -off, sign*g, coef)
        spread.append(v)

    m_ap = linear(9, [
        (mr_ap, .70), (spans[0], .22), (spans[1], -.08),
        (la[AC], .55), (la[AD], .28), (ra[AC], -.26),
        (lv[AD], -.30), (lv[AC], .13)], -.32)
    m_pl = linear(9, [
        (mr_long, .70), (spans[2], .23),
        (pla[AC], .63), (pla[AD], .25), (plv[AD], -.49),
        (plv[AC], .14)], -.42)
    t_ap = linear(9, [
        (tr_ap, .70), (spans[1], .24), (spans[0], -.10),
        (ra[AC], .37), (ra[AD], .25), (la[AC], -.38),
        (rv[AC], .51), (lv[AC], -.40), (lv[AD], -.15)], -.12)
    t_pl = linear(9, [(tr_long, .80)], .205)

    # Evaluate long + gate*(apical-long). Both operands of each product
    # now come from earlier sublayers. Include the spread contrasts weakly.
    vl, vr, al, ar, vpl, apl = spread
    mb = linear(10, [(m_pl, 1.), (apl, .11), (vpl, -.11)])
    md = linear(10, [(m_ap, 1.), (m_pl, -1.), (al, .14), (ar, -.08),
                     (vl, -.06), (apl, -.11), (vpl, .11)])
    td = linear(10, [(t_ap, 1.), (t_pl, -1.), (vr, .12), (vl, -.12),
                     (ar, .08), (al, -.08)])
    mq = product(10, quality, m_gate)
    tq = product(10, quality, t_gate)

    parts = [as_score, mb, md, t_pl, td]
    consensus = temporal(11, 0, parts)
    out_as = product(11, consensus[as_score], quality)
    out_m0 = product(11, consensus[mb], quality)
    out_m1 = product(11, consensus[md], mq)
    out_t0 = product(11, consensus[t_pl], quality)
    out_t1 = product(11, consensus[td], tq)

    for name, src, threshold in (("as", [out_as], .057),
                                 ("mr", [out_m0, out_m1], 0.),
                                 ("tr", [out_t0, out_t1], 0.)):
        a = zero(f"heads.{name}.weight", 2, 384)
        for c in src:
            a[:, c] = (-1., 1.)
        b = zero(f"heads.{name}.bias", 2)
        b[:] = (threshold, -threshold)
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `as`: balanced accuracy 0.565 (chance 0.500), accuracy 0.565
AUROC of your `moderate_plus` probability: 0.596 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.500                          47
moderate_plus      0.630                          61
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              27            27
moderate_plus               20            34

Output `mr`: balanced accuracy 0.565 (chance 0.500), accuracy 0.565
AUROC of your `moderate_plus` probability: 0.536 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.470                          81
moderate_plus      0.660                         119
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              47            53
moderate_plus               34            66

Output `tr`: balanced accuracy 0.520 (chance 0.500), accuracy 0.520
AUROC of your `moderate_plus` probability: 0.531 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.347                          32
moderate_plus      0.694                          66
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              17            32
moderate_plus               15            34
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    # Keep the AS ranking feature and adjust its decision threshold separately.
    # For MR/TR, retain the long-axis scores, add a transverse chamber-spread
    # comparison, and mix in apical evidence only AFTER both scores exist.
    # The latter matters: neurons in one fc1/fc2 pair run in parallel.
    # These B-mode features are research proxies, not validated clinical grades.
    w = {}

    def zero(name, *shape):
        w[name] = np.zeros(shape, dtype=np.float32)
        return w[name]

    ps = zero("pos_spatial", 196, 384)
    pt = zero("pos_temporal", 16, 384)
    pe = zero("patch_embed.weight", 384, 256)
    zero("patch_embed.bias", 384)
    for i in range(12):
        p = f"blocks.{i}."
        for kind in ("temporal", "spatial"):
            a = p + "attn_" + kind + "."
            zero(a + "qkv.weight", 1152, 384)
            zero(a + "qkv.bias", 1152)
            zero(a + "proj.weight", 384, 384)
            zero(a + "proj.bias", 384)
        zero(p + "fc1.weight", 1536, 384)
        zero(p + "fc1.bias", 1536)
        zero(p + "fc2.weight", 384, 1536)
        zero(p + "fc2.bias", 384)

    cursor = 0

    def channel():
        nonlocal cursor
        c = cursor
        cursor += 1
        assert cursor <= 384
        return c

    def channels(n):
        return [channel() for _ in range(n)]

    u = (np.arange(16) - 7.5) / 8
    y, x = np.meshgrid(u, u, indexing="ij")
    rad = np.hypot(x, y)

    def kernel(z, dc=False):
        z = np.asarray(z, np.float64)
        if dc:
            z = z / z.sum()
        else:
            z = z - z.mean()
            z = z / np.maximum(z, 0).sum()
        c = channel()
        pe[c] = z.ravel()
        return c

    mean = kernel(np.ones_like(x), True)
    tiles = []
    for iy in range(4):
        for ix in range(4):
            z = np.zeros_like(x)
            z[4*iy:4*iy+4, 4*ix:4*ix+4] = 1
            tiles.append(kernel(z, True))
    quad = [kernel(a & b, True) for a in (y < 0, y > 0)
            for b in (x < 0, x > 0)]
    edge, line, arc = [], [], []
    for th in np.arange(4)*np.pi/4:
        n = x*np.cos(th) + y*np.sin(th)
        t = y*np.cos(th) - x*np.sin(th)
        edge.append(kernel(np.tanh(4*n)))
        line.append(kernel(np.exp(-(n/.24)**2)))
        arc.append(kernel(np.exp(-((n-.8*t*t+.23)/.22)**2)))
    ring = [kernel(np.exp(-((rad-.65)/.19)**2)),
            kernel(np.exp(-(rad/.43)**2))]
    tex = [kernel(np.cos(np.pi*f*d)*np.exp(-1.7*rad*rad))
           for d in (x, y, (x+y)/np.sqrt(2), (x-y)/np.sqrt(2))
           for f in (3, 5)]

    gy, gx = np.indices((14, 14), dtype=float).reshape(2, -1) + .5
    py, px, yy, xx, sector = channels(5)
    spill = np.maximum(np.abs(gx-7)-(.78*gy+1.), 0)
    corner = np.maximum(np.hypot(.80*(gx-7), gy)-13.75, 0)
    for c, val in ((py, gy-7), (px, gx-7), (yy, (gy-7)**2),
                   (xx, (gx-7)**2), (sector, -1.6*spill**2-1.4*corner**2)):
        ps[:, c] = val
    clock = channels(16)
    pt[np.arange(16), clock] = 1

    def attention(i, kind, h):
        p = f"blocks.{i}.attn_{kind}."
        a = w[p+"qkv.weight"]
        j = 64*h
        return (a[j:j+64], w[p+"qkv.bias"][j:j+64], a[384+j:448+j],
                a[768+j:832+j], w[p+"proj.weight"][:, j:j+64])

    def route(a, src):
        b = {}
        for j, c in enumerate(src):
            d = channel()
            a[3][j, c] = a[4][d, j] = 1
            b[c] = d
        return b

    def temporal(i, h, src, keys=()):
        a = attention(i, "temporal", h)
        a[1][0] = 8
        for c, v in keys:
            a[2][0, c] += v
        return route(a, src)

    def gaussian(i, h, src, cy, cx, sy, sx, keys=(),
                 qy=None, qx=None, fy=0., fx=0.):
        a = attention(i, "spatial", h)
        a[1][0] = 8*(cy-7)/sy**2
        a[1][1] = 8*(cx-7)/sx**2
        if qy is not None:
            a[0][0, qy] = 8*fy/sy**2
        if qx is not None:
            a[0][1, qx] = 8*fx/sx**2
        a[2][0, py] = a[2][1, px] = 1
        a[1][2] = 8
        a[2][2, yy], a[2][2, xx] = -.5/sy**2, -.5/sx**2
        a[2][2, sector] = 1
        for c, v in keys:
            a[2][2, c] += v
        return route(a, src)

    def local(i, h, src, sy, sx, keys=(), dy=0., dx=0.):
        return gaussian(i, h, src, 7+dy, 7+dx, sy, sx, keys,
                        py, px, 1., 1.)

    used = [0]*12

    def neuron(i, dst, terms, bias, gain, out):
        j = used[i]
        used[i] += 1
        p = f"blocks.{i}."
        for c, v in terms:
            w[p+"fc1.weight"][j, c] += gain*v
        w[p+"fc1.bias"][j] = gain*bias
        w[p+"fc2.weight"][dst, j] = out

    def ramp(i, dst, terms, bias=0., amp=1.):
        neuron(i, dst, terms, bias, 12., amp/12)
        neuron(i, dst, terms, bias-1., 12., -amp/12)

    def bounded(i, terms, bias=0.):
        c = channel()
        ramp(i, c, terms, bias)
        return c

    def linear(i, terms, bias=0.):
        c = channel()
        neuron(i, c, terms, bias, 1., 1.)
        neuron(i, c, terms, bias, -1., -1.)
        return c

    def mag(i, dst, terms, amp):
        for s in (-1, 1):
            neuron(i, dst, terms, 0., s*48., amp/48)

    def product(i, a, b):
        c = channel()
        k = .22
        z = 1/(4*np.sqrt(2/np.pi)*k*k)
        for side in (-1, 1):
            for s in (-1, 1):
                neuron(i, c, [(a, 1.), (b, side)], 0., s*k, side*z)
        return c

    raw = [mean] + quad + edge
    avg = temporal(0, 0, raw)
    a = attention(0, "temporal", 1)
    for t in range(16):
        a[0][max(0, t-1), clock[t]] = 144
        a[2][t, clock[t]] = 1
    prev = route(a, raw)
    am = avg[mean]
    tissue = local(0, 0, [am], 1.65, 4.25, [(am, 8.5)])[am]
    ambient = local(0, 1, [am], 2.1, 2.1)[am]

    blood, dark = channels(2)
    for q in tiles:
        ramp(0, blood, [(tissue, 2.8), (ambient, 1.3), (q, -9.)],
             1.02, 1/16)
        ramp(0, blood, [(q, -48.)], .90, -.36/16)
        ramp(0, dark, [(tissue, 6.8), (q, -14.)], .50, 1/16)
    support = bounded(0, [(tissue, 5.6), (ambient, 1.7)], -.33)
    top = linear(0, [(mean, 1.)])
    for q in tiles:
        neuron(0, top, [(q, 1), (mean, -1)], 0., 60., 2.8/(16*60))
    motion, detail, vert, horiz, grain = channels(5)
    for group, weight in ((quad, .64), (edge, .36)):
        for c in group:
            mag(0, motion, [(c, 1), (avg[c], -1)], .65*weight/len(group))
            mag(0, motion, [(c, 1), (prev[c], -1)], .35*weight/len(group))
    for group, dst in ((line+arc+ring, detail), (tex, grain),
                       ([edge[0], line[0]], vert), ([edge[2], line[2]], horiz)):
        for c in group:
            mag(0, dst, [(c, 1)], 1/len(group))

    tm = temporal(1, 0, [blood, top, motion, detail, vert, horiz, grain])
    floor = temporal(1, 1, [top], [(top, -11.)])[top]
    ceil = temporal(1, 2, [top], [(top, 11.)])[top]
    near = local(1, 0, [blood], .88, .88)[blood]
    wide = local(1, 1, [blood, tm[blood], tm[motion], tm[top]], 1.95, 1.95)
    inner = local(1, 2, [dark], 1.20, 1.20)[dark]
    core = bounded(1, [(blood, .68), (near, .65), (support, .32)], -.49)
    bulk = bounded(1, [(near, .46), (wide[blood], .88), (support, .30)], -.51)
    lumen = bounded(1, [(dark, .69), (inner, .67), (support, .43)], -.59)
    contact = bounded(1, [(wide[tm[blood]], 2.2), (support, .42)], -.58)
    relief = bounded(1, [(tm[top], 2.9), (wide[tm[top]], -2.9),
                         (tm[detail], 1.5), (tm[grain], 1.1)], .10)
    still = linear(1, [(wide[tm[motion]], 6.5), (tm[motion], -6.5),
                       (ceil, -.60), (floor, .60)])

    sites = [(5.60, 8.65, 2.05, 1.80), (5.95, 4.45, 1.92, 1.68),
             (10.45, 8.95, 1.85, 1.90), (10.30, 4.50, 1.85, 1.80),
             (6.85, 6.05, 1.55, 2.20), (9.80, 10.05, 1.65, 1.70)]
    base = [gaussian(2, h, [core, bulk], *loc, keys=[(support, .65)])
            for h, loc in enumerate(sites)]
    pairs = [(0, 2), (1, 3), (4, 5)]
    phase, alternate = [], []
    for j, (vi, ai) in enumerate(pairs):
        v, atr = base[vi], base[ai]
        keys = [(v[core], 34.), (v[bulk], 12.), (atr[core], -5.)]
        filled = temporal(3, 2*j, [core, lumen], keys)
        contracted = temporal(3, 2*j+1, [core, lumen],
                              [(c, -s) for c, s in keys])
        phase.append((filled[core], contracted[core]))
        alternate.append((filled[lumen], contracted[lumen]))

    maps = [c for pair in phase for c in pair]
    left = local(3, 0, maps, .73, .70, dx=-1.75)
    right = local(3, 1, maps, .73, .70, dx=1.75)
    upper = local(3, 2, maps, .73, .73, dy=-1.65)
    lower = local(3, 3, maps, .73, .73, dy=1.65)

    def extent(c, a, b):
        d = linear(3, [(c, .22), (a[c], .39), (b[c], .39)])
        mag(3, d, [(a[c], 1.), (b[c], -1.)], -.39)
        return d

    width = {c: extent(c, left, right) for c in maps}
    length = {c: extent(c, upper, lower) for c in maps}

    chambers, centers = [], []
    which = (0, 1, 0, 1, 2, 2)
    for h, loc in enumerate(sites):
        j = which[h]
        d, s = phase[j]
        peak = s if h in (2, 3, 5) else d
        center = gaussian(4, h, [py, px], *loc,
                          keys=[(peak, 2.4), (width[peak], 2.0), (support, 1.)])
        centers.append(center)
        cy, cx, sy, sx = loc
        f = .74
        src = [d, s, width[d], width[s], length[d], length[s], *alternate[j]]
        reg = gaussian(5, h, src, 7+(1-f)*(cy-7), 7+(1-f)*(cx-7),
                       sy, sx, [(support, .55)], center[py], center[px], f, f)
        chambers.append([reg[c] for c in src])
    lv, rv, la, ra, plv, pla = chambers
    D, S, WD, WS, LD, LS, AD, AC = range(8)

    junctions = []
    for vi, ai in pairs:
        junctions.append([
            linear(4, [(centers[vi][c], .50), (centers[ai][c], .50)])
            for c in (py, px)
        ])

    calc = [tm[top], floor, relief, still]
    sel = [(tm[top], 8.), (relief, 2.), (contact, 2.1), (support, 1.2)]
    focus = [gaussian(6, h, calc, *loc, keys=sel)
             for h, loc in enumerate(((6.55, 7.15, 1.45, 1.45),
                                      (6.80, 9.45, 1.35, 1.55)))]
    broad = gaussian(6, 2, calc, 8.25, 7.05, 3.5, 3.4,
                     keys=[(tm[top], 8.), (relief, 1.7), (support, 1.2)])
    field = gaussian(6, 3, [core, support], 7.4, 7., 3.7, 3.65)
    mid = gaussian(6, 4, [core, tm[vert], tm[horiz]], 6.0, 6.60, 1.85, .78)
    pd, pc = phase[2]
    root = gaussian(6, 5, [pd, pc, width[pd], width[pc]],
                    6.95, 9.55, 1.12, 1.42)

    at = [(broad[tm[top]], 1.14), (broad[floor], 1.00),
          (broad[relief], .31), (broad[still], .43)]
    for f in focus:
        at += [(f[tm[top]], -.57), (f[floor], -.50),
               (f[relief], -.155), (f[still], -.215)]
    at += [(lv[WD], -.115), (plv[WD], -.115), (field[core], .23),
           (mid[core], -.11), (field[core], .11)]
    as_score = linear(6, at, -.066)
    apical = bounded(6, [(lv[D], .68), (rv[D], .68), (mid[core], -1.36),
                         (mid[tm[vert]], 1.45), (mid[tm[horiz]], -.95),
                         (la[S], 1.75), (la[D], -1.75),
                         (ra[S], 1.25), (ra[D], -1.25)], .47)

    mov = tm[motion]
    ann_r = gaussian(7, 0, [mov], 8.0, 4.25, 1.25, 1.45)[mov]
    ann_l = gaussian(7, 1, [mov], 8.0, 8.85, 1.25, 1.5)[mov]
    d_l, s_l = phase[0]
    d_r, s_r = phase[1]
    ant = gaussian(7, 2, [pd, pc, width[pd], width[pc]],
                   3.65, 6.85, 1.28, 1.85)
    wall_r = gaussian(7, 3, [mov], 6.0, 3.35, 1.55, 1.15)[mov]
    wall_l = gaussian(7, 4, [mov], 6.0, 10.10, 1.55, 1.15)[mov]
    pooled = gaussian(7, 5, [d_l, s_l, d_r, s_r, pd, pc],
                      7.5, 7., 3.5, 3.5)

    mr_ap = linear(7, [
        (la[S], .96), (la[D], .49), (lv[D], -.61), (ra[S], -.15),
        (pooled[s_l], -.21), (lv[S], .22),
        (la[WS], .48), (lv[WD], -.32), (ra[WS], -.16),
        (la[LS], .20), (ra[LS], -.20),
        (wall_l, .45), (ann_l, -.45)], -.416)
    mr_long = linear(7, [
        (pla[S], .78), (pla[D], .45), (plv[D], -.50),
        (root[pc], -.32), (pooled[pc], -.18),
        (pla[WS], .59), (root[width[pc]], -.42), (plv[WD], -.17),
        (plv[S], .18)], -.28)
    tr_ap = linear(7, [
        (rv[S], .92), (rv[D], -.35), (lv[S], -.28), (pooled[s_r], -.12),
        (rv[WD], .78), (lv[WD], -.38), (rv[LD], -.40),
        (rv[WS], .40), (rv[WD], -.24), (lv[WS], -.16),
        (ra[D], .40), (ra[S], .22), (la[D], -.19),
        (pooled[d_r], -.18), (ann_l, 1.3), (ann_r, -1.95),
        (wall_r, .65)], -.246)
    tr_long = linear(7, [
        (ant[pc], .68), (ant[pd], .28), (pooled[pc], -.45),
        (plv[S], -.27), (ant[width[pc]], .58),
        (plv[WD], -.39), (pooled[pd], -.19)], -.17)

    spans = []
    for j, (vi, ai) in enumerate(pairs):
        d, s = alternate[j]
        yc, xc = junctions[j]
        cy = (sites[vi][0]+sites[ai][0])*.5
        cx = (sites[vi][1]+sites[ai][1])*.5
        uy, ux = ((-.76, .65) if j == 2 else (0., 1.))
        f = .77
        side = []
        for k, sign in enumerate((-1., 1.)):
            side.append(gaussian(
                8, 2*j+k, [py, px, d], 7+(1-f)*(cy-7)+sign*1.18*uy,
                7+(1-f)*(cx-7)+sign*1.18*ux, 1.05, 1.12,
                [(d, 3.6), (support, 1.3)], yc, xc, f, f))
        a, b = side
        spans.append(linear(8, [
            (b[px], ux), (a[px], -ux), (b[py], uy), (a[py], -uy),
            (a[d], .36), (b[d], .36)], -2.55))

    # Gates are built before the scores they will multiply. Retain a
    # substantial long-axis contribution when apical localization is weak.
    m_gate = linear(8, [(apical, .44)], .12)
    t_gate = linear(8, [(apical, .36)], .10)
    quality = bounded(8, [(field[support], .83)], .14)

    # Compute centered transverse variance of blood-weighted positions,
    # normalized by the window variance. Unlike a fixed-coordinate second
    # moment, a centroid shift alone does not imply a wider chamber.
    spread = []
    for h, (cy, cx, sy, sx) in enumerate(sites):
        j = which[h]
        k = 1 if h in (2, 3, 5) else 0
        b = gaussian(9, h, [px, xx], cy, cx, sy, sx,
                     keys=[(alternate[j][k], 3.0), (phase[j][k], 1.5),
                           (support, 1.25)])
        off = cx-7
        v = linear(9, [(b[xx], 1/sx**2), (b[px], -2*off/sx**2)],
                   off**2/sx**2)
        # Subtract (E[x]-off)^2/sx^2 using the even part of GELU near 0.
        g = .10
        coef = -1/(np.sqrt(2/np.pi)*g*g*sx*sx)
        for sign in (-1., 1.):
            neuron(9, v, [(b[px], 1.)], -off, sign*g, coef)
        spread.append(v)

    m_ap = linear(9, [
        (mr_ap, .70), (spans[0], .22), (spans[1], -.08),
        (la[AC], .55), (la[AD], .28), (ra[AC], -.26),
        (lv[AD], -.30), (lv[AC], .13)], -.32)
    m_pl = linear(9, [
        (mr_long, .70), (spans[2], .23),
        (pla[AC], .63), (pla[AD], .25), (plv[AD], -.49),
        (plv[AC], .14)], -.42)
    t_ap = linear(9, [
        (tr_ap, .70), (spans[1], .24), (spans[0], -.10),
        (ra[AC], .37), (ra[AD], .25), (la[AC], -.38),
        (rv[AC], .51), (lv[AC], -.40), (lv[AD], -.15)], -.12)
    t_pl = linear(9, [(tr_long, .80)], .205)

    # Evaluate long + gate*(apical-long). Both operands of each product
    # now come from earlier sublayers. Include the spread contrasts weakly.
    vl, vr, al, ar, vpl, apl = spread
    mb = linear(10, [(m_pl, 1.), (apl, .11), (vpl, -.11)])
    md = linear(10, [(m_ap, 1.), (m_pl, -1.), (al, .14), (ar, -.08),
                     (vl, -.06), (apl, -.11), (vpl, .11)])
    td = linear(10, [(t_ap, 1.), (t_pl, -1.), (vr, .12), (vl, -.12),
                     (ar, .08), (al, -.08)])
    mq = product(10, quality, m_gate)
    tq = product(10, quality, t_gate)

    parts = [as_score, mb, md, t_pl, td]
    consensus = temporal(11, 0, parts)
    out_as = product(11, consensus[as_score], quality)
    out_m0 = product(11, consensus[mb], quality)
    out_m1 = product(11, consensus[md], mq)
    out_t0 = product(11, consensus[t_pl], quality)
    out_t1 = product(11, consensus[td], tq)

    for name, src, threshold in (("as", [out_as], .057),
                                 ("mr", [out_m0, out_m1], 0.),
                                 ("tr", [out_t0, out_t1], 0.)):
        a = zero(f"heads.{name}.weight", 2, 384)
        for c in src:
            a[:, c] = (-1., 1.)
        b = zero(f"heads.{name}.bias", 2)
        b[:] = (threshold, -threshold)
    return w
```

</details>
