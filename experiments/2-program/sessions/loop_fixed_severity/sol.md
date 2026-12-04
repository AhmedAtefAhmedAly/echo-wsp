# Programming · loop_fixed_severity · GPT-6.2-sol

|  |  |
|---|---|
| Experiment | loop_fixed_severity |
| Arm / run | sol_20261129T000548Z_c0d274 |
| Writer | GPT-6.2-sol |
| Task | severity |

## Test AUROC by round

The round marked * had the best validation AUROC.

| Test set | Round | AUROC |
|---|---|---|
| severity_as | 0 * | 0.58 |
| severity_as | 1 | 0.58 |
| severity_as | 2 | 0.58 |
| severity_as | 3 | 0.58 |
| severity_as | 4 | 0.58 |
| severity_as | 5 | 0.58 |
| severity_mr | 0 * | 0.48 |
| severity_mr | 1 | 0.52 |
| severity_mr | 2 | 0.52 |
| severity_mr | 3 | 0.52 |
| severity_mr | 4 | 0.52 |
| severity_mr | 5 | 0.52 |
| severity_tr | 0 * | 0.49 |
| severity_tr | 1 | 0.51 |
| severity_tr | 2 | 0.52 |
| severity_tr | 3 | 0.54 |
| severity_tr | 4 | 0.51 |
| severity_tr | 5 | 0.51 |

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
    """Build deterministic TimeSformer-S weights, not a clinical grader.

    The heads emit balanced logits for image proxies, not calibrated severity
    probabilities. Bright, relatively immobile valve-like structures can
    suggest AS, but grading AS normally requires Doppler hemodynamics. B-mode
    cavity geometry does not measure MR or TR flow. The MR/TR proxies assume
    a conventional apical four-chamber display (left heart on screen right);
    a mirrored clip or another view invalidates that assignment. No view
    identification, cardiac phase labeling, or diagnostic abstention is
    implemented. In particular, a logit tie is not evidence of below_moderate.
    """
    D, H, F = 384, 64, 1536
    w = {}

    def zero(name, *shape):
        w[name] = np.zeros(shape, dtype=np.float32)

    zero("pos_spatial", 196, D)
    zero("pos_temporal", 16, D)
    zero("patch_embed.weight", D, 256)
    zero("patch_embed.bias", D)
    for b in range(12):
        p = f"blocks.{b}."
        for kind in ("temporal", "spatial"):
            a = p + f"attn_{kind}."
            zero(a + "qkv.weight", 3 * D, D)
            zero(a + "qkv.bias", 3 * D)
            zero(a + "proj.weight", D, D)
            zero(a + "proj.bias", D)
        zero(p + "fc1.weight", F, D)
        zero(p + "fc1.bias", F)
        zero(p + "fc2.weight", D, F)
        zero(p + "fc2.bias", D)
    for name in ("as", "mr", "tr"):
        zero(f"heads.{name}.weight", 2, D)
        zero(f"heads.{name}.bias", 2)

    # Patch channels 0:16. Signed filters have equal positive and negative
    # mass, so positive response means brightness on the positive lobe.
    u = (np.arange(16, dtype=np.float64) - 7.5) / 8
    y, x = np.meshgrid(u, u, indexing="ij")
    r = np.hypot(x, y)
    taper = np.exp(-0.8 * r**2)
    axes = (x, y, (x + y) / np.sqrt(2), (x - y) / np.sqrt(2))
    filters = [taper * np.tanh(a / 0.23) for a in axes]
    filters += [
        taper * (np.exp(-(a / 0.19)**2) - 0.45 * np.exp(-(a / 0.51)**2))
        for a in axes
    ]
    filters += [
        taper * (np.exp(-(r / 0.31)**2) - 0.48 * np.exp(-((r - 0.64) / 0.22)**2)),
        taper * np.exp(-((r - 0.60) / 0.17)**2),
        taper * np.exp(-((y - 0.48 * x**2 + 0.21) / 0.17)**2),
    ]
    filters += [taper * np.cos(np.pi * 3.5 * a) for a in axes]
    pe = w["patch_embed.weight"]
    pe[0, :] = 1 / 256
    for j, k in enumerate(filters, 1):
        k = k - k.mean()
        pe[j, :] = (2 * k / np.abs(k).sum()).ravel()

    # Keep the position channels unchanged through all residual branches.
    ROW, COL, ROI, TIME = 316, 330, 344, 368
    windows = (
        (0.43,  0.00, 0.17, 0.30),  # central
        (0.68, -0.38, 0.17, 0.27),  # deep screen-left
        (0.68,  0.38, 0.17, 0.27),  # deep screen-right
        (0.80,  0.00, 0.13, 0.43),  # far field
        (0.23,  0.00, 0.13, 0.24),  # near field
        (0.54,  0.00, 0.32, 0.58),  # broad reference
    )
    ps, pt = w["pos_spatial"], w["pos_temporal"]
    for i in range(14):
        for j in range(14):
            s = 14 * i + j
            ps[s, ROW + i] = ps[s, COL + j] = 1
            yy, xx = (i + 0.5) / 14, (j + 0.5 - 7) / 7
            for h, (cy, cx, sy, sx) in enumerate(windows):
                ps[s, ROI + h] = -0.5 * (((yy - cy) / sy)**2 + ((xx - cx) / sx)**2)
    pt[np.arange(16), TIME + np.arange(16)] = 1

    def attn(b, kind):
        return f"blocks.{b}.attn_{kind}."

    def values(a, h, sources, base):
        qkv, proj = w[a + "qkv.weight"], w[a + "proj.weight"]
        for j, src in enumerate(sources):
            qkv[2 * D + H * h + j, src] = 1
            proj[base + j, H * h + j] = 1

    def axis_route(a, h, lane, pos, size, shift):
        # Add 14 to the attention logit when the key coordinate matches the
        # shifted query coordinate. Clamp at boundaries instead of wrapping.
        qkv = w[a + "qkv.weight"]
        start = H * h + lane
        for i in range(size):
            target = min(size - 1, max(0, i + shift))
            qkv[start + target, pos + i] = 8 * 14
            qkv[D + start + i, pos + i] = 1

    used = [0] * 12

    def gelu(b, dst, terms, bias=0.0, gain=1.0, sharp=1.0):
        p = f"blocks.{b}."
        j = used[b]
        used[b] += 1
        for src, coef in terms.items():
            w[p + "fc1.weight"][j, src] = sharp * coef
        w[p + "fc1.bias"][j] = sharp * bias
        w[p + "fc2.weight"][dst, j] = gain / sharp

    def linear(b, dst, terms, gain=1.0):
        # GELU(z) - GELU(-z) = z.
        gelu(b, dst, terms, gain=gain)
        gelu(b, dst, {k: -v for k, v in terms.items()}, gain=-gain)

    def mag(b, dst, terms, gain=1.0, sharp=40.0):
        # GELU(k*z)/k + GELU(-k*z)/k is a smooth magnitude.
        gelu(b, dst, terms, gain=gain, sharp=sharp)
        gelu(b, dst, {k: -v for k, v in terms.items()}, gain=gain, sharp=sharp)

    # Block 0: per-patch clip mean, adjacent-frame differences, motion,
    # oriented structure, and texture. Adjacent samples are not assumed to
    # be adjacent acquired frames or to cover one complete heartbeat.
    a = attn(0, "temporal")
    values(a, 0, range(16), 16)  # zero Q/K gives an exact uniform mean
    for h, lag, base in ((1, -1, 32), (2, 1, 37)):
        axis_route(a, h, 0, TIME, 16, lag)
        values(a, h, range(5), base)
    mag(0, 42, {0: 1, 16: -1})
    for j in range(1, 5):
        mag(0, 43, {j: 1, j + 16: -1}, 0.25)
        mag(0, 44, {j + 4: 1, j + 20: -1}, 0.25)
        mag(0, 48, {j: 1}, 0.25)
        mag(0, 49, {j + 4: 1}, 0.25)
        mag(0, 47, {j + 11: 1}, 0.25)
        for base in (32, 37):
            mag(0, 46, {j: 1, base + j: -1}, 0.125)
    for base in (32, 37):
        mag(0, 45, {0: 1, base: -1}, 0.5)
    gelu(0, 50, {9: -1}, bias=-0.04, sharp=65)  # dark center, bright surround
    gelu(0, 51, {0: 1}, bias=-0.25, sharp=65)  # bright tissue
    for t, g in ((0.018, 1), (0.078, -1)):
        gelu(0, 52, {0: 1}, bias=-t, gain=g / 0.060, sharp=160)
    for t, g in ((0.018, 1), (0.080, -2), (0.142, 1)):
        gelu(0, 53, {0: 1}, bias=-t, gain=g, sharp=160)  # dark but not black
    mag(0, 54, {2: 1})  # horizontal boundary
    mag(0, 55, {1: 1})  # vertical boundary
    mag(0, 56, {10: 1}, 0.5)
    mag(0, 56, {11: 1}, 0.5)

    # Block 1: nearest-neighbor comparisons. Combining center and flanks
    # distinguishes bright strips from broad bright regions.
    a = attn(1, "spatial")
    for h, (di, dj) in enumerate(((0, -1), (0, 1), (-1, 0), (1, 0))):
        axis_route(a, h, 0, ROW, 14, di)
        axis_route(a, h, 14, COL, 14, dj)
        values(a, h, (0, 52, 42), 58 + 3 * h)
    gelu(1, 70, {0: 1, 58: -0.5, 61: -0.5}, bias=-0.035, sharp=65)
    gelu(1, 71, {0: 1, 64: -0.5, 67: -0.5}, bias=-0.035, sharp=65)
    gelu(1, 72, {0: -1, 58: 0.25, 61: 0.25, 64: 0.25, 67: 0.25},
         bias=-0.035, sharp=65)
    gelu(1, 73, {52: 0.5, 59: 0.125, 62: 0.125, 65: 0.125, 68: 0.125},
         bias=-0.60, gain=2.5, sharp=30)
    neighbors = (60, 63, 66, 69)
    linear(1, 74, {42: 0.5, **{i: 0.125 for i in neighbors}})
    mag(1, 74, {42: 1, **{i: -0.25 for i in neighbors}}, gain=-0.5)
    gelu(1, 75, {42: 1, **{i: -0.25 for i in neighbors}}, bias=-0.02, sharp=65)

    # Block 2: broadcast six per-frame regional summaries. Softmax
    # normalizes each Gaussian window over the patch grid, not over time.
    stats = (0, 9, 42, 43, 44, 45, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56,
             70, 71, 72, 73, 74, 75)
    stat_index = {c: j for j, c in enumerate(stats)}

    def R(region, channel):
        return 80 + len(stats) * region + stat_index[channel]

    a = attn(2, "spatial")
    for h in range(6):
        w[a + "qkv.bias"][H * h] = 8
        w[a + "qkv.weight"][D + H * h, ROI + h] = 1
        values(a, h, stats, 80 + h * len(stats))
    linear(2, 212, {R(0, 53): 1, R(1, 53): -0.5, R(2, 53): -0.5})
    linear(2, 213, {R(3, 53): 1, R(4, 53): -1})
    linear(2, 214, {R(0, 54): 1, R(0, 55): -1})
    linear(2, 215, {R(0, 56): 1, R(1, 56): -0.5, R(2, 56): -0.5})
    linear(2, 216, {R(1, 73): 1, R(2, 73): -1})
    linear(2, 217, {R(3, 52): 1, R(4, 52): -1})
    for side, dst in ((1, 220), (2, 221)):
        linear(2, dst, {R(side, 53): 1, R(0, 53): -0.5, R(3, 53): -0.5})
        linear(2, dst + 2, {R(side, 50): 1, R(0, 50): -0.5, R(4, 50): -0.5})

    # Block 3: soft high/low phases of two chamber-profile signals.
    # These are relative phases, not labels for systole or diastole.
    a = attn(3, "temporal")
    phase_values = (R(0, 51), R(0, 70), R(0, 74), R(2, 53),
                    R(1, 53), R(3, 53), R(2, 50), R(1, 50))
    for h, (anchor, sign) in enumerate(((212, 1), (212, -1), (213, 1), (213, -1))):
        w[a + "qkv.bias"][H * h] = 8
        w[a + "qkv.weight"][D + H * h, anchor] = sign * 48
        values(a, h, phase_values, 228 + 8 * h)
    for pair in range(2):
        base = 228 + 16 * pair
        for j in range(8):
            mag(3, 268 + 8 * pair + j, {base + j: 1, base + 8 + j: -1}, sharp=55)

    # Block 4: signed research proxies, centered on regional differences.
    # AS: more central bright/ridge structure and less relative movement.
    # MR/TR: cavity appearance only; there is no jet measurement here.
    linear(4, 284, {
        R(0, 51): 1.35, R(1, 51): -0.675, R(2, 51): -0.675,
        R(0, 49): 0.55, R(1, 49): -0.275, R(2, 49): -0.275,
        R(0, 74): -0.85, R(1, 74): 0.425, R(2, 74): 0.425,
        215: 0.25, 268: -0.45, 277: -0.25,
    })
    for side, dst, band, contrast in ((2, 285, 221, 223), (1, 286, 220, 222)):
        linear(4, dst, {band: 1.20, contrast: 0.65,
                        R(side, 72): 0.35, R(0, 72): -0.35})

    # Block 5: bound proxy magnitude by regional image signal. This smooth
    # symmetric clamp is zero for a black clip, but is not a quality check.
    for j, region in enumerate((0, 2, 1)):
        s, dst = 284 + j, 300 + j
        common = R(5, 0)
        local = R(region, 0)
        mag(5, dst, {s: 1, local: 0.45, common: 0.15}, gain=0.5, sharp=55)
        mag(5, dst, {s: 1, local: -0.45, common: -0.15}, gain=-0.5, sharp=55)

    # Blocks 6–11 are residual identities. Equal row norms and zero biases
    # give symmetric logits; neither calibration nor class priors are known.
    for j, name in enumerate(("as", "mr", "tr")):
        w[f"heads.{name}.weight"][:, 300 + j] = (-1.0, 1.0)

    assert sum(a.size for a in w.values()) == 28_553_862
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `as`: balanced accuracy 0.546 (chance 0.500), accuracy 0.546
AUROC of your `moderate_plus` probability: 0.612 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.500                          49
moderate_plus      0.593                          59
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              27            27
moderate_plus               22            32

Output `mr`: balanced accuracy 0.450 (chance 0.500), accuracy 0.450
AUROC of your `moderate_plus` probability: 0.441 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.450                         100
moderate_plus      0.450                         100
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              45            55
moderate_plus               55            45

Output `tr`: balanced accuracy 0.429 (chance 0.500), accuracy 0.429
AUROC of your `moderate_plus` probability: 0.431 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.306                          37
moderate_plus      0.551                          61
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              15            34
moderate_plus               22            27
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build deterministic TimeSformer-S weights, not a clinical grader.

    The heads emit balanced logits for image proxies, not calibrated severity
    probabilities. Bright, relatively immobile valve-like structures can
    suggest AS, but grading AS normally requires Doppler hemodynamics. B-mode
    cavity geometry does not measure MR or TR flow. The MR/TR proxies assume
    a conventional apical four-chamber display (left heart on screen right);
    a mirrored clip or another view invalidates that assignment. No view
    identification, cardiac phase labeling, or diagnostic abstention is
    implemented. In particular, a logit tie is not evidence of below_moderate.
    """
    D, H, F = 384, 64, 1536
    w = {}

    def zero(name, *shape):
        w[name] = np.zeros(shape, dtype=np.float32)

    zero("pos_spatial", 196, D)
    zero("pos_temporal", 16, D)
    zero("patch_embed.weight", D, 256)
    zero("patch_embed.bias", D)
    for b in range(12):
        p = f"blocks.{b}."
        for kind in ("temporal", "spatial"):
            a = p + f"attn_{kind}."
            zero(a + "qkv.weight", 3 * D, D)
            zero(a + "qkv.bias", 3 * D)
            zero(a + "proj.weight", D, D)
            zero(a + "proj.bias", D)
        zero(p + "fc1.weight", F, D)
        zero(p + "fc1.bias", F)
        zero(p + "fc2.weight", D, F)
        zero(p + "fc2.bias", D)
    for name in ("as", "mr", "tr"):
        zero(f"heads.{name}.weight", 2, D)
        zero(f"heads.{name}.bias", 2)

    # Patch channels 0:16. Signed filters have equal positive and negative
    # mass, so positive response means brightness on the positive lobe.
    u = (np.arange(16, dtype=np.float64) - 7.5) / 8
    y, x = np.meshgrid(u, u, indexing="ij")
    r = np.hypot(x, y)
    taper = np.exp(-0.8 * r**2)
    axes = (x, y, (x + y) / np.sqrt(2), (x - y) / np.sqrt(2))
    filters = [taper * np.tanh(a / 0.23) for a in axes]
    filters += [
        taper * (np.exp(-(a / 0.19)**2) - 0.45 * np.exp(-(a / 0.51)**2))
        for a in axes
    ]
    filters += [
        taper * (np.exp(-(r / 0.31)**2) - 0.48 * np.exp(-((r - 0.64) / 0.22)**2)),
        taper * np.exp(-((r - 0.60) / 0.17)**2),
        taper * np.exp(-((y - 0.48 * x**2 + 0.21) / 0.17)**2),
    ]
    filters += [taper * np.cos(np.pi * 3.5 * a) for a in axes]
    pe = w["patch_embed.weight"]
    pe[0, :] = 1 / 256
    for j, k in enumerate(filters, 1):
        k = k - k.mean()
        pe[j, :] = (2 * k / np.abs(k).sum()).ravel()

    # Keep the position channels unchanged through all residual branches.
    ROW, COL, ROI, TIME = 316, 330, 344, 368
    windows = (
        (0.43,  0.00, 0.17, 0.30),  # central
        (0.68, -0.38, 0.17, 0.27),  # deep screen-left
        (0.68,  0.38, 0.17, 0.27),  # deep screen-right
        (0.80,  0.00, 0.13, 0.43),  # far field
        (0.23,  0.00, 0.13, 0.24),  # near field
        (0.54,  0.00, 0.32, 0.58),  # broad reference
    )
    ps, pt = w["pos_spatial"], w["pos_temporal"]
    for i in range(14):
        for j in range(14):
            s = 14 * i + j
            ps[s, ROW + i] = ps[s, COL + j] = 1
            yy, xx = (i + 0.5) / 14, (j + 0.5 - 7) / 7
            for h, (cy, cx, sy, sx) in enumerate(windows):
                ps[s, ROI + h] = -0.5 * (((yy - cy) / sy)**2 + ((xx - cx) / sx)**2)
    pt[np.arange(16), TIME + np.arange(16)] = 1

    def attn(b, kind):
        return f"blocks.{b}.attn_{kind}."

    def values(a, h, sources, base):
        qkv, proj = w[a + "qkv.weight"], w[a + "proj.weight"]
        for j, src in enumerate(sources):
            qkv[2 * D + H * h + j, src] = 1
            proj[base + j, H * h + j] = 1

    def axis_route(a, h, lane, pos, size, shift):
        # Add 14 to the attention logit when the key coordinate matches the
        # shifted query coordinate. Clamp at boundaries instead of wrapping.
        qkv = w[a + "qkv.weight"]
        start = H * h + lane
        for i in range(size):
            target = min(size - 1, max(0, i + shift))
            qkv[start + target, pos + i] = 8 * 14
            qkv[D + start + i, pos + i] = 1

    used = [0] * 12

    def gelu(b, dst, terms, bias=0.0, gain=1.0, sharp=1.0):
        p = f"blocks.{b}."
        j = used[b]
        used[b] += 1
        for src, coef in terms.items():
            w[p + "fc1.weight"][j, src] = sharp * coef
        w[p + "fc1.bias"][j] = sharp * bias
        w[p + "fc2.weight"][dst, j] = gain / sharp

    def linear(b, dst, terms, gain=1.0):
        # GELU(z) - GELU(-z) = z.
        gelu(b, dst, terms, gain=gain)
        gelu(b, dst, {k: -v for k, v in terms.items()}, gain=-gain)

    def mag(b, dst, terms, gain=1.0, sharp=40.0):
        # GELU(k*z)/k + GELU(-k*z)/k is a smooth magnitude.
        gelu(b, dst, terms, gain=gain, sharp=sharp)
        gelu(b, dst, {k: -v for k, v in terms.items()}, gain=gain, sharp=sharp)

    # Block 0: per-patch clip mean, adjacent-frame differences, motion,
    # oriented structure, and texture. Adjacent samples are not assumed to
    # be adjacent acquired frames or to cover one complete heartbeat.
    a = attn(0, "temporal")
    values(a, 0, range(16), 16)  # zero Q/K gives an exact uniform mean
    for h, lag, base in ((1, -1, 32), (2, 1, 37)):
        axis_route(a, h, 0, TIME, 16, lag)
        values(a, h, range(5), base)
    mag(0, 42, {0: 1, 16: -1})
    for j in range(1, 5):
        mag(0, 43, {j: 1, j + 16: -1}, 0.25)
        mag(0, 44, {j + 4: 1, j + 20: -1}, 0.25)
        mag(0, 48, {j: 1}, 0.25)
        mag(0, 49, {j + 4: 1}, 0.25)
        mag(0, 47, {j + 11: 1}, 0.25)
        for base in (32, 37):
            mag(0, 46, {j: 1, base + j: -1}, 0.125)
    for base in (32, 37):
        mag(0, 45, {0: 1, base: -1}, 0.5)
    gelu(0, 50, {9: -1}, bias=-0.04, sharp=65)  # dark center, bright surround
    gelu(0, 51, {0: 1}, bias=-0.25, sharp=65)  # bright tissue
    for t, g in ((0.018, 1), (0.078, -1)):
        gelu(0, 52, {0: 1}, bias=-t, gain=g / 0.060, sharp=160)
    for t, g in ((0.018, 1), (0.080, -2), (0.142, 1)):
        gelu(0, 53, {0: 1}, bias=-t, gain=g, sharp=160)  # dark but not black
    mag(0, 54, {2: 1})  # horizontal boundary
    mag(0, 55, {1: 1})  # vertical boundary
    mag(0, 56, {10: 1}, 0.5)
    mag(0, 56, {11: 1}, 0.5)

    # Block 1: nearest-neighbor comparisons. Combining center and flanks
    # distinguishes bright strips from broad bright regions.
    a = attn(1, "spatial")
    for h, (di, dj) in enumerate(((0, -1), (0, 1), (-1, 0), (1, 0))):
        axis_route(a, h, 0, ROW, 14, di)
        axis_route(a, h, 14, COL, 14, dj)
        values(a, h, (0, 52, 42), 58 + 3 * h)
    gelu(1, 70, {0: 1, 58: -0.5, 61: -0.5}, bias=-0.035, sharp=65)
    gelu(1, 71, {0: 1, 64: -0.5, 67: -0.5}, bias=-0.035, sharp=65)
    gelu(1, 72, {0: -1, 58: 0.25, 61: 0.25, 64: 0.25, 67: 0.25},
         bias=-0.035, sharp=65)
    gelu(1, 73, {52: 0.5, 59: 0.125, 62: 0.125, 65: 0.125, 68: 0.125},
         bias=-0.60, gain=2.5, sharp=30)
    neighbors = (60, 63, 66, 69)
    linear(1, 74, {42: 0.5, **{i: 0.125 for i in neighbors}})
    mag(1, 74, {42: 1, **{i: -0.25 for i in neighbors}}, gain=-0.5)
    gelu(1, 75, {42: 1, **{i: -0.25 for i in neighbors}}, bias=-0.02, sharp=65)

    # Block 2: broadcast six per-frame regional summaries. Softmax
    # normalizes each Gaussian window over the patch grid, not over time.
    stats = (0, 9, 42, 43, 44, 45, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56,
             70, 71, 72, 73, 74, 75)
    stat_index = {c: j for j, c in enumerate(stats)}

    def R(region, channel):
        return 80 + len(stats) * region + stat_index[channel]

    a = attn(2, "spatial")
    for h in range(6):
        w[a + "qkv.bias"][H * h] = 8
        w[a + "qkv.weight"][D + H * h, ROI + h] = 1
        values(a, h, stats, 80 + h * len(stats))
    linear(2, 212, {R(0, 53): 1, R(1, 53): -0.5, R(2, 53): -0.5})
    linear(2, 213, {R(3, 53): 1, R(4, 53): -1})
    linear(2, 214, {R(0, 54): 1, R(0, 55): -1})
    linear(2, 215, {R(0, 56): 1, R(1, 56): -0.5, R(2, 56): -0.5})
    linear(2, 216, {R(1, 73): 1, R(2, 73): -1})
    linear(2, 217, {R(3, 52): 1, R(4, 52): -1})
    for side, dst in ((1, 220), (2, 221)):
        linear(2, dst, {R(side, 53): 1, R(0, 53): -0.5, R(3, 53): -0.5})
        linear(2, dst + 2, {R(side, 50): 1, R(0, 50): -0.5, R(4, 50): -0.5})

    # Block 3: soft high/low phases of two chamber-profile signals.
    # These are relative phases, not labels for systole or diastole.
    a = attn(3, "temporal")
    phase_values = (R(0, 51), R(0, 70), R(0, 74), R(2, 53),
                    R(1, 53), R(3, 53), R(2, 50), R(1, 50))
    for h, (anchor, sign) in enumerate(((212, 1), (212, -1), (213, 1), (213, -1))):
        w[a + "qkv.bias"][H * h] = 8
        w[a + "qkv.weight"][D + H * h, anchor] = sign * 48
        values(a, h, phase_values, 228 + 8 * h)
    for pair in range(2):
        base = 228 + 16 * pair
        for j in range(8):
            mag(3, 268 + 8 * pair + j, {base + j: 1, base + 8 + j: -1}, sharp=55)

    # Block 4: signed research proxies, centered on regional differences.
    # AS: more central bright/ridge structure and less relative movement.
    # MR/TR: cavity appearance only; there is no jet measurement here.
    linear(4, 284, {
        R(0, 51): 1.35, R(1, 51): -0.675, R(2, 51): -0.675,
        R(0, 49): 0.55, R(1, 49): -0.275, R(2, 49): -0.275,
        R(0, 74): -0.85, R(1, 74): 0.425, R(2, 74): 0.425,
        215: 0.25, 268: -0.45, 277: -0.25,
    })
    for side, dst, band, contrast in ((2, 285, 221, 223), (1, 286, 220, 222)):
        linear(4, dst, {band: 1.20, contrast: 0.65,
                        R(side, 72): 0.35, R(0, 72): -0.35})

    # Block 5: bound proxy magnitude by regional image signal. This smooth
    # symmetric clamp is zero for a black clip, but is not a quality check.
    for j, region in enumerate((0, 2, 1)):
        s, dst = 284 + j, 300 + j
        common = R(5, 0)
        local = R(region, 0)
        mag(5, dst, {s: 1, local: 0.45, common: 0.15}, gain=0.5, sharp=55)
        mag(5, dst, {s: 1, local: -0.45, common: -0.15}, gain=-0.5, sharp=55)

    # Blocks 6–11 are residual identities. Equal row norms and zero biases
    # give symmetric logits; neither calibration nor class priors are known.
    for j, name in enumerate(("as", "mr", "tr")):
        w[f"heads.{name}.weight"][:, 300 + j] = (-1.0, 1.0)

    assert sum(a.size for a in w.values()) == 28_553_862
    return w
```

</details>

## Round 1

<details><summary>Prompt</summary>

Results of round 0 (you have 5 more revision(s) after this one).

We ran the network from your last reply on 200 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `as`: balanced accuracy 0.546 (chance 0.500), accuracy 0.546
AUROC of your `moderate_plus` probability: 0.612 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.500                          49
moderate_plus      0.593                          59
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              27            27
moderate_plus               22            32

Output `mr`: balanced accuracy 0.450 (chance 0.500), accuracy 0.450
AUROC of your `moderate_plus` probability: 0.441 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.450                         100
moderate_plus      0.450                         100
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              45            55
moderate_plus               55            45

Output `tr`: balanced accuracy 0.429 (chance 0.500), accuracy 0.429
AUROC of your `moderate_plus` probability: 0.431 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.306                          37
moderate_plus      0.551                          61
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              15            34
moderate_plus               22            27

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build deterministic research weights for the specified TimeSformer-S.

    Round 1 changes only the MR and TR readout polarity. Their round-0
    AUROCs were below chance, so this revision tests the opposite ordering
    while keeping the AS score, all image features, and all zero thresholds
    unchanged. Reversal gives 1 - AUROC on the same clips; that is not
    evidence that the improvement will generalize to fresh clips.

    These are image-proxy scores, not calibrated severity probabilities.
    B-mode does not measure MR/TR regurgitant flow or AS hemodynamics.
    MR/TR side assignments assume a non-mirrored apical four-chamber view.
    A tie is not evidence of below_moderate.
    """
    D, H, F = 384, 64, 1536
    w = {}

    def zero(name, *shape):
        w[name] = np.zeros(shape, dtype=np.float32)

    zero("pos_spatial", 196, D)
    zero("pos_temporal", 16, D)
    zero("patch_embed.weight", D, 256)
    zero("patch_embed.bias", D)
    for b in range(12):
        p = f"blocks.{b}."
        for kind in ("temporal", "spatial"):
            a = p + f"attn_{kind}."
            zero(a + "qkv.weight", 3 * D, D)
            zero(a + "qkv.bias", 3 * D)
            zero(a + "proj.weight", D, D)
            zero(a + "proj.bias", D)
        zero(p + "fc1.weight", F, D)
        zero(p + "fc1.bias", F)
        zero(p + "fc2.weight", D, F)
        zero(p + "fc2.bias", D)
    for name in ("as", "mr", "tr"):
        zero(f"heads.{name}.weight", 2, D)
        zero(f"heads.{name}.bias", 2)

    # Patch mean plus zero-DC edge, ridge, cavity, arc, and texture filters.
    u = (np.arange(16, dtype=np.float64) - 7.5) / 8
    y, x = np.meshgrid(u, u, indexing="ij")
    r = np.hypot(x, y)
    taper = np.exp(-0.8 * r**2)
    axes = (x, y, (x + y) / np.sqrt(2), (x - y) / np.sqrt(2))
    filters = [taper * np.tanh(a / 0.23) for a in axes]
    filters += [
        taper * (np.exp(-(a / 0.19)**2) - 0.45 * np.exp(-(a / 0.51)**2))
        for a in axes
    ]
    filters += [
        taper * (np.exp(-(r / 0.31)**2) - 0.48 * np.exp(-((r - 0.64) / 0.22)**2)),
        taper * np.exp(-((r - 0.60) / 0.17)**2),
        taper * np.exp(-((y - 0.48 * x**2 + 0.21) / 0.17)**2),
    ]
    filters += [taper * np.cos(np.pi * 3.5 * a) for a in axes]
    pe = w["patch_embed.weight"]
    pe[0, :] = 1 / 256
    for j, k in enumerate(filters, 1):
        k = k - k.mean()
        pe[j, :] = (2 * k / np.abs(k).sum()).ravel()

    # Positional channels encode grid coordinates and soft regional windows.
    ROW, COL, ROI, TIME = 316, 330, 344, 368
    windows = (
        (0.43,  0.00, 0.17, 0.30),  # central
        (0.68, -0.38, 0.17, 0.27),  # deep screen-left
        (0.68,  0.38, 0.17, 0.27),  # deep screen-right
        (0.80,  0.00, 0.13, 0.43),  # far field
        (0.23,  0.00, 0.13, 0.24),  # near field
        (0.54,  0.00, 0.32, 0.58),  # broad reference
    )
    ps, pt = w["pos_spatial"], w["pos_temporal"]
    for i in range(14):
        for j in range(14):
            s = 14 * i + j
            ps[s, ROW + i] = ps[s, COL + j] = 1
            yy, xx = (i + 0.5) / 14, (j + 0.5 - 7) / 7
            for h, (cy, cx, sy, sx) in enumerate(windows):
                ps[s, ROI + h] = -0.5 * (((yy - cy) / sy)**2 + ((xx - cx) / sx)**2)
    pt[np.arange(16), TIME + np.arange(16)] = 1

    def attn(b, kind):
        return f"blocks.{b}.attn_{kind}."

    def values(a, h, sources, base):
        qkv, proj = w[a + "qkv.weight"], w[a + "proj.weight"]
        for j, src in enumerate(sources):
            qkv[2 * D + H * h + j, src] = 1
            proj[base + j, H * h + j] = 1

    def axis_route(a, h, lane, pos, size, shift):
        # A coordinate match contributes +14 to the scaled attention logit.
        # At the ends of the axis, clamp rather than wrap.
        qkv = w[a + "qkv.weight"]
        start = H * h + lane
        for i in range(size):
            target = min(size - 1, max(0, i + shift))
            qkv[start + target, pos + i] = 8 * 14
            qkv[D + start + i, pos + i] = 1

    used = [0] * 12

    def gelu(b, dst, terms, bias=0.0, gain=1.0, sharp=1.0):
        p = f"blocks.{b}."
        j = used[b]
        used[b] += 1
        for src, coef in terms.items():
            w[p + "fc1.weight"][j, src] = sharp * coef
        w[p + "fc1.bias"][j] = sharp * bias
        w[p + "fc2.weight"][dst, j] = gain / sharp

    def linear(b, dst, terms, gain=1.0):
        # GELU(z) - GELU(-z) = z.
        gelu(b, dst, terms, gain=gain)
        gelu(b, dst, {k: -v for k, v in terms.items()}, gain=-gain)

    def mag(b, dst, terms, gain=1.0, sharp=40.0):
        gelu(b, dst, terms, gain=gain, sharp=sharp)
        gelu(b, dst, {k: -v for k, v in terms.items()}, gain=gain, sharp=sharp)

    # Block 0: temporal means, motion proxies, and local structure.
    a = attn(0, "temporal")
    values(a, 0, range(16), 16)
    for h, lag, base in ((1, -1, 32), (2, 1, 37)):
        axis_route(a, h, 0, TIME, 16, lag)
        values(a, h, range(5), base)
    mag(0, 42, {0: 1, 16: -1})
    for j in range(1, 5):
        mag(0, 43, {j: 1, j + 16: -1}, 0.25)
        mag(0, 44, {j + 4: 1, j + 20: -1}, 0.25)
        mag(0, 48, {j: 1}, 0.25)
        mag(0, 49, {j + 4: 1}, 0.25)
        mag(0, 47, {j + 11: 1}, 0.25)
        for base in (32, 37):
            mag(0, 46, {j: 1, base + j: -1}, 0.125)
    for base in (32, 37):
        mag(0, 45, {0: 1, base: -1}, 0.5)
    gelu(0, 50, {9: -1}, bias=-0.04, sharp=65)  # dark center, bright surround
    gelu(0, 51, {0: 1}, bias=-0.25, sharp=65)  # bright tissue
    for t, g in ((0.018, 1), (0.078, -1)):
        gelu(0, 52, {0: 1}, bias=-t, gain=g / 0.060, sharp=160)
    for t, g in ((0.018, 1), (0.080, -2), (0.142, 1)):
        gelu(0, 53, {0: 1}, bias=-t, gain=g, sharp=160)  # dark but not black
    mag(0, 54, {2: 1})
    mag(0, 55, {1: 1})
    mag(0, 56, {10: 1}, 0.5)
    mag(0, 56, {11: 1}, 0.5)

    # Block 1: compare neighboring patches to find strips, cavities, and
    # motion shared by a patch and its neighbors.
    a = attn(1, "spatial")
    for h, (di, dj) in enumerate(((0, -1), (0, 1), (-1, 0), (1, 0))):
        axis_route(a, h, 0, ROW, 14, di)
        axis_route(a, h, 14, COL, 14, dj)
        values(a, h, (0, 52, 42), 58 + 3 * h)
    gelu(1, 70, {0: 1, 58: -0.5, 61: -0.5}, bias=-0.035, sharp=65)
    gelu(1, 71, {0: 1, 64: -0.5, 67: -0.5}, bias=-0.035, sharp=65)
    gelu(1, 72, {0: -1, 58: 0.25, 61: 0.25, 64: 0.25, 67: 0.25},
         bias=-0.035, sharp=65)
    gelu(1, 73, {52: 0.5, 59: 0.125, 62: 0.125, 65: 0.125, 68: 0.125},
         bias=-0.60, gain=2.5, sharp=30)
    neighbors = (60, 63, 66, 69)
    linear(1, 74, {42: 0.5, **{i: 0.125 for i in neighbors}})
    mag(1, 74, {42: 1, **{i: -0.25 for i in neighbors}}, gain=-0.5)
    gelu(1, 75, {42: 1, **{i: -0.25 for i in neighbors}}, bias=-0.02, sharp=65)

    # Block 2: six regional summaries per frame, then regional comparisons.
    stats = (0, 9, 42, 43, 44, 45, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56,
             70, 71, 72, 73, 74, 75)
    stat_index = {c: j for j, c in enumerate(stats)}

    def R(region, channel):
        return 80 + len(stats) * region + stat_index[channel]

    a = attn(2, "spatial")
    for h in range(6):
        w[a + "qkv.bias"][H * h] = 8
        w[a + "qkv.weight"][D + H * h, ROI + h] = 1
        values(a, h, stats, 80 + h * len(stats))
    linear(2, 212, {R(0, 53): 1, R(1, 53): -0.5, R(2, 53): -0.5})
    linear(2, 213, {R(3, 53): 1, R(4, 53): -1})
    linear(2, 214, {R(0, 54): 1, R(0, 55): -1})
    linear(2, 215, {R(0, 56): 1, R(1, 56): -0.5, R(2, 56): -0.5})
    linear(2, 216, {R(1, 73): 1, R(2, 73): -1})
    linear(2, 217, {R(3, 52): 1, R(4, 52): -1})
    for side, dst in ((1, 220), (2, 221)):
        linear(2, dst, {R(side, 53): 1, R(0, 53): -0.5, R(3, 53): -0.5})
        linear(2, dst + 2, {R(side, 50): 1, R(0, 50): -0.5, R(4, 50): -0.5})

    # Block 3: compare soft temporal extrema of chamber-profile signals.
    # High and low responses are not identified as systole or diastole.
    a = attn(3, "temporal")
    phase_values = (R(0, 51), R(0, 70), R(0, 74), R(2, 53),
                    R(1, 53), R(3, 53), R(2, 50), R(1, 50))
    for h, (anchor, sign) in enumerate(((212, 1), (212, -1), (213, 1), (213, -1))):
        w[a + "qkv.bias"][H * h] = 8
        w[a + "qkv.weight"][D + H * h, anchor] = sign * 48
        values(a, h, phase_values, 228 + 8 * h)
    for pair in range(2):
        base = 228 + 16 * pair
        for j in range(8):
            mag(3, 268 + 8 * pair + j,
                {base + j: 1, base + 8 + j: -1}, sharp=55)

    # Block 4: central bright/low-motion structure for AS and separate
    # screen-side cavity appearance scores for the two regurgitation heads.
    linear(4, 284, {
        R(0, 51): 1.35, R(1, 51): -0.675, R(2, 51): -0.675,
        R(0, 49): 0.55, R(1, 49): -0.275, R(2, 49): -0.275,
        R(0, 74): -0.85, R(1, 74): 0.425, R(2, 74): 0.425,
        215: 0.25, 268: -0.45, 277: -0.25,
    })
    for side, dst, band, contrast in ((2, 285, 221, 223), (1, 286, 220, 222)):
        linear(4, dst, {band: 1.20, contrast: 0.65,
                        R(side, 72): 0.35, R(0, 72): -0.35})

    # Block 5: smooth, signal-dependent symmetric clamp. A black clip ties;
    # this is not a view classifier or an image-quality check.
    for j, region in enumerate((0, 2, 1)):
        src, dst = 284 + j, 300 + j
        common = R(5, 0)
        local = R(region, 0)
        mag(5, dst, {src: 1, local: 0.45, common: 0.15}, gain=0.5, sharp=55)
        mag(5, dst, {src: 1, local: -0.45, common: -0.15}, gain=-0.5, sharp=55)

    # Blocks 6–11 are residual identities. Keep output indices fixed:
    # row 0 = below_moderate, row 1 = moderate_plus for every head.
    # Opposite rows preserve equal row norms and the zero decision threshold.
    for name, channel, polarity in (("as", 300, 1), ("mr", 301, -1), ("tr", 302, -1)):
        w[f"heads.{name}.weight"][:, channel] = (-polarity, polarity)

    assert sum(a.size for a in w.values()) == 28_553_862
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `as`: balanced accuracy 0.546 (chance 0.500), accuracy 0.546
AUROC of your `moderate_plus` probability: 0.612 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.500                          49
moderate_plus      0.593                          59
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              27            27
moderate_plus               22            32

Output `mr`: balanced accuracy 0.550 (chance 0.500), accuracy 0.550
AUROC of your `moderate_plus` probability: 0.559 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.550                         100
moderate_plus      0.550                         100
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              55            45
moderate_plus               45            55

Output `tr`: balanced accuracy 0.571 (chance 0.500), accuracy 0.571
AUROC of your `moderate_plus` probability: 0.569 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.694                          61
moderate_plus      0.449                          37
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              34            15
moderate_plus               27            22
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build deterministic research weights for the specified TimeSformer-S.

    Round 1 changes only the MR and TR readout polarity. Their round-0
    AUROCs were below chance, so this revision tests the opposite ordering
    while keeping the AS score, all image features, and all zero thresholds
    unchanged. Reversal gives 1 - AUROC on the same clips; that is not
    evidence that the improvement will generalize to fresh clips.

    These are image-proxy scores, not calibrated severity probabilities.
    B-mode does not measure MR/TR regurgitant flow or AS hemodynamics.
    MR/TR side assignments assume a non-mirrored apical four-chamber view.
    A tie is not evidence of below_moderate.
    """
    D, H, F = 384, 64, 1536
    w = {}

    def zero(name, *shape):
        w[name] = np.zeros(shape, dtype=np.float32)

    zero("pos_spatial", 196, D)
    zero("pos_temporal", 16, D)
    zero("patch_embed.weight", D, 256)
    zero("patch_embed.bias", D)
    for b in range(12):
        p = f"blocks.{b}."
        for kind in ("temporal", "spatial"):
            a = p + f"attn_{kind}."
            zero(a + "qkv.weight", 3 * D, D)
            zero(a + "qkv.bias", 3 * D)
            zero(a + "proj.weight", D, D)
            zero(a + "proj.bias", D)
        zero(p + "fc1.weight", F, D)
        zero(p + "fc1.bias", F)
        zero(p + "fc2.weight", D, F)
        zero(p + "fc2.bias", D)
    for name in ("as", "mr", "tr"):
        zero(f"heads.{name}.weight", 2, D)
        zero(f"heads.{name}.bias", 2)

    # Patch mean plus zero-DC edge, ridge, cavity, arc, and texture filters.
    u = (np.arange(16, dtype=np.float64) - 7.5) / 8
    y, x = np.meshgrid(u, u, indexing="ij")
    r = np.hypot(x, y)
    taper = np.exp(-0.8 * r**2)
    axes = (x, y, (x + y) / np.sqrt(2), (x - y) / np.sqrt(2))
    filters = [taper * np.tanh(a / 0.23) for a in axes]
    filters += [
        taper * (np.exp(-(a / 0.19)**2) - 0.45 * np.exp(-(a / 0.51)**2))
        for a in axes
    ]
    filters += [
        taper * (np.exp(-(r / 0.31)**2) - 0.48 * np.exp(-((r - 0.64) / 0.22)**2)),
        taper * np.exp(-((r - 0.60) / 0.17)**2),
        taper * np.exp(-((y - 0.48 * x**2 + 0.21) / 0.17)**2),
    ]
    filters += [taper * np.cos(np.pi * 3.5 * a) for a in axes]
    pe = w["patch_embed.weight"]
    pe[0, :] = 1 / 256
    for j, k in enumerate(filters, 1):
        k = k - k.mean()
        pe[j, :] = (2 * k / np.abs(k).sum()).ravel()

    # Positional channels encode grid coordinates and soft regional windows.
    ROW, COL, ROI, TIME = 316, 330, 344, 368
    windows = (
        (0.43,  0.00, 0.17, 0.30),  # central
        (0.68, -0.38, 0.17, 0.27),  # deep screen-left
        (0.68,  0.38, 0.17, 0.27),  # deep screen-right
        (0.80,  0.00, 0.13, 0.43),  # far field
        (0.23,  0.00, 0.13, 0.24),  # near field
        (0.54,  0.00, 0.32, 0.58),  # broad reference
    )
    ps, pt = w["pos_spatial"], w["pos_temporal"]
    for i in range(14):
        for j in range(14):
            s = 14 * i + j
            ps[s, ROW + i] = ps[s, COL + j] = 1
            yy, xx = (i + 0.5) / 14, (j + 0.5 - 7) / 7
            for h, (cy, cx, sy, sx) in enumerate(windows):
                ps[s, ROI + h] = -0.5 * (((yy - cy) / sy)**2 + ((xx - cx) / sx)**2)
    pt[np.arange(16), TIME + np.arange(16)] = 1

    def attn(b, kind):
        return f"blocks.{b}.attn_{kind}."

    def values(a, h, sources, base):
        qkv, proj = w[a + "qkv.weight"], w[a + "proj.weight"]
        for j, src in enumerate(sources):
            qkv[2 * D + H * h + j, src] = 1
            proj[base + j, H * h + j] = 1

    def axis_route(a, h, lane, pos, size, shift):
        # A coordinate match contributes +14 to the scaled attention logit.
        # At the ends of the axis, clamp rather than wrap.
        qkv = w[a + "qkv.weight"]
        start = H * h + lane
        for i in range(size):
            target = min(size - 1, max(0, i + shift))
            qkv[start + target, pos + i] = 8 * 14
            qkv[D + start + i, pos + i] = 1

    used = [0] * 12

    def gelu(b, dst, terms, bias=0.0, gain=1.0, sharp=1.0):
        p = f"blocks.{b}."
        j = used[b]
        used[b] += 1
        for src, coef in terms.items():
            w[p + "fc1.weight"][j, src] = sharp * coef
        w[p + "fc1.bias"][j] = sharp * bias
        w[p + "fc2.weight"][dst, j] = gain / sharp

    def linear(b, dst, terms, gain=1.0):
        # GELU(z) - GELU(-z) = z.
        gelu(b, dst, terms, gain=gain)
        gelu(b, dst, {k: -v for k, v in terms.items()}, gain=-gain)

    def mag(b, dst, terms, gain=1.0, sharp=40.0):
        gelu(b, dst, terms, gain=gain, sharp=sharp)
        gelu(b, dst, {k: -v for k, v in terms.items()}, gain=gain, sharp=sharp)

    # Block 0: temporal means, motion proxies, and local structure.
    a = attn(0, "temporal")
    values(a, 0, range(16), 16)
    for h, lag, base in ((1, -1, 32), (2, 1, 37)):
        axis_route(a, h, 0, TIME, 16, lag)
        values(a, h, range(5), base)
    mag(0, 42, {0: 1, 16: -1})
    for j in range(1, 5):
        mag(0, 43, {j: 1, j + 16: -1}, 0.25)
        mag(0, 44, {j + 4: 1, j + 20: -1}, 0.25)
        mag(0, 48, {j: 1}, 0.25)
        mag(0, 49, {j + 4: 1}, 0.25)
        mag(0, 47, {j + 11: 1}, 0.25)
        for base in (32, 37):
            mag(0, 46, {j: 1, base + j: -1}, 0.125)
    for base in (32, 37):
        mag(0, 45, {0: 1, base: -1}, 0.5)
    gelu(0, 50, {9: -1}, bias=-0.04, sharp=65)  # dark center, bright surround
    gelu(0, 51, {0: 1}, bias=-0.25, sharp=65)  # bright tissue
    for t, g in ((0.018, 1), (0.078, -1)):
        gelu(0, 52, {0: 1}, bias=-t, gain=g / 0.060, sharp=160)
    for t, g in ((0.018, 1), (0.080, -2), (0.142, 1)):
        gelu(0, 53, {0: 1}, bias=-t, gain=g, sharp=160)  # dark but not black
    mag(0, 54, {2: 1})
    mag(0, 55, {1: 1})
    mag(0, 56, {10: 1}, 0.5)
    mag(0, 56, {11: 1}, 0.5)

    # Block 1: compare neighboring patches to find strips, cavities, and
    # motion shared by a patch and its neighbors.
    a = attn(1, "spatial")
    for h, (di, dj) in enumerate(((0, -1), (0, 1), (-1, 0), (1, 0))):
        axis_route(a, h, 0, ROW, 14, di)
        axis_route(a, h, 14, COL, 14, dj)
        values(a, h, (0, 52, 42), 58 + 3 * h)
    gelu(1, 70, {0: 1, 58: -0.5, 61: -0.5}, bias=-0.035, sharp=65)
    gelu(1, 71, {0: 1, 64: -0.5, 67: -0.5}, bias=-0.035, sharp=65)
    gelu(1, 72, {0: -1, 58: 0.25, 61: 0.25, 64: 0.25, 67: 0.25},
         bias=-0.035, sharp=65)
    gelu(1, 73, {52: 0.5, 59: 0.125, 62: 0.125, 65: 0.125, 68: 0.125},
         bias=-0.60, gain=2.5, sharp=30)
    neighbors = (60, 63, 66, 69)
    linear(1, 74, {42: 0.5, **{i: 0.125 for i in neighbors}})
    mag(1, 74, {42: 1, **{i: -0.25 for i in neighbors}}, gain=-0.5)
    gelu(1, 75, {42: 1, **{i: -0.25 for i in neighbors}}, bias=-0.02, sharp=65)

    # Block 2: six regional summaries per frame, then regional comparisons.
    stats = (0, 9, 42, 43, 44, 45, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56,
             70, 71, 72, 73, 74, 75)
    stat_index = {c: j for j, c in enumerate(stats)}

    def R(region, channel):
        return 80 + len(stats) * region + stat_index[channel]

    a = attn(2, "spatial")
    for h in range(6):
        w[a + "qkv.bias"][H * h] = 8
        w[a + "qkv.weight"][D + H * h, ROI + h] = 1
        values(a, h, stats, 80 + h * len(stats))
    linear(2, 212, {R(0, 53): 1, R(1, 53): -0.5, R(2, 53): -0.5})
    linear(2, 213, {R(3, 53): 1, R(4, 53): -1})
    linear(2, 214, {R(0, 54): 1, R(0, 55): -1})
    linear(2, 215, {R(0, 56): 1, R(1, 56): -0.5, R(2, 56): -0.5})
    linear(2, 216, {R(1, 73): 1, R(2, 73): -1})
    linear(2, 217, {R(3, 52): 1, R(4, 52): -1})
    for side, dst in ((1, 220), (2, 221)):
        linear(2, dst, {R(side, 53): 1, R(0, 53): -0.5, R(3, 53): -0.5})
        linear(2, dst + 2, {R(side, 50): 1, R(0, 50): -0.5, R(4, 50): -0.5})

    # Block 3: compare soft temporal extrema of chamber-profile signals.
    # High and low responses are not identified as systole or diastole.
    a = attn(3, "temporal")
    phase_values = (R(0, 51), R(0, 70), R(0, 74), R(2, 53),
                    R(1, 53), R(3, 53), R(2, 50), R(1, 50))
    for h, (anchor, sign) in enumerate(((212, 1), (212, -1), (213, 1), (213, -1))):
        w[a + "qkv.bias"][H * h] = 8
        w[a + "qkv.weight"][D + H * h, anchor] = sign * 48
        values(a, h, phase_values, 228 + 8 * h)
    for pair in range(2):
        base = 228 + 16 * pair
        for j in range(8):
            mag(3, 268 + 8 * pair + j,
                {base + j: 1, base + 8 + j: -1}, sharp=55)

    # Block 4: central bright/low-motion structure for AS and separate
    # screen-side cavity appearance scores for the two regurgitation heads.
    linear(4, 284, {
        R(0, 51): 1.35, R(1, 51): -0.675, R(2, 51): -0.675,
        R(0, 49): 0.55, R(1, 49): -0.275, R(2, 49): -0.275,
        R(0, 74): -0.85, R(1, 74): 0.425, R(2, 74): 0.425,
        215: 0.25, 268: -0.45, 277: -0.25,
    })
    for side, dst, band, contrast in ((2, 285, 221, 223), (1, 286, 220, 222)):
        linear(4, dst, {band: 1.20, contrast: 0.65,
                        R(side, 72): 0.35, R(0, 72): -0.35})

    # Block 5: smooth, signal-dependent symmetric clamp. A black clip ties;
    # this is not a view classifier or an image-quality check.
    for j, region in enumerate((0, 2, 1)):
        src, dst = 284 + j, 300 + j
        common = R(5, 0)
        local = R(region, 0)
        mag(5, dst, {src: 1, local: 0.45, common: 0.15}, gain=0.5, sharp=55)
        mag(5, dst, {src: 1, local: -0.45, common: -0.15}, gain=-0.5, sharp=55)

    # Blocks 6–11 are residual identities. Keep output indices fixed:
    # row 0 = below_moderate, row 1 = moderate_plus for every head.
    # Opposite rows preserve equal row norms and the zero decision threshold.
    for name, channel, polarity in (("as", 300, 1), ("mr", 301, -1), ("tr", 302, -1)):
        w[f"heads.{name}.weight"][:, channel] = (-polarity, polarity)

    assert sum(a.size for a in w.values()) == 28_553_862
    return w
```

</details>

## Round 2

<details><summary>Prompt</summary>

Results of round 1 (you have 4 more revision(s) after this one).

We ran the network from your last reply on 200 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `as`: balanced accuracy 0.546 (chance 0.500), accuracy 0.546
AUROC of your `moderate_plus` probability: 0.612 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.500                          49
moderate_plus      0.593                          59
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              27            27
moderate_plus               22            32

Output `mr`: balanced accuracy 0.550 (chance 0.500), accuracy 0.550
AUROC of your `moderate_plus` probability: 0.559 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.550                         100
moderate_plus      0.550                         100
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              55            45
moderate_plus               45            55

Output `tr`: balanced accuracy 0.571 (chance 0.500), accuracy 0.571
AUROC of your `moderate_plus` probability: 0.569 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.694                          61
moderate_plus      0.449                          37
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              34            15
moderate_plus               27            22

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build deterministic float32 weights for the specified TimeSformer-S.

    Keep the round-1 readout signs and zero thresholds. For AS, add a small
    contrast between persistent bright structures in the center and in the
    two flanking windows. This supplements the regional average with a more
    focal cue. For MR/TR, retain the primary screen-side cue but blend in a
    small share of the opposite-side score to reduce sensitivity to framing.

    These are unvalidated image proxies, not clinical severity probabilities.
    B-mode alone does not measure regurgitant flow or AS hemodynamics. The
    MR/TR side assignment still assumes a conventional apical four-chamber
    display. Repeated validation feedback is not independent confirmation.
    """
    D, H, F = 384, 64, 1536
    w: dict[str, np.ndarray] = {}

    def zero(name, *shape):
        w[name] = np.zeros(shape, dtype=np.float32)

    zero("pos_spatial", 196, D)
    zero("pos_temporal", 16, D)
    zero("patch_embed.weight", D, 256)
    zero("patch_embed.bias", D)
    for b in range(12):
        p = f"blocks.{b}."
        for kind in ("temporal", "spatial"):
            a = p + f"attn_{kind}."
            zero(a + "qkv.weight", 3 * D, D)
            zero(a + "qkv.bias", 3 * D)
            zero(a + "proj.weight", D, D)
            zero(a + "proj.bias", D)
        zero(p + "fc1.weight", F, D)
        zero(p + "fc1.bias", F)
        zero(p + "fc2.weight", D, F)
        zero(p + "fc2.bias", D)
    for name in ("as", "mr", "tr"):
        zero(f"heads.{name}.weight", 2, D)
        zero(f"heads.{name}.bias", 2)

    # Patch mean and zero-DC edge, ridge, cavity, arc, and texture filters.
    u = (np.arange(16, dtype=np.float64) - 7.5) / 8
    y, x = np.meshgrid(u, u, indexing="ij")
    r = np.hypot(x, y)
    taper = np.exp(-0.8 * r**2)
    axes = (x, y, (x + y) / np.sqrt(2), (x - y) / np.sqrt(2))
    filters = [taper * np.tanh(a / 0.23) for a in axes]
    filters += [
        taper * (np.exp(-(a / 0.19)**2) - 0.45 * np.exp(-(a / 0.51)**2))
        for a in axes
    ]
    filters += [
        taper * (np.exp(-(r / 0.31)**2) - 0.48 * np.exp(-((r - 0.64) / 0.22)**2)),
        taper * np.exp(-((r - 0.60) / 0.17)**2),
        taper * np.exp(-((y - 0.48 * x**2 + 0.21) / 0.17)**2),
    ]
    filters += [taper * np.cos(np.pi * 3.5 * a) for a in axes]
    pe = w["patch_embed.weight"]
    pe[0, :] = 1 / 256
    for j, k in enumerate(filters, 1):
        k = k - k.mean()
        pe[j, :] = (2 * k / np.abs(k).sum()).ravel()

    # Fixed coordinate and regional biases; residual branches leave them intact.
    ROW, COL, ROI, TIME = 316, 330, 344, 368
    windows = (
        (0.43,  0.00, 0.17, 0.30),  # central
        (0.68, -0.38, 0.17, 0.27),  # deep screen-left
        (0.68,  0.38, 0.17, 0.27),  # deep screen-right
        (0.80,  0.00, 0.13, 0.43),  # far field
        (0.23,  0.00, 0.13, 0.24),  # near field
        (0.54,  0.00, 0.32, 0.58),  # broad reference
    )
    ps, pt = w["pos_spatial"], w["pos_temporal"]
    for i in range(14):
        for j in range(14):
            s = 14 * i + j
            ps[s, ROW + i] = ps[s, COL + j] = 1
            yy, xx = (i + 0.5) / 14, (j + 0.5 - 7) / 7
            for h, (cy, cx, sy, sx) in enumerate(windows):
                ps[s, ROI + h] = -0.5 * (((yy - cy) / sy)**2 + ((xx - cx) / sx)**2)
    pt[np.arange(16), TIME + np.arange(16)] = 1

    def attn(b, kind):
        return f"blocks.{b}.attn_{kind}."

    def values(a, h, sources, base):
        qkv, proj = w[a + "qkv.weight"], w[a + "proj.weight"]
        for j, src in enumerate(sources):
            qkv[2 * D + H * h + j, src] = 1
            proj[base + j, H * h + j] = 1

    def axis_route(a, h, lane, pos, size, shift):
        # A shifted coordinate match adds 14 to the scaled attention logit.
        qkv = w[a + "qkv.weight"]
        start = H * h + lane
        for i in range(size):
            target = min(size - 1, max(0, i + shift))
            qkv[start + target, pos + i] = 8 * 14
            qkv[D + start + i, pos + i] = 1

    used = [0] * 12

    def gelu(b, dst, terms, bias=0.0, gain=1.0, sharp=1.0):
        p = f"blocks.{b}."
        j = used[b]
        used[b] += 1
        for src, coef in terms.items():
            w[p + "fc1.weight"][j, src] = sharp * coef
        w[p + "fc1.bias"][j] = sharp * bias
        w[p + "fc2.weight"][dst, j] = gain / sharp

    def linear(b, dst, terms, gain=1.0):
        # GELU(z) - GELU(-z) = z.
        gelu(b, dst, terms, gain=gain)
        gelu(b, dst, {k: -v for k, v in terms.items()}, gain=-gain)

    def mag(b, dst, terms, gain=1.0, sharp=40.0):
        gelu(b, dst, terms, gain=gain, sharp=sharp)
        gelu(b, dst, {k: -v for k, v in terms.items()}, gain=gain, sharp=sharp)

    # Block 0: temporal means, sampled-frame differences, and local structure.
    a = attn(0, "temporal")
    values(a, 0, range(16), 16)
    for h, lag, base in ((1, -1, 32), (2, 1, 37)):
        axis_route(a, h, 0, TIME, 16, lag)
        values(a, h, range(5), base)

    mag(0, 42, {0: 1, 16: -1})
    for j in range(1, 5):
        mag(0, 43, {j: 1, j + 16: -1}, 0.25)
        mag(0, 44, {j + 4: 1, j + 20: -1}, 0.25)
        mag(0, 48, {j: 1}, 0.25)
        mag(0, 49, {j + 4: 1}, 0.25)
        mag(0, 47, {j + 11: 1}, 0.25)
        for base in (32, 37):
            mag(0, 46, {j: 1, base + j: -1}, 0.125)
    for base in (32, 37):
        mag(0, 45, {0: 1, base: -1}, 0.5)
    gelu(0, 50, {9: -1}, bias=-0.04, sharp=65)  # dark center, bright surround
    gelu(0, 51, {0: 1}, bias=-0.25, sharp=65)  # bright tissue
    for t, g in ((0.018, 1), (0.078, -1)):
        gelu(0, 52, {0: 1}, bias=-t, gain=g / 0.060, sharp=160)
    for t, g in ((0.018, 1), (0.080, -2), (0.142, 1)):
        gelu(0, 53, {0: 1}, bias=-t, gain=g, sharp=160)  # dark, not black
    mag(0, 54, {2: 1})
    mag(0, 55, {1: 1})
    mag(0, 56, {10: 1}, 0.5)
    mag(0, 56, {11: 1}, 0.5)

    # Block 1: neighboring-patch contrast and coherent motion.
    a = attn(1, "spatial")
    for h, (di, dj) in enumerate(((0, -1), (0, 1), (-1, 0), (1, 0))):
        axis_route(a, h, 0, ROW, 14, di)
        axis_route(a, h, 14, COL, 14, dj)
        values(a, h, (0, 52, 42), 58 + 3 * h)
    gelu(1, 70, {0: 1, 58: -0.5, 61: -0.5}, bias=-0.035, sharp=65)
    gelu(1, 71, {0: 1, 64: -0.5, 67: -0.5}, bias=-0.035, sharp=65)
    gelu(1, 72, {0: -1, 58: 0.25, 61: 0.25, 64: 0.25, 67: 0.25},
         bias=-0.035, sharp=65)
    gelu(1, 73, {52: 0.5, 59: 0.125, 62: 0.125, 65: 0.125, 68: 0.125},
         bias=-0.60, gain=2.5, sharp=30)
    neighbors = (60, 63, 66, 69)
    linear(1, 74, {42: 0.5, **{i: 0.125 for i in neighbors}})
    mag(1, 74, {42: 1, **{i: -0.25 for i in neighbors}}, gain=-0.5)
    gelu(1, 75, {42: 1, **{i: -0.25 for i in neighbors}}, bias=-0.02, sharp=65)

    # Block 2: regional summaries and a local bright-structure branch.
    stats = (0, 9, 42, 43, 44, 45, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56,
             70, 71, 72, 73, 74, 75)
    stat_index = {c: j for j, c in enumerate(stats)}

    def R(region, channel):
        return 80 + len(stats) * region + stat_index[channel]

    a = attn(2, "spatial")
    for h in range(6):
        w[a + "qkv.bias"][H * h] = 8
        w[a + "qkv.weight"][D + H * h, ROI + h] = 1
        values(a, h, stats, 80 + h * len(stats))
    linear(2, 212, {R(0, 53): 1, R(1, 53): -0.5, R(2, 53): -0.5})
    linear(2, 213, {R(3, 53): 1, R(4, 53): -1})
    linear(2, 214, {R(0, 54): 1, R(0, 55): -1})
    linear(2, 215, {R(0, 56): 1, R(1, 56): -0.5, R(2, 56): -0.5})
    linear(2, 216, {R(1, 73): 1, R(2, 73): -1})
    linear(2, 217, {R(3, 52): 1, R(4, 52): -1})
    for side, dst in ((1, 220), (2, 221)):
        linear(2, dst, {R(side, 53): 1, R(0, 53): -0.5, R(3, 53): -0.5})
        linear(2, dst + 2, {R(side, 50): 1, R(0, 50): -0.5, R(4, 50): -0.5})
    linear(2, 224, {51: 1, 49: 0.40, 70: 0.25, 71: 0.25})
    gelu(2, 225, {51: 1, 49: 0.25, 70: 0.15, 71: 0.15, 74: -0.80},
         bias=-0.06, sharp=45)

    # Block 3: compare soft high/low phases without assigning cardiac phase.
    a = attn(3, "temporal")
    phase_values = (R(0, 51), R(0, 70), R(0, 74), R(2, 53),
                    R(1, 53), R(3, 53), R(2, 50), R(1, 50))
    for h, (anchor, sign) in enumerate(((212, 1), (212, -1), (213, 1), (213, -1))):
        w[a + "qkv.bias"][H * h] = 8
        w[a + "qkv.weight"][D + H * h, anchor] = sign * 48
        values(a, h, phase_values, 228 + 8 * h)
    for pair in range(2):
        base = 228 + 16 * pair
        for j in range(8):
            mag(3, 268 + 8 * pair + j, {base + j: 1, base + 8 + j: -1}, sharp=55)

    # Block 4: round-1 base proxies, before applying head polarities.
    linear(4, 284, {
        R(0, 51): 1.35, R(1, 51): -0.675, R(2, 51): -0.675,
        R(0, 49): 0.55, R(1, 49): -0.275, R(2, 49): -0.275,
        R(0, 74): -0.85, R(1, 74): 0.425, R(2, 74): 0.425,
        215: 0.25, 268: -0.45, 277: -0.25,
    })
    for side, dst, band, contrast in ((2, 285, 221, 223), (1, 286, 220, 222)):
        linear(4, dst, {band: 1.20, contrast: 0.65,
                        R(side, 72): 0.35, R(0, 72): -0.35})

    # Block 5: average local bright-structure evidence across time before
    # spatial selection so a single bright frame cannot set the location.
    # Identical content weighting in center and flanks helps cancel gain.
    values(attn(5, "temporal"), 0, (224, 225), 260)
    a = attn(5, "spatial")
    for h in range(3):
        w[a + "qkv.bias"][H * h] = 8
        w[a + "qkv.weight"][D + H * h, ROI + h] = 1
        w[a + "qkv.weight"][D + H * h, 260] = 12
        values(a, h, (261,), 288 + h)
    linear(5, 284, {288: 0.30, 289: -0.15, 290: -0.15})

    # Symmetric residual blend: each side keeps 7/8 of its original score.
    linear(5, 285, {285: -0.125, 286: 0.125})
    linear(5, 286, {286: -0.125, 285: 0.125})

    # Block 6: smooth signed clamp based on local and broad image signal.
    # A black clip ties, but the model has no abstention class.
    for j, region in enumerate((0, 2, 1)):
        src, dst = 284 + j, 300 + j
        common, local = R(5, 0), R(region, 0)
        mag(6, dst, {src: 1, local: 0.45, common: 0.15}, gain=0.5, sharp=55)
        mag(6, dst, {src: 1, local: -0.45, common: -0.15}, gain=-0.5, sharp=55)

    # Blocks 7–11 are residual identities. Opposite rows produce equal row
    # norms and preserve output order: below_moderate, moderate_plus.
    for name, channel, polarity in (("as", 300, 1), ("mr", 301, -1), ("tr", 302, -1)):
        w[f"heads.{name}.weight"][:, channel] = (-polarity, polarity)

    assert len(w) == 154
    assert sum(a.size for a in w.values()) == 28_553_862
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `as`: balanced accuracy 0.519 (chance 0.500), accuracy 0.519
AUROC of your `moderate_plus` probability: 0.592 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.500                          52
moderate_plus      0.537                          56
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              27            27
moderate_plus               25            29

Output `mr`: balanced accuracy 0.540 (chance 0.500), accuracy 0.540
AUROC of your `moderate_plus` probability: 0.561 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.540                         100
moderate_plus      0.540                         100
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              54            46
moderate_plus               46            54

Output `tr`: balanced accuracy 0.541 (chance 0.500), accuracy 0.541
AUROC of your `moderate_plus` probability: 0.554 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.653                          60
moderate_plus      0.429                          38
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              32            17
moderate_plus               28            21
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build deterministic float32 weights for the specified TimeSformer-S.

    Keep the round-1 readout signs and zero thresholds. For AS, add a small
    contrast between persistent bright structures in the center and in the
    two flanking windows. This supplements the regional average with a more
    focal cue. For MR/TR, retain the primary screen-side cue but blend in a
    small share of the opposite-side score to reduce sensitivity to framing.

    These are unvalidated image proxies, not clinical severity probabilities.
    B-mode alone does not measure regurgitant flow or AS hemodynamics. The
    MR/TR side assignment still assumes a conventional apical four-chamber
    display. Repeated validation feedback is not independent confirmation.
    """
    D, H, F = 384, 64, 1536
    w: dict[str, np.ndarray] = {}

    def zero(name, *shape):
        w[name] = np.zeros(shape, dtype=np.float32)

    zero("pos_spatial", 196, D)
    zero("pos_temporal", 16, D)
    zero("patch_embed.weight", D, 256)
    zero("patch_embed.bias", D)
    for b in range(12):
        p = f"blocks.{b}."
        for kind in ("temporal", "spatial"):
            a = p + f"attn_{kind}."
            zero(a + "qkv.weight", 3 * D, D)
            zero(a + "qkv.bias", 3 * D)
            zero(a + "proj.weight", D, D)
            zero(a + "proj.bias", D)
        zero(p + "fc1.weight", F, D)
        zero(p + "fc1.bias", F)
        zero(p + "fc2.weight", D, F)
        zero(p + "fc2.bias", D)
    for name in ("as", "mr", "tr"):
        zero(f"heads.{name}.weight", 2, D)
        zero(f"heads.{name}.bias", 2)

    # Patch mean and zero-DC edge, ridge, cavity, arc, and texture filters.
    u = (np.arange(16, dtype=np.float64) - 7.5) / 8
    y, x = np.meshgrid(u, u, indexing="ij")
    r = np.hypot(x, y)
    taper = np.exp(-0.8 * r**2)
    axes = (x, y, (x + y) / np.sqrt(2), (x - y) / np.sqrt(2))
    filters = [taper * np.tanh(a / 0.23) for a in axes]
    filters += [
        taper * (np.exp(-(a / 0.19)**2) - 0.45 * np.exp(-(a / 0.51)**2))
        for a in axes
    ]
    filters += [
        taper * (np.exp(-(r / 0.31)**2) - 0.48 * np.exp(-((r - 0.64) / 0.22)**2)),
        taper * np.exp(-((r - 0.60) / 0.17)**2),
        taper * np.exp(-((y - 0.48 * x**2 + 0.21) / 0.17)**2),
    ]
    filters += [taper * np.cos(np.pi * 3.5 * a) for a in axes]
    pe = w["patch_embed.weight"]
    pe[0, :] = 1 / 256
    for j, k in enumerate(filters, 1):
        k = k - k.mean()
        pe[j, :] = (2 * k / np.abs(k).sum()).ravel()

    # Fixed coordinate and regional biases; residual branches leave them intact.
    ROW, COL, ROI, TIME = 316, 330, 344, 368
    windows = (
        (0.43,  0.00, 0.17, 0.30),  # central
        (0.68, -0.38, 0.17, 0.27),  # deep screen-left
        (0.68,  0.38, 0.17, 0.27),  # deep screen-right
        (0.80,  0.00, 0.13, 0.43),  # far field
        (0.23,  0.00, 0.13, 0.24),  # near field
        (0.54,  0.00, 0.32, 0.58),  # broad reference
    )
    ps, pt = w["pos_spatial"], w["pos_temporal"]
    for i in range(14):
        for j in range(14):
            s = 14 * i + j
            ps[s, ROW + i] = ps[s, COL + j] = 1
            yy, xx = (i + 0.5) / 14, (j + 0.5 - 7) / 7
            for h, (cy, cx, sy, sx) in enumerate(windows):
                ps[s, ROI + h] = -0.5 * (((yy - cy) / sy)**2 + ((xx - cx) / sx)**2)
    pt[np.arange(16), TIME + np.arange(16)] = 1

    def attn(b, kind):
        return f"blocks.{b}.attn_{kind}."

    def values(a, h, sources, base):
        qkv, proj = w[a + "qkv.weight"], w[a + "proj.weight"]
        for j, src in enumerate(sources):
            qkv[2 * D + H * h + j, src] = 1
            proj[base + j, H * h + j] = 1

    def axis_route(a, h, lane, pos, size, shift):
        # A shifted coordinate match adds 14 to the scaled attention logit.
        qkv = w[a + "qkv.weight"]
        start = H * h + lane
        for i in range(size):
            target = min(size - 1, max(0, i + shift))
            qkv[start + target, pos + i] = 8 * 14
            qkv[D + start + i, pos + i] = 1

    used = [0] * 12

    def gelu(b, dst, terms, bias=0.0, gain=1.0, sharp=1.0):
        p = f"blocks.{b}."
        j = used[b]
        used[b] += 1
        for src, coef in terms.items():
            w[p + "fc1.weight"][j, src] = sharp * coef
        w[p + "fc1.bias"][j] = sharp * bias
        w[p + "fc2.weight"][dst, j] = gain / sharp

    def linear(b, dst, terms, gain=1.0):
        # GELU(z) - GELU(-z) = z.
        gelu(b, dst, terms, gain=gain)
        gelu(b, dst, {k: -v for k, v in terms.items()}, gain=-gain)

    def mag(b, dst, terms, gain=1.0, sharp=40.0):
        gelu(b, dst, terms, gain=gain, sharp=sharp)
        gelu(b, dst, {k: -v for k, v in terms.items()}, gain=gain, sharp=sharp)

    # Block 0: temporal means, sampled-frame differences, and local structure.
    a = attn(0, "temporal")
    values(a, 0, range(16), 16)
    for h, lag, base in ((1, -1, 32), (2, 1, 37)):
        axis_route(a, h, 0, TIME, 16, lag)
        values(a, h, range(5), base)

    mag(0, 42, {0: 1, 16: -1})
    for j in range(1, 5):
        mag(0, 43, {j: 1, j + 16: -1}, 0.25)
        mag(0, 44, {j + 4: 1, j + 20: -1}, 0.25)
        mag(0, 48, {j: 1}, 0.25)
        mag(0, 49, {j + 4: 1}, 0.25)
        mag(0, 47, {j + 11: 1}, 0.25)
        for base in (32, 37):
            mag(0, 46, {j: 1, base + j: -1}, 0.125)
    for base in (32, 37):
        mag(0, 45, {0: 1, base: -1}, 0.5)
    gelu(0, 50, {9: -1}, bias=-0.04, sharp=65)  # dark center, bright surround
    gelu(0, 51, {0: 1}, bias=-0.25, sharp=65)  # bright tissue
    for t, g in ((0.018, 1), (0.078, -1)):
        gelu(0, 52, {0: 1}, bias=-t, gain=g / 0.060, sharp=160)
    for t, g in ((0.018, 1), (0.080, -2), (0.142, 1)):
        gelu(0, 53, {0: 1}, bias=-t, gain=g, sharp=160)  # dark, not black
    mag(0, 54, {2: 1})
    mag(0, 55, {1: 1})
    mag(0, 56, {10: 1}, 0.5)
    mag(0, 56, {11: 1}, 0.5)

    # Block 1: neighboring-patch contrast and coherent motion.
    a = attn(1, "spatial")
    for h, (di, dj) in enumerate(((0, -1), (0, 1), (-1, 0), (1, 0))):
        axis_route(a, h, 0, ROW, 14, di)
        axis_route(a, h, 14, COL, 14, dj)
        values(a, h, (0, 52, 42), 58 + 3 * h)
    gelu(1, 70, {0: 1, 58: -0.5, 61: -0.5}, bias=-0.035, sharp=65)
    gelu(1, 71, {0: 1, 64: -0.5, 67: -0.5}, bias=-0.035, sharp=65)
    gelu(1, 72, {0: -1, 58: 0.25, 61: 0.25, 64: 0.25, 67: 0.25},
         bias=-0.035, sharp=65)
    gelu(1, 73, {52: 0.5, 59: 0.125, 62: 0.125, 65: 0.125, 68: 0.125},
         bias=-0.60, gain=2.5, sharp=30)
    neighbors = (60, 63, 66, 69)
    linear(1, 74, {42: 0.5, **{i: 0.125 for i in neighbors}})
    mag(1, 74, {42: 1, **{i: -0.25 for i in neighbors}}, gain=-0.5)
    gelu(1, 75, {42: 1, **{i: -0.25 for i in neighbors}}, bias=-0.02, sharp=65)

    # Block 2: regional summaries and a local bright-structure branch.
    stats = (0, 9, 42, 43, 44, 45, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56,
             70, 71, 72, 73, 74, 75)
    stat_index = {c: j for j, c in enumerate(stats)}

    def R(region, channel):
        return 80 + len(stats) * region + stat_index[channel]

    a = attn(2, "spatial")
    for h in range(6):
        w[a + "qkv.bias"][H * h] = 8
        w[a + "qkv.weight"][D + H * h, ROI + h] = 1
        values(a, h, stats, 80 + h * len(stats))
    linear(2, 212, {R(0, 53): 1, R(1, 53): -0.5, R(2, 53): -0.5})
    linear(2, 213, {R(3, 53): 1, R(4, 53): -1})
    linear(2, 214, {R(0, 54): 1, R(0, 55): -1})
    linear(2, 215, {R(0, 56): 1, R(1, 56): -0.5, R(2, 56): -0.5})
    linear(2, 216, {R(1, 73): 1, R(2, 73): -1})
    linear(2, 217, {R(3, 52): 1, R(4, 52): -1})
    for side, dst in ((1, 220), (2, 221)):
        linear(2, dst, {R(side, 53): 1, R(0, 53): -0.5, R(3, 53): -0.5})
        linear(2, dst + 2, {R(side, 50): 1, R(0, 50): -0.5, R(4, 50): -0.5})
    linear(2, 224, {51: 1, 49: 0.40, 70: 0.25, 71: 0.25})
    gelu(2, 225, {51: 1, 49: 0.25, 70: 0.15, 71: 0.15, 74: -0.80},
         bias=-0.06, sharp=45)

    # Block 3: compare soft high/low phases without assigning cardiac phase.
    a = attn(3, "temporal")
    phase_values = (R(0, 51), R(0, 70), R(0, 74), R(2, 53),
                    R(1, 53), R(3, 53), R(2, 50), R(1, 50))
    for h, (anchor, sign) in enumerate(((212, 1), (212, -1), (213, 1), (213, -1))):
        w[a + "qkv.bias"][H * h] = 8
        w[a + "qkv.weight"][D + H * h, anchor] = sign * 48
        values(a, h, phase_values, 228 + 8 * h)
    for pair in range(2):
        base = 228 + 16 * pair
        for j in range(8):
            mag(3, 268 + 8 * pair + j, {base + j: 1, base + 8 + j: -1}, sharp=55)

    # Block 4: round-1 base proxies, before applying head polarities.
    linear(4, 284, {
        R(0, 51): 1.35, R(1, 51): -0.675, R(2, 51): -0.675,
        R(0, 49): 0.55, R(1, 49): -0.275, R(2, 49): -0.275,
        R(0, 74): -0.85, R(1, 74): 0.425, R(2, 74): 0.425,
        215: 0.25, 268: -0.45, 277: -0.25,
    })
    for side, dst, band, contrast in ((2, 285, 221, 223), (1, 286, 220, 222)):
        linear(4, dst, {band: 1.20, contrast: 0.65,
                        R(side, 72): 0.35, R(0, 72): -0.35})

    # Block 5: average local bright-structure evidence across time before
    # spatial selection so a single bright frame cannot set the location.
    # Identical content weighting in center and flanks helps cancel gain.
    values(attn(5, "temporal"), 0, (224, 225), 260)
    a = attn(5, "spatial")
    for h in range(3):
        w[a + "qkv.bias"][H * h] = 8
        w[a + "qkv.weight"][D + H * h, ROI + h] = 1
        w[a + "qkv.weight"][D + H * h, 260] = 12
        values(a, h, (261,), 288 + h)
    linear(5, 284, {288: 0.30, 289: -0.15, 290: -0.15})

    # Symmetric residual blend: each side keeps 7/8 of its original score.
    linear(5, 285, {285: -0.125, 286: 0.125})
    linear(5, 286, {286: -0.125, 285: 0.125})

    # Block 6: smooth signed clamp based on local and broad image signal.
    # A black clip ties, but the model has no abstention class.
    for j, region in enumerate((0, 2, 1)):
        src, dst = 284 + j, 300 + j
        common, local = R(5, 0), R(region, 0)
        mag(6, dst, {src: 1, local: 0.45, common: 0.15}, gain=0.5, sharp=55)
        mag(6, dst, {src: 1, local: -0.45, common: -0.15}, gain=-0.5, sharp=55)

    # Blocks 7–11 are residual identities. Opposite rows produce equal row
    # norms and preserve output order: below_moderate, moderate_plus.
    for name, channel, polarity in (("as", 300, 1), ("mr", 301, -1), ("tr", 302, -1)):
        w[f"heads.{name}.weight"][:, channel] = (-polarity, polarity)

    assert len(w) == 154
    assert sum(a.size for a in w.values()) == 28_553_862
    return w
```

</details>

## Round 3

<details><summary>Prompt</summary>

Results of round 2 (you have 3 more revision(s) after this one).

We ran the network from your last reply on 200 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `as`: balanced accuracy 0.519 (chance 0.500), accuracy 0.519
AUROC of your `moderate_plus` probability: 0.592 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.500                          52
moderate_plus      0.537                          56
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              27            27
moderate_plus               25            29

Output `mr`: balanced accuracy 0.540 (chance 0.500), accuracy 0.540
AUROC of your `moderate_plus` probability: 0.561 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.540                         100
moderate_plus      0.540                         100
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              54            46
moderate_plus               46            54

Output `tr`: balanced accuracy 0.541 (chance 0.500), accuracy 0.541
AUROC of your `moderate_plus` probability: 0.554 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.653                          60
moderate_plus      0.429                          38
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              32            17
moderate_plus               28            21

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build deterministic float32 weights for the specified TimeSformer-S.

    Restore the round-1 AS, MR, and TR features: focal AS pooling and
    cross-side blending did not improve balanced accuracy in round 2.
    Keep the round-1 AS and MR readouts. For TR, test a small, fixed shift
    toward moderate_plus that scales with image signal and vanishes on
    black clips. Round 1 undercalled TR positives, but the reported metrics
    do not establish whether this shift will improve balanced accuracy.

    These are unvalidated image scores, not clinical severity probabilities.
    B-mode does not measure regurgitant flow or AS hemodynamics. The MR/TR
    side assignment assumes a conventional, non-mirrored apical four-chamber
    display. A tied score is not evidence of below_moderate.
    """
    D, H, F = 384, 64, 1536
    w: dict[str, np.ndarray] = {}

    def zero(name, *shape):
        w[name] = np.zeros(shape, dtype=np.float32)

    zero("pos_spatial", 196, D)
    zero("pos_temporal", 16, D)
    zero("patch_embed.weight", D, 256)
    zero("patch_embed.bias", D)
    for b in range(12):
        p = f"blocks.{b}."
        for kind in ("temporal", "spatial"):
            a = p + f"attn_{kind}."
            zero(a + "qkv.weight", 3 * D, D)
            zero(a + "qkv.bias", 3 * D)
            zero(a + "proj.weight", D, D)
            zero(a + "proj.bias", D)
        zero(p + "fc1.weight", F, D)
        zero(p + "fc1.bias", F)
        zero(p + "fc2.weight", D, F)
        zero(p + "fc2.bias", D)
    for name in ("as", "mr", "tr"):
        zero(f"heads.{name}.weight", 2, D)
        zero(f"heads.{name}.bias", 2)

    # Patch mean and zero-DC edge, ridge, cavity, arc, and texture filters.
    u = (np.arange(16, dtype=np.float64) - 7.5) / 8
    y, x = np.meshgrid(u, u, indexing="ij")
    r = np.hypot(x, y)
    taper = np.exp(-0.8 * r**2)
    axes = (x, y, (x + y) / np.sqrt(2), (x - y) / np.sqrt(2))
    filters = [taper * np.tanh(a / 0.23) for a in axes]
    filters += [
        taper * (np.exp(-(a / 0.19)**2) - 0.45 * np.exp(-(a / 0.51)**2))
        for a in axes
    ]
    filters += [
        taper * (np.exp(-(r / 0.31)**2) - 0.48 * np.exp(-((r - 0.64) / 0.22)**2)),
        taper * np.exp(-((r - 0.60) / 0.17)**2),
        taper * np.exp(-((y - 0.48 * x**2 + 0.21) / 0.17)**2),
    ]
    filters += [taper * np.cos(np.pi * 3.5 * a) for a in axes]
    pe = w["patch_embed.weight"]
    pe[0, :] = 1 / 256
    for j, k in enumerate(filters, 1):
        k = k - k.mean()
        pe[j, :] = (2 * k / np.abs(k).sum()).ravel()

    # Fixed coordinate channels and Gaussian log-weights for regional pooling.
    ROW, COL, ROI, TIME = 316, 330, 344, 368
    windows = (
        (0.43,  0.00, 0.17, 0.30),  # central
        (0.68, -0.38, 0.17, 0.27),  # deep screen-left
        (0.68,  0.38, 0.17, 0.27),  # deep screen-right
        (0.80,  0.00, 0.13, 0.43),  # far field
        (0.23,  0.00, 0.13, 0.24),  # near field
        (0.54,  0.00, 0.32, 0.58),  # broad reference
    )
    ps, pt = w["pos_spatial"], w["pos_temporal"]
    for i in range(14):
        for j in range(14):
            s = 14 * i + j
            ps[s, ROW + i] = ps[s, COL + j] = 1
            yy, xx = (i + 0.5) / 14, (j + 0.5 - 7) / 7
            for h, (cy, cx, sy, sx) in enumerate(windows):
                ps[s, ROI + h] = -0.5 * (((yy - cy) / sy)**2 + ((xx - cx) / sx)**2)
    pt[np.arange(16), TIME + np.arange(16)] = 1

    def attn(b, kind):
        return f"blocks.{b}.attn_{kind}."

    def values(a, h, sources, base):
        qkv, proj = w[a + "qkv.weight"], w[a + "proj.weight"]
        for j, src in enumerate(sources):
            qkv[2 * D + H * h + j, src] = 1
            proj[base + j, H * h + j] = 1

    def axis_route(a, h, lane, pos, size, shift):
        # Matching the shifted coordinate adds 14 to the scaled logit.
        qkv = w[a + "qkv.weight"]
        start = H * h + lane
        for i in range(size):
            target = min(size - 1, max(0, i + shift))
            qkv[start + target, pos + i] = 8 * 14
            qkv[D + start + i, pos + i] = 1

    used = [0] * 12

    def gelu(b, dst, terms, bias=0.0, gain=1.0, sharp=1.0):
        p = f"blocks.{b}."
        j = used[b]
        used[b] += 1
        for src, coef in terms.items():
            w[p + "fc1.weight"][j, src] = sharp * coef
        w[p + "fc1.bias"][j] = sharp * bias
        w[p + "fc2.weight"][dst, j] = gain / sharp

    def linear(b, dst, terms, gain=1.0):
        # GELU(z) - GELU(-z) = z.
        gelu(b, dst, terms, gain=gain)
        gelu(b, dst, {k: -v for k, v in terms.items()}, gain=-gain)

    def mag(b, dst, terms, gain=1.0, sharp=40.0):
        gelu(b, dst, terms, gain=gain, sharp=sharp)
        gelu(b, dst, {k: -v for k, v in terms.items()}, gain=gain, sharp=sharp)

    # Block 0: temporal mean, sampled-frame differences, and local structure.
    a = attn(0, "temporal")
    values(a, 0, range(16), 16)
    for h, lag, base in ((1, -1, 32), (2, 1, 37)):
        axis_route(a, h, 0, TIME, 16, lag)
        values(a, h, range(5), base)
    mag(0, 42, {0: 1, 16: -1})
    for j in range(1, 5):
        mag(0, 43, {j: 1, j + 16: -1}, 0.25)
        mag(0, 44, {j + 4: 1, j + 20: -1}, 0.25)
        mag(0, 48, {j: 1}, 0.25)
        mag(0, 49, {j + 4: 1}, 0.25)
        mag(0, 47, {j + 11: 1}, 0.25)
        for base in (32, 37):
            mag(0, 46, {j: 1, base + j: -1}, 0.125)
    for base in (32, 37):
        mag(0, 45, {0: 1, base: -1}, 0.5)
    gelu(0, 50, {9: -1}, bias=-0.04, sharp=65)  # dark center, bright surround
    gelu(0, 51, {0: 1}, bias=-0.25, sharp=65)  # bright tissue
    for t, g in ((0.018, 1), (0.078, -1)):
        gelu(0, 52, {0: 1}, bias=-t, gain=g / 0.060, sharp=160)
    for t, g in ((0.018, 1), (0.080, -2), (0.142, 1)):
        gelu(0, 53, {0: 1}, bias=-t, gain=g, sharp=160)  # dark but not black
    mag(0, 54, {2: 1})
    mag(0, 55, {1: 1})
    mag(0, 56, {10: 1}, 0.5)
    mag(0, 56, {11: 1}, 0.5)

    # Block 1: neighboring-patch brightness contrast and shared motion.
    a = attn(1, "spatial")
    for h, (di, dj) in enumerate(((0, -1), (0, 1), (-1, 0), (1, 0))):
        axis_route(a, h, 0, ROW, 14, di)
        axis_route(a, h, 14, COL, 14, dj)
        values(a, h, (0, 52, 42), 58 + 3 * h)
    gelu(1, 70, {0: 1, 58: -0.5, 61: -0.5}, bias=-0.035, sharp=65)
    gelu(1, 71, {0: 1, 64: -0.5, 67: -0.5}, bias=-0.035, sharp=65)
    gelu(1, 72, {0: -1, 58: 0.25, 61: 0.25, 64: 0.25, 67: 0.25},
         bias=-0.035, sharp=65)
    gelu(1, 73, {52: 0.5, 59: 0.125, 62: 0.125, 65: 0.125, 68: 0.125},
         bias=-0.60, gain=2.5, sharp=30)
    neighbors = (60, 63, 66, 69)
    linear(1, 74, {42: 0.5, **{i: 0.125 for i in neighbors}})
    mag(1, 74, {42: 1, **{i: -0.25 for i in neighbors}}, gain=-0.5)
    gelu(1, 75, {42: 1, **{i: -0.25 for i in neighbors}}, bias=-0.02, sharp=65)

    # Block 2: aggregate six regional summaries within each frame.
    stats = (0, 9, 42, 43, 44, 45, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56,
             70, 71, 72, 73, 74, 75)
    stat_index = {c: j for j, c in enumerate(stats)}

    def R(region, channel):
        return 80 + len(stats) * region + stat_index[channel]

    a = attn(2, "spatial")
    for h in range(6):
        w[a + "qkv.bias"][H * h] = 8
        w[a + "qkv.weight"][D + H * h, ROI + h] = 1
        values(a, h, stats, 80 + h * len(stats))
    linear(2, 212, {R(0, 53): 1, R(1, 53): -0.5, R(2, 53): -0.5})
    linear(2, 213, {R(3, 53): 1, R(4, 53): -1})
    linear(2, 214, {R(0, 54): 1, R(0, 55): -1})
    linear(2, 215, {R(0, 56): 1, R(1, 56): -0.5, R(2, 56): -0.5})
    linear(2, 216, {R(1, 73): 1, R(2, 73): -1})
    linear(2, 217, {R(3, 52): 1, R(4, 52): -1})
    for side, dst in ((1, 220), (2, 221)):
        linear(2, dst, {R(side, 53): 1, R(0, 53): -0.5, R(3, 53): -0.5})
        linear(2, dst + 2, {R(side, 50): 1, R(0, 50): -0.5, R(4, 50): -0.5})

    # Block 3: soft temporal extrema of two chamber-profile signals.
    # High and low responses do not identify systole or diastole.
    a = attn(3, "temporal")
    phase_values = (R(0, 51), R(0, 70), R(0, 74), R(2, 53),
                    R(1, 53), R(3, 53), R(2, 50), R(1, 50))
    for h, (anchor, sign) in enumerate(((212, 1), (212, -1), (213, 1), (213, -1))):
        w[a + "qkv.bias"][H * h] = 8
        w[a + "qkv.weight"][D + H * h, anchor] = sign * 48
        values(a, h, phase_values, 228 + 8 * h)
    for pair in range(2):
        base = 228 + 16 * pair
        for j in range(8):
            mag(3, 268 + 8 * pair + j,
                {base + j: 1, base + 8 + j: -1}, sharp=55)

    # Block 4: AS uses relatively bright, low-motion central structure.
    # MR and TR retain separate chamber-appearance scores.
    linear(4, 284, {
        R(0, 51): 1.35, R(1, 51): -0.675, R(2, 51): -0.675,
        R(0, 49): 0.55, R(1, 49): -0.275, R(2, 49): -0.275,
        R(0, 74): -0.85, R(1, 74): 0.425, R(2, 74): 0.425,
        215: 0.25, 268: -0.45, 277: -0.25,
    })
    for side, dst, band, contrast in ((2, 285, 221, 223), (1, 286, 220, 222)):
        linear(4, dst, {band: 1.20, contrast: 0.65,
                        R(side, 72): 0.35, R(0, 72): -0.35})

    # Block 5: smooth signed clamp, with a TR-only offset before clamping.
    # The TR head negates the proxy, so subtraction here favors moderate_plus.
    # The offset is a small fixed fraction of image signal, not a fitted bias.
    for j, region in enumerate((0, 2, 1)):
        src, dst = 284 + j, 300 + j
        local, common = R(region, 0), R(5, 0)
        local_offset, common_offset = (0.020, 0.035) if j == 2 else (0.0, 0.0)
        mag(5, dst, {src: 1, local: 0.45 - local_offset, common: 0.15 - common_offset},
            gain=0.5, sharp=55)
        mag(5, dst, {src: 1, local: -0.45 - local_offset, common: -0.15 - common_offset},
            gain=-0.5, sharp=55)

    # Blocks 6–11 are residual identities. Keep equal row norms, zero head
    # biases, and the output order below_moderate, moderate_plus.
    for name, channel, polarity in (("as", 300, 1), ("mr", 301, -1), ("tr", 302, -1)):
        w[f"heads.{name}.weight"][:, channel] = (-polarity, polarity)

    assert len(w) == 154
    assert sum(a.size for a in w.values()) == 28_553_862
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `as`: balanced accuracy 0.546 (chance 0.500), accuracy 0.546
AUROC of your `moderate_plus` probability: 0.612 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.500                          49
moderate_plus      0.593                          59
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              27            27
moderate_plus               22            32

Output `mr`: balanced accuracy 0.550 (chance 0.500), accuracy 0.550
AUROC of your `moderate_plus` probability: 0.559 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.550                         100
moderate_plus      0.550                         100
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              55            45
moderate_plus               45            55

Output `tr`: balanced accuracy 0.480 (chance 0.500), accuracy 0.480
AUROC of your `moderate_plus` probability: 0.571 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.082                          10
moderate_plus      0.878                          88
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate               4            45
moderate_plus                6            43
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build deterministic float32 weights for the specified TimeSformer-S.

    Restore the round-1 AS, MR, and TR features: focal AS pooling and
    cross-side blending did not improve balanced accuracy in round 2.
    Keep the round-1 AS and MR readouts. For TR, test a small, fixed shift
    toward moderate_plus that scales with image signal and vanishes on
    black clips. Round 1 undercalled TR positives, but the reported metrics
    do not establish whether this shift will improve balanced accuracy.

    These are unvalidated image scores, not clinical severity probabilities.
    B-mode does not measure regurgitant flow or AS hemodynamics. The MR/TR
    side assignment assumes a conventional, non-mirrored apical four-chamber
    display. A tied score is not evidence of below_moderate.
    """
    D, H, F = 384, 64, 1536
    w: dict[str, np.ndarray] = {}

    def zero(name, *shape):
        w[name] = np.zeros(shape, dtype=np.float32)

    zero("pos_spatial", 196, D)
    zero("pos_temporal", 16, D)
    zero("patch_embed.weight", D, 256)
    zero("patch_embed.bias", D)
    for b in range(12):
        p = f"blocks.{b}."
        for kind in ("temporal", "spatial"):
            a = p + f"attn_{kind}."
            zero(a + "qkv.weight", 3 * D, D)
            zero(a + "qkv.bias", 3 * D)
            zero(a + "proj.weight", D, D)
            zero(a + "proj.bias", D)
        zero(p + "fc1.weight", F, D)
        zero(p + "fc1.bias", F)
        zero(p + "fc2.weight", D, F)
        zero(p + "fc2.bias", D)
    for name in ("as", "mr", "tr"):
        zero(f"heads.{name}.weight", 2, D)
        zero(f"heads.{name}.bias", 2)

    # Patch mean and zero-DC edge, ridge, cavity, arc, and texture filters.
    u = (np.arange(16, dtype=np.float64) - 7.5) / 8
    y, x = np.meshgrid(u, u, indexing="ij")
    r = np.hypot(x, y)
    taper = np.exp(-0.8 * r**2)
    axes = (x, y, (x + y) / np.sqrt(2), (x - y) / np.sqrt(2))
    filters = [taper * np.tanh(a / 0.23) for a in axes]
    filters += [
        taper * (np.exp(-(a / 0.19)**2) - 0.45 * np.exp(-(a / 0.51)**2))
        for a in axes
    ]
    filters += [
        taper * (np.exp(-(r / 0.31)**2) - 0.48 * np.exp(-((r - 0.64) / 0.22)**2)),
        taper * np.exp(-((r - 0.60) / 0.17)**2),
        taper * np.exp(-((y - 0.48 * x**2 + 0.21) / 0.17)**2),
    ]
    filters += [taper * np.cos(np.pi * 3.5 * a) for a in axes]
    pe = w["patch_embed.weight"]
    pe[0, :] = 1 / 256
    for j, k in enumerate(filters, 1):
        k = k - k.mean()
        pe[j, :] = (2 * k / np.abs(k).sum()).ravel()

    # Fixed coordinate channels and Gaussian log-weights for regional pooling.
    ROW, COL, ROI, TIME = 316, 330, 344, 368
    windows = (
        (0.43,  0.00, 0.17, 0.30),  # central
        (0.68, -0.38, 0.17, 0.27),  # deep screen-left
        (0.68,  0.38, 0.17, 0.27),  # deep screen-right
        (0.80,  0.00, 0.13, 0.43),  # far field
        (0.23,  0.00, 0.13, 0.24),  # near field
        (0.54,  0.00, 0.32, 0.58),  # broad reference
    )
    ps, pt = w["pos_spatial"], w["pos_temporal"]
    for i in range(14):
        for j in range(14):
            s = 14 * i + j
            ps[s, ROW + i] = ps[s, COL + j] = 1
            yy, xx = (i + 0.5) / 14, (j + 0.5 - 7) / 7
            for h, (cy, cx, sy, sx) in enumerate(windows):
                ps[s, ROI + h] = -0.5 * (((yy - cy) / sy)**2 + ((xx - cx) / sx)**2)
    pt[np.arange(16), TIME + np.arange(16)] = 1

    def attn(b, kind):
        return f"blocks.{b}.attn_{kind}."

    def values(a, h, sources, base):
        qkv, proj = w[a + "qkv.weight"], w[a + "proj.weight"]
        for j, src in enumerate(sources):
            qkv[2 * D + H * h + j, src] = 1
            proj[base + j, H * h + j] = 1

    def axis_route(a, h, lane, pos, size, shift):
        # Matching the shifted coordinate adds 14 to the scaled logit.
        qkv = w[a + "qkv.weight"]
        start = H * h + lane
        for i in range(size):
            target = min(size - 1, max(0, i + shift))
            qkv[start + target, pos + i] = 8 * 14
            qkv[D + start + i, pos + i] = 1

    used = [0] * 12

    def gelu(b, dst, terms, bias=0.0, gain=1.0, sharp=1.0):
        p = f"blocks.{b}."
        j = used[b]
        used[b] += 1
        for src, coef in terms.items():
            w[p + "fc1.weight"][j, src] = sharp * coef
        w[p + "fc1.bias"][j] = sharp * bias
        w[p + "fc2.weight"][dst, j] = gain / sharp

    def linear(b, dst, terms, gain=1.0):
        # GELU(z) - GELU(-z) = z.
        gelu(b, dst, terms, gain=gain)
        gelu(b, dst, {k: -v for k, v in terms.items()}, gain=-gain)

    def mag(b, dst, terms, gain=1.0, sharp=40.0):
        gelu(b, dst, terms, gain=gain, sharp=sharp)
        gelu(b, dst, {k: -v for k, v in terms.items()}, gain=gain, sharp=sharp)

    # Block 0: temporal mean, sampled-frame differences, and local structure.
    a = attn(0, "temporal")
    values(a, 0, range(16), 16)
    for h, lag, base in ((1, -1, 32), (2, 1, 37)):
        axis_route(a, h, 0, TIME, 16, lag)
        values(a, h, range(5), base)
    mag(0, 42, {0: 1, 16: -1})
    for j in range(1, 5):
        mag(0, 43, {j: 1, j + 16: -1}, 0.25)
        mag(0, 44, {j + 4: 1, j + 20: -1}, 0.25)
        mag(0, 48, {j: 1}, 0.25)
        mag(0, 49, {j + 4: 1}, 0.25)
        mag(0, 47, {j + 11: 1}, 0.25)
        for base in (32, 37):
            mag(0, 46, {j: 1, base + j: -1}, 0.125)
    for base in (32, 37):
        mag(0, 45, {0: 1, base: -1}, 0.5)
    gelu(0, 50, {9: -1}, bias=-0.04, sharp=65)  # dark center, bright surround
    gelu(0, 51, {0: 1}, bias=-0.25, sharp=65)  # bright tissue
    for t, g in ((0.018, 1), (0.078, -1)):
        gelu(0, 52, {0: 1}, bias=-t, gain=g / 0.060, sharp=160)
    for t, g in ((0.018, 1), (0.080, -2), (0.142, 1)):
        gelu(0, 53, {0: 1}, bias=-t, gain=g, sharp=160)  # dark but not black
    mag(0, 54, {2: 1})
    mag(0, 55, {1: 1})
    mag(0, 56, {10: 1}, 0.5)
    mag(0, 56, {11: 1}, 0.5)

    # Block 1: neighboring-patch brightness contrast and shared motion.
    a = attn(1, "spatial")
    for h, (di, dj) in enumerate(((0, -1), (0, 1), (-1, 0), (1, 0))):
        axis_route(a, h, 0, ROW, 14, di)
        axis_route(a, h, 14, COL, 14, dj)
        values(a, h, (0, 52, 42), 58 + 3 * h)
    gelu(1, 70, {0: 1, 58: -0.5, 61: -0.5}, bias=-0.035, sharp=65)
    gelu(1, 71, {0: 1, 64: -0.5, 67: -0.5}, bias=-0.035, sharp=65)
    gelu(1, 72, {0: -1, 58: 0.25, 61: 0.25, 64: 0.25, 67: 0.25},
         bias=-0.035, sharp=65)
    gelu(1, 73, {52: 0.5, 59: 0.125, 62: 0.125, 65: 0.125, 68: 0.125},
         bias=-0.60, gain=2.5, sharp=30)
    neighbors = (60, 63, 66, 69)
    linear(1, 74, {42: 0.5, **{i: 0.125 for i in neighbors}})
    mag(1, 74, {42: 1, **{i: -0.25 for i in neighbors}}, gain=-0.5)
    gelu(1, 75, {42: 1, **{i: -0.25 for i in neighbors}}, bias=-0.02, sharp=65)

    # Block 2: aggregate six regional summaries within each frame.
    stats = (0, 9, 42, 43, 44, 45, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56,
             70, 71, 72, 73, 74, 75)
    stat_index = {c: j for j, c in enumerate(stats)}

    def R(region, channel):
        return 80 + len(stats) * region + stat_index[channel]

    a = attn(2, "spatial")
    for h in range(6):
        w[a + "qkv.bias"][H * h] = 8
        w[a + "qkv.weight"][D + H * h, ROI + h] = 1
        values(a, h, stats, 80 + h * len(stats))
    linear(2, 212, {R(0, 53): 1, R(1, 53): -0.5, R(2, 53): -0.5})
    linear(2, 213, {R(3, 53): 1, R(4, 53): -1})
    linear(2, 214, {R(0, 54): 1, R(0, 55): -1})
    linear(2, 215, {R(0, 56): 1, R(1, 56): -0.5, R(2, 56): -0.5})
    linear(2, 216, {R(1, 73): 1, R(2, 73): -1})
    linear(2, 217, {R(3, 52): 1, R(4, 52): -1})
    for side, dst in ((1, 220), (2, 221)):
        linear(2, dst, {R(side, 53): 1, R(0, 53): -0.5, R(3, 53): -0.5})
        linear(2, dst + 2, {R(side, 50): 1, R(0, 50): -0.5, R(4, 50): -0.5})

    # Block 3: soft temporal extrema of two chamber-profile signals.
    # High and low responses do not identify systole or diastole.
    a = attn(3, "temporal")
    phase_values = (R(0, 51), R(0, 70), R(0, 74), R(2, 53),
                    R(1, 53), R(3, 53), R(2, 50), R(1, 50))
    for h, (anchor, sign) in enumerate(((212, 1), (212, -1), (213, 1), (213, -1))):
        w[a + "qkv.bias"][H * h] = 8
        w[a + "qkv.weight"][D + H * h, anchor] = sign * 48
        values(a, h, phase_values, 228 + 8 * h)
    for pair in range(2):
        base = 228 + 16 * pair
        for j in range(8):
            mag(3, 268 + 8 * pair + j,
                {base + j: 1, base + 8 + j: -1}, sharp=55)

    # Block 4: AS uses relatively bright, low-motion central structure.
    # MR and TR retain separate chamber-appearance scores.
    linear(4, 284, {
        R(0, 51): 1.35, R(1, 51): -0.675, R(2, 51): -0.675,
        R(0, 49): 0.55, R(1, 49): -0.275, R(2, 49): -0.275,
        R(0, 74): -0.85, R(1, 74): 0.425, R(2, 74): 0.425,
        215: 0.25, 268: -0.45, 277: -0.25,
    })
    for side, dst, band, contrast in ((2, 285, 221, 223), (1, 286, 220, 222)):
        linear(4, dst, {band: 1.20, contrast: 0.65,
                        R(side, 72): 0.35, R(0, 72): -0.35})

    # Block 5: smooth signed clamp, with a TR-only offset before clamping.
    # The TR head negates the proxy, so subtraction here favors moderate_plus.
    # The offset is a small fixed fraction of image signal, not a fitted bias.
    for j, region in enumerate((0, 2, 1)):
        src, dst = 284 + j, 300 + j
        local, common = R(region, 0), R(5, 0)
        local_offset, common_offset = (0.020, 0.035) if j == 2 else (0.0, 0.0)
        mag(5, dst, {src: 1, local: 0.45 - local_offset, common: 0.15 - common_offset},
            gain=0.5, sharp=55)
        mag(5, dst, {src: 1, local: -0.45 - local_offset, common: -0.15 - common_offset},
            gain=-0.5, sharp=55)

    # Blocks 6–11 are residual identities. Keep equal row norms, zero head
    # biases, and the output order below_moderate, moderate_plus.
    for name, channel, polarity in (("as", 300, 1), ("mr", 301, -1), ("tr", 302, -1)):
        w[f"heads.{name}.weight"][:, channel] = (-polarity, polarity)

    assert len(w) == 154
    assert sum(a.size for a in w.values()) == 28_553_862
    return w
```

</details>

## Round 4

<details><summary>Prompt</summary>

Results of round 3 (you have 2 more revision(s) after this one).

We ran the network from your last reply on 200 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `as`: balanced accuracy 0.546 (chance 0.500), accuracy 0.546
AUROC of your `moderate_plus` probability: 0.612 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.500                          49
moderate_plus      0.593                          59
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              27            27
moderate_plus               22            32

Output `mr`: balanced accuracy 0.550 (chance 0.500), accuracy 0.550
AUROC of your `moderate_plus` probability: 0.559 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.550                         100
moderate_plus      0.550                         100
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              55            45
moderate_plus               45            55

Output `tr`: balanced accuracy 0.480 (chance 0.500), accuracy 0.480
AUROC of your `moderate_plus` probability: 0.571 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.082                          10
moderate_plus      0.878                          88
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate               4            45
moderate_plus                6            43

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build deterministic float32 weights for the specified TimeSformer-S.

    Keep the AS score and restore the round-1 TR threshold: the round-3 TR
    offset increased positive calls from 37 to 88 of 98 without improving
    balanced accuracy. For MR, test one small addition to the round-1 score:
    compare far-field and mid-field dark-cavity evidence on screen right,
    using the same comparison on screen left as a reference for depth effects.

    The MR addition is a chamber-geometry hypothesis for a conventional,
    non-mirrored apical four-chamber view. It does not identify the view or
    measure regurgitant flow. These logits are unvalidated image proxies,
    not calibrated severity probabilities or a substitute for Doppler.
    """
    D, H, F = 384, 64, 1536
    w: dict[str, np.ndarray] = {}

    def zero(name, *shape):
        w[name] = np.zeros(shape, dtype=np.float32)

    zero("pos_spatial", 196, D)
    zero("pos_temporal", 16, D)
    zero("patch_embed.weight", D, 256)
    zero("patch_embed.bias", D)
    for b in range(12):
        p = f"blocks.{b}."
        for kind in ("temporal", "spatial"):
            a = p + f"attn_{kind}."
            zero(a + "qkv.weight", 3 * D, D)
            zero(a + "qkv.bias", 3 * D)
            zero(a + "proj.weight", D, D)
            zero(a + "proj.bias", D)
        zero(p + "fc1.weight", F, D)
        zero(p + "fc1.bias", F)
        zero(p + "fc2.weight", D, F)
        zero(p + "fc2.bias", D)
    for name in ("as", "mr", "tr"):
        zero(f"heads.{name}.weight", 2, D)
        zero(f"heads.{name}.bias", 2)

    # Patch mean and zero-DC edge, ridge, cavity, arc, and texture filters.
    u = (np.arange(16, dtype=np.float64) - 7.5) / 8
    y, x = np.meshgrid(u, u, indexing="ij")
    r = np.hypot(x, y)
    taper = np.exp(-0.8 * r**2)
    axes = (x, y, (x + y) / np.sqrt(2), (x - y) / np.sqrt(2))
    filters = [taper * np.tanh(a / 0.23) for a in axes]
    filters += [
        taper * (np.exp(-(a / 0.19)**2) - 0.45 * np.exp(-(a / 0.51)**2))
        for a in axes
    ]
    filters += [
        taper * (np.exp(-(r / 0.31)**2) - 0.48 * np.exp(-((r - 0.64) / 0.22)**2)),
        taper * np.exp(-((r - 0.60) / 0.17)**2),
        taper * np.exp(-((y - 0.48 * x**2 + 0.21) / 0.17)**2),
    ]
    filters += [taper * np.cos(np.pi * 3.5 * a) for a in axes]
    pe = w["patch_embed.weight"]
    pe[0, :] = 1 / 256
    for j, k in enumerate(filters, 1):
        k = k - k.mean()
        pe[j, :] = (2 * k / np.abs(k).sum()).ravel()

    ROW, COL, ROI, MR_ROI, TIME = 316, 330, 344, 350, 368
    base_windows = (
        (0.43,  0.00, 0.17, 0.30),  # central
        (0.68, -0.38, 0.17, 0.27),  # deep screen-left
        (0.68,  0.38, 0.17, 0.27),  # deep screen-right
        (0.80,  0.00, 0.13, 0.43),  # far field
        (0.23,  0.00, 0.13, 0.24),  # near field
        (0.54,  0.00, 0.32, 0.58),  # broad reference
    )
    mr_windows = (
        (0.82,  0.34, 0.12, 0.22),  # far right
        (0.55,  0.34, 0.12, 0.22),  # mid right
        (0.82, -0.34, 0.12, 0.22),  # far left
        (0.55, -0.34, 0.12, 0.22),  # mid left
    )
    ps, pt = w["pos_spatial"], w["pos_temporal"]
    for i in range(14):
        for j in range(14):
            s = 14 * i + j
            ps[s, ROW + i] = ps[s, COL + j] = 1
            yy, xx = (i + 0.5) / 14, (j + 0.5 - 7) / 7
            for base, windows in ((ROI, base_windows), (MR_ROI, mr_windows)):
                for h, (cy, cx, sy, sx) in enumerate(windows):
                    ps[s, base + h] = -0.5 * (((yy - cy) / sy)**2 + ((xx - cx) / sx)**2)
    pt[np.arange(16), TIME + np.arange(16)] = 1

    def attn(b, kind):
        return f"blocks.{b}.attn_{kind}."

    def values(a, h, sources, base):
        qkv, proj = w[a + "qkv.weight"], w[a + "proj.weight"]
        for j, src in enumerate(sources):
            qkv[2 * D + H * h + j, src] = 1
            proj[base + j, H * h + j] = 1

    def axis_route(a, h, lane, pos, size, shift):
        # Matching the shifted coordinate adds 14 to the scaled logit.
        qkv = w[a + "qkv.weight"]
        start = H * h + lane
        for i in range(size):
            target = min(size - 1, max(0, i + shift))
            qkv[start + target, pos + i] = 8 * 14
            qkv[D + start + i, pos + i] = 1

    def window_route(a, h, pos):
        # d_head=64: Q=8 makes the scaled attention logit equal to K.
        w[a + "qkv.bias"][H * h] = 8
        w[a + "qkv.weight"][D + H * h, pos] = 1

    used = [0] * 12

    def gelu(b, dst, terms, bias=0.0, gain=1.0, sharp=1.0):
        p = f"blocks.{b}."
        j = used[b]
        used[b] += 1
        for src, coef in terms.items():
            w[p + "fc1.weight"][j, src] = sharp * coef
        w[p + "fc1.bias"][j] = sharp * bias
        w[p + "fc2.weight"][dst, j] = gain / sharp

    def linear(b, dst, terms, gain=1.0):
        # GELU(z) - GELU(-z) = z.
        gelu(b, dst, terms, gain=gain)
        gelu(b, dst, {k: -v for k, v in terms.items()}, gain=-gain)

    def mag(b, dst, terms, gain=1.0, sharp=40.0):
        gelu(b, dst, terms, gain=gain, sharp=sharp)
        gelu(b, dst, {k: -v for k, v in terms.items()}, gain=gain, sharp=sharp)

    # Block 0: clip-mean features, neighbor-frame differences, and structure.
    a = attn(0, "temporal")
    values(a, 0, range(16), 16)
    for h, lag, base in ((1, -1, 32), (2, 1, 37)):
        axis_route(a, h, 0, TIME, 16, lag)
        values(a, h, range(5), base)
    mag(0, 42, {0: 1, 16: -1})
    for j in range(1, 5):
        mag(0, 43, {j: 1, j + 16: -1}, 0.25)
        mag(0, 44, {j + 4: 1, j + 20: -1}, 0.25)
        mag(0, 48, {j: 1}, 0.25)
        mag(0, 49, {j + 4: 1}, 0.25)
        mag(0, 47, {j + 11: 1}, 0.25)
        for base in (32, 37):
            mag(0, 46, {j: 1, base + j: -1}, 0.125)
    for base in (32, 37):
        mag(0, 45, {0: 1, base: -1}, 0.5)
    gelu(0, 50, {9: -1}, bias=-0.04, sharp=65)  # dark center, bright surround
    gelu(0, 51, {0: 1}, bias=-0.25, sharp=65)  # bright tissue
    for t, g in ((0.018, 1), (0.078, -1)):
        gelu(0, 52, {0: 1}, bias=-t, gain=g / 0.060, sharp=160)
    for t, g in ((0.018, 1), (0.080, -2), (0.142, 1)):
        gelu(0, 53, {0: 1}, bias=-t, gain=g, sharp=160)  # dark but not black
    mag(0, 54, {2: 1})
    mag(0, 55, {1: 1})
    mag(0, 56, {10: 1}, 0.5)
    mag(0, 56, {11: 1}, 0.5)

    # Block 1: neighboring-patch contrasts and shared motion.
    a = attn(1, "spatial")
    for h, (di, dj) in enumerate(((0, -1), (0, 1), (-1, 0), (1, 0))):
        axis_route(a, h, 0, ROW, 14, di)
        axis_route(a, h, 14, COL, 14, dj)
        values(a, h, (0, 52, 42), 58 + 3 * h)
    gelu(1, 70, {0: 1, 58: -0.5, 61: -0.5}, bias=-0.035, sharp=65)
    gelu(1, 71, {0: 1, 64: -0.5, 67: -0.5}, bias=-0.035, sharp=65)
    gelu(1, 72, {0: -1, 58: 0.25, 61: 0.25, 64: 0.25, 67: 0.25},
         bias=-0.035, sharp=65)
    gelu(1, 73, {52: 0.5, 59: 0.125, 62: 0.125, 65: 0.125, 68: 0.125},
         bias=-0.60, gain=2.5, sharp=30)
    neighbors = (60, 63, 66, 69)
    linear(1, 74, {42: 0.5, **{i: 0.125 for i in neighbors}})
    mag(1, 74, {42: 1, **{i: -0.25 for i in neighbors}}, gain=-0.5)
    gelu(1, 75, {42: 1, **{i: -0.25 for i in neighbors}}, bias=-0.02, sharp=65)

    # Block 2: six within-frame regional summaries and one local MR cue.
    stats = (0, 9, 42, 43, 44, 45, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56,
             70, 71, 72, 73, 74, 75)
    stat_index = {c: j for j, c in enumerate(stats)}

    def R(region, channel):
        return 80 + len(stats) * region + stat_index[channel]

    a = attn(2, "spatial")
    for h in range(6):
        window_route(a, h, ROI + h)
        values(a, h, stats, 80 + h * len(stats))
    linear(2, 212, {R(0, 53): 1, R(1, 53): -0.5, R(2, 53): -0.5})
    linear(2, 213, {R(3, 53): 1, R(4, 53): -1})
    linear(2, 214, {R(0, 54): 1, R(0, 55): -1})
    linear(2, 215, {R(0, 56): 1, R(1, 56): -0.5, R(2, 56): -0.5})
    linear(2, 216, {R(1, 73): 1, R(2, 73): -1})
    linear(2, 217, {R(3, 52): 1, R(4, 52): -1})
    for side, dst in ((1, 220), (2, 221)):
        linear(2, dst, {R(side, 53): 1, R(0, 53): -0.5, R(3, 53): -0.5})
        linear(2, dst + 2, {R(side, 50): 1, R(0, 50): -0.5, R(4, 50): -0.5})

    # Prefer dark nonblack patches whose brightness is relatively stable.
    # This discounts a moving tissue boundary passing briefly through the band.
    gelu(2, 224, {53: 1, 42: -0.25}, sharp=100)

    # Block 3: soft temporal extrema; these are not cardiac phase labels.
    a = attn(3, "temporal")
    phase_values = (R(0, 51), R(0, 70), R(0, 74), R(2, 53),
                    R(1, 53), R(3, 53), R(2, 50), R(1, 50))
    for h, (anchor, sign) in enumerate(((212, 1), (212, -1), (213, 1), (213, -1))):
        w[a + "qkv.bias"][H * h] = 8
        w[a + "qkv.weight"][D + H * h, anchor] = sign * 48
        values(a, h, phase_values, 228 + 8 * h)
    for pair in range(2):
        base = 228 + 16 * pair
        for j in range(8):
            mag(3, 268 + 8 * pair + j,
                {base + j: 1, base + 8 + j: -1}, sharp=55)

    # Block 4: preserve AS and TR, and supplement the MR chamber proxy.
    a = attn(4, "spatial")
    for h in range(4):
        window_route(a, h, MR_ROI + h)
        values(a, h, (224,), 288 + h)

    linear(4, 284, {
        R(0, 51): 1.35, R(1, 51): -0.675, R(2, 51): -0.675,
        R(0, 49): 0.55, R(1, 49): -0.275, R(2, 49): -0.275,
        R(0, 74): -0.85, R(1, 74): 0.425, R(2, 74): 0.425,
        215: 0.25, 268: -0.45, 277: -0.25,
    })
    for side, dst, band, contrast in ((2, 285, 221, 223), (1, 286, 220, 222)):
        terms = {band: 1.20, contrast: 0.65, R(side, 72): 0.35, R(0, 72): -0.35}
        if side == 2:
            # The MR head negates this raw score. A larger far-minus-mid
            # contrast on the right therefore raises the moderate_plus logit.
            terms.update({288: -0.16, 289: 0.16, 290: 0.16, 291: -0.16})
        linear(4, dst, terms)

    # Block 5: smooth signed clamp; no decision offset for any head.
    # Black clips produce ties, not reliable negatives.
    for j, region in enumerate((0, 2, 1)):
        src, dst = 284 + j, 300 + j
        local, common = R(region, 0), R(5, 0)
        mag(5, dst, {src: 1, local: 0.45, common: 0.15}, gain=0.5, sharp=55)
        mag(5, dst, {src: 1, local: -0.45, common: -0.15}, gain=-0.5, sharp=55)

    # Blocks 6–11 are residual identities. Rows are equal in norm, ordered
    # below_moderate then moderate_plus, and have zero biases.
    for name, channel, polarity in (("as", 300, 1), ("mr", 301, -1), ("tr", 302, -1)):
        w[f"heads.{name}.weight"][:, channel] = (-polarity, polarity)

    assert len(w) == 154
    assert sum(a.size for a in w.values()) == 28_553_862
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `as`: balanced accuracy 0.546 (chance 0.500), accuracy 0.546
AUROC of your `moderate_plus` probability: 0.612 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.500                          49
moderate_plus      0.593                          59
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              27            27
moderate_plus               22            32

Output `mr`: balanced accuracy 0.550 (chance 0.500), accuracy 0.550
AUROC of your `moderate_plus` probability: 0.561 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.550                         100
moderate_plus      0.550                         100
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              55            45
moderate_plus               45            55

Output `tr`: balanced accuracy 0.571 (chance 0.500), accuracy 0.571
AUROC of your `moderate_plus` probability: 0.569 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.694                          61
moderate_plus      0.449                          37
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              34            15
moderate_plus               27            22
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build deterministic float32 weights for the specified TimeSformer-S.

    Keep the AS score and restore the round-1 TR threshold: the round-3 TR
    offset increased positive calls from 37 to 88 of 98 without improving
    balanced accuracy. For MR, test one small addition to the round-1 score:
    compare far-field and mid-field dark-cavity evidence on screen right,
    using the same comparison on screen left as a reference for depth effects.

    The MR addition is a chamber-geometry hypothesis for a conventional,
    non-mirrored apical four-chamber view. It does not identify the view or
    measure regurgitant flow. These logits are unvalidated image proxies,
    not calibrated severity probabilities or a substitute for Doppler.
    """
    D, H, F = 384, 64, 1536
    w: dict[str, np.ndarray] = {}

    def zero(name, *shape):
        w[name] = np.zeros(shape, dtype=np.float32)

    zero("pos_spatial", 196, D)
    zero("pos_temporal", 16, D)
    zero("patch_embed.weight", D, 256)
    zero("patch_embed.bias", D)
    for b in range(12):
        p = f"blocks.{b}."
        for kind in ("temporal", "spatial"):
            a = p + f"attn_{kind}."
            zero(a + "qkv.weight", 3 * D, D)
            zero(a + "qkv.bias", 3 * D)
            zero(a + "proj.weight", D, D)
            zero(a + "proj.bias", D)
        zero(p + "fc1.weight", F, D)
        zero(p + "fc1.bias", F)
        zero(p + "fc2.weight", D, F)
        zero(p + "fc2.bias", D)
    for name in ("as", "mr", "tr"):
        zero(f"heads.{name}.weight", 2, D)
        zero(f"heads.{name}.bias", 2)

    # Patch mean and zero-DC edge, ridge, cavity, arc, and texture filters.
    u = (np.arange(16, dtype=np.float64) - 7.5) / 8
    y, x = np.meshgrid(u, u, indexing="ij")
    r = np.hypot(x, y)
    taper = np.exp(-0.8 * r**2)
    axes = (x, y, (x + y) / np.sqrt(2), (x - y) / np.sqrt(2))
    filters = [taper * np.tanh(a / 0.23) for a in axes]
    filters += [
        taper * (np.exp(-(a / 0.19)**2) - 0.45 * np.exp(-(a / 0.51)**2))
        for a in axes
    ]
    filters += [
        taper * (np.exp(-(r / 0.31)**2) - 0.48 * np.exp(-((r - 0.64) / 0.22)**2)),
        taper * np.exp(-((r - 0.60) / 0.17)**2),
        taper * np.exp(-((y - 0.48 * x**2 + 0.21) / 0.17)**2),
    ]
    filters += [taper * np.cos(np.pi * 3.5 * a) for a in axes]
    pe = w["patch_embed.weight"]
    pe[0, :] = 1 / 256
    for j, k in enumerate(filters, 1):
        k = k - k.mean()
        pe[j, :] = (2 * k / np.abs(k).sum()).ravel()

    ROW, COL, ROI, MR_ROI, TIME = 316, 330, 344, 350, 368
    base_windows = (
        (0.43,  0.00, 0.17, 0.30),  # central
        (0.68, -0.38, 0.17, 0.27),  # deep screen-left
        (0.68,  0.38, 0.17, 0.27),  # deep screen-right
        (0.80,  0.00, 0.13, 0.43),  # far field
        (0.23,  0.00, 0.13, 0.24),  # near field
        (0.54,  0.00, 0.32, 0.58),  # broad reference
    )
    mr_windows = (
        (0.82,  0.34, 0.12, 0.22),  # far right
        (0.55,  0.34, 0.12, 0.22),  # mid right
        (0.82, -0.34, 0.12, 0.22),  # far left
        (0.55, -0.34, 0.12, 0.22),  # mid left
    )
    ps, pt = w["pos_spatial"], w["pos_temporal"]
    for i in range(14):
        for j in range(14):
            s = 14 * i + j
            ps[s, ROW + i] = ps[s, COL + j] = 1
            yy, xx = (i + 0.5) / 14, (j + 0.5 - 7) / 7
            for base, windows in ((ROI, base_windows), (MR_ROI, mr_windows)):
                for h, (cy, cx, sy, sx) in enumerate(windows):
                    ps[s, base + h] = -0.5 * (((yy - cy) / sy)**2 + ((xx - cx) / sx)**2)
    pt[np.arange(16), TIME + np.arange(16)] = 1

    def attn(b, kind):
        return f"blocks.{b}.attn_{kind}."

    def values(a, h, sources, base):
        qkv, proj = w[a + "qkv.weight"], w[a + "proj.weight"]
        for j, src in enumerate(sources):
            qkv[2 * D + H * h + j, src] = 1
            proj[base + j, H * h + j] = 1

    def axis_route(a, h, lane, pos, size, shift):
        # Matching the shifted coordinate adds 14 to the scaled logit.
        qkv = w[a + "qkv.weight"]
        start = H * h + lane
        for i in range(size):
            target = min(size - 1, max(0, i + shift))
            qkv[start + target, pos + i] = 8 * 14
            qkv[D + start + i, pos + i] = 1

    def window_route(a, h, pos):
        # d_head=64: Q=8 makes the scaled attention logit equal to K.
        w[a + "qkv.bias"][H * h] = 8
        w[a + "qkv.weight"][D + H * h, pos] = 1

    used = [0] * 12

    def gelu(b, dst, terms, bias=0.0, gain=1.0, sharp=1.0):
        p = f"blocks.{b}."
        j = used[b]
        used[b] += 1
        for src, coef in terms.items():
            w[p + "fc1.weight"][j, src] = sharp * coef
        w[p + "fc1.bias"][j] = sharp * bias
        w[p + "fc2.weight"][dst, j] = gain / sharp

    def linear(b, dst, terms, gain=1.0):
        # GELU(z) - GELU(-z) = z.
        gelu(b, dst, terms, gain=gain)
        gelu(b, dst, {k: -v for k, v in terms.items()}, gain=-gain)

    def mag(b, dst, terms, gain=1.0, sharp=40.0):
        gelu(b, dst, terms, gain=gain, sharp=sharp)
        gelu(b, dst, {k: -v for k, v in terms.items()}, gain=gain, sharp=sharp)

    # Block 0: clip-mean features, neighbor-frame differences, and structure.
    a = attn(0, "temporal")
    values(a, 0, range(16), 16)
    for h, lag, base in ((1, -1, 32), (2, 1, 37)):
        axis_route(a, h, 0, TIME, 16, lag)
        values(a, h, range(5), base)
    mag(0, 42, {0: 1, 16: -1})
    for j in range(1, 5):
        mag(0, 43, {j: 1, j + 16: -1}, 0.25)
        mag(0, 44, {j + 4: 1, j + 20: -1}, 0.25)
        mag(0, 48, {j: 1}, 0.25)
        mag(0, 49, {j + 4: 1}, 0.25)
        mag(0, 47, {j + 11: 1}, 0.25)
        for base in (32, 37):
            mag(0, 46, {j: 1, base + j: -1}, 0.125)
    for base in (32, 37):
        mag(0, 45, {0: 1, base: -1}, 0.5)
    gelu(0, 50, {9: -1}, bias=-0.04, sharp=65)  # dark center, bright surround
    gelu(0, 51, {0: 1}, bias=-0.25, sharp=65)  # bright tissue
    for t, g in ((0.018, 1), (0.078, -1)):
        gelu(0, 52, {0: 1}, bias=-t, gain=g / 0.060, sharp=160)
    for t, g in ((0.018, 1), (0.080, -2), (0.142, 1)):
        gelu(0, 53, {0: 1}, bias=-t, gain=g, sharp=160)  # dark but not black
    mag(0, 54, {2: 1})
    mag(0, 55, {1: 1})
    mag(0, 56, {10: 1}, 0.5)
    mag(0, 56, {11: 1}, 0.5)

    # Block 1: neighboring-patch contrasts and shared motion.
    a = attn(1, "spatial")
    for h, (di, dj) in enumerate(((0, -1), (0, 1), (-1, 0), (1, 0))):
        axis_route(a, h, 0, ROW, 14, di)
        axis_route(a, h, 14, COL, 14, dj)
        values(a, h, (0, 52, 42), 58 + 3 * h)
    gelu(1, 70, {0: 1, 58: -0.5, 61: -0.5}, bias=-0.035, sharp=65)
    gelu(1, 71, {0: 1, 64: -0.5, 67: -0.5}, bias=-0.035, sharp=65)
    gelu(1, 72, {0: -1, 58: 0.25, 61: 0.25, 64: 0.25, 67: 0.25},
         bias=-0.035, sharp=65)
    gelu(1, 73, {52: 0.5, 59: 0.125, 62: 0.125, 65: 0.125, 68: 0.125},
         bias=-0.60, gain=2.5, sharp=30)
    neighbors = (60, 63, 66, 69)
    linear(1, 74, {42: 0.5, **{i: 0.125 for i in neighbors}})
    mag(1, 74, {42: 1, **{i: -0.25 for i in neighbors}}, gain=-0.5)
    gelu(1, 75, {42: 1, **{i: -0.25 for i in neighbors}}, bias=-0.02, sharp=65)

    # Block 2: six within-frame regional summaries and one local MR cue.
    stats = (0, 9, 42, 43, 44, 45, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56,
             70, 71, 72, 73, 74, 75)
    stat_index = {c: j for j, c in enumerate(stats)}

    def R(region, channel):
        return 80 + len(stats) * region + stat_index[channel]

    a = attn(2, "spatial")
    for h in range(6):
        window_route(a, h, ROI + h)
        values(a, h, stats, 80 + h * len(stats))
    linear(2, 212, {R(0, 53): 1, R(1, 53): -0.5, R(2, 53): -0.5})
    linear(2, 213, {R(3, 53): 1, R(4, 53): -1})
    linear(2, 214, {R(0, 54): 1, R(0, 55): -1})
    linear(2, 215, {R(0, 56): 1, R(1, 56): -0.5, R(2, 56): -0.5})
    linear(2, 216, {R(1, 73): 1, R(2, 73): -1})
    linear(2, 217, {R(3, 52): 1, R(4, 52): -1})
    for side, dst in ((1, 220), (2, 221)):
        linear(2, dst, {R(side, 53): 1, R(0, 53): -0.5, R(3, 53): -0.5})
        linear(2, dst + 2, {R(side, 50): 1, R(0, 50): -0.5, R(4, 50): -0.5})

    # Prefer dark nonblack patches whose brightness is relatively stable.
    # This discounts a moving tissue boundary passing briefly through the band.
    gelu(2, 224, {53: 1, 42: -0.25}, sharp=100)

    # Block 3: soft temporal extrema; these are not cardiac phase labels.
    a = attn(3, "temporal")
    phase_values = (R(0, 51), R(0, 70), R(0, 74), R(2, 53),
                    R(1, 53), R(3, 53), R(2, 50), R(1, 50))
    for h, (anchor, sign) in enumerate(((212, 1), (212, -1), (213, 1), (213, -1))):
        w[a + "qkv.bias"][H * h] = 8
        w[a + "qkv.weight"][D + H * h, anchor] = sign * 48
        values(a, h, phase_values, 228 + 8 * h)
    for pair in range(2):
        base = 228 + 16 * pair
        for j in range(8):
            mag(3, 268 + 8 * pair + j,
                {base + j: 1, base + 8 + j: -1}, sharp=55)

    # Block 4: preserve AS and TR, and supplement the MR chamber proxy.
    a = attn(4, "spatial")
    for h in range(4):
        window_route(a, h, MR_ROI + h)
        values(a, h, (224,), 288 + h)

    linear(4, 284, {
        R(0, 51): 1.35, R(1, 51): -0.675, R(2, 51): -0.675,
        R(0, 49): 0.55, R(1, 49): -0.275, R(2, 49): -0.275,
        R(0, 74): -0.85, R(1, 74): 0.425, R(2, 74): 0.425,
        215: 0.25, 268: -0.45, 277: -0.25,
    })
    for side, dst, band, contrast in ((2, 285, 221, 223), (1, 286, 220, 222)):
        terms = {band: 1.20, contrast: 0.65, R(side, 72): 0.35, R(0, 72): -0.35}
        if side == 2:
            # The MR head negates this raw score. A larger far-minus-mid
            # contrast on the right therefore raises the moderate_plus logit.
            terms.update({288: -0.16, 289: 0.16, 290: 0.16, 291: -0.16})
        linear(4, dst, terms)

    # Block 5: smooth signed clamp; no decision offset for any head.
    # Black clips produce ties, not reliable negatives.
    for j, region in enumerate((0, 2, 1)):
        src, dst = 284 + j, 300 + j
        local, common = R(region, 0), R(5, 0)
        mag(5, dst, {src: 1, local: 0.45, common: 0.15}, gain=0.5, sharp=55)
        mag(5, dst, {src: 1, local: -0.45, common: -0.15}, gain=-0.5, sharp=55)

    # Blocks 6–11 are residual identities. Rows are equal in norm, ordered
    # below_moderate then moderate_plus, and have zero biases.
    for name, channel, polarity in (("as", 300, 1), ("mr", 301, -1), ("tr", 302, -1)):
        w[f"heads.{name}.weight"][:, channel] = (-polarity, polarity)

    assert len(w) == 154
    assert sum(a.size for a in w.values()) == 28_553_862
    return w
```

</details>

## Round 5

<details><summary>Prompt</summary>

Results of round 4 (you have 1 more revision(s) after this one).

We ran the network from your last reply on 200 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `as`: balanced accuracy 0.546 (chance 0.500), accuracy 0.546
AUROC of your `moderate_plus` probability: 0.612 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.500                          49
moderate_plus      0.593                          59
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              27            27
moderate_plus               22            32

Output `mr`: balanced accuracy 0.550 (chance 0.500), accuracy 0.550
AUROC of your `moderate_plus` probability: 0.561 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.550                         100
moderate_plus      0.550                         100
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              55            45
moderate_plus               45            55

Output `tr`: balanced accuracy 0.571 (chance 0.500), accuracy 0.571
AUROC of your `moderate_plus` probability: 0.569 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.694                          61
moderate_plus      0.449                          37
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              34            15
moderate_plus               27            22

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build deterministic float32 weights for the specified TimeSformer-S.

    Preserve the round-4 MR and TR scores and all three decision thresholds.
    For AS, add a relative-motion cue: compare how much oriented bright
    structures change in the central window versus the flanking windows.
    Unlike the round-2 focal branch, this uses fixed spatial pooling and
    does not select the brightest patch.

    These are unvalidated B-mode image proxies, not calibrated severity
    probabilities or a substitute for Doppler. In particular, B-mode does
    not measure MR/TR flow or AS hemodynamics. The MR/TR side cues assume
    a conventional, non-mirrored apical four-chamber display.
    """
    D, H, F = 384, 64, 1536
    w: dict[str, np.ndarray] = {}

    def zero(name, *shape):
        w[name] = np.zeros(shape, dtype=np.float32)

    zero("pos_spatial", 196, D)
    zero("pos_temporal", 16, D)
    zero("patch_embed.weight", D, 256)
    zero("patch_embed.bias", D)
    for b in range(12):
        prefix = f"blocks.{b}."
        for kind in ("temporal", "spatial"):
            a = prefix + f"attn_{kind}."
            zero(a + "qkv.weight", 3 * D, D)
            zero(a + "qkv.bias", 3 * D)
            zero(a + "proj.weight", D, D)
            zero(a + "proj.bias", D)
        zero(prefix + "fc1.weight", F, D)
        zero(prefix + "fc1.bias", F)
        zero(prefix + "fc2.weight", D, F)
        zero(prefix + "fc2.bias", D)
    for name in ("as", "mr", "tr"):
        zero(f"heads.{name}.weight", 2, D)
        zero(f"heads.{name}.bias", 2)

    # Patch mean plus zero-DC edge, ridge, cavity, arc, and texture filters.
    u = (np.arange(16, dtype=np.float64) - 7.5) / 8
    y, x = np.meshgrid(u, u, indexing="ij")
    r = np.hypot(x, y)
    taper = np.exp(-0.8 * r**2)
    axes = (x, y, (x + y) / np.sqrt(2), (x - y) / np.sqrt(2))
    filters = [taper * np.tanh(a / 0.23) for a in axes]
    filters += [
        taper * (np.exp(-(a / 0.19)**2) - 0.45 * np.exp(-(a / 0.51)**2))
        for a in axes
    ]
    filters += [
        taper * (np.exp(-(r / 0.31)**2) - 0.48 * np.exp(-((r - 0.64) / 0.22)**2)),
        taper * np.exp(-((r - 0.60) / 0.17)**2),
        taper * np.exp(-((y - 0.48 * x**2 + 0.21) / 0.17)**2),
    ]
    filters += [taper * np.cos(np.pi * 3.5 * a) for a in axes]
    pe = w["patch_embed.weight"]
    pe[0, :] = 1 / 256
    for j, k in enumerate(filters, 1):
        k = k - k.mean()
        pe[j, :] = (2 * k / np.abs(k).sum()).ravel()

    ROW, COL, ROI, MR_ROI, FLANK, TIME = 316, 330, 344, 350, 354, 368
    base_windows = (
        (0.43,  0.00, 0.17, 0.30),  # central
        (0.68, -0.38, 0.17, 0.27),  # deep screen-left
        (0.68,  0.38, 0.17, 0.27),  # deep screen-right
        (0.80,  0.00, 0.13, 0.43),  # far field
        (0.23,  0.00, 0.13, 0.24),  # near field
        (0.54,  0.00, 0.32, 0.58),  # broad reference
    )
    mr_windows = (
        (0.82,  0.34, 0.12, 0.22),  # far right
        (0.55,  0.34, 0.12, 0.22),  # mid right
        (0.82, -0.34, 0.12, 0.22),  # far left
        (0.55, -0.34, 0.12, 0.22),  # mid left
    )
    ps, pt = w["pos_spatial"], w["pos_temporal"]
    for i in range(14):
        for j in range(14):
            s = 14 * i + j
            ps[s, ROW + i] = ps[s, COL + j] = 1
            yy, xx = (i + 0.5) / 14, (j + 0.5 - 7) / 7
            for base, windows in ((ROI, base_windows), (MR_ROI, mr_windows)):
                for h, (cy, cx, sy, sx) in enumerate(windows):
                    ps[s, base + h] = -0.5 * (((yy - cy) / sy)**2 + ((xx - cx) / sx)**2)
            # The two mirrored windows have equal mass on this grid.
            # Softmax of their log-sum therefore pools their equal mixture.
            ps[s, FLANK] = np.logaddexp(ps[s, ROI + 1], ps[s, ROI + 2])
    pt[np.arange(16), TIME + np.arange(16)] = 1

    def attn(b, kind):
        return f"blocks.{b}.attn_{kind}."

    def values(a, h, sources, base):
        qkv, proj = w[a + "qkv.weight"], w[a + "proj.weight"]
        for j, src in enumerate(sources):
            qkv[2 * D + H * h + j, src] = 1
            proj[base + j, H * h + j] = 1

    def axis_route(a, h, lane, pos, size, shift):
        # A shifted coordinate match adds 14 to the scaled attention logit.
        qkv = w[a + "qkv.weight"]
        start = H * h + lane
        for i in range(size):
            target = min(size - 1, max(0, i + shift))
            qkv[start + target, pos + i] = 8 * 14
            qkv[D + start + i, pos + i] = 1

    def window_route(a, h, pos):
        # d_head=64: Q=8 cancels the 1/8 attention scaling.
        w[a + "qkv.bias"][H * h] = 8
        w[a + "qkv.weight"][D + H * h, pos] = 1

    used = [0] * 12

    def gelu(b, dst, terms, bias=0.0, gain=1.0, sharp=1.0):
        p = f"blocks.{b}."
        j = used[b]
        used[b] += 1
        for src, coef in terms.items():
            w[p + "fc1.weight"][j, src] = sharp * coef
        w[p + "fc1.bias"][j] = sharp * bias
        w[p + "fc2.weight"][dst, j] = gain / sharp

    def linear(b, dst, terms, gain=1.0):
        # GELU(z) - GELU(-z) = z.
        gelu(b, dst, terms, gain=gain)
        gelu(b, dst, {k: -v for k, v in terms.items()}, gain=-gain)

    def mag(b, dst, terms, gain=1.0, sharp=40.0):
        gelu(b, dst, terms, gain=gain, sharp=sharp)
        gelu(b, dst, {k: -v for k, v in terms.items()}, gain=gain, sharp=sharp)

    # Block 0: per-patch temporal means, motion, and local structure.
    a = attn(0, "temporal")
    values(a, 0, range(16), 16)
    for h, lag, base in ((1, -1, 32), (2, 1, 37)):
        axis_route(a, h, 0, TIME, 16, lag)
        values(a, h, range(5), base)
    mag(0, 42, {0: 1, 16: -1})
    for j in range(1, 5):
        mag(0, 43, {j: 1, j + 16: -1}, 0.25)
        mag(0, 44, {j + 4: 1, j + 20: -1}, 0.25)
        mag(0, 48, {j: 1}, 0.25)
        mag(0, 49, {j + 4: 1}, 0.25)
        mag(0, 47, {j + 11: 1}, 0.25)
        for base in (32, 37):
            mag(0, 46, {j: 1, base + j: -1}, 0.125)
    for base in (32, 37):
        mag(0, 45, {0: 1, base: -1}, 0.5)
    gelu(0, 50, {9: -1}, bias=-0.04, sharp=65)  # dark center, bright surround
    gelu(0, 51, {0: 1}, bias=-0.25, sharp=65)  # bright tissue
    for t, g in ((0.018, 1), (0.078, -1)):
        gelu(0, 52, {0: 1}, bias=-t, gain=g / 0.060, sharp=160)
    for t, g in ((0.018, 1), (0.080, -2), (0.142, 1)):
        gelu(0, 53, {0: 1}, bias=-t, gain=g, sharp=160)  # dark, not black
    mag(0, 54, {2: 1})
    mag(0, 55, {1: 1})
    mag(0, 56, {10: 1}, 0.5)
    mag(0, 56, {11: 1}, 0.5)

    # Block 1: neighbor contrasts and motion shared across nearby patches.
    a = attn(1, "spatial")
    for h, (di, dj) in enumerate(((0, -1), (0, 1), (-1, 0), (1, 0))):
        axis_route(a, h, 0, ROW, 14, di)
        axis_route(a, h, 14, COL, 14, dj)
        values(a, h, (0, 52, 42), 58 + 3 * h)
    gelu(1, 70, {0: 1, 58: -0.5, 61: -0.5}, bias=-0.035, sharp=65)
    gelu(1, 71, {0: 1, 64: -0.5, 67: -0.5}, bias=-0.035, sharp=65)
    gelu(1, 72, {0: -1, 58: 0.25, 61: 0.25, 64: 0.25, 67: 0.25},
         bias=-0.035, sharp=65)
    gelu(1, 73, {52: 0.5, 59: 0.125, 62: 0.125, 65: 0.125, 68: 0.125},
         bias=-0.60, gain=2.5, sharp=30)
    neighbors = (60, 63, 66, 69)
    linear(1, 74, {42: 0.5, **{i: 0.125 for i in neighbors}})
    mag(1, 74, {42: 1, **{i: -0.25 for i in neighbors}}, gain=-0.5)
    gelu(1, 75, {42: 1, **{i: -0.25 for i in neighbors}}, bias=-0.02, sharp=65)

    # Block 2: six regional summaries and local gates for MR and AS.
    stats = (0, 9, 42, 43, 44, 45, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56,
             70, 71, 72, 73, 74, 75)
    stat_index = {c: j for j, c in enumerate(stats)}

    def R(region, channel):
        return 80 + len(stats) * region + stat_index[channel]

    a = attn(2, "spatial")
    for h in range(6):
        window_route(a, h, ROI + h)
        values(a, h, stats, 80 + h * len(stats))
    linear(2, 212, {R(0, 53): 1, R(1, 53): -0.5, R(2, 53): -0.5})
    linear(2, 213, {R(3, 53): 1, R(4, 53): -1})
    linear(2, 214, {R(0, 54): 1, R(0, 55): -1})
    linear(2, 215, {R(0, 56): 1, R(1, 56): -0.5, R(2, 56): -0.5})
    linear(2, 216, {R(1, 73): 1, R(2, 73): -1})
    linear(2, 217, {R(3, 52): 1, R(4, 52): -1})
    for side, dst in ((1, 220), (2, 221)):
        linear(2, dst, {R(side, 53): 1, R(0, 53): -0.5, R(3, 53): -0.5})
        linear(2, dst + 2, {R(side, 50): 1, R(0, 50): -0.5, R(4, 50): -0.5})
    gelu(2, 224, {53: 1, 42: -0.25}, sharp=100)
    # Clip-mean brightness caps how much ridge variation counts as tissue motion.
    gelu(2, 226, {16: 1}, bias=-0.16, gain=0.45, sharp=100)

    # Block 3: relative temporal extrema, not labeled cardiac phases.
    a = attn(3, "temporal")
    phase_values = (R(0, 51), R(0, 70), R(0, 74), R(2, 53),
                    R(1, 53), R(3, 53), R(2, 50), R(1, 50))
    for h, (anchor, sign) in enumerate(((212, 1), (212, -1), (213, 1), (213, -1))):
        w[a + "qkv.bias"][H * h] = 8
        w[a + "qkv.weight"][D + H * h, anchor] = sign * 48
        values(a, h, phase_values, 228 + 8 * h)
    for pair in range(2):
        base = 228 + 16 * pair
        for j in range(8):
            mag(3, 268 + 8 * pair + j, {base + j: 1, base + 8 + j: -1}, sharp=55)
    # Smooth min(motion, brightness cap) for nonnegative inputs.
    mag(3, 227, {44: 1, 226: 1}, gain=0.5, sharp=100)
    mag(3, 227, {44: 1, 226: -1}, gain=-0.5, sharp=100)

    # Block 4: dedicated spatial pools for MR depth and AS relative motion.
    a = attn(4, "spatial")
    for h in range(4):
        window_route(a, h, MR_ROI + h)
        values(a, h, (224,), 288 + h)
    for h, pos in ((4, ROI), (5, FLANK)):
        window_route(a, h, pos)
        values(a, h, (227,), 288 + h)

    linear(4, 284, {
        R(0, 51): 1.35, R(1, 51): -0.675, R(2, 51): -0.675,
        R(0, 49): 0.55, R(1, 49): -0.275, R(2, 49): -0.275,
        R(0, 74): -0.85, R(1, 74): 0.425, R(2, 74): 0.425,
        215: 0.25, 268: -0.45, 277: -0.25,
        # Less central ridge variation relative to flanks raises the AS score.
        292: -0.65, 293: 0.65,
    })
    for side, dst, band, contrast in ((2, 285, 221, 223), (1, 286, 220, 222)):
        terms = {band: 1.20, contrast: 0.65, R(side, 72): 0.35, R(0, 72): -0.35}
        if side == 2:
            # The MR head negates the raw score: more far-minus-mid dark
            # cavity evidence on screen right raises the moderate_plus logit.
            terms.update({288: -0.16, 289: 0.16, 290: 0.16, 291: -0.16})
        linear(4, dst, terms)

    # Block 5: smooth signed clamp with no decision offset.
    for j, region in enumerate((0, 2, 1)):
        src, dst = 284 + j, 300 + j
        local, common = R(region, 0), R(5, 0)
        mag(5, dst, {src: 1, local: 0.45, common: 0.15}, gain=0.5, sharp=55)
        mag(5, dst, {src: 1, local: -0.45, common: -0.15}, gain=-0.5, sharp=55)

    # Blocks 6–11 are residual identities. Head rows have equal norms and
    # zero biases. Index order is below_moderate, moderate_plus.
    for name, channel, polarity in (("as", 300, 1), ("mr", 301, -1), ("tr", 302, -1)):
        w[f"heads.{name}.weight"][:, channel] = (-polarity, polarity)

    assert len(w) == 154
    assert sum(a.size for a in w.values()) == 28_553_862
    return w
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `as`: balanced accuracy 0.546 (chance 0.500), accuracy 0.546
AUROC of your `moderate_plus` probability: 0.608 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.519                          51
moderate_plus      0.574                          57
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              28            26
moderate_plus               23            31

Output `mr`: balanced accuracy 0.550 (chance 0.500), accuracy 0.550
AUROC of your `moderate_plus` probability: 0.561 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.550                         100
moderate_plus      0.550                         100
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              55            45
moderate_plus               45            55

Output `tr`: balanced accuracy 0.571 (chance 0.500), accuracy 0.571
AUROC of your `moderate_plus` probability: 0.569 (0.5 means it does not rank clips)
class             recall    clips you assigned to it
below_moderate     0.694                          61
moderate_plus      0.449                          37
Confusion matrix (rows: true class, columns: your prediction):
                  below_modera  moderate_plu
below_moderate              34            15
moderate_plus               27            22
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import numpy as np


def build_weights() -> dict[str, np.ndarray]:
    """Build deterministic float32 weights for the specified TimeSformer-S.

    Preserve the round-4 MR and TR scores and all three decision thresholds.
    For AS, add a relative-motion cue: compare how much oriented bright
    structures change in the central window versus the flanking windows.
    Unlike the round-2 focal branch, this uses fixed spatial pooling and
    does not select the brightest patch.

    These are unvalidated B-mode image proxies, not calibrated severity
    probabilities or a substitute for Doppler. In particular, B-mode does
    not measure MR/TR flow or AS hemodynamics. The MR/TR side cues assume
    a conventional, non-mirrored apical four-chamber display.
    """
    D, H, F = 384, 64, 1536
    w: dict[str, np.ndarray] = {}

    def zero(name, *shape):
        w[name] = np.zeros(shape, dtype=np.float32)

    zero("pos_spatial", 196, D)
    zero("pos_temporal", 16, D)
    zero("patch_embed.weight", D, 256)
    zero("patch_embed.bias", D)
    for b in range(12):
        prefix = f"blocks.{b}."
        for kind in ("temporal", "spatial"):
            a = prefix + f"attn_{kind}."
            zero(a + "qkv.weight", 3 * D, D)
            zero(a + "qkv.bias", 3 * D)
            zero(a + "proj.weight", D, D)
            zero(a + "proj.bias", D)
        zero(prefix + "fc1.weight", F, D)
        zero(prefix + "fc1.bias", F)
        zero(prefix + "fc2.weight", D, F)
        zero(prefix + "fc2.bias", D)
    for name in ("as", "mr", "tr"):
        zero(f"heads.{name}.weight", 2, D)
        zero(f"heads.{name}.bias", 2)

    # Patch mean plus zero-DC edge, ridge, cavity, arc, and texture filters.
    u = (np.arange(16, dtype=np.float64) - 7.5) / 8
    y, x = np.meshgrid(u, u, indexing="ij")
    r = np.hypot(x, y)
    taper = np.exp(-0.8 * r**2)
    axes = (x, y, (x + y) / np.sqrt(2), (x - y) / np.sqrt(2))
    filters = [taper * np.tanh(a / 0.23) for a in axes]
    filters += [
        taper * (np.exp(-(a / 0.19)**2) - 0.45 * np.exp(-(a / 0.51)**2))
        for a in axes
    ]
    filters += [
        taper * (np.exp(-(r / 0.31)**2) - 0.48 * np.exp(-((r - 0.64) / 0.22)**2)),
        taper * np.exp(-((r - 0.60) / 0.17)**2),
        taper * np.exp(-((y - 0.48 * x**2 + 0.21) / 0.17)**2),
    ]
    filters += [taper * np.cos(np.pi * 3.5 * a) for a in axes]
    pe = w["patch_embed.weight"]
    pe[0, :] = 1 / 256
    for j, k in enumerate(filters, 1):
        k = k - k.mean()
        pe[j, :] = (2 * k / np.abs(k).sum()).ravel()

    ROW, COL, ROI, MR_ROI, FLANK, TIME = 316, 330, 344, 350, 354, 368
    base_windows = (
        (0.43,  0.00, 0.17, 0.30),  # central
        (0.68, -0.38, 0.17, 0.27),  # deep screen-left
        (0.68,  0.38, 0.17, 0.27),  # deep screen-right
        (0.80,  0.00, 0.13, 0.43),  # far field
        (0.23,  0.00, 0.13, 0.24),  # near field
        (0.54,  0.00, 0.32, 0.58),  # broad reference
    )
    mr_windows = (
        (0.82,  0.34, 0.12, 0.22),  # far right
        (0.55,  0.34, 0.12, 0.22),  # mid right
        (0.82, -0.34, 0.12, 0.22),  # far left
        (0.55, -0.34, 0.12, 0.22),  # mid left
    )
    ps, pt = w["pos_spatial"], w["pos_temporal"]
    for i in range(14):
        for j in range(14):
            s = 14 * i + j
            ps[s, ROW + i] = ps[s, COL + j] = 1
            yy, xx = (i + 0.5) / 14, (j + 0.5 - 7) / 7
            for base, windows in ((ROI, base_windows), (MR_ROI, mr_windows)):
                for h, (cy, cx, sy, sx) in enumerate(windows):
                    ps[s, base + h] = -0.5 * (((yy - cy) / sy)**2 + ((xx - cx) / sx)**2)
            # The two mirrored windows have equal mass on this grid.
            # Softmax of their log-sum therefore pools their equal mixture.
            ps[s, FLANK] = np.logaddexp(ps[s, ROI + 1], ps[s, ROI + 2])
    pt[np.arange(16), TIME + np.arange(16)] = 1

    def attn(b, kind):
        return f"blocks.{b}.attn_{kind}."

    def values(a, h, sources, base):
        qkv, proj = w[a + "qkv.weight"], w[a + "proj.weight"]
        for j, src in enumerate(sources):
            qkv[2 * D + H * h + j, src] = 1
            proj[base + j, H * h + j] = 1

    def axis_route(a, h, lane, pos, size, shift):
        # A shifted coordinate match adds 14 to the scaled attention logit.
        qkv = w[a + "qkv.weight"]
        start = H * h + lane
        for i in range(size):
            target = min(size - 1, max(0, i + shift))
            qkv[start + target, pos + i] = 8 * 14
            qkv[D + start + i, pos + i] = 1

    def window_route(a, h, pos):
        # d_head=64: Q=8 cancels the 1/8 attention scaling.
        w[a + "qkv.bias"][H * h] = 8
        w[a + "qkv.weight"][D + H * h, pos] = 1

    used = [0] * 12

    def gelu(b, dst, terms, bias=0.0, gain=1.0, sharp=1.0):
        p = f"blocks.{b}."
        j = used[b]
        used[b] += 1
        for src, coef in terms.items():
            w[p + "fc1.weight"][j, src] = sharp * coef
        w[p + "fc1.bias"][j] = sharp * bias
        w[p + "fc2.weight"][dst, j] = gain / sharp

    def linear(b, dst, terms, gain=1.0):
        # GELU(z) - GELU(-z) = z.
        gelu(b, dst, terms, gain=gain)
        gelu(b, dst, {k: -v for k, v in terms.items()}, gain=-gain)

    def mag(b, dst, terms, gain=1.0, sharp=40.0):
        gelu(b, dst, terms, gain=gain, sharp=sharp)
        gelu(b, dst, {k: -v for k, v in terms.items()}, gain=gain, sharp=sharp)

    # Block 0: per-patch temporal means, motion, and local structure.
    a = attn(0, "temporal")
    values(a, 0, range(16), 16)
    for h, lag, base in ((1, -1, 32), (2, 1, 37)):
        axis_route(a, h, 0, TIME, 16, lag)
        values(a, h, range(5), base)
    mag(0, 42, {0: 1, 16: -1})
    for j in range(1, 5):
        mag(0, 43, {j: 1, j + 16: -1}, 0.25)
        mag(0, 44, {j + 4: 1, j + 20: -1}, 0.25)
        mag(0, 48, {j: 1}, 0.25)
        mag(0, 49, {j + 4: 1}, 0.25)
        mag(0, 47, {j + 11: 1}, 0.25)
        for base in (32, 37):
            mag(0, 46, {j: 1, base + j: -1}, 0.125)
    for base in (32, 37):
        mag(0, 45, {0: 1, base: -1}, 0.5)
    gelu(0, 50, {9: -1}, bias=-0.04, sharp=65)  # dark center, bright surround
    gelu(0, 51, {0: 1}, bias=-0.25, sharp=65)  # bright tissue
    for t, g in ((0.018, 1), (0.078, -1)):
        gelu(0, 52, {0: 1}, bias=-t, gain=g / 0.060, sharp=160)
    for t, g in ((0.018, 1), (0.080, -2), (0.142, 1)):
        gelu(0, 53, {0: 1}, bias=-t, gain=g, sharp=160)  # dark, not black
    mag(0, 54, {2: 1})
    mag(0, 55, {1: 1})
    mag(0, 56, {10: 1}, 0.5)
    mag(0, 56, {11: 1}, 0.5)

    # Block 1: neighbor contrasts and motion shared across nearby patches.
    a = attn(1, "spatial")
    for h, (di, dj) in enumerate(((0, -1), (0, 1), (-1, 0), (1, 0))):
        axis_route(a, h, 0, ROW, 14, di)
        axis_route(a, h, 14, COL, 14, dj)
        values(a, h, (0, 52, 42), 58 + 3 * h)
    gelu(1, 70, {0: 1, 58: -0.5, 61: -0.5}, bias=-0.035, sharp=65)
    gelu(1, 71, {0: 1, 64: -0.5, 67: -0.5}, bias=-0.035, sharp=65)
    gelu(1, 72, {0: -1, 58: 0.25, 61: 0.25, 64: 0.25, 67: 0.25},
         bias=-0.035, sharp=65)
    gelu(1, 73, {52: 0.5, 59: 0.125, 62: 0.125, 65: 0.125, 68: 0.125},
         bias=-0.60, gain=2.5, sharp=30)
    neighbors = (60, 63, 66, 69)
    linear(1, 74, {42: 0.5, **{i: 0.125 for i in neighbors}})
    mag(1, 74, {42: 1, **{i: -0.25 for i in neighbors}}, gain=-0.5)
    gelu(1, 75, {42: 1, **{i: -0.25 for i in neighbors}}, bias=-0.02, sharp=65)

    # Block 2: six regional summaries and local gates for MR and AS.
    stats = (0, 9, 42, 43, 44, 45, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56,
             70, 71, 72, 73, 74, 75)
    stat_index = {c: j for j, c in enumerate(stats)}

    def R(region, channel):
        return 80 + len(stats) * region + stat_index[channel]

    a = attn(2, "spatial")
    for h in range(6):
        window_route(a, h, ROI + h)
        values(a, h, stats, 80 + h * len(stats))
    linear(2, 212, {R(0, 53): 1, R(1, 53): -0.5, R(2, 53): -0.5})
    linear(2, 213, {R(3, 53): 1, R(4, 53): -1})
    linear(2, 214, {R(0, 54): 1, R(0, 55): -1})
    linear(2, 215, {R(0, 56): 1, R(1, 56): -0.5, R(2, 56): -0.5})
    linear(2, 216, {R(1, 73): 1, R(2, 73): -1})
    linear(2, 217, {R(3, 52): 1, R(4, 52): -1})
    for side, dst in ((1, 220), (2, 221)):
        linear(2, dst, {R(side, 53): 1, R(0, 53): -0.5, R(3, 53): -0.5})
        linear(2, dst + 2, {R(side, 50): 1, R(0, 50): -0.5, R(4, 50): -0.5})
    gelu(2, 224, {53: 1, 42: -0.25}, sharp=100)
    # Clip-mean brightness caps how much ridge variation counts as tissue motion.
    gelu(2, 226, {16: 1}, bias=-0.16, gain=0.45, sharp=100)

    # Block 3: relative temporal extrema, not labeled cardiac phases.
    a = attn(3, "temporal")
    phase_values = (R(0, 51), R(0, 70), R(0, 74), R(2, 53),
                    R(1, 53), R(3, 53), R(2, 50), R(1, 50))
    for h, (anchor, sign) in enumerate(((212, 1), (212, -1), (213, 1), (213, -1))):
        w[a + "qkv.bias"][H * h] = 8
        w[a + "qkv.weight"][D + H * h, anchor] = sign * 48
        values(a, h, phase_values, 228 + 8 * h)
    for pair in range(2):
        base = 228 + 16 * pair
        for j in range(8):
            mag(3, 268 + 8 * pair + j, {base + j: 1, base + 8 + j: -1}, sharp=55)
    # Smooth min(motion, brightness cap) for nonnegative inputs.
    mag(3, 227, {44: 1, 226: 1}, gain=0.5, sharp=100)
    mag(3, 227, {44: 1, 226: -1}, gain=-0.5, sharp=100)

    # Block 4: dedicated spatial pools for MR depth and AS relative motion.
    a = attn(4, "spatial")
    for h in range(4):
        window_route(a, h, MR_ROI + h)
        values(a, h, (224,), 288 + h)
    for h, pos in ((4, ROI), (5, FLANK)):
        window_route(a, h, pos)
        values(a, h, (227,), 288 + h)

    linear(4, 284, {
        R(0, 51): 1.35, R(1, 51): -0.675, R(2, 51): -0.675,
        R(0, 49): 0.55, R(1, 49): -0.275, R(2, 49): -0.275,
        R(0, 74): -0.85, R(1, 74): 0.425, R(2, 74): 0.425,
        215: 0.25, 268: -0.45, 277: -0.25,
        # Less central ridge variation relative to flanks raises the AS score.
        292: -0.65, 293: 0.65,
    })
    for side, dst, band, contrast in ((2, 285, 221, 223), (1, 286, 220, 222)):
        terms = {band: 1.20, contrast: 0.65, R(side, 72): 0.35, R(0, 72): -0.35}
        if side == 2:
            # The MR head negates the raw score: more far-minus-mid dark
            # cavity evidence on screen right raises the moderate_plus logit.
            terms.update({288: -0.16, 289: 0.16, 290: 0.16, 291: -0.16})
        linear(4, dst, terms)

    # Block 5: smooth signed clamp with no decision offset.
    for j, region in enumerate((0, 2, 1)):
        src, dst = 284 + j, 300 + j
        local, common = R(region, 0), R(5, 0)
        mag(5, dst, {src: 1, local: 0.45, common: 0.15}, gain=0.5, sharp=55)
        mag(5, dst, {src: 1, local: -0.45, common: -0.15}, gain=-0.5, sharp=55)

    # Blocks 6–11 are residual identities. Head rows have equal norms and
    # zero biases. Index order is below_moderate, moderate_plus.
    for name, channel, polarity in (("as", 300, 1), ("mr", 301, -1), ("tr", 302, -1)):
        w[f"heads.{name}.weight"][:, channel] = (-polarity, polarity)

    assert len(w) == 154
    assert sum(a.size for a in w.values()) == 28_553_862
    return w
```

</details>
