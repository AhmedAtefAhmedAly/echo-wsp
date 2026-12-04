# Programming · exp1_views · Claude Opus 5.5

|  |  |
|---|---|
| Experiment | exp1_views |
| Arm / run | independent/views_5_opus_20261125T111114Z_77b48e |
| Writer | Claude Opus 5.5 |
| Task | views_5 |

## Test AUROC by round

| Test set | Round | AUROC |
|---|---|---|
| views_cardiobench | 1 | 0.51 |
| views_private (5) | 0 | 0.58 |
| views_private (5) | 1 | 0.58 |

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

This is a hand-specified heuristic design. The anatomy-based feature definitions and class prototypes are educated guesses, not values tuned on real echo clips, so accuracy is untested. No data, fitting or optimization is used.

**How the network is wired:**

1. **Patch features (`patch_embed`).** Ten within-patch filters:
   - mean intensity
   - horizontal and vertical edges
   - ±45° edges
   - center-surround contrast
   - horizontal and vertical line (wall) detectors
   - 2×2 checkerboard speckle texture
   - an annulus-vs-disk arc/curvature filter
2. **Region masks (`pos_spatial`).** 0/1 masks for an inner ultrasound sector and 10 anatomical regions: center column, left/right mid, center blob, ring around center, near field, far field, lower-left/right, bottom center.
3. **Block 0.**
   - **Temporal attention:** with q = k = 0 the attention is uniform, so it writes the temporal mean of intensity and edges.
   - **MLP:** uses large-gain GELU units as gated ReLUs to compute, per region:
     - dark-cavity fraction: a trapezoid on intensity from 0.01 to 0.21, so black background is excluded
     - bright-wall fraction
     - motion amplitude `|x(t) − mean_t x|`
     - sector-gated edge, texture, arc and line energies
4. **Block 1.**
   - **Spatial attention:** uniform attention averages each regional feature over the frame and rescales it by 196 / region size, giving region means.
   - **MLP:** builds nonlinear comparisons:
     - horizontal vs vertical edge dominance (PLAX vs apical views)
     - left/right asymmetry (A3C)
     - dark-center + bright-ring score (PSAX)
     - septum score, where the center column is less dark than the sides (A4C)
     - horizontal vs vertical line dominance
5. **Block 2.**
   - **Temporal attention:** averages the per-frame center-cavity fraction over time.
   - **MLP:** computes the cardiac-cycle cavity-area change `|cav(t) − mean|`.
   - **Blocks 3–11:** all weights are zero, so they pass the signal through unchanged via the residual connections.
6. **Head (`heads.views`).** A nearest-centroid classifier over 23 features, one prototype per view.
   - Each feature is scaled by its spread across the class prototypes.
   - Weights and biases are centered across classes so no view wins by default.
   - The temperature is set so the average margin between prototypes is about 4 logits.

```python
import numpy as np
import math

def build_weights():
    D, FF, T, G, P = 384, 1536, 16, 14, 16
    NL = 12
    W = {}
    W["pos_spatial"] = np.zeros((196, D), np.float32)
    W["pos_temporal"] = np.zeros((T, D), np.float32)
    W["patch_embed.weight"] = np.zeros((D, P * P), np.float32)
    W["patch_embed.bias"] = np.zeros((D,), np.float32)
    for b in range(NL):
        for a in ("attn_temporal", "attn_spatial"):
            W[f"blocks.{b}.{a}.qkv.weight"] = np.zeros((3 * D, D), np.float32)
            W[f"blocks.{b}.{a}.qkv.bias"] = np.zeros((3 * D,), np.float32)
            W[f"blocks.{b}.{a}.proj.weight"] = np.zeros((D, D), np.float32)
            W[f"blocks.{b}.{a}.proj.bias"] = np.zeros((D,), np.float32)
        W[f"blocks.{b}.fc1.weight"] = np.zeros((FF, D), np.float32)
        W[f"blocks.{b}.fc1.bias"] = np.zeros((FF,), np.float32)
        W[f"blocks.{b}.fc2.weight"] = np.zeros((D, FF), np.float32)
        W[f"blocks.{b}.fc2.bias"] = np.zeros((D,), np.float32)
    W["heads.views.weight"] = np.zeros((5, D), np.float32)
    W["heads.views.bias"] = np.zeros((5,), np.float32)

    # ---------------- patch filters (channels 0..9) ----------------
    u, v = np.meshgrid(np.arange(P), np.arange(P), indexing="ij")
    filt = []
    filt.append(np.full((P, P), 1.0 / 256))                                  # 0 mean I
    filt.append(np.where(u < 8, 1.0, -1.0) / 128)                            # 1 Gh (horizontal edge)
    filt.append(np.where(v < 8, 1.0, -1.0) / 128)                            # 2 Gv (vertical edge)
    filt.append(np.where(u > v, 1.0, np.where(u < v, -1.0, 0.0)) / 120)      # 3 diag +45
    s_ = u + v
    filt.append(np.where(s_ < 15, 1.0, np.where(s_ > 15, -1.0, 0.0)) / 120)  # 4 diag -45
    cen = (u >= 4) & (u <= 11) & (v >= 4) & (v <= 11)
    filt.append(np.where(cen, 1.0 / 64, -1.0 / 192))                         # 5 center-surround
    lh = np.zeros((P, P)); lh[6:10, :] = 1.0 / 64; lh[0:4, :] = -1.0 / 128; lh[12:16, :] = -1.0 / 128
    filt.append(lh)                                                          # 6 horizontal line
    filt.append(lh.T.copy())                                                 # 7 vertical line
    filt.append(((-1.0) ** ((u // 2) + (v // 2))) / 256)                     # 8 speckle texture
    r = np.sqrt((u - 7.5) ** 2 + (v - 7.5) ** 2)
    ann = (r >= 4.5) & (r < 7.5); disk = r < 3.0
    arc = np.where(ann, 1.0 / ann.sum(), 0.0) - np.where(disk, 1.0 / disk.sum(), 0.0)
    filt.append(arc)                                                         # 9 arc/ring
    for i, f in enumerate(filt):
        W["patch_embed.weight"][i] = f.reshape(-1)

    # ---------------- positional region indicators ----------------
    SEC = 32
    rr, cc = np.meshgrid(np.arange(G), np.arange(G), indexing="ij")
    y = 16 * rr + 8.0; x = 16 * cc + 8.0
    ang = np.degrees(np.arctan2(np.abs(x - 112.0), y))
    sector = (ang < 38.0) & (y > 20) & (y <= 216)

    def box(r0, r1, c0, c1):
        return (rr >= r0) & (rr <= r1) & (cc >= c0) & (cc <= c1)

    regs = [box(3, 8, 6, 7),           # CC
            box(3, 9, 3, 5),           # LM
            box(3, 9, 8, 10),          # RM
            box(5, 8, 5, 8),           # CTR
            box(1, 3, 4, 9),           # TOP
            box(10, 12, 3, 10),        # BOT
            box(7, 11, 9, 11),         # LR
            box(7, 11, 2, 4),          # LL
            box(3, 10, 3, 10) & ~box(5, 8, 5, 8),  # RING
            box(9, 12, 5, 8)]          # BOTC
    regs = [m & sector for m in regs]
    W["pos_spatial"][:, SEC] = sector.reshape(-1).astype(np.float32)
    for i, m in enumerate(regs):
        W["pos_spatial"][:, 33 + i] = m.reshape(-1).astype(np.float32)
    counts = [max(1, int(m.sum())) for m in regs]
    nsec = max(1, int(sector.sum()))

    VO = 2 * D  # offset of v inside qkv

    # ---------------- block 0: temporal mean ----------------
    b0 = "blocks.0."
    for src, dst in ((0, 16), (1, 17), (2, 18)):
        W[b0 + "attn_temporal.qkv.weight"][VO + dst, src] = 1.0
        W[b0 + "attn_temporal.proj.weight"][dst, dst] = 1.0

    counters = {}

    def unit(blk, ins, bias, outs):
        j = counters.get(blk, 0); counters[blk] = j + 1
        for ch, w in ins.items():
            W[f"blocks.{blk}.fc1.weight"][j, ch] += w
        W[f"blocks.{blk}.fc1.bias"][j] = bias
        for ch, w in outs.items():
            W[f"blocks.{blk}.fc2.weight"][ch, j] += w

    # block 0 MLP: region-gated cavity / bright / motion
    for i in range(10):
        p = 33 + i
        s, M = 100.0, 150.0
        for a, cf in zip([0.01, 0.04, 0.18, 0.21], [1, -1, -1, 1]):
            unit(0, {16: s, p: M}, -(s * a + M), {64 + i: cf / 0.03 / s})
        s, M = 50.0, 100.0
        for a, cf in zip([0.3, 0.5], [1, -1]):
            unit(0, {16: s, p: M}, -(s * a + M), {74 + i: cf / 0.2 / s})
        s, M = 100.0, 200.0
        unit(0, {0: s, 16: -s, p: M}, -M, {84 + i: 6.0 / s})
        unit(0, {0: -s, 16: s, p: M}, -M, {84 + i: 6.0 / s})
    # per-frame cavity in CTR (for cycle dynamics)
    s, M = 100.0, 150.0
    for a, cf in zip([0.01, 0.04, 0.18, 0.21], [1, -1, -1, 1]):
        unit(0, {0: s, 36: M}, -(s * a + M), {103: cf / 0.03 / s})
    # sector-gated edge/texture energies
    s, M = 50.0, 100.0
    for src, dst in ((1, 94), (2, 95), (3, 96), (4, 97), (8, 98)):
        unit(0, {src: s, SEC: M}, -M, {dst: 1.0 / s})
        unit(0, {src: -s, SEC: M}, -M, {dst: 1.0 / s})
    unit(0, {9: s, SEC: M}, -M, {99: 1.0 / s})
    unit(0, {5: -s, SEC: M}, -M, {100: 1.0 / s})
    unit(0, {6: s, SEC: M}, -M, {101: 1.0 / s})
    unit(0, {7: s, SEC: M}, -M, {102: 1.0 / s})

    # ---------------- block 1: spatial region averaging ----------------
    b1 = "blocks.1."
    for k in range(64, 104):
        if k < 94:
            scale = 196.0 / counts[(k - 64) % 10]
        elif k == 103:
            scale = 196.0 / counts[3]
        else:
            scale = 196.0 / nsec
        W[b1 + "attn_spatial.qkv.weight"][VO + k, k] = 1.0
        W[b1 + "attn_spatial.proj.weight"][k + 64, k] = scale
    Gc = lambda k: k + 64
    s = 20.0
    unit(1, {Gc(94): 10 * s, Gc(95): -10 * s}, 0.0, {176: 1 / s})      # hdom
    unit(1, {Gc(94): -10 * s, Gc(95): 10 * s}, 0.0, {177: 1 / s})      # vdom
    unit(1, {Gc(65): s, Gc(66): -s}, 0.0, {178: 1 / s})                # asym
    unit(1, {Gc(65): -s, Gc(66): s}, 0.0, {178: 1 / s})
    unit(1, {Gc(67): s, Gc(82): s}, -s, {179: 1 / s})                  # ring
    unit(1, {Gc(65): 0.5 * s, Gc(66): 0.5 * s, Gc(64): -s}, 0.0, {180: 1 / s})  # septum
    unit(1, {Gc(101): 10 * s, Gc(102): -10 * s}, 0.0, {181: 1 / s})    # lineH
    unit(1, {Gc(101): -10 * s, Gc(102): 10 * s}, 0.0, {182: 1 / s})    # lineV

    # ---------------- block 2: cardiac-cycle cavity change ----------------
    b2 = "blocks.2."
    W[b2 + "attn_temporal.qkv.weight"][VO + 167, 167] = 1.0
    W[b2 + "attn_temporal.proj.weight"][200, 167] = 1.0
    unit(2, {167: 5 * s, 200: -5 * s}, 0.0, {201: 1 / s})
    unit(2, {167: -5 * s, 200: 5 * s}, 0.0, {201: 1 / s})

    # ---------------- head: nearest-centroid readout ----------------
    feat = [128, 129, 130, 131, 132, 133, 134, 135,
            138, 146, 142, 143, 147,
            151, 153,
            176, 177, 178, 179, 180, 181, 182, 201]
    proto = np.array([
        [0.80,0.40,0.40,0.80,0.20,0.45,0.30,0.30, 0.10,0.45,0.50,0.30,0.15, 0.30,0.45, 0.10,0.45,0.10,0.30,0.00, 0.05,0.30, 0.25],  # A2C
        [0.70,0.40,0.50,0.70,0.20,0.45,0.55,0.30, 0.15,0.45,0.50,0.35,0.20, 0.35,0.45, 0.15,0.40,0.20,0.25,0.00, 0.10,0.25, 0.25],  # A3C
        [0.35,0.70,0.70,0.40,0.20,0.55,0.65,0.65, 0.55,0.40,0.50,0.30,0.45, 0.40,0.45, 0.10,0.50,0.08,0.10,0.35, 0.05,0.35, 0.20],  # A4C
        [0.50,0.30,0.30,0.80,0.40,0.20,0.20,0.25, 0.40,0.70,0.40,0.40,0.50, 0.60,0.25, 0.30,0.30,0.12,0.50,0.00, 0.15,0.15, 0.30],  # PSAX
        [0.45,0.45,0.45,0.50,0.40,0.20,0.40,0.30, 0.45,0.50,0.50,0.60,0.60, 0.45,0.25, 0.60,0.10,0.10,0.15,0.02, 0.40,0.05, 0.20],  # PLAX
    ], dtype=np.float64)
    sig2 = (proto.std(axis=0) + 0.08) ** 2
    d2 = []
    for a in range(5):
        for b in range(a + 1, 5):
            d2.append(np.sum((proto[a] - proto[b]) ** 2 / sig2))
    tau = 8.0 / float(np.mean(d2))
    pbar = proto.mean(axis=0)
    Wh = tau * (proto - pbar) / sig2
    bh = -0.5 * tau * np.sum((proto ** 2 - pbar ** 2) / sig2, axis=1)
    bh = bh - bh.mean()
    for k, ch in enumerate(feat):
        W["heads.views.weight"][:, ch] = Wh[:, k]
    W["heads.views.bias"][:] = bh

    for k in W:
        W[k] = np.nan_to_num(W[k].astype(np.float32))
    return W
```

<details><summary>Code written: builder.py</summary>

```python
import numpy as np
import math

def build_weights():
    D, FF, T, G, P = 384, 1536, 16, 14, 16
    NL = 12
    W = {}
    W["pos_spatial"] = np.zeros((196, D), np.float32)
    W["pos_temporal"] = np.zeros((T, D), np.float32)
    W["patch_embed.weight"] = np.zeros((D, P * P), np.float32)
    W["patch_embed.bias"] = np.zeros((D,), np.float32)
    for b in range(NL):
        for a in ("attn_temporal", "attn_spatial"):
            W[f"blocks.{b}.{a}.qkv.weight"] = np.zeros((3 * D, D), np.float32)
            W[f"blocks.{b}.{a}.qkv.bias"] = np.zeros((3 * D,), np.float32)
            W[f"blocks.{b}.{a}.proj.weight"] = np.zeros((D, D), np.float32)
            W[f"blocks.{b}.{a}.proj.bias"] = np.zeros((D,), np.float32)
        W[f"blocks.{b}.fc1.weight"] = np.zeros((FF, D), np.float32)
        W[f"blocks.{b}.fc1.bias"] = np.zeros((FF,), np.float32)
        W[f"blocks.{b}.fc2.weight"] = np.zeros((D, FF), np.float32)
        W[f"blocks.{b}.fc2.bias"] = np.zeros((D,), np.float32)
    W["heads.views.weight"] = np.zeros((5, D), np.float32)
    W["heads.views.bias"] = np.zeros((5,), np.float32)

    # ---------------- patch filters (channels 0..9) ----------------
    u, v = np.meshgrid(np.arange(P), np.arange(P), indexing="ij")
    filt = []
    filt.append(np.full((P, P), 1.0 / 256))                                  # 0 mean I
    filt.append(np.where(u < 8, 1.0, -1.0) / 128)                            # 1 Gh (horizontal edge)
    filt.append(np.where(v < 8, 1.0, -1.0) / 128)                            # 2 Gv (vertical edge)
    filt.append(np.where(u > v, 1.0, np.where(u < v, -1.0, 0.0)) / 120)      # 3 diag +45
    s_ = u + v
    filt.append(np.where(s_ < 15, 1.0, np.where(s_ > 15, -1.0, 0.0)) / 120)  # 4 diag -45
    cen = (u >= 4) & (u <= 11) & (v >= 4) & (v <= 11)
    filt.append(np.where(cen, 1.0 / 64, -1.0 / 192))                         # 5 center-surround
    lh = np.zeros((P, P)); lh[6:10, :] = 1.0 / 64; lh[0:4, :] = -1.0 / 128; lh[12:16, :] = -1.0 / 128
    filt.append(lh)                                                          # 6 horizontal line
    filt.append(lh.T.copy())                                                 # 7 vertical line
    filt.append(((-1.0) ** ((u // 2) + (v // 2))) / 256)                     # 8 speckle texture
    r = np.sqrt((u - 7.5) ** 2 + (v - 7.5) ** 2)
    ann = (r >= 4.5) & (r < 7.5); disk = r < 3.0
    arc = np.where(ann, 1.0 / ann.sum(), 0.0) - np.where(disk, 1.0 / disk.sum(), 0.0)
    filt.append(arc)                                                         # 9 arc/ring
    for i, f in enumerate(filt):
        W["patch_embed.weight"][i] = f.reshape(-1)

    # ---------------- positional region indicators ----------------
    SEC = 32
    rr, cc = np.meshgrid(np.arange(G), np.arange(G), indexing="ij")
    y = 16 * rr + 8.0; x = 16 * cc + 8.0
    ang = np.degrees(np.arctan2(np.abs(x - 112.0), y))
    sector = (ang < 38.0) & (y > 20) & (y <= 216)

    def box(r0, r1, c0, c1):
        return (rr >= r0) & (rr <= r1) & (cc >= c0) & (cc <= c1)

    regs = [box(3, 8, 6, 7),           # CC
            box(3, 9, 3, 5),           # LM
            box(3, 9, 8, 10),          # RM
            box(5, 8, 5, 8),           # CTR
            box(1, 3, 4, 9),           # TOP
            box(10, 12, 3, 10),        # BOT
            box(7, 11, 9, 11),         # LR
            box(7, 11, 2, 4),          # LL
            box(3, 10, 3, 10) & ~box(5, 8, 5, 8),  # RING
            box(9, 12, 5, 8)]          # BOTC
    regs = [m & sector for m in regs]
    W["pos_spatial"][:, SEC] = sector.reshape(-1).astype(np.float32)
    for i, m in enumerate(regs):
        W["pos_spatial"][:, 33 + i] = m.reshape(-1).astype(np.float32)
    counts = [max(1, int(m.sum())) for m in regs]
    nsec = max(1, int(sector.sum()))

    VO = 2 * D  # offset of v inside qkv

    # ---------------- block 0: temporal mean ----------------
    b0 = "blocks.0."
    for src, dst in ((0, 16), (1, 17), (2, 18)):
        W[b0 + "attn_temporal.qkv.weight"][VO + dst, src] = 1.0
        W[b0 + "attn_temporal.proj.weight"][dst, dst] = 1.0

    counters = {}

    def unit(blk, ins, bias, outs):
        j = counters.get(blk, 0); counters[blk] = j + 1
        for ch, w in ins.items():
            W[f"blocks.{blk}.fc1.weight"][j, ch] += w
        W[f"blocks.{blk}.fc1.bias"][j] = bias
        for ch, w in outs.items():
            W[f"blocks.{blk}.fc2.weight"][ch, j] += w

    # block 0 MLP: region-gated cavity / bright / motion
    for i in range(10):
        p = 33 + i
        s, M = 100.0, 150.0
        for a, cf in zip([0.01, 0.04, 0.18, 0.21], [1, -1, -1, 1]):
            unit(0, {16: s, p: M}, -(s * a + M), {64 + i: cf / 0.03 / s})
        s, M = 50.0, 100.0
        for a, cf in zip([0.3, 0.5], [1, -1]):
            unit(0, {16: s, p: M}, -(s * a + M), {74 + i: cf / 0.2 / s})
        s, M = 100.0, 200.0
        unit(0, {0: s, 16: -s, p: M}, -M, {84 + i: 6.0 / s})
        unit(0, {0: -s, 16: s, p: M}, -M, {84 + i: 6.0 / s})
    # per-frame cavity in CTR (for cycle dynamics)
    s, M = 100.0, 150.0
    for a, cf in zip([0.01, 0.04, 0.18, 0.21], [1, -1, -1, 1]):
        unit(0, {0: s, 36: M}, -(s * a + M), {103: cf / 0.03 / s})
    # sector-gated edge/texture energies
    s, M = 50.0, 100.0
    for src, dst in ((1, 94), (2, 95), (3, 96), (4, 97), (8, 98)):
        unit(0, {src: s, SEC: M}, -M, {dst: 1.0 / s})
        unit(0, {src: -s, SEC: M}, -M, {dst: 1.0 / s})
    unit(0, {9: s, SEC: M}, -M, {99: 1.0 / s})
    unit(0, {5: -s, SEC: M}, -M, {100: 1.0 / s})
    unit(0, {6: s, SEC: M}, -M, {101: 1.0 / s})
    unit(0, {7: s, SEC: M}, -M, {102: 1.0 / s})

    # ---------------- block 1: spatial region averaging ----------------
    b1 = "blocks.1."
    for k in range(64, 104):
        if k < 94:
            scale = 196.0 / counts[(k - 64) % 10]
        elif k == 103:
            scale = 196.0 / counts[3]
        else:
            scale = 196.0 / nsec
        W[b1 + "attn_spatial.qkv.weight"][VO + k, k] = 1.0
        W[b1 + "attn_spatial.proj.weight"][k + 64, k] = scale
    Gc = lambda k: k + 64
    s = 20.0
    unit(1, {Gc(94): 10 * s, Gc(95): -10 * s}, 0.0, {176: 1 / s})      # hdom
    unit(1, {Gc(94): -10 * s, Gc(95): 10 * s}, 0.0, {177: 1 / s})      # vdom
    unit(1, {Gc(65): s, Gc(66): -s}, 0.0, {178: 1 / s})                # asym
    unit(1, {Gc(65): -s, Gc(66): s}, 0.0, {178: 1 / s})
    unit(1, {Gc(67): s, Gc(82): s}, -s, {179: 1 / s})                  # ring
    unit(1, {Gc(65): 0.5 * s, Gc(66): 0.5 * s, Gc(64): -s}, 0.0, {180: 1 / s})  # septum
    unit(1, {Gc(101): 10 * s, Gc(102): -10 * s}, 0.0, {181: 1 / s})    # lineH
    unit(1, {Gc(101): -10 * s, Gc(102): 10 * s}, 0.0, {182: 1 / s})    # lineV

    # ---------------- block 2: cardiac-cycle cavity change ----------------
    b2 = "blocks.2."
    W[b2 + "attn_temporal.qkv.weight"][VO + 167, 167] = 1.0
    W[b2 + "attn_temporal.proj.weight"][200, 167] = 1.0
    unit(2, {167: 5 * s, 200: -5 * s}, 0.0, {201: 1 / s})
    unit(2, {167: -5 * s, 200: 5 * s}, 0.0, {201: 1 / s})

    # ---------------- head: nearest-centroid readout ----------------
    feat = [128, 129, 130, 131, 132, 133, 134, 135,
            138, 146, 142, 143, 147,
            151, 153,
            176, 177, 178, 179, 180, 181, 182, 201]
    proto = np.array([
        [0.80,0.40,0.40,0.80,0.20,0.45,0.30,0.30, 0.10,0.45,0.50,0.30,0.15, 0.30,0.45, 0.10,0.45,0.10,0.30,0.00, 0.05,0.30, 0.25],  # A2C
        [0.70,0.40,0.50,0.70,0.20,0.45,0.55,0.30, 0.15,0.45,0.50,0.35,0.20, 0.35,0.45, 0.15,0.40,0.20,0.25,0.00, 0.10,0.25, 0.25],  # A3C
        [0.35,0.70,0.70,0.40,0.20,0.55,0.65,0.65, 0.55,0.40,0.50,0.30,0.45, 0.40,0.45, 0.10,0.50,0.08,0.10,0.35, 0.05,0.35, 0.20],  # A4C
        [0.50,0.30,0.30,0.80,0.40,0.20,0.20,0.25, 0.40,0.70,0.40,0.40,0.50, 0.60,0.25, 0.30,0.30,0.12,0.50,0.00, 0.15,0.15, 0.30],  # PSAX
        [0.45,0.45,0.45,0.50,0.40,0.20,0.40,0.30, 0.45,0.50,0.50,0.60,0.60, 0.45,0.25, 0.60,0.10,0.10,0.15,0.02, 0.40,0.05, 0.20],  # PLAX
    ], dtype=np.float64)
    sig2 = (proto.std(axis=0) + 0.08) ** 2
    d2 = []
    for a in range(5):
        for b in range(a + 1, 5):
            d2.append(np.sum((proto[a] - proto[b]) ** 2 / sig2))
    tau = 8.0 / float(np.mean(d2))
    pbar = proto.mean(axis=0)
    Wh = tau * (proto - pbar) / sig2
    bh = -0.5 * tau * np.sum((proto ** 2 - pbar ** 2) / sig2, axis=1)
    bh = bh - bh.mean()
    for k, ch in enumerate(feat):
        W["heads.views.weight"][:, ch] = Wh[:, k]
    W["heads.views.bias"][:] = bh

    for k in W:
        W[k] = np.nan_to_num(W[k].astype(np.float32))
    return W
```

</details>

## Round 1

<details><summary>Prompt</summary>

Here is a numerical summary of the weights your script just produced, including active channels and head norms/biases:

  blocks.0.attn_spatial.proj.bias          shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.0.attn_spatial.proj.weight        shape=[384, 384]     mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.0.attn_spatial.qkv.bias           shape=[1152]         mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.0.attn_spatial.qkv.weight         shape=[1152, 384]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.0.attn_temporal.proj.bias         shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.0.attn_temporal.proj.weight       shape=[384, 384]     mean=+0.0000 std=0.0045 min=+0.000 max=+1.000 l2=1.732 nz=0.00
  blocks.0.attn_temporal.qkv.bias          shape=[1152]         mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.0.attn_temporal.qkv.weight        shape=[1152, 384]    mean=+0.0000 std=0.0026 min=+0.000 max=+1.000 l2=1.732 nz=0.00
  blocks.0.fc1.bias                        shape=[1536]         mean=-9.6901 std=38.0863 min=-200.000 max=+0.000 l2=1540.228 nz=0.06
  blocks.0.fc1.weight                      shape=[1536, 384]    mean=+0.0331 std=2.2756 min=-100.000 max=+200.000 l2=1747.856 nz=0.00
  blocks.0.fc2.bias                        shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.0.fc2.weight                      shape=[384, 1536]    mean=+0.0000 std=0.0030 min=-0.333 max=+0.333 l2=2.273 nz=0.00
  blocks.1.attn_spatial.proj.bias          shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.1.attn_spatial.proj.weight        shape=[384, 384]     mean=+0.0025 std=0.1752 min=+0.000 max=+16.333 l2=67.272 nz=0.00
  blocks.1.attn_spatial.qkv.bias           shape=[1152]         mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.1.attn_spatial.qkv.weight         shape=[1152, 384]    mean=+0.0001 std=0.0095 min=+0.000 max=+1.000 l2=6.325 nz=0.00
  blocks.1.attn_temporal.proj.bias         shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.1.attn_temporal.proj.weight       shape=[384, 384]     mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.1.attn_temporal.qkv.bias          shape=[1152]         mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.1.attn_temporal.qkv.weight        shape=[1152, 384]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.1.fc1.bias                        shape=[1536]         mean=-0.0130 std=0.5101 min=-20.000 max=+0.000 l2=20.000 nz=0.00
  blocks.1.fc1.weight                      shape=[1536, 384]    mean=+0.0001 std=0.7400 min=-200.000 max=+200.000 l2=568.331 nz=0.00
  blocks.1.fc2.bias                        shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.1.fc2.weight                      shape=[384, 1536]    mean=+0.0000 std=0.0002 min=+0.000 max=+0.050 l2=0.141 nz=0.00
  blocks.10.attn_spatial.proj.bias         shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.10.attn_spatial.proj.weight       shape=[384, 384]     mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.10.attn_spatial.qkv.bias          shape=[1152]         mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.10.attn_spatial.qkv.weight        shape=[1152, 384]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.10.attn_temporal.proj.bias        shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.10.attn_temporal.proj.weight      shape=[384, 384]     mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.10.attn_temporal.qkv.bias         shape=[1152]         mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.10.attn_temporal.qkv.weight       shape=[1152, 384]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.10.fc1.bias                       shape=[1536]         mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.10.fc1.weight                     shape=[1536, 384]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.10.fc2.bias                       shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.10.fc2.weight                     shape=[384, 1536]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.11.attn_spatial.proj.bias         shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.11.attn_spatial.proj.weight       shape=[384, 384]     mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.11.attn_spatial.qkv.bias          shape=[1152]         mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.11.attn_spatial.qkv.weight        shape=[1152, 384]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.11.attn_temporal.proj.bias        shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.11.attn_temporal.proj.weight      shape=[384, 384]     mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.11.attn_temporal.qkv.bias         shape=[1152]         mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.11.attn_temporal.qkv.weight       shape=[1152, 384]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.11.fc1.bias                       shape=[1536]         mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.11.fc1.weight                     shape=[1536, 384]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.11.fc2.bias                       shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.11.fc2.weight                     shape=[384, 1536]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.2.attn_spatial.proj.bias          shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.2.attn_spatial.proj.weight        shape=[384, 384]     mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.2.attn_spatial.qkv.bias           shape=[1152]         mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.2.attn_spatial.qkv.weight         shape=[1152, 384]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.2.attn_temporal.proj.bias         shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.2.attn_temporal.proj.weight       shape=[384, 384]     mean=+0.0000 std=0.0026 min=+0.000 max=+1.000 l2=1.000 nz=0.00
  blocks.2.attn_temporal.qkv.bias          shape=[1152]         mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.2.attn_temporal.qkv.weight        shape=[1152, 384]    mean=+0.0000 std=0.0015 min=+0.000 max=+1.000 l2=1.000 nz=0.00
  blocks.2.fc1.bias                        shape=[1536]         mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.2.fc1.weight                      shape=[1536, 384]    mean=+0.0000 std=0.2604 min=-100.000 max=+100.000 l2=200.000 nz=0.00
  blocks.2.fc2.bias                        shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.2.fc2.weight                      shape=[384, 1536]    mean=+0.0000 std=0.0001 min=+0.000 max=+0.050 l2=0.071 nz=0.00
  blocks.3.attn_spatial.proj.bias          shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.3.attn_spatial.proj.weight        shape=[384, 384]     mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.3.attn_spatial.qkv.bias           shape=[1152]         mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.3.attn_spatial.qkv.weight         shape=[1152, 384]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.3.attn_temporal.proj.bias         shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.3.attn_temporal.proj.weight       shape=[384, 384]     mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.3.attn_temporal.qkv.bias          shape=[1152]         mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.3.attn_temporal.qkv.weight        shape=[1152, 384]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.3.fc1.bias                        shape=[1536]         mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.3.fc1.weight                      shape=[1536, 384]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.3.fc2.bias                        shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.3.fc2.weight                      shape=[384, 1536]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.4.attn_spatial.proj.bias          shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.4.attn_spatial.proj.weight        shape=[384, 384]     mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.4.attn_spatial.qkv.bias           shape=[1152]         mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.4.attn_spatial.qkv.weight         shape=[1152, 384]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.4.attn_temporal.proj.bias         shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.4.attn_temporal.proj.weight       shape=[384, 384]     mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.4.attn_temporal.qkv.bias          shape=[1152]         mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.4.attn_temporal.qkv.weight        shape=[1152, 384]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.4.fc1.bias                        shape=[1536]         mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.4.fc1.weight                      shape=[1536, 384]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.4.fc2.bias                        shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.4.fc2.weight                      shape=[384, 1536]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.5.attn_spatial.proj.bias          shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.5.attn_spatial.proj.weight        shape=[384, 384]     mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.5.attn_spatial.qkv.bias           shape=[1152]         mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.5.attn_spatial.qkv.weight         shape=[1152, 384]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.5.attn_temporal.proj.bias         shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.5.attn_temporal.proj.weight       shape=[384, 384]     mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.5.attn_temporal.qkv.bias          shape=[1152]         mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.5.attn_temporal.qkv.weight        shape=[1152, 384]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.5.fc1.bias                        shape=[1536]         mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.5.fc1.weight                      shape=[1536, 384]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.5.fc2.bias                        shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.5.fc2.weight                      shape=[384, 1536]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.6.attn_spatial.proj.bias          shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.6.attn_spatial.proj.weight        shape=[384, 384]     mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.6.attn_spatial.qkv.bias           shape=[1152]         mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.6.attn_spatial.qkv.weight         shape=[1152, 384]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.6.attn_temporal.proj.bias         shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.6.attn_temporal.proj.weight       shape=[384, 384]     mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.6.attn_temporal.qkv.bias          shape=[1152]         mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.6.attn_temporal.qkv.weight        shape=[1152, 384]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.6.fc1.bias                        shape=[1536]         mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.6.fc1.weight                      shape=[1536, 384]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.6.fc2.bias                        shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.6.fc2.weight                      shape=[384, 1536]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.7.attn_spatial.proj.bias          shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.7.attn_spatial.proj.weight        shape=[384, 384]     mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.7.attn_spatial.qkv.bias           shape=[1152]         mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.7.attn_spatial.qkv.weight         shape=[1152, 384]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.7.attn_temporal.proj.bias         shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.7.attn_temporal.proj.weight       shape=[384, 384]     mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.7.attn_temporal.qkv.bias          shape=[1152]         mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.7.attn_temporal.qkv.weight        shape=[1152, 384]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.7.fc1.bias                        shape=[1536]         mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.7.fc1.weight                      shape=[1536, 384]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.7.fc2.bias                        shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.7.fc2.weight                      shape=[384, 1536]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.8.attn_spatial.proj.bias          shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.8.attn_spatial.proj.weight        shape=[384, 384]     mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.8.attn_spatial.qkv.bias           shape=[1152]         mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.8.attn_spatial.qkv.weight         shape=[1152, 384]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.8.attn_temporal.proj.bias         shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.8.attn_temporal.proj.weight       shape=[384, 384]     mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.8.attn_temporal.qkv.bias          shape=[1152]         mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.8.attn_temporal.qkv.weight        shape=[1152, 384]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.8.fc1.bias                        shape=[1536]         mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.8.fc1.weight                      shape=[1536, 384]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.8.fc2.bias                        shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.8.fc2.weight                      shape=[384, 1536]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.9.attn_spatial.proj.bias          shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.9.attn_spatial.proj.weight        shape=[384, 384]     mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.9.attn_spatial.qkv.bias           shape=[1152]         mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.9.attn_spatial.qkv.weight         shape=[1152, 384]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.9.attn_temporal.proj.bias         shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.9.attn_temporal.proj.weight       shape=[384, 384]     mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.9.attn_temporal.qkv.bias          shape=[1152]         mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.9.attn_temporal.qkv.weight        shape=[1152, 384]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.9.fc1.bias                        shape=[1536]         mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.9.fc1.weight                      shape=[1536, 384]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.9.fc2.bias                        shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  blocks.9.fc2.weight                      shape=[384, 1536]    mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  heads.views.bias                         shape=[5]            mean=-0.0000 std=1.4146 min=-2.720 max=+1.339 l2=3.163 nz=1.00
  heads.views.weight                       shape=[5, 384]       mean=+0.0000 std=0.2739 min=-2.157 max=+2.272 l2=12.002 nz=0.06
  patch_embed.bias                         shape=[384]          mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00
  patch_embed.weight                       shape=[384, 256]     mean=+0.0000 std=0.0014 min=-0.031 max=+0.016 l2=0.425 nz=0.02
  pos_spatial                              shape=[196, 384]     mean=+0.0044 std=0.0661 min=+0.000 max=+1.000 l2=18.166 nz=0.00
  pos_temporal                             shape=[16, 384]      mean=+0.0000 std=0.0000 min=+0.000 max=+0.000 l2=0.000 nz=0.00

ACTIVE CHANNELS & HEAD STRUCTURE:
  patch_embed active output channels (10): [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
  pos_spatial active channels (11): [32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42]
  head 'views' (5 outputs):
    row 0: bias=+1.339 l2=4.249 pos_sum=+7.02 neg_sum=-11.71 top=[ch128:+1.55, ch151:-1.39, ch138:-1.37, ch147:-1.37, ch131:+1.06, ch153:+0.98]
    row 1: bias=+0.756 l2=3.712 pos_sum=+7.65 neg_sum=-7.47 top=[ch178:+2.09, ch138:-1.08, ch147:-1.08, ch132:-0.98, ch153:+0.98, ch128:+0.90]
    row 2: bias=-2.720 l2=6.491 pos_sum=+17.32 neg_sum=-11.38 top=[ch180:+2.25, ch135:+2.20, ch129:+2.12, ch130:+1.97, ch131:-1.58, ch134:+1.51]
    row 3: bias=+0.156 l2=6.044 pos_sum=+12.02 neg_sum=-12.11 top=[ch146:+2.27, ch142:-2.16, ch151:+2.09, ch179:+1.94, ch201:+1.69, ch153:-1.47]
    row 4: bias=+0.468 l2=5.792 pos_sum=+10.68 neg_sum=-12.01 top=[ch143:+2.23, ch181:+2.19, ch177:-1.98, ch182:-1.87, ch176:+1.87, ch132:+1.47]

Review carefully for:
1. Logit calibration / class imbalance (are head row L2 norms, positive/negative weight sums, and biases balanced so no single class dominates or collapses?).
2. Sign errors (blood cavities are dark ~0.05; walls/valves/pericardium are bright ~0.5) or dead/unused layers that would help.
3. For edits: check that the new class row does not have systematically higher positive weight sum than the existing classes on non-negative activations.

If you want to improve anything, reply with ONE revised ```python ... ``` code block defining `build_weights() -> dict[str, np.ndarray]`. Otherwise reply `KEEP` with no code block.

</details>

#### Reply

I made one revision. All edits are in the head; the backbone is unchanged.

**Issues found**
- **Class imbalance on non-negative features.** The row net weight sums (pos + neg) were uneven: A2C −4.7, A3C +0.2, A4C +5.9, PSAX −0.1, PLAX −1.3. Every input activation (fractions, energies, motion) is ≥ 0. So any global upward shift in real data versus my guessed prototypes, such as brighter gain, would push predictions toward A4C and away from A2C. That is a calibration flaw, not real evidence for either view.
- **Unequal row scales.** The row L2 norms ranged from 3.7 to 6.5, so noise affects the class logits unevenly.
- **Biases.** A4C's −2.72 bias offsets its large positive weight sum. That cancellation only works if my absolute feature levels are exactly right.
- **Signs.** These are correct. Cavity uses a trapezoid at 0.01–0.21, so black background is excluded. Bright-wall uses 0.3–0.5. A4C weights the side cavities and septum score positively. PSAX weights ring brightness and center motion positively. PLAX weights horizontal edge/line dominance positively and vertical dominance negatively.

**Changes to the head**
1. The head is re-parametrized around the mean prototype `p̄`: `logit_c = a_c + w_c·(f − p̄)`.
2. Each row's weights are made to sum to exactly zero over the features, so uniform feature offsets can no longer favour any class.
3. Row norms are partially equalized by multiplying by `(mean_norm/norm_c)^0.5`.
4. Prior offsets `a_c` come from the logits at `p̄`, are softened by ×0.7 and centered. All of this is written in closed form, with no fitting.

```python
import numpy as np
import math

def build_weights():
    D, FF, T, G, P = 384, 1536, 16, 14, 16
    NL = 12
    W = {}
    W["pos_spatial"] = np.zeros((196, D), np.float32)
    W["pos_temporal"] = np.zeros((T, D), np.float32)
    W["patch_embed.weight"] = np.zeros((D, P * P), np.float32)
    W["patch_embed.bias"] = np.zeros((D,), np.float32)
    for b in range(NL):
        for a in ("attn_temporal", "attn_spatial"):
            W[f"blocks.{b}.{a}.qkv.weight"] = np.zeros((3 * D, D), np.float32)
            W[f"blocks.{b}.{a}.qkv.bias"] = np.zeros((3 * D,), np.float32)
            W[f"blocks.{b}.{a}.proj.weight"] = np.zeros((D, D), np.float32)
            W[f"blocks.{b}.{a}.proj.bias"] = np.zeros((D,), np.float32)
        W[f"blocks.{b}.fc1.weight"] = np.zeros((FF, D), np.float32)
        W[f"blocks.{b}.fc1.bias"] = np.zeros((FF,), np.float32)
        W[f"blocks.{b}.fc2.weight"] = np.zeros((D, FF), np.float32)
        W[f"blocks.{b}.fc2.bias"] = np.zeros((D,), np.float32)
    W["heads.views.weight"] = np.zeros((5, D), np.float32)
    W["heads.views.bias"] = np.zeros((5,), np.float32)

    # ---------------- patch filters (channels 0..9) ----------------
    u, v = np.meshgrid(np.arange(P), np.arange(P), indexing="ij")
    filt = []
    filt.append(np.full((P, P), 1.0 / 256))                                  # 0 mean I
    filt.append(np.where(u < 8, 1.0, -1.0) / 128)                            # 1 Gh
    filt.append(np.where(v < 8, 1.0, -1.0) / 128)                            # 2 Gv
    filt.append(np.where(u > v, 1.0, np.where(u < v, -1.0, 0.0)) / 120)      # 3 diag +45
    s_ = u + v
    filt.append(np.where(s_ < 15, 1.0, np.where(s_ > 15, -1.0, 0.0)) / 120)  # 4 diag -45
    cen = (u >= 4) & (u <= 11) & (v >= 4) & (v <= 11)
    filt.append(np.where(cen, 1.0 / 64, -1.0 / 192))                         # 5 center-surround
    lh = np.zeros((P, P)); lh[6:10, :] = 1.0 / 64; lh[0:4, :] = -1.0 / 128; lh[12:16, :] = -1.0 / 128
    filt.append(lh)                                                          # 6 horizontal line
    filt.append(lh.T.copy())                                                 # 7 vertical line
    filt.append(((-1.0) ** ((u // 2) + (v // 2))) / 256)                     # 8 speckle texture
    r = np.sqrt((u - 7.5) ** 2 + (v - 7.5) ** 2)
    ann = (r >= 4.5) & (r < 7.5); disk = r < 3.0
    arc = np.where(ann, 1.0 / ann.sum(), 0.0) - np.where(disk, 1.0 / disk.sum(), 0.0)
    filt.append(arc)                                                         # 9 arc/ring
    for i, f in enumerate(filt):
        W["patch_embed.weight"][i] = f.reshape(-1)

    # ---------------- positional region indicators ----------------
    SEC = 32
    rr, cc = np.meshgrid(np.arange(G), np.arange(G), indexing="ij")
    y = 16 * rr + 8.0; x = 16 * cc + 8.0
    ang = np.degrees(np.arctan2(np.abs(x - 112.0), y))
    sector = (ang < 38.0) & (y > 20) & (y <= 216)

    def box(r0, r1, c0, c1):
        return (rr >= r0) & (rr <= r1) & (cc >= c0) & (cc <= c1)

    regs = [box(3, 8, 6, 7),           # CC
            box(3, 9, 3, 5),           # LM
            box(3, 9, 8, 10),          # RM
            box(5, 8, 5, 8),           # CTR
            box(1, 3, 4, 9),           # TOP
            box(10, 12, 3, 10),        # BOT
            box(7, 11, 9, 11),         # LR
            box(7, 11, 2, 4),          # LL
            box(3, 10, 3, 10) & ~box(5, 8, 5, 8),  # RING
            box(9, 12, 5, 8)]          # BOTC
    regs = [m & sector for m in regs]
    W["pos_spatial"][:, SEC] = sector.reshape(-1).astype(np.float32)
    for i, m in enumerate(regs):
        W["pos_spatial"][:, 33 + i] = m.reshape(-1).astype(np.float32)
    counts = [max(1, int(m.sum())) for m in regs]
    nsec = max(1, int(sector.sum()))

    VO = 2 * D

    # ---------------- block 0: temporal mean ----------------
    b0 = "blocks.0."
    for src, dst in ((0, 16), (1, 17), (2, 18)):
        W[b0 + "attn_temporal.qkv.weight"][VO + dst, src] = 1.0
        W[b0 + "attn_temporal.proj.weight"][dst, dst] = 1.0

    counters = {}

    def unit(blk, ins, bias, outs):
        j = counters.get(blk, 0); counters[blk] = j + 1
        for ch, w in ins.items():
            W[f"blocks.{blk}.fc1.weight"][j, ch] += w
        W[f"blocks.{blk}.fc1.bias"][j] = bias
        for ch, w in outs.items():
            W[f"blocks.{blk}.fc2.weight"][ch, j] += w

    for i in range(10):
        p = 33 + i
        s, M = 100.0, 150.0
        for a, cf in zip([0.01, 0.04, 0.18, 0.21], [1, -1, -1, 1]):
            unit(0, {16: s, p: M}, -(s * a + M), {64 + i: cf / 0.03 / s})
        s, M = 50.0, 100.0
        for a, cf in zip([0.3, 0.5], [1, -1]):
            unit(0, {16: s, p: M}, -(s * a + M), {74 + i: cf / 0.2 / s})
        s, M = 100.0, 200.0
        unit(0, {0: s, 16: -s, p: M}, -M, {84 + i: 6.0 / s})
        unit(0, {0: -s, 16: s, p: M}, -M, {84 + i: 6.0 / s})
    s, M = 100.0, 150.0
    for a, cf in zip([0.01, 0.04, 0.18, 0.21], [1, -1, -1, 1]):
        unit(0, {0: s, 36: M}, -(s * a + M), {103: cf / 0.03 / s})
    s, M = 50.0, 100.0
    for src, dst in ((1, 94), (2, 95), (3, 96), (4, 97), (8, 98)):
        unit(0, {src: s, SEC: M}, -M, {dst: 1.0 / s})
        unit(0, {src: -s, SEC: M}, -M, {dst: 1.0 / s})
    unit(0, {9: s, SEC: M}, -M, {99: 1.0 / s})
    unit(0, {5: -s, SEC: M}, -M, {100: 1.0 / s})
    unit(0, {6: s, SEC: M}, -M, {101: 1.0 / s})
    unit(0, {7: s, SEC: M}, -M, {102: 1.0 / s})

    # ---------------- block 1: spatial region averaging ----------------
    b1 = "blocks.1."
    for k in range(64, 104):
        if k < 94:
            scale = 196.0 / counts[(k - 64) % 10]
        elif k == 103:
            scale = 196.0 / counts[3]
        else:
            scale = 196.0 / nsec
        W[b1 + "attn_spatial.qkv.weight"][VO + k, k] = 1.0
        W[b1 + "attn_spatial.proj.weight"][k + 64, k] = scale
    Gc = lambda k: k + 64
    s = 20.0
    unit(1, {Gc(94): 10 * s, Gc(95): -10 * s}, 0.0, {176: 1 / s})
    unit(1, {Gc(94): -10 * s, Gc(95): 10 * s}, 0.0, {177: 1 / s})
    unit(1, {Gc(65): s, Gc(66): -s}, 0.0, {178: 1 / s})
    unit(1, {Gc(65): -s, Gc(66): s}, 0.0, {178: 1 / s})
    unit(1, {Gc(67): s, Gc(82): s}, -s, {179: 1 / s})
    unit(1, {Gc(65): 0.5 * s, Gc(66): 0.5 * s, Gc(64): -s}, 0.0, {180: 1 / s})
    unit(1, {Gc(101): 10 * s, Gc(102): -10 * s}, 0.0, {181: 1 / s})
    unit(1, {Gc(101): -10 * s, Gc(102): 10 * s}, 0.0, {182: 1 / s})

    # ---------------- block 2: cardiac-cycle cavity change ----------------
    b2 = "blocks.2."
    W[b2 + "attn_temporal.qkv.weight"][VO + 167, 167] = 1.0
    W[b2 + "attn_temporal.proj.weight"][200, 167] = 1.0
    unit(2, {167: 5 * s, 200: -5 * s}, 0.0, {201: 1 / s})
    unit(2, {167: -5 * s, 200: 5 * s}, 0.0, {201: 1 / s})

    # ---------------- head: balanced nearest-centroid readout ----------------
    feat = [128, 129, 130, 131, 132, 133, 134, 135,
            138, 146, 142, 143, 147,
            151, 153,
            176, 177, 178, 179, 180, 181, 182, 201]
    proto = np.array([
        [0.80,0.40,0.40,0.80,0.20,0.45,0.30,0.30, 0.10,0.45,0.50,0.30,0.15, 0.30,0.45, 0.10,0.45,0.10,0.30,0.00, 0.05,0.30, 0.25],  # A2C
        [0.70,0.40,0.50,0.70,0.20,0.45,0.55,0.30, 0.15,0.45,0.50,0.35,0.20, 0.35,0.45, 0.15,0.40,0.20,0.25,0.00, 0.10,0.25, 0.25],  # A3C
        [0.35,0.70,0.70,0.40,0.20,0.55,0.65,0.65, 0.55,0.40,0.50,0.30,0.45, 0.40,0.45, 0.10,0.50,0.08,0.10,0.35, 0.05,0.35, 0.20],  # A4C
        [0.50,0.30,0.30,0.80,0.40,0.20,0.20,0.25, 0.40,0.70,0.40,0.40,0.50, 0.60,0.25, 0.30,0.30,0.12,0.50,0.00, 0.15,0.15, 0.30],  # PSAX
        [0.45,0.45,0.45,0.50,0.40,0.20,0.40,0.30, 0.45,0.50,0.50,0.60,0.60, 0.45,0.25, 0.60,0.10,0.10,0.15,0.02, 0.40,0.05, 0.20],  # PLAX
    ], dtype=np.float64)
    sig2 = (proto.std(axis=0) + 0.08) ** 2
    d2 = []
    for a in range(5):
        for b in range(a + 1, 5):
            d2.append(np.sum((proto[a] - proto[b]) ** 2 / sig2))
    tau = 8.0 / float(np.mean(d2))
    pbar = proto.mean(axis=0)
    Wc = tau * (proto - pbar) / sig2                           # class-centered weights
    # prior offset at the mean prototype (nearest-centroid), softened & centered
    a_c = -0.5 * tau * np.sum((proto - pbar) ** 2 / sig2, axis=1)
    a_c = 0.7 * (a_c - a_c.mean())
    # zero net weight per row: uniform feature offsets don't favor any class
    Wc = Wc - Wc.mean(axis=1, keepdims=True)
    # re-center across classes (keeps columns balanced too)
    Wc = Wc - Wc.mean(axis=0, keepdims=True)
    # partial row-norm equalization
    norms = np.linalg.norm(Wc, axis=1)
    gm = float(np.mean(norms))
    Wc = Wc * ((gm / np.maximum(norms, 1e-6)) ** 0.5)[:, None]
    # logit_c = a_c + w_c . (f - pbar)
    bh = a_c - Wc @ pbar
    bh = bh - bh.mean()
    for k, ch in enumerate(feat):
        W["heads.views.weight"][:, ch] = Wc[:, k]
    W["heads.views.bias"][:] = bh

    for k in W:
        W[k] = np.nan_to_num(W[k].astype(np.float32))
    return W
```

<details><summary>Code written: builder.py</summary>

```python
import numpy as np
import math

def build_weights():
    D, FF, T, G, P = 384, 1536, 16, 14, 16
    NL = 12
    W = {}
    W["pos_spatial"] = np.zeros((196, D), np.float32)
    W["pos_temporal"] = np.zeros((T, D), np.float32)
    W["patch_embed.weight"] = np.zeros((D, P * P), np.float32)
    W["patch_embed.bias"] = np.zeros((D,), np.float32)
    for b in range(NL):
        for a in ("attn_temporal", "attn_spatial"):
            W[f"blocks.{b}.{a}.qkv.weight"] = np.zeros((3 * D, D), np.float32)
            W[f"blocks.{b}.{a}.qkv.bias"] = np.zeros((3 * D,), np.float32)
            W[f"blocks.{b}.{a}.proj.weight"] = np.zeros((D, D), np.float32)
            W[f"blocks.{b}.{a}.proj.bias"] = np.zeros((D,), np.float32)
        W[f"blocks.{b}.fc1.weight"] = np.zeros((FF, D), np.float32)
        W[f"blocks.{b}.fc1.bias"] = np.zeros((FF,), np.float32)
        W[f"blocks.{b}.fc2.weight"] = np.zeros((D, FF), np.float32)
        W[f"blocks.{b}.fc2.bias"] = np.zeros((D,), np.float32)
    W["heads.views.weight"] = np.zeros((5, D), np.float32)
    W["heads.views.bias"] = np.zeros((5,), np.float32)

    # ---------------- patch filters (channels 0..9) ----------------
    u, v = np.meshgrid(np.arange(P), np.arange(P), indexing="ij")
    filt = []
    filt.append(np.full((P, P), 1.0 / 256))                                  # 0 mean I
    filt.append(np.where(u < 8, 1.0, -1.0) / 128)                            # 1 Gh
    filt.append(np.where(v < 8, 1.0, -1.0) / 128)                            # 2 Gv
    filt.append(np.where(u > v, 1.0, np.where(u < v, -1.0, 0.0)) / 120)      # 3 diag +45
    s_ = u + v
    filt.append(np.where(s_ < 15, 1.0, np.where(s_ > 15, -1.0, 0.0)) / 120)  # 4 diag -45
    cen = (u >= 4) & (u <= 11) & (v >= 4) & (v <= 11)
    filt.append(np.where(cen, 1.0 / 64, -1.0 / 192))                         # 5 center-surround
    lh = np.zeros((P, P)); lh[6:10, :] = 1.0 / 64; lh[0:4, :] = -1.0 / 128; lh[12:16, :] = -1.0 / 128
    filt.append(lh)                                                          # 6 horizontal line
    filt.append(lh.T.copy())                                                 # 7 vertical line
    filt.append(((-1.0) ** ((u // 2) + (v // 2))) / 256)                     # 8 speckle texture
    r = np.sqrt((u - 7.5) ** 2 + (v - 7.5) ** 2)
    ann = (r >= 4.5) & (r < 7.5); disk = r < 3.0
    arc = np.where(ann, 1.0 / ann.sum(), 0.0) - np.where(disk, 1.0 / disk.sum(), 0.0)
    filt.append(arc)                                                         # 9 arc/ring
    for i, f in enumerate(filt):
        W["patch_embed.weight"][i] = f.reshape(-1)

    # ---------------- positional region indicators ----------------
    SEC = 32
    rr, cc = np.meshgrid(np.arange(G), np.arange(G), indexing="ij")
    y = 16 * rr + 8.0; x = 16 * cc + 8.0
    ang = np.degrees(np.arctan2(np.abs(x - 112.0), y))
    sector = (ang < 38.0) & (y > 20) & (y <= 216)

    def box(r0, r1, c0, c1):
        return (rr >= r0) & (rr <= r1) & (cc >= c0) & (cc <= c1)

    regs = [box(3, 8, 6, 7),           # CC
            box(3, 9, 3, 5),           # LM
            box(3, 9, 8, 10),          # RM
            box(5, 8, 5, 8),           # CTR
            box(1, 3, 4, 9),           # TOP
            box(10, 12, 3, 10),        # BOT
            box(7, 11, 9, 11),         # LR
            box(7, 11, 2, 4),          # LL
            box(3, 10, 3, 10) & ~box(5, 8, 5, 8),  # RING
            box(9, 12, 5, 8)]          # BOTC
    regs = [m & sector for m in regs]
    W["pos_spatial"][:, SEC] = sector.reshape(-1).astype(np.float32)
    for i, m in enumerate(regs):
        W["pos_spatial"][:, 33 + i] = m.reshape(-1).astype(np.float32)
    counts = [max(1, int(m.sum())) for m in regs]
    nsec = max(1, int(sector.sum()))

    VO = 2 * D

    # ---------------- block 0: temporal mean ----------------
    b0 = "blocks.0."
    for src, dst in ((0, 16), (1, 17), (2, 18)):
        W[b0 + "attn_temporal.qkv.weight"][VO + dst, src] = 1.0
        W[b0 + "attn_temporal.proj.weight"][dst, dst] = 1.0

    counters = {}

    def unit(blk, ins, bias, outs):
        j = counters.get(blk, 0); counters[blk] = j + 1
        for ch, w in ins.items():
            W[f"blocks.{blk}.fc1.weight"][j, ch] += w
        W[f"blocks.{blk}.fc1.bias"][j] = bias
        for ch, w in outs.items():
            W[f"blocks.{blk}.fc2.weight"][ch, j] += w

    for i in range(10):
        p = 33 + i
        s, M = 100.0, 150.0
        for a, cf in zip([0.01, 0.04, 0.18, 0.21], [1, -1, -1, 1]):
            unit(0, {16: s, p: M}, -(s * a + M), {64 + i: cf / 0.03 / s})
        s, M = 50.0, 100.0
        for a, cf in zip([0.3, 0.5], [1, -1]):
            unit(0, {16: s, p: M}, -(s * a + M), {74 + i: cf / 0.2 / s})
        s, M = 100.0, 200.0
        unit(0, {0: s, 16: -s, p: M}, -M, {84 + i: 6.0 / s})
        unit(0, {0: -s, 16: s, p: M}, -M, {84 + i: 6.0 / s})
    s, M = 100.0, 150.0
    for a, cf in zip([0.01, 0.04, 0.18, 0.21], [1, -1, -1, 1]):
        unit(0, {0: s, 36: M}, -(s * a + M), {103: cf / 0.03 / s})
    s, M = 50.0, 100.0
    for src, dst in ((1, 94), (2, 95), (3, 96), (4, 97), (8, 98)):
        unit(0, {src: s, SEC: M}, -M, {dst: 1.0 / s})
        unit(0, {src: -s, SEC: M}, -M, {dst: 1.0 / s})
    unit(0, {9: s, SEC: M}, -M, {99: 1.0 / s})
    unit(0, {5: -s, SEC: M}, -M, {100: 1.0 / s})
    unit(0, {6: s, SEC: M}, -M, {101: 1.0 / s})
    unit(0, {7: s, SEC: M}, -M, {102: 1.0 / s})

    # ---------------- block 1: spatial region averaging ----------------
    b1 = "blocks.1."
    for k in range(64, 104):
        if k < 94:
            scale = 196.0 / counts[(k - 64) % 10]
        elif k == 103:
            scale = 196.0 / counts[3]
        else:
            scale = 196.0 / nsec
        W[b1 + "attn_spatial.qkv.weight"][VO + k, k] = 1.0
        W[b1 + "attn_spatial.proj.weight"][k + 64, k] = scale
    Gc = lambda k: k + 64
    s = 20.0
    unit(1, {Gc(94): 10 * s, Gc(95): -10 * s}, 0.0, {176: 1 / s})
    unit(1, {Gc(94): -10 * s, Gc(95): 10 * s}, 0.0, {177: 1 / s})
    unit(1, {Gc(65): s, Gc(66): -s}, 0.0, {178: 1 / s})
    unit(1, {Gc(65): -s, Gc(66): s}, 0.0, {178: 1 / s})
    unit(1, {Gc(67): s, Gc(82): s}, -s, {179: 1 / s})
    unit(1, {Gc(65): 0.5 * s, Gc(66): 0.5 * s, Gc(64): -s}, 0.0, {180: 1 / s})
    unit(1, {Gc(101): 10 * s, Gc(102): -10 * s}, 0.0, {181: 1 / s})
    unit(1, {Gc(101): -10 * s, Gc(102): 10 * s}, 0.0, {182: 1 / s})

    # ---------------- block 2: cardiac-cycle cavity change ----------------
    b2 = "blocks.2."
    W[b2 + "attn_temporal.qkv.weight"][VO + 167, 167] = 1.0
    W[b2 + "attn_temporal.proj.weight"][200, 167] = 1.0
    unit(2, {167: 5 * s, 200: -5 * s}, 0.0, {201: 1 / s})
    unit(2, {167: -5 * s, 200: 5 * s}, 0.0, {201: 1 / s})

    # ---------------- head: balanced nearest-centroid readout ----------------
    feat = [128, 129, 130, 131, 132, 133, 134, 135,
            138, 146, 142, 143, 147,
            151, 153,
            176, 177, 178, 179, 180, 181, 182, 201]
    proto = np.array([
        [0.80,0.40,0.40,0.80,0.20,0.45,0.30,0.30, 0.10,0.45,0.50,0.30,0.15, 0.30,0.45, 0.10,0.45,0.10,0.30,0.00, 0.05,0.30, 0.25],  # A2C
        [0.70,0.40,0.50,0.70,0.20,0.45,0.55,0.30, 0.15,0.45,0.50,0.35,0.20, 0.35,0.45, 0.15,0.40,0.20,0.25,0.00, 0.10,0.25, 0.25],  # A3C
        [0.35,0.70,0.70,0.40,0.20,0.55,0.65,0.65, 0.55,0.40,0.50,0.30,0.45, 0.40,0.45, 0.10,0.50,0.08,0.10,0.35, 0.05,0.35, 0.20],  # A4C
        [0.50,0.30,0.30,0.80,0.40,0.20,0.20,0.25, 0.40,0.70,0.40,0.40,0.50, 0.60,0.25, 0.30,0.30,0.12,0.50,0.00, 0.15,0.15, 0.30],  # PSAX
        [0.45,0.45,0.45,0.50,0.40,0.20,0.40,0.30, 0.45,0.50,0.50,0.60,0.60, 0.45,0.25, 0.60,0.10,0.10,0.15,0.02, 0.40,0.05, 0.20],  # PLAX
    ], dtype=np.float64)
    sig2 = (proto.std(axis=0) + 0.08) ** 2
    d2 = []
    for a in range(5):
        for b in range(a + 1, 5):
            d2.append(np.sum((proto[a] - proto[b]) ** 2 / sig2))
    tau = 8.0 / float(np.mean(d2))
    pbar = proto.mean(axis=0)
    Wc = tau * (proto - pbar) / sig2                           # class-centered weights
    # prior offset at the mean prototype (nearest-centroid), softened & centered
    a_c = -0.5 * tau * np.sum((proto - pbar) ** 2 / sig2, axis=1)
    a_c = 0.7 * (a_c - a_c.mean())
    # zero net weight per row: uniform feature offsets don't favor any class
    Wc = Wc - Wc.mean(axis=1, keepdims=True)
    # re-center across classes (keeps columns balanced too)
    Wc = Wc - Wc.mean(axis=0, keepdims=True)
    # partial row-norm equalization
    norms = np.linalg.norm(Wc, axis=1)
    gm = float(np.mean(norms))
    Wc = Wc * ((gm / np.maximum(norms, 1e-6)) ** 0.5)[:, None]
    # logit_c = a_c + w_c . (f - pbar)
    bh = a_c - Wc @ pbar
    bh = bh - bh.mean()
    for k, ch in enumerate(feat):
        W["heads.views.weight"][:, ch] = Wc[:, k]
    W["heads.views.bias"][:] = bh

    for k in W:
        W[k] = np.nan_to_num(W[k].astype(np.float32))
    return W
```

</details>
