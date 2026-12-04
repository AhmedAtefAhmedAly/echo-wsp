# Programming · loop_fixed_quality · Claude Opus 5.5

|  |  |
|---|---|
| Experiment | loop_fixed_quality |
| Arm / run | opus_20261126T054918Z_29a330 |
| Writer | Claude Opus 5.5 |
| Task | quality |

## Test AUROC by round

The round marked * had the best validation AUROC.

| Test set | Round | AUROC |
|---|---|---|
| quality_camus | 0 | 0.64 |
| quality_camus | 1 | 0.65 |
| quality_camus | 2 | 0.65 |
| quality_camus | 3 | 0.65 |
| quality_camus | 4 * | 0.64 |
| quality_camus | 5 | 0.64 |
| quality_private | 0 | 0.69 |
| quality_private | 1 | 0.69 |
| quality_private | 2 | 0.69 |
| quality_private | 3 | 0.69 |
| quality_private | 4 * | 0.69 |
| quality_private | 5 | 0.69 |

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

The weights are written by hand: a few hand-designed feature channels are computed explicitly and then read out by a balanced linear head. Blocks 2–11 are all zeros, so they pass the residual stream through unchanged. The feature baselines and readout weights come from domain intuition and have not been validated on any data.

**Patch embedding (channels 0–8).** Each patch is projected onto nine fixed filters:
- mean intensity
- left/right, top/bottom and ±45° edge filters
- center-surround (dark cavity vs. bright wall)
- annulus/arc
- fine checkerboard and 2×2-block speckle texture

**Positional encodings (channels 40–42).** These hold normalized row, normalized column, and a binary prior for "inside the ultrasound sector". The prior assumes an apex at the top center, a half-angle of about 40° and a radius of about 215 px.

**Block 0.**
- *Temporal attention* has zero query/key weights, so attention is uniform and it copies each patch's temporal means (intensity and two edge maps).
- *Spatial attention* is also uniform and gives the mean intensity of each frame.
- *MLP* uses pairs of GELU units to approximate absolute values and soft steps. A large negative bias switches these units off outside the sector prior. It produces these in-sector features:
  - edge energy and structure (center-surround plus arc)
  - speckle
  - motion amplitude `|x(t) − mean_t x|` and wall/edge displacement
  - local contrast
  - sector fill, dark-cavity fraction, bright-tissue fraction, saturation
  - signal outside the sector

**Block 1.**
- *Temporal attention* takes the temporal mean of edge energy; the MLP turns it into edge flicker, intended to catch intermittent dropout.
- *Spatial attention* uses column/row-tilted keys to get right-, left-, bottom- and top-weighted mean brightness.
- *MLP* turns the left/right difference into an asymmetry score for lateral wall dropout.

**Readout.** The head adds up the pooled features, each normalized by the in-sector fraction. Each feature is centered on an assumed typical value, so a typical clip scores about zero. The score is split symmetrically: good gets +s/2 and bad gets −s/2.

Signs:
- Edges, contrast, motion, fill, dark cavities and bright tissue push toward **good**.
- Saturation, out-of-sector noise, speckle, flicker and asymmetry push toward **bad**.

```python
import numpy as np
import math

def build_weights():
    D, FF, T, S, L = 384, 1536, 16, 196, 12
    f32 = np.float32
    W = {}
    # ---------------- patch embedding filters ----------------
    r, c = np.mgrid[0:16, 0:16].astype(np.float64)
    def norm_pair(pos, neg):
        f = np.zeros((16, 16))
        f[pos] = 1.0 / pos.sum(); f[neg] = -1.0 / neg.sum()
        return f
    filt = {}
    filt[0] = np.full((16, 16), 1.0 / 256)                       # mean intensity
    filt[1] = norm_pair(c < 8, c >= 8)                            # left-right edge
    filt[2] = norm_pair(r < 8, r >= 8)                            # top-bottom edge (horizontal layers)
    filt[3] = norm_pair(r > c, r < c)                             # 45 deg
    filt[4] = norm_pair(r + c < 15, r + c > 15)                   # 135 deg
    cen = (r >= 4) & (r < 12) & (c >= 4) & (c < 12)
    filt[5] = norm_pair(cen, ~cen)                                # center-surround
    filt[6] = ((-1.0) ** (r + c)) / 256                           # fine speckle texture
    rad = np.sqrt((r - 7.5) ** 2 + (c - 7.5) ** 2)
    ann = (rad >= 3.5) & (rad <= 6.5)
    filt[7] = norm_pair(ann, ~ann)                                # arc / ring
    filt[8] = ((-1.0) ** ((r // 2) + (c // 2))) / 256             # coarse speckle
    pe = np.zeros((D, 256))
    for d, f in filt.items():
        pe[d] = f.reshape(-1)
    W["patch_embed.weight"] = pe
    W["patch_embed.bias"] = np.zeros(D)

    # ---------------- positional encodings ----------------
    ps_ = np.zeros((S, D))
    mask = np.zeros(S)
    for p in range(S):
        gr, gc = divmod(p, 14)
        ps_[p, 40] = gr / 13.0 - 0.5
        ps_[p, 41] = gc / 13.0 - 0.5
        y, x = 16 * gr + 8, 16 * gc + 8
        rr = math.hypot(y, x - 112)
        ang = abs(math.degrees(math.atan2(x - 112, y)))
        inside = 1.0 if (10 < rr < 215 and ang < 40) else 0.0
        mask[p] = inside
        ps_[p, 42] = inside
    W["pos_spatial"] = ps_
    W["pos_temporal"] = np.zeros((T, D))
    psec = mask.mean()

    # ---------------- blocks ----------------
    K = 20.0
    def empty_block():
        return dict(tq=np.zeros((3 * D, D)), tqb=np.zeros(3 * D), tp=np.zeros((D, D)), tpb=np.zeros(D),
                    sq=np.zeros((3 * D, D)), sqb=np.zeros(3 * D), sp=np.zeros((D, D)), spb=np.zeros(D),
                    w1=np.zeros((FF, D)), b1=np.zeros(FF), w2=np.zeros((D, FF)), b2=np.zeros(D), h=0)
    def add_unit(B, coefs, bias, out, oc, gate):
        h = B["h"]; B["h"] += 1
        for d, v in coefs.items():
            B["w1"][h, d] += v
        B["b1"][h] += bias
        if gate == "in":
            B["w1"][h, 42] += K; B["b1"][h] -= K
        elif gate == "out":
            B["w1"][h, 42] -= K
        B["w2"][out, h] += oc
    def add_abs(B, coefs, k, out, scale=1.0, gate="in", offset=0.0):
        add_unit(B, {d: k * v for d, v in coefs.items()}, k * offset, out, scale / k, gate)
        add_unit(B, {d: -k * v for d, v in coefs.items()}, -k * offset, out, scale / k, gate)
    def add_step(B, coefs, thr, k, out, scale=1.0, gate="in"):
        cc = {d: k * v for d, v in coefs.items()}
        add_unit(B, cc, -k * thr + 0.5, out, scale, gate)
        add_unit(B, cc, -k * thr - 0.5, out, -scale, gate)

    blocks = [empty_block() for _ in range(L)]
    V = 2 * D
    # ---- Block 0 ----
    B0 = blocks[0]
    for src, dst in [(0, 10), (1, 11), (2, 12)]:      # temporal means (uniform attention)
        B0["tq"][V + dst, src] = 1.0; B0["tp"][dst, dst] = 1.0
    B0["sq"][V + 20, 0] = 1.0; B0["sp"][20, 20] = 1.0  # frame global mean
    k = 20.0
    for d in (1, 2, 3, 4):
        add_abs(B0, {d: 1.0}, k, 50)                    # edge energy
    add_abs(B0, {5: 1.0}, k, 51); add_abs(B0, {7: 1.0}, k, 51)   # structure
    add_abs(B0, {6: 1.0}, k, 52); add_abs(B0, {8: 1.0}, k, 52)   # speckle
    add_abs(B0, {0: 1.0, 10: -1.0}, k, 53)              # motion amplitude
    add_abs(B0, {2: 1.0, 12: -1.0}, k, 54); add_abs(B0, {1: 1.0, 11: -1.0}, k, 54)  # wall displacement
    add_abs(B0, {0: 1.0, 20: -1.0}, k, 55)              # contrast
    add_step(B0, {10: 1.0}, 0.05, 40.0, 56)             # sector fill
    add_step(B0, {10: 1.0}, 0.02, 40.0, 57, 1.0)        # dark cavity band
    add_step(B0, {10: 1.0}, 0.16, 40.0, 57, -1.0)
    add_step(B0, {10: 1.0}, 0.30, 40.0, 58)             # bright tissue
    add_step(B0, {0: 1.0}, 0.75, 40.0, 59)              # saturation
    add_step(B0, {0: 1.0}, 0.10, 40.0, 60, gate="out")  # signal outside sector
    # ---- Block 1 ----
    B1 = blocks[1]
    B1["tq"][V + 61, 50] = 1.0; B1["tp"][61, 61] = 1.0  # temporal mean of edge energy
    beta = 48.0
    for hd, (pdim, sgn) in enumerate([(41, 1.0), (41, -1.0), (40, 1.0), (40, -1.0)]):
        B1["sqb"][hd * 64] = 1.0
        B1["sq"][D + hd * 64, pdim] = sgn * beta
        B1["sq"][V + hd * 64, 10] = 1.0
    B1["sp"][70, 0] = 1.0; B1["sp"][70, 64] = -1.0      # right - left
    B1["sp"][71, 128] = 1.0; B1["sp"][71, 192] = -1.0   # bottom - top
    add_abs(B1, {70: 1.0}, k, 72, gate=None)            # asymmetry
    add_abs(B1, {50: 1.0, 61: -1.0}, k, 62, gate=None)  # edge flicker

    for i, B in enumerate(blocks):
        p = f"blocks.{i}."
        W[p + "attn_temporal.qkv.weight"] = B["tq"]; W[p + "attn_temporal.qkv.bias"] = B["tqb"]
        W[p + "attn_temporal.proj.weight"] = B["tp"]; W[p + "attn_temporal.proj.bias"] = B["tpb"]
        W[p + "attn_spatial.qkv.weight"] = B["sq"]; W[p + "attn_spatial.qkv.bias"] = B["sqb"]
        W[p + "attn_spatial.proj.weight"] = B["sp"]; W[p + "attn_spatial.proj.bias"] = B["spb"]
        W[p + "fc1.weight"] = B["w1"]; W[p + "fc1.bias"] = B["b1"]
        W[p + "fc2.weight"] = B["w2"]; W[p + "fc2.bias"] = B["b2"]

    # ---------------- head ----------------
    # (dim, weight toward GOOD, baseline of normalized feature, normalizer)
    feats = [(50, 10.0, 0.10, psec), (51, 10.0, 0.05, psec), (52, -5.0, 0.03, psec),
             (53, 25.0, 0.02, psec), (54, 10.0, 0.03, psec), (55, 10.0, 0.10, psec),
             (56, 3.0, 0.85, psec), (57, 2.0, 0.20, psec), (58, 2.0, 0.25, psec),
             (59, -6.0, 0.02, psec), (60, -2.0, 0.05, max(1 - psec, 1e-3)),
             (62, -5.0, 0.03, psec), (72, -8.0, 0.04, 1.0)]
    hw = np.zeros((2, D)); hb = np.zeros(2)
    for d, w, base, nrm in feats:
        hw[0, d] += 0.5 * w / nrm; hw[1, d] -= 0.5 * w / nrm
        hb[0] -= 0.5 * w * base; hb[1] += 0.5 * w * base
    W["heads.quality.weight"] = hw
    W["heads.quality.bias"] = hb

    return {kk: np.ascontiguousarray(np.nan_to_num(v), dtype=f32) for kk, v in W.items()}
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `quality`: balanced accuracy 0.594 (chance 0.500), accuracy 0.594
AUROC of your `bad` probability: 0.668 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.412                          51
bad              0.775                         109
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      33            47
bad                       18            62
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import numpy as np
import math

def build_weights():
    D, FF, T, S, L = 384, 1536, 16, 196, 12
    f32 = np.float32
    W = {}
    # ---------------- patch embedding filters ----------------
    r, c = np.mgrid[0:16, 0:16].astype(np.float64)
    def norm_pair(pos, neg):
        f = np.zeros((16, 16))
        f[pos] = 1.0 / pos.sum(); f[neg] = -1.0 / neg.sum()
        return f
    filt = {}
    filt[0] = np.full((16, 16), 1.0 / 256)                       # mean intensity
    filt[1] = norm_pair(c < 8, c >= 8)                            # left-right edge
    filt[2] = norm_pair(r < 8, r >= 8)                            # top-bottom edge (horizontal layers)
    filt[3] = norm_pair(r > c, r < c)                             # 45 deg
    filt[4] = norm_pair(r + c < 15, r + c > 15)                   # 135 deg
    cen = (r >= 4) & (r < 12) & (c >= 4) & (c < 12)
    filt[5] = norm_pair(cen, ~cen)                                # center-surround
    filt[6] = ((-1.0) ** (r + c)) / 256                           # fine speckle texture
    rad = np.sqrt((r - 7.5) ** 2 + (c - 7.5) ** 2)
    ann = (rad >= 3.5) & (rad <= 6.5)
    filt[7] = norm_pair(ann, ~ann)                                # arc / ring
    filt[8] = ((-1.0) ** ((r // 2) + (c // 2))) / 256             # coarse speckle
    pe = np.zeros((D, 256))
    for d, f in filt.items():
        pe[d] = f.reshape(-1)
    W["patch_embed.weight"] = pe
    W["patch_embed.bias"] = np.zeros(D)

    # ---------------- positional encodings ----------------
    ps_ = np.zeros((S, D))
    mask = np.zeros(S)
    for p in range(S):
        gr, gc = divmod(p, 14)
        ps_[p, 40] = gr / 13.0 - 0.5
        ps_[p, 41] = gc / 13.0 - 0.5
        y, x = 16 * gr + 8, 16 * gc + 8
        rr = math.hypot(y, x - 112)
        ang = abs(math.degrees(math.atan2(x - 112, y)))
        inside = 1.0 if (10 < rr < 215 and ang < 40) else 0.0
        mask[p] = inside
        ps_[p, 42] = inside
    W["pos_spatial"] = ps_
    W["pos_temporal"] = np.zeros((T, D))
    psec = mask.mean()

    # ---------------- blocks ----------------
    K = 20.0
    def empty_block():
        return dict(tq=np.zeros((3 * D, D)), tqb=np.zeros(3 * D), tp=np.zeros((D, D)), tpb=np.zeros(D),
                    sq=np.zeros((3 * D, D)), sqb=np.zeros(3 * D), sp=np.zeros((D, D)), spb=np.zeros(D),
                    w1=np.zeros((FF, D)), b1=np.zeros(FF), w2=np.zeros((D, FF)), b2=np.zeros(D), h=0)
    def add_unit(B, coefs, bias, out, oc, gate):
        h = B["h"]; B["h"] += 1
        for d, v in coefs.items():
            B["w1"][h, d] += v
        B["b1"][h] += bias
        if gate == "in":
            B["w1"][h, 42] += K; B["b1"][h] -= K
        elif gate == "out":
            B["w1"][h, 42] -= K
        B["w2"][out, h] += oc
    def add_abs(B, coefs, k, out, scale=1.0, gate="in", offset=0.0):
        add_unit(B, {d: k * v for d, v in coefs.items()}, k * offset, out, scale / k, gate)
        add_unit(B, {d: -k * v for d, v in coefs.items()}, -k * offset, out, scale / k, gate)
    def add_step(B, coefs, thr, k, out, scale=1.0, gate="in"):
        cc = {d: k * v for d, v in coefs.items()}
        add_unit(B, cc, -k * thr + 0.5, out, scale, gate)
        add_unit(B, cc, -k * thr - 0.5, out, -scale, gate)

    blocks = [empty_block() for _ in range(L)]
    V = 2 * D
    # ---- Block 0 ----
    B0 = blocks[0]
    for src, dst in [(0, 10), (1, 11), (2, 12)]:      # temporal means (uniform attention)
        B0["tq"][V + dst, src] = 1.0; B0["tp"][dst, dst] = 1.0
    B0["sq"][V + 20, 0] = 1.0; B0["sp"][20, 20] = 1.0  # frame global mean
    k = 20.0
    for d in (1, 2, 3, 4):
        add_abs(B0, {d: 1.0}, k, 50)                    # edge energy
    add_abs(B0, {5: 1.0}, k, 51); add_abs(B0, {7: 1.0}, k, 51)   # structure
    add_abs(B0, {6: 1.0}, k, 52); add_abs(B0, {8: 1.0}, k, 52)   # speckle
    add_abs(B0, {0: 1.0, 10: -1.0}, k, 53)              # motion amplitude
    add_abs(B0, {2: 1.0, 12: -1.0}, k, 54); add_abs(B0, {1: 1.0, 11: -1.0}, k, 54)  # wall displacement
    add_abs(B0, {0: 1.0, 20: -1.0}, k, 55)              # contrast
    add_step(B0, {10: 1.0}, 0.05, 40.0, 56)             # sector fill
    add_step(B0, {10: 1.0}, 0.02, 40.0, 57, 1.0)        # dark cavity band
    add_step(B0, {10: 1.0}, 0.16, 40.0, 57, -1.0)
    add_step(B0, {10: 1.0}, 0.30, 40.0, 58)             # bright tissue
    add_step(B0, {0: 1.0}, 0.75, 40.0, 59)              # saturation
    add_step(B0, {0: 1.0}, 0.10, 40.0, 60, gate="out")  # signal outside sector
    # ---- Block 1 ----
    B1 = blocks[1]
    B1["tq"][V + 61, 50] = 1.0; B1["tp"][61, 61] = 1.0  # temporal mean of edge energy
    beta = 48.0
    for hd, (pdim, sgn) in enumerate([(41, 1.0), (41, -1.0), (40, 1.0), (40, -1.0)]):
        B1["sqb"][hd * 64] = 1.0
        B1["sq"][D + hd * 64, pdim] = sgn * beta
        B1["sq"][V + hd * 64, 10] = 1.0
    B1["sp"][70, 0] = 1.0; B1["sp"][70, 64] = -1.0      # right - left
    B1["sp"][71, 128] = 1.0; B1["sp"][71, 192] = -1.0   # bottom - top
    add_abs(B1, {70: 1.0}, k, 72, gate=None)            # asymmetry
    add_abs(B1, {50: 1.0, 61: -1.0}, k, 62, gate=None)  # edge flicker

    for i, B in enumerate(blocks):
        p = f"blocks.{i}."
        W[p + "attn_temporal.qkv.weight"] = B["tq"]; W[p + "attn_temporal.qkv.bias"] = B["tqb"]
        W[p + "attn_temporal.proj.weight"] = B["tp"]; W[p + "attn_temporal.proj.bias"] = B["tpb"]
        W[p + "attn_spatial.qkv.weight"] = B["sq"]; W[p + "attn_spatial.qkv.bias"] = B["sqb"]
        W[p + "attn_spatial.proj.weight"] = B["sp"]; W[p + "attn_spatial.proj.bias"] = B["spb"]
        W[p + "fc1.weight"] = B["w1"]; W[p + "fc1.bias"] = B["b1"]
        W[p + "fc2.weight"] = B["w2"]; W[p + "fc2.bias"] = B["b2"]

    # ---------------- head ----------------
    # (dim, weight toward GOOD, baseline of normalized feature, normalizer)
    feats = [(50, 10.0, 0.10, psec), (51, 10.0, 0.05, psec), (52, -5.0, 0.03, psec),
             (53, 25.0, 0.02, psec), (54, 10.0, 0.03, psec), (55, 10.0, 0.10, psec),
             (56, 3.0, 0.85, psec), (57, 2.0, 0.20, psec), (58, 2.0, 0.25, psec),
             (59, -6.0, 0.02, psec), (60, -2.0, 0.05, max(1 - psec, 1e-3)),
             (62, -5.0, 0.03, psec), (72, -8.0, 0.04, 1.0)]
    hw = np.zeros((2, D)); hb = np.zeros(2)
    for d, w, base, nrm in feats:
        hw[0, d] += 0.5 * w / nrm; hw[1, d] -= 0.5 * w / nrm
        hb[0] -= 0.5 * w * base; hb[1] += 0.5 * w * base
    W["heads.quality.weight"] = hw
    W["heads.quality.bias"] = hb

    return {kk: np.ascontiguousarray(np.nan_to_num(v), dtype=f32) for kk, v in W.items()}
```

</details>

## Round 1

<details><summary>Prompt</summary>

Results of round 0 (you have 5 more revision(s) after this one).

We ran the network from your last reply on 160 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `quality`: balanced accuracy 0.594 (chance 0.500), accuracy 0.594
AUROC of your `bad` probability: 0.668 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.412                          51
bad              0.775                         109
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      33            47
bad                       18            62

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

Round 0 gave AUROC 0.668, but the decision threshold was off: 109 of 160 clips were called bad. Good-class recall was only 0.41.

What changed in this revision:

- **Threshold shift.** I added a +0.5 shift toward good to the score (good logit +0.25, bad logit −0.25). The 0.5 is an estimate of how far the threshold needs to move, not a measured value.
- **Speculative penalties reduced.** These features rest on weaker assumptions about what bad clips look like, so I down-weighted them:
  - speckle: −5 → −3
  - out-of-sector signal: −2 → −1
  - edge flicker: −5 → −2
  - left/right asymmetry: −8 → −4
- **Unchanged.** Edge, structure, motion and contrast features keep their weights; they should drive most of the ranking.

```python
import numpy as np
import math

def build_weights():
    D, FF, T, S, L = 384, 1536, 16, 196, 12
    f32 = np.float32
    W = {}
    r, c = np.mgrid[0:16, 0:16].astype(np.float64)
    def norm_pair(pos, neg):
        f = np.zeros((16, 16))
        f[pos] = 1.0 / pos.sum(); f[neg] = -1.0 / neg.sum()
        return f
    filt = {}
    filt[0] = np.full((16, 16), 1.0 / 256)
    filt[1] = norm_pair(c < 8, c >= 8)
    filt[2] = norm_pair(r < 8, r >= 8)
    filt[3] = norm_pair(r > c, r < c)
    filt[4] = norm_pair(r + c < 15, r + c > 15)
    cen = (r >= 4) & (r < 12) & (c >= 4) & (c < 12)
    filt[5] = norm_pair(cen, ~cen)
    filt[6] = ((-1.0) ** (r + c)) / 256
    rad = np.sqrt((r - 7.5) ** 2 + (c - 7.5) ** 2)
    ann = (rad >= 3.5) & (rad <= 6.5)
    filt[7] = norm_pair(ann, ~ann)
    filt[8] = ((-1.0) ** ((r // 2) + (c // 2))) / 256
    pe = np.zeros((D, 256))
    for d, f in filt.items():
        pe[d] = f.reshape(-1)
    W["patch_embed.weight"] = pe
    W["patch_embed.bias"] = np.zeros(D)

    ps_ = np.zeros((S, D))
    mask = np.zeros(S)
    for p in range(S):
        gr, gc = divmod(p, 14)
        ps_[p, 40] = gr / 13.0 - 0.5
        ps_[p, 41] = gc / 13.0 - 0.5
        y, x = 16 * gr + 8, 16 * gc + 8
        rr = math.hypot(y, x - 112)
        ang = abs(math.degrees(math.atan2(x - 112, y)))
        inside = 1.0 if (10 < rr < 215 and ang < 40) else 0.0
        mask[p] = inside
        ps_[p, 42] = inside
    W["pos_spatial"] = ps_
    W["pos_temporal"] = np.zeros((T, D))
    psec = mask.mean()

    K = 20.0
    def empty_block():
        return dict(tq=np.zeros((3 * D, D)), tqb=np.zeros(3 * D), tp=np.zeros((D, D)), tpb=np.zeros(D),
                    sq=np.zeros((3 * D, D)), sqb=np.zeros(3 * D), sp=np.zeros((D, D)), spb=np.zeros(D),
                    w1=np.zeros((FF, D)), b1=np.zeros(FF), w2=np.zeros((D, FF)), b2=np.zeros(D), h=0)
    def add_unit(B, coefs, bias, out, oc, gate):
        h = B["h"]; B["h"] += 1
        for d, v in coefs.items():
            B["w1"][h, d] += v
        B["b1"][h] += bias
        if gate == "in":
            B["w1"][h, 42] += K; B["b1"][h] -= K
        elif gate == "out":
            B["w1"][h, 42] -= K
        B["w2"][out, h] += oc
    def add_abs(B, coefs, k, out, scale=1.0, gate="in", offset=0.0):
        add_unit(B, {d: k * v for d, v in coefs.items()}, k * offset, out, scale / k, gate)
        add_unit(B, {d: -k * v for d, v in coefs.items()}, -k * offset, out, scale / k, gate)
    def add_step(B, coefs, thr, k, out, scale=1.0, gate="in"):
        cc = {d: k * v for d, v in coefs.items()}
        add_unit(B, cc, -k * thr + 0.5, out, scale, gate)
        add_unit(B, cc, -k * thr - 0.5, out, -scale, gate)

    blocks = [empty_block() for _ in range(L)]
    V = 2 * D
    B0 = blocks[0]
    for src, dst in [(0, 10), (1, 11), (2, 12)]:
        B0["tq"][V + dst, src] = 1.0; B0["tp"][dst, dst] = 1.0
    B0["sq"][V + 20, 0] = 1.0; B0["sp"][20, 20] = 1.0
    k = 20.0
    for d in (1, 2, 3, 4):
        add_abs(B0, {d: 1.0}, k, 50)
    add_abs(B0, {5: 1.0}, k, 51); add_abs(B0, {7: 1.0}, k, 51)
    add_abs(B0, {6: 1.0}, k, 52); add_abs(B0, {8: 1.0}, k, 52)
    add_abs(B0, {0: 1.0, 10: -1.0}, k, 53)
    add_abs(B0, {2: 1.0, 12: -1.0}, k, 54); add_abs(B0, {1: 1.0, 11: -1.0}, k, 54)
    add_abs(B0, {0: 1.0, 20: -1.0}, k, 55)
    add_step(B0, {10: 1.0}, 0.05, 40.0, 56)
    add_step(B0, {10: 1.0}, 0.02, 40.0, 57, 1.0)
    add_step(B0, {10: 1.0}, 0.16, 40.0, 57, -1.0)
    add_step(B0, {10: 1.0}, 0.30, 40.0, 58)
    add_step(B0, {0: 1.0}, 0.75, 40.0, 59)
    add_step(B0, {0: 1.0}, 0.10, 40.0, 60, gate="out")
    B1 = blocks[1]
    B1["tq"][V + 61, 50] = 1.0; B1["tp"][61, 61] = 1.0
    beta = 48.0
    for hd, (pdim, sgn) in enumerate([(41, 1.0), (41, -1.0), (40, 1.0), (40, -1.0)]):
        B1["sqb"][hd * 64] = 1.0
        B1["sq"][D + hd * 64, pdim] = sgn * beta
        B1["sq"][V + hd * 64, 10] = 1.0
    B1["sp"][70, 0] = 1.0; B1["sp"][70, 64] = -1.0
    B1["sp"][71, 128] = 1.0; B1["sp"][71, 192] = -1.0
    add_abs(B1, {70: 1.0}, k, 72, gate=None)
    add_abs(B1, {50: 1.0, 61: -1.0}, k, 62, gate=None)

    for i, B in enumerate(blocks):
        p = f"blocks.{i}."
        W[p + "attn_temporal.qkv.weight"] = B["tq"]; W[p + "attn_temporal.qkv.bias"] = B["tqb"]
        W[p + "attn_temporal.proj.weight"] = B["tp"]; W[p + "attn_temporal.proj.bias"] = B["tpb"]
        W[p + "attn_spatial.qkv.weight"] = B["sq"]; W[p + "attn_spatial.qkv.bias"] = B["sqb"]
        W[p + "attn_spatial.proj.weight"] = B["sp"]; W[p + "attn_spatial.proj.bias"] = B["spb"]
        W[p + "fc1.weight"] = B["w1"]; W[p + "fc1.bias"] = B["b1"]
        W[p + "fc2.weight"] = B["w2"]; W[p + "fc2.bias"] = B["b2"]

    feats = [(50, 10.0, 0.10, psec), (51, 10.0, 0.05, psec), (52, -3.0, 0.03, psec),
             (53, 25.0, 0.02, psec), (54, 10.0, 0.03, psec), (55, 10.0, 0.10, psec),
             (56, 3.0, 0.85, psec), (57, 2.0, 0.20, psec), (58, 2.0, 0.25, psec),
             (59, -6.0, 0.02, psec), (60, -1.0, 0.05, max(1 - psec, 1e-3)),
             (62, -2.0, 0.03, psec), (72, -4.0, 0.04, 1.0)]
    shift = 0.5  # recalibrate threshold toward 'good'
    hw = np.zeros((2, D)); hb = np.zeros(2)
    for d, w, base, nrm in feats:
        hw[0, d] += 0.5 * w / nrm; hw[1, d] -= 0.5 * w / nrm
        hb[0] -= 0.5 * w * base; hb[1] += 0.5 * w * base
    hb[0] += 0.5 * shift; hb[1] -= 0.5 * shift
    W["heads.quality.weight"] = hw
    W["heads.quality.bias"] = hb

    return {kk: np.ascontiguousarray(np.nan_to_num(v), dtype=f32) for kk, v in W.items()}
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `quality`: balanced accuracy 0.625 (chance 0.500), accuracy 0.625
AUROC of your `bad` probability: 0.670 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.512                          62
bad              0.738                          98
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      41            39
bad                       21            59
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import numpy as np
import math

def build_weights():
    D, FF, T, S, L = 384, 1536, 16, 196, 12
    f32 = np.float32
    W = {}
    r, c = np.mgrid[0:16, 0:16].astype(np.float64)
    def norm_pair(pos, neg):
        f = np.zeros((16, 16))
        f[pos] = 1.0 / pos.sum(); f[neg] = -1.0 / neg.sum()
        return f
    filt = {}
    filt[0] = np.full((16, 16), 1.0 / 256)
    filt[1] = norm_pair(c < 8, c >= 8)
    filt[2] = norm_pair(r < 8, r >= 8)
    filt[3] = norm_pair(r > c, r < c)
    filt[4] = norm_pair(r + c < 15, r + c > 15)
    cen = (r >= 4) & (r < 12) & (c >= 4) & (c < 12)
    filt[5] = norm_pair(cen, ~cen)
    filt[6] = ((-1.0) ** (r + c)) / 256
    rad = np.sqrt((r - 7.5) ** 2 + (c - 7.5) ** 2)
    ann = (rad >= 3.5) & (rad <= 6.5)
    filt[7] = norm_pair(ann, ~ann)
    filt[8] = ((-1.0) ** ((r // 2) + (c // 2))) / 256
    pe = np.zeros((D, 256))
    for d, f in filt.items():
        pe[d] = f.reshape(-1)
    W["patch_embed.weight"] = pe
    W["patch_embed.bias"] = np.zeros(D)

    ps_ = np.zeros((S, D))
    mask = np.zeros(S)
    for p in range(S):
        gr, gc = divmod(p, 14)
        ps_[p, 40] = gr / 13.0 - 0.5
        ps_[p, 41] = gc / 13.0 - 0.5
        y, x = 16 * gr + 8, 16 * gc + 8
        rr = math.hypot(y, x - 112)
        ang = abs(math.degrees(math.atan2(x - 112, y)))
        inside = 1.0 if (10 < rr < 215 and ang < 40) else 0.0
        mask[p] = inside
        ps_[p, 42] = inside
    W["pos_spatial"] = ps_
    W["pos_temporal"] = np.zeros((T, D))
    psec = mask.mean()

    K = 20.0
    def empty_block():
        return dict(tq=np.zeros((3 * D, D)), tqb=np.zeros(3 * D), tp=np.zeros((D, D)), tpb=np.zeros(D),
                    sq=np.zeros((3 * D, D)), sqb=np.zeros(3 * D), sp=np.zeros((D, D)), spb=np.zeros(D),
                    w1=np.zeros((FF, D)), b1=np.zeros(FF), w2=np.zeros((D, FF)), b2=np.zeros(D), h=0)
    def add_unit(B, coefs, bias, out, oc, gate):
        h = B["h"]; B["h"] += 1
        for d, v in coefs.items():
            B["w1"][h, d] += v
        B["b1"][h] += bias
        if gate == "in":
            B["w1"][h, 42] += K; B["b1"][h] -= K
        elif gate == "out":
            B["w1"][h, 42] -= K
        B["w2"][out, h] += oc
    def add_abs(B, coefs, k, out, scale=1.0, gate="in", offset=0.0):
        add_unit(B, {d: k * v for d, v in coefs.items()}, k * offset, out, scale / k, gate)
        add_unit(B, {d: -k * v for d, v in coefs.items()}, -k * offset, out, scale / k, gate)
    def add_step(B, coefs, thr, k, out, scale=1.0, gate="in"):
        cc = {d: k * v for d, v in coefs.items()}
        add_unit(B, cc, -k * thr + 0.5, out, scale, gate)
        add_unit(B, cc, -k * thr - 0.5, out, -scale, gate)

    blocks = [empty_block() for _ in range(L)]
    V = 2 * D
    B0 = blocks[0]
    for src, dst in [(0, 10), (1, 11), (2, 12)]:
        B0["tq"][V + dst, src] = 1.0; B0["tp"][dst, dst] = 1.0
    B0["sq"][V + 20, 0] = 1.0; B0["sp"][20, 20] = 1.0
    k = 20.0
    for d in (1, 2, 3, 4):
        add_abs(B0, {d: 1.0}, k, 50)
    add_abs(B0, {5: 1.0}, k, 51); add_abs(B0, {7: 1.0}, k, 51)
    add_abs(B0, {6: 1.0}, k, 52); add_abs(B0, {8: 1.0}, k, 52)
    add_abs(B0, {0: 1.0, 10: -1.0}, k, 53)
    add_abs(B0, {2: 1.0, 12: -1.0}, k, 54); add_abs(B0, {1: 1.0, 11: -1.0}, k, 54)
    add_abs(B0, {0: 1.0, 20: -1.0}, k, 55)
    add_step(B0, {10: 1.0}, 0.05, 40.0, 56)
    add_step(B0, {10: 1.0}, 0.02, 40.0, 57, 1.0)
    add_step(B0, {10: 1.0}, 0.16, 40.0, 57, -1.0)
    add_step(B0, {10: 1.0}, 0.30, 40.0, 58)
    add_step(B0, {0: 1.0}, 0.75, 40.0, 59)
    add_step(B0, {0: 1.0}, 0.10, 40.0, 60, gate="out")
    B1 = blocks[1]
    B1["tq"][V + 61, 50] = 1.0; B1["tp"][61, 61] = 1.0
    beta = 48.0
    for hd, (pdim, sgn) in enumerate([(41, 1.0), (41, -1.0), (40, 1.0), (40, -1.0)]):
        B1["sqb"][hd * 64] = 1.0
        B1["sq"][D + hd * 64, pdim] = sgn * beta
        B1["sq"][V + hd * 64, 10] = 1.0
    B1["sp"][70, 0] = 1.0; B1["sp"][70, 64] = -1.0
    B1["sp"][71, 128] = 1.0; B1["sp"][71, 192] = -1.0
    add_abs(B1, {70: 1.0}, k, 72, gate=None)
    add_abs(B1, {50: 1.0, 61: -1.0}, k, 62, gate=None)

    for i, B in enumerate(blocks):
        p = f"blocks.{i}."
        W[p + "attn_temporal.qkv.weight"] = B["tq"]; W[p + "attn_temporal.qkv.bias"] = B["tqb"]
        W[p + "attn_temporal.proj.weight"] = B["tp"]; W[p + "attn_temporal.proj.bias"] = B["tpb"]
        W[p + "attn_spatial.qkv.weight"] = B["sq"]; W[p + "attn_spatial.qkv.bias"] = B["sqb"]
        W[p + "attn_spatial.proj.weight"] = B["sp"]; W[p + "attn_spatial.proj.bias"] = B["spb"]
        W[p + "fc1.weight"] = B["w1"]; W[p + "fc1.bias"] = B["b1"]
        W[p + "fc2.weight"] = B["w2"]; W[p + "fc2.bias"] = B["b2"]

    feats = [(50, 10.0, 0.10, psec), (51, 10.0, 0.05, psec), (52, -3.0, 0.03, psec),
             (53, 25.0, 0.02, psec), (54, 10.0, 0.03, psec), (55, 10.0, 0.10, psec),
             (56, 3.0, 0.85, psec), (57, 2.0, 0.20, psec), (58, 2.0, 0.25, psec),
             (59, -6.0, 0.02, psec), (60, -1.0, 0.05, max(1 - psec, 1e-3)),
             (62, -2.0, 0.03, psec), (72, -4.0, 0.04, 1.0)]
    shift = 0.5  # recalibrate threshold toward 'good'
    hw = np.zeros((2, D)); hb = np.zeros(2)
    for d, w, base, nrm in feats:
        hw[0, d] += 0.5 * w / nrm; hw[1, d] -= 0.5 * w / nrm
        hb[0] -= 0.5 * w * base; hb[1] += 0.5 * w * base
    hb[0] += 0.5 * shift; hb[1] -= 0.5 * shift
    W["heads.quality.weight"] = hw
    W["heads.quality.bias"] = hb

    return {kk: np.ascontiguousarray(np.nan_to_num(v), dtype=f32) for kk, v in W.items()}
```

</details>

## Round 2

<details><summary>Prompt</summary>

Results of round 1 (you have 4 more revision(s) after this one).

We ran the network from your last reply on 160 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `quality`: balanced accuracy 0.625 (chance 0.500), accuracy 0.625
AUROC of your `bad` probability: 0.670 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.512                          62
bad              0.738                          98
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      41            39
bad                       21            59

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

Round 1 moved 11 clips (98 called bad, down from 109) and AUROC barely changed (0.670 vs 0.668). So the ranking is stable and the remaining error is mostly threshold placement.

To balance the two classes, about 18 more clips need to cross the threshold. A +0.5 shift moved 11, so I raised the total shift toward good from 0.5 to 1.3. That figure assumes the score spread is roughly even near the threshold; it is not measured. Everything else is unchanged, so this round only tests calibration.

```python
import numpy as np
import math

def build_weights():
    D, FF, T, S, L = 384, 1536, 16, 196, 12
    f32 = np.float32
    W = {}
    r, c = np.mgrid[0:16, 0:16].astype(np.float64)
    def norm_pair(pos, neg):
        f = np.zeros((16, 16))
        f[pos] = 1.0 / pos.sum(); f[neg] = -1.0 / neg.sum()
        return f
    filt = {}
    filt[0] = np.full((16, 16), 1.0 / 256)
    filt[1] = norm_pair(c < 8, c >= 8)
    filt[2] = norm_pair(r < 8, r >= 8)
    filt[3] = norm_pair(r > c, r < c)
    filt[4] = norm_pair(r + c < 15, r + c > 15)
    cen = (r >= 4) & (r < 12) & (c >= 4) & (c < 12)
    filt[5] = norm_pair(cen, ~cen)
    filt[6] = ((-1.0) ** (r + c)) / 256
    rad = np.sqrt((r - 7.5) ** 2 + (c - 7.5) ** 2)
    ann = (rad >= 3.5) & (rad <= 6.5)
    filt[7] = norm_pair(ann, ~ann)
    filt[8] = ((-1.0) ** ((r // 2) + (c // 2))) / 256
    pe = np.zeros((D, 256))
    for d, f in filt.items():
        pe[d] = f.reshape(-1)
    W["patch_embed.weight"] = pe
    W["patch_embed.bias"] = np.zeros(D)

    ps_ = np.zeros((S, D))
    mask = np.zeros(S)
    for p in range(S):
        gr, gc = divmod(p, 14)
        ps_[p, 40] = gr / 13.0 - 0.5
        ps_[p, 41] = gc / 13.0 - 0.5
        y, x = 16 * gr + 8, 16 * gc + 8
        rr = math.hypot(y, x - 112)
        ang = abs(math.degrees(math.atan2(x - 112, y)))
        inside = 1.0 if (10 < rr < 215 and ang < 40) else 0.0
        mask[p] = inside
        ps_[p, 42] = inside
    W["pos_spatial"] = ps_
    W["pos_temporal"] = np.zeros((T, D))
    psec = mask.mean()

    K = 20.0
    def empty_block():
        return dict(tq=np.zeros((3 * D, D)), tqb=np.zeros(3 * D), tp=np.zeros((D, D)), tpb=np.zeros(D),
                    sq=np.zeros((3 * D, D)), sqb=np.zeros(3 * D), sp=np.zeros((D, D)), spb=np.zeros(D),
                    w1=np.zeros((FF, D)), b1=np.zeros(FF), w2=np.zeros((D, FF)), b2=np.zeros(D), h=0)
    def add_unit(B, coefs, bias, out, oc, gate):
        h = B["h"]; B["h"] += 1
        for d, v in coefs.items():
            B["w1"][h, d] += v
        B["b1"][h] += bias
        if gate == "in":
            B["w1"][h, 42] += K; B["b1"][h] -= K
        elif gate == "out":
            B["w1"][h, 42] -= K
        B["w2"][out, h] += oc
    def add_abs(B, coefs, k, out, scale=1.0, gate="in", offset=0.0):
        add_unit(B, {d: k * v for d, v in coefs.items()}, k * offset, out, scale / k, gate)
        add_unit(B, {d: -k * v for d, v in coefs.items()}, -k * offset, out, scale / k, gate)
    def add_step(B, coefs, thr, k, out, scale=1.0, gate="in"):
        cc = {d: k * v for d, v in coefs.items()}
        add_unit(B, cc, -k * thr + 0.5, out, scale, gate)
        add_unit(B, cc, -k * thr - 0.5, out, -scale, gate)

    blocks = [empty_block() for _ in range(L)]
    V = 2 * D
    B0 = blocks[0]
    for src, dst in [(0, 10), (1, 11), (2, 12)]:
        B0["tq"][V + dst, src] = 1.0; B0["tp"][dst, dst] = 1.0
    B0["sq"][V + 20, 0] = 1.0; B0["sp"][20, 20] = 1.0
    k = 20.0
    for d in (1, 2, 3, 4):
        add_abs(B0, {d: 1.0}, k, 50)
    add_abs(B0, {5: 1.0}, k, 51); add_abs(B0, {7: 1.0}, k, 51)
    add_abs(B0, {6: 1.0}, k, 52); add_abs(B0, {8: 1.0}, k, 52)
    add_abs(B0, {0: 1.0, 10: -1.0}, k, 53)
    add_abs(B0, {2: 1.0, 12: -1.0}, k, 54); add_abs(B0, {1: 1.0, 11: -1.0}, k, 54)
    add_abs(B0, {0: 1.0, 20: -1.0}, k, 55)
    add_step(B0, {10: 1.0}, 0.05, 40.0, 56)
    add_step(B0, {10: 1.0}, 0.02, 40.0, 57, 1.0)
    add_step(B0, {10: 1.0}, 0.16, 40.0, 57, -1.0)
    add_step(B0, {10: 1.0}, 0.30, 40.0, 58)
    add_step(B0, {0: 1.0}, 0.75, 40.0, 59)
    add_step(B0, {0: 1.0}, 0.10, 40.0, 60, gate="out")
    B1 = blocks[1]
    B1["tq"][V + 61, 50] = 1.0; B1["tp"][61, 61] = 1.0
    beta = 48.0
    for hd, (pdim, sgn) in enumerate([(41, 1.0), (41, -1.0), (40, 1.0), (40, -1.0)]):
        B1["sqb"][hd * 64] = 1.0
        B1["sq"][D + hd * 64, pdim] = sgn * beta
        B1["sq"][V + hd * 64, 10] = 1.0
    B1["sp"][70, 0] = 1.0; B1["sp"][70, 64] = -1.0
    B1["sp"][71, 128] = 1.0; B1["sp"][71, 192] = -1.0
    add_abs(B1, {70: 1.0}, k, 72, gate=None)
    add_abs(B1, {50: 1.0, 61: -1.0}, k, 62, gate=None)

    for i, B in enumerate(blocks):
        p = f"blocks.{i}."
        W[p + "attn_temporal.qkv.weight"] = B["tq"]; W[p + "attn_temporal.qkv.bias"] = B["tqb"]
        W[p + "attn_temporal.proj.weight"] = B["tp"]; W[p + "attn_temporal.proj.bias"] = B["tpb"]
        W[p + "attn_spatial.qkv.weight"] = B["sq"]; W[p + "attn_spatial.qkv.bias"] = B["sqb"]
        W[p + "attn_spatial.proj.weight"] = B["sp"]; W[p + "attn_spatial.proj.bias"] = B["spb"]
        W[p + "fc1.weight"] = B["w1"]; W[p + "fc1.bias"] = B["b1"]
        W[p + "fc2.weight"] = B["w2"]; W[p + "fc2.bias"] = B["b2"]

    feats = [(50, 10.0, 0.10, psec), (51, 10.0, 0.05, psec), (52, -3.0, 0.03, psec),
             (53, 25.0, 0.02, psec), (54, 10.0, 0.03, psec), (55, 10.0, 0.10, psec),
             (56, 3.0, 0.85, psec), (57, 2.0, 0.20, psec), (58, 2.0, 0.25, psec),
             (59, -6.0, 0.02, psec), (60, -1.0, 0.05, max(1 - psec, 1e-3)),
             (62, -2.0, 0.03, psec), (72, -4.0, 0.04, 1.0)]
    shift = 1.3  # threshold recalibration toward 'good'
    hw = np.zeros((2, D)); hb = np.zeros(2)
    for d, w, base, nrm in feats:
        hw[0, d] += 0.5 * w / nrm; hw[1, d] -= 0.5 * w / nrm
        hb[0] -= 0.5 * w * base; hb[1] += 0.5 * w * base
    hb[0] += 0.5 * shift; hb[1] -= 0.5 * shift
    W["heads.quality.weight"] = hw
    W["heads.quality.bias"] = hb

    return {kk: np.ascontiguousarray(np.nan_to_num(v), dtype=f32) for kk, v in W.items()}
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `quality`: balanced accuracy 0.588 (chance 0.500), accuracy 0.588
AUROC of your `bad` probability: 0.670 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.725                         102
bad              0.450                          58
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      58            22
bad                       44            36
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import numpy as np
import math

def build_weights():
    D, FF, T, S, L = 384, 1536, 16, 196, 12
    f32 = np.float32
    W = {}
    r, c = np.mgrid[0:16, 0:16].astype(np.float64)
    def norm_pair(pos, neg):
        f = np.zeros((16, 16))
        f[pos] = 1.0 / pos.sum(); f[neg] = -1.0 / neg.sum()
        return f
    filt = {}
    filt[0] = np.full((16, 16), 1.0 / 256)
    filt[1] = norm_pair(c < 8, c >= 8)
    filt[2] = norm_pair(r < 8, r >= 8)
    filt[3] = norm_pair(r > c, r < c)
    filt[4] = norm_pair(r + c < 15, r + c > 15)
    cen = (r >= 4) & (r < 12) & (c >= 4) & (c < 12)
    filt[5] = norm_pair(cen, ~cen)
    filt[6] = ((-1.0) ** (r + c)) / 256
    rad = np.sqrt((r - 7.5) ** 2 + (c - 7.5) ** 2)
    ann = (rad >= 3.5) & (rad <= 6.5)
    filt[7] = norm_pair(ann, ~ann)
    filt[8] = ((-1.0) ** ((r // 2) + (c // 2))) / 256
    pe = np.zeros((D, 256))
    for d, f in filt.items():
        pe[d] = f.reshape(-1)
    W["patch_embed.weight"] = pe
    W["patch_embed.bias"] = np.zeros(D)

    ps_ = np.zeros((S, D))
    mask = np.zeros(S)
    for p in range(S):
        gr, gc = divmod(p, 14)
        ps_[p, 40] = gr / 13.0 - 0.5
        ps_[p, 41] = gc / 13.0 - 0.5
        y, x = 16 * gr + 8, 16 * gc + 8
        rr = math.hypot(y, x - 112)
        ang = abs(math.degrees(math.atan2(x - 112, y)))
        inside = 1.0 if (10 < rr < 215 and ang < 40) else 0.0
        mask[p] = inside
        ps_[p, 42] = inside
    W["pos_spatial"] = ps_
    W["pos_temporal"] = np.zeros((T, D))
    psec = mask.mean()

    K = 20.0
    def empty_block():
        return dict(tq=np.zeros((3 * D, D)), tqb=np.zeros(3 * D), tp=np.zeros((D, D)), tpb=np.zeros(D),
                    sq=np.zeros((3 * D, D)), sqb=np.zeros(3 * D), sp=np.zeros((D, D)), spb=np.zeros(D),
                    w1=np.zeros((FF, D)), b1=np.zeros(FF), w2=np.zeros((D, FF)), b2=np.zeros(D), h=0)
    def add_unit(B, coefs, bias, out, oc, gate):
        h = B["h"]; B["h"] += 1
        for d, v in coefs.items():
            B["w1"][h, d] += v
        B["b1"][h] += bias
        if gate == "in":
            B["w1"][h, 42] += K; B["b1"][h] -= K
        elif gate == "out":
            B["w1"][h, 42] -= K
        B["w2"][out, h] += oc
    def add_abs(B, coefs, k, out, scale=1.0, gate="in", offset=0.0):
        add_unit(B, {d: k * v for d, v in coefs.items()}, k * offset, out, scale / k, gate)
        add_unit(B, {d: -k * v for d, v in coefs.items()}, -k * offset, out, scale / k, gate)
    def add_step(B, coefs, thr, k, out, scale=1.0, gate="in"):
        cc = {d: k * v for d, v in coefs.items()}
        add_unit(B, cc, -k * thr + 0.5, out, scale, gate)
        add_unit(B, cc, -k * thr - 0.5, out, -scale, gate)

    blocks = [empty_block() for _ in range(L)]
    V = 2 * D
    B0 = blocks[0]
    for src, dst in [(0, 10), (1, 11), (2, 12)]:
        B0["tq"][V + dst, src] = 1.0; B0["tp"][dst, dst] = 1.0
    B0["sq"][V + 20, 0] = 1.0; B0["sp"][20, 20] = 1.0
    k = 20.0
    for d in (1, 2, 3, 4):
        add_abs(B0, {d: 1.0}, k, 50)
    add_abs(B0, {5: 1.0}, k, 51); add_abs(B0, {7: 1.0}, k, 51)
    add_abs(B0, {6: 1.0}, k, 52); add_abs(B0, {8: 1.0}, k, 52)
    add_abs(B0, {0: 1.0, 10: -1.0}, k, 53)
    add_abs(B0, {2: 1.0, 12: -1.0}, k, 54); add_abs(B0, {1: 1.0, 11: -1.0}, k, 54)
    add_abs(B0, {0: 1.0, 20: -1.0}, k, 55)
    add_step(B0, {10: 1.0}, 0.05, 40.0, 56)
    add_step(B0, {10: 1.0}, 0.02, 40.0, 57, 1.0)
    add_step(B0, {10: 1.0}, 0.16, 40.0, 57, -1.0)
    add_step(B0, {10: 1.0}, 0.30, 40.0, 58)
    add_step(B0, {0: 1.0}, 0.75, 40.0, 59)
    add_step(B0, {0: 1.0}, 0.10, 40.0, 60, gate="out")
    B1 = blocks[1]
    B1["tq"][V + 61, 50] = 1.0; B1["tp"][61, 61] = 1.0
    beta = 48.0
    for hd, (pdim, sgn) in enumerate([(41, 1.0), (41, -1.0), (40, 1.0), (40, -1.0)]):
        B1["sqb"][hd * 64] = 1.0
        B1["sq"][D + hd * 64, pdim] = sgn * beta
        B1["sq"][V + hd * 64, 10] = 1.0
    B1["sp"][70, 0] = 1.0; B1["sp"][70, 64] = -1.0
    B1["sp"][71, 128] = 1.0; B1["sp"][71, 192] = -1.0
    add_abs(B1, {70: 1.0}, k, 72, gate=None)
    add_abs(B1, {50: 1.0, 61: -1.0}, k, 62, gate=None)

    for i, B in enumerate(blocks):
        p = f"blocks.{i}."
        W[p + "attn_temporal.qkv.weight"] = B["tq"]; W[p + "attn_temporal.qkv.bias"] = B["tqb"]
        W[p + "attn_temporal.proj.weight"] = B["tp"]; W[p + "attn_temporal.proj.bias"] = B["tpb"]
        W[p + "attn_spatial.qkv.weight"] = B["sq"]; W[p + "attn_spatial.qkv.bias"] = B["sqb"]
        W[p + "attn_spatial.proj.weight"] = B["sp"]; W[p + "attn_spatial.proj.bias"] = B["spb"]
        W[p + "fc1.weight"] = B["w1"]; W[p + "fc1.bias"] = B["b1"]
        W[p + "fc2.weight"] = B["w2"]; W[p + "fc2.bias"] = B["b2"]

    feats = [(50, 10.0, 0.10, psec), (51, 10.0, 0.05, psec), (52, -3.0, 0.03, psec),
             (53, 25.0, 0.02, psec), (54, 10.0, 0.03, psec), (55, 10.0, 0.10, psec),
             (56, 3.0, 0.85, psec), (57, 2.0, 0.20, psec), (58, 2.0, 0.25, psec),
             (59, -6.0, 0.02, psec), (60, -1.0, 0.05, max(1 - psec, 1e-3)),
             (62, -2.0, 0.03, psec), (72, -4.0, 0.04, 1.0)]
    shift = 1.3  # threshold recalibration toward 'good'
    hw = np.zeros((2, D)); hb = np.zeros(2)
    for d, w, base, nrm in feats:
        hw[0, d] += 0.5 * w / nrm; hw[1, d] -= 0.5 * w / nrm
        hb[0] -= 0.5 * w * base; hb[1] += 0.5 * w * base
    hb[0] += 0.5 * shift; hb[1] -= 0.5 * shift
    W["heads.quality.weight"] = hw
    W["heads.quality.bias"] = hb

    return {kk: np.ascontiguousarray(np.nan_to_num(v), dtype=f32) for kk, v in W.items()}
```

</details>

## Round 3

<details><summary>Prompt</summary>

Results of round 2 (you have 3 more revision(s) after this one).

We ran the network from your last reply on 160 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `quality`: balanced accuracy 0.588 (chance 0.500), accuracy 0.588
AUROC of your `bad` probability: 0.670 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.725                         102
bad              0.450                          58
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      58            22
bad                       44            36

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

Ranking is stable across rounds (AUROC 0.670), so only the threshold needs fixing. A shift of 0.5 gave 98 clips called bad and 1.3 gave 58. Linear interpolation puts the balanced point (80 bad) at a shift of about 0.85. Nothing else changes, so the ranking stays the same.

```python
import numpy as np
import math

def build_weights():
    D, FF, T, S, L = 384, 1536, 16, 196, 12
    f32 = np.float32
    W = {}
    r, c = np.mgrid[0:16, 0:16].astype(np.float64)
    def norm_pair(pos, neg):
        f = np.zeros((16, 16))
        f[pos] = 1.0 / pos.sum(); f[neg] = -1.0 / neg.sum()
        return f
    filt = {}
    filt[0] = np.full((16, 16), 1.0 / 256)
    filt[1] = norm_pair(c < 8, c >= 8)
    filt[2] = norm_pair(r < 8, r >= 8)
    filt[3] = norm_pair(r > c, r < c)
    filt[4] = norm_pair(r + c < 15, r + c > 15)
    cen = (r >= 4) & (r < 12) & (c >= 4) & (c < 12)
    filt[5] = norm_pair(cen, ~cen)
    filt[6] = ((-1.0) ** (r + c)) / 256
    rad = np.sqrt((r - 7.5) ** 2 + (c - 7.5) ** 2)
    ann = (rad >= 3.5) & (rad <= 6.5)
    filt[7] = norm_pair(ann, ~ann)
    filt[8] = ((-1.0) ** ((r // 2) + (c // 2))) / 256
    pe = np.zeros((D, 256))
    for d, f in filt.items():
        pe[d] = f.reshape(-1)
    W["patch_embed.weight"] = pe
    W["patch_embed.bias"] = np.zeros(D)

    ps_ = np.zeros((S, D))
    mask = np.zeros(S)
    for p in range(S):
        gr, gc = divmod(p, 14)
        ps_[p, 40] = gr / 13.0 - 0.5
        ps_[p, 41] = gc / 13.0 - 0.5
        y, x = 16 * gr + 8, 16 * gc + 8
        rr = math.hypot(y, x - 112)
        ang = abs(math.degrees(math.atan2(x - 112, y)))
        inside = 1.0 if (10 < rr < 215 and ang < 40) else 0.0
        mask[p] = inside
        ps_[p, 42] = inside
    W["pos_spatial"] = ps_
    W["pos_temporal"] = np.zeros((T, D))
    psec = mask.mean()

    K = 20.0
    def empty_block():
        return dict(tq=np.zeros((3 * D, D)), tqb=np.zeros(3 * D), tp=np.zeros((D, D)), tpb=np.zeros(D),
                    sq=np.zeros((3 * D, D)), sqb=np.zeros(3 * D), sp=np.zeros((D, D)), spb=np.zeros(D),
                    w1=np.zeros((FF, D)), b1=np.zeros(FF), w2=np.zeros((D, FF)), b2=np.zeros(D), h=0)
    def add_unit(B, coefs, bias, out, oc, gate):
        h = B["h"]; B["h"] += 1
        for d, v in coefs.items():
            B["w1"][h, d] += v
        B["b1"][h] += bias
        if gate == "in":
            B["w1"][h, 42] += K; B["b1"][h] -= K
        elif gate == "out":
            B["w1"][h, 42] -= K
        B["w2"][out, h] += oc
    def add_abs(B, coefs, k, out, scale=1.0, gate="in", offset=0.0):
        add_unit(B, {d: k * v for d, v in coefs.items()}, k * offset, out, scale / k, gate)
        add_unit(B, {d: -k * v for d, v in coefs.items()}, -k * offset, out, scale / k, gate)
    def add_step(B, coefs, thr, k, out, scale=1.0, gate="in"):
        cc = {d: k * v for d, v in coefs.items()}
        add_unit(B, cc, -k * thr + 0.5, out, scale, gate)
        add_unit(B, cc, -k * thr - 0.5, out, -scale, gate)

    blocks = [empty_block() for _ in range(L)]
    V = 2 * D
    B0 = blocks[0]
    for src, dst in [(0, 10), (1, 11), (2, 12)]:
        B0["tq"][V + dst, src] = 1.0; B0["tp"][dst, dst] = 1.0
    B0["sq"][V + 20, 0] = 1.0; B0["sp"][20, 20] = 1.0
    k = 20.0
    for d in (1, 2, 3, 4):
        add_abs(B0, {d: 1.0}, k, 50)
    add_abs(B0, {5: 1.0}, k, 51); add_abs(B0, {7: 1.0}, k, 51)
    add_abs(B0, {6: 1.0}, k, 52); add_abs(B0, {8: 1.0}, k, 52)
    add_abs(B0, {0: 1.0, 10: -1.0}, k, 53)
    add_abs(B0, {2: 1.0, 12: -1.0}, k, 54); add_abs(B0, {1: 1.0, 11: -1.0}, k, 54)
    add_abs(B0, {0: 1.0, 20: -1.0}, k, 55)
    add_step(B0, {10: 1.0}, 0.05, 40.0, 56)
    add_step(B0, {10: 1.0}, 0.02, 40.0, 57, 1.0)
    add_step(B0, {10: 1.0}, 0.16, 40.0, 57, -1.0)
    add_step(B0, {10: 1.0}, 0.30, 40.0, 58)
    add_step(B0, {0: 1.0}, 0.75, 40.0, 59)
    add_step(B0, {0: 1.0}, 0.10, 40.0, 60, gate="out")
    B1 = blocks[1]
    B1["tq"][V + 61, 50] = 1.0; B1["tp"][61, 61] = 1.0
    beta = 48.0
    for hd, (pdim, sgn) in enumerate([(41, 1.0), (41, -1.0), (40, 1.0), (40, -1.0)]):
        B1["sqb"][hd * 64] = 1.0
        B1["sq"][D + hd * 64, pdim] = sgn * beta
        B1["sq"][V + hd * 64, 10] = 1.0
    B1["sp"][70, 0] = 1.0; B1["sp"][70, 64] = -1.0
    B1["sp"][71, 128] = 1.0; B1["sp"][71, 192] = -1.0
    add_abs(B1, {70: 1.0}, k, 72, gate=None)
    add_abs(B1, {50: 1.0, 61: -1.0}, k, 62, gate=None)

    for i, B in enumerate(blocks):
        p = f"blocks.{i}."
        W[p + "attn_temporal.qkv.weight"] = B["tq"]; W[p + "attn_temporal.qkv.bias"] = B["tqb"]
        W[p + "attn_temporal.proj.weight"] = B["tp"]; W[p + "attn_temporal.proj.bias"] = B["tpb"]
        W[p + "attn_spatial.qkv.weight"] = B["sq"]; W[p + "attn_spatial.qkv.bias"] = B["sqb"]
        W[p + "attn_spatial.proj.weight"] = B["sp"]; W[p + "attn_spatial.proj.bias"] = B["spb"]
        W[p + "fc1.weight"] = B["w1"]; W[p + "fc1.bias"] = B["b1"]
        W[p + "fc2.weight"] = B["w2"]; W[p + "fc2.bias"] = B["b2"]

    feats = [(50, 10.0, 0.10, psec), (51, 10.0, 0.05, psec), (52, -3.0, 0.03, psec),
             (53, 25.0, 0.02, psec), (54, 10.0, 0.03, psec), (55, 10.0, 0.10, psec),
             (56, 3.0, 0.85, psec), (57, 2.0, 0.20, psec), (58, 2.0, 0.25, psec),
             (59, -6.0, 0.02, psec), (60, -1.0, 0.05, max(1 - psec, 1e-3)),
             (62, -2.0, 0.03, psec), (72, -4.0, 0.04, 1.0)]
    shift = 0.85  # interpolated threshold between rounds (0.5 -> 98 bad, 1.3 -> 58 bad)
    hw = np.zeros((2, D)); hb = np.zeros(2)
    for d, w, base, nrm in feats:
        hw[0, d] += 0.5 * w / nrm; hw[1, d] -= 0.5 * w / nrm
        hb[0] -= 0.5 * w * base; hb[1] += 0.5 * w * base
    hb[0] += 0.5 * shift; hb[1] -= 0.5 * shift
    W["heads.quality.weight"] = hw
    W["heads.quality.bias"] = hb

    return {kk: np.ascontiguousarray(np.nan_to_num(v), dtype=f32) for kk, v in W.items()}
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `quality`: balanced accuracy 0.619 (chance 0.500), accuracy 0.619
AUROC of your `bad` probability: 0.670 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.637                          83
bad              0.600                          77
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      51            29
bad                       32            48
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import numpy as np
import math

def build_weights():
    D, FF, T, S, L = 384, 1536, 16, 196, 12
    f32 = np.float32
    W = {}
    r, c = np.mgrid[0:16, 0:16].astype(np.float64)
    def norm_pair(pos, neg):
        f = np.zeros((16, 16))
        f[pos] = 1.0 / pos.sum(); f[neg] = -1.0 / neg.sum()
        return f
    filt = {}
    filt[0] = np.full((16, 16), 1.0 / 256)
    filt[1] = norm_pair(c < 8, c >= 8)
    filt[2] = norm_pair(r < 8, r >= 8)
    filt[3] = norm_pair(r > c, r < c)
    filt[4] = norm_pair(r + c < 15, r + c > 15)
    cen = (r >= 4) & (r < 12) & (c >= 4) & (c < 12)
    filt[5] = norm_pair(cen, ~cen)
    filt[6] = ((-1.0) ** (r + c)) / 256
    rad = np.sqrt((r - 7.5) ** 2 + (c - 7.5) ** 2)
    ann = (rad >= 3.5) & (rad <= 6.5)
    filt[7] = norm_pair(ann, ~ann)
    filt[8] = ((-1.0) ** ((r // 2) + (c // 2))) / 256
    pe = np.zeros((D, 256))
    for d, f in filt.items():
        pe[d] = f.reshape(-1)
    W["patch_embed.weight"] = pe
    W["patch_embed.bias"] = np.zeros(D)

    ps_ = np.zeros((S, D))
    mask = np.zeros(S)
    for p in range(S):
        gr, gc = divmod(p, 14)
        ps_[p, 40] = gr / 13.0 - 0.5
        ps_[p, 41] = gc / 13.0 - 0.5
        y, x = 16 * gr + 8, 16 * gc + 8
        rr = math.hypot(y, x - 112)
        ang = abs(math.degrees(math.atan2(x - 112, y)))
        inside = 1.0 if (10 < rr < 215 and ang < 40) else 0.0
        mask[p] = inside
        ps_[p, 42] = inside
    W["pos_spatial"] = ps_
    W["pos_temporal"] = np.zeros((T, D))
    psec = mask.mean()

    K = 20.0
    def empty_block():
        return dict(tq=np.zeros((3 * D, D)), tqb=np.zeros(3 * D), tp=np.zeros((D, D)), tpb=np.zeros(D),
                    sq=np.zeros((3 * D, D)), sqb=np.zeros(3 * D), sp=np.zeros((D, D)), spb=np.zeros(D),
                    w1=np.zeros((FF, D)), b1=np.zeros(FF), w2=np.zeros((D, FF)), b2=np.zeros(D), h=0)
    def add_unit(B, coefs, bias, out, oc, gate):
        h = B["h"]; B["h"] += 1
        for d, v in coefs.items():
            B["w1"][h, d] += v
        B["b1"][h] += bias
        if gate == "in":
            B["w1"][h, 42] += K; B["b1"][h] -= K
        elif gate == "out":
            B["w1"][h, 42] -= K
        B["w2"][out, h] += oc
    def add_abs(B, coefs, k, out, scale=1.0, gate="in", offset=0.0):
        add_unit(B, {d: k * v for d, v in coefs.items()}, k * offset, out, scale / k, gate)
        add_unit(B, {d: -k * v for d, v in coefs.items()}, -k * offset, out, scale / k, gate)
    def add_step(B, coefs, thr, k, out, scale=1.0, gate="in"):
        cc = {d: k * v for d, v in coefs.items()}
        add_unit(B, cc, -k * thr + 0.5, out, scale, gate)
        add_unit(B, cc, -k * thr - 0.5, out, -scale, gate)

    blocks = [empty_block() for _ in range(L)]
    V = 2 * D
    B0 = blocks[0]
    for src, dst in [(0, 10), (1, 11), (2, 12)]:
        B0["tq"][V + dst, src] = 1.0; B0["tp"][dst, dst] = 1.0
    B0["sq"][V + 20, 0] = 1.0; B0["sp"][20, 20] = 1.0
    k = 20.0
    for d in (1, 2, 3, 4):
        add_abs(B0, {d: 1.0}, k, 50)
    add_abs(B0, {5: 1.0}, k, 51); add_abs(B0, {7: 1.0}, k, 51)
    add_abs(B0, {6: 1.0}, k, 52); add_abs(B0, {8: 1.0}, k, 52)
    add_abs(B0, {0: 1.0, 10: -1.0}, k, 53)
    add_abs(B0, {2: 1.0, 12: -1.0}, k, 54); add_abs(B0, {1: 1.0, 11: -1.0}, k, 54)
    add_abs(B0, {0: 1.0, 20: -1.0}, k, 55)
    add_step(B0, {10: 1.0}, 0.05, 40.0, 56)
    add_step(B0, {10: 1.0}, 0.02, 40.0, 57, 1.0)
    add_step(B0, {10: 1.0}, 0.16, 40.0, 57, -1.0)
    add_step(B0, {10: 1.0}, 0.30, 40.0, 58)
    add_step(B0, {0: 1.0}, 0.75, 40.0, 59)
    add_step(B0, {0: 1.0}, 0.10, 40.0, 60, gate="out")
    B1 = blocks[1]
    B1["tq"][V + 61, 50] = 1.0; B1["tp"][61, 61] = 1.0
    beta = 48.0
    for hd, (pdim, sgn) in enumerate([(41, 1.0), (41, -1.0), (40, 1.0), (40, -1.0)]):
        B1["sqb"][hd * 64] = 1.0
        B1["sq"][D + hd * 64, pdim] = sgn * beta
        B1["sq"][V + hd * 64, 10] = 1.0
    B1["sp"][70, 0] = 1.0; B1["sp"][70, 64] = -1.0
    B1["sp"][71, 128] = 1.0; B1["sp"][71, 192] = -1.0
    add_abs(B1, {70: 1.0}, k, 72, gate=None)
    add_abs(B1, {50: 1.0, 61: -1.0}, k, 62, gate=None)

    for i, B in enumerate(blocks):
        p = f"blocks.{i}."
        W[p + "attn_temporal.qkv.weight"] = B["tq"]; W[p + "attn_temporal.qkv.bias"] = B["tqb"]
        W[p + "attn_temporal.proj.weight"] = B["tp"]; W[p + "attn_temporal.proj.bias"] = B["tpb"]
        W[p + "attn_spatial.qkv.weight"] = B["sq"]; W[p + "attn_spatial.qkv.bias"] = B["sqb"]
        W[p + "attn_spatial.proj.weight"] = B["sp"]; W[p + "attn_spatial.proj.bias"] = B["spb"]
        W[p + "fc1.weight"] = B["w1"]; W[p + "fc1.bias"] = B["b1"]
        W[p + "fc2.weight"] = B["w2"]; W[p + "fc2.bias"] = B["b2"]

    feats = [(50, 10.0, 0.10, psec), (51, 10.0, 0.05, psec), (52, -3.0, 0.03, psec),
             (53, 25.0, 0.02, psec), (54, 10.0, 0.03, psec), (55, 10.0, 0.10, psec),
             (56, 3.0, 0.85, psec), (57, 2.0, 0.20, psec), (58, 2.0, 0.25, psec),
             (59, -6.0, 0.02, psec), (60, -1.0, 0.05, max(1 - psec, 1e-3)),
             (62, -2.0, 0.03, psec), (72, -4.0, 0.04, 1.0)]
    shift = 0.85  # interpolated threshold between rounds (0.5 -> 98 bad, 1.3 -> 58 bad)
    hw = np.zeros((2, D)); hb = np.zeros(2)
    for d, w, base, nrm in feats:
        hw[0, d] += 0.5 * w / nrm; hw[1, d] -= 0.5 * w / nrm
        hb[0] -= 0.5 * w * base; hb[1] += 0.5 * w * base
    hb[0] += 0.5 * shift; hb[1] -= 0.5 * shift
    W["heads.quality.weight"] = hw
    W["heads.quality.bias"] = hb

    return {kk: np.ascontiguousarray(np.nan_to_num(v), dtype=f32) for kk, v in W.items()}
```

</details>

## Round 4

<details><summary>Prompt</summary>

Results of round 3 (you have 2 more revision(s) after this one).

We ran the network from your last reply on 160 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `quality`: balanced accuracy 0.619 (chance 0.500), accuracy 0.619
AUROC of your `bad` probability: 0.670 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.637                          83
bad              0.600                          77
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      51            29
bad                       32            48

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

Calibration is now balanced: 83 clips called good and 77 called bad. AUROC has stayed at 0.670 for three rounds, so further gains have to come from the ranking.

This round changes the ranking, trading motion for structural contrast:
- **Motion down (25 → 12).** Speckle flicker and noise in poor clips can also look like motion.
- **Structure and contrast up.** Edge energy 10 → 15, cavity-vs-tissue contrast 10 → 15, dark-cavity fraction 2 → 4 and bright-tissue fraction 2 → 3. Good-quality images show crisp dark cavities against bright walls.

The threshold shift stays at 0.85. If AUROC improves, I will recalibrate the threshold next round. If it gets worse, I will revert to the previous weights.

```python
import numpy as np
import math

def build_weights():
    D, FF, T, S, L = 384, 1536, 16, 196, 12
    f32 = np.float32
    W = {}
    r, c = np.mgrid[0:16, 0:16].astype(np.float64)
    def norm_pair(pos, neg):
        f = np.zeros((16, 16))
        f[pos] = 1.0 / pos.sum(); f[neg] = -1.0 / neg.sum()
        return f
    filt = {}
    filt[0] = np.full((16, 16), 1.0 / 256)
    filt[1] = norm_pair(c < 8, c >= 8)
    filt[2] = norm_pair(r < 8, r >= 8)
    filt[3] = norm_pair(r > c, r < c)
    filt[4] = norm_pair(r + c < 15, r + c > 15)
    cen = (r >= 4) & (r < 12) & (c >= 4) & (c < 12)
    filt[5] = norm_pair(cen, ~cen)
    filt[6] = ((-1.0) ** (r + c)) / 256
    rad = np.sqrt((r - 7.5) ** 2 + (c - 7.5) ** 2)
    ann = (rad >= 3.5) & (rad <= 6.5)
    filt[7] = norm_pair(ann, ~ann)
    filt[8] = ((-1.0) ** ((r // 2) + (c // 2))) / 256
    pe = np.zeros((D, 256))
    for d, f in filt.items():
        pe[d] = f.reshape(-1)
    W["patch_embed.weight"] = pe
    W["patch_embed.bias"] = np.zeros(D)

    ps_ = np.zeros((S, D))
    mask = np.zeros(S)
    for p in range(S):
        gr, gc = divmod(p, 14)
        ps_[p, 40] = gr / 13.0 - 0.5
        ps_[p, 41] = gc / 13.0 - 0.5
        y, x = 16 * gr + 8, 16 * gc + 8
        rr = math.hypot(y, x - 112)
        ang = abs(math.degrees(math.atan2(x - 112, y)))
        inside = 1.0 if (10 < rr < 215 and ang < 40) else 0.0
        mask[p] = inside
        ps_[p, 42] = inside
    W["pos_spatial"] = ps_
    W["pos_temporal"] = np.zeros((T, D))
    psec = mask.mean()

    K = 20.0
    def empty_block():
        return dict(tq=np.zeros((3 * D, D)), tqb=np.zeros(3 * D), tp=np.zeros((D, D)), tpb=np.zeros(D),
                    sq=np.zeros((3 * D, D)), sqb=np.zeros(3 * D), sp=np.zeros((D, D)), spb=np.zeros(D),
                    w1=np.zeros((FF, D)), b1=np.zeros(FF), w2=np.zeros((D, FF)), b2=np.zeros(D), h=0)
    def add_unit(B, coefs, bias, out, oc, gate):
        h = B["h"]; B["h"] += 1
        for d, v in coefs.items():
            B["w1"][h, d] += v
        B["b1"][h] += bias
        if gate == "in":
            B["w1"][h, 42] += K; B["b1"][h] -= K
        elif gate == "out":
            B["w1"][h, 42] -= K
        B["w2"][out, h] += oc
    def add_abs(B, coefs, k, out, scale=1.0, gate="in", offset=0.0):
        add_unit(B, {d: k * v for d, v in coefs.items()}, k * offset, out, scale / k, gate)
        add_unit(B, {d: -k * v for d, v in coefs.items()}, -k * offset, out, scale / k, gate)
    def add_step(B, coefs, thr, k, out, scale=1.0, gate="in"):
        cc = {d: k * v for d, v in coefs.items()}
        add_unit(B, cc, -k * thr + 0.5, out, scale, gate)
        add_unit(B, cc, -k * thr - 0.5, out, -scale, gate)

    blocks = [empty_block() for _ in range(L)]
    V = 2 * D
    B0 = blocks[0]
    for src, dst in [(0, 10), (1, 11), (2, 12)]:
        B0["tq"][V + dst, src] = 1.0; B0["tp"][dst, dst] = 1.0
    B0["sq"][V + 20, 0] = 1.0; B0["sp"][20, 20] = 1.0
    k = 20.0
    for d in (1, 2, 3, 4):
        add_abs(B0, {d: 1.0}, k, 50)
    add_abs(B0, {5: 1.0}, k, 51); add_abs(B0, {7: 1.0}, k, 51)
    add_abs(B0, {6: 1.0}, k, 52); add_abs(B0, {8: 1.0}, k, 52)
    add_abs(B0, {0: 1.0, 10: -1.0}, k, 53)
    add_abs(B0, {2: 1.0, 12: -1.0}, k, 54); add_abs(B0, {1: 1.0, 11: -1.0}, k, 54)
    add_abs(B0, {0: 1.0, 20: -1.0}, k, 55)
    add_step(B0, {10: 1.0}, 0.05, 40.0, 56)
    add_step(B0, {10: 1.0}, 0.02, 40.0, 57, 1.0)
    add_step(B0, {10: 1.0}, 0.16, 40.0, 57, -1.0)
    add_step(B0, {10: 1.0}, 0.30, 40.0, 58)
    add_step(B0, {0: 1.0}, 0.75, 40.0, 59)
    add_step(B0, {0: 1.0}, 0.10, 40.0, 60, gate="out")
    B1 = blocks[1]
    B1["tq"][V + 61, 50] = 1.0; B1["tp"][61, 61] = 1.0
    beta = 48.0
    for hd, (pdim, sgn) in enumerate([(41, 1.0), (41, -1.0), (40, 1.0), (40, -1.0)]):
        B1["sqb"][hd * 64] = 1.0
        B1["sq"][D + hd * 64, pdim] = sgn * beta
        B1["sq"][V + hd * 64, 10] = 1.0
    B1["sp"][70, 0] = 1.0; B1["sp"][70, 64] = -1.0
    B1["sp"][71, 128] = 1.0; B1["sp"][71, 192] = -1.0
    add_abs(B1, {70: 1.0}, k, 72, gate=None)
    add_abs(B1, {50: 1.0, 61: -1.0}, k, 62, gate=None)

    for i, B in enumerate(blocks):
        p = f"blocks.{i}."
        W[p + "attn_temporal.qkv.weight"] = B["tq"]; W[p + "attn_temporal.qkv.bias"] = B["tqb"]
        W[p + "attn_temporal.proj.weight"] = B["tp"]; W[p + "attn_temporal.proj.bias"] = B["tpb"]
        W[p + "attn_spatial.qkv.weight"] = B["sq"]; W[p + "attn_spatial.qkv.bias"] = B["sqb"]
        W[p + "attn_spatial.proj.weight"] = B["sp"]; W[p + "attn_spatial.proj.bias"] = B["spb"]
        W[p + "fc1.weight"] = B["w1"]; W[p + "fc1.bias"] = B["b1"]
        W[p + "fc2.weight"] = B["w2"]; W[p + "fc2.bias"] = B["b2"]

    feats = [(50, 15.0, 0.10, psec), (51, 10.0, 0.05, psec), (52, -3.0, 0.03, psec),
             (53, 12.0, 0.02, psec), (54, 10.0, 0.03, psec), (55, 15.0, 0.10, psec),
             (56, 3.0, 0.85, psec), (57, 4.0, 0.20, psec), (58, 3.0, 0.25, psec),
             (59, -6.0, 0.02, psec), (60, -1.0, 0.05, max(1 - psec, 1e-3)),
             (62, -2.0, 0.03, psec), (72, -4.0, 0.04, 1.0)]
    shift = 0.85
    hw = np.zeros((2, D)); hb = np.zeros(2)
    for d, w, base, nrm in feats:
        hw[0, d] += 0.5 * w / nrm; hw[1, d] -= 0.5 * w / nrm
        hb[0] -= 0.5 * w * base; hb[1] += 0.5 * w * base
    hb[0] += 0.5 * shift; hb[1] -= 0.5 * shift
    W["heads.quality.weight"] = hw
    W["heads.quality.bias"] = hb

    return {kk: np.ascontiguousarray(np.nan_to_num(v), dtype=f32) for kk, v in W.items()}
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `quality`: balanced accuracy 0.600 (chance 0.500), accuracy 0.600
AUROC of your `bad` probability: 0.673 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.762                         106
bad              0.438                          54
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      61            19
bad                       45            35
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import numpy as np
import math

def build_weights():
    D, FF, T, S, L = 384, 1536, 16, 196, 12
    f32 = np.float32
    W = {}
    r, c = np.mgrid[0:16, 0:16].astype(np.float64)
    def norm_pair(pos, neg):
        f = np.zeros((16, 16))
        f[pos] = 1.0 / pos.sum(); f[neg] = -1.0 / neg.sum()
        return f
    filt = {}
    filt[0] = np.full((16, 16), 1.0 / 256)
    filt[1] = norm_pair(c < 8, c >= 8)
    filt[2] = norm_pair(r < 8, r >= 8)
    filt[3] = norm_pair(r > c, r < c)
    filt[4] = norm_pair(r + c < 15, r + c > 15)
    cen = (r >= 4) & (r < 12) & (c >= 4) & (c < 12)
    filt[5] = norm_pair(cen, ~cen)
    filt[6] = ((-1.0) ** (r + c)) / 256
    rad = np.sqrt((r - 7.5) ** 2 + (c - 7.5) ** 2)
    ann = (rad >= 3.5) & (rad <= 6.5)
    filt[7] = norm_pair(ann, ~ann)
    filt[8] = ((-1.0) ** ((r // 2) + (c // 2))) / 256
    pe = np.zeros((D, 256))
    for d, f in filt.items():
        pe[d] = f.reshape(-1)
    W["patch_embed.weight"] = pe
    W["patch_embed.bias"] = np.zeros(D)

    ps_ = np.zeros((S, D))
    mask = np.zeros(S)
    for p in range(S):
        gr, gc = divmod(p, 14)
        ps_[p, 40] = gr / 13.0 - 0.5
        ps_[p, 41] = gc / 13.0 - 0.5
        y, x = 16 * gr + 8, 16 * gc + 8
        rr = math.hypot(y, x - 112)
        ang = abs(math.degrees(math.atan2(x - 112, y)))
        inside = 1.0 if (10 < rr < 215 and ang < 40) else 0.0
        mask[p] = inside
        ps_[p, 42] = inside
    W["pos_spatial"] = ps_
    W["pos_temporal"] = np.zeros((T, D))
    psec = mask.mean()

    K = 20.0
    def empty_block():
        return dict(tq=np.zeros((3 * D, D)), tqb=np.zeros(3 * D), tp=np.zeros((D, D)), tpb=np.zeros(D),
                    sq=np.zeros((3 * D, D)), sqb=np.zeros(3 * D), sp=np.zeros((D, D)), spb=np.zeros(D),
                    w1=np.zeros((FF, D)), b1=np.zeros(FF), w2=np.zeros((D, FF)), b2=np.zeros(D), h=0)
    def add_unit(B, coefs, bias, out, oc, gate):
        h = B["h"]; B["h"] += 1
        for d, v in coefs.items():
            B["w1"][h, d] += v
        B["b1"][h] += bias
        if gate == "in":
            B["w1"][h, 42] += K; B["b1"][h] -= K
        elif gate == "out":
            B["w1"][h, 42] -= K
        B["w2"][out, h] += oc
    def add_abs(B, coefs, k, out, scale=1.0, gate="in", offset=0.0):
        add_unit(B, {d: k * v for d, v in coefs.items()}, k * offset, out, scale / k, gate)
        add_unit(B, {d: -k * v for d, v in coefs.items()}, -k * offset, out, scale / k, gate)
    def add_step(B, coefs, thr, k, out, scale=1.0, gate="in"):
        cc = {d: k * v for d, v in coefs.items()}
        add_unit(B, cc, -k * thr + 0.5, out, scale, gate)
        add_unit(B, cc, -k * thr - 0.5, out, -scale, gate)

    blocks = [empty_block() for _ in range(L)]
    V = 2 * D
    B0 = blocks[0]
    for src, dst in [(0, 10), (1, 11), (2, 12)]:
        B0["tq"][V + dst, src] = 1.0; B0["tp"][dst, dst] = 1.0
    B0["sq"][V + 20, 0] = 1.0; B0["sp"][20, 20] = 1.0
    k = 20.0
    for d in (1, 2, 3, 4):
        add_abs(B0, {d: 1.0}, k, 50)
    add_abs(B0, {5: 1.0}, k, 51); add_abs(B0, {7: 1.0}, k, 51)
    add_abs(B0, {6: 1.0}, k, 52); add_abs(B0, {8: 1.0}, k, 52)
    add_abs(B0, {0: 1.0, 10: -1.0}, k, 53)
    add_abs(B0, {2: 1.0, 12: -1.0}, k, 54); add_abs(B0, {1: 1.0, 11: -1.0}, k, 54)
    add_abs(B0, {0: 1.0, 20: -1.0}, k, 55)
    add_step(B0, {10: 1.0}, 0.05, 40.0, 56)
    add_step(B0, {10: 1.0}, 0.02, 40.0, 57, 1.0)
    add_step(B0, {10: 1.0}, 0.16, 40.0, 57, -1.0)
    add_step(B0, {10: 1.0}, 0.30, 40.0, 58)
    add_step(B0, {0: 1.0}, 0.75, 40.0, 59)
    add_step(B0, {0: 1.0}, 0.10, 40.0, 60, gate="out")
    B1 = blocks[1]
    B1["tq"][V + 61, 50] = 1.0; B1["tp"][61, 61] = 1.0
    beta = 48.0
    for hd, (pdim, sgn) in enumerate([(41, 1.0), (41, -1.0), (40, 1.0), (40, -1.0)]):
        B1["sqb"][hd * 64] = 1.0
        B1["sq"][D + hd * 64, pdim] = sgn * beta
        B1["sq"][V + hd * 64, 10] = 1.0
    B1["sp"][70, 0] = 1.0; B1["sp"][70, 64] = -1.0
    B1["sp"][71, 128] = 1.0; B1["sp"][71, 192] = -1.0
    add_abs(B1, {70: 1.0}, k, 72, gate=None)
    add_abs(B1, {50: 1.0, 61: -1.0}, k, 62, gate=None)

    for i, B in enumerate(blocks):
        p = f"blocks.{i}."
        W[p + "attn_temporal.qkv.weight"] = B["tq"]; W[p + "attn_temporal.qkv.bias"] = B["tqb"]
        W[p + "attn_temporal.proj.weight"] = B["tp"]; W[p + "attn_temporal.proj.bias"] = B["tpb"]
        W[p + "attn_spatial.qkv.weight"] = B["sq"]; W[p + "attn_spatial.qkv.bias"] = B["sqb"]
        W[p + "attn_spatial.proj.weight"] = B["sp"]; W[p + "attn_spatial.proj.bias"] = B["spb"]
        W[p + "fc1.weight"] = B["w1"]; W[p + "fc1.bias"] = B["b1"]
        W[p + "fc2.weight"] = B["w2"]; W[p + "fc2.bias"] = B["b2"]

    feats = [(50, 15.0, 0.10, psec), (51, 10.0, 0.05, psec), (52, -3.0, 0.03, psec),
             (53, 12.0, 0.02, psec), (54, 10.0, 0.03, psec), (55, 15.0, 0.10, psec),
             (56, 3.0, 0.85, psec), (57, 4.0, 0.20, psec), (58, 3.0, 0.25, psec),
             (59, -6.0, 0.02, psec), (60, -1.0, 0.05, max(1 - psec, 1e-3)),
             (62, -2.0, 0.03, psec), (72, -4.0, 0.04, 1.0)]
    shift = 0.85
    hw = np.zeros((2, D)); hb = np.zeros(2)
    for d, w, base, nrm in feats:
        hw[0, d] += 0.5 * w / nrm; hw[1, d] -= 0.5 * w / nrm
        hb[0] -= 0.5 * w * base; hb[1] += 0.5 * w * base
    hb[0] += 0.5 * shift; hb[1] -= 0.5 * shift
    W["heads.quality.weight"] = hw
    W["heads.quality.bias"] = hb

    return {kk: np.ascontiguousarray(np.nan_to_num(v), dtype=f32) for kk, v in W.items()}
```

</details>

## Round 5

<details><summary>Prompt</summary>

Results of round 4 (you have 1 more revision(s) after this one).

We ran the network from your last reply on 160 held-out validation clips, with the same number of clips of every class. You will not see the clips, their labels or any statistic of the data: only how your network did on them.

Output `quality`: balanced accuracy 0.600 (chance 0.500), accuracy 0.600
AUROC of your `bad` probability: 0.673 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.762                         106
bad              0.438                          54
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      61            19
bad                       45            35

Revise the network and its weights however you judge best. Reply with the complete code in a single ```python``` block that keeps the same functions and the same output contract as before.


</details>

#### Reply

Final round. I kept the round-4 weights, which re-weight the head away from motion toward edge energy, contrast and the dark-cavity/bright-tissue features. Their AUROC was slightly higher (0.673 vs 0.670), but that gain is within noise on 160 clips. The cost was calibration: 106 clips were called good and only 54 bad.

In earlier rounds, moving the threshold shift by 0.8 moved about 40 clips between classes. Reaching about 80 bad needs roughly 26 more, so I lowered the shift from 0.85 to 0.3. The new weights may not respond to the shift at the same rate, so this target could miss. If it does, the round-3 version (shift 0.85, balanced accuracy 0.619) is the safe fallback.

```python
import numpy as np
import math

def build_weights():
    D, FF, T, S, L = 384, 1536, 16, 196, 12
    f32 = np.float32
    W = {}
    r, c = np.mgrid[0:16, 0:16].astype(np.float64)
    def norm_pair(pos, neg):
        f = np.zeros((16, 16))
        f[pos] = 1.0 / pos.sum(); f[neg] = -1.0 / neg.sum()
        return f
    filt = {}
    filt[0] = np.full((16, 16), 1.0 / 256)
    filt[1] = norm_pair(c < 8, c >= 8)
    filt[2] = norm_pair(r < 8, r >= 8)
    filt[3] = norm_pair(r > c, r < c)
    filt[4] = norm_pair(r + c < 15, r + c > 15)
    cen = (r >= 4) & (r < 12) & (c >= 4) & (c < 12)
    filt[5] = norm_pair(cen, ~cen)
    filt[6] = ((-1.0) ** (r + c)) / 256
    rad = np.sqrt((r - 7.5) ** 2 + (c - 7.5) ** 2)
    ann = (rad >= 3.5) & (rad <= 6.5)
    filt[7] = norm_pair(ann, ~ann)
    filt[8] = ((-1.0) ** ((r // 2) + (c // 2))) / 256
    pe = np.zeros((D, 256))
    for d, f in filt.items():
        pe[d] = f.reshape(-1)
    W["patch_embed.weight"] = pe
    W["patch_embed.bias"] = np.zeros(D)

    ps_ = np.zeros((S, D))
    mask = np.zeros(S)
    for p in range(S):
        gr, gc = divmod(p, 14)
        ps_[p, 40] = gr / 13.0 - 0.5
        ps_[p, 41] = gc / 13.0 - 0.5
        y, x = 16 * gr + 8, 16 * gc + 8
        rr = math.hypot(y, x - 112)
        ang = abs(math.degrees(math.atan2(x - 112, y)))
        inside = 1.0 if (10 < rr < 215 and ang < 40) else 0.0
        mask[p] = inside
        ps_[p, 42] = inside
    W["pos_spatial"] = ps_
    W["pos_temporal"] = np.zeros((T, D))
    psec = mask.mean()

    K = 20.0
    def empty_block():
        return dict(tq=np.zeros((3 * D, D)), tqb=np.zeros(3 * D), tp=np.zeros((D, D)), tpb=np.zeros(D),
                    sq=np.zeros((3 * D, D)), sqb=np.zeros(3 * D), sp=np.zeros((D, D)), spb=np.zeros(D),
                    w1=np.zeros((FF, D)), b1=np.zeros(FF), w2=np.zeros((D, FF)), b2=np.zeros(D), h=0)
    def add_unit(B, coefs, bias, out, oc, gate):
        h = B["h"]; B["h"] += 1
        for d, v in coefs.items():
            B["w1"][h, d] += v
        B["b1"][h] += bias
        if gate == "in":
            B["w1"][h, 42] += K; B["b1"][h] -= K
        elif gate == "out":
            B["w1"][h, 42] -= K
        B["w2"][out, h] += oc
    def add_abs(B, coefs, k, out, scale=1.0, gate="in", offset=0.0):
        add_unit(B, {d: k * v for d, v in coefs.items()}, k * offset, out, scale / k, gate)
        add_unit(B, {d: -k * v for d, v in coefs.items()}, -k * offset, out, scale / k, gate)
    def add_step(B, coefs, thr, k, out, scale=1.0, gate="in"):
        cc = {d: k * v for d, v in coefs.items()}
        add_unit(B, cc, -k * thr + 0.5, out, scale, gate)
        add_unit(B, cc, -k * thr - 0.5, out, -scale, gate)

    blocks = [empty_block() for _ in range(L)]
    V = 2 * D
    B0 = blocks[0]
    for src, dst in [(0, 10), (1, 11), (2, 12)]:
        B0["tq"][V + dst, src] = 1.0; B0["tp"][dst, dst] = 1.0
    B0["sq"][V + 20, 0] = 1.0; B0["sp"][20, 20] = 1.0
    k = 20.0
    for d in (1, 2, 3, 4):
        add_abs(B0, {d: 1.0}, k, 50)
    add_abs(B0, {5: 1.0}, k, 51); add_abs(B0, {7: 1.0}, k, 51)
    add_abs(B0, {6: 1.0}, k, 52); add_abs(B0, {8: 1.0}, k, 52)
    add_abs(B0, {0: 1.0, 10: -1.0}, k, 53)
    add_abs(B0, {2: 1.0, 12: -1.0}, k, 54); add_abs(B0, {1: 1.0, 11: -1.0}, k, 54)
    add_abs(B0, {0: 1.0, 20: -1.0}, k, 55)
    add_step(B0, {10: 1.0}, 0.05, 40.0, 56)
    add_step(B0, {10: 1.0}, 0.02, 40.0, 57, 1.0)
    add_step(B0, {10: 1.0}, 0.16, 40.0, 57, -1.0)
    add_step(B0, {10: 1.0}, 0.30, 40.0, 58)
    add_step(B0, {0: 1.0}, 0.75, 40.0, 59)
    add_step(B0, {0: 1.0}, 0.10, 40.0, 60, gate="out")
    B1 = blocks[1]
    B1["tq"][V + 61, 50] = 1.0; B1["tp"][61, 61] = 1.0
    beta = 48.0
    for hd, (pdim, sgn) in enumerate([(41, 1.0), (41, -1.0), (40, 1.0), (40, -1.0)]):
        B1["sqb"][hd * 64] = 1.0
        B1["sq"][D + hd * 64, pdim] = sgn * beta
        B1["sq"][V + hd * 64, 10] = 1.0
    B1["sp"][70, 0] = 1.0; B1["sp"][70, 64] = -1.0
    B1["sp"][71, 128] = 1.0; B1["sp"][71, 192] = -1.0
    add_abs(B1, {70: 1.0}, k, 72, gate=None)
    add_abs(B1, {50: 1.0, 61: -1.0}, k, 62, gate=None)

    for i, B in enumerate(blocks):
        p = f"blocks.{i}."
        W[p + "attn_temporal.qkv.weight"] = B["tq"]; W[p + "attn_temporal.qkv.bias"] = B["tqb"]
        W[p + "attn_temporal.proj.weight"] = B["tp"]; W[p + "attn_temporal.proj.bias"] = B["tpb"]
        W[p + "attn_spatial.qkv.weight"] = B["sq"]; W[p + "attn_spatial.qkv.bias"] = B["sqb"]
        W[p + "attn_spatial.proj.weight"] = B["sp"]; W[p + "attn_spatial.proj.bias"] = B["spb"]
        W[p + "fc1.weight"] = B["w1"]; W[p + "fc1.bias"] = B["b1"]
        W[p + "fc2.weight"] = B["w2"]; W[p + "fc2.bias"] = B["b2"]

    feats = [(50, 15.0, 0.10, psec), (51, 10.0, 0.05, psec), (52, -3.0, 0.03, psec),
             (53, 12.0, 0.02, psec), (54, 10.0, 0.03, psec), (55, 15.0, 0.10, psec),
             (56, 3.0, 0.85, psec), (57, 4.0, 0.20, psec), (58, 3.0, 0.25, psec),
             (59, -6.0, 0.02, psec), (60, -1.0, 0.05, max(1 - psec, 1e-3)),
             (62, -2.0, 0.03, psec), (72, -4.0, 0.04, 1.0)]
    shift = 0.3  # recalibrated threshold for the re-weighted readout
    hw = np.zeros((2, D)); hb = np.zeros(2)
    for d, w, base, nrm in feats:
        hw[0, d] += 0.5 * w / nrm; hw[1, d] -= 0.5 * w / nrm
        hb[0] -= 0.5 * w * base; hb[1] += 0.5 * w * base
    hb[0] += 0.5 * shift; hb[1] -= 0.5 * shift
    W["heads.quality.weight"] = hw
    W["heads.quality.bias"] = hb

    return {kk: np.ascontiguousarray(np.nan_to_num(v), dtype=f32) for kk, v in W.items()}
```


<details><summary>Validation feedback shown before the next round</summary>

```
Output `quality`: balanced accuracy 0.613 (chance 0.500), accuracy 0.613
AUROC of your `bad` probability: 0.673 (0.5 means it does not rank clips)
class           recall    clips you assigned to it
good             0.637                          84
bad              0.588                          76
Confusion matrix (rows: true class, columns: your prediction):
                        good           bad
good                      51            29
bad                       33            47
```

</details>

<details><summary>Code written: builder.py</summary>

```python
import numpy as np
import math

def build_weights():
    D, FF, T, S, L = 384, 1536, 16, 196, 12
    f32 = np.float32
    W = {}
    r, c = np.mgrid[0:16, 0:16].astype(np.float64)
    def norm_pair(pos, neg):
        f = np.zeros((16, 16))
        f[pos] = 1.0 / pos.sum(); f[neg] = -1.0 / neg.sum()
        return f
    filt = {}
    filt[0] = np.full((16, 16), 1.0 / 256)
    filt[1] = norm_pair(c < 8, c >= 8)
    filt[2] = norm_pair(r < 8, r >= 8)
    filt[3] = norm_pair(r > c, r < c)
    filt[4] = norm_pair(r + c < 15, r + c > 15)
    cen = (r >= 4) & (r < 12) & (c >= 4) & (c < 12)
    filt[5] = norm_pair(cen, ~cen)
    filt[6] = ((-1.0) ** (r + c)) / 256
    rad = np.sqrt((r - 7.5) ** 2 + (c - 7.5) ** 2)
    ann = (rad >= 3.5) & (rad <= 6.5)
    filt[7] = norm_pair(ann, ~ann)
    filt[8] = ((-1.0) ** ((r // 2) + (c // 2))) / 256
    pe = np.zeros((D, 256))
    for d, f in filt.items():
        pe[d] = f.reshape(-1)
    W["patch_embed.weight"] = pe
    W["patch_embed.bias"] = np.zeros(D)

    ps_ = np.zeros((S, D))
    mask = np.zeros(S)
    for p in range(S):
        gr, gc = divmod(p, 14)
        ps_[p, 40] = gr / 13.0 - 0.5
        ps_[p, 41] = gc / 13.0 - 0.5
        y, x = 16 * gr + 8, 16 * gc + 8
        rr = math.hypot(y, x - 112)
        ang = abs(math.degrees(math.atan2(x - 112, y)))
        inside = 1.0 if (10 < rr < 215 and ang < 40) else 0.0
        mask[p] = inside
        ps_[p, 42] = inside
    W["pos_spatial"] = ps_
    W["pos_temporal"] = np.zeros((T, D))
    psec = mask.mean()

    K = 20.0
    def empty_block():
        return dict(tq=np.zeros((3 * D, D)), tqb=np.zeros(3 * D), tp=np.zeros((D, D)), tpb=np.zeros(D),
                    sq=np.zeros((3 * D, D)), sqb=np.zeros(3 * D), sp=np.zeros((D, D)), spb=np.zeros(D),
                    w1=np.zeros((FF, D)), b1=np.zeros(FF), w2=np.zeros((D, FF)), b2=np.zeros(D), h=0)
    def add_unit(B, coefs, bias, out, oc, gate):
        h = B["h"]; B["h"] += 1
        for d, v in coefs.items():
            B["w1"][h, d] += v
        B["b1"][h] += bias
        if gate == "in":
            B["w1"][h, 42] += K; B["b1"][h] -= K
        elif gate == "out":
            B["w1"][h, 42] -= K
        B["w2"][out, h] += oc
    def add_abs(B, coefs, k, out, scale=1.0, gate="in", offset=0.0):
        add_unit(B, {d: k * v for d, v in coefs.items()}, k * offset, out, scale / k, gate)
        add_unit(B, {d: -k * v for d, v in coefs.items()}, -k * offset, out, scale / k, gate)
    def add_step(B, coefs, thr, k, out, scale=1.0, gate="in"):
        cc = {d: k * v for d, v in coefs.items()}
        add_unit(B, cc, -k * thr + 0.5, out, scale, gate)
        add_unit(B, cc, -k * thr - 0.5, out, -scale, gate)

    blocks = [empty_block() for _ in range(L)]
    V = 2 * D
    B0 = blocks[0]
    for src, dst in [(0, 10), (1, 11), (2, 12)]:
        B0["tq"][V + dst, src] = 1.0; B0["tp"][dst, dst] = 1.0
    B0["sq"][V + 20, 0] = 1.0; B0["sp"][20, 20] = 1.0
    k = 20.0
    for d in (1, 2, 3, 4):
        add_abs(B0, {d: 1.0}, k, 50)
    add_abs(B0, {5: 1.0}, k, 51); add_abs(B0, {7: 1.0}, k, 51)
    add_abs(B0, {6: 1.0}, k, 52); add_abs(B0, {8: 1.0}, k, 52)
    add_abs(B0, {0: 1.0, 10: -1.0}, k, 53)
    add_abs(B0, {2: 1.0, 12: -1.0}, k, 54); add_abs(B0, {1: 1.0, 11: -1.0}, k, 54)
    add_abs(B0, {0: 1.0, 20: -1.0}, k, 55)
    add_step(B0, {10: 1.0}, 0.05, 40.0, 56)
    add_step(B0, {10: 1.0}, 0.02, 40.0, 57, 1.0)
    add_step(B0, {10: 1.0}, 0.16, 40.0, 57, -1.0)
    add_step(B0, {10: 1.0}, 0.30, 40.0, 58)
    add_step(B0, {0: 1.0}, 0.75, 40.0, 59)
    add_step(B0, {0: 1.0}, 0.10, 40.0, 60, gate="out")
    B1 = blocks[1]
    B1["tq"][V + 61, 50] = 1.0; B1["tp"][61, 61] = 1.0
    beta = 48.0
    for hd, (pdim, sgn) in enumerate([(41, 1.0), (41, -1.0), (40, 1.0), (40, -1.0)]):
        B1["sqb"][hd * 64] = 1.0
        B1["sq"][D + hd * 64, pdim] = sgn * beta
        B1["sq"][V + hd * 64, 10] = 1.0
    B1["sp"][70, 0] = 1.0; B1["sp"][70, 64] = -1.0
    B1["sp"][71, 128] = 1.0; B1["sp"][71, 192] = -1.0
    add_abs(B1, {70: 1.0}, k, 72, gate=None)
    add_abs(B1, {50: 1.0, 61: -1.0}, k, 62, gate=None)

    for i, B in enumerate(blocks):
        p = f"blocks.{i}."
        W[p + "attn_temporal.qkv.weight"] = B["tq"]; W[p + "attn_temporal.qkv.bias"] = B["tqb"]
        W[p + "attn_temporal.proj.weight"] = B["tp"]; W[p + "attn_temporal.proj.bias"] = B["tpb"]
        W[p + "attn_spatial.qkv.weight"] = B["sq"]; W[p + "attn_spatial.qkv.bias"] = B["sqb"]
        W[p + "attn_spatial.proj.weight"] = B["sp"]; W[p + "attn_spatial.proj.bias"] = B["spb"]
        W[p + "fc1.weight"] = B["w1"]; W[p + "fc1.bias"] = B["b1"]
        W[p + "fc2.weight"] = B["w2"]; W[p + "fc2.bias"] = B["b2"]

    feats = [(50, 15.0, 0.10, psec), (51, 10.0, 0.05, psec), (52, -3.0, 0.03, psec),
             (53, 12.0, 0.02, psec), (54, 10.0, 0.03, psec), (55, 15.0, 0.10, psec),
             (56, 3.0, 0.85, psec), (57, 4.0, 0.20, psec), (58, 3.0, 0.25, psec),
             (59, -6.0, 0.02, psec), (60, -1.0, 0.05, max(1 - psec, 1e-3)),
             (62, -2.0, 0.03, psec), (72, -4.0, 0.04, 1.0)]
    shift = 0.3  # recalibrated threshold for the re-weighted readout
    hw = np.zeros((2, D)); hb = np.zeros(2)
    for d, w, base, nrm in feats:
        hw[0, d] += 0.5 * w / nrm; hw[1, d] -= 0.5 * w / nrm
        hb[0] -= 0.5 * w * base; hb[1] += 0.5 * w * base
    hb[0] += 0.5 * shift; hb[1] -= 0.5 * shift
    W["heads.quality.weight"] = hw
    W["heads.quality.bias"] = hb

    return {kk: np.ascontiguousarray(np.nan_to_num(v), dtype=f32) for kk, v in W.items()}
```

</details>
