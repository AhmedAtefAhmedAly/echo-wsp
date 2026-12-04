You are co-designing a neural network architecture AND directly programming all of its `float32` weights (`state_dict`) from scratch in ONE SHOT for echocardiography video analysis — with no training data, no gradient descent, and no optimization.

TASK: {exp_description}
{prompt_hint}

OUTPUT CLASSES (logit index -> class name):
{head_lines}
`model(x)` must return a `float32` tensor of shape `(B, {n_classes})` with logits ordered `[0..{last_class}]` above.

INPUT CONTRACT (identical across all evaluation clips):
- Input `x` is a `torch.Tensor` of shape `(B, {t_frames}, {img_size}, {img_size})`, `float32` grayscale in `[0, 1]`.
- `{t_frames}` frames are sampled uniformly across the full echo clip (`dim 1` = time `0..{last_frame}`).
- Each frame is aspect-ratio letterboxed to `{img_size}x{img_size}` with `0.0` (black) zero-padding (`dim 2` = height `0..{img_size_minus_1}`, row `0` = top / ultrasound probe apex, row `{img_size_minus_1}` = far field; `dim 3` = width `0..{img_size_minus_1}`, left to right).
- Echocardiography B-mode physics: outside the sector fan is near `0.0`; blood-filled chambers are dark (`~0.02-0.18`); myocardial walls, septum, valves, and pericardium are bright (`~0.25-0.85`), with substantial overall gain/contrast variation across studies and scanners.

PARAMETER BUDGET:
- Total parameters in `model.parameters()` must be **at most `{max_params_str}`** (`1 <= total_params <= {max_params}`). You do NOT need to pad up to `{max_params_str}` — choose whatever clean neural capacity best fits the weights you program, so every layer and channel does real, calibrated work.

REQUIRED OUTPUT FORMAT — EXACTLY TWO ```python``` CODE BLOCKS:

1. **First ```python``` block (`model.py`)** — defines `build_model() -> nn.Module`:
   - Allowed imports ONLY: `math`, `typing`, `torch`, `torch.nn as nn`, `torch.nn.functional as F`.
   - Build a genuine PyTorch `nn.Module` out of neural layers (`nn.Conv1d/2d/3d`, depthwise/grouped/dilated convs, `nn.Linear`, `nn.LayerNorm`, `nn.GroupNorm`, `nn.InstanceNorm1d/2d/3d(..., track_running_stats=False)`, `F.normalize`, standard activations `ReLU/GELU/SiLU/Tanh/Sigmoid/Softmax`, standard pooling `AvgPool/MaxPool/AdaptiveAvgPool`, attention, and `nn.Parameter`).
   - **ACTUAL NEURAL NETWORK RULES (strictly enforced by automated AST + runtime checks)**:
     - **All spatial, temporal, and anatomical priors must live in `nn.Parameter` weights (`model.state_dict()`)**, NOT hardcoded in `forward()`.
     - **Zero buffers (`len(list(model.buffers())) == 0`)**: do NOT call `register_buffer` and do NOT use `BatchNorm` (its running buffers are disallowed; use `LayerNorm`, `GroupNorm`, `InstanceNorm*(..., track_running_stats=False)`, or `F.normalize` so clip-to-clip brightness/gain shifts are normalized cleanly).
     - **No range slicing or constant tensors inside `forward()`** (or any helper called by `forward`): do NOT slice sub-ranges (`t[a:b]`, `t[1:]`, `t[::2]`) or call tensor constructors (`torch.tensor`, `torch.zeros`, `torch.ones`, `torch.arange`, `torch.linspace`, `torch.meshgrid`). Full-axis indexing (`x[:, None, :, :]`, `unsqueeze`, `reshape`, `permute`, `transpose`, `mean`, `amax`, `chunk`, `unbind`, `einsum`, `matmul`) is allowed; express all spatial/temporal differences, spatial region weighting, and downsampling through parameterized `nn` layers and pooling.
     - `model(x)` must be deterministic in `.eval()` mode, strictly independent per clip across batch dimension `B`, and return finite `(B, {n_classes})` `float32` logits.

2. **Second ```python``` block (`builder.py`)** — defines `build_weights() -> dict[str, np.ndarray]`:
   - Runs in an isolated container with ONLY `numpy` (imported as `np`) and Python `math` / `itertools` / `functools` / `collections` (NO `torch`, NO `scipy`, NO filesystem or network access).
   - **NO OPTIMIZATION OR FITTING**: do NOT generate synthetic training clips or run gradient descent, `lstsq`, `minimize`, `polyfit`, `svd`, or any iterative fitting loop. Program every weight tensor directly from mathematical, signal-processing, and echocardiographic anatomy principles.
   - **Exact `state_dict` correspondence (`strict=True`)**: the returned dictionary MUST contain the **exact key names and tuple shapes** of `build_model().state_dict()`, with finite `np.float32` arrays. Carefully verify every submodule attribute path and PyTorch parameter shape (`Conv2d`: `(out_c, in_c // groups, kH, kW)`; `Conv3d`: `(out_c, in_c // groups, kT, kH, kW)`; `Conv1d`: `(out_c, in_c // groups, k)`; `Linear`: `(out_f, in_f)`; `ModuleList`: `.0.`, `.1.`; `bias=False` / `affine=False` / `elementwise_affine=False` omit `.bias`/`.weight`).
   - Calibrate feature scales, signs (dark blood cavities vs. bright walls/valves/pericardium), and final readout norms/biases so all `{n_classes}` views compete on balanced logit scales without collapsing onto a single class.
