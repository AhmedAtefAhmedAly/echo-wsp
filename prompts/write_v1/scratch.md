You are designing and directly writing the float32 weights of a TimeSformer-S (`TimeSformer`, divided temporal -> spatial attention, {ln_note}) for echocardiography video analysis — from scratch, with no training data and no external tools.

TASK: {exp_description}
{prompt_hint}

OUTPUT HEADS (head name -> output indices):
{head_lines}

INPUT PREPROCESSING:
- Each input clip `x` has shape `(B, {t_frames}, {img_size}, {img_size})`, float32 grayscale in `[0, 1]`.
- Frames are uniformly sampled across the full echo clip (row 0 = top/probe apex of ultrasound sector, row {img_size_minus_1} = far field; col 0 = left, col {img_size_minus_1} = right).
- Patch size is `{patch_size}x{patch_size}` -> `{grid}x{grid}` spatial patches per frame (row-major: patch 0 = top-left, patch {last_patch} = bottom-right).

EXACT MODEL ARCHITECTURE (PyTorch):
```python
{model_source}
```

EXACT REQUIRED WEIGHT KEYS AND SHAPES (`float32`):
{spec_text}

INSTRUCTIONS:
- Write ONE self-contained Python code block (```python ... ```) defining `build_weights() -> dict[str, np.ndarray]`.
- Only `numpy` (imported as `np`) and Python's math/stdlib utilities are available; the code runs in an isolated sandbox with a short timeout and no network or filesystem access.
- NO TRAINING OR FITTING IS ALLOWED: do not generate synthetic training data or run gradient descent, optimization, least-squares fitting (`lstsq`, `minimize`, `polyfit`), or any iterative fitting loop. Write the weights directly from mathematical and domain principles.
- Every key in the returned dict must match the exact name and shape above, with finite `np.float32` arrays.
- Design meaningful, interpretable weights tailored to the echocardiography physics and anatomy of this task.
