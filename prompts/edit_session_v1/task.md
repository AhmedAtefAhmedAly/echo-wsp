You are given the float32 weights `W_small` of a TimeSformer-S (`TimeSformer`, {ln_note}) that solves a smaller echocardiography task, and you must EDIT those weights into a model for the larger task, with no training data and no fitting.

TASK: {exp_description}
SMALL TASK ({small_name}):
{small_hint}
Small-task heads:
{small_head_lines}

TARGET BIG TASK ({big_name}):
{big_hint}
Big-task heads (head name -> output indices):
{big_head_lines}

INPUT: a clip is a float32 tensor of shape (B, {t_frames}, {img_size}, {img_size}): grayscale B-mode frames in [0, 1], resized to {img_size}x{img_size}.

EXACT MODEL ARCHITECTURE (PyTorch):
```python
{model_source}
```

SUMMARY OF `W_small` (every tensor):
{weights_summary}

ACTIVE CHANNELS & HEAD STRUCTURE OF `W_small` (derived strictly from the weight tensors):
{active_summary}

EXACT REQUIRED OUTPUT KEYS AND SHAPES FOR `W_big` (`float32`):
{big_spec_text}
{builder_section}
{access_section}

EDITING PRINCIPLES:
- Preserve the existing representations and calibration of `W_small` where they remain valid, and use unused channels / blocks / spatial-temporal attention heads if the new task needs features that `W_small` did not compute.
- Calibrate the new/updated head rows and biases against the existing head rows' norms and biases. An uncalibrated new class row will either swallow the original classes or never fire.

RULES:
- No training or fitting: do not generate synthetic training data or run gradient descent, optimisation, least-squares fitting (`lstsq`, `minimize`, `polyfit`) or any iterative loop that minimises a loss. Set the weights directly from mathematical and domain principles.
- There are no clips, no labels and no other checkpoint.

HOW YOU FINISH. Reply with ONE code block that starts with ```edit (not ```python) and ends with ```, holding self-contained Python that defines `edit_weights(W_small: dict[str, np.ndarray]) -> dict[str, np.ndarray]`. That reply ends the session. We run it once on `W_small`; you will not see its output. Only numpy (as `np`) and the Python standard library are available to it. Start from copies of `W_small`. Every key of the returned dict must match the exact big-task name and shape above, with finite `np.float32` arrays.
