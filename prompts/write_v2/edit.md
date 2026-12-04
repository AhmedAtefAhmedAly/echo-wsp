You are given ONLY the float32 weights `W_small` of a TimeSformer-S (`TimeSformer`, {ln_note}) that solves a smaller echocardiography task, and you must EDIT those weights into a model for the larger task — with no training data and no fitting.

TASK: {exp_description}
SMALL TASK ({small_name}):
{small_hint}
Small-task heads:
{small_head_lines}

TARGET BIG TASK ({big_name}):
{big_hint}
Big-task heads (head name -> output indices):
{big_head_lines}

EXACT MODEL ARCHITECTURE (PyTorch):
```python
{model_source}
```

SUMMARY OF `W_small` (exact float32 dict `W_small` is passed into `edit_weights` inside the sandbox):
{weights_summary}

ACTIVE CHANNELS & HEAD STRUCTURE OF `W_small` (derived strictly from the weight tensors):
{active_summary}

EXACT REQUIRED OUTPUT KEYS AND SHAPES FOR `W_big` (`float32`):
{big_spec_text}

EDITING PRINCIPLES:
- Preserve the existing representations and calibration of `W_small` where they remain valid, and use unused channels / blocks / spatial-temporal attention heads if the new task needs features that `W_small` did not compute.
- Calibrate the new/updated head rows and biases carefully against the existing head rows' norms and biases! Beware of elementwise `max`/`sum` over existing rows without matching L2 norm and bias — an uncalibrated new class row will either swallow the original classes or never fire.

RULES:
- Write ONE self-contained Python code block (```python ... ```) defining `edit_weights(W_small: dict[str, np.ndarray]) -> dict[str, np.ndarray]`.
- Only `numpy` (imported as `np`) and Python's math/stdlib utilities are available; the code runs in an isolated sandbox with a short timeout and no network or filesystem access.
- NO TRAINING OR FITTING IS ALLOWED: do not generate synthetic training data or run gradient descent, optimization, least-squares fitting (`lstsq`, `minimize`, `polyfit`), or any iterative fitting loop. Edit the weights directly from mathematical and domain principles.
- Start from copies of `W_small`. Every key in the returned dict must match the exact big-task name and shape above, with finite `np.float32` arrays.
