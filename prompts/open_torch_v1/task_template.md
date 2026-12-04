{headline}

TASK.
{task_block}

INPUT AND OUTPUT.
- The model receives {t_frames} frames from an echocardiography clip as a `torch.float32` tensor `x` of shape `(B, {t_frames}, {img_size}, {img_size})` with values in `[0, 1]`.
- {output_line}

OUTPUT FORMAT.
Reply in one turn with a single ```python ... ``` code block (using `torch`, `torch.nn`, `torch.nn.functional`, and `math`) that defines two functions:
- `build_model() -> nn.Module`: constructs and returns the network architecture.
- `set_weights(model: nn.Module) -> None`: sets all weights of `model` directly in PyTorch (`with torch.no_grad(): ...`).

RULES.
- Parameter limit: `1 <= sum(p.numel() for p in model.parameters()) <= 10_000_000`.
- `model` must be an actual neural network (`torch.nn.Module`) whose task logic lives in its weights, not hand-crafted image-processing heuristics in `forward()`.
- Write the weights from scratch in one shot with no training data, no pretrained weights, no gradient descent, and no optimization.
