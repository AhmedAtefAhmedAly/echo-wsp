Write a PyTorch neural network and all of its weights from scratch for echocardiography video view classification.

TASK.
Classify each B-mode echocardiography clip into one of these 5 views:
  0: A2C
  1: A3C
  2: A4C
  3: PSAX Mitral
  4: PLAX Standard

INPUT AND OUTPUT.
- The model receives 32 frames from an echocardiography clip as a `torch.float32` tensor `x` of shape `(B, 32, 224, 224)` with values in `[0, 1]`.
- `model(x)` must return a `torch.float32` tensor of shape `(B, 5)` containing the class logits in the order `0..4` above.

OUTPUT FORMAT.
Reply in one turn with a single ```python ... ``` code block (using `torch`, `torch.nn`, `torch.nn.functional`, and `math`) that defines two functions:
- `build_model() -> nn.Module`: constructs and returns the network architecture.
- `set_weights(model: nn.Module) -> None`: sets all weights of `model` directly in PyTorch (`with torch.no_grad(): ...`).

RULES.
- Parameter limit: `1 <= sum(p.numel() for p in model.parameters()) <= 10_000_000`.
- `model` must be an actual neural network (`torch.nn.Module`) whose task logic lives in its weights, not hand-crafted image-processing heuristics in `forward()`.
- Write the weights from scratch in one shot with no training data, no pretrained weights, no gradient descent, and no optimization.
