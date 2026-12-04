You are given ONLY the float32 weights `W` of a trained echocardiography video encoder, {model_name} ({arch_line}). A bug was introduced into these weights. This bug hurt the model's {hurt_tasks}. Find the bug and fix it by editing the weights directly.

WHAT THE MODEL DOES:
{model_hint}

EXACT MODEL ARCHITECTURE (the PyTorch module the weights belong to):
```
{architecture}
```

SUMMARY OF `W` (every tensor: name, shape, mean, std, min, max, L2 norm):
```
{weights_summary}
```

HOW YOU INVESTIGATE. First investigate the whole model with code: every block, not only the parts the hurt tasks point to. Take as long as you need. To run code, reply with exactly one code block that starts with ```python and ends with ```. We run it and reply with its printed output. Before your code runs, numpy is imported as np and W is a dict of the weight arrays by name, with their original shapes. numpy and scipy are available. Each run is a fresh process (nothing is kept between runs), may take up to {cell_timeout_s} seconds, and its output is cut at {output_chars} characters. There is no data, no network, no other checkpoint and no way to run the model.

RULES:
- Any linear algebra is allowed: SVD, eigendecompositions, projections, least squares, Procrustes alignment, matchings, sorting and the like.
- Not allowed: gradient descent, optimisers, or any iterative loop that minimises a loss.
- Do not run the model or any of its layers on any input.

HOW YOU FINISH. When you are done, reply with your diagnosis (where you think the bug is and why, in a few lines) and your repair: ONE code block that starts with ```repair (not ```python) and ends with ```, holding self-contained Python that defines `repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]`. That reply ends the session. Your function is run once, by us, on the weights as given; you will not see its output. It must return every key of `W` with the same name, shape and dtype, and finite values; return the tensors you don't change as they are. Only numpy, scipy and the Python standard library are available to it.

You get one repair.
