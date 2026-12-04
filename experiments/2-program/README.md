# 2 · Programming

**Question.** What can a frontier model write into an empty echo network, without seeing a single echo clip?

**Setup.** The frontier model received the PyTorch source of a network, the input layout (16 frames of 224 × 224
greyscale), the class names and numpy. It received no echo clip, no label and no pretrained weights, and any
fitting (gradient descent, least squares, synthetic data) was banned. It set every weight by writing code. Four
tasks: echo view (five or six classes), image quality, valve-disease severity, and reduced ejection fraction.

- **Feedback loop** (`loop_fixed_*`, `loop_own_*`; all four frontier models). Five revision rounds. After each,
  the frontier model saw only validation scores. `fixed` is a given TimeSformer-S; `own` is a network of its own
  design. The reported round is the one with the best validation AUROC; test scores were never shown.
- **First write** (`exp1_views` … `exp4_ef`, `open_*`; mostly Opus). One write, then one revision with a summary
  of its own tensors and no scores. `random` arms are random-weight baselines.
- **Add a view** (`exp1_views/edit*`; Opus). Edit a written five-view network to add a sixth view.

Linear probes of the six echo foundation models are the learned reference.

**Files.**

- `results.md`: test AUROC per task, network and frontier model, with the probe reference.
- `scores.csv`: every score of every round, split and test set.
- `sessions/<experiment>/<run>.md`: each session in full: prompts, replies, the validation feedback shown, the
  code that set the weights, and its test AUROC per round.
