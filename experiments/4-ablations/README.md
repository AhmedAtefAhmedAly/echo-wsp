# 4 · Weight ablations

**Question.** Do the details the frontier models read from the weights matter to what the echo models compute?

**Setup.** Each ablation edits the weights of a trained echo model, for example zeroing EchoJEPA's attention key
bias, replacing EchoAlign's temporal attention with its spatial attention, returning parts of EchoPrime to its
Kinetics-400 starting point, or truncating EchoCLIP's last-stage matrices. We then re-extract frozen clip features
and fit the same linear probes. Scores are test AUROC (macro one-vs-rest for views) against the unablated model
through the same pipeline, with 95% intervals from a paired study-level bootstrap (1,000 resamples). No frontier
model is involved in this step.

**Files.**

- `results.md`: AUROC before and after each ablation, and the change with its interval.
- `scores.csv`: the same table as CSV.
- The operators are in `wsp/ablation.py` and the list of ablations in `configs/ablations.yaml`.
