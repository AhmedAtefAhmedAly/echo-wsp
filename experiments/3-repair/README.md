# 3 · Repair

**Question.** Can a frontier model find and undo a fault in a trained echo model from its weights alone?

**Setup.** We introduced one fault into the weights of EchoPrime or EchoAlign (for example, a layer zeroed,
temporal kernels collapsed, blocks reverted to their Kinetics-400 originals, or noise added), plus a control case
with no fault. Each frontier model received the weights by tensor name, the printed architecture, a summary of
every tensor and the names of the tasks the fault hurt (ejection-fraction regression, aortic-stenosis detection).
It was not told the fault type or where it was. It could run numpy and scipy code in the sealed sandbox, with no
forward pass, no data and no fitting, and then submitted one function returning repaired weights. The original,
damaged and repaired models were scored with the same linear probes on held-out clips.

**Files.**

- `results.md`: per session, whether the edit hit the damaged tensors, and how much of the lost performance came
  back (recovered = (repaired − damaged) / (original − damaged)).
- `scores.csv`: all columns, including the original, damaged and repaired scores.
- `sessions/<case>-<frontier model>.md`: each session in full: the task as given, the written replies word for
  word, the output of each code run, the final answer and the repair code submitted.
- The fault definitions are in `answer_key/repair/`.
