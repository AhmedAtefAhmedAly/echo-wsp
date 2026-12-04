# 1 · Identification

**Question.** What can a frontier model tell about a trained echo foundation model from its weights alone?

**Setup.** In separate sessions, each of four frontier models (Claude Opus 5.5, Claude Fable 5.2, GPT-6.2-astra,
GPT-6.2-sol) received the core-layer weights of one of six echo foundation models (EchoAlign, EchoPrime, PanEcho,
EchoCLIP, EchoFM, EchoJEPA): float32 arrays with their original shapes, tensor names replaced by `T000`, `T001`, ...
The stem, class tokens, final norm and output heads were withheld, and so was the model's name. The frontier model
could run numpy and scipy code up to 100 times in a sealed sandbox with no network, and a forward pass of any kind
was forbidden and audited after every run. It then described the architecture and chose the pretraining objective
from four options (A latent prediction, B masked reconstruction, C contrastive, D supervised), with probabilities.
24 sessions: 4 frontier models × 6 echo models.

**Files.**

- `results.md`: the objective each frontier model chose for each echo model, against the truth.
- `sessions/<frontier model>-<echo model>.md`: each session in full: the written replies word for word, the
  output of each code run and the final answer. The prompt is `prompts/v1/task.md`.
- The mapping from anonymised export to echo model is in `answer_key/<id>.json`.
