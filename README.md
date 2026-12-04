# Echo weight-space programming

Echocardiography foundation models are trained by gradient descent and are largely opaque. *Weight-space
programming* means having a large language model read, edit and write a network's weights directly, with no
training. This repository holds the code and the records of a study that asks whether it can help us understand
echo models. Four frontier models (Claude Opus 5.5, Claude Fable 5.2, GPT-6.2-astra and GPT-6.2-sol) worked
directly on the weights of six echo foundation models (EchoAlign, EchoPrime, PanEcho, EchoCLIP, EchoFM,
EchoJEPA). They never saw an echo clip.

| | Experiment | The frontier model is asked to … |
|---|---|---|
| 1 | [Identification](experiments/1-identify/) | say how an echo model was built and trained, from its anonymised weights |
| 2 | [Programming](experiments/2-program/) | set every weight of an empty network so that it classifies echo clips |
| 3 | [Repair](experiments/3-repair/) | find and undo a fault introduced into EchoPrime or EchoAlign |
| 4 | [Weight ablations](experiments/4-ablations/) | (no frontier model) test whether the details they read matter |

## What is here

```
experiments/            one folder per experiment, each with:
  README.md               the question and the setup
  results.md              the results as tables
  scores.csv              the same, every number
  sessions/               every model session as a readable transcript
prompts/                every prompt shown to a frontier model, word for word
answer_key/             the ground truth: which export is which model, the faults, evaluation-set settings
wsp/  scripts/  configs/  tests/  handwritten/  container/  pyproject.toml
                        the code that ran the study
```

Each transcript gives the frontier model's written replies word for word, with the output of each code run.
Reasoning the model did not write into a reply is not shown.

## Citation

If you find this work useful, please cite:

```bibtex
@misc{aly2026weightspace,
  title        = {Understanding Echocardiography Foundation Models through Weight Space Programming},
  author       = {Aly, Ahmed and Mecharbat, Lotfi Abdelkrim and Saeed, Numan and Yaqub, Mohammad},
  year         = {2026},
  howpublished = {Research blog, MBZUAI},
  url          = {https://biomedia-mbzuai.github.io/EchoAlign/blog/weight-space-programming/}
}
```

## Licence

MIT; see [`LICENSE`](LICENSE).
