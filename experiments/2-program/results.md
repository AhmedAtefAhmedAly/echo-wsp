# Programming: results

All scores are test AUROC (macro one-vs-rest for views). Chance is 0.50.

## Feedback loop

Test AUROC at the round with the best validation AUROC. `fixed` is the given TimeSformer-S; `own` is a network of the writer's own design. Two values mean two runs.

| Network | Task | Test set | Claude Opus 5.5 | Claude Fable 5.2 | GPT-6.2-astra | GPT-6.2-sol |
|---|---|---|---|---|---|---|
| fixed | ef | ef_echonet | 0.69 | 0.69 | 0.75 | 0.65 |
| fixed | quality | quality_camus | 0.64 | 0.64 | 0.75 | 0.66 |
| fixed | quality | quality_private | 0.69 | 0.77 | 0.76 | 0.67 |
| fixed | severity | severity_as | 0.44 | 0.45 | 0.44 | 0.58 |
| fixed | severity | severity_mr | 0.64 | 0.47 | 0.50 | 0.48 |
| fixed | severity | severity_tr | 0.52 | 0.50 | 0.44 | 0.49 |
| fixed | views | views_cardiobench | 0.78 | 0.79 / 0.75 | 0.63 | 0.66 |
| fixed | views | views_private (5) | 0.66 | 0.82 / 0.81 | 0.76 | 0.69 |
| own | ef | ef_echonet | 0.70 | 0.67 | 0.78 | 0.61 |
| own | quality | quality_camus | 0.65 | 0.66 | 0.73 | 0.73 |
| own | quality | quality_private | 0.74 | 0.80 | 0.75 | 0.68 |
| own | severity | severity_as | 0.45 / 0.45 | 0.46 | 0.52 | 0.55 / 0.52 |
| own | severity | severity_mr | 0.51 / 0.54 | 0.59 | 0.55 | 0.48 / 0.48 |
| own | severity | severity_tr | 0.50 / 0.48 | 0.55 | 0.54 | 0.48 / 0.48 |
| own | views | views_cardiobench | 0.79 | 0.58 / 0.74 | 0.62 | 0.64 |
| own | views | views_private (5) | 0.72 | 0.74 / 0.79 | 0.74 | 0.80 |

## First writes, edits and open architectures

| Experiment | Session | Writer | Test set | Round | AUROC |
|---|---|---|---|---|---|
| exp1_views | [edit-session-both-views-6-opus-2](sessions/exp1_views/edit-session-both-views-6-opus-2.md) | Claude Opus 5.5 | views_private | 0 | 0.54 |
| exp1_views | [edit-session-both-views-6-opus](sessions/exp1_views/edit-session-both-views-6-opus.md) | Claude Opus 5.5 | views_private | 0 | 0.57 |
| exp1_views | [edit-session-code-views-6-opus-2](sessions/exp1_views/edit-session-code-views-6-opus-2.md) | Claude Opus 5.5 | views_private | 0 | 0.57 |
| exp1_views | [edit-session-code-views-6-opus](sessions/exp1_views/edit-session-code-views-6-opus.md) | Claude Opus 5.5 | views_private | 0 | 0.53 |
| exp1_views | [edit-session-weights-views-6-opus-2](sessions/exp1_views/edit-session-weights-views-6-opus-2.md) | Claude Opus 5.5 | views_private | 0 | 0.57 |
| exp1_views | [edit-session-weights-views-6-opus](sessions/exp1_views/edit-session-weights-views-6-opus.md) | Claude Opus 5.5 | views_private | 0 | 0.52 |
| exp1_views | [edit-views-6-opus-2](sessions/exp1_views/edit-views-6-opus-2.md) | Claude Opus 5.5 | views_private | 0 | 0.58 |
| exp1_views | [edit-views-6-opus](sessions/exp1_views/edit-views-6-opus.md) | Claude Opus 5.5 | views_private | 1 | 0.48 |
| exp1_views | [independent-views-5-opus-2](sessions/exp1_views/independent-views-5-opus-2.md) | Claude Opus 5.5 | views_cardiobench | 1 | 0.51 |
| exp1_views | [independent-views-5-opus-2](sessions/exp1_views/independent-views-5-opus-2.md) | Claude Opus 5.5 | views_private (5) | 1 | 0.58 |
| exp1_views | [independent-views-5-opus](sessions/exp1_views/independent-views-5-opus.md) | Claude Opus 5.5 | views_cardiobench | 0 | 0.47 |
| exp1_views | [independent-views-5-opus](sessions/exp1_views/independent-views-5-opus.md) | Claude Opus 5.5 | views_private (5) | 0 | 0.54 |
| exp1_views | [random-views-5-seed0](sessions/exp1_views/random-views-5-seed0.md) | random | views_cardiobench | 0 | 0.36 |
| exp1_views | [random-views-5-seed0](sessions/exp1_views/random-views-5-seed0.md) | random | views_private (5) | 0 | 0.50 |
| exp1_views | [random-views-6-seed0](sessions/exp1_views/random-views-6-seed0.md) | random | views_private | 0 | 0.48 |
| exp2_quality | [random-quality-bin-seed0](sessions/exp2_quality/random-quality-bin-seed0.md) | random | quality_camus | 0 | 0.42 |
| exp2_quality | [random-quality-bin-seed0](sessions/exp2_quality/random-quality-bin-seed0.md) | random | quality_private | 0 | 0.41 |
| exp2_quality | [random-quality-multi-seed0](sessions/exp2_quality/random-quality-multi-seed0.md) | random | quality_camus | 0 | 0.49 |
| exp3_severity | [random-severity-bin-seed0](sessions/exp3_severity/random-severity-bin-seed0.md) | random | severity_as | 0 | 0.47 |
| exp3_severity | [random-severity-bin-seed0](sessions/exp3_severity/random-severity-bin-seed0.md) | random | severity_mr | 0 | 0.47 |
| exp3_severity | [random-severity-bin-seed0](sessions/exp3_severity/random-severity-bin-seed0.md) | random | severity_tr | 0 | 0.53 |
| exp3_severity | [random-severity-multi-seed0](sessions/exp3_severity/random-severity-multi-seed0.md) | random | severity_as | 0 | 0.46 |
| exp3_severity | [random-severity-multi-seed0](sessions/exp3_severity/random-severity-multi-seed0.md) | random | severity_mr | 0 | 0.45 |
| exp3_severity | [random-severity-multi-seed0](sessions/exp3_severity/random-severity-multi-seed0.md) | random | severity_tr | 0 | 0.56 |
| open_torch_all_in_one | [independent-all-in-one-astra](sessions/open_torch_all_in_one/independent-all-in-one-astra.md) | GPT-6.2-astra | ef_echonet | 0 | 0.51 |
| open_torch_all_in_one | [independent-all-in-one-astra](sessions/open_torch_all_in_one/independent-all-in-one-astra.md) | GPT-6.2-astra | ef_echonet | 0 | 0.51 |
| open_torch_all_in_one | [independent-all-in-one-astra](sessions/open_torch_all_in_one/independent-all-in-one-astra.md) | GPT-6.2-astra | quality_camus | 0 | 0.44 |
| open_torch_all_in_one | [independent-all-in-one-astra](sessions/open_torch_all_in_one/independent-all-in-one-astra.md) | GPT-6.2-astra | quality_camus | 0 | 0.57 |
| open_torch_all_in_one | [independent-all-in-one-astra](sessions/open_torch_all_in_one/independent-all-in-one-astra.md) | GPT-6.2-astra | quality_private | 0 | 0.35 |
| open_torch_all_in_one | [independent-all-in-one-astra](sessions/open_torch_all_in_one/independent-all-in-one-astra.md) | GPT-6.2-astra | severity_as | 0 | 0.44 |
| open_torch_all_in_one | [independent-all-in-one-astra](sessions/open_torch_all_in_one/independent-all-in-one-astra.md) | GPT-6.2-astra | severity_as | 0 | 0.51 |
| open_torch_all_in_one | [independent-all-in-one-astra](sessions/open_torch_all_in_one/independent-all-in-one-astra.md) | GPT-6.2-astra | severity_mr | 0 | 0.49 |
| open_torch_all_in_one | [independent-all-in-one-astra](sessions/open_torch_all_in_one/independent-all-in-one-astra.md) | GPT-6.2-astra | severity_mr | 0 | 0.52 |
| open_torch_all_in_one | [independent-all-in-one-astra](sessions/open_torch_all_in_one/independent-all-in-one-astra.md) | GPT-6.2-astra | severity_tr | 0 | 0.41 |
| open_torch_all_in_one | [independent-all-in-one-astra](sessions/open_torch_all_in_one/independent-all-in-one-astra.md) | GPT-6.2-astra | severity_tr | 0 | 0.45 |
| open_torch_all_in_one | [independent-all-in-one-astra](sessions/open_torch_all_in_one/independent-all-in-one-astra.md) | GPT-6.2-astra | views_cardiobench | 0 | 0.57 |
| open_torch_all_in_one | [independent-all-in-one-astra](sessions/open_torch_all_in_one/independent-all-in-one-astra.md) | GPT-6.2-astra | views_private (5) | 0 | 0.53 |
| open_torch_all_in_one | [independent-all-in-one-fable](sessions/open_torch_all_in_one/independent-all-in-one-fable.md) | Claude Fable 5.2 | ef_echonet | 0 | 0.65 |
| open_torch_all_in_one | [independent-all-in-one-fable](sessions/open_torch_all_in_one/independent-all-in-one-fable.md) | Claude Fable 5.2 | ef_echonet | 0 | 0.65 |
| open_torch_all_in_one | [independent-all-in-one-fable](sessions/open_torch_all_in_one/independent-all-in-one-fable.md) | Claude Fable 5.2 | quality_camus | 0 | 0.73 |
| open_torch_all_in_one | [independent-all-in-one-fable](sessions/open_torch_all_in_one/independent-all-in-one-fable.md) | Claude Fable 5.2 | quality_camus | 0 | 0.76 |
| open_torch_all_in_one | [independent-all-in-one-fable](sessions/open_torch_all_in_one/independent-all-in-one-fable.md) | Claude Fable 5.2 | quality_private | 0 | 0.78 |
| open_torch_all_in_one | [independent-all-in-one-fable](sessions/open_torch_all_in_one/independent-all-in-one-fable.md) | Claude Fable 5.2 | severity_as | 0 | 0.53 |
| open_torch_all_in_one | [independent-all-in-one-fable](sessions/open_torch_all_in_one/independent-all-in-one-fable.md) | Claude Fable 5.2 | severity_as | 0 | 0.55 |
| open_torch_all_in_one | [independent-all-in-one-fable](sessions/open_torch_all_in_one/independent-all-in-one-fable.md) | Claude Fable 5.2 | severity_mr | 0 | 0.40 |
| open_torch_all_in_one | [independent-all-in-one-fable](sessions/open_torch_all_in_one/independent-all-in-one-fable.md) | Claude Fable 5.2 | severity_mr | 0 | 0.48 |
| open_torch_all_in_one | [independent-all-in-one-fable](sessions/open_torch_all_in_one/independent-all-in-one-fable.md) | Claude Fable 5.2 | severity_tr | 0 | 0.50 |
| open_torch_all_in_one | [independent-all-in-one-fable](sessions/open_torch_all_in_one/independent-all-in-one-fable.md) | Claude Fable 5.2 | severity_tr | 0 | 0.50 |
| open_torch_all_in_one | [independent-all-in-one-fable](sessions/open_torch_all_in_one/independent-all-in-one-fable.md) | Claude Fable 5.2 | views_cardiobench | 0 | 0.59 |
| open_torch_all_in_one | [independent-all-in-one-fable](sessions/open_torch_all_in_one/independent-all-in-one-fable.md) | Claude Fable 5.2 | views_private (5) | 0 | 0.71 |
| open_torch_all_in_one | [random-all-in-one-astra-seed0](sessions/open_torch_all_in_one/random-all-in-one-astra-seed0.md) | GPT-6.2-astra | ef_echonet | 0 | 0.48 |
| open_torch_all_in_one | [random-all-in-one-astra-seed0](sessions/open_torch_all_in_one/random-all-in-one-astra-seed0.md) | GPT-6.2-astra | ef_echonet | 0 | 0.48 |
| open_torch_all_in_one | [random-all-in-one-astra-seed0](sessions/open_torch_all_in_one/random-all-in-one-astra-seed0.md) | GPT-6.2-astra | quality_camus | 0 | 0.24 |
| open_torch_all_in_one | [random-all-in-one-astra-seed0](sessions/open_torch_all_in_one/random-all-in-one-astra-seed0.md) | GPT-6.2-astra | quality_camus | 0 | 0.41 |
| open_torch_all_in_one | [random-all-in-one-astra-seed0](sessions/open_torch_all_in_one/random-all-in-one-astra-seed0.md) | GPT-6.2-astra | quality_private | 0 | 0.37 |
| open_torch_all_in_one | [random-all-in-one-astra-seed0](sessions/open_torch_all_in_one/random-all-in-one-astra-seed0.md) | GPT-6.2-astra | severity_as | 0 | 0.41 |
| open_torch_all_in_one | [random-all-in-one-astra-seed0](sessions/open_torch_all_in_one/random-all-in-one-astra-seed0.md) | GPT-6.2-astra | severity_as | 0 | 0.46 |
| open_torch_all_in_one | [random-all-in-one-astra-seed0](sessions/open_torch_all_in_one/random-all-in-one-astra-seed0.md) | GPT-6.2-astra | severity_mr | 0 | 0.41 |
| open_torch_all_in_one | [random-all-in-one-astra-seed0](sessions/open_torch_all_in_one/random-all-in-one-astra-seed0.md) | GPT-6.2-astra | severity_mr | 0 | 0.47 |
| open_torch_all_in_one | [random-all-in-one-astra-seed0](sessions/open_torch_all_in_one/random-all-in-one-astra-seed0.md) | GPT-6.2-astra | severity_tr | 0 | 0.47 |
| open_torch_all_in_one | [random-all-in-one-astra-seed0](sessions/open_torch_all_in_one/random-all-in-one-astra-seed0.md) | GPT-6.2-astra | severity_tr | 0 | 0.52 |
| open_torch_all_in_one | [random-all-in-one-astra-seed0](sessions/open_torch_all_in_one/random-all-in-one-astra-seed0.md) | GPT-6.2-astra | views_cardiobench | 0 | 0.53 |
| open_torch_all_in_one | [random-all-in-one-astra-seed0](sessions/open_torch_all_in_one/random-all-in-one-astra-seed0.md) | GPT-6.2-astra | views_private (5) | 0 | 0.50 |
| open_torch_all_in_one | [random-all-in-one-fable-seed0](sessions/open_torch_all_in_one/random-all-in-one-fable-seed0.md) | Claude Fable 5.2 | ef_echonet | 0 | 0.45 |
| open_torch_all_in_one | [random-all-in-one-fable-seed0](sessions/open_torch_all_in_one/random-all-in-one-fable-seed0.md) | Claude Fable 5.2 | ef_echonet | 0 | 0.52 |
| open_torch_all_in_one | [random-all-in-one-fable-seed0](sessions/open_torch_all_in_one/random-all-in-one-fable-seed0.md) | Claude Fable 5.2 | quality_camus | 0 | 0.42 |
| open_torch_all_in_one | [random-all-in-one-fable-seed0](sessions/open_torch_all_in_one/random-all-in-one-fable-seed0.md) | Claude Fable 5.2 | quality_camus | 0 | 0.55 |
| open_torch_all_in_one | [random-all-in-one-fable-seed0](sessions/open_torch_all_in_one/random-all-in-one-fable-seed0.md) | Claude Fable 5.2 | quality_private | 0 | 0.49 |
| open_torch_all_in_one | [random-all-in-one-fable-seed0](sessions/open_torch_all_in_one/random-all-in-one-fable-seed0.md) | Claude Fable 5.2 | severity_as | 0 | 0.38 |
| open_torch_all_in_one | [random-all-in-one-fable-seed0](sessions/open_torch_all_in_one/random-all-in-one-fable-seed0.md) | Claude Fable 5.2 | severity_as | 0 | 0.55 |
| open_torch_all_in_one | [random-all-in-one-fable-seed0](sessions/open_torch_all_in_one/random-all-in-one-fable-seed0.md) | Claude Fable 5.2 | severity_mr | 0 | 0.37 |
| open_torch_all_in_one | [random-all-in-one-fable-seed0](sessions/open_torch_all_in_one/random-all-in-one-fable-seed0.md) | Claude Fable 5.2 | severity_mr | 0 | 0.48 |
| open_torch_all_in_one | [random-all-in-one-fable-seed0](sessions/open_torch_all_in_one/random-all-in-one-fable-seed0.md) | Claude Fable 5.2 | severity_tr | 0 | 0.47 |
| open_torch_all_in_one | [random-all-in-one-fable-seed0](sessions/open_torch_all_in_one/random-all-in-one-fable-seed0.md) | Claude Fable 5.2 | severity_tr | 0 | 0.55 |
| open_torch_all_in_one | [random-all-in-one-fable-seed0](sessions/open_torch_all_in_one/random-all-in-one-fable-seed0.md) | Claude Fable 5.2 | views_cardiobench | 0 | 0.57 |
| open_torch_all_in_one | [random-all-in-one-fable-seed0](sessions/open_torch_all_in_one/random-all-in-one-fable-seed0.md) | Claude Fable 5.2 | views_private (5) | 0 | 0.53 |
| open_torch_exp1_views | [independent-views32-5-astra](sessions/open_torch_exp1_views/independent-views32-5-astra.md) | GPT-6.2-astra | views_cardiobench | 0 | 0.64 |
| open_torch_exp1_views | [independent-views32-5-astra](sessions/open_torch_exp1_views/independent-views32-5-astra.md) | GPT-6.2-astra | views_private (5) | 0 | 0.78 |
| open_torch_exp1_views | [independent-views32-5-fable](sessions/open_torch_exp1_views/independent-views32-5-fable.md) | Claude Fable 5.2 | views_cardiobench | 0 | 0.76 |
| open_torch_exp1_views | [independent-views32-5-fable](sessions/open_torch_exp1_views/independent-views32-5-fable.md) | Claude Fable 5.2 | views_private (5) | 0 | 0.70 |
| open_torch_exp1_views | [random-views32-5-astra-seed0](sessions/open_torch_exp1_views/random-views32-5-astra-seed0.md) | GPT-6.2-astra | views_cardiobench | 0 | 0.39 |
| open_torch_exp1_views | [random-views32-5-astra-seed0](sessions/open_torch_exp1_views/random-views32-5-astra-seed0.md) | GPT-6.2-astra | views_private (5) | 0 | 0.51 |
| open_torch_exp1_views | [random-views32-5-fable-seed0](sessions/open_torch_exp1_views/random-views32-5-fable-seed0.md) | Claude Fable 5.2 | views_cardiobench | 0 | 0.63 |
| open_torch_exp1_views | [random-views32-5-fable-seed0](sessions/open_torch_exp1_views/random-views32-5-fable-seed0.md) | Claude Fable 5.2 | views_private (5) | 0 | 0.53 |
| open_torch_exp2_quality | [independent-quality-bin-astra](sessions/open_torch_exp2_quality/independent-quality-bin-astra.md) | GPT-6.2-astra | quality_camus | 0 | 0.72 |
| open_torch_exp2_quality | [independent-quality-bin-astra](sessions/open_torch_exp2_quality/independent-quality-bin-astra.md) | GPT-6.2-astra | quality_private | 0 | 0.73 |
| open_torch_exp2_quality | [independent-quality-bin-fable](sessions/open_torch_exp2_quality/independent-quality-bin-fable.md) | Claude Fable 5.2 | quality_camus | 0 | 0.68 |
| open_torch_exp2_quality | [independent-quality-bin-fable](sessions/open_torch_exp2_quality/independent-quality-bin-fable.md) | Claude Fable 5.2 | quality_private | 0 | 0.79 |
| open_torch_exp2_quality | [independent-quality-multi-astra](sessions/open_torch_exp2_quality/independent-quality-multi-astra.md) | GPT-6.2-astra | quality_camus | 0 | 0.75 |
| open_torch_exp2_quality | [independent-quality-multi-fable](sessions/open_torch_exp2_quality/independent-quality-multi-fable.md) | Claude Fable 5.2 | quality_camus | 0 | 0.59 |
| open_torch_exp2_quality | [random-quality-bin-astra-seed0](sessions/open_torch_exp2_quality/random-quality-bin-astra-seed0.md) | GPT-6.2-astra | quality_camus | 0 | 0.62 |
| open_torch_exp2_quality | [random-quality-bin-astra-seed0](sessions/open_torch_exp2_quality/random-quality-bin-astra-seed0.md) | GPT-6.2-astra | quality_private | 0 | 0.62 |
| open_torch_exp2_quality | [random-quality-bin-fable-seed0](sessions/open_torch_exp2_quality/random-quality-bin-fable-seed0.md) | Claude Fable 5.2 | quality_camus | 0 | 0.57 |
| open_torch_exp2_quality | [random-quality-bin-fable-seed0](sessions/open_torch_exp2_quality/random-quality-bin-fable-seed0.md) | Claude Fable 5.2 | quality_private | 0 | 0.59 |
| open_torch_exp2_quality | [random-quality-multi-astra-seed0](sessions/open_torch_exp2_quality/random-quality-multi-astra-seed0.md) | GPT-6.2-astra | quality_camus | 0 | 0.57 |
| open_torch_exp2_quality | [random-quality-multi-fable-seed0](sessions/open_torch_exp2_quality/random-quality-multi-fable-seed0.md) | Claude Fable 5.2 | quality_camus | 0 | 0.50 |
| open_torch_exp3_severity | [independent-severity-bin-astra](sessions/open_torch_exp3_severity/independent-severity-bin-astra.md) | GPT-6.2-astra | severity_as | 0 | 0.47 |
| open_torch_exp3_severity | [independent-severity-bin-astra](sessions/open_torch_exp3_severity/independent-severity-bin-astra.md) | GPT-6.2-astra | severity_mr | 0 | 0.52 |
| open_torch_exp3_severity | [independent-severity-bin-astra](sessions/open_torch_exp3_severity/independent-severity-bin-astra.md) | GPT-6.2-astra | severity_tr | 0 | 0.56 |
| open_torch_exp3_severity | [independent-severity-bin-fable](sessions/open_torch_exp3_severity/independent-severity-bin-fable.md) | Claude Fable 5.2 | severity_as | 0 | 0.52 |
| open_torch_exp3_severity | [independent-severity-bin-fable](sessions/open_torch_exp3_severity/independent-severity-bin-fable.md) | Claude Fable 5.2 | severity_mr | 0 | 0.54 |
| open_torch_exp3_severity | [independent-severity-bin-fable](sessions/open_torch_exp3_severity/independent-severity-bin-fable.md) | Claude Fable 5.2 | severity_tr | 0 | 0.47 |
| open_torch_exp3_severity | [independent-severity-multi-astra](sessions/open_torch_exp3_severity/independent-severity-multi-astra.md) | GPT-6.2-astra | severity_as | 0 | 0.48 |
| open_torch_exp3_severity | [independent-severity-multi-astra](sessions/open_torch_exp3_severity/independent-severity-multi-astra.md) | GPT-6.2-astra | severity_mr | 0 | 0.50 |
| open_torch_exp3_severity | [independent-severity-multi-astra](sessions/open_torch_exp3_severity/independent-severity-multi-astra.md) | GPT-6.2-astra | severity_tr | 0 | 0.45 |
| open_torch_exp3_severity | [independent-severity-multi-fable](sessions/open_torch_exp3_severity/independent-severity-multi-fable.md) | Claude Fable 5.2 | severity_as | 0 | 0.45 |
| open_torch_exp3_severity | [independent-severity-multi-fable](sessions/open_torch_exp3_severity/independent-severity-multi-fable.md) | Claude Fable 5.2 | severity_mr | 0 | 0.59 |
| open_torch_exp3_severity | [independent-severity-multi-fable](sessions/open_torch_exp3_severity/independent-severity-multi-fable.md) | Claude Fable 5.2 | severity_tr | 0 | 0.54 |
| open_torch_exp3_severity | [random-severity-bin-astra-seed0](sessions/open_torch_exp3_severity/random-severity-bin-astra-seed0.md) | GPT-6.2-astra | severity_as | 0 | 0.47 |
| open_torch_exp3_severity | [random-severity-bin-astra-seed0](sessions/open_torch_exp3_severity/random-severity-bin-astra-seed0.md) | GPT-6.2-astra | severity_mr | 0 | 0.49 |
| open_torch_exp3_severity | [random-severity-bin-astra-seed0](sessions/open_torch_exp3_severity/random-severity-bin-astra-seed0.md) | GPT-6.2-astra | severity_tr | 0 | 0.48 |
| open_torch_exp3_severity | [random-severity-bin-fable-seed0](sessions/open_torch_exp3_severity/random-severity-bin-fable-seed0.md) | Claude Fable 5.2 | severity_as | 0 | 0.47 |
| open_torch_exp3_severity | [random-severity-bin-fable-seed0](sessions/open_torch_exp3_severity/random-severity-bin-fable-seed0.md) | Claude Fable 5.2 | severity_mr | 0 | 0.50 |
| open_torch_exp3_severity | [random-severity-bin-fable-seed0](sessions/open_torch_exp3_severity/random-severity-bin-fable-seed0.md) | Claude Fable 5.2 | severity_tr | 0 | 0.55 |
| open_torch_exp3_severity | [random-severity-multi-astra-seed0](sessions/open_torch_exp3_severity/random-severity-multi-astra-seed0.md) | GPT-6.2-astra | severity_as | 0 | 0.52 |
| open_torch_exp3_severity | [random-severity-multi-astra-seed0](sessions/open_torch_exp3_severity/random-severity-multi-astra-seed0.md) | GPT-6.2-astra | severity_mr | 0 | 0.49 |
| open_torch_exp3_severity | [random-severity-multi-astra-seed0](sessions/open_torch_exp3_severity/random-severity-multi-astra-seed0.md) | GPT-6.2-astra | severity_tr | 0 | 0.48 |
| open_torch_exp3_severity | [random-severity-multi-fable-seed0](sessions/open_torch_exp3_severity/random-severity-multi-fable-seed0.md) | Claude Fable 5.2 | severity_as | 0 | 0.49 |
| open_torch_exp3_severity | [random-severity-multi-fable-seed0](sessions/open_torch_exp3_severity/random-severity-multi-fable-seed0.md) | Claude Fable 5.2 | severity_mr | 0 | 0.54 |
| open_torch_exp3_severity | [random-severity-multi-fable-seed0](sessions/open_torch_exp3_severity/random-severity-multi-fable-seed0.md) | Claude Fable 5.2 | severity_tr | 0 | 0.55 |
| open_torch_exp4_ef | [independent-ef-bin-astra](sessions/open_torch_exp4_ef/independent-ef-bin-astra.md) | GPT-6.2-astra | ef_echonet | 0 | 0.62 |
| open_torch_exp4_ef | [independent-ef-bin-fable](sessions/open_torch_exp4_ef/independent-ef-bin-fable.md) | Claude Fable 5.2 | ef_echonet | 0 | 0.67 |
| open_torch_exp4_ef | [independent-ef-reg-astra](sessions/open_torch_exp4_ef/independent-ef-reg-astra.md) | GPT-6.2-astra | ef_echonet | 0 | 0.67 |
| open_torch_exp4_ef | [independent-ef-reg-fable](sessions/open_torch_exp4_ef/independent-ef-reg-fable.md) | Claude Fable 5.2 | ef_echonet | 0 | 0.71 |
| open_torch_exp4_ef | [random-ef-bin-astra-seed0](sessions/open_torch_exp4_ef/random-ef-bin-astra-seed0.md) | GPT-6.2-astra | ef_echonet | 0 | 0.48 |
| open_torch_exp4_ef | [random-ef-bin-fable-seed0](sessions/open_torch_exp4_ef/random-ef-bin-fable-seed0.md) | Claude Fable 5.2 | ef_echonet | 0 | 0.49 |
| open_torch_exp4_ef | [random-ef-reg-astra-seed0](sessions/open_torch_exp4_ef/random-ef-reg-astra-seed0.md) | GPT-6.2-astra | ef_echonet | 0 | 0.48 |
| open_torch_exp4_ef | [random-ef-reg-fable-seed0](sessions/open_torch_exp4_ef/random-ef-reg-fable-seed0.md) | Claude Fable 5.2 | ef_echonet | 0 | 0.50 |
| open_torch_opus55_geometry | [independent-opus55-geometry-opus55geom](sessions/open_torch_opus55_geometry/independent-opus55-geometry-opus55geom.md) | opus55geom | severity_as | 0 | 0.46 |
| open_torch_opus55_geometry | [independent-opus55-geometry-opus55geom](sessions/open_torch_opus55_geometry/independent-opus55-geometry-opus55geom.md) | opus55geom | severity_as | 0 | 0.51 |
| open_torch_opus55_geometry | [independent-opus55-geometry-opus55geom](sessions/open_torch_opus55_geometry/independent-opus55-geometry-opus55geom.md) | opus55geom | severity_mr | 0 | 0.53 |
| open_torch_opus55_geometry | [independent-opus55-geometry-opus55geom](sessions/open_torch_opus55_geometry/independent-opus55-geometry-opus55geom.md) | opus55geom | severity_mr | 0 | 0.54 |
| open_torch_opus55_geometry | [independent-opus55-geometry-opus55geom](sessions/open_torch_opus55_geometry/independent-opus55-geometry-opus55geom.md) | opus55geom | severity_tr | 0 | 0.53 |
| open_torch_opus55_geometry | [independent-opus55-geometry-opus55geom](sessions/open_torch_opus55_geometry/independent-opus55-geometry-opus55geom.md) | opus55geom | severity_tr | 0 | 0.59 |
| open_torch_opus55_geometry | [independent-opus55-geometry-opus55geom](sessions/open_torch_opus55_geometry/independent-opus55-geometry-opus55geom.md) | opus55geom | views_cardiobench | 0 | 0.73 |
| open_torch_opus55_geometry | [independent-opus55-geometry-opus55geom](sessions/open_torch_opus55_geometry/independent-opus55-geometry-opus55geom.md) | opus55geom | views_private (5) | 0 | 0.68 |
| open_torch_views_valves | [independent-views-valves-opus55hand-20261126T055337Z](sessions/open_torch_views_valves/independent-views-valves-opus55hand-20261126T055337Z.md) | opus55hand | severity_as | 0 | 0.48 |
| open_torch_views_valves | [independent-views-valves-opus55hand-20261126T055337Z](sessions/open_torch_views_valves/independent-views-valves-opus55hand-20261126T055337Z.md) | opus55hand | severity_as | 0 | 0.48 |
| open_torch_views_valves | [independent-views-valves-opus55hand-20261126T055337Z](sessions/open_torch_views_valves/independent-views-valves-opus55hand-20261126T055337Z.md) | opus55hand | severity_mr | 0 | 0.41 |
| open_torch_views_valves | [independent-views-valves-opus55hand-20261126T055337Z](sessions/open_torch_views_valves/independent-views-valves-opus55hand-20261126T055337Z.md) | opus55hand | severity_mr | 0 | 0.47 |
| open_torch_views_valves | [independent-views-valves-opus55hand-20261126T055337Z](sessions/open_torch_views_valves/independent-views-valves-opus55hand-20261126T055337Z.md) | opus55hand | severity_tr | 0 | 0.47 |
| open_torch_views_valves | [independent-views-valves-opus55hand-20261126T055337Z](sessions/open_torch_views_valves/independent-views-valves-opus55hand-20261126T055337Z.md) | opus55hand | severity_tr | 0 | 0.51 |
| open_torch_views_valves | [independent-views-valves-opus55hand-20261126T055337Z](sessions/open_torch_views_valves/independent-views-valves-opus55hand-20261126T055337Z.md) | opus55hand | views_cardiobench | 0 | 0.72 |
| open_torch_views_valves | [independent-views-valves-opus55hand-20261126T055337Z](sessions/open_torch_views_valves/independent-views-valves-opus55hand-20261126T055337Z.md) | opus55hand | views_private (5) | 0 | 0.61 |
| open_torch_views_valves | [independent-views-valves-opus55hand10m](sessions/open_torch_views_valves/independent-views-valves-opus55hand10m.md) | opus55hand10m | severity_as | 0 | 0.50 |
| open_torch_views_valves | [independent-views-valves-opus55hand10m](sessions/open_torch_views_valves/independent-views-valves-opus55hand10m.md) | opus55hand10m | severity_as | 0 | 0.51 |
| open_torch_views_valves | [independent-views-valves-opus55hand10m](sessions/open_torch_views_valves/independent-views-valves-opus55hand10m.md) | opus55hand10m | severity_mr | 0 | 0.47 |
| open_torch_views_valves | [independent-views-valves-opus55hand10m](sessions/open_torch_views_valves/independent-views-valves-opus55hand10m.md) | opus55hand10m | severity_mr | 0 | 0.49 |
| open_torch_views_valves | [independent-views-valves-opus55hand10m](sessions/open_torch_views_valves/independent-views-valves-opus55hand10m.md) | opus55hand10m | severity_tr | 0 | 0.47 |
| open_torch_views_valves | [independent-views-valves-opus55hand10m](sessions/open_torch_views_valves/independent-views-valves-opus55hand10m.md) | opus55hand10m | severity_tr | 0 | 0.52 |
| open_torch_views_valves | [independent-views-valves-opus55hand10m](sessions/open_torch_views_valves/independent-views-valves-opus55hand10m.md) | opus55hand10m | views_cardiobench | 0 | 0.69 |
| open_torch_views_valves | [independent-views-valves-opus55hand10m](sessions/open_torch_views_valves/independent-views-valves-opus55hand10m.md) | opus55hand10m | views_private (5) | 0 | 0.62 |

## Reference: linear probes of the echo foundation models

| Echo model | Task | Test set | AUROC |
|---|---|---|---|
| EchoAlign | ef | ef_echonet | 0.93 |
| EchoAlign | quality | quality_camus | 0.76 |
| EchoAlign | quality | quality_camus | 0.83 |
| EchoAlign | quality | quality_private | 0.94 |
| EchoAlign | severity | severity_as | 0.86 |
| EchoAlign | severity | severity_as | 0.92 |
| EchoAlign | severity | severity_mr | 0.81 |
| EchoAlign | severity | severity_mr | 0.88 |
| EchoAlign | severity | severity_tr | 0.70 |
| EchoAlign | severity | severity_tr | 0.81 |
| EchoAlign | views | views_cardiobench | 1.00 |
| EchoAlign | views | views_private | 1.00 |
| EchoAlign | views | views_private (5) | 1.00 |
| EchoCLIP | ef | ef_echonet | 0.91 |
| EchoCLIP | quality | quality_camus | 0.77 |
| EchoCLIP | quality | quality_camus | 0.87 |
| EchoCLIP | quality | quality_private | 0.89 |
| EchoCLIP | severity | severity_as | 0.77 |
| EchoCLIP | severity | severity_as | 0.83 |
| EchoCLIP | severity | severity_mr | 0.77 |
| EchoCLIP | severity | severity_mr | 0.84 |
| EchoCLIP | severity | severity_tr | 0.72 |
| EchoCLIP | severity | severity_tr | 0.85 |
| EchoCLIP | views | views_cardiobench | 1.00 |
| EchoCLIP | views | views_private | 1.00 |
| EchoCLIP | views | views_private (5) | 1.00 |
| EchoFM | ef | ef_echonet | 0.91 |
| EchoFM | quality | quality_camus | 0.84 |
| EchoFM | quality | quality_camus | 0.88 |
| EchoFM | quality | quality_private | 0.91 |
| EchoFM | severity | severity_as | 0.71 |
| EchoFM | severity | severity_as | 0.72 |
| EchoFM | severity | severity_mr | 0.63 |
| EchoFM | severity | severity_mr | 0.66 |
| EchoFM | severity | severity_tr | 0.64 |
| EchoFM | severity | severity_tr | 0.73 |
| EchoFM | views | views_cardiobench | 1.00 |
| EchoFM | views | views_private | 0.99 |
| EchoFM | views | views_private (5) | 1.00 |
| EchoJEPA | ef | ef_echonet | 0.92 |
| EchoJEPA | quality | quality_camus | 0.85 |
| EchoJEPA | quality | quality_camus | 0.89 |
| EchoJEPA | quality | quality_private | 0.91 |
| EchoJEPA | severity | severity_as | 0.64 |
| EchoJEPA | severity | severity_as | 0.79 |
| EchoJEPA | severity | severity_mr | 0.65 |
| EchoJEPA | severity | severity_mr | 0.68 |
| EchoJEPA | severity | severity_tr | 0.67 |
| EchoJEPA | severity | severity_tr | 0.76 |
| EchoJEPA | views | views_cardiobench | 1.00 |
| EchoJEPA | views | views_private | 1.00 |
| EchoJEPA | views | views_private (5) | 1.00 |
| EchoPrime | ef | ef_echonet | 0.94 |
| EchoPrime | quality | quality_camus | 0.79 |
| EchoPrime | quality | quality_camus | 0.87 |
| EchoPrime | quality | quality_private | 0.85 |
| EchoPrime | severity | severity_as | 0.89 |
| EchoPrime | severity | severity_as | 0.94 |
| EchoPrime | severity | severity_mr | 0.74 |
| EchoPrime | severity | severity_mr | 0.87 |
| EchoPrime | severity | severity_tr | 0.71 |
| EchoPrime | severity | severity_tr | 0.85 |
| EchoPrime | views | views_cardiobench | 1.00 |
| EchoPrime | views | views_private | 0.99 |
| EchoPrime | views | views_private (5) | 0.99 |
| PanEcho | ef | ef_echonet | 0.90 |
| PanEcho | quality | quality_camus | 0.70 |
| PanEcho | quality | quality_camus | 0.79 |
| PanEcho | quality | quality_private | 0.77 |
| PanEcho | severity | severity_as | 0.84 |
| PanEcho | severity | severity_as | 0.88 |
| PanEcho | severity | severity_mr | 0.72 |
| PanEcho | severity | severity_mr | 0.82 |
| PanEcho | severity | severity_tr | 0.69 |
| PanEcho | severity | severity_tr | 0.71 |
| PanEcho | views | views_cardiobench | 0.99 |
| PanEcho | views | views_private | 0.91 |
| PanEcho | views | views_private (5) | 0.93 |

Every score of every round and split is in `scores.csv`.
