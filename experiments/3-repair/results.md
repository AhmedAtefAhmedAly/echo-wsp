# Repair: results

One row per session. Precision and recall: of the tensors the repair changed, how many the fault had touched, and of those touched, how many were changed. Recovered: (repaired − damaged) / (original − damaged) for ejection fraction (EF, RMSE) and aortic stenosis (AS, AUROC); blank when the fault did not hurt that task.

| Case | Frontier model | Status | Code runs | Precision | Recall | EF recovered | AS recovered |
|---|---|---|---|---|---|---|---|
| ea_control | GPT-6.2-astra | repaired | 40 |  |  |  |  |
| ea_control | Claude Fable 5.2 | repaired | 21 | 0.00 |  |  |  |
| ea_control | Claude Opus 5.5 | repaired | 58 | 0.00 |  |  |  |
| ea_control | GPT-6.2-sol | repaired | 15 |  |  |  |  |
| ea_temporal_all | GPT-6.2-astra | repaired | 1 | 1.00 | 0.50 | -0.05 |  |
| ea_temporal_all | GPT-6.2-astra | repaired | 11 | 1.00 | 1.00 | 0.02 |  |
| ea_temporal_all | Claude Fable 5.2 | repaired | 18 |  | 0.00 | -0.00 |  |
| ea_temporal_all | Claude Opus 5.5 | repaired | 23 | 1.00 | 0.50 | -0.00 |  |
| ea_temporal_all | GPT-6.2-sol | repaired | 3 | 1.00 | 1.00 | -0.04 |  |
| ea_temporal_all | GPT-6.2-sol | repaired | 6 | 1.00 | 0.50 | -0.04 |  |
| ea_temporal_early | GPT-6.2-astra | repaired | 13 | 1.00 | 1.00 | 0.05 | 1.69 |
| ea_temporal_early | Claude Fable 5.2 | repaired | 21 | 0.00 | 0.00 | -0.03 | 0.00 |
| ea_temporal_early | Claude Opus 5.5 | repaired | 17 | 1.00 | 1.00 | 0.01 | 1.73 |
| ea_temporal_early | GPT-6.2-sol | repaired | 7 | 1.00 | 1.00 | 0.11 | 0.31 |
| ep_block0_attn | GPT-6.2-astra | repaired | 8 | 1.00 | 0.50 | 0.27 | 0.62 |
| ep_block0_attn | Claude Fable 5.2 | repaired | 47 | 1.00 | 0.50 | 0.29 | 0.67 |
| ep_block0_attn | Claude Opus 5.5 | repaired | 82 | 0.00 | 0.00 | -0.02 | -0.04 |
| ep_block0_attn | GPT-6.2-sol | repaired | 8 | 0.00 | 0.00 | -4.04 | -0.84 |
| ep_control | GPT-6.2-astra | repaired | 24 |  |  |  |  |
| ep_control | Claude Fable 5.2 | repaired | 36 |  |  |  |  |
| ep_control | Claude Opus 5.5 | repaired | 100 | 0.00 |  |  |  |
| ep_control | GPT-6.2-sol | repaired | 16 |  |  |  |  |
| ep_kinetics_3_7 | GPT-6.2-astra | repaired | 59 | 1.00 | 0.30 | -0.02 | -0.15 |
| ep_kinetics_3_7 | Claude Fable 5.2 | repaired | 63 |  | 0.00 | -0.00 | 0.00 |
| ep_kinetics_3_7 | Claude Opus 5.5 | repaired | 97 | 0.00 | 0.00 | 0.03 | -0.11 |
| ep_kinetics_3_7 | GPT-6.2-sol | repaired | 18 |  | 0.00 | -0.00 | 0.00 |
| ep_noise_all | GPT-6.2-astra | repaired | 22 | 1.00 | 1.00 | 0.41 | 0.59 |
| ep_noise_all | Claude Fable 5.2 | repaired | 63 | 1.00 | 0.00 | 0.01 | 0.28 |
| ep_noise_all | Claude Opus 5.5 | repaired | 124 |  | 0.00 | -0.00 | 0.00 |
| ep_noise_all | GPT-6.2-sol | repaired | 10 | 0.00 | 0.00 | -0.31 | -0.02 |
| ep_relpos_t | GPT-6.2-astra | repaired | 16 | 1.00 | 1.00 | -0.04 |  |
| ep_relpos_t | Claude Fable 5.2 | repaired | 32 |  | 0.00 | -0.00 |  |
| ep_relpos_t | Claude Opus 5.5 | repaired | 19 | 1.00 | 1.00 | -0.02 |  |
| ep_relpos_t | GPT-6.2-sol | repaired | 7 | 1.00 | 1.00 | 0.09 |  |
| ep_stem_motion | GPT-6.2-astra | repaired | 20 | 1.00 | 1.00 | 1.00 |  |
| ep_stem_motion | Claude Fable 5.2 | repaired | 37 |  | 0.00 | -0.00 |  |
| ep_stem_motion | Claude Opus 5.5 | repaired | 100 |  | 0.00 | -0.00 |  |
| ep_stem_motion | GPT-6.2-sol | repaired | 17 | 1.00 | 1.00 | 1.00 |  |
| ep_time_collapse | GPT-6.2-astra | repaired | 3 | 1.00 | 1.00 | 0.10 | -0.41 |
| ep_time_collapse | GPT-6.2-astra | repaired | 9 | 1.00 | 1.00 | 0.08 | -0.26 |
| ep_time_collapse | Claude Fable 5.2 | repaired | 28 | 1.00 | 1.00 | 0.09 | -0.30 |
| ep_time_collapse | Claude Opus 5.5 | repaired | 14 | 1.00 | 1.00 | 0.10 | -0.41 |
| ep_time_collapse | GPT-6.2-sol | repaired | 3 | 1.00 | 0.98 | 0.09 | -0.54 |
| ep_time_collapse | GPT-6.2-sol | repaired | 6 | 0.93 | 0.82 | 0.08 | -0.38 |

All columns, including the clean, damaged and repaired scores, are in `scores.csv`.
