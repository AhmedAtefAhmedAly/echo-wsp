# Identification: results

Pretraining objective chosen by each frontier model (A latent prediction, B masked reconstruction, C contrastive, D supervised), whether it was right, and the probability it gave the true objective.

| Echo model | True | Claude Opus 5.5 | Claude Fable 5.2 | GPT-6.2-astra | GPT-6.2-sol |
|---|---|---|---|---|---|
| EchoAlign | C | D ✗ (0.25) | D ✗ (0.07) | D ✗ (0.02) | D ✗ (0.04) |
| EchoPrime | C | D ✗ (0.06) | D ✗ (0.06) | D ✗ (0.00) | D ✗ (0.00) |
| PanEcho | D | D ✓ (0.70) | D ✓ (0.65) | D ✓ (0.58) | B ✗ (0.21) |
| EchoCLIP | C | D ✗ (0.22) | C ✓ (0.60) | D ✗ (0.07) | D ✗ (0.19) |
| EchoFM | B | B ✓ (0.45) | D ✗ (0.20) | D ✗ (0.11) | B ✓ (0.45) |
| EchoJEPA | A | B ✗ (0.20) | A ✓ (0.86) | A ✓ (0.98) | A ✓ (0.79) |
