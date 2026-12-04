Here is an automated ZERO-DATA diagnostic of the neural network and weights you just built (computed strictly on analytical test patterns — zero real clips, zero labels):

{diagnostic_report}

INSPECT CAREFULLY:
1. **Logit calibration & anti-collapse**: On `sector_cone_flat`, `sector_cone_speckle`, and `random_noise_16`, does one class dominate all predictions or shift wildly across gain levels (`dark_uniform` -> `mid_uniform` -> `bright_uniform`)? In a well-calibrated zero-data classifier, neutral/noise inputs should have roughly balanced baseline logits across all {n_classes} views rather than 100% collapsing onto a single class.
2. **Spatial Jacobian maps (`7x7` `d(logit_c - mean_logit)/dx`)**: Verify that for each view, `+` (where brighter myocardial walls/septum/valves increase that view's logit) and `-` (where darker blood-filled chambers increase that view's logit) match real echocardiographic geometry (`row 0` = probe apex at top, `row 6` = far field at bottom, `col 0..6` = left to right) and are NOT sign-inverted or dominated by sector-boundary artifacts!
3. **Temporal & ring sensitivity**: Compare `sector_cone_flat` vs `sector_ring_pulsing` to verify temporal/ring pathways respond as intended.

If your network and weights look clean and well-calibrated, reply `KEEP` with no code block.
If you want to fix any calibration, sign, spatial geometry, or architectural issue, reply with revised ```python``` block(s): either BOTH `build_model` and `build_weights` blocks, or a single `build_weights` block if keeping `model.py` unchanged.
