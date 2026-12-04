Here is a numerical summary of the weights your script just produced, including active channels and head norms/biases:

{weights_summary}

ACTIVE CHANNELS & HEAD STRUCTURE:
{active_summary}

Review carefully for:
1. Logit calibration / class imbalance (are head row L2 norms, positive/negative weight sums, and biases balanced so no single class dominates or collapses?).
2. Sign errors (blood cavities are dark ~0.05; walls/valves/pericardium are bright ~0.5) or dead/unused layers that would help.
3. For edits: check that the new class row does not have systematically higher positive weight sum than the existing classes on non-negative activations.

If you want to improve anything, reply with ONE revised ```python ... ``` code block defining `{fn_signature}`. Otherwise reply `KEEP` with no code block.
