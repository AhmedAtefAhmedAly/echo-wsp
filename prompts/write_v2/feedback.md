Validation results for iteration {iteration} on {n_clips} held-out validation clips (aggregate metrics only; no raw clips or clip IDs are shown):

- Accuracy: {accuracy:.4f} | Balanced Accuracy: {balanced_accuracy:.4f} | Macro-F1: {macro_f1:.4f}
- Per-class recall: {recall_str}
- Mean predicted probability per class: {mean_prob_str}

Confusion matrix (rows = true class, columns = predicted class):
{confusion_table}

Active head structure of your current weights:
{active_summary}

Diagnose specifically what is failing or miscalibrated in your weights (e.g. which views are confused, which biases/scales are off, which spatial/temporal/edge features are missing or have the wrong sign) and write ONE revised ```python ... ``` code block defining `build_weights() -> dict[str, np.ndarray]` to improve validation balanced accuracy and macro-F1.

Remember: NO training or fitting loops, NO synthetic data optimization — write clean mathematical/domain weights directly.
