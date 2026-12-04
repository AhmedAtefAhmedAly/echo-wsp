"""Compare small-task vs big-task scored runs on shared clips."""
import pandas as pd

from wsp.evalsets.select import binary_labels


def compare_add_class(small: pd.DataFrame, big: pd.DataFrame, new_class: str) -> dict:
    """Compare a 5-view run (`small`) against a 6-view run (`big`) that adds `new_class`."""
    shared = small.merge(big, on="clip_id", suffixes=("_small", "_big"), how="inner")
    if shared.empty:
        raise ValueError("small and big runs share no clip_ids")
    acc_small = float((shared["label_small"] == shared["pred_small"]).mean())
    acc_big_shared = float((shared["label_big"] == shared["pred_big"]).mean())
    changed = shared[shared["pred_small"] != shared["pred_big"]]
    pulled = float((shared["pred_big"] == new_class).mean())

    new_rows = big[big["label"] == new_class]
    new_recall = float((new_rows["pred"] == new_class).mean()) if not new_rows.empty else float("nan")
    return {
        "n_shared": int(len(shared)),
        "acc_small": acc_small,
        "acc_big_on_shared": acc_big_shared,
        "n_changed": int(len(changed)),
        "changed_clip_ids": changed["clip_id"].tolist(),
        "pulled_into_new": pulled,
        "new_class": new_class,
        "new_class_recall": new_recall,
    }


def compare_binary_to_multi(
    binary: pd.DataFrame,
    multi: pd.DataFrame,
    names: list[str],
    positive: list[str],
) -> dict:
    """Compare a binary run against a multiclass run collapsed to binary with the same rule."""
    bin_ids = set(binary["clip_id"])
    mul_ids = set(multi["clip_id"])
    if bin_ids != mul_ids:
        raise ValueError(f"clip sets differ between binary ({len(bin_ids)}) and multi ({len(mul_ids)}) runs")
    merged = binary.merge(multi, on="clip_id", suffixes=("_bin", "_mul"), how="inner")
    mul_pred_bin = binary_labels(merged["pred_mul"], names, positive)
    mul_lbl_bin = binary_labels(merged["label_mul"], names, positive)

    agree = merged["pred_bin"] == mul_pred_bin
    disagree_ids = merged.loc[~agree, "clip_id"].tolist()
    return {
        "n_clips": int(len(merged)),
        "agreement": float(agree.mean()),
        "n_disagree": int(len(disagree_ids)),
        "disagree_clip_ids": disagree_ids,
        "binary_acc_binary_model": float((merged["label_bin"] == merged["pred_bin"]).mean()),
        "binary_acc_multi_model": float((mul_lbl_bin == mul_pred_bin).mean()),
    }
