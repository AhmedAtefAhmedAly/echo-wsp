"""Score a predictions CSV against a frozen manifest and write results/<run>/."""
from pathlib import Path
from typing import Literal

import pandas as pd

from wsp.evalsets.manifest import read_manifest
from wsp.hashing import sha256_file
from wsp.jsonio import write_json
from wsp.paths import EVAL_SETS, RESULTS
from wsp.scoring.metrics import OUTSIDE_COL, binary_metrics, bootstrap_ci, classification_metrics


def score_run(
    pred_csv: Path,
    set_name: str,
    task: Literal["multi", "binary"],
    subset: str | None,
    run: str,
    cfg: dict,
    eval_dir: Path = EVAL_SETS,
    results_dir: Path = RESULTS,
) -> dict:
    pred_csv = Path(pred_csv)
    entry = cfg["sets"][set_name]
    manifest, manifest_meta = read_manifest(set_name, out_dir=eval_dir)
    if subset is not None:
        manifest = manifest[manifest["subset"] == subset].reset_index(drop=True)

    preds = pd.read_csv(pred_csv, dtype=str, keep_default_na=False)
    if "clip_id" not in preds.columns or "pred" not in preds.columns:
        raise ValueError(f"predictions file {pred_csv} must have 'clip_id' and 'pred' columns")

    dups = preds[preds["clip_id"].duplicated(keep=False)]["clip_id"].unique().tolist()
    if dups:
        raise ValueError(f"predictions file has {len(dups)} duplicate clip_id(s), e.g. {dups[:5]}")

    pred_ids = set(preds["clip_id"])
    missing = [cid for cid in manifest["clip_id"] if cid not in pred_ids]
    if missing:
        raise ValueError(f"predictions file is missing {len(missing)} manifest clip(s), e.g. {missing[:5]}")

    merged = manifest.merge(preds, on="clip_id", how="inner")
    pred_map = entry.get("pred_map") or {}
    if pred_map:
        merged["pred"] = merged["pred"].map(lambda x: pred_map.get(x, x))

    if task == "binary":
        label_col = "label_binary"
        bin_cfg = entry.get("binary") or entry.get("binary_only")
        if not bin_cfg:
            raise ValueError(f"eval set {set_name!r} has no binary task configured")
        classes = list(bin_cfg["names"])
    else:
        label_col = "label_multi"
        if "classes" not in entry:
            raise ValueError(f"eval set {set_name!r} has no multiclass task configured")
        classes = list(entry["classes"])
        if subset is None and "new_class" in entry:
            classes = classes + [entry["new_class"]]

    y_true = merged[label_col].to_numpy(dtype=object)
    y_pred = merged["pred"].to_numpy(dtype=object)
    groups = merged["study_id"].to_numpy(dtype=object)

    prob_pos = None
    if task == "binary":
        pos_col = f"prob_{classes[1]}"
        if pos_col in merged.columns:
            prob_pos = merged[pos_col].astype(float).to_numpy()

    metrics = classification_metrics(y_true, y_pred, classes)
    if task == "binary":
        metrics.update(binary_metrics(y_true, y_pred, classes, prob_pos=prob_pos))

    boot_cfg = cfg.get("bootstrap", {"n": 1000, "seed": 42})

    def _boot_fn(yt, yp, pr=None):
        m = classification_metrics(yt, yp, classes)
        scalars = {"accuracy": m["accuracy"], "balanced_accuracy": m["balanced_accuracy"], "macro_f1": m["macro_f1"]}
        for c, v in m["recall"].items():
            scalars[f"recall_{c}"] = v
        if task == "binary":
            scalars.update(binary_metrics(yt, yp, classes, prob_pos=pr))
        return scalars

    ci = bootstrap_ci(_boot_fn, y_true, y_pred, groups, n=int(boot_cfg["n"]), seed=int(boot_cfg["seed"]), probs=prob_pos)
    metrics["ci"] = ci

    sources = sorted(merged["source"].unique().tolist())
    if len(sources) > 1:
        per_source = {}
        for src in sources:
            sm = merged[merged["source"] == src]
            per_source[src] = {
                "n": int(len(sm)),
                "accuracy": float((sm[label_col] == sm["pred"]).mean()),
            }
        metrics["per_source"] = per_source

    metrics["inputs"] = {
        "set": set_name,
        "task": task,
        "subset": subset,
        "pred_csv": str(pred_csv),
        "pred_sha256": sha256_file(pred_csv),
        "manifest_sha256": manifest_meta.get("sha256"),
    }

    out_dir = Path(results_dir) / run
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "metrics.json", metrics)

    cols = list(classes) + [OUTSIDE_COL]
    conf_df = pd.DataFrame(
        [[metrics["confusion"][tc][pc] for pc in cols] for tc in classes],
        index=classes,
        columns=cols,
    )
    conf_df.index.name = "true"
    conf_df.to_csv(out_dir / "confusion.csv", lineterminator="\n")

    per_clip = pd.DataFrame({
        "clip_id": merged["clip_id"],
        "study_id": merged["study_id"],
        "label": merged[label_col],
        "pred": merged["pred"],
        "correct": (merged[label_col] == merged["pred"]).astype(int),
    })
    per_clip.to_csv(out_dir / "per_clip.csv", index=False, lineterminator="\n")
    return metrics
