"""Build frozen evaluation set manifests and build reports from configs/eval_sets.yaml."""
from pathlib import Path

import pandas as pd

from wsp.evalsets.frames import npz_frame_count
from wsp.evalsets.manifest import MANIFEST_COLUMNS
from wsp.evalsets.select import binary_labels, cap_per_class, one_clip_per_view_per_study, worst_label_per_clip
from wsp.evalsets.sources import read_source

SMALL_CLASS_WARN = 20


def _small_class_warnings(counts: dict[str, int]) -> list[str]:
    return [f"class {c!r} has only {n} clips (< {SMALL_CLASS_WARN})" for c, n in counts.items() if n < SMALL_CLASS_WARN]


def _to_manifest(df: pd.DataFrame, label_multi, label_binary, subset="") -> pd.DataFrame:
    out = pd.DataFrame({
        "clip_id": df["clip_id"].astype(str),
        "study_id": df["study_id"].astype(str),
        "path": df["path"].fillna("").astype(str),
        "n_frames": df["n_frames"].map(lambda x: "" if pd.isna(x) or x is None else str(int(x))),
        "label_multi": label_multi,
        "label_binary": label_binary,
        "subset": subset,
        "view": df["view"].fillna("").astype(str),
        "source": df["source"].fillna("").astype(str),
    })
    return out[MANIFEST_COLUMNS].reset_index(drop=True)


def build_set(name: str, cfg: dict) -> tuple[pd.DataFrame, dict]:
    entry = cfg["sets"][name]
    seed = int(cfg["seed"])
    src_name = entry.get("source", "")
    src_cfg = cfg["sources"].get(src_name, {})
    kind = entry["kind"]
    dropped: dict[str, int] = {}
    report: dict = {"set": name, "dropped": dropped, "conflicts_resolved": 0, "warnings": []}

    if kind == "same_study_views":
        raw = read_source(src_name, src_cfg)
        df = raw
        if "split" in entry:
            mask = df["split"] == entry["split"]
            dropped["wrong_split"] = int((~mask).sum())
            df = df[mask]
        if "extra_equals" in entry:
            mask = df["extra"] == entry["extra_equals"]
            dropped["wrong_extra"] = int((~mask).sum())
            df = df[mask]
        all_views = list(entry["classes"]) + [entry["new_class"]]
        min_frames = int(entry["min_frames"])
        frame_cache: dict[str, int] = {}

        def _eligible(row: pd.Series) -> bool:
            p = row["path"]
            if not p or not Path(p).exists():
                return False
            if p not in frame_cache:
                frame_cache[p] = npz_frame_count(p)
            return frame_cache[p] >= min_frames

        picked = one_clip_per_view_per_study(df, all_views, int(entry["n_studies"]), seed, _eligible)
        picked = picked.copy()
        picked["n_frames"] = picked["path"].map(lambda p: frame_cache.get(p))
        subsets = picked["label"].map(lambda v: "6only" if v == entry["new_class"] else "5")
        manifest = _to_manifest(picked, picked["label"].astype(str), "", subsets)
        counts = manifest["label_multi"].value_counts().to_dict()
        report["studies_found"] = int(manifest["study_id"].nunique())
        report["n_studies"] = int(entry["n_studies"])
        report["counts_per_class"] = {k: int(v) for k, v in counts.items()}
        report["per_source"] = {k: int(v) for k, v in manifest["source"].value_counts().to_dict().items()}
        report["warnings"] = _small_class_warnings(report["counts_per_class"])
        return manifest, report

    if kind == "pool_val":
        # Equal clips per class from the val split of another set's probe pool (never a test study of that set).
        from wsp.paths import PROBE_SETS
        pool = pd.read_csv(Path(entry.get("pool_dir", PROBE_SETS)) / f"{entry['of']}.csv", dtype=str, keep_default_na=False)
        col, classes = (("label_multi", list(entry["classes"])) if "classes" in entry
                        else ("label_binary", list(entry["binary_only"]["names"])))
        val = pool[(pool["split"] == "val") & (pool["path"] != "")]
        dropped["not_val"] = int(len(pool) - len(val))
        picked = cap_per_class(val.assign(label=val[col]), classes, int(entry["per_class"]), seed)
        manifest = picked.assign(subset="")[MANIFEST_COLUMNS].reset_index(drop=True)
        counts = {k: int(v) for k, v in manifest[col].value_counts().to_dict().items()}
        report["counts_per_class"] = counts
        report["per_source"] = {k: int(v) for k, v in manifest["source"].value_counts().to_dict().items()}
        report["warnings"] = _small_class_warnings(counts)
        return manifest, report

    if kind == "per_class_cap":
        raw = read_source(src_name, src_cfg)
        df = raw
        if "split" in entry:
            mask = df["split"] == entry["split"]
            dropped["wrong_split"] = int((~mask).sum())
            df = df[mask]
        in_cls = df["label"].isin(entry["classes"])
        dropped["not_in_classes"] = int((~in_cls).sum())
        picked = cap_per_class(df[in_cls], list(entry["classes"]), int(entry["per_class"]), seed)
        manifest = _to_manifest(picked, picked["label"].astype(str), "", "")
        counts = {k: int(v) for k, v in manifest["label_multi"].value_counts().to_dict().items()}
        report["counts_per_class"] = counts
        report["per_source"] = {k: int(v) for k, v in manifest["source"].value_counts().to_dict().items()}
        report["warnings"] = _small_class_warnings(counts)
        return manifest, report

    if kind == "all":
        if src_name == "icardio":
            raw = read_source(src_name, src_cfg, valve=entry["valve"], label_field=entry["label_field"])
            df = raw
            if "split" in entry:
                mask = df["split"] == entry["split"]
                dropped["wrong_split"] = int((~mask).sum())
                df = df[mask]
            has_path = df["path"].notna() & (df["path"] != "")
            dropped["missing_file"] = int((~has_path).sum())
            df = df[has_path]
            keep_subs = set(src_cfg.get("keep_subfolders", []))
            if keep_subs:
                in_sub = df["extra"].isin(keep_subs)
                dropped["color_doppler"] = int((~in_sub).sum())
                df = df[in_sub]
            if "min_frames" in entry:
                min_f = int(entry["min_frames"])
                ok_f = df["n_frames"].map(lambda x: x is not None and not pd.isna(x) and int(x) >= min_f)
                dropped["too_few_frames"] = int((~ok_f).sum())
                df = df[ok_f]
            non_empty = df["label"].astype(str).str.strip() != ""
            dropped["empty_label"] = int((~non_empty).sum())
            df = df[non_empty]
            scale = (
                list(entry["binary_only"]["names"])
                if "binary_only" in entry
                else list(cfg["severity_scale"])
            )
            in_scale = df["label"].isin(scale)
            dropped["not_in_classes"] = int((~in_scale).sum())
            df = df[in_scale]
            df, conflicts = worst_label_per_clip(df, scale)
            report["conflicts_resolved"] = conflicts
            if "binary_only" in entry:
                allowed = set(entry["binary_only"]["names"])
                in_cls = df["label"].isin(allowed)
                dropped["not_in_classes"] += int((~in_cls).sum())
                df = df[in_cls]
                manifest = _to_manifest(df, "", df["label"].astype(str), "")
                counts = {k: int(v) for k, v in manifest["label_binary"].value_counts().to_dict().items()}
            else:
                allowed = set(entry["classes"])
                in_cls = df["label"].isin(allowed)
                dropped["not_in_classes"] += int((~in_cls).sum())
                df = df[in_cls]
                bin_cfg = entry["binary"]
                lb = binary_labels(df["label"], list(bin_cfg["names"]), list(bin_cfg["positive"]))
                manifest = _to_manifest(df, df["label"].astype(str), lb.astype(str), "")
                counts = {k: int(v) for k, v in manifest["label_multi"].value_counts().to_dict().items()}
            report["counts_per_class"] = counts
            report["per_source"] = {k: int(v) for k, v in manifest["source"].value_counts().to_dict().items()}
            report["warnings"] = _small_class_warnings(counts)
            return manifest, report

        if src_name == "echonet_dynamic":
            # Binary only: names[1] when LVEF < ef_below (e.g. reduced EF below 50%), else names[0].
            df = read_source(src_name, src_cfg)
            if "split" in entry:
                mask = df["split"] == entry["split"]
                dropped["wrong_split"] = int((~mask).sum())
                df = df[mask]
            ef = pd.to_numeric(df["label"], errors="coerce")
            ok = ef.notna() & df["path"].map(lambda p: Path(p).exists())
            dropped["missing_ef_or_file"] = int((~ok).sum())
            df, ef = df[ok], ef[ok]
            names = list(entry["binary_only"]["names"])
            lb = (ef < float(entry["ef_below"])).map({False: names[0], True: names[1]})
            manifest = _to_manifest(df, "", lb.astype(str), "")
            counts = {k: int(v) for k, v in manifest["label_binary"].value_counts().to_dict().items()}
            report["counts_per_class"] = counts
            report["per_source"] = {k: int(v) for k, v in manifest["source"].value_counts().to_dict().items()}
            report["warnings"] = _small_class_warnings(counts)
            return manifest, report

        if src_name == "camus":
            df = read_source(src_name, src_cfg)
            in_cls = df["label"].isin(entry["classes"])
            dropped["not_in_classes"] = int((~in_cls).sum())
            df = df[in_cls]
            bin_cfg = entry["binary"]
            lb = binary_labels(df["label"], list(bin_cfg["names"]), list(bin_cfg["positive"]))
            manifest = _to_manifest(df, df["label"].astype(str), lb.astype(str), "")
            counts = {k: int(v) for k, v in manifest["label_multi"].value_counts().to_dict().items()}
            report["counts_per_class"] = counts
            report["per_source"] = {k: int(v) for k, v in manifest["source"].value_counts().to_dict().items()}
            report["warnings"] = _small_class_warnings(counts)
            return manifest, report

    raise ValueError(f"unsupported eval set kind={kind!r}, source={src_name!r}")
