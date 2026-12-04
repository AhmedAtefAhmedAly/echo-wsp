"""Dataset source readers. Each reader turns one dataset's files into the common source table."""
from pathlib import Path

import pandas as pd

COMMON_COLUMNS = ["clip_id", "study_id", "path", "n_frames", "label", "split", "view", "source", "extra"]

_CAMUS_VIEW_MAP = {"2CH": "A2C", "4CH": "A4C"}


def _empty_common() -> pd.DataFrame:
    return pd.DataFrame(columns=COMMON_COLUMNS)


def read_private_views(cfg: dict) -> pd.DataFrame:
    tags = pd.read_csv(cfg["tags"], dtype=str, keep_default_na=False)
    index = pd.read_csv(cfg["index"], dtype=str, keep_default_na=False)
    merged = tags.merge(index[["clip_id", "study_id", "path"]], on="clip_id", how="inner")
    if merged.empty:
        return _empty_common()
    return pd.DataFrame({
        "clip_id": merged["clip_id"].astype(str),
        "study_id": merged["study_id"].astype(str),
        "path": merged["path"].astype(str),
        "n_frames": None,
        "label": merged["view"].astype(str),
        "split": merged["split"].astype(str),
        "view": merged["view"].astype(str),
        "source": "private_views",
        "extra": merged["dicom_type"].astype(str),
    })[COMMON_COLUMNS]


def _resolve_icardio_path(clip_id: str, frames_root: Path, subfolders: list[str]) -> tuple[str | None, str]:
    bucket = clip_id[2:4]
    fname = f"{clip_id}.frames.npz"
    for sub in subfolders:
        cand = frames_root / sub / "di" / bucket / fname
        if cand.exists():
            return str(cand), sub
    return None, ""


def read_icardio(cfg: dict, valve: str, label_field: str) -> pd.DataFrame:
    csv_path = Path(cfg["dir"]) / cfg["files"][valve]
    raw = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    if raw.empty:
        return _empty_common()
    frames_root = Path(cfg["frames_root"])
    subfolders = list(cfg["subfolders"])
    paths, extras = [], []
    cache: dict[str, tuple[str | None, str]] = {}
    for cid in raw["dicom_uuid"].astype(str):
        if cid not in cache:
            cache[cid] = _resolve_icardio_path(cid, frames_root, subfolders)
        p, ex = cache[cid]
        paths.append(p)
        extras.append(ex)
    n_frames = [int(float(x)) if str(x).strip() != "" else None for x in raw["n_frames"]]
    views = raw["view"].astype(str) if "view" in raw.columns else pd.Series([""] * len(raw))
    return pd.DataFrame({
        "clip_id": raw["dicom_uuid"].astype(str),
        "study_id": raw["study"].astype(str),
        "path": paths,
        "n_frames": n_frames,
        "label": raw[label_field].astype(str).str.strip(),
        "split": raw["designation"].astype(str).str.strip(),
        "view": views,
        "source": f"icardio_{valve}",
        "extra": extras,
    })[COMMON_COLUMNS]


def _camus_nb_frames(nii_path: str, raw_view: str) -> int:
    cfg_file = Path(nii_path).parent / f"Info_{raw_view}.cfg"
    for line in cfg_file.read_text().splitlines():
        if line.strip().startswith("NbFrame"):
            return int(line.split(":", 1)[1].strip())
    raise ValueError(f"NbFrame not found in {cfg_file}")


def read_camus(cfg: dict) -> pd.DataFrame:
    raw = pd.read_csv(cfg["split_csv"], dtype=str, keep_default_na=False)
    if raw.empty:
        return _empty_common()
    n_frames = [_camus_nb_frames(p, v) for p, v in zip(raw["path"], raw["view"])]
    views = [_CAMUS_VIEW_MAP.get(v, v) for v in raw["view"]]
    return pd.DataFrame({
        "clip_id": raw["unique_id"].astype(str),
        "study_id": raw["patient_id"].astype(str),
        "path": raw["path"].astype(str),
        "n_frames": n_frames,
        "label": raw["ImageQuality"].astype(str).str.strip(),
        "split": raw["split"].astype(str).str.strip(),
        "view": views,
        "source": "camus",
        "extra": "",
    })[COMMON_COLUMNS]


def _apply_cardiobench_rule(clip_id: str, path_str: str, rule: dict) -> str:
    if "fixed" in rule:
        return str(rule["fixed"])
    if "id_suffix" in rule:
        suffix = clip_id.rsplit("_", 1)[-1]
        if suffix in rule["id_suffix"]:
            return str(rule["id_suffix"][suffix])
        raise ValueError(f"cardiobench clip {clip_id!r} has unknown suffix {suffix!r}")
    if "path_dir" in rule:
        mapping = rule["path_dir"]
        for part in Path(path_str).parts:
            if part in mapping:
                return str(mapping[part])
        raise ValueError(f"cardiobench clip {clip_id!r} path {path_str!r} matches no path_dir rule")
    raise ValueError(f"unknown cardiobench rule for {clip_id!r}: {rule}")


def read_cardiobench(cfg: dict) -> pd.DataFrame:
    raw = pd.read_csv(cfg["manifest"], dtype=str, keep_default_na=False)
    rules = cfg["view_rules"]
    rows = []
    for _, r in raw.iterrows():
        cid = str(r["clip_id"])
        prefix = cid.split("/", 1)[0]
        if prefix not in rules:
            continue
        p = str(r["path"])
        label = _apply_cardiobench_rule(cid, p, rules[prefix])
        rows.append({
            "clip_id": cid,
            "study_id": str(r["study_id"]),
            "path": p,
            "n_frames": None,
            "label": label,
            "split": str(r["split"]),
            "view": label,
            "source": prefix,
            "extra": "",
        })
    if not rows:
        return _empty_common()
    return pd.DataFrame(rows)[COMMON_COLUMNS]


def read_echonet_dynamic(cfg: dict) -> pd.DataFrame:
    """EchoNet-Dynamic FileList.csv: one apical-4-chamber clip per patient, `label` is the LVEF in percent."""
    root = Path(cfg["dir"])
    raw = pd.read_csv(root / "FileList.csv", dtype=str, keep_default_na=False)
    if raw.empty:
        return _empty_common()
    names = raw["FileName"].astype(str).str.strip().str.removesuffix(".avi")
    ids = "echonet_dynamic/" + names            # the clip ids CardioBench uses for the same files
    return pd.DataFrame({
        "clip_id": ids,
        "study_id": ids,
        "path": [str(root / "Videos" / f"{n}.avi") for n in names],
        "n_frames": [int(float(x)) if str(x).strip() else None for x in raw["NumberOfFrames"]],
        "label": raw["EF"].astype(str).str.strip(),
        "split": raw["Split"].astype(str).str.strip().str.upper(),
        "view": "A4C",
        "source": "echonet_dynamic",
        "extra": "",
    })[COMMON_COLUMNS]


READERS = {
    "private_views": read_private_views,
    "icardio": read_icardio,
    "camus": read_camus,
    "cardiobench": read_cardiobench,
    "echonet_dynamic": read_echonet_dynamic,
}


def read_source(name: str, src_cfg: dict, **opts) -> pd.DataFrame:
    if name not in READERS:
        raise ValueError(f"unknown source {name!r}; known: {sorted(READERS)}")
    return READERS[name](src_cfg, **opts)
