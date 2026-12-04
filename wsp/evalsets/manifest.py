"""Write and read frozen evaluation manifests and their JSON sidecars."""
import json
from pathlib import Path

import pandas as pd

from wsp.hashing import sha256_file
from wsp.jsonio import write_json
from wsp.paths import EVAL_SETS

MANIFEST_COLUMNS = [
    "clip_id",
    "study_id",
    "path",
    "n_frames",
    "label_multi",
    "label_binary",
    "subset",
    "view",
    "source",
]


def write_manifest(df: pd.DataFrame, name: str, meta: dict, out_dir: Path = EVAL_SETS) -> dict:
    missing = [c for c in MANIFEST_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"manifest {name!r} missing required columns: {missing}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ordered = df[MANIFEST_COLUMNS].copy()
    ordered = ordered.fillna("")
    for c in MANIFEST_COLUMNS:
        ordered[c] = ordered[c].astype(str)
    ordered = ordered.sort_values("clip_id", kind="mergesort").reset_index(drop=True)

    csv_path = out_dir / f"{name}.csv"
    ordered.to_csv(csv_path, index=False, lineterminator="\n")
    sidecar = {**meta, "sha256": sha256_file(csv_path), "n_rows": int(len(ordered))}
    json_path = out_dir / f"{name}.json"
    write_json(json_path, sidecar)
    return sidecar


def read_manifest(name: str, out_dir: Path = EVAL_SETS) -> tuple[pd.DataFrame, dict]:
    out_dir = Path(out_dir)
    csv_path = out_dir / f"{name}.csv"
    json_path = out_dir / f"{name}.json"
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    meta = json.loads(json_path.read_text())
    return df, meta
