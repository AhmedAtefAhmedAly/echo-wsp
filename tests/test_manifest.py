"""Tests for wsp.evalsets.manifest."""
import pandas as pd
import pytest

from wsp.evalsets.manifest import MANIFEST_COLUMNS, read_manifest, write_manifest
from wsp.hashing import sha256_file


def _sample_df():
    return pd.DataFrame([
        {"clip_id": "c2", "study_id": "s1", "path": "/p/2", "n_frames": "40",
         "label_multi": "A4C", "label_binary": "", "subset": "5", "view": "A4C", "source": "priv"},
        {"clip_id": "c1", "study_id": "s1", "path": "/p/1", "n_frames": "50",
         "label_multi": "A2C", "label_binary": "", "subset": "5", "view": "A2C", "source": "priv"},
        {"clip_id": "c3", "study_id": "s2", "path": "/p/3", "n_frames": "35",
         "label_multi": "A5C", "label_binary": "", "subset": "6only", "view": "A5C", "source": "priv"},
    ])


def test_manifest_roundtrip_and_hash(tmp_path):
    df = _sample_df()
    meta = write_manifest(df, "views_test", {"seed": 1}, out_dir=tmp_path)
    got, got_meta = read_manifest("views_test", out_dir=tmp_path)
    assert list(got.columns) == MANIFEST_COLUMNS
    assert list(got["clip_id"]) == ["c1", "c2", "c3"]
    assert got.iloc[0]["label_multi"] == "A2C"
    assert got.iloc[0]["label_binary"] == ""
    assert meta["sha256"] == sha256_file(tmp_path / "views_test.csv")
    assert got_meta == meta
    assert meta["n_rows"] == 3


def test_manifest_is_deterministic(tmp_path):
    df = _sample_df()
    m1 = write_manifest(df, "a", {"seed": 1}, out_dir=tmp_path)
    m2 = write_manifest(df.iloc[::-1].reset_index(drop=True), "b", {"seed": 1}, out_dir=tmp_path)
    assert m1["sha256"] == m2["sha256"]


def test_manifest_rejects_missing_columns(tmp_path):
    df = _sample_df().drop(columns=["label_multi"])
    with pytest.raises(ValueError, match="label_multi"):
        write_manifest(df, "bad", {}, out_dir=tmp_path)
