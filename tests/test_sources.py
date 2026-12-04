"""Tests for wsp.evalsets.sources."""
import pandas as pd
import pytest

from wsp.evalsets.sources import COMMON_COLUMNS, read_camus, read_cardiobench, read_icardio, read_private_views


def test_private_views_join_and_columns(tmp_path):
    tags = tmp_path / "tags.csv"
    index = tmp_path / "index.csv"
    pd.DataFrame([
        {"clip_id": "c1", "split": "TEST", "view": "A4C", "dicom_type": "Standard"},
        {"clip_id": "c_missing", "split": "TEST", "view": "A2C", "dicom_type": "Standard"},
    ]).to_csv(tags, index=False)
    pd.DataFrame([
        {"clip_id": "c1", "study_id": "s1", "cluster_id": "k1", "split": "TEST", "path": "/x/c1.frames.npz"},
    ]).to_csv(index, index=False)
    df = read_private_views({"tags": str(tags), "index": str(index)})
    assert list(df.columns) == COMMON_COLUMNS
    assert list(df["clip_id"]) == ["c1"]
    assert df.iloc[0]["extra"] == "Standard"


def test_icardio_path_search_order_and_duplicates(tmp_path):
    csv_dir = tmp_path / "csvs"
    csv_dir.mkdir()
    frames = tmp_path / "frames"
    for sub in ("standard_videos", "supplement"):
        p = frames / sub / "di" / "-1"
        p.mkdir(parents=True)
        (p / "di-100.frames.npz").write_bytes(b"")
    pd.DataFrame([
        {"dicom_uuid": "di-100", "study": "s1", "n_frames": "40", "view": "A4C",
         "stratification": "Trace", "designation": "test"},
        {"dicom_uuid": "di-100", "study": "s1", "n_frames": "40", "view": "A4C",
         "stratification": "Mild", "designation": "test"},
        {"dicom_uuid": "di-999", "study": "s2", "n_frames": "40", "view": "A4C",
         "stratification": "Normal", "designation": "test"},
    ]).to_csv(csv_dir / "TR.csv", index=False)
    cfg = {
        "dir": str(csv_dir),
        "files": {"tr": "TR.csv"},
        "frames_root": str(frames),
        "subfolders": ["standard_videos", "supplement", "color_doppler_videos"],
    }
    df = read_icardio(cfg, valve="tr", label_field="stratification")
    assert len(df) == 3
    assert df.iloc[0]["extra"] == "standard_videos"
    assert pd.isna(df.iloc[2]["path"])


def test_camus_frames_from_cfg(tmp_path):
    pdir = tmp_path / "p001"
    pdir.mkdir()
    nii = pdir / "p001_2CH_half_sequence.nii.gz"
    nii.write_bytes(b"")
    (pdir / "Info_2CH.cfg").write_text("ED: 1\nES: 10\nNbFrame: 19\n")
    split_csv = tmp_path / "camus_split.csv"
    pd.DataFrame([
        {"patient_id": "p001", "view": "2CH", "path": str(nii), "split": "test",
         "ImageQuality": "Good", "unique_id": "p001_2CH"},
    ]).to_csv(split_csv, index=False)
    df = read_camus({"split_csv": str(split_csv)})
    assert df.iloc[0]["n_frames"] == 19
    assert df.iloc[0]["view"] == "A2C"
    assert df.iloc[0]["label"] == "Good"


def test_cardiobench_view_rules_and_unlabelled_raises(tmp_path):
    manifest = tmp_path / "cb.csv"
    pd.DataFrame([
        {"clip_id": "segrwma/patient10_A3C", "study_id": "s1", "split": "TEST", "path": "/a/1"},
        {"clip_id": "camus/p1_4CH", "study_id": "s2", "split": "TEST", "path": "/a/2"},
        {"clip_id": "echonet_dynamic/v1", "study_id": "s3", "split": "TEST", "path": "/a/3"},
        {"clip_id": "echonet_pediatric/v2", "study_id": "s4", "split": "TEST", "path": "/data/PSAX/v2.npz"},
        {"clip_id": "tmed2/img1", "study_id": "s5", "split": "TEST", "path": "/a/5"},
    ]).to_csv(manifest, index=False)
    rules = {
        "segrwma": {"id_suffix": {"A2C": "A2C", "A3C": "A3C", "A4C": "A4C"}},
        "camus": {"id_suffix": {"2CH": "A2C", "4CH": "A4C"}},
        "echonet_dynamic": {"fixed": "A4C"},
        "echonet_pediatric": {"path_dir": {"A4C": "A4C", "PSAX": "PSAX"}},
    }
    df = read_cardiobench({"manifest": str(manifest), "view_rules": rules})
    assert list(df["label"]) == ["A3C", "A4C", "A4C", "PSAX"]
    assert "tmed2" not in set(df["source"])

    bad = tmp_path / "cb_bad.csv"
    pd.DataFrame([
        {"clip_id": "segrwma/patient10_WEIRD", "study_id": "s1", "split": "TEST", "path": "/a/1"},
    ]).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="patient10_WEIRD"):
        read_cardiobench({"manifest": str(bad), "view_rules": rules})


def test_echonet_dynamic_ids_paths_and_splits(tmp_path):
    from wsp.evalsets.sources import read_echonet_dynamic
    pd.DataFrame([
        {"FileName": "0XAA", "EF": "62.5", "NumberOfFrames": "120", "Split": "TEST"},
        {"FileName": "0XBB.avi", "EF": "31.0", "NumberOfFrames": "90", "Split": "train "},
    ]).to_csv(tmp_path / "FileList.csv", index=False)
    df = read_echonet_dynamic({"dir": str(tmp_path)})
    assert list(df.columns) == COMMON_COLUMNS
    assert df["clip_id"].tolist() == ["echonet_dynamic/0XAA", "echonet_dynamic/0XBB"]
    assert df["path"].tolist() == [str(tmp_path / "Videos" / "0XAA.avi"), str(tmp_path / "Videos" / "0XBB.avi")]
    assert df["split"].tolist() == ["TEST", "TRAIN"]
    assert df["label"].tolist() == ["62.5", "31.0"]
