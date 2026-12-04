"""Tests for wsp.evalsets.build."""
import numpy as np
import pandas as pd

from wsp.evalsets.build import build_set
from wsp.evalsets.manifest import write_manifest


def _make_npz(path, n_frames):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, frames=np.zeros((n_frames, 2, 2, 3), dtype=np.uint8))


def _fake_cfg(tmp_path):
    # Private views: 3 studies, 6 views each; s0 has a 32-frame clip + 40-frame clip for A2C
    pdir = tmp_path / "private"
    tags_rows, idx_rows = [], []
    views = ["A2C", "A3C", "A4C", "PSAX Mitral", "PLAX Standard", "A5C"]
    for s in range(8):
        for v in views:
            cid = f"s{s}_{v.replace(' ', '')}"
            fp = pdir / f"{cid}.frames.npz"
            _make_npz(fp, 35)
            tags_rows.append({"clip_id": cid, "split": "TEST", "view": v, "dicom_type": "Standard"})
            idx_rows.append({"clip_id": cid, "study_id": f"s{s}", "cluster_id": "k", "split": "TEST", "path": str(fp)})
    # Short clip (32 frames) on s0 A2C
    short_fp = pdir / "s0_A2C_short.frames.npz"
    _make_npz(short_fp, 32)
    tags_rows.append({"clip_id": "s0_A2C_short", "split": "TEST", "view": "A2C", "dicom_type": "Standard"})
    idx_rows.append({"clip_id": "s0_A2C_short", "study_id": "s0", "cluster_id": "k", "split": "TEST", "path": str(short_fp)})
    pd.DataFrame(tags_rows).to_csv(pdir / "tags.csv", index=False)
    pd.DataFrame(idx_rows).to_csv(pdir / "index.csv", index=False)

    # iCardio TR
    ic_dir = tmp_path / "icardio"
    ic_dir.mkdir()
    frames = tmp_path / "ic_frames"
    for cid, sub in [("di-01", "supplement"), ("di-02", "supplement"), ("di-03", "color_doppler_videos"),
                     ("di-04", "supplement")]:
        fp = frames / sub / "di" / cid[2:4] / f"{cid}.frames.npz"
        _make_npz(fp, 40)
    pd.DataFrame([
        {"dicom_uuid": "di-01", "study": "st1", "n_frames": "40", "view": "A4C",
         "stratification": "Trace", "quality": "good", "designation": "test"},
        {"dicom_uuid": "di-01", "study": "st1", "n_frames": "40", "view": "A4C",
         "stratification": "Moderate", "quality": "bad", "designation": "test"},
        {"dicom_uuid": "di-02", "study": "st2", "n_frames": "32", "view": "A4C",
         "stratification": "Mild", "quality": "good", "designation": "test"},
        {"dicom_uuid": "di-03", "study": "st3", "n_frames": "40", "view": "A4C",
         "stratification": "Normal", "quality": "good", "designation": "test"},
        {"dicom_uuid": "di-04", "study": "st4", "n_frames": "40", "view": "A4C",
         "stratification": "Severe", "quality": "good", "designation": "test"},
        {"dicom_uuid": "di-99", "study": "st5", "n_frames": "40", "view": "A4C",
         "stratification": "Normal", "quality": "good", "designation": "test"},
    ]).to_csv(ic_dir / "TR.csv", index=False)

    return {
        "seed": 123,
        "severity_scale": ["Normal", "Trace", "Mild", "Moderate", "Severe"],
        "sources": {
            "private_views": {"tags": str(pdir / "tags.csv"), "index": str(pdir / "index.csv")},
            "icardio": {
                "dir": str(ic_dir),
                "files": {"tr": "TR.csv"},
                "frames_root": str(frames),
                "subfolders": ["standard_videos", "supplement", "color_doppler_videos"],
                "keep_subfolders": ["standard_videos", "supplement"],
            },
        },
        "sets": {
            "views_private": {
                "kind": "same_study_views", "source": "private_views", "split": "TEST",
                "extra_equals": "Standard", "min_frames": 33,
                "classes": ["A2C", "A3C", "A4C", "PSAX Mitral", "PLAX Standard"],
                "new_class": "A5C", "n_studies": 2,
            },
            "severity_tr": {
                "kind": "all", "source": "icardio", "valve": "tr", "label_field": "stratification",
                "split": "test", "min_frames": 33,
                "classes": ["Normal", "Trace", "Mild", "Moderate", "Severe"],
                "binary": {"names": ["below_moderate", "moderate_plus"], "positive": ["Moderate", "Severe"]},
            },
            "quality_private": {
                "kind": "all", "source": "icardio", "valve": "tr", "label_field": "quality",
                "split": "test", "min_frames": 33,
                "binary_only": {"names": ["good", "bad"]},
            },
        },
    }


def test_views_private_subsets_and_determinism(tmp_path):
    cfg = _fake_cfg(tmp_path)
    df1, rep1 = build_set("views_private", cfg)
    assert rep1["studies_found"] == 2
    assert (df1["subset"] == "5").sum() == 10
    assert (df1["subset"] == "6only").sum() == 2
    assert all(int(x) >= 33 for x in df1["n_frames"])

    m1 = write_manifest(df1, "v1", {}, out_dir=tmp_path / "out")
    df2, _ = build_set("views_private", cfg)
    m2 = write_manifest(df2, "v2", {}, out_dir=tmp_path / "out")
    assert m1["sha256"] == m2["sha256"]

    cfg["seed"] = 999
    df3, _ = build_set("views_private", cfg)
    m3 = write_manifest(df3, "v3", {}, out_dir=tmp_path / "out")
    assert m1["sha256"] != m3["sha256"]


def test_icardio_drops_worst_grade_warnings_and_no_side_effects(tmp_path):
    cfg = _fake_cfg(tmp_path)
    before = sorted(str(p) for p in (tmp_path / "icardio").rglob("*"))
    df, rep = build_set("severity_tr", cfg)
    assert rep["dropped"]["missing_file"] == 1
    assert rep["dropped"]["color_doppler"] == 1
    assert rep["dropped"]["too_few_frames"] == 1
    assert rep["conflicts_resolved"] == 1
    row1 = df[df["clip_id"] == "di-01"].iloc[0]
    assert row1["label_multi"] == "Moderate"
    assert row1["label_binary"] == "moderate_plus"
    assert any("Severe" in w for w in rep["warnings"])

    qdf, _ = build_set("quality_private", cfg)
    assert (qdf["label_multi"] == "").all()
    assert set(qdf["label_binary"]) == {"good", "bad"}

    write_manifest(df, "sev", {}, out_dir=tmp_path / "eval_sets")
    after = sorted(str(p) for p in (tmp_path / "icardio").rglob("*"))
    assert before == after


def test_echonet_ef_threshold_split_and_missing_files(tmp_path):
    (tmp_path / "Videos").mkdir()
    rows = [("0XA", "49.9", "TEST"), ("0XB", "50.0", "TEST"), ("0XC", "20", "TRAIN"), ("0XD", "70", "TEST")]
    for name, _, _ in rows[:3]:                       # 0XD has no video file
        (tmp_path / "Videos" / f"{name}.avi").write_bytes(b"")
    pd.DataFrame([{"FileName": n, "EF": ef, "NumberOfFrames": "100", "Split": sp} for n, ef, sp in rows]).to_csv(
        tmp_path / "FileList.csv", index=False)
    cfg = {"seed": 0, "sources": {"echonet_dynamic": {"dir": str(tmp_path)}},
           "sets": {"ef": {"kind": "all", "source": "echonet_dynamic", "split": "TEST", "ef_below": 50,
                           "binary_only": {"names": ["normal_ef", "reduced_ef"]}}}}
    manifest, report = build_set("ef", cfg)
    assert dict(zip(manifest["clip_id"], manifest["label_binary"])) == {
        "echonet_dynamic/0XA": "reduced_ef", "echonet_dynamic/0XB": "normal_ef"}
    assert (manifest["label_multi"] == "").all()
    assert report["dropped"] == {"wrong_split": 1, "missing_ef_or_file": 1}


def test_pool_val_takes_equal_val_clips_per_class(tmp_path):
    rows = [{"clip_id": f"c{i}", "study_id": f"s{i}", "path": f"/x/{i}", "n_frames": "", "label_multi": "",
             "label_binary": lab, "subset": "", "view": "", "source": "src", "split": sp}
            for i, (lab, sp) in enumerate([("good", "val")] * 5 + [("bad", "val")] * 3 + [("bad", "train")] * 4)]
    pd.DataFrame(rows).to_csv(tmp_path / "q.csv", index=False)
    cfg = {"seed": 0, "sources": {}, "sets": {"q_loopval": {"kind": "pool_val", "of": "q", "per_class": 10,
           "pool_dir": str(tmp_path), "binary_only": {"names": ["good", "bad"]}}}}
    manifest, report = build_set("q_loopval", cfg)
    assert manifest["label_binary"].value_counts().to_dict() == {"good": 3, "bad": 3}   # equalised to the smallest
    assert report["dropped"]["not_val"] == 4
