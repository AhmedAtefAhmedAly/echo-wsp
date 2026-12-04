"""Tests for wsp.scoring.score."""
import json

import pandas as pd
import pytest

from wsp.evalsets.manifest import write_manifest
from wsp.hashing import sha256_file
from wsp.scoring.score import score_run


def _setup_views(tmp_path):
    df = pd.DataFrame([
        {"clip_id": "c1", "study_id": "s1", "path": "/1", "n_frames": "40",
         "label_multi": "A2C", "label_binary": "", "subset": "5", "view": "A2C", "source": "src1"},
        {"clip_id": "c2", "study_id": "s1", "path": "/2", "n_frames": "40",
         "label_multi": "PSAX", "label_binary": "", "subset": "5", "view": "PSAX", "source": "src2"},
        {"clip_id": "c3", "study_id": "s2", "path": "/3", "n_frames": "40",
         "label_multi": "A5C", "label_binary": "", "subset": "6only", "view": "A5C", "source": "src1"},
    ])
    eval_dir = tmp_path / "eval_sets"
    write_manifest(df, "views_t", {}, out_dir=eval_dir)
    cfg = {
        "bootstrap": {"n": 50, "seed": 0},
        "sets": {
            "views_t": {
                "classes": ["A2C", "PSAX"],
                "new_class": "A5C",
                "pred_map": {"PSAX Mitral": "PSAX"},
            }
        },
    }
    return eval_dir, cfg


def test_missing_and_duplicate_clip_raises(tmp_path):
    eval_dir, cfg = _setup_views(tmp_path)
    p_miss = tmp_path / "miss.csv"
    pd.DataFrame([{"clip_id": "c1", "pred": "A2C"}]).to_csv(p_miss, index=False)
    with pytest.raises(ValueError, match="missing 2"):
        score_run(p_miss, "views_t", "multi", None, "r1", cfg, eval_dir=eval_dir, results_dir=tmp_path / "res")

    p_dup = tmp_path / "dup.csv"
    pd.DataFrame([
        {"clip_id": "c1", "pred": "A2C"},
        {"clip_id": "c1", "pred": "A2C"},
        {"clip_id": "c2", "pred": "PSAX"},
        {"clip_id": "c3", "pred": "A5C"},
    ]).to_csv(p_dup, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        score_run(p_dup, "views_t", "multi", None, "r2", cfg, eval_dir=eval_dir, results_dir=tmp_path / "res")


def test_extra_rows_subset_pred_map_outputs_and_per_source(tmp_path):
    eval_dir, cfg = _setup_views(tmp_path)
    pred = tmp_path / "pred.csv"
    pd.DataFrame([
        {"clip_id": "c1", "pred": "A2C"},
        {"clip_id": "c2", "pred": "PSAX Mitral"},
        {"clip_id": "c3", "pred": "A5C"},
        {"clip_id": "extra_clip", "pred": "A2C"},
    ]).to_csv(pred, index=False)
    res_dir = tmp_path / "res"

    m5 = score_run(pred, "views_t", "multi", "5", "run5", cfg, eval_dir=eval_dir, results_dir=res_dir)
    assert m5["n"] == 2
    assert m5["accuracy"] == pytest.approx(1.0)
    assert m5["per_source"] == {"src1": {"n": 1, "accuracy": 1.0}, "src2": {"n": 1, "accuracy": 1.0}}

    m6 = score_run(pred, "views_t", "multi", None, "run6", cfg, eval_dir=eval_dir, results_dir=res_dir)
    assert m6["n"] == 3
    assert "A5C" in m6["recall"]
    assert (res_dir / "run6" / "metrics.json").exists()
    assert (res_dir / "run6" / "confusion.csv").exists()
    assert (res_dir / "run6" / "per_clip.csv").exists()
    saved = json.loads((res_dir / "run6" / "metrics.json").read_text())
    assert saved["inputs"]["pred_sha256"] == sha256_file(pred)
