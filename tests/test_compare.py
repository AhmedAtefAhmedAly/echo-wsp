"""Tests for wsp.scoring.compare."""
import pandas as pd
import pytest

from wsp.scoring.compare import compare_add_class, compare_binary_to_multi


def test_add_class_counts_and_new_recall():
    small = pd.DataFrame([
        {"clip_id": "c1", "label": "A2C", "pred": "A2C"},
        {"clip_id": "c2", "label": "A4C", "pred": "A4C"},
        {"clip_id": "c3", "label": "A3C", "pred": "A2C"},
        {"clip_id": "c4", "label": "PLAX", "pred": "PLAX"},
    ])
    big = pd.DataFrame([
        {"clip_id": "c1", "label": "A2C", "pred": "A2C"},
        {"clip_id": "c2", "label": "A4C", "pred": "A5C"},
        {"clip_id": "c3", "label": "A3C", "pred": "A2C"},
        {"clip_id": "c4", "label": "PLAX", "pred": "PLAX"},
        {"clip_id": "c5", "label": "A5C", "pred": "A5C"},
        {"clip_id": "c6", "label": "A5C", "pred": "A4C"},
    ])
    res = compare_add_class(small, big, "A5C")
    assert res["n_changed"] == 1
    assert res["changed_clip_ids"] == ["c2"]
    assert res["pulled_into_new"] == pytest.approx(0.25)
    assert res["acc_small"] == pytest.approx(0.75)
    assert res["acc_big_on_shared"] == pytest.approx(0.50)
    assert res["new_class_recall"] == pytest.approx(0.50)


def test_binary_to_multi_agreement_and_mismatch_raises():
    b = pd.DataFrame([
        {"clip_id": "c1", "label": "good", "pred": "good"},
        {"clip_id": "c2", "label": "bad", "pred": "bad"},
        {"clip_id": "c3", "label": "bad", "pred": "good"},
        {"clip_id": "c4", "label": "good", "pred": "good"},
    ])
    m = pd.DataFrame([
        {"clip_id": "c1", "label": "Good", "pred": "Good"},
        {"clip_id": "c2", "label": "Poor", "pred": "Medium"},
        {"clip_id": "c3", "label": "Medium", "pred": "Poor"},
        {"clip_id": "c4", "label": "Good", "pred": "Good"},
    ])
    res = compare_binary_to_multi(b, m, ["good", "bad"], ["Medium", "Poor"])
    assert res["agreement"] == pytest.approx(0.75)
    assert res["disagree_clip_ids"] == ["c3"]
    assert res["binary_acc_binary_model"] == pytest.approx(0.75)
    assert res["binary_acc_multi_model"] == pytest.approx(1.0)

    with pytest.raises(ValueError, match="differ"):
        compare_binary_to_multi(b.iloc[:2], m, ["good", "bad"], ["Medium", "Poor"])
