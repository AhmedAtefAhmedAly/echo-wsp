"""Tests for wsp.evalsets.select."""
import pandas as pd
import pytest

from wsp.evalsets.select import binary_labels, cap_per_class, one_clip_per_view_per_study, worst_label_per_clip

SCALE = ["Normal", "Trace", "Mild", "Moderate", "Severe"]


def test_worst_label_collapses_duplicates():
    df = pd.DataFrame([
        {"clip_id": "c1", "label": "Trace"},
        {"clip_id": "c1", "label": "Mild"},
        {"clip_id": "c2", "label": "Severe"},
        {"clip_id": "c2", "label": "Severe"},
    ])
    out, conflicts = worst_label_per_clip(df, SCALE)
    assert conflicts == 1
    assert len(out) == 2
    assert dict(zip(out["clip_id"], out["label"])) == {"c1": "Mild", "c2": "Severe"}


def test_worst_label_unknown_raises():
    df = pd.DataFrame([{"clip_id": "c1", "label": "Unknown"}])
    with pytest.raises(ValueError, match="Unknown"):
        worst_label_per_clip(df, SCALE)


def test_one_per_view_requires_all_views_and_is_seeded():
    rows = []
    for s in range(50):
        for v in ("A2C", "A4C"):
            for k in range(2):
                rows.append({"clip_id": f"s{s}_{v}_{k}", "study_id": f"s{s}", "label": v, "ok": True})
    # Study missing A4C
    rows.append({"clip_id": "bad_A2C_0", "study_id": "s_bad", "label": "A2C", "ok": True})
    # Study where first clip of A2C is ineligible, second is eligible
    rows.append({"clip_id": "s_skip_A2C_0", "study_id": "s_skip", "label": "A2C", "ok": False})
    rows.append({"clip_id": "s_skip_A2C_1", "study_id": "s_skip", "label": "A2C", "ok": True})
    rows.append({"clip_id": "s_skip_A4C_0", "study_id": "s_skip", "label": "A4C", "ok": True})
    df = pd.DataFrame(rows)

    a = one_clip_per_view_per_study(df, ["A2C", "A4C"], n_studies=10, seed=1, eligible=lambda r: bool(r["ok"]))
    b = one_clip_per_view_per_study(df, ["A2C", "A4C"], n_studies=10, seed=1, eligible=lambda r: bool(r["ok"]))
    c = one_clip_per_view_per_study(df, ["A2C", "A4C"], n_studies=10, seed=2, eligible=lambda r: bool(r["ok"]))
    assert "s_bad" not in set(a["study_id"])
    assert list(a["clip_id"]) == list(b["clip_id"])
    assert list(a["clip_id"]) != list(c["clip_id"])


def test_one_per_view_shortfall():
    rows = [{"clip_id": f"s{s}_{v}", "study_id": f"s{s}", "label": v}
            for s in range(3) for v in ("A2C", "A3C", "A4C", "PSAX", "PLAX", "A5C")]
    out = one_clip_per_view_per_study(pd.DataFrame(rows), ["A2C", "A3C", "A4C", "PSAX", "PLAX", "A5C"],
                                      n_studies=10, seed=0, eligible=lambda _: True)
    assert len(out) == 18
    assert out["study_id"].nunique() == 3


def test_cap_per_class_uses_smallest():
    rows = ([{"clip_id": f"a{i}", "label": "A"} for i in range(5)]
            + [{"clip_id": f"b{i}", "label": "B"} for i in range(9)]
            + [{"clip_id": f"c{i}", "label": "C"} for i in range(9)])
    out = cap_per_class(pd.DataFrame(rows), ["A", "B", "C"], per_class=8, seed=0)
    assert out["label"].value_counts().to_dict() == {"A": 5, "B": 5, "C": 5}


def test_binary_labels():
    s = pd.Series(["Normal", "Trace", "Mild", "Moderate", "Severe"])
    out = binary_labels(s, ["below_moderate", "moderate_plus"], ["Moderate", "Severe"])
    assert list(out) == ["below_moderate", "below_moderate", "below_moderate", "moderate_plus", "moderate_plus"]
