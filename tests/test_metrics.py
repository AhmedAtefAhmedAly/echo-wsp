"""Tests for wsp.scoring.metrics."""
import numpy as np
import pytest

from wsp.scoring.metrics import OUTSIDE_COL, binary_metrics, bootstrap_ci, classification_metrics


def test_perfect_and_known_values():
    m = classification_metrics(["a", "a", "b", "b"], ["a", "b", "b", "b"], ["a", "b"])
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["balanced_accuracy"] == pytest.approx(0.75)
    assert m["recall"] == {"a": pytest.approx(0.5), "b": pytest.approx(1.0)}


def test_outside_names_counted():
    m = classification_metrics(["A2C", "A4C"], ["A2C", "A5C"], ["A2C", "A4C"])
    assert m["accuracy"] == pytest.approx(0.5)
    assert m["pred_outside_classes"] == {"A5C": 1}
    assert m["confusion"]["A4C"][OUTSIDE_COL] == 1


def test_binary_sens_spec_auroc():
    yt = ["neg", "neg", "neg", "pos", "pos", "pos"]
    yp = ["neg", "neg", "pos", "pos", "pos", "neg"]
    pr = np.array([0.1, 0.2, 0.6, 0.9, 0.8, 0.4])
    m = binary_metrics(yt, yp, ["neg", "pos"], prob_pos=pr)
    assert m["sensitivity"] == pytest.approx(2 / 3)
    assert m["specificity"] == pytest.approx(2 / 3)
    assert m["auroc"] == pytest.approx(8 / 9)


def test_bootstrap_groups_and_missing_class():
    yt = ["a", "a", "b", "b", "c", "c"]
    yp = ["a", "b", "b", "b", "c", "c"]
    gr = ["g1", "g1", "g2", "g2", "g3", "g3"]
    ci = bootstrap_ci(lambda t, p: {"accuracy": float(np.mean(t == p))}, yt, yp, gr, n=200, seed=0)
    lo, hi = ci["accuracy"]
    assert np.isfinite(lo) and np.isfinite(hi) and lo <= hi


def test_bootstrap_resamples_groups_not_rows():
    yt = ["a"] * 10 + ["a"]
    yp = ["a"] * 10 + ["b"]
    gr = ["g1"] * 10 + ["g2"]
    ci = bootstrap_ci(lambda t, p: {"accuracy": float(np.mean(t == p))}, yt, yp, gr, n=200, seed=1)
    assert ci["accuracy"][1] == pytest.approx(1.0)
