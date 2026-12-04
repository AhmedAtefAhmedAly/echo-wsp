import numpy as np
import pandas as pd
import pytest

from wsp.probe import features, fit, sets

CFG = {"C_grid": [0.01, 1.0], "select_by": "balanced_accuracy", "max_iter": 500}
EVAL = {"sets": {
    "views": {"classes": ["A", "B"], "new_class": "C"},
    "sev": {"classes": ["N", "M", "S"], "binary": {"names": ["lo", "hi"], "positive": ["S"]}},
    "qual": {"binary_only": {"names": ["good", "bad"]}},
}}


def blobs(n, classes, seed=0, d=5):
    rng = np.random.default_rng(seed)
    y = np.repeat(classes, n)
    x = rng.normal(size=(len(y), d)) + 4 * np.eye(d)[[classes.index(c) for c in y]]
    return x, y


def test_tasks_mirror_the_eval_set():
    assert [(t.task, t.classes, t.subset) for t in sets.tasks("views", EVAL)] == [
        ("multi", ("A", "B"), "5"), ("multi", ("A", "B", "C"), None)]
    assert [(t.task, t.label_col) for t in sets.tasks("sev", EVAL)] == [
        ("multi", "label_multi"), ("binary", "label_binary")]
    assert [t.name for t in sets.tasks("qual", EVAL)] == ["qual_binary"]


def test_cap_each_class_keeps_small_classes_whole():
    df = pd.DataFrame({"clip_id": [f"c{i}" for i in range(13)], "label": ["a"] * 10 + ["b"] * 3})
    out = sets.cap_each_class(df, "label", 4, seed=0)
    assert out["label"].value_counts().to_dict() == {"a": 4, "b": 3}
    assert out.equals(sets.cap_each_class(df, "label", 4, seed=0))


def test_embed_manifest_rejects_one_id_two_files():
    a = pd.DataFrame({"clip_id": ["x"], "study_id": ["s"], "path": ["p1"]})
    assert len(sets.embed_manifest([a, a])) == 1
    with pytest.raises(ValueError, match="more than one path"):
        sets.embed_manifest([a, a.assign(path="p2")])


def test_fit_predict_learns_separable_classes():
    classes = ["A", "B", "C"]
    x, y = blobs(40, classes)
    xt, yt = blobs(20, classes, seed=1)
    p, info = fit.fit_predict(x, y, x, y, xt, classes, CFG)
    assert p.shape == (60, 3) and np.allclose(p.sum(1), 1)
    assert (np.array(classes)[p.argmax(1)] == yt).mean() > 0.95
    assert info["C"] in CFG["C_grid"]


def test_proba_gives_zero_to_a_class_never_trained_on():
    x, y = blobs(30, ["A", "B"])
    p, _ = fit.fit_predict(x, y, x, y, x, ["A", "B", "C"], CFG)
    assert np.all(p[:, 2] == 0)


def test_crossfit_is_out_of_fold_by_group():
    classes = ["A", "B"]
    x, y = blobs(50, classes)
    groups = np.arange(len(y)) // 2
    p, info = fit.crossfit_predict(x, y, groups, classes, CFG, folds=5)
    assert len(info["C_per_fold"]) == 5
    assert (np.array(classes)[p.argmax(1)] == y).mean() > 0.95


def test_feature_recipes():
    bases = {"mean": np.zeros((13, 4)), "components": np.tile(np.eye(4)[:2], (13, 1, 1))}
    x = np.arange(2 * 13 * 4, dtype=float).reshape(2, 13, 4)
    assert features.pca832(x, bases).shape == (2, 26)
    v = features.vectors("echoclip", {"frame_features": np.ones((3, 4, 8), np.float32)})
    assert np.allclose(np.linalg.norm(v, axis=1), 1)
    assert features.vectors("echofm", {"features": np.ones((3, 7), np.float32)}).shape == (3, 7)


def test_best_cutoff_finds_the_separating_threshold():
    import importlib.util
    spec = importlib.util.spec_from_file_location("cd", "scripts/cutoff_diagnostic.py")
    cd = importlib.util.module_from_spec(spec); spec.loader.exec_module(cd)
    y = np.array([0, 0, 0, 1, 1])
    assert cd.best_cutoff_bal_acc(y, np.array([.1, .2, .3, .8, .9])) == 1.0
    assert cd.best_cutoff_bal_acc(y, np.array([.5, .5, .5, .5, .5])) == 0.5     # constant score: no cutoff helps
