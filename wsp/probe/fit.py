"""Linear probe: standardised features, multinomial logistic regression, C chosen on held-out data."""
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SCORERS = {"balanced_accuracy": balanced_accuracy_score}


def _model(c, max_iter):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=max_iter))


def _fit(c, x, y, max_iter):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _model(c, max_iter).fit(x, y)


def proba(model, x, classes):
    """Probabilities over `classes` in that order; a class missing from training gets 0."""
    p = model.predict_proba(x)
    out = np.zeros((len(x), len(classes)))
    seen = list(model.classes_)
    for j, c in enumerate(classes):
        if c in seen:
            out[:, j] = p[:, seen.index(c)]
    return out


def select_c(x_tr, y_tr, x_va, y_va, cfg):
    score = SCORERS[cfg["select_by"]]
    curve = {c: float(score(y_va, _fit(c, x_tr, y_tr, cfg["max_iter"]).predict(x_va))) for c in cfg["C_grid"]}
    best = max(curve, key=lambda c: (curve[c], -c))     # ties: the stronger regularisation
    return best, curve


def fit_predict(x_tr, y_tr, x_va, y_va, x_te, classes, cfg):
    """Train on train, choose C on val, predict test. Returns (test probabilities, info)."""
    c, curve = select_c(x_tr, y_tr, x_va, y_va, cfg)
    model = _fit(c, x_tr, y_tr, cfg["max_iter"])
    return proba(model, x_te, classes), {"C": c, "val_curve": curve}


def crossfit_predict(x, y, groups, classes, cfg, folds):
    """Out-of-fold probabilities for every row: grouped k-fold, C chosen in each outer fold by grouped inner
    k-fold on that fold's training rows (pooled inner predictions)."""
    y, groups = np.asarray(y, object), np.asarray(groups, object)
    out = np.zeros((len(y), len(classes)))
    chosen = []
    for tr, te in GroupKFold(n_splits=folds).split(x, y, groups):
        score = SCORERS[cfg["select_by"]]
        inner = list(GroupKFold(n_splits=folds).split(x[tr], y[tr], groups[tr]))
        curve = {}
        for c in cfg["C_grid"]:
            pred = np.empty(len(tr), object)
            for itr, iva in inner:
                pred[iva] = _fit(c, x[tr][itr], y[tr][itr], cfg["max_iter"]).predict(x[tr][iva])
            curve[c] = float(score(y[tr], pred))
        best = max(curve, key=lambda c: (curve[c], -c))
        chosen.append(best)
        out[te] = proba(_fit(best, x[tr], y[tr], cfg["max_iter"]), x[te], classes)
    return out, {"C_per_fold": chosen, "folds": folds}
