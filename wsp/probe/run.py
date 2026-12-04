"""Fit one linear probe on frozen clip features and predict its frozen test set (used by scripts/run_probes.py
and scripts/ablate_weights.py). The training pool is the set's probe pool restricted to clips that have features,
so a caller that embeds only part of the pool trains on that part."""
import numpy as np
import pandas as pd

from wsp.evalsets.manifest import read_manifest
from wsp.probe.fit import crossfit_predict, fit_predict
from wsp.probe.sets import read_pool


def rows_for(df, task):
    return df[df[task.label_col].isin(task.classes)].reset_index(drop=True)


def run_task(model, task, feats, split_cfg, probe_cfg):
    test, _ = read_manifest(task.set_name)
    test = test if task.subset is None else test[test["subset"] == task.subset].reset_index(drop=True)
    classes = list(task.classes)
    have = test["clip_id"].isin(feats.index).to_numpy()
    probs = np.zeros((len(test), len(classes)))
    if "folds" in split_cfg:
        lab = test[have & test[task.label_col].isin(classes).to_numpy()]
        known = test["clip_id"].isin(lab["clip_id"]).to_numpy()
        p, info = crossfit_predict(feats.loc[lab["clip_id"]].to_numpy(), lab[task.label_col].to_numpy(),
                                   lab["study_id"].to_numpy(), classes, probe_cfg, split_cfg["folds"])
        probs[known] = p
        prior = lab[task.label_col].value_counts(normalize=True)
        info["n_train"] = int(len(lab))
    else:
        pool = rows_for(read_pool(task.set_name), task)
        pool = pool[pool["clip_id"].isin(feats.index)]
        tr, va = pool[pool["split"] == "train"], pool[pool["split"] == "val"]
        p, info = fit_predict(feats.loc[tr["clip_id"]].to_numpy(), tr[task.label_col].to_numpy(),
                              feats.loc[va["clip_id"]].to_numpy(), va[task.label_col].to_numpy(),
                              feats.loc[test.loc[have, "clip_id"]].to_numpy(), classes, probe_cfg)
        probs[have] = p
        known = have
        prior = tr[task.label_col].value_counts(normalize=True)
        info.update(n_train=int(len(tr)), n_val=int(len(va)))
    # A test clip the model could not embed (its pipeline rejected the file) gets the training class prior.
    probs[~known] = [prior.get(c, 0.0) for c in classes]
    info.update(n_test=int(len(test)), n_test_without_features=int((~known).sum()), feature_dim=int(feats.shape[1]))
    preds = pd.DataFrame({"clip_id": test["clip_id"], "pred": [classes[i] for i in probs.argmax(1)]})
    for j, c in enumerate(classes):
        preds[f"prob_{c}"] = probs[:, j].round(6)
    return preds, info
