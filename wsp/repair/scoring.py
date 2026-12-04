"""Which sets of weights need scores, and scoring them (the scoring itself runs in Weight Lab's env, on a GPU).

A label names one set of weights: clean_<model>, faulty_<case> (a control's faulty weights are the clean weights,
so its score against clean_<model> shows the evaluation's own noise) and fixed_<run id> (the faulty weights with
that session's repair applied)."""
import json

from wsp.repair import cases
from wsp.repair.cases import DELTA_NPZ


def labels(cfg: dict | None = None) -> dict[str, str]:
    """Every label that can be scored now -> its model."""
    cfg = cfg or cases.config()
    out = {}
    for case in cases.cases(cfg).values():
        out[f"clean_{case.model}"] = case.model
        if case.key_json.exists():
            out[f"faulty_{case.key}"] = case.model
        root = cases.session_root(case)
        for rdir in sorted(root.iterdir()) if root.is_dir() else []:
            if (rdir / DELTA_NPZ).exists():
                out[f"fixed_{rdir.name}"] = case.model
    return out


def missing(cfg: dict | None = None) -> dict[str, str]:
    return {k: m for k, m in labels(cfg).items() if not cases.score_json(k).exists()}


def weights_of(label: str, cfg: dict) -> dict:
    kind, _, name = label.partition("_")
    all_cases = cases.cases(cfg)
    if kind == "clean":
        return cases.load_npz(cases.clean_npz(name))
    if kind == "faulty":
        return cases.load_npz(all_cases[name].faulty_npz)
    for case in all_cases.values():                     # fixed_<run id>
        rdir = cases.session_root(case) / name
        if rdir.is_dir():
            return {**cases.load_npz(case.faulty_npz), **cases.load_npz(rdir / DELTA_NPZ)}
    raise KeyError(f"no weights for {label}")


def score(label_list: list[str]):
    from wsp.repair import weightlab
    cfg = cases.config()
    model_of = labels(cfg)
    models = {model_of[x] for x in label_list}
    if len(models) != 1:                                # the two labs' modules share names (server, ...)
        raise ValueError(f"score exactly one model per process, got {sorted(models)}")
    model = models.pop()
    lab = weightlab.lab(model, cfg)
    for label in label_list:
        res = lab.score(weights_of(label, cfg))
        out = cases.score_json(label)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"label": label, "model": model, **res}, indent=2, default=str) + "\n")
        print(label, json.dumps(res["metrics"]), flush=True)
