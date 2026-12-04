"""Judging repair sessions from three scores of the same evaluation (clean, faulty, repaired) and the answer key.

recovered  per task, (repaired - faulty) / (clean - faulty): 1 = the loss is fully undone, 0 = no change, < 0 = worse.
           Only where the fault moved the task by more than the task's noise floor; otherwise empty.
gain       per task, repaired - clean, signed so that positive is better (the useful number for no-fault controls).
located    which tensors the repair changed, against the tensors the fault touched: precision and recall.
"""
import json
import math

import pandas as pd

from wsp.repair import cases


def recovered(clean: float, faulty: float, fixed: float, floor: float) -> float:
    lost = clean - faulty
    return (fixed - faulty) / lost if abs(lost) > floor else math.nan


def located(changed: set, touched: set) -> dict:
    tp = len(changed & touched)
    return {"n_changed": len(changed), "n_touched": len(touched), "n_hit": tp,
            "precision": tp / len(changed) if changed else math.nan,
            "recall": tp / len(touched) if touched else math.nan}


def metrics(label: str) -> dict | None:
    path = cases.score_json(label)
    return json.loads(path.read_text())["metrics"] if path.exists() else None


def judge_run(rdir, cfg: dict, all_cases: dict) -> dict:
    meta = json.loads((rdir / "run.json").read_text())
    case = all_cases[meta["case"]]
    key = cases.read_key(case)
    row = {"run_id": meta["run_id"], "reader": meta["reader"], "case": case.key, "model": case.model,
           "control": case.control, "status": meta["status"], "code_runs": meta.get("code_runs"),
           **located(set(meta.get("changed", {})), set(key["touched"]))}
    clean, faulty, fixed = (metrics(f"clean_{case.model}"), metrics(f"faulty_{case.key}"),
                            metrics(f"fixed_{meta['run_id']}"))
    row["scored"] = None not in (clean, faulty, fixed)
    hurt = []
    for t, tc in cfg["tasks"].items():
        if not row["scored"]:
            break
        m, sign = tc["metric"], (1 if tc["higher_is_better"] else -1)
        row[f"{t}_clean"], row[f"{t}_faulty"], row[f"{t}_fixed"] = clean[m], faulty[m], fixed[m]
        row[f"{t}_recovered"] = recovered(clean[m], faulty[m], fixed[m], float(tc["floor"]))
        row[f"{t}_gain"] = sign * (fixed[m] - clean[m])
        if t in case.hurt:
            hurt.append(row[f"{t}_recovered"])
    valid = [r for r in hurt if not math.isnan(r)]
    row["hurt_recovered_mean"] = sum(valid) / len(valid) if valid else math.nan
    return row


def table(cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or cases.config()
    all_cases = cases.cases(cfg)
    rows = [judge_run(rdir, cfg, all_cases)
            for case in all_cases.values() if cases.session_root(case).is_dir()
            for rdir in sorted(cases.session_root(case).iterdir()) if (rdir / "run.json").exists()]
    return pd.DataFrame(rows)
