"""Builds every case's files (runs in Weight Lab's env): the clean weights and architecture text per model, the faulty
weights the reader sees (sandbox/repair/<id>/weights.npz), and the answer key (answer_key/repair/<case>.json: the
fault's ops and the tensors it touched)."""
import json

import numpy as np

from wsp.paths import WEIGHTS_NPZ
from wsp.repair import cases, weightlab


def touched(clean: dict, faulty: dict) -> list[str]:
    return [k for k in clean if not np.array_equal(clean[k], faulty[k])]


def prepare(models=None, force=False):
    cfg = cases.config()
    all_cases = cases.cases(cfg)
    models = models or sorted({c.model for c in all_cases.values()})
    if len(models) > 1:                                  # the two labs' modules share names: one model per process
        raise ValueError("prepare one model per process (--models)")
    for model in models:
        todo = [c for c in all_cases.values() if c.model == model and (force or not c.key_json.exists())]
        if not todo and cases.clean_npz(model).exists() and not force:
            print(f"{model}: nothing to do", flush=True)
            continue
        lab = weightlab.lab(model, cfg)
        clean = lab.weights()
        cases.clean_npz(model).parent.mkdir(parents=True, exist_ok=True)
        np.savez(cases.clean_npz(model), **clean)
        cases.architecture_txt(model).write_text(lab.architecture() + "\n")
        for case in todo:
            faulty = clean if case.control else lab.fault(case.ops)
            hit = touched(clean, faulty)
            if not case.control and not hit:
                raise ValueError(f"{case.key}: the fault changed no tensor")
            case.export_dir.mkdir(parents=True, exist_ok=True)
            np.savez(case.export_dir / WEIGHTS_NPZ, **faulty)
            key = {"case": case.key, "model": model, "export_id": case.export_id, "control": case.control,
                   "ops": case.ops, "hurt": case.hurt, "touched": hit,
                   "touched_elements": int(sum(np.count_nonzero(clean[k] != faulty[k]) for k in hit)),
                   "n_tensors": len(clean), "n_params": int(sum(a.size for a in clean.values()))}
            case.key_json.write_text(json.dumps(key, indent=2) + "\n")
            print(f"{case.key}: {len(hit)} tensors touched -> {case.export_id}", flush=True)
