"""The repair cases of configs/repair.yaml and where each one's files live. Nothing else knows these paths."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from wsp import anon
from wsp.config import load_yaml
from wsp.paths import (
    REPAIR_CONFIG,
    REPAIR_KEY,
    REPAIR_RESULTS,
    REPAIR_RUNS,
    REPAIR_SANDBOX,
    WEIGHTS_NPZ,
)

IDS = REPAIR_KEY / "ids.json"      # case -> anonymous export id (the reader never sees the case name)
DELTA_NPZ = "repair_delta.npz"     # in a session folder: the tensors the repair changed, as the repair set them


def config() -> dict:
    return load_yaml(REPAIR_CONFIG)


@dataclass(frozen=True)
class Case:
    key: str
    model: str
    ops: list          # Weight Lab op list; [] for a no-fault control
    hurt: list         # task keys the reader is told the bug hurt

    @property
    def control(self) -> bool:
        return not self.ops

    @property
    def export_id(self) -> str:
        return anon.model_id(self.key, IDS)

    @property
    def export_dir(self) -> Path:
        return REPAIR_SANDBOX / self.export_id

    @property
    def faulty_npz(self) -> Path:
        return self.export_dir / WEIGHTS_NPZ

    @property
    def key_json(self) -> Path:
        return REPAIR_KEY / f"{self.key}.json"


def cases(cfg: dict | None = None) -> dict[str, Case]:
    cfg = cfg or config()
    out = {}
    for k, c in cfg["cases"].items():
        if c["model"] not in cfg["models"]:
            raise ValueError(f"case {k}: unknown model {c['model']!r}")
        if unknown := set(c["hurt"]) - set(cfg["tasks"]):
            raise ValueError(f"case {k}: unknown tasks {sorted(unknown)}")
        out[k] = Case(k, c["model"], list(c.get("ops") or []), list(c["hurt"]))
    return out


def clean_npz(model: str) -> Path:
    return REPAIR_KEY / f"{model}_clean.npz"


def architecture_txt(model: str) -> Path:
    return REPAIR_KEY / f"{model}_architecture.txt"


def session_root(case: Case) -> Path:
    return REPAIR_RUNS / case.key


def score_json(label: str) -> Path:
    """Scores of one set of weights: clean_<model>, faulty_<case> or fixed_<run id>."""
    return REPAIR_RESULTS / "scores" / f"{label}.json"


def table_csv() -> Path:
    return REPAIR_RESULTS / "table.csv"


def hurt_text(cfg: dict, case: Case) -> str:
    """'a, b and c' from the tasks' reader-facing names."""
    names = [cfg["tasks"][t]["name"] for t in case.hurt]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def read_key(case: Case) -> dict:
    return json.loads(case.key_json.read_text())


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}
