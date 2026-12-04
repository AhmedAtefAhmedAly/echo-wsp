#!/usr/bin/env python3
"""Build the probes' training pools and one embedding manifest per cohort (configs/probe.yaml), under
answer_key/probe_sets/. Needs the frozen eval sets. Run as a SLURM job:
    python scripts/submit.py probe-sets -- python scripts/build_probe_sets.py
"""
import json


from wsp.config import load_yaml
from wsp.evalsets.manifest import read_manifest
from wsp.jsonio import write_json
from wsp.paths import EVAL_CONFIG, PROBE_CONFIG, PROBE_SETS
from wsp.probe.sets import build_pool, embed_manifest, embed_manifest_path, pool_path


def main():
    cfg = load_yaml(PROBE_CONFIG)
    eval_cfg = load_yaml(EVAL_CONFIG)
    PROBE_SETS.mkdir(parents=True, exist_ok=True)
    report = {}
    for cohort, set_names in cfg["cohorts"].items():
        frames = []
        for name in set_names:
            test, _ = read_manifest(name)
            frames.append(test)
            split_cfg = cfg["sets"][name]
            if "folds" in split_cfg:          # cross-fitted on the test set itself: no separate pool
                report[name] = {"test": len(test), "cross_fit_folds": split_cfg["folds"]}
                continue
            pool = build_pool(name, split_cfg, eval_cfg, cfg["pool"], cfg["seed"])
            pool.to_csv(pool_path(name), index=False, lineterminator="\n")
            frames.append(pool)
            col = "label_multi" if (pool["label_multi"] != "").any() else "label_binary"
            report[name] = {"test": len(test), **{role: g[col].value_counts().to_dict()
                                                   for role, g in pool.groupby("split")}}
        emb = embed_manifest(frames)
        emb.to_csv(embed_manifest_path(cohort), index=False, lineterminator="\n")
        report[f"embed_{cohort}"] = {"clips": len(emb), "studies": int(emb["study_id"].nunique())}
    write_json(PROBE_SETS / "report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
