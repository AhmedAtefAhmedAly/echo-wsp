#!/usr/bin/env python3
"""Build frozen evaluation set manifests:
    python scripts/build_eval_sets.py [set_name ...]
Default: build all sets in configs/eval_sets.yaml.
"""
import argparse
import json

from wsp.config import load_yaml
from wsp.evalsets.build import build_set
from wsp.evalsets.manifest import write_manifest
from wsp.paths import EVAL_CONFIG, EVAL_SETS


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sets", nargs="*", help="eval set names (default: all)")
    args = ap.parse_args()
    cfg = load_yaml(EVAL_CONFIG)
    names = args.sets or list(cfg["sets"])
    for name in names:
        if name not in cfg["sets"]:
            raise SystemExit(f"unknown eval set {name!r}; known: {list(cfg['sets'])}")
        old_json = EVAL_SETS / f"{name}.json"
        old_sha = json.loads(old_json.read_text()).get("sha256") if old_json.exists() else None
        df, report = build_set(name, cfg)
        sidecar = write_manifest(df, name, {"config": cfg["sets"][name], "seed": cfg["seed"], "report": report})
        print(f"=== {name} ({sidecar['n_rows']} rows) ===")
        print(json.dumps(report, indent=2))
        if old_sha is not None:
            status = "UNCHANGED" if old_sha == sidecar["sha256"] else "CHANGED"
            print(f"sha256 ({status}): old={old_sha} new={sidecar['sha256']}")
        else:
            print(f"sha256: {sidecar['sha256']}")


if __name__ == "__main__":
    main()
