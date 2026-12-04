"""Run one weight-reading experiment: one reader model on one target model's export.

    python scripts/run_experiment.py --reader opus --target echoprime

Runs are meant to go one at a time; this script runs exactly one.
Needs the package installed once: pip install -e .  (in the wsp env)
"""
import argparse
import json

from wsp import harness


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reader", required=True, help="key under readers: in configs/run.yaml")
    ap.add_argument("--target", required=True, help="registry key of the model whose weights are read")
    args = ap.parse_args()
    rdir, meta = harness.run(args.reader, args.target)
    print(f"{meta['status']}: {rdir}  ({meta['requests']} requests, {meta['code_runs']} code runs)")
    leak = json.loads((rdir / "audit.json").read_text())
    if leak["void"]:
        raise SystemExit(f"VOID: leaked to the API: {leak['hits']}")
    if leak["redacted"]:
        print(f"WARNING: the sandbox leaked {leak['redacted']} (redacted before sending); check the sandbox flags")


if __name__ == "__main__":
    main()
