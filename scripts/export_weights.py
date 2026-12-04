"""Export registry models (configs/models.yaml) as anonymous matrix text.

    python scripts/export_weights.py                                # all models, part core_layers
    python scripts/export_weights.py <key> [<key>..] --part vision_encoder
Models without the requested part are skipped.
Needs the package installed once: pip install -e .  (in the wsp env)
"""
import argparse
import time

from wsp import checkpoint, registry, textfmt
from wsp.export import export


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="*", help="registry keys (default: all)")
    ap.add_argument("--part", nargs="+", default=["core_layers"])
    ap.add_argument("--decimals", type=int, default=textfmt.DEFAULT_DECIMALS)
    ap.add_argument("--keep-names", action="store_true", help="keep original tensor names (reveals the model)")
    args = ap.parse_args()

    reg = registry.load()
    unknown = set(args.models) - set(reg)
    if unknown:
        raise SystemExit(f"unknown models {sorted(unknown)}; registry has {sorted(reg)}")
    for m in args.models or reg:
        parts = [p for p in args.part if p in reg[m]["parts"]]
        if not parts:
            print(f"{m}: skipped (no part {args.part})", flush=True)
            continue
        state = checkpoint.load(registry.checkpoint_path(reg[m]), reg[m].get("container"))
        for p in parts:
            t0 = time.time()
            k = export(m, reg[m], p, args.decimals, args.keep_names, state)
            print(f"{m}/{p} -> sandbox/{k['id']}  {k['n_tensors']} tensors  {k['n_numbers']/1e6:.1f}M numbers  "
                  f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
