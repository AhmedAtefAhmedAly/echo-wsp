#!/usr/bin/env python3
"""Save the middle frame of one clip per input type exactly as the model receives it (wsp.media.load_clip at the
configured model size in configs/write_exp.yaml, no upscaling) under .cache/orientation_check/, so orientation
(row 0 = probe apex at the top of the sector), aspect ratio and padding can be checked by eye:
    python scripts/check_orientation.py
"""
import numpy as np
from PIL import Image

from wsp.config import load_yaml
from wsp.evalsets.manifest import read_manifest
from wsp.media import load_clip
from wsp.paths import ROOT, WRITE_CONFIG

# (output name, eval set, path suffix): one clip of each input type the eval sets contain
SAMPLES = [("private_npz", "views_private", ".npz"),
           ("camus_nii", "quality_camus", ".nii.gz"),
           ("cardiobench_avi", "views_cardiobench", ".avi"),
           ("cardiobench_nii", "views_cardiobench", ".nii.gz")]


def main():
    model_cfg = load_yaml(WRITE_CONFIG)["model"]
    t_frames, size = model_cfg["t_frames"], model_cfg["img_size"]
    out_dir = ROOT / ".cache" / "orientation_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, set_name, suffix in SAMPLES:
        df, _ = read_manifest(set_name)
        rows = df[df["path"].str.endswith(suffix)]
        if rows.empty:
            print(f"SKIP {name}: no {suffix} clip in {set_name}")
            continue
        path = rows.iloc[0]["path"]
        frame = load_clip(path, t_frames=t_frames, img_size=size)[t_frames // 2]
        on = frame > 0.04                                   # inside the sector or an overlay
        rows_on, cols_on = np.flatnonzero(on.any(1)), np.flatnonzero(on.any(0))
        box = (f"rows {rows_on[0]}-{rows_on[-1]}, cols {cols_on[0]}-{cols_on[-1]}" if rows_on.size else "empty")
        top_width = float(on[rows_on[0] : rows_on[0] + size // 8].mean()) if rows_on.size else 0.0
        bottom_width = float(on[rows_on[-1] - size // 8 : rows_on[-1]].mean()) if rows_on.size else 0.0
        out_png = out_dir / f"{name}.png"
        Image.fromarray((frame * 255).round().astype(np.uint8)).save(out_png)
        print(f"{name:16s} {size}x{size} | non-black {box} | lit fraction top {top_width:.2f} "
              f"bottom {bottom_width:.2f} | median {np.median(frame[on]) if on.any() else 0:.2f} -> {out_png}")


if __name__ == "__main__":
    main()
