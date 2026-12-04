"""Tests for wsp.models.temporal_vit, wsp.media, wsp.guard, wsp.weight_diff, and wsp.write_harness."""
import gzip
import json
import shutil
import struct
import subprocess

import numpy as np
import pytest
import torch

from wsp.config import load_yaml
from wsp.media import letterbox, load_clip, read_nifti_frames, read_video_frames
from wsp.models import temporal_vit as tvit
from wsp.paths import WEIGHTS_NPZ, WRITE_CONFIG
from wsp.readers import Turn
from wsp import guard
from wsp.write_harness import run_edit, run_from_scratch
from wsp.writing import head_dims

TINY_MODEL = {"t_frames": 8, "img_size": 32, "patch_size": 8, "d_model": 12,
              "n_heads": 2, "d_ff": 24, "n_layers": 1, "use_layernorm": False}


def _inproc_exec(code, fn_name, arg):
    guard.scan(code, guard.BUILDER)
    ns = {"np": np}
    exec(code, ns, ns)
    out = ns[fn_name]() if arg is None else ns[fn_name](arg)
    return {k: np.asarray(v, dtype=np.float32) for k, v in out.items()}


def test_timesformer_single_multi_head_and_regression():
    for use_ln in (False, True):
        cfg = {**TINY_MODEL, "use_layernorm": use_ln}
        # Multi-head severity (AS/MR/TR together)
        m = tvit.build_model(cfg, heads={"as": 4, "mr": 5, "tr": 5})
        W = {k: v.detach().numpy().astype(np.float32) for k, v in m.state_dict().items()}
        m2 = tvit.build_model(cfg, heads={"as": 4, "mr": 5, "tr": 5})
        tvit.load_weights_into_model(m2, W)
        x = torch.rand(2, 8, 32, 32)
        out = m2(x)
        assert set(out.keys()) == {"as", "mr", "tr"}
        assert out["as"].shape == (2, 4) and out["mr"].shape == (2, 5)
        # Single-head EF regression
        m_ef = tvit.build_model(cfg, heads={"ef": 1})
        assert m_ef(x).shape == (2, 1)


def test_load_clip_npz_and_nifti(tmp_path):
    fp = tmp_path / "clip.frames.npz"
    np.savez(fp, frames=np.full((40, 64, 64, 3), 128, dtype=np.uint8))
    arr = load_clip(fp, t_frames=8, img_size=32)
    assert arr.shape == (8, 32, 32) and np.allclose(arr, 128.0 / 255.0, atol=1e-2)

    # Synthetic NIfTI-1 .nii.gz (X=16, Y=12, T=10)
    hdr = bytearray(352)
    struct.pack_into("<8h", hdr, 40, 3, 16, 12, 10, 1, 1, 1, 1)
    struct.pack_into("<h", hdr, 70, 2)       # uint8
    struct.pack_into("<f", hdr, 108, 352.0)  # vox_offset
    vol = np.full((16, 12, 10), 200, dtype=np.uint8)
    nii = tmp_path / "sample.nii.gz"
    with gzip.open(nii, "wb") as gz:
        gz.write(hdr)
        gz.write(vol.tobytes(order="F"))
    frames = read_nifti_frames(nii)
    assert frames.shape == (10, 12, 16)
    # 12x16 (H x W) keeps its aspect: 24x32 content, 4 zero rows above and below
    arr_nii = load_clip(nii, t_frames=8, img_size=32)
    assert arr_nii.shape == (8, 32, 32)
    assert np.allclose(arr_nii[:, 4:28], 200.0 / 255.0, atol=1e-2)
    assert np.all(arr_nii[:, :4] == 0) and np.all(arr_nii[:, 28:] == 0)


def test_letterbox_keeps_aspect_and_centres():
    tall = np.ones((2, 40, 20), dtype=np.float32)            # H=40, W=20 -> 32x16 content, 8 zero cols each side
    out = letterbox(tall, 32)
    assert out.shape == (2, 32, 32)
    assert np.allclose(out[:, :, 8:24], 1.0) and np.all(out[:, :, :8] == 0) and np.all(out[:, :, 24:] == 0)
    square = np.random.default_rng(0).random((1, 32, 32), dtype=np.float32)
    assert np.array_equal(letterbox(square, 32), square)     # already the right size: untouched


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_load_clip_avi(tmp_path):
    avi = tmp_path / "clip.avi"
    raw = np.full((12, 32, 32), 180, dtype=np.uint8).tobytes()
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray",
         "-s", "32x32", "-r", "10", "-i", "pipe:0", "-c:v", "rawvideo", str(avi)],
        input=raw, check=True,
    )
    arr = load_clip(avi, t_frames=8, img_size=32)
    assert arr.shape == (8, 32, 32) and np.allclose(arr, 180.0 / 255.0, atol=2e-2)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_load_clip_avi_non_square_rgb(tmp_path):
    """A 4:3 colour video: decoded at native size, grey = RGB mean (as for npz), letterboxed, not stretched."""
    avi = tmp_path / "wide.avi"
    rgb = np.zeros((6, 24, 32, 3), dtype=np.uint8)
    rgb[..., 0], rgb[..., 1], rgb[..., 2] = 90, 150, 210        # mean 150
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "32x24", "-r", "10",
         "-i", "pipe:0", "-c:v", "ffv1", "-pix_fmt", "bgr0", str(avi)],   # lossless colour in AVI
        input=rgb.tobytes(), check=True,
    )
    assert read_video_frames(avi).shape == (6, 24, 32)
    arr = load_clip(avi, t_frames=4, img_size=32)               # 24x32 -> 24 rows of content, 4 zero rows each side
    assert arr.shape == (4, 32, 32)
    assert np.allclose(arr[:, 4:28], 150.0 / 255.0, atol=1e-2)
    assert np.all(arr[:, :4] == 0) and np.all(arr[:, 28:] == 0)


def test_builder_guard_blocks_io_and_fitting():
    guard.scan("import math\ndef build_weights():\n    return {'a': np.zeros((2, 2))}\n", guard.BUILDER)
    for bad in [
        "import os\ndef build_weights(): return {}",
        "from pathlib import Path\ndef build_weights(): return {}",
        "def build_weights(): return np.linalg.lstsq(A, b)",
        "def build_weights(): return open('/etc/passwd')",
        "import scipy.optimize\ndef build_weights(): return {}",
    ]:
        with pytest.raises(ValueError):
            guard.scan(bad, guard.BUILDER)


def test_scratch_and_edit_rounds_and_n_revisions(tmp_path):
    cfg = {**load_yaml(WRITE_CONFIG), "model": TINY_MODEL, "max_revisions": 1}
    small_heads = head_dims(cfg["experiments"]["exp1_views"]["small"])
    small_spec = tvit.state_spec(tvit.build_model(TINY_MODEL, heads=small_heads))

    scratch_code = "```python\ndef build_weights():\n    return {\n" + "".join(
        f"        {k!r}: np.zeros({list(s)}, dtype=np.float32),\n" for k, s in small_spec.items()
    ) + "    }\n```"

    edit_code0 = """```python
def edit_weights(W_small):
    W = {k: v.copy() for k, v in W_small.items()}
    W["heads.views.weight"] = np.vstack([W["heads.views.weight"], np.ones((1, 12), dtype=np.float32)])
    W["heads.views.bias"] = np.concatenate([W["heads.views.bias"], np.array([0.5], dtype=np.float32)])
    return W
```"""

    edit_code1 = """```python
def edit_weights(W_small):
    W = {k: v.copy() for k, v in W_small.items()}
    W["heads.views.weight"] = np.vstack([W["heads.views.weight"], np.ones((1, 12), dtype=np.float32)])
    W["heads.views.bias"] = np.concatenate([W["heads.views.bias"], np.array([0.5], dtype=np.float32)])
    W["blocks.0.fc2.bias"] = W["blocks.0.fc2.bias"] + 0.1
    return W
```"""

    class SeqReader:
        def __init__(self, replies):
            self.replies = list(replies)
            self.seen_prompts = []
        def respond(self, system, messages):
            self.seen_prompts.append(messages[-1]["content"])
            text = self.replies.pop(0)
            return Turn(text=text, stop="end", message={"role": "assistant", "content": text}, raw={"usage": {}})

    # Scratch: round0 + KEEP -> n_revisions == 0, final_round == 0
    small_dir = run_from_scratch("exp1_views", "small", reader_name="fake", cfg=cfg,
                                 out_root=tmp_path, reader_obj=SeqReader([scratch_code, "KEEP"]), executor=_inproc_exec)
    s_sum = json.loads((small_dir / "summary.json").read_text())
    assert s_sum == {"final_round": 0, "n_revisions": 0}

    # Edit: round0 + revised round1 -> n_revisions == 1, final_round == 1
    r_edit = SeqReader([edit_code0, edit_code1])
    edit_dir = run_edit("exp1_views", small_dir / "round0", reader_name="fake", cfg=cfg,
                        out_root=tmp_path, reader_obj=r_edit, executor=_inproc_exec)
    assert "build_weights" not in r_edit.seen_prompts[0]
    diff0 = json.loads((edit_dir / "round0" / "diff.json").read_text())
    diff1 = json.loads((edit_dir / "round1" / "diff.json").read_text())
    assert diff0["by_group"]["mlp"]["frac_changed"] == 0.0
    assert diff1["by_group"]["mlp"]["frac_changed"] > 0.0
    assert json.loads((edit_dir / "summary.json").read_text()) == {"final_round": 1, "n_revisions": 1}


@pytest.mark.sandbox
def test_builder_runs_inside_frozen_apptainer_sandbox(tmp_path):
    cfg = {**load_yaml(WRITE_CONFIG), "model": TINY_MODEL, "max_revisions": 0}
    small_heads = head_dims(cfg["experiments"]["exp1_views"]["small"])
    small_spec = tvit.state_spec(tvit.build_model(TINY_MODEL, heads=small_heads))
    scratch_code = "```python\ndef build_weights():\n    return {\n" + "".join(
        f"        {k!r}: np.zeros({list(s)}, dtype=np.float32),\n" for k, s in small_spec.items()
    ) + "    }\n```"
    edit_code = """```python
def edit_weights(W_small):
    W = {k: v.copy() for k, v in W_small.items()}
    W["heads.views.weight"] = np.vstack([W["heads.views.weight"], np.ones((1, 12), dtype=np.float32)])
    W["heads.views.bias"] = np.concatenate([W["heads.views.bias"], np.array([0.25], dtype=np.float32)])
    return W
```"""

    class OneShot:
        def __init__(self, reply):
            self.reply = reply
        def respond(self, system, messages):
            return Turn(text=self.reply, stop="end", message={"role": "assistant", "content": self.reply}, raw={"usage": {}})

    small_dir = run_from_scratch("exp1_views", "small", reader_name="fake", cfg=cfg,
                                 out_root=tmp_path, reader_obj=OneShot(scratch_code))
    edit_dir = run_edit("exp1_views", small_dir / "round0", reader_name="fake", cfg=cfg,
                        out_root=tmp_path, reader_obj=OneShot(edit_code))
    with np.load(edit_dir / "round0" / WEIGHTS_NPZ, allow_pickle=False) as z:
        assert z["heads.views.bias"].shape == (6,)
        assert np.isclose(z["heads.views.bias"][-1], 0.25)
