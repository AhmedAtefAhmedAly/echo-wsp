"""Tests for wsp.evalsets.frames."""
import numpy as np

from wsp.evalsets.frames import npz_frame_count


def test_npz_frame_count_compressed_and_plain(tmp_path):
    arr = np.zeros((37, 4, 4, 3), dtype=np.uint8)
    plain = tmp_path / "plain.frames.npz"
    comp = tmp_path / "comp.frames.npz"
    np.savez(plain, frames=arr)
    np.savez_compressed(comp, frames=arr)
    assert npz_frame_count(plain) == 37
    assert npz_frame_count(comp) == 37
