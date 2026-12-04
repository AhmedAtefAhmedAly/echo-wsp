"""Read frame counts from .npz files without loading pixel data."""
import zipfile
from pathlib import Path

from numpy.lib import format as npformat


def npz_frame_count(path: str | Path, key: str = "frames") -> int:
    """Return shape[0] of `<key>.npy` inside an .npz archive by reading only its .npy header."""
    member = f"{key}.npy"
    with zipfile.ZipFile(path, "r") as zf:
        with zf.open(member) as fp:
            major, minor = npformat.read_magic(fp)
            if (major, minor) == (1, 0):
                shape, _, _ = npformat.read_array_header_1_0(fp)
            elif (major, minor) == (2, 0):
                shape, _, _ = npformat.read_array_header_2_0(fp)
            else:
                shape, _, _ = npformat._read_array_header(fp, version=(major, minor))
    return int(shape[0])
