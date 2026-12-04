"""Clip loading for every eval source (.frames.npz, .nii/.nii.gz, .avi/.mp4) -> (T, S, S) float32 in [0, 1].

All sources go through the same steps, described in PREPROCESSING (inference records it next to its predictions):
  1. Decode at native resolution. Videos are decoded by one decoder only (ffmpeg, RGB), never resized by it.
  2. Grayscale = mean of the RGB channels (npz and video alike); NIfTI is already single-channel.
  3. Intensity: uint8 sources / 255; other NIfTI data / 255 if its max <= 255, else / its max; clipped to [0, 1].
  4. Sample t_frames uniformly over the whole clip.
  5. Resize keeping the aspect ratio (longest side -> S, torch bilinear with antialiasing), then pad the short side
     with zeros, centred, to an S x S square. Zero matches the black background outside the ultrasound sector.
"""
import gzip
import re
import shutil
import struct
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PREPROCESSING = {
    "version": 2,
    "decode": "npz frames array; NIfTI-1 volume; video via ffmpeg to RGB24 at native resolution (no ffmpeg scaling)",
    "grayscale": "mean of RGB channels",
    "intensity": "uint8 / 255; NIfTI / 255 if max <= 255 else / max; clip to [0, 1]",
    "frames": "t_frames sampled uniformly over the clip (linspace, rounded indices)",
    "resize": "aspect-preserving: longest side -> img_size, torch bilinear, antialias=True, align_corners=False",
    "pad": "zeros, centred, to img_size x img_size",
}

VIDEO_EXTS = {".avi", ".mp4", ".mov", ".mkv"}
_PPM_HEADER = re.compile(rb"P6\s+(\d+)\s+(\d+)\s+(\d+)\s")


def read_nifti_frames(path: Path) -> np.ndarray:
    """Read a 3D NIfTI-1 (.nii or .nii.gz) half-sequence as (T, H, W) float32 (row 0 = top of sector)."""
    try:
        import nibabel as nib
        vol = np.asarray(nib.load(str(path)).get_fdata(), dtype=np.float32)
        return np.transpose(vol, (2, 1, 0)) if vol.ndim == 3 else vol
    except ImportError:
        pass
    raw = gzip.open(path, "rb").read() if path.suffix == ".gz" else path.read_bytes()
    dims = struct.unpack("<8h", raw[40:56])
    ndim = dims[0]
    shape = dims[1 : 1 + ndim]
    datatype = struct.unpack("<h", raw[70:72])[0]
    vox_offset = int(struct.unpack("<f", raw[108:112])[0])
    dtype_map = {2: np.uint8, 4: np.int16, 8: np.int32, 16: np.float32, 64: np.float64, 512: np.uint16}
    if datatype not in dtype_map:
        raise ValueError(f"unsupported NIfTI datatype {datatype} in {path}")
    arr = np.frombuffer(raw, dtype=dtype_map[datatype], offset=vox_offset)
    vol = arr[: int(np.prod(shape))].reshape(shape, order="F").astype(np.float32)
    return np.transpose(vol, (2, 1, 0)) if vol.ndim == 3 else vol


@lru_cache(maxsize=1)
def ffmpeg_exe() -> str:
    """The ffmpeg binary bundled with the imageio-ffmpeg package (a project dependency), so the login node and the
    GPU nodes (which have no system ffmpeg) decode with the identical binary. A system ffmpeg is only a fallback."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        pass
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("no ffmpeg: `pip install imageio-ffmpeg` in this env")
    return exe


@lru_cache(maxsize=1)
def ffmpeg_version() -> str:
    out = subprocess.run([ffmpeg_exe(), "-version"], check=True, capture_output=True, text=True).stdout
    return out.splitlines()[0] if out else "unknown"


def read_video_frames(path: Path) -> np.ndarray:
    """Decode a video to (T, H, W) float32 grayscale in [0, 255] at its native resolution."""
    cmd = [ffmpeg_exe(), "-v", "error", "-i", str(path), "-f", "image2pipe", "-vcodec", "ppm", "-pix_fmt", "rgb24",
           "pipe:1"]
    data = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout
    m = _PPM_HEADER.match(data)
    if not m:
        raise ValueError(f"ffmpeg decoded 0 frames from {path}")
    w, h = int(m.group(1)), int(m.group(2))
    head = m.end()
    step = head + w * h * 3
    n = len(data) // step
    frames = np.empty((n, h, w), dtype=np.float32)
    for i in range(n):
        start = i * step
        if data[start : start + head] != data[:head]:
            raise ValueError(f"{path}: frame {i} changes size mid-stream")
        rgb = np.frombuffer(data, dtype=np.uint8, count=w * h * 3, offset=start + head)
        frames[i] = rgb.reshape(h, w, 3).mean(axis=-1)
    return frames


def _read_frames(p: Path) -> np.ndarray:
    """(T, H, W) float32 in [0, 1] at native resolution (steps 1-3)."""
    if p.suffix == ".npz":
        with np.load(p, allow_pickle=False) as data:
            frames = data["frames" if "frames" in data else data.files[0]]
        frames = frames.astype(np.float32)
        frames = frames.mean(axis=-1) if frames.ndim == 4 else frames
        frames = frames / 255.0
    elif p.name.endswith(".nii.gz") or p.suffix == ".nii":
        frames = read_nifti_frames(p)
        fmax = float(frames.max())
        frames = frames / (255.0 if fmax <= 255.0 else fmax)
    elif p.suffix.lower() in VIDEO_EXTS:
        frames = read_video_frames(p) / 255.0
    else:
        raise ValueError(f"unsupported clip format: {p}")
    if frames.ndim != 3 or frames.shape[0] == 0:
        raise ValueError(f"expected (T, H, W) frames from {p}, got {frames.shape}")
    return np.clip(frames, 0.0, 1.0)


def letterbox(frames: np.ndarray, size: int) -> np.ndarray:
    """(T, H, W) -> (T, size, size): longest side to `size` keeping the aspect ratio, zero-padded, centred (step 5)."""
    _, h, w = frames.shape
    scale = size / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    t = torch.from_numpy(np.ascontiguousarray(frames, dtype=np.float32))[:, None]
    if (nh, nw) != (h, w):
        t = F.interpolate(t, size=(nh, nw), mode="bilinear", align_corners=False, antialias=True)
    top, left = (size - nh) // 2, (size - nw) // 2
    out = torch.zeros((t.shape[0], 1, size, size), dtype=torch.float32)
    out[:, :, top : top + nh, left : left + nw] = t
    return out[:, 0].numpy()


def load_clip(path: str | Path, t_frames: int = 16, img_size: int = 224) -> np.ndarray:
    """Load any eval clip as (t_frames, img_size, img_size) float32 in [0, 1]; see the module docstring."""
    frames = _read_frames(Path(path))
    idx = np.linspace(0, frames.shape[0] - 1, num=t_frames).round().astype(int)
    return np.clip(letterbox(frames[idx], img_size), 0.0, 1.0)
