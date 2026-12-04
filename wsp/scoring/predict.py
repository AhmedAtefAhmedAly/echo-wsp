"""Running written networks over an eval manifest: one decode loop for every evaluator.

`clip_batches` decodes the clips once (a thread pool around wsp.media.load_clip) and yields GPU batches, so several
networks and heads can share one decode. `prediction_rows` turns one head's outputs into the rows score_run reads,
and `write_preds` saves them with the preprocessing record."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from wsp import runs
from wsp.evalsets.manifest import read_manifest
from wsp.jsonio import write_json
from wsp.media import PREPROCESSING, VIDEO_EXTS, ffmpeg_version, load_clip

DECODE_WORKERS = 8


def device() -> torch.device:
    if torch.version.hip is not None:
        # MIOpen lockfiles with ':' fail on some network filesystems; native rocBLAS/im2col PyTorch convolutions run cleanly on MI210.
        torch.backends.cudnn.enabled = False
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def clip_batches(df: pd.DataFrame, t_frames: int, img_size: int, batch_size: int, dev=None, log: str | None = None,
                 log_every: int = 20):
    """Yield (rows of df, (B, T, S, S) float tensor on `dev`) in manifest order. `log` labels progress lines."""
    with ThreadPoolExecutor(max_workers=DECODE_WORKERS) as pool:
        for start in range(0, len(df), batch_size):
            batch = df.iloc[start : start + batch_size]
            clips = list(pool.map(lambda p: load_clip(p, t_frames=t_frames, img_size=img_size), batch["path"]))
            x = torch.from_numpy(np.stack(clips, axis=0))
            yield batch, (x.to(dev) if dev is not None else x)
            if log and (start // batch_size) % log_every == 0:
                print(f"  [{log}] {min(start + batch_size, len(df))}/{len(df)}", flush=True)


def prediction_rows(clip_ids, logits: torch.Tensor, classes: list[str], regression: bool = False) -> list[dict]:
    """score_run rows for one head: argmax class plus prob_<class> columns, or the value of a regression head."""
    out = logits.float().cpu()
    if regression:
        return [{"clip_id": cid, "pred": f"{float(v):.4f}"} for cid, v in zip(clip_ids, out[:, 0].numpy())]
    probs = F.softmax(out, dim=-1).numpy()
    return [{"clip_id": cid, "pred": classes[int(np.argmax(pr))],
             **{f"prob_{c}": f"{float(v):.6f}" for c, v in zip(classes, pr)}}
            for cid, pr in zip(clip_ids, probs)]


def write_preds(rows: list[dict], pred_csv: Path, df: pd.DataFrame, t_frames: int, img_size: int) -> Path:
    """The predictions CSV plus a sidecar .json recording how the clips were decoded."""
    pred_csv = Path(pred_csv)
    pd.DataFrame(rows).to_csv(pred_csv, index=False, lineterminator="\n")
    has_video = df["path"].str.lower().str.endswith(tuple(VIDEO_EXTS)).any()
    write_json(pred_csv.with_suffix(".json"), {
        "preprocessing": PREPROCESSING, "t_frames": t_frames, "img_size": img_size,
        "ffmpeg": ffmpeg_version() if has_video else None,
    })
    return pred_csv


def predict_run(round_dir: Path, set_name: str, head: str | None = None, subset: str | None = None,
                batch_size: int = 32, tag_suffix: str = "") -> Path:
    """Run one written network (any family) on an eval set; write preds_<set>_<head>[_sub<subset>]<suffix>.csv
    into its round folder. Classes, regression and input size come from its meta.json."""
    round_dir = Path(round_dir)
    meta = runs.read_meta(round_dir)
    head = head or next(iter(meta["heads"]))
    classes = list(meta["heads"][head])
    regression = bool(meta.get("regression", False))
    t_frames, img_size = meta["model_cfg"]["t_frames"], meta["model_cfg"]["img_size"]
    dev = device()
    model = runs.load_net(round_dir).to(dev).eval()

    df, _ = read_manifest(set_name)
    if subset is not None:
        df = df[df["subset"] == subset].reset_index(drop=True)
    rows = []
    with torch.no_grad():
        for batch, x in clip_batches(df, t_frames, img_size, batch_size, dev, log=set_name):
            rows += prediction_rows(batch["clip_id"], runs.head_logits(model, x, head), classes, regression)
    tag = f"{set_name}_{head}{'_sub' + subset if subset else ''}{tag_suffix}"
    return write_preds(rows, round_dir / f"preds_{tag}.csv", df, t_frames, img_size)
