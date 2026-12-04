"""The only module that knows Weight Lab's code: clean weights, faults and scores for EchoAlign and EchoPrime.

Runs in Weight Lab's env (configs/repair.yaml job.weightlab: icardio3, ROCm torch) and imports Weight Lab read-only,
the way its own round servers do (weight_lab/<model>/server.py), on one GPU: the cache shards are encoded one after
another instead of one per GPU. Weight Lab files are never written.

Each lab exposes the same four things:
    weights()           {name: float32 array}: the clean weights a reader sees (the vision encoder's parameters,
                        under the names Weight Lab's ops select on)
    fault(ops)          the same dict after Weight Lab's own op code applied `ops` to the clean weights
    architecture()      str() of the vision encoder module
    score(W)            {"metrics": {...}, "extra": {...}}: W put into the clean model, scored on Weight Lab's TEST
                        linear-probe tasks (EF ridge RMSE, AS logistic AUROC)
"""
import os
import sys
from pathlib import Path

import numpy as np

from wsp.paths import JOB_TMP

SHARDS = 4                 # Weight Lab's cache shards (one per GPU there; looped here)
BATCH = 16


def _env():
    """Weight Lab's launcher settings (weight_lab/*/env.sh), never under /tmp."""
    cache = JOB_TMP / "miopen"
    cache.mkdir(parents=True, exist_ok=True)
    for k, v in {"MIOPEN_USER_DB_PATH": str(cache), "MIOPEN_CUSTOM_CACHE_DIR": str(cache),
                 "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1"}.items():
        os.environ.setdefault(k, v)


def _path(*dirs):
    for d in reversed(dirs):
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))


def _numpy(params) -> dict:
    return {k: p.detach().float().cpu().numpy().copy() for k, p in params.items()}


class EchoAlignLab:
    """EchoAlign (TimeSformer ViT-B): v1 lab code, `edits.apply` ops on {"enc." + parameter name}."""

    def __init__(self, root: Path):
        _env()
        _path(root / "weight_lab" / "echoalign")             # v1 lab dir only; lab_common puts the repo first
        import torch
        import lab_common as lc
        import edits
        self.torch, self.lc, self.edits = torch, lc, edits
        sd = torch.load(lc.WEIGHTS, map_location="cpu", weights_only=True)["state_dict"]
        from echoalign.encoder import load_clip_encoder
        from echoalign.pooling import load_study_pooling
        self.sd = sd
        self.enc = load_clip_encoder(sd, "cpu")
        self.pool = load_study_pooling(sd, "cpu")
        self.params = {"enc." + n: p for n, p in self.enc.named_parameters()}

    def weights(self) -> dict:
        return _numpy(self.params)

    def fault(self, ops: list) -> dict:
        orig = {n: p.detach().clone() for n, p in self.params.items()}
        with self.torch.no_grad():
            self.edits.apply(self.params, ops)
        W = self.weights()
        self.edits.restore(self.params, orig, list(self.params))
        return W

    def architecture(self) -> str:
        return str(self.enc)

    def _put(self, W: dict):
        with self.torch.no_grad():
            for k, v in W.items():
                self.params[k].copy_(self.torch.from_numpy(v))

    def score(self, W: dict) -> dict:
        import pandas as pd
        torch, lc = self.torch, self.lc
        from server import set_attention
        from echoalign.device import check_miopen
        from echoalign.encoder import encode_clips
        from echoalign.pooling import pool_studies
        dev = torch.device("cuda:0")
        check_miopen()
        torch.backends.cudnn.enabled = False                 # as in every recorded Weight Lab run
        set_attention(True)                                   # fused attention, as in the recorded baselines
        self._put(W)
        enc, pool = self.enc.to(dev).eval(), self.pool.to(dev).eval()
        study = {}
        for task in ("ef", "as"):
            ids_all, vec_all = [], []
            for k in range(SHARDS):
                npy, csv = lc.shard_files(task, k)
                idx = pd.read_csv(csv, dtype={"study_id": str, "clip_id": str})
                arr = np.load(npy, mmap_mode="r")
                ok = np.flatnonzero(idx.ok.to_numpy())
                sid = idx.study_id.to_numpy()[ok]
                gs, cs = [], []
                for i in range(0, len(ok), BATCH):
                    x = torch.from_numpy(np.ascontiguousarray(arr[ok[i:i + BATCH]])).to(dev).float()
                    g, c = encode_clips(enc, x.div_(255).sub_(0.5).div_(0.5))
                    gs.append(g)
                    cs.append(c)
                uniq, grp = np.unique(sid, return_inverse=True)
                with torch.inference_mode():
                    v = pool_studies(pool, np.concatenate(gs), np.concatenate(cs), group_index=grp.tolist())
                ids_all.append(uniq)
                vec_all.append(np.asarray(v, np.float32))
            study[task] = (np.concatenate(ids_all), np.concatenate(vec_all))
        out, info = lc.score(study, lc.task_tables(), lc.load_pca(), None, which=("ef", "as"))
        return {"metrics": {k: float(v) for k, v in out.items()}, "extra": info}


class EchoPrimeLab:
    """EchoPrime (MViTv2-S): v1 lab code, `ext.Editor` ops on the encoder's state-dict names."""

    def __init__(self, root: Path):
        _env()
        _path(root, root / "weight_lab" / "echoprime")
        import torch
        import ext
        self.torch, self.ext = torch, ext
        self.ckpt = root / "models" / "EchoPrime" / "model_data" / "weights" / "echo_prime_encoder.pt"
        self.enc = self._clean()

    def _clean(self):
        enc = self.ext.build_encoder()
        enc.load_state_dict(self.torch.load(self.ckpt, map_location="cpu"))
        return enc

    def weights(self, enc=None) -> dict:
        sd = (enc or self.enc).state_dict()
        return _numpy({k: v for k, v in sd.items() if v.is_floating_point()})

    def fault(self, ops: list) -> dict:
        enc = self._clean()
        with self.torch.no_grad():
            self.ext.Editor(enc, "cpu", "encoder").apply(ops)
        return self.weights(enc)

    def architecture(self) -> str:
        return str(self.enc)

    def score(self, W: dict) -> dict:
        import pandas as pd
        torch = self.torch
        from server import CACHE, MEAN, NS, STD, Prober
        assert NS == SHARDS
        dev = torch.device("cuda:0")
        index = pd.read_csv(CACHE / "index.csv", dtype={"study_id": str, "clip_id": str})
        prober = Prober(index)
        base_all = np.concatenate([np.load(CACHE / f"base_feats_s{r}.npy") for r in range(NS)])
        prober.evaluate(base_all, ["ef", "as"], fit_fixed=True)    # once, on the clean features: baseline C, alpha
        enc = self._clean()
        enc.load_state_dict({k: torch.from_numpy(v) for k, v in W.items()}, strict=False)
        enc.to(dev).eval()
        mean = torch.tensor(MEAN, device=dev).reshape(1, 3, 1, 1, 1)
        std = torch.tensor(STD, device=dev).reshape(1, 3, 1, 1, 1)
        feats = []
        for r in range(NS):
            sub = index[(index.shard == r) & (index.status == "ok")].sort_values("row")
            mm = np.load(CACHE / f"clips_s{r}.npy", mmap_mode="r")
            rows, nv = sub.row.to_numpy(), torch.as_tensor(sub.nvalid.to_numpy(), device=dev)
            with torch.inference_mode():
                for j in range(0, len(rows), BATCH):
                    x = torch.from_numpy(np.ascontiguousarray(mm[rows[j:j + BATCH]])).to(dev).float()
                    x = (x.permute(0, 4, 1, 2, 3) - mean) / std
                    keep = torch.arange(16, device=dev)[None] < nv[j:j + BATCH, None]
                    feats.append(enc(x * keep[:, None, :, None, None]).float().cpu())   # padded frames zeroed
        feats_all = torch.cat(feats).numpy()
        metrics, extra, _ = prober.evaluate(feats_all, ["ef", "as"])
        return {"metrics": {k: float(v) for k, v in metrics.items()},
                "extra": {k: (float(v) if np.isscalar(v) else str(v)) for k, v in extra.items()}}


LABS = {"echoalign": EchoAlignLab, "echoprime": EchoPrimeLab}


def lab(model: str, cfg: dict):
    return LABS[model](Path(cfg["weightlab"]["root"]))
