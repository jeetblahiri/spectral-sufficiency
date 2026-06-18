"""Wrap a trained ContentStyleModel as a frozen :class:`FeatureExtractor`.

This is the bridge to the B1 harness: ``z_content`` becomes the embedding the probes and
diagnostics measure — so the FM is judged on the exact same protocol/bars as the
band-power floor. Input is standardized identically to training.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .features import FeatureExtractor
from ..train.cache import standardize
from ..windows import collate_windows


class FMExtractor(FeatureExtractor):
    name = "eegfm_b2"

    def __init__(self, ckpt_path: str, device: str | None = None, batch_size: int = 256,
                 repr_mode: str = "content_state"):
        import torch
        from ..models import build_model

        self.torch = torch
        self.repr_mode = repr_mode    # "content_state" | "content" | "state"
        self.name = "eegfm_b3" if repr_mode == "content_state" else f"eegfm_{repr_mode}"
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        cfg = ck["cfg"]
        self.model = build_model(
            cfg.get("arch", "conv"),
            d=cfg.get("d", 128), n_src=cfg.get("n_src", 8), d_content=cfg.get("d_content", 128),
            d_style=cfg.get("d_style", 64), d_state=cfg.get("d_state", 16), fs=cfg.get("target_fs", 200.0),
            condition_content=cfg.get("condition_content", True),
            n_montage=len(ck["mont_vocab"]), n_subject=cfg.get("_n_subject", 4096))
        # subject_head size depends on the training subject vocab and is unused at
        # inference (encode_repr) -> load shape-matching keys only.
        msd = self.model.state_dict()
        keep = {k: v for k, v in ck["state_dict"].items() if k in msd and v.shape == msd[k].shape}
        self.model.load_state_dict(keep, strict=False)
        self.model.to(self.device).eval()
        self.bs = batch_size

    def extract_batch(self, windows: list[dict[str, Any]]) -> np.ndarray:
        torch = self.torch
        out = []
        for i in range(0, len(windows), self.bs):
            cb = collate_windows(windows[i:i + self.bs])
            x = standardize(cb["x"].to(self.device), cb["mask"].to(self.device))
            pos, mask = cb["pos"].to(self.device), cb["mask"].to(self.device)
            with torch.no_grad():
                zc, zs = self.model.encode_repr(x, pos, mask)
            if self.repr_mode == "content":
                z = zc
            elif self.repr_mode == "state":
                z = zs
            else:
                z = torch.cat([zc, zs], dim=-1)
            out.append(z.float().cpu().numpy())
        return np.concatenate(out, axis=0).astype(np.float32)
