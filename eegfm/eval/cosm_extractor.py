"""Wrap a trained COSM as a frozen FeatureExtractor for the B1 harness.

Representation = [μ, ω, logσ, source-logpower] in source space. ``ref_kind`` lets the
invariance test feed a re-referenced signal AND tell COSM the operator (L_eff = R·L) — the
structural-invariance path the transformer FM lacks.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .features import FeatureExtractor
from ..cosm.leadfield import reference_operator
from ..windows import collate_windows
from .. import montage as M


class CosmExtractor(FeatureExtractor):
    name = "cosm"

    def __init__(self, ckpt_path: str | None = None, device: str | None = None,
                 batch_size: int = 128, model=None):
        import torch
        from ..cosm.model import make_model

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if model is not None:                       # wrap an in-memory model (for scaling sweeps)
            self.model = model.to(self.device)
        else:
            ck = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            self.model = make_model(ck["model_kw"]).to(self.device)
            self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self.bs = batch_size

    def extract_batch(self, windows: list[dict[str, Any]], ref_kind: str = "none",
                      drop_coh: bool = False) -> np.ndarray:
        torch = self.torch
        out = []
        for i in range(0, len(windows), self.bs):
            chunk = windows[i:i + self.bs]
            cb = collate_windows(chunk)
            x = cb["x"].to(self.device)
            x = x / (x.std(dim=(1, 2), keepdim=True) + 1e-6)            # global-scalar normalize
            pos = cb["pos"].to(self.device)
            ref_op = None
            if ref_kind != "none":
                C = x.shape[1]
                names = chunk[0]["ch_names"]
                idx = names.index("Cz") if "Cz" in names else 0
                R = reference_operator(C, "car" if ref_kind == "car" else "monopolar", idx)
                R = torch.from_numpy(R).to(self.device)
                x = (R @ x)                                            # re-reference the signal
                ref_op = R.unsqueeze(0).expand(x.shape[0], -1, -1)     # ...and tell COSM
            rep = self.model.encode(x, pos, ref_op)
            if drop_coh and hasattr(self.model, "K_src"):
                rep = rep[:, :4 * self.model.K_src * self.model.n_bands]  # power-only (drop coherence)
            out.append(rep.float().cpu().numpy())
        return np.concatenate(out, axis=0).astype(np.float32)
