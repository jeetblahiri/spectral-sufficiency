"""Content/style factorization training (axis 04 §2.2; axis 03 warm-up curriculum).

Loss = VICReg(z_content view1 vs view2)            # reference/montage invariance + anti-collapse
     + lambda_style * CE(style_logits, montage)     # style code must carry the nuisance
     + lambda_adv   * CE(GRL(z_content) -> subject) # scrub subject identity from content

The GRL strength is ramped 0 -> lambda_adv over the first half of training (DANN schedule)
so the encoder stabilizes before the adversary bites. Everything is logged per step.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..models import build_model, vicreg_loss
from ..models.losses import _var_cov
from ..state.spectral import N_SLOW, compute_slow_features
from . import cache as C


def train(cfg: dict[str, Any], log=print) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    torch.manual_seed(cfg.get("seed", 0))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = C.load_cache(cfg["cache_dir"])
    tr = data["split"] == "train"
    idx_all = np.where(tr)[0]
    log(f"cache: {len(data['meta'])} windows, train={len(idx_all)}, "
        f"subjects={len(data['subj_vocab'])}, montages={list(data['mont_vocab'])}")

    X = torch.from_numpy(data["X"].astype(np.float32))   # [N,19,T]
    POS = torch.from_numpy(data["pos"].astype(np.float32))
    MASK = torch.from_numpy(data["mask"])
    SUBJ = torch.from_numpy(data["subj_idx"]).long()
    MONT = torch.from_numpy(data["mont_idx"]).long()

    model = build_model(cfg.get("arch", "conv"),
                        d=cfg.get("d", 128), n_src=cfg.get("n_src", 8),
                        d_content=cfg.get("d_content", 128), d_style=cfg.get("d_style", 64),
                        d_state=cfg.get("d_state", 16), n_slow=N_SLOW, fs=cfg.get("target_fs", 200.0),
                        condition_content=cfg.get("condition_content", True),
                        n_montage=len(data["mont_vocab"]), n_subject=len(data["subj_vocab"])).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=1e-4)
    steps = cfg["steps"]
    bs = cfg.get("batch_size", 256)
    lam_style, lam_adv = cfg.get("lambda_style", 0.5), cfg.get("lambda_adv", 0.3)
    lam_state, fs = cfg.get("lambda_state", 1.0), cfg.get("target_fs", 200.0)

    run_dir = Path(cfg["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2, default=str))
    logf = open(run_dir / "train_log.jsonl", "w")

    model.train()
    t0 = time.time()
    perm, ptr = np.random.permutation(idx_all), 0
    for step in range(steps):
        if ptr + bs > len(perm):
            perm, ptr = np.random.permutation(idx_all), 0
        bidx = perm[ptr:ptr + bs]; ptr += bs
        b = torch.from_numpy(bidx).long()
        x = X[b].to(dev); pos = POS[b].to(dev); mask = MASK[b].to(dev)
        subj = SUBJ[b].to(dev); mont = MONT[b].to(dev)

        x1, m1, x2, m2 = C.make_views(x, mask)
        grl = lam_adv * min(1.0, 2.0 * step / steps)  # ramp 0 -> lam_adv over first half

        out = model(x1, pos, m1, grl_lambda=1.0)             # style+subject+state heads on view1
        zc2, zs2 = model.encode_repr(x2, pos, m2)
        vic, parts = vicreg_loss(out["z_content"], zc2, sim_w=cfg.get("sim_w", 25.0),
                                 var_w=cfg.get("var_w", 25.0), cov_w=cfg.get("cov_w", 1.0))
        l_style = F.cross_entropy(out["style_logits"], mont)
        l_adv = F.cross_entropy(out["subject_logits"], subj)
        # state: anchor z_state to vigilance (slow-feature reconstruction) + anti-collapse
        # + reference invariance (vigilance is reference-invariant, so z_state must be too —
        #   otherwise FiLM conditioning re-injects the nuisance into z_content).
        slow_tgt = compute_slow_features(x1, fs=fs, mask=m1)
        l_state = F.mse_loss(out["state_recon"], slow_tgt)
        l_state_inv = F.mse_loss(out["z_state"], zs2)
        sv, sc = _var_cov(out["z_state"])
        l_state_vic = sv + 0.04 * sc
        # grl already folds in lambda_adv via the ramp (grl = lam_adv * progress).
        loss = (vic + lam_style * l_style + grl * l_adv
                + lam_state * (l_state + cfg.get("lambda_state_inv", 5.0) * l_state_inv
                               + 0.1 * l_state_vic))

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        for g in opt.param_groups:  # cosine lr
            g["lr"] = cfg.get("lr", 1e-3) * 0.5 * (1 + math.cos(math.pi * step / steps))

        if step % cfg.get("log_every", 25) == 0 or step == steps - 1:
            rec = {"step": step, "loss": float(loss), **parts,
                   "style_ce": float(l_style), "subj_ce": float(l_adv), "grl": round(grl, 4),
                   "state_mse": float(l_state), "state_inv": float(l_state_inv),
                   "subj_acc": float((out["subject_logits"].argmax(1) == subj).float().mean()),
                   "t": round(time.time() - t0, 1)}
            logf.write(json.dumps(rec) + "\n"); logf.flush()
            log(f"  step {step:5d}  loss={rec['loss']:.3f}  inv={rec['inv']:.3f} "
                f"var={rec['var']:.3f} cov={rec['cov']:.3f}  style_ce={rec['style_ce']:.3f} "
                f"subj_ce={rec['subj_ce']:.3f}(acc {rec['subj_acc']:.2f}) state_mse={rec['state_mse']:.3f} "
                f"grl={rec['grl']}")

    ckpt = run_dir / "model.pt"
    torch.save({"state_dict": model.state_dict(),
                "cfg": cfg, "mont_vocab": data["mont_vocab"]}, ckpt)
    logf.close()
    log(f"saved {ckpt}  ({time.time()-t0:.0f}s)")
    return {"ckpt": str(ckpt), "run_dir": str(run_dir)}
