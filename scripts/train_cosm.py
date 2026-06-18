"""Train COSM by cross-spectral matching on referential windows (self-supervised).

  PYTHONPATH=. python -u scripts/train_cosm.py --cache artifacts/cache/b2_pool \
      --run artifacts/cosm/run1 --steps 3000
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from eegfm.cosm.model import make_model
from eegfm.cosm.spectral import spectral_loss
from eegfm.train.cache import load_cache


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--bank", action="store_true", help="oscillator BANK per source (COSM v2)")
    ap.add_argument("--coupling", action="store_true", help="band-block cross-source coupling (COSM v3)")
    ap.add_argument("--unified", action="store_true", help="UniCOSM: bank + per-window state modulation")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    d = load_cache(a.cache)
    ref = (d["mask"].sum(1) == 19) & (d["split"] == "train")          # referential train windows
    idx = np.where(ref)[0]
    X = torch.from_numpy(d["X"][idx].astype(np.float32))              # [N,19,T]
    POS = torch.from_numpy(d["pos"][idx].astype(np.float32))
    print(f"COSM train on {len(idx)} referential windows (of {len(d['meta'])})  bank={a.bank}")

    if a.unified:
        model_kw = dict(kind="uni", K_src=19, n_bands=6, d_state=6, f_lo=1.0, f_hi=45.0,
                        n_freq=40, fs=200.0, identity_lead=False)
    elif a.bank:
        model_kw = dict(kind="bank", K_src=19, n_bands=6, f_lo=1.0, f_hi=45.0, n_freq=40, fs=200.0,
                        use_coupling=a.coupling)
    else:
        model_kw = dict(kind="single", K=19, f_lo=1.0, f_hi=45.0, n_freq=45, fs=200.0, use_coupling=True)
    model = make_model(model_kw).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-5)
    run = Path(a.run); run.mkdir(parents=True, exist_ok=True)
    logf = open(run / "train_log.jsonl", "w")

    model.train()
    t0 = time.time()
    perm, ptr = np.random.permutation(idx.size), 0
    for step in range(a.steps):
        if ptr + a.batch_size > perm.size:
            perm, ptr = np.random.permutation(idx.size), 0
        b = perm[ptr:ptr + a.batch_size]; ptr += a.batch_size
        y = X[b].to(dev); pos = POS[b].to(dev)
        y = y / (y.std(dim=(1, 2), keepdim=True) + 1e-6)
        S_model, S_emp = model(y, pos)
        loss, parts = spectral_loss(S_model, S_emp)
        if hasattr(model, "aux_loss"):                     # UniCOSM: train the state bottleneck
            loss = loss + 0.5 * model.aux_loss(y, pos)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or step == a.steps - 1:
            rec = {"step": step, "loss": float(loss), **parts, "t": round(time.time() - t0, 1)}
            logf.write(json.dumps(rec) + "\n"); logf.flush()
            print(f"  step {step:5d}  loss={rec['loss']:.4f}  logpow={rec['logpow']:.4f} "
                  f"coh={rec['coh']:.4f}  ({rec['t']}s)")
    torch.save({"state_dict": model.state_dict(), "model_kw": model_kw}, run / "model.pt")
    logf.close()
    print(f"saved {run/'model.pt'}")


if __name__ == "__main__":
    main()
