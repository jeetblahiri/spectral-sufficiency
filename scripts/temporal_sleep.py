"""Temporal latent modeling for sleep staging — the test of whether state-conditional
*dynamics* (not static windows) let the FM beat the band-power floor.

SSL-pretrain a bidirectional Transformer by masked-latent prediction over sequences of
frozen run5 embeddings (train split only, no labels). Then freeze it and compare, on
identical test-split epochs, three frozen linear probes:
  (a) band-power per-epoch        (the floor)
  (b) run5 per-epoch (no context) (the static FM)
  (c) temporal h_t (with context) (the dynamic FM)

  PYTHONPATH=. python -u scripts/temporal_sleep.py --seq artifacts/seq/sleep --steps 3000
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from eegfm import config
from eegfm.eval import linear_probe
from eegfm.temporal import TemporalTransformer


def load_seqs(seq_dir):
    seq_dir = Path(seq_dir)
    meta = [json.loads(l) for l in open(seq_dir / "meta.jsonl") if l.strip()]
    out = []
    for m in meta:
        z = np.load(seq_dir / f"{m['idx']:04d}.npz")
        out.append({**m, "emb_fm": z["emb_fm"], "emb_bp": z["emb_bp"], "labels": z["labels"]})
    return out


def train_ssl(seqs, d_in, steps, dev, log, key="emb_fm", mask_p=0.3, bs=16, max_len=256):
    import torch

    tr = [s for s in seqs if s["split"] == "train"]
    model = TemporalTransformer(d_in=d_in, max_len=max_len).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    t0 = time.time()
    for step in range(steps):
        batch = [tr[i] for i in np.random.randint(0, len(tr), size=min(bs, len(tr)))]
        L = min(max_len, max(b[key].shape[0] for b in batch))
        x = torch.zeros(len(batch), L, d_in); pad = torch.ones(len(batch), L, dtype=torch.bool)
        for i, b in enumerate(batch):
            n = min(L, b[key].shape[0])
            x[i, :n] = torch.from_numpy(b[key][:n]); pad[i, :n] = False
        x = x.to(dev); pad = pad.to(dev)
        mpos = (torch.rand(len(batch), L, device=dev) < mask_p) & (~pad)
        if mpos.sum() == 0:
            continue
        pred = model(x, pad, mpos)
        loss = ((pred - x)[mpos]).pow(2).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step % 250 == 0 or step == steps - 1:
            log(f"  ssl step {step:4d}  mlm_mse={loss.item():.4f}  ({time.time()-t0:.0f}s)")
    return model


def contextualize_all(model, seqs, dev, key="emb_fm"):
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for s in seqs:
            x = torch.from_numpy(s[key]).unsqueeze(0).to(dev)
            pad = torch.zeros(1, x.shape[1], dtype=torch.bool, device=dev)
            h = model.contextualize(x, pad).squeeze(0).cpu().numpy()
            out.append(h)
    return out


def _ctx_concat(feats, w=3):
    """Per-epoch feature concatenated with the mean of its +/- w neighbors (simple context)."""
    N = feats.shape[0]
    cs = np.concatenate([np.zeros((1, feats.shape[1])), np.cumsum(feats, axis=0)], axis=0)
    out = np.zeros_like(feats)
    for t in range(N):
        lo, hi = max(0, t - w), min(N, t + w + 1)
        out[t] = (cs[hi] - cs[lo]) / (hi - lo)
    return np.concatenate([feats, out], axis=1)


def stack(seqs, key, htx=None, ctx_w=0):
    """Concatenate epochs across recs into (X, y, split), dropping unscored (label<0)."""
    X, y, sp = [], [], []
    for i, s in enumerate(seqs):
        feats = htx[i] if htx is not None else s[key]
        if ctx_w:
            feats = _ctx_concat(feats, ctx_w)
        lab = s["labels"]
        keep = lab >= 0
        X.append(feats[keep]); y.append(lab[keep]); sp += [s["split"]] * int(keep.sum())
    return np.concatenate(X), np.concatenate(y), np.array(sp)


def probe(X, y, sp, classes):
    tr, te = sp == "train", sp == "test"
    return linear_probe.evaluate(X[tr], y[tr], X[te], y[te], "classification", classes)


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default=str(config.ARTIFACT_ROOT / "seq" / "sleep"))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--out", default=str(config.ARTIFACT_ROOT / "seq" / "temporal_sleep.json"))
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    seqs = load_seqs(args.seq)
    d_in = seqs[0]["emb_fm"].shape[1]
    n_tr = sum(s["split"] == "train" for s in seqs)
    print(f"loaded {len(seqs)} sequences (train={n_tr}); emb_fm dim={d_in}")

    print("[temporal SSL on run5 embeddings]")
    model_fm = train_ssl(seqs, d_in, args.steps, dev, print, key="emb_fm")
    htx_fm = contextualize_all(model_fm, seqs, dev, key="emb_fm")
    d_bp = seqs[0]["emb_bp"].shape[1]
    print("[temporal SSL on band-power embeddings]")
    model_bp = train_ssl(seqs, d_bp, args.steps, dev, print, key="emb_bp")
    htx_bp = contextualize_all(model_bp, seqs, dev, key="emb_bp")

    classes = sorted(int(c) for c in np.unique(np.concatenate([s["labels"] for s in seqs])) if c >= 0)
    results = {}
    specs = [("bandpower(epoch)", "emb_bp", None, 0),
             ("bandpower+ctx(±3)", "emb_bp", None, 3),
             ("run5(epoch,no-ctx)", "emb_fm", None, 0),
             ("run5+ctx(±3)", "emb_fm", None, 3),
             ("temporal-run5(h_t,ssl)", "emb_fm", htx_fm, 0),
             ("temporal-bandpower(h_t,ssl)", "emb_bp", htx_bp, 0)]
    for name, key, h, cw in specs:
        X, y, sp = stack(seqs, key, htx=h, ctx_w=cw)
        m = probe(X, y, sp, classes)
        results[name] = {"kappa": round(m["kappa"], 3), "balanced_acc": round(m["balanced_acc"], 3),
                         "n_train": m["n_train"], "n_test": m["n_test"]}
        print(f"  {name:24s} kappa={results[name]['kappa']}  bal_acc={results[name]['balanced_acc']}")

    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
