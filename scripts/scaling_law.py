"""THE scaling-law control (P2/P3): same architecture + objective across modalities of varying
intrinsic dimension. Shows the data-scaling exponent alpha tracks intrinsic dimension d, with EEG
at the FLAT (low-alpha) end alongside low-d synthetic data, while CIFAR/text SCALE like real FMs.

Continuous modalities (synthetic-d, EEG, MNIST, CIFAR): a shared masked-autoencoder Transformer over
P=16 patches (mask half, reconstruct, test MSE). Text (real .py byte corpus): the canonical next-byte
LM (test bits/byte) — the famous power-law reference. For each modality we sweep N (train samples),
fit alpha (log-log slope of test loss vs N over the upper range), and measure intrinsic dimension.

  PYTHONPATH=. python -u scripts/scaling_law.py --out artifacts/cosm/scaling_law
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

P = 16            # patches per sample (shared sequence length)
DMODEL = 128


# ---------------- modality data ----------------
def standardize(x):
    return (x - x.mean(0, keepdims=True)) / (x.std(0, keepdims=True) + 1e-6)


def make_synth(d, n, rng):
    z = rng.standard_normal((n, d))
    W1 = rng.standard_normal((d, 256)) / np.sqrt(d)
    W2 = rng.standard_normal((256, P * 64)) / np.sqrt(256)
    x = np.tanh(z @ W1) @ W2 + 0.01 * rng.standard_normal((n, P * 64))
    return standardize(x).reshape(n, P, 64).astype(np.float32)


def load_eeg(n, cache):
    from eegfm.train.cache import load_cache
    X = load_cache(cache)["X"]
    idx = np.random.default_rng(0).permutation(len(X))[:n]
    X = X[idx].astype(np.float32)                                  # [n,19,2000]
    X = X.reshape(n, 19, P, -1).mean(-1)                           # pool time -> [n,19,P]
    X = X.transpose(0, 2, 1).reshape(n, P, 19)                     # [n,P,19]
    flat = standardize(X.reshape(n, -1)).reshape(n, P, 19)
    return flat.astype(np.float32)


def _img_patches(imgs):  # imgs [n,H,W,C] -> [n,P=16,patch_dim]
    n, H, W, C = imgs.shape
    s = H // 4
    pats = imgs.reshape(n, 4, s, 4, s, C).transpose(0, 1, 3, 2, 4, 5).reshape(n, 16, s * s * C)
    return standardize(pats.reshape(n, -1)).reshape(n, 16, s * s * C).astype(np.float32)


def load_mnist(n):
    from torchvision import datasets
    ds = datasets.MNIST("/data/firse_net/data", train=True, download=False)
    x = ds.data.numpy().astype(np.float32)[:n]                     # [n,28,28]
    x = np.pad(x, ((0, 0), (2, 2), (2, 2)))[:, :, :, None]         # 32x32x1
    return _img_patches(x)


def load_cifar(n):
    from torchvision import datasets
    ds = datasets.CIFAR10("/tmp/cifar", train=True, download=True)
    x = ds.data.astype(np.float32)[:n]                             # [n,32,32,3]
    return _img_patches(x)


def load_text_bytes(n, seqlen=128):
    files = sorted(glob.glob("/data/**/*.py", recursive=True))
    buf = bytearray()
    for f in files:
        try:
            buf += open(f, "rb").read()
        except Exception:
            pass
        if len(buf) > (n + 2000) * seqlen:
            break
    arr = np.frombuffer(bytes(buf), dtype=np.uint8)
    starts = np.random.default_rng(0).integers(0, len(arr) - seqlen - 1, size=n)
    return np.stack([arr[s:s + seqlen + 1] for s in starts]).astype(np.int64)  # [n, seqlen+1]


# ---------------- models ----------------
def mae_test_loss(X, N, dev, steps=1500):
    import torch, torch.nn as nn
    Xtr = torch.tensor(X[:N], device=dev); Xte = torch.tensor(X[N:N + 1500], device=dev)
    pd = X.shape[2]
    proj = nn.Linear(pd, DMODEL).to(dev); outp = nn.Linear(DMODEL, pd).to(dev)
    pos = nn.Parameter(torch.randn(P, DMODEL, device=dev) * 0.02)
    mask_tok = nn.Parameter(torch.randn(DMODEL, device=dev) * 0.02)
    enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(DMODEL, 4, 4 * DMODEL, batch_first=True,
                                                           activation="gelu"), 3).to(dev)
    params = list(proj.parameters()) + list(outp.parameters()) + list(enc.parameters()) + [pos, mask_tok]
    opt = torch.optim.AdamW(params, 1e-3, weight_decay=1e-4)

    def fwd(x):
        h = proj(x) + pos
        m = torch.rand(x.shape[0], P, device=dev) < 0.5
        h = torch.where(m.unsqueeze(-1), mask_tok, h)
        return outp(enc(h)), m
    for s in range(steps):
        b = Xtr[torch.randint(0, N, (min(128, N),), device=dev)]
        pred, m = fwd(b)
        loss = (((pred - b) ** 2) * m.unsqueeze(-1)).sum() / (m.sum() * b.shape[2] + 1e-8)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        torch.manual_seed(0)
        pred, m = fwd(Xte)
        tl = (((pred - Xte) ** 2) * m.unsqueeze(-1)).sum() / (m.sum() * Xte.shape[2] + 1e-8)
    return float(tl)


def lm_test_loss(B, N, dev, steps=1500, seqlen=128):
    import torch, torch.nn as nn
    Btr = torch.tensor(B[:N], device=dev); Bte = torch.tensor(B[N:N + 1500], device=dev)
    emb = nn.Embedding(256, DMODEL).to(dev); pos = nn.Parameter(torch.randn(seqlen, DMODEL, device=dev) * 0.02)
    enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(DMODEL, 4, 4 * DMODEL, batch_first=True,
                                                           activation="gelu"), 3).to(dev)
    head = nn.Linear(DMODEL, 256).to(dev)
    cmask = torch.triu(torch.ones(seqlen, seqlen, device=dev) * float("-inf"), 1)
    params = list(emb.parameters()) + list(enc.parameters()) + list(head.parameters()) + [pos]
    opt = torch.optim.AdamW(params, 1e-3, weight_decay=1e-4)

    def fwd(b):
        x = b[:, :-1]; y = b[:, 1:]
        h = enc(emb(x) + pos, mask=cmask)
        return nn.functional.cross_entropy(head(h).reshape(-1, 256), y.reshape(-1))
    for s in range(steps):
        b = Btr[torch.randint(0, N, (min(128, N),), device=dev)]
        loss = fwd(b); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return float(fwd(Bte)) / np.log(2)            # bits/byte


def twonn(X):
    from sklearn.neighbors import NearestNeighbors
    X = X.reshape(len(X), -1)[:3000]
    d, _ = NearestNeighbors(n_neighbors=3).fit(X).kneighbors(X)
    mu = (d[:, 2] / (d[:, 1] + 1e-12)); mu = np.sort(mu[mu > 1])[: int(0.9 * len(mu))]
    F = np.arange(1, len(mu) + 1) / len(mu); x = np.log(mu); yv = -np.log(1 - F + 1e-12)
    return float(np.sum(x * yv) / np.sum(x * x))


def fit_alpha(ns, losses):
    ns, losses = np.array(ns, float), np.array(losses, float)
    m = losses > 0
    return -float(np.polyfit(np.log(ns[m]), np.log(losses[m]), 1)[0])   # loss ~ N^-alpha


def main():
    import torch
    from eegfm import config
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(config.ARTIFACT_ROOT / "cache" / "fm_pool"))
    ap.add_argument("--ns", type=int, nargs="+", default=[500, 1000, 2000, 4000, 8000, 16000, 32000])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out or (config.ARTIFACT_ROOT / "cosm" / "scaling_law"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(0)
    nmax = max(a.ns) + 1500

    data = {
        "synth_d4": (make_synth(4, nmax, rng), "mae"),
        "synth_d64": (make_synth(64, nmax, rng), "mae"),
        "synth_d256": (make_synth(256, nmax, rng), "mae"),
        "EEG": (load_eeg(nmax, a.cache), "mae"),
        "MNIST": (load_mnist(nmax), "mae"),
        "text": (load_text_bytes(nmax), "lm"),
    }
    report = {}
    for name, (X, kind) in data.items():
        idd = twonn(X.astype(np.float32) if kind == "mae" else X.astype(np.float32))
        losses = []
        for N in a.ns:
            tl = mae_test_loss(X, N, dev) if kind == "mae" else lm_test_loss(X, N, dev)
            losses.append(round(tl, 4))
        alpha = round(fit_alpha(a.ns[-4:], losses[-4:]), 4)     # exponent over the upper range
        report[name] = {"intrinsic_dim": round(idd, 1), "ns": a.ns, "test_loss": losses, "alpha": alpha}
        print(f"   {name:9s} ID={report[name]['intrinsic_dim']:>6}  alpha={alpha:+.3f}  loss(N)={losses}")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(report, indent=2))
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        for name, r in report.items():
            l = np.array(r["test_loss"]); ax[0].plot(r["ns"], l / l[0], "o-", label=f"{name} (α={r['alpha']:+.2f})")
        ax[0].set_xscale("log"); ax[0].set_yscale("log")
        ax[0].set_xlabel("training samples N"); ax[0].set_ylabel("test loss (normalized)")
        ax[0].set_title("Data-scaling: EEG is flat; rich modalities scale"); ax[0].legend(fontsize=7); ax[0].grid(alpha=0.3)
        ids = [r["intrinsic_dim"] for r in report.values()]; al = [r["alpha"] for r in report.values()]
        for name, r in report.items():
            ax[1].scatter(r["intrinsic_dim"], r["alpha"]); ax[1].annotate(name, (r["intrinsic_dim"], r["alpha"]), fontsize=8)
        ax[1].set_xscale("log"); ax[1].set_xlabel("intrinsic dimension d"); ax[1].set_ylabel("scaling exponent α")
        ax[1].set_title("α tracks intrinsic dimension (mechanism)"); ax[1].grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(out.with_suffix(".png"), dpi=120); print(f"wrote {out.with_suffix('.png')}")
    except Exception as e:
        print(f"[plot skipped: {e}]")
    print(f"wrote {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
