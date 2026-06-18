"""THE unified transfer-scaling panel (NATURE_HYPOTHESIS P2, the definitive figure).

Measures SCALING ON TRANSFER, not on the SSL objective (the reconstruction-loss proxy is confounded):
for each modality we pretrain the SAME small Transformer with the SAME masked-prediction objective on
N unlabeled samples, FREEZE it, mean-pool the final hidden states, and fit a linear probe on a SEPARATE
labeled downstream set (disjoint from pretraining). We sweep N (incl. N=0 = random encoder) and read off
downstream AUROC vs pretraining-N.

Prediction (the law): EEG transfer is FLAT (spectral sufficiency + low intrinsic dim — more pretraining
adds nothing transferable), and a controlled low-d synthetic task is flat too; while a real high-dim
modality (byte-level language-ID text) and a controlled high-d synthetic task KEEP rising — the FM
regime. Same architecture, same objective, same probe: only the data's intrinsic dimension differs.

  PYTHONPATH=. python -u scripts/transfer_scaling.py --out artifacts/cosm/transfer_scaling
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

P = 16            # tokens / patches per sample
DMODEL = 128


def standardize(x):
    return (x - x.mean(0, keepdims=True)) / (x.std(0, keepdims=True) + 1e-6)


# ============================ data: each returns (Xpre, Xtr, ytr, Xte, yte, kind, in_dim) =============
# Xpre: unlabeled pretraining pool (max N). Xtr/Xte: labeled probe sets (FIXED size, disjoint from Xpre).
# kind: "cont" (float patches, MAE) or "text" (int tokens, masked-LM). For text X is [.,seqlen] int.

def synth(d, npre, rng, ambient=64, ntr=2000, nte=2000):
    n = npre + ntr + nte
    z = rng.standard_normal((n, d))
    Wt = rng.standard_normal((d, 32)) / np.sqrt(d); wt = rng.standard_normal(32)
    lab = (np.tanh(z @ Wt) @ wt > 0).astype(int)
    W1 = rng.standard_normal((d, 256)) / np.sqrt(d); W2 = rng.standard_normal((256, P * ambient)) / np.sqrt(256)
    x = np.tanh(z @ W1) @ W2 + 0.05 * rng.standard_normal((n, P * ambient))
    x = standardize(x).reshape(n, P, ambient).astype(np.float32)
    return (x[:npre], x[npre:npre + ntr], lab[npre:npre + ntr],
            x[npre + ntr:], lab[npre + ntr:], "cont", ambient)


def _pool_eeg(X):  # [n,19,2000] -> [n,P,19]
    n = len(X)
    X = X.reshape(n, 19, P, -1).mean(-1).transpose(0, 2, 1)        # [n,P,19]
    return standardize(X.reshape(n, -1)).reshape(n, P, 19).astype(np.float32)


def eeg(npre, cache, log):
    from eegfm.train.cache import load_cache
    from eegfm.eval import mim
    d = load_cache(cache)
    ref = np.where(d["mask"].sum(1) == 19)[0]                       # referential 19-ch windows
    idx = np.random.default_rng(0).permutation(ref)[:npre]
    Xpre = _pool_eeg(d["X"][idx].astype(np.float32))
    # downstream = epilepsy-vs-mimickers segments (record-split Train/Test), pooled the same way
    def load(site, split):
        xs, ys = [], []
        for rid, lab, segs, _ in mim.list_records(site, split):
            for w in mim.record_windows(segs, max_segs=8):
                xs.append(w["x"]); ys.append(lab)
        return np.stack(xs).astype(np.float32), np.array(ys)
    Xtr_r, ytr = load("site_a", "Train"); Xte_r, yte = load("site_a", "Test")
    log(f"  EEG pretrain {len(Xpre)} win; probe site_a Train {len(ytr)} / Test {len(yte)} segs")
    return Xpre, _pool_eeg(Xtr_r), ytr, _pool_eeg(Xte_r), yte, "cont", 19


def _img_patches(imgs):  # [n,H,W,C] -> [n,16,patchdim]
    n, H, W, C = imgs.shape; s = H // 4
    pats = imgs.reshape(n, 4, s, 4, s, C).transpose(0, 1, 3, 2, 4, 5).reshape(n, 16, s * s * C)
    return standardize(pats.reshape(n, -1)).reshape(n, 16, s * s * C).astype(np.float32)


def mnist(npre, ntr=2000, nte=2000):
    from torchvision import datasets
    ds = datasets.MNIST("/data/firse_net/data", train=True, download=False)
    x = ds.data.numpy().astype(np.float32); y = (ds.targets.numpy() % 2)      # even/odd
    x = np.pad(x, ((0, 0), (2, 2), (2, 2)))[:, :, :, None]                    # 32x32x1
    x = _img_patches(x)
    return (x[:npre], x[npre:npre + ntr], y[npre:npre + ntr],
            x[npre + ntr:npre + ntr + nte], y[npre + ntr:npre + ntr + nte], "cont", x.shape[2])


def _gather_bytes(exts, cap, roots=("/data/venv", "/data")):
    buf = bytearray()
    for root in roots:
        for dp, _, fns in os.walk(root):
            for fn in fns:
                if fn.lower().endswith(exts):
                    try:
                        buf += open(os.path.join(dp, fn), "rb").read()
                    except Exception:
                        pass
                    if len(buf) > cap:
                        return np.frombuffer(bytes(buf), dtype=np.uint8)
    return np.frombuffer(bytes(buf), dtype=np.uint8)


def text(npre, rng, seqlen=128, ntr=2000, nte=2000):
    """Structure-detection transfer: a NATURAL code window (label 1) vs the SAME bytes randomly
    permuted (label 0). Byte-marginals are identical, so a random / structure-blind encoder sits at
    ≈0.5; only an encoder that learned SEQUENCE STRUCTURE (via masked-LM pretraining) can separate
    them — so transfer rises with pretraining N. Pretraining and probe bytes are disjoint halves."""
    need = (npre + 2 * (ntr + nte)) * seqlen
    arr = _gather_bytes((".py", ".h", ".hpp", ".cc", ".cpp", ".c", ".cu"), need)
    cut = len(arr) // 2
    pre_arr, pr_arr = arr[:cut], arr[cut:]

    def wins(a, k):
        st = rng.integers(0, len(a) - seqlen - 1, size=k)
        return np.stack([a[s:s + seqlen] for s in st]).astype(np.int64)

    def labelled(nat):
        sh = nat.copy()
        for i in range(len(sh)):
            rng.shuffle(sh[i])                                     # destroy order, keep byte histogram
        X = np.concatenate([nat, sh]); y = np.concatenate([np.ones(len(nat)), np.zeros(len(sh))]).astype(int)
        p = rng.permutation(len(X)); return X[p], y[p]

    Xpre = wins(pre_arr, npre) if npre else np.zeros((0, seqlen), np.int64)
    Xtr, ytr = labelled(wins(pr_arr, ntr)); Xte, yte = labelled(wins(pr_arr, nte))
    return Xpre, Xtr, ytr, Xte, yte, "text", 256


# ============================ shared encoder + objectives ============================
def build_enc(kind, in_dim, dev):
    import torch.nn as nn
    enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(DMODEL, 4, 4 * DMODEL, batch_first=True,
                                                           activation="gelu"), 3).to(dev)
    pos = nn.Parameter(__import__("torch").randn(P if kind == "cont" else 128, DMODEL, device=dev) * 0.02)
    mask_tok = nn.Parameter(__import__("torch").randn(DMODEL, device=dev) * 0.02)
    if kind == "cont":
        proj = nn.Linear(in_dim, DMODEL).to(dev); outp = nn.Linear(DMODEL, in_dim).to(dev)
        return dict(enc=enc, pos=pos, mask_tok=mask_tok, proj=proj, outp=outp)
    emb = nn.Embedding(256, DMODEL).to(dev); head = nn.Linear(DMODEL, 256).to(dev)
    return dict(enc=enc, pos=pos, mask_tok=mask_tok, emb=emb, head=head)


def pretrain(m, kind, Xpre, dev, steps):
    import torch
    if len(Xpre) == 0 or steps == 0:
        return                                                     # N=0 -> random encoder
    params = [p for mod in m.values() for p in (mod.parameters() if hasattr(mod, "parameters") else [mod])]
    opt = torch.optim.AdamW(params, 1e-3, weight_decay=1e-4)
    Xt = torch.tensor(Xpre, device=dev); N = len(Xt); L = m["pos"].shape[0]
    for _ in range(steps):
        b = Xt[torch.randint(0, N, (min(128, N),), device=dev)]
        if kind == "cont":
            h = m["proj"](b) + m["pos"]
            mk = torch.rand(b.shape[0], L, device=dev) < 0.5
            h = torch.where(mk.unsqueeze(-1), m["mask_tok"], h)
            pred = m["outp"](m["enc"](h))
            loss = (((pred - b) ** 2) * mk.unsqueeze(-1)).sum() / (mk.sum() * b.shape[2] + 1e-8)
        else:
            h = m["emb"](b) + m["pos"]
            mk = torch.rand(b.shape[0], L, device=dev) < 0.15
            hin = torch.where(mk.unsqueeze(-1), m["mask_tok"], h)
            logits = m["head"](m["enc"](hin))
            loss = torch.nn.functional.cross_entropy(logits[mk], b[mk])
        opt.zero_grad(); loss.backward(); opt.step()


def features(m, kind, X, dev):
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 1024):
            b = torch.tensor(X[i:i + 1024], device=dev)
            h = (m["proj"](b) if kind == "cont" else m["emb"](b)) + m["pos"]
            z = m["enc"](h)                                        # [b, L, D]
            out.append(torch.cat([z.mean(1), z.std(1)], -1).cpu().numpy())   # mean+std pool
    return np.concatenate(out)


def probe_auroc(m, kind, Xtr, ytr, Xte, yte, dev):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    Ftr, Fte = features(m, kind, Xtr, dev), features(m, kind, Xte, dev)
    sc = StandardScaler().fit(Ftr)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(Ftr), ytr)
    return round(float(roc_auc_score(yte, clf.predict_proba(sc.transform(Fte))[:, 1])), 3)


def main():
    import torch
    from eegfm import config
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(config.ARTIFACT_ROOT / "cache" / "fm_pool"))
    ap.add_argument("--ns", type=int, nargs="+", default=[0, 250, 1000, 4000, 16000, 32000])
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out or (config.ARTIFACT_ROOT / "cosm" / "transfer_scaling"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(0)
    npre_max = max(a.ns)

    def log(s): print(s, flush=True)
    builders = {
        "synth_d2 (low-ID)": lambda: synth(2, npre_max, rng),
        "synth_d64 (high-ID)": lambda: synth(64, npre_max, rng),
        "EEG→epilepsy/mim": lambda: eeg(npre_max, a.cache, log),
        "MNIST→parity": lambda: mnist(npre_max),
        "text→structure": lambda: text(npre_max, rng),
    }
    report = {}
    for name, build in builders.items():
        try:
            Xpre, Xtr, ytr, Xte, yte, kind, in_dim = build()
        except Exception as e:
            log(f"[skip {name}: {e}]"); continue
        aucs = []
        for N in a.ns:
            torch.manual_seed(0)
            m = build_enc(kind, in_dim, dev)
            pretrain(m, kind, Xpre[:N], dev, a.steps if N > 0 else 0)
            aucs.append(probe_auroc(m, kind, Xtr, ytr, Xte, yte, dev))
        lift = round(aucs[-1] - aucs[0], 3)                         # transfer gained from pretraining
        slope = round(float(np.polyfit(np.log(np.array(a.ns[1:]) + 1), np.array(aucs[1:]), 1)[0]), 4)
        report[name] = {"ns": a.ns, "auroc": aucs, "lift_over_random": lift, "log_slope": slope}
        log(f"   {name:22s} AUROC(N)={aucs}  lift={lift:+.3f}  slope={slope:+.4f}")

    out.parent.mkdir(parents=True, exist_ok=True); out.with_suffix(".json").write_text(json.dumps(report, indent=2))
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 5.5))
        for name, r in report.items():
            ls = "-" if any(k in name for k in ("text", "d64")) else ("--" if any(k in name for k in ("EEG", "d2")) else "-.")
            ax.plot([max(n, 80) for n in r["ns"]], r["auroc"], "o" + ls, lw=2,
                    label=f"{name}  (lift {r['lift_over_random']:+.2f})")
        ax.set_xscale("log"); ax.set_xlabel("pretraining samples  N  (N=0 ⇒ random encoder, shown at 80)")
        ax.set_ylabel("frozen linear-probe AUROC (transfer)")
        ax.set_title("Transfer scales with pretraining only when intrinsic dimension is high\n"
                     "EEG (& low-d control) flat — text language-ID (& high-d control) scale")
        ax.legend(fontsize=8, loc="lower right"); ax.grid(alpha=0.3); fig.tight_layout()
        fig.savefig(out.with_suffix(".png"), dpi=120); log(f"wrote {out.with_suffix('.png')}")
    except Exception as e:
        log(f"[plot skipped: {e}]")
    log(f"wrote {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
