"""P7 — the boundary experiment. Construct two cohorts on real-EEG-derived Gaussian backgrounds:
  EVENT cohort:    class differs ONLY by transient spikes injected at MATCHED per-channel spectrum
                   (class 0 gets the same added power, phase-randomized -> diffuse, no transient).
  SPECTRAL cohort: class differs ONLY by added band power (a spectral trait; control).
Predictions: EVENT -> band power ~ chance, temporal/event features high, a learned CNN SCALES with
data, and a spectrum-preserving surrogate of the test set destroys the signal. SPECTRAL -> band
power high, surrogate-invariant, no scaling needed. Confirms FMs help iff signal is beyond-spectrum.

  PYTHONPATH=. python -u scripts/positive_control.py --cache artifacts/cache/fm_pool --out artifacts/cosm/positive_control.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from eegfm import config
from eegfm.eval.baselines import BandPowerExtractor
from eegfm.train.cache import load_cache

T, FS = 2000, 200.0


def pr(x, rng):
    """Phase-randomize each channel (preserve per-channel PSD, destroy transients)."""
    Xf = np.fft.rfft(x, axis=-1); ph = rng.uniform(0, 2 * np.pi, (x.shape[0], Xf.shape[-1]))
    ph[:, 0] = 0.0
    if x.shape[-1] % 2 == 0:
        ph[:, -1] = 0.0
    return np.fft.irfft(np.abs(Xf) * np.exp(1j * ph), n=x.shape[-1], axis=-1)


def spike_signal(rng, n_spikes=5, width=12, amp=6.0):
    """Sparse transient signal e[19,T]: sharp Gaussian-derivative deflections on a few channels."""
    e = np.zeros((19, T))
    t = np.arange(-width, width + 1)
    wav = -t * np.exp(-(t ** 2) / (2 * (width / 3) ** 2)); wav /= np.abs(wav).max()
    for _ in range(n_spikes):
        c = rng.integers(0, 19); p = rng.integers(width, T - width)
        e[c, p - width:p + width + 1] += amp * wav * rng.choice([-1, 1])
    return e


def make_cohort(base, mode, n, rng):
    """base[Nbase,19,T] real windows. Returns X[2n,19,T], y."""
    X, y = [], []
    for cls in (0, 1):
        for _ in range(n):
            b = pr(base[rng.integers(0, len(base))].astype(np.float64), rng)   # Gaussian background
            b = b / (b.std() + 1e-8)
            if mode == "event":
                e = spike_signal(rng)
                X.append(b + (e if cls == 1 else pr(e, rng)))                  # matched spectrum, transient vs diffuse
            else:  # spectral: class 1 gets extra alpha-band power
                if cls == 1:
                    from scipy.signal import butter, filtfilt
                    bb, aa = butter(4, [8 / (FS / 2), 13 / (FS / 2)], btype="band")
                    X.append(b + 1.2 * filtfilt(bb, aa, rng.standard_normal((19, T)), axis=1))
                else:
                    X.append(b + 1.2 * rng.standard_normal((19, T)) * 0.3)
            y.append(cls)
    return np.array(X, np.float32), np.array(y)


def event_features(X):
    """Temporal/non-stationary features: kurtosis, line-length, max-abs, crossings (mean+std over ch)."""
    out = []
    for x in X:
        k = ((x - x.mean(1, keepdims=True)) ** 4).mean(1) / (x.var(1) ** 2 + 1e-8)
        ll = np.abs(np.diff(x, axis=1)).sum(1)
        mx = np.abs(x).max(1)
        per = np.stack([k, ll, mx], 1)
        out.append(np.concatenate([per.mean(0), per.std(0)]))
    return np.array(out, np.float32)


def auc(Xtr, ytr, Xte, yte):
    sc = StandardScaler().fit(Xtr); clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(Xtr), ytr)
    return round(float(roc_auc_score(yte, clf.predict_proba(sc.transform(Xte))[:, 1])), 3)


def cnn_scaling(Xtr_raw, ytr, Xte_raw, yte, ns, dev):
    import torch, torch.nn as nn
    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.c = nn.Sequential(nn.Conv1d(19, 32, 25, 5), nn.GELU(), nn.Conv1d(32, 32, 9, 3), nn.GELU(), nn.AdaptiveMaxPool1d(1))
            s.h = nn.Linear(32, 1)
        def forward(s, x): return s.h(s.c(x).squeeze(-1)).squeeze(-1)
    Xte = torch.tensor(Xte_raw, dtype=torch.float32, device=dev)
    res = {}
    for N in ns:
        torch.manual_seed(0)
        idx = np.random.default_rng(0).permutation(len(ytr))[:N]
        Xt = torch.tensor(Xtr_raw[idx], dtype=torch.float32, device=dev); yt = torch.tensor(ytr[idx], dtype=torch.float32, device=dev)
        net = Net().to(dev); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
        for ep in range(60):
            for i in range(0, N, 64):
                xb = Xt[i:i + 64]; yb = yt[i:i + 64]
                loss = nn.functional.binary_cross_entropy_with_logits(net(xb), yb)
                opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            p = torch.sigmoid(net(Xte)).cpu().numpy()
        res[N] = round(float(roc_auc_score(yte, p)), 3)
    return res


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--n", type=int, default=2500)
    ap.add_argument("--out", default=str(config.ARTIFACT_ROOT / "cosm" / "positive_control.json"))
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(0)
    d = load_cache(a.cache); base = d["X"][np.random.default_rng(1).permutation(len(d["X"]))[:3000]]
    bp = BandPowerExtractor(fs=FS)

    report = {}
    for mode in ("event", "spectral"):
        X, y = make_cohort(base, mode, a.n, rng)
        ntr = int(0.7 * len(y)); idx = rng.permutation(len(y)); tr, te = idx[:ntr], idx[ntr:]
        wins = [{"x": xi, "fs": FS} for xi in X]
        bpf = bp.extract_batch(wins); evf = event_features(X)
        # surrogate test set: phase-randomize the held-out signals (destroys transients, keeps PSD)
        Xs = np.array([pr(X[i].astype(np.float64), rng) for i in te], np.float32)
        wins_s = [{"x": xi, "fs": FS} for xi in Xs]
        bps = bp.extract_batch(wins_s)
        report[mode] = {
            "bandpower_real": auc(bpf[tr], y[tr], bpf[te], y[te]),
            "bandpower_surrogate": auc(bpf[tr], y[tr], bps, y[te]),
            "event_features_real": auc(evf[tr], y[tr], evf[te], y[te]),
            "cnn_scaling_real": cnn_scaling(X[tr], y[tr], X[te], y[te], [200, 500, 1000, 2000], dev),
        }
        r = report[mode]
        print(f">> {mode}: bandpower real={r['bandpower_real']} surr={r['bandpower_surrogate']} | "
              f"event_feat={r['event_features_real']} | CNN scaling={r['cnn_scaling_real']}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
