"""REAL beyond-spectrum positive control (replaces the synthetic cohort in Fig. 1).

Task A (beyond spectrum): ictal vs interictal on the public Siena Scalp EEG Database (real seizure
annotations). Task B (spectrum sufficient): epilepsy vs mimickers (in-house). For each task and the
same patient/record-disjoint folds we measure, on the identical windows:
  * band power + linear probe (real),
  * a learned 1-D temporal CNN (real),
  * the same CNN on the CSD-preserving multivariate phase-randomized surrogate,
  * the CNN test AUROC as a function of training-set size N (scaling).

Spectral sufficiency predicts CNN(real) == CNN(surrogate) and flat scaling for Task B, and
CNN(real) >> CNN(surrogate) with rising scaling for Task A. All real data.

  PYTHONPATH=. python -u scripts/seizure_control.py --out artifacts/cosm/seizure_control
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np

from scripts.sufficiency import phase_randomize     # mv/uv phase randomization

CANON19 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz",
           "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2"]
FS = 200
WSEC = 10.0
WT = int(FS * WSEC)
SIENA = "/data/eeg_ecg_coupling/datasets/raw/siena"


# ----------------------------- Siena loading -----------------------------
def _parse_time(s):
    s = s.strip().replace(":", ".")
    p = [int(x) for x in re.findall(r"\d+", s)][:3]
    while len(p) < 3:
        p.append(0)
    return p[0] * 3600 + p[1] * 60 + p[2]


def parse_seizures(txt_path):
    """-> list of (edf_basename, sz_start_off_sec, sz_end_off_sec). Offsets relative to the
    recording start of the associated EDF, handling midnight wraparound."""
    cur_file, reg = None, None
    out, sz_s = [], None
    for ln in open(txt_path, encoding="latin-1"):
        low = ln.lower()
        if "file name" in low:
            m = re.search(r"([A-Za-z0-9\-]+\.edf)", ln)
            if m:
                cur_file = m.group(1)
        elif "registration start" in low:
            reg = _parse_time(ln.split(":", 1)[1])
        elif "start time" in low:      # seizure start (both "Seizure start time" and "Start time")
            sz_s = _parse_time(ln.split("time", 1)[1].lstrip(": "))
        elif "end time" in low and "registration" not in low and sz_s is not None:
            sz_e = _parse_time(ln.split("time", 1)[1].lstrip(": "))
            if reg is not None and cur_file is not None:
                s = sz_s - reg
                if s < 0:
                    s += 86400
                e = sz_e - reg
                if e < 0:
                    e += 86400
                if e > s:
                    out.append((cur_file, s, e))
            sz_s = None
    return out


def _pick19(raw):
    ren = {c: c.replace("EEG ", "").strip() for c in raw.ch_names}
    raw.rename_channels(ren)
    up = {c.upper(): c for c in raw.ch_names}            # case-insensitive (Fp2 vs FP2)
    sel = [up[c.upper()] for c in CANON19 if c.upper() in up]
    if len(sel) < 19:
        return None
    raw.pick_channels(sel, ordered=True)
    raw.rename_channels({s: c for s, c in zip(sel, CANON19)})   # normalize names and order
    return raw


def load_siena(rng, max_ict_per_sz=50, max_int_per_edf=60, log=print):
    import mne
    mne.set_log_level("ERROR")
    X, y, grp = [], [], []
    pats = sorted(d for d in glob.glob(f"{SIENA}/PN*") if Path(d).is_dir())
    for pdir in pats:
        pid = Path(pdir).name
        lst = glob.glob(f"{pdir}/Seizures-list-*.txt")
        if not lst:
            continue
        sz = parse_seizures(lst[0])
        by_file = {}
        for f, s, e in sz:
            by_file.setdefault(f, []).append((s, e))
        for edf in sorted(glob.glob(f"{pdir}/*.edf")):
            base = Path(edf).name
            try:
                raw = mne.io.read_raw_edf(edf, preload=True, verbose=False)
            except Exception as ex:
                log(f"  [skip {base}: {ex}]"); continue
            raw = _pick19(raw)
            if raw is None:
                log(f"  [skip {base}: <19 canon channels]"); continue
            raw.resample(FS)
            sig = raw.get_data().astype(np.float32)                 # [19, T]
            Tn = sig.shape[1]
            ivs = by_file.get(base, [])
            sz_mask = np.zeros(Tn, bool)
            for s, e in ivs:
                a, b = int(s * FS), min(int(e * FS), Tn)
                if a < Tn:
                    sz_mask[a:b] = True
            # ictal windows fully inside a seizure
            for s, e in ivs:
                a, b = int(s * FS), min(int(e * FS), Tn)
                starts = list(range(a, b - WT, int(2 * FS)))
                rng.shuffle(starts)
                for st in starts[:max_ict_per_sz]:
                    X.append(sig[:, st:st + WT]); y.append(1); grp.append(pid)
            # interictal windows >= 300 s from any seizure
            cand = []
            st = 0
            while st + WT < Tn:
                w0, w1 = st, st + WT
                near = any(not (w1 < a - 300 * FS or w0 > b + 300 * FS)
                           for a, b in [(int(s * FS), int(e * FS)) for s, e in ivs])
                if not near and not sz_mask[w0:w1].any():
                    cand.append(st)
                st += WT
            rng.shuffle(cand)
            for st in cand[:max_int_per_edf]:
                X.append(sig[:, st:st + WT]); y.append(0); grp.append(pid)
            del raw, sig
        log(f"  {pid}: total windows so far {len(X)}")
    X = np.stack(X).astype(np.float32)
    return X, np.array(y), np.array(grp)


def load_mim(rng, max_segs=12, log=print):
    from eegfm.eval import mim
    X, y, grp = [], [], []
    for site in ("site_a", "max"):
        for split in ("Train", "Test"):
            for rid, lab, segs, _ in mim.list_records(site, split):
                for w in mim.record_windows(segs, max_segs):
                    X.append(np.asarray(w["x"], np.float32)); y.append(lab); grp.append(f"{site}/{rid}")
    X = np.stack(X).astype(np.float32)
    log(f"  mim windows {len(X)}")
    return X, np.array(y), np.array(grp)


# ----------------------------- models -----------------------------
def znorm(X):
    m = X.mean(-1, keepdims=True); s = X.std(-1, keepdims=True) + 1e-6
    return (X - m) / s


def bandpower(X):
    from scipy.signal import welch
    bands = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
    f, P = welch(X, fs=FS, nperseg=min(256, X.shape[-1]), axis=-1)     # [n,19,F]
    tot = P.sum(-1, keepdims=True) + 1e-12
    feats = []
    for lo, hi in bands:
        m = (f >= lo) & (f < hi)
        feats.append(P[:, :, m].sum(-1) / tot[:, :, 0])               # [n,19]
    B = np.stack(feats, -1)                                            # [n,19,5]
    return np.concatenate([B.mean(1), B.std(1)], -1)                  # [n,10]


def surrogate(X, rng):
    return np.stack([phase_randomize(x.astype(np.float64), "mv", rng).astype(np.float32) for x in X])


def lr_auroc(Xtr, ytr, Xte, yte):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(Xtr), ytr)
    return float(roc_auc_score(yte, clf.predict_proba(sc.transform(Xte))[:, 1]))


def cnn_auroc(Xtr, ytr, Xte, yte, dev, steps=700, seed=0):
    import torch, torch.nn as nn
    from sklearn.metrics import roc_auc_score
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv1d(19, 32, 7, 2, 3), nn.BatchNorm1d(32), nn.GELU(),
        nn.Conv1d(32, 64, 7, 2, 3), nn.BatchNorm1d(64), nn.GELU(),
        nn.Conv1d(64, 64, 5, 2, 2), nn.BatchNorm1d(64), nn.GELU(),
        nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(64, 1)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    Xt = torch.tensor(znorm(Xtr), device=dev); yt = torch.tensor(ytr, dtype=torch.float32, device=dev)
    n = len(Xt)
    net.train()
    for _ in range(steps):
        idx = torch.randint(0, n, (min(64, n),), device=dev)
        opt.zero_grad(); loss = lossf(net(Xt[idx]).squeeze(-1), yt[idx]); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        Xe = torch.tensor(znorm(Xte), device=dev)
        p = torch.sigmoid(net(Xe).squeeze(-1)).cpu().numpy()
    return float(roc_auc_score(yte, p))


def grouped_folds(grp, k, rng):
    g = np.array(grp); uniq = np.array(sorted(set(g))); rng.shuffle(uniq)
    chunks = np.array_split(uniq, k)
    return [(np.isin(g, np.concatenate([c for j, c in enumerate(chunks) if j != i])),
             np.isin(g, chunks[i])) for i in range(k)]


# ----------------------------- driver -----------------------------
def run_task(name, X, y, grp, dev, rng, k, ns, log):
    folds = grouped_folds(grp, k, rng)
    bp, cnnR, cnnS = [], [], []
    Xs = surrogate(X, rng)
    Xbp, Xbps = bandpower(X), bandpower(Xs)
    for i, (tr, te) in enumerate(folds):
        if len(set(y[tr])) < 2 or len(set(y[te])) < 2:
            continue
        bp.append(lr_auroc(Xbp[tr], y[tr], Xbp[te], y[te]))
        cnnR.append(cnn_auroc(X[tr], y[tr], X[te], y[te], dev, seed=i))
        cnnS.append(cnn_auroc(Xs[tr], y[tr], Xs[te], y[te], dev, seed=i))
        log(f"  [{name} fold{i}] bp={bp[-1]:.3f} cnn_real={cnnR[-1]:.3f} cnn_surr={cnnS[-1]:.3f}")
    # scaling on fold 0 (real CNN, subsample balanced train)
    tr0, te0 = folds[0]
    Xtr, ytr = X[tr0], y[tr0]
    pos, neg = np.where(ytr == 1)[0], np.where(ytr == 0)[0]
    scaling = {}
    for N in ns:
        h = N // 2
        if h > len(pos) or h > len(neg):
            continue
        sel = np.concatenate([rng.choice(pos, h, False), rng.choice(neg, h, False)])
        scaling[N] = round(cnn_auroc(Xtr[sel], ytr[sel], X[te0], y[te0], dev, seed=100), 3)
        log(f"  [{name} scale N={N}] auroc={scaling[N]}")
    return {"bandpower_real": round(float(np.mean(bp)), 3),
            "cnn_real": round(float(np.mean(cnnR)), 3),
            "cnn_surrogate": round(float(np.mean(cnnS)), 3),
            "cnn_real_std": round(float(np.std(cnnR)), 3),
            "cnn_surrogate_std": round(float(np.std(cnnS)), 3),
            "scaling": scaling, "n_windows": int(len(X)), "n_groups": int(len(set(grp)))}


def main():
    import torch
    from eegfm import config
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--ns", type=int, nargs="+", default=[128, 256, 512, 1024, 2048])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    out = Path(a.out or (config.ARTIFACT_ROOT / "cosm" / "seizure_control"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(0)

    def log(s): print(s, flush=True)
    cache = out.with_name("seizure_cache.npz")
    if cache.exists():
        d = np.load(cache, allow_pickle=True); Xsz, ysz, gsz = d["X"], d["y"], d["g"]
        log(f"loaded cached Siena windows {Xsz.shape}")
    else:
        log("loading Siena (real seizures)...")
        Xsz, ysz, gsz = load_siena(rng, log=log)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, X=Xsz, y=ysz, g=gsz)
    log(f"Siena: {len(Xsz)} windows, {len(set(gsz))} patients, ictal frac {ysz.mean():.2f}")

    report = {"seizure_beyond_spectrum": run_task("seizure", Xsz, ysz, gsz, dev, rng, a.k, a.ns, log)}
    if not a.smoke:
        log("loading epilepsy/mimickers...")
        Xm, ym, gm = load_mim(rng, log=log)
        report["epilepsy_spectrum_sufficient"] = run_task("mim", Xm, ym, gm, dev, rng, a.k, a.ns, log)

    out.with_suffix(".json").write_text(json.dumps(report, indent=2))
    log(f"wrote {out.with_suffix('.json')}")
    log(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
