"""Test the thesis: vigilance = a low-dimensional bifurcation-control coordinate.

Train a state-bottleneck oscillator model (StateCOSM) on Sleep-EDF epochs by spectral
matching — a d_state-dim per-window state s is the ONLY per-window variable, modulating the
oscillator criticalities. Then probe sleep stage from: (a) s ALONE, (b) full COSM repr,
(c) band-power. If s alone decodes sleep, vigilance IS low-dim bifurcation control.

  PYTHONPATH=. python -u scripts/cosm_state_sleep.py --manifest artifacts/manifest_split.jsonl
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from eegfm import config, manifest
from eegfm.eval import linear_probe
from eegfm.eval.baselines import BandPowerExtractor
from eegfm.eval.labels import SLEEP_CLASSES, hypnogram_stage_at, load_hypnogram
from eegfm.eval.probes import _cap_by_split
from eegfm.windows import load_windows_for_record

STAGE2I = {s: i for i, s in enumerate(SLEEP_CLASSES)}
T_EPOCH = 30.0


def build_epochs(recs, max_recs, max_epochs, fs):
    recs = _cap_by_split(sorted(recs, key=lambda r: r["rec_id"]), max_recs)
    X, lab, sp = [], [], []
    for r in recs:
        ep = load_hypnogram((r["label"] or {})["hypnogram_path"])
        if not ep:
            continue
        t0 = min(e[0] for e in ep); t_last = max(e[0] + e[1] for e in ep)
        onsets = [o for (o, d, s) in ep if s != "W"]
        start = max(t0, min(onsets) - 20 * T_EPOCH) if onsets else t0
        ts = [start + k * T_EPOCH for k in range(max_epochs)
              if start + k * T_EPOCH + T_EPOCH <= min(t_last, r["duration_s"])]
        wins = list(load_windows_for_record(r, ts, window_sec=T_EPOCH, target_fs=fs))
        for w in wins:
            x = w["x"]
            if x.shape[0] < 2:
                continue
            y = STAGE2I.get(hypnogram_stage_at(ep, w["t_start"] + T_EPOCH / 2), -1)
            if y < 0:
                continue
            X.append(x[:2].astype(np.float16)); lab.append(y); sp.append(r.get("split", "train"))
    return np.stack(X), np.array(lab), np.array(sp)


def main():
    import torch
    from eegfm.cosm.model import StateCOSM, make_model
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--max_recs", type=int, default=60)
    ap.add_argument("--max_epochs", type=int, default=200)
    ap.add_argument("--d_state", type=int, default=3)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--uni", action="store_true", help="use UniCOSM (the unified arch) instead of StateCOSM")
    ap.add_argument("--out", default=str(config.ARTIFACT_ROOT / "cosm" / "state_sleep.json"))
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fs = config.TARGET_FS

    recs = [r for r in manifest.read_jsonl(a.manifest)
            if r.get("dataset") == "sleep_edf" and (r.get("label") or {}).get("hypnogram_path")]
    X, lab, sp = build_epochs(recs, a.max_recs, a.max_epochs, fs)
    T = X.shape[2]
    print(f"epochs={len(lab)} (train={int((sp=='train').sum())}, test={int((sp=='test').sum())}) "
          f"shape={X.shape}  stage dist={np.bincount(lab, minlength=5).tolist()}")

    Xt = torch.from_numpy(X.astype(np.float32))
    tr = np.where(sp == "train")[0]
    if a.uni:
        model = make_model(dict(kind="uni", K_src=2, n_bands=6, d_state=a.d_state, fs=fs,
                                identity_lead=True)).to(dev)
    else:
        model = StateCOSM(n_ch=2, n_bands=6, d_state=a.d_state, fs=fs).to(dev)
    print(f"model={type(model).__name__}")

    def to_psd(out):  # accept StateCOSM (PSD [B,C,F]) or UniCOSM (CSD [B,F,C,C])
        a_, b_ = out
        if a_.dim() == 4:
            a_ = torch.diagonal(a_.real, dim1=-2, dim2=-1).transpose(1, 2)
            b_ = torch.diagonal(b_.real, dim1=-2, dim2=-1).transpose(1, 2)
        return a_.clamp(min=1e-8), b_.clamp(min=1e-8)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    t0 = time.time()
    for step in range(a.steps):
        b = tr[np.random.randint(0, len(tr), size=128)]
        y = Xt[b].to(dev); y = y / (y.std(dim=(1, 2), keepdim=True) + 1e-6)
        m_psd, e_psd = to_psd(model(y))
        loss = ((torch.log(m_psd) - torch.log(e_psd)) ** 2).mean()
        if hasattr(model, "aux_loss"):                     # UniCOSM: train the state bottleneck
            loss = loss + 0.5 * model.aux_loss(y)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step % 500 == 0 or step == a.steps - 1:
            print(f"  step {step:4d} spectral_loss={loss.item():.4f} ({time.time()-t0:.0f}s)")

    # extract representations
    model.eval()
    def feats(mode):
        out = []
        for i in range(0, len(Xt), 256):
            y = Xt[i:i + 256].to(dev); y = y / (y.std(dim=(1, 2), keepdim=True) + 1e-6)
            out.append(model.encode(y, mode=mode).cpu().numpy())
        return np.concatenate(out)
    bp = BandPowerExtractor(fs=fs)
    reps = {"state_only": feats("state"), "cosm_full": feats("full"),
            "bandpower": np.concatenate([bp.extract_batch([{"x": X[i].astype(np.float32), "fs": fs}
                                                           for i in range(j, min(j + 256, len(X)))])
                                        for j in range(0, len(X), 256)])}
    classes = sorted(set(lab.tolist()))
    res = {}
    tem = sp == "test"; trm = sp == "train"
    for name, Xr in reps.items():
        m = linear_probe.evaluate(Xr[trm], lab[trm], Xr[tem], lab[tem], "classification", classes)
        res[name] = {"dim": int(Xr.shape[1]), "kappa": round(m["kappa"], 3),
                     "balanced_acc": round(m["balanced_acc"], 3)}
        print(f"  {name:11s} dim={res[name]['dim']:3d}  kappa={res[name]['kappa']}  bal_acc={res[name]['balanced_acc']}")

    # interpretability: Spearman of each state dim with sleep depth (W<N1<N2<N3), REM excluded
    s_all = reps["state_only"]
    depth = {0: 0, 1: 1, 2: 2, 3: 3}
    dmask = np.array([l in depth for l in lab])
    from scipy.stats import spearmanr
    corrs = [round(float(spearmanr(s_all[dmask, d], lab[dmask])[0]), 3) for d in range(a.d_state)]
    print(f"  state-dim Spearman corr with sleep depth (W<N1<N2<N3): {corrs}")
    res["state_depth_spearman"] = corrs
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
