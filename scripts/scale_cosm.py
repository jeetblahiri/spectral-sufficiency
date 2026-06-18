"""Scaling law for COSM: downstream metrics vs the amount of UNLABELED pretraining data.

Pretrain UniCOSM-readout on increasing subsets (subject-disjoint) of the referential window
pool, then measure the held-out abnormal task (within-AUROC + Cz-reference retention) and the
spectral-fit loss. band-power is the flat reference (no pretraining). The abnormal eval windows
are loaded from EDF ONCE; each pretrained model just re-encodes them (fast). Produces a JSON +
a PNG scaling plot.

  PYTHONPATH=. python -u scripts/scale_cosm.py --cache artifacts/cache/b2_pool_large \
      --manifest artifacts/manifest_split.jsonl --out artifacts/cosm/scaling
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from eegfm import config, manifest
from eegfm.augment import reference_to_channel
from eegfm.eval import linear_probe, probes
from eegfm.eval.baselines import BandPowerExtractor
from eegfm.eval.cosm_extractor import CosmExtractor
from eegfm.windows import load_windows_for_record


def load_abnormal_windows(recs, max_recs=240, wpr=12):
    """Load the abnormal-task windows from EDF once (orig dicts) + labels/splits/groups."""
    task = probes.build_abnormal_task(recs, window_sec=10.0, target_fs=config.TARGET_FS,
                                      max_recs=max_recs, windows_per_rec=wpr)
    by_rec = {}
    for it in task.items:
        by_rec.setdefault(it.group, (it.rec, []))[1].append(it)
    wins, y, sp, g = [], [], [], []
    for rid, (rec, its) in by_rec.items():
        w = list(load_windows_for_record(rec, [it.t_start for it in its], 10.0, config.TARGET_FS))
        if not w:
            continue
        its = its[:len(w)]
        wins += w; y += [it.y for it in its]; sp += [it.split for it in its]; g += [it.group for it in its]
    return wins, np.array(y), np.array(sp), np.array(g)


def train_cosm(X, POS, idx, steps, dev, n_bands=6):
    import torch
    from eegfm.cosm.model import make_model
    model = make_model(dict(kind="uni", K_src=19, n_bands=n_bands, d_state=6, n_freq=40, fs=200.0,
                            identity_lead=False, state_readout=True)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-5)
    perm, ptr, last = np.random.permutation(idx), 0, 0.0
    for step in range(steps):
        if ptr + 64 > len(perm):
            perm, ptr = np.random.permutation(idx), 0
        b = perm[ptr:ptr + 64]; ptr += 64
        y = X[b].to(dev); y = y / (y.std(dim=(1, 2), keepdim=True) + 1e-6)
        pos = POS[b].to(dev)
        from eegfm.cosm.spectral import spectral_loss
        Sm, Se = model(y, pos)
        loss, _ = spectral_loss(Sm, Se)
        loss = loss + 0.5 * model.aux_loss(y, pos)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        last = float(loss)
    return model, last


def _cz_feats(ex, wins):
    """Cz-referenced features: COSM uses its ref_op (structural); others get the Cz'd signal blind."""
    if isinstance(ex, CosmExtractor):
        return ex.extract_batch(wins, ref_kind="cz")
    czw = [dict(w, x=reference_to_channel(np.asarray(w["x"]), w["ch_names"], "Cz")) for w in wins]
    return ex.extract_batch(czw)


def _fit_eval(ex, wins, y, sp, g):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    Xo = ex.extract_batch(wins); Xc = _cz_feats(ex, wins)
    tr, te = sp == "train", sp == "test"
    sc = StandardScaler().fit(Xo[tr]); clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(Xo[tr]), y[tr])
    within = linear_probe._record_level(y[te], clf.predict_proba(sc.transform(Xo[te])), clf.classes_, list(g[te]))[0]
    cz = linear_probe._record_level(y[te], clf.predict_proba(sc.transform(Xc[te])), clf.classes_, list(g[te]))[0]
    return within, cz


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--ns", type=int, nargs="+", default=[1000, 2000, 4000, 8000, 16000, 32000])
    ap.add_argument("--n_bands", type=int, default=6, help="spectral resolution (model-capacity axis)")
    ap.add_argument("--out", default=str(config.ARTIFACT_ROOT / "cosm" / "scaling"))
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    from eegfm.train.cache import load_cache
    d = load_cache(a.cache)
    ref = np.where((d["mask"].sum(1) == 19) & (d["split"] == "train"))[0]
    X = torch.from_numpy(d["X"][ref].astype(np.float32)); POS = torch.from_numpy(d["pos"][ref].astype(np.float32))
    n_pool = len(ref)
    n_subj = len({d["meta"][i]["subject_id"] for i in ref})
    print(f"referential pretraining pool: {n_pool} windows, {n_subj} subjects")

    recs = manifest.read_jsonl(a.manifest)
    print("loading abnormal eval windows once ...")
    wins, y, sp, g = load_abnormal_windows(recs)
    print(f"  abnormal eval: {len(wins)} windows, test={int((sp=='test').sum())}")

    # band-power flat reference
    bp = BandPowerExtractor(fs=config.TARGET_FS)
    bw, bcz = _fit_eval(bp, wins, y, sp, g)
    print(f"  band-power (flat): within={bw:.3f} Cz={bcz:.3f}")

    rng = np.arange(n_pool)
    rows = []
    for N in a.ns:
        if N > n_pool:
            continue
        t0 = time.time()
        sub = np.random.choice(rng, size=N, replace=False)
        model, sloss = train_cosm(X, POS, sub, a.steps, dev, n_bands=a.n_bands)
        within, cz = _fit_eval(CosmExtractor(model=model), wins, y, sp, g)
        rows.append({"N": int(N), "within_auroc": round(float(within), 3), "cz_auroc": round(float(cz), 3),
                     "retention": round(float(cz / within), 3), "spectral_loss": round(sloss, 3)})
        print(f"  N={N:6d}  within={within:.3f}  Cz={cz:.3f}  ret={cz/within:.3f}  "
              f"sloss={sloss:.2f}  ({time.time()-t0:.0f}s)")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    result = {"pool_windows": n_pool, "pool_subjects": n_subj,
              "bandpower": {"within_auroc": round(bw, 3), "cz_auroc": round(bcz, 3)}, "cosm": rows}
    out.with_suffix(".json").write_text(json.dumps(result, indent=2))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        Ns = [r["N"] for r in rows]
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].semilogx(Ns, [r["within_auroc"] for r in rows], "o-", label="COSM within-ref")
        ax[0].semilogx(Ns, [r["cz_auroc"] for r in rows], "s-", label="COSM Cz-ref (unseen)")
        ax[0].axhline(bw, ls="--", c="gray", label="band-power within")
        ax[0].axhline(bcz, ls=":", c="gray", label="band-power Cz")
        ax[0].set_xlabel("pretraining windows (N)"); ax[0].set_ylabel("abnormal record-AUROC")
        ax[0].set_title("COSM scaling: discriminability + invariance"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
        ax[1].semilogx(Ns, [r["spectral_loss"] for r in rows], "o-", c="C2")
        ax[1].set_xlabel("pretraining windows (N)"); ax[1].set_ylabel("spectral-fit loss")
        ax[1].set_title("SSL objective vs scale"); ax[1].grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(out.with_suffix(".png"), dpi=120)
        print(f"wrote {out.with_suffix('.png')}")
    except Exception as e:
        print(f"[plot skipped: {e}]")
    print(f"wrote {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
