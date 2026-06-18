"""Ablation: is the v3 regression due to the coherence features (reference-sensitive) or the
coupled training? Re-probe the SAME v3 model with full repr vs power-only (drop coherence)."""
import sys

import numpy as np

from eegfm import config, manifest
from eegfm.augment import reference_to_channel
from eegfm.eval import linear_probe, probes
from eegfm.eval.cosm_extractor import CosmExtractor
from eegfm.windows import load_windows_for_record

recs = manifest.read_jsonl(sys.argv[2])
cosm = CosmExtractor(sys.argv[1])
ab = probes.build_abnormal_task(recs, window_sec=10.0, target_fs=config.TARGET_FS,
                                max_recs=240, windows_per_rec=12)
by_rec = {}
for it in ab.items:
    by_rec.setdefault(it.group, (it.rec, []))[1].append(it)

feats = {"full": {"orig": [], "cz": []}, "power_only": {"orig": [], "cz": []}}
items = []
for rid, (rec, its) in by_rec.items():
    wins = list(load_windows_for_record(rec, [it.t_start for it in its], ab.window_sec, ab.target_fs))
    if not wins:
        continue
    its = its[:len(wins)]
    for dc, key in [(False, "full"), (True, "power_only")]:
        feats[key]["orig"].append(cosm.extract_batch(wins, drop_coh=dc))
        feats[key]["cz"].append(cosm.extract_batch(wins, ref_kind="cz", drop_coh=dc))
    items.extend(its)
for key in feats:
    for v in ("orig", "cz"):
        feats[key][v] = np.concatenate(feats[key][v])

y = np.array([it.y for it in items]); sp = np.array([it.split for it in items])
g = np.array([it.group for it in items]); tr, te = sp == "train", sp == "test"
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
for key in ("full", "power_only"):
    Xo, Xc = feats[key]["orig"], feats[key]["cz"]
    sc = StandardScaler().fit(Xo[tr]); clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(Xo[tr]), y[tr])
    wa = linear_probe._record_level(y[te], clf.predict_proba(sc.transform(Xo[te])), clf.classes_, list(g[te]))[0]
    ca = linear_probe._record_level(y[te], clf.predict_proba(sc.transform(Xc[te])), clf.classes_, list(g[te]))[0]
    print(f"  {key:11s} dim={Xo.shape[1]:3d}  within={wa:.3f}  Cz={ca:.3f}  retention={ca/wa:.3f}")
