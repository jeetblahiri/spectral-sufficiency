"""Fig 1 (the hero), fully EMPIRICAL double dissociation on real EEG.
- Beyond-CSD probe: real EEG vs its own CSD-matched surrogate (band power blind by construction;
  a learned CNN detects beyond-CSD structure and scales). beyondcsd_control.json
- Clinical labels (seizure on the public Siena database; epilepsy vs mimickers): CSD-sufficient,
  the CNN does not beat band power and does not scale. seizure_control.json

  PYTHONPATH=. python scripts/make_dissociation_fig.py
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from eegfm import config

A = config.ARTIFACT_ROOT / "cosm"
BC = json.load(open(A / "beyondcsd_control.json"))["beyond_csd"]
SC = json.load(open(A / "seizure_control.json"))
SZ, MM = SC["seizure_beyond_spectrum"], SC["epilepsy_spectrum_sufficient"]

fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.95))

# (a) band power vs learned CNN, per real task
tasks = ["Beyond-CSD probe\n(real vs surrogate)", "Seizure\n(Siena)", "Epilepsy/PNES"]
bpv = [BC["bandpower"], SZ["bandpower_real"], MM["bandpower_real"]]
cnv = [BC["cnn"], SZ["cnn_real"], MM["cnn_real"]]
x = np.arange(3); w = 0.36
ax[0].bar(x - w / 2, bpv, w, label="band power", color="#3b6fb6")
ax[0].bar(x + w / 2, cnv, w, label="learned CNN", color="#d9772b")
ax[0].axhline(0.5, ls=":", c="gray", lw=1)
ax[0].set_xticks(x); ax[0].set_xticklabels(tasks, fontsize=7)
ax[0].set_ylabel("AUROC", fontsize=8); ax[0].set_ylim(0.45, 1.0)
ax[0].set_title("(a) Learned model vs band power", fontsize=8.5)
ax[0].legend(fontsize=7, loc="upper right"); ax[0].tick_params(labelsize=7)

# (b) CNN scaling vs N
for d, lab, c in [(BC, "Beyond-CSD probe", "#d9772b"), (MM, "Epilepsy/PNES", "#3b6fb6")]:
    s = d["scaling"]; ns = sorted(int(k) for k in s)
    ax[1].plot(ns, [s[str(n)] for n in ns], "o-", lw=1.8, label=lab, color=c)
ax[1].axhline(0.5, ls=":", c="gray", lw=1)
ax[1].set_xscale("log"); ax[1].set_xlabel("training windows N", fontsize=8)
ax[1].set_ylabel("CNN test AUROC", fontsize=8)
ax[1].set_title("(b) Learned model scaling", fontsize=8.5)
ax[1].legend(fontsize=7, loc="center right"); ax[1].tick_params(labelsize=7); ax[1].grid(alpha=0.3)

fig.tight_layout(pad=0.5)
fig.savefig(A / "fig_dissociation.png", dpi=200, bbox_inches="tight")
print(f"wrote {A / 'fig_dissociation.png'}")
print(f"beyond-CSD: bp={BC['bandpower']} cnn={BC['cnn']} ({BC['n_windows']} win/{BC['n_groups']} rec); "
      f"seizure: bp={SZ['bandpower_real']} cnn={SZ['cnn_real']} surr={SZ['cnn_surrogate']} ({SZ['n_groups']} pts); "
      f"mim: bp={MM['bandpower_real']} cnn={MM['cnn_real']} surr={MM['cnn_surrogate']}")
