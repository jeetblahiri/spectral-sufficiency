"""Assemble the knock-down scaling figure (NATURE_HYPOTHESIS P2/P3) from already-computed artifacts.
Three self-contained panels — the single SSL-transfer panel was too weak an instrument at sub-FM scale
(transfer_scaling.py), so the case is made by: mechanism + real-high-dim-scales + real-EEG-flat.

  PYTHONPATH=. python scripts/make_triptych.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from eegfm import config

OUT = config.ARTIFACT_ROOT / "cosm" / "scaling_triptych.png"

# (A) controlled mechanism — scaling_clean.json
NSA = [50, 100, 200, 500, 1000, 2000, 5000]
A = {"latent d=2": [.995, .998, .999, 1, 1, 1, 1], "latent d=8": [.961, .972, .984, .987, .99, .993, .997],
     "latent d=32": [.8, .853, .906, .943, .95, .958, .96], "latent d=128": [.601, .59, .664, .76, .794, .803, .803]}

# (B) real high-dim modality scales — scaling_law.json (text byte-LM, bits/byte)
NSB = [500, 1000, 2000, 4000, 8000, 16000, 32000]
TXT = [5.9822, 3.2633, 2.4133, 2.1598, 2.1125, 2.0813, 2.0451]

# (C) real EEG transfer is flat — scaling.json (abnormal) + scale_mim_data.json (epilepsy/mim), COSM vs N
NC_ab = [1000, 2000, 4000, 8000, 16000, 28000]
ABN = [.78, .857, .846, .912, .868, .879]; BP_ABN = .934
NC_mim = [2000, 4000, 8000, 16000, 32000, 64000]
MIM = [.676, .596, .68, .507, .569, .6]; BP_MIM = .751

fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.6))

for k, v in A.items():
    ls = "-" if "128" in k or "32" in k else "--"
    ax[0].plot(NSA, v, "o" + ls, lw=2, label=k)
ax[0].set_xscale("log"); ax[0].set_xlabel("training samples N"); ax[0].set_ylabel("test AUROC")
ax[0].set_title("(A) Mechanism: intrinsic dimension sets the\nscaling rate (controlled)", fontsize=11)
ax[0].text(.03, .04, "EEG task-content ID≈11  →  flat band (d≈2–8)", transform=ax[0].transAxes,
           fontsize=8.5, color="#1f4e79")
ax[0].legend(fontsize=8, loc="center right"); ax[0].grid(alpha=0.3)

ax[1].plot(NSB, TXT, "o-", lw=2, color="#c0392b")
ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("pretraining samples N")
ax[1].set_ylabel("test loss (bits/byte)")
ax[1].set_title("(B) A real high-dim modality scales:\ntext byte-LM — canonical power law", fontsize=11)
ax[1].text(.06, .12, "5.98 → 2.04 bits/byte\n(same small Transformer)", transform=ax[1].transAxes, fontsize=9)
ax[1].grid(alpha=0.3, which="both")

ax[2].plot(NC_ab, ABN, "o-", lw=2, color="#2c7fb8", label="EEG abnormal (COSM)")
ax[2].plot(NC_mim, MIM, "s-", lw=2, color="#41ab5d", label="EEG epilepsy/PNES (COSM)")
ax[2].axhline(BP_ABN, ls=":", color="#2c7fb8", lw=1.8, label="band-power floor (abnormal)")
ax[2].axhline(BP_MIM, ls=":", color="#41ab5d", lw=1.8, label="band-power floor (epilepsy/PNES)")
ax[2].set_xscale("log"); ax[2].set_xlabel("pretraining windows N"); ax[2].set_ylabel("downstream AUROC")
ax[2].set_ylim(0.45, 1.0)
ax[2].set_title("(C) Real EEG transfer is FLAT — never beats the\nlearning-free spectral baseline", fontsize=11)
ax[2].legend(fontsize=8, loc="lower left"); ax[2].grid(alpha=0.3)

fig.tight_layout(); fig.savefig(OUT, dpi=130)
print(f"wrote {OUT}")
