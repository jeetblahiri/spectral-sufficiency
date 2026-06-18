# Spectral Sufficiency and the Limits of Foundation-Model Pretraining on Clinical EEG

Code and paper for *"Spectral Sufficiency and the Limits of Foundation Model Pretraining on
Clinical EEG"* (IEEE SPMB).

## Idea
We test, from first principles, whether self-supervised pretraining learns transferable EEG
representations beyond the power spectrum. We propose a **spectral sufficiency** property: for the
piecewise-stationary, approximately-Gaussian background that dominates clinical interictal EEG, the
cross-spectral density (CSD) is an approximately sufficient statistic for cross-subject decoding.
This implies band power is near-optimal, there is no data-scaling law, and pretraining helps only on
non-stationary signal. We turn the property into a **model-free test** using phase-randomized
surrogates and validate it on real data.

## Key results (reproducible here)
- **Surrogate sufficiency** (epilepsy vs. mimickers): accuracy on the real signal, a CSD-preserving
  surrogate, a PSD-preserving surrogate, and band power are all statistically equal.
- **Double dissociation on real EEG**: a *beyond-CSD probe* (real EEG vs. its CSD-matched surrogate)
  is invisible to band power (AUROC 0.52) but a learned CNN reaches 0.90 and scales (0.68 to 0.90);
  on clinical labels (seizure on the public Siena database; epilepsy vs. mimickers) the learned model
  never beats band power and never scales.
- **Low intrinsic dimension** (a few tens) and **no EEG data-scaling**, while a matched text model
  scales as a power law.

## Layout
- `paper/` - LaTeX source (`main.tex`) and figures.
- `scripts/` - experiments: `sufficiency.py`, `seizure_control.py`, `beyondcsd_control.py`,
  `intrinsic_dim.py`, `scaling_law.py`, `scaling_clean.py`, `subject_id.py`, and figure builders
  (`make_triptych.py`, `make_dissociation_fig.py`).
- `eegfm/` - package: phase-randomized surrogates, band-power and pathology features, a physics-native
  oscillator state-space model, and the frozen-probe evaluation harness.

## Data
No patient data is included. Public corpora: the Temple University Hospital Abnormal Corpus (TUAB) and
the Siena Scalp EEG Database (PhysioNet). The in-house clinical datasets are access-restricted and not
released; data loaders read from a configurable `EEGFM_DATA_ROOT`, and clinical-site identifiers in the
loaders are anonymized.

## Install / run
```
pip install -e .            # numpy, scipy, scikit-learn, torch, mne
PYTHONPATH=. python scripts/seizure_control.py
```
