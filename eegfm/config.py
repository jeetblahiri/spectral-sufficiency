"""Paths and global constants for EEG-FM B0.

Runs on gpu1x where data lives under ``/data``. Override the root with
``EEGFM_DATA_ROOT`` so the same code runs on a laptop or a different mount.
"""
from __future__ import annotations

import os
from pathlib import Path

# --- roots ---------------------------------------------------------------------
DATA_ROOT = Path(os.environ.get("EEGFM_DATA_ROOT", "/data"))

# Where derived artifacts (manifests, splits, coverage reports) are written.
ARTIFACT_ROOT = Path(os.environ.get("EEGFM_ARTIFACT_ROOT", str(DATA_ROOT / "eeg-fm" / "artifacts")))

# --- dataset locations (verified by header probe on 2026-06-15) ----------------
TUAB_ROOT = DATA_ROOT / "eeg_ecg_coupling/datasets/raw/tuh/tuh_eeg_abnormal/v3.0.1/edf"
SLEEP_EDF_ROOT = DATA_ROOT / "eeg_ecg_coupling/datasets/raw/sleep_edf/sleep-cassette"
SiteA_ROOT = DATA_ROOT / "foundation_model_data/data_nonlabel/site_a"

# --- signal canonicalization ---------------------------------------------------
# Target sample rate for the window loader. Scalp EEG above ~80 Hz is rarely reliable;
# 200 Hz (Nyquist 100) preserves the gamma band we trust while unifying 250/125/100 Hz.
TARGET_FS = float(os.environ.get("EEGFM_TARGET_FS", "200"))
DEFAULT_WINDOW_SEC = 10.0

# Line-noise frequency by site (used only as metadata + optional notch; we do NOT
# aggressively clean at ingest — see axes/05-data-curation/project.md §5).
LINE_FREQ = {"TUH": 60.0, "SiteA": 50.0, "SleepEDF": 50.0}
