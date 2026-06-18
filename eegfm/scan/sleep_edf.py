"""Sleep-EDF (sleep-cassette) scanner.

Layout (verified): ``SC4ssNc0-PSG.edf`` paired with ``SC4ssNc*-Hypnogram.edf``.
  * ss = subject number (2 digits), N = night index
  * 2-channel BIPOLAR montage (``EEG Fpz-Cz``, ``EEG Pz-Oz``), 100 Hz, whole-night
  * the matching hypnogram gives sleep stages -> the vigilance/state axis (EVAL-ONLY)

Sleep-EDF is our state/vigilance ground truth *and* the montage-diversity foil to the
referential TUAB/SiteA recordings — exactly the case axis 04 must stay invariant to.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator, Optional

from .base import DatasetScanner


class SleepEDFScanner(DatasetScanner):
    name = "sleep_edf"
    site = "SleepEDF"
    line_freq = 50.0
    license = "PhysioNet Open Data Commons (ODC-By)"
    consent_scope = "public research"

    def iter_paths(self) -> Iterator[Path]:
        yield from self.root.glob("*-PSG.edf")

    def _hypnogram_for(self, psg: Path) -> Optional[Path]:
        # SC4001E0-PSG.edf -> hypnogram shares the SC4ssNc prefix but differs in the
        # final letters; match on the 6-char core "SC4ssN".
        core = psg.name[:6]
        cands = sorted(self.root.glob(f"{core}*-Hypnogram.edf"))
        return cands[0] if cands else None

    def meta_for(self, path: Path) -> dict:
        name = path.name  # SC4001E0-PSG.edf
        core = name[3:6] if len(name) >= 6 else "000"  # "001"
        subj_num, night = core[:2], core[2:3]
        hypno = self._hypnogram_for(path)
        return {
            "rec_id": f"sleep_edf/{path.stem}",
            "subject_id": f"SleepEDF:{subj_num}",
            "session": f"night{night}",
            "montage_id": "sleep_edf_bipolar",
            "ref": "bipolar",
            "paradigm": "sleep",
            "health": "normal",
            "label": {"task": "sleep_staging",
                      "hypnogram_path": str(hypno) if hypno else None},
        }
