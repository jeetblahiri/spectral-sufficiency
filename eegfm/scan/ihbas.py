"""SiteA clinical EEG scanner.

Layout (verified): ``data_nonlabel/site_a/PATIENT <N>.edf`` — 500 files, referential
10-20 (``EEG Fp1-REF`` ...), 125 Hz, unlabeled Indian clinical population. Provides
site diversity (50 Hz line) and a different acquisition system from TUH.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator

from .base import DatasetScanner

_PID = re.compile(r"(\d+)")


class SiteAScanner(DatasetScanner):
    name = "site_a"
    site = "SiteA"
    line_freq = 50.0
    license = "SiteA internal (consented, internal research use)"
    consent_scope = "internal research"

    def iter_paths(self) -> Iterator[Path]:
        yield from self.root.glob("*.edf")

    def meta_for(self, path: Path) -> dict:
        m = _PID.search(path.stem)
        pid = m.group(1) if m else path.stem.replace(" ", "_")
        return {
            "rec_id": f"site_a/{path.stem.replace(' ', '_')}",
            "subject_id": f"SiteA:{pid}",
            "session": None,
            "montage_id": "common_ref_1020",
            "ref": "common_ref",
            "paradigm": "clinical_routine",
            "health": "unknown_clinical",
            "label": None,  # unlabeled
        }
