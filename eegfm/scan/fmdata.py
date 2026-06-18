"""Generic scanner for the foundation_model_data EDF folders (the large pretraining pool).

These are referential 10-20 clinical recordings (`EEG Fp1-REF` ...) or high-density montages
(site_d), all canonicalizable by :mod:`eegfm.montage`. One subject per file (filename id).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator

from .base import DatasetScanner

_ID = re.compile(r"(\d+)")


class EDFFolderScanner(DatasetScanner):
    """Walk a flat folder of EDFs; subject id from the filename."""

    def __init__(self, root, name, site, line_freq=50.0, montage_id="common_ref_1020",
                 health="unknown_clinical", license="internal (consented, research use)"):
        super().__init__(root)
        self.name, self.site, self.line_freq = name, site, line_freq
        self.montage_id, self._health, self.license = montage_id, health, license
        self.consent_scope = "internal research"

    def iter_paths(self) -> Iterator[Path]:
        yield from self.root.rglob("*.edf")

    def meta_for(self, path: Path) -> dict:
        m = _ID.search(path.stem)
        pid = m.group(1) if m else path.stem.replace(" ", "_")
        return {"rec_id": f"{self.name}/{path.stem.replace(' ', '_')}",
                "subject_id": f"{self.site}:{pid}", "session": None,
                "montage_id": self.montage_id, "ref": "common_ref",
                "paradigm": "clinical_routine", "health": self._health, "label": None}


# foundation_model_data folders (referential clinical) for the large pretraining pool.
_FMD = "/data/foundation_model_data"
FMDATA_SCANNERS = {
    "fmd_max":        dict(root=f"{_FMD}/SiteB_raw", site="MAX_DRP"),
    "fmd_site_a_new":  dict(root=f"{_FMD}/SiteA_new", site="SiteA_NEW"),
    "fmd_site_a_old":  dict(root=f"{_FMD}/SiteA_old", site="SiteA_OLD"),
    "fmd_site_d":       dict(root=f"{_FMD}/SiteD_machine", site="SiteA_site_d", montage_id="hd_1020"),
    "fmd_max_nl":     dict(root=f"{_FMD}/data_nonlabel/max", site="MAX_NL"),
}
