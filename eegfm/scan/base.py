"""Scanner base class."""
from __future__ import annotations

import abc
from pathlib import Path
from typing import Iterator, Optional

from ..manifest import Recording, age_to_band, read_edf_header, _sane_age
from .. import montage as M


class DatasetScanner(abc.ABC):
    """Walk one corpus and yield :class:`Recording` rows from EDF headers."""

    name: str = "base"
    site: str = "unknown"
    line_freq: Optional[float] = None
    license: str = "unknown"
    consent_scope: str = "unknown"

    def __init__(self, root: str | Path):
        self.root = Path(root)

    @abc.abstractmethod
    def iter_paths(self) -> Iterator[Path]:
        """Yield EDF paths belonging to this corpus."""

    @abc.abstractmethod
    def meta_for(self, path: Path) -> dict:
        """Per-file metadata: subject_id, session, paradigm, health, montage_id, ref,
        label(eval-only). Anything not derivable from the path is left to the header."""

    def scan(self, limit: Optional[int] = None) -> Iterator[Recording]:
        n = 0
        for path in sorted(self.iter_paths()):
            if limit is not None and n >= limit:
                return
            rec = self._build(path)
            if rec is not None:
                n += 1
                yield rec

    def _build(self, path: Path) -> Optional[Recording]:
        meta = self.meta_for(path)
        flags: list[str] = []
        try:
            h = read_edf_header(str(path))
        except Exception as e:  # corrupt/unreadable header -> record the failure, skip signal
            return Recording(
                rec_id=meta["rec_id"], dataset=self.name, site=self.site,
                subject_id=meta["subject_id"], path=str(path), fs=0.0, duration_s=0.0,
                n_times=0, n_channels_total=0, eeg_channels=[], n_eeg=0,
                montage_id=meta.get("montage_id", "unknown"), ref=meta.get("ref", "unknown"),
                has_positions=False, line_freq=self.line_freq, session=meta.get("session"),
                paradigm=meta.get("paradigm", "unknown"), health=meta.get("health", "unknown"),
                label=meta.get("label"), quality_flags=[f"header_error:{type(e).__name__}"],
                license=self.license, consent_scope=self.consent_scope,
            )

        eeg_channels = list(h.eeg_ref) + list(h.eeg_bipolar)
        if not eeg_channels:
            flags.append("no_eeg_channels")
        # positions exist for every canonical channel?
        has_pos = True
        for lab in h.eeg_bipolar:
            if M.parse_bipolar(lab) is None:
                has_pos = False
        if h.eeg_fs <= 0:
            flags.append("bad_fs")

        age = _sane_age(meta.get("age_years", h.age_years))
        return Recording(
            rec_id=meta["rec_id"], dataset=self.name, site=self.site,
            subject_id=meta["subject_id"], path=str(path), fs=h.eeg_fs,
            duration_s=h.duration_s, n_times=h.n_times, n_channels_total=h.n_channels,
            eeg_channels=eeg_channels, n_eeg=len(eeg_channels),
            montage_id=meta.get("montage_id", "unknown"), ref=meta.get("ref", "unknown"),
            has_positions=has_pos and len(eeg_channels) > 0, line_freq=self.line_freq,
            session=meta.get("session"), paradigm=meta.get("paradigm", "unknown"),
            health=meta.get("health", "unknown"), age_years=age, age_band=age_to_band(age),
            sex=h.sex, label=meta.get("label"), quality_flags=flags,
            license=self.license, consent_scope=self.consent_scope,
        )
