"""Montage canonicalization + electrode geometry.

The whole point of axis 02/04 is that channels are *positions on a head under a known
mixing model*, not interchangeable indices. So B0 must already speak geometry:

* normalize heterogeneous channel labels (``EEG FP1-REF``, ``EEG Fp1-REF``, ``EEG T3-REF``)
  to a canonical 10-20 name set,
* expose 3D electrode coordinates (from MNE ``standard_1020``) so every window carries
  ``pos[c, 3]`` — the cross-axis contract,
* handle bipolar derivations (Sleep-EDF ``Fpz-Cz``/``Pz-Oz``) by midpoint geometry so
  differently-montaged recordings live in one coordinate space.

Channel-name facts captured from real headers (2026-06-15):
  TUAB/SiteA: ``EEG FP1-REF`` / ``EEG Fp1-REF`` (referential, old 10-20 T3/T4/T5/T6).
  Sleep-EDF:  ``EEG Fpz-Cz`` / ``EEG Pz-Oz`` (bipolar derivations).
"""
from __future__ import annotations

from functools import lru_cache
from typing import Optional

import numpy as np

# Canonical 19-channel 10-20 set, named to match MNE ``standard_1020`` exactly so
# positions look up cleanly. Order is fixed and is the channel order the loader emits.
CANON19 = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
    "T7", "C3", "Cz", "C4", "T8",
    "P7", "P3", "Pz", "P4", "P8",
    "O1", "O2",
]

# Old 10-20 nomenclature (TUH/SiteA) -> modern standard_1020 names.
_RAW2CANON = {
    "FP1": "Fp1", "FP2": "Fp2",
    "F7": "F7", "F3": "F3", "FZ": "Fz", "F4": "F4", "F8": "F8",
    "T3": "T7", "T7": "T7", "C3": "C3", "CZ": "Cz", "C4": "C4", "T4": "T8", "T8": "T8",
    "T5": "P7", "P7": "P7", "P3": "P3", "PZ": "Pz", "P4": "P4", "T6": "P8", "P8": "P8",
    "O1": "O1", "O2": "O2",
}

# Suffix tokens after a "-" that denote a *reference* (i.e. the label is referential,
# not bipolar). Everything else after "-" implies a bipolar pair.
_REF_TAGS = {"REF", "LE", "AR", ""}


def _strip(label: str) -> str:
    s = label.upper().strip()
    if s.startswith("EEG "):
        s = s[4:]
    return s.strip()


def canonical_eeg_name(label: str) -> Optional[str]:
    """Referential 10-20 electrode -> canonical name, else ``None``.

    ``EEG FP1-REF`` -> ``Fp1``;  ``EEG Fpz-Cz`` -> ``None`` (bipolar);
    ``EEG A1-REF`` / ``ECG EKG-REF`` -> ``None`` (not a 10-20 scalp site).
    """
    s = _strip(label)
    parts = s.split("-")
    head = parts[0].strip()
    tail = parts[1].strip() if len(parts) > 1 else ""
    if tail not in _REF_TAGS:
        return None  # bipolar derivation
    return _RAW2CANON.get(head)


def parse_bipolar(label: str) -> Optional[tuple[str, str]]:
    """Bipolar EEG derivation -> (anode, cathode) standard_1020 names, else ``None``.

    ``EEG Fpz-Cz`` -> ("Fpz", "Cz"). Only returns when *both* sides are known electrodes.
    """
    s = _strip(label)
    if "-" not in s:
        return None
    a, b = s.split("-", 1)
    a, b = a.strip(), b.strip()
    if b in _REF_TAGS:
        return None  # referential, not bipolar
    na, nb = _match_pos_name(a), _match_pos_name(b)
    if na and nb:
        return (na, nb)
    return None


@lru_cache(maxsize=1)
def _positions() -> dict[str, np.ndarray]:
    """name -> xyz (meters, head coords) from MNE standard_1020."""
    import mne

    montage = mne.channels.make_standard_montage("standard_1020")
    return {k: np.asarray(v, dtype=np.float32) for k, v in montage.get_positions()["ch_pos"].items()}


@lru_cache(maxsize=512)
def _match_pos_name(name: str) -> Optional[str]:
    """Case-insensitive lookup of a position name in standard_1020."""
    pos = _positions()
    if name in pos:
        return name
    low = {k.lower(): k for k in pos}
    return low.get(name.lower())


def get_position(canon_name: str) -> np.ndarray:
    """xyz for a canonical electrode. Raises if unknown."""
    pos = _positions()
    if canon_name in pos:
        return pos[canon_name]
    m = _match_pos_name(canon_name)
    if m is None:
        raise KeyError(f"no standard_1020 position for {canon_name!r}")
    return pos[m]


def bipolar_position(anode: str, cathode: str) -> np.ndarray:
    """Midpoint of the two electrodes — the geometric centroid of a bipolar derivation."""
    return 0.5 * (get_position(anode) + get_position(cathode))


def classify_channel(label: str) -> tuple[str, Optional[object]]:
    """Classify a raw channel label.

    Returns ``("eeg_ref", canon_name)`` | ``("eeg_bipolar", (a, c))`` | ``("other", None)``.
    """
    canon = canonical_eeg_name(label)
    if canon is not None:
        return ("eeg_ref", canon)
    bip = parse_bipolar(label)
    if bip is not None:
        return ("eeg_bipolar", bip)
    return ("other", None)
