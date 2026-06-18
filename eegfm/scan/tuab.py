"""TUH EEG Abnormal (TUAB) v3.0.1 scanner.

Layout (verified): ``edf/{train,eval}/{abnormal,normal}/01_tcp_ar/<subj>_sNNN_tNNN.edf``
  * subject id = first filename token (e.g. ``aaaaaaav``) -> subject+site-disjoint split key
  * health = normal/abnormal (path);  split = train/eval (path)  [both EVAL-ONLY labels]
  * montage ``01_tcp_ar`` = TCP average-reference referential 10-20, 250 Hz
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

from .base import DatasetScanner


class TUABScanner(DatasetScanner):
    name = "tuab"
    site = "TUH"
    line_freq = 60.0
    license = "TUH EEG Corpus (restricted DUA)"
    consent_scope = "research, DUA-bound"

    def iter_paths(self) -> Iterator[Path]:
        yield from self.root.rglob("*.edf")

    def meta_for(self, path: Path) -> dict:
        parts = path.parts
        split = next((p for p in parts if p in ("train", "eval")), "unknown")
        health = next((p for p in parts if p in ("normal", "abnormal")), "unknown")
        stem = path.stem  # e.g. aaaaaaav_s004_t000
        toks = stem.split("_")
        subj = toks[0]
        session = "_".join(toks[1:]) if len(toks) > 1 else None
        return {
            "rec_id": f"tuab/{split}/{health}/{stem}",
            "subject_id": f"TUH:{subj}",
            "session": session,
            "montage_id": "tcp_ar",
            "ref": "common_ref",
            "paradigm": "clinical_routine",
            "health": health,
            "label": {"tuab_abnormal": int(health == "abnormal"), "split_orig": split,
                      "task": "abnormal_detection"},
        }
