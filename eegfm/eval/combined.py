"""Concatenate several extractors' per-segment features (fusion representation).

Tests whether learned (COSM) + pathology + band-power features are complementary — i.e.
whether the foundation-model representation adds anything on top of strong hand-crafted features.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .features import FeatureExtractor


class CombinedExtractor(FeatureExtractor):
    def __init__(self, extractors: dict, name: str = "combined"):
        self.extractors = extractors
        self.name = name

    def extract_batch(self, windows: list[dict[str, Any]]) -> np.ndarray:
        return np.concatenate([ex.extract_batch(windows) for ex in self.extractors.values()], axis=1)
