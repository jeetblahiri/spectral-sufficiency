"""The frozen feature-extractor contract.

Everything the probe harness evaluates — the band-power floor today, the EEG-FM
tomorrow — is a :class:`FeatureExtractor` that turns the window contract into a fixed-D
embedding. Extractors must be *frozen* (no learning from probe data): emergence is about
structure already present in the representation, not coaxed out by the head.
"""
from __future__ import annotations

import abc
from typing import Any

import numpy as np


class FeatureExtractor(abc.ABC):
    name: str = "base"

    @abc.abstractmethod
    def extract_batch(self, windows: list[dict[str, Any]]) -> np.ndarray:
        """list of window-contract dicts -> float32 array [N, D] (fixed D for this extractor)."""

    def extract_one(self, window: dict[str, Any]) -> np.ndarray:
        return self.extract_batch([window])[0]
