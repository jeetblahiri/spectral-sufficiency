"""Scanner registry + orchestration."""
from __future__ import annotations

from typing import Iterator, Optional

from .. import config
from ..manifest import Recording
from .base import DatasetScanner
from .site_a import SiteAScanner
from .sleep_edf import SleepEDFScanner
from .tuab import TUABScanner

# name -> (scanner class, default root)
SCANNERS: dict[str, tuple[type[DatasetScanner], object]] = {
    "tuab": (TUABScanner, config.TUAB_ROOT),
    "sleep_edf": (SleepEDFScanner, config.SLEEP_EDF_ROOT),
    "site_a": (SiteAScanner, config.SiteA_ROOT),
}


def get_scanner(name: str) -> DatasetScanner:
    if name not in SCANNERS:
        raise KeyError(f"unknown dataset {name!r}; have {list(SCANNERS)}")
    cls, root = SCANNERS[name]
    return cls(root)


def scan_all(datasets: Optional[list[str]] = None,
             limit_per_dataset: Optional[int] = None) -> Iterator[Recording]:
    for name in (datasets or list(SCANNERS)):
        yield from get_scanner(name).scan(limit=limit_per_dataset)
