"""Dataset scanners: walk a corpus, read EDF headers, emit :class:`Recording` rows."""
from .registry import SCANNERS, get_scanner, scan_all  # noqa: F401
