"""Unit tests for montage canonicalization (no data/GPU needed)."""
from eegfm import montage as M


def test_referential_naming():
    assert M.canonical_eeg_name("EEG FP1-REF") == "Fp1"
    assert M.canonical_eeg_name("EEG Fp1-REF") == "Fp1"      # SiteA casing
    assert M.canonical_eeg_name("EEG T3-REF") == "T7"        # old -> modern
    assert M.canonical_eeg_name("EEG T6-REF") == "P8"
    assert M.canonical_eeg_name("EEG CZ-REF") == "Cz"


def test_non_eeg_and_bipolar_rejected_as_referential():
    assert M.canonical_eeg_name("EEG A1-REF") is None        # ear reference
    assert M.canonical_eeg_name("ECG EKG-REF") is None
    assert M.canonical_eeg_name("EEG Fpz-Cz") is None         # bipolar, not referential


def test_bipolar_parse_and_midpoint():
    assert M.parse_bipolar("EEG Fpz-Cz") == ("Fpz", "Cz")
    assert M.parse_bipolar("EEG Pz-Oz") == ("Pz", "Oz")
    assert M.parse_bipolar("EEG FP1-REF") is None
    mid = M.bipolar_position("Fpz", "Cz")
    assert mid.shape == (3,)


def test_classify():
    assert M.classify_channel("EEG FP1-REF")[0] == "eeg_ref"
    assert M.classify_channel("EEG Fpz-Cz")[0] == "eeg_bipolar"
    assert M.classify_channel("ECG EKG-REF")[0] == "other"


def test_canon_positions_exist():
    for c in M.CANON19:
        assert M.get_position(c).shape == (3,)
