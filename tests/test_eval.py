"""Unit tests for the B1 harness (synthetic; no data/GPU)."""
import numpy as np

from eegfm.eval.baselines import BandPowerExtractor, RandomConvExtractor
from eegfm.eval import linear_probe, labels


def _win(C, T=2000, fs=200.0, seed=0):
    rng = np.random.default_rng(seed)
    return {"x": rng.standard_normal((C, T)).astype("float32"), "fs": fs}


def test_bandpower_fixed_dim_across_montages():
    bp = BandPowerExtractor()
    f19 = bp.extract_batch([_win(19)])
    f2 = bp.extract_batch([_win(2)])          # bipolar-like
    assert f19.shape[1] == f2.shape[1]         # montage-agnostic fixed D
    assert np.isfinite(f19).all() and np.isfinite(f2).all()


def test_randomconv_fixed_dim():
    rc = RandomConvExtractor(dim=64)
    f = rc.extract_batch([_win(19), _win(2)])
    assert f.shape == (2, 64)


def test_evaluate_separable():
    rng = np.random.default_rng(0)
    n, d = 200, 8
    X = rng.standard_normal((n, d))
    y = (X[:, 0] + 0.1 * rng.standard_normal(n) > 0).astype(int)
    half = n // 2
    m = linear_probe.evaluate(X[:half], y[:half], X[half:], y[half:], "classification", [0, 1])
    assert m["balanced_acc"] > 0.8
    assert 0.0 <= m["auroc"] <= 1.0


def test_few_shot_curve():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((300, 6)); y = (X[:, 0] > 0).astype(int)
    curve = linear_probe.few_shot_curve(X[:200], y[:200], X[200:], y[200:], "classification", [0, 1])
    assert set(curve).issubset({1, 5, 10, 50})
    for k, m in curve.items():
        assert "balanced_acc_mean" in m


def test_sleep_label_map_merges_n3():
    assert labels._SLEEP_MAP["Sleep stage 3"] == "N3"
    assert labels._SLEEP_MAP["Sleep stage 4"] == "N3"
    assert labels._SLEEP_MAP["Sleep stage R"] == "REM"
