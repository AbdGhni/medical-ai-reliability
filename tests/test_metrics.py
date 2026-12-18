import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from metrics import ece, conformal_threshold_lac, sets_lac, set_stats, sets_aps, conformal_threshold_aps  # noqa: E402


def test_ece_zero_for_perfect_calibration():
    probs = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert ece(probs, np.array([0, 1])) == 0


def _toy(n, k=4, seed=0):
    rng = np.random.RandomState(seed)
    logits = rng.randn(n, k) * 2
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    y = np.array([rng.choice(k, p=row) for row in p])  # labels drawn from the model: exchangeable
    return p, y


def test_lac_coverage_close_to_target():
    p, y = _toy(6000)
    q = conformal_threshold_lac(p[:3000], y[:3000], 0.1)
    st = set_stats(sets_lac(p[3000:], q), y[3000:], 4)
    assert 0.88 <= st["coverage"] <= 0.93


def test_aps_coverage_close_to_target():
    p, y = _toy(6000, seed=1)
    q = conformal_threshold_aps(p[:3000], y[:3000], 0.1, np.random.RandomState(0))
    st = set_stats(sets_aps(p[3000:], q, np.random.RandomState(1)), y[3000:], 4)
    assert 0.88 <= st["coverage"] <= 0.93
