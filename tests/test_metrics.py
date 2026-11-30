import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from conj.metrics import ece, threshold_for_sensitivity, sens_spec, bland_altman, bootstrap, classification_metrics, calibration_slope_intercept

def test_ece_perfect():
    rng = np.random.default_rng(0); p = rng.uniform(size=20000); y = rng.uniform(size=20000) < p
    assert ece(y, p) < 0.02

def test_threshold_hits_target():
    rng = np.random.default_rng(1); y = rng.integers(0, 2, 500); p = np.clip(y * 0.3 + rng.uniform(size=500), 0, 1)
    t = threshold_for_sensitivity(y, p, 0.9); s, _ = sens_spec(y, p, t); assert s >= 0.9

def test_bland_altman_bias():
    t = np.linspace(8, 16, 100); r = bland_altman(t, t + 0.5); assert abs(r["bias"] - 0.5) < 1e-9

def test_calibration_slope_identity():
    rng = np.random.default_rng(2); p = rng.uniform(0.05, 0.95, 20000); y = rng.uniform(size=20000) < p
    a, b = calibration_slope_intercept(y, p); assert abs(b - 1) < 0.1 and abs(a) < 0.1

def test_bootstrap_groups_ci_contains_point():
    rng = np.random.default_rng(3); y = rng.integers(0, 2, 300); p = np.clip(y * 0.4 + rng.uniform(size=300) * 0.6, 0, 1)
    g = np.repeat(np.arange(150), 2)
    r = bootstrap(lambda a, b: {"auroc": classification_metrics(a, b)["auroc"]}, y, p, groups=g, n_boot=200)
    pt, lo, hi = r["auroc"]; assert lo <= pt <= hi
