import numpy as np
import pandas as pd

from src import drift as DR
from src import fairness as FA
from src import validation as V


def test_psi_zero_for_same_distribution():
    rng = np.random.default_rng(0)
    x = rng.normal(size=5000)
    assert DR.psi_num(x, x) < 1e-6
    assert DR.psi_num(x, x + 1.0) > 0.25


def test_ece_perfect_calibration_small():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.01, 0.99, 50000)
    y = rng.binomial(1, p)
    assert V.ece(y, p) < 0.01


def test_delong_identical_models():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 2000)
    p = rng.uniform(size=2000)
    r = V.delong(y, p, p)
    assert abs(r["diff"]) < 1e-12


def test_prior_shift_adjust_identity():
    p = np.array([0.1, 0.5, 0.9])
    assert np.allclose(V.prior_shift_adjust(p, 0.2, 0.2), p)


def test_disparity_reference_ratio_one():
    gm = pd.DataFrame({"group": ["a", "b"], "n": [100, 50], "flag_rate": [0.2, 0.4], "tpr": [0.7, 0.8], "fpr": [0.1, 0.2],
                       "ppv": [0.5, 0.5], "mean_pd": [0.2, 0.3], "base_rate": [0.2, 0.3]})
    d = FA.disparities(gm)
    assert d.loc[d.group == "a", "di_ratio_acceptance"].iloc[0] == 1.0
    assert np.isclose(d.loc[d.group == "b", "di_ratio_acceptance"].iloc[0], 0.6 / 0.8)


def test_page_hinkley_detects_shift():
    x = np.r_[np.zeros(20), np.full(20, 0.2)]
    assert DR.page_hinkley(x, delta=0.005, lam=0.1)
