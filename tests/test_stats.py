import numpy as np
import pytest

from src.common.stats import bootstrap_ci, mcnemar, paired_bootstrap_diff_ci


def _pairs(n_a_only: int, n_b_only: int, n_both: int = 5, n_neither: int = 3) -> tuple[np.ndarray, np.ndarray]:
    a = [1] * n_a_only + [0] * n_b_only + [1] * n_both + [0] * n_neither
    b = [0] * n_a_only + [1] * n_b_only + [1] * n_both + [0] * n_neither
    return np.array(a, bool), np.array(b, bool)


def test_mcnemar_exact_matches_hand_computed_binomial():
    # 10 vs 2 discordant: p = 2 * P(X <= 2 | n=12, 0.5) = 2 * (1 + 12 + 66) / 4096
    r = mcnemar(*_pairs(10, 2), method="exact")
    assert (r.n_a_only, r.n_b_only) == (10, 2)
    assert r.p_value == pytest.approx(158 / 4096)


def test_mcnemar_chi2_cc_matches_hand_computed():
    r = mcnemar(*_pairs(10, 2), method="chi2_cc")
    assert r.statistic == pytest.approx(49 / 12)
    assert r.p_value == pytest.approx(0.04331, abs=1e-4)


def test_mcnemar_is_symmetric_and_ignores_concordant_pairs():
    p1 = mcnemar(*_pairs(7, 3, n_both=0, n_neither=0)).p_value
    p2 = mcnemar(*_pairs(3, 7, n_both=50, n_neither=40)).p_value
    assert p1 == pytest.approx(p2)


def test_mcnemar_no_discordant_pairs_gives_p_one():
    a = np.array([1, 0, 1], bool)
    assert mcnemar(a, a).p_value == 1.0
    assert mcnemar(a, a, method="chi2_cc").p_value == 1.0


def test_mcnemar_rejects_bad_input():
    with pytest.raises(ValueError):
        mcnemar(np.ones(3, bool), np.ones(4, bool))
    with pytest.raises(ValueError):
        mcnemar(np.ones(3, bool), np.ones(3, bool), method="bogus")  # type: ignore[arg-type]


def test_bootstrap_ci_brackets_mean_and_is_deterministic():
    x = np.random.default_rng(1).normal(2.0, 1.0, size=200)
    ci = bootstrap_ci(x, n_resamples=2000, seed=3)
    assert ci.low < ci.point < ci.high
    assert ci.point == pytest.approx(x.mean())
    assert 1.6 < ci.low and ci.high < 2.4
    assert ci == bootstrap_ci(x, n_resamples=2000, seed=3)


def test_bootstrap_ci_chunking_does_not_change_result():
    x = np.arange(30, dtype=float)
    assert bootstrap_ci(x, n_resamples=500, chunk=7) == bootstrap_ci(x, n_resamples=500, chunk=500)


def test_paired_bootstrap_detects_consistent_shift():
    rng = np.random.default_rng(0)
    base = rng.normal(size=300)
    ci = paired_bootstrap_diff_ci(base + 0.5 + rng.normal(0, 0.05, 300), base, n_resamples=2000)
    assert ci.point == pytest.approx(0.5, abs=0.02)
    assert ci.low > 0.4 and ci.high < 0.6


def test_paired_bootstrap_identical_inputs_give_zero_width():
    x = np.linspace(0, 1, 50)
    ci = paired_bootstrap_diff_ci(x, x, n_resamples=200)
    assert (ci.point, ci.low, ci.high) == (0.0, 0.0, 0.0)
