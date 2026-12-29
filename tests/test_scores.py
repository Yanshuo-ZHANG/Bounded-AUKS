from itertools import pairwise

import numpy as np
import pytest
from scipy.stats import genpareto

from bounded_auks import auks_score, bounded_auks_score, estimate_bounds


def empirical_integral(labels, scores, lower, upper):
    """Independent reference: integrate TPR - FPR one step at a time."""
    knots = np.unique(np.r_[lower, scores[(scores > lower) & (scores < upper)], upper])
    area = 0.0
    for left, right in pairwise(knots):
        positive = scores > left
        area += (right - left) * (positive[labels].mean() - positive[~labels].mean())
    return area / (upper - lower)


def test_paper_defaults_and_normal_only_bounds():
    normal = np.random.default_rng(17).lognormal(size=500)
    scores = np.r_[normal, 1.0, 3.0, 20.0]
    labels = np.arange(scores.size) >= normal.size
    median = np.median(normal)
    lower = median + 2 * np.median(abs(normal - median))
    u = np.percentile(normal, 90)
    excess = normal[normal > u] - u
    xi, _, sigma = genpareto.fit(excess / excess.max(), floc=0)
    sigma *= excess.max()
    upper = u + sigma / xi * ((0.01 * normal.size / excess.size) ** -xi - 1)
    assert estimate_bounds(normal) == pytest.approx((lower, upper))
    expected = empirical_integral(labels, scores, lower, upper)
    assert bounded_auks_score(labels, scores) == pytest.approx(expected)
    assert bounded_auks_score(labels, scores, alpha=2, q=0.01) == pytest.approx(expected)


def test_parameters_control_separate_bounds():
    normal = np.random.default_rng(1).exponential(size=300)
    low, high = estimate_bounds(normal)
    lower, same_high = estimate_bounds(normal, alpha=1)
    same_low, higher = estimate_bounds(normal, q=0.005)
    assert lower < low == same_low
    assert higher > high == same_high
    labels = np.arange(320) >= 300
    scores = np.r_[normal, np.linspace(0, 6, 20)]
    assert bounded_auks_score(labels, scores, alpha=1, q=0.005) == pytest.approx(
        empirical_integral(labels, scores, lower, higher)
    )


def test_small_score_units_do_not_distort_tail_fit():
    normal = np.random.default_rng(42).exponential(size=500)
    expected = np.array(estimate_bounds(normal)) * 1e-10
    np.testing.assert_allclose(estimate_bounds(normal * 1e-10), expected, rtol=1e-4)


def test_inputs_not_mutated():
    scores = np.array([0.0, 0.25, 0.75, 2.0])
    scores.flags.writeable = False
    assert bounded_auks_score([0, 0, 1, 1], scores) == 1.0
    np.testing.assert_array_equal(scores, [0.0, 0.25, 0.75, 2.0])


def test_exact_step_integral_with_ties_and_raw_scores():
    scores = np.array([-1, 0, 0, 1, 4, 0, 1, 3, 5])
    labels = np.arange(9) >= 5
    assert estimate_bounds(scores[~labels], alpha=1) == (1, 4)
    expected = empirical_integral(labels, scores, 1, 4)
    assert bounded_auks_score(labels, scores, alpha=1) == pytest.approx(expected)
    assert auks_score(labels, scores) == pytest.approx(empirical_integral(labels, scores, -1, 5))
    assert auks_score(labels, scores * 3 + 12) == pytest.approx(auks_score(labels, scores))


def test_pixel_and_singleton_dimensions():
    masks = np.array([[[0, 0], [0, 0]], [[0, 1], [1, 1]]], dtype=bool)
    maps = np.array([0, 0, 0, 0, 4, 0, 2, 4]).reshape(2, 1, 2, 2)
    assert bounded_auks_score(masks, maps) == pytest.approx(0.3)
    assert auks_score(masks, maps) == pytest.approx(0.3)
    assert bounded_auks_score([0, 1], [[0.1], [0.2]]) == 1.0


@pytest.mark.parametrize("metric", [auks_score, bounded_auks_score])
def test_separation_constant_and_identical_distributions(metric):
    assert metric([0, 0, 1, 1], [0, 0, 1, 1]) == 1.0
    assert metric([0, 1], [3, 3]) == 0.0
    assert metric([0, 0, 1, 1], [0, 1, 0, 1]) == 0.0
    assert metric([0, 0, 0, 0, 1], [0, 0, 0, 1, -1]) < 0


def test_coincident_bounds_use_strict_threshold():
    assert estimate_bounds([0, 1, 2]) == (3, 3)
    assert bounded_auks_score([0, 0, 0, 1, 1], [0, 1, 2, 3, 4]) == 0.5


@pytest.mark.parametrize("metric", [auks_score, bounded_auks_score])
@pytest.mark.parametrize(
    "labels, scores, message",
    [
        ([], [], "empty"),
        ([0, 1], [0], "shape"),
        ([[0, 1], [1, 1]], [0, 0, 1, 1], "shape"),
        ([0, 0], [0, 1], "both"),
        ([1, 1], [0, 1], "both"),
        ([0, 255], [0, 1], "0 and 1"),
        ([0, 0.5], [0, 1], "0 and 1"),
        ([0, 1], [0, np.nan], "finite"),
        ([0, 1], [0, np.inf], "finite"),
        ([0, 1], ["low", "high"], "numeric"),
    ],
)
def test_invalid_data(metric, labels, scores, message):
    with pytest.raises(ValueError, match=message):
        metric(labels, scores)


@pytest.mark.parametrize("alpha", [-1, np.nan, np.inf, True, "2"])
def test_invalid_alpha(alpha):
    with pytest.raises(ValueError, match="alpha"):
        bounded_auks_score([0, 1], [0, 1], alpha=alpha)


@pytest.mark.parametrize("q", [0, -1, 1, np.nan, np.inf, False, "0.01"])
def test_invalid_q(q):
    with pytest.raises(ValueError, match="q"):
        estimate_bounds([0, 1], q=q)


def test_tail_probability_and_exponential_limit(monkeypatch):
    normal = np.arange(100)
    with pytest.raises(ValueError, match="exceedance"):
        estimate_bounds(normal, q=0.2)
    monkeypatch.setattr(genpareto, "fit", lambda data, floc: (0, 0, 2 / (99 - 89.1)))
    assert estimate_bounds(normal, alpha=0) == pytest.approx((49.5, 89.1 + 2 * np.log(10)))


def test_fit_failure_is_visible(monkeypatch):
    def fail(data, floc):
        raise RuntimeError("fit failed")

    monkeypatch.setattr(genpareto, "fit", fail)
    with pytest.warns(RuntimeWarning, match="maximum"):
        assert estimate_bounds(np.arange(100), alpha=0) == (49.5, 99)
