import numpy as np
import pytest
from scipy.stats import genpareto

from bounded_auks import auks_score, bounded_auks_score, estimate_bounds


# Reference outputs from the paper's evaluation code, using float32 predictions.
@pytest.mark.parametrize(
    "params, lower, upper, expected",
    [
        ({}, 0.34570449590682983, 0.5489803218121538, 0.7567845582962036),
        ({"alpha": 1.5, "q": 0.005}, 0.305711567401886, 0.5938965026082819, 0.7354482412338257),
    ],
)
def test_experiment_reference(params, lower, upper, expected):
    rng = np.random.default_rng(42)
    scores = np.r_[rng.beta(2, 8, 1000), rng.beta(5, 3, 100)].astype(np.float32)
    labels = np.repeat([0, 1], [1000, 100])
    assert estimate_bounds(scores[:1000], **params) == pytest.approx((lower, upper))
    assert bounded_auks_score(labels, scores, **params) == pytest.approx(expected)
    assert auks_score(labels, scores) == pytest.approx(0.3904441297054291)


@pytest.mark.parametrize(
    "scores, n_normal, bounded, full",
    [
        # The lower bound is between ROC thresholds; the upper bound is observed.
        ([0, 0.1, 0.2, 0.3, 0.8, 0.25, 0.5, 0.9], 5, 0.34166667, 0.29),
        # Ties and a zero MAD, with IQR and standard deviation fallbacks respectively.
        ([0, 0, 0, 0.5, 0.9, 0.6, 0.7, 0.8], 5, 0.4, 0.3),
        ([0.1, 0.1, 0.1, 0.1, 0.6, 0.2, 0.7, 0.9], 5, 0.4666667, 0.5185185),
        # One normal score gives equal bounds. The ROC includes an initial point at 1.
        ([0.2, 0.8], 1, 0.0, 0.5),
        ([0, 0, 1, 1], 2, 0.0, 0.0),
        ([0.1, 0.1, 0.7, 0.9], 2, 1.0, 0.5277778),
        # Logits are transformed before estimating either bound.
        ([0, 0, 0, 0, 4, 0, 2, 4], 5, 0.13333334, 0.24083349),
    ],
)
def test_trapezoid_reference(scores, n_normal, bounded, full):
    labels = np.arange(len(scores)) >= n_normal
    preds = np.array(scores, dtype=np.float32)
    assert bounded_auks_score(labels, preds) == pytest.approx(bounded)
    assert auks_score(labels, preds) == pytest.approx(full)


def test_bounds_fallbacks():
    assert estimate_bounds([0.25]) == (0.25, 0.25)
    assert estimate_bounds([0.0, 0.0]) == pytest.approx((2e-6, 3e-6))
    assert estimate_bounds([0, 0, 0, 0.5, 0.9]) == (0.5, 0.9)
    assert estimate_bounds([0, 0, 0, 0, 0.5]) == pytest.approx((0.4, 0.5))
    assert estimate_bounds([0, 0.25, 0.5]) == pytest.approx((0.75, 0.750001))


def test_pixel_and_singleton_dimensions():
    masks = np.array([[[0, 0], [0, 0]], [[0, 1], [1, 1]]], dtype=bool)
    maps = np.array([0, 0.125, 0.25, 0.375, 0.75, 0.25, 0.5, 0.875]).reshape(2, 1, 2, 2)
    assert bounded_auks_score(masks, maps) == pytest.approx(0.3)
    assert auks_score(masks, maps) == pytest.approx(0.2625)


def test_single_class_matches_experiment():
    scores = np.array([0.1, 0.2, 0.4, 0.9], dtype=np.float32)
    with pytest.warns(UserWarning):
        assert bounded_auks_score([0] * 4, scores) == -0.25
        assert bounded_auks_score([1] * 4, scores) == 0.0


def test_inputs_not_mutated():
    scores = np.array([0.0, 0.25, 0.75, 2.0])
    scores.flags.writeable = False
    bounded_auks_score([0, 0, 1, 1], scores)
    np.testing.assert_array_equal(scores, [0.0, 0.25, 0.75, 2.0])


@pytest.mark.parametrize("metric", [auks_score, bounded_auks_score])
@pytest.mark.parametrize(
    "labels, scores, message",
    [
        ([], [], "empty"),
        ([0, 1], [0], "shape"),
        ([[0, 1], [1, 1]], [0, 0, 1, 1], "shape"),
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


def test_unscaled_excesses_and_exponential_limit(monkeypatch):
    normal = np.arange(100, dtype=np.float64)

    def fit(data, floc):
        assert floc == 0
        np.testing.assert_allclose(data, np.arange(90, 100) - 89.1)
        return 1e-11, 0, 2

    monkeypatch.setattr(genpareto, "fit", fit)
    assert estimate_bounds(normal, alpha=0) == pytest.approx((49.5, 89.1 + 2 * np.log(10)))
    assert estimate_bounds(normal, alpha=0, q=0.2) == pytest.approx((49.5, 89.1 - 2 * np.log(2)))


def test_fit_failure_uses_normal_maximum(monkeypatch):
    def fail(data, floc):
        raise RuntimeError("fit failed")

    monkeypatch.setattr(genpareto, "fit", fail)
    assert estimate_bounds(np.arange(100), alpha=0) == (49.5, 99)
