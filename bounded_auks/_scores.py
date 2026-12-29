"""Exact empirical integrals of the signed KS curve."""

import warnings
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import genpareto


def _validate_params(alpha: float, q: float) -> None:
    if not isinstance(alpha, Real) or isinstance(alpha, bool) or not (0 <= alpha < np.inf):
        raise ValueError("alpha must be a finite, non-negative number.")
    if not isinstance(q, Real) or not (0 < q < 1):
        raise ValueError("q must be a probability strictly between 0 and 1.")


def _array(values: ArrayLike, name: str) -> np.ndarray:
    if hasattr(values, "detach"):  # PyTorch tensors, without importing torch.
        values = values.detach().cpu()
        if values.is_floating_point() and values.element_size() < 4:
            values = values.float()  # NumPy does not support torch.bfloat16.
        values = values.numpy()
    array = np.asarray(values)
    if not array.size:
        raise ValueError(f"{name} must not be empty.")
    if array.dtype.kind not in "buif":
        raise ValueError(f"{name} must contain real numeric values.")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values.")
    return array.squeeze()


def _split(y_true: ArrayLike, y_score: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    labels = _array(y_true, "y_true")
    scores = _array(y_score, "y_score")
    if labels.shape != scores.shape:
        raise ValueError("y_true and y_score must have the same shape except for singleton axes.")
    if not ((labels == 0) | (labels == 1)).all():
        raise ValueError("y_true must contain only 0 and 1.")
    mask = labels.astype(bool, copy=False)
    if not mask.any() or mask.all():
        raise ValueError("y_true must contain both normal (0) and anomalous (1) samples.")
    return scores[~mask].astype(float, copy=False), scores[mask].astype(float, copy=False)


def _evt_upper(normal: np.ndarray, q: float) -> float:
    u = np.percentile(normal, 90)
    excess = normal[normal > u] - u
    if excess.size < 5:
        return float(normal.max())
    rate = excess.size / normal.size
    if q > rate:
        raise ValueError(f"q must not exceed the observed tail exceedance rate ({rate:g}).")

    try:
        # Fit in dimensionless units: the optimizer uses absolute tolerances.
        unit = excess.max()
        excess /= unit
        shape, _, scale = genpareto.fit(excess, floc=0)
        # The inverse survival function also handles the exponential limit at shape=0.
        upper = u + unit * genpareto.isf(q / rate, shape, scale=scale)
        if np.isfinite(upper) and upper >= u:
            return float(upper)
    except (ValueError, RuntimeError, ArithmeticError):
        pass
    warnings.warn(
        "EVT fit failed; using the maximum normal score as the upper bound.",
        RuntimeWarning,
        stacklevel=3,
    )
    return float(normal.max())


def estimate_bounds(
    normal_scores: ArrayLike, *, alpha: float = 2.0, q: float = 0.01
) -> tuple[float, float]:
    """Return the lower and upper bounds in the input score units.

    Pass only normal scores. The lower bound is median + alpha * unscaled
    MAD. The upper bound is a POT-GPD estimate at tail probability q, or
    the normal maximum when fewer than five exceedances are available.
    If the estimated upper bound is below the lower bound, return the lower bound twice.
    """
    _validate_params(alpha, q)
    normal = _array(normal_scores, "normal_scores").astype(float, copy=False).ravel()
    median = np.median(normal)
    lower = float(median + alpha * np.median(np.abs(normal - median)))
    if not np.isfinite(lower):
        raise ValueError("Lower bound is not finite; rescale the scores or reduce alpha.")
    return lower, max(lower, _evt_upper(normal, q))


def _mean_gap(normal: np.ndarray, anomaly: np.ndarray, lower: float, upper: float) -> float:
    if lower == upper:
        return float((anomaly > lower).mean() - (normal > lower).mean())

    # Each score contributes the fraction of [lower, upper] below it.
    # _split returns private arrays, so clipping in place saves memory on pixel maps.
    def contribution(scores: np.ndarray) -> float:
        np.clip(scores, lower, upper, out=scores)
        scores -= lower
        scores /= upper - lower
        return float(scores.mean())

    return contribution(anomaly) - contribution(normal)


def bounded_auks_score(
    y_true: ArrayLike, y_score: ArrayLike, *, alpha: float = 2.0, q: float = 0.01
) -> float:
    """Compute Bounded AUKS over all supplied samples or pixels.

    y_true contains 0 (normal) and 1 (anomaly); larger finite y_score
    values indicate stronger anomalies. alpha controls the MAD-based lower
    bound and q controls the EVT-based upper bound. Return the mean signed
    TPR - FPR in [-1, 1]. When the bounds coincide, use the strict score > lower rule.
    """
    normal, anomaly = _split(y_true, y_score)
    lower, upper = estimate_bounds(normal, alpha=alpha, q=q)
    return _mean_gap(normal, anomaly, lower, upper)


def auks_score(y_true: ArrayLike, y_score: ArrayLike) -> float:
    """Return full-range AUKS after joint min-max normalization (AUKS@100%).

    Use 0 for normal samples and 1 for anomalies, with higher scores for
    anomalies. The signed result is in [-1, 1], or zero for constant scores.
    """
    normal, anomaly = _split(y_true, y_score)
    lower = min(normal.min(), anomaly.min())
    upper = max(normal.max(), anomaly.max())
    return _mean_gap(normal, anomaly, lower, upper)
