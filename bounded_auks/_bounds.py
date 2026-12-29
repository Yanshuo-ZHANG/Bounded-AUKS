"""Normal-score bounds used in the Bounded AUKS experiments."""

from numbers import Real

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import genpareto
from torch import Tensor, bfloat16


def _validate_params(alpha: float, q: float) -> None:
    if not isinstance(alpha, Real) or isinstance(alpha, bool) or not (0 <= alpha < np.inf):
        raise ValueError("alpha must be a finite, non-negative number.")
    if not isinstance(q, Real) or not (0 < q < 1):
        raise ValueError("q must be a probability strictly between 0 and 1.")


def _evt_upper(normal: np.ndarray, q: float) -> float:
    u = np.percentile(normal, 90)
    excess = normal[normal > u] - u
    if excess.size < 5:
        return float(normal.max())

    try:
        # Fit the unscaled excesses in the original prediction precision.
        shape, _, scale = genpareto.fit(excess, floc=0)
        ratio = q * normal.size / excess.size
        if abs(shape) < 1e-9:
            return float(u - scale * np.log(ratio))
        return float(u + (scale / shape) * (ratio ** (-shape) - 1))
    except Exception:
        # The experimental protocol falls back to the maximum on any fit failure.
        return float(normal.max())


def estimate_bounds(
    normal_scores: ArrayLike | Tensor, *, alpha: float = 2.0, q: float = 0.01
) -> tuple[float, float]:
    """Return the experimental lower and upper bounds from normal scores only.

    Pass the normal predictions on the same scale used by the ROC, after any
    sigmoid conversion. alpha multiplies the MAD and q sets the EVT tail risk.
    """
    _validate_params(alpha, q)
    if isinstance(normal_scores, Tensor):
        normal_scores = normal_scores.detach().cpu()
        if normal_scores.dtype == bfloat16:
            normal_scores = normal_scores.float()
        normal_scores = normal_scores.numpy()
    normal = np.asarray(normal_scores).ravel()
    if not normal.size or normal.dtype.kind not in "buif" or not np.isfinite(normal).all():
        raise ValueError("normal_scores must be nonempty and contain only finite numbers.")
    if normal.dtype.kind != "f":
        normal = normal.astype(np.float32)
    if normal.size == 1:
        return float(normal[0]), float(normal[0])

    median = np.median(normal)
    mad = np.median(np.abs(normal - median))
    if mad < 1e-9:
        q1, q3 = np.percentile(normal, [25, 75])
        if q3 - q1 > 1e-9:
            mad = (q3 - q1) * 0.5
        else:
            std = np.std(normal)
            mad = std if std > 1e-9 else 1e-6

    lower = median + alpha * mad
    upper = _evt_upper(normal, q)
    if upper <= lower:
        upper = lower + 1e-6
    return float(lower), float(upper)
