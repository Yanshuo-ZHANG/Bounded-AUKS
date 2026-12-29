"""Array-like front ends to the same metrics used for batched evaluation."""

import numpy as np
import torch
from numpy.typing import ArrayLike
from torch import Tensor

from .torchmetrics import AUKS, BoundedAUKS


def _tensor(values: ArrayLike | Tensor, name: str) -> Tensor:
    if isinstance(values, Tensor):
        return values.detach()
    array = np.asarray(values)
    if array.dtype.kind not in "buif":
        raise ValueError(f"{name} must contain real numeric values.")
    if not array.flags.writeable or any(stride < 0 for stride in array.strides):
        array = array.copy()
    return torch.as_tensor(array)


def _evaluate(
    metric: AUKS | BoundedAUKS, y_true: ArrayLike | Tensor, y_score: ArrayLike | Tensor
) -> float:
    preds = _tensor(y_score, "y_score")
    target = _tensor(y_true, "y_true").to(preds.device)
    metric.update(preds, target)
    return metric.compute().item()


def bounded_auks_score(
    y_true: ArrayLike | Tensor, y_score: ArrayLike | Tensor, *, alpha: float = 2.0, q: float = 0.01
) -> float:
    """Compute the paper's Bounded AUKS for one set of samples or pixels.

    Use labels 0 (normal) and 1 (anomaly). Larger scores indicate anomalies.
    alpha controls the MAD-based lower bound and q the EVT-based upper bound.
    If any score is outside [0, 1], BinaryROC applies sigmoid to the entire input.
    """
    return _evaluate(BoundedAUKS(alpha=alpha, q=q, sync_on_compute=False), y_true, y_score)


def auks_score(y_true: ArrayLike | Tensor, y_score: ArrayLike | Tensor) -> float:
    """Compute AUKS@100% by trapezoidal integration over normalized ROC thresholds.

    Use labels 0 (normal) and 1 (anomaly) and the same scores as for Bounded AUKS.
    """
    return _evaluate(AUKS(sync_on_compute=False), y_true, y_score)
