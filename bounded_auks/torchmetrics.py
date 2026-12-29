"""TorchMetrics implementations of the paper's ROC-based metrics."""

from typing import Any

import torch
from torch import Tensor
from torchmetrics.classification import BinaryROC
from torchmetrics.utilities.compute import auc
from torchmetrics.utilities.data import dim_zero_cat

from ._bounds import _validate_params, estimate_bounds

__all__ = ["AUKS", "BoundedAUKS"]


class _ScoreROC(BinaryROC):
    higher_is_better = True

    def __init__(self, **kwargs: Any) -> None:
        # The paper uses every distinct threshold, not a fixed threshold grid.
        super().__init__(thresholds=None, normalization="sigmoid", **kwargs)

    def update(self, preds: Tensor, target: Tensor) -> None:
        """Accumulate scores and binary labels, allowing singleton channels."""
        if not preds.numel() or not target.numel():
            raise ValueError("Scores and labels must not be empty.")
        if preds.squeeze().shape != target.squeeze().shape:
            raise ValueError("Scores and labels must match in shape except for singleton axes.")
        if preds.is_complex() or target.is_complex():
            raise ValueError("Scores and labels must contain real numeric values.")
        if not torch.isfinite(preds).all():
            raise ValueError("Scores must contain only finite values.")
        if not ((target == 0) | (target == 1)).all():
            raise ValueError("Labels must contain only 0 and 1.")
        if not preds.is_floating_point() or preds.dtype == torch.bfloat16:
            preds = preds.float()
        super().update(preds.detach().reshape(-1), target.reshape(-1).long())


class AUKS(_ScoreROC):
    """AUKS@100% across all batches, using TorchMetrics argument order."""

    def compute(self) -> Tensor:
        """Integrate signed KS over min-max normalized ROC thresholds."""
        fpr, tpr, thresholds = super().compute()
        span = thresholds.max() - thresholds.min()
        if span <= 0:
            return thresholds.new_zeros(())
        normalized = (thresholds - thresholds.min()) / span
        return auc(normalized, tpr - fpr, reorder=True)


def _bounded_area(thresholds: Tensor, ks: Tensor, lower: float, upper: float) -> Tensor:
    order = torch.argsort(thresholds)
    thresholds, ks = thresholds[order], ks[order]

    # The experiments construct both endpoints in the default torch precision,
    # even when the observed thresholds have a different floating-point dtype.
    bounds = torch.tensor([lower, upper], device=thresholds.device)
    indices = torch.searchsorted(thresholds, bounds)
    # First threshold >= each bound; beyond the largest threshold KS is zero.
    endpoints = torch.cat((ks, ks.new_zeros(1)))[indices]
    width = upper - lower
    if width <= 1e-9:
        return endpoints[0]

    inside = (thresholds >= lower) & (thresholds <= upper)
    x = torch.cat((bounds[:1], thresholds[inside], bounds[1:]))
    y = torch.cat((endpoints[:1], ks[inside], endpoints[1:]))
    return auc(x, y, reorder=True) / width


class BoundedAUKS(_ScoreROC):
    """Pool scores before estimating the MAD and EVT bounds once per evaluation."""

    def __init__(self, *, alpha: float = 2.0, q: float = 0.01, **kwargs: Any) -> None:
        _validate_params(alpha, q)
        super().__init__(**kwargs)
        self.alpha = alpha
        self.q = q

    def compute(self) -> Tensor:
        """Integrate the signed KS curve between the estimated bounds."""
        fpr, tpr, thresholds = super().compute()
        preds, target = dim_zero_cat(self.preds), dim_zero_cat(self.target)
        normal = preds[target == 0]
        if not normal.numel():
            return torch.tensor(0.0, device=preds.device)
        lower, upper = estimate_bounds(normal, alpha=self.alpha, q=self.q)
        result = _bounded_area(thresholds, tpr - fpr, lower, upper)
        return result.to(torch.get_default_dtype())
