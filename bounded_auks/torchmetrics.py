"""Optional PyTorch metrics. Install the 'torch' extra to use this module."""

from typing import Any

import torch
from torch import Tensor
from torchmetrics import Metric
from torchmetrics.utilities.data import dim_zero_cat

from ._scores import _validate_params, auks_score, bounded_auks_score

__all__ = ["AUKS", "BoundedAUKS"]


class AUKS(Metric):
    """Full-range AUKS across all batches, using TorchMetrics argument order."""

    higher_is_better = True
    is_differentiable = False
    full_state_update = False

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.add_state("preds", default=[], dist_reduce_fx="cat")
        self.add_state("target", default=[], dist_reduce_fx="cat")

    def update(self, preds: Tensor, target: Tensor) -> None:
        """Accumulate scores and binary labels, allowing singleton channels."""
        if preds.squeeze().shape != target.squeeze().shape:
            raise ValueError("preds and target must have the same shape except for singleton axes.")
        self.preds.append(preds.detach().reshape(-1))
        self.target.append(target.detach().reshape(-1))

    def _score(self, target: Tensor, preds: Tensor) -> float:
        return auks_score(target, preds)

    def compute(self) -> Tensor:
        """Evaluate on CPU and return a scalar tensor on the metric device."""
        value = self._score(dim_zero_cat(self.target), dim_zero_cat(self.preds))
        return torch.tensor(value, device=self.device, dtype=self.dtype)


class BoundedAUKS(AUKS):
    """Pool scores before computing the MAD and EVT bounds once per evaluation."""

    def __init__(self, *, alpha: float = 2.0, q: float = 0.01, **kwargs: Any) -> None:
        _validate_params(alpha, q)
        super().__init__(**kwargs)
        self.alpha = alpha
        self.q = q

    def _score(self, target: Tensor, preds: Tensor) -> float:
        return bounded_auks_score(target, preds, alpha=self.alpha, q=self.q)
