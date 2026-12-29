import pytest
import torch

from bounded_auks import auks_score, bounded_auks_score
from bounded_auks.torchmetrics import AUKS, BoundedAUKS


@pytest.mark.parametrize(
    "metric_type, score, params",
    [(AUKS, auks_score, {}), (BoundedAUKS, bounded_auks_score, {"alpha": 1.0, "q": 0.02})],
)
def test_pool_batches_then_reset(metric_type, score, params):
    metric = metric_type(**params)
    preds = torch.linspace(-3, 2, 120, requires_grad=True)
    target = torch.arange(120) >= 100
    metric.update(preds[:100, None], target[:100])
    metric.update(preds[100:], target[100:])
    expected = score(target, preds, **params)
    result = metric.compute()
    assert isinstance(result, torch.Tensor) and not result.requires_grad
    assert result.item() == pytest.approx(expected)
    metric.reset()
    assert metric(torch.tensor([0.0, 1.0]), torch.tensor([0, 1])).item() == 0.0


def test_torch_default_and_pixel_shapes():
    preds = torch.tensor([0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 2.0, 4.0]).reshape(2, 1, 2, 2)
    masks = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1]).reshape(2, 2, 2)
    metric = BoundedAUKS()
    assert (metric.alpha, metric.q) == (2, 0.01)
    assert metric(preds, masks).item() == pytest.approx(0.13333334)
    with pytest.raises(ValueError, match="shape"):
        metric.update(preds, masks.flatten())


def test_invalid_constructor():
    with pytest.raises(ValueError, match="alpha"):
        BoundedAUKS(alpha=-1)


def test_mixed_precision_scores():
    preds = torch.tensor([0.0, 0.5, 1.0], dtype=torch.bfloat16)
    target = torch.tensor([0, 1, 1])
    assert bounded_auks_score(target, preds) == 0.0
    assert AUKS()(preds, target).item() == 0.5


@pytest.mark.parametrize(
    "metric_type, score", [(AUKS, auks_score), (BoundedAUKS, bounded_auks_score)]
)
def test_sigmoid_is_applied_per_update(metric_type, score):
    logits = torch.tensor([-2.0, -0.5, 1.5])
    probabilities = torch.tensor([0.2, 0.4, 0.9])
    target = torch.tensor([0, 0, 1])
    metric = metric_type()
    metric.update(logits, target)
    metric.update(probabilities, target)
    expected = score(target.repeat(2), torch.cat([logits.sigmoid(), probabilities]))
    assert metric.compute().item() == expected
