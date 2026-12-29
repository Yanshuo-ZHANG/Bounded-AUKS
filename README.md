# Bounded AUKS

[Paper (arXiv:2611.04754)](https://arxiv.org/abs/2611.04754) · [Citation](#citation) · [中文说明](README.zh-CN.md)

**How well does a detector separate anomalies from normal samples at plausible
decision thresholds?** Bounded AUKS estimates the lower and upper bounds
from normal scores alone. It then averages the signed difference between
the true and false positive rates (TPR − FPR) over all thresholds within
these bounds. Unlike AUROC, it is sensitive to the spacing of scores, not
just their ranking.

Use the same functions for image-level detection and pixel-level localization.
The core package needs only NumPy and SciPy. PyTorch and Anomalib are not required.

## Install

Python 3.10 or later, from a checkout of this repository:

```bash
python -m pip install .
```

Or install directly from GitHub:

```bash
python -m pip install "git+https://github.com/Yanshuo-ZHANG/Bounded-AUKS.git"
```

## Quick start

```python
import numpy as np
from bounded_auks import bounded_auks_score, auks_score, estimate_bounds

rng = np.random.default_rng(42)
y_true = np.repeat([0, 1], [1000, 100])
y_score = np.r_[rng.exponential(1, 1000), rng.exponential(1, 100) + 3]

print(round(bounded_auks_score(y_true, y_score), 4))  # approximately 0.6500
print(round(auks_score(y_true, y_score), 4))          # 0.3864

# Estimate the lower and upper bounds using the paper's default hyperparameters.
lower, upper = estimate_bounds(y_score[y_true == 0])
print(round(lower, 3), round(upper, 3))                # approximately 1.654 4.674

# Adjust alpha for the lower bound and q for the upper bound.
score = bounded_auks_score(y_true, y_score, alpha=1.5, q=0.005)
```

- **Labels:** `0` means normal, `1` means anomalous. Both classes must be present
  in the evaluation set. For a 0/255 mask, use `mask > 0` first.
- **Scores:** pass finite, continuous scores with larger values indicating
  stronger anomalies. Raw scores are accepted. No sigmoid or per-image
  normalization is applied. Nonlinear transformations can change the metric.
- **Shapes:** supply matching arrays or tensors, ignoring singleton axes.
  For example, `(N,)` and `(N, 1)`, or `(N, H, W)` and `(N, 1, H, W)`.
  All elements are pooled. Invalid inputs raise `ValueError`.
- **Result:** both functions return a Python `float` in `[-1, 1]`. Higher is
  better. A negative value means FPR exceeds TPR on average. Zero means zero
  average gap, not necessarily identical distributions.

### Pixel-level evaluation

```python
import numpy as np
from bounded_auks import bounded_auks_score

masks = np.array([[[0, 0], [0, 0]], [[0, 1], [1, 1]]])
maps = np.array([[[0, 0], [0, 0]], [[4, 0], [2, 4]]])
print(round(bounded_auks_score(masks, maps), 2))  # 0.30
```

This tiny example uses the small-sample fallback below. For the paper protocol,
pool **all test pixels for each category**, including normal pixels in defective
images. Compute one score per category, then average category scores. Do not
average batch scores: the bounds and class proportions can differ by batch.

### PyTorch and TorchMetrics

The functions above also accept PyTorch tensors, including CUDA tensors. They
detach inputs and evaluate on CPU. For `update`, `compute` and `reset`, install
the optional adapter with `python -m pip install ".[torch]"` from the checkout.

```python
import torch
from bounded_auks.torchmetrics import BoundedAUKS  # or AUKS

metric = BoundedAUKS(alpha=2.0, q=0.01, compute_on_cpu=True)
# TorchMetrics takes (preds, target), the reverse of the function API.
metric.update(torch.tensor([0.1, 0.1]), torch.tensor([0, 0]))
metric.update(torch.tensor([0.7, 0.9]), torch.tensor([1, 1]))
print(metric.compute().item())  # 1.0
metric.reset()
```

Individual batches may contain just one class. The adapter stores all scores
and labels until reset, so memory grows with the number of samples or pixels.
The metric is for evaluation, not a differentiable loss.

## Definition and parameters

For threshold $t$, predict an anomaly when $s > t$. Given bounds $L<U$,

$$
\mathrm{Bounded\ AUKS} =
\frac{1}{U-L}\int_L^U \bigl(\mathrm{TPR}(t)-\mathrm{FPR}(t)\bigr)\,dt.
$$

Only **normal** test scores determine the bounds. Anomaly labels are still
needed to evaluate the gap. `estimate_bounds(normal_scores, *, alpha=2.0, q=0.01)`
returns `(L, U)` and takes the same parameters as `bounded_auks_score`.

| Parameter | Paper default | Effect |
| --- | ---: | --- |
| `alpha` | `2.0` | Non-negative multiplier in $L=\mathrm{median}(s_0)+\alpha\,\mathrm{MAD}(s_0)$. MAD is the unscaled median absolute deviation. Larger values raise the lower bound when MAD is positive. |
| `q` | `0.01` | Nominal upper-tail probability, not a percentile or a hard FPR guarantee. Smaller values move the EVT upper bound farther into the tail. |

For the upper bound, take the 90th percentile $u$ of normal scores, then fit a
generalized Pareto distribution (GPD, location fixed at zero) to the strictly
positive excesses $s_0-u$. With observed exceedance rate $r$, the estimate is
$U=u+\mathrm{GPD.isf}(q/r)$, where `isf` is the inverse survival function.
Use $0<q<1$ and, when fitting, $q\le r$ (usually $r\approx0.1$).

- With fewer than five excesses, the normal maximum replaces the EVT estimate;
  changing `q` then has no effect. A failed fit uses the same fallback with a warning.
- If $U\le L$, the effective bounds are `(L, L)`. The result is
  $\mathrm{TPR}(L)-\mathrm{FPR}(L)$ using the strict threshold rule.
  For constant normal scores, this is the fraction of anomalies above that constant.
- `auks_score(y_true, y_score)` is **AUKS@100%**: it uses the joint observed
  minimum and maximum instead, equivalent to global min-max normalization.
  Constant scores give zero.

### Numerical notes

The implementation integrates the empirical step curve exactly. Each score
contributes $\mathrm{clip}((s-L)/(U-L),0,1)$ to its class mean. Subtracting
the normal mean from the anomaly mean gives the integral above without sorting
a full ROC curve. The GPD fit is performed on rescaled excesses for numerical
stability and converted back to the input units.

The original Anomalib experiments used trapezoidal integration, additional
scale fallbacks for zero MAD, and a small positive width for inverted bounds.
Results can differ, especially for sparse, tied or degenerate scores. The
paper settings correspond to `k1=2`, `upper_method="evt"`, `risk_q=0.01` in
that prototype, not its old constructor defaults.

## Development

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

Install `".[test,torch]"` to include the optional TorchMetrics tests.

## Citation

If you use Bounded AUKS in your research, please cite
[our paper on arXiv](https://arxiv.org/abs/2611.04754).

```bibtex
@misc{zhang2026boundedauksnovelevaluation,
  title         = {Bounded AUKS: A Novel Evaluation Metric for Anomaly Detection via Bounded Area Under the Kolmogorov--Smirnov Curve},
  author        = {Yanshuo Zhang and Juan Du},
  year          = {2026},
  eprint        = {2611.04754},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.04754},
}
```

## License

[Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attribution.
