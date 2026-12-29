# Bounded AUKS

[Paper (arXiv:2611.04754)](https://arxiv.org/abs/2611.04754) · [Citation](#citation) · [中文说明](README.zh-CN.md)

**How well does a detector separate anomalies from normal samples at plausible
decision thresholds?** Bounded AUKS estimates the lower and upper bounds
from normal scores alone. It then averages the signed difference between
the true and false positive rates (TPR − FPR) over all thresholds within
these bounds. Unlike AUROC, it is sensitive to the spacing of scores, not
just their ranking.

Use the same functions for image-level detection and pixel-level localization.
Both the function API and the batched API use the paper's TorchMetrics ROC
and trapezoidal integration procedure.

## Install

Python 3.10 or later. The package uses NumPy, SciPy, PyTorch and TorchMetrics.
A GPU is not required.

```bash
python -m pip install "git+https://github.com/Yanshuo-ZHANG/Bounded-AUKS.git"
```

From a checkout, run `python -m pip install .`. To match the experimental
package versions, use Python 3.10 and `python -m pip install ".[paper]"`
in a fresh environment. This selects NumPy 2.1.2, SciPy 1.15.3, PyTorch 2.5.1
and TorchMetrics 1.8.1. For CPU-only installations, install the CPU build of
PyTorch 2.5.1 first.

## Quick start

```python
import numpy as np
from bounded_auks import bounded_auks_score, auks_score, estimate_bounds

rng = np.random.default_rng(42)
y_true = np.repeat([0, 1], [1000, 100])
y_score = np.r_[rng.beta(2, 8, 1000), rng.beta(5, 3, 100)].astype(np.float32)

# Paper defaults: alpha=2.0, q=0.01
print(bounded_auks_score(y_true, y_score))  # 0.7567845582962036
print(auks_score(y_true, y_score))          # 0.3904441297054291

# Estimate the lower and upper bounds from normal scores only.
lower, upper = estimate_bounds(y_score[y_true == 0])
print(lower, upper)  # approximately 0.3457045 and 0.5489803

# Adjust alpha for the lower bound and q for the upper bound.
score = bounded_auks_score(y_true, y_score, alpha=1.5, q=0.005)
```

- **Labels:** `0` means normal and `1` means anomalous. Evaluate on a set
  containing both classes. Convert a 0/255 mask with `mask > 0` first.
- **Scores:** pass continuous anomaly scores, higher for anomalies. Use
  `float32` scores in `[0, 1]` for the paper protocol. If any score is outside
  this range, `BinaryROC` applies sigmoid to **all** scores in that call or
  batch. For logits, apply sigmoid consistently before splitting into batches.
  `estimate_bounds` expects normal scores **after** this conversion.
- **Shapes:** lists, NumPy arrays and PyTorch tensors are supported. Shapes
  must match apart from singleton axes, e.g. `(N,)` and `(N, 1)`, or
  `(N, H, W)` and `(N, 1, H, W)`. All elements are pooled.
- **Result:** the functions return a Python `float`. Higher is better. A
  negative score indicates that FPR exceeds TPR on average.

### Pixel-level evaluation

```python
import numpy as np
from bounded_auks import bounded_auks_score

masks = np.array([[[0, 0], [0, 0]], [[0, 1], [1, 1]]])
maps = np.array([[[0, 0.125], [0.25, 0.375]],
                 [[0.75, 0.25], [0.5, 0.875]]], dtype=np.float32)
print(bounded_auks_score(masks, maps))  # approximately 0.30
```

This small example uses the normal maximum as the upper bound. For the
paper protocol, pool **all test pixels for each category**, including normal
pixels in defective images. Compute one score per category, then average
category scores. Do not average batch scores.

### PyTorch and TorchMetrics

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

Individual batches may contain only one class. Use `update` on each batch and
`compute` once at the end. The metrics retain predictions and labels until
`reset`. Use `compute_on_cpu=True` to store them on the CPU for large maps.
The GPD fit runs on CPU. These metrics are not differentiable losses.

## Definition and parameters

Bounded AUKS averages the signed KS curve between the lower bound $L$ and
upper bound $U$:

$$
\mathrm{Bounded\ AUKS} =
\frac{1}{U-L}\int_L^U \bigl(\mathrm{TPR}(t)-\mathrm{FPR}(t)\bigr)\,dt.
$$

Only normal scores determine the bounds. `estimate_bounds(normal_scores, *, alpha=2.0, q=0.01)`
returns `(L, U)` and accepts the same hyperparameters as `bounded_auks_score`.

| Parameter | Paper default | Meaning |
| --- | ---: | --- |
| `alpha` | `2.0` | Non-negative multiplier in $L=\mathrm{median}(s_0)+\alpha\,\mathrm{MAD}(s_0)$. MAD is the unscaled median absolute deviation. |
| `q` | `0.01` | Nominal upper-tail probability for EVT. Smaller values raise the fitted upper bound. This is not a guaranteed FPR. |

For the upper bound, take the 90th percentile $u$ of normal scores. Fit a
generalized Pareto distribution (GPD) directly to the positive excesses
$s_0-u$ with location fixed at zero. Let $r$ be the observed fraction above
$u$. The estimated upper bound is
$U=u+(\sigma/\xi)[(q/r)^{-\xi}-1]$. For $|\xi|<10^{-9}$ use
$U=u-\sigma\log(q/r)$. Choose $0<q\le r$ for tail estimation. The code
accepts $0<q<1$ and, as in the experiments, does not cap `q` at $r$.

### Reproducing the experiments

- **Lower bound:** if MAD is below `1e-9`, try half the interquartile range
  (IQR), then the population standard deviation, then `1e-6`. The IQR or
  standard deviation must exceed `1e-9` to be used.
- **Upper bound:** use the normal maximum if there are fewer than five
  excesses or the fit fails. If $U\le L$, set $U=L+10^{-6}$. With just one
  normal score, both bounds equal that score.
- **Integration:** `BinaryROC` counts scores at or above a threshold as
  positive. Sort the ROC thresholds, keep those in $[L,U]$, and insert both
  bounds. For each bound use the KS value at the smallest threshold at or
  above it, or zero if none exists. Integrate by the trapezoidal rule and
  divide by $U-L$. If the width is at most `1e-9`, return the lower-bound KS.
- **AUKS@100%:** `auks_score` min-max normalizes the full ROC threshold
  sequence and integrates the signed KS values by the same trapezoidal rule.
  A zero threshold span gives zero.

Both metrics retain the initial ROC point at threshold 1, even if a prediction
is exactly 1. This can affect tied or binary scores. Use continuous predictions,
not thresholded labels. The theoretical range is $[-1,1]$; the experimental
implementation does not clip numerical results. Very narrow bounds can be
sensitive to floating-point precision.

As a reference, the STFPM pixel-level evaluation on MVTec AD `bottle`
(5,439,488 pixels) gives Bounded AUKS `0.5459327101707458` and AUKS@100%
`0.22518903017044067` with the original predictions and experimental versions.

## Development

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```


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

[Apache License 2.0](LICENSE).
