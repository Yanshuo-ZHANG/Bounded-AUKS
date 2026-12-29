# Bounded AUKS

[论文 (arXiv:2611.04754)](https://arxiv.org/abs/2611.04754) · [引用](#引用) · [English](README.md)

Bounded AUKS 衡量模型区分异常和正常样本的能力。
它只用正常样本的分数估计阈值的上下界，再计算上下界之间真正率与假正率之差（TPR − FPR）的平均值。
与只看排序的 AUROC 不同，分数之间的距离也会影响结果。

## 安装与使用

需要 Python 3.10 或更高版本。函数和分批评估接口共用论文实验的 ROC 与梯形积分实现，依赖 NumPy、SciPy、PyTorch 和 TorchMetrics。无需 GPU。

```bash
python -m pip install "git+https://github.com/Yanshuo-ZHANG/Bounded-AUKS.git"
```

在本地仓库根目录可直接执行 `python -m pip install .`。
要匹配论文实验环境，建议在新的 Python 3.10 环境中运行 `python -m pip install ".[paper]"`。
该选项指定 NumPy 2.1.2、SciPy 1.15.3、PyTorch 2.5.1 和 TorchMetrics 1.8.1。
仅使用 CPU 时，可先安装 CPU 版 PyTorch 2.5.1。

```python
import numpy as np
from bounded_auks import bounded_auks_score, auks_score, estimate_bounds

rng = np.random.default_rng(42)
y_true = np.repeat([0, 1], [1000, 100])
y_score = np.r_[rng.beta(2, 8, 1000), rng.beta(5, 3, 100)].astype(np.float32)

# 默认使用论文实验的 alpha=2.0 和 q=0.01
print(bounded_auks_score(y_true, y_score))  # 0.7567845582962036
print(auks_score(y_true, y_score))          # 0.3904441297054291

# 仅根据正常样本的分数估计上下界
lower, upper = estimate_bounds(y_score[y_true == 0])
print(lower, upper)  # 约为 0.3457045 和 0.5489803

# 用 alpha 调整下界，用 q 调整上界
score = bounded_auks_score(y_true, y_score, alpha=1.5, q=0.005)
```

- `y_true`：正常为 0，异常为 1。请使用同时包含两类样本的评估集。0/255 掩码可先用 `mask > 0` 转换。
- `y_score`：分数越高越异常。复现论文时使用 `[0, 1]` 内的 `float32` 连续分数，不要提前二值化。如果任一分数超出该范围，`BinaryROC` 会对本次调用或本批次的**全部分数**应用 sigmoid。若模型输出 logits，建议先统一做 sigmoid，再分批评估。`estimate_bounds` 接收转换后的正常样本分数。
- 形状：支持列表、NumPy 数组和 PyTorch 张量。忽略长度为 1 的维度后，标签与分数形状必须相同。例如 `(N,)` 与 `(N, 1)`，或 `(N, H, W)` 与 `(N, 1, H, W)`。
- 返回值：两个函数均返回 Python `float`，越大越好。负值表示平均 FPR 高于平均 TPR。

## 上下界如何确定

| 参数 | 论文默认值 | 含义 |
| --- | ---: | --- |
| `alpha` | `2.0` | 下界为正常分数的中位数加上 `alpha` 倍的未缩放中位绝对偏差（MAD）。要求非负。 |
| `q` | `0.01` | EVT 上界的名义尾部风险概率。拟合有效时，`q` 越小，上界越高。它不是固定阈值，也不保证实际 FPR 等于 `q`。 |

上界估计以正常分数的第 90 百分位数 $u$ 为初始阈值，对严格超过 $u$ 的原始超额量直接拟合广义帕累托分布（GPD），位置参数固定为 0。
令 $r$ 为正常分数超过 $u$ 的实际比例，拟合的形状和尺度参数分别为 $\xi$ 和 $\sigma$。
上界为 $U=u+(\sigma/\xi)[(q/r)^{-\xi}-1]$。当 $|\xi|<10^{-9}$ 时，使用 $U=u-\sigma\log(q/r)$。
做尾部估计时建议选取 $0<q\le r$。与原实验一致，代码接受 $0<q<1$，不把 `q` 截断到 $r$。

## 像素级评估与 PyTorch

```python
import numpy as np
from bounded_auks import bounded_auks_score

masks = np.array([[[0, 0], [0, 0]], [[0, 1], [1, 1]]])
maps = np.array([[[0, 0.125], [0.25, 0.375]],
                 [[0.75, 0.25], [0.5, 0.875]]], dtype=np.float32)
print(bounded_auks_score(masks, maps))  # 约 0.30，小样本示例
```

复现论文时，先汇总**同一类别全部测试图像的所有像素**，包括异常图像中的正常像素。
每个类别计算一次，再对各类别的结果取平均。不要直接平均各批次的分数。

```python
import torch
from bounded_auks.torchmetrics import BoundedAUKS  # 或 AUKS

metric = BoundedAUKS(alpha=2.0, q=0.01, compute_on_cpu=True)
# TorchMetrics 先传预测分数、后传标签，与函数接口相反
metric.update(torch.tensor([0.1, 0.1]), torch.tensor([0, 0]))
metric.update(torch.tensor([0.7, 0.9]), torch.tensor([1, 1]))
print(metric.compute().item())  # 1.0
metric.reset()
```

单个批次可以只有一类。每批调用 `update`，最后调用一次 `compute`。指标会保留所有分数和标签，直到调用 `reset()`。
处理大型分数图时，可用 `compute_on_cpu=True` 将累积数据保存在 CPU 上。GPD 拟合在 CPU 上完成。

## 论文实验复现

- **下界**：MAD 小于 `1e-9` 时，若四分位距（IQR）大于 `1e-9`，用 IQR 的一半替代 MAD；否则使用总体标准差。若标准差也不超过 `1e-9`，则用 `1e-6`。
- **上界**：超额量少于 5 个或拟合失败时，使用正常分数最大值。若上界不高于下界，则将上界设为下界加 `1e-6`。只有一个正常样本时例外，上下界均取该样本分数。
- **Bounded AUKS**：`BinaryROC` 将分数大于或等于阈值的样本判为异常。将 ROC 阈值升序排列，保留上下界之间的阈值并补入两个端点。每个端点取不小于该端点的最小 ROC 阈值处的 TPR − FPR，没有这样的阈值时取 0。用梯形法积分，再除以上下界之差。若两者之差不超过 `1e-9`，则直接返回下界处的 TPR − FPR。
- **AUKS@100%**：`auks_score` 对完整的 ROC 阈值序列做 min-max 归一化，再对 TPR − FPR 做梯形积分。阈值跨度为 0 时返回 0。

两项指标都保留 ROC 在阈值 1 处的初始点，即使预测分数中已有 1。这会影响同分或二值化分数的结果。
指标理论范围为 `[-1, 1]`。与原实验一致，代码不对输出做截断，上下界非常接近时结果可能受浮点精度影响。

复现参考：使用论文实验的 STFPM 模型在 MVTec AD 的 `bottle` 类别上评估 5,439,488 个测试像素，
Bounded AUKS 为 `0.5459327101707458`，AUKS@100% 为 `0.22518903017044067`。


## 引用

如果在研究中使用了 Bounded AUKS，请引用我们的 [arXiv 论文](https://arxiv.org/abs/2611.04754)：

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

## 许可证

[Apache-2.0](LICENSE)。
