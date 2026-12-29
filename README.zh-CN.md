# Bounded AUKS

[论文 (arXiv:2611.04754)](https://arxiv.org/abs/2611.04754) · [引用](#引用) · [English](README.md)

Bounded AUKS 衡量模型区分异常和正常样本的能力。
它只用正常样本的分数估计阈值的上下界，再计算上下界之间真正率与假正率之差（TPR − FPR）的平均值。
与只看排序的 AUROC 不同，分数之间的距离也会影响结果。

## 安装与使用

需要 Python 3.10 或更高版本。核心依赖只有 NumPy 和 SciPy，无需安装 Anomalib。

```bash
python -m pip install "git+https://github.com/Yanshuo-ZHANG/Bounded-AUKS.git"
```

已有本地仓库时，在仓库根目录执行 `python -m pip install .` 即可。

```python
import numpy as np
from bounded_auks import bounded_auks_score, auks_score, estimate_bounds

rng = np.random.default_rng(42)
y_true = np.repeat([0, 1], [1000, 100])
y_score = np.r_[rng.exponential(1, 1000), rng.exponential(1, 100) + 3]

# 不传参数即使用论文设置
print(round(bounded_auks_score(y_true, y_score), 4))  # 约 0.6500
print(round(auks_score(y_true, y_score), 4))          # 0.3864

# 使用论文的默认超参数，仅根据正常样本的分数估计上下界
lower, upper = estimate_bounds(y_score[y_true == 0])

# 用 alpha 调整下界，用 q 调整上界
score = bounded_auks_score(y_true, y_score, alpha=1.5, q=0.005)
```

- `y_true`：正常为 0，异常为 1。完整评估集必须包含两类。0/255 掩码可先用 `mask > 0` 转换。
- `y_score`：分数越高越异常，请使用有限的连续分数，不要提前二值化。函数不会自动做 sigmoid 或逐图归一化。
- 形状：支持图像级 `(N,)`、像素级 `(N, H, W)` 等。忽略长度为 1 的维度后，标签和分数形状必须相同。
- 返回值：Python `float`，范围为 `[-1, 1]`，越大越好。负值表示上下界之间的平均 FPR 高于平均 TPR。
- `auks_score` 以所有分数的最小值和最大值为上下界，计算 AUKS@100%，等价于对两类分数一起做 min-max 归一化。所有分数相同时返回 0。

## 上下界如何确定

| 参数 | 论文默认值 | 含义 |
| --- | ---: | --- |
| `alpha` | `2.0` | 下界为正常分数的中位数加上 `alpha` 倍的未缩放中位绝对偏差（MAD）。要求非负。 |
| `q` | `0.01` | 上界的 EVT 尾部风险概率。拟合有效时，`q` 越小，上界越高。它不是固定阈值，也不保证实际 FPR 等于 `q`。 |

正常分数的第 90 百分位数为初始阈值。对严格超过该阈值的超额量拟合广义帕累托分布，位置参数固定为 0。
要求 `0 < q < 1`，拟合时还要求 `q` 不超过实际超阈比例（通常约为 0.1）。

超额量少于 5 个时，用正常分数最大值代替 EVT 上界，此时改变 `q` 不影响结果。拟合失败也使用该回退，并发出警告。
若上界不高于下界，则在下界按“分数严格大于阈值”计算 TPR − FPR。
例如，所有正常分数都相等时，结果就是超过该分数的异常样本比例。

## 像素级评估与 PyTorch

```python
import numpy as np
from bounded_auks import bounded_auks_score

masks = np.array([[[0, 0], [0, 0]], [[0, 1], [1, 1]]])
maps = np.array([[[0, 0], [0, 0]], [[4, 0], [2, 4]]])
print(round(bounded_auks_score(masks, maps), 2))  # 0.30，小样本回退示例
```

复现论文的评估方式时，先汇总**同一类别全部测试图像的所有像素**，包括异常图像中的正常像素。
每个类别计算一次，再对各类别的结果取平均。不要直接平均各批次的分数。

函数可以直接接收 PyTorch 张量，计算在 CPU 上完成。如需分批累积，在仓库根目录执行
`python -m pip install ".[torch]"`，然后使用 TorchMetrics 接口：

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

单个批次可以只有一类。适配器会保存所有分数和标签，直到调用 `reset()`，内存占用随样本或像素总数增长。

## 与原实验代码的关系

论文参数对应原实验的 `k1=2, upper_method="evt", risk_q=0.01`，不是旧类的默认配置。
新版直接对经验阶梯曲线精确积分，无需排序构建完整 ROC 曲线。原实验使用梯形近似，并在 MAD 为零或上下界倒置时做了额外处理。
因此，在样本较少、大量同分或上界不高于下界时，结果可能不同。计算公式与开发说明见 [英文 README](README.md)。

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
