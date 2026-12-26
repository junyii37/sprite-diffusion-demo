# 模型与实验结果

[项目首页](../README.md) · [复现指南](../docs/README.md) · [实验报告](../reports/Sprite-Diffusion.pdf)

## 训练权重

| 数据集 | 训练种子 | 余弦调度 | 线性方差调度 |
| --- | --- | --- | --- |
| 像素精灵 · 基线 | 201 | [模型](baseline/cosine/model.pt) | [模型](baseline/linear-variance/model.pt) |
| 像素精灵 · 复核 | 202 | [模型](robust/models/202/cosine/model.pt) | [模型](robust/models/202/linear-variance/model.pt) |
| 像素精灵 · 复核 | 203 | [模型](robust/models/203/cosine/model.pt) | [模型](robust/models/203/linear-variance/model.pt) |
| 像素精灵 · 复核 | 204 | [模型](robust/models/204/cosine/model.pt) | [模型](robust/models/204/linear-variance/model.pt) |
| 像素精灵 · 复核 | 205 | [模型](robust/models/205/cosine/model.pt) | [模型](robust/models/205/linear-variance/model.pt) |
| MNIST | 206 | [模型](transfer/mnist/cosine/model.pt) | [模型](transfer/mnist/linear-variance/model.pt) |
| Fashion-MNIST | 206 | [模型](transfer/fashion/cosine/model.pt) | [模型](transfer/fashion/linear-variance/model.pt) |

每个 `model.pt` 旁的 `train.json` 记录训练配置、损失与权重摘要。两份 `probe.pt` 是数字和服饰的评估分类器。以数字生成为例，从仓库根目录运行以下命令。

~~~bash
python -m sprite_diffusion --model results/transfer/mnist/cosine/model.pt --steps 5 --spacing angle --out run/digits.png
~~~

## 实验记录

- [baseline/](baseline/) 包含[镜像划分核验](baseline/split.json)、[采样器对比](baseline/cosine/samplers.png)和[类别引导](baseline/cosine/guidance.png)。
- [grid/](grid/) 和 [nodes/](nodes/) 保存交叉对照和 16 种路径的预测。
- [first-time/](first-time/) 保存首次扫描和新噪声复核的记录。
- [robust/](robust/) 保存[权重校验记录](robust/checkpoints.csv)和五种步数的复核结果，[quality/](quality/) 保存第二分类器和像素统计。
- [transfer/](transfer/) 保存数字和服饰的权重、预测与样例，[attribution/](attribution/) 汇总全部逐点对照与 Shapley 值。
