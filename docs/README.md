# 实验复现指南

[项目首页](../README.md) · [英文报告](../reports/Sprite-Diffusion.pdf) · [结果索引](../results/README.md)

所有 Python 命令均从仓库根目录执行。基础采样和离线核验使用 `requirements.txt`。重绘图表或制作盲评表时，运行 `python -m pip install -r requirements-study.txt` 安装完整依赖。

| 报告页码 | 复现步骤 | 代码 | 已保存的结果 |
| --- | --- | --- | --- |
| 2–4 | [数据去重、训练、采样和类别控制](baseline.md) | [训练](../sprite_diffusion/train.py) · [评估](../sprite_diffusion/evaluate.py) | [基线](../results/baseline/) |
| 5 | [网格交叉对照](grids.md) | [grids](../sprite_diffusion/experiments/grids.py) | [指标](../results/grid/metrics.json) |
| 5 | [四个时间点的精确归因](nodes.md) | [nodes](../sprite_diffusion/analysis/nodes.py) | [逐点贡献](../results/nodes/effects.csv) |
| 6 | [首个时间点的 39 个候选值](first-time.md) | [first_time](../sprite_diffusion/experiments/first_time.py) | [扫描曲线](../results/first-time/sweep.png) |
| 5–7 | [重复训练与步数比较](replication.md) | [replication](../sprite_diffusion/experiments/replication.py) | [汇总](../results/robust/summary.csv) |
| 7 | [分类器与像素分布](quality.md) | [quality](../sprite_diffusion/experiments/quality.py) | [汇总](../results/quality/summary.csv) |
| 7–8 | [64 次逐点对照与跨数据集复核](attribution.md) | [transfer](../sprite_diffusion/experiments/transfer.py) · [attribution](../sprite_diffusion/analysis/attribution.py) | [贡献表](../results/attribution/transfer_nodes.csv) |

## 离线核验

~~~bash
python -m tests
~~~

该命令读取本地权重及已保存的预测，在临时目录重算归因表。若要从原始图像核验镜像划分和跨数据集样例，可另行运行以下命令。首次使用会下载并校验数据。

~~~bash
python -m tests.baseline --data data
python -m tests.transfer --data data
~~~

## 代码与方案

[实验程序](../sprite_diffusion/experiments/) 生成并评测样本，[分析程序](../sprite_diffusion/analysis/) 复算统计量，[绘图程序](../sprite_diffusion/plots/) 生成报告插图。各项实验说明中列有完整命令。新训练和采样请使用 `run/` 下的独立目录。

实验前记录的方案保存在 [protocols/](protocols/) 下，分别涵盖[重复训练](protocols/replication.md)、[第二分类器与像素指标](protocols/quality.md)及[数字与服饰数据集](protocols/transfer.md)。
