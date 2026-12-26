# Sprite Diffusion

[英文报告 · PDF](reports/Sprite-Diffusion.pdf)　·　[训练与采样](docs/baseline.md)　·　[实验复现](docs/README.md)　·　[模型与结果](results/README.md)

用 PyTorch 在 CPU 上训练条件扩散模型，生成 16 × 16 像素精灵。我们比较了 DDPM 和 DDIM 的采样速度、类别控制和图像变化，并研究了五步 DDIM 中每个时间点对生成结果的影响。

<p align="center">
  <img src="results/baseline/cosine/classes.png" width="520" alt="五行分别为英雄、非英雄、食物、法术或道具、侧身角色。每列复用相同的初始噪声。">
  <br>
  <sub>20 步 DDIM · 引导权重 1.5 · 每列固定初始噪声，每行切换目标类别</sub>
</p>

## 生成示例

在仓库根目录运行，推荐 Python 3.12。仓库已包含训练权重，装好依赖后可离线生成上图。

~~~bash
python -m pip install -r requirements.txt
python -m sprite_diffusion
~~~

输出保存在 `run/samples.png`。要对比五步和二十步的效果，可以保留相同的随机种子，再运行一次。

~~~bash
python -m sprite_diffusion --steps 5 --seed 2026 --out run/five.png
~~~

[采样指南](docs/baseline.md) 还提供 DDPM、混合类别、自定义时间步和从头训练的命令。

## 五步 DDIM 的关键时间点

五次更新之间有四个可调时间点。我们为每个位置选取等方差或等角度网格中的时间，穷举 16 种组合，用 Shapley 值分解目标类别命中率的变化。

**在 14 个模型上，第一个内部时间点的贡献绝对值都最大。** 在 8 个精灵图复核模型上，单独把第一处切换到等角度网格，64 次对照中的命中率均提高了 2.54–3.95 个百分点。改变其他任一位置，变化幅度最大为 0.55 个百分点。

![四个时间点的逐点对照与平均贡献](results/attribution/nodes.png)

对齐噪声角度后，余弦和线性方差模型的平均绝对差从 3.56 降至 0.12 个百分点。在 MNIST 和 Fashion-MNIST 上，同一改动让生成图的像素分布更接近真实样本，类别命中率在 32 次对照中下降 30 次、持平 2 次。[查看跨数据集结果](docs/attribution.md)

## 仓库导航

| 目录 | 内容 |
| --- | --- |
| [reports/](reports/) | [主报告](reports/Sprite-Diffusion.pdf)、[复核报告](reports/DDIM-Replication.pdf) 和 LaTeX 源文件 |
| [sprite_diffusion/](sprite_diffusion/) | [模型](sprite_diffusion/diffusion.py)、[训练](sprite_diffusion/train.py)、[采样](sprite_diffusion/sample.py)、[评估](sprite_diffusion/evaluate.py) 与实验代码 |
| [docs/](docs/) | 复现指南、逐项实验说明和预先确定的实验方案 |
| [results/](results/) | 模型权重、样例图、训练日志、逐图预测和汇总表 |
| [tests/](tests/) | 运行 `python -m tests` 离线核对模型、预测和归因表 |

复旦大学 Diffusion GenAI 个人项目。代码、实验核验与报告整理使用了 OpenAI Codex 辅助。
