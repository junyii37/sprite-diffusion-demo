# 像素精灵的条件扩散生成

复旦大学 Diffusion GenAI 个人 Demo。用 16 × 16 RGB 精灵图训练条件扩散模型，比较余弦和线性累积噪声方差、DDPM 与 DDIM、无分类器引导（CFG）和混合类别。项目使用 Python、PyTorch 和 CPU。[八页英文报告](Sprite-Diffusion.pdf)包含基础 Demo 和全部主要实验。

**五步 DDIM 中，首个内部时间点对类别命中率的贡献最大。** 在 10 个精灵图模型上，我们逐一测试了等噪声方差和等噪声角度两种网格的 16 种组合。对其中 8 个复核模型，固定其余三处、只把第一处切换到等角度网格，64 次对比的 CNN 命中率都提高了 2.54–3.95 个百分点。改动其他任一处时，变化幅度最大为 0.55 个百分点。

**对齐噪声角度后，两种训练调度的平均绝对差从 3.56 降到 0.12 个百分点。** 在四组复核训练中，线性方差模型的平均命中率从 90.21% 升到 93.82%，余弦模型保持在 93.78%。

**数字和服饰的结果揭示了指标之间的差异。** MNIST 和 Fashion-MNIST 各训练了一对新模型，第一处时间点对命中率的贡献绝对值仍然最大。将它切换到等角度网格后，32 次对照中有 30 次命中率下降、2 次持平，而 32 次的类内像素差异都增大了，生成分布也更接近真实样本。

各实验的原始记录、结果和复现命令如下。

- [实验一 · 五步 DDIM 采样节点交叉对照](EXPERIMENT1.md)
- [实验二 · 四个内部节点的贡献](EXPERIMENT2.md)
- [实验二补充 · 逐一测试首个节点的 39 个位置，并用新噪声复核](FIRST_TIME.md)
- [实验三、四 · 五组训练种子与不同采样步数的复核](REPLICATION.md)，附[实验方案](ROBUST_DESIGN.md)
- [评估复核 · 核岭分类器、像素分布、训练图比对及可选盲评](QUALITY.md)，附[预先确定的复核方案](QUALITY_DESIGN.md)
- [逐点对照与跨数据集复核 · 64 次对比、MNIST 和 Fashion-MNIST](ATTRIBUTION.md)，附[复核方案](TRANSFER_DESIGN.md)

## 数据划分与核验

[课程数据](https://github.com/Ryota-Kawamura/How-Diffusion-Models-Work/tree/c8c795484de1715778375747a018b4032c5de0ba)有 89,400 条记录，同一个 1,788 条的块重复了 50 次。每块后 894 张是前半的水平镜像。按 RGB 去重得到 1,722 张图，合并镜像后有 891 组。原来的分层随机划分允许同一图的不同朝向跨集，而评估分类器训练时会执行随机水平翻转。

`diffusion.dataset` 统一执行以下步骤，扩散模型和评估器使用完全相同的划分。

1. 校验文件的 SHA-256，按 RGB 去重，检查标签一致性。
2. 在 8 位 RGB 中将三个通道最小值低于 240 的像素标为前景。将掩膜和水平翻转掩膜分别打包，取字节序较小者为组键，保留每张训练图原有的颜色和朝向。
3. 在每类中用种子 37 抽取约 15% 的整组，直到留出图像张数也与原始类别配额一致。训练集共 1,464 张、506 组，留出集共 258 张、90 组。组大小不一，单张图的入选概率可能不同。

| 258 张留出图中有训练集匹配的张数 | 仅 RGB 去重后分层 | 镜像分组后 |
|---|---:|---:|
| 原图完全相同 | 0 | 0 |
| 水平翻转后完全相同 | 216 | 0 |
| 前景掩膜任一朝向相同 | 236 | 0 |

[划分记录](results/split.json)包含每类计数及训练和留出数据的摘要。掩膜近似表示非白色区域。按原图和镜像合并统计，258 张留出图共含 131 种 RGB 图案、90 种前景掩膜。

## 快速运行

在项目目录执行。使用 Python 3.12 和 PyTorch 2.7.1 CPU 版测试。首次安装需要网络。安装好依赖后，下列模型检查和采样都可以离线执行。

```bash
python -m pip install -r requirements.txt
python checks.py
python sample.py --model results/model.pt --method ddim --steps 20 --cfg 1.5 --seed 2026 --columns 8 --out samples.png
python sample.py --model results/model.pt --method ddpm --seed 2026 --out ddpm.png
python sample.py --model results/model.pt --context 0.5 0 0 0 0.5 --out mixed.png
```

条件顺序为英雄、非英雄、食物、法术或道具、侧身角色。五维向量可混合，权重不等同于输出类别概率。精灵图模型默认输出五类，数字和服饰模型输出十类，每列初噪相同。DDPM 固定使用完整的 100 个反向步骤。

### 复现五步比较

下面三次采样固定线性方差模型、初始噪声和引导权重。第二次只把首个内部时间点从 80 改到 90，第三次把四个时间点全部换成等角度网格。输出图的每个位置都能配对比较。采样程序会打印实际走过的时间步。DDIM 的 `--spacing` 可选 `time`、`angle`、`variance`。

```bash
python sample.py --model results/robust/models/202/linear-variance/model.pt --steps 5 --seed 920100 --spacing time --out time.png
python sample.py --model results/robust/models/202/linear-variance/model.pt --grid 100 90 60 40 20 0 --seed 920100 --out first.png
python sample.py --model results/robust/models/202/linear-variance/model.pt --steps 5 --seed 920100 --spacing angle --out angle.png
```

以下命令只依赖 NumPy 和随附的预测记录，可离线重算报告第 5、7、8 节的表格和汇总值，无需下载数据和重新训练。

```bash
python analyze_robust.py
python check_robust.py
python analyze_quality.py
python check_quality.py
python analyze_attribution.py
```

## 复核划分与重新训练

首次调用数据集时自动将两份 NPY 文件下载到 `data/`，也可将相同版本的原始文件预先放在该目录。源地址和文件摘要见 [diffusion.py](diffusion.py)。

```bash
python audit_split.py
python checks.py --data data

python train.py --schedule cosine --out run/cosine
python train.py --schedule linear-variance --out run/linear-variance
python evaluate.py --run run/cosine
python evaluate.py --run run/linear-variance
```

上面的命令复现基线，两种调度各用种子 201 训练一次。默认更新 12,000 步，每批 48 张，单线程 CPU，保存最后一步 EMA 参数。训练和评测的默认路径都使用镜像分组。请为新训练指定空目录。评测会比对训练数据和模型摘要，拒绝混用旧划分的权重。训练日志中的时间包含任务暂停，不能据此比较训练速度。

评估分类器从训练图重新拟合，种子 31415。生成时五类复用同一批 128 份初噪，种子 2026。采样计时为 32 张一批预热一次、重复五次的中位数，耗时随硬件和负载变化。报告第 3、4 节使用这一对基线模型。后续实验另有四对独立训练的模型（种子 202–205）。命中率衡量分类器能否辨认目标类别，人工偏好尚未测量。

- [余弦模型](results/model.pt)及其[实验数据](results/evaluation.json)
- [线性累积方差模型](results/linear-variance/model.pt)及其[实验数据](results/linear-variance/evaluation.json)
- [技术报告源文件](Sprite-Diffusion.tex)，使用 Latin Modern 字体和 PGFPlots 绘图。在项目根目录运行两次 `xelatex Sprite-Diffusion.tex` 以生成完整的交叉引用。

代码、实验复核与报告整理使用了 OpenAI Codex 辅助。
