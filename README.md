# Sprite Diffusion · 16 × 16

用 35.8 万参数的条件扩散网络生成五类像素精灵，比较 DDPM、DDIM 和无分类器引导（CFG）。模型从随机初始化开始训练，推理只需 CPU。复旦大学 Diffusion GenAI 课程个人实验。

[中文技术报告](Sprite-Diffusion.pdf) · [采样器对比](results/samplers.png) · [引导强度](results/guidance.png) · [条件混合](results/mixture.png)

![五行像素精灵图，依次为英雄、非英雄、食物、法术或道具、侧身角色。每一列固定初始噪声。](results/classes.png)

每列共用一份初始噪声，从上到下依次为 hero、non-hero、food、spell、side-facing。使用 DDIM 20 步、CFG 1.5，随机种子为 2026。

## 用随附权重生成

在仓库根目录运行。推荐 Python 3.11–3.13 和 PyTorch 2.7.1。Linux 云端可先安装 CPU 版，避免下载 CUDA 依赖。

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python checks.py
python sample.py --method ddim --steps 20 --cfg 1.5 --out samples.png
```

macOS 跳过第一条安装命令。安装好依赖后，以上检查与采样均可离线运行。第四类沿用课件命名，数据中还包括道具图像。

```bash
python sample.py --method ddpm --seed 2026 --out ddpm.png
python sample.py --context 0.5 0 0 0 0.5 --cfg 1.5 --out blend.png
python sample.py --context 0 0 1 0 0 --seed 37 --columns 12 --out food.png
```

## 在 Codex Cloud 复现

以 `main` 分支为起点。在环境设置阶段运行上方两条安装命令。如果任务运行阶段不联网，在设置阶段再执行以下命令，下载并校验数据，确认随附权重可以加载。

```bash
python -c "from diffusion import dataset; dataset('data')"
python checks.py
```

安装 PyTorch 和其他依赖需要访问所选软件源。下载数据需要访问 `raw.githubusercontent.com`。只用已有权重生成图片时可以跳过数据下载。

### 从头训练与评测

```bash
python train.py --out rerun --steps 12000 --batch 48 --threads 4
python evaluate.py --run rerun --threads 4 --n 128
python sample.py --model rerun/model.pt --out rerun/samples.png
```

如需测算机器速度，先运行 `python train.py --steps 500 --out speed --threads 4`。由第 50 步到第 500 步的耗时除以 450，再乘 12,000，估计完整训练时间。两核环境请将线程数改为 2。短跑使用独立输出目录与缩短的学习率调度，只用于计时。训练程序会拒绝覆盖已有模型。

训练或评测首次运行需要访问 raw.githubusercontent.com 下载两份数据，合计约 69 MiB。离线时可将下方来源中的两个原始 .npy 放进 data/。读取前验证 SHA-256，记录按完整像素去重后分层划分。仓库未附上游数据或上游权重。`results/model.pt` 是本次训练的指数移动平均权重。

## 基线结果

精确去重后，1,722 张图分为 1,464 张训练图和 258 张留出图。预先训练的评估分类器只用训练集拟合，在真实留出集上宏平均召回率为 99.2%。下表统计每类生成 128 张图片时，预测类别与目标标签一致的比例。该指标衡量类别控制。

| 采样器 | 步数 | 目标类别命中率 | 每批 32 张耗时 |
| --- | ---: | ---: | ---: |
| DDPM | 100 | 98.4% | 292.8 ms |
| DDIM | 100 | 95.0% | 269.4 ms |
| DDIM | 20 | 95.0% | 55.8 ms |
| DDIM | 10 | 95.2% | 27.2 ms |
| DDIM | 5 | 93.1% | 13.9 ms |

基线使用 Apple 芯片 Mac 的 4 个 CPU 线程，CFG 固定为 1.5。每项预热一次后计时五次，报告中位数。不同机器上的耗时会变化。详见[训练日志](results/train.json)和[原始评测记录](results/evaluation.json)。

## 目录与结果

- diffusion.py 负责数据校验、划分、网络和损失，train.py 负责训练和计时。
- sample.py 实现 DDPM、DDIM、无分类器引导和条件混合。evaluate.py 训练独立分类器并生成所有对比图和数值。
- results/train.json 保存训练设置、损失、耗时和进程峰值内存。results/evaluation.json 保存每个类别的命中数和样本数，以及各组原始计时。计时与数值会随平台、线程和依赖版本略有变化。
- results/classes.png、samplers.png、guidance.png、mixture.png 是报告原图。报告使用仓库中的结果撰写，重新运行实验不会自动替换正文数值。
- 技术报告源文件使用 XeLaTeX 编译，需要宋体和黑体或 Fandol 字体。阅读 PDF、训练和采样均无需 TeX。

## 数据与参考

课程第 6 讲第 46–47 页给出了实验范围。数据来自该讲指定的 [How Diffusion Models Work](https://github.com/Ryota-Kawamura/How-Diffusion-Models-Work/tree/c8c795484de1715778375747a018b4032c5de0ba)，文件为 sprites_1788_16x16.npy 和 sprite_labels_nc_1788_16x16.npy。下载地址与校验值见 diffusion.py。模型采用自行实现的多尺度图块网络，不加载参考仓库的模型。
