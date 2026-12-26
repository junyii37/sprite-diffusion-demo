# Sprite Diffusion · 像素精灵的条件扩散生成

复旦大学 Diffusion GenAI 个人实验。在 16 × 16 RGB 图像上从头训练两组条件扩散模型，比较训练噪声调度、DDPM 和 DDIM 采样、无分类器引导（CFG）与混合类别。每个模型有 357,884 个参数，推理只需 CPU。

[六页中文报告](Sprite-Diffusion.pdf) · [采样器](results/samplers.png) · [引导强度](results/guidance.png) · [条件混合](results/mixture.png) · [线性方差组](results/linear-variance/classes.png)

![按英雄、非英雄、食物、法术或道具、侧身角色排列的五行精灵图](results/classes.png)

图中每列固定初始噪声。从上至下依次为 hero、non-hero、food、spell、side-facing。使用余弦模型、DDIM 20 步、CFG 1.5，PyTorch 种子 2026。

## 交互演示

若解压包中已有 `Sprite-Demo.html`，直接用现代浏览器打开即可。页面内嵌两组权重，完全离线运行，无需 Python。源码仓库按下节安装依赖后，运行 `python build_demo.py` 即可生成相同的单文件页面。

- 保持种子不变，依次切换五个类别并点击「生成精灵」。将 CFG 设为 0，观察同一噪声下切换标签是否仍有效。
- 切换「英雄与侧身角色混合」，调整侧身权重。也可切换训练噪声调度或采样算法，DDPM 使用完整 100 步。
- 点击任意去噪时间步可放大查看。「保存 PNG」导出当前所选的 16 × 16 图像。

浏览器用 JavaScript 直接执行网络计算。浏览器和 PyTorch 的伪随机数发生器不同，跨端使用同一整数种子会得到不同的初始噪声。复现报告请使用 Python。可选的 `python checks.py --web` 需要 Node.js 18+，会把同一份初始噪声分别交给两端的 DDIM，检查输出误差。

## 安装与采样

在项目根目录运行。云端实测为 Linux、Python 3.12、PyTorch 2.7.1+cpu。可在独立虚拟环境中安装。macOS 跳过第一条安装命令。

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python checks.py
python sample.py --out samples.png
python sample.py --method ddpm --out ddpm.png
python sample.py --model results/linear-variance/model.pt --steps 20 --out linear.png
python sample.py --context 0.5 0 0 0 0.5 --cfg 1.5 --out blend.png
python build_demo.py
```

安装后，检查、采样和导出页面均可离线执行。`--context` 依次接受上图的五个类别权重。留空会生成五行。加载权重时自动读取训练调度，初版纯 state dict 默认为余弦调度。

## 复现训练和评测

```bash
python train.py --schedule cosine --out rerun/cosine --steps 12000 --batch 48 --threads 2 --seed 37
python train.py --schedule linear-variance --out rerun/linear-variance --steps 12000 --batch 48 --threads 2 --seed 37
python evaluate.py --run rerun/cosine --threads 4 --n 128
python evaluate.py --run rerun/linear-variance --threads 4 --n 128
python build_demo.py --cosine rerun/cosine/model.pt --linear rerun/linear-variance/model.pt --out rerun/demo.html
```

首次训练或评测会从 [课程参考仓库的固定版本](https://github.com/Ryota-Kawamura/How-Diffusion-Models-Work/tree/c8c795484de1715778375747a018b4032c5de0ba) 下载两份数据，约 69 MiB。若训练机器不能访问 raw.githubusercontent.com，可在联网时运行 `python -c "from diffusion import dataset; dataset('data')"`，或将原始 `sprites_1788_16x16.npy` 和 `sprite_labels_nc_1788_16x16.npy` 放入 `data/`。文件在加载前校验 SHA-256，未随项目分发。

89,400 条记录按完整像素去重后只剩 1,722 张。分层划分得到 1,464 张训练图、258 张留出图。训练按类均衡抽样，两组分别令累积噪声方差为 sin²(πt/200) 和 t/100，均以纯噪声结束。线性组的单步 β 并非线性。训练会拒绝覆盖已有权重。评测会更新指定目录下的图片和 JSON，建议在独立目录运行。

## 云端实验结果

两组训练并行执行，各用 2 个 CPU 线程，分别用时 328.6、338.4 秒。下表固定 CFG 1.5，每类 128 张，独立分类器仅在训练集拟合，真实留出集宏平均召回率为 99.8%。命中率只衡量类别一致性。类内距离为同类不同图片间的像素均方根差，在 [0, 1] 上计算并对类别等权平均。

| 训练调度 | 采样器 | 步数 | 命中数 / 640 | 命中率 | 类内距离 | 毫秒 / 批 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 余弦 | DDPM | 100 | 632 | 98.8% | 0.362 | 468.7 |
| 余弦 | DDIM | 100 | 625 | 97.7% | 0.359 | 510.3 |
| 余弦 | DDIM | 20 | 627 | 98.0% | 0.346 | 81.6 |
| 余弦 | DDIM | 10 | 625 | 97.7% | 0.331 | 72.5 |
| 余弦 | DDIM | 5 | 612 | 95.6% | 0.300 | 54.6 |
| 线性累积方差 | DDIM | 20 | 617 | 96.4% | 0.335 | 82.1 |

计时使用 4 个 CPU 线程，每批 32 张，预热一次、计时五次取中位数。云端耗时存在波动。固定余弦模型与 DDIM 20 步，CFG 从 1 提高到 3，命中数从 588 升至 637，其中 32 次新增命中来自法术或道具类。五个 CFG 设置的 3,200 张图中没有逐像素复现训练图的样本，这不能排除局部记忆。

## 文件说明

- [课程第 6 讲第 46–47 页](https://github.com/fudan-generative-vision/diffusion-genAI-course/blob/main/slides/L6-Machine-Learning-Frameworks-and-Tools.pdf)给出任务范围。`diffusion.py` 实现数据划分、网络、两种调度及损失，`train.py` 保存 EMA 权重和训练曲线。
- `sample.py` 实现采样器和条件控制。`evaluate.py` 拟合分类器并导出每类计数、距离、重复样本数、混合标签预测分布、逐次耗时及 PNG 对比图。
- `results/` 保存余弦模型的[训练日志](results/train.json)和[评测记录](results/evaluation.json)。`results/linear-variance/` 保存线性组的[训练日志](results/linear-variance/train.json)和[评测记录](results/linear-variance/evaluation.json)。具体浮点结果与硬件、库版本和线程数有关。
- `web/` 是演示源文件。请打开 `build_demo.py` 生成的 HTML，模板本身不含模型数据。
- `Sprite-Diffusion.tex` 记录本次实验。用 XeLaTeX 编译两次，需要 pgfplots 和 Noto CJK、macOS 中文字体或 Fandol。重跑实验不会自动替换文中的数值。
