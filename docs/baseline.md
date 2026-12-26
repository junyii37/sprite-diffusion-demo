# Sprite baselines and reproduction guide

Run all commands from the [repository root](../README.md).

## Keeping mirrored images in the same split

The [course dataset](https://github.com/Ryota-Kawamura/How-Diffusion-Models-Work/tree/c8c795484de1715778375747a018b4032c5de0ba) contains 50 copies of a block of 1,788 images, for a total of 89,400 records. The last 894 images in each block are horizontal reflections of the first 894. Removing exact RGB duplicates leaves 1,722 images, or 891 groups when we also merge reflections. A stratified random split can place opposite orientations of the same sprite in different sets. This matters because the evaluation classifier uses random horizontal flips during training.

The diffusion models and classifiers share a split built by `sprite_diffusion.diffusion.dataset`. We use three steps.

1. Verify the SHA-256 checksums, remove exact RGB duplicates and check that duplicate labels agree.
2. Mark a pixel as foreground if any of its three 8-bit RGB channels falls below 240. Pack each foreground mask and its horizontal reflection into bytes. Use the lexicographically smaller byte string as the group key. Keep the original colors and orientation of each training image.
3. Within each class, use seed 37 to sample about 15% of the groups until the held-out image count also matches the original class quota. The training set contains 1,464 images in 506 groups. The held-out set contains 258 images in 90 groups. Group sizes vary, so individual images can have different selection probabilities.

| Held-out images with a training match (out of 258) | Stratified after RGB deduplication | Grouped by mask and reflection |
|---|---:|---:|
| Identical RGB image | 0 | 0 |
| Identical RGB image after a horizontal flip | 216 | 0 |
| Identical foreground mask in either orientation | 236 | 0 |

The [split manifest](../results/baseline/split.json) records class counts and checksums for both sets. The masks approximate the nonwhite part of each sprite. Counting reflections together, the 258 held-out images contain 131 distinct RGB patterns and 90 foreground masks.

## Generate samples

We tested these commands with Python 3.12 and PyTorch 2.7.1 on CPU. Installation requires internet access. After installation, the model checks and sampling commands work offline.

```bash
python -m pip install -r requirements.txt
python -m tests.baseline
python -m sprite_diffusion --model results/baseline/cosine/model.pt --method ddim --steps 20 --cfg 1.5 --seed 2026 --columns 8 --out run/samples.png
python -m sprite_diffusion --model results/baseline/cosine/model.pt --method ddpm --seed 2026 --out run/ddpm.png
python -m sprite_diffusion --model results/baseline/cosine/model.pt --context 0.5 0 0 0 0.5 --out run/mixed.png
```

The five conditioning weights correspond to hero, non-hero, food, spell/item and side-facing character, in that order. They control label mixing and do not represent output probabilities. By default, each column reuses the same initial noise across all five sprite classes or all ten digit or clothing classes. DDPM uses all 100 reverse steps.

### Compare three five-step grids

We keep the linear variance model, initial noise and guidance weight fixed. The second run moves just the first interior timestep from 80 to 90. The third switches all four interior timesteps to the angle grid. Compare the same position across all three images. The sampler prints the actual timesteps. DDIM supports `time`, `angle` and `variance` for `--spacing`.

```bash
python -m sprite_diffusion --model results/robust/models/202/linear-variance/model.pt --steps 5 --seed 920100 --spacing time --out run/time.png
python -m sprite_diffusion --model results/robust/models/202/linear-variance/model.pt --grid 100 90 60 40 20 0 --seed 920100 --out run/first.png
python -m sprite_diffusion --model results/robust/models/202/linear-variance/model.pt --steps 5 --seed 920100 --spacing angle --out run/angle.png
```

The following commands need only NumPy and the archived predictions. They recompute the tables and summary values for Sections 5, 7 and 8 offline, without downloading data or retraining.

```bash
python -m sprite_diffusion.analysis.replication
python -m tests.replication
python -m sprite_diffusion.analysis.quality
python -m tests.quality
python -m sprite_diffusion.analysis.attribution
```

## Verify the split and retrain

The first dataset request downloads two NPY files to `data/`. You can also place matching copies there in advance. See [diffusion.py](../sprite_diffusion/diffusion.py) for the source URLs and checksums.

```bash
python -m sprite_diffusion.analysis.split
python -m tests.baseline --data data

python -m sprite_diffusion.train --schedule cosine --out run/cosine
python -m sprite_diffusion.train --schedule linear-variance --out run/linear-variance
python -m sprite_diffusion.evaluate --run run/cosine
python -m sprite_diffusion.evaluate --run run/linear-variance
```

These commands train one baseline per schedule with seed 201. Each run uses 12,000 updates, batches of 48 and one CPU thread. We save the exponential moving average of the parameters at the final update. Both training and evaluation use the mirror-disjoint split by default. Choose an empty directory for each training run. Evaluation checks the training data and model checksums to prevent mixing weights from different splits. Logged training times include pauses, so they are unsuitable for speed comparisons.

We refit the evaluation classifier on the training images with seed 31415. All five classes share 128 initial noise draws from seed 2026. We time batches of 32 samples and report the median of five runs after one warm-up. Timing depends on hardware and load. Sections 3 and 4 use this baseline pair. Later experiments use four additional training pairs with seeds 202–205. Class agreement measures how often a classifier recognizes the requested class. We did not collect human preference ratings.

- [Cosine model](../results/baseline/cosine/model.pt) and [evaluation](../results/baseline/cosine/evaluation.json)
- [Linear variance model](../results/baseline/linear-variance/model.pt) and [evaluation](../results/baseline/linear-variance/evaluation.json)
- [Report source](../reports/Sprite-Diffusion.tex) with Latin Modern fonts and PGFPlots figures. Run `(cd reports && xelatex Sprite-Diffusion.tex)` twice from the repository root to resolve cross-references.

**AI disclosure.** I used OpenAI Codex for implementation, experimental checks and report preparation.
