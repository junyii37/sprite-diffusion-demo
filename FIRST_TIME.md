# How short should the first DDIM step be?

[Experiment 2](EXPERIMENT2.md) found that moving the first interior time from 80 to 90 accounted for most of the improvement on the linear variance model. Does shortening the first step further keep helping?

**The gain reverses near the endpoint.** With five updates and the same linear variance checkpoint, a first step from 100 to 96 improved the requested-class match rate over 100 to 90 in all eight new noise batches. Shortening it to 100 to 99 erased almost the entire gain over the original grid. A single class, spells/items, accounted for the improvement from 90 to 96.

![Full sweep and paired comparisons with fresh noise](results/first-time/sweep.png)

## Selection and confirmation

We tested every integer t from 61 to 99 on the path **100 → t → 60 → 40 → 20 → 0**. Both models used the same noise draws, guidance scale 1.5, clipping rule and evaluation CNN. Each model used one frozen checkpoint from training seed 201, after 12,000 updates on the mirror-disjoint split. The classifier was trained on the training split with seed 31415.

1. **Scan.** Four batches from Experiment 2 (seeds 20100–20103) provided 512 noise vectors. We reused each vector for five classes, giving 2,560 outputs per time and model. The report batch (seed 2026) stayed separate. All 12,800 predictions shared with Experiment 2 matched exactly.
2. **Lock the choice.** We maximized pooled class matches, breaking ties in favor of the smaller t. Linear variance tied at 96 and 97 (2,420/2,560), and cosine tied at 85 and 87 (2,435/2,560). We recorded 96 and 85 in the [protocol](results/first-time/protocol.json) before sampling the confirmation batches.
3. **Confirm.** Eight fresh batches (seeds 820100–820107) supplied 1,024 noise vectors. Each model ran at its selected time and at 80, 90 and 99. The table reports only these new draws. The other tied candidates were outside this confirmation set.

| Model | First interior time | CNN matches / 5,120 | Rate | Spells/items / 1,024 | Other four classes / 4,096 | Mean RMS |
|---|---:|---:|---:|---:|---:|---:|
| Linear variance | 80 | 4,526 | 88.40% | 534 | 3,992 | 0.283 |
| Linear variance | 90 | 4,730 | 92.38% | 700 | 4,030 | 0.303 |
| Linear variance | **96** | **4,827** | **94.28%** | **798** | 4,029 | 0.308 |
| Linear variance | 99 | 4,531 | 88.50% | 563 | 3,968 | 0.275 |
| Cosine | 80 | 4,776 | 93.28% | 716 | 4,060 | 0.301 |
| Cosine | **85** | **4,856** | **94.84%** | **790** | 4,066 | 0.306 |
| Cosine | 90 | 4,876 | 95.23% | 809 | 4,067 | 0.305 |
| Cosine | 99 | 4,371 | 85.37% | 395 | 3,976 | 0.255 |

Bold rows identify the choices made on the scan. RMS averages within-class pairwise pixel distances on the [0, 1] scale, first within each batch and then over batches, as in [Experiment 1](EXPERIMENT1.md). This measure responds to color, shape and residual noise.

## How strong is the evidence?

For linear variance, changing 90 to 96 gained 118 matches and lost 21, a net **+1.89 percentage points** (paired 95% interval +1.46 to +2.34). Moving from 96 to 99 then cost **5.78 points** (loss of 5.18 to 6.41). At 99 the difference from the original time 80 was just +0.10 points (−0.45 to +0.63). Differences use unrounded counts.

For cosine, the scan gave 85 just two more matches than 90 out of 2,560. On fresh draws 90 led 85 by 20 matches, or **+0.39 points** (+0.10 to +0.70). The ranking near the top changed. The drop at 99 was much larger, at 9.86 points relative to 90. Neither scan establishes a unique optimum.

Each interval uses the 2.5th and 97.5th percentiles of 20,000 paired bootstrap resamples (seed 62813). We sampled 1,024 noise vectors with replacement and kept each vector's five class requests and both settings together. Intervals are pointwise, without adjustment for multiple comparisons. They quantify variation from fresh noise with the same weights and classifier. Variation across training runs remains unmeasured.

## What changed in the images?

The linear model gained 98 spell/item matches from 90 to 96. Across the remaining four classes it lost one net match, moving from 98.39% to 98.36%. On real held-out images the CNN missed 21 of 102 spells/items and classified all 156 other images correctly. This concentration of errors limits how far we can interpret a higher match rate as better visual quality.

![Same ten noise vectors under all four settings, with the classifier labels](results/first-time/spells.png)

The figure shows the first ten spell/item requests from the first confirmation batch in their original order. In column #2 the blue shape remains recognizable across rows while the CNN assigns three different labels. The grid illustrates why a human assessment would address a separate question.

## Why the first two steps have to be considered together

For the linear variance model the first DDIM update combines the same clipped clean estimate and initial noise for every t. With initial noise z and first estimate x̂₀, the state after that update is

$$
x_t = \sqrt{1-t/100}\,\hat{x}_0 + \sqrt{t/100}\,z.
$$

At 90, 96 and 99 the coefficient on the first estimate is 0.316, 0.200 and 0.100. At the same time, the second step to 60 spans 30, 36 and 39 indices. The sweep identifies the effect of moving their shared boundary. It cannot separate the two effects. The cosine model maps time to signal differently, so an identical integer step can cover a different range of noise levels. The [full curve](results/first-time/curve.csv) gives both step lengths and their noise-angle equivalents.

## Reproduction

Run from the project root with Python 3.12. The offline analysis needs only NumPy and the archived files. It checks the scan choices, all 290,560 predictions against batch counts, and the four shared grids against Experiment 2. The total includes the report batch and the repeated grids.

~~~bash
python -m pip install 'numpy>=1.26,<3'
python analyze_first_time.py
~~~

To regenerate the samples, analysis and figures, use the included weights. The first run fetches the checksummed dataset if absent. Pass --data DIR for an existing copy and --jobs 1 for serial evaluation. Plotting uses the frozen linear variance model to reconstruct the displayed samples.

~~~bash
python -m pip install -r requirements.txt
python -m pip install matplotlib==3.10.8
python first_time.py --out run/first-time --jobs 4
python analyze_first_time.py run/first-time
python plot_first_time.py run/first-time
~~~

The [scan predictions](results/first-time/scan_predictions.csv) include the separate report seed. The [confirmation predictions](results/first-time/confirmation_predictions.csv) use the selected time for each model in the last column. [Batch summaries](results/first-time/batches.csv) contain the pixel distances and class counts. [Paired contrasts](results/first-time/paired.csv) give the larger time minus the smaller time, including net match counts by class. Panel B reverses the sign and interval endpoints where needed to show the selected time minus each alternative.
