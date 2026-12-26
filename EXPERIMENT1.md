# Five-step DDIM grid comparison

How much of the apparent difference between two noise schedules survives when the sampler traverses comparable noise levels? This experiment uses the two frozen, mirror-disjoint checkpoints from the individual sprite project. It leaves the report and its original sampling results intact.

![Fixed-weight comparison and samples](results/grid/comparison.png)

## Protocol

Both models trained for 12,000 updates with seed 201. Split seed 37 keeps each foreground mask and its horizontal reflection together. The score counts matches between the requested label and a separate CNN trained on the training split only (seed 31415). All four cells use the same classifier, clipping, CFG weight 1.5, five DDIM updates, and initial noise within each batch. Each update uses conditional and unconditional predictions in one batched call.

Write the signal and noise coefficients as cos θ and sin θ. At normalized training time u = t/100, the cosine model has θ = πu/2 while the linear variance model has sin² θ = u. For k from 5 down to 0, target either θ = πk/10 or sin² θ = k/5. Invert the corresponding training schedule and round to the nearest integer timestep. The four grids therefore match their targets up to discretization.

| Training schedule | Spacing | Timesteps | Report draws, matches / 640 | Mean within-class pixel RMS |
|---|---|---|---:|---:|
| Cosine | Variance | 100, 70, 56, 44, 30, 0 | 566 | 0.278 |
| Cosine | Angle (original) | 100, 80, 60, 40, 20, 0 | 604 | 0.299 |
| Linear variance | Variance (original) | 100, 80, 60, 40, 20, 0 | 562 | 0.283 |
| Linear variance | Angle | 100, 90, 65, 35, 10, 0 | 596 | 0.304 |

The original time-uniform comparison mixed two changes. Its 42-match gap fell to 8 matches under equal angles, or 4 under equal variances. Holding the linear variance model fixed, changing from variance to angle spacing recovered 35 matches and lost one. On the cosine model, it recovered 40 and lost two. Both models also showed larger mean pairwise pixel distances under angle spacing. Pixel distance responds to color, shape and noise.

## Paired noise check

The original batch (seed 2026) is separate from the four additional batches below. The same 128 noise draws serve all five classes in each batch. Each entry reports matches out of 640 and the angle-minus-variance difference in percentage points (pp).

| Noise seed | Cosine, variance → angle | Change (pp) | Linear variance, variance → angle | Change (pp) |
|---|---:|---:|---:|---:|
| 20100 | 575 → 602 | +4.22 | 570 → 594 | +3.75 |
| 20101 | 570 → 598 | +4.38 | 560 → 593 | +5.16 |
| 20102 | 574 → 607 | +5.16 | 578 → 599 | +3.28 |
| 20103 | 570 → 600 | +4.69 | 570 → 598 | +4.38 |
| Total, out of 2,560 | 2,289 → 2,407 | +4.61 | 2,278 → 2,384 | +4.14 |

On these additional draws, spells/items accounted for 84 of the 118 net gains for cosine and 81 of 106 for linear variance. Outside that class, gains were 34/2,048 and 25/2,048 respectively. All 21 classifier errors on 258 real held-out images occurred in spells/items. The observed gains concern classifier agreement, with no human quality ratings. The four new batches measure sensitivity to initial noise for one fixed pair of checkpoints. Generalization to other training seeds remains open.

## Reproduction

Use Python 3.12 and run the following from the project root. The first evaluation fetches two checksummed NPY files if missing. Pass --data DIR to use a local copy. No diffusion training is required.

~~~bash
python -m pip install -r requirements.txt
python checks.py
python experiment1.py --out run/grid
~~~

Compare run/grid with [the recorded metrics](results/grid/metrics.json) and [paired predictions](results/grid/predictions.csv). Each CSV row identifies a zero-based noise index, seed and target, with predictions for all four settings. The script checks checkpoint and split hashes, reproduces both original grids against the default sampler, and verifies baseline per-class counts and pixel distances. The PNGs show the first eight draws per class for seed 2026. The comparison graphic shows the first two. To redraw it from the archived files, install matplotlib (tested with 3.10.8) and run `python plot_grid.py`.
