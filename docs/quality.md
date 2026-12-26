# Evaluator sensitivity and pixel comparisons

The [individual report](../reports/Sprite-Diffusion.pdf) presents the comparison on page 7. The [evaluation plan](protocols/quality.md) was fixed after the original CNN study and before scoring with the kernel classifier. This follow-up uses the four new training pairs, seeds 202–205, on the same mirror-disjoint split. The selection run with seed 201 is excluded.

## Five-step findings

When both training schedules use the same noise spacing rule, the absolute gap in class agreement shrinks in **all four training pairs** under both classifiers. With angle spacing the CNN favored each training schedule twice. The kernel classifier still favored cosine in every pair, by 0.20 to 1.21 percentage points (pp).

| Quantity in pp, mean ± sample SD over four training pairs | CNN | Gaussian kernel ridge |
|---|---:|---:|
| Absolute gap, uniform time | 3.56 ± 0.44 | 2.82 ± 0.58 |
| Absolute gap, uniform angle | 0.12 ± 0.08 | 0.50 ± 0.48 |
| Absolute gap, uniform variance | 0.48 ± 0.51 | 0.87 ± 0.37 |
| First node contribution, cosine | 3.37 ± 0.49 | 2.37 ± 0.99 |
| First node contribution, linear variance | 3.26 ± 0.35 | 2.31 ± 0.51 |
| Linear variance, 96 minus 90 | 1.49 ± 0.62 | 1.18 ± 0.38 |
| Linear variance, 96 minus 99 | 3.94 ± 0.78 | 1.73 ± 0.69 |
| Cosine, 85 minus 90 | −0.08 ± 0.20 | −0.21 ± 0.18 |
| Cosine, 85 minus 99 | 8.22 ± 0.94 | 4.60 ± 1.47 |

The first node ranked highest among the four Shapley contributions for both evaluators on each of the eight checkpoints. Contributions compare the two sets of candidate times in Table 4 of the report. The final four rows use a different intervention, fixing the last four times at 60, 40, 20 and 0. For linear variance both classifiers favored 96 over 90 and 99 in every pair. For cosine, the relative ranking of 85 and 90 changed across seeds.

## Differences between the classifiers

Each model reuses four noise batches (920100–920103) with 128 draws and five target classes per draw. The four training pairs share the noise panel and data split. Each model has 26 or 27 distinct paths after removing aliases. Across the 212 combinations of checkpoint and path, replaying 542,720 requests reproduced every original CNN label and all batch-level spreads within 0.000001. The requests share noise and model weights. The four training pairs are the units for variation across training runs.

We fit a second classifier using a Gaussian kernel on RGB values in [0,1]. The [specification](protocols/quality.md) sets the bandwidth from the training data. The training set has 1,464 images plus their flips. For class frequency p, each training example receives weight 1/(5p). The dual system adds 0.1 × 5p to each corresponding diagonal entry of the kernel matrix. Predictions use the largest of the five regression outputs.

| On 258 real held-out images | Correct | Accuracy | Macro recall | Spells/items correct |
|---|---:|---:|---:|---:|
| CNN | 237 | 91.86% | 95.88% | 81/102 |
| Kernel ridge | 230 | 89.15% | 94.49% | 76/102 |

The CNN labeled 20 spells/items as side-facing and one as a non-hero. Kernel ridge labeled 20 as non-heroes and six as food. It also classified two non-heroes as food. On the five-step linear variance model with angle spacing, the two classifiers disagreed on 4.60% of generated images. Both classifiers learned from the same training images.

On the fixed tail, moving 90 to 96 added 153 net CNN matches across 10,240 requests. Spells/items accounted for 127 of those. With kernel ridge they accounted for 120 of 121 net matches. The remaining 8,192 requests gained 26 and one match respectively. Those classes already had high scores, which limits the available gain.

| DDIM updates | CNN sensitivity | Kernel sensitivity | CNN excluding spells/items | Kernel excluding spells/items |
|---:|---:|---:|---:|---:|
| 3 | 3.97 | 1.82 | 2.27 | 0.00 |
| 5 | 3.52 | 2.33 | 1.20 | 0.05 |
| 10 | 2.00 | 1.40 | 0.37 | 0.06 |
| 20 | 1.18 | 0.72 | 0.22 | 0.02 |
| 50 | 0.48 | 0.27 | 0.11 | 0.03 |

Sensitivity is the absolute difference in class agreement between angle and variance grids within each checkpoint, averaged over the two models in each pair and then over pairs. All entries are in pp. From three to five updates, mean sensitivity fell for the CNN and rose for kernel ridge. Both measures fell at each tested budget from five to 50 in all four pairs. The 50-step angle grid for linear variance uses the integer projection described in [the replication study](replication.md).

## Pixel comparisons

Spread averages RMS differences across distinct draws of the same requested class. For the energy statistic, we computed twice the mean generated-to-held-out RMS distance, then subtracted both within-set means including diagonal zeros. Each term uses the same class. Each class and 128-draw batch receives equal weight. A smaller value indicates closer empirical distributions under this RGB metric. Nearest is the mean minimum RMS distance to a training image in either orientation.

| Schedule and five-step path | Spread | Energy | Nearest |
|---|---:|---:|---:|
| Cosine, variance grid | 0.2740 | 0.0528 | 0.2121 |
| Cosine, angle grid | 0.2968 | 0.0452 | 0.2111 |
| Linear variance, variance grid | 0.2837 | 0.0493 | 0.2017 |
| Linear variance, angle grid | 0.3043 | 0.0429 | 0.2024 |
| Linear variance, first 90 with fixed tail | 0.3020 | 0.0434 | 0.2014 |
| Linear variance, first 96 with fixed tail | 0.3074 | 0.0423 | 0.1986 |

At five steps, changing from the variance grid to the angle grid raised spread and reduced energy on all eight checkpoints. Moving 90 to 96 on the fixed tail did the same on all four linear variance models, while reducing nearest distance. No generated image matched any training image or mirror exactly after rounding to 8-bit RGB. The nearest-neighbor column measures the distance to the closest training example.

## Reproduction

From the root, run the following with NumPy installed. The offline analysis uses the bundled [CNN archive](../results/robust/protocol.json) and [second evaluation](../results/quality/evaluation.json). The checker uses subset weights to verify the permutation-based contributions and recomputes the central contrasts from predicted labels.

~~~bash
python -m sprite_diffusion.analysis.quality
python -m tests.quality
~~~

To regenerate the second evaluation from all eight archived checkpoints and the raw course data, run the following. The data loader fetches the two checksummed files if absent. Use --data DIR for an existing copy and --jobs 1 for one CPU worker. The replay requires the archived CNN predictions to match exactly. A different PyTorch build or CPU may produce small numerical differences.

~~~bash
python -m pip install -r requirements.txt
python -m sprite_diffusion.experiments.quality --out run/quality --jobs 4
python -m sprite_diffusion.analysis.quality run/quality
python -m tests.quality run/quality
~~~

Each NPZ contains predicted class indices ordered by batch, path, target and draw. Its metrics array replaces the draw axis with spread, nearest distance, exact copy count and energy. The original [protocol](../results/robust/protocol.json) defines path order and aliases. See the [summary](../results/quality/summary.csv), [real-image results](../results/quality/real.csv), [individual path scores](../results/quality/cells.csv), [pixel comparisons](../results/quality/pixels.csv), [paired contrasts](../results/quality/pairs.csv), [contributions](../results/quality/nodes.csv), [first-time contrasts](../results/quality/first.csv) and [budget contrasts](../results/quality/budget.csv).

## Optional blinded comparison

No human responses were used. The form contains the first 20 draws of fresh noise seed 760031, one for each combination of training seed and target. It compares five-step time and angle spacing on the linear variance model. Order is shuffled. Each setting is shown on the left twice per class. Class fit and visual quality are separate questions with ties allowed. A single form is a descriptive pilot.

~~~bash
python -m pip install -r requirements-study.txt
python -m sprite_diffusion.experiments.blind --make run/ratings.pdf
~~~

Give a rater only the blank PDF. The rater can use a form-capable viewer and save a filled copy without flattening it. To tally one completed form, run the following command. Incomplete responses produce no score.

~~~bash
python -m sprite_diffusion.experiments.blind --score run/filled.pdf
~~~
