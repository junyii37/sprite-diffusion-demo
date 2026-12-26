# Exact timestep attribution in five-step DDIM

The [report](../reports/Sprite-Diffusion.pdf) follows the effect of replacing variance spacing with angle spacing. For the cosine model this changes 70, 56, 44, 30 to 80, 60, 40, 20. For linear variance it changes 80, 60, 40, 20 to 90, 65, 35, 10. The endpoints stay at 100 and 0. Moving an interior time changes the lengths of both adjacent steps.

## Single replacements and average contributions

Each interior position takes one time from either grid. The 16 paths cover every combination. For each position the other three positions give eight contexts. Pair two paths that differ at that position and subtract the variance choice from the angle choice. This leaves the trained weights, initial noise and requested labels fixed.

The Shapley contribution averages a replacement's effect over all 24 possible orders. In the equivalent subset formula, each context with k previous replacements has weight 1 / (4 × C(3, k)). The [analysis](../sprite_diffusion/analysis/attribution.py) computes both expressions, checks agreement and verifies that the four contributions sum to the full change.

![Single changes and Shapley contributions](../results/attribution/nodes.png)

The [exploratory pair](nodes.md) and [four additional training pairs](replication.md) all ranked node 1 first by CNN agreement. The following post hoc breakdown uses the eight additional models. Each row summarizes 64 comparisons at node 1 and 192 at nodes 2–4. The 64 comparisons reuse weights and predictions. Variation across training runs comes from four matched pairs.

| Measure | Range at node 1 | Largest absolute change at nodes 2–4 | Positive / tied / negative at node 1 |
|---|---:|---:|---:|
| CNN agreement (percentage points) | +2.54 to +3.95 | 0.55 | 64 / 0 / 0 |
| Kernel agreement (percentage points) | +1.45 to +3.91 | 0.23 | 64 / 0 / 0 |
| Within-class spread | +0.01749 to +0.02199 | 0.00265 | 64 / 0 / 0 |
| Energy distance statistic | −0.00803 to −0.00547 | 0.00065 | 0 / 0 / 64 |

Lower energy means closer empirical pixel distributions. After removing the spell/item requests, CNN agreement rose in all 64 comparisons. Kernel agreement rose in 38, tied in 22 and fell in four. The [evaluation study](quality.md) gives held-out confusion patterns and class counts.

[Paired paths](../results/attribution/sprite_contrasts.csv) · [Contributions](../results/attribution/sprite_nodes.csv) · [Ranges](../results/attribution/sprite_ranges.csv)

## Replication on digits and clothing

The [design](protocols/transfer.md) fixes one training pair per dataset (seed 206). The [loader](../sprite_diffusion/transfer_data.py) reads [MNIST](https://doi.org/10.24432/C53K8Q) and [Fashion-MNIST](https://arxiv.org/abs/1708.07747) in file order within each class. It resizes to 16 × 16 with antialiased bilinear interpolation and rounds to 8-bit values. Across both splits of each dataset it keeps the first instance of a pattern in either orientation. Each of the ten classes contributes 500 training images and 100 test images. The three input channels carry identical grayscale values. Expanding the condition to ten classes adds 480 parameters to the denoiser.

At each of the 16 grids, the same 512 noise vectors serve ten labels. This gives 5,120 requests per grid and 327,680 across four models. Each CNN trained without random flips and scored 1,000 real test images. The digit CNN recognized 969 correctly and the clothing CNN recognized 853.

Node 1 had the largest absolute contribution to class agreement on all four models. Its contribution was negative on both datasets. In the 32 direct comparisons at node 1, agreement fell 30 times and tied twice. The largest drop was 0.57 percentage points. Spread rose in every comparison and the energy statistic fell in every comparison.

| Dataset | Training | CNN on variance grid | CNN on angle grid | Node 1 CNN contribution (pp) | Node 1 energy contribution |
|---|---|---:|---:|---:|---:|
| MNIST | Cosine | 99.69% | 99.55% | −0.138 | −0.00457 |
| MNIST | Linear variance | 99.69% | 99.65% | −0.039 | −0.00300 |
| Fashion-MNIST | Cosine | 93.34% | 93.22% | −0.355 | −0.00604 |
| Fashion-MNIST | Linear variance | 94.53% | 94.34% | −0.277 | −0.00496 |

On the cosine clothing model, the first switch contributed −0.355 pp while the fourth added +0.176 pp. The full grid changed agreement by −0.117 pp. This partial cancellation makes the individual contributions more informative than the endpoint comparison alone.

The first noise draw for each class appears below for the linear variance models. Rows show the variance grid, the node 1 switch and the angle grid.

![Digits under three grids](../results/transfer/mnist/linear-variance.png)

![Clothing under three grids](../results/transfer/fashion/linear-variance.png)

[Real image scores](../results/attribution/transfer_real.csv) · [All changes](../results/attribution/transfer_contrasts.csv) · [Contributions and endpoint scores](../results/attribution/transfer_nodes.csv)

## Reproduction

Run in the project directory with Python 3.12. The first command needs NumPy and the included records. The figure also needs Matplotlib.

~~~bash
python -m sprite_diffusion.analysis.attribution
python -m pip install -r requirements-study.txt
python -m sprite_diffusion.plots.attribution
~~~

The following commands use the archived weights. The loader downloads the checksummed data on first use. The check verifies both splits, CNN test predictions, displayed examples and selected predictions from direct sampling. Rescoring also fits both CNNs again. Use one job for serial execution.

~~~bash
python -m tests.transfer
python -m sprite_diffusion.experiments.transfer --out run/transfer --jobs 4
python -m sprite_diffusion.analysis.attribution --transfer run/transfer --out run/attribution
~~~

To retrain both pairs, start in a fresh output directory.

~~~bash
for dataset in mnist fashion; do
  for kind in cosine linear-variance; do
    python -m sprite_diffusion.train --dataset "$dataset" --schedule "$kind" --seed 206 --out "run/retrained-transfer/$dataset/$kind"
  done
done
python -m sprite_diffusion.experiments.transfer --models run/retrained-transfer --out run/retrained-transfer --jobs 4
python -m sprite_diffusion.analysis.attribution --models run/retrained-transfer --transfer run/retrained-transfer --out run/new-attribution
python -m tests.transfer --root run/retrained-transfer
~~~
