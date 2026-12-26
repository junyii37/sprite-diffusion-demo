# Timestep placement in few-step DDIM

[Two-page English supplement](../reports/DDIM-Replication.pdf) · [LaTeX source](../reports/DDIM-Replication.tex) · [Design fixed before evaluation](protocols/replication.md)

Four newly trained pairs reproduce the original five-step finding on fresh noise. **Matching the noise grid substantially narrows the observed class agreement gap between training schedules.** The highest contribution came from the first interior time in all ten models. The comparison concerns five-step DDIM on the mirror-disjoint sprite split, with one CNN and guidance 1.5.

![Five-step gaps and sensitivity across budgets](../results/robust/overview.png)

## Experiment 3. Retraining and the five-step gap

All figures below use fresh draws, including for seed 201. Each cell in the first three columns is the mean of within-pair absolute gaps, avoiding cancellation when the direction changes. Each ± gives the sample SD across training seeds, in percentage points (pp). The final two columns hold the linear variance checkpoint fixed and move only the first interior time. The original pair was used to select t = 96, so the four new pairs are the main replication.

| Training seeds | Time | Angle | Variance | 96 minus 90 | 96 minus 99 |
|---|---:|---:|---:|---:|---:|
| Original 201 | 4.22 | 0.27 | 0.39 | +1.17 | +5.47 |
| New 202–205 | 3.56 ± 0.44 | 0.12 ± 0.08 | 0.48 ± 0.51 | +1.49 ± 0.62 | +3.94 ± 0.78 |
| All five | 3.70 ± 0.48 | 0.15 ± 0.10 | 0.46 ± 0.44 | +1.43 ± 0.55 | +4.24 ± 0.96 |

Under uniform time the cosine model led in all five pairs. Under common angle spacing, the four new pairs split two wins each, with absolute differences of 2–6 matches out of 2,560. Common variance spacing also narrowed the gap every time.

The first switch had the largest Shapley contribution in all ten models. Among the new checkpoints, it contributed 3.37 ± 0.49 pp of a total 3.44 pp for cosine and 3.26 ± 0.35 pp of 3.60 pp for linear variance. These are means over the same 16 grids and 24 switch orders as [Experiment 2](nodes.md).

On 100 → t → 60 → 40 → 20 → 0, the linear variance checkpoint at 96 beat 90 and 99 for all four new training seeds. The [earlier selection](first-time.md) was frozen. For cosine, 85 and 90 each led twice, while 85 led 99 by 8.22 ± 0.94 pp on average. The one-index opening step at 99 consistently reduced agreement relative to the selected times.

## Experiment 4. Dependence on the step budget

The following values express how much the class match rate changes within the same model when switching between angle and variance spacing. They are distinct from the between-model gaps in the first table.

| Steps | Sensitivity, new pairs (pp) | Sensitivity, all five (pp) | New pairs excluding spells/items (pp) | Changed CNN labels, new pairs |
|---:|---:|---:|---:|---:|
| 3 | 3.97 ± 0.48 | 3.98 ± 0.41 | 2.27 | 4.84% |
| 5 | 3.52 ± 0.28 | 3.73 ± 0.52 | 1.20 | 4.72% |
| 10 | 2.00 ± 0.41 | 2.04 ± 0.37 | 0.37 | 3.29% |
| 20 | 1.18 ± 0.44 | 1.16 ± 0.38 | 0.22 | 2.22% |
| 50 | 0.48 ± 0.16 | 0.44 ± 0.16 | 0.11 | 0.99% |

Every new pair showed decreasing sensitivity across these budgets. Each pair, including the original, showed a decrease from five through 50 steps. For seed 201 it rose from 4.02 to 4.55 pp from three to five steps, a counterexample to strict monotonicity. The decline from five to 20 steps holds independently of the 50-step projection.

At 50 steps, rounding the ideal linear variance model's angle grid creates six repeated indices. The recorded path minimizes squared time error under strict ordering. Its largest displacement is 2.55 training indices. This comparison therefore uses an approximate angle grid.

![Paired spell and item examples from seed 202](../results/robust/samples.png)

Each group shows the same first three noise draws under a different budget. Teal underlines indicate a classifier match and orange underlines indicate a miss. These examples illustrate the predictions without filtering by score.

## Class effects and evaluation

Spells/items accounted for 127 of 153 net matches gained by moving 90 to 96 on the four new linear variance models. Other requests gained 26 matches across 8,192 evaluations (+0.32 pp). The CNN made all 21 of its real held-out errors on spells/items. The four training pairs share a split, a noise panel and a CNN. [A second evaluation](quality.md) compares these results with kernel ridge and pixel distances.

## Reading the results

The [plan](protocols/replication.md) fixed the seeds, contrasts and endpoints before scoring. The [protocol](../results/robust/protocol.json) records the exact grids, the training split and evaluation fingerprints. Time spacing repeats one of the two noise grids for each model. The five-step study and the budget study also share cells. Each distinct path has one archive entry with aliases.

| Artifact | Unit and interpretation |
|---|---|
| [Training records](../results/robust/checkpoints.csv) | One row per checkpoint, with final held-out loss and file digests |
| [Grid scores](../results/robust/cells.csv) | One row per distinct path with class counts and mean within-class pixel RMS |
| [Paired comparisons](../results/robust/pairs.csv) | One training pair at one step budget. Gaps are cosine minus linear, with within-pair absolute values in separate columns |
| [Node contributions](../results/robust/nodes.csv) | One Shapley contribution per checkpoint and interior position, including its smallest and largest marginal effects |
| [First interior time](../results/robust/first.csv) | The fixed-tail contrast t minus reference. Class columns give net match counts |
| [Budgets](../results/robust/budget.csv) | Within a checkpoint, angle minus variance at each step count. The changed-label column counts any prediction change |
| [Summary](../results/robust/summary.csv) | Mean, sample SD, minimum and maximum for each metric. The new set contains 202–205. The all set includes 201 |

For each pair and budget, sensitivity is the average of the two absolute angle-minus-variance differences. The corresponding non-spell metric drops spells/items and uses 2,048 requests per checkpoint and setting. Each no-spell result is descriptive. The first time was chosen with the full five-class metric in the earlier study.

The archive contains 265 distinct checkpoint and path combinations. Each NPZ contains predicted class indices with dimensions (noise batch, path, requested class, draw) and batch-level within-class RMS with the last dimension removed. The order of paths is in names. The same noise batch and draw identify a pair across all models and paths. The stored predictions cover 678,400 outputs. The figure uses the first three draws for spell/item requests in the first new batch of seed 202.

## Reproduction

Run from the project root with Python 3.12. The analysis and independent audit only need NumPy and the included files. The audit checks the integer paths, recomputes class counts, uses a second formula based on subset weights for the node effects, and checks the arithmetic in the summary.

~~~bash
python -m pip install 'numpy>=1.26,<3'
python -m sprite_diffusion.analysis.replication
python -m tests.replication
~~~

To regenerate the scores from the supplied weights, use the following commands. The evaluator fits the CNN on training images only. It fetches the checksummed course data if absent. Use --data DIR for an existing copy. Use --jobs 1 to reduce peak memory.

~~~bash
python -m pip install -r requirements.txt
python -m pip install matplotlib==3.10.8
python -m sprite_diffusion.experiments.replication --verify-only
python -m sprite_diffusion.experiments.replication --jobs 4 --out run/robust
python -m sprite_diffusion.analysis.replication run/robust
python -m tests.replication run/robust
python -m sprite_diffusion.plots.replication run/robust
~~~

The evaluator verifies the final validation losses and replays 2,560 labels from [Experiment 2](nodes.md). To save CPU time, identical deterministic prefixes share model calls within each fixed noise and class batch. The verification command compares every path on a 32-draw batch with an independent call to the original sampler. The step counts in this report describe sampling a single grid in isolation.

To retrain the four additional pairs, use an empty destination. The commands below run serially. A fresh evaluation should use a separate output directory to avoid mixing checkpoints.

~~~bash
for seed in 202 203 204 205; do
  for model in cosine linear-variance; do
    python -m sprite_diffusion.train --seed "$seed" --schedule "$model" --out "run/new-models/$seed/$model"
  done
done
python -m sprite_diffusion.experiments.replication --models run/new-models --out run/retrained --jobs 4
python -m sprite_diffusion.analysis.replication run/retrained --models run/new-models
python -m tests.replication run/retrained
python -m sprite_diffusion.plots.replication run/retrained --models run/new-models
~~~

The archived seed 201 checkpoints anchor the earlier work. Hardware and library differences can affect floating-point predictions. This run used CPU PyTorch 2.7.1 with one thread per worker. To rebuild the archived supplement, run the following commands from the root. Its narrative discusses the recorded results.

~~~bash
python -m sprite_diffusion.plots.replication
(cd reports && xelatex DDIM-Replication.tex)
(cd reports && xelatex DDIM-Replication.tex)
~~~
