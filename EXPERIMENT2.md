# Which time matters most in five-step DDIM?

Moving the first interior time from 80 to 90 recovered 98 of the 106 net class matches gained by switching the full grid on the linear variance checkpoint. This result uses the four additional noise batches from [Experiment 1](EXPERIMENT1.md), with 2,560 outputs per grid. The original report batch is separate.

![Paired grid changes and average contributions](results/nodes/attribution.png)

## Design

Each grid has six boundary times for five DDIM updates. Starting from equal variance spacing, switch each interior time independently to its angle-spaced counterpart. This gives 16 grids per model. The linear variance model is the main comparison. The cosine model repeats the comparison using its own map from training time to noise level.

| Training schedule | Variance grid | Angle grid |
|---|---|---|
| Linear variance | 100, 80, 60, 40, 20, 0 | 100, 90, 65, 35, 10, 0 |
| Cosine | 100, 70, 56, 44, 30, 0 | 100, 80, 60, 40, 20, 0 |

The mask is the sum of the selected switch values 1, 2, 4 and 8 in reverse sampling order. Mask 1 changes only the first interior time, mask 14 changes the other three, and mask 15 changes all four. The first model call remains at time 100. Moving its destination from 80 to 90 shortens the first jump and changes the next transition as well. The experiment cannot isolate the internal cause of the effect.

All grids share the mirror-disjoint training split, model weights (training seed 201), CFG weight 1.5, classifier (seed 31415) and initial noise. Each seed supplies 128 draws reused across five target classes. The four additional batches use seeds 20100 through 20103. They are the same batches used in Experiment 1. Both endpoint grids reproduce all 12,800 prior predictions. The total of 102,400 evaluations includes those repeated endpoints.

## Linear variance results

| Changed nodes | Full path | Original matches / 640 | Additional matches / 2,560 | Additional mean RMS |
|---|---|---:|---:|---:|
| None | 100, 80, 60, 40, 20, 0 | 562 | 2,278 | 0.282 |
| First | 100, 90, 60, 40, 20, 0 | 595 | 2,376 | 0.301 |
| First two | 100, 90, 65, 40, 20, 0 | 595 | 2,375 | 0.302 |
| Last two | 100, 80, 60, 35, 10, 0 | 566 | 2,281 | 0.284 |
| All except first | 100, 80, 65, 35, 10, 0 | 564 | 2,280 | 0.283 |
| All four | 100, 90, 65, 35, 10, 0 | 596 | 2,384 | 0.303 |

Relative to the baseline, changing only the first interior time gained 101 matches and lost three on the additional batches. For each of the eight possible settings of the remaining nodes, moving 80 to 90 improved agreement by 97 to 104 net matches out of 2,560. The sign was positive in every batch for each setting. The RMS column averages the four batch-level within-class pixel distances defined in Experiment 1.

## Attribution across orders

For each of the 24 possible switch orders, start at mask 0 and add one switch at a time. Credit each change in match rate to the switch just added. Average over orders to obtain each node's Shapley contribution. The contributions sum to the full angle-minus-variance difference before rounding. They differ from the isolated changes because a switch can interact with the other switches.

| Interior position | Linear change | Contribution (pp) | Cosine change | Contribution (pp) |
|---|---|---:|---|---:|
| 1 | 80 → 90 | +3.945 | 70 → 80 | +3.997 |
| 2 | 60 → 65 | +0.026 | 56 → 60 | +0.059 |
| 3 | 40 → 35 | −0.007 | 44 → 40 | −0.059 |
| 4 | 20 → 10 | +0.176 | 30 → 20 | +0.612 |
| Total | | +4.141 | | +4.609 |

The first interior time ranked first in every noise batch for both models. Its contribution on the linear variance checkpoint averaged 3.945 percentage points across orders, about 95.3% of the total gain. The 92.5% figure for the isolated switch answers a different question, how much of the gain can be recovered by changing just one time from the baseline.

Of the 98 net matches gained by that isolated change, 83 came from spells/items and 15 from non-heroes. Excluding spells/items, the gain was 15 out of 2,048 (+0.73 percentage points). The CNN missed 21 of 102 real held-out spells/items and correctly classified all other held-out sprites. Interpret the result as classifier agreement. Human visual quality, robustness to retraining, and the best possible grid remain open questions. All statements are conditional on this pair of weights and these candidate times.

## Files and reproduction

- [Grid summaries](results/nodes/grids.csv) include per-class hits and paired gains and losses relative to mask 0.
- [Node effects](results/nodes/effects.csv) include isolated, last, minimum, maximum and order-averaged effects. Class columns give contributions in percentage points of the overall rate.
- [Batch totals](results/nodes/batches.csv), [paired predictions](results/nodes/predictions.csv) and [configuration](results/nodes/protocol.json) support independent checks. Sample sheets show the first eight draws of each class from seed 2026.

Run the following from the project root with Python 3.12. The offline check uses the standard library and recomputes the effects from the archived predictions, including a second calculation using subset weights.

~~~bash
python check_nodes.py
python -m pip install -r requirements.txt
python experiment2.py --jobs 4 --out run/nodes
python analyze_nodes.py run/nodes
~~~

The first evaluation downloads the two checksummed NPY files unless available in data/. Use --data DIR for a local copy. Diffusion weights are frozen. The evaluation classifier is refitted once. Use --jobs 1 for serial evaluation. To redraw the figure from results/nodes, install matplotlib and run `python plot_nodes.py`.
