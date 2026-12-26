# Replication plan for experiments 3 and 4

This plan fixes the comparisons before scoring the new models. The unit for reporting variation is a **matched pair of training runs**. The two models in each pair share the initialization seed, data partition, minibatch sequence, diffusion times, input noise and label dropout draws. Their training schedules differ. Keep all final 12,000-update EMA checkpoints, with no loss-based selection.

- Seed 201 supplied the original findings. Seeds 202–205 are the replication set. Report each pair, then means and sample standard deviations on the four replications and on all five pairs separately.
- Hold the mirror-disjoint split, CNN seed 31415, class balance, clipping, CFG scale 1.5 and five classes fixed. Every configuration uses the same four new noise batches (920100–920103), each comprising 128 noise vectors crossed with the five requested classes. This gives 2,560 outputs per setting and training run. Reuse within a vector, across grids and across models makes the comparisons paired.
- The primary endpoint is the percentage of requested classes recognized by the CNN. Retain raw class predictions, spell/item counts and scores with spells/items excluded. Pixel spread and paired prediction changes are descriptive checks. Human preference and generalization to other datasets are outside this design.

## Experiment 3

1. Compute the cosine-minus-linear class match gap under time, angle and cumulative variance spacing. Check if both common spacings reduce the **absolute gap within each pair** at five steps. Preserve signed differences as well.
2. Evaluate the same 16 grids per model as in Experiment 2. Attribute the change from variance to angle spacing by averaging over all 24 switch orders. Check whether the first interior time has the largest contribution, report absolute percentage points and avoid treating a ratio with a near-zero denominator as stable.
3. On the path 100 → t → 60 → 40 → 20 → 0, compare t = 96 with 90 and 99 for linear variance. Keep the previously selected t = 85 for cosine with the same controls. Include 80 as the original reference. No new search or choice of peak is allowed.

## Experiment 4

Compare 3, 5, 10, 20 and 50 DDIM updates with the same initial noise and guidance. Time spacing coincides with angle spacing on cosine and with variance spacing on linear variance. Evaluate identical grids once and record aliases. For each checkpoint and budget compute the signed angle-minus-variance change and its magnitude. The primary measure of sensitivity is the mean of the two within-checkpoint magnitudes for each training pair. Compare 3 and 5 steps with 20 and 50, and show all intermediate points to check monotonicity. Also count requests whose predicted label changes, which can reveal offsetting gains and losses.

The training horizon is 100. Map target noise levels back to continuous time, round to the nearest integer and preserve both endpoints. If this creates ties, choose strictly ordered integer times minimizing total squared displacement in training indices by dynamic programming. The sole affected case is linear variance at 50 angle-spaced updates. Report that case as approximate and inspect the 3–20 step range separately.

The score differences describe these training pairs with one shared evaluation CNN and one common set of noise vectors. A large sample of generated images does not substitute for additional training runs.
