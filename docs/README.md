# Reproduction guide

[Project overview](../README.md) · [Report](../reports/Sprite-Diffusion.pdf) · [Results index](../results/README.md)

Run all Python commands from the repository root. Install `requirements.txt` for sampling and offline checks. To regenerate figures or prepare the blind rating form, run `python -m pip install -r requirements-study.txt`.

| Report pages | Experiment | Code | Archived results |
| --- | --- | --- | --- |
| 2–4 | [Deduplication, training, sampling and class control](baseline.md) | [Training](../sprite_diffusion/train.py) · [Evaluation](../sprite_diffusion/evaluate.py) | [Baselines](../results/baseline/) |
| 5 | [Comparing timestep grids across training schedules](grids.md) | [grids](../sprite_diffusion/experiments/grids.py) | [Metrics](../results/grid/metrics.json) |
| 5 | [Exact attribution for four interior timesteps](nodes.md) | [nodes](../sprite_diffusion/analysis/nodes.py) | [Contributions](../results/nodes/effects.csv) |
| 6 | [Testing 39 choices for the first interior timestep](first-time.md) | [first_time](../sprite_diffusion/experiments/first_time.py) | [Sweep](../results/first-time/sweep.png) |
| 5–7 | [Replication across training seeds and step counts](replication.md) | [replication](../sprite_diffusion/experiments/replication.py) | [Summary](../results/robust/summary.csv) |
| 7 | [Classifiers and pixel distributions](quality.md) | [quality](../sprite_diffusion/experiments/quality.py) | [Summary](../results/quality/summary.csv) |
| 7–8 | [64 paired comparisons and replication on two more datasets](attribution.md) | [transfer](../sprite_diffusion/experiments/transfer.py) · [attribution](../sprite_diffusion/analysis/attribution.py) | [Contributions](../results/attribution/transfer_nodes.csv) |

## Offline checks

~~~bash
python -m tests
~~~

The test suite reads the bundled weights and predictions and recomputes attribution tables in a temporary directory.

To verify the mirror-disjoint split and the digit and clothing examples against the original images, run the commands below. They download and verify the datasets on first use.

~~~bash
python -m tests.baseline --data data
python -m tests.transfer --data data
~~~

## Code and study protocols

The [experiments](../sprite_diffusion/experiments/) generate and score samples. The [analysis scripts](../sprite_diffusion/analysis/) recompute statistics, and the [plotting scripts](../sprite_diffusion/plots/) produce the report figures. Each guide above includes the commands for its experiment. Save new training and sampling outputs in separate directories under `run/`.

The [protocols](protocols/) record the plans we wrote before running each study. They cover [replication](protocols/replication.md), [a second classifier and pixel metrics](protocols/quality.md), and [digits and clothing](protocols/transfer.md).
