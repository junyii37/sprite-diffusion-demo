# Models and results

[Project overview](../README.md) · [Reproduction guide](../docs/README.md) · [Report](../reports/Sprite-Diffusion.pdf)

## Trained models

| Dataset | Training seed | Cosine schedule | Linear variance schedule |
| --- | --- | --- | --- |
| Sprites · baseline | 201 | [Model](baseline/cosine/model.pt) | [Model](baseline/linear-variance/model.pt) |
| Sprites · replication | 202 | [Model](robust/models/202/cosine/model.pt) | [Model](robust/models/202/linear-variance/model.pt) |
| Sprites · replication | 203 | [Model](robust/models/203/cosine/model.pt) | [Model](robust/models/203/linear-variance/model.pt) |
| Sprites · replication | 204 | [Model](robust/models/204/cosine/model.pt) | [Model](robust/models/204/linear-variance/model.pt) |
| Sprites · replication | 205 | [Model](robust/models/205/cosine/model.pt) | [Model](robust/models/205/linear-variance/model.pt) |
| MNIST | 206 | [Model](transfer/mnist/cosine/model.pt) | [Model](transfer/mnist/linear-variance/model.pt) |
| Fashion-MNIST | 206 | [Model](transfer/fashion/cosine/model.pt) | [Model](transfer/fashion/linear-variance/model.pt) |

Each checkpoint has a companion `train.json` file with training settings, losses and a checksum for the weights. The two `probe.pt` files contain the classifiers for digits and clothing. To generate digits, run this command from the repository root.

~~~bash
python -m sprite_diffusion --model results/transfer/mnist/cosine/model.pt --steps 5 --spacing angle --out run/digits.png
~~~

## Experiment records

- [baseline/](baseline/) contains the [split audit](baseline/split.json), [sampler comparison](baseline/cosine/samplers.png) and [class guidance examples](baseline/cosine/guidance.png).
- [grid/](grid/) and [nodes/](nodes/) contain the grid comparisons and predictions for all 16 combinations of interior timesteps.
- [first-time/](first-time/) contains the initial sweep and the follow-up with fresh noise draws.
- [robust/](robust/) contains [checkpoint checksums](robust/checkpoints.csv) and replication results for five sampling budgets. [quality/](quality/) contains results from a second classifier and pixel statistics.
- [transfer/](transfer/) contains weights, predictions and examples for digits and clothing. [attribution/](attribution/) collects the paired comparisons and Shapley values across datasets.
