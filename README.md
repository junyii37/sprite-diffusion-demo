# Exact Timestep Attribution in Five-Step DDIM

[Report (PDF)](reports/Sprite-Diffusion.pdf) · [Training and sampling](docs/baseline.md) · [Reproduction guide](docs/README.md) · [Models and results](results/README.md)

We trained a conditional diffusion model on a CPU to generate 16 × 16 pixel sprites. With just five DDIM updates, **the first interior timestep made the largest absolute contribution to class agreement** across all 14 models we tested. Moving it improved agreement on sprites but generally reduced it on digits and clothing.

<p align="center">
  <img src="results/baseline/cosine/classes.png" width="520" alt="Five rows of generated sprites showing heroes, non-heroes, food, spells or items, and side-facing characters. Each column starts from the same noise.">
  <br>
  <sub>20-step DDIM with guidance weight 1.5. Each column fixes the initial noise. Each row requests a different class.</sub>
</p>

## Generate the sprites

Run these commands from the repository root with Python 3.12. The repository includes the trained weights, so sampling works offline after installation.

~~~bash
python -m pip install -r requirements.txt
python -m sprite_diffusion
~~~

The default command recreates the image above in `run/samples.png`. To compare five and twenty updates, keep the same noise seed and change the step count.

~~~bash
python -m sprite_diffusion --steps 5 --seed 2026 --out run/five.png
~~~

The [sampling guide](docs/baseline.md) covers DDPM, mixed labels, custom timesteps and training from scratch.

## Measuring the contribution of each timestep

Five DDIM updates leave four interior timesteps to choose. For each one, we took the time from a grid uniform in noise variance or a grid uniform in noise angle. We evaluated all 16 combinations and used exact Shapley values to measure each timestep’s contribution to **class agreement**, the fraction of images a classifier assigns to the requested class.

On eight independently trained sprite models, switching the first interior timestep to the angle grid raised agreement by **2.54 to 3.95 percentage points in all 64 comparisons**. Switching any other timestep changed agreement by at most 0.55 points.

![Changes in class agreement for each timestep and the corresponding mean contributions](results/attribution/nodes.png)

Matching noise angles also narrowed the mean absolute gap in class agreement between the cosine and linear variance models from 3.56 to 0.12 percentage points.

On MNIST and Fashion-MNIST, switching the first timestep lowered agreement in 30 of 32 comparisons and left it unchanged in two. Across all three datasets, the same switch increased variation within each class and brought generated pixel distributions closer to those of real images. [See the cross-dataset analysis](docs/attribution.md).

## Repository guide

| Directory | Contents |
| --- | --- |
| [reports/](reports/) | [Main report](reports/Sprite-Diffusion.pdf), [replication supplement](reports/DDIM-Replication.pdf) and LaTeX sources |
| [sprite_diffusion/](sprite_diffusion/) | [Model](sprite_diffusion/diffusion.py), [training](sprite_diffusion/train.py), [sampling](sprite_diffusion/sample.py), [evaluation](sprite_diffusion/evaluate.py) and experiments |
| [docs/](docs/) | Reproduction instructions and study protocols |
| [results/](results/) | Model weights, samples, training logs, per-image predictions and summary tables |
| [tests/](tests/) | Run `python -m tests` to verify the models, predictions and attribution tables offline |

## Contributors

[**junyii37**](https://github.com/junyii37) is the author of this individual project for Diffusion GenAI at Fudan University.

**AI disclosure.** I used [OpenAI Codex](https://github.com/codex) to help implement the models, verify the experiments and prepare the report.
