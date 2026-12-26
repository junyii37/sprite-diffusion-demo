# Reports

| Report | PDF | LaTeX |
| --- | --- | --- |
| Exact Timestep Attribution in Five-Step DDIM | [8 pages](Sprite-Diffusion.pdf) | [Source](Sprite-Diffusion.tex) |
| Timestep Placement in Few-Step DDIM | [2-page supplement](DDIM-Replication.pdf) | [Source](DDIM-Replication.tex) |

The main report covers training, sampling, class control and experiments on sprites, digits and clothing. The supplement gives the results for each sprite training seed and sampling budget.

## Build

Run from the repository root with XeLaTeX, Latin Modern and PGFPlots installed. Both documents use the archived figures and tables in [results](../results/).

~~~bash
cd reports
for paper in Sprite-Diffusion DDIM-Replication; do
  xelatex -halt-on-error "$paper.tex"
  xelatex -halt-on-error "$paper.tex"
done
~~~

[Project overview](../README.md) · [Reproduction guide](../docs/README.md)
