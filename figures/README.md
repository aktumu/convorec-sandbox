# Paper figures

To generate the paper’s simulation figures, install the dependencies listed in the [root README](../README.md#setup), then run this command from the repository root:

```bash
uv run python figures/generate_figures.py
```

The script reads the saved runs in `results/final/` and writes PDFs and PNGs to `figures/images/paper_figures/`. You can do this without an API key or a local catalog index. For each outcome figure, the script also saves the plotted numbers and a list of the simulation runs used to calculate them.

## What goes into each figure?

| Output | What it shows |
| --- | --- |
| `category_heterogeneity` | Ranks all 40 categories by how much shoppers’ preferences vary within each category. |
| `top5_bottom5` (Figure 8) | Tracks purchase rates and revenue over turns for the five highest- and five lowest-heterogeneity categories. |
| `niche_typical_gain_air_purifier`, `niche_typical_gain_laptop` | Compares the per-user revenue gain from seven questions versus zero for niche and typical shoppers. Each category has its own panel and uses all ten runs. |
| `exogenous_abandonment` | Uses the ten runs each for laptops and air purifiers to simulate what happens when shoppers can leave before a recommendation. Only this case study applies the 3% departure probability per question, averaged over 1,000 simulated draws. |

Figure 8 uses all 44 saved runs: ten each for laptops and air purifiers, and three each for the other eight categories. The top five are bags, gloves, laptops, knives, and headphones. The bottom five are humidifiers, razors, briefcases, can openers, and air purifiers. We average repetitions for each persona first, then give each category equal weight within its group. The confidence bands come from resampling personas, keeping each persona’s repetitions together.

The category ranking uses the scores saved in [preference_geometry.json](reference/preference_geometry.json). This file also contains the niche classifications and hashes of the original persona needs. The script checks those hashes against the current persona files and redraws the ranking from the saved scores. The random seeds and bootstrap settings are fixed in the script.

## Model figures

Run `uv run python figures/generate_theory_figures.py` to generate the six PDFs for Figures 2–4 in `figures/images/paper_figures/`. Use `--output-dir` to choose another folder.

Figure 2 varies the niche share under conversion. It shows the gain over immediate recommendation and the welfare difference between the conversion-optimal and welfare-optimal policies. Figure 3 varies the niche share. Panel (a) shows the commission gain over immediate recommendation. Panel (b) evaluates consumer welfare at the commission-optimal fidelity, using the prices sellers choose under that policy, for each effort cost. Both use five niches and a 30% commission. Figure 4 varies heterogeneity from 0 to 5 with ten niches, a niche match scale of 2, and a 10% commission. All three figures use mutual-information costs.

## Plot your own runs

If you followed the rerun commands in the root README, use:

```bash
uv run python figures/generate_figures.py \
  --results-dir results/reruns \
  --output-dir figures/images/reruns
```

Keep the same category folders under `--results-dir` as in `results/final/`. The script picks up each run’s `transcripts.jsonl`.

The paper uses Avenir. If it’s installed, the script picks it up automatically. You can also point to an Avenir font file with `--font-path`. Otherwise, the plots use Matplotlib’s default font.
