"""Generate the sandbox charts for the journal draft.

Writes the 40-category heterogeneity ranking, top/bottom-5 comparison, niche vs
typical gain, and exogenous abandonment figures used in the paper.

Run from the repository root: uv run python figures/generate_figures.py
Reads saved results only; no model calls or network requests.
"""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent


def find_runs(results_dir, category):
    """Use every saved run for this category under the supplied results folder."""
    runs = sorted(path.parent for path in (results_dir / category).rglob('transcripts.jsonl'))
    if not runs:
        raise ValueError(f'No runs found for {category}: {results_dir}')
    return runs


def save(fig, output, name, dpi=250):
    for ext in ('png', 'pdf'):
        fig.savefig(output / f'{name}.{ext}', dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def folder_name(score_row):
    """Map a geometry score entry such as 'air purifier_med' to its results folder name 'air_purifier'."""
    return score_row['category'].removesuffix('_med').replace(' ', '_')


def validate_geometry(geometry):
    """Ensure the frozen classifications still match the experiment personas."""
    scores = sorted(geometry['scores'], key=lambda row: row['heterogeneity'], reverse=True)
    for category in [folder_name(row) for row in scores[:5] + scores[-5:]]:
        path = HERE.parent / 'data/personas' / f'{category}.json'
        personas = json.loads(path.read_text())['personas']
        records = {record['id']: record for record in geometry['classifications'][category]}
        assert {persona['id'] for persona in personas} == set(records)
        for persona in personas:
            need_hash = hashlib.sha256(persona['ground_truth_need'].encode()).hexdigest()
            assert need_hash == records[persona['id']]['need_sha256']


def category_heterogeneity(geometry, output):
    """Create the 40-category heterogeneity ranking using saved heterogeneity scores."""
    BLUE, RED, GRAY = '#3498db', '#e74c3c', '#95a5a6'
    scores = sorted(geometry['scores'], key=lambda row: row['heterogeneity'], reverse=True)
    assert len(scores) == 40
    for row in scores:
        category = folder_name(row)
        mean_distance = np.mean([persona['distance'] for persona in geometry['classifications'][category]])
        assert np.isclose(mean_distance, row['heterogeneity'], atol=1e-6)
    heterogeneity = np.array([row['heterogeneity'] for row in scores])
    positions = np.arange(40)
    median = np.median(heterogeneity)
    highlighted = [i < 5 or i >= 35 for i in positions]
    fig, ax = plt.subplots(figsize=(14, 12))
    ax.barh(positions, heterogeneity, color=[RED if i < 5 else BLUE if i >= 35 else GRAY for i in positions],
            edgecolor='white', lw=.5)
    ax.set_yticks(positions, [folder_name(row).replace('_', ' ') for row in scores], fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, heterogeneity.max() + max(.0065, heterogeneity.max() * .09))
    for i, value in enumerate(heterogeneity):
        if highlighted[i]:  # label only the top and bottom five bars
            ax.annotate(f'{value:.4f}', (value, i), xytext=(4, 0), textcoords='offset points',
                        va='center', fontsize=8, color='#333333')
    ax.axvline(median, color='#222222', ls='--', lw=2.5)
    ax.set_xlabel('Heterogeneity Score', fontsize=16)
    ax.set_ylabel('Product Category', fontsize=16)
    ax.tick_params(axis='x', labelsize=9)
    ax.set_title('User Preference Heterogeneity Across 40 Product Categories\n'
                 'Blue = Lowest 5 (Uniform) | Red = Highest 5 (Diverse) | Gray = Middle 30', fontsize=16)
    ax.legend(handles=[Patch(facecolor=RED, label='Top 5 Highest (Diverse Preferences)'),
                       Patch(facecolor=BLUE, label='Top 5 Lowest (Uniform Preferences)'),
                       Patch(facecolor=GRAY, label='Middle 30 Categories'),
                       plt.Line2D([], [], color='#222222', ls='--', lw=2.5, label=f'Median: {median:.4f}')],
              loc='lower right', fontsize=16)
    ax.grid(True, axis='x', alpha=.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, output, 'category_heterogeneity')


def top_bottom_comparison(results_dir, output_dir, geometry, bootstrap=3000, seed=20260101, group_size=5):
    scores = sorted(geometry['scores'], key=lambda row: row['heterogeneity'], reverse=True)
    high = [folder_name(row) for row in scores[:group_size]]
    low = [folder_name(row) for row in scores[-group_size:]]
    persona_means_by_category, categories = {}, {}
    rng = np.random.default_rng(seed)
    for category in high + low:
        runs = find_runs(results_dir, category)
        values, sources, missing = load_outcomes(runs)
        # Average repeats within each persona before bootstrapping personas.
        persona_means = np.nanmean(values, axis=0)
        assert np.isfinite(persona_means).all()
        persona_means_by_category[category] = persona_means
        categories[category] = {'runs': len(runs), 'mean': persona_means.mean(0).tolist(),
                                'sources': sources, 'missing': missing}
    report = {'groups': {'high': high, 'low': low}, 'categories': categories,
              'revenue_aggregation': 'Mean of category-specific ratios to depth-zero revenue; categories equally weighted.',
              'intervals': 'Pointwise 95% persona-bootstrap intervals; repeats and depths kept together.',
              'bootstrap_draws': bootstrap, 'seed': seed, 'curves': {}}
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
    for key, group, color, marker, label in [
        ('high', high, '#e74c3c', 'o', f'High Heterogeneity ($k={group_size}$)'),
        ('low', low, '#3498db', 's', f'Low Heterogeneity ($k={group_size}$)'),
    ]:
        means = np.array([persona_means_by_category[category].mean(0) for category in group])
        point = np.stack([means[:, :, 0].mean(0),
                          (means[:, :, 1] / means[:, 0, 1, None]).mean(0)], axis=-1)
        samples = []
        for category in group:
            persona_means = persona_means_by_category[category]
            sample = rng.integers(0, len(persona_means), (bootstrap, len(persona_means)))
            boot_means = persona_means[sample].mean(1)
            assert (boot_means[:, 0, 1] > 0).all()
            boot_means[:, :, 1] /= boot_means[:, 0, 1, None]
            samples.append(boot_means)
        ci = np.quantile(np.mean(samples, axis=0), [.025, .975], axis=0)
        report['curves'][key] = {'mean': point.tolist(), 'ci95': ci.tolist()}
        for metric, ax in enumerate(axs):
            ax.plot(range(8), point[:, metric], color=color, marker=marker, lw=2, label=label)
            ax.fill_between(range(8), ci[0, :, metric], ci[1, :, metric], color=color, alpha=.25)
    for metric, ax in enumerate(axs):
        ax.set(xlabel='Turn', ylabel='Purchase Rate' if metric == 0 else 'Revenue Ratio (vs. Turn 0)', xticks=range(8))
        ax.grid(alpha=.3)
        ax.set_axisbelow(True)
        ax.legend(loc='best')
    axs[0].set_ylim(0, 1)
    fig.tight_layout()
    name = f'top{group_size}_bottom{group_size}'
    save(fig, output_dir, name)
    (output_dir / f'{name}.json').write_text(json.dumps(report, indent=2))


def plot_abandonment(output, data):
    """Draw the 2x2 abandonment figure: sales (top) and revenue (bottom) for each category."""
    # Input revenue is per initial user; display totals for 100 initial users.
    color = '#5dade2'
    fig, axs = plt.subplots(2, 2, figsize=(10, 8))
    for col, (category, title) in enumerate([('air_purifier', 'Air purifiers'), ('laptop', 'Laptops')]):
        mean, ci = data[category]
        turns = np.arange(len(mean))
        last = turns[-1]
        for metric, ax in enumerate(axs[:, col]):
            scale = 100 if metric else 1
            curve, lo, hi = mean[:, metric] * scale, ci[0, :, metric] * scale, ci[1, :, metric] * scale
            ax.fill_between(turns, lo, hi, color=color, alpha=.3)
            ax.plot(turns, curve, marker='o', color=color, linewidth=1.5, markersize=6)
            # Mark the peak; at the first or last turn, shift the label inward so it stays in the axes.
            peak = int(np.argmax(curve))
            if peak == 0:
                dx, ha = 12, 'left'
            elif peak == last:
                dx, ha = -12, 'right'
            else:
                dx, ha = 0, 'center'
            ax.scatter(peak, curve[peak], color='red', s=100, zorder=5, marker='*')
            ax.annotate(f'Peak: Turn {peak}', (peak, curve[peak]), xytext=(dx, -52), textcoords='offset points',
                        fontsize=10, color='red', ha=ha, va='top',
                        arrowprops={'arrowstyle': '-', 'color': 'red', 'lw': 1})
            top = hi.max() * 1.15
            ymax = top if metric else min(1., top)  # the sales fraction is capped at 1
            ax.set(xlabel='Turn', ylabel='Revenue ($)' if metric else 'Fraction of Sales',
                   xticks=turns, xlim=(-.3, last + .3), ylim=(0, ymax))
            ax.grid(alpha=.3, linewidth=.5)
            ax.set_axisbelow(True)
        axs[0, col].set_title(title, loc='center', fontsize=16)
    fig.tight_layout()
    save(fig, output, 'exogenous_abandonment')


def load_outcomes(runs):
    values = []
    ids = None
    sources = []
    missing = []
    for run in runs:
        if json.loads((run / 'summary.json').read_text())['run'].get('endogenous_abandonment'):
            raise ValueError(f'Figures require runs without simulated user abandonment: {run}')
        path = run / 'transcripts.jsonl'
        rows = {row['persona_id']: row for row in map(json.loads, path.open())}
        if ids is None:
            ids = sorted(rows)
        if sorted(rows) != ids:
            raise ValueError(f'Persona identities differ across runs: {run}')
        run_values = []
        for persona_id in ids:
            checkpoints = sorted(rows[persona_id]['checkpoints'], key=lambda checkpoint: checkpoint['depth'])
            if [checkpoint['depth'] for checkpoint in checkpoints] != list(range(8)):
                raise ValueError(f'Expected complete depths 0-7: {run}, {persona_id}')
            outcomes = []
            for checkpoint in checkpoints:
                if checkpoint['evaluation_status'] != 'scored':
                    missing.append({'run': run.name, 'persona_id': persona_id,
                        'depth': checkpoint['depth'], 'status': checkpoint['evaluation_status']})
                    outcomes.append([np.nan, np.nan])
                    continue
                purchase = checkpoint['outcome'] == 'PURCHASE'
                price = float(checkpoint['actual_price']) if purchase else 0.
                if not np.isclose(price, float(checkpoint['revenue'])):
                    raise ValueError(f'Transaction price/revenue mismatch: {run}, {persona_id}')
                outcomes.append([purchase, price])
            run_values.append(outcomes)
        values.append(run_values)
        sources.append({'run': run.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    return np.asarray(values, dtype=float), sources, missing


def simulate_abandonment(values, hazard, simulations, rng, bootstrap, boot_rng):
    """Average departure simulations within each run, then average across runs."""
    runs, personas, depths, _ = values.shape
    valid = np.isfinite(values).all(axis=-1)
    run_means = np.zeros((runs, depths, 2))
    for run in range(runs):
        for depth in range(depths):
            # One independent departure opportunity before each question.
            survivors = np.ones((simulations, personas), dtype=bool)
            for _ in range(depth):
                survivors &= rng.random(survivors.shape) >= hazard
            scored = valid[run, :, depth]
            run_means[run, depth] = (survivors[:, scored, None] * values[run, scored, depth]).mean(axis=1).mean(axis=0)
    mean = run_means.mean(axis=0)
    survival = ((1 - hazard) ** np.arange(depths))[:, None]
    exact = np.nanmean(values, axis=1).mean(axis=0) * survival
    # Persona bootstrap: resample personas with all repeats kept together, then
    # recompute the run-averaged expected outcome (the Monte Carlo mean's limit).
    draws = np.empty((bootstrap, depths, 2))
    for start in range(0, bootstrap, 250):
        resampled = boot_rng.integers(0, personas, (min(250, bootstrap - start), personas))
        draws[start:start + len(resampled)] = np.nanmean(values[:, resampled], axis=2).mean(axis=0) * survival
    ci = np.quantile(draws, [.025, .975], axis=0) + (mean - exact)

    def argmax_share(metric):
        """Share of bootstrap draws in which each depth gives the highest value."""
        peak_depths = draws[:, :, metric].argmax(axis=1)
        return (np.bincount(peak_depths, minlength=depths) / bootstrap).tolist()

    return mean, ci, {'mean': mean.tolist(), 'ci95': ci.tolist(),
        'bootstrap_argmax_probability': {'conversion': argmax_share(0), 'revenue': argmax_share(1)},
        'run_means': run_means.tolist(), 'analytic_mean': exact.tolist(),
        'personas_per_run': personas, 'runs': runs,
        'scored_personas_per_run_and_depth': valid.sum(axis=1).tolist(),
        'conversion_maximizers': np.flatnonzero(np.isclose(mean[:, 0], mean[:, 0].max())).tolist(),
        'revenue_maximizers': np.flatnonzero(np.isclose(mean[:, 1], mean[:, 1].max())).tolist()}


def exogenous_abandonment(results_dir, output_dir, hazard=.03, simulations=1000, seed=20260101, bootstrap=10000):
    rng = np.random.default_rng(seed)
    # The bootstrap gets its own stream (seed + 1) so it does not reuse the Monte Carlo's
    # random numbers, and changing the bootstrap settings does not change the Monte Carlo draws.
    boot_rng = np.random.default_rng(seed + 1)
    data, categories = {}, {}
    for category in ('air_purifier', 'laptop'):
        values, sources, missing = load_outcomes(find_runs(results_dir, category))
        mean, ci, summary = simulate_abandonment(values, hazard, simulations, rng, bootstrap, boot_rng)
        summary['sources'] = sources
        summary['missing'] = missing
        data[category] = (mean, ci)
        categories[category] = summary
    plot_abandonment(output_dir, data)
    report = {'hazard': hazard, 'simulations_per_run_and_depth': simulations,
        'seed': seed, 'bootstrap_seed': seed + 1,
        'depth_definition': 'Number of answered questions; depth zero has no departure opportunities',
        'revenue': 'Purchased catalog price per initial user; chart displays totals for 100 initial users',
        'intervals': 'Pointwise 95% percentile persona-bootstrap intervals; all repeats of a persona kept together; recomputes the run-averaged expected outcome and is centered on the Monte Carlo mean. Not model-rerun uncertainty.',
        'bootstrap_draws': bootstrap,
        'missing_evaluations': 'Unscored evaluations omitted within each run/depth; denominator is scored original users, not survivors. Chart revenue is scaled to 100 initial users.',
        'survival': ((1 - hazard) ** np.arange(8)).tolist(), 'categories': categories}
    (output_dir / 'exogenous_abandonment.json').write_text(json.dumps(report, indent=2))
    return report


def niche_typical_gain(results_dir, output_dir, geometry, niche_fraction=.10, bootstrap=10000, seed=20260101):
    rng = np.random.default_rng(seed)
    report = {
        'definition': 'Per-user revenue gain in dollars from seven questions relative to none; '
                      'persona bootstrap keeps repetitions together.',
        'niche_fraction': niche_fraction,
        'bootstrap_draws': bootstrap,
        'seed': seed,
        'categories': {},
    }

    for category in ['air_purifier', 'laptop']:
        fig, axs = plt.subplots(1, 2, figsize=(12.2, 4.6))
        fig.subplots_adjust(left=.065, right=.99, bottom=.19, top=.97, wspace=.23)
        distance_by_id = {record['id']: record['distance'] for record in geometry['classifications'][category]}
        runs = find_runs(results_dir, category)
        values, _, missing = load_outcomes(runs)  # personas in sorted ID order
        assert not missing, f'Unscored checkpoints for {category}'
        distance = np.array([distance_by_id[persona_id] for persona_id in sorted(distance_by_id)])
        assert values.shape[1] == len(distance), f'Run personas do not match geometry for {category}'
        revenue = values[..., 1].mean(0)  # revenue per persona and depth, averaged over runs
        cut = np.percentile(distance, 100 * (1 - niche_fraction))
        is_niche = distance >= cut
        category_revenue = revenue[:, 7].mean()

        ax = axs[0]
        # Bin edges aligned with the niche cutoff.
        bin_width = (distance.max() - distance.min()) / 15
        first_edge = np.floor((distance.min() - cut) / bin_width)
        last_edge = np.ceil((distance.max() - cut) / bin_width)
        bins = cut + bin_width * np.arange(first_edge, last_edge + 1)
        ax.hist(distance[~is_niche], bins=bins, color='#90EE90', alpha=.8,
                label=f'Typical (n={(~is_niche).sum()})', edgecolor='white', linewidth=.6)
        ax.hist(distance[is_niche], bins=bins, color='#F08080', alpha=.8,
                label=f'Niche (n={is_niche.sum()})', edgecolor='white', linewidth=.6)
        ax.axvline(cut, color='black', ls='--', lw=1.5, alpha=.8,
                   label=f'{100 * (1 - niche_fraction):g}th percentile ({cut:.3f})')
        ax.set(xlabel='Distance from Centroid', ylabel='Count')
        ax.legend(loc='upper right' if category == 'air_purifier' else 'upper left', fontsize=10)

        ax = axs[1]
        groups = {}
        for i, (in_group, color, label) in enumerate([(~is_niche, '#90EE90', 'Typical'), (is_niche, '#e74c3c', 'Niche')]):
            gain = revenue[in_group, 7] - revenue[in_group, 0]
            sample = rng.integers(0, len(gain), (bootstrap, len(gain)))
            boot = gain[sample].mean(1)
            lo, hi = np.quantile(boot, [.025, .975])
            mean_gain = gain.mean()
            ax.bar(i, mean_gain, yerr=[[mean_gain - lo], [hi - mean_gain]], capsize=7,
                   color=color, edgecolor='#333333', linewidth=1, error_kw={'elinewidth': 1.5})
            ax.text(i, hi + .04 * category_revenue, f'+${mean_gain:,.0f}', ha='center', fontsize=16)
            groups[label] = {
                'gain_dollars': float(mean_gain),
                'ci95': [float(lo), float(hi)],
                'revenue_q0': float(revenue[in_group, 0].mean()),
                'revenue_q7': float(revenue[in_group, 7].mean()),
            }
        ax.axhline(0, color='black', lw=.9)
        ax.set(xticks=[0, 1], xticklabels=['Typical', 'Niche'], xlabel='Type of User',
               ylabel='Per-user revenue gain ($)',
               ylim=(-.35 * category_revenue, 1.35 * category_revenue))
        report['categories'][category] = {
            'runs': [run.name for run in runs],
            'cutoff': float(cut),
            'category_revenue_q7': float(category_revenue),
            'groups': groups,
        }

        save(fig, output_dir, f'niche_typical_gain_{category}')
    (output_dir / 'niche_typical_gain.json').write_text(json.dumps(report, indent=2))
    return report


BASE_RC = {'font.family': 'Avenir', 'font.size': 12, 'axes.labelsize': 14, 'axes.titlesize': 15,
           'pdf.fonttype': 42, 'mathtext.fontset': 'cm'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=HERE.parent / 'results/final')
    parser.add_argument('--output-dir', type=Path, default=HERE / 'images/paper_figures')
    parser.add_argument('--font-path', type=Path, help='Path to an Avenir TTF, OTF, or TTC font.')
    args = parser.parse_args()
    font = args.font_path or Path('/System/Library/Fonts/Avenir.ttc')
    if font.is_file():
        fm.fontManager.addfont(str(font))
    style = dict(BASE_RC)
    try:
        fm.findfont(fm.FontProperties(family='Avenir'), fallback_to_default=False)
    except ValueError:
        style.pop('font.family')
    results, output = args.results_dir, args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    geometry = json.loads((HERE / 'reference/preference_geometry.json').read_text())
    validate_geometry(geometry)
    charts = {
        'category_heterogeneity': lambda: category_heterogeneity(geometry, output),
        'top5_bottom5': lambda: top_bottom_comparison(results, output, geometry),
        'niche_typical_gain': lambda: niche_typical_gain(results, output, geometry),
        'exogenous_abandonment': lambda: exogenous_abandonment(results, output),
    }
    plt.rcdefaults()
    for name, make in charts.items():
        with plt.rc_context(style):
            make()
        print(f'Generated {name}')
    print(f'Paper figures written to {output}')


if __name__ == '__main__':
    main()
