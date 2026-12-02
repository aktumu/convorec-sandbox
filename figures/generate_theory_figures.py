"""Generate the six mutual-information model panels in Figures 2–4."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from scipy.special import entr, expit, wrightomega


def monopoly_price(utility):
    """Solve p + log(p - 1) = utility for the logit monopoly price."""
    return 1 + wrightomega(utility - 1)


POPULAR_UTILITY = 1.0
POPULAR_PRICE = monopoly_price(POPULAR_UTILITY)
POPULAR_REVENUE = POPULAR_PRICE * expit(POPULAR_UTILITY - POPULAR_PRICE)
POPULAR_SURPLUS = np.logaddexp(0, POPULAR_UTILITY - POPULAR_PRICE)


def channel(alpha, n, fidelity):
    noise = (1 - fidelity) / n
    null = (1 - alpha) * fidelity + alpha * noise
    niche = (alpha / n) * fidelity + (1 - alpha / n) * noise
    information = entr(null) + n * entr(niche) - entr(fidelity) - n * entr(noise)
    matched = alpha * fidelity
    mismatched = (n - alpha) * noise
    return null, matched, mismatched, np.maximum(0, information)


def fidelity_grid(n):
    base = 1 / (1 + n)
    # Resolve optima close to full information as well as interior optima.
    return np.unique(np.r_[np.linspace(base, 1, 161),
                           1 - (1 - base) * np.geomspace(1e-14, 1, 121)])


def refine(grid, index):
    return np.linspace(grid[max(0, index - 1)], grid[min(len(grid) - 1, index + 1)], 21)


def commission_outcomes(alpha, n, match, mismatch, eta, tau):
    """Return commission gain, welfare gain before effort, and expected effort.

    Compare immediate popular recommendation (REC) with signal-following
    elicitation, optimizing fidelity and the niche price jointly.
    """
    fidelity = fidelity_grid(n)
    # Mixed-demand revenue can have both a low-price and a high-price peak.
    # Any optimal price lies between the two pure-type monopoly prices.
    low, high = monopoly_price(mismatch), monopoly_price(match)
    prices = np.unique(np.r_[np.linspace(low, min(high, low + 10), 151),
                             np.linspace(low, high, 201)])
    for step in range(6):
        null, matched, mismatched, information = channel(alpha, n, fidelity)
        survival = np.exp(-eta * information)
        p = prices[:, None]
        niche_revenue = p * (matched * expit(match - p) + mismatched * expit(mismatch - p))
        revenue = survival * (null * POPULAR_REVENUE + niche_revenue)
        j, i = np.unravel_index(revenue.argmax(), revenue.shape)
        if step < 5:
            fidelity, prices = refine(fidelity, i), refine(prices, j)

    gain = revenue[j, i] - POPULAR_REVENUE
    if gain <= 0:
        return 0., 0., 0.
    price = prices[j]
    surplus = (null[i] * POPULAR_SURPLUS + matched[i] * np.logaddexp(0, match - price)
               + mismatched[i] * np.logaddexp(0, mismatch - price))
    effort = -np.expm1(-eta * information[i]) / eta if eta else information[i]
    return tau * gain, survival[i] * surplus - POPULAR_SURPLUS, effort


def best_fixed_price_policy(n, immediate, follow):
    """Return the best value and fidelity, with None denoting immediate recommendation."""
    fidelity = fidelity_grid(n)
    for step in range(5):
        value = follow(fidelity)
        i = value.argmax()
        if step < 4:
            fidelity = refine(fidelity, i)
    if value[i] <= immediate:
        return immediate, None
    return value[i], fidelity[i]


def conversion_optimum(alpha, n, match, mismatch, eta):
    popular, hit, miss = expit([POPULAR_UTILITY, match, mismatch])

    def follow(fidelity):
        null, matched, mismatched, info = channel(alpha, n, fidelity)
        return np.exp(-eta * info) * (null * popular + matched * hit + mismatched * miss)

    return best_fixed_price_policy(n, popular, follow)


def conversion_gain(alpha, n, match, mismatch, eta):
    value, _ = conversion_optimum(alpha, n, match, mismatch, eta)
    return value - expit(POPULAR_UTILITY)


def conversion_welfare_loss(alpha, beta):
    # Figure 2 uses zero prices under conversion and an effort coefficient of 0.1.
    n, eta, effort_cost = 5, .1, .1
    match, mismatch = 2 * alpha**-beta, -1
    popular, hit, miss = np.logaddexp(0, [POPULAR_UTILITY, match, mismatch])

    def welfare(fidelity):
        null, matched, mismatched, info = channel(alpha, n, fidelity)
        survival = np.exp(-eta * info)
        effort = -np.expm1(-eta * info) / eta
        return survival * (null * popular + matched * hit + mismatched * miss) - effort_cost * effort

    _, fidelity = conversion_optimum(alpha, n, match, mismatch, eta)
    optimal_welfare, _ = best_fixed_price_policy(n, popular, welfare)
    return (popular if fidelity is None else welfare(fidelity)) - optimal_welfare


def panel(output, name, x, curves, styles, symbol, ylabel, location, spacing, log=False, dashed=()):
    fig, ax = plt.subplots(figsize=(5, 3.5))
    # LaTeX scales the two PDF pages to equal width. Fix both page and axes geometry.
    fig.subplots_adjust(left=.205, right=.955, bottom=.20, top=.955)
    for (parameter, values), (color, marker) in zip(curves.items(), styles, strict=True):
        ax.plot(x, values, color=color, marker=marker, markevery=spacing,
                markersize=5, linewidth=1.5, linestyle="--" if parameter in dashed else "-",
                label=rf"${symbol}={parameter}$")
    if log:
        ax.set_xscale("log")
        ticks = [.01, .02, .05, .1, .2, .3, .5, 1.]
        ax.set_xticks(ticks, labels=[str(t) for t in ticks])
    ax.set(xlim=(x[0], x[-1]), xlabel=r"$\alpha$" if log else r"$\lambda$", ylabel=ylabel)
    ax.axhline(0, color="black", linestyle="--", alpha=.3, linewidth=.8)
    ax.legend(loc=location, framealpha=.9)
    fig.savefig(output / (name + ".pdf"), metadata={"CreationDate": None})
    plt.close(fig)


def main(output, font_path=None):
    output.mkdir(parents=True, exist_ok=True)
    font = font_path or Path("/System/Library/Fonts/Avenir.ttc")
    if font.is_file():
        font_manager.fontManager.addfont(str(font))
    try:
        font_manager.findfont("Avenir", fallback_to_default=False)
        family = "Avenir"
    except ValueError:
        family = "sans-serif"
    plt.rcParams.update({"font.family": family, "pdf.fonttype": 42, "mathtext.fontset": "cm", "font.size": 14,
                         "axes.labelsize": 16, "xtick.labelsize": 12, "ytick.labelsize": 12,
                         "legend.fontsize": 11, "axes.grid": True, "grid.alpha": .3,
                         "grid.linewidth": .5, "axes.linewidth": 1})
    blue, green, red, purple, orange = (("tab:blue", "o"), ("tab:green", "s"),
                                        ("tab:red", "^"), ("tab:purple", "D"), ("tab:orange", "v"))
    alphas = np.geomspace(.01, 1, 120)
    conversion = {b: [conversion_gain(a, 5, 2 * a**-b, -1, .1) for a in alphas]
                  for b in (0, .5, 1)}
    panel(output, "conversion_value_of_elicitation", alphas, conversion, (blue, green, red),
          r"\beta", r"$\Gamma(\mathsf{ATR}(f_\Gamma^\star))-\Gamma(\mathsf{REC})$",
          "upper left", 8, log=True)
    welfare_alphas = np.geomspace(.01, 1, 50)
    loss = {b: [conversion_welfare_loss(a, b) for a in welfare_alphas] for b in (0, .5, 1, 1.5)}
    panel(output, "conversion_welfare_loss", welfare_alphas, loss, (blue, green, red, purple),
          r"\beta", r"$W(\mathsf{ATR}(f_\Gamma^\star))-W(\mathsf{ATR}(f_W^\star))$",
          "lower right", 8, log=True, dashed=(1.5,))
    outcomes = {}
    for beta in (0, .5, 1):
        outcomes[beta] = np.array([commission_outcomes(a, 5, 2 * a**-beta, -1, .1, .3)
                                   for a in alphas])
    panel(output, "commission_value_of_elicitation", alphas,
          {b: data[:, 0] for b, data in outcomes.items()}, (blue, green, red), r"\beta",
          r"$\Pi(\mathsf{ATR}(f_\Pi^\star))-\Pi(\mathsf{REC})$", "center left", 8, log=True)
    _, surplus, effort = outcomes[1].T
    panel(output, "commission_welfare_alignment", alphas,
          {k: surplus - k * effort for k in (0., .5, 1.)}, (blue, green, red), r"\bar\kappa_u",
          r"$W(\mathsf{ATR}(f_\Pi^\star))-W(\mathsf{REC})$", "lower left", 8, log=True)

    alpha = .1
    niche_value = 2.0
    match_scale = niche_value / alpha  # beta = 1 in the heterogeneity sweep
    lambdas = np.linspace(0, 5, 200)
    conversion = {eta: [conversion_gain(alpha, 10, match_scale * l, -l, eta) for l in lambdas]
                  for eta in (0., .05, .1)}
    panel(output, "heterogeneity_conversion_value", lambdas, conversion, (blue, green, red),
          r"\eta", r"$\Gamma(\mathsf{ATR}(f_\Gamma^\star);\eta)-\Gamma(\mathsf{REC};\eta)$",
          "center right", 15)
    lambdas = np.linspace(0, 5, 400)
    commission = {eta: [commission_outcomes(alpha, 10, match_scale * l, -l, eta, .1)[0] for l in lambdas]
                  for eta in (0., .1, .2, .5)}
    panel(output, "heterogeneity_commission_value", lambdas, commission, (blue, red, purple, orange),
          r"\eta", r"$\Pi(\mathsf{ATR}(f_\Pi^\star);\eta)-\Pi(\mathsf{REC};\eta)$",
          "lower right", 35)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).parent / "images" / "paper_figures")
    parser.add_argument("--font-path", type=Path, help="Path to an Avenir TTF, OTF, or TTC font.")
    args = parser.parse_args()
    main(args.output_dir, args.font_path)
