"""
Generate figures for: Can small biases in recruitment produce large
demographic inequalities?

Author: Scott Brodie Forsyth
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from models import (
    MARTELL_LEVELS,
    MARTELL_PUBLISHED,
    four_fifths_ratio,
    pipeline_hire_share,
    rank_based_hiring,
    run_martell_replication,
)

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "legend.fontsize": 9,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

COL_ADV = "#2166AC"
COL_DIS = "#B2182B"
COL_PUB = "#4DAF4A"


def plot_pipeline_amplification() -> None:
    biases = [0.01, 0.02, 0.05, 0.10]
    stages = np.arange(1, 11)
    p_base = 0.50

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for bias in biases:
        shares = [pipeline_hire_share(p_base, bias, int(k)) for k in stages]
        ratios = [four_fifths_ratio(p_base, bias, int(k)) for k in stages]
        label = f"{bias:.0%} per stage"
        axes[0].plot(stages, shares, marker="o", ms=4, label=label)
        axes[1].plot(stages, ratios, marker="o", ms=4, label=label)

    # Highlight four-fifths crossing for 2pp bias (K=6) and 3pp bias (K=5)
    axes[1].annotate("2pp, 6 stages", xy=(6, four_fifths_ratio(0.5, 0.02, 6)),
                     xytext=(7.2, 0.72), fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8))
    axes[1].annotate("3pp, 5 stages", xy=(5, four_fifths_ratio(0.5, 0.03, 5)),
                     xytext=(6.5, 0.62), fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8))

    axes[0].axhline(0.5, color="gray", ls="--", lw=0.8, alpha=0.7)
    axes[0].set(xlabel="Number of screening stages", ylabel="Share of hires from disadvantaged group",
                title="Pipeline model ($p_{\\mathrm{pass}} = 0.50$ per stage)", xlim=(1, 10), ylim=(0, 0.55))
    axes[0].set_xticks(stages)
    axes[0].legend(frameon=True, loc="lower left")

    axes[1].axhline(0.80, color="black", ls="--", lw=1.2, label="Four-fifths rule (80%)")
    axes[1].set(xlabel="Number of screening stages",
                ylabel="Selection-rate ratio (disadvantaged / advantaged)",
                title="Adverse impact under cumulative filtering", xlim=(1, 10), ylim=(0.3, 1.05))
    axes[1].set_xticks(stages)
    axes[1].legend(frameon=True, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig1_pipeline_amplification.pdf")
    fig.savefig(FIGURES / "fig1_pipeline_amplification.png")
    plt.close(fig)


def plot_pipeline_heatmap() -> None:
    biases = np.linspace(0, 0.10, 41)
    stages = np.arange(1, 11)
    grid = np.array([[pipeline_hire_share(0.50, b, int(k)) for b in biases] for k in stages])

    fig, ax = plt.subplots(figsize=(7, 4.5))
    im = ax.imshow(grid, aspect="auto", origin="lower",
                   extent=[0, 0.10, 1, 10], cmap="RdYlBu_r", vmin=0.2, vmax=0.5)
    fig.colorbar(im, ax=ax, label="Disadvantaged group hire share")
    ax.set(xlabel="Per-stage bias (probability points)", ylabel="Number of stages",
           title="Compounding of per-stage bias ($p_{\\mathrm{pass}}=0.50$)")
    fig.savefig(FIGURES / "fig2_pipeline_heatmap.pdf")
    fig.savefig(FIGURES / "fig2_pipeline_heatmap.png")
    plt.close(fig)


def plot_martell(results: dict[float, np.ndarray]) -> None:
    levels = [lv for lv, _ in MARTELL_LEVELS]
    fig, ax = plt.subplots(figsize=(7.5, 5))

    styles = {
        0.0: ("o-", COL_ADV, "Simulation, $r^2=0$"),
        0.01: ("s-", COL_DIS, "Simulation, $r^2=0.01$"),
        0.05: ("^-", "#542788", "Simulation, $r^2=0.05$"),
    }

    for r2, runs in sorted(results.items()):
        mean = runs.mean(axis=0) * 100
        ci = 1.96 * runs.std(axis=0) / np.sqrt(runs.shape[0])
        mk, col, lab = styles.get(r2, ("D-", "black", f"$r^2={r2}$"))
        ax.errorbar(levels, mean, yerr=ci, marker=mk[0], ls=mk[1], color=col,
                    capsize=3, label=lab, lw=1.8, ms=5)

    for r2, published in MARTELL_PUBLISHED.items():
        ax.plot(levels, published, "D--", color=COL_PUB, ms=6, lw=1.2,
                label=f"Martell (1996) benchmark, $r^2={r2:.2f}$")

    ax.axhline(50, color="gray", ls=":", lw=0.8)
    ax.set(xlabel="Organisational level (1 = entry, 8 = executive)",
           ylabel="Women (% of incumbents)",
           title="Promotion tournament: simulation vs.\\ Martell et al.\\ (1996)",
           xticks=levels, ylim=(20, 65))
    ax.invert_xaxis()
    ax.legend(frameon=True, loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig3_martell_pyramid.pdf")
    fig.savefig(FIGURES / "fig3_martell_pyramid.png")
    plt.close(fig)


def plot_martell_top_level(results: dict[float, np.ndarray]) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4))
    data = [results[r2][:, -1] * 100 for r2 in sorted(results)]
    labels = [f"$r^2={r2:.2f}$" for r2 in sorted(results)]
    parts = ax.violinplot(data, showmeans=True, showmedians=True)
    for pc in parts["bodies"]:
        pc.set_facecolor(COL_DIS)
        pc.set_alpha(0.55)
    ax.axhline(50, color="gray", ls="--", lw=0.8)
    pub_tops = {0.0: 50.0, 0.01: 35.0, 0.05: 29.0}
    for i, r2 in enumerate(sorted(results)):
        if r2 in pub_tops or r2 == 0.0:
            val = pub_tops.get(r2, 50.0)
            ax.plot(i + 1, val, "D", color=COL_PUB, ms=8, zorder=5)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels)
    ax.set(ylabel="Women at executive level (level 8, %)",
           title="Top-level representation under small rating bias\n(diamonds = Martell et al.\\ published values)")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig4_martell_top_level.pdf")
    fig.savefig(FIGURES / "fig4_martell_top_level.png")
    plt.close(fig)


def plot_rank_based() -> None:
    biases = np.linspace(0, 0.5, 41)
    n_per_group, n_hires, n_sims = 500, 50, 300
    means = []
    for b in biases:
        sim_rng = np.random.default_rng(int(b * 10_000))
        shares = [rank_based_hiring(n_per_group, n_hires, b, rng=sim_rng) for _ in range(n_sims)]
        means.append(np.mean(shares))

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(biases, means, color=COL_DIS, lw=2)
    ax.axhline(0.5, color="gray", ls="--", lw=0.8)
    ax.axhline(0.4, color="black", ls=":", lw=0.8, label="Four-fifths threshold (40% share)")
    ax.set(xlabel="Score penalty applied to disadvantaged group ($\\delta$)",
           ylabel="Share of hires from disadvantaged group",
           title=f"Rank-based selection ({n_hires} hires from {2 * n_per_group} applicants)",
           ylim=(0, 0.55))
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig5_rank_based.pdf")
    fig.savefig(FIGURES / "fig5_rank_based.png")
    plt.close(fig)


def plot_empirical_callbacks() -> None:
    groups = ["White names", "African-American names"]
    callbacks = [10.08, 6.70]
    ratio = callbacks[1] / callbacks[0]

    fig, ax = plt.subplots(figsize=(5.8, 4))
    bars = ax.bar(groups, callbacks, color=[COL_ADV, COL_DIS], edgecolor="black", linewidth=0.6, width=0.55)
    ax.set(ylabel="Callback rate (%)",
           title="Résumé audit study (Bertrand \\& Mullainathan, 2004, Table 2)")
    for bar, val in zip(bars, callbacks):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.25, f"{val:.2f}%", ha="center", fontsize=10)
    ax.text(0.5, 0.93, f"Selection-rate ratio = {ratio:.3f} ({ratio:.1%} of majority rate)",
            transform=ax.transAxes, ha="center", fontsize=10)
    ax.axhline(0.80 * callbacks[0], color="black", ls="--", lw=0.9, alpha=0.6)
    ax.text(0.98, 0.80 * callbacks[0] + 0.15, "80\\% of majority rate", ha="right", fontsize=8, color="0.35")
    ax.set_ylim(0, 12.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig6_empirical_callbacks.pdf")
    fig.savefig(FIGURES / "fig6_empirical_callbacks.png")
    plt.close(fig)


def write_summary(results: dict[float, np.ndarray]) -> str:
    lines = [
        "% Auto-generated summary statistics",
        f"Pipeline (p=0.50, bias=0.02, K=5): share={pipeline_hire_share(0.50, 0.02, 5):.3f}, "
        f"ratio={four_fifths_ratio(0.50, 0.02, 5):.3f}",
    ]
    for r2 in sorted(results):
        top = results[r2][:, -1].mean() * 100
        lines.append(f"Martell top level r2={r2}: sim={top:.1f}%")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=40)
    args = parser.parse_args()

    print("Generating analytical and rank-based figures...")
    plot_pipeline_amplification()
    plot_pipeline_heatmap()
    plot_rank_based()
    plot_empirical_callbacks()

    print(f"Running Martell tournament ({args.runs} runs per condition)...")
    martell_results = run_martell_replication(n_runs=args.runs)
    plot_martell(martell_results)
    plot_martell_top_level(martell_results)

    summary = write_summary(martell_results)
    (FIGURES / "summary_stats.txt").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"\nFigures saved to {FIGURES}")


if __name__ == "__main__":
    main()
