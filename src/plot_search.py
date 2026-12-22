"""Plot where each search strategy spent its 10 experiments.

The clustering a too-small exploration margin produces is much easier to see
than to describe, so this renders the three arms of the evaluation side by side
over the true response surface.

This is the one module that deliberately imports the ground truth, and only to
draw the background contours. Nothing here chooses experiments or grades a
recommendation -- the optimizer and the evaluation harness stay blind.

Run: python -m src.plot_search
"""

import functools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from src import optimizer
from src.acquisition import expected_improvement
from src.evaluation import confirm, run_random_search, starting_data
from src.optimizer import build_grid, run_optimization
from src.simulation import simulation_formula

OUTPUT = Path(__file__).resolve().parent.parent / "figures" / "search_paths.png"
SEED = 5  # the clearest illustration: at xi = 0.01 this run clusters and lands on the edge
N_START_WELLS = 5
N_ITERATIONS = 10

# Sequential blue ramp, light -> dark, for fold change (a magnitude).
BLUE_STEPS = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced",
              "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
BLUES = LinearSegmentedColormap.from_list("blues", BLUE_STEPS)

ACCENT = "#f47230"     # the experiments each method chose
NEUTRAL = "#666666"    # secondary text / starting wells
INK = "#191919"        # primary text / the final recommendation
SURFACE = "#ffffff"


def true_surface(grid, n=240):
    """Noiseless fold change over the search box, for the background only."""
    g = np.linspace(grid[:, 0].min(), grid[:, 0].max(), n)
    q = np.linspace(grid[:, 1].min(), grid[:, 1].max(), n)
    G, Q = np.meshgrid(g, q)
    Z = np.vectorize(simulation_formula)(G, Q) / 1000
    return G, Q, Z


def true_peak(G, Q, Z):
    i = np.unravel_index(Z.argmax(), Z.shape)
    return G[i], Q[i]


def spread(points):
    """Mean distance between chosen experiments: small means it kept re-testing."""
    d = [np.hypot(*(a - b)) for i, a in enumerate(points) for b in points[i + 1:]]
    return float(np.mean(d))


def collect(start, n_iterations=N_ITERATIONS, seed=SEED):
    """Run all three arms on identical starting data; return what each chose."""
    arms = []

    for label, xi in (("Expected Improvement (ξ = 0.01)", 0.01),
                      ("Expected Improvement (ξ = 1.5)", 1.5)):
        optimizer.expected_improvement = functools.partial(expected_improvement, xi=xi)
        df, rec = run_optimization(start, n_iterations=n_iterations, seed=seed, verbose=False)
        arms.append((label, df, rec))
    optimizer.expected_improvement = expected_improvement

    df, rec = run_random_search(start, n_iterations=n_iterations, seed=seed)
    arms.append(("Random search", df, rec))
    return arms


def draw():
    start = starting_data(N_START_WELLS, seed=SEED)
    grid = build_grid(start)
    G, Q, Z = true_surface(grid)
    peak_g, peak_q = true_peak(G, Q, Z)
    arms = collect(start)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.0), sharex=True, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    mesh = None

    for ax, (label, df, (rec_g, rec_q)) in zip(axes, arms):
        mesh = ax.contourf(G, Q, Z, levels=12, cmap=BLUES)
        ax.contour(G, Q, Z, levels=12, colors=SURFACE, linewidths=0.4, alpha=0.5)

        chosen = df.iloc[len(start):][["glucose_mM", "glutamine_mM"]].values
        ax.scatter(start.glucose_mM, start.glutamine_mM, s=70, marker="s",
                   color=SURFACE, edgecolor=INK, linewidth=1.2, zorder=3)
        ax.scatter(chosen[:, 0], chosen[:, 1], s=95, color=ACCENT,
                   edgecolor=SURFACE, linewidth=2.0, zorder=4)
        ax.scatter([peak_g], [peak_q], s=320, marker="*", color=SURFACE,
                   edgecolor=INK, linewidth=1.2, zorder=5)
        ax.scatter([rec_g], [rec_q], s=170, marker="X", color=INK,
                   edgecolor=SURFACE, linewidth=2.0, zorder=6)

        ax.set_title(label, fontsize=11.5, color=INK, pad=22)
        ax.text(0.5, 1.012,
                f"confirmed {confirm(rec_g, rec_q):.2f}  ·  spread {spread(chosen):.1f} mM",
                transform=ax.transAxes, ha="center", va="bottom",
                fontsize=9.5, color=NEUTRAL)
        ax.set_xlabel("glucose (mM)", fontsize=10, color=NEUTRAL, labelpad=8)
        ax.tick_params(colors=NEUTRAL, labelsize=9)
        # Breathing room so marks on the boundary draw whole rather than clipped.
        ax.set_xlim(G.min() - 1.2, G.max() + 1.2)
        ax.set_ylim(Q.min() - 0.3, Q.max() + 0.3)
        for side in ax.spines.values():
            side.set_visible(False)

    axes[0].set_ylabel("glutamine (mM)", fontsize=10, color=NEUTRAL, labelpad=8)
    for ax in axes[1:]:
        ax.tick_params(axis="y", length=0)  # shared axis: no orphan tick marks

    handles = [
        Line2D([], [], marker="s", linestyle="none", markersize=9, color=SURFACE,
               markeredgecolor=INK, markeredgewidth=1.2, label=f"{N_START_WELLS} starting wells"),
        Line2D([], [], marker="o", linestyle="none", markersize=10, color=ACCENT,
               markeredgecolor=SURFACE, markeredgewidth=2.0, label=f"{N_ITERATIONS} chosen experiments"),
        Line2D([], [], marker="X", linestyle="none", markersize=12, color=INK,
               markeredgecolor=SURFACE, markeredgewidth=2.0, label="final recommendation"),
        Line2D([], [], marker="*", linestyle="none", markersize=17, color=SURFACE,
               markeredgecolor=INK, markeredgewidth=1.2, label="true optimum"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               fontsize=10, labelcolor=INK, bbox_to_anchor=(0.5, -0.10))

    bar = fig.colorbar(mesh, ax=axes, fraction=0.025, pad=0.02)
    bar.set_label("fold change (noiseless)", fontsize=10, color=NEUTRAL)
    bar.ax.tick_params(colors=NEUTRAL, labelsize=9)
    bar.outline.set_visible(False)

    fig.suptitle("A too-small exploration margin walks the edge of the box instead of mapping the surface",
                 fontsize=13.5, color=INK, y=1.04)

    OUTPUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUTPUT, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    draw()
