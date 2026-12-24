"""The four figures a reader should be able to see without running anything.

  1. `response_surface.png` -- what the simulator does: each nutrient's
     dose-response curve, and the two-nutrient surface they make.
  2. `gp_surface.png` -- what the Gaussian process believes that surface is,
     from the starting screen alone and after a run has spent its budget.
  3. `gp_uncertainty.png` -- how sure it is, over the same two regimes, which
     is the half of the posterior that makes the search possible at all.
  4. `budget_curves.png` -- Bayesian optimization against random search as the
     budget is spent, on both panels, with the spread across seeds.

Figures 1 to 3 draw the true surface as a background, so this module imports
`simulation_formula`, as `plot_search` does and for the same reason: a figure
of a response surface has to show the response surface. Nothing here chooses
an experiment or grades a recommendation. Every number that appears as a
*score* comes through `evaluation.confirm`, which is blind.

Figure 4 is the slow one: it re-grades the recommendation after every single
well, for two arms, on both panels. The first three are instant; that one
takes about five minutes, which is the whole runtime of this module.

Run: python -m src.plot_results
"""

from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation import confirm, starting_data
from src.model import fit_gp
from src.optimizer import acquisition, build_grid, recommend, run_optimization
from src.panel import SIX_NUTRIENT, TWO_NUTRIENT
from src.plot_style import (ACCENT, BLUES, INK, NEUTRAL, SAND, SECOND, SURFACE,
                            bare, colorbar, save)
from src.search import maximise
from src.simulation import GLUCOSE, GLUTAMINE, SELENIUM, simulation_formula

FIGURES = Path(__file__).resolve().parent.parent / "figures"

# The same seed `plot_search` uses, so the five starting wells in figures 2 and
# 3 are the five wells in the existing figure and the reader can line them up.
SEED = 5
N_START_WELLS = 5
N_ITERATIONS = 10
GRID = 160  # mesh resolution for the drawn surfaces

# Figure 4. Both budgets run past what the README spends -- 20 against 10, 30
# against 30 -- because a curve that stops where the budget stops cannot show
# whether the budget was the right size. Seed counts are this project's floor:
# 20 on the panel where the arms are close, 15 on the one where they are not.
CURVES = (
    dict(panel=TWO_NUTRIENT, n_start_wells=5, n_iterations=20, seeds=range(20),
         budget=10),
    dict(panel=SIX_NUTRIENT, n_start_wells=30, n_iterations=30, seeds=range(15),
         budget=30),
)


# --------------------------------------------------------------------------
# 1. the simulator


def through_the_peak(**overrides):
    """Fold change with every nutrient at its own optimum but those named.

    The four later nutrients already default to their optima in
    `simulation_formula`; glucose and glutamine are positional and do not, so
    they are read from the simulator rather than written down here. Nothing in
    this file hardcodes a concentration -- see CLAUDE.md, which holds for
    figures as much as for tests.
    """
    dose = {"glucose_mM": GLUCOSE[0], "glutamine_mM": GLUTAMINE[0], **overrides}
    return simulation_formula(**dose) / 1000


def dose_curves(n=400):
    """Each nutrient varied alone, the others held at their own optimum.

    This is the slice through the peak: the curve a nutrient would trace in a
    one-factor-at-a-time titration with everything else already perfect, which
    is the best case for the design the interactions below defeat.
    """
    curves = []
    for nutrient in SIX_NUTRIENT.nutrients:
        xs = np.linspace(nutrient.low, nutrient.high, n)
        ys = np.array([through_the_peak(**{nutrient.name: x}) for x in xs])
        curves.append((nutrient, xs, ys))
    return curves


def true_surface(n=GRID, panel=TWO_NUTRIENT):
    """Noiseless fold change over the two-nutrient box."""
    (g_lo, g_hi), (q_lo, q_hi) = panel.bounds
    G, Q = np.meshgrid(np.linspace(g_lo, g_hi, n), np.linspace(q_lo, q_hi, n))
    Z = np.vectorize(simulation_formula)(G, Q) / 1000
    return G, Q, Z


def draw_response_surface():
    fig = plt.figure(figsize=(13.0, 7.2))
    fig.patch.set_facecolor(SURFACE)
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.25], hspace=0.42)

    top = outer[0].subgridspec(1, 6, wspace=0.34)
    for col, (nutrient, xs, ys) in zip(range(6), dose_curves()):
        ax = fig.add_subplot(top[col])
        ax.plot(xs, ys, color=SECOND, linewidth=2.0)
        ax.fill_between(xs, 1.0, ys, color=SECOND, alpha=0.10)
        ax.set_ylim(0.6, 13.2)
        # The unit belongs on the axis; the name belongs in the title, spelled
        # the way the panel spells it (so FGF2 is not "fgf2").
        name, unit = nutrient.label.split(" (")
        bare(ax, f"({unit}")
        ax.set_title(name, fontsize=10.5, color=INK, pad=6)
        if col:
            ax.tick_params(axis="y", length=0, labelleft=False)
        else:
            ax.set_ylabel("fold change", fontsize=10, color=NEUTRAL, labelpad=8)

    bottom = outer[1].subgridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.30)
    G, Q, Z = true_surface()

    ax = fig.add_subplot(bottom[0])
    mesh = ax.contourf(G, Q, Z, levels=14, cmap=BLUES)
    ax.contour(G, Q, Z, levels=14, colors=SURFACE, linewidths=0.4, alpha=0.5)
    grid_wells = starting_data(panel=TWO_NUTRIENT)
    ax.scatter(grid_wells.glucose_mM, grid_wells.glutamine_mM, s=52, marker="s",
               color=SURFACE, edgecolor=INK, linewidth=1.1, zorder=3)
    bare(ax, "glucose (mM)", "glutamine (mM)")
    ax.set_title("the two-nutrient surface, screened by the committed 20 wells (squares)",
                 fontsize=11, color=INK, pad=8)
    # Room so the wells on the boundary draw whole rather than half-clipped.
    ax.set_xlim(G.min() - 1.0, G.max() + 1.0)
    ax.set_ylim(Q.min() - 0.25, Q.max() + 0.25)
    colorbar(fig, mesh, ax, "fold change (noiseless)")

    # The selenium-transferrin slice: the reason the problem does not separate.
    ax = fig.add_subplot(bottom[1])
    t = np.linspace(0.0, 30.0, 220)
    # `simulation_formula` defaults selenium to its own optimum, so the replete
    # line passes no value at all and the depleted one is a fraction of it.
    # Neither the concentration nor the peak is written down here; see
    # CLAUDE.md on why no optimum is hardcoded anywhere, figures included.
    for selenium, style, label in ((None, "-", "selenium replete"),
                                   (SELENIUM[0] / 20, "--", "selenium at a twentieth")):
        dose = {} if selenium is None else {"selenium_nM": selenium}
        ys = [through_the_peak(transferrin_ug_mL=x, **dose) for x in t]
        ax.plot(t, ys, style, color=ACCENT if style == "--" else SECOND,
                linewidth=2.0, label=label)
    bare(ax, "transferrin (µg/mL)", "fold change")
    ax.set_title("transferrin depends on selenium", fontsize=11, color=INK, pad=8)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)

    fig.suptitle("What the simulator does: six dose–response curves, two of them coupled",
                 fontsize=13.5, color=INK, y=0.99)
    save(fig, FIGURES / "response_surface.png")


# --------------------------------------------------------------------------
# 2 and 3. what the model believes, and how sure it is


def posterior(df, n=GRID, panel=TWO_NUTRIENT):
    """GP mean and standard deviation over the box, plus the wells it saw."""
    gp, scaler = fit_gp(df, panel)
    grid = build_grid(n)
    mu, sigma = gp.predict(scaler.transform(grid), return_std=True)
    shape = (n, n)
    return (grid[:, 0].reshape(shape), grid[:, 1].reshape(shape),
            mu.reshape(shape), sigma.reshape(shape))


@lru_cache(maxsize=1)
def _regimes():
    """Before and after: the screen a run starts from, then the run's wells.

    The same seed and the same arm as `figures/search_paths.png`'s middle
    panel, so the two figures can be read against each other.

    The left-hand regime is not a flattering picture and is left as measured.
    Five wells that all landed in low growth leave the fit with nothing to go
    on: it rails glutamine's length scale against its bound, calls most of the
    scatter noise, and returns a posterior that is flat to within a twentieth
    of a fold change. That is the model saying "I have no information", which
    finding 5 is about -- and it is most of why the `no new experiments`
    control scores what it does.
    """
    start = starting_data(N_START_WELLS, seed=SEED, panel=TWO_NUTRIENT)
    run, _ = run_optimization(start, n_iterations=N_ITERATIONS, seed=SEED,
                              panel=TWO_NUTRIENT, verbose=False)
    return ((f"from the {len(start)} starting wells alone", start, start),
            (f"after the {N_ITERATIONS} experiments the loop chose", run, start))


def _wells(ax, df, start):
    """Starting wells as squares, anything the loop added as accent dots."""
    ax.scatter(start.glucose_mM, start.glutamine_mM, s=58, marker="s",
               color=SURFACE, edgecolor=INK, linewidth=1.1, zorder=4)
    chosen = df.iloc[len(start):]
    if len(chosen):
        ax.scatter(chosen.glucose_mM, chosen.glutamine_mM, s=78, color=ACCENT,
                   edgecolor=SURFACE, linewidth=1.8, zorder=5)


def draw_gp_surface():
    G0, Q0, Z = true_surface()
    levels = np.linspace(min(1.0, Z.min()), Z.max(), 14)
    peak = np.unravel_index(Z.argmax(), Z.shape)

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), sharey=True)
    fig.patch.set_facecolor(SURFACE)
    mesh = None

    for ax, (label, df, start) in zip(axes, _regimes()):
        G, Q, mu, _ = posterior(df)
        mesh = ax.contourf(G, Q, mu, levels=levels, cmap=BLUES, extend="both")
        ax.contour(G, Q, mu, levels=levels, colors=SURFACE, linewidths=0.4, alpha=0.5)
        _wells(ax, df, start)
        ax.scatter([G0[peak]], [Q0[peak]], s=300, marker="*", color=SURFACE,
                   edgecolor=INK, linewidth=1.1, zorder=6)
        rec = recommend(df, TWO_NUTRIENT, seed=SEED)
        ax.scatter([rec[0]], [rec[1]], s=170, marker="X", color=INK,
                   edgecolor=SURFACE, linewidth=2.0, zorder=7)
        ax.set_title(label, fontsize=11, color=INK, pad=18)
        ax.text(0.5, 1.012,
                f"its recommendation (✕) confirms at "
                f"{confirm(rec, TWO_NUTRIENT):.2f} fold change",
                transform=ax.transAxes, ha="center", va="bottom",
                fontsize=9.5, color=NEUTRAL)
        bare(ax, "glucose (mM)")
        ax.set_xlim(G0.min() - 1.0, G0.max() + 1.0)
        ax.set_ylim(Q0.min() - 0.25, Q0.max() + 0.25)

    bare(axes[0], y_label="glutamine (mM)")
    axes[1].tick_params(axis="y", length=0)
    colorbar(fig, mesh, axes, "predicted fold change")
    fig.suptitle("What the GP believes the surface is (★ marks the true peak, which it never sees)",
                 fontsize=13.5, color=INK, y=1.04)
    save(fig, FIGURES / "gp_surface.png")


def draw_gp_uncertainty():
    regimes = [(label, posterior(df), df, start)
               for label, df, start in _regimes()]
    top = max(float(sigma.max()) for _, (_, _, _, sigma), _, _ in regimes)
    levels = np.linspace(0.0, top, 14)
    G0, Q0, _ = true_surface(n=2)

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), sharey=True)
    fig.patch.set_facecolor(SURFACE)
    mesh = None

    for ax, (label, (G, Q, _, sigma), df, start) in zip(axes, regimes):
        mesh = ax.contourf(G, Q, sigma, levels=levels, cmap=SAND)
        ax.contour(G, Q, sigma, levels=levels, colors=SURFACE, linewidths=0.4, alpha=0.5)
        _wells(ax, df, start)
        ax.set_title(label, fontsize=11, color=INK, pad=18)
        ax.text(0.5, 1.012,
                f"σ ranges {sigma.min():.2f} – {sigma.max():.2f} fold change",
                transform=ax.transAxes, ha="center", va="bottom",
                fontsize=9.5, color=NEUTRAL)
        bare(ax, "glucose (mM)")
        ax.set_xlim(G0.min() - 1.0, G0.max() + 1.0)
        ax.set_ylim(Q0.min() - 0.25, Q0.max() + 0.25)

    bare(axes[0], y_label="glutamine (mM)")
    axes[1].tick_params(axis="y", length=0)
    colorbar(fig, mesh, axes, "posterior standard deviation (fold change)")
    fig.suptitle("How sure it is: σ collapses where a well was run and stays wide where none was",
                 fontsize=13.5, color=INK, y=1.04)
    save(fig, FIGURES / "gp_uncertainty.png")


# --------------------------------------------------------------------------
# 4. the budget curve


def arm_curve(start, panel, n_iterations, seed, method):
    """Confirmed fold change of the recommendation after every well.

    Iteration 0 is the screen alone. The random arm draws and measures from
    one generator in the order `evaluation.run_random_search` does, so it is
    the same control the README's tables use, graded more often.
    """
    rng = np.random.default_rng(seed)
    df = start.copy()
    lo, hi = panel.bounds[:, 0], panel.bounds[:, 1]
    graded = [confirm(recommend(df, panel, seed=seed), panel)]

    for i in range(n_iterations):
        if method == "bayesian":
            x, _ = maximise(acquisition(df, panel), panel, seed=seed + i)
        else:
            x = rng.uniform(lo, hi)
        panel.record(df, x, rng)
        graded.append(confirm(recommend(df, panel, seed=seed), panel))

    return graded


def budget_curve(panel, n_start_wells, n_iterations, seeds, **_):
    """Both arms, every seed, graded after every well."""
    rows = []
    for seed in seeds:
        start = starting_data(n_start_wells, seed=seed, panel=panel)
        for method in ("bayesian", "random"):
            for i, fold in enumerate(arm_curve(start, panel, n_iterations,
                                               seed, method)):
                rows.append({"panel": panel.name, "method": method,
                             "seed": seed, "wells": i, "confirmed_fold": fold})
        print(f"  {panel.name}: seed {seed} done", flush=True)
    return pd.DataFrame(rows)


def draw_budget(curves):
    fig, axes = plt.subplots(1, len(curves), figsize=(12.6, 5.0))
    fig.patch.set_facecolor(SURFACE)

    for ax, (cfg, curve) in zip(np.atleast_1d(axes), curves):
        for method, color in (("bayesian", SECOND), ("random", ACCENT)):
            arm = curve[curve.method == method]
            stats = arm.groupby("wells").confirmed_fold.agg(
                ["mean", "std", "min", "count"])
            err = stats["std"] / np.sqrt(stats["count"])
            ax.plot(stats.index, stats["mean"], color=color, linewidth=2.2,
                    label=f"{method} (mean ± s.e.)", zorder=3)
            ax.fill_between(stats.index, stats["mean"] - err, stats["mean"] + err,
                            color=color, alpha=0.22, linewidth=0, zorder=2)
            ax.plot(stats.index, stats["min"], color=color, linewidth=1.3,
                    linestyle=":", alpha=0.95, zorder=3,
                    label=f"{method} (worst of {int(stats['count'].iloc[0])} seeds)")

        ax.axvline(cfg["budget"], color=NEUTRAL, linewidth=1.0, linestyle="--",
                   alpha=0.7, zorder=1)
        # The line can sit at the right-hand edge (six nutrients spends its
        # whole curve), so the label hangs to its left rather than off the axis.
        ax.text(cfg["budget"], ax.get_ylim()[1], "the budget this README spends ",
                fontsize=8.5, color=NEUTRAL, va="top", ha="right")
        ax.set_title(f"{cfg['panel'].name} — from a {cfg['n_start_wells']}-well "
                     f"screen, {len(cfg['seeds'])} seeds", fontsize=11,
                     color=INK, pad=8)
        bare(ax, "experiments spent", "confirmed fold change")
        ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="lower right")

    fig.suptitle("Bayesian optimization against random search, graded after every well",
                 fontsize=13.5, color=INK, y=1.00)
    save(fig, FIGURES / "budget_curves.png")


def draw_all(curves=None):
    draw_response_surface()
    draw_gp_surface()
    draw_gp_uncertainty()
    if curves is None:
        curves = [(cfg, budget_curve(**cfg)) for cfg in CURVES]
    draw_budget(curves)


if __name__ == "__main__":
    draw_all()
