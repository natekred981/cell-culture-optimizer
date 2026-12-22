"""Does choosing experiments with Expected Improvement beat choosing at random?

Both methods start from the same wells, run the same number of extra experiments,
and recommend the same way. The only difference is how each next point is chosen.


Run: python -m src.evaluation
"""

import numpy as np
import pandas as pd

from src.generate_dataset import simulate_experiment
from src.model import DATA
from src.optimizer import INITIAL_CELLS, build_grid, recommend, run_optimization

CONFIRM_WELLS = 30
CONFIRM_SEED = 10_000  # kept well away from the per-run seeds


def confirm(g, q, n_wells=CONFIRM_WELLS, seed=CONFIRM_SEED):
    """Grade a recommendation like a lab would: replicate wells, then average.

    Averaging n_wells measurements shrinks the 5% experimental noise by
    sqrt(n_wells) (~1% at 30 wells), so two methods can be compared fairly
    without anyone peeking at the true response surface.
    """
    rng = np.random.default_rng(seed)
    wells = [simulate_experiment(g, q, initial_cells=INITIAL_CELLS, rng=rng) / INITIAL_CELLS
             for _ in range(n_wells)]
    return float(np.mean(wells))


def run_random_search(df, n_iterations=10, seed=0, verbose=False):
    """Control group: same budget as run_optimization, but points picked at random."""
    rng = np.random.default_rng(seed)
    df = df.copy()
    grid = build_grid(df)
    # Same bounds the optimizer searches over.
    (g_lo, q_lo), (g_hi, q_hi) = grid.min(axis=0), grid.max(axis=0)

    for i in range(n_iterations):
        g = rng.uniform(g_lo, g_hi)
        q = rng.uniform(q_lo, q_hi)
        final = simulate_experiment(g, q, initial_cells=INITIAL_CELLS, rng=rng)
        df.loc[len(df)] = {
            "well_id": f"W{len(df) + 1:03d}",
            "glucose_mM": g,
            "glutamine_mM": q,
            "initial_cells": INITIAL_CELLS,
            "final_cells": final,
            "fold_change": final / INITIAL_CELLS,
        }
        if verbose:
            print(f"iter {i + 1:2d}: glucose={g:6.2f} mM, glutamine={q:5.2f} mM -> "
                  f"fold change {final / INITIAL_CELLS:.3f}")

    return df, recommend(df, grid)


def starting_data(n_wells=None, seed=0):
    """The 20-well grid, or a random subset of it to make the problem harder."""
    df = pd.read_csv(DATA)
    if n_wells is None:
        return df
    return df.sample(n=n_wells, random_state=seed).reset_index(drop=True)


def compare(seeds=range(15), n_iterations=10, n_start_wells=None):
    """Run both methods on identical starting data, grade both recommendations."""
    methods = {"bayesian": run_optimization, "random": run_random_search}
    rows = []

    for seed in seeds:
        start = starting_data(n_start_wells, seed=seed)
        # Baseline: recommend from the starting wells alone, no new experiments.
        g, q = recommend(start, build_grid(start))
        rows.append({"method": "no_new_experiments", "seed": seed, "glucose_mM": g,
                     "glutamine_mM": q, "confirmed_fold": confirm(g, q)})

        for name, run in methods.items():
            _, (g, q) = run(start, n_iterations=n_iterations, seed=seed, verbose=False)
            rows.append({"method": name, "seed": seed, "glucose_mM": g,
                         "glutamine_mM": q, "confirmed_fold": confirm(g, q)})

    return pd.DataFrame(rows)


def summarize(results):
    return (results.groupby("method")
            .agg(confirmed_mean=("confirmed_fold", "mean"),
                 confirmed_std=("confirmed_fold", "std"),
                 confirmed_worst=("confirmed_fold", "min"),
                 glucose_mM=("glucose_mM", "mean"),
                 glutamine_mM=("glutamine_mM", "mean"))
            .sort_values("confirmed_mean", ascending=False)
            .round(3))


if __name__ == "__main__":
    pd.set_option("display.width", 140)
    pd.set_option("display.max_columns", None)
    for n_start_wells in (None, 5):
        label = "all 20 starting wells" if n_start_wells is None else f"{n_start_wells} starting wells"
        print(f"\n=== Starting from {label} ===")
        print(summarize(compare(n_start_wells=n_start_wells)))
