import numpy as np
import pandas as pd

from src.acquisition import expected_improvement
from src.generate_dataset import GLUCOSE_MM, GLUTAMINE_MM, simulate_experiment
from src.model import DATA, fit_gp

INITIAL_CELLS = 1000

# The concentrations the assay can prepare -- a property of the lab, fixed
# before any well is run. Deriving these from the data instead lets the box
# collapse around a small sample and shut the optimum out of the search
# entirely, and the optimizer then recommends the wall nearest to it.
SEARCH_BOUNDS = ((min(GLUCOSE_MM), max(GLUCOSE_MM)),
                 (min(GLUTAMINE_MM), max(GLUTAMINE_MM)))


def build_grid(n=120, bounds=SEARCH_BOUNDS):
    """Glucose x glutamine candidate grid over the assay's range (n*n points)."""
    (g_lo, g_hi), (q_lo, q_hi) = bounds
    G, Q = np.meshgrid(np.linspace(g_lo, g_hi, n), np.linspace(q_lo, q_hi, n))
    return np.column_stack([G.ravel(), Q.ravel()])


def record_experiment(df, glucose_mM, glutamine_mM, rng):
    """Run one (simulated) well and append it to df. Returns its fold change."""
    final = simulate_experiment(glucose_mM, glutamine_mM,
                                initial_cells=INITIAL_CELLS, rng=rng)
    df.loc[len(df)] = {
        "well_id": f"W{len(df) + 1:03d}",
        "glucose_mM": glucose_mM,
        "glutamine_mM": glutamine_mM,
        "initial_cells": INITIAL_CELLS,
        "final_cells": final,
        "fold_change": final / INITIAL_CELLS,
    }
    return final / INITIAL_CELLS


def recommend(df, grid):
    """Where a GP fit on all of df predicts the peak, not the luckiest well."""
    gp, scaler = fit_gp(df)
    mu = gp.predict(scaler.transform(grid))
    g, q = grid[mu.argmax()]
    return g, q


def run_optimization(df, n_iterations=10, seed=0, verbose=True):
    rng = np.random.default_rng(seed)
    df = df.copy()
    grid = build_grid()

    for i in range(n_iterations):
        # 1. refit the model on everything measured so far
        gp, scaler = fit_gp(df)
        # 2. predict mean and uncertainty at every candidate
        mu, sigma = gp.predict(scaler.transform(grid), return_std=True)
        # 3. score each candidate against the best result measured so far
        #    (the GP-smoothed best was tried and made EI greedier, not steadier)
        ei = expected_improvement(mu, sigma, df.fold_change.max())
        # 4. pick the most promising candidate
        g, q = grid[ei.argmax()]
        # 5. run it and record it
        fold = record_experiment(df, g, q, rng)
        # 6. report
        if verbose:
            print(f"iter {i + 1:2d}: glucose={g:6.2f} mM, glutamine={q:5.2f} mM -> "
                  f"fold change {fold:.3f} (best so far {df.fold_change.max():.3f})")

    g, q = recommend(df, grid)
    if verbose:
        print(f"recommendation: glucose={g:6.2f} mM, glutamine={q:5.2f} mM")

    return df, (g, q)


if __name__ == "__main__":
    result, recommendation = run_optimization(pd.read_csv(DATA))
