import numpy as np
import pandas as pd

from src.acquisition import expected_improvement
from src.generate_dataset import simulate_experiment
from src.model import DATA, fit_gp

INITIAL_CELLS = 1000


def build_grid(df, n=120):
    """Glucose x glutamine candidate grid spanning the measured range (n*n points)."""
    glucose = np.linspace(df.glucose_mM.min(), df.glucose_mM.max(), n)
    glutamine = np.linspace(df.glutamine_mM.min(), df.glutamine_mM.max(), n)
    G, Q = np.meshgrid(glucose, glutamine)
    return np.column_stack([G.ravel(), Q.ravel()])


def recommend(df, grid):
    """Where a GP fit on all of df predicts the peak, not the luckiest well."""
    gp, scaler = fit_gp(df)
    mu = gp.predict(scaler.transform(grid))
    g, q = grid[mu.argmax()]
    return g, q


def run_optimization(df, n_iterations=10, seed=0):
    rng = np.random.default_rng(seed)
    df = df.copy()
    grid = build_grid(df)

    for i in range(n_iterations):
        # 1. refit the model on everything measured so far
        gp, scaler = fit_gp(df)
        # 2. predict mean and uncertainty at every candidate
        mu, sigma = gp.predict(scaler.transform(grid), return_std=True)
        # 3. score each candidate against the GP's best prediction at tested points
        #    (smoother than the raw best measurement, which may be a lucky well)
        X_tested = df[["glucose_mM", "glutamine_mM"]].values
        f_best = gp.predict(scaler.transform(X_tested)).max()
        ei = expected_improvement(mu, sigma, f_best)
        # 4. pick the most promising candidate
        g, q = grid[ei.argmax()]
        # 5. run the (simulated) experiment
        final = simulate_experiment(g, q, initial_cells=INITIAL_CELLS, rng=rng)
        # 6. record it
        df.loc[len(df)] = {
            "well_id": f"W{len(df) + 1:03d}",
            "glucose_mM": g,
            "glutamine_mM": q,
            "initial_cells": INITIAL_CELLS,
            "final_cells": final,
            "fold_change": final / INITIAL_CELLS,
        }
        # 7. report
        print(f"iter {i + 1:2d}: glucose={g:6.2f} mM, glutamine={q:5.2f} mM -> "
              f"fold change {final / INITIAL_CELLS:.3f} (best so far {df.fold_change.max():.3f})")

    g, q = recommend(df, grid)
    print(f"recommendation: glucose={g:6.2f} mM, glutamine={q:5.2f} mM")

    return df, (g, q)


if __name__ == "__main__":
    result, recommendation = run_optimization(pd.read_csv(DATA))
