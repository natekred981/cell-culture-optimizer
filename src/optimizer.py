"""The experiment-picking loop: fit, score, run, repeat.

Works in any number of nutrients. The panel supplies the columns and the box;
`search.maximise` finds the best point in it without enumerating the space.
"""

import numpy as np
import pandas as pd

from src.acquisition import expected_improvement
from src.model import DATA, fit_gp
from src.panel import INITIAL_CELLS, TWO_NUTRIENT
from src.search import maximise

# Kept for the two-nutrient figure, which draws a contour map and so genuinely
# wants a mesh. The loop itself no longer enumerates candidates.
SEARCH_BOUNDS = tuple(tuple(b) for b in TWO_NUTRIENT.bounds)


def build_grid(n=120, bounds=SEARCH_BOUNDS):
    """Dense mesh over a two-nutrient box, for plotting."""
    (g_lo, g_hi), (q_lo, q_hi) = bounds
    G, Q = np.meshgrid(np.linspace(g_lo, g_hi, n), np.linspace(q_lo, q_hi, n))
    return np.column_stack([G.ravel(), Q.ravel()])


def posterior_mean(df, panel):
    """Callable giving the GP's predicted fold change at any set of points."""
    gp, scaler = fit_gp(df, panel)
    return lambda X: gp.predict(scaler.transform(np.atleast_2d(X)))


def acquisition(df, panel, xi=None):
    """Expected Improvement over the current posterior, as a callable."""
    gp, scaler = fit_gp(df, panel)
    f_best = df.fold_change.max()

    def score(X):
        mu, sigma = gp.predict(scaler.transform(np.atleast_2d(X)), return_std=True)
        return (expected_improvement(mu, sigma, f_best) if xi is None
                else expected_improvement(mu, sigma, f_best, xi=xi))

    return score


def recommend(df, panel=TWO_NUTRIENT, seed=0):
    """Where the GP predicts the peak, not the luckiest well.

    With 5% noise the best single measurement is usually a noisy overshoot
    rather than the best point.
    """
    x, _ = maximise(posterior_mean(df, panel), panel, seed=seed)
    return x


def run_optimization(df, n_iterations=10, seed=0, panel=TWO_NUTRIENT,
                     xi=None, verbose=True):
    """Pick one well, run it, refit, repeat."""
    rng = np.random.default_rng(seed)
    df = df.copy()

    for i in range(n_iterations):
        # Score the whole box against the best result measured so far, pick the
        # most promising point, run it, and fold the answer back in.
        x, _ = maximise(acquisition(df, panel, xi), panel, seed=seed + i)
        fold = panel.record(df, x, rng)
        if verbose:
            coords = ", ".join(f"{c}={v:.2f}" for c, v in zip(panel.columns, x))
            print(f"iter {i + 1:2d}: {coords} -> fold change {fold:.3f} "
                  f"(best so far {df.fold_change.max():.3f})")

    x = recommend(df, panel, seed=seed)
    if verbose:
        print("recommendation: " +
              ", ".join(f"{c}={v:.2f}" for c, v in zip(panel.columns, x)))

    return df, x


if __name__ == "__main__":
    run_optimization(pd.read_csv(DATA))
