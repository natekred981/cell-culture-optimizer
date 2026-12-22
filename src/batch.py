"""Choosing a whole plate of experiments at once.

`optimizer.run_optimization` picks one well, runs it, refits, and picks again.
No lab works that way: a 72-hour culture means ten sequential experiments is a
month of bench time, so wells are chosen in plates and run in parallel.

That breaks Expected Improvement. EI scores a *single* next point, so asking it
for the ten best candidates returns ten neighbours of the same maximum -- the
score has no way to know that the first nine are already spoken for. Ten wells
spent re-measuring one spot is close to spending one.

The fix here is the kriging believer: after choosing a point, add it to the
model as if it had already been run and returned exactly what the model
predicts. The invented reading moves nothing the model believes about the mean,
but it does collapse the uncertainty around that point, so the next pick has to
look somewhere else. The lie is never run and never recorded -- it exists only
while the plate is being laid out.

Run: python -m src.batch
"""

import numpy as np
import pandas as pd

from src.acquisition import expected_improvement
from src.model import DATA, fit_gp
from src.optimizer import INITIAL_CELLS, build_grid, recommend, record_experiment


def _score(df, grid):
    """EI over the candidate grid, given everything the model currently holds."""
    gp, scaler = fit_gp(df)
    mu, sigma = gp.predict(scaler.transform(grid), return_std=True)
    return expected_improvement(mu, sigma, df.fold_change.max()), mu


def select_batch(df, grid, size, strategy="believer"):
    """Choose `size` wells before any of them is run.

    strategy="believer": re-score after each pick against an invented reading.
    strategy="naive":    just take the `size` highest-EI candidates.
    """
    if strategy == "naive":
        ei, _ = _score(df, grid)
        return grid[np.argsort(ei)[::-1][:size]]

    if strategy != "believer":
        raise ValueError(f"unknown strategy {strategy!r}")

    work = df.copy()
    picks = []
    for _ in range(size):
        ei, mu = _score(work, grid)
        i = int(ei.argmax())
        g, q = grid[i]
        picks.append((g, q))
        # Pretend it came back exactly as predicted. Only the uncertainty at
        # this point matters; the invented value keeps the mean where it was.
        work.loc[len(work)] = {
            "well_id": f"P{len(work) + 1:03d}",  # P: pending, never run
            "glucose_mM": g,
            "glutamine_mM": q,
            "initial_cells": INITIAL_CELLS,
            "final_cells": mu[i] * INITIAL_CELLS,
            "fold_change": mu[i],
        }
    return np.array(picks)


def run_batch_optimization(df, batch_size=10, n_rounds=1, seed=0,
                           strategy="believer", verbose=False):
    """Spend batch_size * n_rounds experiments, laid out batch_size at a time.

    batch_size=1 reproduces the sequential loop; n_rounds=1 is a single plate
    chosen up front with no feedback at all.
    """
    rng = np.random.default_rng(seed)
    df = df.copy()
    grid = build_grid()

    for r in range(n_rounds):
        plate = select_batch(df, grid, batch_size, strategy=strategy)
        # The whole plate goes in the incubator together: no refit in between.
        folds = [record_experiment(df, g, q, rng) for g, q in plate]
        if verbose:
            print(f"plate {r + 1}: {batch_size} wells, "
                  f"best {max(folds):.3f}, best so far {df.fold_change.max():.3f}")

    return df, recommend(df, grid)


if __name__ == "__main__":
    start = pd.read_csv(DATA)
    for label, kwargs in (("10 wells, one at a time", dict(batch_size=1, n_rounds=10)),
                          ("2 plates of 5", dict(batch_size=5, n_rounds=2)),
                          ("1 plate of 10", dict(batch_size=10, n_rounds=1)),
                          ("1 plate of 10, naive", dict(batch_size=10, n_rounds=1,
                                                        strategy="naive"))):
        _, (g, q) = run_batch_optimization(start, **kwargs)
        print(f"{label:>24}: glucose={g:6.2f} mM, glutamine={q:5.2f} mM")
