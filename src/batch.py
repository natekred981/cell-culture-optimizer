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

from src.model import DATA
from src.optimizer import acquisition, posterior_mean, recommend
from src.panel import INITIAL_CELLS, TWO_NUTRIENT
from src.search import CANDIDATES, maximise

# Minimum separation between two wells on the same plate, as a fraction of each
# nutrient's range. Without it the believer can still return near-duplicates
# when the posterior is flat.
MIN_SEPARATION = 0.02


def select_batch(df, panel=TWO_NUTRIENT, size=10, strategy="believer", seed=0):
    """Choose `size` wells before any of them is run.

    strategy="believer": re-score after each pick against an invented reading.
    strategy="naive":    take the `size` best candidates in one scoring pass.
    """
    if strategy == "naive":
        score = acquisition(df, panel)
        # The same candidate set `maximise` scores, snapped to doses the lab
        # can prepare. Both strategies have to draw from the same pool, or the
        # comparison measures the pool instead of the strategy.
        X = panel.preparable(panel.sobol(CANDIDATES, seed=seed))
        return X[np.argsort(score(X))[::-1][:size]]

    if strategy != "believer":
        raise ValueError(f"unknown strategy {strategy!r}")

    work = df.copy()
    picks = []
    for k in range(size):
        # seed + k, where the caller has already offset `seed` by the number of
        # wells chosen in earlier rounds, so every pick in a run gets its own
        # candidate cloud and batch_size=1 lines up with the sequential loop.
        x, _ = maximise(acquisition(work, panel), panel, seed=seed + k,
                        exclude=np.array(picks) if picks else None,
                        exclude_radius=MIN_SEPARATION)
        picks.append(x)
        # Pretend it came back exactly as the model expects. Only the collapse
        # of uncertainty here matters; the value keeps the mean where it was.
        believed = float(posterior_mean(work, panel)(x)[0])
        work.loc[len(work)] = {"well_id": f"P{len(work) + 1:03d}",  # P: pending
                               **dict(zip(panel.columns, x)),
                               "initial_cells": INITIAL_CELLS,
                               "final_cells": believed * INITIAL_CELLS,
                               "fold_change": believed}
    return np.array(picks)


def run_batch_optimization(df, batch_size=10, n_rounds=1, seed=0,
                           panel=TWO_NUTRIENT, strategy="believer", verbose=False):
    """Spend batch_size * n_rounds experiments, laid out batch_size at a time.

    batch_size=1 reproduces the sequential loop exactly -- same wells, same
    recommendation -- which `test_one_well_at_a_time_is_the_sequential_loop`
    pins down. n_rounds=1 is a single plate chosen up front with no feedback.
    """
    rng = np.random.default_rng(seed)
    df = df.copy()

    for r in range(n_rounds):
        # Offset by wells already chosen, so pick k of round r draws cloud
        # seed + batch_size * r + k: the index of that well in the whole run.
        plate = select_batch(df, panel, batch_size, strategy,
                             seed=seed + batch_size * r)
        # The whole plate goes in the incubator together: no refit in between.
        folds = [panel.record(df, x, rng) for x in plate]
        if verbose:
            print(f"plate {r + 1}: {batch_size} wells, best {max(folds):.3f}, "
                  f"best so far {df.fold_change.max():.3f}")

    return df, recommend(df, panel, seed=seed)


if __name__ == "__main__":
    start = pd.read_csv(DATA)
    for label, kwargs in (("10 wells, one at a time", dict(batch_size=1, n_rounds=10)),
                          ("2 plates of 5", dict(batch_size=5, n_rounds=2)),
                          ("1 plate of 10", dict(batch_size=10, n_rounds=1)),
                          ("1 plate of 10, naive", dict(batch_size=10, n_rounds=1,
                                                        strategy="naive"))):
        _, x = run_batch_optimization(start, **kwargs)
        coords = ", ".join(f"{c}={v:.2f}" for c, v in zip(TWO_NUTRIENT.columns, x))
        print(f"{label:>24}: {coords}")
