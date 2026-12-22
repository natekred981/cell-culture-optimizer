"""Does choosing experiments with Expected Improvement beat choosing at random?

Both methods start from the same wells, run the same number of extra experiments,
and recommend the same way. The only difference is how each next point is chosen.


Run: python -m src.evaluation
"""

import numpy as np
import pandas as pd

from src.batch import run_batch_optimization
from src.generate_dataset import simulate_experiment
from src.model import DATA
from src.optimizer import (INITIAL_CELLS, build_grid, recommend,
                           record_experiment, run_optimization)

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
    grid = build_grid()
    # Same bounds the optimizer searches over.
    (g_lo, q_lo), (g_hi, q_hi) = grid.min(axis=0), grid.max(axis=0)

    for i in range(n_iterations):
        g = rng.uniform(g_lo, g_hi)
        q = rng.uniform(q_lo, q_hi)
        fold = record_experiment(df, g, q, rng)
        if verbose:
            print(f"iter {i + 1:2d}: glucose={g:6.2f} mM, glutamine={q:5.2f} mM -> "
                  f"fold change {fold:.3f}")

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
        g, q = recommend(start, build_grid())
        rows.append({"method": "no_new_experiments", "seed": seed, "glucose_mM": g,
                     "glutamine_mM": q, "confirmed_fold": confirm(g, q)})

        for name, run in methods.items():
            _, (g, q) = run(start, n_iterations=n_iterations, seed=seed, verbose=False)
            rows.append({"method": name, "seed": seed, "glucose_mM": g,
                         "glutamine_mM": q, "confirmed_fold": confirm(g, q)})

    return pd.DataFrame(rows)


# How the same 10-experiment budget can be laid out, from fully sequential to a
# single plate chosen up front. Feedback rounds fall as the plates get bigger.
PLATE_LAYOUTS = {
    "10 rounds of 1": dict(batch_size=1, n_rounds=10),
    "5 rounds of 2": dict(batch_size=2, n_rounds=5),
    "2 rounds of 5": dict(batch_size=5, n_rounds=2),
    "1 round of 10": dict(batch_size=10, n_rounds=1),
    "1 round of 10, naive": dict(batch_size=10, n_rounds=1, strategy="naive"),
}


def spread(points):
    """Mean distance between chosen wells: small means the plate re-tests itself."""
    d = [np.hypot(*(a - b)) for i, a in enumerate(points) for b in points[i + 1:]]
    return float(np.mean(d))


def compare_batching(seeds=range(15), n_start_wells=5, layouts=PLATE_LAYOUTS):
    """What does choosing experiments in parallel cost, against the same budget?

    Every layout spends exactly 10 experiments. They differ only in how many
    times the model gets to see results and react before committing the rest.
    """
    rows = []
    for seed in seeds:
        start = starting_data(n_start_wells, seed=seed)
        for name, kwargs in layouts.items():
            df, (g, q) = run_batch_optimization(start, seed=seed, **kwargs)
            chosen = df.iloc[len(start):][["glucose_mM", "glutamine_mM"]].values
            rows.append({"layout": name, "seed": seed, "glucose_mM": g,
                         "glutamine_mM": q, "confirmed_fold": confirm(g, q),
                         "spread_mM": spread(chosen),
                         # One round is one 72-hour culture, however many wells
                         # it holds. This is the column the lab actually cares
                         # about: wells are cheap next to waiting.
                         "days": kwargs["n_rounds"] * 3})
    return pd.DataFrame(rows)


def summarize(results, by="method"):
    return (results.groupby(by, sort=False)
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

    print("\n=== The same 10 experiments, laid out in plates (5 starting wells) ===")
    batched = compare_batching()
    per_layout = batched.groupby("layout", sort=False)
    table = summarize(batched, by="layout")
    table["spread_mM"] = per_layout.spread_mM.mean().round(1)
    table["days"] = per_layout.days.first()
    print(table.drop(columns=["glucose_mM", "glutamine_mM"]))
