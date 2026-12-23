"""Does choosing experiments with Expected Improvement beat choosing at random?

Every method starts from the same wells, runs the same number of extra
experiments, and recommends the same way. The only difference is how each one
picks its next point.

Nothing here imports the response surface or hardcodes the optimum. A
recommendation is graded the way a lab would grade it: run replicate wells at
the recommended concentrations and average them.

Run: python -m src.evaluation
"""

import numpy as np
import pandas as pd

from src.batch import run_batch_optimization
from src.model import DATA, fit_gp, length_scales
from src.optimizer import (recommend, run_budgeted_optimization,
                           run_cost_optimization, run_optimization)
from src.panel import SIX_NUTRIENT, TWO_NUTRIENT

CONFIRM_WELLS = 30
CONFIRM_SEED = 10_000  # kept well away from the per-run seeds


def confirm(x, panel=TWO_NUTRIENT, n_wells=CONFIRM_WELLS, seed=CONFIRM_SEED):
    """Grade a recommendation like a lab would: replicate wells, then average.

    Averaging n_wells measurements shrinks the 5% experimental noise by
    sqrt(n_wells) (~1% at 30 wells), so two methods can be compared fairly
    without anyone peeking at the true response surface.
    """
    rng = np.random.default_rng(seed)
    wells = [panel.measure(x, rng) for _ in range(n_wells)]
    return float(np.mean(wells)) / 1000


def run_random_search(df, n_iterations=10, seed=0, panel=TWO_NUTRIENT, verbose=False):
    """Control group: same budget as run_optimization, points picked at random.

    Draws from the same box the optimizer searches, so the arms differ only in
    how they choose.
    """
    rng = np.random.default_rng(seed)
    df = df.copy()
    lo, hi = panel.bounds[:, 0], panel.bounds[:, 1]

    for i in range(n_iterations):
        fold = panel.record(df, rng.uniform(lo, hi), rng)
        if verbose:
            print(f"iter {i + 1:2d}: fold change {fold:.3f}")

    return df, recommend(df, panel, seed=seed)


def run_budgeted_random(df, n_iterations=10, seed=0, panel=TWO_NUTRIENT,
                        budget=None, verbose=False):
    """The control for a cost ceiling: random wells the budget would allow.

    A constrained search compared against unconstrained random search is not
    a comparison, it is a handicap. This draws from the same feasible set the
    budgeted optimizer searches, by rejection, so the arms differ only in how
    they choose within it.
    """
    rng = np.random.default_rng(seed)
    df = df.copy()
    lo, hi = panel.bounds[:, 0], panel.bounds[:, 1]

    for i in range(n_iterations):
        for _ in range(10_000):
            x = panel.preparable(rng.uniform(lo, hi).reshape(1, -1))
            if budget is None or panel.affordable(x, budget)[0]:
                break
        else:
            raise ValueError(f"could not draw a formulation under ${budget}")
        fold = panel.record(df, x[0], rng)
        if verbose:
            print(f"iter {i + 1:2d}: fold change {fold:.3f}")

    return df, recommend(df, panel, seed=seed, budget=budget)


def starting_data(n_wells=None, seed=0, panel=TWO_NUTRIENT):
    """The committed 20-well grid, a subset of it, or a fresh screen.

    The two-nutrient problem has a committed dataset; a six-nutrient screen is
    generated on demand, since a full factorial of six nutrients is 15,625
    wells and nobody runs that.
    """
    if panel is not TWO_NUTRIENT:
        return panel.starting_data(n_wells, seed=seed)
    df = pd.read_csv(DATA)
    if n_wells is None:
        return df
    return df.sample(n=n_wells, random_state=seed).reset_index(drop=True)


def spread(points, panel):
    """Mean distance between chosen wells, as a fraction of the box.

    Measured in each nutrient's own range so it means the same thing whether
    the nutrient is dosed in mM or ng/mL, and comparable across panels.
    """
    points = np.atleast_2d(points)
    span = panel.bounds[:, 1] - panel.bounds[:, 0]
    d = [np.linalg.norm((a - b) / span)
         for i, a in enumerate(points) for b in points[i + 1:]]
    return float(np.mean(d)) / np.sqrt(panel.dim)


def compare(seeds=range(15), n_iterations=10, n_start_wells=None,
            panel=TWO_NUTRIENT):
    """Run each method on identical starting data, grade every recommendation."""
    methods = {"bayesian": run_optimization, "random": run_random_search}
    rows = []

    for seed in seeds:
        start = starting_data(n_start_wells, seed=seed, panel=panel)
        # Baseline: recommend from the starting wells alone, no new experiments.
        x = recommend(start, panel, seed=seed)
        rows.append({"method": "no_new_experiments", "seed": seed,
                     "confirmed_fold": confirm(x, panel)})

        for name, run in methods.items():
            _, x = run(start, n_iterations=n_iterations, seed=seed,
                       panel=panel, verbose=False)
            rows.append({"method": name, "seed": seed,
                         "confirmed_fold": confirm(x, panel)})

    return pd.DataFrame(rows)


# How the same 10-experiment budget can be laid out, from fully sequential to a
# single plate chosen up front. Feedback rounds fall as the plates get bigger.
#
# Each of the two plate sizes carries a naive counterpart, so the believer is
# compared against naive top-k at both. One pair alone cannot say whether a
# difference is a property of the strategy or of that plate size -- and the two
# pairs disagree, which is the finding.
PLATE_LAYOUTS = {
    "10 rounds of 1": dict(batch_size=1, n_rounds=10),
    "5 rounds of 2": dict(batch_size=2, n_rounds=5),
    "2 rounds of 5": dict(batch_size=5, n_rounds=2),
    "2 rounds of 5, naive": dict(batch_size=5, n_rounds=2, strategy="naive"),
    "1 round of 10": dict(batch_size=10, n_rounds=1),
    "1 round of 10, naive": dict(batch_size=10, n_rounds=1, strategy="naive"),
}

# Thirty rather than the fifteen the other comparisons use: the believer and
# naive rows sit a few tenths apart with standard deviations above one, so
# fifteen seeds cannot separate them. The README's finding 3 quotes this table
# at 30, and the default is here so that running the harness reproduces it.
BATCHING_SEEDS = range(30)

# Finding 6 compares the three plate strategies with the whole budget on one
# plate, which is where the choice of how far to spread has the most room to
# matter. The sequential layout rides along as the ceiling the plate is paying
# for, and `compare_batching` already carries `random` and `no_new_experiments`
# through its callers -- see `compare` -- so the controls stay in view.
STRATEGY_SEEDS = range(16)


def strategy_layouts(budget):
    """The whole budget on one plate, laid out by each strategy in turn."""
    return {
        f"{budget} rounds of 1": dict(batch_size=1, n_rounds=budget),
        "1 plate, naive": dict(batch_size=budget, n_rounds=1, strategy="naive"),
        "1 plate, penalised": dict(batch_size=budget, n_rounds=1,
                                   strategy="penalised"),
        "1 plate, believer": dict(batch_size=budget, n_rounds=1,
                                  strategy="believer"),
    }


def compare_batching(seeds=BATCHING_SEEDS, n_start_wells=5, layouts=PLATE_LAYOUTS,
                     panel=TWO_NUTRIENT):
    """What does choosing experiments in parallel cost, against the same budget?

    Every layout spends the same number of experiments. They differ only in how
    many times the model sees results and reacts before committing the rest.
    """
    rows = []
    for seed in seeds:
        start = starting_data(n_start_wells, seed=seed, panel=panel)
        for name, kwargs in layouts.items():
            df, x = run_batch_optimization(start, seed=seed, panel=panel, **kwargs)
            chosen = df.iloc[len(start):][panel.columns].values
            rows.append({"layout": name, "seed": seed,
                         "confirmed_fold": confirm(x, panel),
                         "spread": spread(chosen, panel),
                         # One round is one 72-hour culture, however many wells
                         # it holds. This is the column the lab cares about:
                         # wells are cheap next to waiting.
                         "days": kwargs["n_rounds"] * 3})
    return pd.DataFrame(rows)


def plate_contents(panel, n_start_wells, size, seeds=STRATEGY_SEEDS,
                   strategies=("naive", "penalised", "believer")):
    """What is actually on a plate, rather than how far apart it is spread.

    `spread` says how far the wells sit from each other and finding 4 reads the
    believer's loss off it. Finding 6 is the case that breaks that reading:
    local penalisation produced the tightest six-nutrient plate of the three
    and still lost, so the plate had to be opened up and looked at.

    Every column is read off wells that were run through `panel.measure`,
    graded against the best the starting screen already found. Nothing here
    sees the response surface -- "dead" means "grew badly", measured, not
    "far from the optimum".
    """
    from src.batch import select_batch

    rows = []
    for seed in seeds:
        start = starting_data(n_start_wells, seed=seed, panel=panel)
        best_so_far = float(start.fold_change.max())
        for strategy in strategies:
            plate = select_batch(start, panel, size, strategy=strategy, seed=seed)
            # A seed well away from the per-run and confirmation streams: these
            # wells are a diagnostic, not part of anyone's budget.
            rng = np.random.default_rng(seed + 50_000)
            folds = np.array([panel.measure(x, rng) / 1000 for x in plate])
            rows.append({"strategy": strategy, "seed": seed,
                         "spread": spread(plate, panel),
                         "plate_mean": folds.mean(),
                         "plate_best": folds.max(),
                         "below_half_screen": float((folds < 0.5 * best_so_far).mean()),
                         "beat_screen": float((folds > best_so_far).mean())})
    return pd.DataFrame(rows)


# The ceilings finding 7 quotes. $15 is below what any formulation needs to
# grow anything, $50 is near what the unconstrained search spends anyway, and
# $30 is between them; the point of three is that the answer changes sign
# across them rather than any one being the right budget.
CEILINGS = (15.0, 30.0, 50.0)


def compare_cost_objectives(panel=SIX_NUTRIENT, n_start_wells=30, budget=30,
                            seeds=STRATEGY_SEEDS, ceilings=CEILINGS):
    """Two ways to account for the price of a medium, against the controls.

    `cost_aware` maximises growth per dollar directly. The `<=$B` arms ignore
    price in the objective and let it decide only which formulations may be
    scored. Every arm is graded on both numbers, because each wins its own by
    construction and the comparison worth reading is across metrics.

    Every ceiling carries its own random control drawn from the same feasible
    set: a constrained arm read against an unconstrained baseline is a
    handicap, not a comparison.
    """
    rows = []

    def grade(method, seed, x):
        fold = confirm(x, panel)
        price = float(panel.cost(x.reshape(1, -1))[0])
        return {"method": method, "seed": seed, "confirmed_fold": fold,
                "price": price, "value": (fold - 1.0) / price}

    for seed in seeds:
        start = starting_data(n_start_wells, seed=seed, panel=panel)
        rows.append(grade("no_new_experiments", seed,
                          recommend(start, panel, seed=seed)))

        _, x = run_optimization(start, n_iterations=budget, seed=seed,
                                panel=panel, verbose=False)
        rows.append(grade("bayesian (no ceiling)", seed, x))

        _, x = run_cost_optimization(start, n_iterations=budget, seed=seed,
                                     panel=panel, verbose=False)
        rows.append(grade("cost_aware (ratio)", seed, x))

        for cap in ceilings:
            rows.append(grade(f"screen only <=${cap:.0f}", seed,
                              recommend(start, panel, seed=seed, budget=cap)))
            _, x = run_budgeted_optimization(start, n_iterations=budget,
                                             seed=seed, panel=panel,
                                             budget=cap, verbose=False)
            rows.append(grade(f"bayesian <=${cap:.0f}", seed, x))
            _, x = run_budgeted_random(start, n_iterations=budget, seed=seed,
                                       panel=panel, budget=cap)
            rows.append(grade(f"random <=${cap:.0f}", seed, x))

    return pd.DataFrame(rows)


def summarize(results, by="method"):
    return (results.groupby(by, sort=False)
            .agg(confirmed_mean=("confirmed_fold", "mean"),
                 confirmed_std=("confirmed_fold", "std"),
                 confirmed_worst=("confirmed_fold", "min"))
            .sort_values("confirmed_mean", ascending=False)
            .round(3))


def relevance_ranking(panel, n_wells, seeds=range(20)):
    """How the GP ranks the nutrients by influence, and how much it agrees with
    itself across independent screens of the same size.

    The ARD length scales look like a free answer to "which nutrients matter",
    but they are an estimate like any other. `agreement` is the fraction of
    screens that put the same nutrient first; read the ranking only when it is
    high.
    """
    firsts, rankings = [], []
    for seed in seeds:
        df = starting_data(n_wells, seed=seed, panel=panel)
        gp, _ = fit_gp(df, panel)
        order = [label for label, _ in length_scales(gp, panel)]
        rankings.append(order)
        firsts.append(order[0])
    top = max(set(firsts), key=firsts.count)
    return rankings[0], firsts.count(top) / len(firsts)


if __name__ == "__main__":
    pd.set_option("display.width", 140)
    pd.set_option("display.max_columns", None)

    for n_start_wells in (None, 5):
        label = ("all 20 starting wells" if n_start_wells is None
                 else f"{n_start_wells} starting wells")
        print(f"\n=== Two nutrients, from {label} ===")
        print(summarize(compare(n_start_wells=n_start_wells)))

    print(f"\n=== The same 10 experiments, laid out in plates "
          f"(5 starting wells, {len(BATCHING_SEEDS)} seeds) ===")
    batched = compare_batching()
    per_layout = batched.groupby("layout", sort=False)
    table = summarize(batched, by="layout")
    table["spread"] = per_layout.spread.mean().round(3)
    table["days"] = per_layout.days.first()
    print(table)

    # Finding 6: believer, naive and local penalisation at one plate, on both
    # panels, because finding 4 is the one result in this project that reversed
    # when the panel changed.
    for panel, n_start, budget, seeds in (
            (TWO_NUTRIENT, 5, 10, BATCHING_SEEDS),
            (SIX_NUTRIENT, 30, 30, STRATEGY_SEEDS)):
        print(f"\n=== Plate strategies, {panel.name}: one plate of {budget} "
              f"from {n_start} starting wells, {len(seeds)} seeds ===")
        strat = compare_batching(seeds=seeds, n_start_wells=n_start,
                                 layouts=strategy_layouts(budget), panel=panel)
        table = summarize(strat, by="layout")
        table["spread"] = strat.groupby("layout", sort=False).spread.mean().round(3)
        print(table)

    print("\n=== What is on a six-nutrient plate of 30, by strategy "
          f"({len(STRATEGY_SEEDS)} seeds) ===")
    contents = plate_contents(SIX_NUTRIENT, n_start_wells=30, size=30)
    print(contents.groupby("strategy", sort=False)
          .mean(numeric_only=True).drop(columns="seed").round(3))

    print("\n=== Costing the medium: six nutrients, 30-well screen, "
          f"30 experiments, {len(STRATEGY_SEEDS)} seeds ===")
    costed = compare_cost_objectives()
    print(costed.groupby("method", sort=False)
          .agg(fold=("confirmed_fold", "mean"), std=("confirmed_fold", "std"),
               worst=("confirmed_fold", "min"), price=("price", "mean"),
               value=("value", "mean")).round(3))

    print("\n=== Six nutrients, from a 30-well screen, 30 more experiments ===")
    print(summarize(compare(seeds=range(8), n_iterations=30, n_start_wells=30,
                            panel=SIX_NUTRIENT)))
    print("\n=== Which nutrients the GP thinks matter, and when to believe it ===")
    for n_wells in (30, 240):
        ranking, agreement = relevance_ranking(SIX_NUTRIENT, n_wells)
        print(f"  {n_wells:>3} wells: {' > '.join(ranking)}")
        print(f"             screens agreeing on the top nutrient: {agreement:.0%}")
