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
from scipy.stats import spearmanr

from src.acquisition import XI
from src.batch import run_batch_optimization
from src.model import DATA, fit_gp, length_scales
from src.optimizer import (acquisition, recommend, run_budgeted_optimization,
                           run_cost_optimization, run_optimization)
from src.panel import SIX_NUTRIENT, TWO_NUTRIENT
from src.search import maximise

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


def on_a_wall(x, panel, margin=0.015):
    """Does the recommendation sit against the edge of the box?

    Finding 1 reads this as a symptom: a margin below the assay's noise sends
    EI along the boundary instead of into the surface, and the recommendation
    comes back pressed against a wall. It is pure geometry -- where the point
    sits in the box the lab defined -- so it stays blind. `margin` is a
    fraction of each nutrient's own range, which is what makes one number mean
    the same thing in mM and in ng/mL.

    This is the one column of finding 1's table the harness can produce. The
    README also quotes a median miss, the distance from the recommendation to
    the optimum, and that cannot live here at any price: it is the answer.
    """
    lo, hi = panel.bounds[:, 0], panel.bounds[:, 1]
    at = (np.asarray(x, dtype=float) - lo) / (hi - lo)
    return bool(np.any(at < margin) or np.any(at > 1.0 - margin))


# The margins finding 1 compares: the value in `acquisition.XI`, and the 0.01
# it started at, which is sixty times smaller than the noise on a single well.
XI_SWEEP = (0.01, XI)


def compare_margins(seeds=range(15), n_start_wells=5, panel=TWO_NUTRIENT,
                    xis=XI_SWEEP, n_iterations=10):
    """Finding 1: what a badly set exploration margin costs.

    This existed only as a one-off measurement for a long time, which left the
    README's *first* finding resting on numbers no command regenerated. The
    controls ride along for the usual reason -- a margin that beats the other
    margin but not random search has not earned anything.
    """
    rows = []
    for seed in seeds:
        start = starting_data(n_start_wells, seed=seed, panel=panel)

        def grade(method, x):
            return {"method": method, "seed": seed,
                    "confirmed_fold": confirm(x, panel),
                    "on_a_wall": on_a_wall(x, panel)}

        for xi in xis:
            _, x = run_optimization(start, n_iterations=n_iterations, seed=seed,
                                    panel=panel, xi=xi, verbose=False)
            rows.append(grade(f"xi = {xi}", x))
        _, x = run_random_search(start, n_iterations=n_iterations, seed=seed,
                                 panel=panel)
        rows.append(grade("random search", x))
        rows.append(grade("no new experiments",
                          recommend(start, panel, seed=seed)))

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


# Finding 9. Every other comparison here grades a run once, at the end, which
# cannot distinguish "the budget was enough" from "the budget was spent long
# after it stopped mattering". These grade after every single well.
#
# The budgets run past what the rest of the README spends -- 20 against 10, 30
# against 30 -- because the question is partly whether the budget is big
# enough, and a curve that stops where the budget stops cannot answer it.
# `budget` is what the rest of the README spends on that panel, and so what a
# stopping rule has to beat; `marks` are the rows finding 9 prints.
CURVE_CONFIGS = (
    dict(run=dict(panel=TWO_NUTRIENT, n_start_wells=5, n_iterations=20,
                  seeds=range(20)),
         budget=10, marks=(0, 4, 6, 8, 10, 15, 20)),
    dict(run=dict(panel=SIX_NUTRIENT, n_start_wells=30, n_iterations=30,
                  seeds=range(16)),
         budget=30, marks=(0, 5, 10, 15, 20, 25, 30)),
)


def learning_curve(panel=TWO_NUTRIENT, n_start_wells=5, n_iterations=20,
                   seeds=range(20)):
    """Grade the recommendation after every well, not just at the end.

    Returns one row per (seed, iteration), carrying both halves of the
    stopping question: what the loop could see at the time -- the acquisition
    maximum it was choosing on, the best fold change in hand, how close the
    pick landed to a well already run -- and what that well was actually
    worth, which is the blind grade of the recommendation the run would have
    produced had it stopped right there.

    Iteration 0 is the screen alone, the same baseline `compare` calls
    `no_new_experiments`.

    This stays blind exactly as the rest of the harness does: wells come
    through `Panel.measure`, grading through `confirm`, and nothing here has
    any idea where the optimum is. Knowing *when* to stop is not knowing
    *where* to stop.
    """
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        df = starting_data(n_start_wells, seed=seed, panel=panel)
        span = panel.bounds[:, 1] - panel.bounds[:, 0]

        x = recommend(df, panel, seed=seed)
        rows.append({"panel": panel.name, "seed": seed, "iteration": 0,
                     "wells": len(df), "max_ei": np.nan,
                     "f_best": float(df.fold_change.max()), "nearest": np.nan,
                     "confirmed_fold": confirm(x, panel)})

        for i in range(n_iterations):
            # The polished acquisition maximum, which is the number an in-loop
            # stopping rule would actually get to test.
            x, max_ei = maximise(acquisition(df, panel), panel, seed=seed + i)
            prev = df[panel.columns].values
            nearest = float(np.min(np.linalg.norm((prev - x) / span, axis=1)))

            panel.record(df, x, rng)
            rec = recommend(df, panel, seed=seed)
            rows.append({"panel": panel.name, "seed": seed, "iteration": i + 1,
                         "wells": len(df), "max_ei": float(max_ei),
                         "f_best": float(df.fold_change.max()),
                         "nearest": nearest,
                         "confirmed_fold": confirm(rec, panel)})

    return pd.DataFrame(rows)


def curve_summary(curve, at=None):
    """Mean, std and worst confirmed fold change at each point in the budget.

    The worst column is the one that carries finding 9: on the mean alone the
    late wells look like they buy nothing.
    """
    table = (curve.groupby("iteration")
             .confirmed_fold.agg(mean="mean", std="std", worst="min"))
    return (table if at is None else table.loc[list(at)]).round(3)


# The two helpers below differ by one well, and the difference is the whole
# accounting. `max_ei` and `nearest` at iteration i describe the well the loop
# is *about to* run, so a rule reading them fires before that well is spent
# and the run stops having paid for i - 1. `f_best` at iteration i can only be
# known once well i has been read out, so a rule reading it stops having paid
# for i. Getting this backwards flatters every EI rule by one well and hides
# the thing finding 9 turns on -- that an EI threshold can fire before the
# first well is run at all.


def _before(mask):
    """Wells spent when a rule on the *next* pick first fires.

    `mask` is indexed from iteration 1, and firing at iteration i means well i
    is never run: the run stops with i - 1 wells spent.
    """
    hit = np.flatnonzero(np.asarray(mask))
    return int(hit[0]) if len(hit) else None


def _after(flags, k):
    """Wells spent when a rule on *results in hand* has held k times running."""
    run = 0
    for i, flag in enumerate(flags):
        run = run + 1 if flag else 0
        if run >= k:
            return i + 1
    return None


def _stale(run, k):
    """Stop after k consecutive wells that fail to raise the best fold change."""
    fb = run.f_best.values
    return _after(fb[1:] <= fb[:-1] + 1e-12, k)


# The rules finding 9 quotes. Each reads only what the loop has in hand when it
# fires; none may look at a confirmed grade, which a running lab would not
# have. The `xi` variant is here because the margin EI already demands is the
# one scale in the problem that is neither arbitrary nor panel-specific.
STOPPING_RULES = {
    "EI < 1e-5": lambda r: _before(r.max_ei.values[1:] < 1e-5),
    "EI < 1e-6 * f_best": lambda r: _before(
        r.max_ei.values[1:] < 1e-6 * r.f_best.values[1:]),
    "EI < 1e-5 * xi": lambda r: _before(r.max_ei.values[1:] < 1e-5 * XI),
    "no gain for 5": lambda r: _stale(r, 5),
    "no gain for 8": lambda r: _stale(r, 8),
    "crowded < 0.02, twice": lambda r: _after(r.nearest.values[1:] < 0.02, 2),
}


def stopping_rules(curve, budget, rules=None, controls=(4, 6, 8)):
    """What each stopping rule would have cost, against spending the budget.

    `dfold` is the confirmed fold change at the rule's stop minus the fold
    change at the full budget, so negative means the rule gave up growth.

    The controls stop at a fixed well and are the point of the table. An
    adaptive rule that saves two wells is worth nothing if stopping at a fixed
    well does the same, and without them a rule that looks clever is only
    being read against the one arm it was always going to beat.
    """
    rules = STOPPING_RULES if rules is None else rules
    runs = {seed: g.sort_values("iteration").reset_index(drop=True)
            for seed, g in curve.groupby("seed")}
    full = {seed: float(r.confirmed_fold.iloc[budget]) for seed, r in runs.items()}
    rows = []

    def score(name, stops):
        wells = np.array([budget if stops[s] is None else min(stops[s], budget)
                          for s in runs])
        dfold = np.array([float(runs[s].confirmed_fold.iloc[w]) - full[s]
                          for s, w in zip(runs, wells)])
        rows.append({"rule": name, "wells_mean": wells.mean(),
                     "wells_min": wells.min(), "dfold_mean": dfold.mean(),
                     "dfold_std": dfold.std(ddof=1), "dfold_worst": dfold.min(),
                     "runs_losing_1": int(np.sum(dfold < -1.0))})

    for k in controls:
        if k <= budget:
            score(f"[control] always stop at {k}", {s: k for s in runs})
    for name, rule in rules.items():
        score(name, {s: rule(r) for s, r in runs.items()})

    return pd.DataFrame(rows).round(3)


def ei_predicts_remaining(curve, budget):
    """Does the acquisition maximum say how much is left to gain?

    A stopping rule needs EI to fall as the remaining gain falls. This
    measures whether it does, which is the question underneath every rule in
    `STOPPING_RULES` and the reason none of them works.
    """
    ei, remaining = [], []
    for _, g in curve.groupby("seed"):
        g = g.sort_values("iteration").reset_index(drop=True)
        final = float(g.confirmed_fold.iloc[budget])
        for i in range(1, budget + 1):
            ei.append(float(g.max_ei.iloc[i]))
            remaining.append(final - float(g.confirmed_fold.iloc[i]))

    ei, remaining = np.array(ei), np.array(remaining)
    quiet = ei < np.quantile(ei, 0.25)
    rho, p = spearmanr(ei, remaining)
    return {"rho": round(float(rho), 3), "p": round(float(p), 4), "n": len(ei),
            "remaining_when_ei_lowest": round(float(remaining[quiet].mean()), 3),
            "remaining_otherwise": round(float(remaining[~quiet].mean()), 3)}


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

    # Finding 1's margin comparison, which used to be a one-off measurement.
    print("\n=== What the exploration margin costs, two nutrients, "
          "5 starting wells, 15 seeds ===")
    margins = compare_margins()
    table = summarize(margins)
    table["on_a_wall"] = margins.groupby("method", sort=False).on_a_wall.sum()
    print(table)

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

    # Fifteen, not the eight this ran at for a long time. Finding 4 is the
    # headline case for the whole method and it was the one table under this
    # project's own floor; eight seeds cannot carry it.
    print("\n=== Six nutrients, from a 30-well screen, 30 more experiments ===")
    print(summarize(compare(seeds=range(15), n_iterations=30, n_start_wells=30,
                            panel=SIX_NUTRIENT)))
    # Finding 9: what each well buys, and whether anything the loop can see
    # says when to stop buying.
    for cfg in CURVE_CONFIGS:
        run, budget = cfg["run"], cfg["budget"]
        print(f"\n=== Graded after every well, {run['panel'].name}: "
              f"{run['n_start_wells']}-well screen, {run['n_iterations']} "
              f"experiments, {len(run['seeds'])} seeds ===")
        curve = learning_curve(**run)
        print(curve_summary(curve, at=cfg["marks"]).to_string())
        print(f"\n--- stopping rules against the {budget}-experiment budget "
              f"(dfold < 0 means the rule gave up growth) ---")
        print(stopping_rules(curve, budget).to_string(index=False))
        print("--- does EI predict the gain still left? "
              f"{ei_predicts_remaining(curve, budget)}")

    print("\n=== Which nutrients the GP thinks matter, and when to believe it ===")
    for n_wells in (30, 240):
        ranking, agreement = relevance_ranking(SIX_NUTRIENT, n_wells)
        print(f"  {n_wells:>3} wells: {' > '.join(ranking)}")
        print(f"             screens agreeing on the top nutrient: {agreement:.0%}")
