"""The experiment-picking loop: fit, score, run, repeat.

Works in any number of nutrients. The panel supplies the columns and the box;
`search.maximise` finds the best point in it without enumerating the space.
"""

import numpy as np
import pandas as pd

from src.acquisition import XI, expected_improvement
from src.model import DATA, fit_gp
from src.panel import TWO_NUTRIENT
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


def growth_per_dollar(df, panel):
    """The observed wells scored as a process engineer scores a medium.

    Fold change answers "how well do they grow"; the number that decides a
    formulation is how much growth a litre buys. Both come from wells already
    run -- `cost` is arithmetic on the recipe -- so this stays blind.

    The `- 1` is the whole metric. Fold change counts the cells you seeded as
    output, so `fold / cost` scores a medium nothing grew in at one over the
    basal price and makes "don't bother" competitive: the first version of
    this function recommended an empty $5.01 litre with a fold change of
    1.026. What is being bought is the *increase*, so the numerator is the
    biomass that was not there before.
    """
    folds = df.fold_change.values
    return (folds - 1.0) / panel.cost(df[panel.columns].values)


def cost_adjusted_acquisition(df, panel, xi=None):
    """Expected Improvement in fold change per dollar.

    The GP models fold change, not value, and deliberately so: cost is known
    exactly at every point in the box, and fitting a second surrogate to a
    quantity you can compute would spend wells learning arithmetic. Because
    the price at x is a known positive constant, the posterior over value is
    the posterior over growth divided by it -- mean, standard deviation and
    all -- so EI on value is exact rather than approximated.

    The margin needs the same care. `xi` is in fold change because that is
    what the assay's noise is in: it exists so EI does not chase differences
    the plate reader cannot see. Dividing it by the cost at each point keeps
    that meaning, asking for an improvement worth `xi` fold change at the
    price of the formulation proposing it, rather than a flat margin in
    dollars that would mean something different in a $5 medium and a $100 one.
    """
    gp, scaler = fit_gp(df, panel)
    best = float(np.max(growth_per_dollar(df, panel)))
    margin = XI if xi is None else xi

    def score(X):
        X = panel.clip(X)
        mu, sigma = gp.predict(scaler.transform(X), return_std=True)
        price = panel.cost(X)
        # Shifting the mean by a constant leaves the standard deviation alone,
        # so the posterior over value is exactly this.
        return expected_improvement((mu - 1.0) / price, sigma / price, best,
                                    xi=margin / price)

    return score


def recommend_value(df, panel=TWO_NUTRIENT, seed=0):
    """The best formulation per dollar the model believes in, not the best well."""
    mean = posterior_mean(df, panel)

    def value(X):
        X = panel.clip(X)
        return (mean(X) - 1.0) / panel.cost(X)

    return maximise(value, panel, seed=seed)[0]


def run_cost_optimization(df, n_iterations=10, seed=0, panel=TWO_NUTRIENT,
                          xi=None, verbose=True):
    """The same loop, buying growth per dollar instead of growth."""
    rng = np.random.default_rng(seed)
    df = df.copy()

    for i in range(n_iterations):
        x, _ = maximise(cost_adjusted_acquisition(df, panel, xi), panel,
                        seed=seed + i)
        fold = panel.record(df, x, rng)
        if verbose:
            price = float(panel.cost(np.atleast_2d(x))[0])
            print(f"iter {i + 1:2d}: fold change {fold:.3f} at ${price:.2f}/L "
                  f"-> {(fold - 1.0) / price:.4f} growth per dollar")

    return df, recommend_value(df, panel, seed=seed)


def run_budgeted_optimization(df, n_iterations=10, seed=0, panel=TWO_NUTRIENT,
                              budget=None, xi=None, verbose=True):
    """Buy the most growth that `budget` dollars a litre can pay for.

    The division-free answer to costing a medium. `cost_adjusted_acquisition`
    maximises a ratio and fails for a reason that is specific and measured --
    the denominator amplifies model error exactly where the model is least
    constrained, see finding 7 -- so here the price never enters the
    objective at all. The GP still models growth and EI still scores growth;
    cost only decides which formulations are allowed to be scored.

    That keeps the model's error additive instead of multiplicative, and it is
    how the constraint arrives in practice anyway: a target cost per litre is
    a specification handed to a process group, not a weight they choose.

    A budget above the dearest formulation in the box constrains nothing, and
    this reduces exactly to `run_optimization`.
    """
    rng = np.random.default_rng(seed)
    df = df.copy()
    affordable = None if budget is None else (
        lambda X: panel.affordable(X, budget))

    for i in range(n_iterations):
        x, _ = maximise(acquisition(df, panel, xi), panel, seed=seed + i,
                        feasible=affordable)
        fold = panel.record(df, x, rng)
        if verbose:
            price = float(panel.cost(np.atleast_2d(x))[0])
            print(f"iter {i + 1:2d}: fold change {fold:.3f} at ${price:.2f}/L")

    return df, recommend(df, panel, seed=seed, budget=budget)


def recommend(df, panel=TWO_NUTRIENT, seed=0, budget=None):
    """Where the GP predicts the peak, not the luckiest well.

    With 5% noise the best single measurement is usually a noisy overshoot
    rather than the best point.

    `budget` caps what the recommendation may cost to make. A run that spent
    its wells under a ceiling must not then recommend a formulation nobody
    can afford, which is the easiest way to get a flattering number out of a
    constrained search.
    """
    affordable = None if budget is None else (
        lambda X: panel.affordable(X, budget))
    x, _ = maximise(posterior_mean(df, panel), panel, seed=seed,
                    feasible=affordable)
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
