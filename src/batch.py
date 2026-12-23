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

The believer's weakness is that it never chooses how far apart to spread. The
uncertainty it collapses extends about one kernel length scale, fitted over the
whole box, and finding 4 is what that costs when most of the box is dead
volume. `local_penalisation` is the third strategy here: it names the radius
instead of inheriting it, and estimates it from the fitted surface.

Run: python -m src.batch
"""

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.model import DATA, fit_gp
from src.optimizer import acquisition, posterior_mean, recommend
from src.panel import INITIAL_CELLS, TWO_NUTRIENT
from src.search import CANDIDATES, maximise

# Minimum separation between two wells on the same plate, as a fraction of each
# nutrient's range. Without it the believer can still return near-duplicates
# when the posterior is flat.
MIN_SEPARATION = 0.02

# Points used to estimate the Lipschitz constant, and the finite-difference
# step, as a fraction of each nutrient's range. Neither is tuned: the cloud is
# large enough for the maximum to settle, and the step is small against the
# posterior's curvature but large against float noise.
LIPSCHITZ_POINTS = 512
GRADIENT_STEP = 1e-3


def lipschitz_constant(mean, panel, seed=0, n_points=LIPSCHITZ_POINTS,
                       step=GRADIENT_STEP):
    """Steepest slope the fitted surface reaches, per fraction of the box.

    Local penalisation needs a length to work in, and the only honest source of
    one is the surface the model has already fitted. Differentiating the GP
    posterior mean by central differences over a Sobol cloud and taking the
    largest gradient norm gives an estimate of the Lipschitz constant of the
    response -- how much fold change a step across 100% of a nutrient's range
    can buy at best.

    Distances are in fractions of each nutrient's range, as everywhere else
    here, so one constant means the same thing in mM and in ng/mL and the two
    panels are comparable.
    """
    X = panel.sobol(n_points, seed=seed)
    span = panel.bounds[:, 1] - panel.bounds[:, 0]
    grad = np.empty((len(X), panel.dim))
    for i in range(panel.dim):
        h = np.zeros(panel.dim)
        h[i] = step * span[i]
        # Clipped so the probe stays inside the assay range; the divisor uses
        # the distance actually travelled, which the clip can shorten.
        forward, backward = panel.clip(X + h), panel.clip(X - h)
        travelled = (forward[:, i] - backward[:, i]) / span[i]
        with np.errstate(divide="ignore", invalid="ignore"):
            grad[:, i] = (mean(forward) - mean(backward)) / travelled
    L = float(np.nanmax(np.linalg.norm(grad, axis=1)))
    # A flat posterior gives L = 0 and an infinite radius. Falling back to the
    # observed spread of the surface over one box-width is the same quantity
    # measured crudely, and only ever fires before the model knows anything.
    if not np.isfinite(L) or L <= 0:
        values = mean(X)
        L = max(float(np.ptp(values)), 1e-6)
    return L


def _penalty(X, x_taken, radius, softness, panel):
    """Gonzalez et al.'s soft exclusion of a ball of `radius` around a pick.

    Hard exclusion -- zero inside, one outside -- would hand Nelder-Mead a
    cliff. The soft version is the probability that `X` lies outside the
    chosen point's basin, with the GP's own uncertainty at that point setting
    how blurred the boundary is, so a pick the model is sure about excludes a
    crisper ball than one it is guessing at.
    """
    span = panel.bounds[:, 1] - panel.bounds[:, 0]
    d = np.linalg.norm((np.atleast_2d(X) - x_taken) / span, axis=1)
    return norm.cdf((d - radius) / max(softness, 1e-9))


def local_penalisation(df, panel, size, seed=0):
    """Pick a plate by penalising the acquisition around each chosen point.

    The believer spreads wells by collapsing uncertainty, which pushes the next
    pick about one kernel length scale away whatever the surface looks like.
    Here the distance is chosen per pick:

        r_j = (M - mu(x_j)) / L

    with `L` the steepest slope on the fitted surface and `M` the best fold
    change believed so far. Both come from the data; neither is set by hand.

    The formula says: a point can only be the peak if a ball of that radius
    could contain the climb from its own predicted value up to the best value
    known. Two consequences, and they are the two things finding 4 says differ
    between the panels. A steep surface -- nutrients multiplying, growth
    falling away fast, most of the box dead -- gives a large L and small radii,
    so wells pack into the live region. And a pick already predicted near the
    top gets a *small* radius, because from there it takes only a short step to
    leave its own peak; mediocre picks, which are the ones worth getting away
    from, are the ones excluded widely.

    Unlike the believer this fits the GP once per plate rather than once per
    well, so it is the cheaper strategy as well as the explicit one.
    """
    score = acquisition(df, panel)
    mean = posterior_mean(df, panel)

    L = lipschitz_constant(mean, panel, seed=seed)
    # The best value believed anywhere, not just where a well has been run: the
    # radius is a climb from a point up to the top, and a 5%-noise maximum of a
    # handful of wells is a poor estimate of the top. Still data only.
    M = max(float(df.fold_change.max()),
            float(np.max(mean(panel.sobol(LIPSCHITZ_POINTS, seed=seed)))))

    gp, scaler = fit_gp(df, panel)
    picks, penalties = [], []

    def penalised(X):
        X = np.atleast_2d(X)
        out = score(X)
        for x_taken, radius, softness in penalties:
            out = out * _penalty(X, x_taken, radius, softness, panel)
        return out

    for k in range(size):
        x, _ = maximise(penalised, panel, seed=seed + k,
                        exclude=np.array(picks) if picks else None,
                        exclude_radius=MIN_SEPARATION)
        picks.append(x)
        mu, sigma = gp.predict(scaler.transform(np.atleast_2d(x)), return_std=True)
        radius = max(float(M - mu[0]), 0.0) / L
        # The same division turns the GP's uncertainty about the value into an
        # uncertainty about the radius, which is what blurs the boundary.
        penalties.append((x, radius, float(sigma[0]) / L))

    return np.array(picks)


def select_batch(df, panel=TWO_NUTRIENT, size=10, strategy="believer", seed=0):
    """Choose `size` wells before any of them is run.

    strategy="believer":  re-score after each pick against an invented reading.
    strategy="naive":     take the `size` best candidates in one scoring pass.
    strategy="penalised": damp the acquisition within a fitted radius of each
                          pick (`local_penalisation`).
    """
    if strategy == "penalised":
        return local_penalisation(df, panel, size, seed=seed)

    if strategy == "naive":
        score = acquisition(df, panel)
        # The same candidate set `maximise` scores, snapped to doses the lab
        # can prepare. Both strategies have to draw from the same pool, or the
        # comparison measures the pool instead of the strategy.
        X = panel.preparable(panel.sobol(CANDIDATES, seed=seed))
        return X[np.argsort(score(X))[::-1][:size]]

    if strategy != "believer":
        raise ValueError(f"unknown strategy {strategy!r}; expected one of "
                         f"'believer', 'naive', 'penalised'")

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
                          ("1 plate of 10, penalised", dict(batch_size=10, n_rounds=1,
                                                            strategy="penalised")),
                          ("1 plate of 10, naive", dict(batch_size=10, n_rounds=1,
                                                        strategy="naive"))):
        _, x = run_batch_optimization(start, **kwargs)
        coords = ", ".join(f"{c}={v:.2f}" for c, v in zip(TWO_NUTRIENT.columns, x))
        print(f"{label:>24}: {coords}")
