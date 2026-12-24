"""Maximising the acquisition function without enumerating the space.

The two-nutrient loop scored a 120 x 120 grid and took the argmax. That is
exact, cheap, and does not survive another dimension or two: the same
resolution over six nutrients is 120**6, about three trillion candidates.

The standard replacement, and what every Bayesian-optimization library does, is
a two-stage search. Scatter a low-discrepancy (Sobol) cloud over the box to find
the promising regions, then polish the best few with a gradient-free local
optimizer. The cloud finds the right basin; the polish finds the point.

Cost grows with the number of starts, not with the volume of the box, so the
same code runs in two dimensions and in sixty.
"""

import numpy as np
from scipy.optimize import minimize

CANDIDATES = 2048   # Sobol points scored per call
POLISH_FROM = 6     # how many of the best to refine locally


def maximise(objective, panel, n_candidates=CANDIDATES, n_polish=POLISH_FROM,
             seed=0, exclude=None, exclude_radius=0.0, feasible=None):
    """Find x in the panel's box maximising `objective`, a function of (n, d).

    `exclude` is a set of points to stay away from, in the panel's own units,
    used when laying out a plate so two wells don't land on each other.

    `feasible` is a predicate on prepared points returning a boolean mask, used
    for a constraint that is known exactly rather than modelled -- a cost
    ceiling. It is applied to doses as they would be *made*, since a
    formulation that only comes in under budget before snapping is one the lab
    cannot buy, and it is enforced during the polish as well as the scan: on a
    budget the best formulation usually sits against the ceiling, so a search
    that only filtered its starting cloud would walk straight through it.
    """
    X = panel.preparable(panel.sobol(n_candidates, seed=seed))
    if exclude is not None and len(exclude) and exclude_radius > 0:
        X = _drop_near(X, np.atleast_2d(exclude), panel, exclude_radius)
        if len(X) == 0:                       # everything was too close
            X = panel.sobol(n_candidates, seed=seed + 1)
    if feasible is not None:
        X = X[np.asarray(feasible(X), dtype=bool)]
        if len(X) == 0:
            raise ValueError("no candidate in the panel's box is feasible; "
                             "the constraint leaves nothing to search")

    scores = objective(X)
    best = np.argsort(scores)[::-1][:n_polish]

    bounds = [tuple(b) for b in panel.bounds]
    top_x, top_score = X[best[0]], scores[best[0]]

    taken = (np.atleast_2d(exclude)
             if exclude is not None and len(exclude) and exclude_radius > 0
             else None)

    def on_lattice(z):
        """Score a point as it would actually be prepared, not as proposed."""
        prepared = panel.preparable(z.reshape(1, -1))
        if feasible is not None and not bool(np.asarray(feasible(prepared))[0]):
            return np.inf      # minimised, so this is "never go here"
        if taken is not None and len(_drop_near(prepared, taken, panel,
                                                exclude_radius)) == 0:
            # The scan drops excluded candidates, but the polish starts near
            # them and will walk back onto one given the chance: two wells of
            # a plate on the same point, which is a well wasted. Honour the
            # exclusion here too, as the feasibility constraint already is.
            return np.inf
        return -float(objective(prepared)[0])

    for i in best:
        # Nelder-Mead: the GP's posterior is smooth but the acquisition built on
        # it is not reliably differentiable, and d is small enough that a
        # derivative-free method is the simpler correct choice.
        result = minimize(on_lattice, X[i], method="Nelder-Mead", bounds=bounds,
                          options={"xatol": 1e-3, "fatol": 1e-6, "maxiter": 200})
        if -result.fun > top_score:
            top_x, top_score = panel.preparable(result.x)[0], -result.fun

    return top_x, top_score


def _drop_near(X, taken, panel, radius):
    """Remove candidates within `radius` of an already-chosen point.

    Distance is measured in fractions of each nutrient's own range, so one
    radius is meaningful across nutrients dosed in mM and in ng/mL.
    """
    span = panel.bounds[:, 1] - panel.bounds[:, 0]
    d = np.linalg.norm((X[:, None, :] - taken[None, :, :]) / span, axis=2)
    return X[d.min(axis=1) > radius]
