"""What the lab can put in a well: the nutrients, their units, and their ranges.

Everything downstream -- the model, the acquisition search, the batch selector,
the evaluation -- works from a Panel rather than from hardcoded column names, so
the same code runs the original two-nutrient problem and the six-nutrient one.

A panel's bounds are the concentrations the assay can prepare. They are fixed
before any well is run and never read off the data; see finding 2 in the README
for what happens otherwise.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import qmc

from src.simulation import simulation_formula

INITIAL_CELLS = 1000
NOISE_CV = 0.05

# What a litre of medium costs before any of the panel's nutrients go in:
# basal salts, buffer, amino acids, vitamins. Nothing the search can touch, so
# it sets the floor that growth has to earn back.
BASAL_COST = 5.0

# Prices are order-of-magnitude stand-ins, the way the response surface is.
# They are set so the *shape* matches what the cultivated-meat literature
# agrees on and argues about least: recombinant proteins dominate the bill and
# the sugars and salts are rounding errors. At the top of the six-nutrient box
# transferrin is ~$60 of a ~$107 litre, FGF2 ~$30, insulin ~$12, and glucose,
# glutamine and selenium together under five cents.
#
# Treat conclusions that depend on the third significant figure of any of
# these as conclusions about this table, not about media.


@dataclass(frozen=True)
class Nutrient:
    """One component the lab can dose. `name` is both the column and the
    keyword `simulation_formula` takes, so a panel maps straight onto it.

    `step` is the finest increment the assay can actually prepare. It is a
    property of pipettes and stock concentrations, not of the search, but it
    bounds the search too: there is no point proposing a dose nobody can make.

    `price` is what one unit of this nutrient costs in one litre of medium, in
    the nutrient's own units -- dollars per mM for a sugar, dollars per ug/mL
    for a protein. It is known before any well is run, which is the whole
    point: cost is arithmetic, not biology, and nothing has to learn it.
    """
    name: str
    low: float
    high: float
    label: str  # for plots and tables
    step: float
    price: float = 0.0


@dataclass(frozen=True)
class Panel:
    name: str
    nutrients: tuple

    @property
    def columns(self):
        return [n.name for n in self.nutrients]

    @property
    def labels(self):
        return [n.label for n in self.nutrients]

    @property
    def bounds(self):
        """(d, 2) array of low/high pairs, in column order."""
        return np.array([[n.low, n.high] for n in self.nutrients], dtype=float)

    @property
    def dim(self):
        return len(self.nutrients)

    @property
    def steps(self):
        return np.array([n.step for n in self.nutrients], dtype=float)

    @property
    def prices(self):
        return np.array([n.price for n in self.nutrients], dtype=float)

    def cost(self, X, basal=None):
        """Dollars to make one litre of each formulation in X.

        Exact, known before anything is run, and the reason the cost-aware
        search does not need a second model: only the biology is uncertain.
        `basal` is everything the formulation does not vary -- salts, buffer,
        amino acids, the plastic -- which sets a floor nobody can optimise
        away and so decides how much growth is worth paying for.
        """
        basal = BASAL_COST if basal is None else basal
        return basal + np.atleast_2d(X) @ self.prices

    def affordable(self, X, budget):
        """Which formulations in X can be made for `budget` dollars a litre.

        Exact, not estimated. This is what separates a cost ceiling from the
        constrained Bayesian optimization in the textbooks: there the
        constraint is unknown and gets a surrogate of its own, with all the
        feasibility-probability machinery that implies. Here the price list is
        on the bench, so the feasible set can simply be the search space.
        """
        return self.cost(X) <= budget

    def clip(self, X):
        lo, hi = self.bounds[:, 0], self.bounds[:, 1]
        return np.clip(np.atleast_2d(X), lo, hi)

    def preparable(self, X):
        """Snap doses to what the lab can actually pipette.

        Every candidate passes through here, so the search only ever proposes
        formulations that could be made. It also keeps the acquisition search
        off the infinitely fine distinctions between neighbouring points, which
        a GP fitted to a handful of noisy wells cannot support.
        """
        lo, hi = self.bounds[:, 0], self.bounds[:, 1]
        snapped = lo + np.round((np.atleast_2d(X) - lo) / self.steps) * self.steps
        return np.clip(snapped, lo, hi)

    def space_filling(self, n_wells, seed=0):
        """A Latin hypercube over the box: the standard way to start a screen.

        A full factorial is only possible in low dimensions -- five levels of
        six nutrients is 15,625 wells -- so the starting design has to cover
        the space rather than enumerate it.
        """
        sampler = qmc.LatinHypercube(d=self.dim, seed=seed)
        unit = sampler.random(n=n_wells)
        return qmc.scale(unit, self.bounds[:, 0], self.bounds[:, 1])

    def sobol(self, n_points, seed=0):
        """Low-discrepancy candidates for the acquisition search to score."""
        sampler = qmc.Sobol(d=self.dim, scramble=True, seed=seed)
        unit = sampler.random(n=n_points)
        return qmc.scale(unit, self.bounds[:, 0], self.bounds[:, 1])

    def measure(self, x, rng, initial_cells=INITIAL_CELLS, cv=NOISE_CV):
        """Run one well and read it out. The only door to the biology."""
        kwargs = dict(zip(self.columns, np.atleast_1d(x)))
        expected = simulation_formula(initial_cells=initial_cells, **kwargs)
        observed = rng.normal(expected, expected * cv)
        return max(0, round(float(observed)))

    def frame(self, X, rng, initial_cells=INITIAL_CELLS, cv=NOISE_CV):
        """Run a set of wells and return them as a dataframe."""
        X = np.atleast_2d(X)
        rows = []
        for i, x in enumerate(X, start=1):
            final = self.measure(x, rng, initial_cells, cv)
            rows.append({"well_id": f"W{i:03d}", **dict(zip(self.columns, x)),
                         "initial_cells": initial_cells, "final_cells": final,
                         "fold_change": final / initial_cells})
        return pd.DataFrame(rows)

    def record(self, df, x, rng, initial_cells=INITIAL_CELLS, cv=NOISE_CV):
        """Append one freshly run well to df in place; returns its fold change."""
        final = self.measure(x, rng, initial_cells, cv)
        df.loc[len(df)] = {"well_id": f"W{len(df) + 1:03d}",
                           **dict(zip(self.columns, np.atleast_1d(x))),
                           "initial_cells": initial_cells, "final_cells": final,
                           "fold_change": final / initial_cells}
        return final / initial_cells

    def starting_data(self, n_wells, seed=0):
        """A space-filling screen, run and read out, ready to model."""
        rng = np.random.default_rng(seed)
        return self.frame(self.space_filling(n_wells, seed=seed), rng)


# The original problem. Bounds are the levels the committed 5 x 4 design uses,
# so results from data/experiments.csv and from this panel are comparable.
TWO_NUTRIENT = Panel("2 nutrients", (
    Nutrient("glucose_mM", 2.0, 35.0, "glucose (mM)", 0.25, price=0.0001),
    Nutrient("glutamine_mM", 0.5, 7.5, "glutamine (mM)", 0.05, price=0.004),
))

# A serum-free formulation: the two carbon/nitrogen sources plus the ITS
# supplement (insulin, transferrin, selenium) and the myoblast mitogen FGF2.
# Every range brackets its optimum with plenty of room either side.
SIX_NUTRIENT = Panel("6 nutrients", TWO_NUTRIENT.nutrients + (
    Nutrient("insulin_ug_mL", 0.0, 40.0, "insulin (ug/mL)", 0.25, price=0.30),
    Nutrient("transferrin_ug_mL", 0.0, 30.0, "transferrin (ug/mL)", 0.25, price=2.00),
    Nutrient("selenium_nM", 0.0, 150.0, "selenium (nM)", 1.0, price=1e-7),
    Nutrient("fgf2_ng_mL", 0.0, 60.0, "FGF2 (ng/mL)", 0.5, price=0.50),
))

PANELS = {p.name: p for p in (TWO_NUTRIENT, SIX_NUTRIENT)}
