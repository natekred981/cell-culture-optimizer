"""Tests for the price side of a panel, and for searching on value.

Cost is the one part of the objective that is known exactly before any well is
run. These tests exist to keep it that way: arithmetic that is pinned against
hand calculation, and a degeneracy check that says the cost-aware search
differs from the plain one only because of price and not because it is a
different search.
"""

import numpy as np
import pytest

from src.evaluation import starting_data
from src.optimizer import (cost_adjusted_acquisition, growth_per_dollar,
                           recommend, recommend_value, run_cost_optimization)
from src.panel import BASAL_COST, SIX_NUTRIENT, TWO_NUTRIENT, Nutrient, Panel


def test_a_medium_costs_its_basal_plus_what_went_into_it():
    """Pinned against arithmetic done by hand, not against the implementation."""
    panel = Panel("priced", (
        Nutrient("glucose_mM", 0.0, 10.0, "glucose", 0.5, price=0.5),
        Nutrient("glutamine_mM", 0.0, 10.0, "glutamine", 0.5, price=2.0),
    ))
    # 4 * 0.5 + 3 * 2.0 = 8.0, on top of the basal medium.
    assert panel.cost(np.array([[4.0, 3.0]]))[0] == pytest.approx(BASAL_COST + 8.0)
    assert panel.cost(np.zeros((1, 2)))[0] == pytest.approx(BASAL_COST)


@pytest.mark.parametrize("panel", [TWO_NUTRIENT, SIX_NUTRIENT])
def test_no_formulation_is_cheaper_than_the_basal_medium(panel):
    """The floor growth has to earn back. Negative prices would break the
    value metric silently by making a dose profitable to add."""
    X = panel.sobol(256, seed=0)
    assert (panel.cost(X) >= BASAL_COST).all()
    assert (panel.prices >= 0).all()


def test_a_well_that_did_not_grow_is_worth_nothing_per_dollar():
    """The regression that made this metric what it is.

    `fold / cost` counts the cells that were seeded as output, so an empty
    medium nothing grew in scored one over the basal price and the search
    recommended it: a $5.01 litre at fold change 1.026. What is bought is the
    increase, so a fold change of exactly 1 has to be worth exactly zero.
    """
    import pandas as pd

    df = pd.DataFrame({"glucose_mM": [10.0, 10.0], "glutamine_mM": [2.0, 2.0],
                       "fold_change": [1.0, 2.0]})
    value = growth_per_dollar(df, TWO_NUTRIENT)
    assert value[0] == pytest.approx(0.0)
    assert value[1] > 0


def test_a_free_panel_makes_the_cost_aware_search_the_plain_one():
    """The degeneracy check: price is the only thing that differs.

    With every price zero the cost is a constant, so maximising growth per
    dollar is maximising growth, and the two recommendations have to agree
    exactly. If they ever drift apart here, the cost-aware path has grown a
    second difference -- a different margin, a different search -- and any
    comparison between them would be measuring that instead of price.
    """
    free = Panel("free", tuple(
        Nutrient(n.name, n.low, n.high, n.label, n.step, price=0.0)
        for n in TWO_NUTRIENT.nutrients))
    df = starting_data(6, seed=0, panel=TWO_NUTRIENT)

    assert recommend(df, free, seed=3) == pytest.approx(
        recommend_value(df, free, seed=3))


@pytest.mark.parametrize("panel,n_start", [(TWO_NUTRIENT, 5), (SIX_NUTRIENT, 20)])
def test_the_cost_aware_score_is_a_real_expected_improvement(panel, n_start):
    """EI is an expectation of a non-negative quantity, whatever it scores.

    Dividing the posterior by a price and the margin by the same price is
    exact rather than approximate, so nothing here may go negative or NaN --
    including at the cheap corner, where dividing by a small cost inflates
    both the mean and the standard deviation.
    """
    df = starting_data(n_start, seed=0, panel=panel)
    scores = cost_adjusted_acquisition(df, panel)(panel.sobol(512, seed=1))
    assert np.isfinite(scores).all()
    assert (scores >= 0).all()


def test_the_cost_aware_loop_spends_its_budget_on_real_wells():
    """It must run as many wells as it was given and recommend inside the box."""
    panel = SIX_NUTRIENT
    start = starting_data(20, seed=0, panel=panel)
    df, x = run_cost_optimization(start, n_iterations=4, seed=0, panel=panel,
                                  verbose=False)
    assert len(df) == len(start) + 4
    assert (x >= panel.bounds[:, 0]).all() and (x <= panel.bounds[:, 1]).all()


def test_a_budget_nothing_can_exceed_is_the_unconstrained_search():
    """The degeneracy check for the cost ceiling.

    Above the dearest formulation in the box the constraint rules nothing
    out, so the budgeted loop has to BE the plain loop -- same wells, same
    recommendation. Without this, a frontier of budgets could be measuring a
    second difference between the two paths rather than the price of a
    cheaper medium, which is the mistake `test_one_well_at_a_time_is_the_
    sequential_loop` exists to catch in the batch path.
    """
    from src.optimizer import run_budgeted_optimization, run_optimization

    panel, n_exp = SIX_NUTRIENT, 4
    start = starting_data(20, seed=2, panel=panel)
    roomy = float(panel.cost(panel.bounds[:, 1].reshape(1, -1))[0]) + 1.0

    plain_df, plain_x = run_optimization(start, n_iterations=n_exp, seed=2,
                                         panel=panel, verbose=False)
    cap_df, cap_x = run_budgeted_optimization(start, n_iterations=n_exp, seed=2,
                                              panel=panel, budget=roomy,
                                              verbose=False)

    assert plain_df[panel.columns].values == pytest.approx(
        cap_df[panel.columns].values), "chose different wells"
    assert plain_x == pytest.approx(cap_x), "different recommendation"


@pytest.mark.parametrize("budget", [12.0, 25.0, 45.0])
def test_nothing_a_budgeted_run_touches_costs_more_than_the_budget(budget):
    """Every well AND the recommendation, since recommending something
    unaffordable is the easy way to flatter a constrained search."""
    from src.optimizer import run_budgeted_optimization

    panel = SIX_NUTRIENT
    start = starting_data(20, seed=0, panel=panel)
    df, x = run_budgeted_optimization(start, n_iterations=5, seed=0,
                                      panel=panel, budget=budget, verbose=False)

    chosen = df.iloc[len(start):][panel.columns].values
    assert (panel.cost(chosen) <= budget).all(), "ran a well it could not afford"
    assert panel.cost(x.reshape(1, -1))[0] <= budget, "recommended the unaffordable"


def test_a_budget_below_the_basal_medium_is_refused_not_silently_emptied():
    """No formulation is cheaper than the basal medium, so this is infeasible.
    Failing loudly beats returning the cheapest corner as if it qualified."""
    from src.optimizer import run_budgeted_optimization

    with pytest.raises(ValueError, match="feasible"):
        run_budgeted_optimization(starting_data(10, seed=0, panel=TWO_NUTRIENT),
                                  n_iterations=1, seed=0, panel=TWO_NUTRIENT,
                                  budget=BASAL_COST - 1.0, verbose=False)
