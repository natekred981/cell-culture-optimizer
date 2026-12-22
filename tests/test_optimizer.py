"""Tests for the search space the optimizer is allowed to explore.

These exist because of a bug that no error message and no plot revealed: the
candidate box used to be read off the wells observed so far, so a small or
lopsided starting sample could collapse it around the data and shut the optimum
out of the search entirely. The optimizer then recommended the nearest wall,
which looked like a tuning problem and was not one.

The optimum is located by scanning the response surface, never hardcoded, so
these tests keep working if the biology is retuned.
"""

import numpy as np
import pytest

from src.evaluation import starting_data
from src.generate_dataset import GLUCOSE_MM, GLUTAMINE_MM
from src.optimizer import SEARCH_BOUNDS, build_grid, run_optimization
from src.panel import TWO_NUTRIENT
from src.simulation import simulation_formula

(G_LO, G_HI), (Q_LO, Q_HI) = SEARCH_BOUNDS


def true_optimum(n=400):
    """Scan the noiseless surface over the assay range for its best point."""
    g = np.linspace(G_LO, G_HI, n)
    q = np.linspace(Q_LO, Q_HI, n)
    G, Q = np.meshgrid(g, q)
    Z = np.vectorize(simulation_formula)(G, Q)
    i = np.unravel_index(Z.argmax(), Z.shape)
    return float(G[i]), float(Q[i])


PEAK_G, PEAK_Q = true_optimum()


def test_grid_covers_the_whole_assay_range():
    grid = build_grid(n=50)
    assert len(grid) == 50 * 50
    assert grid.min(axis=0) == pytest.approx([G_LO, Q_LO])
    assert grid.max(axis=0) == pytest.approx([G_HI, Q_HI])


def test_bounds_come_from_the_experimental_design():
    """The box is what the assay can prepare, not what has been measured."""
    assert SEARCH_BOUNDS == ((min(GLUCOSE_MM), max(GLUCOSE_MM)),
                             (min(GLUTAMINE_MM), max(GLUTAMINE_MM)))


def test_the_search_box_contains_the_answer():
    """If the design doesn't bracket the optimum, no optimizer can find it."""
    assert G_LO < PEAK_G < G_HI
    assert Q_LO < PEAK_Q < Q_HI


def test_the_bounds_are_the_panel_the_lab_prepares():
    assert SEARCH_BOUNDS == tuple(tuple(b) for b in TWO_NUTRIENT.bounds)


@pytest.mark.parametrize("seed", range(15))
def test_the_box_does_not_shrink_with_the_starting_data(seed):
    """Every 5-well subset searches the same space, however lopsided it is."""
    start = starting_data(5, seed=seed)
    grid = build_grid()
    assert grid.min(axis=0) == pytest.approx([G_LO, Q_LO])
    assert grid.max(axis=0) == pytest.approx([G_HI, Q_HI])
    # The subset itself may cover far less ground than the box it searches.
    assert start.glutamine_mM.min() >= Q_LO
    assert start.glucose_mM.max() <= G_HI


def test_a_lopsided_starting_sample_still_reaches_the_optimum():
    """Seed 8 draws five wells that all sit above the optimum in glutamine.

    Under the old data-derived box this run searched glutamine 4.5-7.5 mM, could
    not reach the optimum at any iteration, and recommended the boundary 16 mM
    away. It is the regression case for the whole module.
    """
    start = starting_data(5, seed=8)
    assert start.glutamine_mM.min() > PEAK_Q, "seed 8 no longer sets up the bug"

    _, (g, q) = run_optimization(start, seed=8, verbose=False)
    assert np.hypot(g - PEAK_G, q - PEAK_Q) < 5.0


@pytest.mark.parametrize("seed", range(15))
def test_a_finished_run_is_never_pinned_to_a_wall(seed):
    """After spending its budget, a recommendation on the boundary is a smell.

    It says the box cut the surface off rather than the surface peaking there.
    This is asserted on finished runs only: recommending from the 5 starting
    wells alone lands on a wall quite legitimately, because a GP with five
    points and no budget has nothing better to go on.
    """
    start = starting_data(5, seed=seed)
    _, (g, q) = run_optimization(start, seed=seed, verbose=False)
    assert G_LO + 0.5 < g < G_HI - 0.5
    assert Q_LO + 0.1 < q < Q_HI - 0.1
