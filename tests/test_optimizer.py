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

from src.evaluation import confirm, starting_data
from src.generate_dataset import GLUCOSE_MM, GLUTAMINE_MM
from src.optimizer import SEARCH_BOUNDS, build_grid, run_optimization
from src.panel import TWO_NUTRIENT, Nutrient, Panel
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


def data_derived_panel(start):
    """The bug finding 2 is about: bounds read off the wells already run."""
    return Panel("data-derived", tuple(
        Nutrient(n.name, float(start[n.name].min()), float(start[n.name].max()),
                 n.label, n.step)
        for n in TWO_NUTRIENT.nutrients))


def test_a_data_derived_box_can_exclude_the_optimum():
    """Seed 8 draws five wells that all sit above the optimum in glutamine.

    Pure geometry, no model: if the box comes from the sample, the answer can
    be outside it before a single experiment is chosen. Asserted on the
    geometry rather than on how much the mistake costs, because the cost
    depends on the rest of the pipeline and has already changed once.
    """
    start = starting_data(5, seed=8)
    assert start.glutamine_mM.min() > PEAK_Q, "seed 8 no longer sets up the bug"

    bad = data_derived_panel(start)
    assert not (bad.bounds[1, 0] <= PEAK_Q <= bad.bounds[1, 1]), \
        "the data-derived box should miss the optimum here"
    assert TWO_NUTRIENT.bounds[1, 0] <= PEAK_Q <= TWO_NUTRIENT.bounds[1, 1]

    # Searching the cramped box pins the recommendation to its wall.
    _, x = run_optimization(start, seed=8, panel=bad, verbose=False)
    assert x[1] == pytest.approx(bad.bounds[1, 0]), "expected to press the wall"


def test_a_lopsided_screen_still_produces_a_good_formulation():
    """The same screen, searched over the assay's own range, recovers."""
    start = starting_data(5, seed=8)
    _, x = run_optimization(start, seed=8, verbose=False)
    assert confirm(x, TWO_NUTRIENT) > 12.0


def test_a_finished_run_is_only_rarely_pinned_to_a_wall():
    """After spending its budget, a recommendation on the boundary is a smell.

    It says the box cut the surface off rather than the surface peaking there.
    This is asserted on finished runs only: recommending from the 5 starting
    wells alone lands on a wall quite legitimately, because a GP with five
    points and no budget has nothing better to go on.

    It used to assert "never", seed by seed, and that stopped being true when
    the GP's noise term was bounded below by the assay's own noise
    (`model.noise_floor`). Five wells cannot identify the noise, so the bound
    changes which optimum of the marginal likelihood the restarts find; on two
    seeds of fifteen it finds one whose glucose length scale is twice as long,
    and a surface that smooth peaks at the edge of the box. That bound is kept
    because it transforms the six-nutrient panel -- the worst run over sixteen
    seeds goes from 3.06 to 7.63 fold change at an unchanged mean -- so this
    test now pins what survives: wall-pinning stays rare, and never happens in
    more than one nutrient at once, which would be a corner and a different
    illness. Finding 2's own guard does not rest on this test; it is
    `test_the_box_from_a_lopsided_screen_excludes_the_answer`, on geometry.
    """
    pinned = []
    for seed in range(15):
        start = starting_data(5, seed=seed)
        _, (g, q) = run_optimization(start, seed=seed, verbose=False)
        walls = ((not G_LO + 0.5 < g < G_HI - 0.5)
                 + (not Q_LO + 0.1 < q < Q_HI - 0.1))
        assert walls < 2, f"seed {seed} recommended a corner: ({g}, {q})"
        if walls:
            pinned.append(seed)

    assert len(pinned) <= 2, f"wall-pinning is no longer rare: seeds {pinned}"
