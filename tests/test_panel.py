"""Tests for the panel: what the lab can dose, and how a screen is laid out.

The panel is the one place that knows the nutrients, so a mistake here is
invisible everywhere else -- a column in the wrong order would silently feed
glucose values into the glutamine argument and still produce plausible numbers.
"""

import numpy as np
import pytest

from src.panel import SIX_NUTRIENT, TWO_NUTRIENT, Nutrient, Panel
from src.simulation import simulation_formula

PANELS = [TWO_NUTRIENT, SIX_NUTRIENT]


@pytest.mark.parametrize("panel", PANELS)
def test_columns_are_the_arguments_the_surface_takes(panel):
    """A panel maps onto simulation_formula by keyword, so the names must match."""
    x = panel.bounds.mean(axis=1)
    kwargs = dict(zip(panel.columns, x))
    assert simulation_formula(**kwargs) > 0


@pytest.mark.parametrize("panel", PANELS)
def test_bounds_are_ordered_and_match_the_columns(panel):
    assert panel.bounds.shape == (panel.dim, 2)
    assert (panel.bounds[:, 0] < panel.bounds[:, 1]).all()
    assert len(panel.columns) == len(panel.labels) == panel.dim


def test_the_six_nutrient_panel_extends_the_two():
    """The two-nutrient problem has to stay a slice through the six."""
    assert SIX_NUTRIENT.columns[:2] == TWO_NUTRIENT.columns
    assert SIX_NUTRIENT.bounds[:2] == pytest.approx(TWO_NUTRIENT.bounds)


@pytest.mark.parametrize("panel", PANELS)
def test_candidates_stay_inside_the_box(panel):
    for X in (panel.space_filling(32, seed=1), panel.sobol(64, seed=1)):
        assert (X >= panel.bounds[:, 0]).all()
        assert (X <= panel.bounds[:, 1]).all()


@pytest.mark.parametrize("panel", PANELS)
def test_preparable_doses_land_on_the_lattice_and_stay_in_range(panel):
    rng = np.random.default_rng(0)
    X = rng.uniform(panel.bounds[:, 0], panel.bounds[:, 1], size=(200, panel.dim))
    snapped = panel.preparable(X)

    offsets = (snapped - panel.bounds[:, 0]) / panel.steps
    assert offsets == pytest.approx(np.round(offsets))
    assert (snapped >= panel.bounds[:, 0]).all()
    assert (snapped <= panel.bounds[:, 1]).all()
    # Snapping moves a dose by less than one step, so it cannot relocate it.
    assert (np.abs(snapped - X) <= panel.steps / 2 + 1e-9).all()


@pytest.mark.parametrize("panel", PANELS)
def test_preparable_is_idempotent(panel):
    X = panel.sobol(32, seed=2)
    once = panel.preparable(X)
    assert panel.preparable(once) == pytest.approx(once)


def test_a_space_filling_screen_covers_every_nutrient():
    """A Latin hypercube puts one sample in each stratum of each nutrient.

    A full factorial is out of reach here -- five levels of six nutrients is
    15,625 wells -- so the starting design has to cover rather than enumerate.
    """
    n = 40
    X = SIX_NUTRIENT.space_filling(n, seed=0)
    assert X.shape == (n, 6)
    lo, hi = SIX_NUTRIENT.bounds[:, 0], SIX_NUTRIENT.bounds[:, 1]
    unit = (X - lo) / (hi - lo)
    for j in range(SIX_NUTRIENT.dim):
        strata = np.floor(unit[:, j] * n).astype(int)
        assert len(set(strata)) == n, "a nutrient was not evenly stratified"


def test_a_screen_is_reproducible_and_readable():
    df = SIX_NUTRIENT.starting_data(12, seed=3)
    again = SIX_NUTRIENT.starting_data(12, seed=3)
    assert df.equals(again)
    assert list(df.columns[1:1 + SIX_NUTRIENT.dim]) == SIX_NUTRIENT.columns
    assert (df.final_cells >= 0).all()
    assert df.fold_change.values == pytest.approx(
        (df.final_cells / df.initial_cells).values)


def test_recording_a_well_appends_one_row():
    panel, rng = TWO_NUTRIENT, np.random.default_rng(0)
    df = panel.starting_data(5, seed=0)
    before = len(df)
    fold = panel.record(df, np.array([20.0, 4.0]), rng)
    assert len(df) == before + 1
    assert df.iloc[-1].fold_change == pytest.approx(fold)
    assert df.iloc[-1].glucose_mM == 20.0


def test_a_panel_can_be_built_for_any_nutrient_count():
    """Nothing in Panel assumes two or six."""
    one = Panel("1 nutrient", (Nutrient("glucose_mM", 2.0, 35.0, "glucose", 0.25),))
    assert one.dim == 1
    assert one.sobol(8, seed=0).shape == (8, 1)
    assert one.preparable(np.array([[7.1]]))[0, 0] == pytest.approx(7.0)
