"""Tests for choosing a plate of experiments at once.

The thing worth guarding is that a batch does not collapse onto one point.
Expected Improvement scores a single next well, so the naive reading of it --
take the top `size` candidates -- returns `size` neighbours of the same
maximum. These tests pin the difference between that and the kriging believer.
"""

import numpy as np
import pytest

from src.batch import (lipschitz_constant, run_batch_optimization,
                       select_batch)
from src.evaluation import spread, starting_data
from src.optimizer import run_optimization
from src.panel import SIX_NUTRIENT, TWO_NUTRIENT


@pytest.fixture(scope="module")
def start():
    return starting_data(5, seed=0)


def test_a_batch_is_the_size_asked_for(start):
    assert len(select_batch(start, TWO_NUTRIENT, 7)) == 7


@pytest.mark.parametrize("panel", [TWO_NUTRIENT, SIX_NUTRIENT])
def test_every_well_sits_inside_the_assay_range(panel):
    plate = select_batch(starting_data(8, seed=0, panel=panel), panel, 6)
    assert (plate >= panel.bounds[:, 0]).all()
    assert (plate <= panel.bounds[:, 1]).all()


@pytest.mark.parametrize("strategy", ["believer", "naive", "penalised"])
def test_every_well_is_a_dose_the_lab_can_prepare(start, strategy):
    """Every strategy, not just the default.

    The naive branch used to return raw Sobol points while the believer went
    through `maximise`, which snaps. That made every believer-vs-naive number
    in the README a comparison between two different candidate pools.
    """
    plate = select_batch(start, TWO_NUTRIENT, 6, strategy=strategy)
    assert plate == pytest.approx(TWO_NUTRIENT.preparable(plate))


def test_the_fitted_radius_is_a_length_not_a_setting():
    """`lipschitz_constant` has to return the slope it is given.

    The whole argument for local penalisation is that its radius comes from
    the surface rather than from a constant somebody chose, so the estimator
    is worth pinning on a function whose slope is known. A plane rising by
    `rise` across the full range of each of d nutrients has gradient norm
    rise * sqrt(d) in the fraction-of-range units the penalty works in.
    """
    rise = 3.0

    def plane(X):
        span = TWO_NUTRIENT.bounds[:, 1] - TWO_NUTRIENT.bounds[:, 0]
        unit = (np.atleast_2d(X) - TWO_NUTRIENT.bounds[:, 0]) / span
        return rise * unit.sum(axis=1)

    L = lipschitz_constant(plane, TWO_NUTRIENT, seed=0)
    assert L == pytest.approx(rise * np.sqrt(TWO_NUTRIENT.dim), rel=1e-3)


def test_a_flat_surface_does_not_give_an_infinite_radius():
    """r = (M - mu) / L divides by the slope, so L = 0 would blow it up.

    A GP fitted to wells that all read the same is flat, which is a thing that
    happens on the first plate of a screen, not a pathological input.
    """
    assert lipschitz_constant(lambda X: np.zeros(len(np.atleast_2d(X))),
                              TWO_NUTRIENT, seed=0) > 0


def test_penalisation_spreads_a_plate_by_panel_not_by_strategy():
    """The claim finding 6 tests, as geometry rather than as a score.

    The believer's spreading comes from the kernel length scale and is wide on
    both panels. A radius read off the fitted surface should instead track how
    far the live region extends: wider than naive top-k where the box is
    mostly live, and tighter than the believer where it is mostly dead. Only
    the ordering is asserted; the gaps are the evaluation harness's business.
    """
    two = starting_data(5, seed=0, panel=TWO_NUTRIENT)
    six = starting_data(30, seed=0, panel=SIX_NUTRIENT)

    def spreads(df, panel, size):
        return {s: spread(select_batch(df, panel, size, strategy=s), panel)
                for s in ("believer", "naive", "penalised")}

    in_two = spreads(two, TWO_NUTRIENT, 10)
    in_six = spreads(six, SIX_NUTRIENT, 30)

    # Both spreading strategies beat naive top-k on the live two-nutrient box.
    # They are no longer ordered against *each other* there: once the GP's
    # noise term was bounded below by the assay's own (see model.noise_floor),
    # penalisation and the believer came within 1% of one another on this seed
    # and swapped places from seed to seed. The claim this test exists for is
    # about the radius tracking the live region, which is the six-nutrient
    # assertion below; the two-nutrient ordering was never part of it.
    assert in_two["naive"] < in_two["penalised"]
    assert in_two["naive"] < in_two["believer"]
    assert in_six["penalised"] < in_six["naive"] < in_six["believer"]


def test_a_plate_does_not_re_test_one_well(start):
    """Ten wells on one point is ten wells spent learning what one would."""
    plate = select_batch(start, TWO_NUTRIENT, 10)
    assert len({tuple(p) for p in plate}) == 10, "duplicate wells on the plate"
    assert spread(plate, TWO_NUTRIENT) > 0.1


def test_the_believer_spreads_a_plate_wider_than_the_naive_top_k(start):
    """The whole reason the believer exists.

    The factor is 1.5 rather than something larger because the candidates come
    from a Sobol cloud: naive top-k collapses onto a band rather than onto a
    single point, as it would when scoring a dense lattice.
    """
    believer = select_batch(start, TWO_NUTRIENT, 10, strategy="believer")
    naive = select_batch(start, TWO_NUTRIENT, 10, strategy="naive")
    assert spread(believer, TWO_NUTRIENT) > 1.5 * spread(naive, TWO_NUTRIENT)


@pytest.mark.parametrize("panel,n_start,n_exp", [(TWO_NUTRIENT, 5, 6),
                                                 (SIX_NUTRIENT, 30, 4)])
def test_one_well_at_a_time_is_the_sequential_loop(panel, n_start, n_exp):
    """batch_size=1 has to BE the sequential loop, not merely resemble it.

    It is the baseline every other layout in the batching comparison is read
    against, so if it drifts, the whole table measures the drift as well as
    the batching. The two paths once seeded the acquisition search differently
    (seed + 100 * round against seed + iteration); they agreed in two
    nutrients and diverged in six, where one seed scored 6.26 against 11.31.
    """
    start = starting_data(n_start, seed=1, panel=panel)
    seq_df, seq_x = run_optimization(start, n_iterations=n_exp, seed=1,
                                     panel=panel, verbose=False)
    bat_df, bat_x = run_batch_optimization(start, batch_size=1, n_rounds=n_exp,
                                           seed=1, panel=panel)

    assert seq_df[list(panel.columns)].values == pytest.approx(
        bat_df[list(panel.columns)].values), "chose different wells"
    assert seq_x == pytest.approx(bat_x), "different recommendation"


def test_an_unknown_strategy_is_refused(start):
    with pytest.raises(ValueError, match="unknown strategy"):
        select_batch(start, TWO_NUTRIENT, 3, strategy="wishful")


@pytest.mark.parametrize("strategy", ["believer", "penalised"])
def test_the_invented_readings_are_never_recorded(start, strategy):
    """The believer's lies exist only while the plate is laid out.

    Local penalisation should not be inventing readings at all -- it damps the
    acquisition instead -- so this is the test that says so.
    """
    df, _ = run_batch_optimization(start, batch_size=10, n_rounds=1, seed=0,
                                   strategy=strategy)
    assert len(df) == len(start) + 10
    assert not df.well_id.str.startswith("P").any(), "a pending well was kept"


def test_the_budget_is_the_same_however_it_is_laid_out(start):
    for batch_size, n_rounds in ((1, 10), (2, 5), (5, 2), (10, 1)):
        df, _ = run_batch_optimization(start, batch_size=batch_size,
                                       n_rounds=n_rounds, seed=0)
        assert len(df) == len(start) + 10


def test_more_feedback_is_never_worse_on_average(start):
    """Sequential should beat a single committed plate; it sees results first.

    One seed is noisy, so this asserts the ordering over several and leaves the
    size of the gap to the evaluation harness.
    """
    from src.evaluation import confirm

    def mean_fold(batch_size, n_rounds):
        folds = []
        for seed in range(4):
            s = starting_data(5, seed=seed)
            _, x = run_batch_optimization(s, batch_size=batch_size,
                                          n_rounds=n_rounds, seed=seed)
            folds.append(confirm(x, TWO_NUTRIENT))
        return float(np.mean(folds))

    assert mean_fold(1, 10) > mean_fold(10, 1)
