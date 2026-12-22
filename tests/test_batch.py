"""Tests for choosing a plate of experiments at once.

The thing worth guarding is that a batch does not collapse onto one point.
Expected Improvement scores a single next well, so the naive reading of it --
take the top `size` candidates -- returns `size` neighbours of the same
maximum. These tests pin the difference between that and the kriging believer.
"""

import numpy as np
import pytest

from src.batch import run_batch_optimization, select_batch
from src.evaluation import spread, starting_data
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


def test_every_well_is_a_dose_the_lab_can_prepare(start):
    plate = select_batch(start, TWO_NUTRIENT, 6)
    assert plate == pytest.approx(TWO_NUTRIENT.preparable(plate))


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


def test_an_unknown_strategy_is_refused(start):
    with pytest.raises(ValueError, match="unknown strategy"):
        select_batch(start, TWO_NUTRIENT, 3, strategy="wishful")


def test_the_invented_readings_are_never_recorded(start):
    """The believer's lies exist only while the plate is laid out."""
    df, _ = run_batch_optimization(start, batch_size=10, n_rounds=1, seed=0)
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
