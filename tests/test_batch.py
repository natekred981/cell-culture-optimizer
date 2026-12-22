"""Tests for choosing a plate of experiments at once.

The thing worth guarding is that a batch does not collapse onto one point.
Expected Improvement scores a single next well, so the naive reading of it --
take the top `size` candidates -- returns `size` neighbours of the same
maximum. These tests pin the difference between that and the kriging believer.
"""

import numpy as np
import pytest

from src.batch import run_batch_optimization, select_batch
from src.evaluation import starting_data
from src.optimizer import SEARCH_BOUNDS, build_grid

(G_LO, G_HI), (Q_LO, Q_HI) = SEARCH_BOUNDS


def spread(points):
    points = np.asarray(points)
    return float(np.mean([np.hypot(*(a - b))
                          for i, a in enumerate(points) for b in points[i + 1:]]))


@pytest.fixture(scope="module")
def start():
    return starting_data(5, seed=0)


@pytest.fixture(scope="module")
def grid():
    return build_grid(n=60)


def test_a_batch_is_the_size_asked_for(start, grid):
    assert len(select_batch(start, grid, 7)) == 7


def test_every_well_sits_inside_the_assay_range(start, grid):
    plate = select_batch(start, grid, 10)
    assert (plate[:, 0] >= G_LO).all() and (plate[:, 0] <= G_HI).all()
    assert (plate[:, 1] >= Q_LO).all() and (plate[:, 1] <= Q_HI).all()


def test_a_plate_does_not_re_test_one_well(start, grid):
    """Ten wells on one point is ten wells spent learning what one would."""
    plate = select_batch(start, grid, 10)
    assert len({tuple(p) for p in plate}) == 10, "duplicate wells on the plate"
    assert spread(plate) > 5.0


def test_the_believer_spreads_a_plate_wider_than_the_naive_top_k(start, grid):
    """The whole reason the believer exists."""
    believer = select_batch(start, grid, 10, strategy="believer")
    naive = select_batch(start, grid, 10, strategy="naive")
    assert spread(believer) > 2 * spread(naive)


def test_a_batch_of_one_is_just_the_best_candidate(start, grid):
    """With size 1 there is nothing to de-duplicate, so both agree."""
    assert select_batch(start, grid, 1) == pytest.approx(
        select_batch(start, grid, 1, strategy="naive"))


def test_an_unknown_strategy_is_refused(start, grid):
    with pytest.raises(ValueError, match="unknown strategy"):
        select_batch(start, grid, 3, strategy="wishful")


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
            _, (g, q) = run_batch_optimization(s, batch_size=batch_size,
                                               n_rounds=n_rounds, seed=seed)
            folds.append(confirm(g, q))
        return float(np.mean(folds))

    assert mean_fold(1, 10) > mean_fold(10, 1)
