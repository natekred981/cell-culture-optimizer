"""Tests for the response surface and the noisy lab interface on top of it.

The peak locations are found by scanning, never hardcoded, so these tests keep
working if the biology is retuned and they do not restate the answer the
optimizer is supposed to search for.
"""

import csv

import numpy as np
import pytest

from src import generate_dataset as gd
from src.simulation import glucose_effect, glutamine_effect, simulation_formula


def scan(effect, lo, hi, n=20_001):
    """Sample an effect curve finely; returns the inputs and their values."""
    xs = np.linspace(lo, hi, n)
    return xs, np.array([effect(x) for x in xs])


def argpeak(effect, lo, hi):
    xs, ys = scan(effect, lo, hi)
    return xs[ys.argmax()]


GLUCOSE_ZERO = 80.0
GLUTAMINE_ZERO = 8.0
GLUCOSE_PEAK = argpeak(glucose_effect, 0, GLUCOSE_ZERO)
GLUTAMINE_PEAK = argpeak(glutamine_effect, 0, GLUTAMINE_ZERO)


@pytest.mark.parametrize(
    "effect, zero",
    [(glucose_effect, GLUCOSE_ZERO), (glutamine_effect, GLUTAMINE_ZERO)],
)
def test_no_growth_outside_the_viable_range(effect, zero):
    assert effect(0) == 0
    assert effect(-5) == 0
    assert effect(zero) == 0
    assert effect(zero * 2) == 0  # stays dead, never turns negative-and-back


@pytest.mark.parametrize(
    "effect, peak, zero",
    [
        (glucose_effect, GLUCOSE_PEAK, GLUCOSE_ZERO),
        (glutamine_effect, GLUTAMINE_PEAK, GLUTAMINE_ZERO),
    ],
)
def test_curve_rises_to_one_then_falls(effect, peak, zero):
    assert effect(peak) == pytest.approx(1.0, abs=1e-6)
    xs, ys = scan(effect, 0, zero)
    i = ys.argmax()
    assert np.all(np.diff(ys[: i + 1]) >= 0), "not monotone up to the peak"
    assert np.all(np.diff(ys[i:]) <= 0), "not monotone after the peak"
    assert 0 < ys.max() <= 1.0


def test_glutamine_rises_faster_than_it_falls():
    """Cells need a little glutamine; too much is worse than slightly too little."""
    d = 1.0
    assert glutamine_effect(GLUTAMINE_PEAK - d) > glutamine_effect(GLUTAMINE_PEAK + d)


def test_glucose_tolerates_excess_better_than_starvation():
    d = 10.0
    assert glucose_effect(GLUCOSE_PEAK + d) > glucose_effect(GLUCOSE_PEAK - d)


def test_both_nutrients_are_required():
    """Either one at zero stalls growth, however good the other is."""
    initial = 1000
    assert simulation_formula(0, GLUTAMINE_PEAK, initial_cells=initial) == initial
    assert simulation_formula(GLUCOSE_PEAK, 0, initial_cells=initial) == initial


def test_growth_is_highest_at_the_peak_pair():
    best = simulation_formula(GLUCOSE_PEAK, GLUTAMINE_PEAK)
    off_peak = [(2, 0.5), (8, 1.5), (16, 4.5), (20, 7.5), (35, 4.5), (60, 3.8)]
    assert all(simulation_formula(g, q) < best for g, q in off_peak)
    assert best > simulation_formula(1000, 1000)


def test_growth_is_exponential_in_the_growth_factor():
    """Doubling the elapsed time squares the fold change."""
    g, q = 16.0, 3.0
    one = simulation_formula(g, q, hours=72) / 1000
    two = simulation_formula(g, q, hours=144) / 1000
    assert two == pytest.approx(one**2)


def test_wells_are_noisy_but_reproducible():
    args = (16.0, 3.0)
    a = gd.simulate_experiment(*args, rng=np.random.default_rng(1))
    b = gd.simulate_experiment(*args, rng=np.random.default_rng(1))
    assert a == b

    rng = np.random.default_rng(2)
    wells = {gd.simulate_experiment(*args, rng=rng) for _ in range(5)}
    assert len(wells) == 5, "replicate wells should not land on the same count"


def test_noise_is_unbiased_and_sized_as_asked():
    g, q, cv = 16.0, 3.0, 0.05
    expected = simulation_formula(g, q)
    rng = np.random.default_rng(0)
    wells = np.array([gd.simulate_experiment(g, q, cv=cv, rng=rng) for _ in range(4000)])
    assert wells.mean() == pytest.approx(expected, rel=0.01)
    assert wells.std() == pytest.approx(expected * cv, rel=0.1)


def test_a_dead_well_never_reports_negative_cells():
    rng = np.random.default_rng(0)
    assert all(gd.simulate_experiment(0, 3.0, rng=rng) >= 0 for _ in range(50))


def test_written_csv_is_the_full_factorial_grid(tmp_path, monkeypatch):
    path = tmp_path / "experiments.csv"
    monkeypatch.setattr(gd, "OUTPUT", path)
    gd.write_csv()

    with path.open() as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        assert reader.fieldnames == gd.COLUMNS

    assert len(rows) == gd.N_EXPERIMENTS == len(gd.GLUCOSE_MM) * len(gd.GLUTAMINE_MM)
    assert [r["well_id"] for r in rows] == [f"W{i:03d}" for i in range(1, len(rows) + 1)]

    pairs = {(float(r["glucose_mM"]), float(r["glutamine_mM"])) for r in rows}
    assert pairs == {(g, q) for g in gd.GLUCOSE_MM for q in gd.GLUTAMINE_MM}

    for r in rows:
        initial, final = int(r["initial_cells"]), int(r["final_cells"])
        assert final >= 0
        assert float(r["fold_change"]) == pytest.approx(final / initial, abs=5e-4)


def test_written_csv_is_deterministic(tmp_path, monkeypatch):
    def rows_for(name):
        path = tmp_path / name
        monkeypatch.setattr(gd, "OUTPUT", path)
        gd.write_csv()
        return path.read_text()

    assert rows_for("a.csv") == rows_for("b.csv")
