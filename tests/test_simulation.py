"""Tests for the response surface and the noisy lab interface on top of it.

The peak locations are found by scanning, never hardcoded, so these tests keep
working if the biology is retuned and they do not restate the answer the
optimizer is supposed to search for.
"""

import csv

import numpy as np
import pytest

from src import generate_dataset as gd
from src.simulation import (fgf2_effect, glucose_effect, glutamine_effect,
                            growth_factor, insulin_effect, mitogen_drive,
                            oxidative_balance, selenium_effect,
                            simulation_formula, transferrin_effect)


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

# The four nutrients added after the two-nutrient version, with the top of each
# viable range. Peaks are scanned for, never written down.
EXTRA_CURVES = [
    (insulin_effect, 60.0),
    (transferrin_effect, 50.0),
    (selenium_effect, 260.0),
    (fgf2_effect, 90.0),
]
ALL_CURVES = [(glucose_effect, GLUCOSE_ZERO), (glutamine_effect, GLUTAMINE_ZERO)] + EXTRA_CURVES
PEAKS = {effect: argpeak(effect, 0, zero) for effect, zero in ALL_CURVES}


@pytest.mark.parametrize("effect, zero", ALL_CURVES)
def test_no_growth_outside_the_viable_range(effect, zero):
    assert effect(0) == 0
    assert effect(-5) == 0
    assert effect(zero) == 0
    assert effect(zero * 2) == 0  # stays dead, never turns negative-and-back


@pytest.mark.parametrize("effect, zero", ALL_CURVES)
def test_curve_rises_to_one_then_falls(effect, zero):
    peak = PEAKS[effect]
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


def test_selenium_has_a_narrower_window_than_insulin():
    """Selenite is toxic not far above its optimum; insulin is forgiving.

    Compared as a fraction of each nutrient's own viable range, so the two
    curves are judged on shape rather than on units.
    """
    def retained(effect, zero, fraction=0.25):
        peak = PEAKS[effect]
        return effect(peak + fraction * (zero - peak))

    assert retained(selenium_effect, 260.0) < retained(insulin_effect, 60.0)


def test_selenium_covers_the_iron_transferrin_delivers():
    """1.0 means the cell is covered; the shortfall grows as selenium runs out."""
    peak_tf, peak_se = PEAKS[transferrin_effect], PEAKS[selenium_effect]
    # peak_se is scanned, so it sits a hair below the true optimum.
    assert oxidative_balance(peak_tf, peak_se) == pytest.approx(1.0, abs=1e-3)
    assert oxidative_balance(peak_tf, 2 * peak_se) == pytest.approx(1.0)
    assert oxidative_balance(0.0, 0.0) == pytest.approx(1.0)  # no iron, no damage

    starved = oxidative_balance(peak_tf, 0.0)
    assert 0.0 < starved < 1.0
    assert oxidative_balance(peak_tf / 2, 0.0) > starved, "less iron, less damage"


def test_the_surface_does_not_separate():
    """The best transferrin depends on the selenium, so the two can't be read off
    the data one at a time. This is what makes the six-nutrient problem harder
    than six one-nutrient problems.
    """
    peak_se = PEAKS[selenium_effect]

    def best_transferrin(selenium_nM):
        tf = np.linspace(0.1, 49.0, 1500)
        g = [growth_factor(GLUCOSE_PEAK, GLUTAMINE_PEAK,
                           transferrin_ug_mL=t, selenium_nM=selenium_nM) for t in tf]
        return tf[int(np.argmax(g))]

    assert best_transferrin(peak_se / 8) < best_transferrin(peak_se) - 1.0


def test_insulin_and_fgf2_are_partly_redundant():
    """Between 'both required' (their product) and 'either will do'."""
    peak_ins, peak_fgf = PEAKS[insulin_effect], PEAKS[fgf2_effect]
    assert mitogen_drive(peak_ins, peak_fgf) == pytest.approx(1.0, abs=1e-6)

    half_ins, half_fgf = peak_ins / 4, peak_fgf / 4
    a, b = insulin_effect(half_ins), fgf2_effect(half_fgf)
    combined = mitogen_drive(half_ins, half_fgf)
    assert a * b < combined < 1.0 - (1.0 - a) * (1.0 - b)

    # Either mitogen alone still drives some growth, which a product would not.
    assert mitogen_drive(peak_ins, 0.0) > 0
    assert mitogen_drive(0.0, peak_fgf) > 0
    assert mitogen_drive(0.0, 0.0) == pytest.approx(0.0)


def test_growth_factor_peaks_at_one_with_every_nutrient_at_its_optimum():
    best = growth_factor(GLUCOSE_PEAK, GLUTAMINE_PEAK,
                         PEAKS[insulin_effect], PEAKS[transferrin_effect],
                         PEAKS[selenium_effect], PEAKS[fgf2_effect])
    assert best == pytest.approx(1.0, abs=1e-4)

    rng = np.random.default_rng(0)
    for _ in range(200):
        g = growth_factor(rng.uniform(0, 80), rng.uniform(0, 8), rng.uniform(0, 60),
                          rng.uniform(0, 50), rng.uniform(0, 260), rng.uniform(0, 90))
        assert 0.0 <= g <= best + 1e-9


def test_the_two_nutrient_surface_is_a_slice_through_the_six():
    """The added nutrients default to their optima, so earlier results hold."""
    for g, q in ((18.73289, 3.82765), (20.0, 4.5), (2.0, 0.5), (35.0, 7.5)):
        assert simulation_formula(g, q) == pytest.approx(
            1000 * np.exp(0.035 * 72 * glucose_effect(g) * glutamine_effect(q)))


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
