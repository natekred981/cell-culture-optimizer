"""Tests for the glucose growth simulator and the starting dataset."""

import csv
import random

import pytest

from src import generate_dataset as gd
from src.simulation import (
    GLUCOSE_PEAK_MM,
    GLUCOSE_ZERO_MM,
    expected_growth,
    glucose_effect,
    simulate_growth,
)


def test_curve_endpoints_and_peak():
    assert glucose_effect(0) == 0
    assert glucose_effect(GLUCOSE_PEAK_MM) == 1
    assert glucose_effect(GLUCOSE_ZERO_MM) == 0
    assert glucose_effect(100) == 0  # stays at zero past 80 mM


def test_curve_rises_then_falls():
    xs = [i / 10 for i in range(0, 801)]
    ys = [glucose_effect(x) for x in xs]
    peak_i = ys.index(max(ys))
    assert all(a <= b for a, b in zip(ys[:peak_i], ys[1:peak_i + 1]))
    assert all(a >= b for a, b in zip(ys[peak_i:], ys[peak_i + 1:]))
    assert abs(xs[peak_i] - GLUCOSE_PEAK_MM) < 0.1


def test_falls_more_slowly_than_it_rises():
    d = 10.0
    assert glucose_effect(GLUCOSE_PEAK_MM + d) > glucose_effect(GLUCOSE_PEAK_MM - d)


def test_most_cells_at_the_peak():
    best = expected_growth(GLUCOSE_PEAK_MM)[0]
    assert all(expected_growth(g)[0] < best for g in (0, 5, 15, 22, 40, 80))
    assert expected_growth(0)[0] < 50_000  # starvation: cells die off


def test_noise_reproducible_and_wells_differ():
    assert simulate_growth(10, rng=random.Random(1)) == simulate_growth(10, rng=random.Random(1))
    rng = random.Random(2)
    assert len({simulate_growth(10, rng=rng)["final_cells"] for _ in range(5)}) == 5


def test_rejects_negative():
    with pytest.raises(ValueError):
        simulate_growth(-1)


def test_generated_csv(tmp_path):
    path = tmp_path / "experiments.csv"
    gd.generate(path)
    with path.open() as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        assert reader.fieldnames == gd.COLUMNS
    assert len(rows) == gd.N_EXPERIMENTS == 20
    assert {r["initial_cells"] for r in rows} == {"50000"}

    glucose = [float(r["glucose_mM"]) for r in rows]
    assert len(set(glucose)) == len(rows)  # no repeated experiments
    assert all(gd.GLUCOSE_RANGE_MM[0] <= g <= gd.GLUCOSE_RANGE_MM[1] for g in glucose)
    assert all(abs(g - GLUCOSE_PEAK_MM) >= gd.MIN_GAP_FROM_PEAK_MM for g in glucose)


def test_design_spans_the_range():
    design = gd.make_design()
    width = (gd.GLUCOSE_RANGE_MM[1] - gd.GLUCOSE_RANGE_MM[0]) / gd.N_EXPERIMENTS
    # one experiment in each equal-width band
    assert sorted(int(g // width) for g in design) == list(range(gd.N_EXPERIMENTS))
    assert gd.make_design() == design  # deterministic
