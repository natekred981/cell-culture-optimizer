"""Tests for the blind harness itself, and for the learning curve.

The harness is the thing that decides whether every other claim in this
project is true, so the property that matters most here is not an output at
all: it is that `src/evaluation.py` cannot see the answer it is grading
against. That is asserted directly, on the module's imports, because it is the
one constraint in this codebase that no result would reveal if it broke -- a
leaking harness does not fail, it flatters.

The learning-curve tests exist because finding 9 rests on grading a run after
every well rather than at the end, and a curve that quietly graded the same
recommendation twice, or graded it against the wrong well count, would produce
exactly the smooth plateau the finding is about.
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import (STOPPING_RULES, _before, _stale, compare_margins,
                            confirm, curve_summary, ei_predicts_remaining,
                            learning_curve, on_a_wall, stopping_rules)
from src.panel import TWO_NUTRIENT

EVALUATION = Path(__file__).resolve().parent.parent / "src" / "evaluation.py"

# Cheap settings: these test structure and blindness, not any measured result.
# Finding 9's numbers come from `python -m src.evaluation`, not from here.
CURVE = dict(panel=TWO_NUTRIENT, n_start_wells=5, n_iterations=3,
             seeds=range(2))


def imported_modules(path):
    """Every module named in an import statement anywhere in a source file."""
    tree = ast.parse(path.read_text())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
            names.update(f"{node.module}.{a.name}" for a in node.names)
    return names


def test_the_harness_cannot_see_the_response_surface():
    """The one hard constraint: the grader must not know the answer.

    `confirm` grades a recommendation the way a lab would, by running
    replicate wells through `Panel.measure`. If evaluation.py ever imports the
    simulator directly it could grade against the truth instead, and every
    comparison in the README would become a statement about the simulator
    rather than about the optimizer. Nothing about the output would look wrong.
    """
    imported = imported_modules(EVALUATION)
    assert "src.simulation" not in imported
    assert not any("simulation_formula" in name for name in imported)


def test_the_harness_cannot_see_the_surface_through_a_plotting_module():
    """The same constraint, one import deeper.

    `plot_search` and `plot_results` are allowed to import the simulator --
    a figure of a response surface has to draw the response surface -- and
    they both import the harness to grade what they draw. That makes them a
    route by which the truth could reach `evaluation` without the direct
    import the test above forbids: one `from src.plot_results import ...` and
    the grader has `simulation_formula` in scope.

    Nothing would look wrong if it happened, which is the reason it is pinned.
    The dependency runs one way only: figures may read the harness, the
    harness may not read the figures.
    """
    imported = imported_modules(EVALUATION)
    assert not any(name.startswith("src.plot") for name in imported)


def test_the_harness_hardcodes_no_optimum():
    """No concentration from the answer, written down anywhere in the grader."""
    source = EVALUATION.read_text()
    for forbidden in ("GLUCOSE_PEAK", "GLUTAMINE_PEAK", "true_optimum"):
        assert forbidden not in source


def test_the_learning_curve_grades_every_well_including_none():
    """One row per well spent, plus iteration 0 for the screen alone.

    Iteration 0 is what `compare` calls `no_new_experiments`; without it the
    curve cannot say what the first well bought.
    """
    curve = learning_curve(**CURVE)
    for seed, run in curve.groupby("seed"):
        assert list(run.iteration) == [0, 1, 2, 3]
        # Each row is graded on a dataset one well larger than the last.
        assert list(np.diff(run.wells)) == [1, 1, 1]
        assert run.wells.iloc[0] == 5


def test_the_curve_reports_what_the_loop_could_see_at_the_time():
    """A stopping rule reads these columns, so they must be honest.

    `max_ei` is undefined before any experiment is chosen and must stay empty
    rather than be filled with a placeholder a rule would then compare against.
    """
    curve = learning_curve(**CURVE)
    first = curve[curve.iteration == 0]
    assert first.max_ei.isna().all()
    assert first.nearest.isna().all()
    rest = curve[curve.iteration > 0]
    assert (rest.max_ei >= 0).all(), "EI is non-negative by construction"
    assert rest.nearest.notna().all()
    assert (rest.f_best > 0).all()


def test_the_curve_is_reproducible():
    """Same seeds, same numbers: the curve is evidence, so it must not drift."""
    a = learning_curve(**CURVE)
    b = learning_curve(**CURVE)
    assert np.allclose(a.confirmed_fold, b.confirmed_fold)
    assert np.allclose(a.max_ei.values[1:], b.max_ei.values[1:], equal_nan=True)


def test_a_stopping_rule_is_always_scored_against_fixed_stop_controls():
    """Finding 9 turns on the controls, so they cannot be optional.

    Every rule in the table beats something; what decides whether it is worth
    having is whether it beats stopping at a fixed well. A table without those
    rows reads as if the adaptive rules earned their keep.
    """
    curve = learning_curve(**CURVE)
    table = stopping_rules(curve, budget=3, controls=(1, 2))
    controls = [r for r in table.rule if r.startswith("[control]")]
    assert len(controls) == 2
    assert set(STOPPING_RULES) <= set(table.rule)


def test_stopping_at_the_budget_costs_exactly_nothing():
    """The scale's zero: a rule that never fires must score 0, not nearly 0.

    If `dfold` were computed against anything other than the same run's own
    full-budget grade, a do-nothing rule would show a spurious gain or loss
    and every other row would be shifted by it.
    """
    curve = learning_curve(**CURVE)
    table = stopping_rules(curve, budget=3, controls=(3,))
    control = table[table.rule == "[control] always stop at 3"].iloc[0]
    assert control.dfold_mean == 0.0
    assert control.dfold_worst == 0.0
    assert control.wells_mean == 3


def test_a_rule_that_stops_early_never_reports_spending_more_wells():
    """Wells spent is capped by the budget and floored by the rule's stop."""
    curve = learning_curve(**CURVE)
    table = stopping_rules(curve, budget=3)
    assert (table.wells_mean <= 3).all()
    assert (table.wells_min >= 0).all()


def synthetic_curve(max_ei, f_best, nearest=None):
    """One run, written by hand, so the accounting can be checked exactly."""
    n = len(max_ei)
    nearest = [np.nan] * n if nearest is None else nearest
    return pd.DataFrame({
        "panel": [TWO_NUTRIENT.name] * n, "seed": [0] * n,
        "iteration": range(n), "wells": range(5, 5 + n),
        "max_ei": max_ei, "f_best": f_best, "nearest": nearest,
        # Falls with every well, so any early stop is visibly punished.
        "confirmed_fold": [10.0 - i for i in range(n)][::-1],
    })


def test_a_rule_on_the_next_pick_stops_before_that_well_is_run():
    """The off-by-one that flatters every EI rule by exactly one well.

    `max_ei` at iteration i is the acquisition maximum that *selected* well i,
    available before the well is run. A rule reading it fires while the well
    is still unspent, so the run stops having paid for i - 1 wells. Counting
    it as i credits the rule with a well it never bought, and it hides the
    result finding 9 rests on: an EI threshold can fire at the very first
    iteration, stopping a run before it has run anything.

    This was wrong in the first version of this harness and was caught only by
    re-deriving the README's published table from it.
    """
    # Below threshold from the very first pick onwards.
    curve = synthetic_curve(max_ei=[np.nan, 1e-9, 1e-9, 1e-9],
                            f_best=[8.0, 9.0, 10.0, 11.0])
    rules = {"ei": lambda r: _before(r.max_ei.values[1:] < 1e-5)}
    table = stopping_rules(curve, budget=3, rules=rules, controls=())
    assert table.iloc[0].wells_mean == 0, "fired on well 1, so nothing is spent"


def test_a_rule_on_results_in_hand_counts_the_well_that_produced_them():
    """The other half of the same accounting, which must not shift with it.

    `f_best` at iteration i cannot be known until well i has been read out, so
    a rule watching it stops having paid for that well. The two helpers differ
    by one deliberately; a single shared helper would make one of them wrong.
    """
    curve = synthetic_curve(max_ei=[np.nan, 1.0, 1.0, 1.0],
                            f_best=[9.0, 9.0, 9.0, 9.0])  # never improves
    rules = {"stale": lambda r: _stale(r, 1)}
    table = stopping_rules(curve, budget=3, rules=rules, controls=())
    assert table.iloc[0].wells_mean == 1, "the well that showed no gain was run"


def test_ei_against_remaining_gain_is_measured_over_every_iteration():
    """The correlation finding 9 quotes, on its own shape.

    Asserted on structure rather than on the value: the value is a measured
    result that belongs in the README, and pinning it here would turn a test
    into a second place to keep numbers in step.
    """
    curve = learning_curve(**CURVE)
    signal = ei_predicts_remaining(curve, budget=3)
    assert signal["n"] == 2 * 3  # two seeds, three graded iterations each
    assert -1.0 <= signal["rho"] <= 1.0


def test_the_curve_summary_keeps_the_worst_column():
    """The mean alone is what made the late wells look idle in the first place."""
    curve = learning_curve(**CURVE)
    table = curve_summary(curve)
    assert list(table.columns) == ["mean", "std", "worst"]
    assert (table["worst"] <= table["mean"] + 1e-9).all()


def test_a_wall_is_geometry_and_not_a_look_at_the_answer():
    """Finding 1's wall count has to be computable without the optimum.

    It is the one diagnostic column of that table the harness can produce; the
    README's median miss is distance to the optimum and stays out of here.
    This checks the corners and the middle of the box directly, so the column
    cannot quietly start meaning "far from the peak".
    """
    lo, hi = TWO_NUTRIENT.bounds[:, 0], TWO_NUTRIENT.bounds[:, 1]
    assert on_a_wall(lo, TWO_NUTRIENT)
    assert on_a_wall(hi, TWO_NUTRIENT)
    assert on_a_wall(np.array([lo[0], (lo[1] + hi[1]) / 2]), TWO_NUTRIENT)
    assert not on_a_wall((lo + hi) / 2, TWO_NUTRIENT)


def test_the_margin_comparison_runs_every_arm_on_the_same_wells():
    """Finding 1 compares margins, so only the margin may differ.

    It also carries both controls: a margin that beats the other margin but
    not random search has not earned anything, which is the whole shape of
    finding 1.
    """
    margins = compare_margins(seeds=range(2), xis=(0.01, 1.5))
    methods = set(margins.method)
    assert {"xi = 0.01", "xi = 1.5", "random search",
            "no new experiments"} == methods
    # Every arm graded on every seed, so the table can be read paired.
    assert margins.groupby("method").seed.count().nunique() == 1


def test_confirmation_averages_away_most_of_the_assay_noise():
    """`confirm` is the grader every number in the README passes through.

    30 replicates cut the 5% CV to about 1%, which is what makes two methods
    separable at all. Asserted as a band rather than a value, since the point
    is the averaging and not the particular formulation.
    """
    x = np.array([20.0, 3.5])
    grades = [confirm(x, TWO_NUTRIENT, seed=s) for s in range(10_000, 10_006)]
    assert np.std(grades) / np.mean(grades) < 0.02
    assert all(g > 0 for g in grades)
