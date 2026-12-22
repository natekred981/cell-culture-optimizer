---
name: compare-method
description: Test a new optimizer idea fairly — a different acquisition function, batch strategy, or surrogate — against the current one and the controls, on identical starting data. Use before any new method's numbers go near the README.
---

# Compare a method

A new idea is not a result until it has beaten the incumbent on the same wells,
with the same seeds and budget, by more than the spread across seeds. This
skill sets that up, and is deliberately willing to end in "no difference".

Two of this project's conclusions came from taking that seriously: the kriging
believer's apparent win vanished at 30 seeds, and finding 4's advantage reversed
when the panel changed. Expect the same here.

## 1. Say what would change your mind, first

Before running anything, write down:

- **what the idea is supposed to fix**, in terms of a number this harness
  already produces (mean, std, worst case, plate spread)
- **which panel it should show up on**, and why
- **what result would make you drop it**

Decide this before you see numbers, and keep it in the scratchpad notes. Tuning
a knob until the confirmation score improves is fitting to the grader, which is
the same mistake as reading the answer key — `confirm()` is the lab, not a
validation set. If the idea has a free parameter, fix it from first principles
(ξ was set above the noise floor, not searched) or hold out seeds you don't look
at until the end.

## 2. Write the candidate to the method contract

`compare()` calls every arm the same way, so a candidate must match:

```python
def run_candidate(df, n_iterations=10, seed=0, panel=TWO_NUTRIENT, verbose=False):
    """Returns (dataframe of all wells, recommended point)."""
```

Non-negotiable, and worth re-reading `CLAUDE.md` on:

- it must not import `simulation_formula` or hardcode an optimum
- it takes its box from `panel.bounds`, never from the observed wells
- it snaps proposals with `panel.preparable`
- it runs wells through `panel.record` / `panel.measure`
- it ends with the same `recommend(df, panel, seed=seed)` as everything else

A batch idea instead matches `select_batch(df, panel, size, strategy, seed)` and
is run through `run_batch_optimization`, with `spread` reported alongside the
score.

## 3. Run it in the scratchpad, not in the repo

Don't edit `src/evaluation.py` to try an idea. Copy this into
`$SCRATCH/compare_candidate.py` and adapt:

```python
import pandas as pd
from src.evaluation import confirm, run_random_search, starting_data
from src.optimizer import recommend, run_optimization
from src.panel import TWO_NUTRIENT, SIX_NUTRIENT

PANEL, N_START, N_ITER, SEEDS = TWO_NUTRIENT, 5, 10, range(15)
METHODS = {"bayesian": run_optimization,      # the incumbent
           "random": run_random_search,       # the control that must stay
           "candidate": run_candidate}

rows = []
for seed in SEEDS:
    start = starting_data(N_START, seed=seed, panel=PANEL)   # identical for every arm
    x = recommend(start, PANEL, seed=seed)
    rows.append({"method": "no_new_experiments", "seed": seed,
                 "confirmed_fold": confirm(x, PANEL)})
    for name, run in METHODS.items():
        _, x = run(start, n_iterations=N_ITER, seed=seed, panel=PANEL, verbose=False)
        rows.append({"method": name, "seed": seed, "confirmed_fold": confirm(x, PANEL)})

pd.DataFrame(rows).to_csv(OUT, index=False)   # OUT in the scratchpad
```

Run it from the repo root with `uv run python $SCRATCH/compare_candidate.py`.

Two nutrients at 30 seeds finishes in well under a minute. Six nutrients, with
a 30-well screen and 30 experiments, takes minutes — run it in the background
and do something else; do not poll it.

## 4. Read it paired

```bash
uv run python .claude/skills/compare-method/paired_stats.py "$SCRATCH/results.csv" \
    --baseline bayesian
```

It prints each arm's mean, std and worst, then the candidate's per-seed
difference from the incumbent with its standard error, how many seeds it won,
and whether the difference clears 2 SE. It refuses to compare arms that ran on
different seeds.

Pairing is the point: the starting wells vary more between seeds than the
methods vary between each other, so comparing two means ignores the one thing
that makes the difference legible.

## 5. Decide honestly

- **Inside 2 SE is a non-result**, whichever way the mean points. Say "no
  detectable difference at N seeds", not "slightly better".
- **15 seeds is the floor; go to 30 when it is close.** Five once ranked these
  methods wrongly.
- **Report std and worst case.** A lab runs the recommendation once. An idea
  that lifts the mean and the variance together may be worse in practice.
- **Check the other panel before generalising.** Two nutrients is a gentle
  problem and has misled this project before.
- **Keep both controls in the table.** If `random` moved too, the change is in
  shared infrastructure, not in the method.
- A mechanism working as designed is not a result either: the believer really
  did spread plates wider, and it still didn't help.

## 6. Only then, land it

If and only if it wins: wire it into `src/evaluation.py`, add it to the README
as a finding that says what was measured and at how many seeds, and run
`/remeasure` to bring every affected number back in line.

If it loses or ties, that is still worth writing down — in the README's "Next"
section or a finding — so the next person doesn't re-run it. Keep the scratchpad
CSV path in your notes.

Leave the commit to the user unless they ask.
