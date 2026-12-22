---
name: remeasure
description: Re-run the evaluation harness and bring the README's numbers back in line. Use after any change to the simulator, model, acquisition, search, panel or batch selection — and whenever a README figure might be stale.
---

# Remeasure

Numbers in `README.md` go stale silently when the pipeline changes. This skill
re-runs the harness, says exactly which figures moved, and updates the README —
prose included, not just the digits.

Everything is seeded, so a rerun with unchanged code reproduces the same
numbers. **Any difference is a real change, not noise.**

## 1. Know what changed before running

```bash
git status --short && git diff --stat
```

Say which of these the change touches, since it bounds what can move:

| changed | can move |
|---|---|
| `simulation.py` | every number in the README, and the committed dataset |
| `model.py`, `acquisition.py`, `search.py` | every optimizer result; controls usually hold |
| `panel.py` bounds or steps | every arm, including random search |
| `batch.py` | finding 3's layouts and the believer/naive comparisons |
| `evaluation.py` grading | every number, including the controls |

If `simulation.py` changed, regenerate the dataset first and say so in the
report — `data/experiments.csv` is committed, and every two-nutrient result
starts from it:

```bash
uv run python -m src.generate_dataset
```

## 2. Run the tests first

A 10-minute evaluation run that fails on a broken import wastes 10 minutes.

```bash
uv run pytest -q -W ignore
```

## 3. Run the evaluation in the background

```bash
mkdir -p "$SCRATCH" && uv run python -m src.evaluation > "$SCRATCH/eval.txt" 2>&1
```

Use the session's scratchpad directory for `$SCRATCH`, never the repo. Run it
in the background and do step 4 while it works; do not poll it.

## 4. While it runs: list what this run cannot check

`src/evaluation.py`'s main block reproduces only four of the README's tables:

- finding 1's ξ = 1.5 / random / no-new-experiments rows (5 starting wells)
- finding 3's plate layouts
- finding 4's six-nutrient comparison
- "Results in full", both starting-data sizes

Every other table was a one-off measurement with no committed script:

| table | what it needs |
|---|---|
| finding 1, the ξ = 0.01 row | a run with `xi=0.01` passed through `run_optimization` |
| finding 2's three seeds | a data-derived box, which the code no longer builds |
| finding 4's believer vs naive in six nutrients | `compare_batching` on `SIX_NUTRIENT`, 16 seeds, 30-well plates |
| finding 4's growth-factor distribution | uniform sampling of each panel's box |
| finding 4's lattice vs Sobol | the lattice maximiser, which `search.py` replaced |
| finding 5's 60 and 120 well rows, and every "whole order correct" value | `relevance_ranking` at those sizes, plus full-order agreement it does not return |

These are stale too if the change reaches them. Say so explicitly in the
report rather than leaving them looking checked. Write any script you need for
them in the scratchpad, and give it the same seeds the README quotes.

## 5. Compare against the README

```bash
uv run python .claude/skills/remeasure/compare_to_readme.py "$SCRATCH/eval.txt"
```

It prints one line per figure, marks each `ok` or `CHANGED`, and exits 1 if
anything moved. `--tolerance` is for rounding only; leave it alone.

If it reports a parse failure, the README's table shape or the evaluation's
print format has changed — fix the mapping at the top of the script rather
than editing numbers by hand.

## 6. Report before editing

Give the user, in plain prose:

- which numbers moved, by how much, and which way
- **which claims those numbers were supporting.** A figure rarely moves alone:
  finding 1 rests on the variance gap, finding 3 on a monotone decline across
  layouts, finding 4 on the size of the gap over random search. If a number
  moves enough to weaken the sentence around it, the sentence changes too.
- whether any comparison is now inside its standard error, which makes it a
  non-result regardless of which way the means point
- what this run could not check (step 4)

## 7. Update the README

- Replace the numbers, and the prose that quotes them.
- State what moved and why, including when it makes earlier work look smaller.
  The README already does this for findings 2 and 3; match that register.
- Quote no optimum — not a concentration, not the fold change at one.
- If a comparison is close, re-run it at 30 seeds before writing it up. Fifteen
  seeds is the floor, not the standard.
- If a result contradicts a finding's headline, the finding changes. Don't
  leave a claim standing on a number that no longer supports it.

Leave the commit to the user unless they ask.
