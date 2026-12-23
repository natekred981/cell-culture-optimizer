# Cell Culture Optimizer

Bayesian optimization of cell culture media for chicken myoblasts. A simulated
surface stands in for the wet lab; a GP + Expected Improvement picks which wells
to run. Two panels share the machinery: `TWO_NUTRIENT` (glucose × glutamine) and
`SIX_NUTRIENT` (plus insulin, transferrin, selenium, FGF2).

It is a learning and portfolio project. The point is not the optimizer — a GP
with EI is textbook — it is the evaluation discipline around it. Read `README.md`
before changing anything; it is the actual deliverable.

## The one hard constraint: the evaluation stays blind

The ML side must not know the answer the experiment side holds. Concretely:

- **`src/evaluation.py` must never import `simulation_formula` or hardcode the
  optimum.** It grades a recommendation the way a lab would — `confirm()` runs 30
  noisy replicate wells and averages them.
- Only these may touch the truth: `src/panel.py` (`Panel.measure`, the single
  noisy door to the biology), `src/generate_dataset.py`, and `src/plot_search.py`
  (background contours only, documented as such).
- **Never hardcode an optimum anywhere**, tests included. `tests/test_simulation.py`
  *scans* for peaks. The README quotes no optimum — not a concentration, not the
  fold change at one.

If a change would make the evaluation able to see the answer, don't make it.
Ask instead.

**Price is not an exception to this.** `Panel.cost` is exact and known before
any well is run, which is why the cost ceiling in finding 7 constrains the
search directly instead of modelling feasibility. Knowing what a formulation
costs says nothing about how well it grows, so it is not a leak -- but a
*cost* that was read off the simulator would be.

## Measure; don't assume. Then re-measure.

Every number in the README came from a run. The expensive lesson of this project
is that **numbers go stale when the pipeline changes, and they go stale silently.**
It has already bitten twice:

- The search-box bug (finding 2) cost 2.5 fold change when found and 0.09 after
  later work improved experiment placement. Same bug, same test, different world.
- The kriging believer's apparent win over naive top-k vanished at 30 seeds, then
  reversed decisively in six nutrients.

So: **after any change to the model, the search, or the panel, re-run
`src/evaluation.py` and update the README's numbers.** Don't carry figures
forward because they were true once.

Conventions that follow from this:

- **15 seeds minimum; 30 when a comparison is close.** Five seeds cannot estimate
  a standard deviation, and the standard deviation has repeatedly been the story.
- **Report std and worst case, not just the mean.** A lab runs a recommendation
  once; it does not average over parallel universes.
- **Keep the controls** — `random` and `no_new_experiments` run in every
  comparison. A bug in shared infrastructure moves every arm, and without a
  baseline moving alongside it you read it as a property of your method.
- When a result contradicts what the README claims, **the README is what changes.**
  Say what moved and why, including when it makes earlier work look smaller.

## Commands

```bash
uv sync                              # environment
uv run pytest -q -W ignore           # 110 tests, ~65s
uv run python -m src.generate_dataset  # regenerates data/experiments.csv byte-for-byte
uv run python -m src.optimizer       # one sequential run, prints each pick
uv run python -m src.batch           # the same budget as plates
uv run python -m src.evaluation      # every README comparison, ~26 min
uv run python -m src.plot_search     # figures/search_paths.png
```

Long evaluation runs belong in the background, writing to the scratchpad.

## Architecture

Everything is panel-driven; nothing assumes a dimension.

| file | role |
|---|---|
| `src/simulation.py` | the truth: six dose-response curves, two interactions |
| `src/panel.py` | what the lab can dose — nutrients, ranges, pipetting steps, prices; `measure` is the only noisy door to the biology |
| `src/model.py` | GP fit (Matérn ν=2.5, ARD, WhiteKernel) |
| `src/acquisition.py` | Expected Improvement |
| `src/search.py` | maximises EI via Sobol + Nelder-Mead, no enumeration |
| `src/optimizer.py` | the sequential loop |
| `src/batch.py` | plate selection (naive / kriging believer / local penalisation) |
| `src/evaluation.py` | the blind harness |

Two non-obvious design points, both the result of a measurement:

- **Candidates snap to preparable doses** (`Panel.preparable`). This is a physical
  constraint, but it is also load-bearing numerically: exactly maximising EI on a
  GP fitted to a few noisy wells exploits surrogate artifacts. The old 120×120
  lattice had been an accidental regulariser, and removing it cost real accuracy
  until snapping replaced it.
- **`build_grid` survives only to draw the 2D figure.** The loop does not
  enumerate. Don't reintroduce grid search for the optimizer.

## Conventions

- `uv` for everything; never bare `pip` or `python`.
- Tests import `src...`; `pythonpath = ["."]` in `pyproject.toml` makes that work
  without installing the project.
- Test names are sentences about behaviour
  (`test_a_finished_run_is_never_pinned_to_a_wall`). Docstrings say *why the test
  exists*, especially which bug it guards.
- **Prefer asserting on geometry or structure over asserting on cost.** Costs
  drift as the pipeline improves; the finding-2 tests were retargeted for exactly
  this reason after their thresholds silently stopped catching the bug.
- Commit messages are prose: a plain subject line (no `feat:`/`fix:` prefixes),
  then paragraphs explaining what was measured and what changed. Say when a result
  overturns an earlier claim.

## Known loose ends

- `src/experiment.py`, `backend/main.py`, `Dockerfile`, `requirements.txt` are
  empty scaffold from the project's first day. `requirements.txt` now contradicts
  `pyproject.toml`. Left deliberately; delete only if asked.
- `notebooks/exploration.ipynb` is from the earliest stage and imports nothing
  from `src`. It runs, but shows none of the current work.
- `README.md` "Next" lists the open questions worth picking up.

## Working style

Do what's asked; mention knock-on effects rather than fixing them unprompted.
Ask before pushing.
