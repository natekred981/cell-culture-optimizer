# Cell Culture Optimizer

Find the glucose and glutamine concentrations that make chicken skeletal muscle
cells (myoblasts) grow best, using as few experiments as possible.

Wet-lab experiments are slow and expensive, so a **simulator** stands in for the
lab: give it a glucose and a glutamine concentration and it returns a noisy cell
count after 72 hours. Starting from 20 wells, a Gaussian process models the
response surface and Expected Improvement picks the next 10 wells to run.

The interesting part isn't the model — a GP with Expected Improvement is
textbook. It's what the evaluation harness found when the optimizer was
measured against a control instead of being assumed to work.

## The finding: a badly set exploration margin makes EI no better than random

Expected Improvement has a parameter, ξ, that sets how much a candidate must be
expected to beat the best result so far before it counts as an improvement. It
started at 0.01. A single well in this assay carries about 5% noise, which at a
fold change of 12 is **±0.6** — sixty times larger.

So EI spent its budget chasing differences the assay cannot measure. It kept
re-testing a neighbourhood it had already resolved, left the rest of the surface
unmapped, and then recommended a point on the edge of the search box.

Both rows below are the same optimizer over 15 seeds, starting from 5 wells,
with a 10-experiment budget. Only ξ differs:

| | mean fold change | std | worst run | recommended the grid edge | median miss |
|---|---|---|---|---|---|
| ξ = 0.01 | 11.499 | 0.899 | 9.771 | 4 of 15 | 6.28 mM |
| **ξ = 1.5** | **12.002** | **0.661** | 9.771 | **1 of 15** | **2.41 mM** |
| random search | 11.432 | 1.817 | 5.268 | 0 of 15 | — |
| no new experiments | 6.443 | 3.777 | 1.492 | — | — |

At ξ = 0.01 the optimizer is a coin flip against picking points at random
(11.499 vs 11.432, against a spread of ~0.9). Raising ξ above the noise floor is
what makes it an optimizer.

![Where each method spent its 10 experiments](figures/search_paths.png)

One run, laid out three ways (`python -m src.plot_search`). The background is the
true response surface; the optimizer never sees it. At ξ = 0.01 all ten
experiments land on the right-hand boundary of the search box — the model keeps
betting on a fold change it has already resolved, never tests the interior, and
recommends a point 16 mM from the optimum. At ξ = 1.5 the same code spends its
budget across the box and lands beside the peak. Random search covers the space
but has no reason to concentrate anywhere, so it finishes near the edge too.

Two things worth noticing:

**The win is in the variance, not the mean.** At ξ = 1.5 the mean improves by
0.57 over random search, but the standard deviation falls from 1.82 to 0.66 and
the worst run from 5.27 to 9.77. Random search occasionally stumbles onto
something excellent and occasionally recommends a formulation at 43% of the best
achievable. A lab runs the recommendation once — it doesn't get to average over
fifteen parallel universes — so reliability matters more than the average.

**Five seeds were not enough to see any of this.** An earlier run at 5 seeds put
Bayesian optimization *below* random search and showed no variance gap at all.
Five samples cannot estimate a standard deviation, and the standard deviation
turned out to be the whole story.

Known limitation: 1 run in 15 still recommends the edge of the search box
(glucose 35 mM, glutamine 4.5 mM), which is where the worst case comes from.
Raising ξ reduced the edge-chasing without eliminating it.

## Quick start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

```bash
uv run python -m src.generate_dataset
```

```bash
uv run python -m src.optimizer
```

```bash
uv run python -m src.evaluation
```

```bash
uv run pytest
```

`generate_dataset` rewrites `data/experiments.csv`; the file is committed, so
this is only needed after changing the simulator. `optimizer` runs the loop once
and prints each experiment it chooses. `evaluation` runs the full comparison and
takes a few minutes.

## How it works

**1. The biology (`src/simulation.py`).** Each nutrient has a response curve
returning a growth factor from 0 to 1 — zero at starvation, rising to 1 at an
optimum, falling back to zero when the concentration turns toxic. The two curves
are multiplied, so **both** nutrients are required: either one at zero means no
growth, however good the other is. The product drives 72 hours of exponential
growth from 1,000 cells.

The curves are deliberately asymmetric, and in opposite directions. Glucose
tolerates excess far better than starvation (it falls to zero over 18.7 → 80 mM,
a span three times wider than its rise). Glutamine is the reverse: it climbs
steeply from zero, so slightly too little costs less than too much. Those
asymmetries are what make the surface worth searching rather than guessable.

**2. The lab interface (`src/generate_dataset.py`).** `simulate_experiment`
wraps the true formula in 5% Gaussian noise. Nothing downstream of this function
is allowed to call `simulation_formula` directly — this is the only door to the
biology, and it only ever answers with a noisy measurement.

**3. The starting data (`data/experiments.csv`).** A 5 × 4 factorial grid:
glucose at 2, 8, 16, 20, 35 mM crossed with glutamine at 0.5, 1.5, 4.5, 7.5 mM,
one well each, 1,000 cells seeded. The best single well is W015 (glucose 20,
glutamine 4.5) at a fold change of 11.901. No grid point sits on the optimum.

**4. The model (`src/model.py`).** A Gaussian process with a Matérn ν = 2.5
kernel, one length scale per nutrient (ARD), plus a white-noise term for the
assay noise. Inputs are standardized first, since glucose spans 2–35 mM and
glutamine 0.5–7.5. On the 20 starting wells it fits:

```
1.32² * Matern(length_scale=[1.89, 1.03], nu=2.5) + WhiteKernel(noise_level=0.00593)
```

The two length scales differ by about 2×. They are in standardized units, so
what this says is that *relative to the range each nutrient was varied over*,
growth changes roughly twice as fast with glutamine as with glucose — which the
GP inferred from the 20 wells alone.

**5. The acquisition function (`src/acquisition.py`).** Expected Improvement
over the GP's posterior, with the ξ margin described above.

**6. The loop (`src/optimizer.py`).** Fit the GP → predict mean and standard
deviation over a 120 × 120 grid → score every candidate with EI → run the
best one → record it → refit. After the budget is spent, `recommend` returns
where the GP predicts the peak, **not** the best well observed. With 5% noise
the luckiest well is usually a noisy overshoot rather than the true best point.

## How the evaluation stays honest

`src/evaluation.py` never imports `simulation_formula` and never hardcodes the
true optimum. It grades a recommendation the way a lab would: run 30 replicate
wells at the recommended concentrations and average them. Averaging shrinks the
5% noise by √30, to about 1% — precise enough to rank two methods without anyone
reading the answer key.

Every method is held to the same standard:

- identical starting wells, drawn with the same seed
- the same 10-experiment budget
- the same `recommend` call at the end

so the only difference between the arms is how each one chooses its next point.
Two controls run alongside: **random search**, which spends the same budget on
uniformly random points, and **no new experiments**, which recommends from the
starting wells alone and shows what the budget actually bought.

The exact optimum is not quoted anywhere in this README or in the code that
searches for it. It is visible as the `peak=` defaults in `simulation.py` if you
want to check the optimizer's work; accuracy is reported here as distance from
it instead.

## Results in full

Fifteen seeds, 10 experiments per run, graded on 30 confirmation wells.

**From 5 starting wells** — a quarter of the grid, so the surface is genuinely
underdetermined:

| method | mean | std | worst |
|---|---|---|---|
| bayesian | 12.002 | 0.661 | 9.771 |
| random | 11.432 | 1.817 | 5.268 |
| no new experiments | 6.443 | 3.777 | 1.492 |

**From all 20 starting wells:**

| method | mean | std | worst |
|---|---|---|---|
| no new experiments | 12.298 | 0.000 | 12.298 |
| bayesian | 12.288 | 0.157 | 11.798 |
| random | 12.279 | 0.194 | 11.627 |

A three-way tie, and that is the correct result. The full 5 × 4 grid already
pins the optimum well enough that 10 more experiments cannot improve on it. The
honest reading is that Bayesian optimization pays off when data is scarce, which
is exactly when anyone would reach for it.

## Project layout

```
data/experiments.csv          starting dataset (generated, committed)
notebooks/exploration.ipynb   response curves and a fold-change heatmap
src/simulation.py             ground-truth response surface
src/generate_dataset.py       noisy lab interface + starting grid
src/model.py                  Gaussian process fit
src/acquisition.py            Expected Improvement
src/optimizer.py              the experiment-picking loop
src/evaluation.py             EI vs random vs do-nothing
src/plot_search.py            draws figures/search_paths.png
figures/search_paths.png      where each method spent its experiments
tests/test_simulation.py      14 tests over the surface and the lab interface
```

`src/experiment.py`, `backend/`, `frontend/`, `Dockerfile` and
`requirements.txt` are empty placeholders from the initial scaffold and are not
used. Dependencies live in `pyproject.toml`.

## Tests

`uv run pytest` covers the response curves (viable range, monotone rise and
fall, the two asymmetries), the growth model (both nutrients required, growth
exponential in the growth factor), the noise (reproducible under a seed,
unbiased, the requested size) and the generated CSV. The peak locations are
found by scanning the curves rather than hardcoded, so the tests survive a
retuned surface and don't restate the answer the optimizer is searching for.

## Next

- Chase the remaining edge-of-grid recommendation, the source of the worst case.
  The figure above suggests why it happens: uncertainty is highest where the data
  runs out, which is the boundary, and nothing in EI penalises a point for
  sitting there.
- Compare acquisition functions (Upper Confidence Bound, Probability of
  Improvement) on the same harness.
