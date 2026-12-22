# Cell Culture Optimizer

Find the glucose and glutamine concentrations that make chicken skeletal muscle
cells (myoblasts) grow best, using as few experiments as possible.

Wet-lab experiments are slow and expensive, so a **simulator** stands in for the
lab: give it a glucose and a glutamine concentration and it returns a noisy cell
count after 72 hours. Starting from 20 wells, a Gaussian process models the
response surface and Expected Improvement picks the next 10 wells to run.

The interesting part isn't the model — a GP with Expected Improvement is
textbook. It's what the evaluation harness found once the optimizer was
measured against controls instead of assumed to work: two bugs that raised no
error and looked fine in a plot, and then a third result about how the budget
should be spent once you admit that a lab runs wells in parallel.

## Finding 1: a badly set exploration margin makes EI lose to random search

Expected Improvement has a parameter, ξ, that sets how much a candidate must be
expected to beat the best result so far before it counts as an improvement. It
started at 0.01. A single well in this assay carries about 5% noise, which at a
fold change of 12 is **±0.6** — sixty times larger.

So EI spent its budget chasing differences the assay cannot measure. It kept
re-testing a neighbourhood it had already resolved, left the rest of the surface
unmapped, and then recommended a point on the edge of the search box.

Both rows below are the same optimizer over 15 seeds, starting from 5 wells,
with a 10-experiment budget. Only ξ differs:

| | mean fold change | std | worst run | recommended an edge | median miss |
|---|---|---|---|---|---|
| ξ = 0.01 | 11.611 | 1.041 | 8.666 | 2 of 15 | 5.19 mM |
| **ξ = 1.5** | **12.105** | **0.365** | **11.186** | **0 of 15** | **4.07 mM** |
| random search | 11.812 | 0.778 | 10.046 | 0 of 15 | — |
| no new experiments | 7.185 | 3.669 | 1.639 | — | — |

At ξ = 0.01 the optimizer is *worse than picking points at random* — 11.611
against 11.812, with a wider spread and a worse worst case. All that machinery,
and it loses to a random number generator. Raising ξ above the noise floor is
what makes it an optimizer.

![Where each method spent its 10 experiments](figures/search_paths.png)

One run, laid out three ways (`python -m src.plot_search`). The background is the
true response surface; the optimizer never sees it. At ξ = 0.01 all ten
experiments land on the right-hand boundary of the search box — the model keeps
betting on a fold change it has already resolved, never tests the interior, and
recommends a point 16 mM from the optimum. At ξ = 1.5 the same code spends its
budget across the box and lands beside the peak. Random search covers the space
evenly but has no reason to concentrate anywhere, so it finishes about 11 mM out.

Two things worth noticing:

**The win is mostly in the variance, not the mean.** At ξ = 1.5 the mean
improves by 0.29 over random search — but the standard deviation halves, from
0.78 to 0.37, and the worst run rises from 10.05 to 11.19. A lab runs the
recommendation once; it doesn't get to average over fifteen parallel universes,
so reliability matters more than the average. Quoting only the means would have
made this look like a rounding error.

**Five seeds were not enough to see any of this.** An earlier run at 5 seeds
showed no variance gap at all and ranked the methods differently. Five samples
cannot estimate a standard deviation, and the standard deviation turned out to
be the whole story.

## Finding 2: the search box was inferred from the data, so it could exclude the answer

With ξ fixed, 1 run in 15 still recommended a point hard against the edge of the
search box, and that run was the worst case. The acquisition function turned out
not to be at fault.

`build_grid` used to take the candidate box from the min and max of the wells
observed so far. That reads as harmless — search where you have data — but the
box is then a property of the *sample*, not of the experiment. Starting from 5
wells drawn out of 20, it collapsed:

| seed | glucose box | glutamine box | optimum inside? | recommended | miss |
|---|---|---|---|---|---|
| 8 | 8.0–35.0 | **4.5–7.5** | **no** | (35.0, 4.50) | 16.3 mM |
| 10 | **2.0–16.0** | 1.5–7.5 | **no** | (16.0, 3.77) | 2.7 mM |
| 11 | 2.0–20.0 | 1.5–7.5 | on the rim | (20.0, 3.87) | 1.3 mM |

Seed 8 drew five wells that all had glutamine at 4.5 mM or above, so the box
started above the optimum and the optimizer could not reach it at any point in
the run. Pressing against the nearest wall was the correct response to the
question it was asked. The optimizer was not failing to find the answer; the
answer had been excluded from the search.

The fix is one line of intent: the box is the range of concentrations the assay
can prepare, fixed before any well is run, and it now comes from the
experimental design rather than from the data. Edge recommendations went from
2 of 15 to **0 of 15**, the worst run from 8.67 to 11.19.

This one helped every arm, not just the Bayesian one — random search was
drawing from the same collapsed box. That's the argument for having controls at
all: a bug in shared infrastructure moves every number, and without a baseline
to move alongside it you would read it as a property of your method.

## Finding 3: what matters is rounds of feedback, not experiments

The loop above picks one well, runs it, refits, and picks again. No lab works
that way. A 72-hour culture means ten sequential experiments is a month of bench
time, so wells go onto a plate and run in parallel — and then the question is
not "what is the best next well?" but "what are the best ten wells, chosen
before any of them is run?"

Expected Improvement cannot answer that. It scores a *single* next point, so
taking its top ten candidates returns ten neighbours of the same maximum: the
score has no way to know the first nine are already spoken for. Ten wells spent
re-measuring one spot is close to spending one.

`src/batch.py` uses the **kriging believer** instead. After choosing a point it
adds that point to the model as if it had already been run and returned exactly
what the model predicts. The invented reading moves nothing the model believes
about the mean, but it collapses the uncertainty around that point, so the next
pick has to look elsewhere. The lies are never run and never recorded.

Every row below spends exactly 10 experiments on identical starting data over
15 seeds. The only difference is how many times the model sees results and
reacts before committing the rest:

| layout | mean | std | worst | plate spread | lab days |
|---|---|---|---|---|---|
| 10 rounds of 1 | 12.105 | 0.365 | 11.186 | 13.9 mM | 30 |
| 5 rounds of 2 | 11.932 | 0.522 | 10.384 | 14.7 mM | 15 |
| 2 rounds of 5 | 11.505 | 1.014 | 8.827 | 14.1 mM | 6 |
| 1 round of 10 | 11.041 | 2.113 | 4.123 | 13.4 mM | 3 |
| 1 round of 10, naive top-10 | 10.696 | 1.404 | 6.688 | **4.5 mM** | 3 |

The spread column confirms the mechanism the believer was built to prevent:
naive top-10 places its wells 4.5 mM apart on average, a third of the distance
every other layout manages, and finishes last.

**Feedback is the scarce resource, not wells.** The experiments are held fixed
and performance still falls monotonically as rounds are removed — 12.105 to
11.041 — while the standard deviation grows almost sixfold. What the sequential
loop was buying was never the ten measurements; it was the nine chances to
change its mind.

**But most of that is recoverable cheaply.** Two wells per round keeps 98.6% of
sequential performance for half the calendar time; five per round keeps 95% for
a fifth of it. For a real lab that trade is worth making, and it is the kind of
question this harness exists to answer.

**One round is where it gets dangerous.** The single-plate worst case, 4.123, is
the worst number anywhere in this project — worse than the naive strategy it
beats on average. Seed 14 explains it: its five starting wells all land in the
low-growth corner, the GP fitted to them puts the peak near (8 mM, 1.5 mM), and
with no feedback the believer commits all ten wells to that corner, marching
along glutamine = 0.5 mM. Collapsing uncertainty around points a wrong model
likes makes it confident in the wrong place, and nothing comes back to correct
it until the budget is gone. Batching doesn't just cost you accuracy on average;
it removes the mechanism that recovers from a bad start.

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
uv run python -m src.batch
```

```bash
uv run python -m src.evaluation
```

```bash
uv run pytest
```

`generate_dataset` rewrites `data/experiments.csv`; the file is committed, so
this is only needed after changing the simulator. `optimizer` runs the sequential
loop once and prints each experiment it chooses. `batch` runs the same budget as
plates of various sizes. `evaluation` runs every comparison in this README and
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
best one → record it → refit. The grid spans `SEARCH_BOUNDS`, the
concentrations the assay can prepare, taken from the experimental design and
fixed before the first well — see finding 2 for what happens when it is read off
the data instead. After the budget is spent, `recommend` returns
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
| bayesian | 12.105 | 0.365 | 11.186 |
| random | 11.812 | 0.778 | 10.046 |
| no new experiments | 7.185 | 3.669 | 1.639 |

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
src/batch.py                  choosing a whole plate at once
src/evaluation.py             EI vs random vs do-nothing, and plate layouts
src/plot_search.py            draws figures/search_paths.png
figures/search_paths.png      where each method spent its experiments
tests/test_simulation.py      the surface and the lab interface
tests/test_optimizer.py       the search space, incl. the finding-2 regression
tests/test_batch.py           plate selection and the clustering it prevents
```

`src/experiment.py`, `backend/`, `frontend/`, `Dockerfile` and
`requirements.txt` are empty placeholders from the initial scaffold and are not
used. Dependencies live in `pyproject.toml`.

## Tests

`uv run pytest` covers the response curves (viable range, monotone rise and
fall, the two asymmetries), the growth model (both nutrients required, growth
exponential in the growth factor), the noise (reproducible under a seed,
unbiased, the requested size) and the generated CSV.

`tests/test_optimizer.py` guards the search space, including the case behind
finding 2: seed 8 draws five wells that all sit above the optimum in glutamine,
and the run has to reach it anyway. Restoring the data-derived box fails 18 of
these tests — a regression test is only worth having if you have watched it
fail on the bug it describes.

`tests/test_batch.py` pins the property a plate has to have: ten distinct wells,
spread out rather than stacked on one maximum, and the believer's invented
readings discarded rather than recorded as data.

Throughout, the optimum is located by scanning the surface rather than
hardcoded, so the tests survive a retuned surface and don't restate the answer
the optimizer is searching for.

## Next

- Tune ξ rather than guessing it. 1.5 was chosen as "comfortably above the noise
  floor" and works, but nothing here shows it is the best choice; scaling it with
  the GP's own noise estimate would be principled instead of hand-set.
- Compare acquisition functions (Upper Confidence Bound, Probability of
  Improvement) on the same harness.
- Try local penalisation against the kriging believer. The believer's weakness
  is visible in finding 3: it collapses uncertainty around points a wrong model
  likes, so a bad first round makes it confident rather than curious.
- Seed the first plate by space-filling rather than by EI. Nothing can be
  believed about a surface fitted to five wells, which is exactly when one-round
  batching fails worst.
