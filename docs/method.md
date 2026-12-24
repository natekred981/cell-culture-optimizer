# How the code works

What each module does, how the constraints are enforced, how the evaluation
harness stays blind, what the tests cover, and what would change against real
experimental data.

For the argument rather than the mechanism, read
[`explanation.md`](explanation.md); for the evidence,
[`findings.md`](findings.md). The front page is [`../README.md`](../README.md).

## How it works

**1. The stand-in for the biology (`src/simulation.py`).** Everything in this
section describes a synthetic surface, not chicken cells: the curves below were
chosen, not fitted, and the paragraph after them says so in full. Six nutrients
— glucose, glutamine,
insulin, transferrin, selenium and FGF2. Each has a response curve returning a
growth factor from 0 to 1: zero at starvation, one at that nutrient's optimum,
falling back to zero when the concentration turns toxic. The product drives 72
hours of exponential growth from 1,000 cells.

The curves differ in shape, not just in scale, and that is what makes the
surface worth searching rather than guessable. Glucose tolerates excess far
better than starvation. Glutamine is the reverse, climbing steeply from zero.
Selenite is sharply toxic just above its optimum, so selenium has much the
narrowest window; insulin has a broad plateau and is hard to overdose.

Two pairs do not act independently, so the surface does not separate into six
one-nutrient problems:

- **Transferrin × selenium.** Iron arrives on transferrin, and selenium is the
  cofactor for the enzymes that handle the resulting oxidative load. The best
  transferrin dose nearly doubles between scarce and replete selenium — you
  cannot read either nutrient off the data without the other.
- **Insulin × FGF2.** Partly redundant mitogenic pathways, blended between
  "both required" and "either will do". This one changes the height of the
  surface rather than where its peak sits.

`simulation_formula` keeps its two-argument form, with the four later nutrients
defaulting to their own optima, so the original glucose × glutamine surface is
exactly a slice through this one and every two-nutrient result in
[`findings.md`](findings.md) still holds.

The surface is synthetic: the nutrients and the mechanisms come from
serum-free media practice, but no curve was fitted to data and nothing here is
a claim about chicken cells. [`docs/simulation.md`](simulation.md) sets out
what is assumed, what is borrowed from the literature, what was measured by
probing the code, and which conclusions the surface cannot support.

**2. The panel and the lab interface (`src/panel.py`).** A `Panel` is what the
lab can put in a well: the nutrients, their units, the range it can prepare,
and the finest increment it can pipette. `TWO_NUTRIENT` is the original
problem, `SIX_NUTRIENT` the full one, and everything downstream works from a
panel rather than from hardcoded column names.

| nutrient | stands in for | range the assay can prepare | pipetting step | price |
|---|---|---|---|---|
| glucose | carbon source | 2 – 35 mM | 0.25 mM | $0.0001 / mM / L |
| glutamine | carbon and nitrogen source | 0.5 – 7.5 mM | 0.05 mM | $0.004 / mM / L |
| insulin | survival and uptake signalling (ITS) | 0 – 40 µg/mL | 0.25 µg/mL | $0.30 per µg/mL / L |
| transferrin | iron carrier (ITS) | 0 – 30 µg/mL | 0.25 µg/mL | $2.00 per µg/mL / L |
| selenium | glutathione-peroxidase cofactor (ITS) | 0 – 150 nM | 1 nM | $1e-7 per nM / L |
| FGF2 | the myoblast mitogen | 0 – 60 ng/mL | 0.5 ng/mL | $0.50 per ng/mL / L |

The first two are the `TWO_NUTRIENT` panel; all six are `SIX_NUTRIENT`. Every
column is fixed before any well is run and none of it is a peek at the answer:
ranges and steps come from what the assay can prepare, prices from a catalogue.
Each range brackets its nutrient's optimum with room either side, so the search
is never asked to extrapolate and never handed a free answer in a corner —
[`docs/simulation.md`](simulation.md) checks that by probing every edge.
Prices are order-of-magnitude stand-ins chosen so the shape is right: at the
top of the box transferrin is about $60 of a $107 litre and the sugars are
rounding errors, over a $5 basal floor for everything the search cannot touch.

`Panel.measure` wraps the true formula in 5% Gaussian noise and is the only
door to the biology. Nothing in the model, the search or the evaluation calls
`simulation_formula` directly.

**3. The starting data (`data/experiments.csv`).** A 5 × 4 factorial grid:
glucose at 2, 8, 16, 20, 35 mM crossed with glutamine at 0.5, 1.5, 4.5, 7.5 mM,
one well each, 1,000 cells seeded. The best single well is W015 (glucose 20,
glutamine 4.5) at a fold change of 11.901. No grid point sits on the optimum.

**4. The model (`src/model.py`).** The surrogate: something cheap to evaluate
that stands in for the 72-hour experiment while the search decides where to
look.

A Gaussian process is a distribution over functions. Rather than fitting
coefficients, it assumes only that formulations with similar concentrations
give similar fold changes, and the kernel says how fast that similarity decays
with distance. Conditioned on the wells already run, it returns at every point
in the box both a **predicted fold change** and a **standard deviation** — and
the second is what makes the whole method work. Near a measured well the
uncertainty is small; far from every well it widens back out to the prior. A
plain regression would give the prediction and not the uncertainty, and the
search would have no way to tell a point it knows is mediocre from a point it
has never looked at.

Three choices in the fit, each of which earns its place:

- **Matérn ν = 2.5** rather than the squared-exponential default. The RBF
  kernel assumes the response is infinitely differentiable, which is a strong
  claim about biology; Matérn ν = 2.5 assumes two derivatives. Even that is
  optimistic here — selenium's curve has a cusp at its optimum, a mismatch
  [`docs/simulation.md`](simulation.md) documents rather than hides.
- **One length scale per nutrient (ARD)**, so the fit reports how far you can
  move in each nutrient before growth changes, relative to the range it was
  varied over. With six nutrients that is a result in itself — and finding 5 is
  about how much data it takes before it is worth reading.
- **A white-noise term** for the assay, bounded below by what the assay is
  known to do. Left unbounded it fitted *zero* and interpolated noisy readings
  exactly; finding 8 is that bug and what the bound bought.

Inputs are standardized first, since the nutrients are dosed in units that
differ by three orders of magnitude and a shared kernel cannot otherwise
compare them. Targets are fold change, not raw cell count. On the 20
two-nutrient wells it fits:

```
1.32² * Matern(length_scale=[1.89, 1.03], nu=2.5) + WhiteKernel(noise_level=0.00601)
```

The ARD length scales are often read as a free answer to "which nutrients
matter": a short length scale means growth responds fast to that nutrient,
relative to the range it was varied over. Finding 5 is about how much data that
reading actually needs before it is worth anything.

**5. The acquisition function (`src/acquisition.py`).** The rule that turns a
posterior into a decision: of all the formulations the lab could prepare, which
single one is most worth the next 72 hours?

Expected Improvement answers it by asking, at each candidate point, *how much
this well is expected to beat the best result so far, counting only the cases
where it beats it at all*. A well that comes back worse than what you have
already costs nothing you have not already spent, so the downside is truncated
at zero and only the upside is averaged. With the GP supplying a mean μ(x) and
a standard deviation σ(x) at every point, that expectation has a closed form —
three lines of `scipy.stats.norm` — and it carries the explore/exploit trade
without anyone having to tune a weight:

- Where μ is high, EI is high: the model already believes in the point.
  **Exploitation.**
- Where σ is high, EI is also high, because a wide posterior gives real
  probability of a large overshoot even if the mean is mediocre.
  **Exploration.**
- Where both are low, EI is nearly zero — a place the model is confident is
  bad. Those are the points the search skips, and skipping them is the entire
  saving over a grid.

One parameter, ξ, sets the margin a candidate must clear before it counts as an
improvement at all. It exists because the assay is noisy: without it, EI chases
differences the plate reader cannot resolve, re-testing a neighbourhood it has
already measured. ξ is in fold change, the same unit as the noise, and it is
set to 1.5 — above the ±0.6 a single well carries at 5% CV. Finding 1 is what
happens when it is set below that instead, and it is the first finding for a
reason.

Two things EI is not. It is not a progress bar: its magnitude collapsing to
10⁻⁷ does not mean the run has converged, and finding 9 measures what the wells
it prices at nothing are actually worth. And it is not a batch rule: it scores
one next point, so its top ten candidates are ten neighbours of the same
maximum, which is finding 3.

**6. The acquisition search (`src/search.py`).** Finding the best point in the
box without enumerating it. A Sobol cloud locates the promising basins, then
Nelder-Mead polishes the best few. Cost grows with the number of starts rather
than with the volume of the box, so the same code runs in two nutrients and in
six — see finding 4 for why enumeration had to go.

Every candidate is snapped to a dose the lab could actually prepare
(`Panel.preparable`). That is a physical constraint rather than a numerical
one, but it matters numerically too: finding 4 covers what happened when the
search was free to propose infinitely fine distinctions.

**7. The loop (`src/optimizer.py`).** Fit the GP → maximise EI over the panel's
box → run that well → record it → refit. The box is the concentrations the
assay can prepare, fixed before the first well; see finding 2 for what happens
when it is read off the data instead. After the budget is spent, `recommend`
returns where the GP predicts the peak, **not** the best well observed. With 5%
noise the luckiest well is usually a noisy overshoot rather than the true best
point.

## What the lab can and cannot do

Textbook Bayesian optimization maximises an acquisition function over a box.
Every real constraint here is a departure from that, and each one is handled in
a different place for a different reason:

| constraint | where it lives | how it is enforced |
|---|---|---|
| Concentrations the assay can prepare | `Panel` bounds | the search box, fixed before the first well — **finding 2** |
| Doses that can actually be pipetted | `Panel.preparable` | every candidate is snapped to the lattice, in the scan and the polish — **finding 4** |
| Wells run in parallel, not one at a time | `src/batch.py` | plate selection: believer, naive, penalised — **findings 3 and 6** |
| A cost ceiling per litre | `Panel.affordable` | the feasible set the search may score, and the recommendation too — **finding 7** |
| Measurement noise | `Panel.measure`, the GP's noise term | 5% CV on every well; the noise term is bounded below by it — **finding 8** |
| A fixed experiment budget | the run itself | no stopping rule, deliberately — **finding 9** |

Three of these are worth drawing out, because they are where the textbook
answer and the lab answer differ:

**Discretisation is physical, and it is also load-bearing numerically.** No lab
pipettes to arbitrary precision, so a candidate at glucose 11.48372 mM is not a
formulation — it is a rounding error with a decimal point. Snapping every
candidate to a preparable dose is honesty about the apparatus. It turned out to
matter for a second reason: maximising EI *exactly* on a GP fitted to a handful
of noisy wells exploits the surrogate's artifacts, and the lattice the original
code happened to enumerate had been acting as an accidental regulariser.
Finding 4 is that measurement.

**Parallelism is the real constraint, not the well count.** A 72-hour culture
means ten sequential experiments is a month of bench time. Finding 3 measures
what buying calendar time costs in accuracy, and the answer — rounds of
feedback matter, plate size mostly does not, and one plate with no feedback is
where runs fail badly — is the kind of thing a lab planning a screen would want
before committing.

**The cost ceiling is exact, and that is why it is not modelled.** The usual
treatment of a constrained problem fits a second surrogate to the constraint
and multiplies EI by a probability of feasibility. Here the price list is on
the bench: `Panel.cost` is arithmetic on the recipe, known before anything is
run. So the constraint is simply the search space, with no feasibility
machinery at all. Knowing what a formulation costs says nothing about how well
it grows, so this is not a leak — and finding 7 is about why a *ratio* of the
two is a much worse idea than it looks.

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

The confirmation step is stronger than it looks, and worth stating because it
bounds what the comparisons can get wrong. `confirm` draws its 30 replicate
wells from a fixed seed, so every recommendation is graded through the *same*
standardised deviates: the grade is the true value at that point times one
shared noise factor, measured at 0.9979 across every point tried. Confirmation
noise is therefore common to all arms and cannot reorder them. Whatever else
may be wrong with a comparison here, it is not that one arm got a lucky plate —
there is one plate, and everyone is on it.
Two controls run alongside: **random search**, which spends the same budget on
uniformly random points, and **no new experiments**, which recommends from the
starting wells alone and shows what the budget actually bought.

No optimum — a concentration or the fold change at it — is quoted in this
README or in the code that searches for one. They are visible as the first
entry of each nutrient's tuple in `simulation.py` if you want to check the
optimizer's work; accuracy is reported here as distance from the peak and as
confirmed fold change instead. The tests find the peaks by scanning rather than
by hardcoding them, so they stay honest too.

## Tests

`uv run pytest` covers the response curves (viable range, monotone rise and
fall, the two asymmetries), the growth model (both nutrients required, growth
exponential in the growth factor), the noise (reproducible under a seed,
unbiased, the requested size) and the generated CSV.

`tests/test_optimizer.py` guards the search space, including the case behind
finding 2: seed 8 draws five wells that all sit above the optimum in glutamine.
That test asserts the *geometry* — build the box from the sample and the answer
is outside it before a single experiment is chosen — rather than how much the
mistake costs. The cost turned out to depend on the rest of the pipeline and
has already changed once; the geometry has not.

`tests/test_panel.py` covers the piece everything else trusts. A panel is the
only place that knows the nutrients, so a column in the wrong order would feed
glucose values into the glutamine argument and still produce plausible numbers.
It also checks that doses snap to the lattice the lab can prepare and that a
Latin hypercube stratifies every nutrient.

`tests/test_batch.py` pins the property a plate has to have: ten distinct wells,
spread out rather than stacked on one maximum, and no strategy's invented
readings recorded as data. For local penalisation it also pins the radius
estimator against a plane whose slope is known, since the argument for that
strategy is that its radius comes from the surface rather than from a constant
somebody chose, and asserts the *ordering* of the three strategies' spreads on
each panel rather than any score — finding 6 is the reason to distrust scores
as the thing to assert.

`tests/test_model.py` pins the noise floor of finding 8: that the fitted noise
never falls below what the assay does, that the GP does not interpolate its
wells, that the floor is scale-invariant and survives a degenerate screen, and
— the one that says the bound is calibrated rather than chosen — that on the
20-well grid, where the data can estimate the noise unaided, the unbounded fit
lands within 5% of the floor.

`tests/test_evaluation.py` guards the constraint the whole project rests on,
and does it by reading the module rather than its output: `src/evaluation.py`
must not import the simulator or name a peak, and must not reach it through a
plotting module either — `plot_search` and `plot_results` are allowed to see
the truth and both import the harness, so the dependency has to run one way
only. That one is asserted statically because a leaking harness is the single
failure here that no result would reveal — it does not break anything, it
flatters everything. The rest pin
finding 9's accounting, including the off-by-one that credits an EI stopping
rule with a well it never ran.

Throughout, the optimum is located by scanning the surface rather than
hardcoded, so the tests survive a retuned surface and don't restate the answer
the optimizer is searching for.

## With real experimental data

What would change if the simulator were replaced by an actual plate reader —
which is the thing this project is practice for.

**The confirmation step stops being cheap, so grading changes.** Here every
recommendation is graded on 30 fresh replicate wells, which costs nothing
because the simulator is a function call. In a lab that is a whole plate per
method per seed, and the seed-replication this project leans on — 15 to 30
independent runs of each arm — is not available at all. You get one run. That
inverts the reporting: the standard deviation and worst case, which are already
the columns treated as decisive here, would be all there is, and they would
have to be estimated from the assay's own replicate structure rather than from
re-running the search.

**Noise becomes structured, and the model has to know it.** Plate position,
passage number and batch would all need to be in the design — randomised
across conditions at minimum, and ideally carried as a nuisance term in the GP
rather than averaged over. Finding 8 is the warning: a noise term the model
fits freely will fit whatever makes the likelihood happiest, and here that was
zero. Against real data the floor would come from replicate wells on the same
plate instead of from a known CV.

**Fold change stops being the obvious objective.** Real myoblasts differentiate,
detach and die; a well with twice the cells and no myogenic potential is not
better. The measured response would likely be multi-objective — viable cell
density, viability fraction, maybe a differentiation marker — and the ratio
lesson from finding 7 applies directly: constrain what you know exactly (cost,
viability floor), model what you don't, and do not divide one by the other.

**Constraints multiply, and most are exact.** Stock solubility, how many
components can share a plate layout, shelf life once reconstituted, and the
fact that some components are only available at fixed catalogue concentrations.
All of those are known before any well is run, which — per finding 7 — means
they belong in the feasible set and not in a surrogate.

**Batch structure stops being a choice.** Here plate size is a variable to
measure; in a lab it is handed to you as 96 wells on a 72-hour cycle. Finding 3
is the measurement that would transfer most directly, but it would be run with
the lab's real layout fixed and the question narrowed to how many rounds the
project can afford.

**Start from a published medium, not from a space-filling screen.** B8 and
Beefy-9 exist and work. A real campaign optimises *around* a known-good
formulation under a budget, which is a different starting posterior and
probably a tighter box than the one used here — and would make the
"no new experiments" control a much stronger baseline than it is in this
README.

**The cold-start problem would be real.** Everything here begins from a screen
run under the same assay as the optimizer's wells. Historical lab data arrives
from different operators, passages and media lots, and deciding how much to
trust it is a modelling question this project never has to face.
