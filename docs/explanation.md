# Explaining this project

A short account of what the project does and why each piece is the way it is.
Everything here is drawn from the findings; nothing in it is new. Every number
came from a run, and [`findings.md`](findings.md) says which one.

The one thing to keep straight while reading: **the response surface is
invented.** This project makes claims about optimizers, not about chicken cells.
[`simulation.md`](simulation.md) is the accounting of what is assumed.

---

## The thirty-second version

Cultivated meat is cells grown in a tank, and the growth medium is the dominant
cost of running the tank. Finding a better formulation means searching a space
with one dimension per component, where each experiment takes 72 hours, costs
real money, and comes back noisy. That is the textbook case for Bayesian
optimization: fit a cheap probabilistic model to the wells you have, use it to
choose the single most informative well to run next, repeat.

I built that — a Gaussian process with Expected Improvement over a simulated
response surface — and then spent most of the project building the harness that
checks whether it actually works. The harness is the interesting part. It found
three separate things that raised no error, looked fine in a plot, and were
wrong, and it showed that in two dimensions the whole apparatus is a coin flip
against picking points at random. In six it wins by about two fold change.

---

## 1. The biological problem

Chicken skeletal muscle cells (myoblasts) are grown for 72 hours in a defined,
serum-free medium. The question is which formulation grows the most cells.

The medium matters because it dominates the cost of making cells, and within it
the recombinant proteins dominate again — in this project's price table,
transferrin and FGF2 are about $90 of a $107 litre, while the sugars and salts
are rounding errors. A formulation reaching the same density on less FGF2 is
worth more than almost any other improvement available.

Six components are varied: glucose and glutamine (carbon and nitrogen), the ITS
supplement (insulin, transferrin, selenium) and FGF2, the myoblast mitogen. Each
has a dose–response shape — too little starves, too much is toxic — and two
pairs interact. Transferrin delivers iron and selenium covers the oxidative load
it creates, so the best transferrin dose depends on how much selenium is there.
Insulin and FGF2 drive partly redundant pathways.

Those interactions are the reason the problem is a search problem at all. If the
six separated, it would be six one-dimensional titrations.

## 2. Why Bayesian optimization

Because the budget is tens of wells, not thousands, and the alternatives each
fail for a reason this project can show rather than assert:

- **One factor at a time** is the cheapest design and is wrong exactly when
  components interact. Here, starve the selenium and transferrin's whole curve
  flattens — so the answer depends on the order you tested in.
- **Full factorial** is correct and exponential. Five levels of six components
  is 15,625 wells. Nobody runs that.
- **Random or space-filling screening** is a serious baseline, and it is the
  control in every comparison here rather than a straw man.

Bayesian optimization is what spends a small budget *adaptively*. It fits the
problem because experiments are expensive, the response is reasonably smooth in
continuous inputs, there is no gradient to follow, and the dimension is tens
rather than thousands.

The honest version of the case is dimensional. On two nutrients the optimizer
beats random search by +0.206 ± 0.274 fold change over 30 seeds and *loses* on
16 of them — a coin flip. On six it is +2.094 ± 0.427, winning 13 of 15. The
reason to reach for this machinery is that real media have tens of components,
not two.

## 3. Why a Gaussian process

The surrogate has to do something unusual: give calibrated uncertainty from a
few dozen points. That requirement rules out most of the alternatives before
accuracy is even discussed — a neural network needs data this problem will never
have, and a random forest's uncertainty is an ensemble artifact that does not
extrapolate smoothly between sparse points.

A GP is a distribution over functions. Conditioned on the wells already run it
returns, at every point in the box, a predicted fold change **and** a standard
deviation. The second is what makes the search possible: without it there is no
way to distinguish a point the model knows is mediocre from one it has never
looked at. It is also closed-form and cheap at this data size, where the cubic
cost in observations is irrelevant.

Three choices inside it:

- **Matérn ν = 2.5** rather than the RBF default, because infinite
  differentiability is a strong claim about biology. Even this is optimistic:
  selenium's curve has a cusp at its optimum, which the model cannot represent.
- **One length scale per nutrient (ARD)**, which reports how far you can move in
  each component before growth responds.
- **A white-noise term** for the assay, bounded below — see §5, which is where
  this one earned its place.

## 4. How Expected Improvement works

EI asks, at each candidate point: *how much would this well beat the best result
so far, counting only the cases where it beats it at all?* A well that comes
back worse costs nothing already spent, so the downside is truncated at zero and
only the upside is averaged. With a GP supplying μ(x) and σ(x) that expectation
has a closed form.

The trade-off falls out of the formula rather than being tuned into it. EI is
high where μ is high — the model already believes in the point — and also high
where σ is large, because a wide posterior leaves real probability of a large
overshoot. Where both are low it is near zero, and skipping those points is the
entire saving over a grid.

One parameter, ξ, sets the margin a candidate must clear to count as an
improvement. It exists because of noise, and setting it badly is the first
finding in the project: at ξ = 0.01, sixty times below what a single well can
resolve, the optimizer scores 11.656 against random search's 11.817. It spends
its budget re-testing a neighbourhood it has already measured. At ξ = 1.5, above
the noise, it reaches 11.968.

## 5. Noise and uncertainty

Three separate places, and they are easy to conflate:

**In the assay.** Every well carries 5% CV, which at a fold change of 12 is
about ±0.6 — larger than most of the differences being chased.

**In the grading.** A recommendation is confirmed on 30 replicate wells,
averaged, which shrinks the noise by √30 to roughly 1%. All arms are graded
through the same fixed seed, so confirmation noise is common to every arm and
cannot reorder them.

**In the model.** This is where the expensive mistake was. The GP's noise term
was fitted freely by marginal likelihood, and on the six-nutrient panel it fitted
*zero* — in 16 screens out of 16. With thirty wells in six dimensions every
point is far from every other, so all the scatter can be explained as signal, and
the likelihood prefers that. The posterior then passed exactly through every
noisy reading: the model had decided the assay was perfect.

The fix is a floor rather than a fixed value — the noise may be anything the data
support, but not less than the instrument is known to produce. The assay's CV is
known before any well is run, the same kind of fact as a price. It is calibrated
rather than chosen: on the twenty-well two-nutrient grid, where the data *can*
estimate the noise unaided, the free fit had already landed within 1.3% of the
floor.

What it bought: the six-nutrient mean did not move at all (+0.005 ± 0.502) but
the worst run over sixteen seeds went from 3.063 to 7.629. For a lab that runs a
recommendation once, the worst case is the number that matters.

One more place uncertainty shows up: the final recommendation is the **maximum
of the posterior mean**, not the best well observed. At 5% noise the luckiest
well is usually a noisy overshoot.

## 6. Constraints and costs

Four constraints, each handled where it belongs:

- **The box** is the concentrations the assay can prepare, fixed before the first
  well. Deriving it from the data instead — "search where you have data" — was a
  bug that could put the optimum *outside* the search space before a single
  experiment was chosen.
- **Preparable doses.** Candidates snap to what a pipette can make. This is
  physical honesty, and it turned out to matter numerically too: maximising EI
  exactly on a GP fitted to a few noisy wells exploits the surrogate's artifacts.
- **Plates.** A 72-hour culture means sequential experiments cost a month of
  bench time, so wells are chosen in parallel. What is scarce is rounds of
  feedback, not wells: five rounds of two matches the fully sequential loop,
  while committing the whole budget to one plate nearly quadruples the standard
  deviation.
- **Cost.** `Panel.cost` is exact arithmetic on the recipe, known before anything
  is run.

That last point is the one worth dwelling on in conversation. Because price is
known exactly, it should constrain the search rather than enter the objective.
The tempting thing is to maximise growth per dollar directly — and it fails
completely, returning formulations that confirm at 1.590 fold change and losing
on its own metric on 16 seeds of 16. The reason is structural: a ratio puts the
model's least-constrained region in the denominator. Cheap formulations are
under-explored precisely because they are uninteresting, so the posterior there
reverts to the screen average, and dividing a wrong mean by a small price
produces a believed value no real formulation reaches.

Replace the ratio with a ceiling — maximise growth subject to cost ≤ $B — and
model error stays additive. At a $30 ceiling it reaches 0.212 fold change per
dollar against the unconstrained search's 0.173, and beats the search that
optimises value directly by +0.197 ± 0.033 over 15 of 16 seeds. Constrain what
you know exactly, model what you don't, and never divide one by the other.

## 7. How it was evaluated

The harness is the deliverable, and its one hard rule is that it cannot see the
answer. `evaluation.py` never imports the simulator and never names an optimum;
it grades a recommendation the way a lab would, by running replicate wells
through the same noisy door every other well goes through. That is enforced by a
test that reads the module's imports, because a leaking harness is the one
failure here that no result would reveal — it does not break anything, it
flatters everything.

Every comparison holds the arms to identical starting wells, the same budget and
the same recommendation step, so the only difference is how each chooses. Two
controls run in every one: **random search** on the same budget, and **no new
experiments**, which recommends from the starting screen alone and says what the
budget actually bought.

The conventions matter as much as the mechanism: 15 seeds minimum and 30 when a
comparison is close, differences reported paired with a standard error, and
standard deviation and worst case reported alongside the mean — because a lab
runs a recommendation once and does not average over parallel universes. 117
tests cover the pieces underneath.

## 8. What the results taught me

**Three bugs raised no error and looked fine in a plot.** A search box inferred
from the data could exclude the answer. A batch function's docstring claimed an
equivalence it did not have, so the baseline every other row was read against was
not the thing it claimed to be. And the GP quietly decided the assay was
noiseless. None would have been visible without controls and a blind grader.

**Numbers go stale silently.** The search-box bug cost 2.5 fold change when it
was found and 0.09 when re-measured later, because other work had improved
experiment placement in the meantime. Same bug, same test, different world. The
cost of a bug is a property of the system around it.

**The honest result is often smaller than the first one.** Bounding the model's
noise overturned three earlier findings, two of them in the direction that made
the earlier work look less impressive. An audit later removed a "twelvefold"
headline because its denominator was not distinguishable from zero.

**Dimension is the argument, not the algorithm.** Two nutrients is a coin flip
against random search. That is not a disappointing result to hide; it is the
finding that says what this method is actually for.

**Textbook advice is a hypothesis about your surface.** Batch-BO methods exist to
stop plates clustering, and the motivation strengthens with dimension. Here the
opposite held: in six nutrients the spreading strategies *lost* to naive top-k,
which has no diversity mechanism at all, because three-quarters of that box
grows below half the best and spreading out spends a plate in dead volume. A
later attempt to fix the spread by fitting the radius to the data produced the
tightest plate of the three and lost by more — a penalty controls how far a pick
moves, never which way.

**An acquisition function is not a progress bar.** EI collapses by six orders of
magnitude over a run, which looks exactly like convergence and invites a stopping
rule. It is not: in six nutrients the correlation between EI and the gain still
left on the table is *negative* (ρ = −0.155), and every stopping rule tested lost
to simply spending the budget. EI is scored against the best observed well; the
deliverable is the posterior maximum, and those come apart precisely when noise
is large.

## 9. What remains limited

- **The surface is invented.** Peak locations, curve shapes and the premise that
  growth factorises are all assumption. No claim here is about chicken cells.
- **The noise flatters the method.** It is independent, Gaussian and stationary.
  Real plates have edge effects, batch variation, operator differences and drift
  — all correlated, so averaging replicates would not shrink them.
- **Nothing dies.** A growth factor of zero returns exactly the cells seeded. A
  real bad well is informative in a way a flat one is not.
- **One reading, one time point.** No growth curve, no depletion, no waste.
- **Prices are a shape, not a price list**, and finding 7's conclusions have not
  been tested against a second table.
- **Six components is still small**, and a GP with ARD may not be the right
  surrogate at thirty.
- **Several comparisons are unresolved** at the seed counts used, and the README
  says so each time rather than rounding them into wins.
- **One objective.** Real myoblasts differentiate and detach; a well with twice
  the cells and no myogenic potential is not better. The real problem is
  multi-objective and this is not.

What the project does support is everything it claims: that an exploration margin
set below the noise floor makes EI lose to random search, that a search box
inferred from data can exclude the answer, what rounds of feedback are worth
against plate size, how the advantage over random search changes with dimension,
why a ratio objective breaks where a constraint does not, and that a model left
to fit its own noise will happily decide the assay is perfect.
