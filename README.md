# Cell Culture Optimizer

Find the medium formulation that makes chicken skeletal muscle cells
(myoblasts) grow best, using as few experiments as possible.

Wet-lab experiments are slow and expensive, so a **simulator** stands in for the
lab: hand it a formulation and it returns a noisy cell count after 72 hours.
A Gaussian process models the response surface and Expected Improvement picks
which wells to run next. Two problems share the machinery — glucose × glutamine,
where the whole surface can be drawn and checked by eye, and a six-nutrient
serum-free formulation (adding insulin, transferrin, selenium and FGF2) where
it cannot.

The interesting part isn't the model — a GP with Expected Improvement is
textbook. It's what the evaluation harness found once the optimizer was
measured against controls instead of assumed to work: two bugs that raised no
error and looked fine in a plot, then what happens when a lab runs wells in
parallel, what changes when the problem stops being two-dimensional, and what
happens when the objective stops being growth and starts being growth per
dollar — which is the question anyone paying for the medium is actually
asking, and the one where the obvious formulation fails hardest.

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
| ξ = 0.01 | 11.668 | 0.685 | 10.363 | 2 of 15 | 5.28 mM |
| **ξ = 1.5** | **12.232** | **0.164** | **11.737** | **0 of 15** | **3.05 mM** |
| random search | 11.815 | 0.767 | 10.077 | 0 of 15 | — |
| no new experiments | 7.200 | 3.606 | 1.639 | — | — |

At ξ = 0.01 the optimizer is barely distinguishable from picking points at
random — 11.668 against 11.815, and behind on the mean. All that machinery, and
it does not beat a random number generator. Raising ξ above the noise floor is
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

**The win is as much in the variance as in the mean.** At ξ = 1.5 the mean
improves by 0.42 over random search, and the standard deviation falls by a
factor of five, from 0.77 to 0.16; the worst run rises from 10.08 to 11.74. A
lab runs the recommendation once; it doesn't get to average over fifteen
parallel universes, so reliability matters more than the average.

**Five seeds were not enough to see any of this.** An earlier run at 5 seeds
showed no variance gap at all and ranked the methods differently. Five samples
cannot estimate a standard deviation, and the standard deviation turned out to
be the whole story.

## Finding 2: the search box was inferred from the data, so it could exclude the answer

With ξ fixed, runs still turned up recommendations sitting hard against the
edge of the search box, and those runs were the worst cases. The acquisition
function turned out not to be at fault.

`build_grid` used to take the candidate box from the min and max of the wells
observed so far. That reads as harmless — search where you have data — but the
box is then a property of the *sample*, not of the experiment. Starting from 5
wells drawn out of 20, it collapsed:

| seed | glucose box | glutamine box | optimum inside? | recommended | miss |
|---|---|---|---|---|---|
| 8 | 8.0–35.0 | **4.5–7.5** | **no** | (21.5, 4.50) | 2.8 mM |
| 10 | **2.0–16.0** | 1.5–7.5 | **no** | (16.0, 3.95) | 2.7 mM |
| 13 | 2.0–20.0 | 0.5–7.5 | on the rim | (20.0, 3.30) | 1.4 mM |

Seed 8 drew five wells that all had glutamine at 4.5 mM or above, so the box
started above the optimum and the optimizer could not reach it at any point in
the run — note the recommendation pinned to exactly 4.50, the nearest the box
allows. Pressing against the wall was the correct response to the question it
was asked. The optimizer was not failing to find the answer; the answer had
been excluded from the search.

The fix is one line of intent: the box is the range of concentrations the assay
can prepare, fixed before any well is run, and it comes from the experimental
design rather than from the data. Recommendations pinned to a wall go from 3 of
15 to **0 of 15**.

**The honest size of this one has shrunk.** When it was found, the collapsed box
was doing real damage — the worst run scored 8.67 against 11.19 with the box
fixed. Re-measured against the current pipeline, the same bug costs 12.144
versus 12.232, barely more than a tenth of a fold change. The later work
(finding 4's preparable-dose constraint in particular) placed experiments well
enough that a cramped box stopped mattering much.

That is worth saying plainly rather than quietly keeping the better-sounding
old numbers: **the cost of a bug depends on the rest of the system**, and a
fix's measured value can evaporate when something else improves. The structural
problem is unchanged — seed 8 still cannot reach its answer — and it would bite
hard again on a screen that happened to sit further from the optimum. But the
number that made it look urgent was a property of the pipeline it was found in.

The fix also helped every arm, not just the Bayesian one — random search was
drawing from the same collapsed box. That is the argument for having controls
at all: a bug in shared infrastructure moves every number, and without a
baseline moving alongside it you would read the change as a property of your
method.

## Finding 3: what matters is rounds of feedback, not experiments

The loop above picks one well, runs it, refits, and picks again. No lab works
that way. A 72-hour culture means ten sequential experiments is a month of bench
time, so wells go onto a plate and run in parallel — and then the question is
not "what is the best next well?" but "what are the best ten wells, chosen
before any of them is run?"

Expected Improvement cannot answer that. It scores a *single* next point, so
its top ten candidates all sit around the same maximum: the score has no way to
know the first nine are already spoken for. In practice they land in a band
rather than on a point — the candidates come from a Sobol cloud, not a dense
lattice — but it is still one region of the box measured ten times.

`src/batch.py` uses the **kriging believer** instead. After choosing a point it
adds that point to the model as if it had already been run and returned exactly
what the model predicts. The invented reading moves nothing the model believes
about the mean, but it collapses the uncertainty around that point, so the next
pick has to look elsewhere. The lies are never run and never recorded.

Every row below spends exactly 10 experiments on identical starting data over
30 seeds. The only difference is how many times the model sees results and
reacts before committing the rest:

| layout | mean | std | worst | plate spread | lab days |
|---|---|---|---|---|---|
| 10 rounds of 1 | 12.140 | 0.385 | 10.350 | 0.386 | 30 |
| 5 rounds of 2 | 12.042 | 0.433 | 10.301 | 0.384 | 15 |
| 2 rounds of 5 | 11.841 | 0.646 | 10.350 | 0.421 | 6 |
| 1 round of 10, naive | 11.598 | 1.160 | 6.916 | **0.220** | 3 |
| 1 round of 10 | 11.368 | 1.726 | 4.079 | 0.434 | 3 |
| 2 rounds of 5, naive | 11.251 | 2.422 | 1.591 | **0.249** | 6 |

Spread is the mean distance between the wells on a plate, as a fraction of the
box, so it means the same thing whichever nutrients are involved.

The first row is not merely similar to the sequential loop, it *is* the
sequential loop — `batch_size=1` runs the same code path and chooses the same
wells, which `test_one_well_at_a_time_is_the_sequential_loop` pins down. Run
both at the same seed count and they agree to three decimals. This table uses
30 seeds and finding 1 uses 15, which is the whole of the difference between
12.140 here and 12.232 there.

**Feedback is the scarce resource, not wells.** Across the believer layouts the
experiments are held fixed and performance still falls monotonically as rounds
are removed — 12.140 to 11.368 — while the standard deviation grows 4.5×. What
the sequential loop was buying was never the ten measurements; it was the nine
chances to change its mind.

**But most of that is recoverable cheaply.** Two wells per round keeps 99.2% of
sequential performance for half the calendar time; five per round keeps 97.5%
for a fifth of it. For a real lab that trade is worth making, and it is the kind
of question this harness exists to answer.

The naive rows do not follow that ordering — two rounds score below one — but
their standard deviations are 1.2 and 2.4 against gaps of a few tenths, so no
ordering among them is resolved at 30 seeds. The monotone claim is about the
believer layouts, and only those.

**The kriging believer does what it was built to do, and it doesn't show up in
the score.** It spreads a plate about 1.9× wider than naive top-k — 0.42 against
0.22 — which is a large and perfectly reproducible difference in the plates
themselves. It does not become a difference in outcome. Naive leads by
0.231 ± 0.322 at ten wells per plate, yet wins only 13 of 30 seeds; the
believer leads by 0.590 ± 0.426 at five, where the seeds split evenly. Neither
difference reaches twice its standard error, and they point opposite ways,
which is what a non-result looks like.

So the clustering argument is sound, visible in the plates, and unsupported as
a claim about results at this budget. It is tempting to pick whichever row
favours the method you built and quote that one. The two rows disagree, and at
this many seeds neither is distinguishable from no effect at all.

What would settle it is a problem where crowding actually costs something. Six
nutrients turned out to settle it in the opposite direction — see finding 4.

**Committing wells without feedback is where it gets dangerous.** The three
worst numbers in this project are all in the table above. The mechanism is visible in the
runs that produce them: five starting wells land in a low-growth corner, the GP
fitted to them puts the peak in that corner, and with no feedback the whole
plate is committed there. Nothing comes back to correct it until the budget is
gone. Batching doesn't just cost accuracy on average; it removes the mechanism
that recovers from a bad start.

### Two bugs were holding this table up

Every number above moved when `src/batch.py` was fixed, bar one, and both
faults were the same kind: code that claimed an equivalence it did not have.

The exception is the one-round believer row, which could not have moved: with a
single round the old and new seed offsets are both zero, and that path already
snapped its candidates. It is the control this section did not plan for — the
one row the fix had no way of reaching, and did not.

`run_batch_optimization`'s docstring said `batch_size=1` reproduced the
sequential loop. It did not — the two paths seeded the acquisition search
differently (`seed + 100 * round` against `seed + iteration`), so the baseline
every other row is read against was not the sequential optimizer but a near
relative of it. In two nutrients the two agreed in aggregate, which is exactly
why it survived so long; in six they diverged, one seed scoring 6.26 against
11.31 on identical starting data.

The naive strategy returned raw Sobol points while the believer went through
`maximise`, which snaps to preparable doses. So every believer-versus-naive
number was a comparison between two different candidate pools, and the
constraint finding 4 argues is load-bearing was being applied to one arm only.

Both are now pinned by tests that were watched failing first. What changed:
the believer layouts shifted by a few hundredths, the naive rows moved much
more, and finding 4's six-nutrient result survived at slightly higher
confidence (12 of 16 seeds rather than 11). What did not change: anything
outside `batch.py`. Findings 1, 2 and 5, and finding 4's comparison against
random search, re-ran identical to the digit, which is the check that says the
fix went where it was supposed to.

The conclusions here held. The reason to write this down anyway is that the
table looked completely reasonable for as long as it was wrong, and the thing
that caught it was a number from a *different* experiment that didn't line up.

## Finding 4: the advantage over random search is a function of dimension

Two nutrients is a gentle problem. Ten experiments spent at random cover a
rectangle well enough that random search is a respectable control — it loses to
Bayesian optimization by 0.42 fold change, which is real but hardly a reason to
build anything.

Six nutrients is the problem the literature actually works on, and it is a
different animal. The same budget covers a vanishing fraction of the space,
nothing can be read off one nutrient at a time because the surface does not
separate, and the narrow nutrient (selenium) is easy to miss entirely.

Thirty wells of a space-filling screen, then thirty more experiments, 8 seeds:

| method | mean | std | worst |
|---|---|---|---|
| bayesian | 9.893 | 1.350 | 7.587 |
| random | 7.898 | 1.636 | 5.910 |
| no new experiments | 5.768 | 2.539 | 1.017 |

**The gap over random search goes from 0.42 to 1.99 — nearly fivefold — for the
same machinery on a harder problem.** That is the honest case for Bayesian
optimization: in two dimensions it is a marginal improvement that a careful
grid would match, and the reason to reach for it is that real media have tens
of components, not two.

Note that nobody here gets near what the two-nutrient runs reach. Sixty wells
in six dimensions is not enough to find the optimum of this surface — it is
enough to get most of the way, which is what a real screen is for.

### The believer's spreading is a two-nutrient luxury

Finding 3 left the kriging believer unproven: it spread plates 1.9× wider than
naive top-k and that never became a better score. Six nutrients was supposed to
be where the clustering it prevents finally costs something.

It is the opposite. Thirty wells on one plate, 16 seeds, paired on identical
starting data:

| strategy | mean | std | worst | plate spread |
|---|---|---|---|---|
| naive top-k | **7.260** | 2.228 | 2.648 | 0.295 |
| kriging believer | 4.524 | 2.722 | 1.058 | 0.554 |

Naive wins 12 of 16 seeds and the paired difference is −2.74 ± 0.97. The
believer is not merely unproven in six dimensions; it is clearly worse. This is
the one believer-versus-naive comparison in the project that is not a
non-result, and unlike finding 3's it is nearly three standard errors wide.

The reason is that spreading out is only free when the space is worth covering,
and in six nutrients it is not. Nutrient effects multiply, so a well with any
one nutrient starved or toxic grows barely at all. Sampling the box uniformly:

| | median growth factor | below 10% of the best | below 50% |
|---|---|---|---|
| 2 nutrients | 0.713 | 0.3% | 28% |
| 6 nutrients | 0.296 | 11% | 77% |

Three-quarters of the six-nutrient box grows below half the best, against a
quarter in two. A strategy that deliberately pushes wells apart spends most of
a plate in that dead volume. Crowding around the model's believed optimum —
the behaviour the believer exists to prevent — keeps wells where growth is,
and from a screen that small, staying in the live region beats mapping the box.

**This inverts the usual advice.** Batch-BO methods are motivated by the
redundancy of naive top-k, and that motivation gets more compelling as
dimension rises, since there is more space to cover. Here the opposite holds,
because what rises with dimension is not just the space but the fraction of it
that is useless. Which effect wins is a property of the surface, not of the
algorithm, and it is cheap to measure and easy to assume.

The believer is still the default in `src/batch.py`, since it is level in two
nutrients and that is the problem the module was written for. Whether to keep
it there is a real open question, and finding 3's layouts are the way to ask it
of any new panel. Finding 6 tried to settle it by fitting the spread to the
panel instead of choosing one, and found that the spread was not the variable
that mattered.

### Enumeration had to go, and that cost something

The two-nutrient loop scored a 120 × 120 grid and took the argmax. The same
resolution over six nutrients is 120⁶, about three trillion candidates, so the
grid was replaced with a Sobol cloud plus local polishing.

Switching cost accuracy, which was not expected. Same code, same seeds, 30 of
them, only the maximiser swapped:

| maximiser | mean | std | worst |
|---|---|---|---|
| 120 × 120 lattice | 12.150 | 0.345 | 11.177 |
| Sobol + Nelder-Mead | 11.793 | 1.084 | 7.343 |

Random search scored identically under both (11.747 vs 11.746), so the
difference was in where experiments landed, not in how they were graded. And
the continuous search was not failing: it was finding *higher* EI than the
lattice did. Maximising the acquisition function exactly, on a GP fitted to a
handful of noisy wells, exploits the surrogate's artifacts. The lattice had
been an accidental regulariser.

The fix is to make the discretisation deliberate and physical rather than
accidental. No lab can pipette to arbitrary precision, so every candidate is
now snapped to a dose that could actually be prepared — 0.25 mM for glucose,
1 nM for selenium, and so on. That recovers the lost ground (12.140, std 0.385)
and scales to any number of nutrients, because it constrains the resolution of
the search without enumerating it.

## Finding 5: finding a good formulation and learning what matters are different problems

A GP with one length scale per nutrient appears to hand you a free answer to
"which nutrients matter": a short length scale means growth responds sharply to
that nutrient. It is tempting, and from a screen the size you would actually
run, it is close to worthless.

Ranking the six nutrients by true influence gives selenium, glutamine, glucose,
transferrin, FGF2, insulin. How often does the GP's ARD ranking recover that,
over 20 independent screens?

| wells in the screen | top nutrient correct | whole order correct |
|---|---|---|
| 30 | 40% | 23% |
| 60 | 80% | 41% |
| 120 | 80% | 46% |
| 240 | 100% | 61% |

At 30 wells it identifies the single most important nutrient 40% of the time —
better than the 17% you would get by guessing, and nowhere near a result you
would put in a paper. Several of the fitted length scales rail at the
optimizer's bounds, which is the model saying "no information" in a way that
looks like a number.

**And 30 wells is already enough to optimize well.** The run above beats random
search comfortably from that same screen. So the two questions need different
amounts of data, and the optimizer makes its own question easier while making
the other one harder: it concentrates its wells near the optimum, which is
precisely the wrong design for estimating global sensitivity.

If a collaborator wants to know which components matter, that is a screening
experiment with its own design, not a by-product of optimization. The
`relevance_ranking` helper reports how often independent screens agree on the
top nutrient, so the ranking arrives with the number that says whether to
believe it.

## Finding 6: the plate's spread was the wrong thing to blame

Finding 4 explains the believer's six-nutrient loss by dead volume: it spreads
wells into a box that is mostly barren, where naive top-k crowds them around
the believed peak and stays where growth is. The obvious repair is to stop
spreading by a fixed amount. Local penalisation
([González et al., 2016](https://proceedings.mlr.press/v51/gonzalez16a.html))
does that: instead of collapsing uncertainty, it damps the acquisition inside a
ball around each chosen point, of radius

    r_j = (M − μ(x_j)) / L

with `L` the steepest slope on the fitted surface and `M` the best fold change
believed so far. Both are read off the data — `L` from the largest gradient
norm of the GP posterior mean over a Sobol cloud, in fractions of each
nutrient's range — so the radius is estimated per panel rather than set.

The formula adapts in exactly the two ways finding 4 asks for. A steep surface
gives a large `L` and small radii, so wells pack together where growth falls
away fast. And a pick already predicted near the top gets a *small* radius,
since from there a short step leaves its own peak; the mediocre picks, which
are the ones worth getting away from, are the ones excluded widely.

**It works as designed and loses anyway.** One plate holding the whole budget,
paired on identical starting wells:

Two nutrients, one plate of 10 from 5 starting wells, 30 seeds:

| strategy | mean | std | worst | plate spread |
|---|---|---|---|---|
| naive top-k | 11.598 | 1.160 | 6.916 | 0.220 |
| local penalisation | 11.364 | 1.560 | 6.746 | 0.339 |
| kriging believer | 11.368 | 1.726 | 4.079 | 0.434 |

Six nutrients, one plate of 30 from a 30-well screen, 16 seeds:

| strategy | mean | std | worst | plate spread |
|---|---|---|---|---|
| naive top-k | **7.260** | 2.228 | 2.648 | 0.295 |
| local penalisation | 5.112 | 2.654 | 1.248 | 0.227 |
| kriging believer | 4.524 | 2.722 | 1.058 | 0.554 |

Two nutrients is a three-way tie, as comparisons on that panel usually are:
penalisation runs −0.234 ± 0.295 against naive and wins 14 of 30 seeds, well
inside two standard errors, and the believer sits at −0.231 ± 0.322. Six
nutrients is a loss, not a non-result: −2.148 ± 0.945, winning 4 of 16. It
beats the believer by about half a point, and that much is inside the noise.

The controls say this is the method and not the plumbing. Adding a third
strategy moved nothing: on the same 16 seeds the believer and naive rows came
back at 4.524 and 7.260, and their paired difference at −2.736 ± 0.966 with
naive winning 12 of 16, every figure identical to finding 4's. Random search
(7.514) and recommending from the screen alone (6.100) bracket the plate
strategies where that finding leaves them.

### Why the diagnosis was wrong

The radius did what it was supposed to. **Penalisation produced the tightest
plate of the three in six nutrients — 0.227 against naive's 0.295 — and still
lost by two fold change.** The mechanism fired, the spread contracted, the
score did not follow. That is the useful part: it separates two things finding
4 had bundled together.

What is on the plates says where it goes wrong. Every number here is read off
wells that were actually run:

| six-nutrient plate of 30 | spread | mean well | best well | wells below ½ the screen's best | wells beating the screen |
|---|---|---|---|---|---|
| naive top-k | 0.295 | 4.163 | **8.364** | 36% | 17.1% |
| local penalisation | 0.227 | 3.058 | 5.309 | 63% | 13.5% |
| kriging believer | 0.554 | 1.612 | 5.608 | 89% | 2.9% |

Penalisation gives the tightest plate and the second-deadest one. Nearly
two-thirds of its wells grow below half of what the starting screen had
already found, against a third of naive's, and its best well is no better than
the believer's from a plate 2.4× wider. A tight cluster in the wrong place.

The reason is that **a penalty controls how far a pick moves, never which way.**
Pushing the acquisition down around each chosen point is the entire idea, so
every pick after the first lands somewhere the model likes less than where it
wanted to go; the radius only sets the size of the demotion. Naive top-k, which
has no diversity mechanism at all, keeps all thirty wells at the top of the EI
ranking and therefore on the ridge. In six nutrients the nutrient effects
multiply, so a modest step off that ridge taken in several coordinates at once
collapses growth — near in distance is not near in growth, and shrinking the
radius does not fix a direction problem.

So finding 4's conclusion survives and its explanation does not. The believer
loses in six nutrients, but not because it spreads too far; it loses because
any deliberate spreading pays in growth for diversity the recommendation never
cashes in. Dead volume is what makes that exchange rate bad, and it is still
worth measuring before choosing a plate strategy — but it predicts the cost of
diversity, not the cost of a distance.

**What would change this.** A diversity mechanism that moves along the ridge
rather than away from it — penalising in the GP's own ARD-scaled metric, or
constraining picks to a predicted-growth floor and diversifying only within it
— is untested here and is not what was measured. The negative result is about
the distance-based family, at this budget, on this surface.

`src/batch.py` keeps all three strategies; `strategy="penalised"` is available
and is not the default anywhere. Both tables in this finding come from
`uv run python -m src.evaluation` — the scores from `compare_batching` over
`strategy_layouts`, on both panels, and the plate contents from
`plate_contents`, which exists because this finding needed a measurement that
`spread` could not give.

## Finding 7: the best way to optimise a ratio is not to optimise the ratio

Everything above maximises growth, which is not what a medium is chosen for.
Media dominates the cost of making cells, and recombinant proteins dominate
media, so the question a process group actually asks is how much growth a
litre buys. `Panel` now carries a price per nutrient and `Panel.cost` turns a
formulation into dollars per litre — exactly, before anything is run, because
cost is arithmetic and only the biology is uncertain.

The prices are order-of-magnitude stand-ins the way the response surface is,
set so the *shape* matches the thing the literature argues about least: at the
top of the six-nutrient box, transferrin is about $60 of a $107 litre, FGF2
$30, insulin $12, and glucose, glutamine and selenium together under five
cents, over a $5 basal floor. Two nutrients spans $5.00 to $5.03 — a 0.6%
range, so costing that panel is arithmetic with nothing to decide. Measured
rather than assumed: cost-aware search there runs +0.015 ± 0.095 fold change
against the plain loop over 30 seeds, winning 16. A null, as it should be.

**The obvious metric is wrong twice, and the first way is easy.** Fold change
counts the cells you seeded as output, so `fold / cost` scores a medium
nothing grew in at one over the basal price. The first version of this
recommended an empty $5.01 litre at a fold change of 1.026. What is being
bought is the increase, so value is `(fold − 1) / cost`.

### The second way is not easy, and it is the finding

Fixing the numerator does not save it. Six nutrients, 30-well screen, 30
experiments, 16 seeds:

| method | fold | std | $/L | growth per $ |
|---|---|---|---|---|
| bayesian (growth only) | **9.395** | 2.051 | 50.01 | 0.175 |
| random | 7.514 | 1.772 | 54.81 | 0.129 |
| no new experiments | 6.100 | 2.164 | 60.67 | 0.090 |
| cost-aware (maximises value) | 1.941 | 1.640 | 23.75 | **0.032** |

The cost-aware search loses on its own metric, −0.142 ± 0.021 paired against
plain EI, winning 1 seed of 16. Not a trade of growth for thrift — a failure.
Recommending by value from the screen alone collapses the same way (fold
1.018), so it is the objective and not the loop.

What the model believes at the point it recommends, against what the wells
then say:

| seed | screen mean fold | GP at its pick | measured there | $/L |
|---|---|---|---|---|
| 0 | 2.283 | 3.696 | 1.023 | 6.52 |
| 1 | 2.697 | **8.493** | 1.005 | 5.02 |
| 2 | 2.352 | 5.828 | 1.005 | 5.01 |
| 5 | 2.560 | 4.498 | 1.031 | 6.03 |

Every pick is in the cheap corner and nothing grows in any of them. A 30-well
screen constrains almost nothing in six dimensions, so the posterior mean out
there reverts toward the screen average of about 2.5 — and dividing that by $5
instead of $50 multiplies the error by ten. Seed 1 believes 1.49 growth per
dollar where the true best is near 0.22: a sevenfold illusion, not a near miss.

**A ratio objective puts the model's least-constrained region in the
denominator.** Cheap formulations are under-explored precisely because they
are uninteresting, and EI cannot rescue it, because the error is in the mean
and the whole cheap region looks good at once. Plain EI never meets this,
since an additive error stays additive.

### A ceiling instead of a ratio

So let price decide which formulations may be *scored* and keep it out of the
objective entirely: maximise growth subject to cost ≤ B. Unlike the
constrained Bayesian optimization in the textbooks there is no second
surrogate and no feasibility probability, because the price list is on the
bench — the constraint is exact, so it can simply be the search space. Model
error stays additive. Same 16 seeds:

| ceiling | fold | std | worst | $/L | growth per $ |
|---|---|---|---|---|---|
| none | 9.395 | 2.051 | 3.063 | 50.01 | 0.175 |
| ≤ $50 | 8.851 | 2.514 | 3.041 | 43.12 | 0.181 |
| ≤ $50, random | 6.644 | 1.989 | 2.116 | 44.02 | 0.131 |
| ≤ $30 | 6.216 | 3.278 | 1.798 | 27.18 | **0.188** |
| ≤ $30, random | 4.430 | 2.665 | 0.998 | 28.26 | 0.126 |
| ≤ $15 | 1.341 | 0.407 | 0.998 | 13.22 | 0.024 |
| ≤ $15, random | 1.599 | 0.603 | 0.998 | 14.28 | 0.041 |

Every ceiling has its own random control drawn from the same feasible set; a
constrained arm read against an unconstrained baseline would be a handicap
rather than a comparison.

**At $50 the ceiling is nearly free.** It gives up 0.544 ± 0.778 fold change
against no ceiling — inside two standard errors, so not a measurable loss —
for a 14% cheaper medium, and it still beats budgeted random by 2.207 ± 0.663
over 13 of 16 seeds.

**At $30 it buys the best value in the project, 0.188 per dollar, and the
unconstrained growth search is not close at 0.175.** Against the search that
optimises value directly it is +0.156 ± 0.026, winning 15 of 16 seeds: about
six times better on the ratio, from the method that refuses to optimise it.
That is the finding. Constrain the thing you know exactly; model the thing you
don't; never divide one by the other.

**At $15 there is nothing to find.** No formulation under that ceiling grows
anything (every arm sits near fold 1.0), and Bayesian optimization loses to
random by 0.258 ± 0.190 — inside two standard errors, so a non-result, but
there is plainly no advantage to be had. A budget below what the biology needs
turns a search problem into an empty one, and the optimizer has no way to say
so except by failing. Worth knowing before reading a frontier: the gap over
random is also a non-result at $30 (+1.786 ± 1.132, 9 of 16), so only the $50
ceiling shows the advantage clearly.

The honest caveat is that the ceilings are only meaningful against this price
table, which is illustrative. What should survive a different one is the
shape: a ratio breaks where the denominator is small and the model is weak, a
constraint does not, and the budget that maximises value is interior rather
than at either end.

## Quick start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Without uv, the same pinned versions install into an ordinary virtual
environment; drop the `uv run` prefix from the commands below once it is active:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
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
plates of various sizes. `evaluation` runs every comparison in this README,
including the six-nutrient one, and takes about ten minutes.

## How it works

**1. The biology (`src/simulation.py`).** Six nutrients — glucose, glutamine,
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
exactly a slice through this one and every result above still holds.

The surface is synthetic: the nutrients and the mechanisms come from
serum-free media practice, but no curve was fitted to data and nothing here is
a claim about chicken cells. [`docs/simulation.md`](docs/simulation.md) sets out
what is assumed, what is borrowed from the literature, what was measured by
probing the code, and which conclusions the surface cannot support.

**2. The panel and the lab interface (`src/panel.py`).** A `Panel` is what the
lab can put in a well: the nutrients, their units, the range it can prepare,
and the finest increment it can pipette. `TWO_NUTRIENT` is the original
problem, `SIX_NUTRIENT` the full one, and everything downstream works from a
panel rather than from hardcoded column names.

`Panel.measure` wraps the true formula in 5% Gaussian noise and is the only
door to the biology. Nothing in the model, the search or the evaluation calls
`simulation_formula` directly.

**3. The starting data (`data/experiments.csv`).** A 5 × 4 factorial grid:
glucose at 2, 8, 16, 20, 35 mM crossed with glutamine at 0.5, 1.5, 4.5, 7.5 mM,
one well each, 1,000 cells seeded. The best single well is W015 (glucose 20,
glutamine 4.5) at a fold change of 11.901. No grid point sits on the optimum.

**4. The model (`src/model.py`).** A Gaussian process with a Matérn ν = 2.5
kernel, one length scale per nutrient (ARD), plus a white-noise term for the
assay noise. Inputs are standardized first, since the nutrients are dosed in
units that differ by three orders of magnitude. On the 20 two-nutrient wells it
fits:

```
1.32² * Matern(length_scale=[1.89, 1.03], nu=2.5) + WhiteKernel(noise_level=0.00593)
```

The ARD length scales are often read as a free answer to "which nutrients
matter": a short length scale means growth responds fast to that nutrient,
relative to the range it was varied over. Finding 5 is about how much data that
reading actually needs before it is worth anything.

**5. The acquisition function (`src/acquisition.py`).** Expected Improvement
over the GP's posterior, with the ξ margin described above.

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

No optimum — a concentration or the fold change at it — is quoted in this
README or in the code that searches for one. They are visible as the first
entry of each nutrient's tuple in `simulation.py` if you want to check the
optimizer's work; accuracy is reported here as distance from the peak and as
confirmed fold change instead. The tests find the peaks by scanning rather than
by hardcoding them, so they stay honest too.

## Results in full

Fifteen seeds, 10 experiments per run, graded on 30 confirmation wells.

**From 5 starting wells** — a quarter of the grid, so the surface is genuinely
underdetermined:

| method | mean | std | worst |
|---|---|---|---|
| bayesian | 12.232 | 0.164 | 11.737 |
| random | 11.815 | 0.767 | 10.077 |
| no new experiments | 7.200 | 3.606 | 1.639 |

**From all 20 starting wells:**

| method | mean | std | worst |
|---|---|---|---|
| no new experiments | 12.299 | 0.000 | 12.299 |
| random | 12.283 | 0.190 | 11.645 |
| bayesian | 12.246 | 0.205 | 11.794 |

A three-way tie, and that is the correct result. The full 5 × 4 grid already
pins the optimum well enough that 10 more experiments cannot improve on it. The
honest reading is that Bayesian optimization pays off when data is scarce, which
is exactly when anyone would reach for it.

## Project layout

```
docs/simulation.md            what the simulator assumes, and its limits
data/experiments.csv          starting dataset (generated, committed)
notebooks/exploration.ipynb   response curves and a fold-change heatmap
src/simulation.py             ground-truth response surface
src/generate_dataset.py       noisy lab interface + starting grid
src/panel.py                  what the lab can dose: nutrients, ranges, steps, prices
src/model.py                  Gaussian process fit
src/acquisition.py            Expected Improvement
src/search.py                 maximising it without enumerating the space
src/optimizer.py              the experiment-picking loop
src/batch.py                  choosing a whole plate at once (three strategies)
src/evaluation.py             EI vs random vs do-nothing, and plate layouts
src/plot_search.py            draws figures/search_paths.png
figures/search_paths.png      where each method spent its experiments
tests/test_simulation.py      the surface and the lab interface
tests/test_optimizer.py       the search space, incl. the finding-2 regression
tests/test_batch.py           plate selection, and what spreading costs
tests/test_panel.py           panels, preparable doses, space-filling designs
tests/test_cost.py            prices, the value metric, and the cost ceiling
```

Dependencies are declared in `pyproject.toml` and pinned in `uv.lock`.
`requirements.txt` is exported from that lock for anyone not using uv; don't
edit it by hand, re-export it:

```bash
uv export --locked --no-hashes --no-annotate --format requirements-txt -o requirements.txt
```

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

Throughout, the optimum is located by scanning the surface rather than
hardcoded, so the tests survive a retuned surface and don't restate the answer
the optimizer is searching for.

## Next

- Tune ξ rather than guessing it. 1.5 was chosen as "comfortably above the noise
  floor" and works, but nothing here shows it is the best choice. It is the last
  hand-set number in a project whose argument is "measure, don't assume", and the
  GP's own noise estimate is sitting right there.
- Compare acquisition functions (Upper Confidence Bound, Probability of
  Improvement) on the same harness.
- Diversify along the ridge rather than away from it. Finding 6 fitted the
  penalisation radius to the data, got the tightest six-nutrient plate of the
  three strategies, and still lost to naive top-k by 2.1 fold change, because a
  distance penalty sets how far a pick moves and not which way. Penalising in
  the GP's own ARD-scaled metric, or holding picks above a predicted-growth
  floor and diversifying only inside it, are the untested versions.
- Seed the first plate by space-filling rather than by EI. Nothing can be
  believed about a surface fitted to five wells, which is exactly when one-round
  batching fails worst.
- Sweep the ceiling finely enough to draw the growth-versus-cost frontier as
  a curve rather than three points. Finding 7 shows the best value is interior
  — better at $30 than at $50 or unconstrained — but three ceilings cannot say
  where the knee is, and that is the number a process group would want.
- Re-measure finding 7 against a different price table. Its conclusions should
  depend on the shape of the prices and not their digits, and nothing here has
  checked that.
- Push past six nutrients. Nothing in the pipeline assumes a dimension now, and
  real media have tens of components; the open question is where the GP itself
  gives out and something sparser is needed.
- Measure the dead-volume fraction as a design input. It predicted the batching
  result in finding 4 and costs one Sobol sweep of the simulator, so it may be
  worth computing for a panel before choosing how to spend a plate.
