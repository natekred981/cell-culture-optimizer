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

**Nothing here is a biological result.** The response surface is invented, the
prices are order-of-magnitude stand-ins, and no number below was measured in a
lab or fitted to one. Every finding is about how a search behaves on a surface
whose answer was known in advance to the simulator and withheld from the
optimizer — which is what makes the search claims testable and the biology
claims nonexistent. [`docs/simulation.md`](docs/simulation.md) sets out what is
assumed, what is borrowed from the literature, and which conclusions the
surface cannot support.

The interesting part isn't the model — a GP with Expected Improvement is
textbook. It's what the evaluation harness found once the optimizer was
measured against controls instead of assumed to work: two bugs that raised no
error and looked fine in a plot, then what happens when a lab runs wells in
parallel, what changes when the problem stops being two-dimensional, and what
happens when the objective stops being growth and starts being growth per
dollar — which is the question anyone paying for the medium is actually
asking, and the one where the obvious formulation fails hardest. Then finding
8, which came back through all of it: the model had quietly decided the assay
was noiseless, and bounding it moved three earlier findings — two of them in
the direction that makes the earlier work look smaller. Finding 9 is the one
that started as a plausible improvement and ended as a reason not to make it:
the acquisition function reads as if the run converges early, and measuring
what the late wells actually buy says otherwise.

An audit of the harness itself then took finding 4's headline apart: the gap
over random search in six nutrients is real and bigger than reported, but the
"twelvefold" that sat on top of it was a ratio over a denominator that is not
distinguishable from zero. What replaces it is a cleaner claim and a less
flattering one — in two nutrients this machinery is a coin flip against random
search, and dimension is what it is for.

## Where to find what

The findings are the substance and they come first, but they assume the
machinery. If you are reading this cold, these are the shortest routes in.

| question | section |
|---|---|
| What does any of this look like? | [The project in four pictures](#the-project-in-four-pictures) |
| What problem is this solving, and why does it matter? | [Why bother](#why-bother-optimising-a-medium) |
| Why Bayesian optimization in particular? | [Why Bayesian optimization](#why-bayesian-optimization-and-not-something-simpler) |
| What biology is being simulated, and which nutrients? | [How it works §1–2](#how-it-works), [`docs/simulation.md`](docs/simulation.md) |
| What does the simulation assume? | [Limitations](#limitations), [`docs/simulation.md`](docs/simulation.md) |
| How does the Gaussian process work here? | [How it works §4](#how-it-works) |
| How does Expected Improvement pick a well? | [How it works §5](#how-it-works) |
| How are experimental constraints handled? | [Constraints](#what-the-lab-can-and-cannot-do) |
| How was any of this evaluated? | [How the evaluation stays honest](#how-the-evaluation-stays-honest) |
| What were the important findings? | [Findings at a glance](#findings-at-a-glance) |
| What are the limits of the claims? | [Limitations](#limitations) |
| What would change with real data? | [With real experimental data](#with-real-experimental-data) |
| How do I run it? | [Quick start](#quick-start) |
| Can I have all of that in one short read? | [`docs/explanation.md`](docs/explanation.md) |

### Findings at a glance

| # | finding | panel |
|---|---|---|
| [1](#finding-1-a-badly-set-exploration-margin-makes-ei-lose-to-random-search) | An exploration margin set below the assay's noise makes EI no better than random search | 2 |
| [2](#finding-2-the-search-box-was-inferred-from-the-data-so-it-could-exclude-the-answer) | A search box read off the data can exclude the answer before the first well is run | 2 |
| [3](#finding-3-what-matters-is-rounds-of-feedback-not-experiments) | Rounds of feedback are the scarce resource; one plate with no feedback is where runs fail | 2 |
| [4](#finding-4-the-advantage-over-random-search-is-a-function-of-dimension) | The advantage over random search is a function of dimension: a coin flip in two, decisive in six | 2 and 6 |
| [5](#finding-5-finding-a-good-formulation-and-learning-what-matters-are-different-problems) | Optimising well and learning which nutrients matter need different amounts of data, and different designs | 6 |
| [6](#finding-6-the-plates-spread-was-the-wrong-thing-to-blame) | A diversity penalty sets how far a pick moves, never which way — the tightest plate still lost | 6 |
| [7](#finding-7-the-best-way-to-optimise-a-ratio-is-not-to-optimise-the-ratio) | Constrain the quantity you know exactly, model the one you don't, and never divide one by the other | 6 |
| [8](#finding-8-the-model-believed-the-assay-was-perfect) | The GP fitted zero assay noise in 16 screens of 16; bounding it halved nothing and doubled the worst case | 2 and 6 |
| [9](#finding-9-the-acquisition-function-is-not-a-progress-bar) | EI falling to zero does not mean the run has converged — the wells it prices at nothing fix the worst runs | 2 and 6 |

Findings 1, 2 and 8 are bugs or misconfigurations that raised no error and
looked fine in a plot. That is most of the argument for the harness.

## Why bother optimising a medium

Cultivated meat is cells grown in a tank instead of an animal, and the
single largest cost of running that tank is the growth medium — the liquid the
cells are fed. Published cost models and industry techno-economic analyses put
medium at the dominant share of the cost of goods, and within the medium the
recombinant growth factors dominate again. A formulation that reaches the same
cell density on less FGF2 is worth more than almost any other improvement
available, which is why media optimization is where the field spends its bench
time.

The trouble is that a formulation is a point in a space with one dimension per
component, each well takes 72 hours and costs real money, and the components
interact — so you cannot optimise them one at a time. A six-component panel at
five levels each is 15,625 wells. Nobody runs that. The practical question is
always: given a budget of a few dozen wells, which ones?

## Why Bayesian optimization, and not something simpler

The alternatives are all in use, and each one fails for a reason this project
can show rather than assert:

- **One factor at a time.** Vary glucose with everything else fixed, take the
  best, move on. It is the cheapest design and it is wrong whenever components
  interact, which these do: the best transferrin dose moves by half depending
  on how much selenium is present ([`docs/simulation.md`](docs/simulation.md)),
  so the answer you get depends on the order you tested in.
- **Full factorial / design of experiments.** Correct and exhaustive, and the
  well count is exponential in the number of components. This is the design the
  committed 20-well dataset uses, on *two* nutrients.
- **Random or space-filling screening.** A genuinely strong baseline, which is
  why it is a control in every comparison here rather than a straw man. In two
  nutrients it is not beaten (finding 1, finding 4). In six it loses by about
  two fold change (finding 4), because the same budget now covers a vanishing
  fraction of the space.

Bayesian optimization is the method that spends a *small* budget adaptively: fit
a cheap probabilistic model to the wells you have, use it to decide which single
well is most worth running next, run it, refit. It fits this problem because
every property it needs is present — experiments are expensive, the response is
smooth-ish in continuous inputs, the number of components is tens rather than
thousands, and there is no gradient to follow. The model also carries
uncertainty, which is what lets the search distinguish "we know this is
mediocre" from "we have never looked here".

What it is *not* is free. Findings 1, 2 and 8 are all cases where the machinery
ran without error, produced plausible plots, and was no better than random — and
the only reason that was visible is that random search was measured alongside it
every time.

## The project in four pictures

Everything below is regenerated by `uv run python -m src.plot_results`.

### What the optimizer is searching

![The simulated response surface](figures/response_surface.png)

The top row is each nutrient's dose–response curve, taken through the peak —
every other nutrient held at its own best value, which is the most generous
case a one-factor-at-a-time titration could hope for. The shapes differ, and
that is deliberate: glucose tolerates excess far better than starvation,
glutamine falls away faster than it climbs, insulin is nearly impossible to
overdose, and selenium has a cusp — its curve is sharply toxic just above the
optimum, steep enough that the GP's assumed smoothness is wrong there.

Bottom left is the two-nutrient surface with the committed 20-well grid on it.
Bottom right is why the problem cannot be taken one nutrient at a time: starve
the selenium and transferrin's whole curve flattens, so the best transferrin
dose depends on a nutrient that is not on the axis.

### What the model believes, and how sure it is

![The GP posterior mean before and after a run](figures/gp_surface.png)

The same seed as the search-paths figure further down. On the left the GP has
only the five starting wells, and they all landed in low growth: the fit rails
glutamine's length scale against its bound, attributes most of the scatter to
noise, and returns a posterior that runs from 2.72 to 3.02 across the whole
box — a third of a fold change of structure on a surface that really spans 1
to over 12. Its recommendation (✕) goes to the edge of the box and confirms at
6.13 — the "no new experiments" control, doing what it does.

On the right, after ten chosen wells, the posterior spans 1.05 to 13.27, has a
peak, and the ✕ sits next to the ★ it never sees. That recommendation confirms
at 12.31 on this seed. One seed is an illustration, not a result; the numbers
that carry weight are in the findings.

![The GP posterior standard deviation](figures/gp_uncertainty.png)

This is the half of the posterior that makes the search possible, and it is
the half a plain regression would not give you. On the left σ is flat at about
1.5 fold change everywhere — including at the five wells, because the model has
decided they are mostly noise. On the right it has collapsed to 0.45 along the
path the optimizer actually walked and stays wide in the corners nobody
visited. Expected Improvement is high in both kinds of place: where the mean is
high, and where σ is. That is the whole trade-off, drawn.

### Does it beat random search?

![Bayesian optimization against random search over the budget](figures/budget_curves.png)

Both arms start from the same screen and are graded the same way — 30 blind
replicate wells at whatever each would have recommended, after *every* well.
The band is one standard error across seeds; the dotted line is the worst
single run, which is the column a lab actually lives with, since it gets one
run and not twenty.

**Two nutrients (left): no advantage, and the figure should say so.** The two
bands overlap almost everywhere. At the 10-well budget it is 11.907 against
11.511, paired +0.397 ± 0.397 over 20 seeds with Bayesian optimization ahead on
11 of them — an interval that includes zero. Run the budget out to 20 and
random search has caught up entirely (−0.067 ± 0.031, ahead on 7 of 20). Both
arms converge because two nutrients is a small enough box that 20 scattered
wells map it.

**Six nutrients (right): the gap is real and it opens late.** For the first
fifteen wells the arms are level — +0.158 ± 0.611 at well 15 — and only then
does the Bayesian arm pull away, finishing at 9.431 against 7.337, paired
**+2.094 ± 0.427** over 13 of 15 seeds. That is the whole case for the method,
and it is a case about dimension (finding 4). It also explains why a shorter
budget would have hidden it: the advantage is not visible at the point where a
smaller experiment would have stopped looking.

Two things the dotted lines show that the means do not. The six-nutrient curve
is **still climbing at the budget** — thirty experiments is not convergence,
it is where the money ran out (finding 9). And in two nutrients the worst
Bayesian run reaches 10.095 by well 10 while the worst random run is still at
5.923: the arms are tied on the average and not on the floor.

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
| ξ = 0.01 | 11.656 | 0.838 | 10.281 | 4 of 15 | 5.02 mM |
| **ξ = 1.5** | **11.968** | 0.730 | **10.095** | 2 of 15 | **3.52 mM** |
| random search | 11.817 | 0.736 | 10.240 | 2 of 15 | — |
| no new experiments | 7.813 | 3.632 | 1.760 | 7 of 15 | — |

Every column but the last is now produced by `python -m src.evaluation`; this
table used to be a one-off measurement, which left the README's *first*
finding resting on numbers nothing regenerated. The median miss is distance to
the optimum and cannot go in the harness at any price — it lives in
`plot_search`, which is allowed to see the surface because it draws it.

The 7 of 15 in the last row is not a flaw in the baseline, it is the baseline
working: a GP given five wells and no budget has nothing better to go on than
the edge of the box, which is most of why spending a budget at all is worth
anything.

At ξ = 0.01 the optimizer is barely distinguishable from picking points at
random — 11.656 against 11.817, and behind on the mean. All that machinery, and
it does not beat a random number generator. Raising ξ above the noise floor is
what makes it an optimizer.

![Where each method spent its 10 experiments](figures/search_paths.png)

One run, laid out three ways (`python -m src.plot_search`). The background is the
true response surface; the optimizer never sees it. At ξ = 0.01 all ten
experiments land on the right-hand boundary of the search box — the model keeps
betting on a fold change it has already resolved, never tests the interior, and
recommends a point 16.3 mM from the optimum. At ξ = 1.5 half the budget still
goes to that boundary, but the rest probes the interior and the recommendation
lands 1.0 mM from the peak. Random search covers the space evenly but has no
reason to concentrate anywhere, so it finishes 12.0 mM out.

Two things worth noticing:

**What this table supports is the ξ comparison, and not much else.** ξ = 0.01
against ξ = 1.5 is clear: 11.656 against 11.968, four runs recommending an edge
against two, a median miss of 5.02 mM against 3.52 mM. Setting the margin below
what the assay can measure costs real accuracy, which is the finding.

**There is no margin over random search here, and there used to look like a
large one.** At ξ = 1.5 the mean beats random by 0.15 and the two standard
deviations are indistinguishable, 0.73 against 0.74. Paired over 30 seeds the
difference is 0.206 ± 0.274, an interval straddling zero with the optimizer
behind on 16 seeds of 30 — a coin flip, which is the honest description and a
stronger statement than "small". Until the GP's noise term was bounded
below by the assay's own, this row read 12.232 ± 0.164 against 11.815 ± 0.767 —
a fivefold variance gap, and for a long time the headline of this finding.
Finding 8 is that change and what it bought on the six-nutrient panel. Random
search barely moved across it (11.815 to 11.817), which is how you can tell the
difference came from the model rather than from the grading. Beating random
search in two dimensions was never the strong claim anyway; finding 4 is where
that argument lives.

**A lab runs the recommendation once.** It does not get to average over fifteen
parallel universes, so the standard deviation and the worst run are the columns
that decide whether a method is usable — which is why finding 8 keeps a change
that costs a tenth of a fold change here and doubles the worst case there.

**Five seeds were not enough to see any of this.** An earlier run at 5 seeds
ranked the methods differently. Five samples cannot estimate a standard
deviation, and the standard deviation has been the story more than once in this
project.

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
| 8 | 8.0–35.0 | **4.5–7.5** | **no** | (35.0, 4.50) | 16.3 mM |
| 10 | **2.0–16.0** | 1.5–7.5 | **no** | (16.0, 3.80) | 2.7 mM |
| 13 | 2.0–20.0 | 0.5–7.5 | on the rim | (20.0, 3.85) | 1.3 mM |

Seed 8 drew five wells that all had glutamine at 4.5 mM or above, so the box
started above the optimum and the optimizer could not reach it at any point in
the run — note the recommendation pinned to exactly 4.50, the nearest the box
allows, and to 35.0 in glucose as well, so it ends up in a corner and confirms
at 9.771. Pressing against the wall was the correct response to the question it
was asked. The optimizer was not failing to find the answer; the answer had
been excluded from the search.

The fix is one line of intent: the box is the range of concentrations the assay
can prepare, fixed before any well is run, and it comes from the experimental
design rather than from the data. Recommendations pinned to a wall go from 6 of
15 to **2 of 15**.

**The honest size of this one has shrunk.** When it was found, the collapsed box
was doing real damage — the worst run scored 8.67 against 11.19 with the box
fixed. Re-measured against the current pipeline, the same bug costs 11.811
versus 11.968, about a sixth of a fold change. The later work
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
| 5 rounds of 2 | **12.095** | 0.494 | 10.376 | 0.358 | 15 |
| 10 rounds of 1 | 11.959 | 0.685 | 10.095 | 0.371 | 30 |
| 2 rounds of 5 | 11.875 | 0.617 | 10.281 | 0.406 | 6 |
| 2 rounds of 5, naive | 11.441 | 1.398 | 5.340 | **0.239** | 6 |
| 1 round of 10 | 11.370 | 1.843 | 4.007 | 0.415 | 3 |
| 1 round of 10, naive | 10.725 | 2.870 | 1.502 | **0.191** | 3 |

Spread is the mean distance between the wells on a plate, as a fraction of the
box, so it means the same thing whichever nutrients are involved.

The first row is not merely similar to the sequential loop, it *is* the
sequential loop — `batch_size=1` runs the same code path and chooses the same
wells, which `test_one_well_at_a_time_is_the_sequential_loop` pins down. Run
both at the same seed count and they agree to three decimals. This table uses
30 seeds and finding 1 uses 15, which is the whole of the difference between
11.959 here and 11.968 there.

**Feedback is the scarce resource, not wells — but the decline is not
monotone.** The top three believer layouts sit within a quarter of a fold
change of one another (12.095, 11.959, 11.875) with standard deviations of
0.5 to 0.7, so at 30 seeds nothing separates them; five rounds of two even
edges ahead of the fully sequential loop. What is unambiguous is the bottom of
the table. Committing the whole budget to a single plate costs 0.7 against the
best layout and nearly quadruples the standard deviation, 0.494 to 1.843.

**This column used to fall monotonically, and that was the finding.** It read
12.140 down to 11.368 until the GP's noise term was bounded below by the
assay's own (finding 8). The ordering did not survive a change to the model,
which is the second time in this project a clean-looking result turned out to
be a property of the pipeline that produced it rather than of the question.
What survives is the part with a mechanism behind it: one round of feedback is
much worse than several, because nothing comes back to correct a bad start.

**And several rounds are cheap.** Two wells per round matches the sequential
loop for half the calendar time; five per round keeps 99.3% of it for a fifth.
For a real lab that trade is worth making, and it is the kind of question this
harness exists to answer.

The naive rows now follow the same shape — 11.441 at two rounds against 10.725
at one — but their standard deviations are 1.4 and 2.9 against gaps of a few
tenths, so no ordering among them is resolved at 30 seeds.

**The kriging believer does what it was built to do, and it barely shows up in
the score.** It spreads a plate 2.2× wider than naive top-k — 0.415 against
0.191 — a large and perfectly reproducible difference in the plates themselves.
In outcome it leads at both plate sizes, by 0.645 ± 0.603 at ten wells per
plate where the seeds split 15–15, and by 0.435 ± 0.278 at five where it takes
20 of 30. Neither reaches twice its standard error, so neither is resolved.

What changed with finding 8's noise bound is that the two rows stopped pointing
in opposite directions: before it, naive led at ten wells and the believer at
five, which is what a genuine non-result looks like from two angles. Now both
lean the same way without either being decisive, which is a weaker kind of
nothing but still nothing. The clustering argument remains sound, visible in
the plates, and unsupported as a claim about results at this budget.

What would settle it is a problem where crowding actually costs something. Six
nutrients turned out to settle it in the opposite direction — see finding 4.

**Committing wells without feedback is where it gets dangerous.** The worst
numbers on this panel are all in the table above. The mechanism is visible in the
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
rectangle well enough that random search is not merely a respectable control,
it is an undefeated one: paired over 30 seeds the optimizer leads by
0.206 ± 0.274 and loses outright on 16 of them. There is no measured advantage
to report here, which is not a reason to build anything.

Six nutrients is the problem the literature actually works on, and it is a
different animal. The same budget covers a vanishing fraction of the space,
nothing can be read off one nutrient at a time because the surface does not
separate, and the narrow nutrient (selenium) is easy to miss entirely.

Thirty wells of a space-filling screen, then thirty more experiments, 15 seeds:

| method | mean | std | worst |
|---|---|---|---|
| bayesian | 9.431 | 0.780 | 7.629 |
| random | 7.337 | 1.740 | 4.461 |
| no new experiments | 5.789 | 2.244 | 1.459 |

Paired on identical starting wells, the gap is **+2.094 ± 0.427**, a 95%
interval of [+1.26, +2.93], and Bayesian optimization loses on 2 seeds of 15.

**The honest contrast is not a ratio, it is a difference in kind.** Run the
same comparison on two nutrients, paired the same way over 30 seeds, and the
gap is **+0.206 ± 0.274** — an interval of [−0.33, +0.74] that contains zero,
with Bayesian optimization losing on **16 seeds of 30**. In two dimensions this
machinery is a coin flip against picking points at random. In six it wins
almost every time by about two fold change.

That is the case for Bayesian optimization, and it is a case about dimension:
in two dimensions it is not a marginal improvement, it is no measured
improvement at all, and the reason to reach for it is that real media have tens
of components, not two.

This table said 8 seeds for a long time, against this project's own floor of
15, and the claim on top of it was that the gap grew "more than twelvefold" —
2.09 divided by 0.206. That ratio was never defensible: its denominator's
interval spans zero, so the ratio it implies runs from about 3 to unbounded,
and a ratio is the wrong shape of claim when the denominator is a non-result.
Finding 1 had already conceded as much two sections earlier ("barely a
difference at all"), and this finding went on dividing by it anyway.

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
| naive top-k | **7.503** | 2.254 | 1.041 | 0.293 |
| kriging believer | 6.301 | 2.332 | 0.998 | 0.534 |

Naive leads by 1.202 ± 0.905 and wins 9 of 16 seeds — 1.3 standard errors, so
at this seed count it is not a resolved difference.

**This claim has shrunk, and it is worth saying how far.** Before the GP's
noise term was bounded below by the assay's own (finding 8) the gap here was
2.74 ± 0.97 with naive winning 12 of 16, and this was the one
believer-versus-naive comparison in the project that was not a non-result. The
bound lifted the believer by 1.8 fold change and left naive almost exactly
where it was. That is consistent with the mechanism rather than a surprise: the
believer works by adding an invented reading and letting the collapse of
posterior variance push the next pick away, and a GP that has decided its wells
are noise-free collapses that variance to nothing. The believer was being
driven by the same defect finding 8 removed.

The direction still favours crowding, and the reason it is plausible is that
spreading out is only free when the space is worth covering, which in six
nutrients it is not. Nutrient effects multiply, so a well with any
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

Both rows were measured before the noise bound of finding 8 and cannot be
re-run: the lattice maximiser no longer exists. They are kept as the record of
why snapping was introduced, not as current numbers.

Random search scored identically under both (11.747 vs 11.746), so the
difference was in where experiments landed, not in how they were graded. And
the continuous search was not failing: it was finding *higher* EI than the
lattice did. Maximising the acquisition function exactly, on a GP fitted to a
handful of noisy wells, exploits the surrogate's artifacts. The lattice had
been an accidental regulariser.

The fix is to make the discretisation deliberate and physical rather than
accidental. No lab can pipette to arbitrary precision, so every candidate is
now snapped to a dose that could actually be prepared — 0.25 mM for glucose,
1 nM for selenium, and so on. That recovered the lost ground at the time, and
scales to any number of nutrients, because it constrains the resolution of
the search without enumerating it.

## Finding 5: finding a good formulation and learning what matters are different problems

A GP with one length scale per nutrient appears to hand you a free answer to
"which nutrients matter": a short length scale means growth responds sharply to
that nutrient. It is tempting, and from a screen the size you would actually
run, it is close to worthless.

The honest version of the question is not "is the ranking right" but "does it
say the same thing twice". Over 20 independent screens of the same size, how
often do they agree with the most common answer? (That is what the harness
measures, and what the column below reports; an earlier version of this table
labelled it as correctness against the true influence order, which is not what
`relevance_ranking` computes.)

| wells in the screen | screens agreeing on the top nutrient | agreeing on the whole order |
|---|---|---|
| 30 | 40% | 10% |
| 60 | 80% | 10% |
| 120 | 80% | 15% |
| 240 | 100% | 30% |

At 30 wells only 40% of screens agree even on which nutrient matters most —
better than the 17% you would get by guessing, and nowhere near a result you
would put in a paper. The whole order is worse: 10% at 30 wells, and still only
30% at 240. Several of the fitted length scales rail at the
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
| kriging believer | **11.370** | 1.843 | 4.007 | 0.415 |
| local penalisation | 10.782 | 2.796 | 1.736 | 0.302 |
| naive top-k | 10.725 | 2.870 | 1.502 | 0.191 |

Six nutrients, one plate of 30 from a 30-well screen, 16 seeds:

| strategy | mean | std | worst | plate spread |
|---|---|---|---|---|
| naive top-k | **7.503** | 2.254 | 1.041 | 0.293 |
| kriging believer | 6.301 | 2.332 | 0.998 | 0.534 |
| local penalisation | 5.151 | 2.273 | 0.998 | 0.229 |

Two nutrients is a three-way tie, as comparisons on that panel usually are:
penalisation runs +0.057 ± 0.255 against naive and takes 18 of 30 seeds, the
believer +0.645 ± 0.603 taking 14 of 30, and the believer over penalisation
+0.588 ± 0.580. Nothing there is separated from nothing.

Six nutrients is a loss, and the only one of the three that is: −2.352 ± 0.728
against naive, winning 3 of 16 seeds. It now trails the believer as well, by
1.150 ± 0.831, which at 1.4 standard errors is not resolved — before finding
8's noise bound penalisation was the one that led that pair.

The controls say this is the method and not the plumbing. Adding a third
strategy moved nothing: on the same 16 seeds the believer and naive rows came
back at 6.301 and 7.503, and their paired difference at +1.202 ± 0.905 with
naive winning 9 of 16, every figure identical to finding 4's. Random search
(7.514) and recommending from the screen alone (6.100) bracket the plate
strategies where that finding leaves them.

### Why the diagnosis was wrong

The radius did what it was supposed to. **Penalisation produced the tightest
plate of the three in six nutrients — 0.229 against naive's 0.293 — and still
lost by 2.35 fold change.** The mechanism fired, the spread contracted, the
score did not follow. That is the useful part: it separates two things finding
4 had bundled together.

What is on the plates says where it goes wrong. Every number here is read off
wells that were actually run:

| six-nutrient plate of 30 | spread | mean well | best well | wells below ½ the screen's best | wells beating the screen |
|---|---|---|---|---|---|
| naive top-k | 0.293 | 4.127 | **8.232** | 38% | 16.9% |
| local penalisation | 0.229 | 2.946 | 4.649 | 64% | 11.5% |
| kriging believer | 0.534 | 1.694 | 5.306 | 87% | 2.9% |

Penalisation gives the tightest plate and the second-deadest one. Nearly
two-thirds of its wells grow below half of what the starting screen had
already found, against 38% of naive's, and its best well is *worse* than the
believer's from a plate 2.3× wider. A tight cluster in the wrong place.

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
rather than assumed: cost-aware search there runs −0.107 ± 0.157 fold change
against the plain loop over 30 seeds, winning 13. A null, as it should be.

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
| bayesian (growth only) | **9.400** | 0.764 | 50.20 | 0.173 |
| random | 7.344 | 1.681 | 53.52 | 0.126 |
| no new experiments | 5.869 | 2.192 | 57.57 | 0.089 |
| cost-aware (maximises value) | 1.590 | 1.093 | 26.34 | **0.015** |

The cost-aware search loses on its own metric, −0.159 ± 0.014 paired against
plain EI, winning not one seed of 16. Not a trade of growth for thrift — a failure.
Recommending by value from the screen alone collapses the same way (fold
1.010), so it is the objective and not the loop.

What the model believes at the point it recommends, against what the wells
then say:

| seed | screen mean fold | GP at its pick | measured there | $/L |
|---|---|---|---|---|
| 0 | 2.283 | 4.880 | 0.998 | 47.50 |
| 1 | 2.697 | 1.934 | 0.998 | 5.00 |
| 2 | 2.352 | 2.871 | 0.998 | 5.00 |
| 5 | 2.560 | **5.131** | 0.998 | 28.26 |

Nothing grows in any of them — every one confirms at 0.998, which is no growth
at all — and they are no longer all in the cheap corner: the picks scatter from
$5.00 to $47.50 and are dead at either end. Across all 16 seeds the model
believes 4.596 where the wells return 1.590. A 30-well screen constrains almost
nothing in six dimensions, so the posterior mean out there reverts toward the
screen average of about 2.5, and a denominator of $5 turns that error into a
believed value no real formulation here reaches.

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
| none | 9.400 | 0.764 | 7.629 | 50.20 | 0.173 |
| ≤ $50 | 8.831 | 2.349 | 2.851 | 41.54 | 0.194 |
| ≤ $50, random | 6.246 | 2.629 | 2.116 | 44.71 | 0.118 |
| ≤ $30 | 6.942 | 3.415 | 1.304 | 28.14 | **0.212** |
| ≤ $30, random | 4.011 | 2.214 | 0.998 | 28.17 | 0.112 |
| ≤ $15 | 1.482 | 0.464 | 0.998 | 13.97 | 0.034 |
| ≤ $15, random | 1.662 | 0.847 | 0.998 | 14.41 | 0.045 |

Every ceiling has its own random control drawn from the same feasible set; a
constrained arm read against an unconstrained baseline would be a handicap
rather than a comparison.

**At $50 the ceiling is nearly free.** It gives up 0.569 ± 0.647 fold change
against no ceiling — inside two standard errors, so not a measurable loss —
for a 17% cheaper medium, and it still beats budgeted random by 2.585 ± 0.735
over 13 of 16 seeds.

**At $30 it buys the best value in the project, 0.212 per dollar, and the
unconstrained growth search is not close at 0.173.** Against the search that
optimises value directly it is +0.197 ± 0.033, winning 15 of 16 seeds: about
fourteen times better on the ratio, from the method that refuses to optimise
it.
That is the finding. Constrain the thing you know exactly; model the thing you
don't; never divide one by the other.

**At $15 there is nothing to find.** No formulation under that ceiling grows
anything (every arm sits near fold 1.0), and Bayesian optimization runs
−0.181 ± 0.237 against random — a non-result, but there is plainly no advantage
to be had. A budget below what the biology needs
turns a search problem into an empty one, and the optimizer has no way to say
so except by failing. Both working ceilings now show the advantage
clearly — +2.585 ± 0.735 at $50 and +2.931 ± 1.045 at $30, 13 and 14 seeds of
16 — where before finding 8's noise bound the $30 gap was a non-result
(+1.786 ± 1.132, 9 of 16).

The honest caveat is that the ceilings are only meaningful against this price
table, which is illustrative. What should survive a different one is the
shape: a ratio breaks where the denominator is small and the model is weak, a
constraint does not, and the budget that maximises value is interior rather
than at either end.

## Finding 8: the model believed the assay was perfect

Every result above runs through a GP whose kernel carries a `WhiteKernel` term
for the assay's noise, fitted by maximum marginal likelihood along with
everything else. Nothing checked what it fitted.

**On the six-nutrient panel it fitted zero, in 16 screens out of 16.** The term
sat on its lower bound at a noise of 0.004 fold change where the assay does
about 0.3, and the posterior then passed exactly through every reading — mean
|predicted − observed| of 0.0000 over the wells it was given. The GP was
treating noisy measurements as exact. With thirty wells in six dimensions every
point is far from every other, so all the scatter can be explained as signal,
and the likelihood prefers that. By the end of a thirty-experiment run, with
sixty wells in hand, four of six seeds still railed to zero and the other two
fitted roughly twice the true noise. The estimate was never close.

That matters beyond tidiness, because this README's own "Next" list proposed
setting ξ from the GP's noise estimate. It would have been set from a number
that is either zero or double.

The fix is a floor, not a fixed value: the noise may be anything the data
support, but not less than the assay is known to produce. The assay's CV is an
instrument property, known before any well is run — the same kind of fact as a
price, and no more a peek at the answer. Noise here is proportional to the
reading while a single `WhiteKernel` is homoscedastic, so the floor is the mean
variance over the wells in hand, `cv² · mean(y²)`.

**It is calibrated rather than chosen, and the two-nutrient grid is the check.**
Twenty wells over two nutrients are enough to estimate the noise, and there the
unbounded fit had already found 0.00593 against a floor of 0.00601 — 1.3%
apart. Where the data can speak, the bound says what the data says; where it
cannot, it stops the fit from inventing a perfect assay. A test pins that.

### What it bought, and what it cost

Six nutrients, 16 seeds, 30 experiments from a 30-well screen, paired:

| | mean | std | worst |
|---|---|---|---|
| unbounded noise | 9.395 | 2.051 | 3.063 |
| bounded below by the assay's | 9.400 | **0.764** | **7.629** |

The mean is unchanged — +0.005 ± 0.502 paired, as exact a null as this project
has produced — and the worst run over sixteen seeds more than doubles. For a
lab that runs a recommendation once, that is the most valuable thing measured
here.

Two nutrients, 30 seeds, 10 experiments from 5 wells, paired:

| | mean | std | worst | recommendation on a wall |
|---|---|---|---|---|
| unbounded noise | 12.140 | **0.385** | **10.350** | 1 of 30 |
| bounded below by the assay's | 11.959 | 0.685 | 10.095 | 4 of 30 |

−0.181 ± 0.122, which is not a resolved difference in the mean, but the spread
nearly doubles and wall-pinning quadruples. **Three earlier findings change
because of it**, and they are corrected in place above rather than left
standing: finding 1's fivefold variance gap over random search disappears,
finding 3's monotone decline across feedback layouts stops being monotone, and
finding 6's two-nutrient ordering reverses.

### The mechanism is not the obvious one

The natural explanation — more assumed noise, more smoothing, a flatter
posterior whose maximum slides to the edge — is wrong, and the measurement says
so. On seed 9 the bounded fit ends up with *less* noise than the unbounded one
(0.0108 against 0.0160), and still doubles its glucose length scale, 2.22 to
4.39. A surface that smooth peaks at the wall.

What the bound actually changes is which optimum of a multimodal marginal
likelihood the restarts find: it shrinks the range the five restarts sample
from, and on a couple of seeds in fifteen they land somewhere worse. Raising
restarts eightfold confirms it and does not pay for itself — wall-pinning falls
from 4 of 30 to 2 and the paired difference to −0.076 ± 0.131, for eight times
the fitting cost.

The textbook alternative was tried and is worse. Passing each well's own known
variance as a per-observation `alpha` — the correct treatment of
heteroscedastic noise, and this noise is genuinely proportional — loses
0.976 ± 0.704 in six nutrients and fixes nothing in two.

**So the honest summary is that a more correct model made the search worse on
the easy panel and much more reliable on the hard one.** Those are not in
tension: five wells cannot identify a noise level, and a bound is exactly the
kind of outside knowledge that helps when the data cannot speak and constrains
when it can. The six-nutrient panel is the one that stands in for a real
medium, and it is where a doubled worst case is worth a tenth of a fold change
somewhere else.

## Finding 9: the acquisition function is not a progress bar

Expected Improvement collapses as a run goes on. Over a ten-experiment
two-nutrient run its maximum falls from 3.1 × 10⁻¹ to 1.5 × 10⁻⁷ — six orders
of magnitude — and the picks bunch up, landing within 0.01 of the box's width
from a well already run. The obvious reading is that the run converged around
well four and the rest of the budget is being spent on nothing, which invites a
stopping rule: watch EI, stop when it bottoms out, hand the wells back.

**That reading is wrong, and it is wrong in the expensive direction.** The
wells EI prices at nearly zero are the ones that fix the worst runs.

Thirty-six runs, each taken past the budget this README spends and with the
recommendation blind-graded by `confirm()` after *every single well*: 916
graded recommendations in all. What the two-nutrient budget buys, 20 seeds from
a 5-well screen:

| wells spent | 0 | 4 | 6 | 8 | 10 | 15 | 20 |
|---|---|---|---|---|---|---|---|
| mean | 7.036 | 10.511 | 10.863 | 11.518 | 11.907 | 12.128 | 12.211 |
| std | 3.575 | 2.374 | 2.258 | 1.320 | 0.730 | 0.487 | 0.137 |
| **worst** | 1.760 | 3.716 | 3.679 | 7.287 | **10.095** | 10.138 | 11.938 |

Wells 4 through 10 move the mean by 1.4. They move the worst run from 3.716 to
10.095 and cut the standard deviation by a factor of three. On the mean alone
this looks like a plateau and the wells look wasted; on the columns that decide
whether a method is usable, they are doing their most valuable work of the run.
Six nutrients tells the same story more slowly — 5.869 to 9.400 over thirty
experiments, worst run 1.459 to 7.629 — and is still climbing where the budget
ends.

### Every rule loses to simply spending the budget

Each rule reads only what the loop could read at the time. `dfold` is the fold
change given up against running the full budget; the controls stop at a fixed
well, because a rule that saves two wells is worth nothing if stopping at well
eight does the same.

Two nutrients, against the 10-experiment budget, 20 seeds:

| rule | wells used | dfold mean | dfold worst | runs losing > 1 |
|---|---|---|---|---|
| *control:* always stop at 8 | 8.00 | −0.389 | −2.807 | 3 of 20 |
| EI < 10⁻⁵ | 8.15 | −0.907 | **−8.009** | 4 of 20 |
| EI < 10⁻⁶ · f_best | 8.15 | −0.907 | −8.009 | 4 of 20 |
| no gain for 5 | 8.40 | −0.198 | −2.146 | 2 of 20 |
| no gain for 8 | 9.95 | +0.007 | 0.000 | 0 of 20 |
| picks crowded within 0.02, twice | 9.95 | 0.000 | 0.000 | 0 of 20 |

Read the wells column against the worst column. Every EI rule stops at well
zero on some seed — EI is already under threshold at the first iteration — and
gives up eight fold change doing it. The two rules that never lose anything
never fire: they save one well in twenty runs. Nothing adaptive beats the fixed
control, either; `no gain for 5` spends 8.40 wells to land where "always stop
at 8" lands. Six nutrients is worse across the board, every rule that fires
giving up between 0.9 and 2.5 fold change, and the crowding rule never fires
at all —
in six dimensions no pick is ever within 0.02 of a neighbour, so a radius
tuned on the two-nutrient panel is silently a no-op on the one that matters.

### Why EI cannot answer the question

The direct test. Does EI at a given iteration predict the gain still left on
the table at full budget?

| | Spearman ρ | p | remaining gain, EI in lowest quartile | otherwise |
|---|---|---|---|---|
| two nutrients | +0.001 | 0.99 | +1.917 | +1.270 |
| six nutrients | **−0.155** | 0.001 | **+2.706** | +1.674 |

No relationship in two nutrients, and a *negative* one in six: when EI is at
its lowest, there is more left to gain, not less. A stopping rule needs exactly
the opposite sign.

The mechanism is a mismatch the code already contained without anyone saying
so. EI is defined against `f_best`, the best **observed** well — which at 5% CV
is usually a noisy overshoot, and finding 8 is about how readily this pipeline
mistakes noise for signal. The deliverable is not a well, though: `recommend`
maximises the **posterior mean**. Late wells rarely beat a lucky reading, so EI
correctly goes to 10⁻⁷; what they do is sharpen the posterior around the peak,
which is the thing the run is actually graded on. EI going to zero says the
plate is unlikely to show a better number. It does not say the model has
finished learning where the peak is, and those come apart precisely when the
noise is large relative to what is left to learn.

**So the loop has no stopping rule, deliberately, and this is the measurement
that says it should not.** If anything the budgets here are tight rather than
generous: the six-nutrient curve has not flattened at thirty experiments, and
the two-nutrient worst run does not catch up to the mean until about well
fifteen. The number worth tuning is the budget, and upward.

## Quick start

Everything is Python 3.12 and five libraries. There is no service to configure,
no API key, no data to download: the simulator stands in for the lab, and the
one dataset the project needs is committed.

### Install

```bash
git clone https://github.com/natekred981/cell-culture-optimizer.git
```

```bash
cd cell-culture-optimizer && uv sync
```

That is the whole setup with [uv](https://docs.astral.sh/uv/) — it reads
`.python-version` and `uv.lock` and builds the environment from the exact
pinned versions. Without uv, the same pins install into an ordinary virtual
environment; activate it and drop the `uv run` prefix from every command below:

```bash
python3.12 -m venv .venv && source .venv/bin/activate && python -m pip install -r requirements.txt
```

### Run the simulation

The simulator is a function: hand it a formulation, it returns a noisy cell
count 72 hours later. `Panel.measure` is the only door to it, and it is what
every well in the project goes through.

```bash
uv run python -c "import numpy as np; from src.panel import SIX_NUTRIENT as p; print(p.measure([10.0, 2.0, 5.0, 3.0, 50.0, 10.0], np.random.default_rng(0)), 'cells'); print('\$%.2f per litre' % p.cost(np.array([[10.0, 2.0, 5.0, 3.0, 50.0, 10.0]]))[0])"
```

That doses glucose 10 mM, glutamine 2 mM, insulin 5 µg/mL, transferrin
3 µg/mL, selenium 50 nM and FGF2 10 ng/mL — a mediocre formulation, nowhere
near the best — and prints `2747 cells` and `$17.51 per litre`. Seed it
differently and the count moves by about 5%, which is the assay noise.

To regenerate the committed starting dataset:

```bash
uv run python -m src.generate_dataset
```

It rewrites `data/experiments.csv` **byte for byte**, so a clean `git status`
afterwards is the check that the simulator has not drifted. The file is
committed, so this is only needed after changing `src/simulation.py`.

### Run the optimizer

One sequential run: fit the GP, maximise Expected Improvement, run that well,
refit, ten times over, then recommend.

```bash
uv run python -m src.optimizer
```

It prints the formulation it chose at each iteration with the fold change that
came back, then the recommendation. Takes a few seconds. The same budget laid
out as plates instead — one at a time, two plates of five, one plate of ten,
and the three batch strategies — is:

```bash
uv run python -m src.batch
```

### Run the evaluation

This is the part worth running. It re-measures every comparison in this
README: both panels, the exploration margin, the plate layouts, the three
batch strategies, the cost ceilings, the learning curves and the stopping
rules, each against random search and a do-nothing control.

```bash
uv run python -m src.evaluation
```

It prints a table per section and takes **about half an hour**. Nothing is
cached, every number comes from a fresh run, and the seeds are fixed — so two
runs of this command agree exactly, and any difference from the tables above
is a real change in the code rather than noise.

### Redraw the figures

```bash
uv run python -m src.plot_results
```

Writes the four figures at the top of this README. Three are instant; the
budget curves take about five minutes, because they re-grade a recommendation
after every well of every run.

```bash
uv run python -m src.plot_search
```

Writes `figures/search_paths.png`, the figure in finding 1. A few seconds.

### Run the tests

```bash
uv run pytest -q
```

117 tests, about 80 seconds. They cover the response curves and the noise, the
panel and its preparable doses, the GP fit and the noise floor of finding 8,
plate selection, the cost metric and ceiling, and — the one that guards the
whole project — that the evaluation harness cannot see the answer it is
grading against.

### What you can expect to reproduce

| command | time | output |
|---|---|---|
| `python -m src.generate_dataset` | instant | `data/experiments.csv`, unchanged |
| `python -m src.optimizer` | seconds | one run, printed |
| `python -m src.batch` | seconds | five plate layouts, printed |
| `python -m src.plot_search` | seconds | 1 figure |
| `python -m src.plot_results` | ~5 min | 4 figures |
| `python -m src.evaluation` | ~30 min | every table in this README |
| `pytest -q` | ~80 s | 117 passing tests |

Long runs belong in the background. Nothing in the project writes outside
`data/`, `figures/` and the test cache, so a run leaves the repository clean
apart from the figures it was asked to redraw.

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
[`docs/simulation.md`](docs/simulation.md) checks that by probing every edge.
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
  [`docs/simulation.md`](docs/simulation.md) documents rather than hides.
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

## Results in full

Fifteen seeds, 10 experiments per run, graded on 30 confirmation wells.

**From 5 starting wells** — a quarter of the grid, so the surface is genuinely
underdetermined:

| method | mean | std | worst |
|---|---|---|---|
| bayesian | 11.968 | 0.730 | 10.095 |
| random | 11.817 | 0.736 | 10.240 |
| no new experiments | 7.813 | 3.632 | 1.760 |

**From all 20 starting wells:**

| method | mean | std | worst |
|---|---|---|---|
| no new experiments | 12.299 | 0.000 | 12.299 |
| random | 12.298 | 0.108 | 12.000 |
| bayesian | 12.259 | 0.158 | 11.936 |

A three-way tie, and that is the correct result. The full 5 × 4 grid already
pins the optimum well enough that 10 more experiments cannot improve on it. The
honest reading is that Bayesian optimization pays off when data is scarce, which
is exactly when anyone would reach for it.

## Project layout

```
docs/explanation.md           the project explained end to end, in nine parts
docs/simulation.md            what the simulator assumes, and its limits
data/experiments.csv          starting dataset (generated, committed)
notebooks/exploration.ipynb   the first look at the data (historical; see below)
src/simulation.py             ground-truth response surface
src/generate_dataset.py       noisy lab interface + starting grid
src/panel.py                  what the lab can dose: nutrients, ranges, steps, prices
src/model.py                  Gaussian process fit
src/acquisition.py            Expected Improvement
src/search.py                 maximising it without enumerating the space
src/optimizer.py              the experiment-picking loop
src/batch.py                  choosing a whole plate at once (three strategies)
src/evaluation.py             EI vs random vs do-nothing, and plate layouts
src/plot_style.py             the shared palette and axis habits
src/plot_search.py            draws figures/search_paths.png
src/plot_results.py           draws the other four figures
figures/search_paths.png      where each method spent its experiments
figures/response_surface.png  the simulated surface the optimizer searches
figures/gp_surface.png        what the GP believes, before and after a run
figures/gp_uncertainty.png    what it is unsure of, before and after a run
figures/budget_curves.png     BO against random search as the budget is spent
tests/test_simulation.py      the surface and the lab interface
tests/test_optimizer.py       the search space, incl. the finding-2 regression
tests/test_batch.py           plate selection, and what spreading costs
tests/test_panel.py           panels, preparable doses, space-filling designs
tests/test_cost.py            prices, the value metric, and the cost ceiling
tests/test_model.py           the GP fit, and the noise floor finding 8 added
tests/test_evaluation.py      the harness's blindness, and the learning curve
```

`notebooks/exploration.ipynb` is the exception to everything above: it is from
the first day of the project, imports nothing from `src/`, and shows none of
the current pipeline. It is kept as a record of the initial look at the twenty
wells, with its output cells saved so GitHub renders it without anyone running
it. Start anywhere else.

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

## Limitations

The limits worth knowing before quoting anything here, in roughly the order
they would bite.

**The surface is invented.** Every peak location, every curve exponent and the
whole premise that growth factorises into six dose–response curves times two
interactions is assumption. The nutrient identities and the mechanisms come
from serum-free media practice; none of the numbers was fitted to chicken
myoblast data, because no published titration of these six against chicken
myoblast growth exists to fit to. Nothing here is a claim about chicken cells,
or about what a real medium should contain.
[`docs/simulation.md`](docs/simulation.md) is the full accounting of what is
borrowed and what is made up.

**The noise model flatters the optimizer.** It is 5% Gaussian, independent
between wells, identical across the whole box, and stationary over time. A real
plate has edge effects, batch-to-batch variation in the medium, operator
differences and drift between the day the screen was run and the day the
optimizer's wells were run. Those are *correlated*, so the confirmation step —
30 replicates averaged down to about 1% — would not shrink them the way it
shrinks this noise. The experiment counts here are a property of independent
Gaussian noise and should not be read as "a real screen needs 30 wells".

**Nothing dies.** A growth factor of zero gives a fold change of exactly 1.0:
the cells sit there. A real bad well is informative in a way a flat one is not,
and 49% of dead wells here read *below* the number seeded, which a real assay
with a counting floor would not do. This is the simulator's largest single
departure from biology.

**One reading, one time point.** No growth curve, no lag phase, no nutrient
depletion, no waste accumulation over the 72 hours — which is precisely the
mechanism the one real measurement in the reading list
([O'Neill et al., 2022](https://doi.org/10.1038/s41538-022-00157-z)) was about.
Cells here do not consume what they are given.

**Costs are a shape, not a price list.** The prices are order-of-magnitude
stand-ins chosen so that recombinant proteins dominate and sugars are rounding
errors. Finding 7's conclusions *should* depend on that shape and not on the
digits, and that has not been tested against a second table.

**The comparisons are small.** Most sit at 15–30 seeds, which separates large
differences and leaves several of the interesting ones unresolved — and this
README says so each time rather than rounding them into wins. Several results
have already moved once when something upstream changed (findings 2, 3, 6 and 8
all record a number that shrank or reversed), which is the honest expectation
for the rest.

**Six nutrients is still small.** Real media have tens of components. Nothing
in the pipeline assumes a dimension, but nothing here has been run past six
either, and a GP with ARD is not obviously the right surrogate at thirty.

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

## Next

- Tune ξ rather than guessing it. 1.5 was chosen as "comfortably above the noise
  floor" and works, but nothing here shows it is the best choice. It is the last
  hand-set number in a project whose argument is "measure, don't assume". Finding
  8 makes this worth attempting: the GP's noise estimate used to be zero or
  double, and is now bounded by the assay's own, so it is a number that could
  carry a ξ.
- Find out why bounding the noise costs the two-nutrient panel. Finding 8 traces
  it to the restarts landing on a worse optimum of a multimodal marginal
  likelihood, not to over-smoothing, and eight times the restarts only half
  fixes it. A better-conditioned fit — bounding the length scales to the box,
  or starting the optimiser from the previous round's kernel — would test that
  story and might give back the 0.18 fold change it costs.
- Compare acquisition functions (Upper Confidence Bound, Probability of
  Improvement) on the same harness. Finding 9 sharpens what to look for: EI's
  magnitude carries no information about how much is left to learn, because it
  is scored against the best noisy well rather than against the posterior the
  recommendation comes from. An acquisition function that asks where the
  *recommendation* would move might, and that is a measurable difference
  rather than a preference.
- Size the budget by measurement instead of by round number. 10 experiments in
  two nutrients and 30 in six were chosen before anything was known; finding 9
  grades a run after every well and finds both curves still climbing at the
  budget, with the six-nutrient worst case a fold change and a half below its
  own mean. `evaluation.learning_curve` already produces the traces — the
  question is where the marginal well stops paying for itself, which is the
  number a lab planning a screen would ask for first.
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
