# What the simulator is, and what it is not

`src/simulation.py` is a synthetic response surface. It is a plausible-looking
function, not a model fitted to chicken myoblast data, and **no number in it was
measured in a lab.** Nothing downstream of it should be read as a claim about
chicken cells; the claims this project makes are about the optimizer, which
would behave much the same on any surface of this shape.

This note says what the surface does, which parts are motivated by biology and
which are invented for the search problem, and where it would mislead someone
who took it literally. Everything quoted here was measured by running the code,
not read off the source.

## The shape of it

Each nutrient has a **dose–response curve** returning a growth factor between 0
and 1: zero at starvation, one at that nutrient's own optimum, back to zero at
the concentration where it turns toxic. One function, `dose_response`, draws all
six from four numbers — `(peak, zero, rise, fall)`:

```
below the peak:  1 − ((peak − c) / peak) ** rise
above the peak:  1 − ((c − peak) / (zero − peak)) ** fall
outside (0, zero): 0
```

`rise` and `fall` are the exponents either side of the peak. Above 1 they give a
broad plateau, below 1 a cliff. They are what makes the six curves differ in
shape rather than only in units, and they are pure invention: a real curve would
come from a titration, and no titration anywhere in the literature produces a
`fall` exponent.

The six curves multiply together, times two interaction terms, into a single
growth factor, which then drives 72 hours of exponential growth from 1,000
cells at `mu_max = 0.035 / h`:

```
cells = 1000 * exp(0.035 * growth_factor * 72)
```

So the growth factor is the fraction of the maximum growth rate the medium
supports. At its best the whole surface reaches a growth factor of 1, a fold
change of **12.43**, and a doubling time of **19.8 hours**. At a growth factor of
0 the fold change is exactly 1.0: the well is static. Nothing in this simulator
kills cells, which is the first thing it gets wrong (below).

### Where the optima are

Deliberately not written down here. Each nutrient's optimum is the first entry
of its tuple in `src/simulation.py`, and reading them is how you check the
optimizer's work — but the project's rule is that no optimum appears in the
README, the docs, the evaluation harness or the tests, so that nothing grading a
recommendation can be accused of having seen the answer. The tests locate the
peaks by scanning the curves. See `CLAUDE.md`.

What can be said about the curves without quoting where they peak:

| nutrient | shape | `rise` | `fall` |
|---|---|---|---|
| glucose | tolerates excess far better than starvation | 2.0 | 2.0 |
| glutamine | rises steeply, falls faster than it rises | 3.0 | 2.0 |
| insulin | broad plateau, very hard to overdose | 3.0 | 4.0 |
| transferrin | wide useful range, overloads at the top | 3.0 | 3.0 |
| selenium | narrow window, sharply toxic above it | 2.0 | 0.7 |
| FGF2 | middling in both directions | 2.5 | 2.0 |

(The exponents are not the answer to anything: they say how each curve bends,
not where it peaks.)

Checked by probing every edge: every optimum lies strictly inside the box the
search is given, none within the outer fifth of any range, and every box top
stops short of the concentration where that nutrient's curve reaches zero. The
search is never asked to extrapolate, never handed a free answer at a corner,
and never allowed to dose a nutrient to true toxicity.

## What each nutrient is standing in for

The *identities* are chosen from real serum-free media practice; the *numbers*
are not. The four later additions are the ITS supplement (insulin, transferrin,
selenium), which is standard in serum-free culture, plus FGF2, the mitogen that
dominates both the biology and the cost of myoblast media.

- **Glucose** — carbon source. Chicken muscle precursors are reported to draw
  glucose down more slowly and less completely than mouse C2C12 cells
  ([O'Neill et al., 2022](https://doi.org/10.1038/s41538-022-00157-z)), which is
  the kind of species difference this project exists to motivate. The curve's
  tolerance of excess is a guess, loosely motivated by media routinely being run
  at high glucose without obvious harm.
- **Glutamine** — carbon and nitrogen source, the most-consumed amino acid in
  the O'Neill cultures. The penalty for excess stands in for ammonia
  accumulation from glutamine metabolism, which is a real and well-documented
  inhibitor of proliferation — but the simulator has no ammonia, no time course
  and no waste products. The toxic arm is a shape, not a mechanism.
- **Insulin** — survival and uptake signalling, in ITS at roughly 10 µg/mL
  ([Thermo Fisher ITS-G](https://www.thermofisher.com/order/catalog/product/41400045)),
  and 20 µg/mL in B8/Beefy-9-style formulations. The simulated optimum is in that
  neighbourhood. The broad plateau gestures at receptor desensitisation only
  setting in far above the working dose.
- **Transferrin** — iron carrier, around 5.5 µg/mL in ITS and 20 µg/mL in B8.
- **Selenium** — cofactor for glutathione peroxidase. Selenite is genuinely the
  component with the narrowest window: ~40–100 nM maximally induces glutathione
  peroxidase in cultured cells ([Sandström et al., 1989](https://www.osti.gov/biblio/6323702)),
  while 100 µM lyses hepatocytes within hours. The simulated curve has the right
  qualitative story — essential in trace amounts, toxic not far above them — and
  an invented sharpness.
- **FGF2** — the main myoblast mitogen and the main cost driver. O'Neill et al.
  found chicken cells depleting FGF2 over a culture, though a roughly tenfold
  drop did not visibly slow the fibroblasts. The simulated fall above the optimum
  stands in for high FGF2 holding cells out of differentiation; in a 72-hour
  proliferation assay this is the least defensible of the six curves.

**None of these sources titrates its nutrient against chicken myoblast growth.**
What the literature supplies is working concentrations and mechanisms. Every
peak location, every exponent and the whole idea that growth is separable into
six curves is assumption.

## The two interactions

Without interactions the six-nutrient problem would be six one-nutrient
problems, and the search would be uninteresting. Two couplings prevent that:

**Transferrin × selenium (`oxidative_balance`).** Iron arrives on transferrin;
selenium covers the oxidative load it creates. The term is
`1 − 0.6 × iron_load × (1 − cover)`, with iron load capped at 1.5× and cover at
1.0, so the worst case retains 10% of growth. The effect is real: with selenium
at a twentieth of its optimum, the best transferrin dose falls to **0.51×** what
it is at replete selenium — the optimum of one nutrient moves with the other, so
neither can be read off the data alone. The *mechanism* is textbook; the
coefficient 0.6 and the 1.5× cap are invented.

**Insulin × FGF2 (`mitogen_drive`).** Partly redundant mitogenic pathways,
blended by a constant `redundancy = 0.45` between "both required" (the product)
and "either will do" (the probabilistic sum). Either mitogen at its optimum with
the other at zero gives a growth factor of 0.45, a fold change of **3.11**; both
at zero gives 1.0, no growth. This changes the height of the surface more than
the location of its peak. The redundancy is motivated — insulin and FGF2 do
drive overlapping pathways — and 0.45 is a number someone chose.

## The noise, and the lab interface

`Panel.measure` is the only door to the biology. It computes the true cell count,
then draws one Gaussian sample with a standard deviation of 5% of that count,
rounds it, and floors it at zero. Measured over 20,000 replicate wells at a good
formulation: mean/true **1.0001**, realised CV **0.0495**, skew **−0.013**,
lag-1 correlation **0.005**. The noise is unbiased, the right size, symmetric
and independent, exactly as advertised.

What that implies, and what a lab would not recognise:

- **Noise is proportional, so a dead well is quiet.** A static well reads 1,000
  ± 50 cells, and **49%** of dead wells read below the number seeded. Real assays
  have a counting floor and a background that do not shrink to nothing.
- **It is Gaussian, not lognormal**, so wells can in principle read negative;
  over 20,000 draws the lowest was a fold change of 0.78, and the floor at zero
  has never bound. Real replicate counts are right-skewed.
- **Every well is independent.** No plate edge effects, no batch-to-batch
  variation in the medium, no operator, no drift between the day the screen was
  run and the day the optimizer's wells were run. In a real lab these dominate,
  and the confirmation step — 30 replicates averaged down to ~1% — would not
  shrink them, because they are not independent across replicates.
- **One reading per well, at one time point.** No growth curve, no death phase,
  no nutrient depletion over the 72 hours. Cells do not consume what they are
  given, which is precisely the mechanism O'Neill et al. measured.

## Reproducibility

Everything is seeded through explicit `numpy` generators, and nothing touches
the global RNG. Verified by running it:

- The same seed gives identical wells: 50 replicate measurements, twice, equal.
  Different seeds differ.
- The two noisy doors agree exactly — `Panel.measure` and
  `generate_dataset.simulate_experiment` return the same count for the same seed
  across 200 seeds, so the committed CSV and the live panel are the same assay.
- A whole six-nutrient starting screen reproduces exactly at the same seed.
- A complete 10-experiment optimizer run reproduces exactly: identical wells
  chosen in the same order and an identical final recommendation, on both panels,
  re-run across several seeds.
- `data/experiments.csv` regenerates byte for byte.

So **any difference between two runs is a real change in the code, never noise.**
That is what makes the README's numbers comparable across months.

Across different seeds the optimizer's own variability is visible, which is the
point of reporting standard deviations: over 15 seeds, confirmed fold change is
11.968 ± 0.730 in two nutrients, from 10 experiments.

That figure used to read 12.232 ± 0.164, and this document went on quoting it
long after finding 8 superseded it — which is exactly the failure the paragraph
above describes, committed in the file that warns against it. A six-nutrient
figure once sat beside it and is dropped rather than guessed at, since the
README's six-nutrient comparisons run 30 experiments, not 10. Take any number
here as subordinate to the README's.

A seed-dependence worth knowing about: in the committed 20-well grid the best
single well is W015, but that is a property of seed 42. Re-running the same grid
under 1,000 noise seeds, the best well is at (20 mM, 4.5 mM) 76% of the time and
at (16 mM, 4.5 mM) the other 24%. The best observed well is a noisy statistic,
which is why `recommend` returns the GP's predicted peak instead.

## Boundaries

Probed by evaluating the surface at and beyond every edge:

- At or below zero concentration, and at or above the toxic concentration, every
  curve returns exactly 0 and stays there — at 2× the toxic dose, at 1e9, at
  infinity. Nothing wraps around, turns negative, or comes back to life.
- The growth factor stays within [0, 1] over 200,000 random formulations drawn
  from the whole viable region, and reaches 1 only with every nutrient at its own
  optimum.
- A growth factor of 0 means a fold change of exactly 1.0, never less. **Cells
  never die, never lyse, never detach.** A formulation with no glucose at all
  returns precisely the number of cells seeded. This is the simulator's largest
  single departure from biology, and it flatters the optimizer: a real bad well
  is informative in a way a flat one is not.
- `NaN` in gives `NaN` out, unguarded. Not reachable through a `Panel`, which
  clips and snaps every dose first.
- **The curves are continuous but not everywhere smooth.** Selenium's `fall`
  exponent is below 1, so its curve has a cusp: the slope just above the optimum
  measures −4, then −16, then −63 as you approach it. The other five curves have
  bounded slopes everywhere. A GP with a Matérn ν = 2.5 kernel assumes two
  derivatives, so around the selenium optimum the model is fitting something
  rougher than its own assumptions — a known and deliberate mismatch, but one
  worth remembering before blaming the search for imprecision there.
- Within the six-nutrient box, **46% of formulations give a fold change below 2**
  and 5.5% are essentially dead. That dead volume is not a bug; finding 4 in the
  README turns on it.

## What this surface cannot support

A short list of conclusions this project is *not* entitled to draw:

- Any statement about where chicken myoblast optima actually lie, or what a real
  medium should contain.
- Any claim about how many wet-lab experiments a real optimization would need.
  Real noise is larger, correlated and partly systematic; the experiment count
  here is a property of 5% independent Gaussian noise on a smooth six-dimensional
  product.
- Any claim about media cost in dollars. `Panel`'s prices are order-of-magnitude
  stand-ins chosen so the *shape* is right — recombinant proteins dominate,
  sugars and salts are rounding errors. Finding 7's conclusions should survive a
  different price table; that has not been tested.
- Any ranking of which nutrients matter in real cells. The influence ranking the
  GP recovers is a ranking of *this surface's* sensitivities, which were chosen.

What it does support is everything the README actually claims: that an
exploration margin set below the noise floor makes EI lose to random search, that
a search box inferred from data can exclude the answer, what rounds of feedback
are worth against plate size, how the advantage over random search changes with
dimension, and why a ratio objective breaks where a constraint does not. Those
are properties of optimizers meeting a noisy, bounded, interacting response
surface — and that is what this simulator honestly is.
