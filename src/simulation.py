"""The ground-truth response surface: chicken myoblast growth in six nutrients.

Every curve returns a growth factor from 0 to 1 -- zero at starvation, one at
that nutrient's optimum, falling back to zero when the concentration turns
toxic. The curves differ in how sharply they rise and fall, which is what makes
the surface worth searching rather than guessable.

Two of the six do not act independently:

  * Iron arrives on transferrin, and selenium is the cofactor for the enzymes
    that handle the resulting oxidative load. Iron without selenium damages
    cells, so transferrin's benefit depends on how much selenium is present.
  * Insulin and FGF2 drive partly redundant mitogenic pathways, so they
    combine somewhere between "both required" and "either will do".

`simulation_formula` keeps its two-argument form: the four nutrients added
later default to their own optima, so the original glucose x glutamine surface
is exactly a slice through this one and every earlier result still holds.
"""

import numpy as np

# Each nutrient's shape: (peak, zero, rise, fall). `rise` and `fall` are the
# exponents either side of the peak -- a large exponent means a broad plateau,
# one below 1 means a sharp cliff.
GLUCOSE = (18.73289, 80.0, 2.0, 2.0)       # mM
GLUTAMINE = (3.82765, 8.0, 3.0, 2.0)       # mM
INSULIN = (9.6174, 60.0, 3.0, 4.0)         # ug/mL, tolerates excess well
TRANSFERRIN = (6.8423, 50.0, 3.0, 3.0)     # ug/mL
SELENIUM = (27.3918, 260.0, 2.0, 0.7)      # nM, selenite is sharply toxic
FGF2 = (18.4057, 90.0, 2.5, 2.0)           # ng/mL

# How much of transferrin's iron load selenium has to cover before the cell
# starts taking oxidative damage, and how far that damage can go.
OXIDATIVE_STRENGTH = 0.6
# 0 = insulin and FGF2 are both required, 1 = either one alone suffices.
MITOGEN_REDUNDANCY = 0.45


def dose_response(concentration, peak, zero, rise=2.0, fall=2.0):
    """Growth factor (0-1): 0 at or below 0, 1 at the peak, 0 at or above zero."""
    if concentration <= 0 or concentration >= zero:
        return 0.0
    if concentration <= peak:
        return 1.0 - ((peak - concentration) / peak) ** rise
    return 1.0 - ((concentration - peak) / (zero - peak)) ** fall


def glucose_effect(glucose_mM, peak=GLUCOSE[0], zero=GLUCOSE[1]):
    """Tolerates excess far better than starvation."""
    return dose_response(glucose_mM, peak, zero, GLUCOSE[2], GLUCOSE[3])


def glutamine_effect(glutamine_mM, peak=GLUTAMINE[0], zero=GLUTAMINE[1]):
    """Rises quickly, so slightly too little costs less than too much."""
    return dose_response(glutamine_mM, peak, zero, GLUTAMINE[2], GLUTAMINE[3])


def insulin_effect(insulin_ug_mL, peak=INSULIN[0], zero=INSULIN[1]):
    """Broad plateau: hard to overdose until receptor desensitisation sets in."""
    return dose_response(insulin_ug_mL, peak, zero, INSULIN[2], INSULIN[3])


def transferrin_effect(transferrin_ug_mL, peak=TRANSFERRIN[0], zero=TRANSFERRIN[1]):
    """Iron carrier; useful across a wide range, overloading at the top."""
    return dose_response(transferrin_ug_mL, peak, zero, TRANSFERRIN[2], TRANSFERRIN[3])


def selenium_effect(selenium_nM, peak=SELENIUM[0], zero=SELENIUM[1]):
    """Narrow window: essential in trace amounts, toxic not far above them."""
    return dose_response(selenium_nM, peak, zero, SELENIUM[2], SELENIUM[3])


def fgf2_effect(fgf2_ng_mL, peak=FGF2[0], zero=FGF2[1]):
    """The main myoblast mitogen; too much pushes cells out of proliferation."""
    return dose_response(fgf2_ng_mL, peak, zero, FGF2[2], FGF2[3])


def oxidative_balance(transferrin_ug_mL, selenium_nM, strength=OXIDATIVE_STRENGTH):
    """What transferrin's iron costs when there isn't the selenium to handle it.

    1.0 means the cell is covered. The penalty grows with the iron delivered and
    shrinks with the selenium available, so neither nutrient can be read off
    the data without knowing the other -- the surface does not separate.
    """
    iron_load = min(transferrin_ug_mL / TRANSFERRIN[0], 1.5) if transferrin_ug_mL > 0 else 0.0
    cover = min(max(selenium_nM, 0.0) / SELENIUM[0], 1.0)
    return 1.0 - strength * iron_load * (1.0 - cover)


def mitogen_drive(insulin_ug_mL, fgf2_ng_mL, redundancy=MITOGEN_REDUNDANCY):
    """Insulin and FGF2 blended between 'both required' and 'either will do'."""
    a = insulin_effect(insulin_ug_mL)
    b = fgf2_effect(fgf2_ng_mL)
    both_required = a * b
    either_suffices = 1.0 - (1.0 - a) * (1.0 - b)
    return (1.0 - redundancy) * both_required + redundancy * either_suffices


def growth_factor(glucose_mM, glutamine_mM,
                  insulin_ug_mL=INSULIN[0], transferrin_ug_mL=TRANSFERRIN[0],
                  selenium_nM=SELENIUM[0], fgf2_ng_mL=FGF2[0]):
    """The whole surface, 0 to 1. Every nutrient defaults to its own optimum."""
    return (glucose_effect(glucose_mM)
            * glutamine_effect(glutamine_mM)
            * transferrin_effect(transferrin_ug_mL)
            * selenium_effect(selenium_nM)
            * mitogen_drive(insulin_ug_mL, fgf2_ng_mL)
            * oxidative_balance(transferrin_ug_mL, selenium_nM))


def simulation_formula(glucose_mM, glutamine_mM,
                       insulin_ug_mL=INSULIN[0], transferrin_ug_mL=TRANSFERRIN[0],
                       selenium_nM=SELENIUM[0], fgf2_ng_mL=FGF2[0],
                       initial_cells=1000, hours=72, mu_max=0.035):
    """Cells after `hours` of growth at a rate set by the growth factor."""
    gf = growth_factor(glucose_mM, glutamine_mM, insulin_ug_mL,
                       transferrin_ug_mL, selenium_nM, fgf2_ng_mL)

    return initial_cells * np.exp(mu_max * gf * hours)
