import numpy as np


def glucose_effect(glucose_mM, peak=18.73289, zero=80.0):
    """Growth factor (0-1): 0 at 0 mM, 1 at the peak."""
    if glucose_mM <= 0 or glucose_mM >= zero:
        return 0.0

    width = peak if glucose_mM <= peak else zero - peak

    return 1.0 - ((glucose_mM - peak) / width) ** 2


def glutamine_effect(glutamine_mM, peak=3.82765, zero=8.0):
    """Growth factor (0-1): 0 at 0 mM, rises quickly to 1 at the peak."""
    if glutamine_mM <= 0 or glutamine_mM >= zero:
        return 0.0

    if glutamine_mM <= peak:
        return 1.0 - ((peak - glutamine_mM) / peak) ** 3

    return 1.0 - ((glutamine_mM - peak) / (zero - peak)) ** 2


def simulation_formula(glucose_mM, glutamine_mM,
                       initial_cells=1000, hours=72, mu_max=0.035):

    growth_factor = glucose_effect(glucose_mM) * glutamine_effect(glutamine_mM)

    total_cells = initial_cells * np.exp(mu_max * growth_factor * hours)

    return total_cells