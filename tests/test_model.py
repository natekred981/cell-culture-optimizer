"""Tests for the GP fit, and in particular for its noise term.

These stay blind: wells come through `Panel.measure` like any other, and
nothing here imports the simulator or knows where the optimum is.
"""

import numpy as np
import pandas as pd
import pytest

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler

from src.model import DATA, DEFAULT_NOISE_FLOOR, fit_gp, noise_floor
from src.panel import NOISE_CV, SIX_NUTRIENT, TWO_NUTRIENT


def fitted_noise_as_fold_change(gp):
    """The fitted noise term back in the units the wells were read in."""
    return float(np.sqrt(gp.kernel_.k2.noise_level) * gp._y_train_std)


def test_the_noise_term_never_falls_below_what_the_assay_does():
    """The bug this guards: with 30 wells in six dimensions the marginal
    likelihood drove WhiteKernel to its lower bound in 16 screens out of 16,
    fitting a noise of 0.004 fold change where the assay does about 0.3. The
    GP then treated noisy readings as exact, and the project's plan to set the
    EI margin from the GP's own noise estimate rested on that number.
    """
    for seed in range(4):
        df = SIX_NUTRIENT.starting_data(30, seed=seed)
        gp, _ = fit_gp(df, SIX_NUTRIENT)

        typical = np.sqrt(np.mean(np.square(df.fold_change.values)))
        assert fitted_noise_as_fold_change(gp) >= 0.9 * NOISE_CV * typical


def test_a_fitted_gp_does_not_interpolate_noisy_wells():
    """A GP that passes exactly through every reading has decided the assay is
    perfect. Averaged over the wells it was given, it should miss by something.
    """
    for panel, n_wells in ((SIX_NUTRIENT, 30), (TWO_NUTRIENT, 12)):
        df = panel.starting_data(n_wells, seed=0)
        gp, scaler = fit_gp(df, panel)

        predicted = gp.predict(scaler.transform(df[panel.columns].values))
        residual = np.abs(predicted - df.fold_change.values).mean()
        assert residual > 0.1 * NOISE_CV * df.fold_change.mean()


def test_the_noise_floor_does_not_depend_on_the_units_of_the_readings():
    """It is a coefficient of variation, so reading in cells rather than fold
    change must not move it. A floor that tracked the scale of y would be a
    floor on the signal, not on the noise.
    """
    y = np.array([1.1, 2.4, 7.9, 11.3, 4.0])
    for factor in (1e-3, 1.0, 1000.0):
        assert noise_floor(y * factor, NOISE_CV) == pytest.approx(
            noise_floor(y, NOISE_CV))


def test_a_degenerate_screen_still_fits():
    """Identical readings leave nothing to scale the noise against. The floor
    falls back rather than dividing by zero, and the fit still returns.
    """
    assert noise_floor(np.array([5.0]), NOISE_CV) == DEFAULT_NOISE_FLOOR
    assert noise_floor(np.full(4, 2.0), NOISE_CV) == DEFAULT_NOISE_FLOOR

    flat = pd.DataFrame({"glucose_mM": [5.0, 10.0, 15.0],
                         "glutamine_mM": [1.0, 2.0, 3.0],
                         "fold_change": [4.0, 4.0, 4.0]})
    gp, _ = fit_gp(flat, TWO_NUTRIENT)
    assert np.isfinite(gp.kernel_.k2.noise_level)


def test_the_floor_agrees_with_the_data_where_the_data_can_speak():
    """The floor is calibrated, not a thumb on the scale. Twenty wells over two
    nutrients are enough to estimate the noise, and there the unbounded fit and
    the floor must land in the same place -- otherwise the bound would be a
    prior masquerading as a measurement, and the six-nutrient fits it rescues
    would be getting a number chosen rather than known.
    """
    df = pd.read_csv(DATA)
    y = df.fold_change.values

    unbounded = GaussianProcessRegressor(
        kernel=(ConstantKernel(1.0) * Matern(length_scale=np.ones(2), nu=2.5)
                + WhiteKernel(noise_level=0.01)),
        normalize_y=True, n_restarts_optimizer=5, random_state=42,
    ).fit(StandardScaler().fit_transform(df[TWO_NUTRIENT.columns].values), y)

    assert unbounded.kernel_.k2.noise_level == pytest.approx(
        noise_floor(y, NOISE_CV), rel=0.05)
