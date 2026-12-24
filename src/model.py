from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    ConstantKernel,
    Matern,
    WhiteKernel
)

DATA = Path(__file__).resolve().parent.parent / "data" / "experiments.csv"

# sklearn's own floor for WhiteKernel, used when the data cannot say what the
# noise is (one well, or every well identical).
DEFAULT_NOISE_FLOOR = 1e-5


def noise_floor(y, cv):
    """The smallest noise level the assay can honestly have, in GP units.

    The assay's CV is a property of the instrument, known before any well is
    run -- the same kind of fact as a price, not a peek at the answer. Left
    unbounded, the marginal likelihood puts it at zero: with thirty wells in
    six dimensions every point is isolated, so all the scatter can be read as
    signal and the GP interpolates noisy readings exactly. It did so in every
    six-nutrient screen measured.

    Noise here is proportional to the reading, and a single WhiteKernel term is
    homoscedastic, so the floor is the mean variance over the wells in hand,
    cv^2 * mean(y^2). `normalize_y` divides the targets by their standard
    deviation, so the bound has to be divided by their variance to match.
    """
    spread = float(np.var(y))
    if spread <= 0:  # one well, or every well the same: nothing to scale by
        return DEFAULT_NOISE_FLOOR
    return max(DEFAULT_NOISE_FLOOR, float(cv ** 2 * np.mean(np.square(y)) / spread))


def fit_gp(df, panel=None):
    """Fit a GP to the wells in df. `panel` says which columns are nutrients.

    One length scale per nutrient (ARD), so the fitted kernel reports how fast
    growth responds to each one relative to the range it was varied over --
    with six nutrients that is a result in itself, not just a diagnostic.

    The noise term is bounded below by what the assay is known to do; see
    `noise_floor` for why it has to be.
    """
    from src.panel import NOISE_CV, TWO_NUTRIENT  # imported here to avoid a cycle
    panel = panel or TWO_NUTRIENT

    X = df[panel.columns].values
    y = df["fold_change"].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    floor = noise_floor(y, NOISE_CV)
    kernel = (
        ConstantKernel(1.0) *
        Matern(length_scale=np.ones(panel.dim), nu=2.5) +
        WhiteKernel(noise_level=max(0.01, floor), noise_level_bounds=(floor, 1e5))
    )

    gp = GaussianProcessRegressor(
        kernel=kernel,
        normalize_y=True,
        n_restarts_optimizer=5,
        random_state=42
    )
    gp.fit(X_scaled, y)
    return gp, scaler


def length_scales(gp, panel):
    """The fitted ARD length scales, smallest first: which nutrients matter."""
    scales = np.atleast_1d(gp.kernel_.k1.k2.length_scale)
    order = np.argsort(scales)
    return [(panel.labels[i], float(scales[i])) for i in order]


if __name__ == "__main__":
    df = pd.read_csv(DATA)
    gp, scaler = fit_gp(df)
    new_experiment = np.array([[18, 3]])
    new_experiment_scaled = scaler.transform(new_experiment)
    prediction, uncertainty = gp.predict(
        new_experiment_scaled,
        return_std=True
    )
    print(prediction, uncertainty)
