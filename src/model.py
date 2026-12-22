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


def fit_gp(df, panel=None):
    """Fit a GP to the wells in df. `panel` says which columns are nutrients.

    One length scale per nutrient (ARD), so the fitted kernel reports how fast
    growth responds to each one relative to the range it was varied over --
    with six nutrients that is a result in itself, not just a diagnostic.
    """
    from src.panel import TWO_NUTRIENT  # imported here to avoid a cycle
    panel = panel or TWO_NUTRIENT

    X = df[panel.columns].values
    y = df["fold_change"].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    kernel = (
        ConstantKernel(1.0) *
        Matern(length_scale=np.ones(panel.dim), nu=2.5) +
        WhiteKernel(noise_level=0.01)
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
