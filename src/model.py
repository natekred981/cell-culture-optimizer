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


def fit_gp(df):
    X = df[["glucose_mM", "glutamine_mM"]].values
    y = df["fold_change"].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    kernel = (
        ConstantKernel(1.0) *
        Matern(length_scale=[1.0, 1.0], nu=2.5) +  # one length scale per nutrient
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
