import numpy as np
from scipy.stats import norm

# The margin a candidate must clear, in fold change, because that is the unit
# the assay's noise is in. Named so the cost-aware search can rescale it
# rather than re-guess it; see finding 1 for what setting it badly costs.
XI = 1.5


def expected_improvement(mu, sigma, f_best, xi=XI):
    """How much a new experiment is expected to beat f_best.

    mu, sigma: GP mean and std (arrays).
    xi: margin a candidate must clear before it counts as an improvement.
        Set it above the experimental noise (~0.6 fold change at 5% CV here),
        or EI chases differences the assay cannot measure: it re-tests the same
        spot, leaves the surface unmapped, and recommends the grid edge.
    """
    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    improvement = mu - f_best - xi
    with np.errstate(divide="ignore", invalid="ignore"):
        Z = improvement / sigma
        ei = improvement * norm.cdf(Z) + sigma * norm.pdf(Z)
    return np.where(sigma > 0, ei, 0.0)
    # 1. avoid dividing by zero where sigma is 0
    # 2. Z = (mu - f_best - xi) / sigma
    # 3. EI = (mu - f_best - xi) * norm.cdf(Z) + sigma * norm.pdf(Z)
    # 4. return 0 wherever sigma is 0

if __name__ == "__main__":
    GP_predicted_fold_change = np.array([11.5, 11.0, 9.0]); GP_uncertainty = np.array([0.2, 1.5, 3.0])
    a = (expected_improvement(GP_predicted_fold_change, GP_uncertainty, f_best=11.9, xi=0))
    print(a)