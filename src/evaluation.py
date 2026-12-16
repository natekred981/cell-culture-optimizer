# import numpy as np
# import pandas as pd

# from src.model import DATA
# from src.optimizer import build_grid, recommend, run_optimization
# from src.generate_dataset import simulate_experiment
# from src.simulation import simulation_formula

# TRUE_MAX = simulation_formula(18.73289, 3.82765) / 1000  # ≈ 12.43


# def true_fold_change(g, q):
#     # noise-free score of a recommendation
#     ...


# def run_random_search(df, n_iterations=10, seed=0):
#     # 1. rng = np.random.default_rng(seed)
#     # 2. pick n_iterations random (glucose, glutamine) points inside the SAME
#     #    bounds build_grid uses (min/max of the starting data)
#     # 3. simulate each with simulate_experiment and append rows, like the optimizer does
#     # 4. return df, recommend(df, build_grid(df))
#     ...


# def compare(seeds=range(5), n_iterations=10):
#     rows = []
#     for seed in seeds:
#         for method, run in [("bayesian", run_optimization), ("random", run_random_search)]:
#             # run it from the original 20 wells, score the recommendation,
#             # append dict(method=..., seed=..., glucose=..., glutamine=...,
#             #             true_fold=..., regret=...)
#             ...
#     return pd.DataFrame(rows)


# if __name__ == "__main__":
#     results = compare()
#     print(results.groupby("method")[["true_fold", "regret"]].agg(["mean", "std"]))