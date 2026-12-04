import csv
import numpy as np
from pathlib import Path
from src.simulation import simulation_formula


N_EXPERIMENTS = 20
GLUCOSE_MM = [2,8,16,20,35]
GLUTAMINE_MM = [0.5,1.5,4.5,7.5]
OUTPUT = Path(__file__).resolve().parent.parent / "data" / "experiments.csv"
COLUMNS = ["well_id", "glucose_mM", "glutamine_mM", "initial_cells", "final_cells", "fold_change"]



def simulate_experiment(glucose_mM, glutamine_mM,
                        initial_cells=1000, cv=0.05, rng=None):

    if rng is None:
        rng = np.random.default_rng()

    expected_cells = simulation_formula(
        glucose_mM,
        glutamine_mM,
        initial_cells=initial_cells
    )

    std_dev = expected_cells * cv

    observed_cells = rng.normal(expected_cells, std_dev)

    return max(0, round(observed_cells))


def write_csv(initial_cells=1000, seed=42):
    rng = np.random.default_rng(seed)
    with open(OUTPUT, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        well = 1
        for glucose in GLUCOSE_MM:
            for glutamine in GLUTAMINE_MM:
                final_cells = simulate_experiment(glucose, glutamine, initial_cells, rng=rng)
                writer.writerow([f"W{well:03d}", glucose, glutamine, initial_cells,
                                 final_cells, round(final_cells / initial_cells, 3)])
                well += 1


if __name__ == "__main__":
    write_csv()

