# Cell Culture Optimizer

Find the glucose concentration that makes chicken skeletal muscle cells
(myoblasts) grow best, using as few experiments as possible.

Wet-lab experiments are slow and expensive, so this project uses a **simulator**
in place of the lab. You give it a glucose concentration and it returns a
realistic, noisy cell count after 72 hours. The goal is to build an optimizer
that starts from a small set of experiments and picks the next ones to run
until it finds the best concentration.

> **Status:** the simulator, the starting dataset and an exploration notebook
> are working. The optimizer modules (`model.py`, `acquisition.py`,
> `optimizer.py`, `experiment.py`, `evaluation.py`), the backend, the frontend
> and the Dockerfile are empty placeholders for now.

## Quick start

Requires Python 3.12. Commands run from the project root.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pandas matplotlib ipykernel pytest

python3 -m src.generate_dataset   # writes data/experiments.csv
pytest                            # runs the tests
```

Then open `notebooks/exploration.ipynb` and select the `.venv` kernel.

## The glucose growth model

`src/simulation.py` models growth with a custom glucose response curve,
`glucose_effect`. It gives a growth factor from 0 to 1 and is made of two
parabolas that meet at the peak:

| Glucose | Growth factor |
|---|---|
| 0 mM | 0: no energy, no growth |
| **18.73289 mM** | **1: best growth (the peak)** |
| 80 mM and above | 0 |

- **Below the peak** the curve rises over 0 → 18.73 mM.
- **Above the peak** it falls over 18.73 → 80 mM, a span more than three times
  wider, so growth drops off slowly. For example, 10 mM below the peak gives
  0.71, while 10 mM above it gives 0.97.
- **At the peak** both parabolas are flat, so the curve has no kink.

```
growth factor = 1 - ((glucose - 18.73289) / width)²
width = 18.73289           below the peak
width = 80 - 18.73289      above the peak
```

The growth factor then drives a simulated 72-hour culture:

1. **Growth rate.** The peak growth rate (0.035 per hour, about a 20-hour
   doubling time) is scaled by the growth factor.
2. **Logistic growth.** Cells grow from 50,000 toward a confluence cap of
   1.2 million per well.
3. **Die-off.** Cells away from the peak die off, more the further they are. At
   0 mM or 80 mM, fewer cells are left than were seeded.
4. **Noise.** About 8% biological and pipetting variation is added, plus
   cell-counting error.

The peak, the zero point and every other constant are fields on
`GrowthParams`, so you can try a different curve without editing the code:

```python
import random
from src.simulation import GrowthParams, simulate_growth, objective

simulate_growth(18.7, rng=random.Random(0))
# {'initial_cells': 50000, 'final_cells': ..., 'fold_change': ..., 'growth_rate': ...}

objective(18.7)                                       # just the final cell count
simulate_growth(18.7, params=GrowthParams(glucose_peak_mM=25.0))
```

## The starting dataset

`data/experiments.csv` holds **20 experiments**, one well each, all at
different glucose concentrations:

- **Spread across the full range.** The 0–80 mM range is split into 20 bands
  of 4 mM each, with one experiment at a random spot in each band.
- **None at the peak.** No experiment is within 1.5 mM of the peak, so an
  optimizer still has to find it.
- **Same file every run.** Fixed seeds pick the concentrations
  (`DESIGN_SEED`) and the noise (`NOISE_SEED`).

| Column | Meaning |
|---|---|
| `well_id` | Experiment ID (`W001`–`W020`) |
| `glucose_mM` | Glucose concentration, mM (0.1 mM precision) |
| `initial_cells` | Cells seeded at the start (always 50,000) |
| `final_cells` | Cells counted after 72 h, including simulated noise |
| `fold_change` | `final_cells / initial_cells`; above 1 means the cells grew, below 1 means they died off |

Because of noise and the flat top of the curve, the best single experiment
isn't necessarily the one closest to the peak. In the current file, 25.2 mM
beats 20.5 mM.

## Project layout

```
data/experiments.csv        starting dataset (generated)
notebooks/exploration.ipynb the glucose curve and the 20 experiments
src/simulation.py           glucose growth model and simulator
src/generate_dataset.py     builds the 20-experiment starting design
src/model.py                (planned) model of growth from experiments so far
src/acquisition.py          (planned) scores which experiment to run next
src/optimizer.py            (planned) the experiment-picking loop
src/experiment.py           (planned)
src/evaluation.py           (planned) measures how well the optimizer did
tests/test_simulation.py    tests for the curve, the simulator and the dataset
backend/, frontend/         (planned) app
Dockerfile                  (planned)
```
