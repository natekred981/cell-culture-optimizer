# Reading List: Cultivated Meat Media Optimization

## Done
- **O'Neill et al. (2022)**: *Spent media analysis suggests cultivated meat media will require species and cell type optimization.* npj Science of Food.

## Next up (in order)
1. **Cosenza et al. (2022)**: *Multi-information source Bayesian optimization of culture media for cellular agriculture.* Biotechnology and Bioengineering.
   - Focus on: how the optimization problem is set up (inputs and outputs), why they combine multiple information sources, and how many experiments it takes compared with a DoE or random baseline.
2. **Narayanan et al. (2025)**: *Accelerating cell culture media development using Bayesian optimization-based iterative experimental design.*
   - The closest match to this project's loop: run experiments, fit a model, pick the next batch.
3. **Hie, Bryson & Berger (2020)**: *Leveraging Uncertainty in Machine Learning Accelerates Biological Discovery and Design.* Cell Systems.
   - Why model uncertainty (as in GPs) matters when experiments are expensive.
4. **Cosenza et al. (2023)**: *Multi-objective Bayesian algorithm automatically discovers low-cost high-growth serum-free media for cellular agriculture application.* Engineering in Life Sciences.
   - Optimizing growth and media cost together.
5. **Shields et al. (2021)**: *Bayesian reaction optimization as a tool for chemical synthesis.* Nature.
   - The best-known demonstration of BO beating human experts in the lab. Interviewers often bring it up.

## Field context
- **Post et al. (2020)**: *Scientific, sustainability and regulatory challenges of cultured meat.* Nature Food.
- **Zhou et al. (2023)**: review of algorithmic approaches for cell culture media optimization (optional).
- **Good Food Institute**: State of the Industry reports and cultivated meat technical overviews (gfi.org).

## Concepts to be able to explain in an interview
- What a Gaussian Process is and why it suits small, expensive datasets
- Acquisition functions (Expected Improvement, UCB) and the exploration vs exploitation trade-off
- Why BO beats grid search and one-factor-at-a-time designs
- Multi-objective optimization and the Pareto front (growth vs cost)
- Why media may need to be optimized per species and cell type (O'Neill)
