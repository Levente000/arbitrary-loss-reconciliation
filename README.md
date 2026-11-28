# Arbitrary loss reconciliation of hierarchical time series forecasts

Code for the paper *Application of arbitrary loss functions in the reconciliation of hierarchical
time series forecasts* by Levente Nagy and Gábor Szűcs. It contains the proposed reconcilers, the
baselines, and the scripts that reproduce every table, figure and number of the paper.

The proposed reconcilers fit a linear reconciliation matrix to the loss of the application, which
they treat as a black box. They only evaluate the loss and never need its gradient:

- **ALR** (coherence-preserving arbitrary loss reconciler) optimizes over all projections
  `G S = I` through the null-space parameterization `G = S⁺ + B Nᵀ`, so coherent forecasts stay
  unchanged.
- **UALR** (unconstrained arbitrary loss reconciler) optimizes the full matrix `G`.
- **ALR anchored** and **UALR anchored** add a penalty towards MinT, weighted by
  `α ∈ [0, 1]`, which is selected by validation.

The fitting procedure smooths the loss by Monte Carlo perturbations of the forecasts, adds noise
that reproduces the covariance shrinkage of MinT, computes gradients by central differences in the
forecasts, restricts the fit to the identified input directions, uses several starts, and stops
early on held-out rows. The baselines are bottom-up, top-down, MinT with shrinkage, and QOpt.

## Repository layout

```
src/reconlab/
  losses.py                       the five losses of the experiments
  reconciliation/
    arbitrary_loss.py             fitting procedure of ALR and UALR, and ALR
    unconstrained_arbitrary_loss.py   UALR
    standard.py                   bottom-up, top-down, MinT (via hierarchicalforecast)
    qopt.py                       QOpt baseline
  forecasting/
    statsforecast_adapter.py      rolling-origin base forecasts (seasonal naive, AutoARIMA, AutoETS)
    distributional.py             sampling distributions of the base forecasts for QOpt
  data/
    loaders.py                    Tourism, M5, Favorita and M4 Daily
    temporal.py                   temporal hierarchies and rolling origins
scripts/
  run_experiment.py               the experiment: settings, base forecasts, reconciliation, scoring
  run_paper_experiments.py        runs the experiment and the significance tests
  analyze_results.py              Diebold-Mariano and Wilcoxon tests with the Holm adjustment
  paper_data.py                   arrays of the figures, from the cached base forecasts
  paper_figures.py                figures
  paper_tables.py                 tables
  paper_numbers.py                every number quoted in the text
  runtime.py                      computation time of every method
  build_paper.py                  runs the steps above in order
```

All settings of the experiments are defined in one place each: the datasets, base models, losses,
evaluation protocol and baselines in `scripts/run_experiment.py`, and the settings of ALR and UALR
as the defaults of `_LinearLossReconciler` in `src/reconlab/reconciliation/arbitrary_loss.py`. The
same configuration is used for every dataset, base model and loss.

## Installation

Python 3.11 or later. To install the versions with which the results of the paper were produced:

```
pip install -r requirements.txt
pip install -e .
```

## Data

All commands run from the repository root, and the datasets are stored in `data/` (about 10 GB).

- **Tourism**, **M5** and **M4 Daily** are downloaded automatically by `datasetsforecast` on the
  first run.
- **Favorita** must be downloaded manually from the Kaggle competition
  [Corporación Favorita Grocery Sales Forecasting](https://www.kaggle.com/c/favorita-grocery-sales-forecasting/data),
  which requires accepting its rules. Extract `train.csv` and `stores.csv` into `data/favorita/`.

## Reproducing the results

1. Run the experiments:

   ```
   python scripts/run_paper_experiments.py
   ```

   On the first run, the base forecasts of every model at every forecast origin are generated and
   cached in `experiment_cache/`. Later runs reuse them. The reconciliation of all four datasets
   takes about 13 hours with 14 parallel workers. The number of workers is `N_JOBS` in
   `scripts/run_experiment.py` and does not affect the results. One or more datasets can be selected
   with `--datasets tourism,favorita,m5,m4`. The results are written to `experiment_results/<run id>/`
   (one row per evaluation origin, method and loss), together with the significance tests, and the
   logs to `experiment_logs/`.

2. Produce the tables, figures and numbers of the paper from the newest results:

   ```
   python scripts/build_paper.py
   ```

   The outputs are written to `outputs/`:

   | Output | Content |
   |---|---|
   | `outputs/tables/tab_results.tex` | relative loss of every method, averaged over the base models, with standard errors and the tests against MinT and QOpt |
   | `outputs/tables/tab_models.tex`, `tab_models_cont.tex` | the same for every base model (appendix) |
   | `outputs/tables/tab_control.tex` | control cases with coherent base forecasts |
   | `outputs/tables/tab_runtime.tex` | computation time of every method (step 3) |
   | `outputs/figures/*.pdf` | all figures of the paper |
   | `outputs/paper_numbers.md` | every number quoted in the text, with the section that quotes it |

   `python scripts/build_paper.py --experiments` runs both steps at once.

3. Measure the computation time of every method (the runtime table of the appendix):

   ```
   python scripts/runtime.py
   ```

   Every method is refitted once at the last refit of every dataset, base model and (for M4) series,
   on one thread per fit, with the selections of the newest run. It takes about 50 minutes with the
   default of 7 fits at a time, and writes `outputs/runtime.csv` and
   `outputs/tables/tab_runtime.tex`. Unlike all other results, the times depend on the machine;
   those of the paper were measured on an 8-core AMD Ryzen 7 7840HS.

Every random draw (Monte Carlo smoothing, shrinkage noise, random starts, QOpt samples, the sample
of M4 series) has a fixed seed, so a rerun reproduces the results. Different versions of the
numerical libraries can change the last digits.

## Using the reconcilers

The reconcilers take the base forecasts and actual values of past forecast origins as arrays with
one row per origin and one column per node, ordered like the rows of the summing matrix `S`. A loss
is any function `loss(y_true, y_pred) -> float`.

```python
import numpy as np

from reconlab.losses import make_pinball_loss
from reconlab.reconciliation.standard import MinTReconciler
from reconlab.reconciliation.unconstrained_arbitrary_loss import UnconstrainedArbitraryLossReconciler

# A total with two bottom-level series: the rows of S are the nodes (Total, A, B).
S = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
hierarchy = {"S": S, "unique_ids": ["Total", "A", "B"], "bottom_ids": ["A", "B"],
             "level_ids": {"total": ["Total"], "bottom": ["A", "B"]}}

# Base forecasts and actual values of T past forecast origins (T x n).
rng = np.random.default_rng(0)
y_true = rng.gamma(20.0, 5.0, size=(200, 2)) @ S.T
y_hat = y_true * rng.lognormal(0.0, 0.1, size=y_true.shape)

# MinT, the starting point of the fit
mint = MinTReconciler(**hierarchy).fit(y_hat, y_true)
G_mint = np.linalg.pinv(S) @ mint.reconcile(np.eye(3)).T

# separable=True declares that the loss is a mean of elementwise terms, which only speeds up the gradient
rec = UnconstrainedArbitraryLossReconciler(S=S, objective_fn=make_pinball_loss(2 / 3), separable=True)
rec.fit(y_hat, y_true, params0=rec.map_g_to_params(G_mint))
y_tilde = rec.reconcile(y_hat[-1:])   # coherent forecasts S G y_hat
```

`ArbitraryLossReconciler` (ALR) has the same interface. The anchored variants are obtained with
`G_anchor=G_mint` and a weight `alpha` in `[0, 1]`.
