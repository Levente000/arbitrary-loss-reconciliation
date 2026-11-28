"""Rolling-origin experiments of the paper: base forecasts, reconciliation, and scoring.

For every dataset of DATASET_CONFIGS, the base forecasts of every model of MODEL_CONFIGS are
generated once at every forecast origin and cached in experiment_cache/. The first WARMUP_FRACTION
of the origins only train; every later origin is reconciled by every method and scored by every
loss of make_loss_configs. The reconcilers are refitted every RECONCILE_EVERY origins on all
earlier origins. Results go to experiment_results/<run id>/ (raw_results_<dataset>.csv with one row
per origin, method and loss, and summary_results_<dataset>.csv), logs to experiment_logs/.

Run through run_paper_experiments.py, which selects the datasets and runs the significance tests.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path
from rich.console import Console
from tqdm.auto import tqdm
from joblib import Parallel, delayed

from reconlab.data.temporal import (
    build_temporal_summing_matrix,
    fill_missing_seasonal,
    rolling_origins,
)
from reconlab.forecasting.statsforecast_adapter import (
    make_statsforecast_named_factory,
    generate_cross_sectional_origin_forecasts,
    generate_temporal_origin_forecasts,
)
from reconlab.forecasting.distributional import (
    fit_residual_params,
    make_train_sampler,
    make_test_sampler,
)
from reconlab.reconciliation.standard import BottomUpReconciler, TopDownReconciler, MinTReconciler
from reconlab.reconciliation.arbitrary_loss import ArbitraryLossReconciler, _LinearLossReconciler
from reconlab.reconciliation.unconstrained_arbitrary_loss import UnconstrainedArbitraryLossReconciler
from reconlab.reconciliation.qopt import QOptReconciler
from reconlab.reconciliation.hf_utils import build_temporal_node_ids
from reconlab.losses import (
    make_quadratic_loss,
    make_step_relative_loss,
    make_nonconvex_relative_loss,
    make_log_linex_loss,
    make_pinball_loss,
)

from reconlab.data.loaders import (
    load_tourism_hierarchy,
    load_m5_hierarchy,
    load_favorita_hierarchy,
    load_m4_temporal_series,
)

import hashlib
import inspect
import pickle
import logging
import time
import math
from contextlib import contextmanager
from datetime import datetime

# number of parallel worker processes of every pool (joblib); the results do not depend on it
N_JOBS = 14

LOG_DIR = Path("experiment_logs")
RESULTS_DIR = Path("experiment_results")

log = logging.getLogger("run_experiment")
log.setLevel(logging.DEBUG)
log.propagate = False


def setup_logging(run_id):
    # Called from main() only, so worker processes that re-import this module
    # do not create their own log files.
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"run_experiment_{run_id}.log"

    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
    sh = logging.StreamHandler()
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    log.addHandler(sh)
    log.addHandler(fh)
    return log_path


def fmt_secs(s):
    s = int(s)
    return f"{s // 3600:d}h{(s % 3600) // 60:02d}m{s % 60:02d}s"


class Progress:
    def __init__(self, total):
        self.total = max(int(total), 1)
        self.done = 0
        self.t0 = time.perf_counter()

    def step(self):
        self.done += 1
        elapsed = time.perf_counter() - self.t0
        eta = elapsed / self.done * (self.total - self.done)
        return f"{self.done}/{self.total} ({100 * self.done / self.total:.1f}%) elapsed={fmt_secs(elapsed)} ETA={fmt_secs(eta)}"


@contextmanager
def timed(message):
    log.info(f"START {message}")
    t0 = time.perf_counter()
    try:
        yield
    except Exception:
        log.exception(f"FAILED {message} after {time.perf_counter() - t0:.1f}s")
        raise
    log.info(f"DONE  {message} ({time.perf_counter() - t0:.1f}s)")


def fmt_fit(res):
    return (
        f"success={bool(res.success)} nit={int(res.nit)} "
        f"train/ref={res.train_loss / max(res.reference_loss, 1e-12):.4f} "
        f"|G-anchor|={res.anchor_distance:.4f} shrinkage={res.shrinkage:.3f}"
        + (f" ES best_it={res.best_iteration}" if getattr(res, "validation_rows", 0) else "")
    )

def extract_g_matrix(reconciler, S):
    n_nodes = S.shape[0]
    y_hat_identity = np.eye(n_nodes)
    S_G_T = reconciler.reconcile(y_hat_identity)
    S_G = S_G_T.T
    G = np.linalg.pinv(S) @ S_G
    return G


CACHE_DIR = Path("experiment_cache")


def get_cache_path(prefix, cache_dict):
    h = hashlib.sha256()
    for k in sorted(cache_dict.keys()):
        v = cache_dict[k]
        h.update(f"{k}={v}".encode())
    return CACHE_DIR / f"{prefix}_{h.hexdigest()}.pkl"


def load_cache(path):
    if path.exists():
        log.info(f"  cache HIT  {path.name}")
        with open(path, "rb") as f:
            return pickle.load(f)
    log.info(f"  cache MISS {path.name}")
    return None


def save_cache(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(data, f)
    log.info(f"  cache SAVED {path.name} ({path.stat().st_size / 1e6:.2f} MB)")


# The datasets of the paper. run_paper_experiments.py and paper_data.py select from this table.
# Settings that are the same for every dataset are the module constants below (WARMUP_FRACTION,
# RECONCILE_EVERY, SERIES_SEED). Successive origins are one horizon apart, so every observation is a
# target exactly once.
DATASET_CONFIGS = {
    "tourism_cross": {
        "type": "cross_sectional",
        "loader": load_tourism_hierarchy,
        "horizon": 1,
        # TourismLarge is monthly
        "seasonal_period": 12,
        "min_train": 24,
        "use_log1p": True,
    },
    "favorita_cross": {
        "type": "cross_sectional",
        "loader": load_favorita_hierarchy,
        "kwargs": {"data_dir": "data/favorita"},
        "horizon": 1,
        "seasonal_period": 7,
        "min_train": 365,
        "use_log1p": True,
    },
    "m5_cross": {
        "type": "cross_sectional",
        "loader": load_m5_hierarchy,
        "kwargs": {"data_dir": "data/m5"},
        "horizon": 1,
        "seasonal_period": 7,
        "min_train": 365,
        "use_log1p": True,
    },
    # every series is its own temporal hierarchy (14 days -> 2 weeks -> 1 fortnight)
    "m4_temporal": {
        "type": "temporal",
        "loader": load_m4_temporal_series,
        "kwargs": {"data_dir": "data/m4"},
        "horizon": 14,
        # must nest (each level divides the next coarser one) so the hierarchy is a tree
        "factors": [14, 7, 1],
        "seasonal_period": 1,
        # 10 points of history at the coarsest (14-day) level; AutoETS cannot fit fewer than 8
        "min_train": 140,
        "use_log1p": False,
        # a fixed random sample of n_series series is drawn from those with at least min_train_origins
        # training origins (2 years at 14-day steps); every origin of every sampled series is evaluated
        "n_series": 150,
        "min_train_origins": 52,
        # base-model selection is redone every refit_every origins (here every 8 weeks)
        "refit_every": 4,
    },
}

# the first WARMUP_FRACTION of each dataset's (or series') origins only train; the rest are evaluated
WARMUP_FRACTION = 0.8
# seed of the random sample of temporal series (n_series)
SERIES_SEED = 0


MODEL_CONFIGS = [
    {"name": "seasonal_naive", "label": "SeasonalNaive", "kwargs": {}},
    {"name": "auto_arima", "label": "AutoARIMA", "kwargs": {}},
    {"name": "auto_ets", "label": "AutoETS", "kwargs": {}},
]


def resolve_warmup_origins(origins):
    """Number of warmup origins: the first WARMUP_FRACTION of the available origins."""
    return math.ceil(len(origins) * WARMUP_FRACTION)


def base_refit_every(cfg):
    """How often (in origins) the base models' selection is redone: refit_every if the dataset sets
    it, else once per season."""
    return int(cfg.get("refit_every", max(1, round(int(cfg["seasonal_period"]) / int(cfg["horizon"])))))


PINBALL_ALPHA = 2.0 / 3.0

# separable: the loss is a mean of per-element terms and objective_fn(y, z, reduce=False)
# returns them. ALR/UALR then compute gradients from them, which is much faster;
# set it to False (or leave it out) for any loss that does not support that.
# quantile (optional): the quantile level a quantile loss scores, used only by the QOpt baseline;
# for the other losses QOpt's level is selected on the validation holdout (QOPT_LEVEL_GRID).
#
# The three relative losses measure the relative error (y - z) / |y| (or the log ratio log(y / z))
# in units of a per-node scale s_j: the median absolute relative error of the seasonal naive base
# forecasts of node j over the warmup origins of its hierarchy (relative_error_scale), as MASE
# scales errors by the in-sample naive error. The tolerance bands, the ripples of the non-convex
# loss and the asymmetry of log-LINEX then sit where the errors of every node actually are, on every
# dataset; the parameters below are in those units. The scale depends only on the data and the
# warmup origins, never on a reconciler or an evaluation origin.
STEP_BANDS = (1.0, 2.0)
LOG_LINEX_A = 1.0
# the model whose warmup errors define s_j, and a floor of s_j (no node of the data comes near it)
LOSS_SCALE_MODEL = "SeasonalNaive"
LOSS_SCALE_FLOOR = 1e-3
LOSS_NAMES = ["mse", f"pinball_{PINBALL_ALPHA:.3f}", "step_relative", "nonconvex_relative", "log_linex"]


def relative_error_scale(y_true, y_hat):
    """Per-node median of |y - y_hat| / |y| over the rows given (the warmup origins), floored."""
    y_true = np.vstack([np.atleast_2d(y) for y in y_true])
    y_hat = np.vstack([np.atleast_2d(y) for y in y_hat])
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.abs(y_true - y_hat) / np.abs(y_true)
    r[~np.isfinite(r)] = np.nan
    s = np.nanmedian(r, axis=0)
    return np.maximum(np.where(np.isfinite(s), s, 1.0), LOSS_SCALE_FLOOR)


def make_loss_configs(scale):
    """The losses of one hierarchy; scale holds s_j of every node (see relative_error_scale)."""
    configs = [
        {"name": "mse", "objective_fn": make_quadratic_loss(), "separable": True},
        {
            "name": f"pinball_{PINBALL_ALPHA:.3f}",
            "objective_fn": make_pinball_loss(PINBALL_ALPHA),
            "separable": True,
            "quantile": PINBALL_ALPHA,
        },
        {
            "name": "step_relative",
            "objective_fn": make_step_relative_loss(tau1=STEP_BANDS[0], tau2=STEP_BANDS[1], scale=scale),
            "separable": True,
        },
        {"name": "nonconvex_relative", "objective_fn": make_nonconvex_relative_loss(scale=scale), "separable": True},
        {"name": "log_linex", "objective_fn": make_log_linex_loss(a=LOG_LINEX_A, scale=scale), "separable": True},
    ]
    assert [c["name"] for c in configs] == LOSS_NAMES
    return configs


MINT_COVARIANCE_METHOD = "shrinkage"

# Every reconciler (BU, TD, MinT, QOpt, ALR, UALR and the anchored variants) is refitted every
# RECONCILE_EVERY origins after the warmup, on all origins before the refit origin; the origins up to
# the next refit are reconciled with those fitted matrices.
RECONCILE_EVERY = 5
# alpha maps to the penalty weight lambda = (1 - alpha) / alpha on a dimensionless objective
ALPHA_GRID = [0.0, 0.01, 0.1, 0.2, 0.5, 0.8, 0.9, 0.99, 0.999, 1.0]
# The settings of ALR and UALR (Monte Carlo smoothing, shrinkage noise, starts, identified directions,
# early stopping, optimizer) are the defaults of the reconciler class, the single place where they
# are defined; RECONCILER_SETTINGS lists them for the logs and the figures.
RECONCILER_SETTINGS = {
    name: p.default
    for name, p in inspect.signature(_LinearLossReconciler.__init__).parameters.items()
    if p.default is not inspect.Parameter.empty and name not in ("alpha", "G_anchor", "separable")
}

# QOpt baseline (quantile-optimal linear reconciliation with a bias term, fitted by Adam on sampled
# base forecasts; Ho-Nguyen et al. 2026). It targets one quantile level per fit: the level of a
# quantile loss (the "quantile" entry of make_loss_configs); for every other loss the level of
# QOPT_LEVEL_GRID with the lowest loss on the validation holdout (a fixed median would be a
# mis-specified baseline for losses whose optimum is another quantile).
# Settings are fixed for all datasets; QOPT_SCALE = None normalises the data by the mean absolute
# training target, so they mean the same on every dataset. The Adam learning rate is selected per
# quantile level from QOPT_LR_GRID on the same validation holdout as the anchored methods' alpha
# (QOpt's own pinball loss at that level), because with a fixed rate of 0.01 its training loss
# diverged on Tourism and Favorita.
QOPT_LEVEL_GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
QOPT_BETA = 100.0
QOPT_J_TRAIN = 100
QOPT_J_EVAL = 10000
QOPT_LR_GRID = [1e-2, 1e-3, 1e-4]
QOPT_N_ITER = 200
QOPT_SCALE = None
QOPT_SEED = 42

console = Console()


METHOD_LABELS = {
    "base": "Base forecasts",
    "bottom_up": "Bottom-up",
    "top_down": "Top-down",
    "mint": "MinT",
    "arbitrary_loss": "ALR",
    "unconstrained_arbitrary_loss": "UALR",
    "arbitrary_loss_anchor_mint": "ALR anchored",
    "unconstrained_arbitrary_loss_anchor_mint": "UALR anchored",
    "qopt": "QOpt",
}


def format_method_label(method_name, reg_anchor, mc_samples, n_starts):
    base = METHOD_LABELS.get(method_name, method_name)
    suffix = []

    if reg_anchor:
        suffix.append("anchored")
    if mc_samples is not None and int(mc_samples) > 1:
        suffix.append(f"MC={mc_samples}")
    if n_starts is not None and int(n_starts) > 1:
        suffix.append(f"N starts={n_starts}")

    if suffix:
        return f"{base} ({', '.join(suffix)})"
    return base


def origin_loss(y_true, y_pred, objective_fn):
    y_true = np.atleast_2d(np.asarray(y_true, dtype=float))
    y_pred = np.atleast_2d(np.asarray(y_pred, dtype=float))
    return float(objective_fn(y_true, y_pred))


def make_row(
    dataset_name,
    h_type,
    model_name,
    loss_name,
    method_name,
    origin,
    test_loss,
    base_loss,
    mc_samples,
    n_starts,
    reg_anchor,
    success=None,
    nit=None,
    series_id="all",
    alpha=None,
    qopt_level=None,
    qopt_lr=None,
):
    return {
        "dataset": dataset_name,
        "series": str(series_id),
        "hierarchy_type": h_type,
        "model": model_name,
        "loss": loss_name,
        "method": method_name,
        "origin": int(origin),
        "reg_anchor": bool(reg_anchor),
        "mc_samples": int(mc_samples),
        "n_starts": int(n_starts),
        "success": success,
        "nit": nit,
        # validation-selected grid values: the anchored methods' alpha (ALPHA_GRID), QOpt's level and
        # learning rate (QOPT_LEVEL_GRID, QOPT_LR_GRID); empty for the methods they do not apply to
        "alpha": alpha,
        "qopt_level": qopt_level,
        "qopt_lr": qopt_lr,
        "test_loss": float(test_loss),
        "base_loss": float(base_loss),
    }


def evaluate_methods(
    rows,
    dataset_name,
    h_type,
    model_name,
    loss_cfg,
    origin,
    test_true,
    test_hat,
    method_preds,
    fit_results=None,
    series_id="all",
    selections=None,
):
    loss_name = loss_cfg["name"]
    objective_fn = loss_cfg["objective_fn"]

    fit_results = fit_results or {}

    base_loss = origin_loss(test_true, test_hat, objective_fn)

    for method_name, pred in method_preds.items():
        test_loss = origin_loss(test_true, pred, objective_fn)

        reg_anchor = "anchor" in method_name

        # MC and multiple starts belong to the arbitrary-loss fits only
        arbitrary = method_name in ARBITRARY_METHODS
        mc_samples = RECONCILER_SETTINGS["mc_samples"] if arbitrary else 1
        n_starts = RECONCILER_SETTINGS["n_starts"] if arbitrary else 1

        success = None
        nit = None
        if method_name in fit_results:
            success = bool(fit_results[method_name].success)
            nit = int(fit_results[method_name].nit)

        rows.append(
            make_row(
                dataset_name=dataset_name,
                h_type=h_type,
                model_name=model_name,
                loss_name=loss_name,
                method_name=method_name,
                origin=origin,
                test_loss=test_loss,
                base_loss=base_loss,
                mc_samples=mc_samples,
                n_starts=n_starts,
                reg_anchor=reg_anchor,
                success=success,
                nit=nit,
                series_id=series_id,
                **(selections or {}).get(method_name, {}),
            )
        )

ANCHORED_METHOD_CLASSES = {
    "arbitrary_loss_anchor_mint": ArbitraryLossReconciler,
    "unconstrained_arbitrary_loss_anchor_mint": UnconstrainedArbitraryLossReconciler,
}


def reconciler_kwargs(separable):
    # Built in the main process and shipped with every task, so joblib workers (which
    # re-import this module) fit with the configuration of the run that sent them.
    return {"separable": bool(separable)}


def fit_mint(hierarchy, y_hat, y_true):
    mint = MinTReconciler(covariance_method=MINT_COVARIANCE_METHOD, **hierarchy)
    mint.fit(y_hat, y_true)
    return mint


def alpha_validation_task(task):
    rec = task["reconciler_cls"](
        S=task["S"],
        objective_fn=task["objective_fn"],
        G_anchor=task["G_anchor"],
        alpha=task["alpha"],
        **task["reconciler_kwargs"],
    )
    rec.fit(task["fit_hat"], task["fit_true"], params0=mint_params0(rec, task["G_anchor"]))
    pred = rec.reconcile(task["val_hat"])
    return task["objective_fn"](task["val_true"], pred)


def select_alphas(hierarchy, y_hat_train, y_true_train, loss_configs):
    # Validation-based alpha for every (loss, anchored method); all grid fits run in parallel.
    # The anchor is refitted on the fit part only, so it has not seen the validation origins.
    S = hierarchy["S"]
    candidates = [
        (loss_cfg, method, reconciler_cls)
        for loss_cfg in loss_configs
        for method, reconciler_cls in ANCHORED_METHOD_CLASSES.items()
    ]

    T = y_hat_train.shape[0]
    if T < 4:
        return {(loss_cfg["name"], method): 1.0 for loss_cfg, method, _ in candidates}

    val_size = max(1, T // 4)
    fit_hat = y_hat_train[:-val_size]
    fit_true = y_true_train[:-val_size]
    val_hat = y_hat_train[-val_size:]
    val_true = y_true_train[-val_size:]
    g_anchor = extract_g_matrix(fit_mint(hierarchy, fit_hat, fit_true), S)

    tasks = [
        {
            "reconciler_cls": reconciler_cls,
            "S": S,
            "objective_fn": loss_cfg["objective_fn"],
            "reconciler_kwargs": reconciler_kwargs(loss_cfg.get("separable", False)),
            "G_anchor": g_anchor,
            "alpha": a,
            "fit_hat": fit_hat,
            "fit_true": fit_true,
            "val_hat": val_hat,
            "val_true": val_true,
        }
        for loss_cfg, method, reconciler_cls in candidates
        for a in ALPHA_GRID
    ]
    val_losses = iter(Parallel(n_jobs=N_JOBS, prefer="processes")(delayed(alpha_validation_task)(t) for t in tasks))

    selected = {}
    for loss_cfg, method, reconciler_cls in candidates:
        best_alpha = 1.0
        best_val_loss = np.inf
        for a in ALPHA_GRID:
            val_loss = next(val_losses)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_alpha = a
        log.info(
            f"Selected alpha={best_alpha} for {reconciler_cls.__name__} [loss {loss_cfg['name']}] "
            f"with validation loss={best_val_loss:.6g}"
        )
        selected[(loss_cfg["name"], method)] = best_alpha
    return selected


def native_quantile(loss_cfg):
    """The quantile level a quantile loss scores, else None (QOpt's level is then validated)."""
    level = loss_cfg.get("quantile")
    return None if level is None else float(level)


def qopt_config(loss_configs):
    # built in the main process and shipped with every task (workers re-import this module)
    native = {native_quantile(lc) for lc in loss_configs} - {None}
    return {
        # candidate levels for the validation holdout; select_qopt narrows them to the levels used
        "levels": sorted({float(a) for a in QOPT_LEVEL_GRID} | native),
        "kwargs": {
            "beta": QOPT_BETA,
            "J_train": QOPT_J_TRAIN,
            "J_eval": QOPT_J_EVAL,
            "n_iter": QOPT_N_ITER,
            "scale": QOPT_SCALE,
        },
        "lr_grid": list(QOPT_LR_GRID),
        # filled in by select_qopt: learning rate per used level, and level per loss
        "lr": {},
        "level_for_loss": {},
        "seed": QOPT_SEED,
    }


def run_qopt_for_origin(S, y_hat_train, y_true_train, test_hats, G_mint, qopt_cfg, i):
    """QOpt forecasts of every test origin of test_hats, each a dict keyed by level."""
    residual_params = fit_residual_params(y_hat_train, y_true_train)

    train_sampler = make_train_sampler(y_hat_train, residual_params)
    test_samplers = [make_test_sampler(test_hat, residual_params) for test_hat in test_hats]

    quantile_forecasts = [{} for _ in test_hats]

    for alpha in qopt_cfg["levels"]:
        qopt = QOptReconciler(
            S=S,
            alpha=float(alpha),
            lr=qopt_cfg["lr"][float(alpha)],
            seed=qopt_cfg["seed"] + i + int(round(float(alpha) * 1000.0)),
            **qopt_cfg["kwargs"],
        )
        qopt.fit(y_true_train, train_sampler, G_init=G_mint)
        for forecasts, test_sampler in zip(quantile_forecasts, test_samplers):
            forecasts[float(alpha)] = np.atleast_2d(qopt.reconcile(test_sampler))

    return quantile_forecasts


def qopt_validation_task(task):
    """QOpt's forecasts of the holdout origins, fitted at the task's level with the task's learning rate."""
    cfg = task["qopt"]
    alpha = task["alpha"]
    residual_params = fit_residual_params(task["fit_hat"], task["fit_true"])
    qopt = QOptReconciler(S=task["S"], alpha=alpha, lr=task["lr"], seed=cfg["seed"], **cfg["kwargs"])
    qopt.fit(task["fit_true"], make_train_sampler(task["fit_hat"], residual_params), G_init=task["G_anchor"])
    return np.vstack([qopt.reconcile(make_test_sampler(row, residual_params)) for row in task["val_hat"]])


def first_min(values):
    """Index of the first minimum (grid order breaks ties, as for alpha); None if no value is finite."""
    finite = [i for i, v in enumerate(values) if np.isfinite(v)]
    return min(finite, key=lambda i: values[i]) if finite else None


def select_qopt(hierarchy, y_hat_train, y_true_train, qopt_cfg, loss_configs):
    """QOpt's learning rate per level and level per loss, on the holdout select_alphas uses.

    Every candidate level is fitted with every learning rate on the fit part and forecasts the
    holdout. Per level the learning rate is the one with the lowest pinball loss at that level
    (QOpt's own objective). A quantile loss keeps its own level; every other loss gets the level of
    QOPT_LEVEL_GRID whose holdout forecasts (at that level's learning rate) have the lowest loss
    under the loss itself. Returns (learning rate per used level, level per loss).
    """
    lr_grid = qopt_cfg["lr_grid"]
    T = y_hat_train.shape[0]
    if T < 4:
        level_for_loss = {
            lc["name"]: 0.5 if native_quantile(lc) is None else native_quantile(lc) for lc in loss_configs
        }
        return {a: lr_grid[0] for a in set(level_for_loss.values())}, level_for_loss

    val_size = max(1, T // 4)
    fit_hat, fit_true = y_hat_train[:-val_size], y_true_train[:-val_size]
    val_true = y_true_train[-val_size:]
    g_anchor = extract_g_matrix(fit_mint(hierarchy, fit_hat, fit_true), hierarchy["S"])
    grid = [(float(a), float(lr)) for a in qopt_cfg["levels"] for lr in lr_grid]
    tasks = [
        {"qopt": qopt_cfg, "alpha": a, "lr": lr, "S": hierarchy["S"], "G_anchor": g_anchor,
         "fit_hat": fit_hat, "fit_true": fit_true, "val_hat": y_hat_train[-val_size:]}
        for a, lr in grid
    ]
    preds = dict(zip(grid, Parallel(n_jobs=N_JOBS, prefer="processes")(delayed(qopt_validation_task)(t) for t in tasks)))

    lr_for_level = {}
    for a in qopt_cfg["levels"]:
        losses = [make_pinball_loss(a)(val_true, preds[(a, float(lr))]) for lr in lr_grid]
        i = first_min(losses)
        lr_for_level[a] = lr_grid[0] if i is None else lr_grid[i]
        log.info(f"Selected QOpt learning rate {lr_for_level[a]:g} for level {a:.3f} "
                 f"(validation pinball {', '.join(f'{lr:g}: {l:.6g}' for lr, l in zip(lr_grid, losses))})")

    level_for_loss = {}
    for lc in loss_configs:
        level = native_quantile(lc)
        if level is None:
            levels = [float(a) for a in QOPT_LEVEL_GRID]
            losses = [lc["objective_fn"](val_true, preds[(a, float(lr_for_level[a]))]) for a in levels]
            i = first_min(losses)
            level = 0.5 if i is None else levels[i]
            log.info(f"Selected QOpt level {level:.3f} for loss {lc['name']} "
                     f"(validation loss {', '.join(f'{a:g}: {l:.6g}' for a, l in zip(levels, losses))})")
        level_for_loss[lc["name"]] = level

    return {a: lr_for_level.get(a, lr_grid[0]) for a in set(level_for_loss.values())}, level_for_loss


def mint_params0(reconciler, G_mint):
    return None if G_mint is None else reconciler.map_g_to_params(G_mint)


def fit_arbitrary_task(task):
    method = task["method"]
    use_anchor = task["use_anchor"]
    G_anchor = task.get("G_anchor")
    alpha = task["alpha"] if use_anchor else 1.0

    common_kwargs = {
        "S": task["S"],
        "objective_fn": task["objective_fn"],
        "alpha": alpha,
        **task["reconciler_kwargs"],
    }

    if method == "arbitrary_loss":
        reconciler = ArbitraryLossReconciler(**common_kwargs)
    elif method == "unconstrained_arbitrary_loss":
        reconciler = UnconstrainedArbitraryLossReconciler(**common_kwargs)
    elif method == "arbitrary_loss_anchor_mint":
        reconciler = ArbitraryLossReconciler(
            G_anchor=G_anchor,
            **common_kwargs,
        )
    elif method == "unconstrained_arbitrary_loss_anchor_mint":
        reconciler = UnconstrainedArbitraryLossReconciler(
            G_anchor=G_anchor,
            **common_kwargs,
        )
    else:
        raise ValueError(f"Unsupported arbitrary method {method}")

    reconciler.fit(
        task["y_hat_train"],
        task["y_true_train"],
        params0=mint_params0(reconciler, G_anchor),
    )

    return {
        "loss_name": task["loss_name"],
        "method": method,
        "params": reconciler.fit_result_.params,
        "preds": [reconciler.reconcile(test_hat) for test_hat in task["test_hats"]],
        "fit_result": reconciler.fit_result_,
    }


ARBITRARY_METHODS = (
    "arbitrary_loss",
    "unconstrained_arbitrary_loss",
    "arbitrary_loss_anchor_mint",
    "unconstrained_arbitrary_loss_anchor_mint",
)


def train_window(ctx, y_hat_list, y_true_list):
    return np.vstack(y_hat_list[ctx["start"]:ctx["i"]]), np.vstack(y_true_list[ctx["start"]:ctx["i"]])


def standard_origin_task(task):
    S = task["S"]
    y_hat_train = task["y_hat_train"]
    y_true_train = task["y_true_train"]
    test_hats = task["test_hats"]
    hierarchy = {
        "S": S,
        "unique_ids": task["unique_ids"],
        "bottom_ids": task["bottom_ids"],
        "level_ids": task["level_ids"],
        "temporal": task["temporal"],
    }

    t_std = time.perf_counter()
    bu = BottomUpReconciler(**hierarchy)
    bu.fit(y_hat_train, y_true_train)

    td = TopDownReconciler(method="average_proportions", **hierarchy)
    td.fit(y_hat_train, y_true_train)

    mint = fit_mint(hierarchy, y_hat_train, y_true_train)

    g_anchor = extract_g_matrix(mint, S)

    out = {
        "standard_preds": [
            {
                "base": test_hat,
                "bottom_up": bu.reconcile(test_hat),
                "top_down": td.reconcile(test_hat),
                "mint": mint.reconcile(test_hat),
            }
            for test_hat in test_hats
        ],
        "g_anchor": g_anchor,
        "standard_secs": time.perf_counter() - t_std,
    }

    t_qopt = time.perf_counter()
    out["qopt_forecasts"] = run_qopt_for_origin(
        S=S,
        y_hat_train=y_hat_train,
        y_true_train=y_true_train,
        test_hats=test_hats,
        G_mint=g_anchor,
        qopt_cfg=task["qopt"],
        i=task["i"],
    )
    out["qopt_secs"] = time.perf_counter() - t_qopt
    return out


def arbitrary_tasks(fit, S, y_hat_list, y_true_list, selected_alphas, loss_configs):
    y_hat_train, y_true_train = train_window(fit, y_hat_list, y_true_list)
    for loss_cfg in loss_configs:
        loss_name = loss_cfg["name"]
        for method in ARBITRARY_METHODS:
            use_anchor = method in ANCHORED_METHOD_CLASSES
            yield {
                "S": S,
                "objective_fn": loss_cfg["objective_fn"],
                "reconciler_kwargs": reconciler_kwargs(loss_cfg.get("separable", False)),
                "alpha": selected_alphas.get((loss_name, method), 1.0) if use_anchor else 1.0,
                "G_anchor": fit["g_anchor"],
                "y_hat_train": y_hat_train,
                "y_true_train": y_true_train,
                "test_hats": [ctx["test_hat"] for ctx in fit["contexts"]],
                "loss_name": loss_name,
                "method": method,
                "use_anchor": use_anchor,
            }


def iter_arbitrary_results(fits, S, y_hat_list, y_true_list, selected_alphas, loss_configs):
    # One pool for every refit, so no refit waits for the slowest fit of the one
    # before it. Results come back in submission order, one refit at a time, and
    # tasks are built lazily so only the in-flight training windows are held in memory.
    per_fit = len(loss_configs) * len(ARBITRARY_METHODS)
    jobs = (
        delayed(fit_arbitrary_task)(task)
        for fit in fits
        for task in arbitrary_tasks(fit, S, y_hat_list, y_true_list, selected_alphas, loss_configs)
    )
    results = Parallel(n_jobs=N_JOBS, prefer="processes", return_as="generator")(jobs)
    for fit in fits:
        yield fit, [next(results) for _ in range(per_fit)]


def reconcile_origins(
    rows,
    dataset_name,
    h_type,
    model_name,
    tag,
    S,
    unique_ids,
    bottom_ids,
    level_ids,
    origins,
    warmup_origins,
    y_true_list,
    y_hat_list,
    temporal,
    desc,
    series_id="all",
    loss_configs=None,
):
    # Per-origin messages are INFO for cross-sectional data and DEBUG for the
    # (many) temporal series.
    olog = log.debug if temporal else log.info
    # Every origin gives forecasts and actuals for all nodes, so the standard methods
    # are fitted as for a cross-sectional hierarchy also for temporal ones (MinT's
    # covariance from the errors of past origins, as the reconcilers see them).
    # hierarchicalforecast's temporal mode supports no MinT with shrinkage.
    hierarchy = {
        "S": S,
        "unique_ids": unique_ids,
        "bottom_ids": bottom_ids,
        "level_ids": level_ids,
        "temporal": False,
    }

    contexts = []
    if warmup_origins >= len(origins):
        log.warning(f"{tag} no origin left to evaluate after {warmup_origins} warmup origins")
        return
    # Every origin after the warmup is evaluated. The reconcilers are refitted every RECONCILE_EVERY
    # origins after the warmup, on the origins before the refit origin; an evaluated origin is
    # reconciled with the latest refit at or before it, so no fit sees it.
    if loss_configs is None:
        raise ValueError("loss_configs is required (make_loss_configs of the hierarchy)")
    reconcile_every = max(1, int(RECONCILE_EVERY))
    fits = {}
    for i in range(warmup_origins, len(origins)):
        origin = int(origins[i])
        fit_i = warmup_origins + (i - warmup_origins) // reconcile_every * reconcile_every
        fit = fits.setdefault(fit_i, {"i": fit_i, "start": 0, "contexts": []})
        ctx = {
            "i": i,
            "origin": origin,
            "fit_i": fit_i,
            "otag": f"{tag}[origin {i}/{len(origins) - 1}, t={origin}]",
            "test_true": y_true_list[i],
            "test_hat": y_hat_list[i],
        }
        fit["contexts"].append(ctx)
        contexts.append(ctx)
    fits = list(fits.values())

    qopt_cfg = qopt_config(loss_configs)
    first = fits[0]
    y_hat_train, y_true_train = train_window(first, y_hat_list, y_true_list)
    with timed(f"{tag} QOpt level and learning rate selection on origins [{first['start']}:{first['i']}]"):
        qopt_cfg["lr"], qopt_cfg["level_for_loss"] = select_qopt(hierarchy, y_hat_train, y_true_train, qopt_cfg, loss_configs)
        # every refit fits QOpt only at the levels some loss uses
        qopt_cfg["levels"] = sorted(qopt_cfg["lr"])

    def standard_jobs():
        for fit in fits:
            y_hat_train, y_true_train = train_window(fit, y_hat_list, y_true_list)
            yield delayed(standard_origin_task)({
                **hierarchy,
                "i": fit["i"],
                "y_hat_train": y_hat_train,
                "y_true_train": y_true_train,
                "test_hats": [ctx["test_hat"] for ctx in fit["contexts"]],
                "qopt": qopt_cfg,
            })

    methods = "BU TD MinT QOpt"
    log.info(f"{tag} {len(contexts)} evaluated origins, {len(fits)} refits (every {reconcile_every} origins)")
    with timed(f"{tag} standard methods {methods} for {len(fits)} refits"):
        standard = Parallel(n_jobs=N_JOBS, prefer="processes")(standard_jobs())
    for fit, out in zip(fits, standard):
        fit["g_anchor"] = out["g_anchor"]
        for ctx, preds, qopt_forecasts in zip(fit["contexts"], out["standard_preds"], out["qopt_forecasts"]):
            ctx["standard_preds"] = preds
            ctx["qopt_forecasts"] = qopt_forecasts
            ctx["g_anchor"] = out["g_anchor"]
        olog(
            f"{tag}[refit at origin {fit['i']}] train window [{fit['start']}:{fit['i']}] "
            f"({fit['i'] - fit['start']} origins), reconciles origins {[ctx['i'] for ctx in fit['contexts']]} | "
            f"standard methods BU TD MinT fitted in {out['standard_secs']:.1f}s | QOpt done in {out['qopt_secs']:.1f}s"
        )

    first = fits[0]
    y_hat_train, y_true_train = train_window(first, y_hat_list, y_true_list)
    with timed(f"{tag} alpha selection on origins [{first['start']}:{first['i']}]"):
        selected_alphas = select_alphas(hierarchy, y_hat_train, y_true_train, loss_configs)

    prog = Progress(len(contexts))
    n_failed = {}
    log.info(f"{tag} fitting {len(fits) * len(loss_configs) * len(ARBITRARY_METHODS)} arbitrary-loss tasks")
    results_iter = iter_arbitrary_results(fits, S, y_hat_list, y_true_list, selected_alphas, loss_configs)
    for fit, results in tqdm(results_iter, total=len(fits), desc=f"{desc} | Reconciling", leave=False):
        for j, ctx in enumerate(fit["contexts"]):
            otag = ctx["otag"]

            results_by_loss = {}
            for res in results:
                ln = res["loss_name"]
                if ln not in results_by_loss:
                    results_by_loss[ln] = {"method_preds": dict(ctx["standard_preds"]), "fit_results": {}}
                    results_by_loss[ln]["method_preds"]["qopt"] = ctx["qopt_forecasts"][qopt_cfg["level_for_loss"][ln]]

                method = res["method"]
                results_by_loss[ln]["method_preds"][method] = res["preds"][j]
                results_by_loss[ln]["fit_results"][method] = res["fit_result"]

            for loss_cfg in loss_configs:
                loss_name = loss_cfg["name"]
                method_preds = results_by_loss[loss_name]["method_preds"]
                fit_results = results_by_loss[loss_name]["fit_results"]

                selections = {
                    m: {"alpha": selected_alphas.get((loss_name, m), 1.0)} for m in ANCHORED_METHOD_CLASSES
                }
                level = qopt_cfg["level_for_loss"][loss_name]
                selections["qopt"] = {"qopt_level": level, "qopt_lr": qopt_cfg["lr"][level]}

                evaluate_methods(
                    rows=rows,
                    dataset_name=dataset_name,
                    h_type=h_type,
                    model_name=model_name,
                    loss_cfg=loss_cfg,
                    origin=ctx["origin"],
                    test_true=ctx["test_true"],
                    test_hat=ctx["test_hat"],
                    method_preds=method_preds,
                    fit_results=fit_results,
                    series_id=series_id,
                    selections=selections,
                )

                # L-BFGS-B often stops on a line-search failure for losses that are flat almost
                # everywhere (even smoothed, the step loss is a fine staircase), so this is
                # counted and logged once per model rather than warned about every origin
                failed = [k for k, r in fit_results.items() if not bool(r.success)]
                if j == 0:  # once per refit, which all its origins share
                    for k in failed:
                        n_failed[(loss_name, k)] = n_failed.get((loss_name, k), 0) + 1
                olog(
                    f"{otag}[loss {loss_name}] evaluated | "
                    + " | ".join(f"{k}: {fmt_fit(r)}" for k, r in fit_results.items())
                    + (f" | NOT CONVERGED {failed}" if failed else "")
                )

            if not temporal or prog.done % 10 == 9 or prog.done + 1 == prog.total:
                log.info(f"{otag} finished | model progress {prog.step()} | rows so far={len(rows)}")
            else:
                prog.step()

    if n_failed:
        olog(
            f"{tag} optimizer stopped without convergence (of {len(fits)} refits): "
            + ", ".join(f"{METHOD_LABELS[m]} [{ln}] {c}" for (ln, m), c in sorted(n_failed.items()))
        )


def dedup_hierarchy(hierarchy):
    """Drop aggregate nodes that sum exactly the same bottom series as another node
    (e.g. a state with a single city): they would count the same series twice in every
    loss and make MinT's covariance singular. Returns the reduced hierarchy and the
    indices of the kept nodes."""
    S = np.asarray(hierarchy["S"], dtype=float)
    unique_ids = list(hierarchy["unique_ids"])
    bottom = set(hierarchy["bottom_ids"])
    # bottom nodes are kept first, so an aggregate equal to a bottom node is the one dropped
    order = sorted(range(len(unique_ids)), key=lambda i: unique_ids[i] not in bottom)
    seen, keep = set(), set()
    for i in order:
        row = S[i].tobytes()
        if row not in seen:
            seen.add(row)
            keep.add(i)
    keep = np.array(sorted(keep))
    kept_ids = [unique_ids[i] for i in keep]
    kept_set = set(kept_ids)
    level_ids = {k: [x for x in v if x in kept_set] for k, v in hierarchy["level_ids"].items()}
    reduced = {
        **hierarchy,
        "S": S[keep],
        "unique_ids": kept_ids,
        "level_ids": {k: v for k, v in level_ids.items() if v},
    }
    return reduced, keep


def run_cross_sectional_dataset(dataset_name, cfg):
    kwargs = cfg.get("kwargs", {})
    log.info(f"[{dataset_name}] Loading hierarchy (kwargs={kwargs})")
    with timed(f"[{dataset_name}] load data"):
        bottom_df, S, unique_ids, bottom_ids, level_ids = cfg["loader"](**kwargs)
    log.info(
        f"[{dataset_name}] loaded bottom_df={bottom_df.shape}, S={S.shape}, "
        f"n_nodes={len(unique_ids)}, n_bottom={len(bottom_ids)}"
    )

    horizon = int(cfg["horizon"])
    seasonal_period = int(cfg["seasonal_period"])
    min_train = int(cfg["min_train"])
    use_log1p = bool(cfg["use_log1p"])

    n_obs = len(bottom_df)
    origins = rolling_origins(n_obs, horizon, step=horizon, min_train=min_train)
    warmup_origins = resolve_warmup_origins(origins)

    log.info(
        f"[{dataset_name}] n_obs={n_obs} horizon={horizon} min_train={min_train} "
        f"origins={len(origins)} warmup={warmup_origins} "
        f"use_log1p={use_log1p} reconcile_every={RECONCILE_EVERY}"
    )
    if len(origins) <= warmup_origins:
        log.warning(f"[{dataset_name}] SKIPPED only {len(origins)} origins <= warmup {warmup_origins}")
        console.print(f"[yellow]Skipping {dataset_name} because not enough origins were found")
        return []

    # Base forecasts are generated (and cached) for the loader's full hierarchy; the
    # duplicate aggregate nodes are dropped only for reconciliation and evaluation.
    hierarchy, node_keep = dedup_hierarchy(
        {"S": S, "unique_ids": unique_ids, "bottom_ids": bottom_ids, "level_ids": level_ids}
    )
    if len(node_keep) < len(unique_ids):
        dropped = sorted(set(unique_ids) - set(hierarchy["unique_ids"]))
        log.info(f"[{dataset_name}] dropped {len(dropped)} aggregate nodes that duplicate another node: {dropped}")
    S_rec = hierarchy["S"]
    rows = []

    # Missing observations (NaN from the loader, e.g. store closures) are filled
    # for the history the base models train on; an origin whose target contains
    # one is excluded from reconciler training and from evaluation.
    values = bottom_df.to_numpy(dtype=float)
    n_missing = int(np.isnan(values).sum())
    forecast_df = bottom_df
    if n_missing:
        forecast_df = pd.DataFrame(fill_missing_seasonal(values, seasonal_period), index=bottom_df.index, columns=bottom_df.columns)
    nodes = values @ S_rec.T
    targets = [nodes[o:o + horizon] for o in origins]
    keep = np.array([not np.isnan(t).any() for t in targets])
    kept_origins = origins[keep]
    kept_warmup = int(keep[:warmup_origins].sum())
    log.info(
        f"[{dataset_name}] {n_missing} missing bottom observations filled for the base models; "
        f"{int((~keep).sum())} origins with a missing target excluded "
        f"({int((~keep[:warmup_origins]).sum())} training, {int((~keep[warmup_origins:]).sum())} evaluation)"
    )

    n_models = len(MODEL_CONFIGS)
    n_eval = len(kept_origins) - kept_warmup
    y_true_list = [t for t, k in zip(targets, keep) if k]

    # base forecasts of every model first: the losses' node scales come from the seasonal naive ones
    base = {}
    for m_idx, model_cfg in enumerate(MODEL_CONFIGS, start=1):
        model_name = model_cfg["label"]
        tag = f"[{dataset_name}][model {m_idx}/{n_models} {model_name}]"
        forecaster_factory = make_statsforecast_named_factory(
            model_name=model_cfg["name"],
            model_kwargs=model_cfg["kwargs"],
            use_log1p=use_log1p,
        )

        console.print(f"[green]{dataset_name} generating base forecasts for {model_name}")

        # model selection is redone once per season; in between the fitted models are applied to the newer data
        refit_every = base_refit_every(cfg)
        cache_key = {
            "dataset": dataset_name,
            "model": model_name,
            "horizon": horizon,
            "seasonal_period": seasonal_period,
            "use_log1p": use_log1p,
            "origins": tuple(origins),
            "type": "cross_sectional",
            "hierarchy_version": 2,
            "refit_every": refit_every,
            "n_nodes": len(unique_ids),
            "n_bottom": len(bottom_ids),
        }
        if n_missing:
            cache_key["missing_filled"] = n_missing
        cache_path = get_cache_path("base_forecasts", cache_key)
        cached_data = load_cache(cache_path)

        if cached_data is not None:
            console.print(f"[cyan]Loaded cached base forecasts for {model_name}")
            _, y_hat_list = cached_data
        else:
            with timed(f"{tag} base forecasts for {len(origins)} origins"):
                generated_true, y_hat_list = generate_cross_sectional_origin_forecasts(
                    bottom_df=forecast_df,
                    S=S,
                    unique_ids=unique_ids,
                    origins=origins,
                    horizon=horizon,
                    forecaster_factory=forecaster_factory,
                    seasonal_period=seasonal_period,
                    use_log1p=use_log1p,
                    refit_every=refit_every,
                )
            save_cache(cache_path, (generated_true, y_hat_list))

        base[model_name] = [np.atleast_2d(y)[:, node_keep] for y, k in zip(y_hat_list, keep) if k]

    scale = relative_error_scale(y_true_list[:kept_warmup], base[LOSS_SCALE_MODEL][:kept_warmup])
    log.info(
        f"[{dataset_name}] loss scale s_j (median relative error of {LOSS_SCALE_MODEL} over the warmup): "
        f"min {scale.min():.4f} median {np.median(scale):.4f} max {scale.max():.4f}"
    )
    loss_configs = make_loss_configs(scale)

    for m_idx, model_cfg in enumerate(MODEL_CONFIGS, start=1):
        model_name = model_cfg["label"]
        tag = f"[{dataset_name}][model {m_idx}/{n_models} {model_name}]"
        y_hat_list = base[model_name]
        log.info(f"{tag} reconciling {n_eval} origins index {kept_warmup} to {len(kept_origins) - 1}")
        reconcile_origins(
            rows=rows,
            dataset_name=dataset_name,
            h_type=cfg["type"],
            model_name=model_name,
            tag=tag,
            S=S_rec,
            unique_ids=hierarchy["unique_ids"],
            bottom_ids=bottom_ids,
            level_ids=hierarchy["level_ids"],
            origins=kept_origins,
            warmup_origins=kept_warmup,
            y_true_list=y_true_list,
            y_hat_list=y_hat_list,
            temporal=False,
            desc=f"{dataset_name} | {model_name}",
            loss_configs=loss_configs,
        )

        log.info(f"{tag} finished all origins")

    log.info(f"[{dataset_name}] finished all {n_models} models")
    return rows


def temporal_cache_path(dataset_name, model_name, horizon, seasonal_period, use_log1p, origins, factors, refit_every, sid):
    return get_cache_path("base_forecasts", {
        "dataset": dataset_name,
        "model": model_name,
        "horizon": horizon,
        "seasonal_period": seasonal_period,
        "use_log1p": use_log1p,
        "origins": tuple(origins),
        "factors": tuple(factors),
        "refit_every": refit_every,
        "type": "temporal",
        "sid": sid,
    })


def run_temporal_dataset(dataset_name, cfg):
    kwargs = cfg.get("kwargs", {})
    log.info(f"[{dataset_name}] Loading temporal series (kwargs={kwargs})")
    with timed(f"[{dataset_name}] load data"):
        series_map, series_ids = cfg["loader"](**kwargs)
    log.info(f"[{dataset_name}] loaded {len(series_ids)} series")

    horizon = int(cfg["horizon"])
    factors = cfg["factors"]
    seasonal_period = int(cfg["seasonal_period"])
    min_train = int(cfg["min_train"])
    use_log1p = bool(cfg["use_log1p"])
    refit_every = base_refit_every(cfg)
    seed = SERIES_SEED

    S, _, factors_sorted = build_temporal_summing_matrix(horizon, factors)
    unique_ids, bottom_ids, level_ids = build_temporal_node_ids(factors_sorted, horizon)

    # Every series is its own hierarchy. Keep those with at least one evaluated
    # origin and min_train_origins training origins, then draw a fixed random sample.
    min_train_origins = int(cfg.get("min_train_origins", 1))
    plans = {}
    for sid in series_ids:
        origins = rolling_origins(len(series_map[sid]), horizon, step=horizon, min_train=min_train)
        warmup = resolve_warmup_origins(origins)
        if len(origins) > warmup and warmup >= min_train_origins:
            plans[sid] = (origins, warmup)
    eligible = sorted(plans)
    rng = np.random.default_rng(seed)
    n_sample = cfg.get("n_series")
    if n_sample is not None and n_sample < len(eligible):
        eligible = sorted(rng.choice(eligible, size=int(n_sample), replace=False).tolist())
    n_series = len(eligible)
    log.info(
        f"[{dataset_name}] horizon={horizon} factors={factors_sorted} min_train={min_train} "
        f"warmup={WARMUP_FRACTION} (per series) refit_every={refit_every} "
        f"reconcile_every={RECONCILE_EVERY} S={S.shape} | "
        f"{len(plans)} of {len(series_ids)} series have >= {min_train_origins} training origins, "
        f"evaluating {n_series} (seed {seed})"
    )

    rows = []
    n_models = len(MODEL_CONFIGS)

    def cache_path(model_name, sid):
        return temporal_cache_path(dataset_name, model_name, horizon, seasonal_period, use_log1p,
                                   plans[sid][0], factors_sorted, refit_every, sid)

    def actuals(sid):
        return [series_map[sid][int(o):int(o) + horizon] @ S.T for o in plans[sid][0]]

    # base forecasts of every model first: the losses' node scales come from the seasonal naive ones
    for m_idx, model_cfg in enumerate(MODEL_CONFIGS, start=1):
        model_name = model_cfg["label"]
        mtag = f"[{dataset_name}][model {m_idx}/{n_models} {model_name}]"
        factory = make_statsforecast_named_factory(
            model_name=model_cfg["name"],
            model_kwargs=model_cfg["kwargs"],
            use_log1p=use_log1p,
        )

        # base forecasts of all missing series in one pool, one task per series
        missing = [sid for sid in eligible if not cache_path(model_name, sid).exists()]
        if missing:
            with timed(f"{mtag} base forecasts for {len(missing)} series ({n_series - len(missing)} cached)"):
                jobs = (
                    delayed(generate_temporal_origin_forecasts)(
                        series=series_map[sid],
                        origins=plans[sid][0],
                        horizon=horizon,
                        factors=factors_sorted,
                        forecaster_factory=factory,
                        seasonal_period=seasonal_period,
                        refit_every=refit_every,
                    )
                    for sid in missing
                )
                results = Parallel(n_jobs=N_JOBS, return_as="generator")(jobs)
                prog = Progress(len(missing))
                for sid, y_hat_list in tqdm(zip(missing, results), total=len(missing), desc=f"{dataset_name} | Base forecasts"):
                    save_cache(cache_path(model_name, sid), y_hat_list)
                    status = prog.step()
                    if prog.done % max(1, len(missing) // 20) == 0 or prog.done == prog.total:
                        log.info(f"{mtag} base forecasts {status}")

    # every series is its own hierarchy, so it gets its own node scales (and losses)
    loss_configs = {}
    for sid in eligible:
        warmup_origins = plans[sid][1]
        scale = relative_error_scale(actuals(sid)[:warmup_origins],
                                     load_cache(cache_path(LOSS_SCALE_MODEL, sid))[:warmup_origins])
        loss_configs[sid] = make_loss_configs(scale)
        log.debug(f"[{dataset_name}][series {sid}] loss scale s_j: min {scale.min():.4f} max {scale.max():.4f}")

    for m_idx, model_cfg in enumerate(MODEL_CONFIGS, start=1):
        model_name = model_cfg["label"]
        series_prog = Progress(n_series)
        for s_idx, sid in enumerate(eligible, start=1):
            origins, warmup_origins = plans[sid]
            tag = f"[{dataset_name}][series {s_idx}/{n_series} {sid}][model {m_idx}/{n_models} {model_name}]"
            y_true_list = actuals(sid)
            y_hat_list = load_cache(cache_path(model_name, sid))

            t_series = time.perf_counter()
            reconcile_origins(
                rows=rows,
                dataset_name=dataset_name,
                h_type=cfg["type"],
                model_name=model_name,
                tag=tag,
                S=S,
                unique_ids=unique_ids,
                bottom_ids=bottom_ids,
                level_ids=level_ids,
                    origins=origins,
                warmup_origins=warmup_origins,
                y_true_list=y_true_list,
                y_hat_list=y_hat_list,
                temporal=True,
                desc=f"{dataset_name} | {sid} | {model_name}",
                series_id=sid,
                loss_configs=loss_configs[sid],
            )
            log.info(
                f"{tag} reconciled {len(origins) - warmup_origins} origins in {fmt_secs(time.perf_counter() - t_series)} "
                f"| model progress {series_prog.step()}"
            )

    log.info(f"[{dataset_name}] finished all {n_series} series")
    return rows


def save_results(rows, dataset_name, output_dir):
    if not rows:
        log.warning(f"[{dataset_name}] no rows to save")
        return

    # Created lazily so runs that never finish a dataset leave no empty directory.
    output_dir.mkdir(parents=True, exist_ok=True)

    log.info(f"[{dataset_name}] aggregating {len(rows)} result rows")
    raw_df = pd.DataFrame(rows)
    raw_df["method_label"] = raw_df.apply(
        lambda row: format_method_label(
            row["method"],
            bool(row.get("reg_anchor", False)),
            row.get("mc_samples"),
            row.get("n_starts"),
        ),
        axis=1,
    )

    raw_path = output_dir / f"raw_results_{dataset_name}.csv"
    raw_df.to_csv(raw_path, index=False)

    group_cols = [
        "dataset",
        "hierarchy_type",
        "model",
        "loss",
        "method",
        "method_label",
        "reg_anchor",
        "mc_samples",
        "n_starts",
    ]

    # Per series (a temporal dataset has many, a cross-sectional one a single "all"):
    # total test loss over its origins divided by the total loss of the base
    # forecasts on the same origins (< 1 means better than base). test_objective
    # then averages that ratio over the series, so every series weighs the same
    # whatever its scale; test_loss averages the per-series mean test loss. A series
    # whose base forecasts have zero loss has no ratio and is left out of
    # test_objective; n_series counts the series that have one.
    per_series = raw_df.groupby(group_cols + ["series"], dropna=False)[["test_loss", "base_loss"]].mean().reset_index()
    per_series["test_objective"] = per_series["test_loss"] / per_series["base_loss"].where(per_series["base_loss"] > 0)
    agg_df = per_series.groupby(group_cols, dropna=False).agg(
        test_objective=("test_objective", "mean"),
        test_loss=("test_loss", "mean"),
        n_series=("test_objective", "count"),
    ).reset_index()
    agg_path = output_dir / f"summary_results_{dataset_name}.csv"
    agg_df.to_csv(agg_path, index=False)

    console.print(f"[cyan]Saved raw results to {raw_path}")
    console.print(f"[cyan]Saved summary results to {agg_path}")
    log.info(f"[{dataset_name}] saved raw ({len(raw_df)} rows) -> {raw_path}; summary ({len(agg_df)} rows) -> {agg_path}")


def main():
    run_id = f"{datetime.now():%Y%m%d_%H%M%S}"
    output_dir = RESULTS_DIR / run_id

    t_all = time.perf_counter()
    n_datasets = len(DATASET_CONFIGS)
    log_path = setup_logging(run_id)
    log.info(f"Experiment started. Log file: {log_path.resolve()}")
    log.info(f"Results directory: {output_dir.resolve()}")
    log.info(
        f"Datasets={list(DATASET_CONFIGS)} models={[m['label'] for m in MODEL_CONFIGS]} "
        f"losses={LOSS_NAMES}"
    )

    failed_datasets = []
    for d_idx, (dataset_name, cfg) in enumerate(DATASET_CONFIGS.items(), start=1):
        console.rule(f"[bold blue]Dataset {dataset_name.upper()}")
        log.info(f"===== Dataset {d_idx}/{n_datasets}: {dataset_name} ({cfg['type']}) =====")
        t_ds = time.perf_counter()

        try:
            if cfg["type"] == "cross_sectional":
                rows = run_cross_sectional_dataset(dataset_name, cfg)
            else:
                rows = run_temporal_dataset(dataset_name, cfg)

            save_results(rows, dataset_name, output_dir)
        except Exception:
            log.exception(f"Dataset {dataset_name} FAILED after {fmt_secs(time.perf_counter() - t_ds)}")
            failed_datasets.append(dataset_name)
            continue

        log.info(f"===== Dataset {dataset_name} complete in {fmt_secs(time.perf_counter() - t_ds)} =====")

    log.info(f"Experiment finished in {fmt_secs(time.perf_counter() - t_all)}")
    if failed_datasets:
        log.error(f"Datasets that failed: {failed_datasets}")
        raise SystemExit(1)
    return output_dir


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    main()
