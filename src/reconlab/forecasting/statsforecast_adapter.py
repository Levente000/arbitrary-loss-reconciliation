"""Base forecasts with statsforecast (seasonal naive, AutoARIMA, AutoETS) at every forecast origin.

Every node of a cross-sectional hierarchy, and every level of a temporal hierarchy, is forecast
separately. The model selection is redone every refit_every origins; in between, the selected
models are applied to the newer data.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
import numpy as np
from statsforecast.models import SeasonalNaive, AutoETS, AutoARIMA
from joblib import Parallel, delayed
from tqdm.auto import tqdm

from reconlab.data.temporal import aggregate_non_overlapping


def _log1p_transform(y):
    y = np.asarray(y, dtype=float)
    if np.any(y < 0):
        raise ValueError("Log scaling requires non-negative values")
    return np.log1p(y)


def _log1p_inverse(y):
    return np.expm1(np.asarray(y, dtype=float))


def _apply_transform(values, use_log1p):
    values = np.asarray(values, dtype=float)
    if use_log1p:
        return _log1p_transform(values)
    return values


def _apply_inverse(values, use_log1p):
    values = np.asarray(values, dtype=float)
    if use_log1p:
        return _log1p_inverse(values)
    return values


@dataclass(frozen=True)
class StatsForecastForecaster:
    """A base model: the constructor of its statsforecast model, and whether it is fitted to log(1 + y)."""
    model_factory: Callable[[], object]
    use_log1p: bool = False


def make_statsforecast_named_factory(model_name, model_kwargs=None, use_log1p=False):
    """factory(factor, seasonal_period) -> the base model of the given name for a level of that seasonality."""
    model_kwargs = model_kwargs or {}
    name = model_name.lower()

    def factory(factor, seasonal_period):
        sp = max(1, int(seasonal_period))

        if name in {"seasonalnaive", "seasonal_naive"}:
            return StatsForecastForecaster(
                model_factory=lambda: SeasonalNaive(season_length=sp, **model_kwargs),
                use_log1p=use_log1p,
            )

        if name in {"autoets", "auto_ets"}:
            return StatsForecastForecaster(
                model_factory=lambda: AutoETS(season_length=sp, **model_kwargs),
                use_log1p=use_log1p,
            )

        if name in {"autoarima", "auto_arima"}:
            return StatsForecastForecaster(
                model_factory=lambda: AutoARIMA(season_length=sp, **model_kwargs),
                use_log1p=use_log1p,
            )

        raise ValueError(f"Unsupported model_name {model_name}")

    return factory


def _forecast_block(model, y, origins, horizon):
    """Select and fit the model on y[:origins[0]], then forecast every origin in
    the block with those parameters applied to y[:origin] (the forward method).
    This is what StatsForecast.cross_validation does between two refits."""
    fitted = model.new().fit(y=y[: origins[0]])
    return np.stack([fitted.forward(h=horizon, y=y[:o])["mean"] for o in origins])


def generate_cross_sectional_origin_forecasts(
    bottom_df,
    S,
    unique_ids,
    origins,
    horizon,
    forecaster_factory,
    seasonal_period,
    use_log1p,
    refit_every=None,
    n_jobs=-1,
):
    """Rolling-origin base forecasts for every node of the hierarchy.

    Origin o trains on observations [:o] and forecasts [o:o + horizon]. Each
    node's model is selected and fitted afresh every refit_every origins (default:
    once per season) and, in between, applied to the newer data with its
    parameters kept, as in StatsForecast.cross_validation(refit=refit_every).
    Every (node, block of refit_every origins) pair is a separate task, so the
    work spreads evenly over the workers and progress is reported per task.
    """
    origins = np.asarray(origins, dtype=int)
    if refit_every is None:
        step = int(origins[1] - origins[0]) if len(origins) > 1 else 1
        refit_every = max(1, int(round(int(seasonal_period) / step)))

    nodes = bottom_df.to_numpy(dtype=float) @ S.T
    series = _apply_transform(nodes[: int(origins[-1])], use_log1p)
    model = forecaster_factory(factor=1, seasonal_period=seasonal_period).model_factory()

    blocks = [origins[i:i + refit_every] for i in range(0, len(origins), refit_every)]
    tasks = [(j, b) for b in range(len(blocks)) for j in range(series.shape[1])]
    # the longest histories first, so no slow task is left for the end
    tasks.reverse()
    results = Parallel(n_jobs=n_jobs, return_as="generator")(
        delayed(_forecast_block)(model, series[:, j], blocks[b], horizon) for j, b in tasks
    )

    y_hat = np.empty((len(origins), horizon, series.shape[1]))
    for (j, b), block in tqdm(zip(tasks, results), total=len(tasks), desc="Base forecasts (node x refit block)"):
        start = b * refit_every
        y_hat[start:start + len(block), :, j] = block
    y_hat = _apply_inverse(y_hat, use_log1p)
    if np.isnan(y_hat).any():
        raise ValueError("Base forecasts contain NaN values")

    y_true_list = [nodes[o:o + horizon] for o in origins]
    return y_true_list, list(y_hat)


def temporal_seasonal_period(seasonal_period, factor):
    """Season length at an aggregation level: a whole number of aggregated steps, else 1 (none)."""
    seasonal_period, factor = int(seasonal_period), int(factor)
    return seasonal_period // factor if seasonal_period % factor == 0 else 1


def generate_temporal_origin_forecasts(
    series,
    origins,
    horizon,
    factors,
    forecaster_factory,
    seasonal_period,
    refit_every=1,
):
    """Rolling-origin base forecasts for every level of a temporal hierarchy.

    At origin o each level aggregates series[:o] into non-overlapping blocks of
    `factor` steps ending at o and forecasts the next horizon // factor blocks.
    Per level, the model is selected and fitted every refit_every origins and, in
    between, applied to the newer data with its parameters kept (forward method).
    Returns one vector per origin, the levels concatenated in the order of factors.
    """
    series = np.asarray(series, dtype=float)
    origins = np.asarray(origins, dtype=int)
    levels = []
    for factor in factors:
        required = horizon // factor
        forecaster = forecaster_factory(factor, temporal_seasonal_period(seasonal_period, factor))
        model = forecaster.model_factory()
        preds = np.empty((len(origins), required))
        fitted = None
        for i, origin in enumerate(origins):
            agg = aggregate_non_overlapping(series[:origin], factor)
            if agg.size < required:
                raise ValueError("Training history is too short for temporal aggregation")
            agg = _apply_transform(agg, forecaster.use_log1p)
            if i % refit_every == 0:
                fitted = model.new().fit(y=agg)
            preds[i] = _apply_inverse(fitted.forward(h=required, y=agg)["mean"], forecaster.use_log1p)
        levels.append(preds)
    return list(np.concatenate(levels, axis=1))
