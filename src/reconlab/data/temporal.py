"""Temporal aggregation, summing matrices of temporal hierarchies, rolling forecast origins, and
the seasonal filling of missing observations.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def aggregate_non_overlapping(values, factor):
    values = np.asarray(values, dtype=float)
    if factor <= 0:
        raise ValueError("factor must be positive")

    n = len(values) // factor
    if n == 0:
        return np.array([], dtype=float)

    trimmed = values[-n * factor:]
    return trimmed.reshape(n, factor).sum(axis=1)


def build_temporal_summing_matrix(horizon, factors):
    if horizon <= 0:
        raise ValueError("horizon must be positive")

    factors = {int(f) for f in factors}
    factors.add(1)
    factors.add(horizon)
    factors = sorted(factors, reverse=True)

    for factor in factors:
        if horizon % factor != 0:
            raise ValueError(f"Horizon {horizon} is not divisible by factor {factor}")
    # each level must divide the next coarser one, otherwise blocks straddle their
    # parents and the hierarchy is grouped instead of a tree
    for coarse, fine in zip(factors, factors[1:]):
        if coarse % fine != 0:
            raise ValueError(f"Factor {fine} does not divide factor {coarse}: the temporal hierarchy would not be a tree")

    blocks = []
    level_slices = {}
    cursor = 0

    for factor in factors:
        rows = []
        for start in range(0, horizon, factor):
            row = np.zeros(horizon, dtype=float)
            row[start:start + factor] = 1.0
            rows.append(row)
        block = np.vstack(rows)
        blocks.append(block)
        level_slices[factor] = slice(cursor, cursor + block.shape[0])
        cursor += block.shape[0]

    S = np.vstack(blocks)
    return S, level_slices, factors


def rolling_origins(n_obs, horizon, step=1, min_train=1):
    if n_obs <= horizon:
        return np.array([], dtype=int)

    start = max(min_train, horizon)
    stop = n_obs - horizon + 1

    if stop <= start:
        return np.array([], dtype=int)

    return np.arange(start, stop, step, dtype=int)


def fill_missing_seasonal(values, period):
    """Copy of values (time x series) with every NaN replaced by the value one
    season earlier, else one season later, else the nearest observed value.

    Used only for the history the base models train on, so a missing day keeps
    the seasonal pattern; missing days are never used as targets.
    """
    out = np.array(values, dtype=float)
    period = max(1, int(period))
    for _ in range(len(out)):
        missing = np.isnan(out)
        if not missing.any():
            break
        earlier = np.full_like(out, np.nan)
        earlier[period:] = out[:-period]
        later = np.full_like(out, np.nan)
        later[:-period] = out[period:]
        fill = np.where(np.isnan(earlier), later, earlier)
        if np.isnan(np.where(missing, fill, out)).sum() == missing.sum():
            break
        out = np.where(missing, fill, out)
    if np.isnan(out).any():
        out = pd.DataFrame(out).ffill().bfill().to_numpy()
    return out
