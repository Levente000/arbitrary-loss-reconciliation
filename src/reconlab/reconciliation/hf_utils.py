"""Conversion between the matrices of this package and the data frames of hierarchicalforecast.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

def build_temporal_node_ids(factors: list[int], horizon: int) -> tuple[list[str], list[str], dict[str, list[str]]]:
    factors = sorted({int(f) for f in factors}, reverse=True)
    if 1 not in factors:
        factors.append(1)
        factors = sorted(set(factors), reverse=True)

    all_ids: list[str] = []
    level_ids: dict[str, list[str]] = {}

    for factor in factors:
        if factor == 1:
            ids = [f"b_{i}" for i in range(horizon)]
        else:
            ids = [f"agg_{factor}_{i}" for i in range(horizon // factor)]
        level_ids[str(factor)] = ids
        all_ids.extend(ids)

    bottom_ids = level_ids["1"]
    return all_ids, bottom_ids, level_ids

def build_hf_s_df(S: np.ndarray, unique_ids: list[str], bottom_ids: list[str]) -> pd.DataFrame:
    S = np.asarray(S, dtype=float)
    S_df = pd.DataFrame(S, columns=bottom_ids)
    S_df.insert(0, "unique_id", unique_ids)
    return S_df

def build_hf_tags(level_ids: dict[str, list[str]]) -> dict[str, np.ndarray]:
    return {str(level): np.asarray(ids, dtype=object) for level, ids in level_ids.items()}

def matrix_to_forecast_df(
    matrix: np.ndarray,
    unique_ids: list[str],
    model_col: str = "base",
    ds_values: np.ndarray | None = None,
) -> pd.DataFrame:
    matrix = np.asarray(matrix, dtype=float)
    n_samples, n_nodes = matrix.shape
    if n_nodes != len(unique_ids):
        raise ValueError("matrix column count must equal len(unique_ids)")
    if ds_values is None:
        ds_values = np.arange(n_samples, dtype=int)
    else:
        ds_values = np.asarray(ds_values)
        if len(ds_values) != n_samples:
            raise ValueError("len(ds_values) must equal number of rows in matrix")
    wide = pd.DataFrame(matrix, columns=unique_ids)
    wide.insert(0, "ds", ds_values)
    long = wide.melt(id_vars="ds", var_name="unique_id", value_name=model_col)
    return long[["unique_id", "ds", model_col]]

def matrix_to_insample_df(
    y_true: np.ndarray,
    y_hat: np.ndarray,
    unique_ids: list[str],
    model_col: str = "base",
    ds_values: np.ndarray | None = None,
) -> pd.DataFrame:
    y_true = np.asarray(y_true, dtype=float)
    y_hat = np.asarray(y_hat, dtype=float)
    if y_true.shape != y_hat.shape:
        raise ValueError("y_true and y_hat must have the same shape")
    if y_true.shape[1] != len(unique_ids):
        raise ValueError("matrix column count must equal len(unique_ids)")
    n_samples = y_true.shape[0]
    if ds_values is None:
        ds_values = np.arange(n_samples, dtype=int)
    else:
        ds_values = np.asarray(ds_values)
        if len(ds_values) != n_samples:
            raise ValueError("len(ds_values) must equal number of rows in matrix")
    true_wide = pd.DataFrame(y_true, columns=unique_ids)
    true_wide.insert(0, "ds", ds_values)
    hat_wide = pd.DataFrame(y_hat, columns=unique_ids)
    hat_wide.insert(0, "ds", ds_values)
    true_long = true_wide.melt(id_vars="ds", var_name="unique_id", value_name="y")
    hat_long = hat_wide.melt(id_vars="ds", var_name="unique_id", value_name=model_col)
    out = true_long.merge(hat_long, on=["unique_id", "ds"], how="inner", validate=None)
    return out[["unique_id", "ds", "y", model_col]]

def forecast_df_to_matrix(
    df: pd.DataFrame,
    unique_ids: list[str],
    value_col: str,
) -> np.ndarray:
    wide = df.pivot(index="ds", columns="unique_id", values=value_col)
    wide = wide.sort_index().reindex(columns=unique_ids)
    return wide.to_numpy(dtype=float)

def find_reconciled_column(df: pd.DataFrame, base_col: str = "base") -> str:
    excluded = {"unique_id", "ds", "y", base_col}
    candidates = [c for c in df.columns if c not in excluded]
    if not candidates:
        raise ValueError(f"No reconciled forecast column found. Available columns: {list(df.columns)}")
    return candidates[-1]
