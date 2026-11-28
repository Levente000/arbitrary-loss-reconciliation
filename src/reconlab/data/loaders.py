"""Loaders of the datasets of the paper.

The cross-sectional loaders (Tourism, M5, Favorita) return the bottom-level series as a
DataFrame (time x bottom series), the summing matrix S, the ids of all nodes and of the bottom
nodes, and the node ids of every level. The M4 loader returns the daily series, each of which
forms its own temporal hierarchy.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path

from datasetsforecast.m4 import M4
from datasetsforecast.m5 import M5
from datasetsforecast.hierarchical import HierarchicalData


def _clean_token(value):
    return str(value).strip().replace(" ", "_").replace("/", "_")


def _find_level_ids(tags, count, hints):
    candidates = []

    for key, ids in tags.items():
        ids_list = [str(x).strip() for x in list(ids)]
        if len(ids_list) == count:
            candidates.append((str(key), ids_list))

    if not candidates:
        raise ValueError(f"Could not find a hierarchy level with {count} nodes")

    if len(candidates) == 1:
        return candidates[0][1]

    for hint in hints:
        for key, ids in candidates:
            if hint in key.lower():
                return ids

    return sorted(candidates, key=lambda item: item[0])[0][1]


def load_tourism_hierarchy():
    Y_df, S_df, tags = HierarchicalData.load(directory="data/tourism", group="TourismLarge")

    if "unique_id" in S_df.columns:
        S_df = S_df.set_index("unique_id")

    S_df = S_df.copy()
    S_df.index = [str(x).strip() for x in S_df.index.tolist()]
    S_df.columns = [str(x).strip() for x in S_df.columns.tolist()]

    full_bottom_ids = list(S_df.columns)

    total_ids = _find_level_ids(tags, 1, ["total"])
    state_ids = _find_level_ids(tags, 7, ["state"])
    zone_ids = _find_level_ids(tags, 27, ["zone"])

    node_ids = total_ids + state_ids + zone_ids

    missing = [x for x in node_ids if x not in S_df.index]
    if missing:
        raise ValueError(f"Tourism geographic nodes missing from S index {missing[:10]}")

    zone_mat = S_df.loc[zone_ids, full_bottom_ids].to_numpy(dtype=float)
    col_zone_count = zone_mat.sum(axis=0)

    if not np.allclose(col_zone_count, 1.0):
        raise ValueError("Each Tourism purpose bottom column must map to exactly one zone")

    zone_idx = np.argmax(zone_mat > 0.5, axis=0)

    map_mat = np.zeros((len(full_bottom_ids), len(zone_ids)), dtype=float)
    map_mat[np.arange(len(full_bottom_ids)), zone_idx] = 1.0

    zone_counts = map_mat.sum(axis=0)
    if np.any(zone_counts <= 0):
        raise ValueError("Every Tourism zone must contain at least one purpose bottom series")

    Y_df = Y_df.copy()
    Y_df["unique_id"] = Y_df["unique_id"].astype(str).str.strip()

    bottom_Y = Y_df[Y_df["unique_id"].isin(full_bottom_ids)]
    bottom_full_df = (
        bottom_Y.pivot(index="ds", columns="unique_id", values="y")
        .fillna(0.0)
        .astype(float)
        .reindex(columns=full_bottom_ids)
        .sort_index()
    )

    bottom_values = bottom_full_df.to_numpy(dtype=float) @ map_mat
    bottom_df = pd.DataFrame(bottom_values, index=bottom_full_df.index, columns=zone_ids)

    selected = S_df.loc[node_ids, full_bottom_ids].to_numpy(dtype=float)
    S = (selected @ map_mat) / zone_counts[None, :]
    S = (S > 0.5).astype(float)

    unique_ids = node_ids
    bottom_ids = zone_ids

    level_ids = {
        "total": total_ids,
        "state": state_ids,
        "bottom": bottom_ids,
    }

    return bottom_df, S, unique_ids, bottom_ids, level_ids


def load_m5_hierarchy(data_dir):
    Y_df, _, static_df = M5.load(directory=str(data_dir))

    Y_df = Y_df[["unique_id", "ds", "y"]].copy()
    Y_df["unique_id"] = Y_df["unique_id"].astype(str)
    Y_df["ds"] = pd.to_datetime(Y_df["ds"])

    static = static_df[["unique_id", "state_id", "store_id", "cat_id"]].copy()
    for col in static.columns:
        static[col] = static[col].astype(str)

    df = Y_df.merge(static, on="unique_id", how="inner", validate="many_to_one")

    bottom = df.groupby(["state_id", "store_id", "cat_id", "ds"], as_index=False)["y"].sum()
    bottom["bottom_id"] = bottom["store_id"] + "_" + bottom["cat_id"]

    bottom_meta = (
        bottom[["state_id", "store_id", "cat_id", "bottom_id"]]
        .drop_duplicates()
        .sort_values(["state_id", "store_id", "cat_id"])
    )
    bottom_ids = bottom_meta["bottom_id"].tolist()

    bottom_df = bottom.pivot(index="ds", columns="bottom_id", values="y").fillna(0.0).astype(float)
    bottom_df = bottom_df.sort_index().asfreq("D", fill_value=0.0)
    bottom_df = bottom_df.reindex(columns=bottom_ids).fillna(0.0).sort_index()
    # Walmart stores are closed on Christmas: those days are no observation of
    # demand (missing), not demand of (nearly) zero
    christmas = (bottom_df.index.month == 12) & (bottom_df.index.day == 25)
    bottom_df.loc[christmas, :] = np.nan

    meta = bottom_meta.set_index("bottom_id").loc[bottom_ids]

    total_id = "total"
    state_ids = sorted(meta["state_id"].unique().tolist())

    store_meta = (
        meta[["state_id", "store_id"]]
        .drop_duplicates()
        .sort_values(["state_id", "store_id"])
    )
    store_ids = store_meta["store_id"].tolist()

    unique_ids = [total_id] + state_ids + store_ids + bottom_ids

    rows = [np.ones(len(bottom_ids), dtype=float)]

    for state in state_ids:
        rows.append((meta["state_id"] == state).to_numpy(dtype=float))

    for store in store_ids:
        rows.append((meta["store_id"] == store).to_numpy(dtype=float))

    rows.append(np.eye(len(bottom_ids), dtype=float))
    S = np.vstack(rows)

    level_ids = {
        "total": [total_id],
        "state": state_ids,
        "store": store_ids,
        "bottom": bottom_ids,
    }

    return bottom_df, S, unique_ids, bottom_ids, level_ids


def load_favorita_hierarchy(data_dir):
    data_dir = Path(data_dir)
    train_path = data_dir / "train.csv"
    stores_path = data_dir / "stores.csv"

    reader = pd.read_csv(
        train_path,
        usecols=["date", "store_nbr", "unit_sales"],
        dtype={"date": str, "store_nbr": str},
        chunksize=1_000_000,
    )

    parts = []
    for chunk in reader:
        chunk = chunk.rename(columns={"unit_sales": "sales"})
        chunk["sales"] = chunk["sales"].fillna(0.0).astype(float)
        parts.append(chunk.groupby(["date", "store_nbr"], as_index=False)["sales"].sum())

    daily = pd.concat(parts, ignore_index=True)
    daily = daily.groupby(["date", "store_nbr"], as_index=False)["sales"].sum()
    daily["date"] = pd.to_datetime(daily["date"])

    stores = pd.read_csv(
        stores_path,
        dtype={"store_nbr": str, "city": str, "state": str},
    )
    stores = stores[["store_nbr", "city", "state"]].copy()

    stores["store_nbr"] = stores["store_nbr"].astype(str)
    stores["state_id"] = "state_" + stores["state"].map(_clean_token)
    stores["city_id"] = (
        "city_"
        + stores["state"].map(_clean_token)
        + "_"
        + stores["city"].map(_clean_token)
    )

    stores = stores.drop_duplicates(subset="store_nbr").sort_values(["state_id", "city_id", "store_nbr"])

    raw_store_ids = stores["store_nbr"].tolist()

    city_df = (
        stores[["state_id", "city_id"]]
        .drop_duplicates()
        .sort_values(["state_id", "city_id"])
    )
    city_ids = city_df["city_id"].tolist()

    # A store-day absent from the data is missing (closures, and days such as
    # Christmas absent for every store). Before a store's first day it does not
    # exist yet and contributes 0. A city is missing on a day when one of its
    # existing stores is. The data start on the first day on which every city
    # has an open store, so no bottom series begins as missing.
    store_df = daily.pivot(index="date", columns="store_nbr", values="sales")
    store_df = store_df.reindex(columns=raw_store_ids).astype(float)
    store_df = store_df.sort_index().asfreq("D")
    opened = store_df.notna().cummax()
    store_df = store_df.mask(~opened, 0.0)

    city_lookup = {city_id: idx for idx, city_id in enumerate(city_ids)}
    map_mat = np.zeros((len(raw_store_ids), len(city_ids)), dtype=float)

    for row_pos, rec in enumerate(stores.itertuples(index=False)):
        map_mat[row_pos, city_lookup[rec.city_id]] = 1.0

    values = store_df.to_numpy(dtype=float)
    bottom_values = np.nan_to_num(values) @ map_mat
    incomplete = np.isnan(values).astype(float) @ map_mat > 0
    bottom_values[incomplete] = np.nan
    bottom_df = pd.DataFrame(bottom_values, index=store_df.index, columns=city_ids)
    any_store = pd.DataFrame(opened.to_numpy(dtype=float) @ map_mat > 0, index=store_df.index)
    if not any_store.iloc[-1].all():
        raise ValueError("Some Favorita city has no store with sales data")
    bottom_df = bottom_df.loc[any_store.all(axis=1).idxmax():]

    total_id = "total"
    state_ids = sorted(city_df["state_id"].unique().tolist())

    unique_ids = [total_id] + state_ids + city_ids
    bottom_ids = city_ids

    meta = city_df.set_index("city_id").loc[city_ids]

    rows = [np.ones(len(city_ids), dtype=float)]

    for state in state_ids:
        rows.append((meta["state_id"] == state).to_numpy(dtype=float))

    rows.append(np.eye(len(city_ids), dtype=float))
    S = np.vstack(rows)

    level_ids = {
        "total": [total_id],
        "state": state_ids,
        "bottom": city_ids,
    }

    return bottom_df, S, unique_ids, bottom_ids, level_ids


def load_m4_temporal_series(data_dir):
    Y_df, *_ = M4.load(directory=str(data_dir), group="Daily")

    Y_df = Y_df.copy()
    Y_df["unique_id"] = Y_df["unique_id"].astype(str)
    Y_df = Y_df.sort_values(["unique_id", "ds"])

    series_map = {}
    for uid, grp in Y_df.groupby("unique_id", sort=False):
        series_map[str(uid)] = grp["y"].to_numpy(dtype=float)

    series_ids = list(series_map.keys())
    return series_map, series_ids
