"""Extracts the small arrays the paper's figures need from the raw data and the cached base forecasts.

usage: python scripts/paper_data.py [--datasets tourism,favorita,m5,m4] [--out outputs/figure_data]

Run from the repository root (the loaders and the forecast cache use paths relative to it).

For every cross-sectional dataset it stores what run_experiment.py reconciles and evaluates: the
summing matrix after dropping duplicate aggregate nodes, the node ids and their hierarchy levels, the
actuals and the base forecasts of every model at every kept origin (origins with a missing target
excluded), the origin dates, the number of warmup origins, and every node's full series for the
dataset overview. For M4 it stores the same per-origin arrays for the sampled series, with their
M4 domains. Base forecasts are only read from experiment_cache, never refitted: a missing cache
file is an error, so the figures always show the forecasts the experiments use.
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_experiment as rx  # noqa: E402

# the datasets of run_experiment.DATASET_CONFIGS
CROSS = {"tourism": "tourism_cross", "favorita": "favorita_cross", "m5": "m5_cross"}
M4 = "m4_temporal"
M4_INFO = Path("data/m4/m4/datasets/M4-info.csv")


def node_levels(unique_ids, level_ids):
    """Level name of every node (the loaders' level_ids, coarsest first)."""
    lookup = {uid: level for level, ids in level_ids.items() for uid in ids}
    return np.array([lookup[uid] for uid in unique_ids], dtype=object)


def prepare_cross(key, out):
    name = CROSS[key]
    cfg = rx.DATASET_CONFIGS[name]
    print(f"[{name}] loading data", flush=True)
    bottom_df, S, unique_ids, bottom_ids, level_ids = cfg["loader"](**cfg.get("kwargs", {}))
    horizon, sp = int(cfg["horizon"]), int(cfg["seasonal_period"])
    origins = rx.rolling_origins(len(bottom_df), horizon, step=horizon, min_train=int(cfg["min_train"]))
    warmup = rx.resolve_warmup_origins(origins)

    hierarchy, node_keep = rx.dedup_hierarchy(
        {"S": S, "unique_ids": unique_ids, "bottom_ids": bottom_ids, "level_ids": level_ids}
    )
    S_rec = hierarchy["S"]
    values = bottom_df.to_numpy(dtype=float)
    n_missing = int(np.isnan(values).sum())
    nodes = values @ S_rec.T
    targets = [nodes[o:o + horizon] for o in origins]
    keep = np.array([not np.isnan(t).any() for t in targets])
    kept_origins = origins[keep]
    kept_warmup = int(keep[:warmup].sum())
    refit_every = rx.base_refit_every(cfg)

    arrays = {}
    for model in rx.MODEL_CONFIGS:
        label = model["label"]
        cache_key = {
            "dataset": name, "model": label, "horizon": horizon, "seasonal_period": sp,
            "use_log1p": bool(cfg["use_log1p"]), "origins": tuple(origins), "type": "cross_sectional",
            "hierarchy_version": 2, "refit_every": refit_every, "n_nodes": len(unique_ids),
            "n_bottom": len(bottom_ids),
        }
        if n_missing:
            cache_key["missing_filled"] = n_missing
        path = rx.get_cache_path("base_forecasts", cache_key)
        if not path.exists():
            raise FileNotFoundError(f"[{name}] no cached base forecasts for {label} ({path.name})")
        with open(path, "rb") as f:
            _, y_hat_list = pickle.load(f)
        arrays[f"y_hat_{label}"] = np.vstack([np.atleast_2d(y)[:, node_keep] for y, k in zip(y_hat_list, keep) if k])

    dates = pd.DatetimeIndex(bottom_df.index)
    np.savez_compressed(
        out / f"{key}.npz",
        S=S_rec,
        unique_ids=np.array(hierarchy["unique_ids"], dtype=object),
        node_level=node_levels(hierarchy["unique_ids"], hierarchy["level_ids"]),
        level_names=np.array(list(hierarchy["level_ids"]), dtype=object),
        y_true=np.vstack([t for t, k in zip(targets, keep) if k]),
        origin_dates=np.array(dates[kept_origins].strftime("%Y-%m-%d"), dtype=object),
        warmup=kept_warmup,
        n_origins_all=len(origins),
        n_missing=n_missing,
        dropped_nodes=np.array(sorted(set(unique_ids) - set(hierarchy["unique_ids"])), dtype=object),
        series=nodes,
        series_dates=np.array(dates.strftime("%Y-%m-%d"), dtype=object),
        **arrays,
    )
    print(f"[{name}] S={S_rec.shape} origins kept={len(kept_origins)} (warmup {kept_warmup}) -> {key}.npz", flush=True)


def prepare_m4(out):
    name = M4
    cfg = rx.DATASET_CONFIGS[name]
    print(f"[{name}] loading data", flush=True)
    series_map, series_ids = cfg["loader"](**cfg.get("kwargs", {}))
    horizon, sp = int(cfg["horizon"]), int(cfg["seasonal_period"])
    S, _, factors = rx.build_temporal_summing_matrix(horizon, cfg["factors"])

    plans = {}
    for sid in series_ids:
        origins = rx.rolling_origins(len(series_map[sid]), horizon, step=horizon, min_train=int(cfg["min_train"]))
        warmup = rx.resolve_warmup_origins(origins)
        if len(origins) > warmup and warmup >= int(cfg["min_train_origins"]):
            plans[sid] = (origins, warmup)
    eligible = sorted(plans)
    rng = np.random.default_rng(rx.SERIES_SEED)
    sample = sorted(rng.choice(eligible, size=int(cfg["n_series"]), replace=False).tolist())

    info = pd.read_csv(M4_INFO).set_index("M4id") if M4_INFO.exists() else None
    arrays, kept = {}, []
    for sid in sample:
        origins, warmup = plans[sid]
        y_true = np.vstack([series_map[sid][int(o):int(o) + horizon] @ S.T for o in origins])
        ok = True
        for model in rx.MODEL_CONFIGS:
            path = rx.temporal_cache_path(name, model["label"], horizon, sp, bool(cfg["use_log1p"]), origins,
                                          factors, rx.base_refit_every(cfg), sid)
            if not path.exists():
                print(f"[{name}] {sid}: no cached base forecasts for {model['label']}; series skipped", flush=True)
                ok = False
                break
            with open(path, "rb") as f:
                arrays[f"{sid}__y_hat_{model['label']}"] = np.vstack(pickle.load(f))
        if not ok:
            for model in rx.MODEL_CONFIGS:
                arrays.pop(f"{sid}__y_hat_{model['label']}", None)
            continue
        arrays[f"{sid}__y_true"] = y_true
        arrays[f"{sid}__warmup"] = np.array(warmup)
        arrays[f"{sid}__series"] = np.asarray(series_map[sid], dtype=float)
        kept.append(sid)

    domains = [str(info.loc[sid, "category"]) if info is not None and sid in info.index else "" for sid in kept]
    np.savez_compressed(
        out / "m4.npz",
        S=S,
        factors=np.array(factors),
        series_ids=np.array(kept, dtype=object),
        domains=np.array(domains, dtype=object),
        n_series_total=len(series_ids),
        n_eligible=len(eligible),
        **arrays,
    )
    print(f"[{name}] {len(kept)} of {len(sample)} sampled series ({len(eligible)} eligible of {len(series_ids)}) -> m4.npz",
          flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", default="tourism,favorita,m5,m4")
    ap.add_argument("--out", type=Path, default=Path("outputs/figure_data"))
    a = ap.parse_args()
    os.chdir(ROOT)
    a.out.mkdir(parents=True, exist_ok=True)
    for key in a.datasets.split(","):
        if key == "m4":
            prepare_m4(a.out)
        else:
            prepare_cross(key, a.out)


if __name__ == "__main__":
    main()
