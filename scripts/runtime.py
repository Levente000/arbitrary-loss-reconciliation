"""Computation time of every method: the runtime table of the appendix.

usage: python scripts/runtime.py [RESULTS_DIR ...] [--datasets tourism,favorita,m5,m4]
                                 [--jobs 7] [--out outputs]

Run from the repository root, after the experiments (it needs experiment_cache/ and the raw results).
For every dataset and base model, every method is refitted once at the last refit of the experiment:
on the full training window of that refit, from the cached base forecasts, and it then reconciles the
origins of that refit, exactly as run_experiment.py does. The anchored variants use the alpha, and
QOpt the level and learning rate, that the run selected (read from the raw results of RESULTS_DIR,
by default the newest run of every dataset); the selections themselves are not timed. For M4, every
sampled series of the experiments is timed. The time of a method is the wall-clock time of its fit
and its reconciliation of these origins, on one thread (one process per fit, at most --jobs at a
time, without nested threads).

Writes outputs/runtime.csv (one row per dataset, series, base model, loss and method) and
outputs/tables/tab_runtime.tex (seconds, mean over the base models, losses and series).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_tables as pt  # noqa: E402
import run_experiment as rx  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {"tourism": "tourism_cross", "favorita": "favorita_cross", "m5": "m5_cross", "m4": "m4_temporal"}
STANDARD = ("bottom_up", "top_down", "mint")
METHODS = list(STANDARD) + ["qopt"] + list(rx.ARBITRARY_METHODS)


def capture_inputs(dataset_name):
    """The keyword arguments of every reconcile_origins call of the dataset (one per base model and series).

    The dataset is loaded, and its base forecasts read from the cache, by run_experiment.py itself,
    with reconcile_origins replaced by a function that only records what it receives.
    """
    calls = []
    original = rx.reconcile_origins
    rx.reconcile_origins = lambda **kw: calls.append(kw)
    try:
        cfg = rx.DATASET_CONFIGS[dataset_name]
        run = rx.run_cross_sectional_dataset if cfg["type"] == "cross_sectional" else rx.run_temporal_dataset
        run(dataset_name, cfg)
    finally:
        rx.reconcile_origins = original
    return calls


def last_refit(kw):
    """Training window and reconciled origins of the last refit, as in run_experiment.reconcile_origins."""
    w, n, every = kw["warmup_origins"], len(kw["origins"]), max(1, int(rx.RECONCILE_EVERY))
    fit_i = w + (n - 1 - w) // every * every
    y_hat = np.vstack(kw["y_hat_list"][:fit_i])
    y_true = np.vstack(kw["y_true_list"][:fit_i])
    return fit_i, y_hat, y_true, [kw["y_hat_list"][i] for i in range(fit_i, min(fit_i + every, n))]


def selections(run_dirs, dataset_name):
    """alpha of the anchored variants and QOpt's level and learning rate, per series, base model and loss."""
    path = next((d / f"raw_results_{dataset_name}.csv" for d in run_dirs
                 if (d / f"raw_results_{dataset_name}.csv").exists()), None)
    if path is None:
        raise SystemExit(f"no raw results of {dataset_name} in {[str(d) for d in run_dirs]}")
    cols = ["series", "model", "loss", "method", "alpha", "qopt_level", "qopt_lr"]
    sel = pd.read_csv(path, usecols=cols, dtype={"series": str}).drop_duplicates(["series", "model", "loss", "method"])
    return sel.set_index(["series", "model", "loss", "method"])


def time_task(task):
    """Seconds of one method's fit and reconciliation of the refit's origins."""
    method, hierarchy, test_hats = task["method"], task["hierarchy"], task["test_hats"]
    y_hat, y_true = task["y_hat_train"], task["y_true_train"]
    t0 = time.perf_counter()
    if method in STANDARD:
        if method == "bottom_up":
            rec = rx.BottomUpReconciler(**hierarchy).fit(y_hat, y_true)
        elif method == "top_down":
            rec = rx.TopDownReconciler(method="average_proportions", **hierarchy).fit(y_hat, y_true)
        else:
            rec = rx.fit_mint(hierarchy, y_hat, y_true)
        for test_hat in test_hats:
            rec.reconcile(test_hat)
    elif method == "qopt":
        cfg = task["qopt"]
        residual_params = rx.fit_residual_params(y_hat, y_true)
        qopt = rx.QOptReconciler(S=hierarchy["S"], alpha=task["level"], lr=task["lr"], seed=cfg["seed"],
                                 **cfg["kwargs"])
        qopt.fit(y_true, rx.make_train_sampler(y_hat, residual_params), G_init=task["G_anchor"])
        for test_hat in test_hats:
            qopt.reconcile(rx.make_test_sampler(test_hat, residual_params))
    else:
        rx.fit_arbitrary_task(task)
    return time.perf_counter() - t0


def tasks_of(dataset_name, kw, sel):
    """One task per method (and per loss for the methods that depend on it) at the last refit of kw."""
    series, model = kw.get("series_id", "all"), kw["model_name"]
    hierarchy = {"S": kw["S"], "unique_ids": kw["unique_ids"], "bottom_ids": kw["bottom_ids"],
                 "level_ids": kw["level_ids"], "temporal": False}
    fit_i, y_hat, y_true, test_hats = last_refit(kw)
    g_anchor = rx.extract_g_matrix(rx.fit_mint(hierarchy, y_hat, y_true), kw["S"])
    qopt_cfg = rx.qopt_config(kw["loss_configs"])
    info = {"dataset": dataset_name, "series": series, "model": model, "n_nodes": kw["S"].shape[0],
            "n_train": fit_i}
    common = {"hierarchy": hierarchy, "y_hat_train": y_hat, "y_true_train": y_true, "test_hats": test_hats,
              "G_anchor": g_anchor}
    for method in STANDARD:
        yield {**info, "loss": "", "method": method}, {**common, "method": method}
    for lc in kw["loss_configs"]:
        loss = lc["name"]
        q = sel.loc[(series, model, loss, "qopt")]
        yield ({**info, "loss": loss, "method": "qopt"},
               {**common, "method": "qopt", "qopt": qopt_cfg, "level": float(q.qopt_level), "lr": float(q.qopt_lr)})
        for method in rx.ARBITRARY_METHODS:
            use_anchor = method in rx.ANCHORED_METHOD_CLASSES
            yield ({**info, "loss": loss, "method": method},
                   {**common, "method": method, "S": kw["S"], "objective_fn": lc["objective_fn"],
                    "reconciler_kwargs": rx.reconciler_kwargs(lc.get("separable", False)),
                    "alpha": float(sel.loc[(series, model, loss, method)].alpha) if use_anchor else 1.0,
                    "use_anchor": use_anchor, "y_hat_train": y_hat, "y_true_train": y_true,
                    "loss_name": loss})


def fmt_secs(x: float) -> str:
    if not np.isfinite(x):
        return "-"
    if x < 0.01:
        return "$<$0.01"
    return f"{x:.2f}" if x < 10 else f"{x:.0f}"


def tab_runtime(times: pd.DataFrame, out: Path):
    """Seconds per method (rows) and dataset (columns), mean over the base models, losses and series."""
    datasets = [(d, n) for d, n in pt.DATASETS if d in set(times.dataset)]
    mean = times.groupby(["dataset", "method"]).seconds.mean()
    size = times.groupby("dataset")[["n_nodes", "n_train"]].agg(["min", "max"])

    def span(d, col):
        lo, hi = int(size.loc[d, (col, "min")]), int(size.loc[d, (col, "max")])
        return f"{lo}" if lo == hi else f"{lo}--{hi}"

    lines = ["\\begin{tabular*}{\\tblwidth}{@{\\extracolsep{\\fill}}l" + "r" * len(datasets) + "@{}}", "\\toprule",
             " & " + " & ".join(n for _, n in datasets) + " \\\\", "\\midrule",
             "Nodes $n$ & " + " & ".join(span(d, "n_nodes") for d, _ in datasets) + " \\\\",
             "Training origins $T$ & " + " & ".join(span(d, "n_train") for d, _ in datasets) + " \\\\", "\\midrule"]
    for m in METHODS:
        lines.append(f"{pt.HEAD[m]} & " + " & ".join(fmt_secs(mean.get((d, m), np.nan)) for d, _ in datasets) + " \\\\")
        if m == "qopt":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular*}"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "tab_runtime.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_dirs", nargs="*", type=Path)
    ap.add_argument("--datasets", default="tourism,favorita,m5,m4")
    ap.add_argument("--jobs", type=int, default=7, help="fits at a time, each on one thread")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs")
    a = ap.parse_args()

    names = [DATASETS[d.strip()] for d in a.datasets.split(",") if d.strip()]
    run_dirs = a.results_dirs or pt.find_runs(datasets=names)
    print("runs: " + ", ".join(str(d) for d in run_dirs))

    infos, tasks = [], []
    for name in names:
        sel = selections(run_dirs, name)
        calls = capture_inputs(name)
        for kw in calls:
            for info, task in tasks_of(name, kw, sel):
                infos.append(info)
                tasks.append(task)
        print(f"{name}: {len(calls)} training windows")

    print(f"timing {len(tasks)} fits, {a.jobs} at a time")
    with parallel_config(backend="loky", inner_max_num_threads=1):
        secs = Parallel(n_jobs=a.jobs, batch_size=1, verbose=5)(delayed(time_task)(t) for t in tasks)

    times = pd.DataFrame(infos).assign(seconds=secs)
    a.out.mkdir(parents=True, exist_ok=True)
    times.to_csv(a.out / "runtime.csv", index=False)
    tab_runtime(times, a.out / "tables")
    print(f"written {a.out / 'runtime.csv'} and {a.out / 'tables' / 'tab_runtime.tex'}")


if __name__ == "__main__":
    main()
