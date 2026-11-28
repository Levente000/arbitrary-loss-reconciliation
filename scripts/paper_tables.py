"""Writes the paper's result tables (LaTeX) into outputs/tables.

usage: python scripts/paper_tables.py [RESULTS_DIR ...] [--out outputs/tables]

RESULTS_DIR are runs of run_experiment.py (raw_results_*.csv). Without arguments, the newest run of
every dataset (experiment_results/<run id>/) is used. The relative losses are those of the summary
CSVs and analyze_results.py (per base model the mean over series of the mean test loss divided by the
mean base loss, then the mean over the base models that are not control cases), and the significance
marks come from analyze_results.analyze, so the tables and the tests use the same numbers.

Tables:
  tab_results.tex      pooled relative loss of every method, with the primary tests against MinT and QOpt
  tab_control.tex      control cases (coherent base forecasts), the methods that are not projections
  tab_models.tex       relative loss per base model, with the secondary tests (appendix), Tourism and Favorita
  tab_models_cont.tex  its continuation, M5 and M4
Tables tab_results and tab_models give the standard error of every value in a small font below it.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_results as ar  # noqa: E402

DATASETS = [("tourism_cross", "Tourism"), ("favorita_cross", "Favorita"), ("m5_cross", "M5"), ("m4_temporal", "M4")]
LOSSES = [("mse", "Squared error"), ("pinball_0.667", "Pinball"), ("step_relative", "Step"),
          ("nonconvex_relative", "Non-convex"), ("log_linex", "Log-LINEX")]
MODELS = [("SeasonalNaive", "Seasonal naive"), ("AutoARIMA", "AutoARIMA"), ("AutoETS", "AutoETS")]
PROPOSED = ["arbitrary_loss", "arbitrary_loss_anchor_mint", "unconstrained_arbitrary_loss",
            "unconstrained_arbitrary_loss_anchor_mint"]
ALL = ["bottom_up", "top_down", "mint", "qopt"] + PROPOSED
HEAD = {"bottom_up": "BU", "top_down": "TD", "mint": "MinT", "qopt": "QOpt", "arbitrary_loss": "ALR",
        "arbitrary_loss_anchor_mint": "ALR anch.", "unconstrained_arbitrary_loss": "UALR",
        "unconstrained_arbitrary_loss_anchor_mint": "UALR anch."}


def per_model(raw: pd.DataFrame, stat: str = "mean") -> pd.DataFrame:
    """Relative loss per dataset, loss, model, and method (mean or median over series)."""
    per = raw.groupby(["dataset", "loss", "model", "method", "series"])[["test_loss", "base_loss"]].mean()
    per = per[per.base_loss > 0]
    rel = (per.test_loss / per.base_loss).groupby(["dataset", "loss", "model", "method"])
    return (rel.mean() if stat == "mean" else rel.median()).rename("rel").reset_index()


def pooled(pm: pd.DataFrame, controls: dict) -> pd.DataFrame:
    keep = [m not in controls.get(d, set()) for d, m in zip(pm.dataset, pm.model)]
    return pm[keep].groupby(["dataset", "loss", "method"]).rel.mean()


def _rel_se(g: pd.DataFrame, stat: str = "mean", n_boot: int = 2000) -> float:
    """Standard error of the relative loss of one method, pooled over the base models in g.

    The value is the mean over the models of the per-model relative loss, as in per_model and pooled.
    Cross-sectional datasets: delta method for the ratio of sums, e_t = (a_t - R b_t) / mean(b) per
    model, averaged over the models at each origin, with the EWC long-run variance of the
    Diebold-Mariano tests. M4: the series are independent, so the standard error over the series of
    the per-series relative loss averaged over the models, or for the median a bootstrap over the series.
    """
    if g.series.nunique() > 1:
        per = g.groupby(["model", "series"])[["test_loss", "base_loss"]].mean()
        per = per[per.base_loss > 0]
        r = (per.test_loss / per.base_loss).unstack("model")
        if stat == "mean":
            x = r.mean(axis=1).to_numpy()
            return float(np.std(x, ddof=1) / np.sqrt(x.size))
        rng = np.random.default_rng(0)
        vals = r.to_numpy()
        boot = [np.nanmean(np.nanmedian(vals[rng.integers(0, len(vals), len(vals))], axis=0))
                for _ in range(n_boot)]
        return float(np.std(boot, ddof=1))
    parts = []
    for _, gm in g.groupby("model"):
        gm = gm.groupby("origin")[["test_loss", "base_loss"]].sum().sort_index()
        a, b = gm.test_loss, gm.base_loss
        parts.append((a - a.sum() / b.sum() * b) / b.mean())
    e = pd.concat(parts, axis=1).mean(axis=1).sort_index().to_numpy()
    lrv, _ = ar.ewc_lrv(e)
    return float(np.sqrt(lrv / e.size)) if np.isfinite(lrv) else np.nan


def std_errors(raw: pd.DataFrame, controls: dict, by_model: bool, stat: str = "mean") -> pd.Series:
    """Standard errors keyed like per_model (by_model) or like pooled (over the models that are not control cases)."""
    keep = np.array([m not in controls.get(d, set()) for d, m in zip(raw.dataset, raw.model)])
    keys = ["dataset", "loss", "model", "method"] if by_model else ["dataset", "loss", "method"]
    out = {k: _rel_se(g, stat) for k, g in raw[keep].groupby(keys)}
    return pd.Series(out.values(), index=pd.MultiIndex.from_tuples(out.keys(), names=keys), dtype=float)


def se_row(prefix: str, ses) -> str:
    """The row below a row of values: every standard error in parentheses in a small font."""
    return prefix + " & ".join(f"{{\\scriptsize({fmt(x)})}}" if np.isfinite(x) else "" for x in ses) + " \\\\"


def fmt(x: float) -> str:
    if not np.isfinite(x):
        return "-"
    return f"{x:.3f}" if abs(x) < 10 else f"{x:.1f}"


def marks(sig: pd.DataFrame, dataset, loss, model, method, refs=(("mint", "M"), ("qopt", "Q"))) -> str:
    out = ""
    for ref, tag in refs:
        r = sig[(sig.dataset == dataset) & (sig.loss == loss) & (sig.model == model) & (sig.method == method)
                & (sig.reference == ref)]
        if len(r) and bool(r.iloc[0].significant):
            out += tag if r.iloc[0].direction < 0 else tag.lower()
    return f"$^{{\\mathrm{{{out}}}}}$" if out else ""


def cell(value: float, mark: str, best: bool) -> str:
    v = fmt(value)
    return (f"\\textbf{{{v}}}" if best else v) + mark


def tab_results(raw, sig, controls, out):
    mean = pooled(per_model(raw), controls)
    median = pooled(per_model(raw[raw.dataset == "m4_temporal"], "median"), controls)
    se_mean = std_errors(raw, controls, by_model=False)
    se_median = std_errors(raw[raw.dataset == "m4_temporal"], controls, by_model=False, stat="median")
    lines = ["\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}ll" + "r" * len(ALL) + "@{}}", "\\toprule",
             "Dataset & Loss & " + " & ".join(HEAD[m] for m in ALL) + " \\\\", "\\midrule"]
    for d, dname in DATASETS:
        # (loss, label, values, whether the row carries the significance marks)
        rows = [(loss, lname, mean, True) for loss, lname in LOSSES]
        if d == "m4_temporal":
            # the signed-rank test describes a typical series, so under log-LINEX, where two series dominate
            # the mean, its marks go to the median row
            rows[-1] = rows[-1][:3] + (False,)
            rows.append(("log_linex", "Log-LINEX, median", median, True))
        for k, (loss, lname, table, marked) in enumerate(rows):
            vals = {m: table.get((d, loss, m), np.nan) for m in ALL}
            best = min(vals.values())
            mk = (lambda m: marks(sig, d, loss, "all models", m)) if marked else (lambda m: "")
            cells = [cell(vals[m], mk(m) if m in PROPOSED else "", np.isclose(vals[m], best)) for m in ALL]
            lines.append(f"{dname if k == 0 else ''} & {lname} & " + " & ".join(cells) + " \\\\[-2pt]")
            se = se_median if lname.endswith("median") else se_mean
            lines.append(se_row(" & & ", [se.get((d, loss, m), np.nan) for m in ALL]))
        lines.append("\\midrule" if d != DATASETS[-1][0] else "\\bottomrule")
    lines.append("\\end{tabular*}")
    (out / "tab_results.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def tab_control(raw, sig, controls, out):
    pm = per_model(raw).set_index(["dataset", "loss", "model", "method"]).rel
    methods = ["top_down", "qopt", "unconstrained_arbitrary_loss", "unconstrained_arbitrary_loss_anchor_mint"]
    lines = ["\\begin{tabular*}{\\tblwidth}{@{\\extracolsep{\\fill}}ll" + "r" * len(methods) + "@{}}", "\\toprule",
             "Dataset & Loss & " + " & ".join(HEAD[m] for m in methods) + " \\\\", "\\midrule"]
    ctrl_sets = [(d, n) for d, n in DATASETS if controls.get(d)]
    for d, dname in ctrl_sets:
        model = sorted(controls[d])[0]
        for k, (loss, lname) in enumerate(LOSSES):
            vals = {m: pm.get((d, loss, model, m), np.nan) for m in methods}
            best = min(vals.values())
            cells = [cell(vals[m], marks(sig, d, loss, model, m, refs=(("base", "B"),)), np.isclose(vals[m], best))
                     for m in methods]
            lines.append(f"{dname if k == 0 else ''} & {lname} & " + " & ".join(cells) + " \\\\")
        lines.append("\\midrule" if d != ctrl_sets[-1][0] else "\\bottomrule")
    lines.append("\\end{tabular*}")
    (out / "tab_control.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def tab_models(raw, sig, controls, out):
    pm = per_model(raw).set_index(["dataset", "loss", "model", "method"]).rel
    se = std_errors(raw, controls, by_model=True)
    methods = ["mint", "qopt"] + PROPOSED
    # with the standard errors the table no longer fits on one page: Tourism and Favorita in tab_models.tex,
    # M5 and M4 in tab_models_cont.tex (the continuation under the same table number)
    parts = [("tab_models.tex", ["tourism_cross", "favorita_cross"]), ("tab_models_cont.tex", ["m5_cross", "m4_temporal"])]
    for fname, keep in parts:
        lines = ["\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lll" + "r" * len(methods) + "@{}}", "\\toprule",
                 "Dataset & Base model & Loss & " + " & ".join(HEAD[m] for m in methods) + " \\\\", "\\midrule"]
        blocks = [(d, dn, m, mn) for d, dn in DATASETS if d in keep for m, mn in MODELS
                  if m not in controls.get(d, set())]
        for b, (d, dname, model, mname) in enumerate(blocks):
            for k, (loss, lname) in enumerate(LOSSES):
                vals = {m: pm.get((d, loss, model, m), np.nan) for m in methods}
                best = min(vals.values())
                cells = [cell(vals[m], marks(sig, d, loss, model, m) if m in PROPOSED else "", np.isclose(vals[m], best))
                         for m in methods]
                first_d = k == 0 and (b == 0 or blocks[b - 1][0] != d)
                lines.append(f"{dname if first_d else ''} & {mname if k == 0 else ''} & {lname} & " + " & ".join(cells)
                             + " \\\\[-2pt]")
                lines.append(se_row(" & & & ", [se.get((d, loss, model, m), np.nan) for m in methods]))
            last = b == len(blocks) - 1
            lines.append("\\bottomrule" if last else ("\\midrule" if blocks[b + 1][0] != d else "\\cmidrule(l){2-9}"))
        lines.append("\\end{tabular*}")
        (out / fname).write_text("\n".join(lines) + "\n", encoding="utf-8")


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiment_results"
RUN_ID = re.compile(r"^\d{8}_\d{6}$")


def find_runs(root: Path = RESULTS, datasets=None) -> list[Path]:
    """For every dataset, the newest run folder (named by its run id) under root that contains it."""
    datasets = datasets or [d for d, _ in DATASETS]
    runs = sorted((p for p in root.iterdir() if p.is_dir() and RUN_ID.match(p.name)), key=lambda p: p.name) \
        if root.exists() else []
    found = []
    for d in datasets:
        with_d = [p for p in runs if (p / f"raw_results_{d}.csv").exists()]
        if with_d and with_d[-1] not in found:
            found.append(with_d[-1])
    return found


def read_run(path: Path) -> pd.DataFrame:
    files = sorted(path.glob("raw_results_*.csv"))
    if not files:
        raise SystemExit(f"no raw_results_*.csv in {path}")
    return pd.concat([pd.read_csv(f, dtype={"series": str}) for f in files], ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_dirs", nargs="*", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "tables")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    run_dirs = a.results_dirs or find_runs()
    print("runs: " + ", ".join(str(d) for d in run_dirs))
    raw = pd.concat([read_run(d) for d in run_dirs], ignore_index=True)
    controls = ar.control_models(raw)
    sig = ar.analyze(raw, ar.DEFAULT_METHODS, ["mint", "qopt"], 0.05)
    tab_results(raw, sig, controls, a.out)
    tab_control(raw, sig, controls, a.out)
    tab_models(raw, sig, controls, a.out)
    print(f"tables written to {a.out}")


if __name__ == "__main__":
    main()
