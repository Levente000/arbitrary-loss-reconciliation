"""Significance tests of the reconcilers against the baselines, from run_experiment's raw results.

usage: python scripts/analyze_results.py RESULTS_DIR [RESULTS_DIR ...]
                                             [--refs mint,qopt] [--methods ...] [--level 0.05] [--out DIR]

Reads every raw_results_*.csv in the given directories (one run, or several runs of different
datasets) and compares each method with each reference method on the same origins.

Effect: test objective of the method / test objective of the reference - 1, where the test
objective is the mean over series of (mean test loss / mean base loss), as in the summary CSVs.
Negative means the method is better.

Tests (two-sided, H0: equal expected loss):
- one series (cross-sectional datasets): Diebold-Mariano test on the per-origin loss differences
  with fixed-smoothing inference (equal-weighted cosine long-run variance, nu = floor(0.4 T^(2/3)),
  Student-t(nu) p-values; Lazarus et al. 2018, Coroneo and Iacone 2020), which keeps its size in
  short, autocorrelated samples.
- many series (temporal datasets): Wilcoxon signed-rank test over series of the difference of the
  two methods' mean losses divided by the series' mean base loss (series with zero base loss drop out).
- "all models": the same test pooled over the base models that are not controls. One series:
  per-origin differences, each divided by that model's mean base loss, averaged over models. Many
  series: per-series differences averaged over models.
Control cases: a base model whose base forecasts are coherent on a dataset (the seasonal naive
forecasts of the cross-sectional hierarchies) leaves every projection (BU, MinT, ALR) equal to the
base forecasts, so its differences between projections are zero by construction. Such a model is
detected from the data alone (bottom-up reproduces the base loss at every origin and loss), left out
of the pooled tests and of the overview, and reported in its own family: the reconcilers that are not
projections against the base forecasts.
P-values are Holm-adjusted within three families per dataset: the primary family of pooled tests (one
per method, reference and loss), the control family and the secondary family of per-model tests, which
reuse the same data; "+" / "-" mark significantly lower / higher loss than the reference at the given
level. significance.csv also keeps the raw p-values.

Writes significance.csv and significance.md to --out (default: the first results directory).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DEFAULT_METHODS = [
    "arbitrary_loss",
    "arbitrary_loss_anchor_mint",
    "unconstrained_arbitrary_loss",
    "unconstrained_arbitrary_loss_anchor_mint",
]
LABELS = {
    "arbitrary_loss": "ALR",
    "arbitrary_loss_anchor_mint": "ALR anchored",
    "unconstrained_arbitrary_loss": "UALR",
    "unconstrained_arbitrary_loss_anchor_mint": "UALR anchored",
    "mint": "MinT",
    "qopt": "QOpt",
    "base": "Base",
    "bottom_up": "BU",
    "top_down": "TD",
}


def ewc_lrv(d: np.ndarray) -> tuple[float, int]:
    """Equal-weighted cosine long-run variance of the series d (time order) and its nu = floor(0.4 T^(2/3)).

    The long-run variance is taken about zero, as in the Diebold-Mariano test; for a series of
    deviations with mean zero this is the usual estimator. NaN if T < 3 or nu < 1.
    """
    d = np.asarray(d, dtype=float)
    T = d.size
    nu = int(np.floor(0.4 * T ** (2.0 / 3.0)))
    if T < 3 or nu < 1:
        return np.nan, nu
    t = np.arange(1, T + 1)
    j = np.arange(1, nu + 1)[:, None]
    lam = np.sqrt(2.0 / T) * (np.cos(np.pi * j * (t - 0.5) / T) @ d)
    return float(np.mean(lam ** 2)), nu


def dm_test(d: np.ndarray) -> float:
    """Two-sided Diebold-Mariano p-value of mean(d) = 0 with fixed-smoothing (EWC) inference.

    The long-run variance is the equal-weighted cosine estimator with nu = floor(0.4 T^(2/3))
    frequencies and the statistic is compared with Student-t(nu), as recommended by Lazarus,
    Lewis, Stock and Watson (2018) and used for DM tests by Coroneo and Iacone (2020); it keeps
    its size in short and autocorrelated samples, where Newey-West with normal or t(T - 1)
    critical values over-rejects.
    """
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    T = d.size
    lrv, nu = ewc_lrv(d)
    if not np.isfinite(lrv):
        return np.nan
    if lrv <= 0.0:
        return 1.0 if np.allclose(d, 0.0) else 0.0
    stat = np.sqrt(T) * d.mean() / np.sqrt(lrv)
    return float(2.0 * stats.t.sf(abs(stat), df=nu))


def wilcoxon_test(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 3 or np.allclose(x, 0.0):
        return np.nan if x.size < 3 else 1.0
    return float(stats.wilcoxon(x, zero_method="wilcox").pvalue)


def signed_rank_direction(x: np.ndarray) -> float:
    """Sign of W+ - W- of the signed-rank test (zeros dropped, as zero_method="wilcox").

    The direction of a rank test can differ from the sign of the mean difference when a few series
    have very large differences, so the verdict of a Wilcoxon test takes its direction from here.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x) & (x != 0.0)]
    if x.size == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(x))
    return float(np.sign(ranks[x > 0].sum() - ranks[x < 0].sum()))


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    order = ok[np.argsort(p[ok])]
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * p[idx]))
        out[idx] = running
    return out


def objective(frame: pd.DataFrame) -> float:
    """Mean over series of mean test loss / mean base loss (series with zero base loss drop out)."""
    per = frame.groupby("series")[["test_loss", "base_loss"]].mean()
    per = per[per.base_loss > 0]
    return float((per.test_loss / per.base_loss).mean()) if len(per) else np.nan


def compare(cell: pd.DataFrame, method: str, ref: str, pooled: bool):
    """Effect and p-value of method vs ref on one (dataset, loss[, model]) cell."""
    keys = ["model", "series", "origin"]
    a = cell[cell.method == method].set_index(keys)[["test_loss", "base_loss"]]
    b = cell[cell.method == ref].set_index(keys)[["test_loss"]]
    j = a.join(b, rsuffix="_ref", how="inner")
    if j.empty:
        return None
    j = j.reset_index()
    eff_parts = []
    for _, g in j.groupby("model"):
        m = objective(g)
        r = objective(g.assign(test_loss=g.test_loss_ref))
        eff_parts.append((m, r))
    m_obj = np.nanmean([m for m, _ in eff_parts])
    r_obj = np.nanmean([r for _, r in eff_parts])
    effect = m_obj / r_obj - 1.0 if r_obj > 0 else np.nan

    many_series = j.series.nunique() > 1
    if many_series:
        per = j.groupby(["model", "series"])[["test_loss", "test_loss_ref", "base_loss"]].mean()
        per = per[per.base_loss > 0]
        x = (per.test_loss - per.test_loss_ref) / per.base_loss
        if pooled:
            x = x.groupby(level="series").mean()
        p = wilcoxon_test(x.to_numpy())
        direction = signed_rank_direction(x.to_numpy())
        n = int(x.size)
        test = "Wilcoxon over series"
    else:
        scale = j.groupby("model").base_loss.transform("mean")
        j = j.assign(d=(j.test_loss - j.test_loss_ref) / scale.where(scale > 0))
        d = j.groupby("origin").d.mean() if pooled else j.set_index("origin").d
        p = dm_test(d.sort_index().to_numpy())
        direction = float(np.sign(np.nanmean(d.to_numpy())))
        n = int(d.size)
        test = "Diebold-Mariano over origins"
    return {"effect": effect, "direction": direction, "p": p, "n": n, "test": test, "objective": m_obj,
            "objective_ref": r_obj}


CONTROL_METHODS = ["unconstrained_arbitrary_loss", "unconstrained_arbitrary_loss_anchor_mint", "top_down", "qopt"]


def control_models(raw: pd.DataFrame) -> dict[str, set[str]]:
    """Per dataset, the base models whose base forecasts are coherent.

    Bottom-up returns the base forecasts exactly when they are coherent, so such a model is one whose
    bottom-up loss equals the base loss at every origin, series and loss (up to rounding).
    """
    out = {}
    bu = raw[raw.method == "bottom_up"]
    for (dataset, model), g in bu.groupby(["dataset", "model"]):
        same = np.isclose(g.test_loss.to_numpy(), g.base_loss.to_numpy(), rtol=1e-9, atol=1e-12)
        if len(g) and same.all():
            out.setdefault(dataset, set()).add(model)
    return out


def analyze(raw: pd.DataFrame, methods, refs, level):
    rows = []
    controls = control_models(raw)
    for dataset, dd in raw.groupby("dataset"):
        ctrl = controls.get(dataset, set())
        for loss, dl in dd.groupby("loss"):
            models = sorted(dl.model.unique())
            for model in sorted(ctrl):
                cell = dl[dl.model == model]
                for method in CONTROL_METHODS:
                    if method in set(cell.method):
                        res = compare(cell, method, "base", pooled=False)
                        if res is not None:
                            rows.append({"dataset": dataset, "loss": loss, "model": model, "method": method,
                                         "reference": "base", "family": "control (coherent base forecasts)", **res})
            pooled_cell = dl[~dl.model.isin(ctrl)]
            # the control models are tested only in their own family: against MinT their projections are
            # identical by construction, and rounding-level differences must not count as results
            for model in [m for m in models if m not in ctrl] + ["all models"]:
                cell = pooled_cell if model == "all models" else dl[dl.model == model]
                if cell.empty:
                    continue
                for ref in refs:
                    if ref not in set(cell.method):
                        continue
                    for method in methods:
                        if method not in set(cell.method):
                            continue
                        res = compare(cell, method, ref, pooled=model == "all models")
                        if res is not None:
                            family = ("primary (pooled over non-control models)" if model == "all models"
                                      else "secondary (per model)")
                            rows.append({"dataset": dataset, "loss": loss, "model": model, "method": method,
                                         "reference": ref, "family": family, **res})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["p_holm"] = np.nan
    for _, idx in out.groupby(["dataset", "family"]).groups.items():
        out.loc[idx, "p_holm"] = holm(out.loc[idx, "p"].to_numpy())
    out["significant"] = out.p_holm < level
    # the direction of the test statistic (the mean difference for Diebold-Mariano, the signed-rank sum
    # for Wilcoxon), which for a rank test may differ from the sign of the effect on the mean
    out["verdict"] = np.where(~out.significant, "", np.where(out.direction < 0, "+", "-"))
    return out


OVERVIEW_ORDER = ["base", "bottom_up", "top_down", "mint", "qopt", "arbitrary_loss", "arbitrary_loss_anchor_mint",
                  "unconstrained_arbitrary_loss", "unconstrained_arbitrary_loss_anchor_mint"]


def overview(raw: pd.DataFrame, res: pd.DataFrame) -> list[str]:
    """Test objective per method (mean over base models), with the pooled tests' verdicts."""
    lines = ["## Overview", "",
             "Test objective (mean over the non-control base models of the mean over series of test loss / "
             "base loss; lower is better). Superscripts: significant difference from MinT (M) or QOpt (Q), "
             "pooled over those base models: `+` better, `-` worse. Control models (coherent base forecasts) "
             "are listed separately below each dataset.", ""]
    labels = LABELS
    controls = control_models(raw)
    for dataset, dd_all in raw.groupby("dataset"):
        ctrl = controls.get(dataset, set())
        dd = dd_all[~dd_all.model.isin(ctrl)]
        methods = [m for m in OVERVIEW_ORDER if m in set(dd.method)]
        lines += [f"### {dataset}" + (f" (controls: {', '.join(sorted(ctrl))})" if ctrl else ""), "",
                  "| loss | " + " | ".join(labels.get(m, m) for m in methods) + " |",
                  "|---|" + "---|" * len(methods)]
        for loss, dl in dd.groupby("loss"):
            cells = []
            for m in methods:
                objs = [objective(g) for _, g in dl[dl.method == m].groupby("model")]
                cell = f"{np.nanmean(objs):.3f}"
                marks = ""
                for ref, tag in (("mint", "M"), ("qopt", "Q")):
                    r = res[(res.dataset == dataset) & (res.loss == loss) & (res.model == "all models")
                            & (res.method == m) & (res.reference == ref)]
                    if len(r) and r.iloc[0].verdict:
                        marks += f"{tag}{r.iloc[0].verdict}"
                cells.append(cell + (f" <sup>{marks}</sup>" if marks else ""))
            lines.append(f"| {loss} | " + " | ".join(cells) + " |")
        lines.append("")
    return lines


def to_markdown(res: pd.DataFrame, level: float, raw: pd.DataFrame | None = None) -> str:
    lines = [
        "# Significance of the reconcilers against the baselines",
        "",
        f"Cells: relative difference of the test objective (method / reference - 1; negative = better), "
        f"Holm-adjusted p-value in brackets; `+` / `-` = significantly better / worse at {level:g}. "
        f"Holm families per dataset: the pooled rows (\"all models\" without the control models, primary), "
        f"the control models against the base forecasts (control) and the per-model rows (secondary).",
        "",
    ]
    if raw is not None:
        lines += overview(raw, res)
    for dataset, dd in res.groupby("dataset"):
        lines += [f"## {dataset}", "", f"Test: {dd.test.iloc[0]}; n = {int(dd.n.min())}-{int(dd.n.max())}.", ""]
        for ref, dr in dd.groupby("reference"):
            lines += [f"### vs {LABELS.get(ref, ref)}", ""]
            methods = [m for m in DEFAULT_METHODS if m in set(dr.method)] + sorted(set(dr.method) - set(DEFAULT_METHODS))
            lines.append("| loss | model | " + " | ".join(LABELS.get(m, m) for m in methods) + " |")
            lines.append("|---|---|" + "---|" * len(methods))
            for (loss, model), g in dr.groupby(["loss", "model"], sort=True):
                cells = []
                for m in methods:
                    r = g[g.method == m]
                    if r.empty:
                        cells.append("")
                        continue
                    r = r.iloc[0]
                    cells.append(f"{100 * r.effect:+.1f}% ({r.p_holm:.3f}){' ' + r.verdict if r.verdict else ''}")
                lines.append(f"| {loss} | {model} | " + " | ".join(cells) + " |")
            lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_dirs", nargs="+", type=Path)
    ap.add_argument("--refs", default="mint,qopt")
    ap.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    ap.add_argument("--level", type=float, default=0.05)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    files = [f for d in a.results_dirs for f in sorted(d.glob("raw_results_*.csv"))]
    if not files:
        raise SystemExit("no raw_results_*.csv found")
    raw = pd.concat([pd.read_csv(f, dtype={"series": str}) for f in files], ignore_index=True)
    res = analyze(raw, a.methods.split(","), a.refs.split(","), a.level)
    out = a.out or a.results_dirs[0]
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "significance.csv", index=False)
    (out / "significance.md").write_text(to_markdown(res, a.level, raw), encoding="utf-8")
    print(f"{len(res)} comparisons from {len(files)} files -> {out / 'significance.md'}")


if __name__ == "__main__":
    main()
