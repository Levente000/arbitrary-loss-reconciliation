"""Recomputes every number that the text of the paper quotes outside its tables and figures.

usage: python scripts/paper_numbers.py [RESULTS_DIR ...] [--no-refits] [--out outputs/paper_numbers.md]

Run from the repository root, after paper_data.py (the figure arrays in outputs/figure_data). With no
RESULTS_DIR, the newest run of every dataset is used (paper_tables.find_runs). The numbers come from
  - the raw results of the experiments (ratios to MinT, early-stopping and alpha statistics, QOpt levels,
    the concentration of the losses on few origins, the M4 series that dominate the log-LINEX mean),
  - the cached base forecasts (bias and incoherence of the base forecasts, coverage of MinT, the drop of
    level on M4 and the MinT forecasts at that origin, the share of the warm-up errors in the regions of
    the losses, the node scales, the datasets, the identified directions, the shrinkage intensities, the
    smearing correction),
  - a simulation (the size of the Diebold-Mariano test),
  - and, unless --no-refits is given, refits with the reconcilers of reconlab and run_experiment's own task
    function (the squared-error check of Section 5.5 and the early-stopping example, the Tourism refits of
    Section 7.1, which are also checked against the raw results, and the selected starts of the Tourism
    and Favorita refits).
The output is a markdown file that lists every number with the section that quotes it, so that the text
can be checked against it after the experiments are rerun.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_results as ar  # noqa: E402
import paper_tables as pt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs" / "figure_data"
PROPOSED = pt.PROPOSED
NAMES = {**pt.HEAD, "base": "Base"}


class Report:
    def __init__(self):
        self.lines = []

    def section(self, title, where):
        self.lines += ["", f"## {title}", "", f"Quoted in: {where}", ""]

    def add(self, text):
        self.lines.append(f"- {text}")

    def table(self, df, floatfmt=".3f"):
        def cell(x):
            return format(x, floatfmt) if isinstance(x, (float, np.floating)) and np.isfinite(x) else str(x)
        index = [" / ".join(map(str, i)) if isinstance(i, tuple) else str(i) for i in df.index]
        self.lines += ["", "| | " + " | ".join(map(str, df.columns)) + " |", "|---|" + "---|" * len(df.columns)]
        self.lines += [f"| {i} | " + " | ".join(cell(x) for x in row) + " |" for i, row in zip(index, df.astype(object).to_numpy())]
        self.lines.append("")


def pct(x):
    return f"{100 * x:.1f}%"


# ------------------------------------------------------------------------------------------------
# From the raw results
# ------------------------------------------------------------------------------------------------

def ratios_to_mint(rep, raw, controls):
    rel = pt.pooled(pt.per_model(raw), controls).unstack("method")
    med = pt.pooled(pt.per_model(raw[raw.dataset == "m4_temporal"], "median"), controls).unstack("method")
    rel.loc[("m4_temporal", "log_linex")] = med.loc[("m4_temporal", "log_linex")]
    r = rel.div(rel["mint"], axis=0)
    cols = ["unconstrained_arbitrary_loss_anchor_mint", "qopt", "unconstrained_arbitrary_loss",
            "arbitrary_loss_anchor_mint", "arbitrary_loss"]
    rep.section("Ratio of the relative loss to that of MinT (20 combinations)", "Section 6.6, 7.5, 8.1")
    rep.add("M4 under log-LINEX uses the median over the series")
    summ = pd.DataFrame({"geometric mean": np.exp(np.log(r[cols]).mean()), "largest": r[cols].max()})
    summ.index = [NAMES[c] for c in summ.index]
    rep.table(summ)
    alr = r["arbitrary_loss"]
    rep.add(f"ALR within 1% of MinT in {int(((alr - 1).abs() < 0.01).sum())} of {len(alr)} combinations")
    a = rel["unconstrained_arbitrary_loss_anchor_mint"] / rel["unconstrained_arbitrary_loss"]
    rep.add(f"UALR anchored below UALR in {int((a < 1).sum())} of {len(a)} combinations, geometric mean ratio "
            f"{np.exp(np.log(a).mean()):.3f}")
    b = rel["arbitrary_loss_anchor_mint"] / rel["arbitrary_loss"]
    rep.add(f"ALR anchored below ALR in {int((b < 1).sum())} of {len(b)} combinations")
    rep.lines.append("")
    rep.add("ratio to MinT per combination")
    show = r[cols].copy()
    show.columns = [NAMES[c] for c in cols]
    rep.table(show)


def early_stopping(rep, raw, controls):
    a = raw[raw.method.isin(PROPOSED)]
    a = a[[m not in controls.get(d, set()) for d, m in zip(a.dataset, a.model)]]
    # iteration 0 is the start of the selected run, which is MinT unless a random start was selected
    rep.section("Share of evaluated origins whose fit kept iteration 0 (the start of the selected run)",
                "Sections 6.7, 6.9")
    t = a.groupby(["dataset", "method", "loss"]).nit.apply(lambda x: (x == 0).mean()).unstack("loss")
    t.index = [f"{d} {NAMES[m]}" for d, m in t.index]
    rep.table(t, ".2f")
    rep.section("Median number of kept iterations", "Section 7.1 (UALR under log-LINEX on Tourism)")
    t = a.groupby(["dataset", "method", "loss"]).nit.median().unstack("loss")
    t.index = [f"{d} {NAMES[m]}" for d, m in t.index]
    rep.table(t, ".1f")


def selections(rep, raw):
    q = raw[raw.method == "qopt"].groupby(["dataset", "loss", "model"]).qopt_level.first().unstack("model")
    rep.section("QOpt level selected for every loss (all base models)", "Sections 6.7, 6.8, 6.9")
    rep.table(q, ".3f")
    al = raw[raw.method.isin(["arbitrary_loss_anchor_mint", "unconstrained_arbitrary_loss_anchor_mint"])
             & (raw.series == "all")]
    t = al.groupby(["dataset", "model", "method", "loss"]).alpha.first().unstack("loss")
    inside = t.xs("AutoETS", level="model").loc["tourism_cross"]
    t.index = [f"{d} {m} {NAMES[x]}" for d, m, x in t.index]
    rep.section("Selected weights alpha (cross-sectional datasets)", "Sections 5.9, 7.1")
    rep.table(t, ".3f")
    rep.add(f"Tourism, AutoETS (Figure fig_alpha): alpha strictly between 0 and 1 in "
            f"{int(((inside > 0) & (inside < 1)).sum().sum())} of {inside.size} cases")


def concentration(rep, raw):
    rep.section("Share of the loss carried by the origins with the largest loss", "Sections 6.8, 6.10")
    for d in ["tourism_cross", "m5_cross"]:
        for model in ["AutoARIMA", "AutoETS", "SeasonalNaive"]:
            for m in ["mint", "base"]:
                x = np.sort(raw[(raw.dataset == d) & (raw.loss == "log_linex") & (raw.model == model)
                                & (raw.method == m)].test_loss.to_numpy())[::-1]
                if x.size:
                    rep.add(f"{d} {model} {NAMES[m]} log-LINEX: top 3 origins {pct(x[:3].sum() / x.sum())}, "
                            f"top tenth {pct(x[:max(1, x.size // 10)].sum() / x.sum())} of {x.size} origins")


def m4_dominant(rep, raw):
    m4 = raw[(raw.dataset == "m4_temporal") & (raw.loss == "log_linex")]
    per = m4.groupby(["model", "method", "series"])[["test_loss", "base_loss"]].mean()
    rel = (per.test_loss / per.base_loss).xs("mint", level="method")
    top = rel.sort_values(ascending=False).head(6)
    rep.section("M4 series with the largest relative log-LINEX loss of MinT", "Section 6.8")
    for (model, sid), v in top.items():
        rep.add(f"{sid} ({model}): {v:.1f}")
    return top


# ------------------------------------------------------------------------------------------------
# From the cached base forecasts
# ------------------------------------------------------------------------------------------------

def cross_hierarchy(z):
    ids, lv = list(z["unique_ids"]), list(z["node_level"])
    level_ids = {str(L): [u for u, l in zip(ids, lv) if l == L] for L in z["level_names"]}
    return {"S": z["S"], "unique_ids": ids, "bottom_ids": level_ids["bottom"], "level_ids": level_ids,
            "temporal": False}, np.array(lv)


def base_forecasts(rep):
    import run_experiment as rx
    rep.section("Bias and incoherence of the base forecasts", "Sections 6.7, 7.2")
    for key in ["tourism", "favorita", "m5"]:
        z = np.load(DATA / f"{key}.npz", allow_pickle=True)
        S, lv, w = z["S"], np.array(z["node_level"]), int(z["warmup"])
        m, agg = S.shape[1], np.array(z["node_level"]) != "bottom"
        pooled = []
        for model in ["AutoARIMA", "AutoETS"]:
            yh, yt = z[f"y_hat_{model}"], z["y_true"]
            r = (yh[:, agg] - (yh[:, -m:] @ S.T)[:, agg]) / yh[:, agg]
            line = (f"{key} {model}: (aggregate - sum of its bottom-level forecasts) / aggregate, median {pct(np.median(r))}, "
                    f"median absolute value {pct(np.median(np.abs(r)))}, 90% quantile of the absolute value "
                    f"{pct(np.quantile(np.abs(r), 0.9))}, positive in {pct((r > 0).mean())}")
            if key == "tourism":
                ev = np.median((yt[w:, 0] - yh[w:, 0]) / yt[w:, 0])
                wu = np.median((yt[:w, 0] - yh[:w, 0]) / yt[:w, 0])
                line += f"; median relative error of the total, evaluation {pct(ev)}, warm-up {pct(wu)}"
            rep.add(line)
            pooled.append(r.ravel())
        r = np.concatenate(pooled)
        rep.add(f"{key} AutoARIMA and AutoETS pooled: median absolute value {pct(np.median(np.abs(r)))}, "
                f"positive in {pct((r > 0).mean())}")

    z = np.load(DATA / "tourism.npz", allow_pickle=True)
    hier, lv = cross_hierarchy(z)
    w, yt = int(z["warmup"]), z["y_true"]
    rep.section("Coverage of MinT on the alpha-validation rows (Tourism)", "Section 7.1")
    for model in ["AutoARIMA", "AutoETS"]:
        yh = z[f"y_hat_{model}"]
        v = w // 4
        G = rx.extract_g_matrix(rx.fit_mint(hier, yh[:w - v], yt[:w - v]), hier["S"])
        P, Y = yh[w - v:w] @ G.T @ hier["S"].T, yt[w - v:w]
        cov = [float((Y[:, lv == L] <= P[:, lv == L]).mean()) for L in ["total", "state", "bottom"]]
        rep.add(f"{model}: total {cov[0]:.3f}, states {cov[1]:.3f}, zones {cov[2]:.3f}")


def m4_level_shift(rep, top):
    import run_experiment as rx
    from reconlab.losses import make_log_linex_loss
    z = np.load(DATA / "m4.npz", allow_pickle=True)
    S = z["S"]
    ids = [f"n{i}" for i in range(S.shape[0])]
    hier = {"S": S, "unique_ids": ids, "bottom_ids": ids[3:],
            "level_ids": {"fortnight": ids[:1], "week": ids[1:3], "day": ids[3:]}, "temporal": False}
    rep.section("M4 series with an abrupt drop of level", "Section 6.8")
    seen = []
    for (model, sid) in top.index:
        if sid in seen or model != "SeasonalNaive":
            continue
        seen.append(sid)
        yt, yh, w = z[f"{sid}__y_true"], z[f"{sid}__y_hat_SeasonalNaive"], int(z[f"{sid}__warmup"])
        days = yt[:, 3:]
        ratio = days[:, :-1] / days[:, 1:]
        k = np.unravel_index(np.argmax(np.where(np.arange(len(yt))[:, None] >= w, ratio, 0)), ratio.shape)
        drop = ratio[k]
        t = k[0] + 1  # the origin after the block with the drop
        fit = w + (t - w) // rx.RECONCILE_EVERY * rx.RECONCILE_EVERY
        G = rx.extract_g_matrix(rx.fit_mint(hier, yh[:fit], yt[:fit]), S)
        p = S @ G @ yh[t]
        scale = rx.relative_error_scale(yt[:w], yh[:w])
        loss = make_log_linex_loss(a=rx.LOG_LINEX_A, scale=scale)
        lr = float(loss(yt[t][None], p[None]) / loss(yt[t][None], yh[t][None]))
        per_day = min(yh[t][3:].min(), yh[t][1] / 7, yh[t][2] / 7, yh[t][0] / 14)
        rep.add(f"{sid}: daily level drops by a factor of {drop:.1f} within a block; at the next origin MinT "
                f"gives {int((p[3:] < 0).sum())} negative daily forecasts of 14, all below every base forecast "
                f"per day: {bool((p[3:] < per_day).all())}; MinT loss / base loss at this origin {lr:.2e}")
        if len(seen) == 2:
            break


CROSS = [("tourism", "Tourism"), ("favorita", "Favorita"), ("m5", "M5")]
BASE_MODELS = ["SeasonalNaive", "AutoARIMA", "AutoETS"]


def m4_series(z):
    """(series id, actual values, warm-up count) of every sampled M4 series in m4.npz."""
    return [(s, z[f"{s}__y_true"], int(z[f"{s}__warmup"])) for s in z["series_ids"]]


def nonconvex_extrema():
    """Concave interval, first local maximum and the next local minimum of the non-convex loss in rho > 0."""
    import inspect
    from scipy.optimize import brentq
    from reconlab.losses import make_nonconvex_relative_loss
    p = inspect.signature(make_nonconvex_relative_loss).parameters
    b, g, w = (float(p[k].default) for k in ("beta", "gamma", "omega"))
    d1 = lambda r: 2 * b * r + g * w * np.sin(w * r)  # noqa: E731
    d2 = lambda r: 2 * b + g * w ** 2 * np.cos(w * r)  # noqa: E731
    c = np.arccos(-2 * b / (g * w ** 2))
    concave = (c / w, (2 * np.pi - c) / w)
    grid = np.linspace(1e-6, 10.0, 200001)
    roots = [brentq(d1, lo, hi) for lo, hi in zip(grid[:-1], grid[1:]) if d1(lo) * d1(hi) < 0]
    first_max = next(r for r in roots if d2(r) < 0)
    next_min = next(r for r in roots if r > first_max and d2(r) > 0)
    return concave, first_max, next_min


def loss_regions(rep):
    import run_experiment as rx
    concave, first_max, next_min = nonconvex_extrema()
    rep.section("Non-convex loss: concave region and extrema", "Section 3.5")
    rep.add(f"concave for {concave[0]:.3f} < |rho| < {concave[1]:.3f}, first local maximum at |rho| = {first_max:.3f}, "
            f"next local minimum at |rho| = {next_min:.3f}, no further critical point")

    rep.section("Share of the warm-up errors of the base forecasts in the regions of the relative losses",
                "Sections 3.1, 3.5, 3.6")
    rep.add("rho = r / s_j and v = u / s_j over the warm-up origins (for M4 pooled over the series)")

    def shares(yt, yh, s):
        r = (yt - yh) / np.abs(yt) / s
        v = np.log(np.maximum(yt, 1e-8) / np.maximum(yh, 1e-8)) / s
        return np.stack([np.abs(r) <= 1, np.abs(r) > concave[0], np.abs(r) > first_max, v > 1, v < -1]).reshape(5, -1)

    rows = []
    for key, name in CROSS:
        z = np.load(DATA / f"{key}.npz", allow_pickle=True)
        w, yt = int(z["warmup"]), z["y_true"]
        s = rx.relative_error_scale(yt[:w], z["y_hat_SeasonalNaive"][:w])
        for model in BASE_MODELS:
            rows.append([name, model] + list(shares(yt[:w], z[f"y_hat_{model}"][:w], s).mean(axis=1)))
    z = np.load(DATA / "m4.npz", allow_pickle=True)
    for model in BASE_MODELS:
        parts = []
        for sid, yt, w in m4_series(z):
            s = rx.relative_error_scale(yt[:w], z[f"{sid}__y_hat_SeasonalNaive"][:w])
            parts.append(shares(yt[:w], z[f"{sid}__y_hat_{model}"][:w], s))
        rows.append(["M4", model] + list(np.concatenate(parts, axis=1).mean(axis=1)))
    cols = ["|rho| <= 1", "|rho| beyond concave start", "|rho| beyond first maximum", "v > 1 (under)", "v < -1 (over)"]
    t = pd.DataFrame(rows, columns=["dataset", "model"] + cols).set_index(["dataset", "model"])
    rep.table(t)
    sides = t[["v > 1 (under)", "v < -1 (over)"]].to_numpy()
    rep.add("ranges over datasets and models: " + ", ".join(f"{c} {pct(t[c].min())} to {pct(t[c].max())}"
                                                           for c in cols[:3])
            + f", beyond one unit on each side {pct(sides.min())} to {pct(sides.max())}")


def node_scales(rep):
    import run_experiment as rx
    rep.section("Node scales s_j (median absolute relative error of the seasonal naive warm-up forecasts)",
                "Sections 3.1")
    smallest = []
    for key, name in CROSS:
        z = np.load(DATA / f"{key}.npz", allow_pickle=True)
        w, yt, lv = int(z["warmup"]), z["y_true"], np.array(z["node_level"])
        s = rx.relative_error_scale(yt[:w], z["y_hat_SeasonalNaive"][:w])
        smallest.append((float(s.min()), name))
        rep.add(f"{name}: median s_j by level " + ", ".join(f"{L} {pct(np.median(s[lv == L]))}" for L in z["level_names"]))
    z = np.load(DATA / "m4.npz", allow_pickle=True)
    med = []
    for sid, yt, w in m4_series(z):
        s = rx.relative_error_scale(yt[:w], z[f"{sid}__y_hat_SeasonalNaive"][:w])
        med.append(np.median(s))
        smallest.append((float(s.min()), f"M4 {sid}"))
    rep.add(f"M4: median over the series of the median s_j {pct(np.median(med))}")
    v, where = min(smallest)
    rep.add(f"smallest s_j of all nodes: {v:.4f} ({where}); floor {rx.LOSS_SCALE_FLOOR:g}")


def datasets(rep):
    import run_experiment as rx
    rep.section("Datasets: origins, exclusions, smallest actual values, the M4 sample", "Section 6.1, Table 4")
    for key, name in CROSS:
        z = np.load(DATA / f"{key}.npz", allow_pickle=True)
        n_all, w, yt = int(z["n_origins_all"]), int(z["warmup"]), z["y_true"]
        w_all = rx.resolve_warmup_origins(np.arange(n_all))
        rep.add(f"{name}: {n_all} origins, warm-up {w_all} before the exclusion; excluded {w_all - w} warm-up and "
                f"{n_all - w_all - (len(yt) - w)} evaluation origins; kept {w} warm-up and {len(yt) - w} evaluation; "
                f"smallest actual value over all origins {yt.min():.4g}, over the evaluation origins {yt[w:].min():.4g}")
    z = np.load(DATA / "m4.npz", allow_pickle=True)
    ser = m4_series(z)
    dom = pd.Series(z["domains"]).value_counts()
    lengths = [len(z[f"{s}__series"]) for s, _, _ in ser]
    rep.add(f"M4: {int(z['n_series_total'])} series, {int(z['n_eligible'])} with enough warm-up origins, {len(ser)} "
            f"sampled ({', '.join(f'{n} {d}' for d, n in dom.items())}); lengths {min(lengths)} to {max(lengths)} days; "
            f"median {np.median([w for _, _, w in ser]):.0f} warm-up and "
            f"{np.median([len(y) - w for _, y, w in ser]):.0f} evaluation origins; smallest actual value over all "
            f"origins {min(y.min() for _, y, _ in ser):.4g}, over the evaluation origins "
            f"{min(y[w:].min() for _, y, w in ser):.4g}")


def directions_and_shrinkage(rep):
    from scipy.linalg import null_space
    import run_experiment as rx
    from reconlab.reconciliation.arbitrary_loss import input_coordinates, shrinkage_intensity
    rtol = rx.RECONCILER_SETTINGS["input_rtol"]

    def kept(yh, Q):
        return input_coordinates(yh, Q, rtol).shape[1]

    rep.section("Identified input directions at the first evaluation origin", "Section 5.2, Table 2, Figure fig_spectra")
    for key, name in CROSS:
        z = np.load(DATA / f"{key}.npz", allow_pickle=True)
        S, w = z["S"], int(z["warmup"])
        n, m = S.shape
        N = null_space(S.T)
        line = []
        for model in BASE_MODELS:
            yh = z[f"y_hat_{model}"][:w]
            ku = kept(yh, np.eye(n))
            line.append(f"{model} UALR {ku} of {n} (mk = {m * ku}), ALR {kept(yh, N)} of {n - m}")
        rep.add(f"{name}: " + "; ".join(line))
        yh = z["y_hat_SeasonalNaive"]
        agg = np.array(z["node_level"]) != "bottom"
        inc = np.abs(yh - yh[:, -m:] @ S.T)[:, agg] / np.abs(yh[:, agg])
        rep.add(f"{name}: largest incoherence of the seasonal naive forecasts relative to the aggregate's forecast "
                f"{inc.max():.1e}")
    z = np.load(DATA / "m4.npz", allow_pickle=True)
    S = z["S"]
    n, m = S.shape
    N = null_space(S.T)
    ku = [kept(z[f"{s}__y_hat_AutoETS"][:w], np.eye(n)) for s, _, w in m4_series(z)]
    ka = [kept(z[f"{s}__y_hat_AutoETS"][:w], N) for s, _, w in m4_series(z)]
    rep.add(f"M4 (AutoETS): UALR median {np.median(ku):.0f} of {n} (mk = {m * np.median(ku):.0f}), "
            + ", ".join(f"{k} directions in {c} series" for k, c in zip(*np.unique(ku, return_counts=True)))
            + f"; ALR keeps all {n - m} directions in {int(np.sum(np.array(ka) == n - m))} of {len(ka)} series")

    rep.section("Shrinkage intensity of the base forecast errors at the first evaluation origin",
                "Section 5.4, Figure fig_shrinkage a")
    lam = {}
    for key, name in CROSS:
        z = np.load(DATA / f"{key}.npz", allow_pickle=True)
        w = int(z["warmup"])
        for model in BASE_MODELS:
            lam[(name, model)] = shrinkage_intensity(z[f"y_hat_{model}"][:w] - z["y_true"][:w])
    z = np.load(DATA / "m4.npz", allow_pickle=True)
    for model in BASE_MODELS:
        v = [shrinkage_intensity(z[f"{s}__y_hat_{model}"][:w] - y[:w]) for s, y, w in m4_series(z)]
        lo, mid, hi = np.quantile(v, [0.1, 0.5, 0.9])
        lam[("M4 (median)", model)] = mid
        rep.add(f"M4 {model}: lambda 10% / 50% / 90% quantiles {lo:.3f} / {mid:.3f} / {hi:.3f}")
    rep.add(", ".join(f"{d} {mo} {v:.3f}" for (d, mo), v in lam.items() if not d.startswith("M4")))
    v = np.array(list(lam.values()))
    rep.add(f"range {v.min():.3f} to {v.max():.3f}; noise standard deviation sqrt(lambda / (1 - lambda)) times the "
            f"root mean squared error, {np.sqrt(v.min() / (1 - v.min())):.2f} to {np.sqrt(v.max() / (1 - v.max())):.2f}")


def smearing(rep):
    rep.section("Smearing correction of the back-transformed forecasts (log(1 + y) models)", "Section 6.2")
    rep.add("factor of every node from the errors of all earlier warm-up origins, mean of (1 + y) / (1 + y_hat) "
            "(Duan's smearing estimator on the log(1 + y) scale), applied to the forecasts of every warm-up origin after "
            "the first; ratio of the squared error with and without the correction")
    for key, name in CROSS:
        z = np.load(DATA / f"{key}.npz", allow_pickle=True)
        w, yt = int(z["warmup"]), z["y_true"][:int(z["warmup"])]
        out = []
        for model in ["AutoARIMA", "AutoETS"]:
            yh = z[f"y_hat_{model}"][:w]
            factor = np.cumsum((1 + yt) / (1 + yh), axis=0)[:-1] / np.arange(1, w)[:, None]
            corrected = (1 + yh[1:]) * factor - 1
            out.append(f"{model} {np.mean((yt[1:] - corrected) ** 2) / np.mean((yt[1:] - yh[1:]) ** 2):.3f}")
        rep.add(f"{name}: " + ", ".join(out))


def dm_size(rep, reps=100_000, seed=0):
    rep.section("Size of the Diebold-Mariano test (EWC long-run variance, Student t)", "Section 6.5")
    rep.add(f"{reps} replications under the null, rejection rate at the 5% level, for the numbers of evaluation origins "
            "of the cross-sectional datasets")
    rng = np.random.default_rng(seed)
    burn = 50
    for T in [40, 62, 319]:
        out = []
        for phi in [0.0, 0.5]:
            e = rng.standard_normal((reps, T + burn))
            x = np.empty_like(e)
            x[:, 0] = e[:, 0] / np.sqrt(1 - phi ** 2)
            for k in range(1, T + burn):
                x[:, k] = phi * x[:, k - 1] + e[:, k]
            p = np.array([ar.dm_test(row) for row in x[:, burn:]])
            out.append(f"{'independent' if phi == 0 else f'AR(1) with coefficient {phi:g}'} {pct((p < 0.05).mean())}")
        rep.add(f"T_e = {T}: " + ", ".join(out))


# ------------------------------------------------------------------------------------------------
# Refits
# ------------------------------------------------------------------------------------------------

def tourism_refits(rep, raw):
    import paper_figures as pf
    import run_experiment as rx
    S, lv, yt, evals, fits = pf.tourism_rolling_fits(DATA)
    levels = [("total", "total"), ("state", "states"), ("bottom", "zones")]
    Y = np.array([yt[t] for t in evals])
    rep.section("Tourism refits: coverage by level (AutoARIMA and AutoETS pooled)", "Sections 6.7, 7.1, 7.2")
    rows = []
    for loss in ["mse", "pinball_0.667", "step_relative", "nonconvex_relative", "log_linex"]:
        for method in ["base", "mint"] + pf.BIAS_METHODS:
            P = []
            for f in fits.values():
                if method == "base":
                    P.append(np.array([f["y_hat"][t] for t in evals]))
                elif method == "mint":
                    P.append(np.array([f["mint"][t] for t in evals]))
                else:
                    P.append(np.array([f["fits"][(loss, method)]["pred"][t] for t in evals]))
            P, Yy = np.vstack(P), np.vstack([Y for _ in fits])
            rows.append([loss, NAMES[method]] + [float((Yy[:, lv == L] <= P[:, lv == L]).mean()) for L, _ in levels])
    rep.table(pd.DataFrame(rows, columns=["loss", "method"] + [n for _, n in levels]).set_index(["loss", "method"]))

    rep.section("Tourism refits: median log ratio of the forecasts to those of MinT (%)", "Sections 6.9, 7.1, Figure fig_bias c")
    shifts = pf.bias_shifts(S, lv, fits)
    rep.table(pd.DataFrame([[pf.loss_name(loss), name, *shifts[(loss, L)]] for loss in pf.LOSSES for L, name in pf.BIAS_LEVELS],
                           columns=["loss", "level", "UALR", "projection K^-1 G"]).set_index(["loss", "level"]), ".2f")

    rep.section("Tourism refits: bottom-level map K = G S of UALR", "Section 7.1")
    for loss in ["mse", "pinball_0.667", "nonconvex_relative", "log_linex"]:
        diag, invertible = [], True
        for f in fits.values():
            for _, G in f["fits"][(loss, "unconstrained_arbitrary_loss")]["G"]:
                K = G @ S
                diag.append(np.diag(K).mean())
                invertible &= bool(np.linalg.matrix_rank(K) == K.shape[0])
        rep.add(f"{loss}: mean diagonal entry {np.mean(diag):.3f}, every K invertible: {invertible}")

    rep.section("Tourism refits: reproduction of the main run", "Section 7.1")
    loss_fns = {lc["name"]: lc["objective_fn"] for lc in rx.make_loss_configs(pf.tourism_scale(DATA))}
    r = raw[(raw.dataset == "tourism_cross") & raw.method.isin(pf.BIAS_METHODS)].copy()
    r["row"] = r.groupby(["model", "loss", "method"]).origin.rank(method="dense").astype(int) - 1 + evals[0]
    for (loss, method), g in r[r.model.isin(list(fits))].groupby(["loss", "method"]):
        rep_loss, run_loss, base = [], [], []
        diff = 0.0
        for model, gm in g.groupby("model"):
            f = fits[model]
            for _, row in gm.iterrows():
                t = int(row.row)
                x = float(loss_fns[loss](yt[t][None], f["fits"][(loss, method)]["pred"][t][None]))
                diff = max(diff, abs(x / row.test_loss - 1))
            rep_loss.append(np.mean([float(loss_fns[loss](yt[t][None], f["fits"][(loss, method)]["pred"][t][None]))
                                     for t in evals]))
            run_loss.append(gm.test_loss.mean())
            base.append(gm.base_loss.mean())
        rel_diff = max(abs(a / b - c / b) for a, c, b in zip(rep_loss, run_loss, base))
        rep.add(f"{loss} {NAMES[method]}: largest relative difference per origin {diff:.1e}, "
                f"largest difference of the relative loss per model {rel_diff:.3f}")


def method_illustrations(rep):
    import paper_figures as pf
    from reconlab.reconciliation.unconstrained_arbitrary_loss import UnconstrainedArbitraryLossReconciler
    rep.section("Validation on the squared error (ALR, Tourism, AutoETS, without early stopping, MinT start only)",
                "Section 5.5, Figure fig_shrinkage b")
    _, _, dist = pf.shrinkage_check(DATA)
    for (shrink, J), d in dist.items():
        rep.add(f"{'with' if shrink else 'without'} shrinkage noise, J = {J}: relative Frobenius distance to the "
                f"closed-form MinT matrix {'with' if shrink else 'without'} shrinkage {d:.1e} ({pct(d)})")

    rep.section("Early stopping of UALR (Tourism, AutoETS, first evaluation origin)", "Section 5.8, Figure fig_early_stopping")
    rx, hier, yh, yt = pf.tourism_setup(DATA)
    for key in ["mse", "log_linex"]:
        _, _, chosen, res = pf.early_stopping_traces(rx, hier, yh, yt, UnconstrainedArbitraryLossReconciler, key,
                                                    pf.tourism_scale(DATA))
        rep.add(f"{key}: selected start {chosen} (0 = MinT), kept iteration {res.best_iteration}")


def random_starts(rep):
    from joblib import Parallel, delayed
    import run_experiment as rx
    rep.section("Selected start in the refits of Tourism and Favorita", "Section 6.9")
    rows = []
    for key, name in [("tourism", "tourism_cross"), ("favorita", "favorita_cross")]:
        z = np.load(DATA / f"{key}.npz", allow_pickle=True)
        hier, _ = cross_hierarchy(z)
        S, w, yt = hier["S"], int(z["warmup"]), z["y_true"]
        loss_configs = rx.make_loss_configs(rx.relative_error_scale(yt[:w], z["y_hat_SeasonalNaive"][:w]))
        tasks, keys = [], []
        for model in ["AutoARIMA", "AutoETS"]:
            yh = z[f"y_hat_{model}"]
            alphas = rx.select_alphas(hier, yh[:w], yt[:w], loss_configs)
            for i in range(w, len(yt), rx.RECONCILE_EVERY):
                g = rx.extract_g_matrix(rx.fit_mint(hier, yh[:i], yt[:i]), S)
                for lc in loss_configs:
                    for method in rx.ARBITRARY_METHODS:
                        anchored = method in rx.ANCHORED_METHOD_CLASSES
                        a = alphas.get((lc["name"], method), 1.0) if anchored else 1.0
                        if a == 0.0:
                            continue  # MinT is returned without a fit
                        tasks.append({"S": S, "objective_fn": lc["objective_fn"],
                                      "reconciler_kwargs": rx.reconciler_kwargs(lc["separable"]), "alpha": a,
                                      "G_anchor": g, "y_hat_train": yh[:i], "y_true_train": yt[:i], "test_hats": [],
                                      "loss_name": lc["name"], "method": method, "use_anchor": anchored})
                        keys.append((name, lc["name"], method))
        res = Parallel(n_jobs=-1, prefer="processes")(delayed(rx.fit_arbitrary_task)(t) for t in tasks)
        rows += [(*k, r["fit_result"].start_index > 0) for k, r in zip(keys, res)]
    df = pd.DataFrame(rows, columns=["dataset", "loss", "method", "random"])
    rep.add(f"random start selected in {int(df.random.sum())} of {len(df)} fits")
    for (d,), g in df.groupby(["dataset"]):
        rep.add(f"{d}: {int(g.random.sum())} of {len(g)}")
    for (loss,), g in df.groupby(["loss"]):
        rep.add(f"{loss}: {int(g.random.sum())} of {len(g)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_dirs", nargs="*", type=Path)
    ap.add_argument("--no-refits", action="store_true", help="skip the refits (Tourism refits, selected starts)")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "paper_numbers.md")
    a = ap.parse_args()

    run_dirs = a.results_dirs or pt.find_runs()
    raw = pd.concat([pt.read_run(d) for d in run_dirs], ignore_index=True)
    controls = ar.control_models(raw)
    rep = Report()
    rep.lines = ["# Numbers quoted in the text of the paper", "",
                 "Generated by `scripts/paper_numbers.py` from " + ", ".join(f"`{d}`" for d in run_dirs) + "."]
    ratios_to_mint(rep, raw, controls)
    early_stopping(rep, raw, controls)
    selections(rep, raw)
    concentration(rep, raw)
    top = m4_dominant(rep, raw)
    base_forecasts(rep)
    m4_level_shift(rep, top)
    loss_regions(rep)
    node_scales(rep)
    datasets(rep)
    directions_and_shrinkage(rep)
    smearing(rep)
    dm_size(rep)
    if not a.no_refits:
        method_illustrations(rep)
        tourism_refits(rep, raw)
        random_starts(rep)
    a.out.write_text("\n".join(rep.lines) + "\n", encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
