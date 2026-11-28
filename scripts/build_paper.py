"""Reproduces every result of the paper, in the right order.

usage: python scripts/build_paper.py [--experiments] [--steps analysis,data,figures,tables,numbers,runtime]
                                     [--datasets tourism,favorita,m5,m4] [--no-refits]

Run from anywhere; every step runs from the repository root. The steps are
  experiments  run_paper_experiments.py: all methods on all datasets (base forecasts are generated
               once and cached in experiment_cache/). Only with --experiments; the full run takes
               about 13 hours with 14 parallel workers, plus the base forecasts on a first run.
  analysis     analyze_results.py on the newest run of every dataset (significance.csv/.md).
  data         paper_data.py: the arrays of the figures (outputs/figure_data), from the cache.
  figures      paper_figures.py: every figure (outputs/figures/*.pdf), including the refits of the
               method illustrations.
  tables       paper_tables.py: the result tables (outputs/tables/*.tex), from the newest runs.
  numbers      paper_numbers.py: every number quoted in the text (outputs/paper_numbers.md).
  runtime      runtime.py: the computation time of every method (outputs/tables/tab_runtime.tex).
               Only when named in --steps; the times depend on the machine.
By default all steps except experiments run, so after a run of the experiments
`python scripts/build_paper.py` brings the tables, figures and numbers up to date.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
DEFAULT_STEPS = ["analysis", "data", "figures", "tables", "numbers"]


def run(cmd, cwd=ROOT):
    print("\n>>> " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=cwd, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiments", action="store_true", help="also run the experiments")
    ap.add_argument("--steps", default=",".join(DEFAULT_STEPS))
    ap.add_argument("--datasets", default="tourism,favorita,m5,m4", help="datasets of the experiments")
    ap.add_argument("--no-refits", action="store_true", help="paper_numbers.py without its refits")
    a = ap.parse_args()
    steps = [s for s in a.steps.split(",") if s]
    py = sys.executable

    if a.experiments:
        run([py, SCRIPTS / "run_paper_experiments.py", "--datasets", a.datasets])

    sys.path.insert(0, str(SCRIPTS))
    import paper_tables as pt  # noqa: E402

    if "analysis" in steps:
        run([py, SCRIPTS / "analyze_results.py", *pt.find_runs()])
    if "data" in steps:
        run([py, SCRIPTS / "paper_data.py"])
    if "figures" in steps:
        run([py, SCRIPTS / "paper_figures.py"])
    if "tables" in steps:
        run([py, SCRIPTS / "paper_tables.py"])
    if "numbers" in steps:
        run([py, SCRIPTS / "paper_numbers.py"] + (["--no-refits"] if a.no_refits else []))
    if "runtime" in steps:
        run([py, SCRIPTS / "runtime.py"])


if __name__ == "__main__":
    main()
