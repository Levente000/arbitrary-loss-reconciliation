"""Runs the experiments of the paper and their significance tests.

usage: python scripts/run_paper_experiments.py [--datasets tourism,favorita,m5,m4]

Every method (base forecasts, bottom-up, top-down, MinT, QOpt, ALR, UALR and their anchored
variants) is run with the settings in run_experiment.py (DATASET_CONFIGS); this script only chooses
the datasets. Results go to experiment_results/<run id>/ and logs to experiment_logs/, followed by
analyze_results.py on that folder (significance.md/.csv).

Every evaluation origin of every dataset (and of every sampled M4 series) is scored. Every reconciler
is refitted every RECONCILE_EVERY (= 5) origins after the warm-up (run_experiment.py); the origins in
between are reconciled with the latest fit, which has not seen them.
"""
from __future__ import annotations

import argparse
import copy
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_experiment as rx  # noqa: E402

# command-line name -> dataset of run_experiment.DATASET_CONFIGS, where the settings are
DATASETS = {
    "tourism": "tourism_cross",
    "favorita": "favorita_cross",
    "m5": "m5_cross",
    "m4": "m4_temporal",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", default="tourism,favorita,m5,m4")
    a = ap.parse_args()

    rx.DATASET_CONFIGS = {DATASETS[key]: copy.copy(rx.DATASET_CONFIGS[DATASETS[key]]) for key in a.datasets.split(",")}
    out = rx.main()
    if out is not None and out.exists():
        subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "analyze_results.py"), str(out)], check=False)


if __name__ == "__main__":
    main()
