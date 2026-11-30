#!/usr/bin/env bash
# Reproduce every result in the README (about 1.5 hours on a 2-core laptop CPU).
set -euo pipefail
export OMP_NUM_THREADS=1   # avoids thread oversubscription; much faster on small CPUs
python scripts/download_data.py
python -m pytest -q
python notebooks/01_eda.py            > results/eda_output.txt
python experiments/exp0_feature_design.py
python experiments/exp1_simulator_shortcut.py
python experiments/exp2_cmapss_benchmark.py
python experiments/exp3_new_operating_regime.py
python experiments/exp4_maintenance_decisions.py
