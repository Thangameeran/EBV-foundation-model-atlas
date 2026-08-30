#!/usr/bin/env bash
set -euo pipefail

ROOT="/mnt/EBV_Data_2TB/EBV_virtualcell"
OUT="$ROOT/cell_genomics_enhancement/CG5A_GSE282400_scGPT_stochastic_seed_sensitivity"
PY="$ROOT/foundation_model_v2/.venv_scgpt_runtime_py311/bin/python"

echo "========================================================================"
echo "CG5A — CLEAN FOUR-SEED FROZEN scGPT SENSITIVITY"
echo "========================================================================"

"$PY" \
    "$OUT/scripts/CG5A_four_seed_sensitivity.py"

echo
echo "========================================================================"
echo "CG5A_RUNNER_PASS"
echo "========================================================================"
