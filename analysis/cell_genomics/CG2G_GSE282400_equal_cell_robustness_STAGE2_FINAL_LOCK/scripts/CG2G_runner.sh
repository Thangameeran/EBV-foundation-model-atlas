#!/usr/bin/env bash
set -euo pipefail

ROOT="/mnt/EBV_Data_2TB/EBV_virtualcell"
OUT="$ROOT/cell_genomics_enhancement/CG2G_GSE282400_equal_cell_robustness_STAGE2_FINAL_LOCK"

PY="$ROOT/foundation_model_v2/.venv_geneformer_py311/bin/python"

echo "========================================================================"
echo "CG2G — STAGE-2 FINAL ROBUSTNESS + LOCK"
echo "========================================================================"

"$PY" \
    "$OUT/scripts/CG2G_equal_cell_robustness.py"

echo
echo "========================================================================"
echo "CG2G_RUNNER_PASS"
echo "========================================================================"
