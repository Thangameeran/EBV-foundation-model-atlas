#!/usr/bin/env bash
set -euo pipefail

ROOT="/mnt/EBV_Data_2TB/EBV_virtualcell"
OUT="$ROOT/cell_genomics_enhancement/CG3C_GSE189141_ATAC_trajectory_robustness_STAGE3_FINAL_LOCK"

PY="$ROOT/foundation_model_v2/.venv_geneformer_py311/bin/python"

echo "========================================================================"
echo "CG3C — STAGE-3 FINAL ROBUSTNESS + LOCK"
echo "========================================================================"

"$PY" \
    "$OUT/scripts/CG3C_stage3_robustness.py"

echo
echo "========================================================================"
echo "CG3C_RUNNER_PASS"
echo "========================================================================"
