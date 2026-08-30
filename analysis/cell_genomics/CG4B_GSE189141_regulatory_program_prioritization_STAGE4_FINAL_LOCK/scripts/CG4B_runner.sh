#!/usr/bin/env bash
set -euo pipefail

ROOT="/mnt/EBV_Data_2TB/EBV_virtualcell"
OUT="$ROOT/cell_genomics_enhancement/CG4B_GSE189141_regulatory_program_prioritization_STAGE4_FINAL_LOCK"

PY="$ROOT/foundation_model_v2/.venv_geneformer_py311/bin/python"

echo "========================================================================"
echo "CG4B — STAGE-4 REGULATORY PROGRAM PRIORITIZATION"
echo "========================================================================"

"$PY" \
    "$OUT/scripts/CG4B_regulatory_program_prioritization.py"

echo
echo "========================================================================"
echo "CG4B_RUNNER_PASS"
echo "========================================================================"
