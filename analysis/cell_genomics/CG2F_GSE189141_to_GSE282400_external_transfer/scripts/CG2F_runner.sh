#!/usr/bin/env bash
set -euo pipefail

ROOT="/mnt/EBV_Data_2TB/EBV_virtualcell"
OUT="$ROOT/cell_genomics_enhancement/CG2F_GSE189141_to_GSE282400_external_transfer"
PY="$ROOT/foundation_model_v2/.venv_geneformer_py311/bin/python"

echo "========================================================================"
echo "CG2F — EXTERNAL TRAJECTORY VALIDATION"
echo "========================================================================"

"$PY" \
    "$OUT/scripts/CG2F_external_transfer.py"

echo
echo "========================================================================"
echo "CG2F_COMPUTE_PASS"
echo "========================================================================"
