#!/usr/bin/env bash
set -euo pipefail

ROOT="/mnt/EBV_Data_2TB/EBV_virtualcell"
OUT="$ROOT/cell_genomics_enhancement/CG3B_GSE189141_ATAC_RNA_trajectory_geometry"

PY="$ROOT/foundation_model_v2/.venv_geneformer_py311/bin/python"

echo "========================================================================"
echo "CG3B — ATAC/RNA TRAJECTORY GEOMETRY"
echo "========================================================================"

"$PY" \
    "$OUT/scripts/CG3B_ATAC_RNA_trajectory.py"

echo
echo "========================================================================"
echo "CG3B_RUNNER_PASS"
echo "========================================================================"
