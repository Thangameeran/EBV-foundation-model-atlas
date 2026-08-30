#!/usr/bin/env bash
set -euo pipefail

ROOT="/mnt/EBV_Data_2TB/EBV_virtualcell"
FM="$ROOT/foundation_model_v2"
OUT="$ROOT/cell_genomics_enhancement/CG2E_C_GSE282400_Geneformer_PCA"
GFROOT="$OUT/geneformer"

PY="$FM/.venv_geneformer_py311/bin/python"

echo "========================================================================"
echo "CG2E-C ACTUAL COMPUTE"
echo "========================================================================"

echo
echo "[1/5] PCA projection + Geneformer input preparation"

"$PY" \
    "$OUT/scripts/CG2E_C_prepare_PCA_and_Geneformer.py"


echo
echo "[2/5] Historical Geneformer V2 tokenization"

"$PY" \
    "$GFROOT/scripts/step12_tokenize_geneformer.py"


echo
echo "[3/5] Locate tokenized external dataset"

DATASET="$(find "$GFROOT/tokenized" \
    -maxdepth 2 \
    -type d \
    -name '*.dataset' \
    | head -n 1)"

if [ -z "$DATASET" ]; then
    echo "ERROR: tokenized Geneformer dataset missing"
    exit 30
fi

echo "DATASET=$DATASET"

rm -rf \
    "$GFROOT/refs/ebv_locked_v2.dataset"

mv \
    "$DATASET" \
    "$GFROOT/refs/ebv_locked_v2.dataset"


echo
echo "[4/5] Historical frozen Geneformer V2 CLS extraction"

"$PY" \
    "$GFROOT/scripts/step13_geneformer_frozen_sample_means.py"


echo
echo "[5/5] Final CG2E-C verification"

"$PY" - <<'PY'
from pathlib import Path
import hashlib
import json
import re

import pandas as pd


ROOT = Path(
    "/mnt/EBV_Data_2TB/EBV_virtualcell"
)

FM = ROOT / "foundation_model_v2"

OUT = (
    ROOT
    / "cell_genomics_enhancement"
    / "CG2E_C_GSE282400_Geneformer_PCA"
)

GFROOT = OUT / "geneformer"

PCA_FILE = (
    OUT
    / "pca"
    / "GSE282400_source_projected_PCA_sample_scores.tsv"
)

GF_FILE = (
    GFROOT
    / "embeddings"
    / "geneformer_frozen_sample_mean_embeddings.tsv.gz"
)

SOURCE_GF = (
    FM
    / "step13_geneformer_frozen_sample_means_20260416_173653"
    / "embeddings"
    / "geneformer_frozen_sample_mean_embeddings.tsv.gz"
)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(
            lambda: fh.read(1024 * 1024),
            b""
        ):
            h.update(chunk)
    return h.hexdigest()


if not PCA_FILE.exists():
    raise RuntimeError(
        "External PCA scores missing"
    )

if not GF_FILE.exists():
    raise RuntimeError(
        "External Geneformer sample means missing"
    )

if not SOURCE_GF.exists():
    raise RuntimeError(
        "Historical source Geneformer means missing"
    )


pca = pd.read_csv(
    PCA_FILE,
    sep="\t"
)

gf = pd.read_csv(
    GF_FILE,
    sep="\t",
    compression="gzip"
)

src = pd.read_csv(
    SOURCE_GF,
    sep="\t",
    compression="gzip"
)


print("External PCA rows:", len(pca))
print(
    "External PCA unique samples:",
    pca["sample_unit"].nunique()
)

print("External Geneformer rows:", len(gf))
print(
    "External Geneformer unique samples:",
    gf["sample_unit"].astype(str).nunique()
)


if len(pca) != 7:
    raise RuntimeError(
        "Expected 7 PCA rows"
    )

if pca["sample_unit"].nunique() != 7:
    raise RuntimeError(
        "PCA sample IDs are not unique"
    )

if len(gf) != 7:
    raise RuntimeError(
        f"Expected 7 Geneformer rows; found {len(gf)}"
    )

if gf["sample_unit"].astype(str).nunique() != 7:
    raise RuntimeError(
        "Geneformer sample IDs are not unique"
    )


# Use historical output itself to define the embedding columns.
meta_names = {
    "sample_unit",
    "split",
    "dataset_std",
    "sample_std",
    "donor_std",
    "time_std",
    "condition_std",
    "batch_std",
    "geneformer_model",
    "geneformer_emb_mode",
    "geneformer_summary_stat",
    "geneformer_emb_layer",
}

source_emb_cols = [
    c for c in src.columns
    if c not in meta_names
]

external_emb_cols = [
    c for c in gf.columns
    if c not in meta_names
]

common = [
    c for c in source_emb_cols
    if c in external_emb_cols
]

print(
    "Historical Geneformer embedding columns:",
    len(source_emb_cols)
)

print(
    "External Geneformer embedding columns:",
    len(external_emb_cols)
)

print(
    "Common embedding columns:",
    len(common)
)


if len(common) == 0:
    raise RuntimeError(
        "Unable to identify matching Geneformer dimensions"
    )


if gf[common].isna().any().any():
    raise RuntimeError(
        "NaN detected in external Geneformer embeddings"
    )


summary = {
    "status": "PASS",
    "dataset": "GSE282400",
    "sample_units": 7,
    "pca_projection": "source-defined Stage-1 PCA basis",
    "pca_refit_on_external": False,
    "geneformer_model": "historical frozen Geneformer V2",
    "geneformer_emb_mode": "cls",
    "geneformer_emb_layer": -1,
    "geneformer_forward_batch_size": 8,
    "geneformer_training": False,
    "external_result_tuning": False,
    "geneformer_embedding_dimensions":
        len(common),
    "pca_sha256":
        sha256(PCA_FILE),
    "geneformer_sample_mean_sha256":
        sha256(GF_FILE),
}

with open(
    OUT
    / "meta"
    / "CG2E_C_final_summary.json",
    "w"
) as fh:
    json.dump(
        summary,
        fh,
        indent=2
    )


print()
print("CG2E_C_SOURCE_DEFINED_PCA_PASS")
print("CG2E_C_FROZEN_GENEFORMER_PASS")
print("CG2E_C_FINAL_VERIFICATION_PASS")
PY


echo
echo "========================================================================"
echo "CG2E_C_COMPUTE_PASS"
echo "========================================================================"
