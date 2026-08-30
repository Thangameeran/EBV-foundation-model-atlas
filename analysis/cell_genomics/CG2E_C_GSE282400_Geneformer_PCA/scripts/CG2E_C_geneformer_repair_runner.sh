#!/usr/bin/env bash
set -euo pipefail

ROOT="/mnt/EBV_Data_2TB/EBV_virtualcell"
FM="$ROOT/foundation_model_v2"
CE="$ROOT/cell_genomics_enhancement"

OUT="$CE/CG2E_C_GSE282400_Geneformer_PCA"
GFROOT="$OUT/geneformer"

PY="$FM/.venv_geneformer_py311/bin/python"

PCA_FILE="$OUT/pca/GSE282400_source_projected_PCA_sample_scores.tsv"

SOURCE_GF="$FM/step13_geneformer_frozen_sample_means_20260416_173653/embeddings/geneformer_frozen_sample_mean_embeddings.tsv.gz"


echo "========================================================================"
echo "CG2E-C GENEFORMER REPAIR RUNNER"
echo "========================================================================"


echo
echo "[1/5] Verify previously passed PCA"

"$PY" - <<'PY'
import pandas as pd

p = (
    "/mnt/EBV_Data_2TB/EBV_virtualcell/"
    "cell_genomics_enhancement/"
    "CG2E_C_GSE282400_Geneformer_PCA/"
    "pca/"
    "GSE282400_source_projected_PCA_sample_scores.tsv"
)

x = pd.read_csv(
    p,
    sep="\t"
)

pcs = [
    c
    for c in x.columns
    if c.startswith("PC")
]

print(
    "PCA rows:",
    len(x)
)

print(
    "PCA samples:",
    x["sample_unit"].nunique()
)

print(
    "PCA dimensions:",
    len(pcs)
)

assert len(x) == 7
assert x["sample_unit"].nunique() == 7
assert len(pcs) == 19

print(
    "CG2E_C_PREVIOUS_PCA_PASS_CONFIRMED"
)
PY


echo
echo "[2/5] Build source-locked Geneformer external input"

"$PY" \
    "$GFROOT/scripts/CG2E_C_build_external_geneformer_input.py"


echo
echo "[3/5] Official historical Geneformer V2 tokenization"

cd "$GFROOT"

"$PY" \
    "$GFROOT/scripts/step12_tokenize_geneformer.py"


DATASET="$(find "$GFROOT/tokenized" \
    -maxdepth 2 \
    -type d \
    -name '*.dataset' \
    -print \
    | head -n 1)"


if [ -z "$DATASET" ]; then
    echo "ERROR: Geneformer tokenizer produced no dataset."
    exit 30
fi


echo
echo "Tokenized dataset:"
echo "$DATASET"


rm -rf \
    "$GFROOT/refs/ebv_locked_v2.dataset"


mv \
    "$DATASET" \
    "$GFROOT/refs/ebv_locked_v2.dataset"


echo
echo "[4/5] Frozen Geneformer V2 CLS sample embeddings"

"$PY" \
    "$GFROOT/scripts/step13_geneformer_frozen_sample_means.py"


echo
echo "[5/5] Final CG2E-C verification"

"$PY" - <<'PY'
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


ROOT = Path(
    "/mnt/EBV_Data_2TB/EBV_virtualcell"
)

FM = (
    ROOT
    / "foundation_model_v2"
)

OUT = (
    ROOT
    / "cell_genomics_enhancement"
    / "CG2E_C_GSE282400_Geneformer_PCA"
)

GFROOT = (
    OUT
    / "geneformer"
)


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

SRC_GF_FILE = (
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

            h.update(
                chunk
            )

    return h.hexdigest()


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
    SRC_GF_FILE,
    sep="\t",
    compression="gzip"
)


print(
    "PCA rows:",
    len(pca)
)

print(
    "Geneformer rows:",
    len(gf)
)


if len(pca) != 7:
    raise RuntimeError(
        "Final PCA row count != 7"
    )


if (
    pca["sample_unit"]
    .astype(str)
    .nunique()
    != 7
):
    raise RuntimeError(
        "Final PCA sample count != 7"
    )


if len(gf) != 7:
    raise RuntimeError(
        f"Final Geneformer row count != 7: {len(gf)}"
    )


if (
    gf["sample_unit"]
    .astype(str)
    .nunique()
    != 7
):
    raise RuntimeError(
        "Final Geneformer sample count != 7"
    )


# Identify dimensions by comparison with the historical source output.

known_meta = {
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


src_dims = [
    c
    for c in src.columns
    if c not in known_meta
]


gf_dims = [
    c
    for c in gf.columns
    if c not in known_meta
]


common_dims = [
    c
    for c in src_dims
    if c in gf_dims
]


print(
    "Historical embedding dimensions:",
    len(src_dims)
)

print(
    "External embedding dimensions:",
    len(gf_dims)
)

print(
    "Common embedding dimensions:",
    len(common_dims)
)


if len(common_dims) == 0:
    raise RuntimeError(
        "No shared Geneformer embedding dimensions detected"
    )


if len(common_dims) != len(src_dims):
    raise RuntimeError(
        "External/source Geneformer dimensionality mismatch"
    )


if not np.isfinite(
    gf[
        common_dims
    ].to_numpy(
        dtype=float
    )
).all():

    raise RuntimeError(
        "Non-finite Geneformer embedding value detected"
    )


status_path = (
    GFROOT
    / "meta"
    / "step13_per_sample_status.tsv"
)


if not status_path.exists():
    raise RuntimeError(
        "Historical Step13 per-sample status missing"
    )


status = pd.read_csv(
    status_path,
    sep="\t"
)


print()
print(
    "PER-SAMPLE STATUS"
)

print(
    status.to_string(
        index=False
    )
)


if len(status) != 7:
    raise RuntimeError(
        f"Expected 7 Step13 status rows, found {len(status)}"
    )


# Status column varies by script; fail on any obvious failure text.
status_text = (
    status.astype(str)
    .agg(
        " ".join,
        axis=1
    )
    .str.lower()
)


if status_text.str.contains(
    r"\bfail|\berror|traceback",
    regex=True
).any():

    raise RuntimeError(
        "Step13 reports a failed sample"
    )


summary = {
    "status":
        "PASS",

    "dataset":
        "GSE282400",

    "sample_units":
        7,

    "pca":
        {
            "basis":
                "Stage-1 source-defined PCA",

            "dimensions":
                19,

            "external_refit":
                False,

            "sha256":
                sha256(
                    PCA_FILE
                ),
        },

    "geneformer":
        {
            "model":
                "Geneformer V2 frozen",

            "embedding_mode":
                "cls",

            "embedding_layer":
                -1,

            "forward_batch_size":
                8,

            "dimensions":
                len(
                    common_dims
                ),

            "training":
                False,

            "fine_tuning":
                False,

            "sample_mean_sha256":
                sha256(
                    GF_FILE
                ),
        },

    "external_parameter_tuning":
        False,
}


summary_path = (
    OUT
    / "meta"
    / "CG2E_C_final_summary.json"
)


with open(
    summary_path,
    "w"
) as fh:

    json.dump(
        summary,
        fh,
        indent=2
    )


print()
print(
    "CG2E_C_SOURCE_DEFINED_PCA_PASS"
)

print(
    "CG2E_C_FROZEN_GENEFORMER_PASS"
)

print(
    "CG2E_C_FINAL_VERIFICATION_PASS"
)

print()
print("=" * 78)
print("CG2E_C_COMPUTE_PASS")
print("=" * 78)
PY
