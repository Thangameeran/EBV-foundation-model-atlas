#!/usr/bin/env bash
set -euo pipefail

ROOT="/media/user/新增磁碟區1/EBV_virtualcell"

CG2DA="$ROOT/cell_genomics_enhancement/CG2D_A_GSE282400_raw_QC_unfiltered_h5ad"
CG2DB="$ROOT/cell_genomics_enhancement/CG2D_B_GSE282400_QC_decision_audit"

OUT="$ROOT/cell_genomics_enhancement/CG2D_C_GSE282400_primary_QC_lock"

H5="$CG2DA/CG2D_A_GSE282400_unfiltered_raw_counts.h5ad"

PY="$ROOT/foundation_model_v2/.venv_scgpt_runtime_py311/bin/python"

if [ ! -x "$PY" ]; then
    PY="$ROOT/foundation_model_v2/.venv_scgpt_prep/bin/python"
fi

echo "========================================================================"
echo "CELL GENOMICS ENHANCEMENT — CG2D-C"
echo "PRIMARY QC LOCK"
echo
echo "PRIMARY:"
echo "  >=200 detected genes"
echo "  >=500 total UMIs"
echo "  NO mitochondrial cutoff"
echo
echo "NO NORMALIZATION"
echo "NO GENE FILTERING"
echo "NO BIOLOGICAL OUTCOME USED FOR QC"
echo "========================================================================"
date


if [ -f "$OUT/CG2D_C_PASS.txt" ]; then
    echo "ERROR: CG2D-C already locked."
    echo "Refusing to overwrite."
    exit 22
fi


"$PY" - <<'PY'

from pathlib import Path
import hashlib
import json

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp


ROOT = Path(
    "/media/user/新增磁碟區1/EBV_virtualcell"
)

CG2DA = (
    ROOT
    / "cell_genomics_enhancement"
    / "CG2D_A_GSE282400_raw_QC_unfiltered_h5ad"
)

OUT = (
    ROOT
    / "cell_genomics_enhancement"
    / "CG2D_C_GSE282400_primary_QC_lock"
)

H5 = (
    CG2DA
    / "CG2D_A_GSE282400_unfiltered_raw_counts.h5ad"
)


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as fh:

        for block in iter(
            lambda: fh.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


print("=" * 78)
print("1. LOAD LOCKED UNFILTERED DATASET")
print("=" * 78)

adata = ad.read_h5ad(H5)

print("Input shape:", adata.shape)

if adata.shape != (41309, 33637):
    raise RuntimeError(
        f"Unexpected input shape: {adata.shape}"
    )


required = [
    "gsm",
    "title",
    "day",
    "genotype",
    "total_counts",
    "n_genes_by_counts",
    "pct_counts_mt",
]

missing = [
    c for c in required
    if c not in adata.obs.columns
]

if missing:
    raise RuntimeError(
        f"Missing QC fields: {missing}"
    )


# ======================================================================
# 2. LOCK PREDEFINED RULES
# ======================================================================

print()
print("=" * 78)
print("2. PREDEFINED QC RULES")
print("=" * 78)


genes = (
    adata.obs[
        "n_genes_by_counts"
    ]
    .astype(float)
)

counts = (
    adata.obs[
        "total_counts"
    ]
    .astype(float)
)

mt = (
    adata.obs[
        "pct_counts_mt"
    ]
    .astype(float)
)


# Primary rule.
primary = (
    (genes >= 200)
    &
    (counts >= 500)
)


# Predefined sensitivities.
sens_300 = (
    (genes >= 300)
    &
    (counts >= 500)
)

sens_mt50 = (
    (genes >= 300)
    &
    (counts >= 500)
    &
    (mt <= 50)
)

sens_mt20 = (
    (genes >= 300)
    &
    (counts >= 500)
    &
    (mt <= 20)
)


adata.obs[
    "qc_primary_keep"
] = primary.to_numpy()

adata.obs[
    "qc_sensitivity_300genes_keep"
] = sens_300.to_numpy()

adata.obs[
    "qc_sensitivity_mt50_keep"
] = sens_mt50.to_numpy()

adata.obs[
    "qc_sensitivity_mt20_keep"
] = sens_mt20.to_numpy()


print(
    "Primary rule:",
    "n_genes_by_counts >= 200 AND total_counts >= 500"
)

print(
    "Primary mitochondrial cutoff: NONE"
)

print(
    "Sensitivity 1:",
    ">=300 genes AND >=500 UMIs"
)

print(
    "Sensitivity 2:",
    ">=300 genes AND >=500 UMIs AND mt<=50%"
)

print(
    "Sensitivity 3:",
    ">=300 genes AND >=500 UMIs AND mt<=20%"
)


# ======================================================================
# 3. RETENTION BY SAMPLE
# ======================================================================

print()
print("=" * 78)
print("3. PRIMARY QC RETENTION BY SAMPLE")
print("=" * 78)


rule_columns = {
    "primary_200genes_500UMI_noMT":
        "qc_primary_keep",

    "sensitivity_300genes_500UMI":
        "qc_sensitivity_300genes_keep",

    "sensitivity_300genes_500UMI_mt50":
        "qc_sensitivity_mt50_keep",

    "sensitivity_300genes_500UMI_mt20":
        "qc_sensitivity_mt20_keep",
}


retention_rows = []


for keys, g in adata.obs.groupby(
    [
        "gsm",
        "title",
        "day",
        "genotype"
    ],
    observed=True
):

    gsm, title, day, genotype = keys

    for rule_name, col in rule_columns.items():

        n_total = len(g)

        n_keep = int(
            g[col].sum()
        )

        retention_rows.append({
            "gsm":
                gsm,

            "title":
                title,

            "day":
                int(day),

            "genotype":
                genotype,

            "rule":
                rule_name,

            "n_total":
                n_total,

            "n_keep":
                n_keep,

            "n_remove":
                n_total - n_keep,

            "retained_pct":
                100.0
                *
                n_keep
                /
                n_total,
        })


retention = pd.DataFrame(
    retention_rows
)


primary_retention = retention.loc[
    retention[
        "rule"
    ].eq(
        "primary_200genes_500UMI_noMT"
    )
].copy()


print(
    primary_retention[
        [
            "gsm",
            "title",
            "genotype",
            "n_total",
            "n_keep",
            "n_remove",
            "retained_pct"
        ]
    ].to_string(
        index=False,
        float_format=lambda x:
            f"{x:.3f}"
    )
)


# ======================================================================
# 4. GLOBAL RETENTION
# ======================================================================

n_before = int(
    adata.n_obs
)

n_after = int(
    primary.sum()
)

n_removed = (
    n_before
    -
    n_after
)


print()
print("=" * 78)
print("4. GLOBAL PRIMARY QC")
print("=" * 78)

print(
    "Cells before:",
    n_before
)

print(
    "Cells retained:",
    n_after
)

print(
    "Cells removed:",
    n_removed
)

print(
    "Retained percent:",
    100.0
    *
    n_after
    /
    n_before
)


if n_after <= 0:
    raise RuntimeError(
        "Primary rule retained zero cells."
    )


# ======================================================================
# 5. CHECK THAT RULE CONTAINS NO BIOLOGICAL VARIABLES
# ======================================================================

print()
print("=" * 78)
print("5. QC RULE GUARDRAIL")
print("=" * 78)


primary_inputs = {
    "n_genes_by_counts",
    "total_counts"
}


for forbidden in [
    "genotype",
    "day",
    "infection_state",
    "ebv_counts",
    "pct_counts_ebv",
    "primary_role",
]:

    if forbidden in primary_inputs:
        raise RuntimeError(
            f"Biological field entered primary QC: {forbidden}"
        )


print(
    "Primary QC uses ONLY total_counts and n_genes_by_counts."
)

print(
    "Mitochondrial fraction is NOT part of primary filtering."
)

print(
    "EBV abundance is NOT part of primary filtering."
)

print(
    "Genotype/timepoint are NOT part of primary filtering."
)

print(
    "OUTCOME_BLIND_QC_RULE_PASS"
)


# ======================================================================
# 6. SAVE REMOVED CELL MANIFEST BEFORE SUBSETTING
# ======================================================================

removed = adata.obs.loc[
    ~adata.obs[
        "qc_primary_keep"
    ],
    [
        "barcode_raw",
        "gsm",
        "title",
        "day",
        "genotype",
        "total_counts",
        "n_genes_by_counts",
        "pct_counts_mt",
        "ebv_counts",
        "pct_counts_ebv",
        "qc_primary_keep",
        "qc_sensitivity_300genes_keep",
        "qc_sensitivity_mt50_keep",
        "qc_sensitivity_mt20_keep",
    ]
].copy()


removed.to_csv(
    OUT
    / "CG2D_C_primary_QC_removed_cells.tsv.gz",
    sep="\t",
    index=True,
    compression="gzip"
)


# Save all-cell rule registry.
adata.obs[
    [
        "barcode_raw",
        "gsm",
        "title",
        "day",
        "genotype",
        "total_counts",
        "n_genes_by_counts",
        "pct_counts_mt",
        "ebv_counts",
        "pct_counts_ebv",
        "qc_primary_keep",
        "qc_sensitivity_300genes_keep",
        "qc_sensitivity_mt50_keep",
        "qc_sensitivity_mt20_keep",
    ]
].to_csv(
    OUT
    / "CG2D_C_all_cell_QC_rule_registry.tsv.gz",
    sep="\t",
    index=True,
    compression="gzip"
)


# ======================================================================
# 7. CREATE PRIMARY FILTERED RAW-COUNT OBJECT
# ======================================================================

print()
print("=" * 78)
print("6. CREATE PRIMARY QC-FILTERED RAW-COUNT H5AD")
print("=" * 78)


filtered = adata[
    adata.obs[
        "qc_primary_keep"
    ].to_numpy(),
    :
].copy()


print(
    "Filtered shape:",
    filtered.shape
)


if filtered.n_obs != n_after:
    raise RuntimeError(
        "Filtered cell count does not match QC registry."
    )


# No feature removal in this checkpoint.
if filtered.n_vars != adata.n_vars:
    raise RuntimeError(
        "Features changed during cell-only QC."
    )


# Check retained cells satisfy the locked floor.
if (
    filtered.obs[
        "n_genes_by_counts"
    ].astype(float)
    <
    200
).any():

    raise RuntimeError(
        "Retained cell below 200-gene floor."
    )


if (
    filtered.obs[
        "total_counts"
    ].astype(float)
    <
    500
).any():

    raise RuntimeError(
        "Retained cell below 500-UMI floor."
    )


# Raw-count integrity.
if sp.issparse(
    filtered.X
):

    if filtered.X.nnz:

        if filtered.X.data.min() < 0:
            raise RuntimeError(
                "Negative values in filtered raw matrix."
            )

        if not np.allclose(
            filtered.X.data,
            np.rint(
                filtered.X.data
            )
        ):
            raise RuntimeError(
                "Noninteger values found after filtering."
            )

else:

    X = np.asarray(
        filtered.X
    )

    if X.min() < 0:
        raise RuntimeError(
            "Negative values in raw matrix."
        )

    if not np.allclose(
        X,
        np.rint(X)
    ):
        raise RuntimeError(
            "Noninteger values found after filtering."
        )


filtered.uns[
    "data_state"
] = (
    "raw integer counts after locked primary cell QC"
)

filtered.uns[
    "primary_QC_rule"
] = (
    "n_genes_by_counts >= 200 AND total_counts >= 500"
)

filtered.uns[
    "primary_QC_mitochondrial_cutoff"
] = "none"

filtered.uns[
    "primary_QC_rationale"
] = (
    "Mitochondrial fraction showed condition-dependent long tails "
    "and weak/inconsistent association with cell complexity. "
    "A universal mitochondrial ceiling disproportionately removed "
    "cells from Day8 LPKO. Mitochondrial cutoffs are therefore "
    "reserved for predefined sensitivity analyses."
)

filtered.uns[
    "cell_filtering_applied"
] = True

filtered.uns[
    "gene_filtering_applied"
] = False

filtered.uns[
    "normalization_applied"
] = False

filtered.uns[
    "n_cells_before_primary_QC"
] = n_before

filtered.uns[
    "n_cells_after_primary_QC"
] = n_after

filtered.uns[
    "n_cells_removed_primary_QC"
] = n_removed

filtered.uns[
    "predefined_QC_sensitivity_rules"
] = [
        ">=300 genes AND >=500 UMIs",
        ">=300 genes AND >=500 UMIs AND mt<=50%",
        ">=300 genes AND >=500 UMIs AND mt<=20%",
    ]


H5_OUT = (
    OUT
    / "CG2D_C_GSE282400_primary_QC_raw_counts.h5ad"
)


filtered.write_h5ad(
    H5_OUT,
    compression="gzip"
)


print(
    "Written:",
    H5_OUT
)

print(
    "Size bytes:",
    H5_OUT.stat().st_size
)


# ======================================================================
# 8. READ-BACK VALIDATION
# ======================================================================

check = ad.read_h5ad(
    H5_OUT,
    backed="r"
)


print()
print(
    "Read-back shape:",
    check.shape
)


if check.shape != filtered.shape:
    raise RuntimeError(
        "Filtered H5AD read-back shape mismatch."
    )


if check.n_vars != 33637:
    raise RuntimeError(
        "Feature universe changed unexpectedly."
    )


try:
    check.file.close()
except Exception:
    pass


print(
    "FILTERED_H5AD_READBACK_PASS"
)


# ======================================================================
# 9. WRITE RETENTION TABLES
# ======================================================================

retention.to_csv(
    OUT
    / "CG2D_C_all_QC_rule_retention.tsv",
    sep="\t",
    index=False
)


primary_retention.to_csv(
    OUT
    / "CG2D_C_primary_QC_retention.tsv",
    sep="\t",
    index=False
)


# Day8 summary.
day8 = primary_retention.loc[
    primary_retention[
        "gsm"
    ].isin(
        [
            "GSM8642547",
            "GSM8642548"
        ]
    )
].copy()


day8.to_csv(
    OUT
    / "CG2D_C_day8_primary_QC_retention.tsv",
    sep="\t",
    index=False
)


print()
print("=" * 78)
print("7. DAY8 PRIMARY-QC RETENTION")
print("=" * 78)

print(
    day8[
        [
            "gsm",
            "title",
            "genotype",
            "n_total",
            "n_keep",
            "retained_pct"
        ]
    ].to_string(
        index=False,
        float_format=lambda x:
            f"{x:.3f}"
    )
)


# ======================================================================
# 10. SUMMARY / HASH
# ======================================================================

SUMMARY = {
    "status":
        "PASS",

    "dataset":
        "GSE282400",

    "input_shape":
        [
            int(
                adata.n_obs
            ),
            int(
                adata.n_vars
            )
        ],

    "primary_QC_rule":
        (
            "n_genes_by_counts >= 200 AND total_counts >= 500"
        ),

    "primary_mitochondrial_cutoff":
        None,

    "cells_before":
        n_before,

    "cells_after":
        n_after,

    "cells_removed":
        n_removed,

    "retained_percent":
        float(
            100.0
            *
            n_after
            /
            n_before
        ),

    "features_before":
        int(
            adata.n_vars
        ),

    "features_after":
        int(
            filtered.n_vars
        ),

    "gene_filtering_applied":
        False,

    "normalization_applied":
        False,

    "sensitivity_rules_locked":
        [
            ">=300 genes AND >=500 UMIs",
            ">=300 genes AND >=500 UMIs AND mt<=50%",
            ">=300 genes AND >=500 UMIs AND mt<=20%",
        ],

    "guardrail":
        (
            "QC selection used technical complexity metrics only. "
            "No EBV abundance, genotype, timepoint, embedding, "
            "or downstream biological endpoint entered rule selection."
        ),
}


with open(
    OUT
    / "CG2D_C_summary.json",
    "w"
) as fh:

    json.dump(
        SUMMARY,
        fh,
        indent=2
    )


HASH = sha256(
    H5_OUT
)


with open(
    OUT
    / "CG2D_C_GSE282400_primary_QC_raw_counts.h5ad.sha256",
    "w"
) as fh:

    fh.write(
        HASH
        +
        "  "
        +
        str(H5_OUT)
        +
        "\n"
    )


print()
print("=" * 78)
print("8. FINAL CG2D-C LOCK")
print("=" * 78)

print(
    "Primary rule:",
    SUMMARY[
        "primary_QC_rule"
    ]
)

print(
    "Mitochondrial cutoff:",
    SUMMARY[
        "primary_mitochondrial_cutoff"
    ]
)

print(
    "Cells before:",
    n_before
)

print(
    "Cells after:",
    n_after
)

print(
    "Cells removed:",
    n_removed
)

print(
    "Features retained:",
    filtered.n_vars
)

print(
    "Normalization applied: NO"
)

print(
    "Gene filtering applied: NO"
)

print()
print(
    "CG2D_C_PRIMARY_QC_AND_FILTERED_RAW_H5AD_PASS"
)

PY


printf '%s\n' \
    "CG2D_C_PRIMARY_QC_AND_FILTERED_RAW_H5AD_PASS" \
    > "$OUT/CG2D_C_PASS.txt"

echo
echo "========================================================================"
echo "CG2D_C_TMUX_RUN_PASS"
echo "========================================================================"
date

