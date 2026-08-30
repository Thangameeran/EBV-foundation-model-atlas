#!/usr/bin/env bash
set -euo pipefail

ROOT="/media/user/新增磁碟區1/EBV_virtualcell"

CG1D="$ROOT/cell_genomics_enhancement/CG1D_PCA_baseline"
CG2DC="$ROOT/cell_genomics_enhancement/CG2D_C_GSE282400_primary_QC_lock"
CG2DD2="$ROOT/cell_genomics_enhancement/CG2D_D2_GSE282400_gene_universe_mapping"
CG2DD3="$ROOT/cell_genomics_enhancement/CG2D_D3_GSE282400_EBV_and_duplicate_lock"

OUT="$ROOT/cell_genomics_enhancement/CG2D_D4_GSE282400_harmonized_raw_matrices"

H5="$CG2DC/CG2D_C_GSE282400_primary_QC_raw_counts.h5ad"
LOCKED="$CG1D/CG1D_E_FINAL_primary_scgpt_matched_host_genes.txt"
MAP="$CG2DD2/CG2D_D2_locked21490_to_GSE282400_mapping.tsv.gz"
PROV="$CG2DD3/CG2D_D3_corrected_feature_provenance.tsv.gz"

PY="$ROOT/foundation_model_v2/.venv_scgpt_runtime_py311/bin/python"

if [ ! -x "$PY" ]; then
    PY="$ROOT/foundation_model_v2/.venv_scgpt_prep/bin/python"
fi

echo "========================================================================"
echo "CELL GENOMICS ENHANCEMENT — CG2D-D4"
echo "HARMONIZED RAW MATRIX CONSTRUCTION"
echo
echo "HOST: 40,097 × 21,490 locked Stage-1 symbols"
echo "EBV:  40,097 × 99 reference-defined EBV features"
echo
echo "NO NORMALIZATION"
echo "NO MODEL INFERENCE"
echo "========================================================================"
date

if [ -f "$OUT/CG2D_D4_PASS.txt" ]; then
    echo "ERROR: CG2D-D4 already locked."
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

CG1D = (
    ROOT
    / "cell_genomics_enhancement"
    / "CG1D_PCA_baseline"
)

CG2DC = (
    ROOT
    / "cell_genomics_enhancement"
    / "CG2D_C_GSE282400_primary_QC_lock"
)

CG2DD2 = (
    ROOT
    / "cell_genomics_enhancement"
    / "CG2D_D2_GSE282400_gene_universe_mapping"
)

CG2DD3 = (
    ROOT
    / "cell_genomics_enhancement"
    / "CG2D_D3_GSE282400_EBV_and_duplicate_lock"
)

OUT = (
    ROOT
    / "cell_genomics_enhancement"
    / "CG2D_D4_GSE282400_harmonized_raw_matrices"
)

H5 = (
    CG2DC
    / "CG2D_C_GSE282400_primary_QC_raw_counts.h5ad"
)

LOCKED = (
    CG1D
    / "CG1D_E_FINAL_primary_scgpt_matched_host_genes.txt"
)

MAP = (
    CG2DD2
    / "CG2D_D2_locked21490_to_GSE282400_mapping.tsv.gz"
)

PROV = (
    CG2DD3
    / "CG2D_D3_corrected_feature_provenance.tsv.gz"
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


# ======================================================================
# 1. LOAD LOCKED INPUTS
# ======================================================================

print("=" * 78)
print("1. INPUT LOCKS")
print("=" * 78)


adata = ad.read_h5ad(
    H5
)


print(
    "Source H5AD shape:",
    adata.shape
)


if adata.shape != (
    40097,
    33637
):
    raise RuntimeError(
        f"Unexpected source shape: {adata.shape}"
    )


if not sp.issparse(
    adata.X
):
    raise RuntimeError(
        "Expected sparse raw-count matrix."
    )


adata.X = adata.X.tocsr()


with open(LOCKED) as fh:

    locked_genes = [
        x.strip()
        for x in fh
        if x.strip()
    ]


if len(locked_genes) != 21490:
    raise RuntimeError(
        f"Locked genes={len(locked_genes)}, expected 21490"
    )


if len(set(locked_genes)) != 21490:
    raise RuntimeError(
        "Locked gene universe is not unique."
    )


mapping = pd.read_csv(
    MAP,
    sep="\t"
)


if len(mapping) != 21490:
    raise RuntimeError(
        "Mapping does not have 21,490 rows."
    )


mapping = mapping.sort_values(
    "locked_order"
).reset_index(
    drop=True
)


if mapping[
    "locked_gene_symbol"
].tolist() != locked_genes:

    raise RuntimeError(
        "Mapping order does not exactly match frozen Stage-1 list."
    )


prov = pd.read_csv(
    PROV,
    sep="\t",
    index_col=0
)


prov.index = (
    prov.index.astype(str)
)


adata.var.index = (
    adata.var.index.astype(str)
)


if not prov.index.equals(
    adata.var.index
):

    raise RuntimeError(
        "Corrected provenance index does not exactly match H5AD var index."
    )


print(
    "Locked host genes:",
    len(locked_genes)
)

print(
    "Source cells:",
    adata.n_obs
)

print(
    "Source features:",
    adata.n_vars
)

print(
    "Corrected human features:",
    int(
        prov[
            "is_human_by_ENSG"
        ].astype(bool).sum()
    )
)

print(
    "Corrected EBV features:",
    int(
        prov[
            "is_EBV_by_reference_id"
        ].astype(bool).sum()
    )
)

print(
    "INPUT_LOCKS_PASS"
)


# ======================================================================
# 2. BUILD DETERMINISTIC HOST TRANSFORMATION MATRIX
# ======================================================================

print()
print("=" * 78)
print("2. BUILD 33,637 → 21,490 HOST MAPPING")
print("=" * 78)


source_position = {
    feature_id: i
    for i, feature_id
    in enumerate(
        adata.var.index
    )
}


transform_rows = []
transform_cols = []
source_registry = []


for target_col, row in mapping.iterrows():

    symbol = str(
        row[
            "locked_gene_symbol"
        ]
    )

    state = str(
        row[
            "mapping_state"
        ]
    )


    ids_raw = row[
        "GSE282400_feature_ids"
    ]


    if pd.isna(ids_raw):
        feature_ids = []

    else:
        feature_ids = [
            x
            for x in str(
                ids_raw
            ).split(";")
            if x
        ]


    if state == "UNIQUE_EXACT":

        if len(feature_ids) != 1:
            raise RuntimeError(
                f"{symbol}: UNIQUE_EXACT but "
                f"{len(feature_ids)} feature IDs."
            )

    elif state == "MULTI_FEATURE_SYMBOL":

        if len(feature_ids) < 2:
            raise RuntimeError(
                f"{symbol}: MULTI mapping but "
                f"{len(feature_ids)} feature IDs."
            )

    else:

        raise RuntimeError(
            f"Unexpected mapping state for {symbol}: {state}"
        )


    for feature_id in feature_ids:

        if feature_id not in source_position:
            raise RuntimeError(
                f"Missing source feature ID: {feature_id}"
            )


        src = source_position[
            feature_id
        ]


        # Every locked host feature must be human ENSG.
        if not bool(
            prov.iloc[
                src
            ][
                "is_human_by_ENSG"
            ]
        ):
            raise RuntimeError(
                f"{symbol}/{feature_id} is not classified human."
            )


        transform_rows.append(
            src
        )

        transform_cols.append(
            target_col
        )

        source_registry.append({
            "locked_order":
                target_col,

            "locked_gene_symbol":
                symbol,

            "mapping_state":
                state,

            "source_feature_id":
                feature_id,

            "source_feature_position":
                src,
        })


source_registry = pd.DataFrame(
    source_registry
)


print(
    "Source human feature rows used:",
    len(
        source_registry
    )
)

print(
    "Unique source feature rows used:",
    source_registry[
        "source_feature_id"
    ].nunique()
)


if len(
    source_registry
) != 21501:

    raise RuntimeError(
        f"Expected 21,501 source rows "
        f"(21,479 + 22 duplicate rows); "
        f"found {len(source_registry)}"
    )


if source_registry[
    "source_feature_id"
].nunique() != 21501:

    raise RuntimeError(
        "A source host feature maps to multiple locked coordinates."
    )


T = sp.csr_matrix(
    (
        np.ones(
            len(
                transform_rows
            ),
            dtype=np.int32
        ),
        (
            np.asarray(
                transform_rows,
                dtype=np.int64
            ),
            np.asarray(
                transform_cols,
                dtype=np.int64
            ),
        )
    ),
    shape=(
        adata.n_vars,
        21490
    ),
    dtype=np.int32
)


print(
    "Transformation shape:",
    T.shape
)

print(
    "Transformation NNZ:",
    T.nnz
)


if T.nnz != 21501:
    raise RuntimeError(
        "Unexpected transformation NNZ."
    )


print(
    "HOST_MAPPING_MATRIX_PASS"
)


# ======================================================================
# 3. CONSTRUCT LOCKED HOST RAW MATRIX
# ======================================================================

print()
print("=" * 78)
print("3. CONSTRUCT LOCKED HOST RAW MATRIX")
print("=" * 78)


X_host = (
    adata.X
    @
    T
)


X_host = X_host.tocsr()


print(
    "Host matrix shape:",
    X_host.shape
)

print(
    "Host matrix NNZ:",
    X_host.nnz
)


if X_host.shape != (
    40097,
    21490
):
    raise RuntimeError(
        f"Unexpected host shape: {X_host.shape}"
    )


if X_host.nnz:

    if X_host.data.min() < 0:
        raise RuntimeError(
            "Negative host counts detected."
        )

    if not np.allclose(
        X_host.data,
        np.rint(
            X_host.data
        )
    ):
        raise RuntimeError(
            "Noninteger host counts detected."
        )


    if X_host.data.max() > np.iinfo(
        np.int32
    ).max:

        raise RuntimeError(
            "Host count exceeds int32."
        )


    X_host.data = X_host.data.astype(
        np.int32,
        copy=False
    )


# ======================================================================
# 4. VERIFY COUNT CONSERVATION ACROSS DUPLICATE COLLAPSE
# ======================================================================

print()
print("=" * 78)
print("4. HOST COUNT-CONSERVATION CHECK")
print("=" * 78)


selected_source_positions = (
    source_registry[
        "source_feature_position"
    ]
    .astype(int)
    .to_numpy()
)


source_selected_total = np.asarray(
    adata.X[
        :,
        selected_source_positions
    ].sum(
        axis=1
    )
).ravel()


host_total = np.asarray(
    X_host.sum(
        axis=1
    )
).ravel()


if not np.array_equal(
    source_selected_total,
    host_total
):

    delta = np.max(
        np.abs(
            source_selected_total
            -
            host_total
        )
    )

    raise RuntimeError(
        f"Host count conservation failed. max delta={delta}"
    )


print(
    "Per-cell selected-source counts exactly equal "
    "collapsed 21,490-gene counts."
)

print(
    "HOST_DUPLICATE_COLLAPSE_COUNT_CONSERVATION_PASS"
)


# ======================================================================
# 5. HOST COVERAGE RELATIVE TO ALL HUMAN COUNTS
# ======================================================================

print()
print("=" * 78)
print("5. LOCKED-HOST COUNT COVERAGE")
print("=" * 78)


human_positions = np.flatnonzero(
    prov[
        "is_human_by_ENSG"
    ]
    .astype(bool)
    .to_numpy()
)


all_human_counts = np.asarray(
    adata.X[
        :,
        human_positions
    ].sum(
        axis=1
    )
).ravel()


denom_human = np.where(
    all_human_counts
    >
    0,
    all_human_counts,
    1
)


host_fraction = (
    host_total
    /
    denom_human
)


print(
    "All-human total counts:",
    int(
        all_human_counts.sum()
    )
)

print(
    "Locked-21490 total counts:",
    int(
        host_total.sum()
    )
)

print(
    "Global locked/all-human count fraction:",
    float(
        host_total.sum()
        /
        all_human_counts.sum()
    )
)

print(
    "Median per-cell locked/all-human fraction:",
    float(
        np.median(
            host_fraction
        )
    )
)


# ======================================================================
# 6. CONSTRUCT CORRECTED 99-FEATURE EBV MATRIX
# ======================================================================

print()
print("=" * 78)
print("6. CONSTRUCT CORRECTED EBV RAW MATRIX")
print("=" * 78)


ebv_mask = (
    prov[
        "is_EBV_by_reference_id"
    ]
    .astype(bool)
    .to_numpy()
)


ebv_positions = np.flatnonzero(
    ebv_mask
)


if len(
    ebv_positions
) != 99:

    raise RuntimeError(
        f"Expected 99 EBV features; found {len(ebv_positions)}"
    )


X_ebv = (
    adata.X[
        :,
        ebv_positions
    ]
    .tocsr()
    .copy()
)


if X_ebv.shape != (
    40097,
    99
):

    raise RuntimeError(
        f"Unexpected EBV matrix shape: {X_ebv.shape}"
    )


if X_ebv.nnz:

    X_ebv.data = X_ebv.data.astype(
        np.int32,
        copy=False
    )


corrected_ebv_counts = np.asarray(
    X_ebv.sum(
        axis=1
    )
).ravel()


print(
    "EBV matrix shape:",
    X_ebv.shape
)

print(
    "EBV matrix NNZ:",
    X_ebv.nnz
)

print(
    "Corrected total EBV counts:",
    int(
        corrected_ebv_counts.sum()
    )
)


# ======================================================================
# 7. VERIFY CORRECTED EBV AGAINST PREVIOUS NON-HUMAN COUNTS
#
# CG2D-A's nonhuman_counts already summed all 99 non-ENSG features.
# D3 established that ALL 99 of those features are EBV-reference
# features. Therefore corrected EBV counts must equal nonhuman_counts.
# ======================================================================

print()
print("=" * 78)
print("7. CORRECTED EBV COUNT CONSISTENCY")
print("=" * 78)


if "nonhuman_counts" not in adata.obs.columns:
    raise RuntimeError(
        "Original nonhuman_counts QC field missing."
    )


old_nonhuman = (
    adata.obs[
        "nonhuman_counts"
    ]
    .astype(np.int64)
    .to_numpy()
)


if not np.array_equal(
    corrected_ebv_counts.astype(
        np.int64
    ),
    old_nonhuman
):

    delta = np.max(
        np.abs(
            corrected_ebv_counts.astype(
                np.int64
            )
            -
            old_nonhuman
        )
    )

    raise RuntimeError(
        f"Corrected EBV != old nonhuman counts. "
        f"max delta={delta}"
    )


print(
    "Corrected 99-feature EBV counts exactly equal "
    "previous all-nonhuman counts."
)

print(
    "CORRECTED_EBV_COUNT_CONSISTENCY_PASS"
)


# ======================================================================
# 8. CORRECTED EBV QC METADATA
# ======================================================================

total_counts = (
    adata.obs[
        "total_counts"
    ]
    .astype(float)
    .to_numpy()
)


denom_total = np.where(
    total_counts
    >
    0,
    total_counts,
    1
)


pct_ebv_corrected = (
    100.0
    *
    corrected_ebv_counts
    /
    denom_total
)


obs = adata.obs.copy()


obs[
    "locked21490_host_counts"
] = host_total.astype(
    np.int64
)

obs[
    "locked21490_fraction_of_human_counts"
] = host_fraction.astype(
    np.float64
)

obs[
    "ebv_counts_corrected_99features"
] = corrected_ebv_counts.astype(
    np.int64
)

obs[
    "pct_counts_ebv_corrected_99features"
] = pct_ebv_corrected.astype(
    np.float64
)


# ======================================================================
# 9. SAMPLE-LEVEL COVERAGE / VIRAL AUDIT
# ======================================================================

print()
print("=" * 78)
print("8. SAMPLE-LEVEL HARMONIZATION AUDIT")
print("=" * 78)


audit_rows = []


for keys, idx in obs.groupby(
    [
        "gsm",
        "title",
        "day",
        "genotype"
    ],
    observed=True
).groups.items():

    gsm, title, day, genotype = keys

    loc = obs.index.get_indexer(
        idx
    )


    if (
        loc
        <
        0
    ).any():

        raise RuntimeError(
            f"Failed sample index mapping for {gsm}"
        )


    h = host_total[
        loc
    ]

    ah = all_human_counts[
        loc
    ]

    ef = host_fraction[
        loc
    ]

    ev = corrected_ebv_counts[
        loc
    ]

    old_ev = (
        obs.iloc[
            loc
        ][
            "ebv_counts"
        ]
        .astype(float)
        .to_numpy()
    )


    audit_rows.append({
        "gsm":
            gsm,

        "title":
            title,

        "day":
            int(day),

        "genotype":
            genotype,

        "n_cells":
            len(loc),

        "all_human_counts":
            int(
                ah.sum()
            ),

        "locked21490_counts":
            int(
                h.sum()
            ),

        "locked21490_fraction_of_human_counts":
            float(
                h.sum()
                /
                ah.sum()
            ),

        "median_cell_locked_fraction":
            float(
                np.median(
                    ef
                )
            ),

        "corrected_EBV_counts":
            int(
                ev.sum()
            ),

        "cells_with_any_corrected_EBV":
            int(
                (
                    ev
                    >
                    0
                ).sum()
            ),

        "fraction_cells_with_any_corrected_EBV":
            float(
                (
                    ev
                    >
                    0
                ).mean()
            ),

        "cells_with_any_old56_EBV":
            int(
                (
                    old_ev
                    >
                    0
                ).sum()
            ),

        "fraction_cells_with_any_old56_EBV":
            float(
                (
                    old_ev
                    >
                    0
                ).mean()
            ),
    })


sample_audit = pd.DataFrame(
    audit_rows
).sort_values(
    [
        "day",
        "genotype"
    ]
)


print(
    sample_audit.to_string(
        index=False,
        float_format=lambda x:
            f"{x:.6f}"
    )
)


# ======================================================================
# 10. ZERO-EXPRESSION LOCKED GENES
# ======================================================================

gene_totals = np.asarray(
    X_host.sum(
        axis=0
    )
).ravel()


zero_locked = np.flatnonzero(
    gene_totals
    ==
    0
)


print()
print("=" * 78)
print("9. ZERO-EXPRESSION LOCKED GENES")
print("=" * 78)

print(
    "Locked genes with zero counts across all retained GSE282400 cells:",
    len(
        zero_locked
    )
)


zero_gene_table = pd.DataFrame({
    "locked_order":
        zero_locked,

    "gene_symbol":
        [
            locked_genes[
                i
            ]
            for i in zero_locked
        ]
})


if len(
    zero_gene_table
):

    print(
        zero_gene_table.head(
            200
        ).to_string(
            index=False
        )
    )


# ======================================================================
# 11. HOST VAR MANIFEST
# ======================================================================

source_group = (
    source_registry
    .groupby(
        [
            "locked_order",
            "locked_gene_symbol",
            "mapping_state"
        ],
        sort=True
    )
    .agg(
        n_source_features=(
            "source_feature_id",
            "size"
        ),

        source_feature_ids=(
            "source_feature_id",
            lambda x:
                ";".join(
                    x.astype(str)
                )
        )
    )
    .reset_index()
)


if len(
    source_group
) != 21490:

    raise RuntimeError(
        "Host var manifest does not contain 21,490 rows."
    )


host_var = source_group.copy()


host_var[
    "gene_symbol"
] = host_var[
    "locked_gene_symbol"
]


host_var.index = (
    host_var[
        "gene_symbol"
    ]
    .astype(str)
)


host_var.index.name = (
    "feature_name"
)


if not host_var.index.is_unique:

    raise RuntimeError(
        "Host output var_names are not unique."
    )


# ======================================================================
# 12. EBV VAR MANIFEST
# ======================================================================

ebv_var = prov.iloc[
    ebv_positions
].copy()


ebv_var[
    "source_feature_position"
] = ebv_positions


ebv_var.index = (
    ebv_var.index.astype(str)
)

ebv_var.index.name = (
    "feature_id"
)


# ======================================================================
# 13. WRITE HOST H5AD
# ======================================================================

print()
print("=" * 78)
print("10. WRITE LOCKED HOST H5AD")
print("=" * 78)


host_adata = ad.AnnData(
    X=X_host,
    obs=obs.copy(),
    var=host_var
)


host_adata.uns[
    "dataset"
] = "GSE282400"

host_adata.uns[
    "data_state"
] = (
    "primary-QC-filtered raw integer counts, "
    "harmonized to frozen Stage-1 21,490 host-gene universe"
)

host_adata.uns[
    "stage1_locked_gene_count"
] = 21490

host_adata.uns[
    "stage1_symbol_coverage_fraction"
] = 1.0

host_adata.uns[
    "unique_one_feature_symbols"
] = 21479

host_adata.uns[
    "multi_feature_symbols_summed"
] = 11

host_adata.uns[
    "normalization_applied"
] = False

host_adata.uns[
    "model_inference_applied"
] = False

host_adata.uns[
    "gene_universe_defined_from_GSE282400"
] = False


HOST_H5 = (
    OUT
    / "CG2D_D4_GSE282400_locked21490_host_raw_counts.h5ad"
)


host_adata.write_h5ad(
    HOST_H5,
    compression="gzip"
)


print(
    "Host H5AD:",
    HOST_H5
)

print(
    "Host H5AD size bytes:",
    HOST_H5.stat().st_size
)


# ======================================================================
# 14. WRITE EBV H5AD
# ======================================================================

print()
print("=" * 78)
print("11. WRITE CORRECTED EBV H5AD")
print("=" * 78)


ebv_adata = ad.AnnData(
    X=X_ebv,
    obs=obs.copy(),
    var=ebv_var
)


ebv_adata.uns[
    "dataset"
] = "GSE282400"

ebv_adata.uns[
    "data_state"
] = (
    "primary-QC-filtered raw integer counts for "
    "99 EBV-reference features"
)

ebv_adata.uns[
    "EBV_feature_definition"
] = (
    "feature IDs carrying HHV4 or NC_007605.1 reference provenance"
)

ebv_adata.uns[
    "EBV_feature_count"
] = 99

ebv_adata.uns[
    "previous_regex_feature_count"
] = 56

ebv_adata.uns[
    "rescued_reference_features"
] = 43

ebv_adata.uns[
    "normalization_applied"
] = False


EBV_H5 = (
    OUT
    / "CG2D_D4_GSE282400_EBV99_raw_counts.h5ad"
)


ebv_adata.write_h5ad(
    EBV_H5,
    compression="gzip"
)


print(
    "EBV H5AD:",
    EBV_H5
)

print(
    "EBV H5AD size bytes:",
    EBV_H5.stat().st_size
)


# ======================================================================
# 15. READ-BACK LOCK
# ======================================================================

print()
print("=" * 78)
print("12. READ-BACK VERIFICATION")
print("=" * 78)


hcheck = ad.read_h5ad(
    HOST_H5,
    backed="r"
)

echeck = ad.read_h5ad(
    EBV_H5,
    backed="r"
)


print(
    "Host read-back shape:",
    hcheck.shape
)

print(
    "EBV read-back shape:",
    echeck.shape
)


if hcheck.shape != (
    40097,
    21490
):

    raise RuntimeError(
        "Host read-back shape failed."
    )


if echeck.shape != (
    40097,
    99
):

    raise RuntimeError(
        "EBV read-back shape failed."
    )


if list(
    hcheck.var_names
) != locked_genes:

    raise RuntimeError(
        "Host var_names/order differ from frozen Stage-1 list."
    )


if not hcheck.obs_names.equals(
    echeck.obs_names
):

    raise RuntimeError(
        "Host and EBV cell order differs."
    )


try:
    hcheck.file.close()
except Exception:
    pass

try:
    echeck.file.close()
except Exception:
    pass


print(
    "HOST_AND_EBV_READBACK_PASS"
)


# ======================================================================
# 16. WRITE AUDIT ARTIFACTS
# ======================================================================

source_registry.to_csv(
    OUT
    / "CG2D_D4_host_source_feature_registry.tsv.gz",
    sep="\t",
    index=False,
    compression="gzip"
)


host_var.to_csv(
    OUT
    / "CG2D_D4_locked21490_host_feature_manifest.tsv.gz",
    sep="\t",
    index=True,
    compression="gzip"
)


ebv_var.to_csv(
    OUT
    / "CG2D_D4_EBV99_feature_manifest.tsv",
    sep="\t",
    index=True
)


sample_audit.to_csv(
    OUT
    / "CG2D_D4_sample_harmonization_audit.tsv",
    sep="\t",
    index=False
)


zero_gene_table.to_csv(
    OUT
    / "CG2D_D4_zero_expression_locked_genes.tsv",
    sep="\t",
    index=False
)


# ======================================================================
# 17. HASH FINAL OBJECTS
# ======================================================================

hash_rows = []


for label, path in [
    (
        "input_primary_QC_H5AD",
        H5
    ),
    (
        "locked_Stage1_gene_list",
        LOCKED
    ),
    (
        "CG2D_D2_mapping",
        MAP
    ),
    (
        "CG2D_D3_corrected_provenance",
        PROV
    ),
    (
        "output_locked21490_host_H5AD",
        HOST_H5
    ),
    (
        "output_EBV99_H5AD",
        EBV_H5
    ),
]:

    hash_rows.append({
        "object":
            label,

        "path":
            str(path),

        "sha256":
            sha256(path)
    })


hash_table = pd.DataFrame(
    hash_rows
)


hash_table.to_csv(
    OUT
    / "CG2D_D4_provenance_SHA256.tsv",
    sep="\t",
    index=False
)


with open(
    OUT
    / "CG2D_D4_GSE282400_locked21490_host_raw_counts.h5ad.sha256",
    "w"
) as fh:

    fh.write(
        sha256(
            HOST_H5
        )
        +
        "  "
        +
        str(
            HOST_H5
        )
        +
        "\n"
    )


with open(
    OUT
    / "CG2D_D4_GSE282400_EBV99_raw_counts.h5ad.sha256",
    "w"
) as fh:

    fh.write(
        sha256(
            EBV_H5
        )
        +
        "  "
        +
        str(
            EBV_H5
        )
        +
        "\n"
    )


# ======================================================================
# 18. FINAL SUMMARY
# ======================================================================

summary = {
    "status":
        "PASS",

    "dataset":
        "GSE282400",

    "cells":
        40097,

    "source_features":
        33637,

    "locked_host_genes":
        21490,

    "locked_host_symbols_present":
        21490,

    "locked_host_symbol_coverage":
        1.0,

    "unique_one_feature_host_symbols":
        21479,

    "multi_feature_host_symbols_summed":
        11,

    "host_source_feature_rows_used":
        21501,

    "corrected_EBV_features":
        99,

    "old_regex_EBV_features":
        56,

    "rescued_EBV_reference_features":
        43,

    "host_duplicate_count_conservation":
        True,

    "corrected_EBV_equals_prior_all_nonhuman_counts":
        True,

    "zero_expression_locked_genes":
        int(
            len(
                zero_locked
            )
        ),

    "normalization_applied":
        False,

    "model_inference_applied":
        False,

    "independence_guardrail":
        (
            "The GSE282400 host feature space was projected onto the "
            "pre-existing frozen Stage-1 21,490-gene universe. "
            "GSE282400 did not define, expand, or tune this universe."
        )
}


with open(
    OUT
    / "CG2D_D4_summary.json",
    "w"
) as fh:

    json.dump(
        summary,
        fh,
        indent=2
    )


print()
print("=" * 78)
print("13. FINAL CG2D-D4 SUMMARY")
print("=" * 78)

print(
    "Cells:",
    40097
)

print(
    "Locked host matrix:",
    X_host.shape
)

print(
    "Locked host symbol coverage:",
    "21490 / 21490"
)

print(
    "Unique mappings:",
    21479
)

print(
    "Duplicate-symbol genes summed:",
    11
)

print(
    "Source host feature rows used:",
    len(
        source_registry
    )
)

print(
    "Corrected EBV matrix:",
    X_ebv.shape
)

print(
    "Corrected EBV features:",
    99
)

print(
    "Normalization applied: NO"
)

print(
    "Model inference applied: NO"
)

print()
print(
    "CG2D_D4_HARMONIZED_HOST_AND_EBV_RAW_MATRICES_PASS"
)

PY


printf '%s\n' \
    "CG2D_D4_HARMONIZED_HOST_AND_EBV_RAW_MATRICES_PASS" \
    > "$OUT/CG2D_D4_PASS.txt"

echo
echo "========================================================================"
echo "CG2D_D4_TMUX_RUN_PASS"
echo "========================================================================"
date

