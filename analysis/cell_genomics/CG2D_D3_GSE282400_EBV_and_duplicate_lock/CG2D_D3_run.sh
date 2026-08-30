#!/usr/bin/env bash
set -euo pipefail

ROOT="/media/user/新增磁碟區1/EBV_virtualcell"

CG2DC="$ROOT/cell_genomics_enhancement/CG2D_C_GSE282400_primary_QC_lock"
CG2DD2="$ROOT/cell_genomics_enhancement/CG2D_D2_GSE282400_gene_universe_mapping"

OUT="$ROOT/cell_genomics_enhancement/CG2D_D3_GSE282400_EBV_and_duplicate_lock"

H5="$CG2DC/CG2D_C_GSE282400_primary_QC_raw_counts.h5ad"
MAP="$CG2DD2/CG2D_D2_locked21490_to_GSE282400_mapping.tsv.gz"

PY="$ROOT/foundation_model_v2/.venv_scgpt_runtime_py311/bin/python"

if [ ! -x "$PY" ]; then
    PY="$ROOT/foundation_model_v2/.venv_scgpt_prep/bin/python"
fi

echo "========================================================================"
echo "CELL GENOMICS ENHANCEMENT — CG2D-D3"
echo "ID-BASED EBV PROVENANCE + MULTI-FEATURE HOST LOCK"
echo "NO EXPRESSION TRANSFORMATION"
echo "NO NORMALIZATION"
echo "NO MODEL INFERENCE"
echo "========================================================================"
date

if [ -f "$OUT/CG2D_D3_PASS.txt" ]; then
    echo "ERROR: CG2D-D3 already locked."
    exit 22
fi


"$PY" - <<'PY'

from pathlib import Path
import hashlib
import json

import anndata as ad
import numpy as np
import pandas as pd


ROOT = Path(
    "/media/user/新增磁碟區1/EBV_virtualcell"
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

OUT = (
    ROOT
    / "cell_genomics_enhancement"
    / "CG2D_D3_GSE282400_EBV_and_duplicate_lock"
)

H5 = (
    CG2DC
    / "CG2D_C_GSE282400_primary_QC_raw_counts.h5ad"
)

MAP = (
    CG2DD2
    / "CG2D_D2_locked21490_to_GSE282400_mapping.tsv.gz"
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
# 1. Read feature provenance
# ======================================================================

print("=" * 78)
print("1. INPUT FEATURE PROVENANCE")
print("=" * 78)


adata = ad.read_h5ad(
    H5,
    backed="r"
)

print(
    "H5AD shape:",
    adata.shape
)


if adata.shape != (
    40097,
    33637
):

    raise RuntimeError(
        f"Unexpected H5AD shape: {adata.shape}"
    )


var = adata.var.copy()


try:
    adata.file.close()
except Exception:
    pass


var["gene_id"] = (
    var["gene_id"]
    .astype(str)
)

var["gene_symbol"] = (
    var["gene_symbol"]
    .astype(str)
)


print(
    "Total features:",
    len(var)
)

print(
    "Previously human ENSG:",
    int(
        var[
            "is_human_ensembl"
        ].astype(bool).sum()
    )
)

print(
    "Previously non-human:",
    int(
        var[
            "is_nonhuman_feature"
        ].astype(bool).sum()
    )
)

print(
    "Previously regex-called EBV:",
    int(
        var[
            "is_ebv_candidate"
        ].astype(bool).sum()
    )
)


# ======================================================================
# 2. Correct EBV classification using feature IDs
#
# GEO feature IDs themselves encode the reference provenance:
#
#   gene-HHV4_...
#   rna-NC_007605.1:...
#   id-NC_007605.1:...
#
# This avoids gene-name false positives such as human EBNA1BP2 and
# also rescues legitimate viral genes omitted by the earlier regex.
# ======================================================================

print()
print("=" * 78)
print("2. ID-BASED EBV CLASSIFICATION")
print("=" * 78)


gid = var[
    "gene_id"
].astype(str)


is_hhv4_id = (
    gid.str.startswith(
        "gene-HHV4_",
        na=False
    )
)


is_nc007605_id = (
    gid.str.contains(
        "NC_007605.1",
        regex=False,
        na=False
    )
)


var[
    "is_EBV_by_reference_id"
] = (
    is_hhv4_id
    |
    is_nc007605_id
)


var[
    "is_human_by_ENSG"
] = (
    gid.str.startswith(
        "ENSG",
        na=False
    )
)


n_ebv = int(
    var[
        "is_EBV_by_reference_id"
    ].sum()
)

n_human = int(
    var[
        "is_human_by_ENSG"
    ].sum()
)


print(
    "Human ENSG features:",
    n_human
)

print(
    "EBV-by-reference-ID features:",
    n_ebv
)

print(
    "Human + EBV:",
    n_human + n_ebv
)

print(
    "Total features:",
    len(var)
)


# No feature may simultaneously be human ENSG and EBV-reference.
overlap = (
    var[
        "is_human_by_ENSG"
    ]
    &
    var[
        "is_EBV_by_reference_id"
    ]
)


print(
    "Human/EBV classification overlap:",
    int(
        overlap.sum()
    )
)


if overlap.any():

    raise RuntimeError(
        "Feature classified simultaneously as human ENSG and EBV."
    )


# Features not accounted for by either provenance class.
unclassified = var.loc[
    ~var[
        "is_human_by_ENSG"
    ]
    &
    ~var[
        "is_EBV_by_reference_id"
    ],
    [
        "gene_id",
        "gene_symbol",
        "feature_type"
    ]
].copy()


print(
    "Features unclassified after ID-based provenance:",
    len(unclassified)
)


if len(unclassified):

    print(
        unclassified.to_string(
            index=False
        )
    )


# We expect the complete 33,637-feature universe to partition into
# human ENSG + EBV-reference features.
if (
    n_human
    +
    n_ebv
    !=
    len(var)
):

    raise RuntimeError(
        "Human + EBV provenance does not account for all features."
    )


print()
print(
    "COMPLETE_HUMAN_EBV_FEATURE_PARTITION_PASS"
)


# ======================================================================
# 3. Compare old regex classification to corrected classification
# ======================================================================

print()
print("=" * 78)
print("3. PREVIOUS REGEX VS CORRECTED ID-BASED EBV SET")
print("=" * 78)


old = (
    var[
        "is_ebv_candidate"
    ]
    .astype(bool)
)


new = (
    var[
        "is_EBV_by_reference_id"
    ]
    .astype(bool)
)


rescued = var.loc[
    new
    &
    ~old,
    [
        "gene_id",
        "gene_symbol",
        "feature_type"
    ]
].copy()


old_false_positive = var.loc[
    old
    &
    ~new,
    [
        "gene_id",
        "gene_symbol",
        "feature_type"
    ]
].copy()


print(
    "Previous regex EBV count:",
    int(
        old.sum()
    )
)

print(
    "Corrected ID-based EBV count:",
    int(
        new.sum()
    )
)

print(
    "EBV features rescued by reference ID:",
    len(rescued)
)

print(
    "Old regex positives rejected by reference ID:",
    len(old_false_positive)
)


print()
print(
    "RESCUED EBV FEATURES:"
)

print(
    rescued.to_string(
        index=False
    )
)


print()
print(
    "REJECTED OLD REGEX POSITIVES:"
)

if len(old_false_positive):

    print(
        old_false_positive.to_string(
            index=False
        )
    )

else:

    print(
        "NONE"
    )


# ======================================================================
# 4. Human EBNA1BP2 guardrail
# ======================================================================

print()
print("=" * 78)
print("4. EBNA1BP2 HUMAN FALSE-POSITIVE GUARDRAIL")
print("=" * 78)


ebna1bp2 = var.loc[
    var[
        "gene_symbol"
    ].eq(
        "EBNA1BP2"
    ),
    [
        "gene_id",
        "gene_symbol",
        "is_human_by_ENSG",
        "is_EBV_by_reference_id"
    ]
]


print(
    ebna1bp2.to_string(
        index=False
    )
)


if len(ebna1bp2) != 1:

    raise RuntimeError(
        "Expected exactly one EBNA1BP2 human feature."
    )


if not bool(
    ebna1bp2[
        "is_human_by_ENSG"
    ].iloc[0]
):

    raise RuntimeError(
        "EBNA1BP2 not classified as human."
    )


if bool(
    ebna1bp2[
        "is_EBV_by_reference_id"
    ].iloc[0]
):

    raise RuntimeError(
        "EBNA1BP2 incorrectly classified as EBV."
    )


print(
    "EBNA1BP2_HOST_CLASSIFICATION_PASS"
)


# ======================================================================
# 5. Authoritative corrected EBV list
# ======================================================================

print()
print("=" * 78)
print("5. CORRECTED AUTHORITATIVE EBV FEATURE LIST")
print("=" * 78)


ebv = var.loc[
    var[
        "is_EBV_by_reference_id"
    ],
    [
        "gene_id",
        "gene_symbol",
        "feature_type"
    ]
].copy()


print(
    "Corrected EBV feature rows:",
    len(ebv)
)

print(
    ebv.to_string(
        index=False
    )
)


# ======================================================================
# 6. Locked 21,490 mapping coverage correction
# ======================================================================

print()
print("=" * 78)
print("6. LOCKED HOST-UNIVERSE COVERAGE")
print("=" * 78)


mapping = pd.read_csv(
    MAP,
    sep="\t"
)


if len(mapping) != 21490:

    raise RuntimeError(
        f"Expected 21490 mapping rows; found {len(mapping)}"
    )


state_counts = (
    mapping[
        "mapping_state"
    ]
    .value_counts()
)


print(
    state_counts.to_string()
)


n_unique = int(
    (
        mapping[
            "mapping_state"
        ]
        ==
        "UNIQUE_EXACT"
    ).sum()
)

n_multi = int(
    (
        mapping[
            "mapping_state"
        ]
        ==
        "MULTI_FEATURE_SYMBOL"
    ).sum()
)

n_absent = int(
    (
        mapping[
            "mapping_state"
        ]
        ==
        "ABSENT"
    ).sum()
)


n_present_symbols = (
    n_unique
    +
    n_multi
)


print()
print(
    "Unique one-feature mappings:",
    n_unique
)

print(
    "Multi-feature mappings:",
    n_multi
)

print(
    "Absent locked symbols:",
    n_absent
)

print(
    "Locked symbols represented in GSE282400:",
    n_present_symbols
)

print(
    "Effective symbol coverage:",
    n_present_symbols / 21490
)


if n_present_symbols != 21490:

    raise RuntimeError(
        "Not all locked Stage-1 symbols are represented."
    )


if n_absent != 0:

    raise RuntimeError(
        "Locked Stage-1 symbols are absent."
    )


print(
    "LOCKED_21490_SYMBOL_COVERAGE_100_PERCENT_PASS"
)


# ======================================================================
# 7. Inspect the 11 multi-feature locked host genes
# ======================================================================

print()
print("=" * 78)
print("7. LOCKED HOST SYMBOLS WITH MULTIPLE GSE FEATURE ROWS")
print("=" * 78)


multi = mapping.loc[
    mapping[
        "mapping_state"
    ]
    ==
    "MULTI_FEATURE_SYMBOL"
].copy()


if len(multi) != 11:

    raise RuntimeError(
        f"Expected 11 multi-feature locked symbols; "
        f"found {len(multi)}"
    )


detail_rows = []


for _, row in multi.iterrows():

    symbol = str(
        row[
            "locked_gene_symbol"
        ]
    )

    hits = var.loc[
        (
            var[
                "gene_symbol"
            ]
            ==
            symbol
        )
        &
        (
            var[
                "is_human_by_ENSG"
            ]
        ),
        [
            "gene_id",
            "gene_symbol",
            "feature_type"
        ]
    ].copy()


    if len(hits) < 2:

        raise RuntimeError(
            f"{symbol}: mapping says multi-feature but "
            f"found only {len(hits)} human rows."
        )


    for feature_id, hit in hits.iterrows():

        detail_rows.append({
            "locked_order":
                int(
                    row[
                        "locked_order"
                    ]
                ),

            "locked_gene_symbol":
                symbol,

            "GSE_feature_var_index":
                str(
                    feature_id
                ),

            "gene_id":
                str(
                    hit[
                        "gene_id"
                    ]
                ),

            "feature_type":
                str(
                    hit[
                        "feature_type"
                    ]
                ),
        })


multi_detail = pd.DataFrame(
    detail_rows
)


print(
    multi_detail.to_string(
        index=False
    )
)


print()
print(
    "Multi-feature locked symbols:",
    multi[
        "locked_gene_symbol"
    ].tolist()
)


# ======================================================================
# 8. Deterministic next-step aggregation policy
#
# IMPORTANT:
# No aggregation is performed here.
#
# Stage-1 feature space has exactly one coordinate per gene symbol.
# Therefore, when a GSE dataset contains multiple Ensembl feature rows
# with the same locked symbol, the raw integer counts must be SUMMED
# across those rows to create that one symbol-level coordinate.
#
# We do NOT choose one Ensembl row arbitrarily.
# ======================================================================

print()
print("=" * 78)
print("8. LOCKED DUPLICATE-HOST HANDLING POLICY")
print("=" * 78)


aggregation_policy = (
    "For each of the 11 locked Stage-1 gene symbols represented by "
    "multiple GSE282400 human Ensembl feature rows, sum the raw integer "
    "counts across all corresponding rows to produce exactly one "
    "symbol-level coordinate. Unique mappings are copied unchanged. "
    "No feature is selected based on expression magnitude or outcome."
)


print(
    aggregation_policy
)

print()
print(
    "NO AGGREGATION HAS BEEN PERFORMED IN CG2D-D3."
)

print(
    "POLICY_ONLY_LOCK_PASS"
)


# ======================================================================
# 9. Write corrected provenance artifacts
# ======================================================================

corrected_manifest = var[
    [
        "gene_id",
        "gene_symbol",
        "feature_type",
        "is_human_by_ENSG",
        "is_EBV_by_reference_id"
    ]
].copy()


corrected_manifest.to_csv(
    OUT
    / "CG2D_D3_corrected_feature_provenance.tsv.gz",
    sep="\t",
    index=True,
    compression="gzip"
)


ebv.to_csv(
    OUT
    / "CG2D_D3_authoritative_EBV_features.tsv",
    sep="\t",
    index=False
)


rescued.to_csv(
    OUT
    / "CG2D_D3_EBV_features_rescued_from_regex.tsv",
    sep="\t",
    index=False
)


old_false_positive.to_csv(
    OUT
    / "CG2D_D3_old_regex_false_positive_EBV.tsv",
    sep="\t",
    index=False
)


multi.to_csv(
    OUT
    / "CG2D_D3_locked_multifeature_symbols.tsv",
    sep="\t",
    index=False
)


multi_detail.to_csv(
    OUT
    / "CG2D_D3_locked_multifeature_symbol_detail.tsv",
    sep="\t",
    index=False
)


with open(
    OUT
    / "CG2D_D3_duplicate_aggregation_policy.txt",
    "w"
) as fh:

    fh.write(
        aggregation_policy
        +
        "\n"
    )


source_hashes = pd.DataFrame([
    {
        "source":
            "CG2D_C_filtered_raw_H5AD",

        "path":
            str(H5),

        "sha256":
            sha256(H5)
    },
    {
        "source":
            "CG2D_D2_locked21490_mapping",

        "path":
            str(MAP),

        "sha256":
            sha256(MAP)
    }
])


source_hashes.to_csv(
    OUT
    / "CG2D_D3_source_SHA256.tsv",
    sep="\t",
    index=False
)


summary = {
    "status":
        "PASS",

    "total_features":
        int(
            len(var)
        ),

    "human_ENSG_features":
        n_human,

    "corrected_EBV_reference_features":
        n_ebv,

    "previous_regex_EBV_features":
        int(
            old.sum()
        ),

    "EBV_features_rescued_by_reference_ID":
        int(
            len(rescued)
        ),

    "old_regex_EBV_false_positives":
        int(
            len(old_false_positive)
        ),

    "unclassified_features_after_human_EBV_partition":
        int(
            len(unclassified)
        ),

    "EBNA1BP2":
        "human host; not EBV",

    "stage1_locked_symbols":
        21490,

    "unique_one_feature_locked_symbols":
        n_unique,

    "multi_feature_locked_symbols":
        n_multi,

    "absent_locked_symbols":
        n_absent,

    "effective_locked_symbol_coverage":
        float(
            n_present_symbols / 21490
        ),

    "duplicate_handling_policy":
        aggregation_policy,

    "expression_transformation_applied":
        False,

    "normalization_applied":
        False,

    "model_inference_applied":
        False,

    "supersession_note":
        (
            "CG2D-D3 supersedes the EBV feature classification "
            "reported in CG2D-D2. The CG2D-D2 host-gene mapping "
            "results remain valid."
        )
}


with open(
    OUT
    / "CG2D_D3_summary.json",
    "w"
) as fh:

    json.dump(
        summary,
        fh,
        indent=2
    )


print()
print("=" * 78)
print("9. FINAL CG2D-D3 SUMMARY")
print("=" * 78)

print(
    "Total features:",
    len(var)
)

print(
    "Human ENSG features:",
    n_human
)

print(
    "Corrected EBV features:",
    n_ebv
)

print(
    "EBV features rescued from old regex:",
    len(rescued)
)

print(
    "Unclassified features:",
    len(unclassified)
)

print(
    "Locked Stage-1 symbols represented:",
    n_present_symbols,
    "/ 21490"
)

print(
    "Locked multi-feature symbols:",
    n_multi
)

print(
    "Effective Stage-1 symbol coverage:",
    n_present_symbols / 21490
)

print()
print(
    "CG2D_D3_EBV_PROVENANCE_AND_DUPLICATE_POLICY_LOCK_PASS"
)

PY


printf '%s\n' \
    "CG2D_D3_EBV_PROVENANCE_AND_DUPLICATE_POLICY_LOCK_PASS" \
    > "$OUT/CG2D_D3_PASS.txt"

echo
echo "========================================================================"
echo "CG2D_D3_TMUX_RUN_PASS"
echo "========================================================================"
date

