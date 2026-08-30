#!/usr/bin/env bash
set -euo pipefail

ROOT="/media/user/新增磁碟區1/EBV_virtualcell"

CG1D="$ROOT/cell_genomics_enhancement/CG1D_PCA_baseline"
CG2DC="$ROOT/cell_genomics_enhancement/CG2D_C_GSE282400_primary_QC_lock"

OUT="$ROOT/cell_genomics_enhancement/CG2D_D2_GSE282400_gene_universe_mapping"

LOCKED="$CG1D/CG1D_E_FINAL_primary_scgpt_matched_host_genes.txt"
SUMMARY1="$CG1D/CG1D_E_FINAL_gene_universe_summary.json"
H5="$CG2DC/CG2D_C_GSE282400_primary_QC_raw_counts.h5ad"

PY="$ROOT/foundation_model_v2/.venv_scgpt_runtime_py311/bin/python"

if [ ! -x "$PY" ]; then
    PY="$ROOT/foundation_model_v2/.venv_scgpt_prep/bin/python"
fi

echo "========================================================================"
echo "CELL GENOMICS ENHANCEMENT — CG2D-D2"
echo "AUTHORITATIVE 21,490-GENE MAPPING AUDIT"
echo "NO EXPRESSION TRANSFORMATION"
echo "NO NORMALIZATION"
echo "NO MODEL INFERENCE"
echo "========================================================================"
date

if [ -f "$OUT/CG2D_D2_PASS.txt" ]; then
    echo "ERROR: CG2D-D2 already locked."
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

OUT = (
    ROOT
    / "cell_genomics_enhancement"
    / "CG2D_D2_GSE282400_gene_universe_mapping"
)

LOCKED = (
    CG1D
    / "CG1D_E_FINAL_primary_scgpt_matched_host_genes.txt"
)

SUMMARY1 = (
    CG1D
    / "CG1D_E_FINAL_gene_universe_summary.json"
)

H5 = (
    CG2DC
    / "CG2D_C_GSE282400_primary_QC_raw_counts.h5ad"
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
# 1. Stage-1 source lock
# ======================================================================

print("=" * 78)
print("1. STAGE-1 AUTHORITATIVE GENE-UNIVERSE LOCK")
print("=" * 78)


with open(LOCKED) as fh:

    locked_genes = [
        line.strip()
        for line in fh
        if line.strip()
    ]


print(
    "Locked list file:",
    LOCKED
)

print(
    "Locked list SHA256:",
    sha256(LOCKED)
)

print(
    "Total rows:",
    len(locked_genes)
)

print(
    "Unique genes:",
    len(set(locked_genes))
)

print(
    "Duplicated rows:",
    len(locked_genes)
    -
    len(set(locked_genes))
)


if len(locked_genes) != 21490:

    raise RuntimeError(
        f"Locked list contains {len(locked_genes)} rows, "
        "not 21490."
    )


if len(set(locked_genes)) != 21490:

    raise RuntimeError(
        "Locked Stage-1 gene universe is not unique."
    )


with open(SUMMARY1) as fh:
    stage1_summary = json.load(fh)


print()
print(
    "Stage-1 summary:"
)

print(
    json.dumps(
        stage1_summary,
        indent=2
    )
)


# Require the known final summary counts.
summary_text = json.dumps(
    stage1_summary
)

if "21490" not in summary_text:

    raise RuntimeError(
        "Stage-1 summary does not contain locked count 21490."
    )


print()
print(
    "STAGE1_21490_SOURCE_LOCK_PASS"
)


# ======================================================================
# 2. Load GSE282400 feature metadata only
# ======================================================================

print()
print("=" * 78)
print("2. GSE282400 FILTERED OBJECT FEATURE UNIVERSE")
print("=" * 78)


adata = ad.read_h5ad(
    H5,
    backed="r"
)

print(
    "Filtered H5AD shape:",
    adata.shape
)


if adata.shape != (
    40097,
    33637
):

    raise RuntimeError(
        f"Unexpected CG2D-C shape: {adata.shape}"
    )


var = adata.var.copy()


try:
    adata.file.close()
except Exception:
    pass


required = [
    "gene_id",
    "gene_symbol",
    "feature_type",
    "is_human_ensembl",
    "is_ebv_candidate",
    "is_nonhuman_feature",
]


missing_cols = [
    c
    for c in required
    if c not in var.columns
]


if missing_cols:

    raise RuntimeError(
        f"Missing var columns: {missing_cols}"
    )


var[
    "gene_id"
] = (
    var[
        "gene_id"
    ]
    .astype(str)
)

var[
    "gene_symbol"
] = (
    var[
        "gene_symbol"
    ]
    .astype(str)
)


print(
    "Total features:",
    len(var)
)

print(
    "Human ENSG features:",
    int(
        var[
            "is_human_ensembl"
        ].astype(bool).sum()
    )
)

print(
    "Non-human features:",
    int(
        var[
            "is_nonhuman_feature"
        ].astype(bool).sum()
    )
)

print(
    "ID-aware EBV features:",
    int(
        var[
            "is_ebv_candidate"
        ].astype(bool).sum()
    )
)


# ======================================================================
# 3. Human symbol properties
# ======================================================================

print()
print("=" * 78)
print("3. HUMAN GENE-SYMBOL UNIQUENESS")
print("=" * 78)


human = var.loc[
    var[
        "is_human_ensembl"
    ].astype(bool)
].copy()


symbol_counts = (
    human[
        "gene_symbol"
    ]
    .value_counts()
)


duplicate_symbols = (
    symbol_counts[
        symbol_counts
        >
        1
    ]
)


print(
    "Human feature rows:",
    len(human)
)

print(
    "Unique human symbols:",
    human[
        "gene_symbol"
    ].nunique()
)

print(
    "Human symbols represented by >1 feature row:",
    len(
        duplicate_symbols
    )
)

print(
    "Extra feature rows caused by symbol duplication:",
    int(
        duplicate_symbols.sum()
        -
        len(duplicate_symbols)
    )
)


if len(
    duplicate_symbols
):

    duplicate_detail = (
        human.loc[
            human[
                "gene_symbol"
            ].isin(
                duplicate_symbols.index
            ),
            [
                "gene_id",
                "gene_symbol",
                "feature_type"
            ]
        ]
        .sort_values(
            [
                "gene_symbol",
                "gene_id"
            ]
        )
    )

else:

    duplicate_detail = pd.DataFrame(
        columns=[
            "gene_id",
            "gene_symbol",
            "feature_type"
        ]
    )


print()
print(
    "First duplicated-symbol rows:"
)

if len(duplicate_detail):

    print(
        duplicate_detail.head(
            100
        ).to_string(
            index=False
        )
    )

else:

    print(
        "NONE"
    )


# ======================================================================
# 4. Exact Stage1 → GSE mapping
# ======================================================================

print()
print("=" * 78)
print("4. EXACT LOCKED-21490 ↔ GSE282400 SYMBOL MAPPING")
print("=" * 78)


locked_df = pd.DataFrame({
    "locked_order":
        np.arange(
            len(locked_genes),
            dtype=int
        ),

    "gene_symbol":
        locked_genes
})


gse_symbol_to_rows = (
    human
    .groupby(
        "gene_symbol",
        sort=False
    )
    .apply(
        lambda x:
            tuple(
                x.index.astype(str)
            )
    )
    .to_dict()
)


mapping_rows = []


for order, symbol in enumerate(
    locked_genes
):

    feature_ids = (
        gse_symbol_to_rows.get(
            symbol,
            ()
        )
    )

    n = len(feature_ids)

    if n == 0:
        state = "ABSENT"

    elif n == 1:
        state = "UNIQUE_EXACT"

    else:
        state = "MULTI_FEATURE_SYMBOL"


    mapping_rows.append({
        "locked_order":
            order,

        "locked_gene_symbol":
            symbol,

        "n_GSE282400_feature_rows":
            n,

        "mapping_state":
            state,

        "GSE282400_feature_ids":
            ";".join(
                feature_ids
            )
    })


mapping = pd.DataFrame(
    mapping_rows
)


mapping_counts = (
    mapping[
        "mapping_state"
    ]
    .value_counts()
)


print(
    mapping_counts.to_string()
)


n_exact = int(
    (
        mapping[
            "mapping_state"
        ]
        ==
        "UNIQUE_EXACT"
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

n_multi = int(
    (
        mapping[
            "mapping_state"
        ]
        ==
        "MULTI_FEATURE_SYMBOL"
    ).sum()
)


print()
print(
    "Locked genes:",
    len(mapping)
)

print(
    "Unique exact mappings:",
    n_exact
)

print(
    "Absent locked genes:",
    n_absent
)

print(
    "Locked genes mapping to >1 GSE feature:",
    n_multi
)

print(
    "Exact locked-universe coverage:",
    n_exact
    /
    21490
)


# ======================================================================
# 5. Missing locked genes
# ======================================================================

print()
print("=" * 78)
print("5. LOCKED GENES ABSENT FROM GSE282400")
print("=" * 78)


absent = (
    mapping.loc[
        mapping[
            "mapping_state"
        ]
        ==
        "ABSENT"
    ]
    .copy()
)


print(
    "Absent count:",
    len(absent)
)


if len(absent):

    print(
        absent[
            "locked_gene_symbol"
        ].to_string(
            index=False
        )
    )

else:

    print(
        "NONE"
    )


# ======================================================================
# 6. Case-insensitive diagnostic for missing genes
#
# Diagnostic only — DO NOT remap by case automatically.
# ======================================================================

print()
print("=" * 78)
print("6. CASE-INSENSITIVE MISMATCH DIAGNOSTIC")
print("=" * 78)


upper_to_symbols = {}


for symbol in human[
    "gene_symbol"
].unique():

    upper_to_symbols.setdefault(
        symbol.upper(),
        []
    ).append(
        symbol
    )


case_rows = []


for symbol in absent[
    "locked_gene_symbol"
]:

    hits = upper_to_symbols.get(
        symbol.upper(),
        []
    )

    if hits:

        case_rows.append({
            "locked_gene_symbol":
                symbol,

            "GSE_case_insensitive_matches":
                ";".join(
                    sorted(hits)
                )
        })


case_diag = pd.DataFrame(
    case_rows
)


print(
    "Absent locked genes with case-insensitive GSE match:",
    len(case_diag)
)


if len(case_diag):

    print(
        case_diag.to_string(
            index=False
        )
    )

else:

    print(
        "NONE"
    )


# ======================================================================
# 7. GSE human genes outside Stage-1 universe
# ======================================================================

print()
print("=" * 78)
print("7. GSE282400 HUMAN SYMBOLS OUTSIDE LOCKED STAGE-1 UNIVERSE")
print("=" * 78)


locked_set = set(
    locked_genes
)


extra_symbols = sorted(
    set(
        human[
            "gene_symbol"
        ]
    )
    -
    locked_set
)


print(
    "Unique GSE human symbols outside locked universe:",
    len(extra_symbols)
)


# ======================================================================
# 8. EBV feature lock
# ======================================================================

print()
print("=" * 78)
print("8. AUTHORITATIVE EBV FEATURE SET")
print("=" * 78)


ebv = var.loc[
    var[
        "is_ebv_candidate"
    ].astype(bool),
    [
        "gene_id",
        "gene_symbol",
        "feature_type"
    ]
].copy()


print(
    "EBV feature rows:",
    len(ebv)
)


print(
    ebv.to_string(
        index=False
    )
)


if len(ebv) != 56:

    raise RuntimeError(
        f"Expected 56 ID-aware EBV features; "
        f"found {len(ebv)}"
    )


# ======================================================================
# 9. Non-human but non-EBV features
# ======================================================================

print()
print("=" * 78)
print("9. NON-HUMAN FEATURES NOT CLASSIFIED AS EBV")
print("=" * 78)


other_nonhuman = var.loc[
    (
        var[
            "is_nonhuman_feature"
        ].astype(bool)
    )
    &
    (
        ~var[
            "is_ebv_candidate"
        ].astype(bool)
    ),
    [
        "gene_id",
        "gene_symbol",
        "feature_type"
    ]
].copy()


print(
    "Count:",
    len(other_nonhuman)
)

print(
    other_nonhuman.to_string(
        index=False
    )
)


# ======================================================================
# 10. Feature type distributions
# ======================================================================

print()
print("=" * 78)
print("10. FEATURE TYPE DISTRIBUTION")
print("=" * 78)


feature_type_counts = (
    var[
        "feature_type"
    ]
    .value_counts(
        dropna=False
    )
    .rename_axis(
        "feature_type"
    )
    .reset_index(
        name="n_features"
    )
)


print(
    feature_type_counts.to_string(
        index=False
    )
)


# ======================================================================
# 11. Save audit artifacts
# ======================================================================

mapping.to_csv(
    OUT
    / "CG2D_D2_locked21490_to_GSE282400_mapping.tsv.gz",
    sep="\t",
    index=False,
    compression="gzip"
)


absent.to_csv(
    OUT
    / "CG2D_D2_locked21490_absent_genes.tsv",
    sep="\t",
    index=False
)


duplicate_detail.to_csv(
    OUT
    / "CG2D_D2_GSE282400_duplicate_human_symbols.tsv",
    sep="\t",
    index=False
)


case_diag.to_csv(
    OUT
    / "CG2D_D2_case_insensitive_diagnostic.tsv",
    sep="\t",
    index=False
)


pd.DataFrame({
    "gene_symbol":
        extra_symbols
}).to_csv(
    OUT
    / "CG2D_D2_GSE282400_extra_human_symbols.tsv.gz",
    sep="\t",
    index=False,
    compression="gzip"
)


ebv.to_csv(
    OUT
    / "CG2D_D2_locked_EBV_features.tsv",
    sep="\t",
    index=False
)


other_nonhuman.to_csv(
    OUT
    / "CG2D_D2_other_nonhuman_features.tsv",
    sep="\t",
    index=False
)


feature_type_counts.to_csv(
    OUT
    / "CG2D_D2_feature_type_counts.tsv",
    sep="\t",
    index=False
)


source_hashes = pd.DataFrame([
    {
        "source":
            "Stage1_locked_21490_gene_list",

        "path":
            str(LOCKED),

        "sha256":
            sha256(LOCKED),
    },
    {
        "source":
            "CG2D_C_filtered_raw_H5AD",

        "path":
            str(H5),

        "sha256":
            sha256(H5),
    }
])


source_hashes.to_csv(
    OUT
    / "CG2D_D2_source_SHA256.tsv",
    sep="\t",
    index=False
)


summary = {
    "status":
        "PASS",

    "stage1_locked_genes":
        21490,

    "stage1_locked_unique_genes":
        len(
            set(
                locked_genes
            )
        ),

    "GSE282400_cells_after_primary_QC":
        40097,

    "GSE282400_total_features":
        33637,

    "GSE282400_human_ENSG_features":
        int(
            var[
                "is_human_ensembl"
            ].astype(bool).sum()
        ),

    "GSE282400_unique_human_symbols":
        int(
            human[
                "gene_symbol"
            ].nunique()
        ),

    "GSE282400_duplicate_human_symbols":
        int(
            len(
                duplicate_symbols
            )
        ),

    "locked_unique_exact_matches":
        n_exact,

    "locked_absent":
        n_absent,

    "locked_multi_feature_symbol":
        n_multi,

    "locked_exact_coverage_fraction":
        float(
            n_exact
            /
            21490
        ),

    "case_insensitive_only_matches":
        int(
            len(
                case_diag
            )
        ),

    "GSE_human_symbols_outside_locked_universe":
        int(
            len(
                extra_symbols
            )
        ),

    "EBV_features":
        int(
            len(
                ebv
            )
        ),

    "other_nonhuman_features":
        int(
            len(
                other_nonhuman
            )
        ),

    "transformation_applied":
        False,

    "normalization_applied":
        False,

    "model_inference_applied":
        False,

    "guardrail":
        (
            "GSE282400 does not define or modify the Stage-1 "
            "21,490-gene universe. Mapping is audited against the "
            "pre-existing locked Stage-1 list."
        )
}


with open(
    OUT
    / "CG2D_D2_summary.json",
    "w"
) as fh:

    json.dump(
        summary,
        fh,
        indent=2
    )


print()
print("=" * 78)
print("11. FINAL CG2D-D2 SUMMARY")
print("=" * 78)

print(
    "Locked Stage-1 genes:",
    21490
)

print(
    "Unique exact mappings:",
    n_exact
)

print(
    "Absent locked genes:",
    n_absent
)

print(
    "Multi-feature mappings:",
    n_multi
)

print(
    "Exact coverage fraction:",
    n_exact / 21490
)

print(
    "GSE duplicate human symbols:",
    len(duplicate_symbols)
)

print(
    "Case-insensitive-only diagnostic matches:",
    len(case_diag)
)

print(
    "EBV features:",
    len(ebv)
)

print(
    "Other non-human features:",
    len(other_nonhuman)
)

print()
print(
    "NO EXPRESSION VALUES WERE TRANSFORMED."
)

print(
    "NO NORMALIZATION WAS PERFORMED."
)

print(
    "NO MODEL INFERENCE WAS PERFORMED."
)

print()
print(
    "CG2D_D2_GENE_UNIVERSE_MAPPING_AUDIT_PASS"
)

PY


printf '%s\n' \
    "CG2D_D2_GENE_UNIVERSE_MAPPING_AUDIT_PASS" \
    > "$OUT/CG2D_D2_PASS.txt"

echo
echo "========================================================================"
echo "CG2D_D2_TMUX_RUN_PASS"
echo "========================================================================"
date

