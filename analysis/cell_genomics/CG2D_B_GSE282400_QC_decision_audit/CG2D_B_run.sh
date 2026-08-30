#!/usr/bin/env bash
set -euo pipefail

ROOT="/media/user/新增磁碟區1/EBV_virtualcell"

CG2DA="$ROOT/cell_genomics_enhancement/CG2D_A_GSE282400_raw_QC_unfiltered_h5ad"
OUT="$ROOT/cell_genomics_enhancement/CG2D_B_GSE282400_QC_decision_audit"

H5="$CG2DA/CG2D_A_GSE282400_unfiltered_raw_counts.h5ad"

PY="$ROOT/foundation_model_v2/.venv_scgpt_runtime_py311/bin/python"

if [ ! -x "$PY" ]; then
    PY="$ROOT/foundation_model_v2/.venv_scgpt_prep/bin/python"
fi

echo "========================================================================"
echo "CELL GENOMICS ENHANCEMENT — CG2D-B"
echo "QC-THRESHOLD DECISION AUDIT"
echo "NO CELLS WILL BE FILTERED"
echo "========================================================================"
date

if [ -f "$OUT/CG2D_B_PASS.txt" ]; then
    echo "ERROR: CG2D-B already locked."
    exit 22
fi


"$PY" - <<'PY'

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd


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
    / "CG2D_B_GSE282400_QC_decision_audit"
)

H5 = (
    CG2DA
    / "CG2D_A_GSE282400_unfiltered_raw_counts.h5ad"
)


# ======================================================================
# Load metadata only
# ======================================================================

adata = ad.read_h5ad(
    H5,
    backed="r"
)

obs = adata.obs.copy()

try:
    adata.file.close()
except Exception:
    pass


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
    x for x in required
    if x not in obs.columns
]

if missing:
    raise RuntimeError(
        f"Missing required QC columns: {missing}"
    )


print("=" * 78)
print("1. INPUT")
print("=" * 78)

print(
    "Cells:",
    len(obs)
)

print(
    "Samples:",
    obs["gsm"].nunique()
)

if len(obs) != 41309:
    raise RuntimeError(
        f"Expected 41309 cells; found {len(obs)}"
    )

if obs["gsm"].nunique() != 7:
    raise RuntimeError(
        "Expected seven sample libraries."
    )


# ======================================================================
# QC relationships
# ======================================================================

print()
print("=" * 78)
print("2. RELATIONSHIP BETWEEN MITOCHONDRIAL LOAD AND CELL COMPLEXITY")
print("=" * 78)


relationship_rows = []

for keys, g in obs.groupby(
    [
        "gsm",
        "title",
        "genotype"
    ],
    observed=True
):

    gsm, title, genotype = keys

    mt = g[
        "pct_counts_mt"
    ].astype(float)

    genes = g[
        "n_genes_by_counts"
    ].astype(float)

    counts = g[
        "total_counts"
    ].astype(float)


    row = {
        "gsm":
            gsm,

        "title":
            title,

        "genotype":
            genotype,

        "n_cells":
            len(g),

        "spearman_mt_vs_genes":
            mt.corr(
                genes,
                method="spearman"
            ),

        "spearman_mt_vs_counts":
            mt.corr(
                counts,
                method="spearman"
            ),
    }


    for mt_cut in [
        20,
        30,
        40,
        50,
        75
    ]:

        high_mt = (
            mt
            >
            mt_cut
        )

        row[
            f"n_mt_gt_{mt_cut}"
        ] = int(
            high_mt.sum()
        )

        row[
            f"pct_mt_gt_{mt_cut}"
        ] = float(
            100
            *
            high_mt.mean()
        )


        if high_mt.any():

            row[
                f"median_genes_mt_gt_{mt_cut}"
            ] = float(
                genes[
                    high_mt
                ].median()
            )

            row[
                f"median_counts_mt_gt_{mt_cut}"
            ] = float(
                counts[
                    high_mt
                ].median()
            )

        else:

            row[
                f"median_genes_mt_gt_{mt_cut}"
            ] = np.nan

            row[
                f"median_counts_mt_gt_{mt_cut}"
            ] = np.nan


    relationship_rows.append(
        row
    )


relationship = pd.DataFrame(
    relationship_rows
)


cols = [
    "gsm",
    "title",
    "genotype",
    "n_cells",
    "spearman_mt_vs_genes",
    "spearman_mt_vs_counts",
    "pct_mt_gt_20",
    "pct_mt_gt_30",
    "pct_mt_gt_40",
    "pct_mt_gt_50",
    "pct_mt_gt_75",
]


print(
    relationship[
        cols
    ].to_string(
        index=False,
        float_format=lambda x:
            f"{x:.3f}"
    )
)


# ======================================================================
# Low-complexity overlap
# ======================================================================

print()
print("=" * 78)
print("3. HIGH-MITO / LOW-COMPLEXITY OVERLAP")
print("=" * 78)


overlap_rows = []


for keys, g in obs.groupby(
    [
        "gsm",
        "title",
        "genotype"
    ],
    observed=True
):

    gsm, title, genotype = keys

    genes = (
        g[
            "n_genes_by_counts"
        ]
        .astype(float)
    )

    counts = (
        g[
            "total_counts"
        ]
        .astype(float)
    )

    mt = (
        g[
            "pct_counts_mt"
        ]
        .astype(float)
    )


    low200 = genes < 200
    low300 = genes < 300
    low500 = genes < 500

    count500 = counts < 500
    count1000 = counts < 1000

    mt20 = mt > 20
    mt30 = mt > 30
    mt40 = mt > 40
    mt50 = mt > 50


    overlap_rows.append({
        "gsm":
            gsm,

        "title":
            title,

        "genotype":
            genotype,

        "n_cells":
            len(g),

        "pct_genes_lt_200":
            100 * low200.mean(),

        "pct_genes_lt_300":
            100 * low300.mean(),

        "pct_genes_lt_500":
            100 * low500.mean(),

        "pct_counts_lt_500":
            100 * count500.mean(),

        "pct_counts_lt_1000":
            100 * count1000.mean(),

        "pct_mt_gt20":
            100 * mt20.mean(),

        "pct_mt_gt30":
            100 * mt30.mean(),

        "pct_mt_gt40":
            100 * mt40.mean(),

        "pct_mt_gt50":
            100 * mt50.mean(),

        "pct_mt_gt20_AND_genes_lt300":
            100 * (
                mt20
                &
                low300
            ).mean(),

        "pct_mt_gt30_AND_genes_lt300":
            100 * (
                mt30
                &
                low300
            ).mean(),

        "pct_mt_gt40_AND_genes_lt300":
            100 * (
                mt40
                &
                low300
            ).mean(),

        "pct_mt_gt50_AND_genes_lt300":
            100 * (
                mt50
                &
                low300
            ).mean(),

        "pct_mt_gt20_AND_genes_ge500":
            100 * (
                mt20
                &
                ~low500
            ).mean(),

        "pct_mt_gt30_AND_genes_ge500":
            100 * (
                mt30
                &
                ~low500
            ).mean(),

        "pct_mt_gt40_AND_genes_ge500":
            100 * (
                mt40
                &
                ~low500
            ).mean(),
    })


overlap = pd.DataFrame(
    overlap_rows
)


print(
    overlap.to_string(
        index=False,
        float_format=lambda x:
            f"{x:.3f}"
    )
)


# ======================================================================
# Pre-specified global candidate filters
#
# IMPORTANT:
# None of these use WT/LPKO response, EBV abundance, embeddings,
# differential expression, or any biological outcome.
# ======================================================================

print()
print("=" * 78)
print("4. PRE-SPECIFIED OUTCOME-BLIND QC RULES")
print("=" * 78)


rules = {
    "R0_no_filter":
        np.ones(
            len(obs),
            dtype=bool
        ),

    "R1_complexity_only_200genes_500UMI":
        (
            (
                obs[
                    "n_genes_by_counts"
                ].astype(float)
                >=
                200
            )
            &
            (
                obs[
                    "total_counts"
                ].astype(float)
                >=
                500
            )
        ),

    "R2_complexity_only_300genes_500UMI":
        (
            (
                obs[
                    "n_genes_by_counts"
                ].astype(float)
                >=
                300
            )
            &
            (
                obs[
                    "total_counts"
                ].astype(float)
                >=
                500
            )
        ),

    "R3_300genes_500UMI_mt50":
        (
            (
                obs[
                    "n_genes_by_counts"
                ].astype(float)
                >=
                300
            )
            &
            (
                obs[
                    "total_counts"
                ].astype(float)
                >=
                500
            )
            &
            (
                obs[
                    "pct_counts_mt"
                ].astype(float)
                <=
                50
            )
        ),

    "R4_300genes_500UMI_mt40":
        (
            (
                obs[
                    "n_genes_by_counts"
                ].astype(float)
                >=
                300
            )
            &
            (
                obs[
                    "total_counts"
                ].astype(float)
                >=
                500
            )
            &
            (
                obs[
                    "pct_counts_mt"
                ].astype(float)
                <=
                40
            )
        ),

    "R5_300genes_500UMI_mt30":
        (
            (
                obs[
                    "n_genes_by_counts"
                ].astype(float)
                >=
                300
            )
            &
            (
                obs[
                    "total_counts"
                ].astype(float)
                >=
                500
            )
            &
            (
                obs[
                    "pct_counts_mt"
                ].astype(float)
                <=
                30
            )
        ),

    "R6_300genes_500UMI_mt20":
        (
            (
                obs[
                    "n_genes_by_counts"
                ].astype(float)
                >=
                300
            )
            &
            (
                obs[
                    "total_counts"
                ].astype(float)
                >=
                500
            )
            &
            (
                obs[
                    "pct_counts_mt"
                ].astype(float)
                <=
                20
            )
        ),
}


retention_rows = []


for rule_name, keep in rules.items():

    temp = obs[
        [
            "gsm",
            "title",
            "genotype"
        ]
    ].copy()

    temp[
        "keep"
    ] = keep


    for keys, g in temp.groupby(
        [
            "gsm",
            "title",
            "genotype"
        ],
        observed=True
    ):

        gsm, title, genotype = keys

        n_total = len(g)

        n_keep = int(
            g[
                "keep"
            ].sum()
        )


        retention_rows.append({
            "rule":
                rule_name,

            "gsm":
                gsm,

            "title":
                title,

            "genotype":
                genotype,

            "n_total":
                n_total,

            "n_keep":
                n_keep,

            "n_remove":
                n_total
                -
                n_keep,

            "retained_pct":
                100
                *
                n_keep
                /
                n_total
        })


retention = pd.DataFrame(
    retention_rows
)


pivot = retention.pivot(
    index=[
        "gsm",
        "title",
        "genotype"
    ],
    columns="rule",
    values="retained_pct"
).reset_index()


print(
    pivot.to_string(
        index=False,
        float_format=lambda x:
            f"{x:.2f}"
    )
)


# ======================================================================
# Sample-specific robust diagnostics
#
# These are DIAGNOSTIC ONLY and are not yet the chosen rule.
# ======================================================================

print()
print("=" * 78)
print("5. SAMPLE-SPECIFIC ROBUST OUTLIER DIAGNOSTICS")
print("=" * 78)


robust_rows = []


for keys, g in obs.groupby(
    [
        "gsm",
        "title",
        "genotype"
    ],
    observed=True
):

    gsm, title, genotype = keys

    log_counts = np.log10(
        g[
            "total_counts"
        ].astype(float)
        +
        1
    )

    log_genes = np.log10(
        g[
            "n_genes_by_counts"
        ].astype(float)
        +
        1
    )

    mt = (
        g[
            "pct_counts_mt"
        ]
        .astype(float)
    )


    def median_mad(x):

        med = float(
            np.median(x)
        )

        mad = float(
            np.median(
                np.abs(
                    x
                    -
                    med
                )
            )
        )

        return med, mad


    c_med, c_mad = median_mad(
        log_counts
    )

    g_med, g_mad = median_mad(
        log_genes
    )

    mt_med, mt_mad = median_mad(
        mt
    )


    # 3 MAD lower/upper diagnostic boundaries.
    c_low = c_med - 3 * c_mad
    g_low = g_med - 3 * g_mad
    mt_high = mt_med + 3 * mt_mad


    robust_low_counts = (
        log_counts
        <
        c_low
    )

    robust_low_genes = (
        log_genes
        <
        g_low
    )

    robust_high_mt = (
        mt
        >
        mt_high
    )


    robust_rows.append({
        "gsm":
            gsm,

        "title":
            title,

        "genotype":
            genotype,

        "n_cells":
            len(g),

        "log10_counts_median":
            c_med,

        "log10_counts_MAD":
            c_mad,

        "counts_3MAD_lower_equivalent":
            max(
                0.0,
                10**c_low
                -
                1
            ),

        "log10_genes_median":
            g_med,

        "log10_genes_MAD":
            g_mad,

        "genes_3MAD_lower_equivalent":
            max(
                0.0,
                10**g_low
                -
                1
            ),

        "mt_median":
            mt_med,

        "mt_MAD":
            mt_mad,

        "mt_3MAD_upper":
            mt_high,

        "pct_robust_low_counts":
            100
            *
            robust_low_counts.mean(),

        "pct_robust_low_genes":
            100
            *
            robust_low_genes.mean(),

        "pct_robust_high_mt":
            100
            *
            robust_high_mt.mean(),

        "pct_any_robust_outlier":
            100
            *
            (
                robust_low_counts
                |
                robust_low_genes
                |
                robust_high_mt
            ).mean()
    })


robust = pd.DataFrame(
    robust_rows
)


print(
    robust.to_string(
        index=False,
        float_format=lambda x:
            f"{x:.3f}"
    )
)


# ======================================================================
# Day8 imbalance under candidate filters
# ======================================================================

print()
print("=" * 78)
print("6. DAY8 WT/LPKO RETENTION IMBALANCE")
print("=" * 78)


day8_rows = []


for rule_name in rules:

    sub = retention.loc[
        (
            retention[
                "rule"
            ]
            ==
            rule_name
        )
        &
        (
            retention[
                "gsm"
            ].isin(
                [
                    "GSM8642547",
                    "GSM8642548"
                ]
            )
        )
    ]


    lpko = sub.loc[
        sub[
            "gsm"
        ]
        ==
        "GSM8642547"
    ].iloc[0]

    wt = sub.loc[
        sub[
            "gsm"
        ]
        ==
        "GSM8642548"
    ].iloc[0]


    day8_rows.append({
        "rule":
            rule_name,

        "day8_LPKO_keep":
            int(
                lpko[
                    "n_keep"
                ]
            ),

        "day8_WT_keep":
            int(
                wt[
                    "n_keep"
                ]
            ),

        "LPKO_WT_cell_ratio_after_QC":
            (
                float(
                    lpko[
                        "n_keep"
                    ]
                )
                /
                float(
                    wt[
                        "n_keep"
                    ]
                )
                if float(
                    wt[
                        "n_keep"
                    ]
                )
                >
                0
                else np.nan
            ),

        "LPKO_retained_pct":
            float(
                lpko[
                    "retained_pct"
                ]
            ),

        "WT_retained_pct":
            float(
                wt[
                    "retained_pct"
                ]
            ),
    })


day8 = pd.DataFrame(
    day8_rows
)


print(
    day8.to_string(
        index=False,
        float_format=lambda x:
            f"{x:.3f}"
    )
)


# ======================================================================
# Write audit outputs
# ======================================================================

relationship.to_csv(
    OUT
    / "CG2D_B_mt_complexity_relationship.tsv",
    sep="\t",
    index=False
)

overlap.to_csv(
    OUT
    / "CG2D_B_highMT_lowComplexity_overlap.tsv",
    sep="\t",
    index=False
)

retention.to_csv(
    OUT
    / "CG2D_B_candidate_rule_retention_long.tsv",
    sep="\t",
    index=False
)

pivot.to_csv(
    OUT
    / "CG2D_B_candidate_rule_retention_wide.tsv",
    sep="\t",
    index=False
)

robust.to_csv(
    OUT
    / "CG2D_B_sample_specific_robust_diagnostics.tsv",
    sep="\t",
    index=False
)

day8.to_csv(
    OUT
    / "CG2D_B_day8_retention_imbalance.tsv",
    sep="\t",
    index=False
)


summary = {
    "status":
        "PASS",

    "dataset":
        "GSE282400",

    "n_cells":
        int(
            len(obs)
        ),

    "n_samples":
        int(
            obs[
                "gsm"
            ].nunique()
        ),

    "filtering_applied":
        False,

    "candidate_rules_tested":
        list(
            rules.keys()
        ),

    "selection_guardrail":
        (
            "QC-rule choice must be based only on technical QC "
            "distributions and retention balance. No EBV signal, "
            "WT/LPKO biological response, embedding geometry, "
            "or downstream endpoint is used to choose filtering."
        ),

    "next_step":
        (
            "Review this audit and lock one primary QC rule plus "
            "at least one sensitivity rule before producing any "
            "filtered dataset."
        )
}


with open(
    OUT
    / "CG2D_B_summary.json",
    "w"
) as fh:

    json.dump(
        summary,
        fh,
        indent=2
    )


print()
print("=" * 78)
print("7. CG2D-B DECISION GUARDRAIL")
print("=" * 78)

print(
    "NO FILTERING HAS BEEN APPLIED."
)

print(
    "NO EBV RESPONSE, WT/LPKO OUTCOME, EMBEDDING, "
    "OR DOWNSTREAM BIOLOGICAL RESULT WAS USED."
)

print(
    "CG2D_B_QC_DECISION_AUDIT_PASS"
)

PY


printf '%s\n' \
    "CG2D_B_QC_DECISION_AUDIT_PASS" \
    > "$OUT/CG2D_B_PASS.txt"

echo
echo "========================================================================"
echo "CG2D_B_TMUX_RUN_PASS"
echo "========================================================================"
date

