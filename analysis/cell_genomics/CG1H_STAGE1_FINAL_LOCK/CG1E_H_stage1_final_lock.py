import json
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ======================================================================
# Paths
# ======================================================================

ROOT = Path(
    "/media/user/新增磁碟區1/EBV_virtualcell"
)

BASE = (
    ROOT
    / "cell_genomics_enhancement"
    / "CG1E_sample_aware_benchmark"
)

OUT = (
    ROOT
    / "cell_genomics_enhancement"
    / "CG1H_STAGE1_FINAL_LOCK"
)


E_LONG = (
    BASE
    / "CG1E_E_three_representation_comparison_long.tsv"
)

E_PRIMARY = (
    BASE
    / "CG1E_E_primary_target_comparison.tsv"
)

F_GEOM = (
    BASE
    / "CG1E_F_B_PCA_geometry"
    / "CG1E_F_B_scGPT_vs_PCA_geometry_comparison.tsv"
)

F_AXIS = (
    BASE
    / "CG1E_F_B_PCA_geometry"
    / "CG1E_F_B6_PCA_P3_response_axis.tsv"
)

GA = (
    BASE
    / "CG1E_G_sensitivity"
    / "CG1E_G_A_host_all_genes"
    / "CG1E_G_A_host_all_vs_primary_comparison.tsv"
)

GB = (
    BASE
    / "CG1E_G_sensitivity"
    / "CG1E_G_B_HVG5000"
    / "CG1E_G_B_HVG5000_vs_allgenes_comparison.tsv"
)


REQUIRED = [
    E_LONG,
    E_PRIMARY,
    F_GEOM,
    F_AXIS,
    GA,
    GB,
]


# ======================================================================
# Helpers
# ======================================================================

def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as fh:

        for block in iter(
            lambda: fh.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def normalize_rep(x):

    s = str(x).lower()

    if "scgpt" in s:
        return "Frozen scGPT"

    if "geneformer" in s:
        return "Frozen Geneformer"

    if "pca" in s:
        return "Pseudobulk PCA — 21,490 matched genes"

    return str(x)


def detect_representation_column(df):

    for col in df.columns:

        vals = (
            df[col]
            .astype(str)
            .str.lower()
        )

        text = " ".join(
            vals.unique()[:100]
        )

        score = sum([
            "scgpt" in text,
            "geneformer" in text,
            "pca" in text
        ])

        if score >= 2:
            return col

    raise RuntimeError(
        "Could not identify representation column.\n"
        f"Columns: {list(df.columns)}"
    )


def detect_metric_column(
    columns,
    token
):

    candidates = []

    for col in columns:

        lc = str(col).lower()

        if token in lc:

            if (
                "delta" not in lc
                and
                "minus" not in lc
            ):
                candidates.append(col)

    preferred = [
        token + "_loocv",
        token,
    ]

    for p in preferred:

        for col in candidates:

            if str(col).lower() == p:
                return col

    if candidates:
        return candidates[0]

    raise RuntimeError(
        f"Could not find {token} metric column "
        f"in {list(columns)}"
    )


# ======================================================================
# Required-file gate
# ======================================================================

print("=" * 78)
print("1. REQUIRED EVIDENCE FILES")
print("=" * 78)

for path in REQUIRED:

    print(
        path,
        "EXISTS=",
        path.exists()
    )

    if not path.exists():

        raise FileNotFoundError(
            path
        )


# ======================================================================
# Load CG1E-E three-representation comparison
# ======================================================================

e = pd.read_csv(
    E_LONG,
    sep="\t"
)

print("\nCG1E-E columns:")
print(list(e.columns))


target_col = (
    "target"
    if "target" in e.columns
    else None
)

if target_col is None:

    raise RuntimeError(
        "CG1E-E comparison lacks target column."
    )


rep_col = detect_representation_column(
    e
)


# ----------------------------------------------------------------------
# Handle either:
#   A. one row per representation/target with metric columns, OR
#   B. fully long table with metric/value columns.
# ----------------------------------------------------------------------

if "metric" in e.columns:

    possible_values = [
        c for c in e.columns
        if c not in [
            target_col,
            rep_col,
            "metric"
        ]
        and
        pd.api.types.is_numeric_dtype(
            e[c]
        )
    ]

    if not possible_values:

        for candidate in [
            "value",
            "score",
            "metric_value"
        ]:

            if candidate in e.columns:
                possible_values = [
                    candidate
                ]
                break

    if not possible_values:

        raise RuntimeError(
            "Long CG1E-E table has no numeric value column."
        )

    value_col = possible_values[0]

    ewide = (
        e.pivot_table(
            index=[
                target_col,
                rep_col
            ],
            columns="metric",
            values=value_col,
            aggfunc="first"
        )
        .reset_index()
    )

    ewide.columns.name = None

else:

    ewide = e.copy()


spearman_col = detect_metric_column(
    ewide.columns,
    "spearman"
)

pearson_col = detect_metric_column(
    ewide.columns,
    "pearson"
)

rmse_col = detect_metric_column(
    ewide.columns,
    "rmse"
)

mae_col = detect_metric_column(
    ewide.columns,
    "mae"
)


ewide[
    "representation_locked"
] = (
    ewide[
        rep_col
    ]
    .map(
        normalize_rep
    )
)


PRIMARY_TARGET = (
    "AI18_median_signed_low"
)

ep = (
    ewide.loc[
        ewide[
            target_col
        ]
        .astype(str)
        .eq(
            PRIMARY_TARGET
        )
    ]
    .copy()
)


if len(ep) != 3:

    raise RuntimeError(
        "Expected 3 representations for primary target; "
        f"found {len(ep)}"
    )


primary_rows = []

for _, row in ep.iterrows():

    primary_rows.append({
        "representation":
            row[
                "representation_locked"
            ],

        "gene_universe":
            (
                "foundation-model representation"
                if "PCA" not in row[
                    "representation_locked"
                ]
                else "21,490 scGPT-vocabulary-matched human genes"
            ),

        "feature_selection":
            (
                "not applicable"
                if "PCA" not in row[
                    "representation_locked"
                ]
                else "none"
            ),

        "spearman":
            float(
                row[
                    spearman_col
                ]
            ),

        "pearson":
            float(
                row[
                    pearson_col
                ]
            ),

        "rmse":
            float(
                row[
                    rmse_col
                ]
            ),

        "mae":
            float(
                row[
                    mae_col
                ]
            )
    })


# ======================================================================
# Add host-all and HVG sensitivities
# ======================================================================

ga = pd.read_csv(
    GA,
    sep="\t"
)

gb = pd.read_csv(
    GB,
    sep="\t"
)


ga_primary = ga.loc[
    ga[
        "target"
    ].eq(
        PRIMARY_TARGET
    )
]

gb_primary = gb.loc[
    gb[
        "target"
    ].eq(
        PRIMARY_TARGET
    )
]


if len(ga_primary) != 1:

    raise RuntimeError(
        "Host-all primary row != 1"
    )

if len(gb_primary) != 1:

    raise RuntimeError(
        "HVG5000 primary row != 1"
    )


r = ga_primary.iloc[0]

primary_rows.append({
    "representation":
        "Pseudobulk PCA — 22,187 host genes",

    "gene_universe":
        "all 22,187 human genes; EBV features excluded",

    "feature_selection":
        "none",

    "spearman":
        float(
            r[
                "hostall_22187_spearman"
            ]
        ),

    "pearson":
        float(
            r[
                "hostall_22187_pearson"
            ]
        ),

    "rmse":
        float(
            r[
                "hostall_22187_rmse"
            ]
        ),

    "mae":
        float(
            r[
                "hostall_22187_mae"
            ]
        )
})


r = gb_primary.iloc[0]

primary_rows.append({
    "representation":
        "Pseudobulk PCA — 5,000 HVGs",

    "gene_universe":
        "21,490 scGPT-vocabulary-matched human genes",

    "feature_selection":
        "top 5,000 training-fold HVGs",

    "spearman":
        float(
            r[
                "HVG5000_spearman"
            ]
        ),

    "pearson":
        float(
            r[
                "HVG5000_pearson"
            ]
        ),

    "rmse":
        float(
            r[
                "HVG5000_rmse"
            ]
        ),

    "mae":
        float(
            r[
                "HVG5000_mae"
            ]
        )
})


primary = pd.DataFrame(
    primary_rows
)


# ======================================================================
# Primary result gates
# ======================================================================

def value_for(rep, metric):

    z = primary.loc[
        primary[
            "representation"
        ].eq(rep),
        metric
    ]

    if len(z) != 1:

        raise RuntimeError(
            f"Missing/duplicate {rep} {metric}"
        )

    return float(
        z.iloc[0]
    )


sc_spear = value_for(
    "Frozen scGPT",
    "spearman"
)

gf_spear = value_for(
    "Frozen Geneformer",
    "spearman"
)

pca_primary_spear = value_for(
    "Pseudobulk PCA — 21,490 matched genes",
    "spearman"
)

hostall_spear = value_for(
    "Pseudobulk PCA — 22,187 host genes",
    "spearman"
)

hvg_spear = value_for(
    "Pseudobulk PCA — 5,000 HVGs",
    "spearman"
)


# Guard against accidental source mismatch.
expected = {
    "scGPT_primary_spearman":
        0.929825,

    "PCA_primary_spearman":
        0.839009,

    "PCA_hostall_spearman":
        0.841073,

    "PCA_HVG5000_spearman":
        0.735810,
}


observed = {
    "scGPT_primary_spearman":
        sc_spear,

    "PCA_primary_spearman":
        pca_primary_spear,

    "PCA_hostall_spearman":
        hostall_spear,

    "PCA_HVG5000_spearman":
        hvg_spear,
}


for key in expected:

    diff = abs(
        expected[key]
        -
        observed[key]
    )

    print(
        f"{key}: observed={observed[key]:.6f} "
        f"expected≈{expected[key]:.6f} "
        f"diff={diff:.6g}"
    )

    if diff > 5e-5:

        raise RuntimeError(
            f"Locked-value mismatch for {key}"
        )


# ======================================================================
# Geometry source data
# ======================================================================

geom = pd.read_csv(
    F_GEOM,
    sep="\t"
)


required_geom_cols = [
    "analysis",
    "comparison",
    "metric",
    "Frozen_scGPT",
    "Pseudobulk_PCA"
]

for col in required_geom_cols:

    if col not in geom.columns:

        raise RuntimeError(
            f"Geometry table missing {col}"
        )


# Select interpretable, like-scaled 0–1 geometry benchmarks.
selected_specs = [
    (
        "GSE189141_response_direction",
        "0_to_2",
        "cosine_similarity",
        "Early donor-vector\nagreement 0→2"
    ),
    (
        "GSE189141_response_direction",
        "0_to_8",
        "cosine_similarity",
        "Full donor-vector\nagreement 0→8"
    ),
    (
        "GSE189141_cross_donor_recognition",
        "overall",
        "euclidean_accuracy",
        "Cross-donor\ntime recognition"
    ),
    (
        "GSE272763_response_vector_transfer",
        "P3_HT48 vs P3_HT72",
        "cosine_similarity",
        "P3 late-response\nagreement"
    ),
    (
        "mixed_context_state_classification",
        "overall",
        "euclidean_accuracy",
        "Mixed-context\nstate classification"
    ),
    (
        "P3_only_state_classification",
        "overall",
        "euclidean_accuracy",
        "P3-only\nstate classification"
    ),
]


selected_rows = []

for (
    analysis,
    comparison,
    metric,
    label
) in selected_specs:

    z = geom.loc[
        geom[
            "analysis"
        ].eq(
            analysis
        )
        &
        geom[
            "comparison"
        ].eq(
            comparison
        )
        &
        geom[
            "metric"
        ].eq(
            metric
        )
    ]

    if len(z) != 1:

        raise RuntimeError(
            "Expected one geometry row for:\n"
            f"{analysis} | {comparison} | {metric}\n"
            f"Found {len(z)}"
        )

    z = z.iloc[0]

    selected_rows.append({
        "label":
            label,

        "analysis":
            analysis,

        "comparison":
            comparison,

        "metric":
            metric,

        "Frozen_scGPT":
            float(
                z[
                    "Frozen_scGPT"
                ]
            ),

        "Pseudobulk_PCA":
            float(
                z[
                    "Pseudobulk_PCA"
                ]
            )
    })


geom_selected = pd.DataFrame(
    selected_rows
)


# ======================================================================
# P3 continuous axis source data
# ======================================================================

axis = pd.read_csv(
    F_AXIS,
    sep="\t"
)

axis_cols = [
    "sample_label",
    "response_axis_score",
    "PCA_response_axis_score"
]

for col in axis_cols:

    if col not in axis.columns:

        raise RuntimeError(
            f"Axis table missing {col}"
        )


axis_source = axis[
    axis_cols
].copy()


# ======================================================================
# Full regression benchmark source data
# ======================================================================

regression_source = ewide.copy()

regression_source[
    "representation_locked"
] = regression_source[
    rep_col
].map(
    normalize_rep
)


# ======================================================================
# Sensitivity source data
# ======================================================================

sensitivity = (
    ga.merge(
        gb,
        on=[
            "target",
            "n_samples_used"
        ],
        how="outer",
        suffixes=(
            "_hostall",
            "_HVG"
        ),
        validate="one_to_one"
    )
)


# ======================================================================
# Write source-data tables
# ======================================================================

PRIMARY_OUT = (
    OUT
    / "CG1E_H_source_data_primary_endpoint.tsv"
)

REGRESSION_OUT = (
    OUT
    / "CG1E_H_source_data_all_regression_endpoints.tsv"
)

GEOMETRY_OUT = (
    OUT
    / "CG1E_H_source_data_selected_geometry.tsv"
)

GEOMETRY_FULL_OUT = (
    OUT
    / "CG1E_H_source_data_full_geometry.tsv"
)

AXIS_OUT = (
    OUT
    / "CG1E_H_source_data_P3_response_axis.tsv"
)

SENSITIVITY_OUT = (
    OUT
    / "CG1E_H_source_data_PCA_sensitivity.tsv"
)


primary.to_csv(
    PRIMARY_OUT,
    sep="\t",
    index=False
)

regression_source.to_csv(
    REGRESSION_OUT,
    sep="\t",
    index=False
)

geom_selected.to_csv(
    GEOMETRY_OUT,
    sep="\t",
    index=False
)

geom.to_csv(
    GEOMETRY_FULL_OUT,
    sep="\t",
    index=False
)

axis_source.to_csv(
    AXIS_OUT,
    sep="\t",
    index=False
)

sensitivity.to_csv(
    SENSITIVITY_OUT,
    sep="\t",
    index=False
)


# ======================================================================
# Figure 1 — primary endpoint + sensitivity
# ======================================================================

primary_plot = primary.copy()

order = [
    "Frozen scGPT",
    "Frozen Geneformer",
    "Pseudobulk PCA — 21,490 matched genes",
    "Pseudobulk PCA — 22,187 host genes",
    "Pseudobulk PCA — 5,000 HVGs"
]

primary_plot[
    "representation"
] = pd.Categorical(
    primary_plot[
        "representation"
    ],
    categories=order,
    ordered=True
)

primary_plot = (
    primary_plot
    .sort_values(
        "representation"
    )
)


fig, ax = plt.subplots(
    figsize=(
        9.5,
        5.8
    )
)

x = np.arange(
    len(
        primary_plot
    )
)

bars = ax.bar(
    x,
    primary_plot[
        "spearman"
    ].to_numpy()
)

ax.set_ylim(
    0,
    1.02
)

ax.set_ylabel(
    "LOSO Spearman correlation"
)

ax.set_title(
    "Primary signed host-response endpoint"
)

ax.set_xticks(
    x
)

ax.set_xticklabels(
    [
        "Frozen\nscGPT",
        "Frozen\nGeneformer",
        "PCA\n21,490 matched",
        "PCA\n22,187 host",
        "PCA\n5,000 HVGs"
    ]
)

ax.axhline(
    0,
    linewidth=0.8
)

for bar, value in zip(
    bars,
    primary_plot[
        "spearman"
    ]
):

    ax.text(
        bar.get_x()
        +
        bar.get_width() / 2,
        value + 0.018,
        f"{value:.3f}",
        ha="center",
        va="bottom",
        fontsize=9
    )

fig.tight_layout()

FIG1_PNG = (
    OUT
    / "CG1E_H_primary_endpoint_sensitivity.png"
)

FIG1_PDF = (
    OUT
    / "CG1E_H_primary_endpoint_sensitivity.pdf"
)

fig.savefig(
    FIG1_PNG,
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    FIG1_PDF,
    bbox_inches="tight"
)

plt.close(
    fig
)


# ======================================================================
# Figure 2 — selected biological geometry
# ======================================================================

fig, ax = plt.subplots(
    figsize=(
        11.5,
        6.5
    )
)

x = np.arange(
    len(
        geom_selected
    )
)

width = 0.36

bars1 = ax.bar(
    x - width / 2,
    geom_selected[
        "Frozen_scGPT"
    ],
    width,
    label="Frozen scGPT"
)

bars2 = ax.bar(
    x + width / 2,
    geom_selected[
        "Pseudobulk_PCA"
    ],
    width,
    label="Pseudobulk PCA"
)

ax.set_ylim(
    0,
    1.08
)

ax.set_ylabel(
    "Cosine similarity or classification accuracy"
)

ax.set_title(
    "Matched biological-geometry benchmark"
)

ax.set_xticks(
    x
)

ax.set_xticklabels(
    geom_selected[
        "label"
    ],
    rotation=20,
    ha="right"
)

ax.legend(
    frameon=False
)

for bars in [
    bars1,
    bars2
]:

    for bar in bars:

        value = (
            bar.get_height()
        )

        ax.text(
            bar.get_x()
            +
            bar.get_width() / 2,
            value + 0.018,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=8
        )

fig.tight_layout()

FIG2_PNG = (
    OUT
    / "CG1E_H_selected_geometry_benchmark.png"
)

FIG2_PDF = (
    OUT
    / "CG1E_H_selected_geometry_benchmark.pdf"
)

fig.savefig(
    FIG2_PNG,
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    FIG2_PDF,
    bbox_inches="tight"
)

plt.close(
    fig
)


# ======================================================================
# Locked interpretation
# ======================================================================

INTERPRETATION = """
CELL GENOMICS ENHANCEMENT — STAGE 1 LOCKED INTERPRETATION

1. Conventional pseudobulk expression PCA is a strong baseline and must not
   be described as biologically uninformative.

2. Frozen scGPT provides the strongest rank-preserving performance on the
   primary signed host-response endpoint:
       frozen scGPT Spearman ≈ 0.930
       primary matched-gene PCA ≈ 0.839
       host-all PCA ≈ 0.841
       5,000-HVG PCA ≈ 0.736

3. The primary scGPT-versus-PCA result is robust to the conventional PCA gene
   universe. Expanding from 21,490 matched human genes to all 22,187 human
   genes produces essentially no change in the primary endpoint. Restricting
   PCA to 5,000 training-fold HVGs weakens the primary result.

4. Conventional PCA can equal or outperform frozen scGPT on other endpoints.
   Therefore the manuscript must not claim universal foundation-model
   superiority.

5. GSE189141 cross-donor timepoint recognition is stronger for the
   leakage-safe PCA baseline (0.875) than frozen scGPT (0.750).

6. Both representations preserve strong within-context GSE189141 response
   directions and strong P3 late-response coherence.

7. Mixed-context held-out response-state classification is higher for frozen
   scGPT (0.400) than PCA (0.200), whereas P3-only held-out classification is
   identical (0.667 versus 0.667).

8. Cross-context response-vector cosine values are representation-dependent.
   They should not be presented as winner/loser comparisons because there is
   no ground-truth cosine target for those contrasts.

9. Absolute orthogonal distances in scGPT and PCA spaces must not be compared
   because their coordinate scales differ. Normalized response-axis scores
   are the appropriate cross-representation comparison.

10. The Stage-1 manuscript conclusion is:
    Conventional expression PCA captures substantial sample composition and
    biologically meaningful EBV-response structure, whereas frozen
    foundation-model representations preferentially preserve specific
    biologically defined response features. Performance is endpoint- and
    context-dependent, and cross-system transfer remains limited.

11. No claim of statistically significant representation superiority is made
    at this stage. Bootstrap confidence intervals, permutation analyses, and
    broader robustness tests belong to the later robustness stage.
""".strip()


INTERPRETATION_OUT = (
    OUT
    / "CG1E_H_STAGE1_LOCKED_INTERPRETATION.txt"
)

with open(
    INTERPRETATION_OUT,
    "w"
) as fh:

    fh.write(
        INTERPRETATION
        +
        "\n"
    )


# ======================================================================
# Machine-readable summary
# ======================================================================

summary = {
    "status":
        "PASS",

    "stage":
        "Stage 1 conventional PCA/expression benchmark",

    "primary_target":
        PRIMARY_TARGET,

    "primary_endpoint_spearman": {
        row[
            "representation"
        ]:
            float(
                row[
                    "spearman"
                ]
            )
        for _, row in primary.iterrows()
    },

    "key_geometry": {
        (
            row[
                "analysis"
            ]
            +
            " | "
            +
            row[
                "comparison"
            ]
            +
            " | "
            +
            row[
                "metric"
            ]
        ): {
            "Frozen_scGPT":
                float(
                    row[
                        "Frozen_scGPT"
                    ]
                ),

            "Pseudobulk_PCA":
                float(
                    row[
                        "Pseudobulk_PCA"
                    ]
                )
        }
        for _, row in (
            geom_selected.iterrows()
        )
    },

    "locked_claim":
        (
            "Conventional expression PCA captures substantial "
            "sample composition and biologically meaningful "
            "EBV-response structure, whereas frozen foundation-model "
            "representations preferentially preserve specific "
            "biologically defined response features. Performance is "
            "endpoint- and context-dependent, and cross-system "
            "transfer remains limited."
        ),

    "prohibited_claim":
        (
            "Foundation models universally outperform PCA."
        )
}


SUMMARY_JSON = (
    OUT
    / "CG1E_H_STAGE1_FINAL_SUMMARY.json"
)

with open(
    SUMMARY_JSON,
    "w"
) as fh:

    json.dump(
        summary,
        fh,
        indent=2
    )


# ======================================================================
# Provenance hashes
# ======================================================================

source_manifest_rows = []

for path in REQUIRED:

    source_manifest_rows.append({
        "type":
            "locked_input",

        "path":
            str(path),

        "size_bytes":
            path.stat().st_size,

        "sha256":
            sha256(
                path
            )
    })


GENERATED = [
    PRIMARY_OUT,
    REGRESSION_OUT,
    GEOMETRY_OUT,
    GEOMETRY_FULL_OUT,
    AXIS_OUT,
    SENSITIVITY_OUT,
    FIG1_PNG,
    FIG1_PDF,
    FIG2_PNG,
    FIG2_PDF,
    INTERPRETATION_OUT,
    SUMMARY_JSON,
]


for path in GENERATED:

    if not path.exists():

        raise RuntimeError(
            f"Generated file missing: {path}"
        )

    source_manifest_rows.append({
        "type":
            "CG1E_H_generated",

        "path":
            str(path),

        "size_bytes":
            path.stat().st_size,

        "sha256":
            sha256(
                path
            )
    })


manifest = pd.DataFrame(
    source_manifest_rows
)


MANIFEST_OUT = (
    OUT
    / "CG1E_H_STAGE1_PROVENANCE_SHA256.tsv"
)

manifest.to_csv(
    MANIFEST_OUT,
    sep="\t",
    index=False
)


# ======================================================================
# Final verification / report
# ======================================================================

print("\n" + "=" * 78)
print("2. PRIMARY ENDPOINT FINAL LOCK")
print("=" * 78)

print(
    primary[
        [
            "representation",
            "spearman",
            "pearson",
            "rmse",
            "mae"
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


print("\n" + "=" * 78)
print("3. SELECTED BIOLOGICAL GEOMETRY")
print("=" * 78)

print(
    geom_selected[
        [
            "label",
            "Frozen_scGPT",
            "Pseudobulk_PCA"
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


print("\n" + "=" * 78)
print("4. P3 RESPONSE AXIS")
print("=" * 78)

print(
    axis_source.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


print("\n" + "=" * 78)
print("5. LOCKED MANUSCRIPT CONCLUSION")
print("=" * 78)

print(
    summary[
        "locked_claim"
    ]
)


print("\n" + "=" * 78)
print("6. PROHIBITED OVERCLAIM")
print("=" * 78)

print(
    summary[
        "prohibited_claim"
    ]
)


print("\n" + "=" * 78)
print("7. OUTPUT PACKAGE")
print("=" * 78)

for path in (
    GENERATED
    +
    [
        MANIFEST_OUT
    ]
):

    print(
        path
    )


# ======================================================================
# PASS sentinel
# ======================================================================

PASS_FILE = (
    OUT
    / "CG1E_H_STAGE1_FINAL_LOCK_PASS.txt"
)

with open(
    PASS_FILE,
    "w"
) as fh:

    fh.write(
        "CG1E_H_STAGE1_FINAL_LOCK_PASS\n"
    )


print()
print(
    "CG1E_H_STAGE1_FINAL_LOCK_PASS"
)

