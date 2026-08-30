import os
import numpy as np
import pandas as pd

ROOT = "/media/user/新增磁碟區1/EBV_virtualcell"

OUT = os.path.join(
    ROOT,
    "cell_genomics_enhancement",
    "CG1D_PCA_baseline"
)

CG1C = os.path.join(
    ROOT,
    "cell_genomics_enhancement",
    "CG1C_locked20_pseudobulk"
)

SCORES = os.path.join(
    OUT,
    "CG1D_F_primary_PCA_sample_scores.tsv"
)

LOADINGS = os.path.join(
    OUT,
    "CG1D_F_primary_PCA_gene_loadings.tsv.gz"
)

QC = os.path.join(
    CG1C,
    "CG1C_pseudobulk_QC_locked20.tsv"
)

# ======================================================================
# 1. Load
# ======================================================================

scores = pd.read_csv(
    SCORES,
    sep="\t"
)

loadings = pd.read_csv(
    LOADINGS,
    sep="\t",
    index_col=0
)

qc = pd.read_csv(
    QC,
    sep="\t"
)

pcs = [
    "PC1", "PC2", "PC3", "PC4", "PC5"
]

print("=" * 78)
print("CG1D-G — PRIMARY PCA STRUCTURE AUDIT")
print("=" * 78)

print("\nINPUT")
print("samples:", len(scores))
print("loading genes:", len(loadings))
print("PC columns:", pcs)

assert len(scores) == 20

# ======================================================================
# 2. Sample coordinates
# ======================================================================

show_cols = [
    c for c in [
        "sample_unit",
        "dataset_std",
        "sample_std",
        "donor_std",
        "time_std",
        "condition_std",
        "split"
    ]
    if c in scores.columns
]

print("\n" + "=" * 78)
print("SAMPLE PCA COORDINATES")
print("=" * 78)

print(
    scores[
        show_cols + pcs
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

# ======================================================================
# 3. Samples sorted by PC1 / PC2 / PC3
# ======================================================================

for pc in ["PC1", "PC2", "PC3"]:

    print("\n" + "=" * 78)
    print(f"SAMPLES SORTED BY {pc}")
    print("=" * 78)

    z = scores.sort_values(pc)

    print(
        z[
            show_cols + [pc]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

# ======================================================================
# 4. Dataset centroids
# ======================================================================

print("\n" + "=" * 78)
print("DATASET CENTROIDS")
print("=" * 78)

dataset_centroids = (
    scores
    .groupby("dataset_std", dropna=False)[pcs]
    .mean()
)

dataset_counts = (
    scores
    .groupby("dataset_std", dropna=False)
    .size()
    .rename("n_samples")
)

dataset_summary = (
    dataset_counts
    .to_frame()
    .join(dataset_centroids)
    .reset_index()
)

print(
    dataset_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

dataset_summary.to_csv(
    os.path.join(
        OUT,
        "CG1D_G_dataset_PCA_centroids.tsv"
    ),
    sep="\t",
    index=False
)

# ======================================================================
# 5. Dataset separation strength
#
# eta-squared = between-group SS / total SS
# Descriptive only — not inferential with n=20.
# ======================================================================

print("\n" + "=" * 78)
print("DATASET EFFECT SIZE ON PCs")
print("eta_squared = between-dataset SS / total SS")
print("=" * 78)

eta_rows = []

for pc in pcs:

    y = scores[pc].to_numpy(
        dtype=float
    )

    grand = y.mean()

    total_ss = np.sum(
        (y - grand) ** 2
    )

    between_ss = 0.0

    for dataset, sub in scores.groupby(
        "dataset_std",
        dropna=False
    ):

        vals = sub[pc].to_numpy(
            dtype=float
        )

        between_ss += (
            len(vals)
            * (vals.mean() - grand) ** 2
        )

    eta2 = (
        between_ss / total_ss
        if total_ss > 0
        else np.nan
    )

    eta_rows.append({
        "PC": pc,
        "dataset_eta_squared": eta2
    })

eta = pd.DataFrame(
    eta_rows
)

print(
    eta.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

eta.to_csv(
    os.path.join(
        OUT,
        "CG1D_G_dataset_eta_squared.tsv"
    ),
    sep="\t",
    index=False
)

# ======================================================================
# 6. GSE189141 donor/time structure
# ======================================================================

g189 = scores.loc[
    scores["dataset_std"].eq(
        "GSE189141"
    )
].copy()

print("\n" + "=" * 78)
print("GSE189141 EARLY-INFECTION STRUCTURE")
print("=" * 78)

if len(g189) > 0:

    time_numeric = pd.to_numeric(
        g189["time_std"],
        errors="coerce"
    )

    cols = [
        "sample_unit",
        "donor_std",
        "time_std"
    ] + pcs

    print(
        g189.sort_values(
            ["donor_std", "time_std"]
        )[cols].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nPC correlation with infection time:")

    time_corr_rows = []

    for pc in pcs:

        valid = (
            time_numeric.notna()
            & g189[pc].notna()
        )

        if valid.sum() >= 3:

            pearson = np.corrcoef(
                time_numeric[valid],
                g189.loc[valid, pc]
            )[0, 1]

            spearman = pd.Series(
                time_numeric[valid]
            ).corr(
                pd.Series(
                    g189.loc[valid, pc].to_numpy()
                ),
                method="spearman"
            )

        else:
            pearson = np.nan
            spearman = np.nan

        time_corr_rows.append({
            "PC": pc,
            "pearson_with_time": pearson,
            "spearman_with_time": spearman
        })

    time_corr = pd.DataFrame(
        time_corr_rows
    )

    print(
        time_corr.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    time_corr.to_csv(
        os.path.join(
            OUT,
            "CG1D_G_GSE189141_PC_time_correlations.tsv"
        ),
        sep="\t",
        index=False
    )

# ======================================================================
# 7. GSE272763 context structure
# ======================================================================

g272 = scores.loc[
    scores["dataset_std"].eq(
        "GSE272763"
    )
].copy()

print("\n" + "=" * 78)
print("GSE272763 REACTIVATION / CELL-LINE STRUCTURE")
print("=" * 78)

if len(g272) > 0:

    cols = [
        "sample_unit",
        "sample_std",
        "condition_std"
    ] + pcs

    print(
        g272[cols].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

# ======================================================================
# 8. Technical-variable correlations
# ======================================================================

tech = scores.merge(
    qc[
        [
            "sample_unit",
            "n_cells",
            "total_UMI",
            "detected_genes"
        ]
    ],
    on="sample_unit",
    how="left",
    validate="one_to_one"
)

print("\n" + "=" * 78)
print("TECHNICAL CORRELATION AUDIT")
print("=" * 78)

tech_rows = []

for pc in pcs:

    for variable in [
        "n_cells",
        "total_UMI",
        "detected_genes"
    ]:

        a = tech[pc].astype(float)
        b = tech[variable].astype(float)

        pearson = a.corr(
            b,
            method="pearson"
        )

        spearman = a.corr(
            b,
            method="spearman"
        )

        tech_rows.append({
            "PC": pc,
            "technical_variable": variable,
            "pearson": pearson,
            "spearman": spearman
        })

tech_corr = pd.DataFrame(
    tech_rows
)

print(
    tech_corr.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

tech_corr.to_csv(
    os.path.join(
        OUT,
        "CG1D_G_PC_technical_correlations.tsv"
    ),
    sep="\t",
    index=False
)

# ======================================================================
# 9. Top positive/negative loadings
#
# PCA sign is arbitrary.
# We inspect both directions.
# ======================================================================

print("\n" + "=" * 78)
print("TOP PCA GENE LOADINGS")
print("=" * 78)

loading_rows = []

TOP_N = 15

for pc in pcs:

    s = loadings[pc].sort_values()

    negative = s.head(
        TOP_N
    )

    positive = s.tail(
        TOP_N
    ).sort_values(
        ascending=False
    )

    print(f"\n{pc} — most negative")

    for gene, value in negative.items():
        print(
            f"{gene}\t{value:.8f}"
        )

        loading_rows.append({
            "PC": pc,
            "direction": "negative",
            "gene": gene,
            "loading": value
        })

    print(f"\n{pc} — most positive")

    for gene, value in positive.items():
        print(
            f"{gene}\t{value:.8f}"
        )

        loading_rows.append({
            "PC": pc,
            "direction": "positive",
            "gene": gene,
            "loading": value
        })

pd.DataFrame(
    loading_rows
).to_csv(
    os.path.join(
        OUT,
        "CG1D_G_top_PC_gene_loadings.tsv"
    ),
    sep="\t",
    index=False
)

# ======================================================================
# 10. Compact summary
# ======================================================================

print("\n" + "=" * 78)
print("COMPACT AUDIT SUMMARY")
print("=" * 78)

for _, r in eta.iterrows():
    print(
        f"{r['PC']} dataset eta² = "
        f"{r['dataset_eta_squared']:.4f}"
    )

print()
print(
    "NOTE: PCA axis signs are arbitrary; "
    "interpret separation and relative positions, not sign itself."
)

print()
print(
    "CG1D_G_PRIMARY_PCA_STRUCTURE_AUDIT_PASS"
)
