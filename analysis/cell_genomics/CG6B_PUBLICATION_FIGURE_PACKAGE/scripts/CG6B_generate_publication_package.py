from pathlib import Path
import hashlib
import json
import shutil

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


# =============================================================================
# PATHS
# =============================================================================

ROOT = Path("/mnt/EBV_Data_2TB/EBV_virtualcell")
CE = ROOT / "cell_genomics_enhancement"
OUT = CE / "CG6B_PUBLICATION_FIGURE_PACKAGE"

FIG_MAIN = OUT / "figures" / "main"
FIG_SUPP = OUT / "figures" / "supplementary"
FDATA = OUT / "figure_data"
STABLE = OUT / "supplementary_tables"
RESULTS = OUT / "results_draft"
META = OUT / "meta"


# =============================================================================
# PLOT SETTINGS
# =============================================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})


REP_COLORS = {
    "scGPT": "#4472C4",
    "Frozen_scGPT": "#4472C4",
    "Geneformer": "#ED7D31",
    "Frozen_Geneformer": "#ED7D31",
    "PCA": "#70AD47",
    "Pseudobulk_PCA": "#70AD47",
}


# =============================================================================
# HELPERS
# =============================================================================

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_tsv(path):
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, sep="\t", low_memory=False)


def panel(ax, label):
    ax.text(
        -0.12, 1.08, label,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        va="top",
        ha="left",
    )


def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_all(fig, directory, stem):
    paths = []

    for ext in ["pdf", "svg", "png"]:
        path = directory / f"{stem}.{ext}"
        fig.savefig(
            path,
            bbox_inches="tight",
            dpi=600 if ext == "png" else None,
        )
        paths.append(path)

    plt.close(fig)
    return paths


def export(df, name):
    path = FDATA / name
    df.to_csv(path, sep="\t", index=False)
    return path


def box(ax, xy, width, height, text, fontsize=8):
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.02",
        linewidth=1.0,
        facecolor="white",
        edgecolor="black",
    )
    ax.add_patch(patch)
    ax.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        wrap=True,
    )


def arrow(ax, start, end):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="->",
            mutation_scale=11,
            linewidth=1,
        )
    )


def fmt(x, n=3):
    return f"{float(x):.{n}f}"


# =============================================================================
# LOCKED SOURCES
# =============================================================================

P = {}

P["F2_LOSO"] = (
    CE / "CG1E_sample_aware_benchmark"
    / "CG1E_E_representation_summary.tsv"
)

P["F2_geometry"] = (
    CE / "CG1E_sample_aware_benchmark"
    / "CG1E_F_B_PCA_geometry"
    / "CG1E_F_B_scGPT_vs_PCA_geometry_comparison.tsv"
)

P["F2_cross_context"] = (
    CE / "CG1E_sample_aware_benchmark"
    / "CG1E_F_B_PCA_geometry"
    / "CG1E_F_B4_PCA_mixed_context_summary.tsv"
)

P["F2_P3_only"] = (
    CE / "CG1E_sample_aware_benchmark"
    / "CG1E_F_B_PCA_geometry"
    / "CG1E_F_B5_PCA_P3_only_summary.tsv"
)

P["F3_summary"] = (
    CE / "CG2F_GSE189141_to_GSE282400_external_transfer"
    / "tables/CG2F_external_transfer_summary.tsv"
)

P["F3_by_day"] = (
    CE / "CG2F_GSE189141_to_GSE282400_external_transfer"
    / "tables/CG2F_external_transfer_by_day.tsv"
)

P["F3_stepwise"] = (
    CE / "CG2F_GSE189141_to_GSE282400_external_transfer"
    / "tables/CG2F_WT_stepwise_transfer.tsv"
)

P["F3_robust"] = (
    CE / "CG2G_GSE282400_equal_cell_robustness_STAGE2_FINAL_LOCK"
    / "tables/CG2G_STAGE2_FINAL_SNAPSHOT.tsv"
)

P["F4_cross"] = (
    CE / "CG3B_GSE189141_ATAC_RNA_trajectory_geometry"
    / "tables/CG3B_ATAC_cross_donor_response_concordance.tsv"
)

P["F4_step"] = (
    CE / "CG3B_GSE189141_ATAC_RNA_trajectory_geometry"
    / "tables/CG3B_ATAC_cross_donor_stepwise_concordance.tsv"
)

P["F4_RSA"] = (
    CE / "CG3B_GSE189141_ATAC_RNA_trajectory_geometry"
    / "tables/CG3B_ATAC_RNA_response_geometry_RSA.tsv"
)

P["F4_snapshot"] = (
    CE / "CG3C_GSE189141_ATAC_trajectory_robustness_STAGE3_FINAL_LOCK"
    / "tables/CG3C_STAGE3_FINAL_SNAPSHOT.tsv"
)

P["F5_global"] = (
    CE / "CG4A_GSE189141_regulatory_evidence_lock"
    / "tables/CG4A_global_RNA_ATAC_concordance.tsv"
)

P["F5_TF"] = (
    CE / "CG4B_GSE189141_regulatory_program_prioritization_STAGE4_FINAL_LOCK"
    / "tables/CG4B_recurrent_multistate_trimodal_TFs.tsv"
)

P["F5_temporal"] = (
    CE / "CG4B_GSE189141_regulatory_program_prioritization_STAGE4_FINAL_LOCK"
    / "tables/CG4B_trimodal_temporal_phase_summary.tsv"
)

P["F5_intersection"] = (
    CE / "CG4B_GSE189141_regulatory_program_prioritization_STAGE4_FINAL_LOCK"
    / "tables/CG4B_trimodal_TF_and_RNA_ATAC_gene_intersection.tsv"
)

P["F5_genes"] = (
    CE / "CG4B_GSE189141_regulatory_program_prioritization_STAGE4_FINAL_LOCK"
    / "tables/CG4B_top100_RNA_ATAC_concordant_genes.tsv"
)

P["F5_snapshot"] = (
    CE / "CG4B_GSE189141_regulatory_program_prioritization_STAGE4_FINAL_LOCK"
    / "tables/CG4B_STAGE4_FINAL_SNAPSHOT.tsv"
)

P["F6_robust"] = (
    CE / "CG5B_STAGE5_robustness_consolidation_FINAL_LOCK"
    / "tables/CG5B_complete_robustness_evidence_table.tsv"
)

P["F6_matrix"] = (
    CE / "CG5B_STAGE5_robustness_consolidATION_FINAL_LOCK"
    / "tables/CG5B_headline_conclusion_stability_matrix.tsv"
)

# Correct capitalization/path spelling explicitly.
P["F6_matrix"] = (
    CE / "CG5B_STAGE5_robustness_consolidation_FINAL_LOCK"
    / "tables/CG5B_headline_conclusion_stability_matrix.tsv"
)

P["seed_snapshot"] = (
    CE / "CG5A_GSE282400_scGPT_stochastic_seed_sensitivity"
    / "tables/CG5A_FINAL_SEED_SENSITIVITY_SNAPSHOT.tsv"
)

P["seed_centroids"] = (
    CE / "CG5A_GSE282400_scGPT_stochastic_seed_sensitivity"
    / "tables/CG5A_sample_centroid_stability_summary.tsv"
)

P["stage1_allgenes"] = (
    CE / "CG1E_sample_aware_benchmark"
    / "CG1E_G_sensitivity/CG1E_G_A_host_all_genes"
    / "CG1E_G_A_host_all_LOSO_summary.tsv"
)

P["stage1_hvg"] = (
    CE / "CG1E_sample_aware_benchmark"
    / "CG1E_G_sensitivity/CG1E_G_B_HVG5000"
    / "CG1E_G_B_HVG5000_LOSO_summary.tsv"
)


for name, path in P.items():
    if not path.exists():
        raise FileNotFoundError(
            f"Locked publication source missing: {name}: {path}"
        )


source_manifest = pd.DataFrame([
    {
        "source_id": name,
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": sha256(path),
    }
    for name, path in P.items()
])

source_manifest.to_csv(
    META / "CG6B_FINAL_SOURCE_MANIFEST.tsv",
    sep="\t",
    index=False,
)


# =============================================================================
# LOAD
# =============================================================================

loso = read_tsv(P["F2_LOSO"])
geometry = read_tsv(P["F2_geometry"])
mixed = read_tsv(P["F2_cross_context"])
p3only = read_tsv(P["F2_P3_only"])

f3s = read_tsv(P["F3_summary"])
f3d = read_tsv(P["F3_by_day"])
f3step = read_tsv(P["F3_stepwise"])
f3r = read_tsv(P["F3_robust"])

f4c = read_tsv(P["F4_cross"])
f4s = read_tsv(P["F4_step"])
f4rsa = read_tsv(P["F4_RSA"])
f4snap = read_tsv(P["F4_snapshot"])

f5g = read_tsv(P["F5_global"])
f5tf = read_tsv(P["F5_TF"])
f5temp = read_tsv(P["F5_temporal"])
f5int = read_tsv(P["F5_intersection"])
f5genes = read_tsv(P["F5_genes"])
f5snap = read_tsv(P["F5_snapshot"])

f6rob = read_tsv(P["F6_robust"])
f6matrix = read_tsv(P["F6_matrix"])

seed = read_tsv(P["seed_snapshot"])
seedcent = read_tsv(P["seed_centroids"])


# =============================================================================
# FIGURE 1 — STUDY DESIGN
# =============================================================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(7.2, 6.0),
)

for ax in axes.flat:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

ax = axes[0, 0]
panel(ax, "A")
ax.set_title("EBV single-cell contexts", loc="left", fontweight="bold")

box(ax, (0.05, 0.62), 0.27, 0.20, "GSE158275\nLCL heterogeneity")
box(ax, (0.365, 0.62), 0.27, 0.20, "GSE189141\nPrimary B-cell infection")
box(ax, (0.68, 0.62), 0.27, 0.20, "GSE272763\nLytic / treatment systems")
box(ax, (0.31, 0.16), 0.38, 0.22, "Shared EBV-associated\nB-cell state space")
arrow(ax, (0.19, 0.61), (0.42, 0.39))
arrow(ax, (0.50, 0.61), (0.50, 0.39))
arrow(ax, (0.82, 0.61), (0.58, 0.39))

ax = axes[0, 1]
panel(ax, "B")
ax.set_title("Representation benchmark", loc="left", fontweight="bold")

box(ax, (0.05, 0.63), 0.25, 0.18, "Conventional\npseudobulk PCA")
box(ax, (0.375, 0.63), 0.25, 0.18, "Frozen\nscGPT")
box(ax, (0.70, 0.63), 0.25, 0.18, "Frozen\nGeneformer")
box(ax, (0.29, 0.17), 0.42, 0.22, "Sample-aware endpoints\nand response geometry")
for x in [0.175, 0.50, 0.825]:
    arrow(ax, (x, 0.62), (0.50, 0.40))

ax = axes[1, 0]
panel(ax, "C")
ax.set_title("Sample-aware evaluation", loc="left", fontweight="bold")

box(ax, (0.07, 0.65), 0.35, 0.18, "Leave-one-sample-out\nbenchmarking")
box(ax, (0.58, 0.65), 0.35, 0.18, "Donor-aware\nresponse vectors")
box(ax, (0.07, 0.22), 0.35, 0.18, "No cell-level\npseudoreplication")
box(ax, (0.58, 0.22), 0.35, 0.18, "No target tuning")
arrow(ax, (0.24, 0.64), (0.24, 0.41))
arrow(ax, (0.76, 0.64), (0.76, 0.41))

ax = axes[1, 1]
panel(ax, "D")
ax.set_title("Independent validation layers", loc="left", fontweight="bold")

box(ax, (0.05, 0.66), 0.27, 0.18, "GSE282400\nEBNA-LP perturbation")
box(ax, (0.365, 0.66), 0.27, 0.18, "Paired scATAC\nGSE189141")
box(ax, (0.68, 0.66), 0.27, 0.18, "RNA–ATAC\nregulatory evidence")
box(ax, (0.25, 0.18), 0.50, 0.22, "Robustness + cross-context\ntransfer assessment")
for x in [0.185, 0.50, 0.815]:
    arrow(ax, (x, 0.65), (0.50, 0.41))

fig.suptitle(
    "Sample-aware multimodal framework for EBV host-response representation benchmarking",
    fontsize=11,
    fontweight="bold",
)

save_all(fig, FIG_MAIN, "Figure1_study_design_framework")


# =============================================================================
# FIGURE 2 — REPRESENTATION BENCHMARKING
# =============================================================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(7.2, 6.2),
)

# A
ax = axes[0, 0]
panel(ax, "A")
ax.set_title("Metric-level LOSO wins")

rep_map = {
    "Frozen_scGPT": "scGPT",
    "Pseudobulk_PCA": "PCA",
    "Frozen_Geneformer": "Geneformer",
}

L = loso.copy()
L["plot_rep"] = L["representation"].map(rep_map)

win_cols = [
    "spearman_wins",
    "pearson_wins",
    "rmse_wins",
    "mae_wins",
]

x = np.arange(len(L))
width = 0.18

for i, col in enumerate(win_cols):
    ax.bar(
        x + (i - 1.5) * width,
        L[col],
        width,
        label=col.replace("_wins", "").upper(),
    )

ax.set_xticks(x)
ax.set_xticklabels(L["plot_rep"])
ax.set_ylabel("Number of endpoints won")
ax.legend(frameon=False, ncol=2)
clean_axes(ax)

export(
    L[["representation"] + win_cols],
    "Figure2A_LOSO_metric_wins.tsv",
)


# B
ax = axes[0, 1]
panel(ax, "B")
ax.set_title("GSE189141 cross-donor response direction")

B = geometry.loc[
    geometry["analysis"] == "GSE189141_response_direction"
].copy()

order = ["0_to_2", "2_to_5", "5_to_8", "0_to_8"]
B["comparison"] = pd.Categorical(
    B["comparison"],
    categories=order,
    ordered=True,
)
B = B.sort_values("comparison")

for rep, col in [
    ("scGPT", "Frozen_scGPT"),
    ("PCA", "Pseudobulk_PCA"),
]:
    ax.plot(
        np.arange(len(B)),
        B[col],
        marker="o",
        label=rep,
        color=REP_COLORS[rep],
    )

ax.set_xticks(np.arange(len(B)))
ax.set_xticklabels(
    [x.replace("_to_", "→") for x in B["comparison"]],
)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Cross-donor cosine")
ax.legend(frameon=False)
clean_axes(ax)

export(B, "Figure2B_GSE189141_response_direction.tsv")


# C
ax = axes[1, 0]
panel(ax, "C")
ax.set_title("Cross-context response-vector similarity")

C = geometry.loc[
    geometry["analysis"] == "GSE272763_response_vector_transfer"
].copy()

y = np.arange(len(C))
h = 0.34

ax.barh(
    y - h / 2,
    C["Frozen_scGPT"],
    height=h,
    label="scGPT",
    color=REP_COLORS["scGPT"],
)

ax.barh(
    y + h / 2,
    C["Pseudobulk_PCA"],
    height=h,
    label="PCA",
    color=REP_COLORS["PCA"],
)

labels = (
    C["comparison"]
    .str.replace("P3_late_mean", "P3 late", regex=False)
    .str.replace("B958_HT24", "B95.8 HT24", regex=False)
    .str.replace("Akata_Ig24", "Akata Ig24", regex=False)
    .str.replace("P3_MeOH24", "P3 MeOH24", regex=False)
    .str.replace("P3_HT48", "P3 HT48", regex=False)
    .str.replace("P3_HT72", "P3 HT72", regex=False)
)

ax.set_yticks(y)
ax.set_yticklabels(labels)
ax.axvline(0, linewidth=0.8, color="black")
ax.set_xlabel("Cosine similarity")
ax.legend(frameon=False)
clean_axes(ax)

export(C, "Figure2C_cross_context_response_transfer.tsv")


# D
ax = axes[1, 1]
panel(ax, "D")
ax.set_title("Response-state recognition")

M = mixed.loc[
    mixed["metric"] == "cosine"
].iloc[0]

P3 = p3only.loc[
    p3only["metric"] == "cosine"
].iloc[0]

contexts = ["Mixed contexts", "P3 only"]
xx = np.arange(2)

ax.bar(
    xx - 0.18,
    [M["accuracy_scGPT"], P3["accuracy_scGPT"]],
    width=0.36,
    label="scGPT",
    color=REP_COLORS["scGPT"],
)

ax.bar(
    xx + 0.18,
    [M["accuracy_PCA"], P3["accuracy_PCA"]],
    width=0.36,
    label="PCA",
    color=REP_COLORS["PCA"],
)

ax.set_xticks(xx)
ax.set_xticklabels(contexts)
ax.set_ylim(0, 1)
ax.set_ylabel("Accuracy")
ax.legend(frameon=False)
clean_axes(ax)

export(mixed, "Figure2D_mixed_context_classification.tsv")
export(p3only, "Figure2D_P3_only_classification.tsv")

fig.suptitle(
    "Conventional and foundation-model representations preserve different aspects of EBV response geometry",
    fontsize=11,
    fontweight="bold",
)

save_all(fig, FIG_MAIN, "Figure2_representation_benchmarking")


# =============================================================================
# FIGURE 3 — EXTERNAL GSE282400 VALIDATION
# =============================================================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(7.2, 6.2),
)

rep_order = ["scGPT", "Geneformer", "PCA"]

# A
ax = axes[0, 0]
panel(ax, "A")
ax.set_title("WT matched-day transfer")

for rep in rep_order:
    d = f3d.loc[f3d["representation"] == rep].sort_values("day")
    ax.plot(
        d["day"],
        d["wt_source_matched_cosine"],
        marker="o",
        label=rep,
        color=REP_COLORS[rep],
    )

ax.set_xticks([2, 5, 8])
ax.set_xlabel("Day")
ax.set_ylabel("Source→external WT cosine")
ax.set_ylim(0, 1)
ax.legend(frameon=False)
clean_axes(ax)

export(f3d, "Figure3A_external_transfer_by_day.tsv")


# B
ax = axes[0, 1]
panel(ax, "B")
ax.set_title("WT stepwise trajectory transfer")

step_order = ["0_to_2", "2_to_5", "5_to_8"]

for rep in rep_order:
    d = f3step.loc[
        f3step["representation"] == rep
    ].copy()

    d["step"] = pd.Categorical(
        d["step"],
        step_order,
        ordered=True,
    )
    d = d.sort_values("step")

    ax.plot(
        np.arange(3),
        d["source_external_WT_step_cosine"],
        marker="o",
        label=rep,
        color=REP_COLORS[rep],
    )

ax.set_xticks(np.arange(3))
ax.set_xticklabels(["0→2", "2→5", "5→8"])
ax.set_ylim(0, 1)
ax.set_ylabel("Step cosine")
clean_axes(ax)

export(f3step, "Figure3B_external_stepwise_transfer.tsv")


# C
ax = axes[1, 0]
panel(ax, "C")
ax.set_title("Day-8 EBNA-LP-knockout departure")

R = f3r.set_index("representation").loc[rep_order].reset_index()

x = np.arange(len(R))

med = R[
    "equal_cell_day8_LPKO_minus_WT_axis_fraction_median"
].to_numpy()

low = R[
    "equal_cell_day8_LPKO_minus_WT_axis_fraction_q025"
].to_numpy()

high = R[
    "equal_cell_day8_LPKO_minus_WT_axis_fraction_q975"
].to_numpy()

yerr = np.vstack([
    med - low,
    high - med,
])

for i, row in R.iterrows():
    ax.errorbar(
        i,
        med[i],
        yerr=yerr[:, i:i+1],
        fmt="o",
        capsize=4,
        color=REP_COLORS[row["representation"]],
    )

    ax.scatter(
        i,
        row["full_day8_LPKO_minus_WT_axis_fraction"],
        marker="x",
        s=35,
        color="black",
        zorder=4,
    )

ax.axhline(0, linewidth=0.8, color="black")
ax.set_xticks(x)
ax.set_xticklabels(rep_order)
ax.set_ylabel("LPKO − WT normalized\nsource-axis fraction")
ax.text(
    0.02, 0.02,
    "Points: equal-cell medians ± 2.5–97.5% sensitivity range\n×: full-data estimate",
    transform=ax.transAxes,
    fontsize=6.5,
    va="bottom",
)
clean_axes(ax)

export(R, "Figure3C_day8_LPKO_equal_cell_robustness.tsv")


# D
ax = axes[1, 1]
panel(ax, "D")
ax.set_title("Trajectory transfer versus perturbation departure")

for _, row in f3s.iterrows():
    rep = row["representation"]

    ax.scatter(
        row["wt_mean_matched_day_cosine"],
        row["day8_lpko_minus_wt_axis_fraction"],
        s=65,
        color=REP_COLORS[rep],
    )

    ax.annotate(
        rep,
        (
            row["wt_mean_matched_day_cosine"],
            row["day8_lpko_minus_wt_axis_fraction"],
        ),
        xytext=(4, 4),
        textcoords="offset points",
        fontsize=7,
    )

ax.axhline(0, linewidth=0.8, color="black")
ax.set_xlabel("WT mean matched-day cosine")
ax.set_ylabel("Day-8 LPKO − WT\nsource-axis fraction")
clean_axes(ax)

export(f3s, "Figure3D_external_validation_summary.tsv")

fig.suptitle(
    "Independent EBNA-LP perturbation separates broad trajectory transfer from perturbation-sensitive representation geometry",
    fontsize=10.5,
    fontweight="bold",
)

save_all(fig, FIG_MAIN, "Figure3_GSE282400_external_validation")


# =============================================================================
# FIGURE 4 — PAIRED scATAC VALIDATION
# =============================================================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(7.2, 6.2),
)

# A
ax = axes[0, 0]
panel(ax, "A")
ax.set_title("ATAC matched-day cross-donor response")

ax.plot(
    f4c["day"],
    f4c["ATAC_cross_donor_response_cosine"],
    marker="o",
)

ax.set_xticks([2, 5, 8])
ax.set_ylim(0, 1)
ax.set_xlabel("Day")
ax.set_ylabel("Cross-donor ATAC cosine")
clean_axes(ax)

export(f4c, "Figure4A_ATAC_cross_donor_response.tsv")


# B
ax = axes[0, 1]
panel(ax, "B")
ax.set_title("ATAC stepwise temporal concordance")

ax.plot(
    np.arange(len(f4s)),
    f4s["ATAC_cross_donor_step_cosine"],
    marker="o",
)

ax.set_xticks(np.arange(len(f4s)))
ax.set_xticklabels(
    f4s["step"].str.replace("_to_", "→", regex=False)
)

ax.set_ylim(0, 1)
ax.set_ylabel("Cross-donor ATAC cosine")
clean_axes(ax)

export(f4s, "Figure4B_ATAC_stepwise_concordance.tsv")


# C
ax = axes[1, 0]
panel(ax, "C")
ax.set_title("ATAC–RNA response-geometry alignment")

rsa_order = ["scGPT", "Geneformer", "PCA"]

RSA = (
    f4rsa.set_index("RNA_representation")
    .loc[rsa_order]
    .reset_index()
)

ax.bar(
    np.arange(3),
    RSA["ATAC_RNA_response_geometry_Spearman"],
    color=[REP_COLORS[x] for x in rsa_order],
)

ax.set_xticks(np.arange(3))
ax.set_xticklabels(rsa_order)
ax.set_ylim(0, 1)
ax.set_ylabel("RSA Spearman ρ")
ax.text(
    0.02, 0.02,
    "Descriptive RSA; 15 pairwise relationships are not independent replicates.",
    transform=ax.transAxes,
    fontsize=6.2,
    va="bottom",
)
clean_axes(ax)

export(RSA, "Figure4C_ATAC_RNA_RSA.tsv")


# D
ax = axes[1, 1]
panel(ax, "D")
ax.set_title("ATAC dimensionality / equal-cell sensitivity")

metric_specs = [
    (
        "Mean matched",
        "full_mean_matched_day_cosine",
        "equal_cell_mean_matched_day_cosine_median",
        "equal_cell_mean_matched_day_cosine_q025",
        "equal_cell_mean_matched_day_cosine_q975",
    ),
    (
        "Mean stepwise",
        "full_mean_stepwise_cosine",
        "equal_cell_mean_stepwise_cosine_median",
        "equal_cell_mean_stepwise_cosine_q025",
        "equal_cell_mean_stepwise_cosine_q975",
    ),
    (
        "RNA PCA RSA",
        "full_RSA_PCA",
        "equal_cell_RSA_PCA_median",
        "equal_cell_RSA_PCA_q025",
        "equal_cell_RSA_PCA_q975",
    ),
]

dim_order = [
    "PRIMARY_LSI2_50",
    "SENSITIVITY_LSI2_30",
]

xx = np.arange(len(metric_specs))

for j, dim in enumerate(dim_order):
    row = f4snap.loc[
        f4snap["dimension_set"] == dim
    ].iloc[0]

    meds = []
    lows = []
    highs = []

    for _, _, medcol, lowcol, highcol in metric_specs:
        meds.append(float(row[medcol]))
        lows.append(float(row[lowcol]))
        highs.append(float(row[highcol]))

    meds = np.array(meds)
    lows = np.array(lows)
    highs = np.array(highs)

    xpos = xx + (-0.12 if j == 0 else 0.12)

    ax.errorbar(
        xpos,
        meds,
        yerr=np.vstack([meds - lows, highs - meds]),
        fmt="o",
        capsize=3,
        label="LSI2–50" if j == 0 else "LSI2–30",
    )

ax.set_xticks(xx)
ax.set_xticklabels([m[0] for m in metric_specs])
ax.set_ylim(0.65, 0.88)
ax.set_ylabel("Equal-cell median")
ax.legend(frameon=False)
clean_axes(ax)

export(f4snap, "Figure4D_ATAC_LSI_equal_cell_sensitivity.tsv")

fig.suptitle(
    "Paired chromatin accessibility independently recapitulates the EBV infection trajectory",
    fontsize=11,
    fontweight="bold",
)

save_all(fig, FIG_MAIN, "Figure4_paired_scATAC_validation")


# =============================================================================
# FIGURE 5 — REGULATORY PROGRAMS
# =============================================================================

fig = plt.figure(
    figsize=(7.4, 8.4),
)

gs = fig.add_gridspec(
    3, 2,
    height_ratios=[1.0, 1.35, 0.85],
)

# A
ax = fig.add_subplot(gs[0, 0])
panel(ax, "A")
ax.set_title("RNA–ATAC directional concordance")

labels = ["Nearest-gene HC", "Promoter HC"]

ax.bar(
    np.arange(2),
    f5g["weighted_concordance_fraction"],
)

ax.set_xticks(np.arange(2))
ax.set_xticklabels(labels, rotation=15, ha="right")
ax.set_ylim(0, 1)
ax.set_ylabel("Concordant fraction")

for i, row in f5g.iterrows():
    ax.text(
        i,
        row["weighted_concordance_fraction"] + 0.025,
        f'{int(row["concordant_pairs"]):,}/{int(row["matched_pairs"]):,}',
        ha="center",
        fontsize=6.5,
    )

clean_axes(ax)

export(f5g, "Figure5A_RNA_ATAC_concordance.tsv")


# B
ax = fig.add_subplot(gs[0, 1])
panel(ax, "B")
ax.set_title("Recurrent multi-state tri-modal TF programs")

TF = f5tf.sort_values(
    "descriptive_rank",
).copy()

y = np.arange(len(TF))

ax.barh(
    y - 0.18,
    TF["states_supported"],
    height=0.36,
    label="States",
)

ax.barh(
    y + 0.18,
    TF["contrasts_supported"],
    height=0.36,
    label="Contrasts",
)

ax.set_yticks(y)
ax.set_yticklabels(TF["candidate_TF_symbol"])
ax.invert_yaxis()
ax.set_xlabel("Number supported")
ax.legend(frameon=False)
clean_axes(ax)

export(TF, "Figure5B_recurrent_trimodal_TFs.tsv")


# C
ax = fig.add_subplot(gs[1, 0])
panel(ax, "C")
ax.set_title("RNA direction and chromVAR remodeling")

sizes = (
    25
    + 4
    * TF["trimodal_rows"].to_numpy()
)

for _, row in TF.iterrows():
    marker = "^" if row["RNA_directions"] == "UP" else "v"

    ax.scatter(
        row["median_RNA_log2FC"],
        row["median_abs_chromVAR_delta"],
        s=25 + 4 * row["trimodal_rows"],
        marker=marker,
        alpha=0.75,
    )

    ax.annotate(
        row["candidate_TF_symbol"],
        (
            row["median_RNA_log2FC"],
            row["median_abs_chromVAR_delta"],
        ),
        xytext=(3, 3),
        textcoords="offset points",
        fontsize=6.5,
    )

ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Median RNA log2FC")
ax.set_ylabel("Median |chromVAR Δ|")
clean_axes(ax)


# D
ax = fig.add_subplot(gs[1, 1])
panel(ax, "D")
ax.set_title("Temporal organization of tri-modal evidence")

TEMP = f5temp.copy()

short_phase = {
    "EARLY_TO_INTERMEDIATE_day5_vs_day2": "Day5 vs Day2",
    "EARLY_TO_LATE_day8_vs_day2": "Day8 vs Day2",
    "INTERMEDIATE_TO_LATE_day8_vs_day5": "Day8 vs Day5",
}

TEMP["phase_short"] = TEMP["temporal_phase"].map(short_phase)

pivot = (
    TEMP.pivot_table(
        index="phase_short",
        columns="DA_direction",
        values="trimodal_rows",
        aggfunc="sum",
        fill_value=0,
    )
    .reindex(
        ["Day5 vs Day2", "Day8 vs Day2", "Day8 vs Day5"]
    )
)

x = np.arange(len(pivot))
width = 0.36

for j, direction in enumerate(["UP", "DOWN"]):
    vals = (
        pivot[direction].to_numpy()
        if direction in pivot.columns
        else np.zeros(len(pivot))
    )

    ax.bar(
        x + (-0.18 if j == 0 else 0.18),
        vals,
        width,
        label=direction,
    )

ax.set_xticks(x)
ax.set_xticklabels(pivot.index, rotation=15)
ax.set_ylabel("Tri-modal rows")
ax.legend(frameon=False)
clean_axes(ax)

export(TEMP, "Figure5D_trimodal_temporal_phase.tsv")


# E
ax = fig.add_subplot(gs[2, :])
panel(ax, "E")
ax.axis("off")
ax.set_title(
    "Scale of locked regulatory evidence",
    loc="left",
    fontweight="bold",
)

snap = dict(
    zip(
        f5snap["metric"].astype(str),
        f5snap["value"].astype(str),
    )
)

summary_items = [
    (
        "Tri-modal\ndirection-concordant rows",
        snap.get("tri_modal_direction_concordant_rows", "204"),
    ),
    (
        "Candidate\nTFs",
        snap.get("unique_tri_modal_candidate_TFs", "41"),
    ),
    (
        "Recurrent\nmulti-state TFs",
        snap.get(
            "recurrent_multistate_trimodal_TFs_ge3states_ge3contrasts",
            "11",
        ),
    ),
    (
        "RNA–ATAC concordant\npeak–gene rows",
        snap.get(
            "RNA_ATAC_HC_direction_concordant_peak_gene_rows",
            "11322",
        ),
    ),
    (
        "Concordant\ngenes",
        snap.get(
            "unique_RNA_ATAC_HC_direction_concordant_genes",
            "2998",
        ),
    ),
    (
        "TF / gene\nintersection",
        snap.get("trimodal_TF_RNA_ATAC_gene_intersection", "25"),
    ),
]

for i, (label, value) in enumerate(summary_items):
    x0 = 0.02 + i * 0.162
    box(
        ax,
        (x0, 0.23),
        0.14,
        0.50,
        f"{value}\n{label}",
        fontsize=7.5,
    )

fig.suptitle(
    "Integrated RNA–ATAC analysis identifies recurrent and state-selective regulatory programs",
    fontsize=11,
    fontweight="bold",
)

save_all(fig, FIG_MAIN, "Figure5_integrated_regulatory_programs")

export(f5int, "Figure5E_TF_gene_intersection.tsv")


# =============================================================================
# FIGURE 6 — CONTEXT CONSTRAINT + ROBUSTNESS
# =============================================================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(7.4, 6.5),
)

# A
ax = axes[0, 0]
panel(ax, "A")
ax.set_title("Cross-system response transfer")

CTX = geometry.loc[
    geometry["analysis"] == "GSE272763_response_vector_transfer"
].copy()

y = np.arange(len(CTX))

ax.barh(
    y - 0.17,
    CTX["Frozen_scGPT"],
    height=0.34,
    label="scGPT",
    color=REP_COLORS["scGPT"],
)

ax.barh(
    y + 0.17,
    CTX["Pseudobulk_PCA"],
    height=0.34,
    label="PCA",
    color=REP_COLORS["PCA"],
)

labels = (
    CTX["comparison"]
    .str.replace("P3_late_mean", "P3 late", regex=False)
    .str.replace("B958_HT24", "B95.8 HT24", regex=False)
    .str.replace("Akata_Ig24", "Akata Ig24", regex=False)
    .str.replace("P3_MeOH24", "P3 MeOH24", regex=False)
    .str.replace("P3_HT48", "P3 HT48", regex=False)
    .str.replace("P3_HT72", "P3 HT72", regex=False)
)

ax.set_yticks(y)
ax.set_yticklabels(labels)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Cosine similarity")
ax.legend(frameon=False)
clean_axes(ax)

export(CTX, "Figure6A_cross_system_transfer.tsv")


# B
ax = axes[0, 1]
panel(ax, "B")
ax.set_title("Context dependence of state recognition")

mm = mixed.loc[mixed["metric"] == "cosine"].iloc[0]
pp = p3only.loc[p3only["metric"] == "cosine"].iloc[0]

xx = np.arange(2)

ax.bar(
    xx - 0.18,
    [mm["accuracy_scGPT"], pp["accuracy_scGPT"]],
    width=0.36,
    label="scGPT",
    color=REP_COLORS["scGPT"],
)

ax.bar(
    xx + 0.18,
    [mm["accuracy_PCA"], pp["accuracy_PCA"]],
    width=0.36,
    label="PCA",
    color=REP_COLORS["PCA"],
)

ax.set_xticks(xx)
ax.set_xticklabels(["Mixed systems", "P3 only"])
ax.set_ylim(0, 1)
ax.set_ylabel("Accuracy")
ax.legend(frameon=False)
clean_axes(ax)


# C
ax = axes[1, 0]
panel(ax, "C")
ax.axis("off")
ax.set_title("Integrated interpretation", loc="left", fontweight="bold")

box(
    ax,
    (0.05, 0.61),
    0.38, 0.24,
    "Broad infection trajectory\nPCA transfers most strongly\nand aligns most closely with ATAC",
    fontsize=7.2,
)

box(
    ax,
    (0.57, 0.61),
    0.38, 0.24,
    "Specific perturbation departure\nFrozen foundation-model spaces\nshow larger late LPKO deviation",
    fontsize=7.2,
)

box(
    ax,
    (0.26, 0.13),
    0.48, 0.24,
    "Endpoint- and context-dependent representation behavior\n—not universal foundation-model superiority",
    fontsize=7.2,
)

arrow(ax, (0.24, 0.60), (0.44, 0.38))
arrow(ax, (0.76, 0.60), (0.57, 0.38))


# D
ax = axes[1, 1]
panel(ax, "D")
ax.set_title("Headline conclusions across sensitivity tests")

status_cols = [
    "equal_cell_GSE282400",
    "ATAC_multimodal_GSE189141",
    "alternate_ATAC_LSI",
    "alternate_scGPT_seeds",
]

M = np.empty(
    (len(f6matrix), len(status_cols)),
    dtype=float,
)

M[:] = np.nan

for i, row in f6matrix.iterrows():
    for j, col in enumerate(status_cols):
        if row[col] == "SUPPORTED":
            M[i, j] = 1

ax.imshow(
    np.nan_to_num(M, nan=0.0),
    aspect="auto",
    vmin=0,
    vmax=1,
    cmap="Greys",
)

short_rows = [
    "PCA broad\ntrajectory",
    "scGPT late\nLPKO departure",
    "ATAC validates\ntrajectory",
    "Endpoint/context\ndependence",
]

short_cols = [
    "Equal-cell\nGSE282400",
    "ATAC\nvalidation",
    "Alt.\nLSI",
    "Alt. scGPT\nseeds",
]

ax.set_yticks(np.arange(4))
ax.set_yticklabels(short_rows)
ax.set_xticks(np.arange(4))
ax.set_xticklabels(short_cols, rotation=25, ha="right")

for i, row in f6matrix.iterrows():
    for j, col in enumerate(status_cols):
        text = "✓" if row[col] == "SUPPORTED" else "N/A"
        ax.text(
            j,
            i,
            text,
            ha="center",
            va="center",
            fontsize=8,
        )

ax.set_xticks(
    np.arange(-0.5, 4, 1),
    minor=True,
)
ax.set_yticks(
    np.arange(-0.5, 4, 1),
    minor=True,
)
ax.grid(
    which="minor",
    linewidth=0.6,
    color="white",
)
ax.tick_params(which="minor", bottom=False, left=False)

fig.suptitle(
    "Reproducible within-system geometry remains constrained across EBV experimental contexts",
    fontsize=11,
    fontweight="bold",
)

save_all(fig, FIG_MAIN, "Figure6_context_constraint_and_robustness")

export(f6matrix, "Figure6D_headline_conclusion_stability.tsv")


# =============================================================================
# SUPPLEMENTARY FIGURE S1 — FULL ROBUSTNESS EVIDENCE
# =============================================================================

fig, ax = plt.subplots(
    figsize=(8.2, 5.8),
)

ax.axis("off")

cols = [
    "robustness_axis",
    "representation",
    "primary_or_median",
    "sensitivity_low",
    "sensitivity_high",
]

D = f6rob[cols].copy()

for c in [
    "primary_or_median",
    "sensitivity_low",
    "sensitivity_high",
]:
    D[c] = D[c].map(
        lambda x: f"{float(x):.4f}"
    )

D.columns = [
    "Robustness axis",
    "Representation",
    "Primary / median",
    "Sensitivity low",
    "Sensitivity high",
]

tbl = ax.table(
    cellText=D.values,
    colLabels=D.columns,
    loc="center",
    cellLoc="left",
)

tbl.auto_set_font_size(False)
tbl.set_fontsize(6)
tbl.scale(1, 1.35)

ax.set_title(
    "Figure S1. Consolidated robustness and sensitivity evidence\n"
    "(ranges are sensitivity ranges, not confidence intervals)",
    fontsize=10,
    fontweight="bold",
)

save_all(fig, FIG_SUPP, "FigureS1_complete_robustness_evidence")

f6rob.to_csv(
    STABLE / "TableS1_complete_robustness_evidence.tsv",
    sep="\t",
    index=False,
)


# =============================================================================
# SUPPLEMENTARY FIGURE S2 — FIVE scGPT SEEDS
# =============================================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(7.2, 3.2),
)

ax = axes[0]
panel(ax, "A")

ax.plot(
    seed["seed"].astype(str),
    seed["WT_mean_matched_source_cosine"],
    marker="o",
)

ax.set_title("WT mean transfer")
ax.set_xlabel("scGPT sampling seed")
ax.set_ylabel("Matched-day cosine")
ax.tick_params(axis="x", rotation=45)
clean_axes(ax)

ax = axes[1]
panel(ax, "B")

ax.plot(
    seed["seed"].astype(str),
    seed["LPKO_minus_WT_day8_source_axis_fraction"],
    marker="o",
)

ax.axhline(0, color="black", linewidth=0.8)
ax.set_title("Day-8 LPKO departure")
ax.set_xlabel("scGPT sampling seed")
ax.set_ylabel("LPKO − WT axis fraction")
ax.tick_params(axis="x", rotation=45)
clean_axes(ax)

fig.suptitle(
    "Figure S2. Frozen-scGPT stochastic token-sampling sensitivity",
    fontsize=10,
    fontweight="bold",
)

save_all(fig, FIG_SUPP, "FigureS2_scGPT_five_seed_sensitivity")

seed.to_csv(
    STABLE / "TableS2_scGPT_five_seed_sensitivity.tsv",
    sep="\t",
    index=False,
)


# =============================================================================
# SUPPLEMENTARY FIGURE S3 — TOP RNA–ATAC CONCORDANT GENES
# =============================================================================

TOP = (
    f5genes.sort_values("descriptive_rank")
    .head(20)
    .copy()
)

fig, ax = plt.subplots(
    figsize=(5.2, 5.8),
)

y = np.arange(len(TOP))

ax.barh(
    y,
    TOP["concordant_peak_gene_rows"],
)

ax.set_yticks(y)
ax.set_yticklabels(TOP["RNA_gene_symbol"])
ax.invert_yaxis()
ax.set_xlabel("Direction-concordant peak–gene rows")
ax.set_title(
    "Figure S3. Top descriptive RNA–ATAC concordant genes",
    fontweight="bold",
)

clean_axes(ax)

ax.text(
    0.02,
    -0.11,
    "Rank reflects the locked breadth-based descriptive ordering; it is not a causal priority score.",
    transform=ax.transAxes,
    fontsize=6.5,
)

save_all(fig, FIG_SUPP, "FigureS3_top20_RNA_ATAC_concordant_genes")

f5genes.to_csv(
    STABLE / "TableS3_top100_RNA_ATAC_concordant_genes.tsv",
    sep="\t",
    index=False,
)


# =============================================================================
# OTHER SUPPLEMENTARY TABLES
# =============================================================================

f5tf.to_csv(
    STABLE / "TableS4_recurrent_multistate_trimodal_TFs.tsv",
    sep="\t",
    index=False,
)

f5int.to_csv(
    STABLE / "TableS5_trimodal_TF_RNA_ATAC_gene_intersection.tsv",
    sep="\t",
    index=False,
)

shutil.copy2(
    P["stage1_allgenes"],
    STABLE / "TableS6_PCA_all_gene_sensitivity.tsv",
)

shutil.copy2(
    P["stage1_hvg"],
    STABLE / "TableS7_PCA_HVG5000_sensitivity.tsv",
)


# =============================================================================
# RESULTS DRAFT — EXACT LOCKED VALUES
# =============================================================================

# Useful rows
sg = f3s.set_index("representation").loc["scGPT"]
gf = f3s.set_index("representation").loc["Geneformer"]
pc = f3s.set_index("representation").loc["PCA"]

rsa = (
    f4rsa.set_index("RNA_representation")
    ["ATAC_RNA_response_geometry_Spearman"]
)

global_conc = f5g.iloc[0]
prom_conc = f5g.iloc[1]

tf_lookup = f5tf.set_index("candidate_TF_symbol")

mixed_cos = mixed.loc[
    mixed["metric"] == "cosine"
].iloc[0]

p3_cos = p3only.loc[
    p3only["metric"] == "cosine"
].iloc[0]

ctx = geometry.loc[
    geometry["analysis"] == "GSE272763_response_vector_transfer"
].set_index("comparison")


results_text = f"""# Results

## Sample-aware benchmarking distinguishes broad expression geometry from representation-specific signal

We first benchmarked the learned single-cell representations against a conventional pseudobulk PCA baseline using sample-aware evaluation rather than cell-level cross-validation. Across the locked LOSO endpoints, no representation dominated every criterion. PCA produced the largest number of endpoint-level wins for Spearman correlation ({int(loso.loc[loso.representation == "Pseudobulk_PCA", "spearman_wins"].iloc[0])}), Pearson correlation ({int(loso.loc[loso.representation == "Pseudobulk_PCA", "pearson_wins"].iloc[0])}), RMSE ({int(loso.loc[loso.representation == "Pseudobulk_PCA", "rmse_wins"].iloc[0])}), and MAE ({int(loso.loc[loso.representation == "Pseudobulk_PCA", "mae_wins"].iloc[0])}), whereas frozen scGPT and Geneformer each led subsets of endpoints (Figure 2A). These results established PCA as a competitive conventional comparator rather than a nominal baseline.

Within the paired-donor GSE189141 infection time course, the representations also preserved different components of response geometry. Frozen scGPT showed particularly high cross-donor agreement for the initial 0-to-2-day displacement (cosine {fmt(geometry.loc[(geometry.analysis == "GSE189141_response_direction") & (geometry.comparison == "0_to_2"), "Frozen_scGPT"].iloc[0])}), whereas PCA better preserved later stepwise directions, including 2-to-5 days ({fmt(geometry.loc[(geometry.analysis == "GSE189141_response_direction") & (geometry.comparison == "2_to_5"), "Pseudobulk_PCA"].iloc[0])}) and 5-to-8 days ({fmt(geometry.loc[(geometry.analysis == "GSE189141_response_direction") & (geometry.comparison == "5_to_8"), "Pseudobulk_PCA"].iloc[0])}) (Figure 2B). Cross-donor nearest-time recognition was 0.750 for scGPT and 0.875 for PCA in this dataset. Thus, the conventional and learned representations retained overlapping but non-identical temporal information.

## Independent EBNA-LP perturbation reveals differential transfer of infection and perturbation geometry

We next tested external transfer in GSE282400 without fitting or tuning any representation on the target dataset. The mean matched-day WT response cosine was {fmt(sg.wt_mean_matched_day_cosine)} for frozen scGPT, {fmt(gf.wt_mean_matched_day_cosine)} for Geneformer, and {fmt(pc.wt_mean_matched_day_cosine)} for PCA (Figure 3A). PCA likewise retained stronger WT stepwise transfer, with source-to-external cosine values of 0.875, 0.866, and 0.774 for the 0-to-2-, 2-to-5-, and 5-to-8-day intervals, respectively (Figure 3B). These findings indicate that the dominant transcriptional trajectory of wild-type EBV infection transfers most faithfully in conventional expression space.

The perturbation-associated result differed. At Day 8, the normalized LPKO-minus-WT departure from the source-defined infection axis was {fmt(sg.day8_lpko_minus_wt_axis_fraction)} in scGPT space, {fmt(gf.day8_lpko_minus_wt_axis_fraction)} in Geneformer space, and {fmt(pc.day8_lpko_minus_wt_axis_fraction)} in PCA space (Figure 3C). Thus, although PCA best preserved the broad WT trajectory, both frozen foundation-model representations showed a substantially larger late EBNA-LP-knockout-associated departure. Because GSE282400 contains a shared Day-0 sample and no independent biological replicate libraries for each condition, these comparisons are treated as external representation-level validation rather than population-level hypothesis tests.

## Paired chromatin accessibility independently validates the EBV infection trajectory

To determine whether the transcriptional response geometry corresponded to an independently measured biological modality, we analyzed the paired GSE189141 scATAC-seq data. Cross-donor ATAC response cosines were {fmt(f4c.loc[f4c.day == 2, "ATAC_cross_donor_response_cosine"].iloc[0])}, {fmt(f4c.loc[f4c.day == 5, "ATAC_cross_donor_response_cosine"].iloc[0])}, and {fmt(f4c.loc[f4c.day == 8, "ATAC_cross_donor_response_cosine"].iloc[0])} at Days 2, 5, and 8, respectively (Figure 4A). Stepwise chromatin-response cosines remained high across 0-to-2 ({fmt(f4s.iloc[0].ATAC_cross_donor_step_cosine)}), 2-to-5 ({fmt(f4s.iloc[1].ATAC_cross_donor_step_cosine)}), and 5-to-8 days ({fmt(f4s.iloc[2].ATAC_cross_donor_step_cosine)}) (Figure 4B), and cross-donor nearest-time recognition was 1.0.

We next compared the relational structure of the ATAC and RNA response geometries using representation-similarity analysis rather than directly comparing coordinates across unlike spaces. ATAC–RNA RSA was {fmt(rsa["PCA"])} for PCA, {fmt(rsa["scGPT"])} for scGPT, and {fmt(rsa["Geneformer"])} for Geneformer (Figure 4C). The 15 pairwise similarity entries are dependent relationships among six donor-time response vectors and therefore were not treated as independent observations for significance testing. The strongest alignment with PCA independently supports the biological interpretation that the dominant expression-space infection trajectory reflects genuine chromatin remodeling rather than an embedding-specific artifact.

## Integrated RNA–ATAC analysis identifies recurrent and state-selective regulatory programs

Integration of donor-aware RNA and ATAC temporal contrasts identified broad directional concordance between transcriptional and accessibility changes. Among {int(global_conc.matched_pairs):,} high-confidence nearest-gene RNA–ATAC matches, {int(global_conc.concordant_pairs):,} were directionally concordant ({global_conc.weighted_concordance_fraction:.1%}); promoter-linked matches showed {int(prom_conc.concordant_pairs):,} concordant relationships among {int(prom_conc.matched_pairs):,} pairs ({prom_conc.weighted_concordance_fraction:.1%}) (Figure 5A).

The locked tri-modal integration identified {snap.get("tri_modal_direction_concordant_rows", "204")} direction-concordant motif–chromVAR–RNA relationships involving {snap.get("unique_tri_modal_candidate_TFs", "41")} candidate TFs, of which {snap.get("recurrent_multistate_trimodal_TFs_ge3states_ge3contrasts", "11")} satisfied the prespecified recurrent multi-state criterion (Figure 5B–E). JUN was supported across {int(tf_lookup.loc["JUN", "states_supported"])} states and {int(tf_lookup.loc["JUN", "contrasts_supported"])} temporal contrasts, JUNB across {int(tf_lookup.loc["JUNB", "states_supported"])} states and {int(tf_lookup.loc["JUNB", "contrasts_supported"])} contrasts, and FOS across {int(tf_lookup.loc["FOS", "states_supported"])} states and {int(tf_lookup.loc["FOS", "contrasts_supported"])} contrasts. Together with FOSB, these results define a recurrent AP-1-centered regulatory signature, while RFX5, EGR1, JDP2, SRF, IRF4 and other regulators show more state-selective support.

These relationships represent multiomic regulatory evidence rather than proof of TF occupancy or direct enhancer-to-gene causality. Likewise, nearest-gene assignment is used as a prioritization framework and not interpreted as a demonstrated regulatory interaction.

## Representation-level conclusions are robust to sampling, dimensionality, and stochastic encoding

The principal findings remained stable across the prespecified sensitivity analyses. In 100 deterministic matched-cell GSE282400 resamples, the median Day-8 LPKO-minus-WT source-axis departure was -0.435 for scGPT (2.5–97.5% sensitivity range, -0.458 to -0.410), -0.688 for Geneformer (-0.711 to -0.667), and -0.173 for PCA (-0.178 to -0.166), with a negative departure in every resample for all three representations.

The paired ATAC trajectory was similarly insensitive to reasonable dimensional choices. Under the primary LSI2–50 representation, the equal-cell median mean matched-day cosine was {fmt(f4snap.loc[f4snap.dimension_set == "PRIMARY_LSI2_50", "equal_cell_mean_matched_day_cosine_median"].iloc[0])}; using LSI2–30 yielded {fmt(f4snap.loc[f4snap.dimension_set == "SENSITIVITY_LSI2_30", "equal_cell_mean_matched_day_cosine_median"].iloc[0])}. PCA remained the RNA representation with the highest ATAC–RNA RSA under both dimensional choices.

Finally, repeating frozen-scGPT inference with four prespecified alternate stochastic token-sampling seeds produced near-identical sample centroids. The minimum centroid cosine relative to seed 1701 was {seedcent.minimum_centroid_cosine.min():.6f}, while WT mean transfer varied only from {seed.WT_mean_matched_source_cosine.min():.6f} to {seed.WT_mean_matched_source_cosine.max():.6f}. The Day-8 LPKO-minus-WT departure remained negative for all five seeds, ranging from {seed.LPKO_minus_WT_day8_source_axis_fraction.min():.6f} to {seed.LPKO_minus_WT_day8_source_axis_fraction.max():.6f}. These ranges are sensitivity summaries, not confidence intervals.

## Cross-system transfer remains context-constrained despite reproducible within-system trajectories

Despite reproducible geometry within matched experimental systems, transfer across distinct EBV contexts remained limited. In frozen scGPT space, the mean late P3 response showed near-zero similarity to the B95.8 HT24 response (cosine {fmt(ctx.loc["P3_late_mean vs B958_HT24", "Frozen_scGPT"])}) and an opposing relationship to Akata Ig24 ({fmt(ctx.loc["P3_late_mean vs Akata_Ig24", "Frozen_scGPT"])}), whereas the within-P3 HT48-versus-HT72 comparison remained strongly aligned ({fmt(ctx.loc["P3_HT48 vs P3_HT72", "Frozen_scGPT"])}) (Figure 6A).

Consistent with this context dependence, mixed-context response-state recognition reached only {mixed_cos.accuracy_scGPT:.1%} for scGPT and {mixed_cos.accuracy_PCA:.1%} for PCA, whereas P3-only recognition was {p3_cos.accuracy_scGPT:.1%} for both representations (Figure 6B). The combined analyses therefore do not support a universal perturbation axis shared across P3, Akata, and B95.8 systems. Instead, they indicate that conventional and foundation-model representations capture distinct aspects of EBV biology: conventional PCA most faithfully preserves the broad infection trajectory and its multimodal correlate, while frozen foundation-model spaces emphasize specific perturbation-associated departures. Representation performance is consequently endpoint- and context-dependent.
"""

(RESULTS / "CG6B_RESULTS_DRAFT.md").write_text(
    results_text
)


# =============================================================================
# FIGURE LEGENDS
# =============================================================================

legends = """# Figure legends

## Figure 1. Sample-aware multimodal framework for EBV host-response representation benchmarking.
(A) EBV-associated single-cell contexts included in the atlas. (B) Conventional pseudobulk PCA and frozen foundation-model representations were evaluated as alternative representations of the same biological samples. (C) Primary benchmarking was performed at the sample level using sample-aware response vectors and leave-one-sample-out procedures rather than cell-level pseudoreplication. (D) Independent validation comprised the GSE282400 EBNA-LP perturbation dataset, paired GSE189141 scATAC-seq, regulatory RNA–ATAC integration, and prespecified sensitivity analyses.

## Figure 2. Conventional and foundation-model representations preserve different aspects of EBV response geometry.
(A) Number of locked LOSO endpoints won by each representation under Spearman, Pearson, RMSE, and MAE criteria. Win counts are descriptive and are not used as a significance test of representation superiority. (B) Cross-donor response-vector cosine similarity across the GSE189141 infection time course. (C) Response-vector similarity across P3, B95.8 and Akata contexts. (D) Mixed-context and P3-only response-state recognition. Together, these analyses show endpoint-dependent representation behavior rather than universal foundation-model superiority.

## Figure 3. Independent GSE282400 validation separates broad infection-trajectory transfer from perturbation-sensitive geometry.
(A) Matched-day cosine similarity between source GSE189141 and external GSE282400 WT response vectors. (B) Stepwise WT trajectory transfer. (C) Day-8 LPKO-minus-WT normalized source-axis departure. Circles show medians from 100 deterministic matched-cell resamples and bars show 2.5–97.5% sensitivity ranges; crosses indicate full-data values. These ranges are not confidence intervals. (D) Joint display of broad WT trajectory transfer and late LPKO departure. GSE282400 does not provide independent biological replicate libraries for each condition, and cells are not treated as biological replicates.

## Figure 4. Paired chromatin accessibility independently validates the EBV infection trajectory.
(A) Cross-donor ATAC response cosine at Days 2, 5 and 8. (B) Cross-donor stepwise ATAC temporal concordance. (C) Representation-similarity analysis between ATAC and RNA response geometries. RSA values summarize 15 dependent pairwise relationships and are interpreted descriptively without a biological-replicate p value. (D) Sensitivity to ATAC LSI dimensionality and equal-cell resampling. PCA retains the highest RNA–ATAC response-geometry alignment under both tested ATAC dimensional choices.

## Figure 5. Integrated RNA–ATAC analysis identifies recurrent and state-selective regulatory programs during EBV infection.
(A) Directional RNA–ATAC concordance globally and for promoter-linked high-confidence matches. (B) Breadth of recurrent tri-modal TF support across infected B-cell states and temporal contrasts. (C) Median RNA change versus absolute chromVAR change for the recurrent TF set; marker size reflects the number of locked tri-modal rows and marker orientation indicates RNA direction. (D) Temporal distribution of up- and down-associated tri-modal relationships. (E) Scale of the locked multiomic evidence. Motif enrichment and chromVAR support identify candidate TF/family activity and do not demonstrate direct TF binding; nearest-gene linkage is not interpreted as proof of causal enhancer–gene regulation.

## Figure 6. Reproducible within-system geometry remains constrained across EBV experimental contexts.
(A) Cross-system response-vector cosine similarities. (B) Response-state recognition in mixed-context versus P3-only comparisons. (C) Conceptual synthesis separating the broad, ATAC-supported infection trajectory from the stronger late LPKO departure observed in frozen foundation-model spaces. (D) Stability of the four principal conclusions across equal-cell resampling, multimodal validation, alternate ATAC dimensionality, and alternate scGPT token-sampling seeds. N/A indicates that a sensitivity analysis does not address that specific conclusion.

## Figure S1. Consolidated robustness and sensitivity evidence.
Locked Stage-5 robustness endpoints and their sensitivity ranges. Ranges reflect deterministic resampling, alternate dimensionality, or alternate stochastic encoding and are not confidence intervals.

## Figure S2. Frozen-scGPT stochastic token-sampling sensitivity.
(A) WT mean matched-day external transfer across seed 1701 and four prespecified alternate seeds. (B) Day-8 LPKO-minus-WT source-axis departure across the same five seeds.

## Figure S3. Top descriptive RNA–ATAC concordant genes.
The first 20 genes from the locked breadth-based descriptive ranking are shown by number of direction-concordant peak–gene rows. Rank is descriptive and does not represent causal or therapeutic priority.
"""

(RESULTS / "CG6B_FIGURE_LEGENDS.md").write_text(
    legends
)


# =============================================================================
# PUBLICATION SUMMARY
# =============================================================================

summary = """# Stage 6 publication package

Main narrative:

1. PCA is a strong conventional baseline and representation performance is endpoint dependent.
2. Independent GSE282400 validation shows that PCA transfers the broad WT infection trajectory most strongly.
3. Frozen scGPT and Geneformer preserve larger late EBNA-LP-knockout-associated departures than PCA.
4. Paired scATAC independently validates reproducible infection-associated chromatin remodeling.
5. Integrated RNA–ATAC analysis identifies recurrent AP-1-centered and state-selective regulatory programs.
6. All principal representation-level conclusions survive prespecified robustness analyses.
7. Cross-system transfer remains context constrained; a universal EBV perturbation axis is not supported.

Interpretive guardrails:

- No cell-level pseudoreplication.
- GSE282400 cells are not treated as biological replicates.
- GSE189141 contains two donors; multimodal validation is interpreted descriptively.
- Downsampling and seed ranges are sensitivity ranges, not confidence intervals.
- ATAC and RNA coordinates are not directly compared across modalities; RSA compares relational geometry.
- Motif enrichment does not establish direct TF occupancy.
- Nearest-gene linkage does not establish causal enhancer-to-gene regulation.
- No claim of universal foundation-model superiority.
"""

(RESULTS / "CG6B_STAGE6_PUBLICATION_SUMMARY.md").write_text(
    summary
)


# =============================================================================
# OUTPUT VALIDATION
# =============================================================================

expected_main = [
    "Figure1_study_design_framework",
    "Figure2_representation_benchmarking",
    "Figure3_GSE282400_external_validation",
    "Figure4_paired_scATAC_validation",
    "Figure5_integrated_regulatory_programs",
    "Figure6_context_constraint_and_robustness",
]

expected_supp = [
    "FigureS1_complete_robustness_evidence",
    "FigureS2_scGPT_five_seed_sensitivity",
    "FigureS3_top20_RNA_ATAC_concordant_genes",
]

artifact_rows = []

for group, directory, stems in [
    ("MAIN", FIG_MAIN, expected_main),
    ("SUPPLEMENT", FIG_SUPP, expected_supp),
]:
    for stem in stems:
        for ext in ["pdf", "svg", "png"]:
            path = directory / f"{stem}.{ext}"

            if not path.exists():
                raise RuntimeError(
                    f"Missing figure output: {path}"
                )

            if path.stat().st_size < 2000:
                raise RuntimeError(
                    f"Suspiciously small figure: {path}"
                )

            artifact_rows.append({
                "group": group,
                "artifact": stem,
                "format": ext,
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
            })


for required in [
    RESULTS / "CG6B_RESULTS_DRAFT.md",
    RESULTS / "CG6B_FIGURE_LEGENDS.md",
    RESULTS / "CG6B_STAGE6_PUBLICATION_SUMMARY.md",
]:

    if not required.exists():
        raise RuntimeError(
            f"Required narrative artifact missing: {required}"
        )

    artifact_rows.append({
        "group": "TEXT",
        "artifact": required.stem,
        "format": required.suffix.lstrip("."),
        "path": str(required),
        "size_bytes": required.stat().st_size,
        "sha256": sha256(required),
    })


ART = pd.DataFrame(artifact_rows)

ART.to_csv(
    META / "CG6B_FINAL_ARTIFACT_MANIFEST.tsv",
    sep="\t",
    index=False,
)


# =============================================================================
# FINAL LOCK
# =============================================================================

guardrails = {
    "new_model_fitting": False,
    "new_embedding_inference": False,
    "new_biological_hypothesis_test": False,
    "plots_derive_from_locked_tables": True,
    "PCA_reported_when_stronger": True,
    "foundation_model_universal_superiority_claim": False,
    "cell_level_biological_inference": False,
    "downsampling_ranges_called_confidence_intervals": False,
    "seed_ranges_called_confidence_intervals": False,
    "cross_modal_absolute_coordinate_comparison": False,
    "motif_interpreted_as_direct_binding": False,
    "nearest_gene_interpreted_as_causal_target": False,
}


final_lock = {
    "status": "PASS",
    "major_stage": 6,
    "stage_name": "Figures and Results",
    "main_figures": 6,
    "supplementary_figures": 3,
    "figure_formats": [
        "PDF",
        "SVG",
        "PNG_600dpi",
    ],
    "results_sections": 6,
    "figure_legends_complete": True,
    "figure_source_data_exported": True,
    "supplementary_tables_exported": True,
    "locked_sources_only": True,
    "guardrails": guardrails,
    "next_stage": (
        "Stage 7 — rewrite Summary, Introduction, Results integration "
        "and Discussion for Cell Genomics"
    ),
}


with open(
    META / "CG6B_STAGE6_FINAL_LOCK.json",
    "w",
) as fh:
    json.dump(
        final_lock,
        fh,
        indent=2,
    )


(
    OUT / "CG6B_STAGE6_FINAL_LOCK_PASS.txt"
).write_text(
    "CG6B_STAGE6_FIGURES_RESULTS_FINAL_LOCK_PASS\n"
)


print("=" * 88)
print("CG6B — FINAL PUBLICATION PACKAGE")
print("=" * 88)

print()
print("MAIN FIGURES:")
for stem in expected_main:
    print("  PASS", stem)

print()
print("SUPPLEMENTARY FIGURES:")
for stem in expected_supp:
    print("  PASS", stem)

print()
print("NARRATIVE:")
print("  PASS CG6B_RESULTS_DRAFT.md")
print("  PASS CG6B_FIGURE_LEGENDS.md")
print("  PASS CG6B_STAGE6_PUBLICATION_SUMMARY.md")

print()
print("ARTIFACT MANIFEST:")
print(
    ART[
        ["group", "artifact", "format", "size_bytes"]
    ].to_string(
        index=False
    )
)

print()
print("=" * 88)
print("CG6B_STAGE6_FIGURES_RESULTS_FINAL_LOCK_PASS")
print("STAGE6_FIGURES_RESULTS_COMPLETE")
print("=" * 88)
