from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path("/mnt/EBV_Data_2TB/EBV_virtualcell")
CE = ROOT / "cell_genomics_enhancement"

SRC = (
    CE
    / "CG1E_sample_aware_benchmark"
    / "CG1E_F_B_PCA_geometry"
    / "CG1E_F_B_scGPT_vs_PCA_geometry_comparison.tsv"
)

OUT = (
    CE
    / "CG6C_CellGenomics_final_figure_panels"
    / "Figure2"
)

df = pd.read_csv(SRC, sep="\t")

# ------------------------------------------------------------
# Select only locked GSE189141 response-direction comparisons
# ------------------------------------------------------------

plot_df = df.loc[
    df["analysis"] == "GSE189141_response_direction"
].copy()

order = [
    "0_to_2",
    "2_to_5",
    "5_to_8",
    "0_to_8",
]

plot_df["comparison"] = pd.Categorical(
    plot_df["comparison"],
    categories=order,
    ordered=True,
)

plot_df = plot_df.sort_values("comparison")

labels = [
    "0→2",
    "2→5",
    "5→8",
    "0→8",
]

x = np.arange(len(plot_df))

# ------------------------------------------------------------
# Plot
# ------------------------------------------------------------

fig, ax = plt.subplots(
    figsize=(6.6, 4.6)
)

ax.plot(
    x,
    plot_df["Frozen_scGPT"],
    marker="o",
    markersize=7,
    linewidth=2.0,
    label="Frozen scGPT",
)

ax.plot(
    x,
    plot_df["Pseudobulk_PCA"],
    marker="o",
    markersize=7,
    linewidth=2.0,
    label="PCA",
)

# ------------------------------------------------------------
# Numeric labels — offset so they do not overlap
# ------------------------------------------------------------

for i, value in enumerate(plot_df["Frozen_scGPT"]):
    ax.annotate(
        f"{value:.3f}",
        (x[i], value),
        xytext=(-5, 10),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=8.5,
    )

for i, value in enumerate(plot_df["Pseudobulk_PCA"]):
    ax.annotate(
        f"{value:.3f}",
        (x[i], value),
        xytext=(5, -15),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=8.5,
    )

# ------------------------------------------------------------
# Formatting
# ------------------------------------------------------------

ax.set_xticks(x)
ax.set_xticklabels(
    labels,
    fontsize=10,
)

ax.set_xlabel(
    "Infection interval (days)",
    fontsize=11,
)

ax.set_ylabel(
    "Cross-donor response cosine",
    fontsize=11,
)

ax.set_ylim(
    0,
    1.08,
)

ax.set_yticks(
    np.arange(
        0,
        1.01,
        0.2,
    )
)

ax.tick_params(
    axis="y",
    labelsize=10,
)

ax.grid(
    axis="y",
    linewidth=0.6,
    alpha=0.25,
)

ax.set_axisbelow(True)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.legend(
    frameon=False,
    fontsize=9.5,
    loc="upper center",
    bbox_to_anchor=(0.5, 1.15),
    ncol=2,
)

# Panel label
ax.text(
    -0.12,
    1.08,
    "B",
    transform=ax.transAxes,
    fontsize=16,
    fontweight="bold",
    va="top",
)

fig.subplots_adjust(
    left=0.15,
    right=0.98,
    bottom=0.16,
    top=0.80,
)

# ------------------------------------------------------------
# Export
# ------------------------------------------------------------

stem = OUT / "Figure2B_GSE189141_response_direction"

fig.savefig(
    f"{stem}.pdf",
    bbox_inches="tight",
)

fig.savefig(
    f"{stem}.svg",
    bbox_inches="tight",
)

fig.savefig(
    f"{stem}.png",
    dpi=600,
    bbox_inches="tight",
)

plt.close(fig)

print("FIGURE2B_CREATED_PASS")
print(plot_df[
    [
        "comparison",
        "Frozen_scGPT",
        "Pseudobulk_PCA",
    ]
].to_string(index=False))
