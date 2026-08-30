from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path("/mnt/EBV_Data_2TB/EBV_virtualcell")
CE = ROOT / "cell_genomics_enhancement"

SRC = (
    CE
    / "CG1E_sample_aware_benchmark"
    / "CG1E_E_representation_summary.tsv"
)

OUT = (
    CE
    / "CG6C_CellGenomics_final_figure_panels"
    / "Figure2"
)

OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(SRC, sep="\t")

# ------------------------------------------------------------
# Fixed publication order
# ------------------------------------------------------------

order = [
    "Frozen_scGPT",
    "Pseudobulk_PCA",
    "Frozen_Geneformer",
]

labels = {
    "Frozen_scGPT": "Frozen scGPT",
    "Pseudobulk_PCA": "PCA",
    "Frozen_Geneformer": "Geneformer",
}

df = (
    df.set_index("representation")
      .loc[order]
      .reset_index()
)

metrics = [
    ("spearman_wins", "Spearman"),
    ("pearson_wins", "Pearson"),
    ("rmse_wins", "RMSE"),
    ("mae_wins", "MAE"),
]

# ------------------------------------------------------------
# Plot
# ------------------------------------------------------------

fig, ax = plt.subplots(
    figsize=(6.6, 4.6)
)

x = np.arange(len(metrics))

width = 0.24

offsets = [
    -width,
    0,
    width,
]

# Do not manually specify colors.
# Let matplotlib use its default publication-safe cycle.
for offset, (_, row) in zip(
    offsets,
    df.iterrows()
):
    values = [
        row[col]
        for col, _ in metrics
    ]

    bars = ax.bar(
        x + offset,
        values,
        width=width,
        label=labels[row["representation"]],
    )

    # Value labels with enough vertical spacing.
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.08,
            f"{int(value)}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

# ------------------------------------------------------------
# Formatting
# ------------------------------------------------------------

ax.set_xticks(x)

ax.set_xticklabels(
    [label for _, label in metrics],
    fontsize=10,
)

ax.set_ylabel(
    "Number of endpoints won",
    fontsize=11,
)

ax.set_ylim(
    0,
    max(
        df[
            [m[0] for m in metrics]
        ].to_numpy().max() + 0.75,
        4,
    ),
)

ax.tick_params(
    axis="y",
    labelsize=10,
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.grid(
    axis="y",
    linewidth=0.6,
    alpha=0.25,
)

ax.set_axisbelow(True)

ax.legend(
    frameon=False,
    fontsize=9,
    loc="upper center",
    bbox_to_anchor=(0.5, 1.15),
    ncol=3,
)

# Panel label only — title goes in the figure legend/manuscript.
ax.text(
    -0.12,
    1.08,
    "A",
    transform=ax.transAxes,
    fontsize=16,
    fontweight="bold",
    va="top",
)

# Leave sufficient space for legend and panel label.
fig.subplots_adjust(
    left=0.14,
    right=0.98,
    bottom=0.15,
    top=0.80,
)

# ------------------------------------------------------------
# Export
# ------------------------------------------------------------

stem = OUT / "Figure2A_LOSO_endpoint_wins"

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

print("FIGURE2A_CREATED_PASS")
print(f"{stem}.pdf")
print(f"{stem}.svg")
print(f"{stem}.png")
