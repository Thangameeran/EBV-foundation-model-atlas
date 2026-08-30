import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D

OUTDIR = "/mnt/EBV_Data_2TB/EBV_virtualcell/cell_genomics_enhancement/CG6B_PUBLICATION_FIGURE_PACKAGE/figures/main/Figure3_restructured"
os.makedirs(OUTDIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 16,
    "axes.labelsize": 15,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "figure.titlesize": 18
})

SCGPT_COLOR = "#1f77b4"
GENEFORMER_COLOR = "#ff7f0e"
PCA_COLOR = "#2ca02c"

def save_all(fig, stem):
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(
            os.path.join(OUTDIR, f"{stem}.{ext}"),
            dpi=300,
            bbox_inches="tight"
        )
    plt.close(fig)

# ---------------------------------------------------------------------
# PANEL 3A
# External validation design schematic
# ---------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 7))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

def box(ax, xy, w, h, text, fontsize=13):
    patch = FancyBboxPatch(
        xy, w, h,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        linewidth=1.5,
        edgecolor="black",
        facecolor="white"
    )
    ax.add_patch(patch)
    ax.text(
        xy[0] + w/2, xy[1] + h/2,
        text,
        ha="center", va="center",
        fontsize=fontsize,
        wrap=True
    )
    return patch

def arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(
        start, end,
        arrowstyle="->",
        mutation_scale=16,
        linewidth=1.5,
        color="black"
    ))

box(ax, (0.05, 0.73), 0.27, 0.14,
    "Source reference\nGSE189141\nEBV time-course trajectory", fontsize=14)

box(ax, (0.39, 0.73), 0.24, 0.14,
    "Independent external set\nGSE282400", fontsize=14)

box(ax, (0.70, 0.73), 0.24, 0.14,
    "Representations\nFrozen scGPT\nGeneformer\nPCA", fontsize=14)

box(ax, (0.08, 0.42), 0.22, 0.16,
    "WT samples\nDay 2, Day 5, Day 8", fontsize=13)

box(ax, (0.39, 0.42), 0.24, 0.16,
    "EBNA-LP knockout samples\nDay 2, Day 5, Day 8", fontsize=13)

box(ax, (0.69, 0.38), 0.25, 0.22,
    "Readouts\nWT matched-day transfer\nWT stepwise transfer\nLPKO-vs-WT departure", fontsize=13)

box(ax, (0.33, 0.08), 0.34, 0.16,
    "Question tested:\nDoes broad trajectory transfer differ from\nperturbation-sensitive representation behavior?",
    fontsize=13)

arrow(ax, (0.32, 0.80), (0.39, 0.80))
arrow(ax, (0.63, 0.80), (0.70, 0.80))
arrow(ax, (0.51, 0.73), (0.19, 0.58))
arrow(ax, (0.51, 0.73), (0.51, 0.58))
arrow(ax, (0.19, 0.42), (0.77, 0.49))
arrow(ax, (0.51, 0.42), (0.81, 0.49))
arrow(ax, (0.81, 0.38), (0.50, 0.24))

ax.set_title("External validation framework for GSE282400", pad=18, weight="bold")
save_all(fig, "Figure3A_external_validation_design")

# ---------------------------------------------------------------------
# PANEL 3B
# WT matched-day transfer
# NOTE: these day-level values are from the drafted Figure 3 package.
# Replace later if you want exact table-derived daywise numbers.
# ---------------------------------------------------------------------
days = ["Day 2", "Day 5", "Day 8"]
x = np.arange(len(days))

scgpt_matched = np.array([0.666, 0.631, 0.661])
geneformer_matched = np.array([0.671, 0.625, 0.625])
pca_matched = np.array([0.877, 0.851, 0.901])

fig, ax = plt.subplots(figsize=(8.5, 6))
ax.plot(x, scgpt_matched, marker="o", linewidth=2.5, markersize=9, label="Frozen scGPT", color=SCGPT_COLOR)
ax.plot(x, geneformer_matched, marker="o", linewidth=2.5, markersize=9, label="Geneformer", color=GENEFORMER_COLOR)
ax.plot(x, pca_matched, marker="o", linewidth=2.5, markersize=9, label="PCA", color=PCA_COLOR)

offsets = {
    "Frozen scGPT": [(0, 10), (0, -20), (0, 10)],
    "Geneformer": [(0, -20), (0, 10), (0, -20)],
    "PCA": [(0, 10), (0, -20), (0, 10)]
}
for label, vals, color in [
    ("Frozen scGPT", scgpt_matched, SCGPT_COLOR),
    ("Geneformer", geneformer_matched, GENEFORMER_COLOR),
    ("PCA", pca_matched, PCA_COLOR)
]:
    for i, v in enumerate(vals):
        dx, dy = offsets[label][i]
        ax.annotate(
            f"{v:.3f}",
            (x[i], v),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center",
            fontsize=11,
            color="black"
        )

ax.set_xticks(x)
ax.set_xticklabels(days)
ax.set_ylabel("Source→external WT cosine")
ax.set_xlabel("Matched infection day")
ax.set_ylim(0.45, 0.98)
ax.set_title("WT matched-day trajectory transfer")
ax.grid(True, axis="y", linestyle="--", alpha=0.35)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=3, frameon=True)
save_all(fig, "Figure3B_WT_matched_day_transfer")

# ---------------------------------------------------------------------
# PANEL 3C
# WT stepwise transfer
# NOTE: these day-level values are from the drafted Figure 3 package.
# ---------------------------------------------------------------------
steps = ["0→2", "2→5", "5→8"]
x = np.arange(len(steps))

scgpt_step = np.array([0.653, 0.250, 0.339])
geneformer_step = np.array([0.653, 0.243, 0.161])
pca_step = np.array([0.877, 0.867, 0.774])

fig, ax = plt.subplots(figsize=(8.5, 6))
ax.plot(x, scgpt_step, marker="o", linewidth=2.5, markersize=9, label="Frozen scGPT", color=SCGPT_COLOR)
ax.plot(x, geneformer_step, marker="o", linewidth=2.5, markersize=9, label="Geneformer", color=GENEFORMER_COLOR)
ax.plot(x, pca_step, marker="o", linewidth=2.5, markersize=9, label="PCA", color=PCA_COLOR)

offsets = {
    "Frozen scGPT": [(0, 10), (0, 10), (0, 10)],
    "Geneformer": [(0, -20), (0, -20), (0, -20)],
    "PCA": [(0, 10), (0, 10), (0, 10)]
}
for label, vals, color in [
    ("Frozen scGPT", scgpt_step, SCGPT_COLOR),
    ("Geneformer", geneformer_step, GENEFORMER_COLOR),
    ("PCA", pca_step, PCA_COLOR)
]:
    for i, v in enumerate(vals):
        dx, dy = offsets[label][i]
        ax.annotate(
            f"{v:.3f}",
            (x[i], v),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center",
            fontsize=11,
            color="black"
        )

ax.set_xticks(x)
ax.set_xticklabels(steps)
ax.set_ylabel("Step cosine")
ax.set_xlabel("WT trajectory interval")
ax.set_ylim(0.0, 0.98)
ax.set_title("WT stepwise trajectory transfer")
ax.grid(True, axis="y", linestyle="--", alpha=0.35)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=3, frameon=True)
save_all(fig, "Figure3C_WT_stepwise_transfer")

# ---------------------------------------------------------------------
# PANEL 3D
# Overall WT transfer summary
# EXACT locked values from CG2G
# ---------------------------------------------------------------------
labels = ["Frozen scGPT", "Geneformer", "PCA"]
wt_mean = np.array([0.652860, 0.640353, 0.876199])
colors = [SCGPT_COLOR, GENEFORMER_COLOR, PCA_COLOR]

fig, ax = plt.subplots(figsize=(7.5, 6))
bars = ax.bar(labels, wt_mean, color=colors, edgecolor="black", linewidth=1.2)

for b, v in zip(bars, wt_mean):
    ax.annotate(
        f"{v:.3f}",
        (b.get_x() + b.get_width()/2, v),
        xytext=(0, 8),
        textcoords="offset points",
        ha="center",
        fontsize=12,
        weight="bold"
    )

ax.set_ylabel("Mean matched-day cosine")
ax.set_xlabel("Representation")
ax.set_ylim(0, 1.0)
ax.set_title("Overall WT transfer summary")
ax.grid(True, axis="y", linestyle="--", alpha=0.35)
save_all(fig, "Figure3D_WT_transfer_summary")

# ---------------------------------------------------------------------
# PANEL 3E
# Day-8 LPKO departure with sensitivity interval
# EXACT locked values from CG2G / CG5B
# ---------------------------------------------------------------------
labels = ["Frozen scGPT", "Geneformer", "PCA"]
x = np.arange(len(labels))

full_est = np.array([-0.433974, -0.686724, -0.172173])
median_est = np.array([-0.435113, -0.687832, -0.173027])
q025 = np.array([-0.458158, -0.710744, -0.178006])
q975 = np.array([-0.410249, -0.667140, -0.165877])

lower = median_est - q025
upper = q975 - median_est

fig, ax = plt.subplots(figsize=(8, 6))
ax.errorbar(
    x, median_est,
    yerr=[lower, upper],
    fmt='o',
    markersize=10,
    capsize=6,
    linewidth=2,
    color="black",
    ecolor="black",
    label="Equal-cell median ± sensitivity range"
)

for xi, yi, c in zip(x, full_est, [SCGPT_COLOR, GENEFORMER_COLOR, PCA_COLOR]):
    ax.scatter(xi, yi, marker="x", s=120, linewidths=2.5, color=c, zorder=4)

for xi, med, full in zip(x, median_est, full_est):
    ax.annotate(
        f"median {med:.3f}\nfull {full:.3f}",
        (xi, med),
        xytext=(0, -42),
        textcoords="offset points",
        ha="center",
        fontsize=10
    )

ax.axhline(0, color="black", linewidth=1.0)
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("LPKO − WT normalized\nsource-axis fraction")
ax.set_xlabel("Representation")
ax.set_ylim(-0.80, 0.05)
ax.set_title("Day-8 EBNA-LP-knockout departure")
ax.grid(True, axis="y", linestyle="--", alpha=0.35)

legend_handles = [
    Line2D([0], [0], marker='o', color='black', linestyle='None', markersize=8,
           label='Equal-cell median'),
    Line2D([0], [0], marker='x', color='black', linestyle='None', markersize=8,
           label='Full-data estimate')
]
ax.legend(handles=legend_handles, loc="lower left", frameon=True)
save_all(fig, "Figure3E_day8_LPKO_departure")

# ---------------------------------------------------------------------
# PANEL 3F
# Broad transfer vs perturbation departure
# EXACT locked values from CG2G
# ---------------------------------------------------------------------
xvals = np.array([0.652860, 0.640353, 0.876199])
yvals = np.array([-0.433974, -0.686724, -0.172173])
labels = ["Frozen scGPT", "Geneformer", "PCA"]
colors = [SCGPT_COLOR, GENEFORMER_COLOR, PCA_COLOR]

fig, ax = plt.subplots(figsize=(8, 6))
for xv, yv, lab, c in zip(xvals, yvals, labels, colors):
    ax.scatter(xv, yv, s=180, color=c, edgecolor="black", linewidth=1.0, zorder=3)
    if lab == "Frozen scGPT":
        offset = (8, 8)
    elif lab == "Geneformer":
        offset = (8, 8)
    else:
        offset = (8, 8)
    ax.annotate(
        f"{lab}\n({xv:.3f}, {yv:.3f})",
        (xv, yv),
        xytext=offset,
        textcoords="offset points",
        fontsize=11
    )

ax.axhline(0, color="black", linewidth=1.0)
ax.set_xlabel("WT mean matched-day cosine")
ax.set_ylabel("Day-8 LPKO − WT\nsource-axis fraction")
ax.set_title("Broad transfer versus perturbation-sensitive departure")
ax.grid(True, linestyle="--", alpha=0.35)
ax.set_xlim(0.60, 0.92)
ax.set_ylim(-0.78, 0.02)
save_all(fig, "Figure3F_transfer_vs_departure")

print("FIGURE3_ALL_PANELS_CREATED_PASS")
print(OUTDIR)
