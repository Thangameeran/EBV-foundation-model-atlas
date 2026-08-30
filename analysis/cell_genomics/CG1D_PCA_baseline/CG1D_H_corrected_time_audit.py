import os
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = "/media/user/新增磁碟區1/EBV_virtualcell"

OUT = os.path.join(
    ROOT,
    "cell_genomics_enhancement",
    "CG1D_PCA_baseline"
)

SCORES = os.path.join(
    OUT,
    "CG1D_F_primary_PCA_sample_scores.tsv"
)

scores = pd.read_csv(
    SCORES,
    sep="\t"
)

g = scores.loc[
    scores["dataset_std"].eq("GSE189141")
].copy()

g["time_numeric"] = pd.to_numeric(
    g["time_std"],
    errors="raise"
)

pcs = ["PC1", "PC2", "PC3", "PC4", "PC5"]

print("=" * 78)
print("CG1D-H — CORRECTED GSE189141 TIME AUDIT")
print("=" * 78)

# ----------------------------------------------------------------------
# Exact structure verification
# ----------------------------------------------------------------------

print("\nSTRUCTURE")

print("samples:", len(g))
print(
    "donors:",
    sorted(g["donor_std"].unique())
)
print(
    "times:",
    sorted(g["time_numeric"].unique())
)

assert len(g) == 8
assert set(g["donor_std"]) == {"TX1241", "TX1242"}
assert set(g["time_numeric"]) == {0.0, 2.0, 5.0, 8.0}

for donor, sub in g.groupby("donor_std"):
    assert len(sub) == 4
    assert set(sub["time_numeric"]) == {0.0, 2.0, 5.0, 8.0}

print("PASS: exact 2-donor x 4-timepoint design verified.")

# ----------------------------------------------------------------------
# Print coordinates in biological order
# ----------------------------------------------------------------------

print("\n" + "=" * 78)
print("ORDERED PCA COORDINATES")
print("=" * 78)

ordered = g.sort_values(
    ["donor_std", "time_numeric"]
)

print(
    ordered[
        [
            "sample_unit",
            "donor_std",
            "time_numeric"
        ] + pcs
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

# ----------------------------------------------------------------------
# Correct pooled correlations
#
# IMPORTANT:
# numpy arrays are passed directly to scipy.
# There is NO pandas index alignment here.
# ----------------------------------------------------------------------

print("\n" + "=" * 78)
print("CORRECTED POOLED TIME CORRELATIONS")
print("=" * 78)

pooled_rows = []

time = g["time_numeric"].to_numpy(
    dtype=float
)

for pc in pcs:

    values = g[pc].to_numpy(
        dtype=float
    )

    pr, pp = pearsonr(
        time,
        values
    )

    sr, sp = spearmanr(
        time,
        values
    )

    pooled_rows.append({
        "PC": pc,
        "pearson_r": pr,
        "pearson_p": pp,
        "spearman_rho": sr,
        "spearman_p": sp
    })

pooled = pd.DataFrame(
    pooled_rows
)

print(
    pooled.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

# ----------------------------------------------------------------------
# Donor-specific correlations
# ----------------------------------------------------------------------

print("\n" + "=" * 78)
print("DONOR-SPECIFIC TIME CORRELATIONS")
print("=" * 78)

donor_rows = []

for donor, sub in g.groupby(
    "donor_std"
):

    sub = sub.sort_values(
        "time_numeric"
    )

    t = sub["time_numeric"].to_numpy(
        dtype=float
    )

    for pc in pcs:

        values = sub[pc].to_numpy(
            dtype=float
        )

        pr, pp = pearsonr(
            t,
            values
        )

        sr, sp = spearmanr(
            t,
            values
        )

        donor_rows.append({
            "donor": donor,
            "PC": pc,
            "pearson_r": pr,
            "pearson_p": pp,
            "spearman_rho": sr,
            "spearman_p": sp
        })

donor_corr = pd.DataFrame(
    donor_rows
)

print(
    donor_corr.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

# ----------------------------------------------------------------------
# Day-0 anchored displacement for each donor
#
# This is descriptive. It does NOT replace the later formal
# response-vector benchmark.
# ----------------------------------------------------------------------

print("\n" + "=" * 78)
print("DAY-0-ANCHORED PC DISPLACEMENTS")
print("=" * 78)

delta_rows = []

for donor, sub in g.groupby(
    "donor_std"
):

    sub = sub.set_index(
        "time_numeric"
    )

    base = sub.loc[
        0.0,
        pcs
    ].to_numpy(
        dtype=float
    )

    for t in [2.0, 5.0, 8.0]:

        current = sub.loc[
            t,
            pcs
        ].to_numpy(
            dtype=float
        )

        delta = current - base

        row = {
            "donor": donor,
            "time": t
        }

        for i, pc in enumerate(pcs):
            row[f"delta_{pc}"] = delta[i]

        row["euclidean_PC1_PC5"] = float(
            np.linalg.norm(delta)
        )

        delta_rows.append(row)

delta = pd.DataFrame(
    delta_rows
)

print(
    delta.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

# ----------------------------------------------------------------------
# Direction agreement between donors
# ----------------------------------------------------------------------

print("\n" + "=" * 78)
print("CROSS-DONOR DIRECTION AGREEMENT")
print("=" * 78)

agreement_rows = []

for t in [2.0, 5.0, 8.0]:

    d1 = delta.loc[
        (delta["donor"] == "TX1241")
        & (delta["time"] == t)
    ].iloc[0]

    d2 = delta.loc[
        (delta["donor"] == "TX1242")
        & (delta["time"] == t)
    ].iloc[0]

    for pc in pcs:

        a = float(
            d1[f"delta_{pc}"]
        )

        b = float(
            d2[f"delta_{pc}"]
        )

        same_direction = (
            np.sign(a) == np.sign(b)
        )

        agreement_rows.append({
            "time": t,
            "PC": pc,
            "TX1241_delta": a,
            "TX1242_delta": b,
            "same_direction": same_direction
        })

agreement = pd.DataFrame(
    agreement_rows
)

print(
    agreement.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nAgreement count by time:")

agreement_summary = (
    agreement
    .groupby("time")["same_direction"]
    .agg(["sum", "count"])
    .reset_index()
)

agreement_summary[
    "fraction_same_direction"
] = (
    agreement_summary["sum"]
    / agreement_summary["count"]
)

print(
    agreement_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

# ----------------------------------------------------------------------
# Save corrected outputs
# ----------------------------------------------------------------------

pooled_out = os.path.join(
    OUT,
    "CG1D_H_CORRECTED_pooled_PC_time_correlations.tsv"
)

donor_out = os.path.join(
    OUT,
    "CG1D_H_CORRECTED_donor_PC_time_correlations.tsv"
)

delta_out = os.path.join(
    OUT,
    "CG1D_H_day0_anchored_PC_displacements.tsv"
)

agreement_out = os.path.join(
    OUT,
    "CG1D_H_cross_donor_direction_agreement.tsv"
)

summary_out = os.path.join(
    OUT,
    "CG1D_H_corrected_time_audit_summary.json"
)

pooled.to_csv(
    pooled_out,
    sep="\t",
    index=False
)

donor_corr.to_csv(
    donor_out,
    sep="\t",
    index=False
)

delta.to_csv(
    delta_out,
    sep="\t",
    index=False
)

agreement.to_csv(
    agreement_out,
    sep="\t",
    index=False
)

summary = {
    "dataset": "GSE189141",
    "n_samples": int(len(g)),
    "n_donors": int(g["donor_std"].nunique()),
    "timepoints": [
        0,
        2,
        5,
        8
    ],
    "correlation_fix":
        "scipy pearsonr/spearmanr on aligned numpy arrays; "
        "supersedes CG1D-G Spearman values only",
    "CG1D_G_PCA_coordinates_remain_valid": True,
    "CG1D_G_dataset_eta_squared_remains_valid": True,
    "CG1D_G_loadings_remain_valid": True,
    "CG1D_G_technical_correlations_remain_valid": True
}

with open(
    summary_out,
    "w"
) as fh:
    json.dump(
        summary,
        fh,
        indent=2
    )

print("\nOUTPUTS")
print(pooled_out)
print(donor_out)
print(delta_out)
print(agreement_out)
print(summary_out)

print()
print(
    "CG1D_H_CORRECTED_TIME_AUDIT_PASS"
)
