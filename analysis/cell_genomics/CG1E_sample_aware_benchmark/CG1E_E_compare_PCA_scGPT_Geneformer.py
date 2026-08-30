import os
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


# ======================================================================
# Paths
# ======================================================================

ROOT = Path(
    "/media/user/新增磁碟區1/EBV_virtualcell"
)

FM = ROOT / "foundation_model_v2"

REL = (
    ROOT
    / "GitHub_Zenodo_Release_v1.0.0"
)

OUT = (
    ROOT
    / "cell_genomics_enhancement"
    / "CG1E_sample_aware_benchmark"
)

PCA_FILE = (
    OUT
    / "CG1E_D_PCA_LOOCV_regression_summary.tsv"
)

LOCKED_TARGETS = (
    OUT
    / "CG1E_C_LOCKED_usable_targets.tsv"
)

AVAILABILITY = (
    OUT
    / "CG1E_C_LOCKED_target_sample_availability.tsv"
)


# ======================================================================
# Utility
# ======================================================================

def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as fh:

        while True:

            block = fh.read(
                1024 * 1024
            )

            if not block:
                break

            h.update(block)

    return h.hexdigest()


def valid_path(path):

    s = str(path)

    bad = [
        "/.venv_",
        "/vendor/",
        "/internal_staging_DO_NOT_UPLOAD/"
    ]

    return not any(
        x in s
        for x in bad
    )


# ======================================================================
# Locate ORIGINAL FROZEN benchmark summaries
#
# We prefer generated tables from foundation_model_v2.
# Release copies are acceptable if required.
#
# We explicitly do NOT use step19 LoRA reference files as the frozen
# scGPT result source.
# ======================================================================

def find_candidates(filename):

    candidates = []

    # Primary: original generated foundation-model tables
    for p in FM.glob(
        f"step*/tables/{filename}"
    ):
        if valid_path(p):
            candidates.append(p)

    # Secondary: released benchmark results
    benchmark_dir = (
        REL
        / "results"
        / "benchmark_results"
    )

    if benchmark_dir.exists():

        for p in benchmark_dir.rglob(
            filename
        ):
            if valid_path(p):
                candidates.append(p)

    # Deduplicate resolved paths
    unique = []

    seen = set()

    for p in candidates:

        rp = str(
            p.resolve()
        )

        if rp not in seen:
            seen.add(rp)
            unique.append(p)

    return unique


def compare_candidate_tables(paths):

    if len(paths) <= 1:
        return True

    tables = []

    for p in paths:

        z = pd.read_csv(
            p,
            sep="\t"
        )

        cols = [
            c for c in [
                "target",
                "n_samples_used",
                "pearson_loocv",
                "spearman_loocv",
                "rmse_loocv",
                "mae_loocv"
            ]
            if c in z.columns
        ]

        z = (
            z[cols]
            .sort_values("target")
            .reset_index(drop=True)
        )

        tables.append(
            (p, z)
        )

    ref_path, ref = tables[0]

    for p, z in tables[1:]:

        if list(ref.columns) != list(z.columns):
            return False

        if ref.shape != z.shape:
            return False

        if not (
            ref["target"]
            .astype(str)
            .equals(
                z["target"]
                .astype(str)
            )
        ):
            return False

        for col in ref.columns:

            if col == "target":
                continue

            a = pd.to_numeric(
                ref[col],
                errors="coerce"
            ).to_numpy()

            b = pd.to_numeric(
                z[col],
                errors="coerce"
            ).to_numpy()

            if not np.allclose(
                a,
                b,
                equal_nan=True,
                rtol=1e-10,
                atol=1e-12
            ):
                return False

    return True


def select_summary(
    filename,
    representation
):

    candidates = find_candidates(
        filename
    )

    print(
        f"\n{representation} candidates:"
    )

    for p in candidates:

        print(
            f"  {p}"
        )

    if len(candidates) == 0:

        raise FileNotFoundError(
            f"No candidate found for {filename}"
        )

    if not compare_candidate_tables(
        candidates
    ):

        raise RuntimeError(
            f"Multiple non-identical {representation} "
            f"summary tables found. Manual audit required."
        )

    # Prefer foundation_model_v2 generated table.
    fm_candidates = [
        p for p in candidates
        if str(FM) in str(p)
        and "/tables/" in str(p)
    ]

    if len(fm_candidates) >= 1:

        selected = sorted(
            fm_candidates,
            key=lambda p: str(p)
        )[0]

    else:

        selected = sorted(
            candidates,
            key=lambda p: str(p)
        )[0]

    print(
        f"SELECTED {representation}:"
    )
    print(
        selected
    )

    return selected


# ======================================================================
# Resolve source tables
# ======================================================================

print("=" * 78)
print("SOURCE TABLE RESOLUTION")
print("=" * 78)

SCGPT_FILE = select_summary(
    "scgpt_loocv_regression_summary.tsv",
    "frozen_scGPT"
)

GF_FILE = select_summary(
    "geneformer_loocv_regression_summary.tsv",
    "frozen_Geneformer"
)

print("\nPCA:")
print(PCA_FILE)

if not PCA_FILE.exists():
    raise FileNotFoundError(
        PCA_FILE
    )


# ======================================================================
# Load locked target definition
# ======================================================================

locked = pd.read_csv(
    LOCKED_TARGETS,
    sep="\t"
)

target_order = [
    x for x in
    locked["target"].astype(str).tolist()
    if x != "AI18_join_matched"
]

EXPECTED_TARGETS = set(
    target_order
)

assert len(
    EXPECTED_TARGETS
) == 6

print("\nLOCKED REGRESSION TARGETS")

for i, target in enumerate(
    target_order,
    start=1
):
    print(
        f"{i:02d}  {target}"
    )


# ======================================================================
# Load model summaries
# ======================================================================

required_cols = [
    "target",
    "n_samples_used",
    "pearson_loocv",
    "spearman_loocv",
    "rmse_loocv",
    "mae_loocv",
    "median_alpha",
    "mean_alpha"
]


def load_summary(
    path,
    representation
):

    z = pd.read_csv(
        path,
        sep="\t"
    )

    missing = [
        c for c in required_cols
        if c not in z.columns
    ]

    if missing:

        raise RuntimeError(
            f"{representation}: missing columns "
            f"{missing}"
        )

    z = z.loc[
        z["target"]
        .astype(str)
        .isin(EXPECTED_TARGETS),
        required_cols
    ].copy()

    if set(
        z["target"].astype(str)
    ) != EXPECTED_TARGETS:

        print(
            f"\nTargets found for {representation}:"
        )
        print(
            sorted(
                z["target"]
                .astype(str)
                .tolist()
            )
        )

        raise RuntimeError(
            f"{representation} does not contain "
            "the exact six locked targets."
        )

    if z[
        "target"
    ].duplicated().any():

        raise RuntimeError(
            f"Duplicate targets in {representation}"
        )

    z["representation"] = (
        representation
    )

    return z


pca = load_summary(
    PCA_FILE,
    "Pseudobulk_PCA"
)

scgpt = load_summary(
    SCGPT_FILE,
    "Frozen_scGPT"
)

geneformer = load_summary(
    GF_FILE,
    "Frozen_Geneformer"
)


# ======================================================================
# Verify exact sample counts
# ======================================================================

availability = pd.read_csv(
    AVAILABILITY,
    sep="\t"
)

expected_n = dict(
    zip(
        availability["target"],
        availability["n_samples"]
    )
)

for name, z in [
    ("Pseudobulk_PCA", pca),
    ("Frozen_scGPT", scgpt),
    ("Frozen_Geneformer", geneformer)
]:

    for _, r in z.iterrows():

        target = r["target"]

        observed = int(
            r["n_samples_used"]
        )

        expected = int(
            expected_n[target]
        )

        if observed != expected:

            raise RuntimeError(
                f"{name} {target}: "
                f"n={observed}, expected={expected}"
            )

print(
    "\nPASS: all three representations use the "
    "same target-specific sample counts."
)


# ======================================================================
# Long comparison table
# ======================================================================

long = pd.concat(
    [
        pca,
        scgpt,
        geneformer
    ],
    ignore_index=True
)

rep_order = [
    "Pseudobulk_PCA",
    "Frozen_scGPT",
    "Frozen_Geneformer"
]

long["representation"] = pd.Categorical(
    long["representation"],
    categories=rep_order,
    ordered=True
)

target_cat = pd.CategoricalDtype(
    categories=target_order,
    ordered=True
)

long["target"] = long[
    "target"
].astype(
    target_cat
)

long = long.sort_values(
    [
        "target",
        "representation"
    ]
).reset_index(drop=True)


# ======================================================================
# Within-target rankings
# ======================================================================

long[
    "spearman_rank_within_target"
] = (
    long
    .groupby(
        "target",
        observed=True
    )["spearman_loocv"]
    .rank(
        ascending=False,
        method="min"
    )
)

long[
    "pearson_rank_within_target"
] = (
    long
    .groupby(
        "target",
        observed=True
    )["pearson_loocv"]
    .rank(
        ascending=False,
        method="min"
    )
)

long[
    "rmse_rank_within_target"
] = (
    long
    .groupby(
        "target",
        observed=True
    )["rmse_loocv"]
    .rank(
        ascending=True,
        method="min"
    )
)

long[
    "mae_rank_within_target"
] = (
    long
    .groupby(
        "target",
        observed=True
    )["mae_loocv"]
    .rank(
        ascending=True,
        method="min"
    )
)


# ======================================================================
# Wide table
# ======================================================================

metrics = [
    "pearson_loocv",
    "spearman_loocv",
    "rmse_loocv",
    "mae_loocv"
]

wide_parts = []

for rep in rep_order:

    z = long.loc[
        long["representation"]
        .astype(str)
        .eq(rep),
        [
            "target",
            "n_samples_used"
        ] + metrics
    ].copy()

    rename = {
        m: f"{rep}__{m}"
        for m in metrics
    }

    z = z.rename(
        columns=rename
    )

    if len(wide_parts) > 0:

        z = z.drop(
            columns=[
                "n_samples_used"
            ]
        )

    wide_parts.append(z)


wide = wide_parts[0]

for z in wide_parts[1:]:

    wide = wide.merge(
        z,
        on="target",
        how="inner",
        validate="one_to_one"
    )


# ======================================================================
# Winners
# ======================================================================

def winner_for_target(
    target,
    metric,
    higher_better=True
):

    sub = long.loc[
        long["target"]
        .astype(str)
        .eq(str(target))
    ]

    values = sub[
        metric
    ].to_numpy(dtype=float)

    if higher_better:
        best = np.nanmax(values)
    else:
        best = np.nanmin(values)

    winners = sub.loc[
        np.isclose(
            sub[metric],
            best,
            rtol=1e-10,
            atol=1e-12
        ),
        "representation"
    ].astype(str).tolist()

    return "|".join(
        winners
    )


for metric in [
    "spearman_loocv",
    "pearson_loocv"
]:

    wide[
        f"winner__{metric}"
    ] = [
        winner_for_target(
            t,
            metric,
            True
        )
        for t in wide["target"]
    ]


for metric in [
    "rmse_loocv",
    "mae_loocv"
]:

    wide[
        f"winner__{metric}"
    ] = [
        winner_for_target(
            t,
            metric,
            False
        )
        for t in wide["target"]
    ]


# ======================================================================
# Pairwise PCA deltas
#
# Positive delta means PCA has HIGHER correlation.
# Negative error delta means PCA has LOWER error.
# ======================================================================

for comparator in [
    "Frozen_scGPT",
    "Frozen_Geneformer"
]:

    wide[
        f"PCA_minus_{comparator}__spearman"
    ] = (
        wide[
            "Pseudobulk_PCA__spearman_loocv"
        ]
        -
        wide[
            f"{comparator}__spearman_loocv"
        ]
    )

    wide[
        f"PCA_minus_{comparator}__pearson"
    ] = (
        wide[
            "Pseudobulk_PCA__pearson_loocv"
        ]
        -
        wide[
            f"{comparator}__pearson_loocv"
        ]
    )

    wide[
        f"PCA_minus_{comparator}__rmse"
    ] = (
        wide[
            "Pseudobulk_PCA__rmse_loocv"
        ]
        -
        wide[
            f"{comparator}__rmse_loocv"
        ]
    )

    wide[
        f"PCA_minus_{comparator}__mae"
    ] = (
        wide[
            "Pseudobulk_PCA__mae_loocv"
        ]
        -
        wide[
            f"{comparator}__mae_loocv"
        ]
    )


# ======================================================================
# Representation-level descriptive summary
#
# Correlation averaging/ranking is descriptive only.
# RMSE/MAE are NOT averaged across targets because target scales differ.
# ======================================================================

model_rows = []

for rep in rep_order:

    sub = long.loc[
        long["representation"]
        .astype(str)
        .eq(rep)
    ]

    model_rows.append({
        "representation":
            rep,

        "mean_spearman_across_targets":
            float(
                sub[
                    "spearman_loocv"
                ].mean()
            ),

        "median_spearman_across_targets":
            float(
                sub[
                    "spearman_loocv"
                ].median()
            ),

        "mean_pearson_across_targets":
            float(
                sub[
                    "pearson_loocv"
                ].mean()
            ),

        "median_pearson_across_targets":
            float(
                sub[
                    "pearson_loocv"
                ].median()
            ),

        "mean_spearman_rank":
            float(
                sub[
                    "spearman_rank_within_target"
                ].mean()
            ),

        "mean_pearson_rank":
            float(
                sub[
                    "pearson_rank_within_target"
                ].mean()
            ),

        "spearman_wins":
            int(
                (
                    sub[
                        "spearman_rank_within_target"
                    ] == 1
                ).sum()
            ),

        "pearson_wins":
            int(
                (
                    sub[
                        "pearson_rank_within_target"
                    ] == 1
                ).sum()
            ),

        "rmse_wins":
            int(
                (
                    sub[
                        "rmse_rank_within_target"
                    ] == 1
                ).sum()
            ),

        "mae_wins":
            int(
                (
                    sub[
                        "mae_rank_within_target"
                    ] == 1
                ).sum()
            )
    })


model_summary = pd.DataFrame(
    model_rows
).sort_values(
    [
        "mean_spearman_rank",
        "mean_pearson_rank"
    ]
).reset_index(drop=True)


# ======================================================================
# Primary target
# ======================================================================

PRIMARY = (
    "AI18_median_signed_low"
)

primary = long.loc[
    long["target"]
    .astype(str)
    .eq(PRIMARY),
    [
        "representation",
        "n_samples_used",
        "pearson_loocv",
        "spearman_loocv",
        "rmse_loocv",
        "mae_loocv",
        "median_alpha",
        "mean_alpha"
    ]
].copy()

primary = primary.sort_values(
    "spearman_loocv",
    ascending=False
)


# ======================================================================
# Write outputs
# ======================================================================

long_out = (
    OUT
    / "CG1E_E_three_representation_comparison_long.tsv"
)

wide_out = (
    OUT
    / "CG1E_E_three_representation_comparison_wide.tsv"
)

model_out = (
    OUT
    / "CG1E_E_representation_summary.tsv"
)

primary_out = (
    OUT
    / "CG1E_E_primary_target_comparison.tsv"
)

meta_out = (
    OUT
    / "CG1E_E_comparison_summary.json"
)


long.to_csv(
    long_out,
    sep="\t",
    index=False
)

wide.to_csv(
    wide_out,
    sep="\t",
    index=False
)

model_summary.to_csv(
    model_out,
    sep="\t",
    index=False
)

primary.to_csv(
    primary_out,
    sep="\t",
    index=False
)


metadata = {
    "representations": rep_order,

    "n_targets": 6,

    "primary_target":
        PRIMARY,

    "comparison":
        "same target-specific sample counts and identical "
        "outer LOSO evaluation metrics",

    "important_note":
        "RMSE and MAE are compared within target only; "
        "they are not averaged across targets because "
        "target scales differ.",

    "PCA_method":
        "log1pCPM pseudobulk; 21490 scGPT-vocabulary-matched "
        "human genes; PCA fit inside each LOSO training fold; "
        "all nonredundant training PCs",

    "source_files": {
        "PCA":
            str(PCA_FILE),

        "Frozen_scGPT":
            str(SCGPT_FILE),

        "Frozen_Geneformer":
            str(GF_FILE)
    },

    "source_sha256": {
        "PCA":
            sha256(PCA_FILE),

        "Frozen_scGPT":
            sha256(SCGPT_FILE),

        "Frozen_Geneformer":
            sha256(GF_FILE)
    }
}


with open(
    meta_out,
    "w"
) as fh:

    json.dump(
        metadata,
        fh,
        indent=2
    )


# ======================================================================
# Final validation
# ======================================================================

assert len(long) == 18
assert len(wide) == 6
assert len(model_summary) == 3
assert len(primary) == 3

for target in target_order:

    sub = long.loc[
        long["target"]
        .astype(str)
        .eq(target)
    ]

    assert len(sub) == 3

    assert (
        sub[
            "n_samples_used"
        ].nunique()
        == 1
    )


# ======================================================================
# Report
# ======================================================================

print("\n" + "=" * 78)
print("PRIMARY TARGET — AI18_median_signed_low")
print("=" * 78)

print(
    primary.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


print("\n" + "=" * 78)
print("SPEARMAN PERFORMANCE BY TARGET")
print("=" * 78)

for target in target_order:

    sub = long.loc[
        long["target"]
        .astype(str)
        .eq(target)
    ].sort_values(
        "spearman_loocv",
        ascending=False
    )

    print(
        f"\n{target}"
    )

    for _, r in sub.iterrows():

        print(
            f"  {str(r['representation']):18s}"
            f" Spearman={r['spearman_loocv']:.6f}"
            f" Pearson={r['pearson_loocv']:.6f}"
            f" RMSE={r['rmse_loocv']:.6f}"
        )


print("\n" + "=" * 78)
print("REPRESENTATION-LEVEL SUMMARY")
print("=" * 78)

print(
    model_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


print("\n" + "=" * 78)
print("SPEARMAN WINNERS")
print("=" * 78)

print(
    wide[
        [
            "target",
            "winner__spearman_loocv"
        ]
    ].to_string(
        index=False
    )
)


print("\nOUTPUTS")
print(long_out)
print(wide_out)
print(model_out)
print(primary_out)
print(meta_out)

print()
print(
    "CG1E_E_PCA_SCGPT_GENEFORMER_COMPARISON_PASS"
)
