from pathlib import Path
import hashlib
import json
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


# ======================================================================
# PATHS
# ======================================================================

ROOT = Path("/mnt/EBV_Data_2TB/EBV_virtualcell")
CE = ROOT / "cell_genomics_enhancement"
FM = ROOT / "foundation_model_v2"

REGAL = Path(
    "/media/user/Seagate Hub1/EBV_REGAL/"
    "01_data_feasibility/GSE189141"
)

OUT = (
    CE
    / "CG3C_GSE189141_ATAC_trajectory_robustness_STAGE3_FINAL_LOCK"
)

TABLES = OUT / "tables"
META = OUT / "meta"


ATAC = (
    REGAL
    / "checkpoint_13D_host_TFIDF_GPU_LSI"
    / "embeddings"
    / "host_LSI_scaled_cell_embedding.tsv.gz"
)

DEFAULT_DIMS = (
    REGAL
    / "checkpoint_13D_host_TFIDF_GPU_LSI"
    / "qc"
    / "host_LSI_default_dimensions.tsv"
)

CG3A_PASS = (
    CE
    / "CG3A_GSE189141_paired_scATAC_source_audit"
    / "CG3A_PASS.txt"
)

CG3B_PASS = (
    CE
    / "CG3B_GSE189141_ATAC_RNA_trajectory_geometry"
    / "CG3B_PASS.txt"
)

CG3B_CROSS = (
    CE
    / "CG3B_GSE189141_ATAC_RNA_trajectory_geometry"
    / "tables"
    / "CG3B_ATAC_cross_donor_response_concordance.tsv"
)

CG3B_STEP = (
    CE
    / "CG3B_GSE189141_ATAC_RNA_trajectory_geometry"
    / "tables"
    / "CG3B_ATAC_cross_donor_stepwise_concordance.tsv"
)

CG3B_NEAREST = (
    CE
    / "CG3B_GSE189141_ATAC_RNA_trajectory_geometry"
    / "tables"
    / "CG3B_ATAC_cross_donor_nearest_time.tsv"
)

CG3B_RSA = (
    CE
    / "CG3B_GSE189141_ATAC_RNA_trajectory_geometry"
    / "tables"
    / "CG3B_ATAC_RNA_response_geometry_RSA.tsv"
)


SCGPT = (
    FM
    / "step4_scgpt_frozen_embeddings_20260416_150841"
    / "embeddings"
    / "sample_mean_scgpt_frozen_embeddings.tsv.gz"
)

GENEFORMER = (
    FM
    / "step13_geneformer_frozen_sample_means_20260416_173653"
    / "embeddings"
    / "geneformer_frozen_sample_mean_embeddings.tsv.gz"
)

PCA = (
    CE
    / "CG1D_PCA_baseline"
    / "CG1D_F_primary_PCA_sample_scores.tsv"
)


for p in [
    ATAC,
    DEFAULT_DIMS,
    CG3A_PASS,
    CG3B_PASS,
    CG3B_CROSS,
    CG3B_STEP,
    CG3B_NEAREST,
    CG3B_RSA,
    SCGPT,
    GENEFORMER,
    PCA,
]:
    if not p.exists():
        raise FileNotFoundError(
            f"Required input missing: {p}"
        )


# ======================================================================
# HELPERS
# ======================================================================

def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as fh:

        for block in iter(
            lambda: fh.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def cosine(a, b):

    a = np.asarray(
        a,
        dtype=np.float64,
    )

    b = np.asarray(
        b,
        dtype=np.float64,
    )

    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)

    if na == 0 or nb == 0:
        return np.nan

    return float(
        np.dot(a, b)
        / (na * nb)
    )


DONORS = [
    "TX1241",
    "TX1242",
]

DAYS = [
    2,
    5,
    8,
]

ALL_DAYS = [
    0,
    2,
    5,
    8,
]


# ======================================================================
# PREDEFINED LSI SETS
# ======================================================================

text = DEFAULT_DIMS.read_text(
    errors="replace"
)

print("=" * 80)
print("CG3C — PREDEFINED 13D DIMENSION SETS")
print("=" * 80)

print(text)


if "LSI2-LSI50" not in text:
    raise RuntimeError(
        "Frozen PRIMARY LSI2-LSI50 definition not found."
    )

if "LSI2-LSI30" not in text:
    raise RuntimeError(
        "Frozen SENSITIVITY LSI2-LSI30 definition not found."
    )


DIMENSION_SETS = {
    "PRIMARY_LSI2_50":
        [
            f"LSI{i}"
            for i in range(
                2,
                51
            )
        ],

    "SENSITIVITY_LSI2_30":
        [
            f"LSI{i}"
            for i in range(
                2,
                31
            )
        ],
}


# ======================================================================
# LOAD ATAC CELLS
# ======================================================================

all_lsi = [
    f"LSI{i}"
    for i in range(
        2,
        51
    )
]


A = pd.read_csv(
    ATAC,
    sep="\t",
    usecols=[
        "atac_sample_id",
        "donor",
        "day",
        "cell_id",
    ] + all_lsi,
    low_memory=False,
)


A["donor"] = (
    A["donor"]
    .astype(str)
)

A["day"] = (
    pd.to_numeric(
        A["day"]
    )
    .astype(int)
)


if len(A) != 105715:
    raise RuntimeError(
        f"Expected 105715 ATAC cells; found {len(A)}"
    )


if A["cell_id"].duplicated().any():
    raise RuntimeError(
        "Duplicate ATAC cell IDs."
    )


expected_pairs = {
    ("TX1241", 0),
    ("TX1241", 2),
    ("TX1241", 5),
    ("TX1241", 8),
    ("TX1242", 0),
    ("TX1242", 2),
    ("TX1242", 5),
    ("TX1242", 8),
}


observed_pairs = set(
    zip(
        A["donor"],
        A["day"],
    )
)


if observed_pairs != expected_pairs:
    raise RuntimeError(
        "Unexpected ATAC donor/day panel."
    )


# Assign compact group index.
group_indices = {}

for donor in DONORS:

    for day in ALL_DAYS:

        idx = np.where(
            (
                A["donor"].to_numpy()
                == donor
            )
            &
            (
                A["day"].to_numpy()
                == day
            )
        )[0]

        group_indices[
            (
                donor,
                day,
            )
        ] = idx


counts = pd.DataFrame(
    [
        {
            "donor":
                donor,

            "day":
                day,

            "cells":
                len(
                    group_indices[
                        (
                            donor,
                            day,
                        )
                    ]
                ),
        }
        for donor in DONORS
        for day in ALL_DAYS
    ]
)


print()
print("=" * 80)
print("ATAC SAMPLE COUNTS")
print("=" * 80)

print(
    counts.to_string(
        index=False
    )
)


TARGET_N = int(
    counts[
        "cells"
    ].min()
)


print()
print(
    "Equal-cell target:",
    TARGET_N
)


if TARGET_N != 8941:
    raise RuntimeError(
        f"Expected minimum n=8941; found {TARGET_N}"
    )


# Dense 105715 × 49 float matrix.
X = (
    A[
        all_lsi
    ]
    .to_numpy(
        dtype=np.float64
    )
)


if not np.isfinite(X).all():
    raise RuntimeError(
        "Non-finite ATAC LSI values."
    )


# Map dimension names to matrix columns.
dim_index = {
    dim: i
    for i, dim in enumerate(
        all_lsi
    )
}


# ======================================================================
# RNA RESPONSE GEOMETRIES — fixed throughout robustness analysis
# ======================================================================

META_NAMES = {
    "sample_unit",
    "split",
    "dataset_std",
    "sample_std",
    "donor_std",
    "time_std",
    "condition_std",
    "batch_std",
    "geneformer_model",
    "geneformer_emb_mode",
    "geneformer_summary_stat",
    "geneformer_emb_layer",
    "n_cells",
    "cell_count",
    "cg3_donor",
    "cg3_day",
}


def source_subset(
    path,
    label,
):

    x = pd.read_csv(
        path,
        sep="\t",
    )


    parsed = (
        x[
            "sample_unit"
        ]
        .astype(str)
        .str.extract(
            r"(TX1241|TX1242)_(0|2|5|8)$"
        )
    )


    x[
        "cg3_donor"
    ] = parsed[0]

    x[
        "cg3_day"
    ] = pd.to_numeric(
        parsed[1],
        errors="coerce",
    )


    x = x.loc[
        x[
            "cg3_donor"
        ].notna()
        &
        x[
            "cg3_day"
        ].notna()
    ].copy()


    x[
        "cg3_day"
    ] = (
        x[
            "cg3_day"
        ]
        .astype(int)
    )


    if len(x) != 8:
        raise RuntimeError(
            f"{label}: expected 8 GSE189141 rows."
        )


    return x


def numeric_embedding_columns(
    df,
    expected,
    label,
):

    numeric = [
        c
        for c in df.columns
        if (
            c not in META_NAMES
            and pd.api.types.is_numeric_dtype(
                df[c]
            )
        )
    ]


    if len(numeric) == expected:
        return numeric


    preferred = [
        c
        for c in numeric
        if re.search(
            r"(^\d+$|emb|embedding|scgpt|geneformer|dim)",
            str(c).lower(),
        )
    ]


    if len(preferred) == expected:
        return preferred


    raise RuntimeError(
        f"{label}: expected {expected} dimensions; "
        f"found {len(numeric)}."
    )


def vectors_from_df(
    df,
    dims,
):

    result = {}

    for donor in DONORS:

        for day in ALL_DAYS:

            sub = df.loc[
                (
                    df[
                        "cg3_donor"
                    ]
                    == donor
                )
                &
                (
                    df[
                        "cg3_day"
                    ]
                    == day
                )
            ]


            if len(sub) != 1:
                raise RuntimeError(
                    f"RNA sample lookup failed: {donor} day{day}"
                )


            result[
                (
                    donor,
                    day,
                )
            ] = (
                sub.iloc[0][dims]
                .to_numpy(
                    dtype=np.float64
                )
            )


    return result


def response_vectors(
    vectors,
):

    R = {}

    for donor in DONORS:

        b = vectors[
            (
                donor,
                0,
            )
        ]

        for day in DAYS:

            R[
                (
                    donor,
                    day,
                )
            ] = (
                vectors[
                    (
                        donor,
                        day,
                    )
                ]
                - b
            )


    return R


SC = source_subset(
    SCGPT,
    "scGPT",
)

GF = source_subset(
    GENEFORMER,
    "Geneformer",
)

PC = source_subset(
    PCA,
    "PCA",
)


SC_DIMS = numeric_embedding_columns(
    SC,
    512,
    "scGPT",
)


GF_EXPECTED = [
    str(i)
    for i in range(
        1152
    )
]


if all(
    c in GF.columns
    for c in GF_EXPECTED
):
    GF_DIMS = GF_EXPECTED
else:
    GF_DIMS = numeric_embedding_columns(
        GF,
        1152,
        "Geneformer",
    )


PC_DIMS = sorted(
    [
        c
        for c in PC.columns
        if re.fullmatch(
            r"PC\d+",
            str(c)
        )
    ],
    key=lambda x:
        int(
            str(x)[2:]
        ),
)


if len(PC_DIMS) != 19:
    raise RuntimeError(
        "Expected 19 PCA dimensions."
    )


RNA_RESPONSES = {
    "scGPT":
        response_vectors(
            vectors_from_df(
                SC,
                SC_DIMS,
            )
        ),

    "Geneformer":
        response_vectors(
            vectors_from_df(
                GF,
                GF_DIMS,
            )
        ),

    "PCA":
        response_vectors(
            vectors_from_df(
                PC,
                PC_DIMS,
            )
        ),
}


# ======================================================================
# GEOMETRY FUNCTIONS
# ======================================================================

RESPONSE_ORDER = [
    ("TX1241", 2),
    ("TX1241", 5),
    ("TX1241", 8),
    ("TX1242", 2),
    ("TX1242", 5),
    ("TX1242", 8),
]


def similarity_vector(
    responses,
):

    vals = []

    for i in range(
        len(
            RESPONSE_ORDER
        )
    ):

        for j in range(
            i + 1,
            len(
                RESPONSE_ORDER
            )
        ):

            vals.append(
                cosine(
                    responses[
                        RESPONSE_ORDER[i]
                    ],
                    responses[
                        RESPONSE_ORDER[j]
                    ],
                )
            )


    return np.array(
        vals,
        dtype=np.float64,
    )


RNA_SIMILARITIES = {
    name:
        similarity_vector(
            R
        )
    for name, R in RNA_RESPONSES.items()
}


def centroids_from_rows(
    selections,
    dims,
):

    cols = np.array(
        [
            dim_index[d]
            for d in dims
        ],
        dtype=int,
    )


    C = {}

    for key, rows in selections.items():

        C[
            key
        ] = (
            X[
                rows
            ][
                :,
                cols
            ]
            .mean(
                axis=0
            )
        )


    return C


def metrics_from_centroids(
    C,
):

    R = response_vectors(
        C
    )


    out = {}


    matched = []

    for day in DAYS:

        value = cosine(
            R[
                (
                    "TX1241",
                    day,
                )
            ],
            R[
                (
                    "TX1242",
                    day,
                )
            ],
        )


        out[
            f"matched_day{day}_cosine"
        ] = value

        matched.append(
            value
        )


    out[
        "mean_matched_day_cosine"
    ] = float(
        np.mean(
            matched
        )
    )


    step_values = []

    for start, end in [
        (0, 2),
        (2, 5),
        (5, 8),
    ]:

        s1 = (
            C[
                (
                    "TX1241",
                    end,
                )
            ]
            - C[
                (
                    "TX1241",
                    start,
                )
            ]
        )

        s2 = (
            C[
                (
                    "TX1242",
                    end,
                )
            ]
            - C[
                (
                    "TX1242",
                    start,
                )
            ]
        )


        value = cosine(
            s1,
            s2,
        )


        out[
            f"step_{start}_to_{end}_cosine"
        ] = value

        step_values.append(
            value
        )


    out[
        "mean_stepwise_cosine"
    ] = float(
        np.mean(
            step_values
        )
    )


    nearest_correct = 0


    for query_donor, reference_donor in [
        ("TX1241", "TX1242"),
        ("TX1242", "TX1241"),
    ]:

        for day in DAYS:

            q = R[
                (
                    query_donor,
                    day,
                )
            ]


            sims = {
                d:
                    cosine(
                        q,
                        R[
                            (
                                reference_donor,
                                d,
                            )
                        ],
                    )
                for d in DAYS
            }


            predicted = max(
                sims,
                key=sims.get,
            )


            nearest_correct += int(
                predicted
                == day
            )


    out[
        "nearest_time_accuracy"
    ] = (
        nearest_correct
        / 6.0
    )


    atac_similarity = similarity_vector(
        R
    )


    for name in [
        "scGPT",
        "Geneformer",
        "PCA",
    ]:

        out[
            f"RSA_{name}_Spearman"
        ] = float(
            spearmanr(
                atac_similarity,
                RNA_SIMILARITIES[
                    name
                ],
            ).statistic
        )


    return out


# ======================================================================
# FULL-DATA RESULTS
# ======================================================================

FULL_SELECTIONS = {
    key:
        rows
    for key, rows in group_indices.items()
}


full_results = {}


for set_name, dims in DIMENSION_SETS.items():

    C = centroids_from_rows(
        FULL_SELECTIONS,
        dims,
    )

    full_results[
        set_name
    ] = metrics_from_centroids(
        C
    )


print()
print("=" * 80)
print("FULL-DATA PRIMARY + PREDEFINED LSI SENSITIVITY")
print("=" * 80)


for name, result in full_results.items():

    print()
    print(name)

    for k, v in result.items():
        print(
            f"{k}: {v}"
        )


# ======================================================================
# REPRODUCE CG3B EXACTLY
# ======================================================================

B_CROSS = pd.read_csv(
    CG3B_CROSS,
    sep="\t",
)

B_STEP = pd.read_csv(
    CG3B_STEP,
    sep="\t",
)

B_NEAREST = pd.read_csv(
    CG3B_NEAREST,
    sep="\t",
)

B_RSA = pd.read_csv(
    CG3B_RSA,
    sep="\t",
)


primary = full_results[
    "PRIMARY_LSI2_50"
]


for day in DAYS:

    expected = float(
        B_CROSS.loc[
            B_CROSS[
                "day"
            ]
            == day,
            "ATAC_cross_donor_response_cosine",
        ].iloc[0]
    )


    observed = primary[
        f"matched_day{day}_cosine"
    ]


    if not np.isclose(
        observed,
        expected,
        atol=1e-8,
        rtol=1e-8,
    ):
        raise RuntimeError(
            f"CG3B matched-day reproduction failure: day{day}"
        )


for start, end in [
    (0, 2),
    (2, 5),
    (5, 8),
]:

    step_id = (
        f"{start}_to_{end}"
    )


    expected = float(
        B_STEP.loc[
            B_STEP[
                "step"
            ]
            == step_id,
            "ATAC_cross_donor_step_cosine",
        ].iloc[0]
    )


    observed = primary[
        f"step_{start}_to_{end}_cosine"
    ]


    if not np.isclose(
        observed,
        expected,
        atol=1e-8,
        rtol=1e-8,
    ):
        raise RuntimeError(
            f"CG3B step reproduction failure: {step_id}"
        )


expected_nearest = float(
    B_NEAREST[
        "correct"
    ].mean()
)


if not np.isclose(
    primary[
        "nearest_time_accuracy"
    ],
    expected_nearest,
    atol=1e-12,
):
    raise RuntimeError(
        "CG3B nearest-time reproduction failure."
    )


for representation in [
    "scGPT",
    "Geneformer",
    "PCA",
]:

    expected = float(
        B_RSA.loc[
            B_RSA[
                "RNA_representation"
            ]
            == representation,
            "ATAC_RNA_response_geometry_Spearman",
        ].iloc[0]
    )


    observed = primary[
        f"RSA_{representation}_Spearman"
    ]


    if not np.isclose(
        observed,
        expected,
        atol=1e-8,
        rtol=1e-8,
    ):
        raise RuntimeError(
            f"CG3B RSA reproduction failure: {representation}"
        )


print()
print(
    "CG3B_PRIMARY_GEOMETRY_EXACT_REPRODUCTION_PASS"
)


# ======================================================================
# 100 EQUAL-CELL RESAMPLES
# ======================================================================

N_ITER = 100
BASE_SEED = 1701

records = []


print()
print("=" * 80)
print(
    "RUNNING 100 EQUAL-CELL ATAC RESAMPLING ITERATIONS"
)
print(
    "Cells per donor/day sample:",
    TARGET_N
)
print("=" * 80)


sorted_groups = [
    ("TX1241", 0),
    ("TX1241", 2),
    ("TX1241", 5),
    ("TX1241", 8),
    ("TX1242", 0),
    ("TX1242", 2),
    ("TX1242", 5),
    ("TX1242", 8),
]


for iteration in range(
    N_ITER
):

    rng = np.random.default_rng(
        BASE_SEED
        + iteration
    )


    selections = {}


    for key in sorted_groups:

        rows = group_indices[
            key
        ]


        if len(rows) == TARGET_N:

            selections[
                key
            ] = rows

        else:

            selections[
                key
            ] = rng.choice(
                rows,
                size=TARGET_N,
                replace=False,
            )


    for set_name, dims in DIMENSION_SETS.items():

        C = centroids_from_rows(
            selections,
            dims,
        )


        metrics = metrics_from_centroids(
            C
        )


        row = {
            "iteration":
                iteration + 1,

            "seed":
                BASE_SEED
                + iteration,

            "dimension_set":
                set_name,

            "cells_per_sample":
                TARGET_N,
        }


        row.update(
            metrics
        )


        records.append(
            row
        )


    if (
        iteration + 1
    ) % 10 == 0:

        print(
            f"Completed {iteration + 1}/{N_ITER}"
        )


REP = pd.DataFrame(
    records
)


rep_path = (
    TABLES
    / "CG3C_equal_cell_100_replicates.tsv.gz"
)


REP.to_csv(
    rep_path,
    sep="\t",
    index=False,
    compression="gzip",
)


# ======================================================================
# ROBUSTNESS SUMMARY
# ======================================================================

id_cols = {
    "iteration",
    "seed",
    "dimension_set",
    "cells_per_sample",
}


metric_cols = [
    c
    for c in REP.columns
    if c not in id_cols
]


summary_records = []


for set_name in DIMENSION_SETS:

    sub = REP.loc[
        REP[
            "dimension_set"
        ]
        == set_name
    ]


    for metric in metric_cols:

        values = (
            sub[
                metric
            ]
            .to_numpy(
                dtype=np.float64
            )
        )


        summary_records.append(
            {
                "dimension_set":
                    set_name,

                "metric":
                    metric,

                "full_data_value":
                    full_results[
                        set_name
                    ][
                        metric
                    ],

                "equal_cell_mean":
                    float(
                        values.mean()
                    ),

                "equal_cell_median":
                    float(
                        np.median(
                            values
                        )
                    ),

                "equal_cell_q025":
                    float(
                        np.quantile(
                            values,
                            0.025,
                        )
                    ),

                "equal_cell_q975":
                    float(
                        np.quantile(
                            values,
                            0.975,
                        )
                    ),

                "equal_cell_min":
                    float(
                        values.min()
                    ),

                "equal_cell_max":
                    float(
                        values.max()
                    ),
            }
        )


SUMMARY = pd.DataFrame(
    summary_records
)


summary_path = (
    TABLES
    / "CG3C_equal_cell_robustness_summary.tsv"
)


SUMMARY.to_csv(
    summary_path,
    sep="\t",
    index=False,
)


# ======================================================================
# STAGE-3 FINAL SNAPSHOT
# ======================================================================

snapshot_rows = []


for set_name in DIMENSION_SETS:

    sub = REP.loc[
        REP[
            "dimension_set"
        ]
        == set_name
    ]


    def med(metric):
        return float(
            sub[
                metric
            ].median()
        )


    def q025(metric):
        return float(
            sub[
                metric
            ].quantile(
                0.025
            )
        )


    def q975(metric):
        return float(
            sub[
                metric
            ].quantile(
                0.975
            )
        )


    snapshot_rows.append(
        {
            "dimension_set":
                set_name,

            "n_dimensions":
                len(
                    DIMENSION_SETS[
                        set_name
                    ]
                ),

            "full_mean_matched_day_cosine":
                full_results[
                    set_name
                ][
                    "mean_matched_day_cosine"
                ],

            "equal_cell_mean_matched_day_cosine_median":
                med(
                    "mean_matched_day_cosine"
                ),

            "equal_cell_mean_matched_day_cosine_q025":
                q025(
                    "mean_matched_day_cosine"
                ),

            "equal_cell_mean_matched_day_cosine_q975":
                q975(
                    "mean_matched_day_cosine"
                ),

            "full_mean_stepwise_cosine":
                full_results[
                    set_name
                ][
                    "mean_stepwise_cosine"
                ],

            "equal_cell_mean_stepwise_cosine_median":
                med(
                    "mean_stepwise_cosine"
                ),

            "equal_cell_mean_stepwise_cosine_q025":
                q025(
                    "mean_stepwise_cosine"
                ),

            "equal_cell_mean_stepwise_cosine_q975":
                q975(
                    "mean_stepwise_cosine"
                ),

            "full_nearest_time_accuracy":
                full_results[
                    set_name
                ][
                    "nearest_time_accuracy"
                ],

            "fraction_equal_cell_resamples_with_nearest_time_accuracy_1":
                float(
                    np.mean(
                        sub[
                            "nearest_time_accuracy"
                        ]
                        == 1.0
                    )
                ),

            "full_RSA_scGPT":
                full_results[
                    set_name
                ][
                    "RSA_scGPT_Spearman"
                ],

            "equal_cell_RSA_scGPT_median":
                med(
                    "RSA_scGPT_Spearman"
                ),

            "equal_cell_RSA_scGPT_q025":
                q025(
                    "RSA_scGPT_Spearman"
                ),

            "equal_cell_RSA_scGPT_q975":
                q975(
                    "RSA_scGPT_Spearman"
                ),

            "full_RSA_Geneformer":
                full_results[
                    set_name
                ][
                    "RSA_Geneformer_Spearman"
                ],

            "equal_cell_RSA_Geneformer_median":
                med(
                    "RSA_Geneformer_Spearman"
                ),

            "equal_cell_RSA_Geneformer_q025":
                q025(
                    "RSA_Geneformer_Spearman"
                ),

            "equal_cell_RSA_Geneformer_q975":
                q975(
                    "RSA_Geneformer_Spearman"
                ),

            "full_RSA_PCA":
                full_results[
                    set_name
                ][
                    "RSA_PCA_Spearman"
                ],

            "equal_cell_RSA_PCA_median":
                med(
                    "RSA_PCA_Spearman"
                ),

            "equal_cell_RSA_PCA_q025":
                q025(
                    "RSA_PCA_Spearman"
                ),

            "equal_cell_RSA_PCA_q975":
                q975(
                    "RSA_PCA_Spearman"
                ),
        }
    )


SNAPSHOT = pd.DataFrame(
    snapshot_rows
)


snapshot_path = (
    TABLES
    / "CG3C_STAGE3_FINAL_SNAPSHOT.tsv"
)


SNAPSHOT.to_csv(
    snapshot_path,
    sep="\t",
    index=False,
)


# ======================================================================
# DESCRIPTIVE INTERPRETATION FLAGS
# ======================================================================

primary_equal = REP.loc[
    REP[
        "dimension_set"
    ]
    == "PRIMARY_LSI2_50"
]


sensitivity_equal = REP.loc[
    REP[
        "dimension_set"
    ]
    == "SENSITIVITY_LSI2_30"
]


def rsa_medians(sub):

    return {
        "scGPT":
            float(
                sub[
                    "RSA_scGPT_Spearman"
                ].median()
            ),

        "Geneformer":
            float(
                sub[
                    "RSA_Geneformer_Spearman"
                ].median()
            ),

        "PCA":
            float(
                sub[
                    "RSA_PCA_Spearman"
                ].median()
            ),
    }


primary_rsa_median = rsa_medians(
    primary_equal
)

sensitivity_rsa_median = rsa_medians(
    sensitivity_equal
)


flags = {
    "primary_full_nearest_time_accuracy":
        full_results[
            "PRIMARY_LSI2_50"
        ][
            "nearest_time_accuracy"
        ],

    "sensitivity_full_nearest_time_accuracy":
        full_results[
            "SENSITIVITY_LSI2_30"
        ][
            "nearest_time_accuracy"
        ],

    "primary_fraction_equal_cell_nearest_accuracy_1":
        float(
            np.mean(
                primary_equal[
                    "nearest_time_accuracy"
                ]
                == 1.0
            )
        ),

    "sensitivity_fraction_equal_cell_nearest_accuracy_1":
        float(
            np.mean(
                sensitivity_equal[
                    "nearest_time_accuracy"
                ]
                == 1.0
            )
        ),

    "PCA_has_highest_full_RSA_primary":
        (
            full_results[
                "PRIMARY_LSI2_50"
            ][
                "RSA_PCA_Spearman"
            ]
            >
            full_results[
                "PRIMARY_LSI2_50"
            ][
                "RSA_scGPT_Spearman"
            ]
            and
            full_results[
                "PRIMARY_LSI2_50"
            ][
                "RSA_PCA_Spearman"
            ]
            >
            full_results[
                "PRIMARY_LSI2_50"
            ][
                "RSA_Geneformer_Spearman"
            ]
        ),

    "PCA_has_highest_equal_cell_median_RSA_primary":
        (
            primary_rsa_median[
                "PCA"
            ]
            >
            primary_rsa_median[
                "scGPT"
            ]
            and
            primary_rsa_median[
                "PCA"
            ]
            >
            primary_rsa_median[
                "Geneformer"
            ]
        ),

    "PCA_has_highest_full_RSA_sensitivity":
        (
            full_results[
                "SENSITIVITY_LSI2_30"
            ][
                "RSA_PCA_Spearman"
            ]
            >
            full_results[
                "SENSITIVITY_LSI2_30"
            ][
                "RSA_scGPT_Spearman"
            ]
            and
            full_results[
                "SENSITIVITY_LSI2_30"
            ][
                "RSA_PCA_Spearman"
            ]
            >
            full_results[
                "SENSITIVITY_LSI2_30"
            ][
                "RSA_Geneformer_Spearman"
            ]
        ),

    "PCA_has_highest_equal_cell_median_RSA_sensitivity":
        (
            sensitivity_rsa_median[
                "PCA"
            ]
            >
            sensitivity_rsa_median[
                "scGPT"
            ]
            and
            sensitivity_rsa_median[
                "PCA"
            ]
            >
            sensitivity_rsa_median[
                "Geneformer"
            ]
        ),
}


with open(
    META
    / "CG3C_interpretation_flags.json",
    "w",
) as fh:

    json.dump(
        flags,
        fh,
        indent=2,
    )


# ======================================================================
# FINAL LOCK
# ======================================================================

lock = {
    "status":
        "PASS",

    "stage":
        "Stage 3 — paired GSE189141 scATAC validation",

    "paired_ATAC_samples":
        8,

    "ATAC_cells":
        105715,

    "donors":
        DONORS,

    "days":
        ALL_DAYS,

    "primary_LSI_dimensions":
        "LSI2-LSI50",

    "predefined_sensitivity_dimensions":
        "LSI2-LSI30",

    "LSI1_excluded":
        True,

    "LSI1_exclusion_reason":
        (
            "Excluded a priori in frozen checkpoint 13D "
            "as the conventional depth-sensitive component."
        ),

    "equal_cell_iterations":
        N_ITER,

    "equal_cells_per_sample":
        TARGET_N,

    "equal_cell_sampling_with_replacement":
        False,

    "sampling_intervals_are_biological_confidence_intervals":
        False,

    "biological_replicate_inference":
        False,

    "cross_modal_direct_coordinate_comparison":
        False,

    "cross_modal_absolute_distance_comparison":
        False,

    "RNA_ATAC_RSA_inferential_p_values":
        False,

    "CG3B_exactly_reproduced_before_sensitivity":
        True,

    "interpretation_flags":
        flags,

    "artifact_sha256": {
        "ATAC_LSI":
            sha256(
                ATAC
            ),

        "CG3B_cross_donor":
            sha256(
                CG3B_CROSS
            ),

        "CG3B_stepwise":
            sha256(
                CG3B_STEP
            ),

        "CG3B_nearest":
            sha256(
                CG3B_NEAREST
            ),

        "CG3B_RSA":
            sha256(
                CG3B_RSA
            ),

        "CG3C_replicates":
            sha256(
                rep_path
            ),

        "CG3C_summary":
            sha256(
                summary_path
            ),

        "CG3C_snapshot":
            sha256(
                snapshot_path
            ),
    },
}


with open(
    META
    / "CG3C_STAGE3_FINAL_LOCK.json",
    "w",
) as fh:

    json.dump(
        lock,
        fh,
        indent=2,
    )


with open(
    OUT
    / "CG3C_STAGE3_FINAL_LOCK.txt",
    "w",
) as fh:

    fh.write(
        "CG3C_STAGE3_GSE189141_PAIRED_scATAC_FINAL_LOCK_PASS\n"
    )

    fh.write(
        "Stage 3 paired scATAC validation complete.\n"
    )

    fh.write(
        "Primary ATAC representation: LSI2-LSI50.\n"
    )

    fh.write(
        "Predefined sensitivity: LSI2-LSI30.\n"
    )

    fh.write(
        "Equal-cell sensitivity: 100 iterations, n=8941 per library.\n"
    )

    fh.write(
        "No biological-replicate inference from cell resampling.\n"
    )


# ======================================================================
# PRINT RESULTS
# ======================================================================

print()
print("=" * 80)
print("CG3C — STAGE-3 FINAL SNAPSHOT")
print("=" * 80)

print(
    SNAPSHOT.to_string(
        index=False
    )
)


print()
print("=" * 80)
print("CG3C — INTERPRETATION FLAGS")
print("=" * 80)

for key, value in flags.items():

    print(
        f"{key}: {value}"
    )


print()
print("=" * 80)
print("CG3C_EQUAL_CELL_AND_DIMENSION_SENSITIVITY_PASS")
print("CG3C_STAGE3_FINAL_LOCK_PASS")
print("STAGE3_GSE189141_PAIRED_scATAC_VALIDATION_COMPLETE")
print("=" * 80)
