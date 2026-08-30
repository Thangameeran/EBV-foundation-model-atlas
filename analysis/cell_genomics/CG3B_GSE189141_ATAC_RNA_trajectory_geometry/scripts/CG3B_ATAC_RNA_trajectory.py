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
    / "CG3B_GSE189141_ATAC_RNA_trajectory_geometry"
)

TABLES = OUT / "tables"
META = OUT / "meta"


ATAC_LSI = (
    REGAL
    / "checkpoint_13D_host_TFIDF_GPU_LSI"
    / "embeddings"
    / "host_LSI_scaled_cell_embedding.tsv.gz"
)

ATAC_DEFAULT_DIMS = (
    REGAL
    / "checkpoint_13D_host_TFIDF_GPU_LSI"
    / "qc"
    / "host_LSI_default_dimensions.tsv"
)

ATAC_WORK_MANIFEST = (
    REGAL
    / "checkpoint_13D_host_TFIDF_GPU_LSI"
    / "qc"
    / "checkpoint_13D_work_manifest.tsv"
)

CG3A_PASS = (
    CE
    / "CG3A_GSE189141_paired_scATAC_source_audit"
    / "CG3A_PASS.txt"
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
    ATAC_LSI,
    ATAC_DEFAULT_DIMS,
    ATAC_WORK_MANIFEST,
    CG3A_PASS,
    SCGPT,
    GENEFORMER,
    PCA,
]:
    if not p.exists():
        raise FileNotFoundError(
            f"Required CG3B input missing: {p}"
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


def angle(c):

    if not np.isfinite(c):
        return np.nan

    return float(
        np.degrees(
            np.arccos(
                np.clip(
                    c,
                    -1.0,
                    1.0,
                )
            )
        )
    )


# ======================================================================
# RESOLVE THE FROZEN 13D DEFAULT LSI DIMENSIONS
# ======================================================================

def resolve_default_lsi_dimensions(path):

    raw = path.read_text(
        errors="replace"
    )

    print()
    print("=" * 80)
    print("FROZEN 13D DEFAULT LSI DIMENSION FILE")
    print("=" * 80)
    print(raw)

    lines = [
        x.strip()
        for x in raw.splitlines()
        if x.strip()
    ]

    # Prefer a line explicitly marked as default.
    ordered_lines = (
        [
            x
            for x in lines
            if "default" in x.lower()
        ]
        +
        [
            x
            for x in lines
            if "default" not in x.lower()
        ]
    )

    for line in ordered_lines:

        # e.g. LSI2-LSI50 or LSI2:LSI50
        m = re.search(
            r"LSI\s*(\d+)\s*[-:–]\s*(?:LSI\s*)?(\d+)",
            line,
            flags=re.I,
        )

        if m:
            start = int(
                m.group(1)
            )

            end = int(
                m.group(2)
            )

            if start <= end:
                return [
                    f"LSI{i}"
                    for i in range(
                        start,
                        end + 1,
                    )
                ]


        # Explicit list: LSI2, LSI3, ...
        hits = [
            int(x)
            for x in re.findall(
                r"LSI\s*(\d+)",
                line,
                flags=re.I,
            )
        ]

        if len(hits) >= 2:

            hits = sorted(
                set(hits)
            )

            return [
                f"LSI{i}"
                for i in hits
            ]


    # Try structured TSV interpretation.
    try:

        d = pd.read_csv(
            path,
            sep="\t",
        )

        cols = {
            str(c).lower():
                c
            for c in d.columns
        }


        start_col = next(
            (
                original
                for lower, original in cols.items()
                if (
                    "start" in lower
                    and (
                        "dim" in lower
                        or "lsi" in lower
                    )
                )
            ),
            None,
        )

        end_col = next(
            (
                original
                for lower, original in cols.items()
                if (
                    "end" in lower
                    and (
                        "dim" in lower
                        or "lsi" in lower
                    )
                )
            ),
            None,
        )


        if (
            start_col is not None
            and end_col is not None
            and len(d)
        ):

            row = d.iloc[0]

            start = int(
                row[start_col]
            )

            end = int(
                row[end_col]
            )

            return [
                f"LSI{i}"
                for i in range(
                    start,
                    end + 1,
                )
            ]


    except Exception:
        pass


    raise RuntimeError(
        "Unable to resolve the frozen 13D default LSI dimensions. "
        "No fallback dimensions will be invented."
    )


lsi_dims = resolve_default_lsi_dimensions(
    ATAC_DEFAULT_DIMS
)


print()
print(
    "Resolved frozen ATAC dimensions:",
    lsi_dims
)

print(
    "Number of frozen ATAC dimensions:",
    len(
        lsi_dims
    )
)


if not lsi_dims:
    raise RuntimeError(
        "No LSI dimensions resolved."
    )


# ======================================================================
# LOAD CELL-LEVEL ATAC LSI
# ======================================================================

print()
print("=" * 80)
print("LOAD FROZEN ATAC LSI")
print("=" * 80)


usecols = [
    "atac_sample_id",
    "gex_sample_id",
    "donor",
    "day",
    "cell_id",
    "ATAC_QC_class",
    "host_unique_peak_assignments",
] + lsi_dims


A = pd.read_csv(
    ATAC_LSI,
    sep="\t",
    usecols=usecols,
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


print(
    "ATAC LSI cells:",
    len(A)
)

print(
    "ATAC samples:",
    A["atac_sample_id"].nunique()
)

print(
    "donors:",
    sorted(
        A["donor"].unique()
    )
)

print(
    "days:",
    sorted(
        A["day"].unique()
    )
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
        f"ATAC donor/day mismatch: {sorted(observed_pairs)}"
    )


if A["atac_sample_id"].nunique() != 8:
    raise RuntimeError(
        "Expected exactly eight paired ATAC libraries."
    )


if A["cell_id"].duplicated().any():
    raise RuntimeError(
        "Duplicate ATAC cell IDs detected."
    )


if not np.isfinite(
    A[
        lsi_dims
    ].to_numpy(
        dtype=np.float64
    )
).all():
    raise RuntimeError(
        "Non-finite values in frozen LSI embedding."
    )


# Verify against frozen 13D work manifest.
M = pd.read_csv(
    ATAC_WORK_MANIFEST,
    sep="\t",
)


manifest_counts = (
    M[
        [
            "atac_sample_id",
            "donor",
            "day",
            "retained_cell_count",
        ]
    ]
    .copy()
)


observed_counts = (
    A.groupby(
        [
            "atac_sample_id",
            "donor",
            "day",
        ],
        as_index=False,
    )
    .size()
    .rename(
        columns={
            "size":
                "observed_LSI_cells"
        }
    )
)


count_check = manifest_counts.merge(
    observed_counts,
    on=[
        "atac_sample_id",
        "donor",
        "day",
    ],
    how="outer",
    validate="one_to_one",
)


count_check[
    "count_match"
] = (
    count_check[
        "retained_cell_count"
    ]
    == count_check[
        "observed_LSI_cells"
    ]
)


print()
print("ATAC SAMPLE COUNTS")
print(
    count_check.to_string(
        index=False
    )
)


if not count_check[
    "count_match"
].all():
    raise RuntimeError(
        "13D LSI cell counts do not reproduce frozen work manifest."
    )


count_check.to_csv(
    TABLES
    / "CG3B_ATAC_sample_count_validation.tsv",
    sep="\t",
    index=False,
)


print(
    "ATAC_LSI_FROZEN_COUNT_VALIDATION_PASS"
)


# ======================================================================
# SAMPLE CENTROIDS
# ======================================================================

centroid_rows = []


for (
    atac_sample,
    gex_sample,
    donor,
    day
), sub in A.groupby(
    [
        "atac_sample_id",
        "gex_sample_id",
        "donor",
        "day",
    ],
    sort=True,
):

    row = {
        "atac_sample_id":
            atac_sample,

        "gex_sample_id":
            gex_sample,

        "donor":
            donor,

        "day":
            int(day),

        "n_cells":
            len(sub),

        "median_host_unique_peak_assignments":
            float(
                sub[
                    "host_unique_peak_assignments"
                ].median()
            ),
    }


    values = (
        sub[
            lsi_dims
        ]
        .to_numpy(
            dtype=np.float64
        )
        .mean(
            axis=0
        )
    )


    for dim, val in zip(
        lsi_dims,
        values,
    ):
        row[
            dim
        ] = val


    centroid_rows.append(
        row
    )


ATAC = pd.DataFrame(
    centroid_rows
).sort_values(
    [
        "donor",
        "day",
    ]
)


if len(ATAC) != 8:
    raise RuntimeError(
        f"Expected 8 ATAC sample centroids; found {len(ATAC)}"
    )


atac_centroid_path = (
    TABLES
    / "CG3B_ATAC_sample_centroids.tsv"
)

ATAC.to_csv(
    atac_centroid_path,
    sep="\t",
    index=False,
)


print()
print("=" * 80)
print("ATAC SAMPLE CENTROIDS")
print("=" * 80)

print(
    ATAC[
        [
            "atac_sample_id",
            "donor",
            "day",
            "n_cells",
            "median_host_unique_peak_assignments",
        ]
    ].to_string(
        index=False
    )
)


# ======================================================================
# RESPONSE VECTOR HELPERS
# ======================================================================

DAYS = [
    2,
    5,
    8,
]

DONORS = [
    "TX1241",
    "TX1242",
]


def vector_by_donor_day(
    df,
    dims,
    donor_col,
    day_col,
):

    result = {}

    for donor in DONORS:

        for day in [
            0,
            2,
            5,
            8,
        ]:

            sub = df.loc[
                (
                    df[
                        donor_col
                    ].astype(str)
                    == donor
                )
                & (
                    pd.to_numeric(
                        df[
                            day_col
                        ]
                    )
                    == day
                )
            ]


            if len(sub) != 1:
                raise RuntimeError(
                    f"Expected one {donor} Day{day} row; found {len(sub)}"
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

    response = {}

    for donor in DONORS:

        baseline = vectors[
            (
                donor,
                0,
            )
        ]

        for day in DAYS:

            response[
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
                - baseline
            )


    return response


ATAC_vectors = vector_by_donor_day(
    ATAC,
    lsi_dims,
    "donor",
    "day",
)


ATAC_response = response_vectors(
    ATAC_vectors
)


# ======================================================================
# ATAC CROSS-DONOR TRAJECTORY CONCORDANCE
# ======================================================================

cross_donor_rows = []


for day in DAYS:

    c = cosine(
        ATAC_response[
            (
                "TX1241",
                day,
            )
        ],
        ATAC_response[
            (
                "TX1242",
                day,
            )
        ],
    )


    cross_donor_rows.append(
        {
            "day":
                day,

            "ATAC_cross_donor_response_cosine":
                c,

            "ATAC_cross_donor_response_angle_deg":
                angle(c),
        }
    )


cross_donor = pd.DataFrame(
    cross_donor_rows
)


cross_donor.to_csv(
    TABLES
    / "CG3B_ATAC_cross_donor_response_concordance.tsv",
    sep="\t",
    index=False,
)


# ======================================================================
# ATAC STEPWISE CROSS-DONOR CONCORDANCE
# ======================================================================

step_rows = []


steps = [
    (
        0,
        2,
    ),
    (
        2,
        5,
    ),
    (
        5,
        8,
    ),
]


for start, end in steps:

    step1 = (
        ATAC_vectors[
            (
                "TX1241",
                end,
            )
        ]
        - ATAC_vectors[
            (
                "TX1241",
                start,
            )
        ]
    )

    step2 = (
        ATAC_vectors[
            (
                "TX1242",
                end,
            )
        ]
        - ATAC_vectors[
            (
                "TX1242",
                start,
            )
        ]
    )


    c = cosine(
        step1,
        step2,
    )


    step_rows.append(
        {
            "step":
                f"{start}_to_{end}",

            "ATAC_cross_donor_step_cosine":
                c,

            "ATAC_cross_donor_step_angle_deg":
                angle(c),
        }
    )


steps_df = pd.DataFrame(
    step_rows
)


steps_df.to_csv(
    TABLES
    / "CG3B_ATAC_cross_donor_stepwise_concordance.tsv",
    sep="\t",
    index=False,
)


# ======================================================================
# BIDIRECTIONAL CROSS-DONOR NEAREST-TIME RECOGNITION
# ======================================================================

nearest_rows = []


for query_donor, ref_donor in [
    (
        "TX1241",
        "TX1242",
    ),
    (
        "TX1242",
        "TX1241",
    ),
]:

    for day in DAYS:

        q = ATAC_response[
            (
                query_donor,
                day,
            )
        ]


        sims = {
            ref_day:
                cosine(
                    q,
                    ATAC_response[
                        (
                            ref_donor,
                            ref_day,
                        )
                    ],
                )
            for ref_day in DAYS
        }


        predicted = max(
            sims,
            key=sims.get,
        )


        nearest_rows.append(
            {
                "query_donor":
                    query_donor,

                "reference_donor":
                    ref_donor,

                "query_day":
                    day,

                "predicted_day":
                    predicted,

                "correct":
                    int(
                        predicted
                        == day
                    ),

                "cosine_to_day2":
                    sims[2],

                "cosine_to_day5":
                    sims[5],

                "cosine_to_day8":
                    sims[8],
            }
        )


nearest = pd.DataFrame(
    nearest_rows
)


nearest_accuracy = float(
    nearest[
        "correct"
    ].mean()
)


nearest.to_csv(
    TABLES
    / "CG3B_ATAC_cross_donor_nearest_time.tsv",
    sep="\t",
    index=False,
)


# ======================================================================
# LOAD RNA REPRESENTATIONS
# ======================================================================

def source_subset(
    path,
    label,
):

    x = pd.read_csv(
        path,
        sep="\t",
    )


    if "sample_unit" not in x.columns:
        raise RuntimeError(
            f"{label}: sample_unit absent."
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
        & x[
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


    observed = set(
        zip(
            x[
                "cg3_donor"
            ],
            x[
                "cg3_day"
            ],
        )
    )


    if observed != expected_pairs:
        raise RuntimeError(
            f"{label}: GSE189141 sample panel mismatch."
        )


    if len(x) != 8:
        raise RuntimeError(
            f"{label}: expected 8 GSE189141 samples; found {len(x)}."
        )


    return x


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


def numeric_embedding_columns(
    df,
    expected,
    label,
):

    candidates = [
        c
        for c in df.columns
        if (
            c not in META_NAMES
            and pd.api.types.is_numeric_dtype(
                df[c]
            )
        )
    ]


    if len(candidates) == expected:
        return candidates


    preferred = []

    for c in candidates:

        s = str(c).lower()

        if re.search(
            r"(^\d+$|emb|embedding|scgpt|geneformer|dim)",
            s,
        ):
            preferred.append(c)


    if len(preferred) == expected:
        return preferred


    raise RuntimeError(
        f"{label}: expected {expected} embedding dimensions; "
        f"found {len(candidates)} numeric candidates."
    )


SC_dims = numeric_embedding_columns(
    SC,
    512,
    "scGPT",
)


# Force exact Geneformer coordinate ordering when available.
GF_expected = [
    str(i)
    for i in range(
        1152
    )
]


if all(
    c in GF.columns
    for c in GF_expected
):
    GF_dims = GF_expected

else:
    GF_dims = numeric_embedding_columns(
        GF,
        1152,
        "Geneformer",
    )


PC_dims = sorted(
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


if len(PC_dims) != 19:
    raise RuntimeError(
        f"PCA expected 19 dimensions; found {len(PC_dims)}."
    )


print()
print("=" * 80)
print("RNA REPRESENTATION DIMENSIONS")
print("=" * 80)
print("scGPT:", len(SC_dims))
print("Geneformer:", len(GF_dims))
print("PCA:", len(PC_dims))


SC_vectors = vector_by_donor_day(
    SC,
    SC_dims,
    "cg3_donor",
    "cg3_day",
)

GF_vectors = vector_by_donor_day(
    GF,
    GF_dims,
    "cg3_donor",
    "cg3_day",
)

PC_vectors = vector_by_donor_day(
    PC,
    PC_dims,
    "cg3_donor",
    "cg3_day",
)


responses = {
    "ATAC_LSI":
        ATAC_response,

    "scGPT":
        response_vectors(
            SC_vectors
        ),

    "Geneformer":
        response_vectors(
            GF_vectors
        ),

    "PCA":
        response_vectors(
            PC_vectors
        ),
}


# ======================================================================
# RESPONSE-GEOMETRY RSA
#
# Six response vectors:
# TX1241 d2/d5/d8 and TX1242 d2/d5/d8.
#
# For each modality independently calculate all 15 pairwise cosine
# similarities. Then compare the ORDERING of those 15 relationships
# between ATAC and each RNA representation.
#
# No direct coordinate comparison across modalities.
# ======================================================================

response_order = [
    (
        "TX1241",
        2,
    ),
    (
        "TX1241",
        5,
    ),
    (
        "TX1241",
        8,
    ),
    (
        "TX1242",
        2,
    ),
    (
        "TX1242",
        5,
    ),
    (
        "TX1242",
        8,
    ),
]


similarity_records = []


for representation, R in responses.items():

    for i in range(
        len(
            response_order
        )
    ):

        for j in range(
            i + 1,
            len(
                response_order
            )
        ):

            a = response_order[i]
            b = response_order[j]


            similarity_records.append(
                {
                    "representation":
                        representation,

                    "response_A":
                        f"{a[0]}_day{a[1]}",

                    "response_B":
                        f"{b[0]}_day{b[1]}",

                    "cosine_similarity":
                        cosine(
                            R[a],
                            R[b],
                        ),
                }
            )


sim = pd.DataFrame(
    similarity_records
)


sim.to_csv(
    TABLES
    / "CG3B_response_geometry_pairwise_cosines.tsv",
    sep="\t",
    index=False,
)


pair_order = (
    sim.loc[
        sim[
            "representation"
        ]
        == "ATAC_LSI",
        [
            "response_A",
            "response_B",
        ],
    ]
    .copy()
)


def similarity_vector(
    representation
):

    x = (
        sim.loc[
            sim[
                "representation"
            ]
            == representation
        ]
        .merge(
            pair_order,
            on=[
                "response_A",
                "response_B",
            ],
            how="right",
            validate="one_to_one",
        )
    )


    return x[
        "cosine_similarity"
    ].to_numpy(
        dtype=np.float64
    )


atac_similarity = similarity_vector(
    "ATAC_LSI"
)


rsa_rows = []


for representation in [
    "scGPT",
    "Geneformer",
    "PCA",
]:

    rna_similarity = similarity_vector(
        representation
    )


    rho = float(
        spearmanr(
            atac_similarity,
            rna_similarity,
        ).statistic
    )


    rsa_rows.append(
        {
            "RNA_representation":
                representation,

            "pairwise_response_relationships":
                len(
                    atac_similarity
                ),

            "ATAC_RNA_response_geometry_Spearman":
                rho,

            "P_value_used_for_inference":
                "NO",

            "interpretation":
                (
                    "Descriptive representation-similarity "
                    "analysis; 15 pairwise entries are not "
                    "independent biological replicates."
                ),
        }
    )


rsa = pd.DataFrame(
    rsa_rows
)


rsa.to_csv(
    TABLES
    / "CG3B_ATAC_RNA_response_geometry_RSA.tsv",
    sep="\t",
    index=False,
)


# ======================================================================
# CROSS-DONOR MATCHED-DAY PROFILE FOR ALL MODALITIES
# ======================================================================

profile_rows = []


for representation, R in responses.items():

    for day in DAYS:

        c = cosine(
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


        profile_rows.append(
            {
                "representation":
                    representation,

                "day":
                    day,

                "cross_donor_response_cosine":
                    c,

                "cross_donor_response_angle_deg":
                    angle(c),
            }
        )


profiles = pd.DataFrame(
    profile_rows
)


profiles.to_csv(
    TABLES
    / "CG3B_cross_donor_response_profile_all_modalities.tsv",
    sep="\t",
    index=False,
)


# ======================================================================
# FINAL VERIFICATION + SUMMARY
# ======================================================================

if len(
    cross_donor
) != 3:
    raise RuntimeError(
        "Expected three ATAC matched-day concordance rows."
    )


if len(
    steps_df
) != 3:
    raise RuntimeError(
        "Expected three ATAC stepwise concordance rows."
    )


if len(
    nearest
) != 6:
    raise RuntimeError(
        "Expected six ATAC nearest-time tests."
    )


if len(
    rsa
) != 3:
    raise RuntimeError(
        "Expected three RNA-vs-ATAC RSA rows."
    )


if len(
    sim
) != 60:
    raise RuntimeError(
        "Expected 4 representations × 15 response-pair similarities."
    )


primary_numeric = np.concatenate(
    [
        cross_donor[
            "ATAC_cross_donor_response_cosine"
        ].to_numpy(
            dtype=float
        ),

        steps_df[
            "ATAC_cross_donor_step_cosine"
        ].to_numpy(
            dtype=float
        ),

        rsa[
            "ATAC_RNA_response_geometry_Spearman"
        ].to_numpy(
            dtype=float
        ),
    ]
)


if not np.isfinite(
    primary_numeric
).all():
    raise RuntimeError(
        "Non-finite primary CG3B result."
    )


summary = {
    "status":
        "PASS",

    "stage":
        (
            "CG3B — paired ATAC trajectory geometry "
            "and RNA-ATAC representation concordance"
        ),

    "paired_ATAC_samples":
        8,

    "donors":
        DONORS,

    "days":
        [
            0,
            2,
            5,
            8,
        ],

    "ATAC_cells":
        int(
            len(A)
        ),

    "frozen_LSI_dimensions":
        lsi_dims,

    "n_frozen_LSI_dimensions":
        len(
            lsi_dims
        ),

    "ATAC_nearest_time_accuracy":
        nearest_accuracy,

    "cross_modal_coordinate_alignment":
        False,

    "cross_modal_absolute_distance_comparison":
        False,

    "RSA_pairwise_response_relationships":
        15,

    "RSA_inferential_p_value_claim":
        False,

    "biological_replicate_inference":
        False,

    "outputs":
        {
            "ATAC_centroids":
                str(
                    atac_centroid_path
                ),

            "ATAC_cross_donor":
                str(
                    TABLES
                    / "CG3B_ATAC_cross_donor_response_concordance.tsv"
                ),

            "ATAC_stepwise":
                str(
                    TABLES
                    / "CG3B_ATAC_cross_donor_stepwise_concordance.tsv"
                ),

            "ATAC_nearest_time":
                str(
                    TABLES
                    / "CG3B_ATAC_cross_donor_nearest_time.tsv"
                ),

            "RNA_ATAC_RSA":
                str(
                    TABLES
                    / "CG3B_ATAC_RNA_response_geometry_RSA.tsv"
                ),

            "all_modalities_profile":
                str(
                    TABLES
                    / "CG3B_cross_donor_response_profile_all_modalities.tsv"
                ),
        },

    "input_sha256":
        {
            "ATAC_LSI":
                sha256(
                    ATAC_LSI
                ),

            "ATAC_default_dimensions":
                sha256(
                    ATAC_DEFAULT_DIMS
                ),

            "scGPT":
                sha256(
                    SCGPT
                ),

            "Geneformer":
                sha256(
                    GENEFORMER
                ),

            "PCA":
                sha256(
                    PCA
                ),
        },
}


with open(
    META
    / "CG3B_final_summary.json",
    "w",
) as fh:

    json.dump(
        summary,
        fh,
        indent=2,
    )


print()
print("=" * 80)
print("CG3B — ATAC CROSS-DONOR RESPONSE CONCORDANCE")
print("=" * 80)

print(
    cross_donor.to_string(
        index=False
    )
)


print()
print("=" * 80)
print("CG3B — ATAC STEPWISE CROSS-DONOR CONCORDANCE")
print("=" * 80)

print(
    steps_df.to_string(
        index=False
    )
)


print()
print("=" * 80)
print("CG3B — ATAC CROSS-DONOR NEAREST-TIME")
print("=" * 80)

print(
    nearest.to_string(
        index=False
    )
)

print()
print(
    "ATAC nearest-time accuracy:",
    nearest_accuracy
)


print()
print("=" * 80)
print("CG3B — RNA↔ATAC RESPONSE-GEOMETRY RSA")
print("=" * 80)

print(
    rsa.to_string(
        index=False
    )
)


print()
print("=" * 80)
print("CG3B — CROSS-DONOR RESPONSE PROFILE, ALL REPRESENTATIONS")
print("=" * 80)

print(
    profiles.to_string(
        index=False
    )
)


print()
print("=" * 80)
print("CG3B_ATAC_RNA_TRAJECTORY_GEOMETRY_PASS")
print("=" * 80)
