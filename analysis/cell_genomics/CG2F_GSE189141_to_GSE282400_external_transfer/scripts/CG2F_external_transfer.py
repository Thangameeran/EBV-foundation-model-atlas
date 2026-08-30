from pathlib import Path
import hashlib
import json
import math
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


ROOT = Path("/mnt/EBV_Data_2TB/EBV_virtualcell")
FM = ROOT / "foundation_model_v2"
CE = ROOT / "cell_genomics_enhancement"

OUT = (
    CE
    / "CG2F_GSE189141_to_GSE282400_external_transfer"
)


# ======================================================================
# INPUTS
# ======================================================================

SCGPT_EXT = (
    CE
    / "CG2E_B_GSE282400_frozen_scGPT"
    / "primary_seed1701"
    / "embeddings"
    / "sample_mean_scgpt_frozen_embeddings.tsv.gz"
)

GF_SRC = (
    FM
    / "step13_geneformer_frozen_sample_means_20260416_173653"
    / "embeddings"
    / "geneformer_frozen_sample_mean_embeddings.tsv.gz"
)

GF_EXT = (
    CE
    / "CG2E_C_GSE282400_Geneformer_PCA"
    / "geneformer"
    / "embeddings"
    / "geneformer_frozen_sample_mean_embeddings.tsv.gz"
)

PCA_SRC = (
    CE
    / "CG1D_PCA_baseline"
    / "CG1D_F_primary_PCA_sample_scores.tsv"
)

PCA_EXT = (
    CE
    / "CG2E_C_GSE282400_Geneformer_PCA"
    / "pca"
    / "GSE282400_source_projected_PCA_sample_scores.tsv"
)


# Historical frozen-scGPT source file.
preferred_scgpt = (
    FM
    / "step4_scgpt_frozen_embeddings_20260416_150841"
    / "embeddings"
    / "sample_mean_scgpt_frozen_embeddings.tsv.gz"
)

if preferred_scgpt.exists():
    SCGPT_SRC = preferred_scgpt
else:
    candidates = sorted(
        (
            FM
            / "step4_scgpt_frozen_embeddings_20260416_150841"
        ).rglob(
            "sample_mean_scgpt_frozen_embeddings.tsv.gz"
        )
    )

    candidates = [
        p for p in candidates
        if "PRE_REPAIR" not in p.name
    ]

    if len(candidates) != 1:
        raise RuntimeError(
            "Unable to uniquely resolve historical frozen-scGPT "
            f"sample means. Candidates: {candidates}"
        )

    SCGPT_SRC = candidates[0]


for p in [
    SCGPT_SRC,
    SCGPT_EXT,
    GF_SRC,
    GF_EXT,
    PCA_SRC,
    PCA_EXT,
]:
    if not p.exists():
        raise FileNotFoundError(
            f"Required CG2F input missing: {p}"
        )


def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as fh:
        for chunk in iter(
            lambda: fh.read(1024 * 1024),
            b""
        ):
            h.update(chunk)

    return h.hexdigest()


def read_table(path):
    return pd.read_csv(
        path,
        sep="\t"
    )


print("=" * 80)
print("CG2F — SOURCE-DEFINED EXTERNAL TRAJECTORY VALIDATION")
print("=" * 80)

print()
print("INPUTS")
print("scGPT source:", SCGPT_SRC)
print("scGPT external:", SCGPT_EXT)
print("Geneformer source:", GF_SRC)
print("Geneformer external:", GF_EXT)
print("PCA source:", PCA_SRC)
print("PCA external:", PCA_EXT)


# ======================================================================
# EXTERNAL METADATA — use the already verified PCA table
# ======================================================================

ext_meta = read_table(
    PCA_EXT
)

required_meta = {
    "sample_unit",
    "day",
    "genotype",
}

if not required_meta.issubset(
    ext_meta.columns
):
    raise RuntimeError(
        "External PCA table lacks required metadata columns"
    )

ext_meta = (
    ext_meta[
        [
            "sample_unit",
            "day",
            "genotype",
        ]
    ]
    .copy()
)

ext_meta["sample_unit"] = (
    ext_meta["sample_unit"]
    .astype(str)
)

ext_meta["day"] = (
    pd.to_numeric(
        ext_meta["day"]
    )
    .astype(int)
)

ext_meta["genotype"] = (
    ext_meta["genotype"]
    .astype(str)
)


if len(ext_meta) != 7:
    raise RuntimeError(
        f"Expected seven GSE282400 samples; found {len(ext_meta)}"
    )

if ext_meta["sample_unit"].nunique() != 7:
    raise RuntimeError(
        "External sample_unit values are not unique"
    )


# ======================================================================
# HELPERS
# ======================================================================

KNOWN_META = {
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
    "n_rows_returned",
    "day",
    "genotype",
    "gsm",
    "infection_state",
    "primary_role",
    "pseudobulk_library_size",
}


def source_time_metadata(df):

    if "sample_unit" not in df.columns:
        raise RuntimeError(
            "sample_unit absent from source representation"
        )

    x = df.copy()

    x["sample_unit"] = (
        x["sample_unit"]
        .astype(str)
    )

    parsed = (
        x["sample_unit"]
        .str.extract(
            r"(TX1241|TX1242)_(0|2|5|8)$"
        )
    )

    x["cg2f_donor"] = parsed[0]
    x["cg2f_day"] = pd.to_numeric(
        parsed[1],
        errors="coerce"
    )

    x = x.loc[
        x["cg2f_donor"].notna()
        & x["cg2f_day"].notna()
    ].copy()

    x["cg2f_day"] = (
        x["cg2f_day"]
        .astype(int)
    )

    expected = {
        ("TX1241", 0),
        ("TX1241", 2),
        ("TX1241", 5),
        ("TX1241", 8),
        ("TX1242", 0),
        ("TX1242", 2),
        ("TX1242", 5),
        ("TX1242", 8),
    }

    observed = set(
        zip(
            x["cg2f_donor"],
            x["cg2f_day"],
        )
    )

    if observed != expected:
        raise RuntimeError(
            "GSE189141 source samples do not match the "
            f"expected eight donor-time units.\n"
            f"Observed: {sorted(observed)}"
        )

    return x


def embedding_dims(
    src,
    ext,
    expected,
    representation,
):

    common = [
        c
        for c in src.columns
        if c in ext.columns
    ]

    candidate = []

    for c in common:

        if str(c) in KNOWN_META:
            continue

        if not pd.api.types.is_numeric_dtype(
            src[c]
        ):
            continue

        if not pd.api.types.is_numeric_dtype(
            ext[c]
        ):
            continue

        candidate.append(c)


    if len(candidate) == expected:
        return candidate


    # If extra numeric metadata exists, prefer columns with
    # conventional embedding/dimension naming.
    pattern_candidate = []

    for c in candidate:

        s = str(c).lower()

        if (
            re.search(
                r"(^\d+$|emb|embedding|dim|scgpt|geneformer)",
                s,
            )
        ):
            pattern_candidate.append(c)


    if len(pattern_candidate) == expected:
        return pattern_candidate


    raise RuntimeError(
        f"{representation}: expected {expected} embedding "
        f"dimensions but identified {len(candidate)} common numeric "
        f"columns ({len(pattern_candidate)} pattern-matching)."
    )


def cosine(a, b):

    a = np.asarray(
        a,
        dtype=np.float64
    )

    b = np.asarray(
        b,
        dtype=np.float64
    )

    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)

    if na == 0 or nb == 0:
        return np.nan

    return float(
        np.dot(a, b)
        / (na * nb)
    )


def angle_degrees(c):

    if not np.isfinite(c):
        return np.nan

    c = np.clip(
        c,
        -1.0,
        1.0
    )

    return float(
        np.degrees(
            np.arccos(c)
        )
    )


def axis_fraction(
    displacement,
    source_axis,
):

    denominator = float(
        np.dot(
            source_axis,
            source_axis
        )
    )

    if denominator <= 0:
        return np.nan

    return float(
        np.dot(
            displacement,
            source_axis
        )
        / denominator
    )


# ======================================================================
# LOAD REPRESENTATIONS
# ======================================================================

sg_src = source_time_metadata(
    read_table(
        SCGPT_SRC
    )
)

def attach_external_metadata(df, representation):

    x = df.copy()

    if "sample_unit" not in x.columns:
        raise RuntimeError(
            f"{representation}: sample_unit missing from external table"
        )

    x["sample_unit"] = (
        x["sample_unit"]
        .astype(str)
    )

    # External representation tables may already contain metadata.
    # Remove duplicate copies so the canonical verified GSE282400
    # metadata can be attached without pandas _x/_y suffixes.
    duplicate_metadata = [
        c
        for c in [
            "day",
            "genotype",
        ]
        if c in x.columns
    ]

    if duplicate_metadata:
        print(
            f"{representation}: removing pre-existing metadata "
            f"before canonical merge: {duplicate_metadata}"
        )

        x = x.drop(
            columns=duplicate_metadata
        )

    x = x.merge(
        ext_meta,
        on="sample_unit",
        how="left",
        validate="one_to_one",
    )

    if x["day"].isna().any():
        raise RuntimeError(
            f"{representation}: missing day after canonical metadata merge"
        )

    if x["genotype"].isna().any():
        raise RuntimeError(
            f"{representation}: missing genotype after canonical metadata merge"
        )

    if len(x) != 7:
        raise RuntimeError(
            f"{representation}: expected 7 external rows after metadata merge; "
            f"found {len(x)}"
        )

    return x


sg_ext = attach_external_metadata(
    read_table(
        SCGPT_EXT
    ),
    "scGPT",
)

gf_src = source_time_metadata(
    read_table(
        GF_SRC
    )
)

gf_ext = attach_external_metadata(
    read_table(
        GF_EXT
    ),
    "Geneformer",
)

pca_src = source_time_metadata(
    read_table(
        PCA_SRC
    )
)

pca_ext = read_table(
    PCA_EXT
)


sg_dims = embedding_dims(
    sg_src,
    sg_ext,
    expected=512,
    representation="scGPT",
)

gf_dims = embedding_dims(
    gf_src,
    gf_ext,
    expected=1152,
    representation="Geneformer",
)

pca_dims = [
    c
    for c in pca_src.columns
    if re.fullmatch(
        r"PC\d+",
        str(c)
    )
    and c in pca_ext.columns
]

pca_dims = sorted(
    pca_dims,
    key=lambda x: int(
        str(x)[2:]
    )
)

if len(pca_dims) != 19:
    raise RuntimeError(
        f"PCA expected 19 PCs; found {len(pca_dims)}"
    )


print()
print("REPRESENTATION DIMENSIONS")
print("scGPT:", len(sg_dims))
print("Geneformer:", len(gf_dims))
print("PCA:", len(pca_dims))


# ======================================================================
# ANALYSIS
# ======================================================================

day_records = []
summary_records = []
nearest_records = []
step_records = []
donor_records = []


def analyse(
    name,
    src,
    ext,
    dims,
):

    print()
    print("=" * 80)
    print(name)
    print("=" * 80)

    # --------------------------------------------------------------
    # Source donor-specific vectors
    # --------------------------------------------------------------

    donor_vectors = {}

    for donor in [
        "TX1241",
        "TX1242",
    ]:

        sub = (
            src.loc[
                src["cg2f_donor"] == donor
            ]
            .set_index(
                "cg2f_day"
            )
        )

        donor_vectors[donor] = {
            day:
                sub.loc[
                    day,
                    dims,
                ].to_numpy(
                    dtype=np.float64
                )
            for day in [
                0,
                2,
                5,
                8,
            ]
        }


    # Donor concordance of source displacement.
    for day in [
        2,
        5,
        8,
    ]:

        d1 = (
            donor_vectors["TX1241"][day]
            - donor_vectors["TX1241"][0]
        )

        d2 = (
            donor_vectors["TX1242"][day]
            - donor_vectors["TX1242"][0]
        )

        c = cosine(
            d1,
            d2
        )

        donor_records.append(
            {
                "representation":
                    name,

                "day":
                    day,

                "source_cross_donor_cosine":
                    c,

                "source_cross_donor_angle_deg":
                    angle_degrees(c),
            }
        )


    # --------------------------------------------------------------
    # Source day centroids — two donors equally weighted
    # --------------------------------------------------------------

    source_day = {}

    for day in [
        0,
        2,
        5,
        8,
    ]:

        source_day[day] = np.mean(
            [
                donor_vectors["TX1241"][day],
                donor_vectors["TX1242"][day],
            ],
            axis=0,
        )


    source_disp = {
        day:
            source_day[day]
            - source_day[0]
        for day in [
            2,
            5,
            8,
        ]
    }


    source_axis = (
        source_day[8]
        - source_day[0]
    )


    if np.linalg.norm(source_axis) == 0:
        raise RuntimeError(
            f"{name}: zero GSE189141 Day0→Day8 axis"
        )


    # --------------------------------------------------------------
    # External GSE282400 vectors
    # --------------------------------------------------------------

    baseline_rows = ext.loc[
        ext["day"] == 0
    ]

    if len(baseline_rows) != 1:
        raise RuntimeError(
            f"{name}: expected exactly one external Day0 sample"
        )

    ext0 = (
        baseline_rows.iloc[0][dims]
        .to_numpy(
            dtype=np.float64
        )
    )


    wt = {}

    lpko = {}

    for day in [
        2,
        5,
        8,
    ]:

        wr = ext.loc[
            (ext["day"] == day)
            & (
                ext["genotype"]
                .astype(str)
                .str.upper()
                == "WT"
            )
        ]

        lr = ext.loc[
            (ext["day"] == day)
            & (
                ext["genotype"]
                .astype(str)
                .str.upper()
                == "LPKO"
            )
        ]

        if len(wr) != 1:
            raise RuntimeError(
                f"{name}: WT Day{day} count != 1"
            )

        if len(lr) != 1:
            raise RuntimeError(
                f"{name}: LPKO Day{day} count != 1"
            )

        wt[day] = (
            wr.iloc[0][dims]
            .to_numpy(
                dtype=np.float64
            )
        )

        lpko[day] = (
            lr.iloc[0][dims]
            .to_numpy(
                dtype=np.float64
            )
        )


    # --------------------------------------------------------------
    # Matched-day directional transfer
    # --------------------------------------------------------------

    wt_cosines = []
    lpko_cosines = []
    wt_projections = [0.0]
    lpko_projections = [0.0]

    for day in [
        2,
        5,
        8,
    ]:

        wt_d = (
            wt[day]
            - ext0
        )

        lpko_d = (
            lpko[day]
            - ext0
        )

        sc = source_disp[day]

        wt_c = cosine(
            wt_d,
            sc
        )

        lpko_c = cosine(
            lpko_d,
            sc
        )

        wt_p = axis_fraction(
            wt_d,
            source_axis,
        )

        lpko_p = axis_fraction(
            lpko_d,
            source_axis,
        )

        wt_l = np.linalg.norm(
            wt_d
        )

        lpko_l = np.linalg.norm(
            lpko_d
        )

        wt_cosines.append(
            wt_c
        )

        lpko_cosines.append(
            lpko_c
        )

        wt_projections.append(
            wt_p
        )

        lpko_projections.append(
            lpko_p
        )

        day_records.append(
            {
                "representation":
                    name,

                "day":
                    day,

                "wt_source_matched_cosine":
                    wt_c,

                "wt_source_matched_angle_deg":
                    angle_degrees(wt_c),

                "lpko_source_matched_cosine":
                    lpko_c,

                "lpko_source_matched_angle_deg":
                    angle_degrees(lpko_c),

                "wt_source_axis_fraction":
                    wt_p,

                "lpko_source_axis_fraction":
                    lpko_p,

                "lpko_minus_wt_axis_fraction":
                    lpko_p - wt_p,

                "wt_lpko_baseline_displacement_cosine":
                    cosine(
                        wt_d,
                        lpko_d
                    ),

                # Retained only as within-representation descriptive
                # values; they must NOT be compared across models.
                "wt_displacement_norm_within_rep":
                    float(wt_l),

                "lpko_displacement_norm_within_rep":
                    float(lpko_l),
            }
        )


    # --------------------------------------------------------------
    # Nearest source-time direction recognition for WT
    # --------------------------------------------------------------

    correct = 0

    for day in [
        2,
        5,
        8,
    ]:

        wt_d = (
            wt[day]
            - ext0
        )

        similarities = {
            sd:
                cosine(
                    wt_d,
                    source_disp[sd]
                )
            for sd in [
                2,
                5,
                8,
            ]
        }

        predicted = max(
            similarities,
            key=similarities.get,
        )

        is_correct = int(
            predicted == day
        )

        correct += is_correct

        nearest_records.append(
            {
                "representation":
                    name,

                "external_wt_day":
                    day,

                "predicted_source_day":
                    predicted,

                "correct":
                    is_correct,

                "cosine_to_source_day2":
                    similarities[2],

                "cosine_to_source_day5":
                    similarities[5],

                "cosine_to_source_day8":
                    similarities[8],
            }
        )


    # --------------------------------------------------------------
    # Stepwise trajectory-shape transfer
    # --------------------------------------------------------------

    source_prev = source_day[0]
    external_prev = ext0

    for day in [
        2,
        5,
        8,
    ]:

        s_step = (
            source_day[day]
            - source_prev
        )

        e_step = (
            wt[day]
            - external_prev
        )

        c = cosine(
            s_step,
            e_step,
        )

        step_records.append(
            {
                "representation":
                    name,

                "step":
                    (
                        "0_to_2"
                        if day == 2
                        else (
                            "2_to_5"
                            if day == 5
                            else "5_to_8"
                        )
                    ),

                "source_external_WT_step_cosine":
                    c,

                "source_external_WT_step_angle_deg":
                    angle_degrees(c),
            }
        )

        source_prev = source_day[day]
        external_prev = wt[day]


    # --------------------------------------------------------------
    # Monotonic progression on the SOURCE Day0→Day8 axis
    # --------------------------------------------------------------

    time = np.array(
        [
            0,
            2,
            5,
            8,
        ],
        dtype=float,
    )

    wt_rho = float(
        spearmanr(
            time,
            np.asarray(
                wt_projections
            ),
        ).statistic
    )

    lpko_rho = float(
        spearmanr(
            time,
            np.asarray(
                lpko_projections
            ),
        ).statistic
    )


    summary_records.append(
        {
            "representation":
                name,

            "dimensions":
                len(dims),

            "wt_mean_matched_day_cosine":
                float(
                    np.mean(
                        wt_cosines
                    )
                ),

            "wt_min_matched_day_cosine":
                float(
                    np.min(
                        wt_cosines
                    )
                ),

            "wt_day8_source_cosine":
                float(
                    wt_cosines[-1]
                ),

            "wt_axis_progression_spearman":
                wt_rho,

            "wt_nearest_time_correct":
                int(correct),

            "wt_nearest_time_total":
                3,

            "wt_nearest_time_accuracy":
                correct / 3.0,

            "lpko_mean_matched_day_cosine":
                float(
                    np.mean(
                        lpko_cosines
                    )
                ),

            "lpko_axis_progression_spearman":
                lpko_rho,

            "mean_lpko_minus_wt_axis_fraction":
                float(
                    np.mean(
                        np.asarray(
                            lpko_projections[1:]
                        )
                        - np.asarray(
                            wt_projections[1:]
                        )
                    )
                ),

            "day8_lpko_minus_wt_axis_fraction":
                float(
                    lpko_projections[-1]
                    - wt_projections[-1]
                ),
        }
    )


    print(
        "WT matched-day cosines:",
        [
            round(x, 6)
            for x in wt_cosines
        ]
    )

    print(
        "LPKO matched-day cosines:",
        [
            round(x, 6)
            for x in lpko_cosines
        ]
    )

    print(
        "WT source-axis fractions:",
        [
            round(x, 6)
            for x in wt_projections
        ]
    )

    print(
        "LPKO source-axis fractions:",
        [
            round(x, 6)
            for x in lpko_projections
        ]
    )

    print(
        "WT progression Spearman:",
        round(
            wt_rho,
            6
        )
    )

    print(
        "WT nearest-time:",
        f"{correct}/3"
    )


analyse(
    "scGPT",
    sg_src,
    sg_ext,
    sg_dims,
)

analyse(
    "Geneformer",
    gf_src,
    gf_ext,
    gf_dims,
)

analyse(
    "PCA",
    pca_src,
    pca_ext,
    pca_dims,
)


# ======================================================================
# OUTPUT TABLES
# ======================================================================

day_df = pd.DataFrame(
    day_records
)

summary_df = pd.DataFrame(
    summary_records
)

nearest_df = pd.DataFrame(
    nearest_records
)

step_df = pd.DataFrame(
    step_records
)

donor_df = pd.DataFrame(
    donor_records
)


day_path = (
    OUT
    / "tables"
    / "CG2F_external_transfer_by_day.tsv"
)

summary_path = (
    OUT
    / "tables"
    / "CG2F_external_transfer_summary.tsv"
)

nearest_path = (
    OUT
    / "tables"
    / "CG2F_WT_nearest_source_time.tsv"
)

step_path = (
    OUT
    / "tables"
    / "CG2F_WT_stepwise_transfer.tsv"
)

donor_path = (
    OUT
    / "tables"
    / "CG2F_source_cross_donor_concordance.tsv"
)


day_df.to_csv(
    day_path,
    sep="\t",
    index=False,
)

summary_df.to_csv(
    summary_path,
    sep="\t",
    index=False,
)

nearest_df.to_csv(
    nearest_path,
    sep="\t",
    index=False,
)

step_df.to_csv(
    step_path,
    sep="\t",
    index=False,
)

donor_df.to_csv(
    donor_path,
    sep="\t",
    index=False,
)


# ======================================================================
# FINAL VALIDATION
# ======================================================================

if len(summary_df) != 3:
    raise RuntimeError(
        "Expected three representation summaries"
    )

if set(summary_df["representation"]) != {
    "scGPT",
    "Geneformer",
    "PCA",
}:
    raise RuntimeError(
        "Representation summary mismatch"
    )

if len(day_df) != 9:
    raise RuntimeError(
        "Expected 9 representation×day transfer rows"
    )

if len(nearest_df) != 9:
    raise RuntimeError(
        "Expected 9 nearest-time rows"
    )

if len(step_df) != 9:
    raise RuntimeError(
        "Expected 9 stepwise rows"
    )

if len(donor_df) != 9:
    raise RuntimeError(
        "Expected 9 source-donor concordance rows"
    )


numeric_primary = [
    "wt_mean_matched_day_cosine",
    "wt_day8_source_cosine",
    "wt_axis_progression_spearman",
    "wt_nearest_time_accuracy",
]

if not np.isfinite(
    summary_df[
        numeric_primary
    ]
    .to_numpy(
        dtype=float
    )
).all():
    raise RuntimeError(
        "Non-finite primary CG2F result"
    )


final = {
    "status":
        "PASS",

    "analysis":
        (
            "Source-defined GSE189141 to independent "
            "GSE282400 external trajectory transfer"
        ),

    "source_dataset":
        "GSE189141",

    "external_dataset":
        "GSE282400",

    "representations":
        [
            "scGPT",
            "Geneformer",
            "PCA",
        ],

    "source_samples":
        8,

    "external_samples":
        7,

    "source_donors":
        2,

    "external_day0":
        1,

    "external_WT_timepoints":
        [
            2,
            5,
            8,
        ],

    "external_LPKO_timepoints":
        [
            2,
            5,
            8,
        ],

    "source_axis_definition":
        (
            "Equal-donor mean GSE189141 Day8 minus "
            "equal-donor mean GSE189141 Day0."
        ),

    "target_fitting":
        False,

    "target_tuning":
        False,

    "cell_level_inference":
        False,

    "cross_representation_euclidean_comparison":
        False,

    "primary_evidence":
        [
            "matched-day response-vector cosine",
            "source-axis progression",
            "nearest-time recognition",
            "WT versus LPKO source-axis deviation",
        ],

    "input_sha256":
        {
            "scGPT_source":
                sha256(
                    SCGPT_SRC
                ),

            "scGPT_external":
                sha256(
                    SCGPT_EXT
                ),

            "Geneformer_source":
                sha256(
                    GF_SRC
                ),

            "Geneformer_external":
                sha256(
                    GF_EXT
                ),

            "PCA_source":
                sha256(
                    PCA_SRC
                ),

            "PCA_external":
                sha256(
                    PCA_EXT
                ),
        },

    "outputs":
        {
            "by_day":
                str(day_path),

            "summary":
                str(summary_path),

            "nearest_time":
                str(nearest_path),

            "stepwise":
                str(step_path),

            "source_donor_concordance":
                str(donor_path),
        },
}


with open(
    OUT
    / "meta"
    / "CG2F_final_summary.json",
    "w",
) as fh:
    json.dump(
        final,
        fh,
        indent=2,
    )


print()
print("=" * 80)
print("CG2F PRIMARY SUMMARY")
print("=" * 80)

print(
    summary_df.to_string(
        index=False
    )
)

print()
print("=" * 80)
print("CG2F BY-DAY TRANSFER")
print("=" * 80)

print(
    day_df[
        [
            "representation",
            "day",
            "wt_source_matched_cosine",
            "wt_source_axis_fraction",
            "lpko_source_matched_cosine",
            "lpko_source_axis_fraction",
            "lpko_minus_wt_axis_fraction",
        ]
    ].to_string(
        index=False
    )
)

print()
print("=" * 80)
print("CG2F NEAREST-TIME RECOGNITION")
print("=" * 80)

print(
    nearest_df.to_string(
        index=False
    )
)

print()
print("=" * 80)
print("CG2F STEPWISE TRAJECTORY TRANSFER")
print("=" * 80)

print(
    step_df.to_string(
        index=False
    )
)

print()
print("=" * 80)
print("CG2F SOURCE DONOR CONCORDANCE")
print("=" * 80)

print(
    donor_df.to_string(
        index=False
    )
)

print()
print("=" * 80)
print("CG2F_EXTERNAL_TRANSFER_COMPUTE_PASS")
print("=" * 80)
