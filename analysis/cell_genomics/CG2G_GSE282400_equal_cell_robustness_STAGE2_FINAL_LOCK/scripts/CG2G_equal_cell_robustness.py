from pathlib import Path
import hashlib
import json
import re

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import spearmanr


# ======================================================================
# PATHS
# ======================================================================

ROOT = Path("/mnt/EBV_Data_2TB/EBV_virtualcell")
FM = ROOT / "foundation_model_v2"
CE = ROOT / "cell_genomics_enhancement"

OUT = (
    CE
    / "CG2G_GSE282400_equal_cell_robustness_STAGE2_FINAL_LOCK"
)

TABLES = OUT / "tables"
META = OUT / "meta"

D4 = (
    CE
    / "CG2D_D4_GSE282400_harmonized_raw_matrices"
    / "CG2D_D4_GSE282400_locked21490_host_raw_counts.h5ad"
)

SC_CELL_NPY = (
    CE
    / "CG2E_B_GSE282400_frozen_scGPT"
    / "primary_seed1701"
    / "embeddings"
    / "atlas_scgpt_frozen_embeddings.npy"
)

SC_CELL_H5 = (
    CE
    / "CG2E_B_GSE282400_frozen_scGPT"
    / "primary_seed1701"
    / "embeddings"
    / "atlas_scgpt_frozen_embeddings_only.h5ad"
)

SC_EXT_MEAN = (
    CE
    / "CG2E_B_GSE282400_frozen_scGPT"
    / "primary_seed1701"
    / "embeddings"
    / "sample_mean_scgpt_frozen_embeddings.tsv.gz"
)

SC_SRC_MEAN = (
    FM
    / "step4_scgpt_frozen_embeddings_20260416_150841"
    / "embeddings"
    / "sample_mean_scgpt_frozen_embeddings.tsv.gz"
)

GF_PER_SAMPLE = (
    CE
    / "CG2E_C_GSE282400_Geneformer_PCA"
    / "geneformer"
    / "per_sample"
)

GF_EXT_MEAN = (
    CE
    / "CG2E_C_GSE282400_Geneformer_PCA"
    / "geneformer"
    / "embeddings"
    / "geneformer_frozen_sample_mean_embeddings.tsv.gz"
)

GF_SRC_MEAN = (
    FM
    / "step13_geneformer_frozen_sample_means_20260416_173653"
    / "embeddings"
    / "geneformer_frozen_sample_mean_embeddings.tsv.gz"
)

PCA_EXT = (
    CE
    / "CG2E_C_GSE282400_Geneformer_PCA"
    / "pca"
    / "GSE282400_source_projected_PCA_sample_scores.tsv"
)

PCA_SRC = (
    CE
    / "CG1D_PCA_baseline"
    / "CG1D_F_primary_PCA_sample_scores.tsv"
)

PCA_LOADINGS = (
    CE
    / "CG1D_PCA_baseline"
    / "CG1D_F_primary_PCA_gene_loadings.tsv.gz"
)

SOURCE_PSEUDOBULK = (
    CE
    / "CG1C_locked20_pseudobulk"
    / "CG1C_pseudobulk_log1pCPM_locked20.tsv.gz"
)

CG2F_SUMMARY = (
    CE
    / "CG2F_GSE189141_to_GSE282400_external_transfer"
    / "tables"
    / "CG2F_external_transfer_summary.tsv"
)

CG2F_BYDAY = (
    CE
    / "CG2F_GSE189141_to_GSE282400_external_transfer"
    / "tables"
    / "CG2F_external_transfer_by_day.tsv"
)

CG2F_STEP = (
    CE
    / "CG2F_GSE189141_to_GSE282400_external_transfer"
    / "tables"
    / "CG2F_WT_stepwise_transfer.tsv"
)

CG2E_B_PASS = (
    CE
    / "CG2E_B_GSE282400_frozen_scGPT"
    / "CG2E_B_PASS.txt"
)

CG2E_C_PASS = (
    CE
    / "CG2E_C_GSE282400_Geneformer_PCA"
    / "CG2E_C_PASS.txt"
)

CG2F_PASS = (
    CE
    / "CG2F_GSE189141_to_GSE282400_external_transfer"
    / "CG2F_PASS.txt"
)


for p in [
    D4,
    SC_CELL_NPY,
    SC_CELL_H5,
    SC_EXT_MEAN,
    SC_SRC_MEAN,
    GF_EXT_MEAN,
    GF_SRC_MEAN,
    PCA_EXT,
    PCA_SRC,
    PCA_LOADINGS,
    SOURCE_PSEUDOBULK,
    CG2F_SUMMARY,
    CG2F_BYDAY,
    CG2F_STEP,
    CG2E_B_PASS,
    CG2E_C_PASS,
    CG2F_PASS,
]:
    if not p.exists():
        raise FileNotFoundError(
            f"Required Stage-2 artifact missing: {p}"
        )


# ======================================================================
# HELPERS
# ======================================================================

def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as fh:
        for chunk in iter(
            lambda: fh.read(1024 * 1024),
            b""
        ):
            h.update(chunk)

    return h.hexdigest()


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


def axis_fraction(
    displacement,
    axis,
):

    denominator = float(
        np.dot(
            axis,
            axis
        )
    )

    if denominator <= 0:
        return np.nan

    return float(
        np.dot(
            displacement,
            axis
        )
        / denominator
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
    "day",
    "genotype",
    "gsm",
    "infection_state",
    "primary_role",
    "pseudobulk_library_size",
}


def embedding_columns(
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

    preferred = []

    for c in numeric:

        s = str(c).lower()

        if re.search(
            r"(^\d+$|^emb|embedding|scgpt|geneformer|^dim)",
            s,
        ):
            preferred.append(c)

    if len(preferred) == expected:
        return preferred

    raise RuntimeError(
        f"{label}: expected {expected} embedding dimensions, "
        f"identified {len(numeric)} numeric and "
        f"{len(preferred)} preferred columns."
    )


def source_day_vectors(
    df,
    dims,
):

    x = df.copy()

    if "sample_unit" not in x.columns:
        raise RuntimeError(
            "sample_unit absent from source representation"
        )

    parsed = (
        x["sample_unit"]
        .astype(str)
        .str.extract(
            r"(TX1241|TX1242)_(0|2|5|8)$"
        )
    )

    x["_donor"] = parsed[0]

    x["_day"] = pd.to_numeric(
        parsed[1],
        errors="coerce"
    )

    x = x.loc[
        x["_donor"].notna()
        & x["_day"].notna()
    ].copy()

    x["_day"] = (
        x["_day"]
        .astype(int)
    )

    if len(x) != 8:
        raise RuntimeError(
            f"Expected 8 GSE189141 donor-time samples; found {len(x)}"
        )

    out = {}

    for day in [
        0,
        2,
        5,
        8,
    ]:

        sub = x.loc[
            x["_day"] == day,
            dims,
        ]

        if len(sub) != 2:
            raise RuntimeError(
                f"Expected two GSE189141 donors at Day {day}"
            )

        out[day] = (
            sub.to_numpy(
                dtype=np.float64
            )
            .mean(
                axis=0
            )
        )

    return out


def calculate_metrics(
    source_day,
    centroids,
    baseline_id,
    wt_ids,
    lpko_ids,
):

    ext0 = centroids[
        baseline_id
    ]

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

    wt_cos = {}
    lpko_cos = {}

    wt_frac = {
        0: 0.0
    }

    lpko_frac = {
        0: 0.0
    }

    for day in [
        2,
        5,
        8,
    ]:

        wt_disp = (
            centroids[
                wt_ids[day]
            ]
            - ext0
        )

        lpko_disp = (
            centroids[
                lpko_ids[day]
            ]
            - ext0
        )

        wt_cos[day] = cosine(
            wt_disp,
            source_disp[day]
        )

        lpko_cos[day] = cosine(
            lpko_disp,
            source_disp[day]
        )

        wt_frac[day] = axis_fraction(
            wt_disp,
            source_axis,
        )

        lpko_frac[day] = axis_fraction(
            lpko_disp,
            source_axis,
        )


    time = np.array(
        [
            0,
            2,
            5,
            8,
        ],
        dtype=float
    )

    wt_progress = float(
        spearmanr(
            time,
            [
                wt_frac[0],
                wt_frac[2],
                wt_frac[5],
                wt_frac[8],
            ],
        ).statistic
    )


    nearest_correct = 0

    for day in [
        2,
        5,
        8,
    ]:

        wt_disp = (
            centroids[
                wt_ids[day]
            ]
            - ext0
        )

        sims = {
            source_day_value:
                cosine(
                    wt_disp,
                    source_disp[
                        source_day_value
                    ],
                )
            for source_day_value in [
                2,
                5,
                8,
            ]
        }

        predicted = max(
            sims,
            key=sims.get
        )

        nearest_correct += int(
            predicted == day
        )


    # Stepwise source-vs-external WT trajectory.
    step_02 = cosine(
        source_day[2]
        - source_day[0],

        centroids[
            wt_ids[2]
        ]
        - ext0,
    )

    step_25 = cosine(
        source_day[5]
        - source_day[2],

        centroids[
            wt_ids[5]
        ]
        - centroids[
            wt_ids[2]
        ],
    )

    step_58 = cosine(
        source_day[8]
        - source_day[5],

        centroids[
            wt_ids[8]
        ]
        - centroids[
            wt_ids[5]
        ],
    )


    deltas = {
        day:
            lpko_frac[day]
            - wt_frac[day]
        for day in [
            2,
            5,
            8,
        ]
    }


    return {
        "wt_day2_matched_cosine":
            wt_cos[2],

        "wt_day5_matched_cosine":
            wt_cos[5],

        "wt_day8_matched_cosine":
            wt_cos[8],

        "wt_mean_matched_day_cosine":
            float(
                np.mean(
                    list(
                        wt_cos.values()
                    )
                )
            ),

        "lpko_day2_matched_cosine":
            lpko_cos[2],

        "lpko_day5_matched_cosine":
            lpko_cos[5],

        "lpko_day8_matched_cosine":
            lpko_cos[8],

        "lpko_mean_matched_day_cosine":
            float(
                np.mean(
                    list(
                        lpko_cos.values()
                    )
                )
            ),

        "wt_day2_axis_fraction":
            wt_frac[2],

        "wt_day5_axis_fraction":
            wt_frac[5],

        "wt_day8_axis_fraction":
            wt_frac[8],

        "lpko_day2_axis_fraction":
            lpko_frac[2],

        "lpko_day5_axis_fraction":
            lpko_frac[5],

        "lpko_day8_axis_fraction":
            lpko_frac[8],

        "day2_lpko_minus_wt_axis_fraction":
            deltas[2],

        "day5_lpko_minus_wt_axis_fraction":
            deltas[5],

        "day8_lpko_minus_wt_axis_fraction":
            deltas[8],

        "mean_lpko_minus_wt_axis_fraction":
            float(
                np.mean(
                    [
                        deltas[2],
                        deltas[5],
                        deltas[8],
                    ]
                )
            ),

        "wt_axis_progression_spearman":
            wt_progress,

        "wt_nearest_time_accuracy":
            nearest_correct / 3.0,

        "wt_step_0_to_2_cosine":
            step_02,

        "wt_step_2_to_5_cosine":
            step_25,

        "wt_step_5_to_8_cosine":
            step_58,
    }


print("=" * 80)
print("CG2G — EQUAL-CELL ROBUSTNESS + STAGE-2 FINAL LOCK")
print("=" * 80)


# ======================================================================
# LOAD EXTERNAL CELL METADATA + scGPT CELLS
# ======================================================================

D = ad.read_h5ad(
    D4
)

S = ad.read_h5ad(
    SC_CELL_H5,
    backed="r"
)

SC = np.load(
    SC_CELL_NPY,
    mmap_mode="r"
)


if D.shape != (
    40097,
    21490
):
    raise RuntimeError(
        f"Unexpected D4 shape: {D.shape}"
    )

if SC.shape != (
    40097,
    512
):
    raise RuntimeError(
        f"Unexpected scGPT cell embedding shape: {SC.shape}"
    )

if S.n_obs != 40097:
    raise RuntimeError(
        f"Unexpected scGPT H5AD rows: {S.n_obs}"
    )


# Verify cell order.
same_order = np.array_equal(
    D.obs_names.astype(str).to_numpy(),
    S.obs_names.astype(str).to_numpy(),
)

if not same_order:

    if (
        "cell_id" in D.obs.columns
        and "cell_id" in S.obs.columns
    ):

        d_ids = (
            D.obs["cell_id"]
            .astype(str)
            .to_numpy()
        )

        s_ids = (
            S.obs["cell_id"]
            .astype(str)
            .to_numpy()
        )

        if (
            len(set(d_ids)) == len(d_ids)
            and len(set(s_ids)) == len(s_ids)
            and set(d_ids) == set(s_ids)
        ):

            lookup = {
                x: i
                for i, x in enumerate(
                    s_ids
                )
            }

            reorder = np.array(
                [
                    lookup[x]
                    for x in d_ids
                ],
                dtype=int
            )

            SC = np.asarray(
                SC[
                    reorder
                ]
            )

            print(
                "scGPT cell order recovered via cell_id"
            )

        else:

            raise RuntimeError(
                "D4/scGPT cell order differs and cannot be "
                "uniquely aligned."
            )

    else:

        raise RuntimeError(
            "D4/scGPT cell order mismatch."
        )


try:
    S.file.close()
except Exception:
    pass


if not sp.issparse(
    D.X
):
    raise RuntimeError(
        "D4 matrix must remain sparse raw counts"
    )

D.X = D.X.tocsr()


meta_cols = [
    "sample_unit",
    "day",
    "genotype",
]

for c in meta_cols:
    if c not in D.obs.columns:
        raise RuntimeError(
            f"External metadata missing: {c}"
        )


sample_meta = (
    D.obs[
        meta_cols
    ]
    .assign(
        sample_unit=lambda x:
            x["sample_unit"]
            .astype(str),

        genotype=lambda x:
            x["genotype"]
            .astype(str),

        day=lambda x:
            pd.to_numeric(
                x["day"]
            ).astype(int),
    )
    .drop_duplicates()
)


if len(sample_meta) != 7:
    raise RuntimeError(
        f"Expected 7 external sample metadata rows; found {len(sample_meta)}"
    )


baseline_id = (
    sample_meta.loc[
        sample_meta["day"] == 0,
        "sample_unit",
    ]
    .iloc[0]
)


wt_ids = {}

lpko_ids = {}

for day in [
    2,
    5,
    8,
]:

    wt_ids[day] = (
        sample_meta.loc[
            (
                sample_meta["day"] == day
            )
            & (
                sample_meta[
                    "genotype"
                ]
                .str.upper()
                == "WT"
            ),
            "sample_unit",
        ]
        .iloc[0]
    )

    lpko_ids[day] = (
        sample_meta.loc[
            (
                sample_meta["day"] == day
            )
            & (
                sample_meta[
                    "genotype"
                ]
                .str.upper()
                == "LPKO"
            ),
            "sample_unit",
        ]
        .iloc[0]
    )


sample_indices = {}

for sample in (
    sample_meta[
        "sample_unit"
    ]
    .astype(str)
):

    sample_indices[sample] = np.where(
        D.obs[
            "sample_unit"
        ]
        .astype(str)
        .to_numpy()
        == sample
    )[0]


print()
print("EXTERNAL SAMPLE COUNTS")

for sample in sorted(
    sample_indices
):
    print(
        sample,
        len(
            sample_indices[
                sample
            ]
        )
    )


# ======================================================================
# MATCHED GENOTYPE SAMPLE SIZES
# ======================================================================

target_n = {}

for day in [
    2,
    5,
    8,
]:

    target_n[day] = min(
        len(
            sample_indices[
                wt_ids[day]
            ]
        ),
        len(
            sample_indices[
                lpko_ids[day]
            ]
        ),
    )


print()
print("MATCHED EQUAL-CELL TARGETS")

for day in [
    2,
    5,
    8,
]:
    print(
        f"Day {day}:",
        target_n[day]
    )


if target_n != {
    2: 4186,
    5: 5287,
    8: 1763,
}:
    raise RuntimeError(
        f"Unexpected matched sample-size targets: {target_n}"
    )


# ======================================================================
# SOURCE REPRESENTATIONS
# ======================================================================

sc_src_df = pd.read_csv(
    SC_SRC_MEAN,
    sep="\t"
)

sc_ext_df = pd.read_csv(
    SC_EXT_MEAN,
    sep="\t"
)

gf_src_df = pd.read_csv(
    GF_SRC_MEAN,
    sep="\t"
)

gf_ext_df = pd.read_csv(
    GF_EXT_MEAN,
    sep="\t"
)

pca_src_df = pd.read_csv(
    PCA_SRC,
    sep="\t"
)

pca_ext_df = pd.read_csv(
    PCA_EXT,
    sep="\t"
)


sc_src_dims = embedding_columns(
    sc_src_df,
    512,
    "scGPT source",
)

sc_ext_dims = embedding_columns(
    sc_ext_df,
    512,
    "scGPT external",
)


if set(
    sc_src_dims
) != set(
    sc_ext_dims
):
    raise RuntimeError(
        "scGPT source/external dimension names differ."
    )


# Preserve source order.
sc_ext_df = sc_ext_df[
    [
        "sample_unit"
    ]
    + sc_src_dims
    + [
        c
        for c in sc_ext_df.columns
        if (
            c not in sc_src_dims
            and c != "sample_unit"
        )
    ]
]


gf_src_dims = embedding_columns(
    gf_src_df,
    1152,
    "Geneformer source",
)

gf_ext_dims = embedding_columns(
    gf_ext_df,
    1152,
    "Geneformer external",
)


# Geneformer dimensions should be the explicit 0..1151 coordinate set.
gf_expected_dims = [
    str(i)
    for i in range(
        1152
    )
]

if all(
    c in gf_src_df.columns
    for c in gf_expected_dims
):
    gf_src_dims = gf_expected_dims

if all(
    c in gf_ext_df.columns
    for c in gf_expected_dims
):
    gf_ext_dims = gf_expected_dims


if gf_src_dims != gf_ext_dims:
    raise RuntimeError(
        "Geneformer source/external coordinate order mismatch."
    )


pca_dims = sorted(
    [
        c
        for c in pca_src_df.columns
        if re.fullmatch(
            r"PC\d+",
            str(c)
        )
        and c in pca_ext_df.columns
    ],
    key=lambda x:
        int(
            str(x)[2:]
        )
)


if len(
    pca_dims
) != 19:
    raise RuntimeError(
        f"Expected 19 PCA dimensions; found {len(pca_dims)}"
    )


sc_source_day = source_day_vectors(
    sc_src_df,
    sc_src_dims,
)

gf_source_day = source_day_vectors(
    gf_src_df,
    gf_src_dims,
)

pca_source_day = source_day_vectors(
    pca_src_df,
    pca_dims,
)


# ======================================================================
# LOAD PER-CELL GENEFORMER EMBEDDINGS
# ======================================================================

gf_cells = {}

gf_files = sorted(
    GF_PER_SAMPLE.glob(
        "*/*.csv"
    )
)

if len(
    gf_files
) != 7:
    raise RuntimeError(
        f"Expected seven Geneformer cell CSVs; found {len(gf_files)}"
    )


print()
print("LOADING GENEFORMER PER-CELL EMBEDDINGS")


for path in gf_files:

    meta = pd.read_csv(
        path,
        usecols=[
            "sample_unit"
        ],
        nrows=1,
    )

    sample = str(
        meta[
            "sample_unit"
        ]
        .iloc[0]
    )

    arr = (
        pd.read_csv(
            path,
            usecols=
                gf_expected_dims,
            dtype=np.float32,
        )
        [
            gf_expected_dims
        ]
        .to_numpy(
            dtype=np.float32,
            copy=False,
        )
    )

    gf_cells[
        sample
    ] = arr

    print(
        sample,
        arr.shape
    )


if set(
    gf_cells
) != set(
    sample_indices
):
    raise RuntimeError(
        "Geneformer per-cell sample set does not match external sample set."
    )


for sample in gf_cells:

    if (
        gf_cells[
            sample
        ].shape[0]
        != len(
            sample_indices[
                sample
            ]
        )
    ):
        raise RuntimeError(
            f"Geneformer cell count mismatch: {sample}"
        )


print(
    "GENEFORMER_PER_CELL_LOAD_PASS"
)


# ======================================================================
# VALIDATE PER-CELL MEANS AGAINST LOCKED SAMPLE MEANS
# ======================================================================

def dataframe_centroids(
    df,
    dims,
):

    if (
        df[
            "sample_unit"
        ]
        .astype(str)
        .nunique()
        != 7
    ):
        raise RuntimeError(
            "Expected seven external sample means."
        )

    return {
        str(row["sample_unit"]):
            row[
                dims
            ]
            .to_numpy(
                dtype=np.float64
            )
        for _, row in df.iterrows()
    }


locked_sc_centroids = dataframe_centroids(
    sc_ext_df,
    sc_src_dims,
)

locked_gf_centroids = dataframe_centroids(
    gf_ext_df,
    gf_src_dims,
)

locked_pca_centroids = dataframe_centroids(
    pca_ext_df,
    pca_dims,
)


sc_full_centroids = {}

gf_full_centroids = {}


for sample in sample_indices:

    sc_full_centroids[
        sample
    ] = np.asarray(
        SC[
            sample_indices[
                sample
            ]
        ],
        dtype=np.float64,
    ).mean(
        axis=0
    )

    gf_full_centroids[
        sample
    ] = (
        gf_cells[
            sample
        ]
        .astype(
            np.float64
        )
        .mean(
            axis=0
        )
    )


sc_max_diff = max(
    np.max(
        np.abs(
            sc_full_centroids[s]
            - locked_sc_centroids[s]
        )
    )
    for s in sample_indices
)

gf_max_diff = max(
    np.max(
        np.abs(
            gf_full_centroids[s]
            - locked_gf_centroids[s]
        )
    )
    for s in sample_indices
)


print()
print(
    "scGPT per-cell mean vs locked sample mean max abs diff:",
    sc_max_diff
)

print(
    "Geneformer per-cell mean vs locked sample mean max abs diff:",
    gf_max_diff
)


if sc_max_diff > 1e-3:
    raise RuntimeError(
        "scGPT per-cell mean does not reproduce locked sample mean."
    )

if gf_max_diff > 1e-3:
    raise RuntimeError(
        "Geneformer per-cell mean does not reproduce locked sample mean."
    )


print(
    "PER_CELL_TO_LOCKED_SAMPLE_MEAN_VALIDATION_PASS"
)


# ======================================================================
# PCA SOURCE TRANSFORM
# ======================================================================

loadings_df = pd.read_csv(
    PCA_LOADINGS,
    sep="\t"
)

pc_cols = sorted(
    [
        c
        for c in loadings_df.columns
        if re.fullmatch(
            r"PC\d+",
            str(c)
        )
    ],
    key=lambda x:
        int(
            str(x)[2:]
        )
)

if pc_cols != pca_dims:
    raise RuntimeError(
        "PCA loading dimensions do not match external PCA score dimensions."
    )


gene_col_candidates = [
    c
    for c in loadings_df.columns
    if c not in pc_cols
]

if not gene_col_candidates:
    raise RuntimeError(
        "Unable to identify PCA loading gene column."
    )

gene_col = gene_col_candidates[
    0
]

pca_genes = (
    loadings_df[
        gene_col
    ]
    .astype(str)
    .to_numpy()
)

loadings = (
    loadings_df[
        pc_cols
    ]
    .to_numpy(
        dtype=np.float64
    )
)


external_gene_index = {
    g: i
    for i, g in enumerate(
        D.var_names.astype(str)
    )
}


missing_pca = [
    g
    for g in pca_genes
    if g not in external_gene_index
]


if missing_pca:
    raise RuntimeError(
        f"{len(missing_pca)} PCA source genes absent from D4."
    )


pca_index = np.array(
    [
        external_gene_index[g]
        for g in pca_genes
    ],
    dtype=int,
)


PB = pd.read_csv(
    SOURCE_PSEUDOBULK,
    sep="\t"
)


# Stage-1 pseudobulk orientation is:
# rows = genes
# columns = gene + 20 locked source samples.
if "gene" not in PB.columns:
    raise RuntimeError(
        "Stage-1 pseudobulk lacks required gene column."
    )


PB["gene"] = (
    PB["gene"]
    .astype(str)
)


if PB["gene"].duplicated().any():
    raise RuntimeError(
        "Duplicate gene symbols detected in Stage-1 pseudobulk."
    )


pb_by_gene = (
    PB
    .set_index(
        "gene"
    )
)


source_sample_columns = list(
    pb_by_gene.columns
)


if len(source_sample_columns) != 20:
    raise RuntimeError(
        "Expected 20 locked source pseudobulk samples; "
        f"found {len(source_sample_columns)}."
    )


missing_pb = [
    g
    for g in pca_genes
    if g not in pb_by_gene.index
]


if missing_pb:
    raise RuntimeError(
        f"{len(missing_pb)} PCA genes absent from source pseudobulk rows."
    )


# Preserve exact PCA-loading gene order.
#
# For each PCA numerical gene, compute the mean log1pCPM value
# across the 20 locked Stage-1 samples. This is the frozen PCA
# centering vector used before projection.
source_center = (
    pb_by_gene
    .loc[
        list(
            pca_genes
        ),
        source_sample_columns,
    ]
    .to_numpy(
        dtype=np.float64
    )
    .mean(
        axis=1
    )
)


if source_center.shape != (
    len(
        pca_genes
    ),
):
    raise RuntimeError(
        f"Unexpected PCA center shape: {source_center.shape}"
    )


if not np.isfinite(
    source_center
).all():
    raise RuntimeError(
        "Non-finite values in reconstructed Stage-1 PCA center."
    )


print()
print(
    "Stage-1 pseudobulk orientation:",
    PB.shape,
    "genes x (gene + 20 samples)"
)

print(
    "PCA numerical genes recovered:",
    len(
        pca_genes
    )
)

print(
    "Frozen PCA source center shape:",
    source_center.shape
)

print(
    "PCA_SOURCE_CENTER_ORIENTATION_PASS"
)


def project_pca_rows(
    rows,
):

    counts = np.asarray(
        D.X[
            rows
        ]
        .sum(
            axis=0
        )
    ).ravel().astype(
        np.float64
    )

    libsize = float(
        counts.sum()
    )

    if libsize <= 0:
        raise RuntimeError(
            "Zero library size during PCA resampling."
        )

    log1pcpm = np.log1p(
        counts
        / libsize
        * 1_000_000.0
    )

    x = log1pcpm[
        pca_index
    ]

    return (
        x
        - source_center
    ) @ loadings


# Validate full PCA recomputation against locked CG2E-C PCA.
pca_full_recomputed = {}

for sample in sample_indices:

    pca_full_recomputed[
        sample
    ] = project_pca_rows(
        sample_indices[
            sample
        ]
    )


pca_max_diff = max(
    np.max(
        np.abs(
            pca_full_recomputed[s]
            - locked_pca_centroids[s]
        )
    )
    for s in sample_indices
)


print()
print(
    "PCA full recomputation vs locked external PCA max abs diff:",
    pca_max_diff
)


if pca_max_diff > 1e-6:
    raise RuntimeError(
        "PCA reconstruction does not reproduce CG2E-C source projection."
    )


print(
    "PCA_SOURCE_TRANSFORM_REPRODUCTION_PASS"
)


# ======================================================================
# FULL CG2F REPRODUCTION BEFORE SENSITIVITY ANALYSIS
# ======================================================================

full_metrics = {
    "scGPT":
        calculate_metrics(
            sc_source_day,
            sc_full_centroids,
            baseline_id,
            wt_ids,
            lpko_ids,
        ),

    "Geneformer":
        calculate_metrics(
            gf_source_day,
            gf_full_centroids,
            baseline_id,
            wt_ids,
            lpko_ids,
        ),

    "PCA":
        calculate_metrics(
            pca_source_day,
            pca_full_recomputed,
            baseline_id,
            wt_ids,
            lpko_ids,
        ),
}


cg2f_summary = pd.read_csv(
    CG2F_SUMMARY,
    sep="\t"
).set_index(
    "representation"
)


compare_metrics = [
    "wt_mean_matched_day_cosine",
    "wt_axis_progression_spearman",
    "wt_nearest_time_accuracy",
    "lpko_mean_matched_day_cosine",
    "mean_lpko_minus_wt_axis_fraction",
    "day8_lpko_minus_wt_axis_fraction",
]


for representation in [
    "scGPT",
    "Geneformer",
    "PCA",
]:

    for metric in compare_metrics:

        observed = full_metrics[
            representation
        ][
            metric
        ]

        expected = float(
            cg2f_summary.loc[
                representation,
                metric
            ]
        )

        if not np.isclose(
            observed,
            expected,
            atol=1e-5,
            rtol=1e-5,
        ):

            raise RuntimeError(
                f"CG2F reproduction mismatch: "
                f"{representation} {metric}: "
                f"{observed} vs {expected}"
            )


print()
print(
    "FULL_CG2F_REPRODUCTION_PASS"
)


# ======================================================================
# MATCHED EQUAL-CELL ROBUSTNESS
# ======================================================================

N_ITER = 100
BASE_SEED = 1701

replicate_records = []


print()
print("=" * 80)
print(
    f"RUNNING {N_ITER} MATCHED EQUAL-CELL RESAMPLING ITERATIONS"
)
print("=" * 80)


for iteration in range(
    N_ITER
):

    # --------------------------------------------------------------
    # Generate matched cell selections.
    #
    # scGPT and PCA share exact selected D4/scGPT cell rows.
    # Geneformer is independently row-sampled within the same sample
    # and at the same target n because the exported Geneformer CSV row
    # index is not assumed to encode the original cell identifier.
    # --------------------------------------------------------------

    selected = {}

    for day in [
        2,
        5,
        8,
    ]:

        n = target_n[
            day
        ]

        for group_name, sample in [
            (
                "WT",
                wt_ids[day],
            ),
            (
                "LPKO",
                lpko_ids[day],
            ),
        ]:

            idx = sample_indices[
                sample
            ]

            if len(
                idx
            ) == n:

                selected[
                    sample
                ] = idx

            else:

                seed = (
                    BASE_SEED
                    + iteration * 100
                    + day * 10
                    + (
                        1
                        if group_name == "WT"
                        else 2
                    )
                )

                rng = np.random.default_rng(
                    seed
                )

                selected[
                    sample
                ] = rng.choice(
                    idx,
                    size=n,
                    replace=False,
                )


    # Day0 remains fixed.
    selected[
        baseline_id
    ] = sample_indices[
        baseline_id
    ]


    # --------------------------------------------------------------
    # scGPT
    # --------------------------------------------------------------

    sc_centroids = {}

    for sample in sample_indices:

        rows = selected[
            sample
        ]

        sc_centroids[
            sample
        ] = np.asarray(
            SC[
                rows
            ],
            dtype=np.float64,
        ).mean(
            axis=0
        )


    # --------------------------------------------------------------
    # Geneformer
    # --------------------------------------------------------------

    gf_centroids = {}

    for day in [
        2,
        5,
        8,
    ]:

        n = target_n[
            day
        ]

        for group_name, sample in [
            (
                "WT",
                wt_ids[day],
            ),
            (
                "LPKO",
                lpko_ids[day],
            ),
        ]:

            arr = gf_cells[
                sample
            ]

            if len(
                arr
            ) == n:

                gf_centroids[
                    sample
                ] = arr.astype(
                    np.float64
                ).mean(
                    axis=0
                )

            else:

                seed = (
                    BASE_SEED
                    + iteration * 100
                    + day * 10
                    + (
                        11
                        if group_name == "WT"
                        else 12
                    )
                )

                rng = np.random.default_rng(
                    seed
                )

                local = rng.choice(
                    len(
                        arr
                    ),
                    size=n,
                    replace=False,
                )

                gf_centroids[
                    sample
                ] = (
                    arr[
                        local
                    ]
                    .astype(
                        np.float64
                    )
                    .mean(
                        axis=0
                    )
                )


    gf_centroids[
        baseline_id
    ] = gf_full_centroids[
        baseline_id
    ]


    # --------------------------------------------------------------
    # PCA
    #
    # Reuse full locked score when the sample is already the smaller
    # member of its WT/LPKO pair. Recompute only the downsampled larger
    # sample from raw counts.
    # --------------------------------------------------------------

    pca_centroids = {
        baseline_id:
            pca_full_recomputed[
                baseline_id
            ]
    }


    for day in [
        2,
        5,
        8,
    ]:

        for sample in [
            wt_ids[day],
            lpko_ids[day],
        ]:

            if (
                len(
                    selected[
                        sample
                    ]
                )
                == len(
                    sample_indices[
                        sample
                    ]
                )
            ):

                pca_centroids[
                    sample
                ] = pca_full_recomputed[
                    sample
                ]

            else:

                pca_centroids[
                    sample
                ] = project_pca_rows(
                    selected[
                        sample
                    ]
                )


    current = {
        "scGPT":
            calculate_metrics(
                sc_source_day,
                sc_centroids,
                baseline_id,
                wt_ids,
                lpko_ids,
            ),

        "Geneformer":
            calculate_metrics(
                gf_source_day,
                gf_centroids,
                baseline_id,
                wt_ids,
                lpko_ids,
            ),

        "PCA":
            calculate_metrics(
                pca_source_day,
                pca_centroids,
                baseline_id,
                wt_ids,
                lpko_ids,
            ),
    }


    for representation, metrics in current.items():

        record = {
            "iteration":
                iteration + 1,

            "base_seed":
                BASE_SEED,

            "representation":
                representation,

            "day2_cells_per_genotype":
                target_n[2],

            "day5_cells_per_genotype":
                target_n[5],

            "day8_cells_per_genotype":
                target_n[8],
        }

        record.update(
            metrics
        )

        replicate_records.append(
            record
        )


    if (
        iteration + 1
    ) % 10 == 0:

        print(
            f"Completed {iteration + 1}/{N_ITER}"
        )


rep = pd.DataFrame(
    replicate_records
)


rep_path = (
    TABLES
    / "CG2G_equal_cell_100_replicates.tsv.gz"
)

rep.to_csv(
    rep_path,
    sep="\t",
    index=False,
    compression="gzip",
)


# ======================================================================
# ROBUSTNESS SUMMARIES
# ======================================================================

metric_columns = [
    c
    for c in rep.columns
    if c not in {
        "iteration",
        "base_seed",
        "representation",
        "day2_cells_per_genotype",
        "day5_cells_per_genotype",
        "day8_cells_per_genotype",
    }
]


summary_records = []


for representation in [
    "scGPT",
    "Geneformer",
    "PCA",
]:

    sub = rep.loc[
        rep[
            "representation"
        ]
        == representation
    ]

    for metric in metric_columns:

        values = (
            sub[
                metric
            ]
            .to_numpy(
                dtype=np.float64
            )
        )

        rec = {
            "representation":
                representation,

            "metric":
                metric,

            "full_CG2F_value":
                full_metrics[
                    representation
                ][
                    metric
                ],

            "equal_cell_mean":
                float(
                    np.mean(
                        values
                    )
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
                        0.025
                    )
                ),

            "equal_cell_q975":
                float(
                    np.quantile(
                        values,
                        0.975
                    )
                ),

            "equal_cell_min":
                float(
                    np.min(
                        values
                    )
                ),

            "equal_cell_max":
                float(
                    np.max(
                        values
                    )
                ),
        }


        if "lpko_minus_wt" in metric:

            rec[
                "fraction_negative"
            ] = float(
                np.mean(
                    values < 0
                )
            )

            rec[
                "fraction_positive"
            ] = float(
                np.mean(
                    values > 0
                )
            )

        else:

            rec[
                "fraction_negative"
            ] = np.nan

            rec[
                "fraction_positive"
            ] = np.nan


        summary_records.append(
            rec
        )


summary = pd.DataFrame(
    summary_records
)


summary_path = (
    TABLES
    / "CG2G_equal_cell_robustness_summary.tsv"
)

summary.to_csv(
    summary_path,
    sep="\t",
    index=False,
)


# Focused Day8 perturbation table.
day8 = (
    summary.loc[
        summary[
            "metric"
        ]
        == "day8_lpko_minus_wt_axis_fraction"
    ]
    .copy()
    .reset_index(
        drop=True
    )
)


day8_path = (
    TABLES
    / "CG2G_day8_LPKO_vs_WT_stability.tsv"
)

day8.to_csv(
    day8_path,
    sep="\t",
    index=False,
)


# Broad external WT transfer table.
wt_transfer = (
    summary.loc[
        summary[
            "metric"
        ]
        .isin(
            [
                "wt_mean_matched_day_cosine",
                "wt_axis_progression_spearman",
                "wt_nearest_time_accuracy",
                "wt_step_0_to_2_cosine",
                "wt_step_2_to_5_cosine",
                "wt_step_5_to_8_cosine",
            ]
        )
    ]
    .copy()
)


wt_transfer_path = (
    TABLES
    / "CG2G_WT_transfer_robustness.tsv"
)

wt_transfer.to_csv(
    wt_transfer_path,
    sep="\t",
    index=False,
)


# ======================================================================
# STAGE-2 FINAL SNAPSHOT
# ======================================================================

primary_rows = []

for representation in [
    "scGPT",
    "Geneformer",
    "PCA",
]:

    d8 = day8.loc[
        day8[
            "representation"
        ]
        == representation
    ].iloc[0]

    wt = summary.loc[
        (
            summary[
                "representation"
            ]
            == representation
        )
        & (
            summary[
                "metric"
            ]
            == "wt_mean_matched_day_cosine"
        )
    ].iloc[0]

    step58 = summary.loc[
        (
            summary[
                "representation"
            ]
            == representation
        )
        & (
            summary[
                "metric"
            ]
            == "wt_step_5_to_8_cosine"
        )
    ].iloc[0]


    primary_rows.append(
        {
            "representation":
                representation,

            "full_WT_mean_matched_day_cosine":
                wt[
                    "full_CG2F_value"
                ],

            "equal_cell_WT_mean_matched_day_cosine_median":
                wt[
                    "equal_cell_median"
                ],

            "equal_cell_WT_mean_matched_day_cosine_q025":
                wt[
                    "equal_cell_q025"
                ],

            "equal_cell_WT_mean_matched_day_cosine_q975":
                wt[
                    "equal_cell_q975"
                ],

            "full_WT_step_5_to_8_cosine":
                step58[
                    "full_CG2F_value"
                ],

            "equal_cell_WT_step_5_to_8_cosine_median":
                step58[
                    "equal_cell_median"
                ],

            "full_day8_LPKO_minus_WT_axis_fraction":
                d8[
                    "full_CG2F_value"
                ],

            "equal_cell_day8_LPKO_minus_WT_axis_fraction_median":
                d8[
                    "equal_cell_median"
                ],

            "equal_cell_day8_LPKO_minus_WT_axis_fraction_q025":
                d8[
                    "equal_cell_q025"
                ],

            "equal_cell_day8_LPKO_minus_WT_axis_fraction_q975":
                d8[
                    "equal_cell_q975"
                ],

            "day8_negative_direction_fraction":
                d8[
                    "fraction_negative"
                ],
        }
    )


snapshot = pd.DataFrame(
    primary_rows
)


snapshot_path = (
    TABLES
    / "CG2G_STAGE2_FINAL_SNAPSHOT.tsv"
)

snapshot.to_csv(
    snapshot_path,
    sep="\t",
    index=False,
)


# ======================================================================
# OBJECTIVE INTERPRETATION FLAGS
# ======================================================================

full_wt = {
    r:
        full_metrics[
            r
        ][
            "wt_mean_matched_day_cosine"
        ]
    for r in [
        "scGPT",
        "Geneformer",
        "PCA",
    ]
}


median_wt = {
    r:
        float(
            snapshot.loc[
                snapshot[
                    "representation"
                ]
                == r,
                "equal_cell_WT_mean_matched_day_cosine_median",
            ].iloc[0]
        )
    for r in [
        "scGPT",
        "Geneformer",
        "PCA",
    ]
}


day8_full_delta = {
    r:
        full_metrics[
            r
        ][
            "day8_lpko_minus_wt_axis_fraction"
        ]
    for r in [
        "scGPT",
        "Geneformer",
        "PCA",
    ]
}


day8_median_delta = {
    r:
        float(
            snapshot.loc[
                snapshot[
                    "representation"
                ]
                == r,
                "equal_cell_day8_LPKO_minus_WT_axis_fraction_median",
            ].iloc[0]
        )
    for r in [
        "scGPT",
        "Geneformer",
        "PCA",
    ]
}


negative_fraction = {
    r:
        float(
            snapshot.loc[
                snapshot[
                    "representation"
                ]
                == r,
                "day8_negative_direction_fraction",
            ].iloc[0]
        )
    for r in [
        "scGPT",
        "Geneformer",
        "PCA",
    ]
}


flags = {
    "PCA_has_highest_full_WT_transfer":
        (
            full_wt["PCA"]
            > full_wt["scGPT"]
            and full_wt["PCA"]
            > full_wt["Geneformer"]
        ),

    "PCA_has_highest_equal_cell_median_WT_transfer":
        (
            median_wt["PCA"]
            > median_wt["scGPT"]
            and median_wt["PCA"]
            > median_wt["Geneformer"]
        ),

    "scGPT_day8_delta_more_negative_than_PCA_full":
        (
            day8_full_delta["scGPT"]
            < day8_full_delta["PCA"]
        ),

    "Geneformer_day8_delta_more_negative_than_PCA_full":
        (
            day8_full_delta["Geneformer"]
            < day8_full_delta["PCA"]
        ),

    "scGPT_day8_delta_more_negative_than_PCA_equal_cell_median":
        (
            day8_median_delta["scGPT"]
            < day8_median_delta["PCA"]
        ),

    "Geneformer_day8_delta_more_negative_than_PCA_equal_cell_median":
        (
            day8_median_delta["Geneformer"]
            < day8_median_delta["PCA"]
        ),

    "scGPT_day8_negative_direction_stability":
        negative_fraction[
            "scGPT"
        ],

    "Geneformer_day8_negative_direction_stability":
        negative_fraction[
            "Geneformer"
        ],

    "PCA_day8_negative_direction_stability":
        negative_fraction[
            "PCA"
        ],
}


flags_path = (
    META
    / "CG2G_interpretation_flags.json"
)

with open(
    flags_path,
    "w"
) as fh:
    json.dump(
        flags,
        fh,
        indent=2
    )


# ======================================================================
# FINAL STAGE-2 LOCK MANIFEST
# ======================================================================

artifacts_to_hash = {
    "CG2E_B_scGPT_external_sample_means":
        SC_EXT_MEAN,

    "CG2E_C_Geneformer_external_sample_means":
        GF_EXT_MEAN,

    "CG2E_C_PCA_external_scores":
        PCA_EXT,

    "CG2F_primary_summary":
        CG2F_SUMMARY,

    "CG2F_by_day":
        CG2F_BYDAY,

    "CG2F_stepwise":
        CG2F_STEP,

    "CG2G_replicates":
        rep_path,

    "CG2G_robustness_summary":
        summary_path,

    "CG2G_day8_stability":
        day8_path,

    "CG2G_stage2_snapshot":
        snapshot_path,
}


hashes = {
    name:
        {
            "path":
                str(path),

            "sha256":
                sha256(
                    path
                ),
        }
    for name, path in artifacts_to_hash.items()
}


final_lock = {
    "status":
        "PASS",

    "stage":
        "Stage 2 — GSE282400 independent external validation",

    "external_dataset":
        "GSE282400",

    "source_dataset":
        "GSE189141",

    "representations":
        {
            "scGPT":
                512,

            "Geneformer":
                1152,

            "PCA":
                19,
        },

    "external_cells":
        40097,

    "external_sample_units":
        7,

    "primary_CG2F_complete":
        True,

    "matched_equal_cell_sensitivity_complete":
        True,

    "equal_cell_iterations":
        N_ITER,

    "equal_cell_base_seed":
        BASE_SEED,

    "matched_cells_per_genotype":
        {
            "day2":
                target_n[2],

            "day5":
                target_n[5],

            "day8":
                target_n[8],
        },

    "day0_baseline":
        "Shared Day0 retained at full cell count",

    "statistical_interpretation":
        (
            "Equal-cell quantiles are sampling-sensitivity intervals, "
            "not biological-replicate confidence intervals."
        ),

    "biological_replicate_significance_claim":
        False,

    "target_fitting":
        False,

    "target_tuning":
        False,

    "cross_representation_euclidean_comparison":
        False,

    "interpretation_flags":
        flags,

    "artifact_hashes":
        hashes,
}


lock_json = (
    META
    / "CG2G_STAGE2_FINAL_LOCK.json"
)

with open(
    lock_json,
    "w"
) as fh:
    json.dump(
        final_lock,
        fh,
        indent=2
    )


# Human-readable manifest.
lock_txt = (
    OUT
    / "CG2G_STAGE2_FINAL_LOCK.txt"
)

with open(
    lock_txt,
    "w"
) as fh:

    fh.write(
        "CG2G_STAGE2_FINAL_LOCK_PASS\n"
    )

    fh.write(
        "Stage 2: GSE282400 independent external validation\n"
    )

    fh.write(
        f"External cells: {D.n_obs}\n"
    )

    fh.write(
        "External samples: 7\n"
    )

    fh.write(
        "Representations: scGPT=512, Geneformer=1152, PCA=19\n"
    )

    fh.write(
        f"Equal-cell iterations: {N_ITER}\n"
    )

    fh.write(
        f"Day2 matched n: {target_n[2]}\n"
    )

    fh.write(
        f"Day5 matched n: {target_n[5]}\n"
    )

    fh.write(
        f"Day8 matched n: {target_n[8]}\n"
    )

    fh.write(
        "No target fitting or tuning.\n"
    )

    fh.write(
        "No biological-replicate significance inference.\n"
    )


# ======================================================================
# PRINT PRIMARY RESULTS
# ======================================================================

print()
print("=" * 80)
print("CG2G DAY-8 LPKO VS WT STABILITY")
print("=" * 80)

print(
    day8[
        [
            "representation",
            "full_CG2F_value",
            "equal_cell_median",
            "equal_cell_q025",
            "equal_cell_q975",
            "fraction_negative",
        ]
    ].to_string(
        index=False
    )
)


print()
print("=" * 80)
print("CG2G STAGE-2 FINAL SNAPSHOT")
print("=" * 80)

print(
    snapshot.to_string(
        index=False
    )
)


print()
print("=" * 80)
print("CG2G OBJECTIVE INTERPRETATION FLAGS")
print("=" * 80)

for key, value in flags.items():
    print(
        f"{key}: {value}"
    )


print()
print("=" * 80)
print("CG2G_EQUAL_CELL_ROBUSTNESS_PASS")
print("CG2G_STAGE2_FINAL_LOCK_PASS")
print("STAGE2_GSE282400_EXTERNAL_VALIDATION_COMPLETE")
print("=" * 80)
