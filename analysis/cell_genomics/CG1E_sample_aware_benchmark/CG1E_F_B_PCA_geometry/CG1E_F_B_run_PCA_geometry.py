import json
import hashlib
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.decomposition import PCA


# ======================================================================
# Paths
# ======================================================================

ROOT = Path(
    "/media/user/新增磁碟區1/EBV_virtualcell"
)

CG1C = (
    ROOT
    / "cell_genomics_enhancement"
    / "CG1C_locked20_pseudobulk"
)

CG1D = (
    ROOT
    / "cell_genomics_enhancement"
    / "CG1D_PCA_baseline"
)

BASE = (
    ROOT
    / "cell_genomics_enhancement"
    / "CG1E_sample_aware_benchmark"
)

OUT = BASE / "CG1E_F_B_PCA_geometry"

CT = ROOT / "condition_time_benchmarking"


PB_FILE = (
    CG1C
    / "CG1C_pseudobulk_log1pCPM_locked20.tsv.gz"
)

GENE_FILE = (
    CG1D
    / "CG1D_E_FINAL_primary_scgpt_matched_host_genes.txt"
)

GLOBAL_PCA_FILE = (
    CG1D
    / "CG1D_F_primary_PCA_sample_scores.tsv"
)


# GSE189141
STEP2_META = (
    CT
    / "step2_gse189141_timecourse_ordering"
    / "step2_gse189141_sample_centroids.tsv"
)

SCGPT_STEP3 = (
    CT
    / "step3_gse189141_response_direction_consistency"
    / "step3_response_direction_cosine.tsv"
)

SCGPT_STEP7 = (
    CT
    / "step7_gse189141_cross_donor_timepoint_classification"
    / "step7_gse189141_cross_donor_accuracy_summary.tsv"
)


# GSE272763
STEP14_META = (
    CT
    / "step14_gse272763_response_vector_transfer"
    / "step14_sample_centroids.tsv"
)

SCGPT_STEP14 = (
    CT
    / "step14_gse272763_response_vector_transfer"
    / "step14_response_vector_transfer_summary.tsv"
)

STEP15_META = (
    CT
    / "step15_gse272763_heldout_response_state_classification"
    / "step15_sample_centroids.tsv"
)

SCGPT_STEP15 = (
    CT
    / "step15_gse272763_heldout_response_state_classification"
    / "step15_accuracy_summary.tsv"
)

STEP16_META = (
    CT
    / "step16_P3_only_heldout_state_classification"
    / "step16_sample_centroids.tsv"
)

SCGPT_STEP16 = (
    CT
    / "step16_P3_only_heldout_state_classification"
    / "step16_accuracy_summary.tsv"
)

SCGPT_STEP17 = (
    CT
    / "step17_P3_continuous_response_axis"
    / "step17_P3_response_axis_summary.tsv"
)


# ======================================================================
# Utilities
# ======================================================================

def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as fh:

        for block in iter(
            lambda: fh.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def cosine_similarity(a, b):

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    denom = (
        np.linalg.norm(a)
        *
        np.linalg.norm(b)
    )

    if denom == 0:
        return np.nan

    return float(
        np.dot(a, b) / denom
    )


def cosine_distance(a, b):

    return float(
        1.0
        -
        cosine_similarity(a, b)
    )


def euclidean(a, b):

    return float(
        np.linalg.norm(
            np.asarray(a, dtype=float)
            -
            np.asarray(b, dtype=float)
        )
    )


def full_rank_training_pca(
    X_train,
    X_test=None
):

    """
    Leakage-safe PCA:
      - remove genes constant in OUTER TRAINING data only
      - center genes only
      - no gene unit-variance scaling
      - retain all non-redundant training PCs
    """

    X_train = np.asarray(
        X_train,
        dtype=np.float64
    )

    nonconstant = (
        np.ptp(
            X_train,
            axis=0
        )
        > 0
    )

    Xtr = X_train[
        :,
        nonconstant
    ]

    if Xtr.shape[1] == 0:
        raise RuntimeError(
            "No nonconstant training genes."
        )

    n_components = min(
        Xtr.shape[0] - 1,
        Xtr.shape[1]
    )

    if n_components < 1:
        raise RuntimeError(
            "PCA requires at least one component."
        )

    pca = PCA(
        n_components=n_components,
        svd_solver="full"
    )

    train_scores = (
        pca.fit_transform(
            Xtr
        )
    )

    if X_test is None:

        test_scores = None

    else:

        X_test = np.asarray(
            X_test,
            dtype=np.float64
        )

        test_scores = pca.transform(
            X_test[
                :,
                nonconstant
            ]
        )

    return {
        "pca":
            pca,

        "train_scores":
            train_scores,

        "test_scores":
            test_scores,

        "nonconstant_mask":
            nonconstant,

        "n_nonconstant_genes":
            int(
                nonconstant.sum()
            ),

        "n_components":
            int(
                n_components
            )
    }


def state_classifier_LOO(
    metadata,
    expr,
    label_col,
    extra_cols=None
):

    """
    Fit PCA inside each leave-one-sample-out training fold.
    Then build training response-state centroids in PCA space.
    """

    if extra_cols is None:
        extra_cols = []

    meta = metadata.copy()

    sample_ids = (
        meta["sample_unit"]
        .astype(str)
        .tolist()
    )

    if len(set(sample_ids)) != len(sample_ids):
        raise RuntimeError(
            "Duplicate sample_unit in classifier metadata."
        )

    missing = [
        s for s in sample_ids
        if s not in expr.index
    ]

    if missing:
        raise RuntimeError(
            f"Classifier samples absent from expression: {missing}"
        )

    X = (
        expr.loc[
            sample_ids
        ]
        .to_numpy(dtype=np.float64)
    )

    rows = []

    for held_idx in range(
        len(sample_ids)
    ):

        train_idx = [
            i
            for i in range(len(sample_ids))
            if i != held_idx
        ]

        result = full_rank_training_pca(
            X[train_idx, :],
            X[[held_idx], :]
        )

        train_scores = (
            result["train_scores"]
        )

        test_score = (
            result["test_scores"][0]
        )

        train_meta = (
            meta.iloc[
                train_idx
            ]
            .reset_index(drop=True)
        )

        states = sorted(
            train_meta[
                label_col
            ]
            .astype(str)
            .unique()
            .tolist()
        )

        state_centroids = {}

        for state in states:

            mask = (
                train_meta[
                    label_col
                ]
                .astype(str)
                .eq(state)
                .to_numpy()
            )

            state_centroids[
                state
            ] = (
                train_scores[
                    mask,
                    :
                ]
                .mean(axis=0)
            )

        d_euc = {
            state:
                euclidean(
                    test_score,
                    vec
                )
            for state, vec
            in state_centroids.items()
        }

        d_cos = {
            state:
                cosine_distance(
                    test_score,
                    vec
                )
            for state, vec
            in state_centroids.items()
        }

        pred_euc = min(
            d_euc,
            key=d_euc.get
        )

        pred_cos = min(
            d_cos,
            key=d_cos.get
        )

        test_row = (
            meta.iloc[
                held_idx
            ]
        )

        actual = str(
            test_row[
                label_col
            ]
        )

        row = {
            "test_sample":
                sample_ids[
                    held_idx
                ],

            "actual_state":
                actual,

            "pred_state_euclidean":
                pred_euc,

            "pred_state_cosine":
                pred_cos,

            "correct_euclidean":
                bool(
                    pred_euc == actual
                ),

            "correct_cosine":
                bool(
                    pred_cos == actual
                ),

            "n_training_samples":
                len(train_idx),

            "n_nonconstant_training_genes":
                result[
                    "n_nonconstant_genes"
                ],

            "n_pcs":
                result[
                    "n_components"
                ],

            "pca_fit_training_only":
                True
        }

        for col in extra_cols:

            if col in test_row.index:
                row[col] = (
                    test_row[col]
                )

        rows.append(
            row
        )

    pred = pd.DataFrame(
        rows
    )

    summary = pd.DataFrame([
        {
            "metric":
                "euclidean",

            "n_test_samples":
                len(pred),

            "n_correct":
                int(
                    pred[
                        "correct_euclidean"
                    ].sum()
                ),

            "accuracy":
                float(
                    pred[
                        "correct_euclidean"
                    ].mean()
                )
        },
        {
            "metric":
                "cosine",

            "n_test_samples":
                len(pred),

            "n_correct":
                int(
                    pred[
                        "correct_cosine"
                    ].sum()
                ),

            "accuracy":
                float(
                    pred[
                        "correct_cosine"
                    ].mean()
                )
        }
    ])

    return pred, summary


# ======================================================================
# Load expression
# ======================================================================

print("=" * 78)
print("INPUT LOCK")
print("=" * 78)

pb = pd.read_csv(
    PB_FILE,
    sep="\t",
    index_col=0
)

pb.index = (
    pb.index
    .astype(str)
)

pb.columns = (
    pb.columns
    .astype(str)
)

with open(
    GENE_FILE
) as fh:

    genes = [
        x.strip()
        for x in fh
        if x.strip()
    ]

if len(genes) != 21490:
    raise RuntimeError(
        f"Expected 21490 genes; found {len(genes)}"
    )

missing_genes = [
    g for g in genes
    if g not in pb.index
]

if missing_genes:
    raise RuntimeError(
        f"{len(missing_genes)} locked genes missing."
    )

expr = (
    pb.loc[
        genes,
        :
    ]
    .T
    .copy()
)

if expr.shape != (
    20,
    21490
):
    raise RuntimeError(
        f"Unexpected expression shape: {expr.shape}"
    )

if not np.isfinite(
    expr.to_numpy(dtype=float)
).all():

    raise RuntimeError(
        "Non-finite expression values."
    )

print(
    "Expression samples x genes:",
    expr.shape
)


# ======================================================================
# Load locked global descriptive PCA
# ======================================================================

global_pca = pd.read_csv(
    GLOBAL_PCA_FILE,
    sep="\t"
)

if "sample_unit" not in global_pca.columns:

    raise RuntimeError(
        "CG1D-F PCA score table lacks sample_unit."
    )

pc_cols = [
    c for c in global_pca.columns
    if str(c).startswith("PC")
    and str(c)[2:].isdigit()
]

pc_cols = sorted(
    pc_cols,
    key=lambda x: int(
        str(x)[2:]
    )
)

if len(pc_cols) != 19:

    raise RuntimeError(
        f"Expected 19 locked global PCs; found {len(pc_cols)}"
    )

global_pca[
    "sample_unit"
] = (
    global_pca[
        "sample_unit"
    ]
    .astype(str)
)

global_pca = (
    global_pca
    .set_index(
        "sample_unit"
    )
)

if set(
    global_pca.index
) != set(
    expr.index
):

    raise RuntimeError(
        "Global PCA and expression sample universes differ."
    )

print(
    "Locked global PCA:",
    global_pca.shape,
    "| PCs:",
    len(pc_cols)
)


# ======================================================================
# CG1E-F-B1
# GSE189141 response-direction consistency
# Descriptive: use locked global 19-PC PCA.
# ======================================================================

print("\n" + "=" * 78)
print("B1 — GSE189141 RESPONSE-DIRECTION CONSISTENCY")
print("=" * 78)

m2 = pd.read_csv(
    STEP2_META,
    sep="\t"
)

m2[
    "sample_unit"
] = (
    m2[
        "sample_unit"
    ]
    .astype(str)
)

m2["dpi"] = pd.to_numeric(
    m2["dpi"],
    errors="raise"
).astype(int)

if len(m2) != 8:
    raise RuntimeError(
        f"Expected 8 GSE189141 samples; found {len(m2)}"
    )

if not set(
    m2["sample_unit"]
).issubset(
    global_pca.index
):

    raise RuntimeError(
        "GSE189141 sample IDs absent from global PCA."
    )

transitions = [
    (0, 2),
    (2, 5),
    (5, 8),
    (0, 8)
]

step3_rows = []

for t0, t1 in transitions:

    vecs = {}
    norms = {}

    for donor in [
        "TX1241",
        "TX1242"
    ]:

        s0 = (
            m2.loc[
                (m2["donor"] == donor)
                &
                (m2["dpi"] == t0),
                "sample_unit"
            ]
        )

        s1 = (
            m2.loc[
                (m2["donor"] == donor)
                &
                (m2["dpi"] == t1),
                "sample_unit"
            ]
        )

        if len(s0) != 1 or len(s1) != 1:
            raise RuntimeError(
                f"Bad donor/time mapping: {donor} {t0}->{t1}"
            )

        a = (
            global_pca.loc[
                s0.iloc[0],
                pc_cols
            ]
            .to_numpy(dtype=float)
        )

        b = (
            global_pca.loc[
                s1.iloc[0],
                pc_cols
            ]
            .to_numpy(dtype=float)
        )

        vec = b - a

        vecs[donor] = vec

        norms[donor] = float(
            np.linalg.norm(vec)
        )

    step3_rows.append({
        "comparison":
            f"{t0}_to_{t1}",

        "from_dpi":
            t0,

        "to_dpi":
            t1,

        "PCA_cosine_TX1241_vs_TX1242":
            cosine_similarity(
                vecs["TX1241"],
                vecs["TX1242"]
            ),

        "PCA_TX1241_vector_norm":
            norms["TX1241"],

        "PCA_TX1242_vector_norm":
            norms["TX1242"]
    })


pca_step3 = pd.DataFrame(
    step3_rows
)

sc_step3 = pd.read_csv(
    SCGPT_STEP3,
    sep="\t"
)

cmp_step3 = sc_step3.merge(
    pca_step3,
    on=[
        "comparison",
        "from_dpi",
        "to_dpi"
    ],
    validate="one_to_one"
)

print(
    cmp_step3[
        [
            "comparison",
            "cosine_similarity_TX1241_vs_TX1242",
            "PCA_cosine_TX1241_vs_TX1242"
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# ======================================================================
# CG1E-F-B2
# GSE189141 cross-donor nearest-timepoint recognition
# Leakage-safe: fit PCA on TRAIN donor only.
# ======================================================================

print("\n" + "=" * 78)
print("B2 — GSE189141 CROSS-DONOR TIMEPOINT RECOGNITION")
print("=" * 78)

step7_predictions = []
step7_fold_audit = []

for train_donor, test_donor in [
    ("TX1241", "TX1242"),
    ("TX1242", "TX1241")
]:

    train_meta = (
        m2.loc[
            m2["donor"]
            .eq(train_donor)
        ]
        .sort_values("dpi")
        .reset_index(drop=True)
    )

    test_meta = (
        m2.loc[
            m2["donor"]
            .eq(test_donor)
        ]
        .sort_values("dpi")
        .reset_index(drop=True)
    )

    train_ids = (
        train_meta[
            "sample_unit"
        ].tolist()
    )

    test_ids = (
        test_meta[
            "sample_unit"
        ].tolist()
    )

    result = full_rank_training_pca(
        expr.loc[
            train_ids
        ].to_numpy(dtype=float),

        expr.loc[
            test_ids
        ].to_numpy(dtype=float)
    )

    Xtr = result[
        "train_scores"
    ]

    Xte = result[
        "test_scores"
    ]

    for j, test_row in (
        test_meta.iterrows()
    ):

        actual_dpi = int(
            test_row["dpi"]
        )

        d_euc = []
        d_cos = []

        for i, train_row in (
            train_meta.iterrows()
        ):

            d_euc.append(
                euclidean(
                    Xte[j],
                    Xtr[i]
                )
            )

            d_cos.append(
                cosine_distance(
                    Xte[j],
                    Xtr[i]
                )
            )

        pred_euc = int(
            train_meta.iloc[
                int(
                    np.argmin(
                        d_euc
                    )
                )
            ]["dpi"]
        )

        pred_cos = int(
            train_meta.iloc[
                int(
                    np.argmin(
                        d_cos
                    )
                )
            ]["dpi"]
        )

        step7_predictions.append({
            "train_donor":
                train_donor,

            "test_donor":
                test_donor,

            "test_sample":
                test_row[
                    "sample_unit"
                ],

            "actual_dpi":
                actual_dpi,

            "pred_dpi_euclidean":
                pred_euc,

            "pred_dpi_cosine":
                pred_cos,

            "correct_euclidean":
                bool(
                    pred_euc
                    ==
                    actual_dpi
                ),

            "correct_cosine":
                bool(
                    pred_cos
                    ==
                    actual_dpi
                )
        })

    step7_fold_audit.append({
        "train_donor":
            train_donor,

        "test_donor":
            test_donor,

        "n_train":
            len(train_ids),

        "n_test":
            len(test_ids),

        "n_nonconstant_training_genes":
            result[
                "n_nonconstant_genes"
            ],

        "n_pcs":
            result[
                "n_components"
            ],

        "pca_fit_train_donor_only":
            True
    })


pca_step7_pred = pd.DataFrame(
    step7_predictions
)

pca_step7_audit = pd.DataFrame(
    step7_fold_audit
)

step7_summary_rows = []

for metric in [
    "euclidean",
    "cosine"
]:

    col = (
        f"correct_{metric}"
    )

    for train_donor, test_donor in [
        ("TX1241", "TX1242"),
        ("TX1242", "TX1241")
    ]:

        s = pca_step7_pred.loc[
            (
                pca_step7_pred[
                    "train_donor"
                ]
                ==
                train_donor
            )
            &
            (
                pca_step7_pred[
                    "test_donor"
                ]
                ==
                test_donor
            )
        ]

        step7_summary_rows.append({
            "metric":
                metric,

            "train_donor":
                train_donor,

            "test_donor":
                test_donor,

            "n_test_samples":
                len(s),

            "n_correct":
                int(
                    s[col].sum()
                ),

            "accuracy":
                float(
                    s[col].mean()
                )
        })

    step7_summary_rows.append({
        "metric":
            metric,

        "train_donor":
            "overall",

        "test_donor":
            "overall",

        "n_test_samples":
            len(
                pca_step7_pred
            ),

        "n_correct":
            int(
                pca_step7_pred[
                    col
                ].sum()
            ),

        "accuracy":
            float(
                pca_step7_pred[
                    col
                ].mean()
            )
    })


pca_step7 = pd.DataFrame(
    step7_summary_rows
)

sc_step7 = pd.read_csv(
    SCGPT_STEP7,
    sep="\t"
)

cmp_step7 = sc_step7.merge(
    pca_step7,
    on=[
        "metric",
        "train_donor",
        "test_donor"
    ],
    suffixes=(
        "_scGPT",
        "_PCA"
    ),
    validate="one_to_one"
)

print(
    cmp_step7[
        [
            "metric",
            "train_donor",
            "test_donor",
            "accuracy_scGPT",
            "accuracy_PCA"
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# ======================================================================
# CG1E-F-B3
# GSE272763 response-vector transfer
# Descriptive: locked global PCA.
# ======================================================================

print("\n" + "=" * 78)
print("B3 — GSE272763 RESPONSE-VECTOR TRANSFER")
print("=" * 78)

m14 = pd.read_csv(
    STEP14_META,
    sep="\t"
)

m14[
    "sample_unit"
] = (
    m14[
        "sample_unit"
    ]
    .astype(str)
)

if len(m14) != 10:
    raise RuntimeError(
        f"Expected 10 GSE272763 samples; found {len(m14)}"
    )

if not set(
    m14["sample_unit"]
).issubset(
    global_pca.index
):

    missing = sorted(
        set(
            m14["sample_unit"]
        )
        -
        set(
            global_pca.index
        )
    )

    raise RuntimeError(
        f"GSE272763 samples absent from PCA: {missing}"
    )


def one_sample(
    df,
    **criteria
):

    mask = np.ones(
        len(df),
        dtype=bool
    )

    for col, value in (
        criteria.items()
    ):

        mask &= (
            df[col]
            .astype(str)
            .eq(str(value))
            .to_numpy()
        )

    z = df.loc[
        mask,
        "sample_unit"
    ]

    if len(z) != 1:

        raise RuntimeError(
            f"Expected one sample for {criteria}; found {len(z)}"
        )

    return z.iloc[0]


p3_ut = one_sample(
    m14,
    model="P3",
    group_clean="UT"
)

p3_ht48 = one_sample(
    m14,
    model="P3",
    group_clean="HT",
    time_clean="48 h"
)

p3_ht72 = one_sample(
    m14,
    model="P3",
    group_clean="HT",
    time_clean="72 h"
)

p3_meoh24 = one_sample(
    m14,
    model="P3",
    group_clean="MeOH",
    time_clean="24 h"
)

b958_ut = one_sample(
    m14,
    model="B958",
    group_clean="UT"
)

b958_ht24 = one_sample(
    m14,
    model="B958",
    group_clean="HT",
    time_clean="24 h"
)

akata_ut = one_sample(
    m14,
    model="Akata",
    group_clean="UT"
)

akata_ig24 = one_sample(
    m14,
    model="Akata",
    group_clean="Ig",
    time_clean="24 h"
)


def gvec(
    sample
):

    return (
        global_pca.loc[
            sample,
            pc_cols
        ]
        .to_numpy(dtype=float)
    )


v_p3_ht48 = (
    gvec(p3_ht48)
    -
    gvec(p3_ut)
)

v_p3_ht72 = (
    gvec(p3_ht72)
    -
    gvec(p3_ut)
)

v_p3_late = (
    v_p3_ht48
    +
    v_p3_ht72
) / 2.0

v_p3_meoh = (
    gvec(p3_meoh24)
    -
    gvec(p3_ut)
)

v_b958 = (
    gvec(b958_ht24)
    -
    gvec(b958_ut)
)

v_akata = (
    gvec(akata_ig24)
    -
    gvec(akata_ut)
)


step14_rows = [
    (
        "P3_late_mean vs B958_HT24",
        v_p3_late,
        v_b958
    ),
    (
        "P3_late_mean vs Akata_Ig24",
        v_p3_late,
        v_akata
    ),
    (
        "P3_late_mean vs P3_MeOH24",
        v_p3_late,
        v_p3_meoh
    ),
    (
        "P3_HT48 vs P3_HT72",
        v_p3_ht48,
        v_p3_ht72
    ),
    (
        "B958_HT24 vs Akata_Ig24",
        v_b958,
        v_akata
    )
]


pca_step14 = pd.DataFrame([
    {
        "comparison":
            name,

        "PCA_cosine_similarity":
            cosine_similarity(
                a,
                b
            ),

        "PCA_reference_norm":
            float(
                np.linalg.norm(a)
            ),

        "PCA_query_norm":
            float(
                np.linalg.norm(b)
            )
    }
    for name, a, b
    in step14_rows
])


sc_step14 = pd.read_csv(
    SCGPT_STEP14,
    sep="\t"
)

cmp_step14 = sc_step14.merge(
    pca_step14,
    on="comparison",
    validate="one_to_one"
)

print(
    cmp_step14[
        [
            "comparison",
            "cosine_similarity",
            "PCA_cosine_similarity"
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# ======================================================================
# CG1E-F-B4
# Mixed-context held-out response-state classification
# PCA fit separately inside every LOO training fold.
# ======================================================================

print("\n" + "=" * 78)
print("B4 — MIXED-CONTEXT HELD-OUT RESPONSE-STATE CLASSIFICATION")
print("=" * 78)

m15 = pd.read_csv(
    STEP15_META,
    sep="\t"
)

m15[
    "sample_unit"
] = (
    m15[
        "sample_unit"
    ]
    .astype(str)
)

if len(m15) != 10:
    raise RuntimeError(
        f"Expected 10 mixed-context samples; found {len(m15)}"
    )

pca_step15_pred, pca_step15 = (
    state_classifier_LOO(
        metadata=m15,
        expr=expr,
        label_col="response_state",
        extra_cols=[
            "sample_label",
            "model"
        ]
    )
)

sc_step15 = pd.read_csv(
    SCGPT_STEP15,
    sep="\t"
)

cmp_step15 = sc_step15.merge(
    pca_step15,
    on="metric",
    suffixes=(
        "_scGPT",
        "_PCA"
    ),
    validate="one_to_one"
)

print(
    cmp_step15[
        [
            "metric",
            "accuracy_scGPT",
            "accuracy_PCA"
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# ======================================================================
# CG1E-F-B5
# P3-only held-out response-state classification
# PCA fit separately inside every LOO training fold.
# ======================================================================

print("\n" + "=" * 78)
print("B5 — P3-ONLY HELD-OUT RESPONSE-STATE CLASSIFICATION")
print("=" * 78)

m16 = pd.read_csv(
    STEP16_META,
    sep="\t"
)

m16[
    "sample_unit"
] = (
    m16[
        "sample_unit"
    ]
    .astype(str)
)

if len(m16) != 6:
    raise RuntimeError(
        f"Expected 6 P3 samples; found {len(m16)}"
    )

pca_step16_pred, pca_step16 = (
    state_classifier_LOO(
        metadata=m16,
        expr=expr,
        label_col="response_state",
        extra_cols=[
            "sample_label"
        ]
    )
)

sc_step16 = pd.read_csv(
    SCGPT_STEP16,
    sep="\t"
)

cmp_step16 = sc_step16.merge(
    pca_step16,
    on="metric",
    suffixes=(
        "_scGPT",
        "_PCA"
    ),
    validate="one_to_one"
)

print(
    cmp_step16[
        [
            "metric",
            "accuracy_scGPT",
            "accuracy_PCA"
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# ======================================================================
# CG1E-F-B6
# P3 continuous response axis
# Descriptive: locked global PCA.
# Exact original axis mathematics.
# ======================================================================

print("\n" + "=" * 78)
print("B6 — P3 CONTINUOUS RESPONSE AXIS")
print("=" * 78)

if not set(
    m16["sample_unit"]
).issubset(
    global_pca.index
):

    raise RuntimeError(
        "P3 sample absent from global PCA."
    )


label_to_sample = dict(
    zip(
        m16[
            "sample_label"
        ].astype(str),

        m16[
            "sample_unit"
        ].astype(str)
    )
)


required_labels = [
    "GSM8410352_P3_UT",
    "GSM8410356_P3_MeOH_24h",
    "GSM8410353_P3_HT_24h",
    "GSM8410357_P3_HT_24h_rep2",
    "GSM8410354_P3_HT_48h",
    "GSM8410355_P3_HT_72h"
]

missing_labels = [
    x for x in required_labels
    if x not in label_to_sample
]

if missing_labels:

    raise RuntimeError(
        f"Missing P3 labels: {missing_labels}"
    )


ut_vec = gvec(
    label_to_sample[
        "GSM8410352_P3_UT"
    ]
)

ht48_vec = gvec(
    label_to_sample[
        "GSM8410354_P3_HT_48h"
    ]
)

ht72_vec = gvec(
    label_to_sample[
        "GSM8410355_P3_HT_72h"
    ]
)

late_vec = (
    ht48_vec
    +
    ht72_vec
) / 2.0

axis_vec = (
    late_vec
    -
    ut_vec
)

axis_norm_sq = float(
    np.dot(
        axis_vec,
        axis_vec
    )
)

if axis_norm_sq == 0:

    raise RuntimeError(
        "PCA P3 axis has zero norm."
    )


axis_rows = []

for _, row in (
    m16.iterrows()
):

    sample = str(
        row[
            "sample_unit"
        ]
    )

    x = gvec(
        sample
    )

    score = float(
        np.dot(
            x - ut_vec,
            axis_vec
        )
        /
        axis_norm_sq
    )

    fitted = (
        ut_vec
        +
        score
        *
        axis_vec
    )

    offaxis = float(
        np.linalg.norm(
            x
            -
            fitted
        )
    )

    axis_rows.append({
        "sample_unit":
            sample,

        "sample_label":
            str(
                row[
                    "sample_label"
                ]
            ),

        "response_state":
            str(
                row[
                    "response_state"
                ]
            ),

        "PCA_response_axis_score":
            score,

        "PCA_orthogonal_distance":
            offaxis
    })


pca_step17 = pd.DataFrame(
    axis_rows
)

sc_step17 = pd.read_csv(
    SCGPT_STEP17,
    sep="\t"
)

cmp_step17 = sc_step17.merge(
    pca_step17,
    on=[
        "sample_label",
        "response_state"
    ],
    validate="one_to_one"
)

print(
    cmp_step17[
        [
            "sample_label",
            "response_axis_score",
            "PCA_response_axis_score",
            "orthogonal_distance",
            "PCA_orthogonal_distance"
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# ======================================================================
# Compact biological comparison table
# ======================================================================

comparison_rows = []


# Step 3
for _, r in cmp_step3.iterrows():

    comparison_rows.append({
        "analysis":
            "GSE189141_response_direction",

        "comparison":
            r["comparison"],

        "metric":
            "cosine_similarity",

        "Frozen_scGPT":
            float(
                r[
                    "cosine_similarity_TX1241_vs_TX1242"
                ]
            ),

        "Pseudobulk_PCA":
            float(
                r[
                    "PCA_cosine_TX1241_vs_TX1242"
                ]
            )
    })


# Step 7 overall
for _, r in cmp_step7.loc[
    cmp_step7[
        "train_donor"
    ].eq("overall")
].iterrows():

    comparison_rows.append({
        "analysis":
            "GSE189141_cross_donor_recognition",

        "comparison":
            "overall",

        "metric":
            str(
                r[
                    "metric"
                ]
            )
            +
            "_accuracy",

        "Frozen_scGPT":
            float(
                r[
                    "accuracy_scGPT"
                ]
            ),

        "Pseudobulk_PCA":
            float(
                r[
                    "accuracy_PCA"
                ]
            )
    })


# Step 14
for _, r in cmp_step14.iterrows():

    comparison_rows.append({
        "analysis":
            "GSE272763_response_vector_transfer",

        "comparison":
            r[
                "comparison"
            ],

        "metric":
            "cosine_similarity",

        "Frozen_scGPT":
            float(
                r[
                    "cosine_similarity"
                ]
            ),

        "Pseudobulk_PCA":
            float(
                r[
                    "PCA_cosine_similarity"
                ]
            )
    })


# Step 15
for _, r in cmp_step15.iterrows():

    comparison_rows.append({
        "analysis":
            "mixed_context_state_classification",

        "comparison":
            "overall",

        "metric":
            str(
                r[
                    "metric"
                ]
            )
            +
            "_accuracy",

        "Frozen_scGPT":
            float(
                r[
                    "accuracy_scGPT"
                ]
            ),

        "Pseudobulk_PCA":
            float(
                r[
                    "accuracy_PCA"
                ]
            )
    })


# Step 16
for _, r in cmp_step16.iterrows():

    comparison_rows.append({
        "analysis":
            "P3_only_state_classification",

        "comparison":
            "overall",

        "metric":
            str(
                r[
                    "metric"
                ]
            )
            +
            "_accuracy",

        "Frozen_scGPT":
            float(
                r[
                    "accuracy_scGPT"
                ]
            ),

        "Pseudobulk_PCA":
            float(
                r[
                    "accuracy_PCA"
                ]
            )
    })


comparison = pd.DataFrame(
    comparison_rows
)

comparison[
    "PCA_minus_scGPT"
] = (
    comparison[
        "Pseudobulk_PCA"
    ]
    -
    comparison[
        "Frozen_scGPT"
    ]
)


# ======================================================================
# Validation
# ======================================================================

if len(
    pca_step7_pred
) != 8:

    raise RuntimeError(
        "Step7 PCA prediction count != 8"
    )

if len(
    pca_step15_pred
) != 10:

    raise RuntimeError(
        "Step15 PCA prediction count != 10"
    )

if len(
    pca_step16_pred
) != 6:

    raise RuntimeError(
        "Step16 PCA prediction count != 6"
    )

if len(
    pca_step17
) != 6:

    raise RuntimeError(
        "Step17 PCA sample count != 6"
    )

if not (
    pca_step15_pred[
        "pca_fit_training_only"
    ].all()
    and
    pca_step16_pred[
        "pca_fit_training_only"
    ].all()
):

    raise RuntimeError(
        "LOO PCA leakage gate failed."
    )

if not (
    pca_step7_audit[
        "pca_fit_train_donor_only"
    ].all()
):

    raise RuntimeError(
        "Cross-donor PCA leakage gate failed."
    )


# ======================================================================
# Write outputs
# ======================================================================

outputs = {
    "step3":
        OUT
        / "CG1E_F_B1_PCA_response_direction.tsv",

    "step7_predictions":
        OUT
        / "CG1E_F_B2_PCA_cross_donor_predictions.tsv",

    "step7_summary":
        OUT
        / "CG1E_F_B2_PCA_cross_donor_summary.tsv",

    "step7_audit":
        OUT
        / "CG1E_F_B2_PCA_cross_donor_fold_audit.tsv",

    "step14":
        OUT
        / "CG1E_F_B3_PCA_response_vector_transfer.tsv",

    "step15_predictions":
        OUT
        / "CG1E_F_B4_PCA_mixed_context_predictions.tsv",

    "step15_summary":
        OUT
        / "CG1E_F_B4_PCA_mixed_context_summary.tsv",

    "step16_predictions":
        OUT
        / "CG1E_F_B5_PCA_P3_only_predictions.tsv",

    "step16_summary":
        OUT
        / "CG1E_F_B5_PCA_P3_only_summary.tsv",

    "step17":
        OUT
        / "CG1E_F_B6_PCA_P3_response_axis.tsv",

    "comparison":
        OUT
        / "CG1E_F_B_scGPT_vs_PCA_geometry_comparison.tsv",

    "metadata":
        OUT
        / "CG1E_F_B_geometry_summary.json"
}


cmp_step3.to_csv(
    outputs[
        "step3"
    ],
    sep="\t",
    index=False
)

pca_step7_pred.to_csv(
    outputs[
        "step7_predictions"
    ],
    sep="\t",
    index=False
)

cmp_step7.to_csv(
    outputs[
        "step7_summary"
    ],
    sep="\t",
    index=False
)

pca_step7_audit.to_csv(
    outputs[
        "step7_audit"
    ],
    sep="\t",
    index=False
)

cmp_step14.to_csv(
    outputs[
        "step14"
    ],
    sep="\t",
    index=False
)

pca_step15_pred.to_csv(
    outputs[
        "step15_predictions"
    ],
    sep="\t",
    index=False
)

cmp_step15.to_csv(
    outputs[
        "step15_summary"
    ],
    sep="\t",
    index=False
)

pca_step16_pred.to_csv(
    outputs[
        "step16_predictions"
    ],
    sep="\t",
    index=False
)

cmp_step16.to_csv(
    outputs[
        "step16_summary"
    ],
    sep="\t",
    index=False
)

cmp_step17.to_csv(
    outputs[
        "step17"
    ],
    sep="\t",
    index=False
)

comparison.to_csv(
    outputs[
        "comparison"
    ],
    sep="\t",
    index=False
)


metadata = {
    "status":
        "PASS",

    "primary_gene_universe":
        21490,

    "descriptive_geometry_representation":
        (
            "Locked CG1D-F global 19-PC pseudobulk PCA; "
            "used only for non-held-out geometry analyses "
            "(Step3, Step14, Step17)."
        ),

    "heldout_geometry_representation":
        (
            "PCA refit inside each training fold only; "
            "zero-variance genes removed using training data only; "
            "all non-redundant training PCs retained; "
            "no post-PCA score scaling."
        ),

    "step7":
        "PCA trained on the four samples of the training donor only.",

    "step15":
        "PCA trained on the other 9 samples separately for every held-out sample.",

    "step16":
        "PCA trained on the other 5 P3 samples separately for every held-out sample.",

    "distance_metrics":
        [
            "Euclidean",
            "cosine"
        ],

    "input_sha256": {
        "pseudobulk":
            sha256(
                PB_FILE
            ),

        "gene_universe":
            sha256(
                GENE_FILE
            ),

        "global_PCA_scores":
            sha256(
                GLOBAL_PCA_FILE
            )
    }
}


with open(
    outputs[
        "metadata"
    ],
    "w"
) as fh:

    json.dump(
        metadata,
        fh,
        indent=2
    )


# ======================================================================
# Final report
# ======================================================================

print("\n" + "=" * 78)
print("FINAL MATCHED BIOLOGICAL-GEOMETRY COMPARISON")
print("=" * 78)

print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


print("\n" + "=" * 78)
print("P3 RESPONSE-AXIS COMPARISON")
print("=" * 78)

print(
    cmp_step17[
        [
            "sample_label",
            "response_axis_score",
            "PCA_response_axis_score"
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


print("\n" + "=" * 78)
print("LEAKAGE-SAFETY AUDIT")
print("=" * 78)

print(
    "Step7 training-donor-only PCA:",
    bool(
        pca_step7_audit[
            "pca_fit_train_donor_only"
        ].all()
    )
)

print(
    "Step15 fold-specific PCA:",
    bool(
        pca_step15_pred[
            "pca_fit_training_only"
        ].all()
    )
)

print(
    "Step16 fold-specific PCA:",
    bool(
        pca_step16_pred[
            "pca_fit_training_only"
        ].all()
    )
)


print("\nOUTPUTS")

for key, value in (
    outputs.items()
):

    print(
        f"{key}: {value}"
    )


print()
print(
    "CG1E_F_B_MATCHED_PCA_GEOMETRY_PASS"
)
