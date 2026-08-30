import os
import re
import json
import numpy as np
import pandas as pd
from pathlib import Path


# ======================================================================
# Paths
# ======================================================================

ROOT = Path(
    "/media/user/新增磁碟區1/EBV_virtualcell"
)

CT = ROOT / "condition_time_benchmarking"

OUT = (
    ROOT
    / "cell_genomics_enhancement"
    / "CG1E_sample_aware_benchmark"
)

STEP3_LOCKED = (
    CT
    / "step3_gse189141_response_direction_consistency"
    / "step3_response_direction_cosine.tsv"
)

STEP7_LOCKED = (
    CT
    / "step7_gse189141_cross_donor_timepoint_classification"
    / "step7_gse189141_cross_donor_accuracy_summary.tsv"
)

STEP7_PRED = (
    CT
    / "step7_gse189141_cross_donor_timepoint_classification"
    / "step7_gse189141_cross_donor_predictions.tsv"
)

STEP7_DIST = (
    CT
    / "step7_gse189141_cross_donor_timepoint_classification"
    / "step7_gse189141_cross_donor_distance_table.tsv"
)


# ======================================================================
# Helpers
# ======================================================================

def cosine_similarity(a, b):

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)

    if na == 0 or nb == 0:
        return np.nan

    return float(
        np.dot(a, b) / (na * nb)
    )


def cosine_distance(a, b):

    return (
        1.0
        -
        cosine_similarity(a, b)
    )


def extract_donor(sample):

    s = str(sample)

    if "TX1241" in s:
        return "TX1241"

    if "TX1242" in s:
        return "TX1242"

    return None


def extract_dpi(sample):

    s = str(sample)

    m = re.search(
        r"TX124[12]_(0|2|5|8)(?:$|[^0-9])",
        s
    )

    if m:
        return int(m.group(1))

    return None


def find_embedding_cols(df):

    return [
        c for c in df.columns
        if re.match(
            r"^(EMB_|emb_)",
            str(c)
        )
    ]


def standardize_centroid_table(
    df,
    source
):

    x = df.copy()

    # --------------------------------------------------------------
    # sample_unit
    # --------------------------------------------------------------

    if "sample_unit" not in x.columns:

        possible = [
            c for c in x.columns
            if "sample" in c.lower()
        ]

        if not possible:
            raise ValueError(
                f"{source}: cannot identify sample column"
            )

        x["sample_unit"] = (
            x[possible[0]]
            .astype(str)
        )

    else:

        x["sample_unit"] = (
            x["sample_unit"]
            .astype(str)
        )

    # --------------------------------------------------------------
    # donor
    # --------------------------------------------------------------

    if "donor" in x.columns:

        x["donor_reconstructed"] = (
            x["donor"]
            .astype(str)
        )

    elif "donor_std" in x.columns:

        x["donor_reconstructed"] = (
            x["donor_std"]
            .astype(str)
        )

    else:

        x["donor_reconstructed"] = (
            x["sample_unit"]
            .map(extract_donor)
        )

    # --------------------------------------------------------------
    # dpi
    # --------------------------------------------------------------

    dpi_col = None

    for c in [
        "dpi",
        "time_std",
        "time",
        "timepoint"
    ]:

        if c in x.columns:
            dpi_col = c
            break

    if dpi_col is not None:

        numeric = pd.to_numeric(
            x[dpi_col],
            errors="coerce"
        )

        x["dpi_reconstructed"] = numeric

    else:

        x["dpi_reconstructed"] = (
            x["sample_unit"]
            .map(extract_dpi)
        )

    miss = x[
        "dpi_reconstructed"
    ].isna()

    if miss.any():

        x.loc[
            miss,
            "dpi_reconstructed"
        ] = (
            x.loc[
                miss,
                "sample_unit"
            ]
            .map(extract_dpi)
        )

    x["dpi_reconstructed"] = pd.to_numeric(
        x["dpi_reconstructed"],
        errors="coerce"
    )

    emb_cols = find_embedding_cols(x)

    return x, emb_cols


# ======================================================================
# Load locked results
# ======================================================================

locked3 = pd.read_csv(
    STEP3_LOCKED,
    sep="\t"
)

locked7 = pd.read_csv(
    STEP7_LOCKED,
    sep="\t"
)

print("=" * 78)
print("LOCKED STEP 3")
print("=" * 78)

print(
    locked3.to_string(
        index=False
    )
)

print("\n" + "=" * 78)
print("LOCKED STEP 7")
print("=" * 78)

print(
    locked7.to_string(
        index=False
    )
)


# ======================================================================
# Find candidate GSE189141 centroid tables
# ======================================================================

search_dirs = [
    CT / "step2_gse189141_timecourse_ordering",
    CT / "step3_gse189141_response_direction_consistency",
    CT / "step7_gse189141_cross_donor_timepoint_classification",
]

candidate_paths = []

for d in search_dirs:

    if not d.exists():
        continue

    for p in d.glob("*.tsv"):

        name = p.name.lower()

        if (
            "centroid" in name
            or
            "sample" in name
        ):
            candidate_paths.append(p)

explicit7 = (
    CT
    / "step7_gse189141_cross_donor_timepoint_classification"
    / "step7_gse189141_sample_centroids.tsv"
)

if explicit7.exists():

    candidate_paths.insert(
        0,
        explicit7
    )

candidate_paths = list(
    dict.fromkeys(candidate_paths)
)

print("\n" + "=" * 78)
print("CANDIDATE CENTROID TABLES")
print("=" * 78)

for p in candidate_paths:
    print(p)


# ======================================================================
# STEP 3 candidate reconstruction
# ======================================================================

transitions = [
    (0, 2),
    (2, 5),
    (5, 8),
    (0, 8)
]

step3_candidate_results = []

selected_step3_path = None
selected_step3_emb_cols = None
selected_step3_reconstructed = None

best_error = np.inf


for path in candidate_paths:

    try:

        df = pd.read_csv(
            path,
            sep="\t"
        )

        std, emb_cols = standardize_centroid_table(
            df,
            path
        )

    except Exception:

        continue

    if len(emb_cols) < 10:
        continue

    g = std.loc[
        std["donor_reconstructed"]
        .isin(["TX1241", "TX1242"])
        &
        std["dpi_reconstructed"]
        .isin([0, 2, 5, 8])
    ].copy()

    if len(g) != 8:
        continue

    counts = (
        g.groupby(
            [
                "donor_reconstructed",
                "dpi_reconstructed"
            ]
        )
        .size()
    )

    if not (
        len(counts) == 8
        and
        (counts == 1).all()
    ):
        continue

    rows = []
    valid = True

    for t0, t1 in transitions:

        vectors = {}
        norms = {}

        for donor in [
            "TX1241",
            "TX1242"
        ]:

            a = g.loc[
                (g["donor_reconstructed"] == donor)
                &
                (g["dpi_reconstructed"] == t0),
                emb_cols
            ]

            b = g.loc[
                (g["donor_reconstructed"] == donor)
                &
                (g["dpi_reconstructed"] == t1),
                emb_cols
            ]

            if len(a) != 1 or len(b) != 1:
                valid = False
                break

            a = a.iloc[0].to_numpy(
                dtype=float
            )

            b = b.iloc[0].to_numpy(
                dtype=float
            )

            v = b - a

            vectors[donor] = v

            norms[donor] = float(
                np.linalg.norm(v)
            )

        if not valid:
            break

        cos = cosine_similarity(
            vectors["TX1241"],
            vectors["TX1242"]
        )

        rows.append({
            "comparison":
                f"{t0}_to_{t1}",

            "from_dpi":
                t0,

            "to_dpi":
                t1,

            "cosine_similarity_TX1241_vs_TX1242":
                cos,

            "TX1241_vector_norm":
                norms["TX1241"],

            "TX1242_vector_norm":
                norms["TX1242"]
        })

    if not valid:
        continue

    reconstructed = pd.DataFrame(
        rows
    )

    merged = locked3.merge(
        reconstructed,
        on=[
            "comparison",
            "from_dpi",
            "to_dpi"
        ],
        suffixes=(
            "_locked",
            "_reconstructed"
        ),
        validate="one_to_one"
    )

    numeric_pairs = [
        "cosine_similarity_TX1241_vs_TX1242",
        "TX1241_vector_norm",
        "TX1242_vector_norm"
    ]

    errors = []

    for col in numeric_pairs:

        a = merged[
            f"{col}_locked"
        ].to_numpy(dtype=float)

        b = merged[
            f"{col}_reconstructed"
        ].to_numpy(dtype=float)

        errors.append(
            np.max(
                np.abs(a - b)
            )
        )

    max_error = float(
        max(errors)
    )

    step3_candidate_results.append({
        "path":
            str(path),
        "n_embedding_dims":
            len(emb_cols),
        "max_abs_error":
            max_error
    })

    if max_error < best_error:

        best_error = max_error

        selected_step3_path = path

        selected_step3_emb_cols = (
            emb_cols
        )

        selected_step3_reconstructed = (
            reconstructed
        )


print("\n" + "=" * 78)
print("STEP 3 CANDIDATE MATCHES")
print("=" * 78)

if step3_candidate_results:

    cand = pd.DataFrame(
        step3_candidate_results
    ).sort_values(
        "max_abs_error"
    )

    print(
        cand.to_string(
            index=False,
            float_format=lambda x: f"{x:.12g}"
        )
    )

else:

    raise RuntimeError(
        "No usable Step 3 centroid table found."
    )


print("\nSELECTED STEP 3 SOURCE:")
print(selected_step3_path)

print(
    "Embedding dimensions:",
    len(selected_step3_emb_cols)
)

print(
    "Maximum absolute reconstruction error:",
    f"{best_error:.12g}"
)


print("\nRECONSTRUCTED STEP 3")

print(
    selected_step3_reconstructed.to_string(
        index=False,
        float_format=lambda x: f"{x:.12f}"
    )
)


# ======================================================================
# Strict Step 3 verification
# ======================================================================

STEP3_TOL = 1e-6

step3_exact = (
    best_error <= STEP3_TOL
)

print()
print(
    "STEP 3 NUMERICAL MATCH:",
    "PASS" if step3_exact else "FAIL"
)

if not step3_exact:

    raise RuntimeError(
        "Candidate Step 3 formula does not reproduce locked results."
    )


# ======================================================================
# STEP 7 reconstruction
# ======================================================================

if not explicit7.exists():

    raise FileNotFoundError(
        explicit7
    )

df7 = pd.read_csv(
    explicit7,
    sep="\t"
)

g7, emb7 = standardize_centroid_table(
    df7,
    explicit7
)

g7 = g7.loc[
    g7["donor_reconstructed"]
    .isin(["TX1241", "TX1242"])
    &
    g7["dpi_reconstructed"]
    .isin([0, 2, 5, 8])
].copy()

if len(g7) != 8:

    raise RuntimeError(
        f"Expected 8 Step-7 samples; found {len(g7)}"
    )

if len(emb7) < 10:

    raise RuntimeError(
        "Step-7 centroid table does not contain "
        "high-dimensional embeddings."
    )

print("\n" + "=" * 78)
print("STEP 7 CENTROID SOURCE")
print("=" * 78)

print(explicit7)

print(
    "shape:",
    df7.shape
)

print(
    "embedding dimensions:",
    len(emb7)
)


# ======================================================================
# Cross-donor nearest-timepoint reconstruction
# ======================================================================

prediction_rows = []
distance_rows = []


for train_donor, test_donor in [
    ("TX1241", "TX1242"),
    ("TX1242", "TX1241")
]:

    train = (
        g7.loc[
            g7["donor_reconstructed"]
            .eq(train_donor)
        ]
        .sort_values(
            "dpi_reconstructed"
        )
    )

    test = (
        g7.loc[
            g7["donor_reconstructed"]
            .eq(test_donor)
        ]
        .sort_values(
            "dpi_reconstructed"
        )
    )

    if len(train) != 4 or len(test) != 4:

        raise RuntimeError(
            "Expected four samples per donor."
        )

    for _, test_row in test.iterrows():

        test_vec = test_row[
            emb7
        ].to_numpy(dtype=float)

        actual_dpi = int(
            test_row["dpi_reconstructed"]
        )

        candidates = []

        for _, train_row in train.iterrows():

            train_vec = train_row[
                emb7
            ].to_numpy(dtype=float)

            ref_dpi = int(
                train_row["dpi_reconstructed"]
            )

            d_euc = float(
                np.linalg.norm(
                    test_vec - train_vec
                )
            )

            d_cos = float(
                cosine_distance(
                    test_vec,
                    train_vec
                )
            )

            candidates.append({
                "reference_dpi":
                    ref_dpi,
                "euclidean_distance":
                    d_euc,
                "cosine_distance":
                    d_cos
            })

            distance_rows.append({
                "train_donor":
                    train_donor,
                "test_donor":
                    test_donor,
                "test_sample":
                    test_row["sample_unit"],
                "actual_dpi":
                    actual_dpi,
                "reference_dpi":
                    ref_dpi,
                "euclidean_distance":
                    d_euc,
                "cosine_distance":
                    d_cos
            })

        c = pd.DataFrame(
            candidates
        )

        pred_euc = int(
            c.loc[
                c[
                    "euclidean_distance"
                ].idxmin(),
                "reference_dpi"
            ]
        )

        pred_cos = int(
            c.loc[
                c[
                    "cosine_distance"
                ].idxmin(),
                "reference_dpi"
            ]
        )

        prediction_rows.append({
            "train_donor":
                train_donor,
            "test_donor":
                test_donor,
            "test_sample":
                test_row["sample_unit"],
            "actual_dpi":
                actual_dpi,
            "predicted_dpi_euclidean":
                pred_euc,
            "predicted_dpi_cosine":
                pred_cos,
            "correct_euclidean":
                pred_euc == actual_dpi,
            "correct_cosine":
                pred_cos == actual_dpi
        })


pred7 = pd.DataFrame(
    prediction_rows
)

dist7 = pd.DataFrame(
    distance_rows
)


# ======================================================================
# Reconstruct locked Step 7 summary
# ======================================================================

summary_rows = []

for metric in [
    "euclidean",
    "cosine"
]:

    correct_col = (
        f"correct_{metric}"
    )

    for train_donor, test_donor in [
        ("TX1241", "TX1242"),
        ("TX1242", "TX1241")
    ]:

        s = pred7.loc[
            (pred7["train_donor"] == train_donor)
            &
            (pred7["test_donor"] == test_donor)
        ]

        summary_rows.append({
            "metric":
                metric,
            "train_donor":
                train_donor,
            "test_donor":
                test_donor,
            "n_test_samples":
                int(len(s)),
            "n_correct":
                int(
                    s[correct_col].sum()
                ),
            "accuracy":
                float(
                    s[correct_col].mean()
                )
        })

    summary_rows.append({
        "metric":
            metric,
        "train_donor":
            "overall",
        "test_donor":
            "overall",
        "n_test_samples":
            int(len(pred7)),
        "n_correct":
            int(
                pred7[
                    correct_col
                ].sum()
            ),
        "accuracy":
            float(
                pred7[
                    correct_col
                ].mean()
            )
    })


reconstructed7 = pd.DataFrame(
    summary_rows
)


print("\n" + "=" * 78)
print("RECONSTRUCTED STEP 7 PREDICTIONS")
print("=" * 78)

print(
    pred7.to_string(
        index=False
    )
)


print("\n" + "=" * 78)
print("RECONSTRUCTED STEP 7 SUMMARY")
print("=" * 78)

print(
    reconstructed7.to_string(
        index=False,
        float_format=lambda x: f"{x:.12f}"
    )
)


# ======================================================================
# Compare reconstructed vs locked Step 7 summary
# ======================================================================

key = [
    "metric",
    "train_donor",
    "test_donor"
]

m7 = locked7.merge(
    reconstructed7,
    on=key,
    suffixes=(
        "_locked",
        "_reconstructed"
    ),
    validate="one_to_one"
)

integer_ok = (
    (
        m7[
            "n_test_samples_locked"
        ].to_numpy()
        ==
        m7[
            "n_test_samples_reconstructed"
        ].to_numpy()
    ).all()
    and
    (
        m7[
            "n_correct_locked"
        ].to_numpy()
        ==
        m7[
            "n_correct_reconstructed"
        ].to_numpy()
    ).all()
)

accuracy_error = float(
    np.max(
        np.abs(
            m7[
                "accuracy_locked"
            ].to_numpy(dtype=float)
            -
            m7[
                "accuracy_reconstructed"
            ].to_numpy(dtype=float)
        )
    )
)

step7_summary_exact = (
    integer_ok
    and
    accuracy_error <= 1e-12
)


print()
print(
    "STEP 7 SUMMARY MATCH:",
    "PASS"
    if step7_summary_exact
    else "FAIL"
)

print(
    "Maximum accuracy difference:",
    f"{accuracy_error:.12g}"
)

if not step7_summary_exact:

    raise RuntimeError(
        "Candidate nearest-timepoint definition "
        "does not reproduce locked Step 7 summary."
    )


# ======================================================================
# Original detailed tables
# ======================================================================

print("\n" + "=" * 78)
print("ORIGINAL STEP 7 PREDICTION TABLE")
print("=" * 78)

if STEP7_PRED.exists():

    original_pred = pd.read_csv(
        STEP7_PRED,
        sep="\t"
    )

    print(
        "columns:",
        list(original_pred.columns)
    )

    print(
        original_pred.to_string(
            index=False
        )
    )

else:

    print("MISSING")


print("\n" + "=" * 78)
print("ORIGINAL STEP 7 DISTANCE TABLE")
print("=" * 78)

if STEP7_DIST.exists():

    original_dist = pd.read_csv(
        STEP7_DIST,
        sep="\t"
    )

    print(
        "shape:",
        original_dist.shape
    )

    print(
        "columns:",
        list(original_dist.columns)
    )

    if len(original_dist) <= 40:

        print(
            original_dist.to_string(
                index=False
            )
        )

    else:

        print(
            original_dist.head(40).to_string(
                index=False
            )
        )

else:

    print("MISSING")


# ======================================================================
# Save definition lock
# ======================================================================

step3_out = (
    OUT
    / "CG1E_F_A3_reconstructed_step3.tsv"
)

step7_pred_out = (
    OUT
    / "CG1E_F_A3_reconstructed_step7_predictions.tsv"
)

step7_dist_out = (
    OUT
    / "CG1E_F_A3_reconstructed_step7_distances.tsv"
)

step7_summary_out = (
    OUT
    / "CG1E_F_A3_reconstructed_step7_summary.tsv"
)

summary_out = (
    OUT
    / "CG1E_F_A3_definition_lock.json"
)


selected_step3_reconstructed.to_csv(
    step3_out,
    sep="\t",
    index=False
)

pred7.to_csv(
    step7_pred_out,
    sep="\t",
    index=False
)

dist7.to_csv(
    step7_dist_out,
    sep="\t",
    index=False
)

reconstructed7.to_csv(
    step7_summary_out,
    sep="\t",
    index=False
)


summary = {
    "step3_definition":
        "For each donor and interval, response vector = "
        "later sample centroid minus earlier sample centroid; "
        "compare TX1241 and TX1242 vectors by cosine similarity.",

    "step3_selected_centroid_source":
        str(selected_step3_path),

    "step3_embedding_dimensions":
        int(
            len(selected_step3_emb_cols)
        ),

    "step3_max_abs_error_vs_locked":
        float(best_error),

    "step3_numeric_match":
        bool(step3_exact),

    "step7_definition":
        "For each train-donor/test-donor direction, classify each "
        "test sample to the timepoint of the nearest sample from "
        "the opposite donor; independently evaluate Euclidean and "
        "cosine distance.",

    "step7_centroid_source":
        str(explicit7),

    "step7_embedding_dimensions":
        int(len(emb7)),

    "step7_accuracy_max_abs_error_vs_locked":
        float(accuracy_error),

    "step7_summary_numeric_match":
        bool(step7_summary_exact),

    "status":
        "NUMERICALLY_RECONSTRUCTED_FROM_LOCKED_RESULTS"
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
print(step3_out)
print(step7_pred_out)
print(step7_dist_out)
print(step7_summary_out)
print(summary_out)

print()
print(
    "CG1E_F_A3_NUMERICAL_DEFINITION_LOCK_PASS"
)
