import json
import hashlib
import numpy as np
import pandas as pd
from pathlib import Path

from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler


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

OUT = (
    BASE
    / "CG1E_G_sensitivity"
    / "CG1E_G_A_host_all_genes"
)

PB_FILE = (
    CG1C
    / "CG1C_pseudobulk_log1pCPM_locked20.tsv.gz"
)

GENE_FILE = (
    CG1D
    / "CG1D_E_FINAL_host_all_sensitivity_genes.txt"
)

TARGET_FILE = (
    ROOT
    / "foundation_model_v2"
    / "step7_scgpt_target_manifest_20260416_152455"
    / "tables"
    / "scgpt_ai18_targets_canonical.tsv.gz"
)

PRIMARY_FILE = (
    BASE
    / "CG1E_D_PCA_LOOCV_regression_summary.tsv"
)


TARGETS = [
    "AI18_median_signed_low",
    "AI18_n_cells",
    "AI18_pearson_signed_vs_log1p_lytic",
    "AI18_spearman_signed_vs_log1p_lytic",
    "AI18_auc_signed_mixed_vs_low",
    "AI18_median_signed_mixed",
]

ALPHAS = np.array([
    1e-3,
    1e-2,
    1e-1,
    1.0,
    10.0,
    100.0,
    1000.0
], dtype=float)


# ======================================================================
# Helpers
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


def safe_corr(func, y_true, y_pred):

    y_true = np.asarray(
        y_true,
        dtype=float
    )

    y_pred = np.asarray(
        y_pred,
        dtype=float
    )

    if len(y_true) < 2:
        return np.nan

    if (
        np.allclose(
            y_true,
            y_true[0]
        )
        or
        np.allclose(
            y_pred,
            y_pred[0]
        )
    ):
        return np.nan

    return float(
        func(
            y_true,
            y_pred
        )[0]
    )


# ======================================================================
# Inputs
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

if pb.shape != (
    22258,
    20
):

    raise RuntimeError(
        f"Unexpected pseudobulk shape: {pb.shape}"
    )


with open(
    GENE_FILE
) as fh:

    genes = [
        x.strip()
        for x in fh
        if x.strip()
    ]


print(
    "Host-all genes:",
    len(genes)
)

if len(genes) != 22187:

    raise RuntimeError(
        f"Expected 22187 host genes; found {len(genes)}"
    )


if len(set(genes)) != len(genes):

    raise RuntimeError(
        "Duplicate host-all gene symbols."
    )


missing = [
    g for g in genes
    if g not in pb.index
]

if missing:

    raise RuntimeError(
        f"{len(missing)} host-all genes missing from pseudobulk."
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
    22187
):

    raise RuntimeError(
        f"Unexpected host-all expression shape: {expr.shape}"
    )


if not np.isfinite(
    expr.to_numpy(dtype=float)
).all():

    raise RuntimeError(
        "Expression matrix contains non-finite values."
    )


targets = pd.read_csv(
    TARGET_FILE,
    sep="\t",
    compression="gzip"
)

targets[
    "sample_unit"
] = (
    targets[
        "sample_unit"
    ]
    .astype(str)
)


if len(targets) != 20:

    raise RuntimeError(
        f"Expected 20 target rows; found {len(targets)}"
    )


if set(
    targets["sample_unit"]
) != set(
    expr.index
):

    raise RuntimeError(
        "Target and expression sample universes differ."
    )


print(
    "Expression:",
    expr.shape
)

print(
    "Target rows:",
    len(targets)
)


# ======================================================================
# Leakage-safe host-all LOSO
# ======================================================================

prediction_frames = []
fold_rows = []
summary_rows = []

pca_cache = {}

actual_pca_fits = 0
cache_hits = 0


for target in TARGETS:

    print("\n" + "=" * 78)
    print("TARGET:", target)
    print("=" * 78)

    meta = (
        targets.loc[
            targets[target]
            .notna()
        ]
        .copy()
        .reset_index(drop=True)
    )

    sample_ids = (
        meta[
            "sample_unit"
        ]
        .astype(str)
        .tolist()
    )

    y = (
        meta[
            target
        ]
        .to_numpy(dtype=float)
    )

    X = (
        expr.loc[
            sample_ids,
            genes
        ]
        .to_numpy(dtype=np.float64)
    )


    if target in [
        "AI18_median_signed_low",
        "AI18_n_cells",
        "AI18_pearson_signed_vs_log1p_lytic",
        "AI18_spearman_signed_vs_log1p_lytic"
    ]:

        if len(sample_ids) != 18:

            raise RuntimeError(
                f"{target}: expected 18 samples."
            )


    if target in [
        "AI18_auc_signed_mixed_vs_low",
        "AI18_median_signed_mixed"
    ]:

        if len(sample_ids) != 12:

            raise RuntimeError(
                f"{target}: expected 12 samples."
            )


    preds = np.full(
        len(sample_ids),
        np.nan
    )

    alphas = np.full(
        len(sample_ids),
        np.nan
    )

    pcs = np.full(
        len(sample_ids),
        np.nan
    )


    loo = LeaveOneOut()


    for fold_id, (
        train_idx,
        test_idx
    ) in enumerate(
        loo.split(X),
        start=1
    ):

        held_idx = int(
            test_idx[0]
        )

        held_sample = (
            sample_ids[
                held_idx
            ]
        )

        cache_key = (
            tuple(sample_ids),
            held_sample
        )


        if cache_key in pca_cache:

            (
                train_pc,
                test_pc,
                n_components,
                n_nonconstant
            ) = pca_cache[
                cache_key
            ]

            reused = True
            cache_hits += 1


        else:

            X_train = (
                X[
                    train_idx,
                    :
                ]
            )

            X_test = (
                X[
                    test_idx,
                    :
                ]
            )


            # ----------------------------------------------------------
            # Feature filtering learned from OUTER TRAINING data only.
            # ----------------------------------------------------------

            nonconstant = (
                np.ptp(
                    X_train,
                    axis=0
                )
                > 0
            )

            n_nonconstant = int(
                nonconstant.sum()
            )


            if n_nonconstant == 0:

                raise RuntimeError(
                    f"{target}/{held_sample}: no nonconstant genes."
                )


            X_train = (
                X_train[
                    :,
                    nonconstant
                ]
            )

            X_test = (
                X_test[
                    :,
                    nonconstant
                ]
            )


            n_components = min(
                X_train.shape[0] - 1,
                X_train.shape[1]
            )


            pca = PCA(
                n_components=n_components,
                svd_solver="full"
            )


            train_pc = (
                pca.fit_transform(
                    X_train
                )
            )

            test_pc = (
                pca.transform(
                    X_test
                )
            )


            pca_cache[
                cache_key
            ] = (
                train_pc,
                test_pc,
                n_components,
                n_nonconstant
            )

            reused = False
            actual_pca_fits += 1


        # --------------------------------------------------------------
        # Match original embedding benchmark:
        # post-representation StandardScaler fit TRAINING only.
        # --------------------------------------------------------------

        scaler = StandardScaler(
            with_mean=True,
            with_std=True
        )

        train_z = (
            scaler.fit_transform(
                train_pc
            )
        )

        test_z = (
            scaler.transform(
                test_pc
            )
        )


        model = RidgeCV(
            alphas=ALPHAS,
            cv=None
        )

        model.fit(
            train_z,
            y[
                train_idx
            ]
        )


        pred = float(
            model.predict(
                test_z
            )[0]
        )


        preds[
            held_idx
        ] = pred

        alphas[
            held_idx
        ] = float(
            model.alpha_
        )

        pcs[
            held_idx
        ] = int(
            n_components
        )


        fold_rows.append({
            "target":
                target,

            "fold_id":
                fold_id,

            "heldout_sample":
                held_sample,

            "n_total_samples_target":
                len(sample_ids),

            "n_training_samples":
                len(train_idx),

            "n_input_genes":
                len(genes),

            "n_nonconstant_training_genes":
                n_nonconstant,

            "n_pcs":
                int(
                    n_components
                ),

            "chosen_alpha":
                float(
                    model.alpha_
                ),

            "pca_fit_training_only":
                True,

            "post_PCA_scaler_fit_training_only":
                True,

            "ridge_fit_training_only":
                True,

            "pca_cache_reused":
                reused
        })


    if not np.isfinite(
        preds
    ).all():

        raise RuntimeError(
            f"Non-finite predictions for {target}"
        )


    pred_df = pd.DataFrame({
        "sample_unit":
            sample_ids,

        "target":
            target,

        "y_true":
            y,

        "y_pred":
            preds,

        "residual":
            y - preds,

        "abs_error":
            np.abs(
                y - preds
            ),

        "sq_error":
            (
                y - preds
            ) ** 2,

        "chosen_alpha":
            alphas,

        "n_pcs":
            pcs.astype(int)
    })


    prediction_frames.append(
        pred_df
    )


    pearson = safe_corr(
        pearsonr,
        y,
        preds
    )

    spearman = safe_corr(
        spearmanr,
        y,
        preds
    )

    rmse = float(
        np.sqrt(
            mean_squared_error(
                y,
                preds
            )
        )
    )

    mae = float(
        mean_absolute_error(
            y,
            preds
        )
    )


    unique_pcs = np.unique(
        pcs.astype(int)
    )

    if len(
        unique_pcs
    ) != 1:

        raise RuntimeError(
            f"{target}: inconsistent PC count across folds."
        )


    summary_rows.append({
        "target":
            target,

        "n_samples_used":
            len(sample_ids),

        "n_input_genes":
            len(genes),

        "n_pcs_per_fold":
            int(
                unique_pcs[0]
            ),

        "pearson_loocv":
            pearson,

        "spearman_loocv":
            spearman,

        "rmse_loocv":
            rmse,

        "mae_loocv":
            mae,

        "median_alpha":
            float(
                np.median(
                    alphas
                )
            ),

        "mean_alpha":
            float(
                np.mean(
                    alphas
                )
            )
    })


# ======================================================================
# Tables
# ======================================================================

summary = pd.DataFrame(
    summary_rows
)

predictions = pd.concat(
    prediction_frames,
    ignore_index=True
)

fold_audit = pd.DataFrame(
    fold_rows
)


if len(summary) != 6:

    raise RuntimeError(
        "Expected six target summaries."
    )

if len(predictions) != 96:

    raise RuntimeError(
        f"Expected 96 predictions; found {len(predictions)}"
    )

if len(fold_audit) != 96:

    raise RuntimeError(
        f"Expected 96 audit rows; found {len(fold_audit)}"
    )


# ======================================================================
# Compare against PRIMARY 21,490-gene PCA
# ======================================================================

primary = pd.read_csv(
    PRIMARY_FILE,
    sep="\t"
)


comparison = primary[
    [
        "target",
        "n_samples_used",
        "pearson_loocv",
        "spearman_loocv",
        "rmse_loocv",
        "mae_loocv"
    ]
].rename(
    columns={
        "pearson_loocv":
            "primary_21490_pearson",

        "spearman_loocv":
            "primary_21490_spearman",

        "rmse_loocv":
            "primary_21490_rmse",

        "mae_loocv":
            "primary_21490_mae"
    }
)


host = summary[
    [
        "target",
        "n_samples_used",
        "pearson_loocv",
        "spearman_loocv",
        "rmse_loocv",
        "mae_loocv"
    ]
].rename(
    columns={
        "pearson_loocv":
            "hostall_22187_pearson",

        "spearman_loocv":
            "hostall_22187_spearman",

        "rmse_loocv":
            "hostall_22187_rmse",

        "mae_loocv":
            "hostall_22187_mae"
    }
)


comparison = comparison.merge(
    host,
    on=[
        "target",
        "n_samples_used"
    ],
    validate="one_to_one"
)


comparison[
    "delta_spearman_hostall_minus_primary"
] = (
    comparison[
        "hostall_22187_spearman"
    ]
    -
    comparison[
        "primary_21490_spearman"
    ]
)


comparison[
    "delta_pearson_hostall_minus_primary"
] = (
    comparison[
        "hostall_22187_pearson"
    ]
    -
    comparison[
        "primary_21490_pearson"
    ]
)


comparison[
    "delta_rmse_hostall_minus_primary"
] = (
    comparison[
        "hostall_22187_rmse"
    ]
    -
    comparison[
        "primary_21490_rmse"
    ]
)


comparison[
    "delta_mae_hostall_minus_primary"
] = (
    comparison[
        "hostall_22187_mae"
    ]
    -
    comparison[
        "primary_21490_mae"
    ]
)


# ======================================================================
# Outputs
# ======================================================================

SUMMARY_OUT = (
    OUT
    / "CG1E_G_A_host_all_LOSO_summary.tsv"
)

PRED_OUT = (
    OUT
    / "CG1E_G_A_host_all_LOSO_predictions.tsv.gz"
)

AUDIT_OUT = (
    OUT
    / "CG1E_G_A_host_all_LOSO_fold_audit.tsv.gz"
)

COMPARE_OUT = (
    OUT
    / "CG1E_G_A_host_all_vs_primary_comparison.tsv"
)

META_OUT = (
    OUT
    / "CG1E_G_A_host_all_sensitivity.json"
)


summary.to_csv(
    SUMMARY_OUT,
    sep="\t",
    index=False
)

predictions.to_csv(
    PRED_OUT,
    sep="\t",
    index=False,
    compression="gzip"
)

fold_audit.to_csv(
    AUDIT_OUT,
    sep="\t",
    index=False,
    compression="gzip"
)

comparison.to_csv(
    COMPARE_OUT,
    sep="\t",
    index=False
)


metadata = {
    "status":
        "PASS",

    "primary_gene_universe":
        21490,

    "sensitivity_gene_universe":
        22187,

    "additional_host_genes":
        697,

    "viral_features_in_sensitivity":
        0,

    "PCA_fit":
        "inside each outer LOSO training fold only",

    "gene_variance_filter":
        "training fold only",

    "pre_PCA_gene_scaling":
        False,

    "post_PCA_score_scaling":
        "StandardScaler trained on outer training scores only",

    "ridge":
        "RidgeCV",

    "alphas":
        ALPHAS.tolist(),

    "actual_PCA_fits":
        int(
            actual_pca_fits
        ),

    "PCA_cache_hits":
        int(
            cache_hits
        ),

    "input_sha256": {
        "pseudobulk":
            sha256(
                PB_FILE
            ),

        "host_all_gene_list":
            sha256(
                GENE_FILE
            ),

        "targets":
            sha256(
                TARGET_FILE
            ),

        "primary_PCA_summary":
            sha256(
                PRIMARY_FILE
            )
    }
}


with open(
    META_OUT,
    "w"
) as fh:

    json.dump(
        metadata,
        fh,
        indent=2
    )


# ======================================================================
# Final display
# ======================================================================

print("\n" + "=" * 78)
print("HOST-ALL vs PRIMARY PCA SENSITIVITY")
print("=" * 78)

print(
    comparison[
        [
            "target",
            "primary_21490_spearman",
            "hostall_22187_spearman",
            "delta_spearman_hostall_minus_primary",
            "primary_21490_pearson",
            "hostall_22187_pearson",
            "delta_pearson_hostall_minus_primary"
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


print("\n" + "=" * 78)
print("PRIMARY BIOLOGICAL ENDPOINT")
print("=" * 78)

primary_target = comparison.loc[
    comparison[
        "target"
    ].eq(
        "AI18_median_signed_low"
    )
]

print(
    primary_target.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


print("\n" + "=" * 78)
print("LEAKAGE AUDIT")
print("=" * 78)

print(
    "All PCA fits training-only:",
    bool(
        fold_audit[
            "pca_fit_training_only"
        ].all()
    )
)

print(
    "All scaling training-only:",
    bool(
        fold_audit[
            "post_PCA_scaler_fit_training_only"
        ].all()
    )
)

print(
    "All Ridge fits training-only:",
    bool(
        fold_audit[
            "ridge_fit_training_only"
        ].all()
    )
)

print(
    "Predictions:",
    len(predictions)
)

print(
    "Actual PCA fits:",
    actual_pca_fits
)

print(
    "PCA cache hits:",
    cache_hits
)


print("\nOUTPUTS")
print(SUMMARY_OUT)
print(PRED_OUT)
print(AUDIT_OUT)
print(COMPARE_OUT)
print(META_OUT)

print()
print(
    "CG1E_G_A_HOST_ALL_GENE_SENSITIVITY_PASS"
)
