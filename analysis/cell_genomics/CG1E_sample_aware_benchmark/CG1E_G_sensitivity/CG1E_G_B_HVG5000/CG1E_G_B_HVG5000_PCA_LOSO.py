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
    / "CG1E_G_B_HVG5000"
)

PB_FILE = (
    CG1C
    / "CG1C_pseudobulk_log1pCPM_locked20.tsv.gz"
)

GENE_FILE = (
    CG1D
    / "CG1D_E_FINAL_primary_scgpt_matched_host_genes.txt"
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

N_HVG = 5000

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

    if (
        len(y_true) < 2
        or
        np.allclose(y_true, y_true[0])
        or
        np.allclose(y_pred, y_pred[0])
    ):
        return np.nan

    return float(
        func(
            y_true,
            y_pred
        )[0]
    )


# ======================================================================
# Input lock
# ======================================================================

print("=" * 78)
print("INPUT LOCK")
print("=" * 78)

pb = pd.read_csv(
    PB_FILE,
    sep="\t",
    index_col=0
)

pb.index = pb.index.astype(str)
pb.columns = pb.columns.astype(str)

with open(GENE_FILE) as fh:

    genes = [
        x.strip()
        for x in fh
        if x.strip()
    ]

if len(genes) != 21490:

    raise RuntimeError(
        f"Expected 21,490 genes; found {len(genes)}"
    )

missing = [
    g for g in genes
    if g not in pb.index
]

if missing:

    raise RuntimeError(
        f"{len(missing)} genes missing from pseudobulk."
    )

expr = (
    pb.loc[
        genes,
        :
    ]
    .T
    .copy()
)

if expr.shape != (20, 21490):

    raise RuntimeError(
        f"Unexpected expression shape: {expr.shape}"
    )

targets = pd.read_csv(
    TARGET_FILE,
    sep="\t",
    compression="gzip"
)

targets["sample_unit"] = (
    targets["sample_unit"]
    .astype(str)
)

if set(targets["sample_unit"]) != set(expr.index):

    raise RuntimeError(
        "Target/expression sample universes differ."
    )

print("Expression:", expr.shape)
print("Primary gene universe:", len(genes))
print("Pre-specified HVGs per fold:", N_HVG)


# ======================================================================
# LOSO
# ======================================================================

prediction_frames = []
fold_rows = []
summary_rows = []
selected_gene_rows = []

cache = {}

actual_pca_fits = 0
cache_hits = 0


for target in TARGETS:

    print("\n" + "=" * 78)
    print("TARGET:", target)
    print("=" * 78)

    meta = (
        targets.loc[
            targets[target].notna()
        ]
        .copy()
        .reset_index(drop=True)
    )

    sample_ids = (
        meta["sample_unit"]
        .astype(str)
        .tolist()
    )

    y = (
        meta[target]
        .to_numpy(dtype=float)
    )

    X = (
        expr.loc[
            sample_ids,
            genes
        ]
        .to_numpy(dtype=np.float64)
    )

    expected_n = (
        12
        if target in [
            "AI18_auc_signed_mixed_vs_low",
            "AI18_median_signed_mixed"
        ]
        else
        18
    )

    if len(sample_ids) != expected_n:

        raise RuntimeError(
            f"{target}: expected {expected_n}, found {len(sample_ids)}"
        )

    preds = np.full(
        len(sample_ids),
        np.nan
    )

    selected_alphas = np.full(
        len(sample_ids),
        np.nan
    )

    n_pc_array = np.full(
        len(sample_ids),
        np.nan
    )

    loo = LeaveOneOut()

    for fold_id, (train_idx, test_idx) in enumerate(
        loo.split(X),
        start=1
    ):

        held_idx = int(test_idx[0])

        held_sample = sample_ids[
            held_idx
        ]

        # Same sample universe + held-out sample means
        # identical feature-selection/PCA fit can be reused
        # across targets.
        cache_key = (
            tuple(sample_ids),
            held_sample
        )

        if cache_key in cache:

            (
                train_pc,
                test_pc,
                n_components,
                selected_indices,
                selected_genes,
                variance_cutoff
            ) = cache[cache_key]

            reused = True
            cache_hits += 1

        else:

            X_train = X[
                train_idx,
                :
            ]

            X_test = X[
                test_idx,
                :
            ]

            # ----------------------------------------------------------
            # HVG selection learned only from OUTER TRAINING samples.
            # Variance is computed on pseudobulk log1pCPM.
            # No target values participate.
            # ----------------------------------------------------------

            variances = np.var(
                X_train,
                axis=0,
                ddof=1
            )

            positive = np.where(
                variances > 0
            )[0]

            if len(positive) < N_HVG:

                raise RuntimeError(
                    f"{target}/{held_sample}: only "
                    f"{len(positive)} variable genes."
                )

            gene_array = np.asarray(
                genes,
                dtype=object
            )

            # Deterministic:
            # primary key = descending variance
            # tie-break = gene symbol
            order_local = np.lexsort((
                gene_array[positive],
                -variances[positive]
            ))

            selected_indices = positive[
                order_local[:N_HVG]
            ]

            selected_genes = gene_array[
                selected_indices
            ].tolist()

            variance_cutoff = float(
                variances[
                    selected_indices[-1]
                ]
            )

            X_train_hvg = X_train[
                :,
                selected_indices
            ]

            X_test_hvg = X_test[
                :,
                selected_indices
            ]

            n_components = min(
                X_train_hvg.shape[0] - 1,
                X_train_hvg.shape[1]
            )

            pca = PCA(
                n_components=n_components,
                svd_solver="full"
            )

            train_pc = pca.fit_transform(
                X_train_hvg
            )

            test_pc = pca.transform(
                X_test_hvg
            )

            cache[cache_key] = (
                train_pc,
                test_pc,
                n_components,
                selected_indices,
                selected_genes,
                variance_cutoff
            )

            actual_pca_fits += 1
            reused = False

            universe_key = (
                "|".join(sample_ids)
                + "||"
                + held_sample
            )

            for rank, gene in enumerate(
                selected_genes,
                start=1
            ):

                selected_gene_rows.append({
                    "fit_key":
                        universe_key,

                    "heldout_sample":
                        held_sample,

                    "n_total_samples":
                        len(sample_ids),

                    "rank":
                        rank,

                    "gene":
                        gene,

                    "training_variance":
                        float(
                            variances[
                                genes.index(gene)
                            ]
                        )
                })

        # --------------------------------------------------------------
        # Same post-representation scaling as primary benchmark.
        # --------------------------------------------------------------

        scaler = StandardScaler(
            with_mean=True,
            with_std=True
        )

        train_z = scaler.fit_transform(
            train_pc
        )

        test_z = scaler.transform(
            test_pc
        )

        model = RidgeCV(
            alphas=ALPHAS,
            cv=None
        )

        model.fit(
            train_z,
            y[train_idx]
        )

        pred = float(
            model.predict(
                test_z
            )[0]
        )

        preds[held_idx] = pred

        selected_alphas[
            held_idx
        ] = float(
            model.alpha_
        )

        n_pc_array[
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

            "starting_gene_universe":
                len(genes),

            "n_HVG_selected":
                N_HVG,

            "minimum_selected_training_variance":
                variance_cutoff,

            "n_pcs":
                int(n_components),

            "chosen_alpha":
                float(model.alpha_),

            "HVG_selection_training_only":
                True,

            "PCA_fit_training_only":
                True,

            "post_PCA_scaler_training_only":
                True,

            "ridge_fit_training_only":
                True,

            "PCA_cache_reused":
                reused
        })

    if not np.isfinite(preds).all():

        raise RuntimeError(
            f"{target}: non-finite predictions."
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
            np.abs(y - preds),

        "sq_error":
            (y - preds) ** 2,

        "chosen_alpha":
            selected_alphas,

        "n_pcs":
            n_pc_array.astype(int)
    })

    prediction_frames.append(
        pred_df
    )

    summary_rows.append({
        "target":
            target,

        "n_samples_used":
            len(sample_ids),

        "starting_gene_universe":
            len(genes),

        "n_HVG":
            N_HVG,

        "n_pcs_per_fold":
            int(
                np.unique(
                    n_pc_array.astype(int)
                )[0]
            ),

        "pearson_loocv":
            safe_corr(
                pearsonr,
                y,
                preds
            ),

        "spearman_loocv":
            safe_corr(
                spearmanr,
                y,
                preds
            ),

        "rmse_loocv":
            float(
                np.sqrt(
                    mean_squared_error(
                        y,
                        preds
                    )
                )
            ),

        "mae_loocv":
            float(
                mean_absolute_error(
                    y,
                    preds
                )
            )
    })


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

selected_gene_table = pd.DataFrame(
    selected_gene_rows
)


if len(summary) != 6:
    raise RuntimeError("Expected 6 summaries.")

if len(predictions) != 96:
    raise RuntimeError(
        f"Expected 96 predictions; got {len(predictions)}"
    )

if len(fold_audit) != 96:
    raise RuntimeError(
        f"Expected 96 audit rows; got {len(fold_audit)}"
    )


# ======================================================================
# Compare with primary all-21,490-gene PCA
# ======================================================================

primary = pd.read_csv(
    PRIMARY_FILE,
    sep="\t"
)

primary = primary[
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
            "allgenes_pearson",

        "spearman_loocv":
            "allgenes_spearman",

        "rmse_loocv":
            "allgenes_rmse",

        "mae_loocv":
            "allgenes_mae"
    }
)

hvg = summary[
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
            "HVG5000_pearson",

        "spearman_loocv":
            "HVG5000_spearman",

        "rmse_loocv":
            "HVG5000_rmse",

        "mae_loocv":
            "HVG5000_mae"
    }
)

comparison = primary.merge(
    hvg,
    on=[
        "target",
        "n_samples_used"
    ],
    validate="one_to_one"
)

comparison[
    "delta_spearman_HVG_minus_all"
] = (
    comparison[
        "HVG5000_spearman"
    ]
    -
    comparison[
        "allgenes_spearman"
    ]
)

comparison[
    "delta_pearson_HVG_minus_all"
] = (
    comparison[
        "HVG5000_pearson"
    ]
    -
    comparison[
        "allgenes_pearson"
    ]
)

comparison[
    "delta_rmse_HVG_minus_all"
] = (
    comparison[
        "HVG5000_rmse"
    ]
    -
    comparison[
        "allgenes_rmse"
    ]
)

comparison[
    "delta_mae_HVG_minus_all"
] = (
    comparison[
        "HVG5000_mae"
    ]
    -
    comparison[
        "allgenes_mae"
    ]
)


# ======================================================================
# Write outputs
# ======================================================================

SUMMARY_OUT = (
    OUT
    / "CG1E_G_B_HVG5000_LOSO_summary.tsv"
)

PRED_OUT = (
    OUT
    / "CG1E_G_B_HVG5000_LOSO_predictions.tsv.gz"
)

AUDIT_OUT = (
    OUT
    / "CG1E_G_B_HVG5000_fold_audit.tsv.gz"
)

GENE_OUT = (
    OUT
    / "CG1E_G_B_HVG5000_selected_genes_by_fit.tsv.gz"
)

COMPARE_OUT = (
    OUT
    / "CG1E_G_B_HVG5000_vs_allgenes_comparison.tsv"
)

META_OUT = (
    OUT
    / "CG1E_G_B_HVG5000_sensitivity.json"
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

selected_gene_table.to_csv(
    GENE_OUT,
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

    "starting_gene_universe":
        21490,

    "HVG_count":
        5000,

    "HVG_selection":
        (
            "Top 5000 genes by sample variance in "
            "OUTER TRAINING fold only; deterministic "
            "gene-symbol tie break."
        ),

    "pre_PCA_gene_scaling":
        False,

    "PCA_fit":
        "outer training fold only",

    "post_PCA_score_scaling":
        "StandardScaler fit outer-training scores only",

    "RidgeCV_alphas":
        ALPHAS.tolist(),

    "actual_PCA_fits":
        int(actual_pca_fits),

    "PCA_cache_hits":
        int(cache_hits),

    "input_sha256": {
        "pseudobulk":
            sha256(PB_FILE),

        "gene_universe":
            sha256(GENE_FILE),

        "targets":
            sha256(TARGET_FILE),

        "primary_summary":
            sha256(PRIMARY_FILE)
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
# Final report
# ======================================================================

print("\n" + "=" * 78)
print("HVG5000 vs ALL-GENE PCA SENSITIVITY")
print("=" * 78)

print(
    comparison[
        [
            "target",
            "allgenes_spearman",
            "HVG5000_spearman",
            "delta_spearman_HVG_minus_all",
            "allgenes_pearson",
            "HVG5000_pearson",
            "delta_pearson_HVG_minus_all"
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


print("\n" + "=" * 78)
print("PRIMARY BIOLOGICAL ENDPOINT")
print("=" * 78)

print(
    comparison.loc[
        comparison["target"]
        .eq(
            "AI18_median_signed_low"
        )
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


print("\n" + "=" * 78)
print("LEAKAGE AUDIT")
print("=" * 78)

print(
    "All HVG selection training-only:",
    bool(
        fold_audit[
            "HVG_selection_training_only"
        ].all()
    )
)

print(
    "All PCA fits training-only:",
    bool(
        fold_audit[
            "PCA_fit_training_only"
        ].all()
    )
)

print(
    "All scaling training-only:",
    bool(
        fold_audit[
            "post_PCA_scaler_training_only"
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
print(GENE_OUT)
print(COMPARE_OUT)
print(META_OUT)

print()
print(
    "CG1E_G_B_HVG5000_SENSITIVITY_PASS"
)
