import os
import json
import hashlib
import numpy as np
import pandas as pd

from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler


# ======================================================================
# Paths
# ======================================================================

ROOT = "/media/user/新增磁碟區1/EBV_virtualcell"

CG1C = os.path.join(
    ROOT,
    "cell_genomics_enhancement",
    "CG1C_locked20_pseudobulk"
)

CG1D = os.path.join(
    ROOT,
    "cell_genomics_enhancement",
    "CG1D_PCA_baseline"
)

OUT = os.path.join(
    ROOT,
    "cell_genomics_enhancement",
    "CG1E_sample_aware_benchmark"
)

PB = os.path.join(
    CG1C,
    "CG1C_pseudobulk_log1pCPM_locked20.tsv.gz"
)

GENES = os.path.join(
    CG1D,
    "CG1D_E_FINAL_primary_scgpt_matched_host_genes.txt"
)

TARGETS = os.path.join(
    ROOT,
    "foundation_model_v2",
    "step7_scgpt_target_manifest_20260416_152455",
    "tables",
    "scgpt_ai18_targets_canonical.tsv.gz"
)


# ======================================================================
# Fixed benchmark definition
# ======================================================================

REGRESSION_TARGETS = [
    "AI18_median_signed_low",
    "AI18_n_cells",
    "AI18_pearson_signed_vs_log1p_lytic",
    "AI18_spearman_signed_vs_log1p_lytic",
    "AI18_auc_signed_mixed_vs_low",
    "AI18_median_signed_mixed",
]

ALPHAS = np.array(
    [
        1e-3,
        1e-2,
        1e-1,
        1.0,
        10.0,
        100.0,
        1000.0
    ],
    dtype=float
)


# ======================================================================
# Utility
# ======================================================================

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
        np.allclose(y_true, y_true[0])
        or
        np.allclose(y_pred, y_pred[0])
    ):
        return np.nan

    try:
        return float(
            func(y_true, y_pred)[0]
        )
    except Exception:
        return np.nan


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


# ======================================================================
# Load expression matrix
# ======================================================================

print("=" * 78)
print("CG1E-D — LEAKAGE-SAFE PCA LOSO")
print("=" * 78)

pb = pd.read_csv(
    PB,
    sep="\t",
    index_col=0
)

pb.index = pb.index.astype(str)
pb.columns = pb.columns.astype(str)

print("\nPSEUDOBULK")
print("shape genes x samples:", pb.shape)

assert pb.shape == (22258, 20)


# ======================================================================
# Locked matched host genes
# ======================================================================

with open(GENES) as fh:

    genes = [
        line.strip()
        for line in fh
        if line.strip()
    ]

print("\nLOCKED GENE UNIVERSE")
print("genes:", len(genes))

assert len(genes) == 21490
assert len(set(genes)) == 21490

missing_genes = [
    g for g in genes
    if g not in pb.index
]

if missing_genes:
    raise RuntimeError(
        f"{len(missing_genes)} locked genes absent."
    )

expr = (
    pb.loc[genes, :]
    .T
    .copy()
)

# samples x genes

print(
    "expression matrix samples x genes:",
    expr.shape
)

assert expr.shape == (20, 21490)

if not np.isfinite(
    expr.to_numpy(dtype=float)
).all():

    raise RuntimeError(
        "Non-finite expression value."
    )


# ======================================================================
# Load original benchmark targets
# ======================================================================

targets = pd.read_csv(
    TARGETS,
    sep="\t",
    compression="gzip"
)

targets["sample_unit"] = (
    targets["sample_unit"]
    .astype(str)
)

print("\nTARGET TABLE")
print("samples:", len(targets))

assert len(targets) == 20

if set(expr.index) != set(targets["sample_unit"]):

    print(
        "Expression only:",
        sorted(
            set(expr.index)
            -
            set(targets["sample_unit"])
        )
    )

    print(
        "Targets only:",
        sorted(
            set(targets["sample_unit"])
            -
            set(expr.index)
        )
    )

    raise RuntimeError(
        "Expression and target sample universes differ."
    )


# ======================================================================
# PCA cache
#
# Several AI18 targets have the identical available-sample set.
# PCA depends only on:
#   - sample set
#   - held-out sample
#   - fixed 21,490-gene matrix
#
# Therefore identical folds can safely reuse the same deterministic PCA
# transformation.
# ======================================================================

pca_cache = {}

n_pca_fits = 0
n_pca_cache_hits = 0

summary_rows = []
prediction_frames = []
fold_rows = []


# ======================================================================
# Benchmark each target
# ======================================================================

for target in REGRESSION_TARGETS:

    print("\n" + "=" * 78)
    print("TARGET:", target)
    print("=" * 78)

    sub_meta = targets.loc[
        targets[target].notna()
    ].copy()

    sample_units = (
        sub_meta["sample_unit"]
        .astype(str)
        .tolist()
    )

    y = (
        sub_meta[target]
        .to_numpy(dtype=float)
    )

    X_full = (
        expr.loc[
            sample_units,
            genes
        ]
        .to_numpy(dtype=np.float64)
    )

    print("n_samples:", len(sample_units))
    print("n_genes:", X_full.shape[1])

    if target in [
        "AI18_median_signed_low",
        "AI18_n_cells",
        "AI18_pearson_signed_vs_log1p_lytic",
        "AI18_spearman_signed_vs_log1p_lytic"
    ]:
        assert len(sample_units) == 18

    if target in [
        "AI18_auc_signed_mixed_vs_low",
        "AI18_median_signed_mixed"
    ]:
        assert len(sample_units) == 12

    loo = LeaveOneOut()

    preds = np.full(
        len(sample_units),
        np.nan,
        dtype=float
    )

    chosen_alphas = np.full(
        len(sample_units),
        np.nan,
        dtype=float
    )

    n_pcs_used = np.full(
        len(sample_units),
        np.nan,
        dtype=float
    )

    for fold_id, (
        train_idx,
        test_idx
    ) in enumerate(
        loo.split(X_full),
        start=1
    ):

        held_idx = int(test_idx[0])

        held_sample = (
            sample_units[held_idx]
        )

        train_samples = [
            sample_units[i]
            for i in train_idx
        ]

        # --------------------------------------------------------------
        # Cache key
        #
        # Includes complete sample universe + held-out sample.
        # --------------------------------------------------------------

        cache_key = (
            tuple(sample_units),
            held_sample
        )

        reused = False

        if cache_key in pca_cache:

            (
                X_train_pc,
                X_test_pc,
                n_components,
                explained_sum
            ) = pca_cache[
                cache_key
            ]

            n_pca_cache_hits += 1
            reused = True

        else:

            X_train_raw = (
                X_full[train_idx, :]
            )

            X_test_raw = (
                X_full[test_idx, :]
            )

            n_train = (
                X_train_raw.shape[0]
            )

            # ----------------------------------------------------------
            # Leakage-safe PCA
            #
            # PCA is fitted ONLY on outer training samples.
            #
            # Maximum non-redundant rank after centering:
            # n_train - 1
            #
            # We intentionally use all available non-redundant PCs;
            # PC count is NOT tuned against the target.
            # ----------------------------------------------------------

            n_components = min(
                n_train - 1,
                X_train_raw.shape[1]
            )

            pca = PCA(
                n_components=n_components,
                svd_solver="full"
            )

            X_train_pc = (
                pca.fit_transform(
                    X_train_raw
                )
            )

            X_test_pc = (
                pca.transform(
                    X_test_raw
                )
            )

            explained_sum = float(
                np.sum(
                    pca.explained_variance_ratio_
                )
            )

            pca_cache[
                cache_key
            ] = (
                X_train_pc,
                X_test_pc,
                n_components,
                explained_sum
            )

            n_pca_fits += 1

        # --------------------------------------------------------------
        # Representation scaling
        #
        # This reproduces the original scGPT/Geneformer benchmark:
        # fit StandardScaler ONLY on outer training representation.
        # --------------------------------------------------------------

        scaler = StandardScaler(
            with_mean=True,
            with_std=True
        )

        X_train_z = (
            scaler.fit_transform(
                X_train_pc
            )
        )

        X_test_z = (
            scaler.transform(
                X_test_pc
            )
        )

        # --------------------------------------------------------------
        # RidgeCV
        #
        # Same alpha grid as original benchmark.
        # Held-out outer sample is absent from alpha selection.
        # --------------------------------------------------------------

        model = RidgeCV(
            alphas=ALPHAS,
            cv=None
        )

        model.fit(
            X_train_z,
            y[train_idx]
        )

        pred = float(
            model.predict(
                X_test_z
            )[0]
        )

        preds[held_idx] = pred

        chosen_alphas[
            held_idx
        ] = float(
            model.alpha_
        )

        n_pcs_used[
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
                len(sample_units),
            "n_training_samples":
                len(train_idx),
            "n_input_genes":
                len(genes),
            "n_pcs":
                int(n_components),
            "pca_fit_outer_training_only":
                True,
            "standard_scaler_fit_outer_training_only":
                True,
            "ridge_fit_outer_training_only":
                True,
            "chosen_alpha":
                float(model.alpha_),
            "pca_explained_variance_sum":
                explained_sum,
            "pca_cache_reused":
                reused
        })

        print(
            f"fold {fold_id:02d}/{len(sample_units):02d}"
            f" | heldout={held_sample}"
            f" | PCs={n_components}"
            f" | alpha={model.alpha_:g}"
            f" | y={y[held_idx]:.6g}"
            f" | pred={pred:.6g}"
            f" | cache={'YES' if reused else 'NO'}"
        )

    # ------------------------------------------------------------------
    # Verify all samples predicted exactly once
    # ------------------------------------------------------------------

    if not np.isfinite(preds).all():
        raise RuntimeError(
            f"Missing prediction for {target}"
        )

    # ------------------------------------------------------------------
    # Prediction table
    # ------------------------------------------------------------------

    metadata_cols = [
        c for c in [
            "sample_unit",
            "split",
            "dataset_std",
            "sample_std",
            "donor_std",
            "time_std",
            "condition_std",
            "batch_std",
            "n_cells_used_for_sample"
        ]
        if c in sub_meta.columns
    ]

    pred_df = (
        sub_meta[
            metadata_cols
        ]
        .copy()
        .reset_index(drop=True)
    )

    pred_df["target"] = target
    pred_df["y_true"] = y
    pred_df["y_pred"] = preds

    pred_df["residual"] = (
        pred_df["y_true"]
        -
        pred_df["y_pred"]
    )

    pred_df["abs_error"] = np.abs(
        pred_df["residual"]
    )

    pred_df["sq_error"] = (
        pred_df["residual"] ** 2
    )

    pred_df["chosen_alpha"] = (
        chosen_alphas
    )

    pred_df["n_pcs"] = (
        n_pcs_used.astype(int)
    )

    prediction_frames.append(
        pred_df
    )

    # ------------------------------------------------------------------
    # Metrics — identical definitions to original benchmark
    # ------------------------------------------------------------------

    rmse = float(
        np.sqrt(
            mean_squared_error(
                pred_df["y_true"],
                pred_df["y_pred"]
            )
        )
    )

    mae = float(
        mean_absolute_error(
            pred_df["y_true"],
            pred_df["y_pred"]
        )
    )

    pear = safe_corr(
        pearsonr,
        pred_df["y_true"],
        pred_df["y_pred"]
    )

    spear = safe_corr(
        spearmanr,
        pred_df["y_true"],
        pred_df["y_pred"]
    )

    summary_rows.append({
        "target":
            target,
        "n_samples_used":
            int(len(pred_df)),
        "n_train_samples_if_full_fit":
            int(
                (
                    pred_df["split"]
                    == "train"
                ).sum()
            )
            if "split" in pred_df
            else np.nan,
        "n_val_samples_if_full_fit":
            int(
                (
                    pred_df["split"]
                    == "val"
                ).sum()
            )
            if "split" in pred_df
            else np.nan,
        "n_test_samples_if_full_fit":
            int(
                (
                    pred_df["split"]
                    == "test"
                ).sum()
            )
            if "split" in pred_df
            else np.nan,
        "n_pcs_per_fold":
            int(
                np.unique(
                    n_pcs_used
                )[0]
            ),
        "pearson_loocv":
            pear,
        "spearman_loocv":
            spear,
        "rmse_loocv":
            rmse,
        "mae_loocv":
            mae,
        "median_alpha":
            float(
                np.nanmedian(
                    chosen_alphas
                )
            ),
        "mean_alpha":
            float(
                np.nanmean(
                    chosen_alphas
                )
            )
    })

    print("\nTARGET RESULT")
    print(
        f"Pearson  = {pear:.6f}"
    )
    print(
        f"Spearman = {spear:.6f}"
    )
    print(
        f"RMSE     = {rmse:.6f}"
    )
    print(
        f"MAE      = {mae:.6f}"
    )


# ======================================================================
# Combined outputs
# ======================================================================

summary = pd.DataFrame(
    summary_rows
)

summary = summary.sort_values(
    [
        "spearman_loocv",
        "pearson_loocv",
        "rmse_loocv"
    ],
    ascending=[
        False,
        False,
        True
    ],
    na_position="last"
).reset_index(drop=True)


all_predictions = pd.concat(
    prediction_frames,
    axis=0,
    ignore_index=True
)

fold_audit = pd.DataFrame(
    fold_rows
)


summary_out = os.path.join(
    OUT,
    "CG1E_D_PCA_LOOCV_regression_summary.tsv"
)

pred_out = os.path.join(
    OUT,
    "CG1E_D_PCA_LOOCV_predictions_all.tsv.gz"
)

fold_out = os.path.join(
    OUT,
    "CG1E_D_PCA_LOOCV_fold_audit.tsv.gz"
)

meta_out = os.path.join(
    OUT,
    "CG1E_D_PCA_LOOCV_summary.json"
)


summary.to_csv(
    summary_out,
    sep="\t",
    index=False
)

all_predictions.to_csv(
    pred_out,
    sep="\t",
    index=False,
    compression="gzip"
)

fold_audit.to_csv(
    fold_out,
    sep="\t",
    index=False,
    compression="gzip"
)


# ======================================================================
# Validation
# ======================================================================

assert len(summary) == 6

assert set(
    summary["target"]
) == set(
    REGRESSION_TARGETS
)

assert len(
    all_predictions
) == (
    18 * 4
    +
    12 * 2
)

assert len(
    all_predictions
) == 96

assert fold_audit.shape[0] == 96

assert fold_audit[
    "pca_fit_outer_training_only"
].all()

assert fold_audit[
    "standard_scaler_fit_outer_training_only"
].all()

assert fold_audit[
    "ridge_fit_outer_training_only"
].all()


# ======================================================================
# Metadata
# ======================================================================

metadata = {
    "representation":
        "pseudobulk_log1pCPM_PCA",
    "gene_universe":
        "21490 scGPT-vocabulary-matched human genes",
    "n_locked_samples":
        20,
    "n_regression_targets":
        6,
    "n_outer_predictions":
        96,

    "PCA_fit":
        "inside each outer LOSO training fold only",

    "PCA_feature_centering":
        True,

    "PCA_feature_unit_variance_scaling_before_PCA":
        False,

    "PCA_components":
        "all non-redundant training PCs; n_train-1",

    "post_PCA_scaling":
        "StandardScaler fit on outer training PCs only",

    "ridge":
        "RidgeCV",

    "ridge_alphas":
        ALPHAS.tolist(),

    "metrics":
        [
            "Pearson",
            "Spearman",
            "RMSE",
            "MAE"
        ],

    "n_actual_PCA_fits":
        int(n_pca_fits),

    "n_PCA_cache_hits":
        int(n_pca_cache_hits),

    "input_checksums": {
        "pseudobulk":
            sha256(PB),
        "gene_list":
            sha256(GENES),
        "target_table":
            sha256(TARGETS)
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
# Final report
# ======================================================================

print("\n" + "=" * 78)
print("FINAL PCA LOSO SUMMARY")
print("=" * 78)

print(
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nCACHE / COMPUTATION")
print(
    "Outer predictions:",
    len(all_predictions)
)
print(
    "Actual PCA fits:",
    n_pca_fits
)
print(
    "PCA cache hits:",
    n_pca_cache_hits
)

print("\nOUTPUTS")
print(summary_out)
print(pred_out)
print(fold_out)
print(meta_out)

print()
print(
    "CG1E_D_LEAKAGE_SAFE_PCA_LOSO_PASS"
)
