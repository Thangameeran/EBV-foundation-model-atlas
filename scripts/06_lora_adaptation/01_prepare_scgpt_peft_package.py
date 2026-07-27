import json
import pathlib

import anndata as ad
import numpy as np
import pandas as pd

root = pathlib.Path(__file__).resolve().parents[1]

h5ad_path = root / "refs" / "atlas_scgpt_input.h5ad"
targets_path = root / "refs" / "scgpt_ai18_targets_canonical.tsv.gz"
loocv_path = root / "refs" / "scgpt_loocv_regression_summary.tsv"

adata = ad.read_h5ad(h5ad_path)
targets = pd.read_csv(targets_path, sep="\t", compression="gzip")
loocv = pd.read_csv(loocv_path, sep="\t")

for df in (adata.obs, adata.var, targets, loocv):
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].fillna("").astype(str)

required_obs = ["sample_unit"]
for col in required_obs:
    if col not in adata.obs.columns:
        raise ValueError(f"Missing required obs column: {col}")

if "sample_unit" not in targets.columns:
    raise ValueError("sample_unit missing from scgpt_ai18_targets_canonical.tsv.gz")

# Locked cohort from Step 7
sample_meta_cols = [
    c for c in [
        "sample_unit", "split", "dataset_std", "sample_std", "donor_std",
        "time_std", "condition_std", "batch_std"
    ] if c in targets.columns
]

# Keep biologically relevant AI18 targets first; keep n_cells as QC-only
preferred_target_order = [
    "AI18_median_signed_low",
    "AI18_spearman_signed_vs_log1p_lytic",
    "AI18_pearson_signed_vs_log1p_lytic",
    "AI18_auc_signed_mixed_vs_low",
    "AI18_median_signed_mixed",
    "AI18_n_cells",
]

target_cols = [c for c in preferred_target_order if c in targets.columns]

sample_meta = targets[sample_meta_cols + target_cols].drop_duplicates().copy()
locked_samples = set(sample_meta["sample_unit"].astype(str))

obs = adata.obs.copy()
obs["cell_id"] = obs.index.astype(str)
locked_mask = obs["sample_unit"].astype(str).isin(locked_samples)

adata = adata[locked_mask].copy()
obs = adata.obs.copy()
obs["cell_id"] = obs.index.astype(str)

sample_meta_indexed = sample_meta.set_index("sample_unit")
for col in sample_meta.columns:
    if col == "sample_unit":
        continue
    obs[col] = obs["sample_unit"].map(sample_meta_indexed[col])

adata.obs = obs.copy()

prepared_h5ad = root / "prepared" / "scgpt_peft_locked_with_targets.h5ad"
adata.write_h5ad(prepared_h5ad, compression="gzip")

# Bring in frozen scGPT performance to rank PEFT targets
perf_cols = [c for c in ["target", "pearson_loocv", "spearman_loocv", "rmse_loocv", "mae_loocv"] if c in loocv.columns]
loocv_small = loocv[perf_cols].copy() if perf_cols else pd.DataFrame(columns=["target"])

target_plan_rows = []
manifest_rows = []

recommended_primary = "AI18_median_signed_low" if "AI18_median_signed_low" in target_cols else target_cols[0]
recommended_secondary = "AI18_spearman_signed_vs_log1p_lytic" if "AI18_spearman_signed_vs_log1p_lytic" in target_cols else (
    target_cols[1] if len(target_cols) > 1 else target_cols[0]
)

for rank, target in enumerate(target_cols, start=1):
    cell_df = obs[
        [c for c in [
            "cell_id", "sample_unit", "split", "dataset_std", "sample_std", "donor_std",
            "time_std", "condition_std", "batch_std", target
        ] if c in obs.columns]
    ].copy()

    cell_df = cell_df.loc[cell_df[target].notna()].reset_index(drop=True)

    sample_df = sample_meta[
        [c for c in [
            "sample_unit", "split", "dataset_std", "sample_std", "donor_std",
            "time_std", "condition_std", "batch_std", target
        ] if c in sample_meta.columns]
    ].copy()
    sample_df = sample_df.loc[sample_df[target].notna()].reset_index(drop=True)

    cell_out = root / "manifests" / f"{target}__cell_manifest.tsv.gz"
    sample_out = root / "manifests" / f"{target}__sample_manifest.tsv.gz"

    cell_df.to_csv(cell_out, sep="\t", index=False, compression="gzip")
    sample_df.to_csv(sample_out, sep="\t", index=False, compression="gzip")

    split_counts_cells = cell_df["split"].value_counts().sort_index().to_dict() if "split" in cell_df.columns else {}
    split_counts_samples = sample_df["split"].value_counts().sort_index().to_dict() if "split" in sample_df.columns else {}

    perf_row = loocv_small.loc[loocv_small["target"] == target]
    if perf_row.shape[0] == 1:
        perf_row = perf_row.iloc[0].to_dict()
    else:
        perf_row = {}

    role = "auxiliary"
    if target == recommended_primary:
        role = "primary"
    elif target == recommended_secondary:
        role = "secondary"
    elif target == "AI18_n_cells":
        role = "qc_only"

    target_plan_rows.append({
        "target": target,
        "role": role,
        "target_rank_in_plan": rank,
        "n_samples_labeled": int(sample_df.shape[0]),
        "n_cells_labeled": int(cell_df.shape[0]),
        "train_samples": int(split_counts_samples.get("train", 0)),
        "val_samples": int(split_counts_samples.get("val", 0)),
        "test_samples": int(split_counts_samples.get("test", 0)),
        "train_cells": int(split_counts_cells.get("train", 0)),
        "val_cells": int(split_counts_cells.get("val", 0)),
        "test_cells": int(split_counts_cells.get("test", 0)),
        "pearson_loocv_frozen_scgpt": perf_row.get("pearson_loocv", np.nan),
        "spearman_loocv_frozen_scgpt": perf_row.get("spearman_loocv", np.nan),
        "rmse_loocv_frozen_scgpt": perf_row.get("rmse_loocv", np.nan),
        "mae_loocv_frozen_scgpt": perf_row.get("mae_loocv", np.nan),
        "cell_manifest": str(cell_out),
        "sample_manifest": str(sample_out),
    })

    manifest_rows.append({
        "target": target,
        "cell_manifest": str(cell_out),
        "sample_manifest": str(sample_out),
    })

plan_df = pd.DataFrame(target_plan_rows)
plan_df.to_csv(root / "tables" / "scgpt_peft_target_plan.tsv", sep="\t", index=False)
pd.DataFrame(manifest_rows).to_csv(root / "tables" / "scgpt_peft_manifest_index.tsv", sep="\t", index=False)

(root / "meta" / "recommended_primary_target.txt").write_text(recommended_primary + "\n", encoding="utf-8")
(root / "meta" / "recommended_secondary_target.txt").write_text(recommended_secondary + "\n", encoding="utf-8")

summary = {
    "prepared_h5ad": str(prepared_h5ad),
    "n_locked_samples": int(sample_meta["sample_unit"].nunique()),
    "n_locked_cells": int(adata.n_obs),
    "n_target_manifests": int(len(target_cols)),
    "recommended_primary_target": recommended_primary,
    "recommended_secondary_target": recommended_secondary,
    "targets_in_plan": target_cols,
}

(root / "meta" / "step16_scgpt_peft_prep_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

with open(root / "meta" / "step16_scgpt_peft_prep_summary.txt", "w", encoding="utf-8") as fh:
    fh.write(f"prepared_h5ad\t{summary['prepared_h5ad']}\n")
    fh.write(f"n_locked_samples\t{summary['n_locked_samples']}\n")
    fh.write(f"n_locked_cells\t{summary['n_locked_cells']}\n")
    fh.write(f"n_target_manifests\t{summary['n_target_manifests']}\n")
    fh.write(f"recommended_primary_target\t{summary['recommended_primary_target']}\n")
    fh.write(f"recommended_secondary_target\t{summary['recommended_secondary_target']}\n")
    fh.write("targets_in_plan\t" + ",".join(summary["targets_in_plan"]) + "\n")
