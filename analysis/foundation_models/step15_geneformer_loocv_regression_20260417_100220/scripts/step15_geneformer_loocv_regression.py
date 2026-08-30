import json
import pathlib
import numpy as np
import pandas as pd

from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler

root = pathlib.Path(__file__).resolve().parents[1]

data_path = root / "refs" / "geneformer_sample_benchmark_present_only.tsv.gz"
usable_path = root / "refs" / "scgpt_ai18_targets_usable.tsv"
manifest_path = root / "refs" / "scgpt_ai18_target_manifest.tsv"

df = pd.read_csv(data_path, sep="\t", compression="gzip")
usable_df = pd.read_csv(usable_path, sep="\t")
manifest_df = pd.read_csv(manifest_path, sep="\t")

for col in df.columns:
    if df[col].dtype == object:
        df[col] = df[col].fillna("").astype(str)

emb_cols = [c for c in df.columns if c.startswith("GF_EMB_")]
usable_targets = usable_df["target"].astype(str).tolist()
regression_targets = [t for t in usable_targets if t != "AI18_join_matched"]

if len(emb_cols) == 0:
    raise ValueError("No GF_EMB_ columns found in geneformer sample benchmark table")
if len(regression_targets) == 0:
    raise ValueError("No numeric regression targets available after excluding AI18_join_matched")

alphas = np.array([1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0], dtype=float)

def safe_corr(func, y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) < 2:
        return np.nan
    if np.allclose(y_true, y_true[0]) or np.allclose(y_pred, y_pred[0]):
        return np.nan
    try:
        return float(func(y_true, y_pred)[0])
    except Exception:
        return np.nan

summary_rows = []
all_pred_frames = []

for target in regression_targets:
    sub = df.loc[df[target].notna()].copy().reset_index(drop=True)

    X = sub[emb_cols].to_numpy(dtype=float)
    y = sub[target].to_numpy(dtype=float)

    loo = LeaveOneOut()

    preds = np.full(shape=len(sub), fill_value=np.nan, dtype=float)
    chosen_alphas = np.full(shape=len(sub), fill_value=np.nan, dtype=float)

    for fold_id, (train_idx, test_idx) in enumerate(loo.split(X), start=1):
        X_train = X[train_idx]
        X_test = X[test_idx]
        y_train = y[train_idx]

        x_scaler = StandardScaler(with_mean=True, with_std=True)
        X_train_z = x_scaler.fit_transform(X_train)
        X_test_z = x_scaler.transform(X_test)

        model = RidgeCV(alphas=alphas, cv=None)
        model.fit(X_train_z, y_train)

        y_pred = model.predict(X_test_z)[0]
        preds[test_idx[0]] = float(y_pred)
        chosen_alphas[test_idx[0]] = float(model.alpha_)

    pred_df = sub[[
        c for c in [
            "sample_unit", "split", "dataset_std", "sample_std", "donor_std",
            "time_std", "condition_std", "batch_std"
        ] if c in sub.columns
    ]].copy()
    pred_df["target"] = target
    pred_df["y_true"] = y
    pred_df["y_pred"] = preds
    pred_df["residual"] = pred_df["y_true"] - pred_df["y_pred"]
    pred_df["abs_error"] = np.abs(pred_df["residual"])
    pred_df["sq_error"] = pred_df["residual"] ** 2
    pred_df["chosen_alpha"] = chosen_alphas

    pred_path = root / "tables" / f"{target}_geneformer_loocv_predictions.tsv.gz"
    pred_df.to_csv(pred_path, sep="\t", index=False, compression="gzip")
    all_pred_frames.append(pred_df)

    rmse = float(np.sqrt(mean_squared_error(pred_df["y_true"], pred_df["y_pred"])))
    mae = float(mean_absolute_error(pred_df["y_true"], pred_df["y_pred"]))
    pear = safe_corr(pearsonr, pred_df["y_true"], pred_df["y_pred"])
    spear = safe_corr(spearmanr, pred_df["y_true"], pred_df["y_pred"])

    summary_rows.append({
        "target": target,
        "n_samples_used": int(pred_df.shape[0]),
        "n_train_samples_if_full_fit": int((pred_df["split"] == "train").sum()),
        "n_val_samples_if_full_fit": int((pred_df["split"] == "val").sum()),
        "n_test_samples_if_full_fit": int((pred_df["split"] == "test").sum()),
        "pearson_loocv": pear,
        "spearman_loocv": spear,
        "rmse_loocv": rmse,
        "mae_loocv": mae,
        "median_alpha": float(np.nanmedian(chosen_alphas)),
        "mean_alpha": float(np.nanmean(chosen_alphas)),
    })

summary = pd.DataFrame(summary_rows).sort_values(
    ["spearman_loocv", "pearson_loocv", "rmse_loocv"],
    ascending=[False, False, True],
    na_position="last"
).reset_index(drop=True)

all_preds = pd.concat(all_pred_frames, axis=0, ignore_index=True)

summary.to_csv(root / "tables" / "geneformer_loocv_regression_summary.tsv", sep="\t", index=False)
all_preds.to_csv(root / "tables" / "geneformer_loocv_regression_predictions_all.tsv.gz", sep="\t", index=False, compression="gzip")

meta = {
    "n_total_locked_samples": int(df.shape[0]),
    "n_embedding_dims": int(len(emb_cols)),
    "usable_targets_input": usable_targets,
    "regression_targets_benchmarked": regression_targets,
    "targets_deferred": [t for t in usable_targets if t not in regression_targets],
}

with open(root / "meta" / "step15_geneformer_loocv_regression_summary.json", "w", encoding="utf-8") as fh:
    json.dump(meta, fh, indent=2)

with open(root / "meta" / "step15_geneformer_loocv_regression_summary.txt", "w", encoding="utf-8") as fh:
    fh.write(f"n_total_locked_samples\t{meta['n_total_locked_samples']}\n")
    fh.write(f"n_embedding_dims\t{meta['n_embedding_dims']}\n")
    fh.write("regression_targets_benchmarked\t" + ",".join(meta["regression_targets_benchmarked"]) + "\n")
    fh.write("targets_deferred\t" + ",".join(meta["targets_deferred"]) + "\n")
