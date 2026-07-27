import json
import pathlib
import re

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

root = pathlib.Path(__file__).resolve().parents[1]

h5ad_path = root / "refs" / "atlas_scgpt_input.h5ad"
split_path = root / "refs" / "scgpt_locked_split_table.tsv"

adata = ad.read_h5ad(h5ad_path)
split_df = pd.read_csv(split_path, sep="\t")

obs = adata.obs.copy()
var = adata.var.copy()

for df in (obs, var, split_df):
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].fillna("").astype(str)

X = adata.X
if sp.issparse(X):
    X = X.tocsr()
    cell_sums = np.asarray(X.sum(axis=1)).ravel()
    nnz = int(X.nnz)
else:
    X = np.asarray(X)
    cell_sums = X.sum(axis=1)
    nnz = int(np.count_nonzero(X))

obs["cell_id"] = obs.index.astype(str)
var["var_name"] = adata.var_names.astype(str)

has_n_counts = "n_counts" in obs.columns
has_filter_pass = "filter_pass" in obs.columns
has_ensembl_id = "ensembl_id" in var.columns

ensembl_series = None
ensembl_valid = 0
ensembl_like_varnames = 0

ensg_pat = re.compile(r"^ENSG[0-9]+(?:\.[0-9]+)?$")

if has_ensembl_id:
    ensembl_series = var["ensembl_id"].astype(str)
    ensembl_valid = int(ensembl_series.str.match(ensg_pat).sum())

ensembl_like_varnames = int(var["var_name"].astype(str).str.match(ensg_pat).sum())

has_sample_unit = "sample_unit" in obs.columns
has_split = "split" in obs.columns

locked_samples = split_df["sample_unit"].astype(str).nunique() if "sample_unit" in split_df.columns else 0
locked_split_counts = split_df["split"].value_counts().sort_index().to_dict() if "split" in split_df.columns else {}

summary = {
    "h5ad": str(h5ad_path),
    "n_cells": int(adata.n_obs),
    "n_genes": int(adata.n_vars),
    "nnz": int(nnz),
    "obs_has_n_counts": bool(has_n_counts),
    "obs_has_filter_pass": bool(has_filter_pass),
    "obs_has_sample_unit": bool(has_sample_unit),
    "obs_has_split": bool(has_split),
    "var_has_ensembl_id": bool(has_ensembl_id),
    "n_valid_ensembl_id_rows": int(ensembl_valid),
    "n_varnames_that_look_like_ensembl": int(ensembl_like_varnames),
    "n_cells_with_zero_total_counts": int((cell_sums <= 0).sum()),
    "n_locked_samples_from_step6": int(locked_samples),
    "locked_split_counts_from_step6": {str(k): int(v) for k, v in locked_split_counts.items()},
}

prepared = adata.copy()

if not has_n_counts:
    prepared.obs["n_counts"] = cell_sums.astype(np.float64)
    summary["prepared_added_n_counts"] = True
else:
    summary["prepared_added_n_counts"] = False

if not has_filter_pass:
    prepared.obs["filter_pass"] = 1
    summary["prepared_added_filter_pass"] = True
else:
    summary["prepared_added_filter_pass"] = False

if not has_ensembl_id and ensembl_like_varnames == prepared.n_vars:
    prepared.var["ensembl_id"] = prepared.var_names.astype(str)
    summary["prepared_added_ensembl_id_from_var_names"] = True
else:
    summary["prepared_added_ensembl_id_from_var_names"] = False

prepared_path = root / "prepared" / "geneformer_pretoken_input.h5ad"
prepared.write_h5ad(prepared_path, compression="gzip")

status = []
if ("n_counts" in prepared.obs.columns):
    status.append("OK_n_counts")
else:
    status.append("MISSING_n_counts")
if ("filter_pass" in prepared.obs.columns):
    status.append("OK_filter_pass")
else:
    status.append("MISSING_filter_pass")
if ("ensembl_id" in prepared.var.columns):
    valid_now = prepared.var["ensembl_id"].astype(str).str.match(ensg_pat).sum()
    if int(valid_now) == prepared.n_vars:
        status.append("OK_ensembl_id")
    else:
        status.append("PARTIAL_ensembl_id")
else:
    status.append("MISSING_ensembl_id")

summary["geneformer_tokenizer_readiness"] = ",".join(status)

(root / "audit" / "obs_columns.txt").write_text("\n".join(map(str, obs.columns)) + "\n", encoding="utf-8")
(root / "audit" / "var_columns.txt").write_text("\n".join(map(str, var.columns)) + "\n", encoding="utf-8")
(root / "audit" / "locked_split_counts.json").write_text(json.dumps(summary["locked_split_counts_from_step6"], indent=2), encoding="utf-8")
(root / "meta" / "step10_geneformer_input_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

with open(root / "meta" / "step10_geneformer_input_audit.txt", "w", encoding="utf-8") as fh:
    for k, v in summary.items():
        fh.write(f"{k}\t{v}\n")
