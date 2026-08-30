import gzip
import json
import pathlib
import sys

import anndata as ad
import numpy as np
import pandas as pd
from scipy import io, sparse

step1 = pathlib.Path(sys.argv[1]).resolve()
step2 = pathlib.Path(sys.argv[2]).resolve()

counts_path = step1 / "raw" / "counts.mtx.gz"
genes_path = step1 / "raw" / "genes.tsv.gz"
cell_meta_path = step1 / "meta" / "cell_metadata.tsv.gz"
sample_meta_path = step1 / "meta" / "sample_metadata.tsv.gz"
cell_splits_path = step1 / "splits" / "cell_splits.tsv"
sample_splits_path = step1 / "splits" / "sample_splits.tsv"

for p in [counts_path, genes_path, cell_meta_path, sample_meta_path, cell_splits_path, sample_splits_path]:
    if not p.exists():
        raise FileNotFoundError(f"Missing required file: {p}")

with gzip.open(counts_path, "rb") as fh:
    X = io.mmread(fh)

if not sparse.issparse(X):
    X = sparse.csr_matrix(X)
else:
    X = X.tocsr()

# Step 1 matrix is genes x cells; AnnData wants cells x genes
X = X.transpose().tocsr()

genes = pd.read_csv(genes_path, sep="\t", compression="gzip")
cell_meta = pd.read_csv(cell_meta_path, sep="\t", compression="gzip")
sample_meta = pd.read_csv(sample_meta_path, sep="\t", compression="gzip")
cell_splits = pd.read_csv(cell_splits_path, sep="\t")
sample_splits = pd.read_csv(sample_splits_path, sep="\t")

if X.shape[0] != cell_meta.shape[0]:
    raise ValueError(f"Cell count mismatch: matrix has {X.shape[0]} cells, metadata has {cell_meta.shape[0]}")
if X.shape[1] != genes.shape[0]:
    raise ValueError(f"Gene count mismatch: matrix has {X.shape[1]} genes, genes.tsv has {genes.shape[0]} rows")

cell_meta = cell_meta.copy()
genes = genes.copy()

for df in [cell_meta, sample_meta, cell_splits, sample_splits]:
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].fillna("").astype(str)

if "cell_id" not in cell_meta.columns:
    raise ValueError("cell_metadata.tsv.gz must contain cell_id")
if "gene_symbol" not in genes.columns:
    raise ValueError("genes.tsv.gz must contain gene_symbol")

cell_meta = cell_meta.merge(cell_splits, on=["cell_id", "sample_unit"], how="left", suffixes=("", "_from_split"))

obs = cell_meta.set_index("cell_id", drop=True)
var = genes.copy()

if "gene_symbol" in var.columns:
    var.index = var["gene_symbol"].astype(str)
else:
    var.index = var.iloc[:, 0].astype(str)

var.index = pd.Index(var.index.astype(str))
var.index = pd.Index([x if x else f"gene_{i}" for i, x in enumerate(var.index)])
var.index.name = "gene_name"

adata = ad.AnnData(X=X, obs=obs, var=var)
adata.var_names_make_unique()

if np.allclose(adata.X.data, np.round(adata.X.data)):
    adata.X.data = np.round(adata.X.data).astype(np.int32)
else:
    adata.X.data = adata.X.data.astype(np.float32)

adata.layers["counts"] = adata.X.copy()

# Mark split as category for downstream use
if "split" in adata.obs.columns:
    adata.obs["split"] = adata.obs["split"].astype("category")

# Keep a compact reference baseline summary in uns
uns = {
    "source_step1_dir": str(step1),
    "n_cells": int(adata.n_obs),
    "n_genes": int(adata.n_vars),
    "sample_metadata_columns": list(sample_meta.columns),
    "cell_metadata_columns": list(obs.columns),
}
if "split" in adata.obs.columns:
    split_counts = adata.obs["split"].astype(str).value_counts().sort_index().to_dict()
    uns["cell_split_counts"] = {k: int(v) for k, v in split_counts.items()}
adata.uns["package_info"] = uns

out_h5ad = step2 / "h5ad" / "atlas_scgpt_input.h5ad"
adata.write_h5ad(out_h5ad, compression="gzip")

# Write companion metadata
sample_meta.to_csv(step2 / "meta" / "sample_metadata_copy.tsv.gz", sep="\t", index=False, compression="gzip")
cell_meta.to_csv(step2 / "meta" / "cell_metadata_copy.tsv.gz", sep="\t", index=False, compression="gzip")
sample_splits.to_csv(step2 / "meta" / "sample_splits_copy.tsv", sep="\t", index=False)
cell_splits.to_csv(step2 / "meta" / "cell_splits_copy.tsv", sep="\t", index=False)

# Summaries
gene_nonzero = np.asarray((adata.X > 0).sum(axis=0)).ravel()
cell_nonzero = np.asarray((adata.X > 0).sum(axis=1)).ravel()

summary_lines = []
summary_lines.append(f"step1_dir\t{step1}")
summary_lines.append(f"step2_dir\t{step2}")
summary_lines.append(f"h5ad\t{out_h5ad}")
summary_lines.append(f"n_cells\t{adata.n_obs}")
summary_lines.append(f"n_genes\t{adata.n_vars}")
summary_lines.append(f"nnz\t{adata.X.nnz}")
summary_lines.append(f"median_genes_per_cell\t{int(np.median(cell_nonzero))}")
summary_lines.append(f"median_cells_per_gene\t{int(np.median(gene_nonzero))}")

if "split" in adata.obs.columns:
    vc = adata.obs["split"].astype(str).value_counts().sort_index()
    for k, v in vc.items():
        summary_lines.append(f"cells_{k}\t{int(v)}")

if "sample_unit" in adata.obs.columns:
    sample_by_split = (
        adata.obs[["sample_unit", "split"]]
        .drop_duplicates()
        .groupby("split")["sample_unit"]
        .nunique()
        .sort_index()
    )
    for k, v in sample_by_split.items():
        summary_lines.append(f"samples_{k}\t{int(v)}")

(step2 / "meta" / "step2_scgpt_h5ad_summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

manifest = {
    "step1_dir": str(step1),
    "step2_dir": str(step2),
    "outputs": {
        "h5ad": str(out_h5ad),
        "cell_metadata_copy": str(step2 / "meta" / "cell_metadata_copy.tsv.gz"),
        "sample_metadata_copy": str(step2 / "meta" / "sample_metadata_copy.tsv.gz"),
        "cell_splits_copy": str(step2 / "meta" / "cell_splits_copy.tsv"),
        "sample_splits_copy": str(step2 / "meta" / "sample_splits_copy.tsv"),
        "summary": str(step2 / "meta" / "step2_scgpt_h5ad_summary.txt"),
    },
}
(step2 / "meta" / "step2_scgpt_h5ad_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
