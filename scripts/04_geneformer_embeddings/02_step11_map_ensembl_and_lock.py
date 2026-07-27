import json
import pathlib
import re

import anndata as ad
import mygene
import numpy as np
import pandas as pd
import scipy.sparse as sp

root = pathlib.Path(__file__).resolve().parents[1]

h5ad_path = root / "refs" / "geneformer_pretoken_input.h5ad"
locked_path = root / "refs" / "scgpt_locked_cohort_manifest.tsv.gz"

adata = ad.read_h5ad(h5ad_path)
locked = pd.read_csv(locked_path, sep="\t", compression="gzip")

obs = adata.obs.copy()
var = adata.var.copy()

for df in (obs, var, locked):
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].fillna("").astype(str)

if "sample_unit" not in obs.columns:
    raise ValueError("sample_unit not found in h5ad obs")
if "sample_unit" not in locked.columns:
    raise ValueError("sample_unit not found in locked cohort manifest")

locked_samples = set(locked["sample_unit"].astype(str))
adata = adata[adata.obs["sample_unit"].astype(str).isin(locked_samples)].copy()

X = adata.X
if sp.issparse(X):
    X = X.tocsr()
    n_counts = np.asarray(X.sum(axis=1)).ravel()
    gene_nnz = np.asarray(X.getnnz(axis=0)).ravel()
    gene_sum = np.asarray(X.sum(axis=0)).ravel()
else:
    X = np.asarray(X)
    n_counts = X.sum(axis=1)
    gene_nnz = np.count_nonzero(X, axis=0)
    gene_sum = X.sum(axis=0)

adata.obs["n_counts"] = n_counts.astype(float)
adata = adata[adata.obs["n_counts"].to_numpy() > 0].copy()
adata.obs["filter_pass"] = 1

X = adata.X
if sp.issparse(X):
    X = X.tocsr()
    gene_nnz = np.asarray(X.getnnz(axis=0)).ravel()
    gene_sum = np.asarray(X.sum(axis=0)).ravel()
else:
    X = np.asarray(X)
    gene_nnz = np.count_nonzero(X, axis=0)
    gene_sum = X.sum(axis=0)

var = adata.var.copy()
var["var_name"] = adata.var_names.astype(str)

if "gene_symbol" in var.columns:
    symbols = var["gene_symbol"].astype(str)
else:
    symbols = var["var_name"].astype(str)

symbols = symbols.str.replace(r"\.[0-9]+$", "", regex=True).str.strip()
var["gene_symbol_for_mapping"] = symbols

ensg_pat = re.compile(r"^ENSG[0-9]+(?:\.[0-9]+)?$")

already_ensg = var["gene_symbol_for_mapping"].str.match(ensg_pat)
var["ensembl_id"] = ""

if already_ensg.any():
    var.loc[already_ensg, "ensembl_id"] = var.loc[already_ensg, "gene_symbol_for_mapping"]

to_query = sorted(set(
    s for s in var.loc[~already_ensg, "gene_symbol_for_mapping"].astype(str)
    if s and s != "nan" and s != "NA"
))

mg = mygene.MyGeneInfo()
res = mg.querymany(
    to_query,
    scopes="symbol,alias,prev_symbol",
    fields="ensembl.gene,symbol,name,taxid",
    species="human",
    as_dataframe=False,
    returnall=False,
    verbose=False
)

mapping = {}
for rec in res:
    q = str(rec.get("query", "")).strip()
    if not q:
        continue
    ensg = None
    ens = rec.get("ensembl", None)
    if isinstance(ens, dict):
        g = ens.get("gene", None)
        if isinstance(g, str) and g.startswith("ENSG"):
            ensg = g
    elif isinstance(ens, list):
        genes = []
        for x in ens:
            if isinstance(x, dict):
                g = x.get("gene", None)
                if isinstance(g, str) and g.startswith("ENSG"):
                    genes.append(g)
        if genes:
            ensg = sorted(set(genes))[0]
    if ensg is not None and q not in mapping:
        mapping[q] = ensg

map_series = var["gene_symbol_for_mapping"].map(mapping)
mask_fill = var["ensembl_id"].eq("") & map_series.notna()
var.loc[mask_fill, "ensembl_id"] = map_series.loc[mask_fill].astype(str)

var["gene_nnz"] = gene_nnz
var["gene_sum"] = gene_sum

mapped_mask = var["ensembl_id"].astype(str).str.match(ensg_pat)
mapped = var.loc[mapped_mask].copy()

mapped = mapped.sort_values(
    ["ensembl_id", "gene_nnz", "gene_sum", "var_name"],
    ascending=[True, False, False, True]
)
mapped["keep_rank"] = mapped.groupby("ensembl_id").cumcount() + 1
keep_var_names = mapped.loc[mapped["keep_rank"] == 1, "var_name"].astype(str).tolist()

adata.var = var
adata = adata[:, adata.var["var_name"].astype(str).isin(keep_var_names)].copy()

adata.var = adata.var.copy()
adata.var["ensembl_id"] = adata.var["ensembl_id"].astype(str)

adata = adata[:, adata.var["ensembl_id"].astype(str).str.match(ensg_pat)].copy()

if adata.var["ensembl_id"].duplicated().any():
    raise ValueError("Duplicate ensembl_id values remain after collapsing")

final_path = root / "prepared" / "geneformer_locked_ensembl_ready.h5ad"
adata.write_h5ad(final_path, compression="gzip")

mapping_table = var[["var_name", "gene_symbol_for_mapping", "ensembl_id", "gene_nnz", "gene_sum"]].copy()
mapping_table.to_csv(root / "tables" / "gene_symbol_to_ensembl_mapping.tsv.gz", sep="\t", index=False, compression="gzip")

unmapped = var.loc[~mapped_mask, ["var_name", "gene_symbol_for_mapping", "gene_nnz", "gene_sum"]].copy()
unmapped.to_csv(root / "tables" / "unmapped_genes.tsv", sep="\t", index=False)

summary = {
    "n_cells_after_locked_subset": int(len(obs.loc[obs["sample_unit"].astype(str).isin(locked_samples)])) if "sample_unit" in obs.columns else None,
    "n_cells_final_nonzero_locked": int(adata.n_obs),
    "n_genes_input": int(len(var)),
    "n_query_symbols": int(len(to_query)),
    "n_genes_mapped_to_ensembl_before_dedup": int(mapped_mask.sum()),
    "n_unmapped_genes": int((~mapped_mask).sum()),
    "n_duplicate_ensembl_collapsed": int(mapped.loc[mapped["keep_rank"] > 1].shape[0]),
    "n_genes_final_unique_ensembl": int(adata.n_vars),
    "pct_genes_mapped_before_dedup": round(100.0 * float(mapped_mask.sum()) / max(1, len(var)), 4),
    "final_h5ad": str(final_path),
}

(root / "meta" / "step11_geneformer_ensembl_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

with open(root / "meta" / "step11_geneformer_ensembl_summary.txt", "w", encoding="utf-8") as fh:
    for k, v in summary.items():
        fh.write(f"{k}\t{v}\n")
