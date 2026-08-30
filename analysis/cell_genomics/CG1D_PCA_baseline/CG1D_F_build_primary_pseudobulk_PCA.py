import os
import json
import hashlib
import numpy as np
import pandas as pd

from sklearn.decomposition import PCA

ROOT = "/media/user/新增磁碟區1/EBV_virtualcell"

CG1C = os.path.join(
    ROOT,
    "cell_genomics_enhancement",
    "CG1C_locked20_pseudobulk"
)

OUT = os.path.join(
    ROOT,
    "cell_genomics_enhancement",
    "CG1D_PCA_baseline"
)

PB = os.path.join(
    CG1C,
    "CG1C_pseudobulk_log1pCPM_locked20.tsv.gz"
)

GENES = os.path.join(
    OUT,
    "CG1D_E_FINAL_primary_scgpt_matched_host_genes.txt"
)

LOCK = os.path.join(
    ROOT,
    "foundation_model_v2",
    "step6_scgpt_locked_cohort_20260416_152240",
    "tables",
    "scgpt_locked_cohort_manifest.tsv.gz"
)

print("=" * 78)
print("CG1D-F — PRIMARY GLOBAL PSEUDOBULK PCA")
print("=" * 78)

# ----------------------------------------------------------------------
# 1. Load pseudobulk
# ----------------------------------------------------------------------

pb = pd.read_csv(
    PB,
    sep="\t",
    index_col=0
)

pb.index = pb.index.astype(str)
pb.columns = pb.columns.astype(str)

print("\nPSEUDOBULK INPUT")
print("shape genes x samples:", pb.shape)

if pb.shape != (22258, 20):
    raise RuntimeError(
        f"Expected pseudobulk shape (22258,20); found {pb.shape}"
    )

# ----------------------------------------------------------------------
# 2. Load final matched human-gene universe
# ----------------------------------------------------------------------

with open(GENES) as fh:
    genes = [
        line.strip()
        for line in fh
        if line.strip()
    ]

print("\nPRIMARY GENE UNIVERSE")
print("genes:", len(genes))

if len(genes) != 21490:
    raise RuntimeError(
        f"Expected 21490 primary genes; found {len(genes)}"
    )

if len(set(genes)) != len(genes):
    raise RuntimeError(
        "Duplicate genes present in primary gene list."
    )

missing = [
    g for g in genes
    if g not in pb.index
]

if missing:
    raise RuntimeError(
        f"{len(missing)} primary genes are absent from pseudobulk."
    )

# Exact ordered subset
x = pb.loc[genes, :].copy()

print("subset shape genes x samples:", x.shape)

# ----------------------------------------------------------------------
# 3. Verify locked sample identity
# ----------------------------------------------------------------------

lock = pd.read_csv(
    LOCK,
    sep="\t",
    compression="gzip"
)

locked_samples = (
    lock["sample_unit"]
    .astype(str)
    .tolist()
)

if len(locked_samples) != 20:
    raise RuntimeError(
        f"Expected 20 locked samples; found {len(locked_samples)}"
    )

if set(x.columns) != set(locked_samples):
    print("\nPseudobulk only:")
    print(sorted(set(x.columns) - set(locked_samples)))

    print("\nManifest only:")
    print(sorted(set(locked_samples) - set(x.columns)))

    raise RuntimeError(
        "Pseudobulk sample universe does not match locked manifest."
    )

# Reorder to locked manifest order
x = x.loc[:, locked_samples]

print("\nSAMPLE ORDER")
for i, s in enumerate(x.columns, start=1):
    print(f"{i:02d}\t{s}")

# ----------------------------------------------------------------------
# 4. Numerical QC
# ----------------------------------------------------------------------

arr = x.to_numpy(
    dtype=np.float64
).T

# arr = samples x genes

print("\nNUMERICAL QC")
print("matrix shape samples x genes:", arr.shape)

if not np.isfinite(arr).all():
    raise RuntimeError(
        "Non-finite value found in PCA input."
    )

gene_variance = np.var(
    arr,
    axis=0,
    ddof=1
)

n_zero_var = int(
    np.sum(gene_variance == 0)
)

print("zero-variance genes:", n_zero_var)

# Keep all non-zero-variance genes.
#
# PCA cannot gain information from exactly invariant genes,
# and sklearn centers them to zero anyway.
keep = gene_variance > 0

arr_pca = arr[:, keep]

genes_pca = np.asarray(
    genes,
    dtype=object
)[keep]

print(
    "genes entering numerical PCA:",
    arr_pca.shape[1]
)

if arr_pca.shape[1] == 0:
    raise RuntimeError(
        "No variable genes remain."
    )

# ----------------------------------------------------------------------
# 5. PCA
#
# sklearn PCA centers each feature.
# scale=False: genes are NOT standardized to variance = 1.
#
# With 20 samples, maximum non-redundant components = 19.
# ----------------------------------------------------------------------

n_components = min(
    arr_pca.shape[0] - 1,
    arr_pca.shape[1]
)

print("\nPCA PARAMETERS")
print("n_samples:", arr_pca.shape[0])
print("n_genes:", arr_pca.shape[1])
print("n_components:", n_components)
print("feature_centering: YES")
print("feature_unit_variance_scaling: NO")
print("svd_solver: full")

pca = PCA(
    n_components=n_components,
    svd_solver="full"
)

scores = pca.fit_transform(
    arr_pca
)

print("\nPCA COMPLETE")
print("scores shape:", scores.shape)

# ----------------------------------------------------------------------
# 6. Explained variance
# ----------------------------------------------------------------------

pc_names = [
    f"PC{i}"
    for i in range(1, n_components + 1)
]

explained = pd.DataFrame({
    "PC": pc_names,
    "explained_variance":
        pca.explained_variance_,
    "explained_variance_ratio":
        pca.explained_variance_ratio_,
    "cumulative_explained_variance_ratio":
        np.cumsum(
            pca.explained_variance_ratio_
        )
})

print("\nEXPLAINED VARIANCE")
print(
    explained.head(10).to_string(
        index=False
    )
)

print(
    "\nTotal explained by all retained PCs:",
    float(
        pca.explained_variance_ratio_.sum()
    )
)

# ----------------------------------------------------------------------
# 7. Sample score table + metadata
# ----------------------------------------------------------------------

score_df = pd.DataFrame(
    scores,
    columns=pc_names
)

score_df.insert(
    0,
    "sample_unit",
    locked_samples
)

metadata_cols = [
    c for c in [
        "sample_unit",
        "dataset_std",
        "sample_std",
        "donor_std",
        "time_std",
        "condition_std",
        "split",
        "n_cells_used_for_sample"
    ]
    if c in lock.columns
]

meta = lock[
    metadata_cols
].copy()

score_df = meta.merge(
    score_df,
    on="sample_unit",
    how="left",
    validate="one_to_one"
)

# ----------------------------------------------------------------------
# 8. Gene loading table
# ----------------------------------------------------------------------

loadings = pd.DataFrame(
    pca.components_.T,
    index=genes_pca,
    columns=pc_names
)

loadings.index.name = "gene"

# ----------------------------------------------------------------------
# 9. Save gene variance table
# ----------------------------------------------------------------------

gene_qc = pd.DataFrame({
    "gene": genes,
    "variance_across_20_samples":
        gene_variance,
    "nonzero_variance":
        keep
})

# ----------------------------------------------------------------------
# 10. Checksums
# ----------------------------------------------------------------------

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

input_checksums = {
    "pseudobulk_log1pCPM_sha256":
        sha256(PB),
    "primary_gene_list_sha256":
        sha256(GENES),
    "locked_manifest_sha256":
        sha256(LOCK)
}

# ----------------------------------------------------------------------
# 11. Write outputs
# ----------------------------------------------------------------------

scores_out = os.path.join(
    OUT,
    "CG1D_F_primary_PCA_sample_scores.tsv"
)

variance_out = os.path.join(
    OUT,
    "CG1D_F_primary_PCA_explained_variance.tsv"
)

loadings_out = os.path.join(
    OUT,
    "CG1D_F_primary_PCA_gene_loadings.tsv.gz"
)

geneqc_out = os.path.join(
    OUT,
    "CG1D_F_primary_PCA_gene_variance_QC.tsv.gz"
)

summary_out = os.path.join(
    OUT,
    "CG1D_F_primary_PCA_summary.json"
)

score_df.to_csv(
    scores_out,
    sep="\t",
    index=False
)

explained.to_csv(
    variance_out,
    sep="\t",
    index=False
)

loadings.to_csv(
    loadings_out,
    sep="\t",
    compression="gzip"
)

gene_qc.to_csv(
    geneqc_out,
    sep="\t",
    index=False,
    compression="gzip"
)

summary = {
    "input_expression":
        "locked20 pseudobulk log1pCPM",
    "input_samples": 20,
    "input_primary_genes": 21490,
    "zero_variance_genes":
        n_zero_var,
    "genes_used_for_numerical_PCA":
        int(arr_pca.shape[1]),
    "normalization":
        "log1p(count/sample_library_size*1e6)",
    "feature_centering": True,
    "feature_unit_variance_scaling": False,
    "feature_selection":
        "all non-zero-variance genes from the locked 21490-gene scGPT-matched human universe",
    "svd_solver": "full",
    "n_components":
        int(n_components),
    "PC1_explained_variance_ratio":
        float(
            pca.explained_variance_ratio_[0]
        ),
    "PC2_explained_variance_ratio":
        float(
            pca.explained_variance_ratio_[1]
        ),
    "PC1_PC2_cumulative":
        float(
            np.sum(
                pca.explained_variance_ratio_[:2]
            )
        ),
    "PC1_PC5_cumulative":
        float(
            np.sum(
                pca.explained_variance_ratio_[:5]
            )
        ),
    "input_checksums":
        input_checksums
}

with open(summary_out, "w") as fh:
    json.dump(
        summary,
        fh,
        indent=2
    )

# ----------------------------------------------------------------------
# 12. Final verification
# ----------------------------------------------------------------------

reloaded_scores = pd.read_csv(
    scores_out,
    sep="\t"
)

if len(reloaded_scores) != 20:
    raise RuntimeError(
        "Saved PCA score table does not contain 20 samples."
    )

if reloaded_scores["sample_unit"].duplicated().any():
    raise RuntimeError(
        "Duplicate sample units in saved PCA scores."
    )

if not np.isfinite(
    reloaded_scores[pc_names]
    .to_numpy()
).all():
    raise RuntimeError(
        "Non-finite PCA score in output."
    )

print("\nOUTPUTS")
print(scores_out)
print(variance_out)
print(loadings_out)
print(geneqc_out)
print(summary_out)

print("\nFINAL PCA DIMENSIONS")
print(
    f"20 samples x {n_components} PCs"
)

print("\nTOP-LEVEL VARIANCE")
for i in range(
    min(10, n_components)
):
    print(
        f"PC{i+1}: "
        f"{pca.explained_variance_ratio_[i]:.6f}"
    )

print()
print(
    "CG1D_F_PRIMARY_PSEUDOBULK_PCA_PASS"
)
