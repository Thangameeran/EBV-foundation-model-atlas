from pathlib import Path
import hashlib
import json

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp


ROOT = Path("/mnt/EBV_Data_2TB/EBV_virtualcell")

FM = ROOT / "foundation_model_v2"
CE = ROOT / "cell_genomics_enhancement"

OUT = (
    CE
    / "CG2E_C_GSE282400_Geneformer_PCA"
)

GFROOT = OUT / "geneformer"

EXT = (
    CE
    / "CG2D_D4_GSE282400_harmonized_raw_matrices"
    / "CG2D_D4_GSE282400_locked21490_host_raw_counts.h5ad"
)

GF_SOURCE = (
    FM
    / "step11_geneformer_ensembl_map_20260416_160829"
    / "prepared"
    / "geneformer_locked_ensembl_ready.h5ad"
)


def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as fh:
        for chunk in iter(
            lambda: fh.read(1024 * 1024),
            b""
        ):
            h.update(chunk)

    return h.hexdigest()


print("=" * 78)
print("CG2E-C — BUILD SOURCE-LOCKED EXTERNAL GENEFORMER INPUT")
print("=" * 78)


# ======================================================================
# 1. EXTERNAL LOCKED HOST MATRIX
# ======================================================================

A = ad.read_h5ad(
    EXT
)

print()
print("EXTERNAL MATRIX")
print("shape:", A.shape)


if A.shape != (40097, 21490):
    raise RuntimeError(
        f"Unexpected D4 matrix shape: {A.shape}"
    )


if not sp.issparse(A.X):
    raise RuntimeError(
        "Expected sparse raw-count matrix"
    )


A.X = A.X.tocsr()


if A.X.nnz:

    if A.X.data.min() < 0:
        raise RuntimeError(
            "Negative counts detected"
        )

    if not np.allclose(
        A.X.data,
        np.rint(A.X.data)
    ):
        raise RuntimeError(
            "External D4 matrix is not integer-valued raw counts"
        )


external_symbols = (
    A.var_names
    .astype(str)
    .to_numpy()
)


if len(set(external_symbols)) != 21490:
    raise RuntimeError(
        "D4 external gene symbols are not unique"
    )


if "sample_unit" not in A.obs.columns:
    raise RuntimeError(
        "sample_unit missing"
    )


print(
    "unique external genes:",
    len(set(external_symbols))
)

print(
    "sample units:",
    A.obs["sample_unit"].astype(str).nunique()
)


if (
    A.obs["sample_unit"]
    .astype(str)
    .nunique()
    != 7
):
    raise RuntimeError(
        "Expected 7 GSE282400 sample units"
    )


print(
    "EXTERNAL_D4_RAW_COUNTS_PASS"
)


# ======================================================================
# 2. HISTORICAL SOURCE GENEFORMER FEATURE DEFINITION
# ======================================================================

GFS = ad.read_h5ad(
    GF_SOURCE,
    backed="r"
)

print()
print("HISTORICAL GENEFORMER SOURCE")
print("shape:", GFS.shape)


if GFS.n_vars != 20842:
    raise RuntimeError(
        f"Historical Geneformer feature count changed: {GFS.n_vars}"
    )


source_symbols = (
    GFS.var_names
    .astype(str)
    .to_numpy()
)


if "ensembl_id" not in GFS.var.columns:
    raise RuntimeError(
        "Historical source Geneformer ensembl_id missing"
    )


source_ensg = (
    GFS.var["ensembl_id"]
    .astype(str)
    .to_numpy()
)


try:
    GFS.file.close()
except Exception:
    pass


if len(set(source_symbols)) != 20842:
    raise RuntimeError(
        "Historical Geneformer symbols are not unique"
    )


if len(set(source_ensg)) != 20842:
    raise RuntimeError(
        "Historical Geneformer Ensembl IDs are not unique"
    )


# ======================================================================
# 3. APPLY THE FROZEN SOURCE FEATURE MAP TO GSE282400
# ======================================================================

external_index = {
    symbol: i
    for i, symbol in enumerate(external_symbols)
}


present_mask = np.array(
    [
        symbol in external_index
        for symbol in source_symbols
    ],
    dtype=bool
)


n_present = int(
    present_mask.sum()
)

n_absent = int(
    (~present_mask).sum()
)


print()
print("SOURCE-DEFINED FEATURE TRANSFER")
print(
    "Historical Geneformer genes:",
    len(source_symbols)
)
print(
    "Present in external locked 21490:",
    n_present
)
print(
    "Absent from external locked 21490:",
    n_absent
)
print(
    "coverage:",
    round(
        100.0 * n_present / len(source_symbols),
        4
    ),
    "%"
)


# Build a 40097 x 20842 matrix in the EXACT historical
# Geneformer feature order.
#
# Features unavailable in the locked external host universe stay zero.
#
# This makes no external mapping choices and preserves a fixed source basis.

rows = []
cols = []

for target_col, symbol in enumerate(
    source_symbols
):

    source_col = external_index.get(
        symbol
    )

    if source_col is not None:

        rows.append(
            source_col
        )

        cols.append(
            target_col
        )


projection = sp.coo_matrix(
    (
        np.ones(
            len(rows),
            dtype=np.int8
        ),
        (
            np.asarray(
                rows,
                dtype=np.int64
            ),
            np.asarray(
                cols,
                dtype=np.int64
            ),
        )
    ),
    shape=(
        A.n_vars,
        len(source_symbols)
    )
).tocsr()


Xgf = (
    A.X @ projection
).tocsr()


if Xgf.shape != (
    40097,
    20842
):
    raise RuntimeError(
        f"Projected Geneformer matrix shape incorrect: {Xgf.shape}"
    )


# ======================================================================
# 4. OBS METADATA FOR OFFICIAL GENEFORMER TOKENIZER
# ======================================================================

obs = A.obs.copy()

obs["sample_unit"] = (
    obs["sample_unit"]
    .astype(str)
)

obs["split"] = "external"
obs["dataset_std"] = "GSE282400"

obs["sample_std"] = (
    obs["sample_unit"]
    .astype(str)
)


if "day" in obs.columns:

    obs["time_std"] = (
        "day_"
        + obs["day"]
        .astype(str)
    )

else:

    obs["time_std"] = (
        "not_reported"
    )


if "genotype" in obs.columns:

    obs["condition_std"] = (
        obs["genotype"]
        .astype(str)
    )

else:

    obs["condition_std"] = (
        "not_reported"
    )


obs["donor_std"] = "not_reported"
obs["batch_std"] = "not_reported"


# Geneformer tokenizer requires n_counts.
#
# D4 is the frozen 21,490-gene host universe.
# A cell-wide multiplicative normalization factor does not change
# Geneformer's within-cell rank ordering of genes, so using the
# total over this locked source-defined host universe does not
# introduce a target-dependent feature choice.

n_counts = np.asarray(
    A.X.sum(axis=1)
).ravel()


if np.any(
    n_counts <= 0
):
    raise RuntimeError(
        "Zero-count cell detected in external D4 matrix"
    )


obs["n_counts"] = n_counts
obs["filter_pass"] = 1

obs.index.name = "obs_index"


# ======================================================================
# 5. FIXED HISTORICAL GENEFORMER VAR
# ======================================================================

var = pd.DataFrame(
    {
        "ensembl_id":
            source_ensg,

        "source_gene_symbol":
            source_symbols,

        "present_in_external_locked21490":
            present_mask,
    },
    index=pd.Index(
        source_symbols,
        name="gene_name"
    )
)


GF = ad.AnnData(
    X=Xgf,
    obs=obs,
    var=var
)


GF.layers["counts"] = (
    GF.X.copy()
)


out_h5ad = (
    GFROOT
    / "input"
    / "GSE282400_source_locked_Geneformer_input.h5ad"
)


GF.write_h5ad(
    out_h5ad,
    compression="gzip"
)


# ======================================================================
# 6. SEVEN-SAMPLE MANIFEST FOR HISTORICAL STEP13
# ======================================================================

manifest_cols = [
    "sample_unit",
    "split",
    "dataset_std",
    "sample_std",
    "donor_std",
    "time_std",
    "condition_std",
    "batch_std",
]


manifest = (
    obs[
        manifest_cols
    ]
    .drop_duplicates(
        subset=[
            "sample_unit"
        ]
    )
    .sort_values(
        "sample_unit"
    )
    .reset_index(
        drop=True
    )
)


if len(manifest) != 7:
    raise RuntimeError(
        f"Expected 7 manifest rows; found {len(manifest)}"
    )


manifest_path = (
    GFROOT
    / "refs"
    / "scgpt_locked_cohort_manifest.tsv.gz"
)


manifest.to_csv(
    manifest_path,
    sep="\t",
    index=False,
    compression="gzip"
)


# ======================================================================
# 7. SOURCE-TRANSFER AUDIT TABLE
# ======================================================================

audit = pd.DataFrame(
    {
        "source_gene_symbol":
            source_symbols,

        "source_ensembl_id":
            source_ensg,

        "present_in_external_locked21490":
            present_mask,
    }
)


audit.to_csv(
    GFROOT
    / "meta"
    / "CG2E_C_Geneformer_source_feature_transfer.tsv.gz",
    sep="\t",
    index=False,
    compression="gzip"
)


summary = {
    "status":
        "PASS",

    "dataset":
        "GSE282400",

    "cells":
        40097,

    "external_locked_host_genes":
        21490,

    "historical_geneformer_features":
        20842,

    "historical_features_present_external":
        n_present,

    "historical_features_absent_external":
        n_absent,

    "historical_feature_transfer_pct":
        100.0
        * n_present
        / 20842,

    "feature_mapping":
        (
            "Frozen historical Geneformer source symbols "
            "and Ensembl IDs; no external remapping."
        ),

    "raw_counts":
        True,

    "training":
        False,

    "fine_tuning":
        False,

    "external_parameter_tuning":
        False,

    "input_h5ad":
        str(out_h5ad),

    "input_h5ad_sha256":
        sha256(out_h5ad),

    "external_D4_sha256":
        sha256(EXT),

    "historical_Geneformer_source_h5ad_sha256":
        sha256(GF_SOURCE),
}


with open(
    GFROOT
    / "meta"
    / "CG2E_C_Geneformer_input_summary.json",
    "w"
) as fh:

    json.dump(
        summary,
        fh,
        indent=2
    )


print()
print("FINAL GENEFORMER INPUT")
print("shape:", GF.shape)
print(
    "samples:",
    manifest["sample_unit"].nunique()
)
print(
    "nonzero cells:",
    int(
        np.sum(
            np.asarray(
                GF.X.sum(axis=1)
            ).ravel()
            > 0
        )
    )
)


print()
print(
    manifest.to_string(
        index=False
    )
)


print()
print("=" * 78)
print("CG2E_C_SOURCE_LOCKED_GENEFORMER_INPUT_PASS")
print("=" * 78)
