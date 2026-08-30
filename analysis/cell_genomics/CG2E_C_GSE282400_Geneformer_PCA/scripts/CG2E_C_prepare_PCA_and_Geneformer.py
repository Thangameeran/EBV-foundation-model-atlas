from pathlib import Path
import gzip
import json
import re
import hashlib

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp


ROOT = Path("/mnt/EBV_Data_2TB/EBV_virtualcell")
FM = ROOT / "foundation_model_v2"
CE = ROOT / "cell_genomics_enhancement"

OUT = CE / "CG2E_C_GSE282400_Geneformer_PCA"
GFROOT = OUT / "geneformer"

EXT_LOCK = (
    CE
    / "CG2D_D4_GSE282400_harmonized_raw_matrices"
    / "CG2D_D4_GSE282400_locked21490_host_raw_counts.h5ad"
)

EXT_FULL = (
    CE
    / "CG2D_C_GSE282400_primary_QC_lock"
    / "CG2D_C_GSE282400_primary_QC_raw_counts.h5ad"
)

STEP2 = (
    FM
    / "step2_scgpt_h5ad_build_20260416_140235"
    / "h5ad"
    / "atlas_scgpt_input.h5ad"
)

GF_SOURCE = (
    FM
    / "step11_geneformer_ensembl_map_20260416_160829"
    / "prepared"
    / "geneformer_locked_ensembl_ready.h5ad"
)

PCA = CE / "CG1D_PCA_baseline"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def choose_symbol_vector(var, targets, description):
    targets = set(map(str, targets))

    candidates = []

    v = pd.Series(
        var.index.astype(str),
        index=var.index,
        dtype=str
    )
    candidates.append(("var_names", v))

    for col in var.columns:
        try:
            s = var[col].fillna("").astype(str)
        except Exception:
            continue
        candidates.append((str(col), s))

    scored = []

    for name, s in candidates:
        overlap = int(s.isin(targets).sum())
        scored.append((overlap, name, s))

    scored.sort(
        key=lambda x: x[0],
        reverse=True
    )

    overlap, name, s = scored[0]

    print(
        f"{description} symbol source:",
        name,
        "overlap=",
        overlap
    )

    if overlap == 0:
        raise RuntimeError(
            f"Unable to identify gene-symbol field for {description}"
        )

    return s.astype(str).to_numpy(), name, overlap


print("=" * 78)
print("CG2E-C PREPARATION")
print("=" * 78)


# ======================================================================
# PART A — SOURCE-DEFINED PCA PROJECTION
# ======================================================================

print()
print("=" * 78)
print("PART A — SOURCE-DEFINED PCA")
print("=" * 78)

loadings_path = (
    PCA
    / "CG1D_F_primary_PCA_gene_loadings.tsv.gz"
)

qc_path = (
    PCA
    / "CG1D_F_primary_PCA_gene_variance_QC.tsv.gz"
)

scores_path = (
    PCA
    / "CG1D_F_primary_PCA_sample_scores.tsv"
)

LDF = pd.read_csv(
    loadings_path,
    sep="\t"
)

pc_cols = [
    c
    for c in LDF.columns
    if re.fullmatch(r"PC\d+", str(c))
]

pc_cols = sorted(
    pc_cols,
    key=lambda x: int(str(x)[2:])
)

if not pc_cols:
    raise RuntimeError(
        "No PC columns detected in Stage-1 loadings"
    )

non_pc = [
    c for c in LDF.columns
    if c not in pc_cols
]

if not non_pc:
    raise RuntimeError(
        "No gene identifier column in PCA loadings"
    )

gene_col = non_pc[0]

genes = (
    LDF[gene_col]
    .astype(str)
    .to_numpy()
)

loadings = (
    LDF[pc_cols]
    .to_numpy(dtype=np.float64)
)

print("PCA loading genes:", len(genes))
print("PCA dimensions:", len(pc_cols))
print("Gene column:", gene_col)


# ----------------------------------------------------------------------
# Recover Stage-1 centering vector.
# Prefer an explicitly recorded mean in the Stage-1 variance-QC artifact.
# ----------------------------------------------------------------------

Q = pd.read_csv(
    qc_path,
    sep="\t"
)

q_gene_candidates = [
    c
    for c in Q.columns
    if (
        Q[c].astype(str).isin(set(genes)).sum()
        > 0.8 * len(genes)
    )
]

mean_candidates = [
    c
    for c in Q.columns
    if "mean" in str(c).lower()
    and pd.api.types.is_numeric_dtype(Q[c])
]

source_center = None
center_source = None

if q_gene_candidates and mean_candidates:

    qg = q_gene_candidates[0]

    for mc in mean_candidates:

        tmp = (
            pd.DataFrame({"gene": genes})
            .merge(
                Q[[qg, mc]].rename(
                    columns={
                        qg: "gene",
                        mc: "center"
                    }
                ),
                on="gene",
                how="left",
                validate="one_to_one"
            )
        )

        if tmp["center"].notna().all():
            source_center = (
                tmp["center"]
                .to_numpy(dtype=np.float64)
            )
            center_source = (
                f"{qc_path.name}:{mc}"
            )
            break


# ----------------------------------------------------------------------
# Fallback: recover the exact source log1pCPM matrix and derive the center.
# ----------------------------------------------------------------------

source_matrix_file = None
source_matrix_mode = None
source_matrix_sample_labels = None
source_matrix = None

if source_center is None:

    print(
        "No explicit PCA center column detected; "
        "recovering it from locked Stage-1 pseudobulk."
    )

    roots = [
        CE / "CG1C_locked20_pseudobulk",
        ROOT / "pseudobulk_v1",
    ]

    files = []

    for r in roots:
        if r.exists():
            for pattern in [
                "*.tsv",
                "*.tsv.gz",
                "*.csv",
                "*.csv.gz",
            ]:
                files.extend(
                    r.rglob(pattern)
                )

    def priority(path):
        n = path.name.lower()
        score = 0
        if "log1pcpm" in n:
            score += 100
        if "log1p" in n:
            score += 50
        if "pseudobulk" in n:
            score += 20
        if "locked20" in n:
            score += 10
        return -score

    files = sorted(
        set(files),
        key=priority
    )

    gene_set = set(genes)

    for path in files:

        try:
            sep = "," if ".csv" in path.name else "\t"
            df = pd.read_csv(
                path,
                sep=sep
            )
        except Exception:
            continue

        # Wide: samples x genes.
        overlap_cols = [
            c for c in df.columns
            if str(c) in gene_set
        ]

        if len(overlap_cols) >= 0.95 * len(genes):

            missing = [
                g for g in genes
                if g not in df.columns
            ]

            if missing:
                continue

            X = df[list(genes)].to_numpy(
                dtype=np.float64
            )

            label_col = None

            for c in [
                "sample_unit",
                "sample",
                "sample_std",
            ]:
                if c in df.columns:
                    label_col = c
                    break

            labels = (
                df[label_col].astype(str).to_numpy()
                if label_col
                else np.arange(len(df)).astype(str)
            )

            source_matrix_file = path
            source_matrix = X
            source_matrix_sample_labels = labels
            break

        # Long/transposed: genes x samples.
        for gc in list(df.columns[:5]):

            vals = df[gc].astype(str)

            overlap = vals.isin(gene_set).sum()

            if overlap >= 0.95 * len(genes):

                tmp = (
                    df.set_index(gc)
                    .reindex(genes)
                )

                numeric = tmp.select_dtypes(
                    include=[np.number]
                )

                if numeric.shape[0] != len(genes):
                    continue

                if numeric.shape[1] < 15:
                    continue

                source_matrix = (
                    numeric.to_numpy(dtype=np.float64).T
                )

                source_matrix_sample_labels = (
                    numeric.columns.astype(str).to_numpy()
                )

                source_matrix_file = path
                break

        if source_matrix is not None:
            break


    if source_matrix is None:
        raise RuntimeError(
            "Could not recover Stage-1 source matrix needed "
            "to reconstruct the PCA center."
        )


    source_center = source_matrix.mean(
        axis=0
    )

    center_source = str(
        source_matrix_file
    )

    source_matrix_mode = "as_stored"


print("PCA center source:", center_source)


# ----------------------------------------------------------------------
# External GSE282400 sample-level pseudobulk.
# ----------------------------------------------------------------------

A = ad.read_h5ad(
    EXT_LOCK
)

if A.shape != (40097, 21490):
    raise RuntimeError(
        f"Unexpected external locked matrix shape: {A.shape}"
    )

if not sp.issparse(A.X):
    raise RuntimeError(
        "External PCA input is expected to be sparse raw counts"
    )

A.X = A.X.tocsr()

if "sample_unit" not in A.obs.columns:
    raise RuntimeError(
        "sample_unit missing from GSE282400"
    )

locked_gene_names = (
    A.var_names
    .astype(str)
    .to_numpy()
)

gene_to_idx = {
    g: i
    for i, g in enumerate(locked_gene_names)
}

missing = [
    g for g in genes
    if g not in gene_to_idx
]

if missing:
    raise RuntimeError(
        f"{len(missing)} PCA-loading genes absent from "
        "locked 21490 external universe"
    )

pca_idx = np.array(
    [
        gene_to_idx[g]
        for g in genes
    ],
    dtype=int
)

sample_units = pd.unique(
    A.obs["sample_unit"].astype(str)
)

records = []

for sample in sample_units:

    rows = np.where(
        A.obs["sample_unit"]
        .astype(str)
        .to_numpy()
        == sample
    )[0]

    counts_all = np.asarray(
        A.X[rows].sum(axis=0)
    ).ravel().astype(np.float64)

    libsize = float(
        counts_all.sum()
    )

    if libsize <= 0:
        raise RuntimeError(
            f"Zero pseudobulk library size: {sample}"
        )

    log1pcpm = np.log1p(
        counts_all / libsize * 1_000_000.0
    )

    x = log1pcpm[
        pca_idx
    ]

    score = (
        x - source_center
    ) @ loadings

    rec = {
        "sample_unit": sample,
        "n_cells": int(len(rows)),
        "pseudobulk_library_size": libsize,
    }

    for j, pc in enumerate(pc_cols):
        rec[pc] = float(score[j])

    records.append(rec)


P = pd.DataFrame.from_records(
    records
)

if len(P) != 7:
    raise RuntimeError(
        f"Expected 7 PCA sample scores, found {len(P)}"
    )


# Add verified sample-constant metadata.
for col in [
    "gsm",
    "day",
    "genotype",
    "infection_state",
    "primary_role",
]:
    if col in A.obs.columns:

        audit = (
            A.obs
            .assign(
                sample_unit=A.obs["sample_unit"].astype(str)
            )
            .groupby(
                "sample_unit",
                observed=True
            )[col]
            .nunique(dropna=False)
        )

        if (audit > 1).any():
            raise RuntimeError(
                f"{col} is not sample-constant"
            )

        meta = (
            A.obs[
                ["sample_unit", col]
            ]
            .assign(
                sample_unit=lambda x:
                    x["sample_unit"].astype(str)
            )
            .drop_duplicates("sample_unit")
        )

        P = P.merge(
            meta,
            on="sample_unit",
            how="left",
            validate="one_to_one"
        )


pca_out = (
    OUT
    / "pca"
    / "GSE282400_source_projected_PCA_sample_scores.tsv"
)

P.to_csv(
    pca_out,
    sep="\t",
    index=False
)

print()
print("PCA OUTPUT")
print(P.to_string(index=False))

print()
print(
    "SOURCE_DEFINED_PCA_EXTERNAL_PROJECTION_PASS"
)


# ======================================================================
# PART B — SOURCE-LOCKED GENEFORMER INPUT
# ======================================================================

print()
print("=" * 78)
print("PART B — SOURCE-LOCKED GENEFORMER INPUT")
print("=" * 78)


# Original 22,258 source-gene universe.
S0 = ad.read_h5ad(
    STEP2,
    backed="r"
)

source_step2_symbols = (
    S0.var_names
    .astype(str)
    .to_numpy()
)

try:
    S0.file.close()
except Exception:
    pass


# Historical final 20,842 Geneformer features.
GF = ad.read_h5ad(
    GF_SOURCE,
    backed="r"
)

gf_var = GF.var.copy()

if "ensembl_id" not in gf_var.columns:
    raise RuntimeError(
        "Historical Geneformer source H5AD lacks ensembl_id"
    )

gf_ensg = (
    gf_var["ensembl_id"]
    .astype(str)
    .to_numpy()
)


# Determine historical source symbols using the field with maximal
# overlap to the original 22,258 source symbols.
gf_symbols, gf_symbol_source, gf_overlap = (
    choose_symbol_vector(
        gf_var,
        source_step2_symbols,
        "historical Geneformer"
    )
)

try:
    GF.file.close()
except Exception:
    pass


if len(gf_symbols) != 20842:
    raise RuntimeError(
        f"Expected historical 20842 Geneformer features; "
        f"found {len(gf_symbols)}"
    )

if len(set(gf_ensg)) != len(gf_ensg):
    raise RuntimeError(
        "Historical Geneformer Ensembl IDs are not unique"
    )


# Load external primary-QC full matrix.
E = ad.read_h5ad(
    EXT_FULL
)

if E.n_obs != 40097:
    raise RuntimeError(
        f"Expected 40097 external cells; found {E.n_obs}"
    )


# D4 metadata/order is authoritative.
if not np.array_equal(
    E.obs_names.astype(str).to_numpy(),
    A.obs_names.astype(str).to_numpy()
):
    raise RuntimeError(
        "CG2D-C and CG2D-D4 cell order mismatch"
    )


# Detect external gene-symbol annotation by maximal overlap
# with the original Stage-1 source gene universe.
ext_symbols, ext_symbol_source, ext_overlap = (
    choose_symbol_vector(
        E.var,
        source_step2_symbols,
        "GSE282400 full matrix"
    )
)

print(
    "External/source symbol overlap:",
    ext_overlap,
    "/",
    len(source_step2_symbols)
)


# Build source-defined Geneformer feature matrix.
gf_index = {
    s: i
    for i, s in enumerate(gf_symbols)
}

map_rows = []
map_cols = []

for j, symbol in enumerate(ext_symbols):

    k = gf_index.get(
        str(symbol)
    )

    if k is not None:
        map_rows.append(j)
        map_cols.append(k)


M = sp.coo_matrix(
    (
        np.ones(
            len(map_rows),
            dtype=np.float32
        ),
        (
            np.asarray(map_rows),
            np.asarray(map_cols),
        )
    ),
    shape=(
        E.n_vars,
        len(gf_symbols)
    )
).tocsr()


X = (
    E.X.tocsr()
    if sp.issparse(E.X)
    else sp.csr_matrix(E.X)
)

Xgf = (
    X @ M
).tocsr()


# Historical n_counts analogue:
# count only features from the original 22,258 source universe.
source_universe = set(
    source_step2_symbols
)

count_mask = np.fromiter(
    (
        str(s) in source_universe
        for s in ext_symbols
    ),
    dtype=bool,
    count=len(ext_symbols)
)

n_counts = np.asarray(
    X[:, count_mask].sum(axis=1)
).ravel()


obs = A.obs.copy()

obs["sample_unit"] = (
    obs["sample_unit"].astype(str)
)

obs["split"] = "external"
obs["dataset_std"] = "GSE282400"
obs["sample_std"] = obs["sample_unit"]

if "day" in obs.columns:
    obs["time_std"] = (
        "day_" + obs["day"].astype(str)
    )
else:
    obs["time_std"] = "not_reported"

if "genotype" in obs.columns:
    obs["condition_std"] = (
        obs["genotype"].astype(str)
    )
else:
    obs["condition_std"] = "not_reported"

obs["donor_std"] = "not_reported"
obs["batch_std"] = "not_reported"

obs["n_counts"] = n_counts
obs["filter_pass"] = 1

obs.index.name = "obs_index"


var = pd.DataFrame(
    {
        "ensembl_id": gf_ensg,
        "source_gene_symbol": gf_symbols,
    },
    index=pd.Index(
        gf_symbols,
        name="gene_name"
    )
)


G = ad.AnnData(
    X=Xgf,
    obs=obs,
    var=var
)

G.layers["counts"] = G.X.copy()


gf_input = (
    GFROOT
    / "input"
    / "GSE282400_source_locked_Geneformer_input.h5ad"
)

G.write_h5ad(
    gf_input,
    compression="gzip"
)


print(
    "Geneformer input shape:",
    G.shape
)

print(
    "Geneformer nonzero cells:",
    int(
        np.sum(
            np.asarray(
                G.X.sum(axis=1)
            ).ravel()
            > 0
        )
    )
)

if G.n_obs != 40097:
    raise RuntimeError(
        "Geneformer cell count mismatch"
    )

if G.n_vars != 20842:
    raise RuntimeError(
        "Geneformer source feature count mismatch"
    )


# External seven-sample manifest expected by the historical Step13 script.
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
    obs[manifest_cols]
    .reset_index(drop=True)
    .drop_duplicates(
        subset=["sample_unit"]
    )
    .sort_values(
        "sample_unit"
    )
    .reset_index(drop=True)
)

if len(manifest) != 7:
    raise RuntimeError(
        f"Expected 7 external Geneformer samples; "
        f"found {len(manifest)}"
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


prep_summary = {
    "status": "PASS",
    "external_dataset": "GSE282400",
    "cells": 40097,
    "pca_projection_rows": 7,
    "pca_dimensions": len(pc_cols),
    "pca_source_center": center_source,
    "pca_source_loadings_sha256": sha256(loadings_path),
    "geneformer_source_feature_count": 20842,
    "geneformer_source_symbol_field": gf_symbol_source,
    "geneformer_external_symbol_field": ext_symbol_source,
    "geneformer_input_shape": [40097, 20842],
    "geneformer_training": False,
    "pca_fitted_on_external_data": False,
    "external_parameter_tuning": False,
}

with open(
    OUT
    / "meta"
    / "CG2E_C_preparation_summary.json",
    "w"
) as fh:
    json.dump(
        prep_summary,
        fh,
        indent=2
    )


print()
print(
    "SOURCE_LOCKED_GENEFORMER_INPUT_PASS"
)

print()
print("=" * 78)
print("CG2E_C_PREPARATION_PASS")
print("=" * 78)
