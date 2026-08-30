from pathlib import Path
import json
import re

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp


ROOT = Path("/mnt/EBV_Data_2TB/EBV_virtualcell")
TRACE = ROOT / "TRACE_GW_STAGE1_20260813"

OUT = (
    TRACE
    / "02_embeddings"
    / "PCA_locked_source_basis"
)
OUT.mkdir(parents=True, exist_ok=True)


# ============================================================
# INPUTS
# ============================================================

LOADINGS = (
    ROOT
    / "cell_genomics_enhancement"
    / "CG1D_PCA_baseline"
    / "CG1D_F_primary_PCA_gene_loadings.tsv.gz"
)

SOURCE_RAW = (
    ROOT
    / "foundation_model_v2"
    / "step2_scgpt_h5ad_build_20260416_140235"
    / "h5ad"
    / "atlas_scgpt_input.h5ad"
)

SOURCE_LOCKED = (
    ROOT
    / "foundation_model_v2"
    / "step4_scgpt_frozen_embeddings_20260416_150841"
    / "embeddings"
    / "atlas_scgpt_frozen_embeddings_only.h5ad"
)

EXTERNAL_RAW = (
    ROOT
    / "cell_genomics_enhancement"
    / "CG2D_D4_GSE282400_harmonized_raw_matrices"
    / "CG2D_D4_GSE282400_locked21490_host_raw_counts.h5ad"
)

EXTERNAL_LOCKED = (
    ROOT
    / "cell_genomics_enhancement"
    / "CG2E_B_GSE282400_frozen_scGPT"
    / "primary_seed1701"
    / "embeddings"
    / "atlas_scgpt_frozen_embeddings_only.h5ad"
)


# ============================================================
# LOCKED PCA BASIS
# ============================================================

L = pd.read_csv(
    LOADINGS,
    sep="\t"
)

pc_cols = sorted(
    [
        c for c in L.columns
        if re.fullmatch(r"PC\d+", str(c))
    ],
    key=lambda x: int(x[2:])
)

gene_col = [
    c for c in L.columns
    if c not in pc_cols
][0]

genes = (
    L[gene_col]
    .astype(str)
    .to_numpy()
)

loadings = (
    L[pc_cols]
    .to_numpy(dtype=np.float64)
)

print("=" * 78)
print("TRACE-1B v2 — CELL PROJECTION INTO LOCKED PCA BASIS")
print("=" * 78)
print("PCA genes:", len(genes))
print("PCA dimensions:", len(pc_cols))


# ============================================================
# HELPERS
# ============================================================

def cell_ids(A):
    if "cell_id" in A.obs.columns:
        x = A.obs["cell_id"].astype(str).to_numpy()
    else:
        x = A.obs_names.astype(str).to_numpy()

    if len(np.unique(x)) != len(x):
        raise RuntimeError(
            "Non-unique cell identities detected."
        )

    return x


def map_target_rows(raw_ids, target_ids, label):
    lookup = {
        cid: i
        for i, cid in enumerate(raw_ids)
    }

    missing = [
        x for x in target_ids
        if x not in lookup
    ]

    if missing:
        raise RuntimeError(
            f"{label}: {len(missing)} locked cells "
            f"missing from raw matrix. "
            f"Examples: {missing[:5]}"
        )

    idx = np.asarray(
        [lookup[x] for x in target_ids],
        dtype=np.int64
    )

    print(
        f"{label}: locked cell mapping PASS "
        f"({len(idx)} cells)"
    )

    return idx


def gene_indices(A, genes, label):

    candidates = [
        (
            "var_names",
            A.var_names.astype(str).to_numpy()
        )
    ]

    for c in A.var.columns:
        try:
            candidates.append(
                (
                    str(c),
                    A.var[c]
                    .fillna("")
                    .astype(str)
                    .to_numpy()
                )
            )
        except Exception:
            pass

    target = set(genes)

    scored = []

    for name, vals in candidates:
        overlap = int(
            np.isin(vals, genes).sum()
        )
        scored.append(
            (overlap, name, vals)
        )

    scored.sort(
        key=lambda x: x[0],
        reverse=True
    )

    overlap, name, vals = scored[0]

    print(
        f"{label}: gene field={name}, "
        f"overlap={overlap}/{len(genes)}"
    )

    if overlap != len(genes):
        raise RuntimeError(
            f"{label}: incomplete PCA gene coverage."
        )

    lookup = {}

    for i, g in enumerate(vals):
        g = str(g)
        if g in target and g not in lookup:
            lookup[g] = i

    return np.asarray(
        [lookup[g] for g in genes],
        dtype=np.int64
    ), name


def project(
    counts,
    row_idx,
    gene_idx,
    outfile,
    label,
    chunk_size=1000
):
    """
    Project individual cells into the frozen PCA loading basis.

    Normalization follows the same principle as the existing
    pseudobulk projection:
        log1p(count / full-library-size * 1e6)

    The full host library is used for the CPM denominator;
    PCA genes are then selected and projected.

    No PCA fitting occurs.
    """

    Z = np.lib.format.open_memmap(
        outfile,
        mode="w+",
        dtype=np.float32,
        shape=(len(row_idx), loadings.shape[1])
    )

    zero_lib = 0

    for out_start in range(
        0,
        len(row_idx),
        chunk_size
    ):
        out_end = min(
            out_start + chunk_size,
            len(row_idx)
        )

        ridx = row_idx[
            out_start:out_end
        ]

        block_all = counts[ridx]

        if not sp.issparse(block_all):
            block_all = sp.csr_matrix(
                np.asarray(block_all)
            )

        block_all = (
            block_all
            .astype(np.float64)
            .tocsr()
        )

        # Full host library size, matching existing
        # external pseudobulk normalization logic.
        lib = np.asarray(
            block_all.sum(axis=1)
        ).ravel()

        bad = lib <= 0
        zero_lib += int(bad.sum())

        if bad.any():
            lib[bad] = 1.0

        X = (
            block_all[:, gene_idx]
            .tocsr()
        )

        X = (
            sp.diags(
                1_000_000.0 / lib
            )
            @ X
        ).tocsr()

        X.data = np.log1p(
            X.data
        )

        scores = np.asarray(
            X @ loadings,
            dtype=np.float64
        )

        Z[out_start:out_end] = (
            scores.astype(np.float32)
        )

        if (
            out_end == len(row_idx)
            or out_end % 10000 == 0
        ):
            print(
                f"{label}: "
                f"{out_end}/{len(row_idx)} cells"
            )

    Z.flush()

    if zero_lib:
        raise RuntimeError(
            f"{label}: {zero_lib} zero-library cells."
        )

    return Z


# ============================================================
# SOURCE
# ============================================================

print()
print("=" * 78)
print("SOURCE — GSE189141 LOCKED COHORT")
print("=" * 78)

# Backed mode is fine here because the 'counts' layer
# is a normal scipy CSR matrix.
S = ad.read_h5ad(
    SOURCE_RAW,
    backed="r"
)

SL = ad.read_h5ad(
    SOURCE_LOCKED,
    backed="r"
)

if "counts" not in S.layers:
    raise RuntimeError(
        "SOURCE_RAW counts layer missing."
    )

source_counts = S.layers["counts"]

if not sp.issparse(source_counts):
    raise RuntimeError(
        "SOURCE counts layer is not sparse."
    )

source_raw_ids = cell_ids(S)
source_locked_ids = cell_ids(SL)

source_rows = map_target_rows(
    source_raw_ids,
    source_locked_ids,
    "SOURCE"
)

source_gene_idx, source_gene_field = (
    gene_indices(
        S,
        genes,
        "SOURCE"
    )
)

print("Raw source cells:", S.n_obs)
print("Locked source cells:", len(source_rows))
print("Source raw genes:", S.n_vars)


source_out = (
    OUT
    / "GSE189141_cell_PCA_locked_basis.npy"
)

ZS = project(
    source_counts,
    source_rows,
    source_gene_idx,
    source_out,
    "SOURCE"
)


# ============================================================
# EXTERNAL — GSE282400
# ============================================================

print()
print("=" * 78)
print("EXTERNAL — GSE282400")
print("=" * 78)

# Read normally rather than backed: the backed CSR implementation
# in the installed anndata version cannot safely slice this X.
E = ad.read_h5ad(
    EXTERNAL_RAW
)

EL = ad.read_h5ad(
    EXTERNAL_LOCKED,
    backed="r"
)

if not sp.issparse(E.X):
    raise RuntimeError(
        "External raw count matrix is not sparse."
    )

external_counts = E.X.tocsr()

external_raw_ids = cell_ids(E)
external_locked_ids = cell_ids(EL)

external_rows = map_target_rows(
    external_raw_ids,
    external_locked_ids,
    "GSE282400"
)

external_gene_idx, external_gene_field = (
    gene_indices(
        E,
        genes,
        "GSE282400"
    )
)

print("External cells:", E.n_obs)
print("Locked external cells:", len(external_rows))
print("External genes:", E.n_vars)


external_out = (
    OUT
    / "GSE282400_cell_PCA_locked_basis.npy"
)

ZE = project(
    external_counts,
    external_rows,
    external_gene_idx,
    external_out,
    "GSE282400"
)


# ============================================================
# SAVE LOCKED METADATA IN EXACT MATRIX ROW ORDER
# ============================================================

source_meta = (
    SL.obs.copy()
    .reset_index()
)

external_meta = (
    EL.obs.copy()
    .reset_index()
)

source_meta.to_csv(
    OUT / "GSE189141_cell_metadata.tsv.gz",
    sep="\t",
    index=False,
    compression="gzip"
)

external_meta.to_csv(
    OUT / "GSE282400_cell_metadata.tsv.gz",
    sep="\t",
    index=False,
    compression="gzip"
)


# ============================================================
# FINAL INTERNAL ASSERTIONS
# ============================================================

assert tuple(ZS.shape) == (194153, len(pc_cols))
assert tuple(ZE.shape) == (40097, len(pc_cols))

assert len(source_meta) == ZS.shape[0]
assert len(external_meta) == ZE.shape[0]


# ============================================================
# MANIFEST
# ============================================================

manifest = {
    "representation":
        "cell-level projection into locked source pseudobulk PCA loading basis",

    "important_note":
        "This is a TRACE-GW cell-distribution baseline, "
        "not a replacement for the original sample-level pseudobulk PCA benchmark.",

    "pca_refit":
        False,

    "external_data_used_for_fit":
        False,

    "pca_gene_count":
        int(len(genes)),

    "pca_dimensions":
        int(len(pc_cols)),

    "normalization":
        "per-cell log1p CPM using full host-library size before PCA-gene selection",

    "centering":
        "omitted common translation; pairwise distances and response vectors are translation invariant",

    "source_raw":
        str(SOURCE_RAW),

    "source_raw_cells":
        int(S.n_obs),

    "source_locked_cells":
        int(len(source_rows)),

    "source_gene_field":
        source_gene_field,

    "source_output":
        str(source_out),

    "external_raw":
        str(EXTERNAL_RAW),

    "external_locked_cells":
        int(len(external_rows)),

    "external_gene_field":
        external_gene_field,

    "external_output":
        str(external_out),
}

with open(
    OUT / "TRACE1B_PCA_manifest.json",
    "w"
) as fh:
    json.dump(
        manifest,
        fh,
        indent=2
    )


S.file.close()
SL.file.close()
EL.file.close()


print()
print("=" * 78)
print("TRACE-1B COMPLETE")
print("=" * 78)

print(
    "SOURCE PCA SHAPE:",
    tuple(ZS.shape)
)

print(
    "EXTERNAL PCA SHAPE:",
    tuple(ZE.shape)
)

print(
    "PCA FITTING ON EXTERNAL DATA: NO"
)

print(
    "SOURCE CELL ORDER: locked scGPT order"
)

print(
    "EXTERNAL CELL ORDER: locked scGPT order"
)

print("STATUS: PASS")
