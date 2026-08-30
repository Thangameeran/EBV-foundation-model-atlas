from pathlib import Path
import json
import re

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp


# ============================================================
# PATHS
# ============================================================

ROOT = Path("/mnt/EBV_Data_2TB/EBV_virtualcell")
TRACE = ROOT / "TRACE_GW_STAGE1_20260813"
OUT = TRACE / "02_embeddings" / "PCA_locked_source_basis"
OUT.mkdir(parents=True, exist_ok=True)

PCA = (
    ROOT
    / "cell_genomics_enhancement"
    / "CG1D_PCA_baseline"
)

LOADINGS = (
    PCA
    / "CG1D_F_primary_PCA_gene_loadings.tsv.gz"
)

QC = (
    PCA
    / "CG1D_F_primary_PCA_gene_variance_QC.tsv.gz"
)

# Source candidates. We will automatically choose the one
# containing raw/count-like cell-level expression.
SOURCE_CANDIDATES = [
    ROOT
    / "foundation_model_v2"
    / "step2_scgpt_h5ad_build_20260416_140235"
    / "h5ad"
    / "atlas_scgpt_input.h5ad",

    ROOT
    / "foundation_model_v2"
    / "step11_geneformer_ensembl_map_20260416_160829"
    / "prepared"
    / "geneformer_locked_ensembl_ready.h5ad",
]

EXTERNAL = (
    ROOT
    / "cell_genomics_enhancement"
    / "CG2D_D4_GSE282400_harmonized_raw_matrices"
    / "CG2D_D4_GSE282400_locked21490_host_raw_counts.h5ad"
)


# ============================================================
# HELPERS
# ============================================================

def get_block(A, source, start, end):
    if source == "X":
        x = A.X[start:end]
    else:
        x = A.layers[source][start:end]

    if not sp.issparse(x):
        x = sp.csr_matrix(np.asarray(x))

    return x.tocsr()


def raw_like(block):
    if not sp.issparse(block):
        block = sp.csr_matrix(block)

    vals = block.data

    if vals.size == 0:
        return False, 0.0

    vals = vals[: min(vals.size, 200000)]

    if np.nanmin(vals) < 0:
        return False, 0.0

    integer_fraction = float(
        np.mean(
            np.abs(vals - np.round(vals)) < 1e-5
        )
    )

    return integer_fraction >= 0.99, integer_fraction


def choose_counts(A, label):

    candidates = []

    for name in [
        "counts",
        "raw_counts",
        "counts_raw",
        "raw",
    ]:
        if name in A.layers:
            candidates.append(name)

    candidates.append("X")

    for source in candidates:

        try:
            block = get_block(
                A,
                source,
                0,
                min(256, A.n_obs)
            )
        except Exception:
            continue

        ok, frac = raw_like(block)

        print(
            f"{label}: candidate={source} "
            f"integer_fraction={frac:.6f}"
        )

        if ok:
            return source

    raise RuntimeError(
        f"No raw/count-like expression matrix found for {label}"
    )


def choose_gene_symbols(var, target_genes, label):

    targets = set(map(str, target_genes))
    candidates = []

    candidates.append(
        (
            "var_names",
            np.asarray(var.index.astype(str))
        )
    )

    for col in var.columns:
        try:
            vals = (
                var[col]
                .fillna("")
                .astype(str)
                .to_numpy()
            )
        except Exception:
            continue

        candidates.append((str(col), vals))

    scored = []

    for name, vals in candidates:
        overlap = int(
            np.isin(vals, list(targets)).sum()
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
        f"{label}: gene symbol source={name}, "
        f"overlap={overlap}/{len(target_genes)}"
    )

    return vals, name


def make_gene_index(symbols, genes, label):

    index = {}

    for i, g in enumerate(symbols):
        g = str(g)

        if g in genes and g not in index:
            index[g] = i

    missing = [
        g for g in genes
        if g not in index
    ]

    if missing:
        raise RuntimeError(
            f"{label}: {len(missing)} PCA genes missing. "
            f"First examples: {missing[:10]}"
        )

    return np.asarray(
        [index[g] for g in genes],
        dtype=np.int64
    )


# ============================================================
# LOAD LOCKED PCA BASIS
# ============================================================

print("=" * 78)
print("TRACE-1B — LOCKED SOURCE PCA CELL PROJECTION")
print("=" * 78)

LDF = pd.read_csv(
    LOADINGS,
    sep="\t"
)

pc_cols = sorted(
    [
        c for c in LDF.columns
        if re.fullmatch(r"PC\d+", str(c))
    ],
    key=lambda x: int(x[2:])
)

if not pc_cols:
    raise RuntimeError(
        "No PC columns found."
    )

gene_col = [
    c for c in LDF.columns
    if c not in pc_cols
][0]

genes = (
    LDF[gene_col]
    .astype(str)
    .tolist()
)

loadings = (
    LDF[pc_cols]
    .to_numpy(dtype=np.float64)
)

print("PCA genes:", len(genes))
print("PCA dimensions:", len(pc_cols))


# ============================================================
# RECOVER ORIGINAL SOURCE CENTER
# ============================================================

Q = pd.read_csv(
    QC,
    sep="\t"
)

gene_set = set(genes)

q_gene_candidates = [
    c for c in Q.columns
    if (
        Q[c].astype(str).isin(gene_set).sum()
        > 0.8 * len(genes)
    )
]

mean_candidates = [
    c for c in Q.columns
    if (
        "mean" in str(c).lower()
        and pd.api.types.is_numeric_dtype(Q[c])
    )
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
                f"{QC.name}:{mc}"
            )

            break

if source_center is None:
    print(
        "NOTE: explicit PCA center was not found in QC."
    )
    print(
        "Using zero translation. PCA distances and response "
        "vectors are invariant to this common translation."
    )

    source_center = np.zeros(
        len(genes),
        dtype=np.float64
    )

    center_source = "zero_translation"

print("Center source:", center_source)

center_offset = (
    source_center @ loadings
)


# ============================================================
# SELECT SOURCE RAW CELL MATRIX
# ============================================================

source_path = None
source_matrix = None
S = None

for candidate in SOURCE_CANDIDATES:

    if not candidate.exists():
        continue

    A = ad.read_h5ad(
        candidate,
        backed="r"
    )

    if A.n_obs != 194153:
        A.file.close()
        continue

    try:
        matrix_source = choose_counts(
            A,
            candidate.name
        )
    except Exception:
        A.file.close()
        continue

    source_path = candidate
    source_matrix = matrix_source
    S = A
    break

if S is None:
    raise RuntimeError(
        "Unable to locate a suitable source "
        "cell-level raw count matrix."
    )

print()
print("SOURCE INPUT:")
print(source_path)
print("shape:", S.shape)
print("counts source:", source_matrix)


# ============================================================
# EXTERNAL RAW MATRIX
# ============================================================

E = ad.read_h5ad(
    EXTERNAL,
    backed="r"
)

if E.n_obs != 40097:
    raise RuntimeError(
        f"Unexpected external cell count: {E.n_obs}"
    )

external_matrix = choose_counts(
    E,
    "GSE282400"
)

print()
print("EXTERNAL INPUT:")
print(EXTERNAL)
print("shape:", E.shape)
print("counts source:", external_matrix)


# ============================================================
# MAP IDENTICAL PCA GENE UNIVERSE
# ============================================================

source_symbols, source_symbol_field = (
    choose_gene_symbols(
        S.var,
        genes,
        "SOURCE"
    )
)

external_symbols, external_symbol_field = (
    choose_gene_symbols(
        E.var,
        genes,
        "GSE282400"
    )
)

source_idx = make_gene_index(
    source_symbols,
    genes,
    "SOURCE"
)

external_idx = make_gene_index(
    external_symbols,
    genes,
    "GSE282400"
)

print()
print(
    "COMMON LOCKED PCA GENE UNIVERSE:",
    len(genes)
)


# ============================================================
# CELL-LEVEL PROJECTION
#
# For each cell:
#   1. restrict to the locked PCA gene universe
#   2. CPM-normalize within that identical host universe
#   3. log1p
#   4. project through frozen source PCA loadings
#
# No PCA fitting occurs here.
# ============================================================

def project_cells(
    A,
    matrix_source,
    feature_idx,
    outfile,
    label,
    chunk_size=2000
):

    scores = np.lib.format.open_memmap(
        outfile,
        mode="w+",
        dtype=np.float32,
        shape=(A.n_obs, len(pc_cols))
    )

    zero_library_cells = 0

    for start in range(
        0,
        A.n_obs,
        chunk_size
    ):

        end = min(
            start + chunk_size,
            A.n_obs
        )

        block = get_block(
            A,
            matrix_source,
            start,
            end
        )

        X = (
            block[:, feature_idx]
            .astype(np.float64)
            .tocsr()
        )

        lib = np.asarray(
            X.sum(axis=1)
        ).ravel()

        zero = lib <= 0
        zero_library_cells += int(
            zero.sum()
        )

        if zero.any():
            lib[zero] = 1.0

        X = (
            sp.diags(
                1_000_000.0 / lib
            )
            @ X
        ).tocsr()

        X.data = np.log1p(
            X.data
        )

        Z = (
            X @ loadings
        )

        Z = np.asarray(
            Z,
            dtype=np.float64
        )

        Z -= center_offset

        scores[start:end] = (
            Z.astype(np.float32)
        )

        scores.flush()

        print(
            f"{label}: {end}/{A.n_obs} cells"
        )

    if zero_library_cells:
        raise RuntimeError(
            f"{label}: {zero_library_cells} cells "
            "had zero library size in locked PCA genes."
        )

    return scores


source_out = (
    OUT
    / "GSE189141_cell_PCA_locked_basis.npy"
)

external_out = (
    OUT
    / "GSE282400_cell_PCA_locked_basis.npy"
)

print()
print("=" * 78)
print("PROJECTING SOURCE CELLS")
print("=" * 78)

ZS = project_cells(
    S,
    source_matrix,
    source_idx,
    source_out,
    "SOURCE"
)

print()
print("=" * 78)
print("PROJECTING GSE282400 CELLS")
print("=" * 78)

ZE = project_cells(
    E,
    external_matrix,
    external_idx,
    external_out,
    "GSE282400"
)


# ============================================================
# SAVE CELL METADATA
# ============================================================

source_meta = (
    S.obs.copy()
    .reset_index()
)

external_meta = (
    E.obs.copy()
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
# MANIFEST
# ============================================================

manifest = {
    "method":
        "cell projection into frozen source pseudobulk PCA basis",

    "pca_gene_count":
        int(len(genes)),

    "n_components":
        int(len(pc_cols)),

    "normalization":
        "per-cell log1p CPM over identical locked PCA gene universe",

    "pca_refit":
        False,

    "source_path":
        str(source_path),

    "source_matrix":
        source_matrix,

    "source_gene_symbol_field":
        source_symbol_field,

    "source_shape":
        list(ZS.shape),

    "external_path":
        str(EXTERNAL),

    "external_matrix":
        external_matrix,

    "external_gene_symbol_field":
        external_symbol_field,

    "external_shape":
        list(ZE.shape),

    "center_source":
        center_source,

    "source_output":
        str(source_out),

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
E.file.close()


print()
print("=" * 78)
print("TRACE-1B COMPLETE")
print("=" * 78)

print("SOURCE PCA:", source_out)
print("SHAPE:", tuple(ZS.shape))

print()
print("EXTERNAL PCA:", external_out)
print("SHAPE:", tuple(ZE.shape))

print()
print("PCA REFITTED ON EXTERNAL DATA: NO")
print("STATUS: PASS")
