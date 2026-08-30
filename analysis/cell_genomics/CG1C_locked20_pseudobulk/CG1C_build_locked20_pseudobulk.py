import os
import re
import json
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad

ROOT = "/media/user/新增磁碟區1/EBV_virtualcell"

H5 = (
    ROOT
    + "/foundation_model_v2/"
      "step2_scgpt_h5ad_build_20260416_140235/"
      "h5ad/atlas_scgpt_input.h5ad"
)

LOCK = (
    ROOT
    + "/foundation_model_v2/"
      "step6_scgpt_locked_cohort_20260416_152240/"
      "tables/scgpt_locked_cohort_manifest.tsv.gz"
)

OLD_QC = (
    ROOT
    + "/pseudobulk_v1/"
      "pseudobulk_QC_v1_FIXED.csv"
)

OUT = (
    ROOT
    + "/cell_genomics_enhancement/"
      "CG1C_locked20_pseudobulk"
)

os.makedirs(OUT, exist_ok=True)

print("=" * 78)
print("CG1C — EXACT LOCKED-20 PSEUDOBULK CONSTRUCTION")
print("=" * 78)

# -------------------------------------------------------------------------
# 1. Load locked cohort manifest
# -------------------------------------------------------------------------

lock = pd.read_csv(LOCK, sep="\t", compression="gzip")

required_lock_cols = [
    "sample_unit",
    "dataset_std",
    "sample_std",
    "n_cells_used_for_sample",
]

missing = [x for x in required_lock_cols if x not in lock.columns]

if missing:
    raise RuntimeError(
        "Locked manifest missing columns: " + ", ".join(missing)
    )

locked_samples = lock["sample_unit"].astype(str).tolist()

print("\nLOCKED MANIFEST")
print("Number of locked samples:", len(locked_samples))

if len(locked_samples) != 20:
    raise RuntimeError(
        f"Expected 20 locked samples, found {len(locked_samples)}"
    )

if len(set(locked_samples)) != 20:
    raise RuntimeError("Locked sample_unit values are not unique.")

# -------------------------------------------------------------------------
# 2. Open AnnData in backed read-only mode
# -------------------------------------------------------------------------

print("\nOPENING H5AD IN BACKED READ-ONLY MODE")

adata = ad.read_h5ad(H5, backed="r")

print("shape:", adata.shape)
print("X dtype:", adata.X.dtype)
print("layers:", list(adata.layers.keys()))

if "counts" not in adata.layers.keys():
    raise RuntimeError("Expected counts layer is absent.")

if "sample_unit" not in adata.obs.columns:
    raise RuntimeError("sample_unit absent from adata.obs.")

if adata.n_obs != 198273:
    raise RuntimeError(
        f"Unexpected full atlas cell count: {adata.n_obs}"
    )

if adata.n_vars != 22258:
    raise RuntimeError(
        f"Unexpected gene count: {adata.n_vars}"
    )

# -------------------------------------------------------------------------
# 3. Confirm X and counts layer are identical on deterministic slices
# -------------------------------------------------------------------------

print("\nVERIFYING X AGAINST counts LAYER")

def max_abs_difference(a, b):
    if sp.issparse(a) or sp.issparse(b):
        a = sp.csr_matrix(a)
        b = sp.csr_matrix(b)
        d = a - b

        if d.nnz == 0:
            return 0.0

        return float(np.max(np.abs(d.data)))

    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


test_slices = [
    (slice(0, 100), slice(0, 100)),
    (slice(50000, 50100), slice(1000, 1100)),
    (slice(150000, 150100), slice(5000, 5100)),
]

for i, (rs, cs) in enumerate(test_slices, start=1):

    x = adata.X[rs, cs]
    c = adata.layers["counts"][rs, cs]

    d = max_abs_difference(x, c)

    print(f"slice {i}: max_abs_difference = {d}")

    if d != 0:
        raise RuntimeError(
            "X and counts layer differ in validation slice."
        )

print("PASS: X and counts layer agree in all tested slices.")

# -------------------------------------------------------------------------
# 4. Audit full sample composition
# -------------------------------------------------------------------------

obs = adata.obs.copy()

obs["sample_unit"] = obs["sample_unit"].astype(str)

full_counts = (
    obs["sample_unit"]
    .value_counts()
    .rename("n_cells_full")
    .sort_index()
)

print("\nFULL ATLAS SAMPLE COUNTS")
print(full_counts.to_string())

print("\nNumber of full-atlas sample units:", len(full_counts))

# -------------------------------------------------------------------------
# 5. Confirm exact locked selection
# -------------------------------------------------------------------------

locked_obs_mask = obs["sample_unit"].isin(locked_samples)

n_locked_cells = int(locked_obs_mask.sum())

print("\nLOCKED CELL COUNT")
print("Observed locked cells:", n_locked_cells)

if n_locked_cells != 194153:
    raise RuntimeError(
        f"Expected 194153 locked cells, observed {n_locked_cells}"
    )

excluded_counts = full_counts[
    ~full_counts.index.isin(locked_samples)
]

print("\nEXCLUDED SAMPLE(S)")
print(excluded_counts.to_string())

if int(excluded_counts.sum()) != 4120:
    raise RuntimeError(
        "Expected exactly 4120 cells outside locked cohort."
    )

# -------------------------------------------------------------------------
# 6. Compare per-sample H5AD counts to locked manifest
# -------------------------------------------------------------------------

actual_locked_counts = (
    obs.loc[locked_obs_mask, "sample_unit"]
    .value_counts()
    .rename("n_cells_h5ad")
)

audit = lock.copy()

audit["n_cells_h5ad"] = (
    audit["sample_unit"]
    .map(actual_locked_counts)
    .astype(int)
)

audit["n_cells_used_for_sample"] = (
    pd.to_numeric(
        audit["n_cells_used_for_sample"],
        errors="raise"
    )
    .astype(int)
)

audit["cell_count_match"] = (
    audit["n_cells_h5ad"]
    == audit["n_cells_used_for_sample"]
)

audit_out = os.path.join(
    OUT,
    "CG1C_locked20_sample_audit.tsv"
)

audit.to_csv(
    audit_out,
    sep="\t",
    index=False
)

print("\nLOCKED SAMPLE COUNT AUDIT")

print(
    audit[
        [
            "sample_unit",
            "dataset_std",
            "sample_std",
            "n_cells_used_for_sample",
            "n_cells_h5ad",
            "cell_count_match",
        ]
    ].to_string(index=False)
)

if not audit["cell_count_match"].all():
    raise RuntimeError(
        "At least one locked sample has a cell-count mismatch."
    )

if int(audit["n_cells_h5ad"].sum()) != 194153:
    raise RuntimeError(
        "Locked per-sample counts do not sum to 194153."
    )

print("\nPASS: All 20 locked sample counts exactly match.")

# -------------------------------------------------------------------------
# 7. Gene identity
# -------------------------------------------------------------------------

genes = pd.Index(
    adata.var_names.astype(str),
    name="gene"
)

if genes.has_duplicates:
    raise RuntimeError("Gene names are duplicated.")

print("\nGENES")
print("n_genes:", len(genes))
print("first 10:", genes[:10].tolist())
print("last 10:", genes[-10:].tolist())

var = adata.var.copy()
var.insert(0, "var_name", genes.to_numpy())

var_out = os.path.join(
    OUT,
    "CG1C_gene_manifest.tsv.gz"
)

var.to_csv(
    var_out,
    sep="\t",
    index=False,
    compression="gzip"
)

# -------------------------------------------------------------------------
# 8. Candidate EBV-gene audit
#
# IMPORTANT:
# This is ONLY an audit.
# These genes are NOT filtered from the matrix here.
# -------------------------------------------------------------------------

viral_pattern = re.compile(
    r"^(?:"
    r"EBV|"
    r"EBNA|"
    r"LMP|"
    r"BZLF|"
    r"BRLF|"
    r"BALF|"
    r"BARF|"
    r"BMRF|"
    r"BGLF|"
    r"BPLF|"
    r"BLLF|"
    r"BILF|"
    r"BHRF|"
    r"BCRF|"
    r"BNLF|"
    r"BKRF|"
    r"BDLF|"
    r"BFRF|"
    r"BSLF|"
    r"BXLF|"
    r"BXRF|"
    r"BTRF|"
    r"BORF|"
    r"BOLF|"
    r"BCLF|"
    r"RPMS1|"
    r"BART|"
    r"EBER|"
    r"A73$|"
    r"LF[123]$"
    r")",
    flags=re.IGNORECASE
)

candidate_viral = [
    g for g in genes
    if viral_pattern.search(g)
]

viral_out = os.path.join(
    OUT,
    "CG1C_candidate_EBV_features.txt"
)

with open(viral_out, "w") as fh:
    for g in candidate_viral:
        fh.write(g + "\n")

print("\nCANDIDATE EBV-LIKE FEATURES")
print("Count:", len(candidate_viral))

for g in candidate_viral:
    print(g)

print(
    "\nNOTE: candidate EBV features are audit-only and were NOT removed."
)

# -------------------------------------------------------------------------
# 9. Aggregate exact pseudobulk counts sample by sample
# -------------------------------------------------------------------------

print("\n" + "=" * 78)
print("PSEUDOBULK AGGREGATION")
print("=" * 78)

n_genes = adata.n_vars
n_samples = len(locked_samples)

pseudobulk_counts = np.zeros(
    (n_genes, n_samples),
    dtype=np.int64
)

sample_qc = []

obs_sample = obs["sample_unit"].to_numpy()

for j, sample in enumerate(locked_samples, start=1):

    idx = np.flatnonzero(obs_sample == sample)

    expected_n = int(
        audit.loc[
            audit["sample_unit"] == sample,
            "n_cells_used_for_sample"
        ].iloc[0]
    )

    if len(idx) != expected_n:
        raise RuntimeError(
            f"{sample}: expected {expected_n} cells, "
            f"found {len(idx)}"
        )

    print(
        f"[{j:02d}/{n_samples:02d}] "
        f"{sample} | cells={len(idx)}",
        flush=True
    )

    # Read only this sample from the backed counts layer.
    m = adata.layers["counts"][idx, :]

    if not sp.issparse(m):
        m = sp.csr_matrix(m)

    summed = np.asarray(
        m.sum(axis=0)
    ).ravel()

    if np.any(summed < 0):
        raise RuntimeError(
            f"{sample}: negative pseudobulk count encountered."
        )

    if not np.allclose(summed, np.round(summed)):
        raise RuntimeError(
            f"{sample}: non-integer pseudobulk count encountered."
        )

    summed = np.round(summed).astype(np.int64)

    pseudobulk_counts[:, j - 1] = summed

    total_umi = int(summed.sum())
    detected_genes = int(np.sum(summed > 0))

    sample_qc.append(
        {
            "sample_unit": sample,
            "n_cells": len(idx),
            "total_UMI": total_umi,
            "detected_genes": detected_genes,
        }
    )

# -------------------------------------------------------------------------
# 10. Save raw pseudobulk counts
# -------------------------------------------------------------------------

count_df = pd.DataFrame(
    pseudobulk_counts,
    index=genes,
    columns=locked_samples,
)

count_df.index.name = "gene"

counts_out = os.path.join(
    OUT,
    "CG1C_pseudobulk_raw_counts_locked20.tsv.gz"
)

count_df.to_csv(
    counts_out,
    sep="\t",
    compression="gzip"
)

# -------------------------------------------------------------------------
# 11. CPM + log1p(CPM)
# -------------------------------------------------------------------------

library_sizes = pseudobulk_counts.sum(
    axis=0
).astype(np.float64)

if np.any(library_sizes <= 0):
    raise RuntimeError(
        "At least one sample has zero library size."
    )

cpm = (
    pseudobulk_counts.astype(np.float64)
    / library_sizes[np.newaxis, :]
    * 1_000_000.0
)

log1pcpm = np.log1p(cpm)

log_df = pd.DataFrame(
    log1pcpm,
    index=genes,
    columns=locked_samples,
)

log_df.index.name = "gene"

log_out = os.path.join(
    OUT,
    "CG1C_pseudobulk_log1pCPM_locked20.tsv.gz"
)

log_df.to_csv(
    log_out,
    sep="\t",
    compression="gzip",
    float_format="%.12g"
)

# -------------------------------------------------------------------------
# 12. Save pseudobulk QC
# -------------------------------------------------------------------------

qc = pd.DataFrame(sample_qc)

qc["library_size_from_matrix"] = library_sizes.astype(
    np.int64
)

qc["library_size_match"] = (
    qc["total_UMI"]
    == qc["library_size_from_matrix"]
)

qc = qc.merge(
    audit[
        [
            "sample_unit",
            "dataset_std",
            "sample_std",
            "split",
            "n_cells_used_for_sample",
        ]
    ],
    on="sample_unit",
    how="left",
    validate="one_to_one"
)

qc_out = os.path.join(
    OUT,
    "CG1C_pseudobulk_QC_locked20.tsv"
)

qc.to_csv(
    qc_out,
    sep="\t",
    index=False
)

print("\nPSEUDOBULK QC")
print(qc.to_string(index=False))

if not qc["library_size_match"].all():
    raise RuntimeError(
        "Library-size consistency failure."
    )

# -------------------------------------------------------------------------
# 13. Compare against old 18-sample QC where possible
# -------------------------------------------------------------------------

if os.path.exists(OLD_QC):

    oldqc = pd.read_csv(OLD_QC)

    oldqc["sample_unit"] = (
        oldqc["dataset"].astype(str)
        + "__"
        + oldqc["sample"].astype(str)
    )

    comp = qc.merge(
        oldqc[
            [
                "sample_unit",
                "n_cells",
                "total_UMI",
            ]
        ],
        on="sample_unit",
        how="inner",
        suffixes=("_new", "_old"),
    )

    comp["n_cells_match"] = (
        comp["n_cells_new"]
        == comp["n_cells_old"]
    )

    comp["total_UMI_match"] = (
        comp["total_UMI_new"]
        == comp["total_UMI_old"]
    )

    comp_out = os.path.join(
        OUT,
        "CG1C_old18_QC_comparison.tsv"
    )

    comp.to_csv(
        comp_out,
        sep="\t",
        index=False
    )

    print("\nOLD 18-SAMPLE QC COMPARISON")
    print(comp.to_string(index=False))

    print("\nOverlapping old samples:", len(comp))
    print(
        "Cell-count matches:",
        int(comp["n_cells_match"].sum()),
        "/",
        len(comp)
    )
    print(
        "Total-UMI matches:",
        int(comp["total_UMI_match"].sum()),
        "/",
        len(comp)
    )

# -------------------------------------------------------------------------
# 14. Summary
# -------------------------------------------------------------------------

summary = {
    "full_atlas_cells": int(adata.n_obs),
    "full_atlas_genes": int(adata.n_vars),
    "full_atlas_sample_units": int(full_counts.shape[0]),
    "locked_sample_units": int(len(locked_samples)),
    "locked_cells": int(n_locked_cells),
    "excluded_cells": int(
        full_counts[
            ~full_counts.index.isin(locked_samples)
        ].sum()
    ),
    "pseudobulk_shape_genes_by_samples": [
        int(n_genes),
        int(n_samples),
    ],
    "normalization": "log1p(count / sample_library_size * 1e6)",
    "inputs_modified": False,
}

summary_out = os.path.join(
    OUT,
    "CG1C_summary.json"
)

with open(summary_out, "w") as fh:
    json.dump(
        summary,
        fh,
        indent=2
    )

adata.file.close()

print("\n" + "=" * 78)
print("CG1C BUILD COMPLETE")
print("=" * 78)

print("Raw counts:")
print(counts_out)

print("\nlog1pCPM:")
print(log_out)

print("\nQC:")
print(qc_out)

print("\nSample audit:")
print(audit_out)

print("\nSummary:")
print(summary_out)

print("\nCG1C_LOCKED20_PSEUDOBULK_BUILD_PASS")
