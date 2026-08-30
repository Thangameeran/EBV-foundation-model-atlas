from pathlib import Path
import gc
import hashlib
import json
import random
import runpy
import sys

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch


ROOT = Path("/mnt/EBV_Data_2TB/EBV_virtualcell")

SRC = (
    ROOT
    / "cell_genomics_enhancement"
    / "CG2D_D4_GSE282400_harmonized_raw_matrices"
    / "CG2D_D4_GSE282400_locked21490_host_raw_counts.h5ad"
)

ORIGINAL = (
    ROOT
    / "foundation_model_v2"
    / "step4_scgpt_frozen_embeddings_20260416_150841"
    / "scripts"
    / "run_scgpt_frozen_sparse.py"
)

CKPT = (
    ROOT
    / "foundation_model_v2"
    / "step3_scgpt_checkpoint_audit_20260416_141003"
    / "checkpoints"
    / "whole-human"
)

OUT = Path(r"/mnt/EBV_Data_2TB/EBV_virtualcell/cell_genomics_enhancement/CG5A_GSE282400_scGPT_stochastic_seed_sensitivity/seed_jobs/seed271828")

INPUT = (
    OUT
    / "input"
    / "CG2E_B_GSE282400_scGPT_raw_input.h5ad"
)

META = (
    OUT
    / "meta"
    / "GSE282400_cell_metadata.tsv.gz"
)

RUNOUT = OUT / "primary_seed271828"

SEED = 271828


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


print("=" * 78, flush=True)
print("CG2E-B — GSE282400 PRIMARY FROZEN scGPT", flush=True)
print("PRIMARY SEED: 271828", flush=True)
print("NO TRAINING / NO FINE-TUNING", flush=True)
print("=" * 78, flush=True)


# ----------------------------------------------------------------------
# 1. Prepare model-identical raw-count input.
# ----------------------------------------------------------------------

print("\n[1/4] Preparing external input...", flush=True)

adata = ad.read_h5ad(SRC)

print("Source shape:", adata.shape, flush=True)

if adata.shape != (40097, 21490):
    raise RuntimeError(f"Unexpected input shape: {adata.shape}")

if not sp.issparse(adata.X):
    raise RuntimeError("Expected sparse raw-count matrix")

adata.X = adata.X.tocsr()

if adata.X.nnz:
    if adata.X.data.min() < 0:
        raise RuntimeError("Negative counts detected")
    if not np.allclose(adata.X.data, np.rint(adata.X.data)):
        raise RuntimeError("Input is not integer-valued raw counts")

print("RAW_INTEGER_COUNTS_PASS", flush=True)


# Full cell-level metadata for historical script.
meta = adata.obs.copy()

if "cell_id" in meta.columns:
    existing = meta["cell_id"].astype(str).to_numpy()
    index_ids = adata.obs_names.astype(str).to_numpy()

    if not np.array_equal(existing, index_ids):
        raise RuntimeError(
            "Existing cell_id column does not match obs_names"
        )
else:
    meta.insert(
        0,
        "cell_id",
        adata.obs_names.astype(str)
    )

if "sample_unit" not in meta.columns:
    raise RuntimeError("sample_unit missing from obs metadata")

n_samples = meta["sample_unit"].astype(str).nunique()

print("Sample units:", n_samples, flush=True)

if n_samples != 7:
    raise RuntimeError(
        f"Expected 7 sample units, found {n_samples}"
    )

meta.to_csv(
    META,
    sep="\t",
    index=False,
    compression="gzip"
)


# Historical script creates a cell_id field in its output.
# Changing only the INDEX LABEL avoids AnnData name collision.
adata.obs.index.name = "obs_index"

adata.write_h5ad(
    INPUT,
    compression="gzip"
)

del adata
gc.collect()


check = ad.read_h5ad(INPUT, backed="r")

print(
    "Prepared H5AD readback:",
    check.shape,
    flush=True
)

if check.shape != (40097, 21490):
    raise RuntimeError("Prepared input readback failed")

try:
    check.file.close()
except Exception:
    pass

print("CG2E_B_INPUT_PREP_PASS", flush=True)


# ----------------------------------------------------------------------
# 2. Lock token-sampling RNG before invoking historical script.
# ----------------------------------------------------------------------

print("\n[2/4] Locking random seed...", flush=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

if hasattr(torch.backends, "cudnn"):
    torch.backends.cudnn.benchmark = False

print("SCGPT_LOCKED_RANDOM_SEED=271828", flush=True)


# ----------------------------------------------------------------------
# 3. Execute exact historical Stage-1 inference code.
# ----------------------------------------------------------------------

print(
    "\n[3/4] Starting historical frozen-scGPT inference...",
    flush=True
)

print(
    "Historical script SHA256:",
    sha256(ORIGINAL),
    flush=True
)

print(
    "Frozen model SHA256:",
    sha256(CKPT / "best_model.pt"),
    flush=True
)

sys.argv = [
    str(ORIGINAL),
    str(INPUT),
    str(CKPT),
    str(META),
    str(RUNOUT),
    "64",
    "1200",
]

runpy.run_path(
    str(ORIGINAL),
    run_name="__main__"
)

print(
    "HISTORICAL_SCGPT_INFERENCE_RETURNED",
    flush=True
)


# ----------------------------------------------------------------------
# 4. Verify historical output.
# ----------------------------------------------------------------------

print("\n[4/4] Verifying outputs...", flush=True)

EMB_NPY = (
    RUNOUT
    / "embeddings"
    / "atlas_scgpt_frozen_embeddings.npy"
)

EMB_H5 = (
    RUNOUT
    / "embeddings"
    / "atlas_scgpt_frozen_embeddings_only.h5ad"
)

MEANS = (
    RUNOUT
    / "embeddings"
    / "sample_mean_scgpt_frozen_embeddings.tsv.gz"
)

for f in [EMB_NPY, EMB_H5, MEANS]:
    if not f.exists():
        raise RuntimeError(
            f"Expected historical output missing: {f}"
        )


arr = np.load(
    EMB_NPY,
    mmap_mode="r"
)

print(
    "Cell embedding shape:",
    arr.shape,
    flush=True
)

if arr.ndim != 2 or arr.shape[1] != 512:
    raise RuntimeError(
        f"Unexpected embedding shape: {arr.shape}"
    )

n_embedded = int(arr.shape[0])

if n_embedded <= 0 or n_embedded > 40097:
    raise RuntimeError(
        f"Invalid embedded-cell count: {n_embedded}"
    )


h = ad.read_h5ad(
    EMB_H5,
    backed="r"
)

print(
    "Embedding H5AD shape:",
    h.shape,
    flush=True
)

if h.shape != (n_embedded, 512):
    raise RuntimeError(
        "NPY/H5AD shape mismatch"
    )

try:
    h.file.close()
except Exception:
    pass


means = pd.read_csv(
    MEANS,
    sep="\t",
    compression="gzip"
)

print(
    "Sample-mean rows:",
    len(means),
    flush=True
)

if len(means) != 7:
    raise RuntimeError(
        f"Expected 7 sample means, found {len(means)}"
    )


summary = {
    "status": "PASS",
    "dataset": "GSE282400",
    "representation": "frozen scGPT",
    "primary_seed": 271828,
    "source_cells": 40097,
    "embedded_cells": n_embedded,
    "sample_units": 7,
    "embedding_dimensions": 512,
    "batch_size": 64,
    "max_length": 1200,
    "historical_stage1_script_reused": True,
    "historical_script_sha256": sha256(ORIGINAL),
    "frozen_model_sha256": sha256(CKPT / "best_model.pt"),
    "input_sha256": sha256(SRC),
    "training": False,
    "fine_tuning": False,
    "external_result_tuning": False,
}

with open(
    OUT / "meta" / "CG2E_B_primary_summary.json",
    "w"
) as fh:
    json.dump(summary, fh, indent=2)


print()
print("=" * 78, flush=True)
print(
    "CG2E_B_PRIMARY_FROZEN_SCGPT_SEED271828_PASS",
    flush=True
)
print("=" * 78, flush=True)
