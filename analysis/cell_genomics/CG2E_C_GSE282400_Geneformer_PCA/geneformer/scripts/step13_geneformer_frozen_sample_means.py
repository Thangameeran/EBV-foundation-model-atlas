import json
import pathlib
import re

import pandas as pd
from geneformer import EmbExtractor

root = pathlib.Path(__file__).resolve().parents[1]

manifest_path = root / "refs" / "scgpt_locked_cohort_manifest.tsv.gz"
dataset_path = root / "refs" / "ebv_locked_v2.dataset"
model_dir = pathlib.Path("/mnt/EBV_Data_2TB/EBV_virtualcell/foundation_model_v2/vendor/Geneformer")

outdir = root / "embeddings"
per_sample_dir = root / "per_sample"
outdir.mkdir(parents=True, exist_ok=True)
per_sample_dir.mkdir(parents=True, exist_ok=True)

locked = pd.read_csv(manifest_path, sep="\t", compression="gzip")
for col in locked.columns:
    if locked[col].dtype == object:
        locked[col] = locked[col].fillna("").astype(str)

sample_col = "sample_unit"
if sample_col not in locked.columns:
    raise ValueError("sample_unit missing from locked cohort manifest")

meta_cols = [c for c in [
    "sample_unit", "split", "dataset_std", "sample_std", "donor_std",
    "time_std", "condition_std", "batch_std"
] if c in locked.columns]

samples = locked[meta_cols].drop_duplicates().sort_values(["split", "dataset_std", "sample_unit"]).reset_index(drop=True)

def safe_name(x):
    x = str(x)
    return re.sub(r"[^A-Za-z0-9._-]+", "_", x)

all_rows = []
status_rows = []

for i, row in samples.iterrows():
    sample_unit = row["sample_unit"]
    prefix = f"gf_v2_cls_exact_mean__{safe_name(sample_unit)}"
    sample_outdir = per_sample_dir / prefix
    sample_outdir.mkdir(parents=True, exist_ok=True)

    embex = EmbExtractor(
        model_type="Pretrained",
        num_classes=0,
        emb_mode="cls",
        filter_data={"sample_unit": [sample_unit]},
        max_ncells=None,
        emb_layer=-1,
        emb_label=meta_cols,
        forward_batch_size=8,
        nproc=4,
        summary_stat="exact_mean",
        model_version="V2",
    )

    try:
        embs = embex.extract_embs(
            str(model_dir),
            str(dataset_path),
            str(sample_outdir),
            prefix,
            output_torch_embs=False,
        )

        if isinstance(embs, pd.DataFrame):
            df = embs.copy()
        else:
            df = pd.DataFrame(embs)

        if df.shape[0] != 1:
            df = df.head(1).copy()

        for col in meta_cols:
            if col not in df.columns:
                df[col] = row[col]

        df["sample_unit"] = sample_unit
        df["geneformer_model"] = "V2-316M_default_repo_root"
        df["geneformer_emb_mode"] = "cls"
        df["geneformer_summary_stat"] = "exact_mean"
        df["geneformer_emb_layer"] = -1

        df.to_csv(sample_outdir / f"{prefix}.tsv.gz", sep="\t", index=False, compression="gzip")
        all_rows.append(df)

        status_rows.append({
            "sample_unit": sample_unit,
            "status": "OK",
            "n_rows_returned": int(df.shape[0]),
            "sample_output_dir": str(sample_outdir),
        })

    except Exception as e:
        status_rows.append({
            "sample_unit": sample_unit,
            "status": "FAILED",
            "n_rows_returned": 0,
            "sample_output_dir": str(sample_outdir),
            "error": str(e),
        })

status_df = pd.DataFrame(status_rows)
status_df.to_csv(root / "meta" / "step13_per_sample_status.tsv", sep="\t", index=False)

ok_df = status_df.loc[status_df["status"] == "OK"].copy()
failed_df = status_df.loc[status_df["status"] != "OK"].copy()

if len(all_rows) == 0:
    raise RuntimeError("No Geneformer sample embeddings were extracted successfully.")

combined = pd.concat(all_rows, axis=0, ignore_index=True)

id_cols = [c for c in [
    "sample_unit", "split", "dataset_std", "sample_std", "donor_std",
    "time_std", "condition_std", "batch_std",
    "geneformer_model", "geneformer_emb_mode",
    "geneformer_summary_stat", "geneformer_emb_layer"
] if c in combined.columns]

emb_cols = [c for c in combined.columns if c not in id_cols]
combined = combined[id_cols + emb_cols]

combined.to_csv(
    outdir / "geneformer_frozen_sample_mean_embeddings.tsv.gz",
    sep="\t", index=False, compression="gzip"
)

summary = {
    "dataset_path": str(dataset_path),
    "model_directory": str(model_dir),
    "n_samples_attempted": int(samples.shape[0]),
    "n_samples_succeeded": int(ok_df.shape[0]),
    "n_samples_failed": int(failed_df.shape[0]),
    "succeeded_sample_units": ok_df["sample_unit"].astype(str).tolist(),
    "failed_sample_units": failed_df["sample_unit"].astype(str).tolist(),
    "combined_output": str(outdir / "geneformer_frozen_sample_mean_embeddings.tsv.gz"),
}

(root / "meta" / "step13_geneformer_frozen_sample_means_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8",
)

with open(root / "meta" / "step13_geneformer_frozen_sample_means_summary.txt", "w", encoding="utf-8") as fh:
    for k, v in summary.items():
        fh.write(f"{k}\t{v}\n")
