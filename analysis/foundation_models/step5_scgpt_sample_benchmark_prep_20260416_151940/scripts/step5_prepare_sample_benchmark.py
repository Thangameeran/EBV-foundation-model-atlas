import gzip
import json
import pathlib
import pandas as pd

root = pathlib.Path(__file__).resolve().parents[1]
sample_meta_path = root / "refs" / "sample_metadata_copy.tsv.gz"
sample_mean_path = root / "refs" / "sample_mean_scgpt_frozen_embeddings.tsv.gz"

sample_meta = pd.read_csv(sample_meta_path, sep="\t", compression="gzip")
sample_mean = pd.read_csv(sample_mean_path, sep="\t", compression="gzip")

for df in (sample_meta, sample_mean):
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].fillna("").astype(str)

if "sample_unit" not in sample_meta.columns:
    raise ValueError("sample_metadata_copy.tsv.gz must contain sample_unit")
if "sample_unit" not in sample_mean.columns:
    raise ValueError("sample_mean_scgpt_frozen_embeddings.tsv.gz must contain sample_unit")

emb_cols = [c for c in sample_mean.columns if c.startswith("emb_")]
ai18_cols = [c for c in sample_meta.columns if c.startswith("AI18_")]

merged = sample_meta.merge(
    sample_mean,
    on="sample_unit",
    how="left",
    suffixes=("", "_scgpt")
)

merged["has_scgpt_embedding"] = merged[emb_cols[0]].notna() if emb_cols else False

missing = merged.loc[~merged["has_scgpt_embedding"]].copy()
present = merged.loc[merged["has_scgpt_embedding"]].copy()

# Reorder key columns first
preferred = [
    "sample_unit", "split", "dataset_std", "sample_std", "donor_std",
    "time_std", "condition_std", "batch_std",
    "n_cells_used_for_sample", "has_scgpt_embedding"
]
preferred += [c for c in ai18_cols if c in merged.columns]
preferred += [c for c in emb_cols if c in merged.columns]
remaining = [c for c in merged.columns if c not in preferred]
merged = merged[preferred + remaining]

benchmark_path = root / "tables" / "scgpt_sample_benchmark_table.tsv.gz"
present_path = root / "tables" / "scgpt_sample_benchmark_present_only.tsv.gz"
missing_path = root / "tables" / "scgpt_missing_samples.tsv"
summary_path = root / "meta" / "step5_sample_benchmark_summary.txt"
json_path = root / "meta" / "step5_sample_benchmark_summary.json"

merged.to_csv(benchmark_path, sep="\t", index=False, compression="gzip")
present.to_csv(present_path, sep="\t", index=False, compression="gzip")
missing.to_csv(missing_path, sep="\t", index=False)

expected_split = sample_meta["split"].value_counts(dropna=False).sort_index()
present_split = present["split"].value_counts(dropna=False).sort_index()
missing_split = missing["split"].value_counts(dropna=False).sort_index()

summary = {
    "n_samples_expected": int(sample_meta.shape[0]),
    "n_samples_with_scgpt_embeddings": int(present.shape[0]),
    "n_samples_missing_scgpt_embeddings": int(missing.shape[0]),
    "n_embedding_dims": int(len(emb_cols)),
    "n_ai18_columns": int(len(ai18_cols)),
    "missing_sample_units": missing["sample_unit"].astype(str).tolist(),
    "expected_split_counts": {str(k): int(v) for k, v in expected_split.items()},
    "present_split_counts": {str(k): int(v) for k, v in present_split.items()},
    "missing_split_counts": {str(k): int(v) for k, v in missing_split.items()},
}

with open(json_path, "w", encoding="utf-8") as fh:
    json.dump(summary, fh, indent=2)

with open(summary_path, "w", encoding="utf-8") as fh:
    fh.write(f"n_samples_expected\t{summary['n_samples_expected']}\n")
    fh.write(f"n_samples_with_scgpt_embeddings\t{summary['n_samples_with_scgpt_embeddings']}\n")
    fh.write(f"n_samples_missing_scgpt_embeddings\t{summary['n_samples_missing_scgpt_embeddings']}\n")
    fh.write(f"n_embedding_dims\t{summary['n_embedding_dims']}\n")
    fh.write(f"n_ai18_columns\t{summary['n_ai18_columns']}\n")
    fh.write("missing_sample_units\t" + ",".join(summary["missing_sample_units"]) + "\n")
    fh.write("\n[EXPECTED SPLIT COUNTS]\n")
    for k, v in summary["expected_split_counts"].items():
        fh.write(f"{k}\t{v}\n")
    fh.write("\n[PRESENT SPLIT COUNTS]\n")
    for k, v in summary["present_split_counts"].items():
        fh.write(f"{k}\t{v}\n")
    fh.write("\n[MISSING SPLIT COUNTS]\n")
    for k, v in summary["missing_split_counts"].items():
        fh.write(f"{k}\t{v}\n")
