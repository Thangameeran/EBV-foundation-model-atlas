import json
import pathlib
import pandas as pd
from pandas.api.types import is_numeric_dtype

root = pathlib.Path(__file__).resolve().parents[1]

targets_path = root / "refs" / "scgpt_ai18_targets_canonical.tsv.gz"
gf_path = root / "refs" / "geneformer_frozen_sample_mean_embeddings.tsv.gz"

targets = pd.read_csv(targets_path, sep="\t", compression="gzip")
gf = pd.read_csv(gf_path, sep="\t", compression="gzip")

for df in (targets, gf):
    df.columns = [str(c) for c in df.columns]
    drop_cols = [c for c in df.columns if c.startswith("Unnamed:")]
    if drop_cols:
        df.drop(columns=drop_cols, inplace=True)
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].fillna("").astype(str)

if "sample_unit" not in targets.columns:
    raise ValueError("sample_unit missing from canonical AI18 target table")
if "sample_unit" not in gf.columns:
    raise ValueError("sample_unit missing from Geneformer sample mean embeddings")

key_cols = [
    c for c in [
        "sample_unit", "split", "dataset_std", "sample_std", "donor_std",
        "time_std", "condition_std", "batch_std", "n_cells_used_for_sample",
        "has_scgpt_embedding", "scgpt_locked_cohort"
    ] if c in targets.columns
]

ai18_cols = [c for c in targets.columns if c.startswith("AI18_")]

gf_meta_cols = [
    c for c in [
        "sample_unit", "split", "dataset_std", "sample_std", "donor_std",
        "time_std", "condition_std", "batch_std",
        "geneformer_model", "geneformer_emb_mode",
        "geneformer_summary_stat", "geneformer_emb_layer"
    ] if c in gf.columns
]

gf_emb_candidate = [c for c in gf.columns if c not in gf_meta_cols]
gf_emb_cols = [c for c in gf_emb_candidate if is_numeric_dtype(gf[c])]

if len(gf_emb_cols) == 0:
    raise ValueError("No numeric Geneformer embedding columns detected")

gf = gf.copy()
emb_map_rows = []
for i, old in enumerate(gf_emb_cols):
    new = f"GF_EMB_{i:04d}"
    gf.rename(columns={old: new}, inplace=True)
    emb_map_rows.append({"original_column": old, "renamed_column": new})

gf_emb_cols_new = [x["renamed_column"] for x in emb_map_rows]

dup_targets = targets["sample_unit"].duplicated().sum()
dup_gf = gf["sample_unit"].duplicated().sum()
if dup_targets > 0:
    raise ValueError(f"Duplicate sample_unit rows in canonical AI18 target table: {dup_targets}")
if dup_gf > 0:
    raise ValueError(f"Duplicate sample_unit rows in Geneformer embeddings table: {dup_gf}")

merged = targets.merge(
    gf,
    on="sample_unit",
    how="left",
    suffixes=("", "_gf")
)

merged["has_geneformer_embedding"] = merged[gf_emb_cols_new[0]].notna()

present = merged.loc[merged["has_geneformer_embedding"]].copy()
missing = merged.loc[~merged["has_geneformer_embedding"]].copy()

preferred = []
preferred += [c for c in key_cols if c in merged.columns]
preferred += [c for c in ai18_cols if c in merged.columns]
preferred += [c for c in [
    "geneformer_model", "geneformer_emb_mode",
    "geneformer_summary_stat", "geneformer_emb_layer",
    "has_geneformer_embedding"
] if c in merged.columns]
preferred += [c for c in gf_emb_cols_new if c in merged.columns]
remaining = [c for c in merged.columns if c not in preferred]
merged = merged[preferred + remaining]

emb_only = present[
    [c for c in [
        "sample_unit", "split", "dataset_std", "sample_std", "donor_std",
        "time_std", "condition_std", "batch_std",
        "geneformer_model", "geneformer_emb_mode",
        "geneformer_summary_stat", "geneformer_emb_layer"
    ] if c in present.columns] + gf_emb_cols_new
].copy()

merged.to_csv(root / "tables" / "geneformer_sample_benchmark_table.tsv.gz", sep="\t", index=False, compression="gzip")
present.to_csv(root / "tables" / "geneformer_sample_benchmark_present_only.tsv.gz", sep="\t", index=False, compression="gzip")
missing.to_csv(root / "tables" / "geneformer_missing_samples.tsv", sep="\t", index=False)
emb_only.to_csv(root / "tables" / "geneformer_locked_embeddings_only.tsv.gz", sep="\t", index=False, compression="gzip")
pd.DataFrame(emb_map_rows).to_csv(root / "tables" / "geneformer_embedding_column_map.tsv", sep="\t", index=False)

expected_split = targets["split"].value_counts(dropna=False).sort_index() if "split" in targets.columns else pd.Series(dtype=int)
present_split = present["split"].value_counts(dropna=False).sort_index() if "split" in present.columns else pd.Series(dtype=int)
missing_split = missing["split"].value_counts(dropna=False).sort_index() if "split" in missing.columns else pd.Series(dtype=int)

summary = {
    "n_samples_expected": int(targets.shape[0]),
    "n_samples_with_geneformer_embeddings": int(present.shape[0]),
    "n_samples_missing_geneformer_embeddings": int(missing.shape[0]),
    "n_geneformer_embedding_dims": int(len(gf_emb_cols_new)),
    "n_canonical_ai18_targets": int(len(ai18_cols)),
    "missing_sample_units": missing["sample_unit"].astype(str).tolist() if "sample_unit" in missing.columns else [],
    "expected_split_counts": {str(k): int(v) for k, v in expected_split.items()},
    "present_split_counts": {str(k): int(v) for k, v in present_split.items()},
    "missing_split_counts": {str(k): int(v) for k, v in missing_split.items()},
}

with open(root / "meta" / "step14_geneformer_benchmark_summary.json", "w", encoding="utf-8") as fh:
    json.dump(summary, fh, indent=2)

with open(root / "meta" / "step14_geneformer_benchmark_summary.txt", "w", encoding="utf-8") as fh:
    fh.write(f"n_samples_expected\t{summary['n_samples_expected']}\n")
    fh.write(f"n_samples_with_geneformer_embeddings\t{summary['n_samples_with_geneformer_embeddings']}\n")
    fh.write(f"n_samples_missing_geneformer_embeddings\t{summary['n_samples_missing_geneformer_embeddings']}\n")
    fh.write(f"n_geneformer_embedding_dims\t{summary['n_geneformer_embedding_dims']}\n")
    fh.write(f"n_canonical_ai18_targets\t{summary['n_canonical_ai18_targets']}\n")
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
