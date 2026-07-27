import json
import pathlib
import pandas as pd

root = pathlib.Path(__file__).resolve().parents[1]

cohort_path = root / "refs" / "scgpt_locked_cohort_full.tsv.gz"
df = pd.read_csv(cohort_path, sep="\t", compression="gzip")

for col in df.columns:
    if df[col].dtype == object:
        df[col] = df[col].fillna("").astype(str)

key_cols = [c for c in [
    "sample_unit", "split", "dataset_std", "sample_std", "donor_std",
    "time_std", "condition_std", "batch_std", "n_cells_used_for_sample",
    "has_scgpt_embedding", "scgpt_locked_cohort"
] if c in df.columns]

emb_cols = [c for c in df.columns if c.startswith("emb_")]

all_ai18 = [c for c in df.columns if c.startswith("AI18_")]
canonical_ai18 = [c for c in all_ai18 if not c.endswith("_scgpt")]

manifest_rows = []
for target in canonical_ai18:
    s = df[target]
    nonmissing = s.notna()
    row = {
        "target": target,
        "dtype": str(s.dtype),
        "n_total_nonmissing": int(nonmissing.sum()),
        "n_train_nonmissing": int(df.loc[df["split"] == "train", target].notna().sum()),
        "n_val_nonmissing": int(df.loc[df["split"] == "val", target].notna().sum()),
        "n_test_nonmissing": int(df.loc[df["split"] == "test", target].notna().sum()),
        "unique_nonmissing_values": int(s.dropna().nunique()),
    }
    row["usable_train_val_test"] = (
        row["n_train_nonmissing"] >= 8 and
        row["n_val_nonmissing"] >= 1 and
        row["n_test_nonmissing"] >= 1 and
        row["unique_nonmissing_values"] >= 2
    )
    manifest_rows.append(row)

manifest = pd.DataFrame(manifest_rows).sort_values(
    ["usable_train_val_test", "n_total_nonmissing", "target"],
    ascending=[False, False, True]
).reset_index(drop=True)

usable_targets = manifest.loc[manifest["usable_train_val_test"], "target"].tolist()

embeddings_only = df[key_cols + emb_cols].copy()
targets_only = df[key_cols + canonical_ai18].copy()
benchmark_clean = df[key_cols + canonical_ai18 + emb_cols].copy()

benchmark_clean.to_csv(
    root / "tables" / "scgpt_locked_benchmark_clean.tsv.gz",
    sep="\t", index=False, compression="gzip"
)
embeddings_only.to_csv(
    root / "tables" / "scgpt_locked_embeddings_only.tsv.gz",
    sep="\t", index=False, compression="gzip"
)
targets_only.to_csv(
    root / "tables" / "scgpt_ai18_targets_canonical.tsv.gz",
    sep="\t", index=False, compression="gzip"
)
manifest.to_csv(
    root / "tables" / "scgpt_ai18_target_manifest.tsv",
    sep="\t", index=False
)
pd.DataFrame({"target": usable_targets}).to_csv(
    root / "tables" / "scgpt_ai18_targets_usable.tsv",
    sep="\t", index=False
)

summary = {
    "n_samples_locked": int(df.shape[0]),
    "n_embedding_dims": int(len(emb_cols)),
    "n_ai18_columns_all": int(len(all_ai18)),
    "n_ai18_columns_canonical": int(len(canonical_ai18)),
    "n_ai18_columns_dropped_duplicate_scgpt_suffix": int(len(all_ai18) - len(canonical_ai18)),
    "n_usable_targets": int(len(usable_targets)),
    "usable_targets": usable_targets,
}

with open(root / "meta" / "step7_target_manifest_summary.json", "w", encoding="utf-8") as fh:
    json.dump(summary, fh, indent=2)

with open(root / "meta" / "step7_target_manifest_summary.txt", "w", encoding="utf-8") as fh:
    fh.write(f"n_samples_locked\t{summary['n_samples_locked']}\n")
    fh.write(f"n_embedding_dims\t{summary['n_embedding_dims']}\n")
    fh.write(f"n_ai18_columns_all\t{summary['n_ai18_columns_all']}\n")
    fh.write(f"n_ai18_columns_canonical\t{summary['n_ai18_columns_canonical']}\n")
    fh.write(f"n_ai18_columns_dropped_duplicate_scgpt_suffix\t{summary['n_ai18_columns_dropped_duplicate_scgpt_suffix']}\n")
    fh.write(f"n_usable_targets\t{summary['n_usable_targets']}\n")
    fh.write("usable_targets\t" + ",".join(summary["usable_targets"]) + "\n")
