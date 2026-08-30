import json
import pathlib
import pandas as pd

root = pathlib.Path(__file__).resolve().parents[1]

all_path = root / "refs" / "scgpt_sample_benchmark_table.tsv.gz"
present_path = root / "refs" / "scgpt_sample_benchmark_present_only.tsv.gz"
missing_path = root / "refs" / "scgpt_missing_samples.tsv"

all_df = pd.read_csv(all_path, sep="\t", compression="gzip")
present_df = pd.read_csv(present_path, sep="\t", compression="gzip")
missing_df = pd.read_csv(missing_path, sep="\t")

for df in (all_df, present_df, missing_df):
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].fillna("").astype(str)

emb_cols = [c for c in present_df.columns if c.startswith("emb_")]
ai18_cols = [c for c in present_df.columns if c.startswith("AI18_")]

key_cols = [
    c for c in [
        "sample_unit", "split", "dataset_std", "sample_std", "donor_std",
        "time_std", "condition_std", "batch_std", "n_cells_used_for_sample",
        "has_scgpt_embedding"
    ] if c in present_df.columns
]

if len(emb_cols) == 0:
    raise ValueError("No emb_ columns found in present-only benchmark table")

locked = present_df.copy()
locked["scgpt_locked_cohort"] = True

split_order = ["train", "val", "test"]
locked["split"] = pd.Categorical(locked["split"], categories=split_order, ordered=True)
locked = locked.sort_values(["split", "dataset_std", "sample_unit"]).reset_index(drop=True)

X = locked[key_cols + emb_cols].copy()
Y = locked[key_cols + ai18_cols].copy() if len(ai18_cols) > 0 else locked[key_cols].copy()

split_lock = locked[[c for c in ["sample_unit", "split", "dataset_std", "sample_std"] if c in locked.columns]].copy()
manifest_df = locked[key_cols + ai18_cols].copy() if len(ai18_cols) > 0 else locked[key_cols].copy()

if len(ai18_cols) > 0:
    ai18_nonmissing = {c: int(locked[c].notna().sum()) for c in ai18_cols}
else:
    ai18_nonmissing = {}

expected_by_split = all_df["split"].value_counts(dropna=False).sort_index()
locked_by_split = locked["split"].value_counts(dropna=False).sort_index()
missing_by_split = missing_df["split"].value_counts(dropna=False).sort_index() if "split" in missing_df.columns else {}

summary = {
    "n_samples_expected_prelock": int(all_df["sample_unit"].nunique()),
    "n_samples_locked": int(locked["sample_unit"].nunique()),
    "n_samples_missing": int(missing_df.shape[0]),
    "missing_sample_units": missing_df["sample_unit"].astype(str).tolist() if "sample_unit" in missing_df.columns else [],
    "n_embedding_dims": int(len(emb_cols)),
    "n_ai18_columns": int(len(ai18_cols)),
    "ai18_nonmissing_counts": ai18_nonmissing,
    "expected_split_counts": {str(k): int(v) for k, v in expected_by_split.items()},
    "locked_split_counts": {str(k): int(v) for k, v in locked_by_split.items()},
    "missing_split_counts": {str(k): int(v) for k, v in missing_by_split.items()} if isinstance(missing_by_split, dict) else {str(k): int(v) for k, v in missing_by_split.items()},
}

(root / "tables" / "scgpt_locked_cohort_manifest.tsv.gz").parent.mkdir(parents=True, exist_ok=True)

locked.to_csv(root / "tables" / "scgpt_locked_cohort_full.tsv.gz", sep="\t", index=False, compression="gzip")
X.to_csv(root / "tables" / "scgpt_locked_X_embeddings.tsv.gz", sep="\t", index=False, compression="gzip")
Y.to_csv(root / "tables" / "scgpt_locked_Y_ai18_targets.tsv.gz", sep="\t", index=False, compression="gzip")
split_lock.to_csv(root / "tables" / "scgpt_locked_split_table.tsv", sep="\t", index=False)
manifest_df.to_csv(root / "tables" / "scgpt_locked_cohort_manifest.tsv.gz", sep="\t", index=False, compression="gzip")

with open(root / "meta" / "step6_locked_cohort_summary.json", "w", encoding="utf-8") as fh:
    json.dump(summary, fh, indent=2)

with open(root / "meta" / "step6_locked_cohort_summary.txt", "w", encoding="utf-8") as fh:
    fh.write(f"n_samples_expected_prelock\t{summary['n_samples_expected_prelock']}\n")
    fh.write(f"n_samples_locked\t{summary['n_samples_locked']}\n")
    fh.write(f"n_samples_missing\t{summary['n_samples_missing']}\n")
    fh.write("missing_sample_units\t" + ",".join(summary["missing_sample_units"]) + "\n")
    fh.write(f"n_embedding_dims\t{summary['n_embedding_dims']}\n")
    fh.write(f"n_ai18_columns\t{summary['n_ai18_columns']}\n")
    fh.write("\n[EXPECTED SPLIT COUNTS]\n")
    for k, v in summary["expected_split_counts"].items():
        fh.write(f"{k}\t{v}\n")
    fh.write("\n[LOCKED SPLIT COUNTS]\n")
    for k, v in summary["locked_split_counts"].items():
        fh.write(f"{k}\t{v}\n")
    fh.write("\n[MISSING SPLIT COUNTS]\n")
    for k, v in summary["missing_split_counts"].items():
        fh.write(f"{k}\t{v}\n")
    fh.write("\n[AI18 NONMISSING COUNTS]\n")
    for k, v in summary["ai18_nonmissing_counts"].items():
        fh.write(f"{k}\t{v}\n")
