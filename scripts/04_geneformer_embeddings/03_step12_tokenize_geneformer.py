import json
import pathlib

from datasets import load_from_disk
from geneformer import TranscriptomeTokenizer

root = pathlib.Path(__file__).resolve().parents[1]
input_dir = root / "input"
output_dir = root / "tokenized"
output_prefix = "ebv_locked_v2"

tk = TranscriptomeTokenizer(
    custom_attr_name_dict={
        "sample_unit": "sample_unit",
        "split": "split",
        "dataset_std": "dataset_std",
        "sample_std": "sample_std",
        "donor_std": "donor_std",
        "time_std": "time_std",
        "condition_std": "condition_std",
        "batch_std": "batch_std",
    },
    nproc=4,
    chunk_size=512,
    model_version="V2",
)

tk.tokenize_data(
    str(input_dir),
    str(output_dir),
    output_prefix,
    file_format="h5ad",
)

dataset_candidates = sorted(output_dir.glob("*.dataset"))
if len(dataset_candidates) == 0:
    dataset_candidates = sorted(output_dir.glob("**/*.dataset"))

if len(dataset_candidates) == 0:
    raise FileNotFoundError("No .dataset output found after tokenization.")

ds_path = dataset_candidates[0]
ds = load_from_disk(str(ds_path))

summary = {
    "tokenized_dataset_path": str(ds_path),
    "n_rows_tokenized": int(ds.num_rows),
    "column_names": list(ds.column_names),
}

(root / "meta" / "step12_geneformer_tokenize_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8",
)

with open(root / "meta" / "step12_geneformer_tokenize_summary.txt", "w", encoding="utf-8") as fh:
    fh.write(f"tokenized_dataset_path\t{summary['tokenized_dataset_path']}\n")
    fh.write(f"n_rows_tokenized\t{summary['n_rows_tokenized']}\n")
    fh.write("column_names\t" + ",".join(summary["column_names"]) + "\n")
