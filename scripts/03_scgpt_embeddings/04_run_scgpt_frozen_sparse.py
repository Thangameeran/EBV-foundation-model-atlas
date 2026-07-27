import json
import pathlib
import sys

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch.utils.data import Dataset, DataLoader, SequentialSampler
from tqdm import tqdm

from scgpt.data_collator import DataCollator
from scgpt.model import TransformerModel
from scgpt.tokenizer import GeneVocab
from scgpt.utils import load_pretrained


h5ad_path = pathlib.Path(sys.argv[1]).resolve()
ckpt_dir = pathlib.Path(sys.argv[2]).resolve()
sample_meta_path = pathlib.Path(sys.argv[3]).resolve()
outdir = pathlib.Path(sys.argv[4]).resolve()
batch_size = int(sys.argv[5])
max_length = int(sys.argv[6])

outdir.mkdir(parents=True, exist_ok=True)
(outdir / "embeddings").mkdir(parents=True, exist_ok=True)
(outdir / "meta").mkdir(parents=True, exist_ok=True)

vocab_file = ckpt_dir / "vocab.json"
args_file = ckpt_dir / "args.json"
model_file = ckpt_dir / "best_model.pt"

for p in [h5ad_path, vocab_file, args_file, model_file, sample_meta_path]:
    if not p.exists():
        raise FileNotFoundError(f"Missing required file: {p}")

adata = ad.read_h5ad(h5ad_path)

if not sp.issparse(adata.X):
    adata.X = sp.csr_matrix(adata.X)
else:
    adata.X = adata.X.tocsr()

n_cells_input = int(adata.n_obs)
n_genes_input = int(adata.n_vars)

gene_col = "index"
adata.var["index"] = adata.var_names.astype(str)

pad_token = "<pad>"
special_tokens = [pad_token, "<cls>", "<eoc>"]

vocab = GeneVocab.from_file(vocab_file)
for s in special_tokens:
    if s not in vocab:
        vocab.append_token(s)

adata.var["id_in_vocab"] = [vocab[g] if g in vocab else -1 for g in adata.var[gene_col]]
keep_genes = np.asarray(adata.var["id_in_vocab"] >= 0)
n_genes_in_vocab = int(keep_genes.sum())
n_genes_missing = int((~keep_genes).sum())

adata = adata[:, keep_genes].copy()
adata.X = adata.X.tocsr()
adata.var["id_in_vocab"] = adata.var["id_in_vocab"].astype(int)

matched_nnz_per_cell = np.asarray(adata.X.getnnz(axis=1)).ravel()
keep_cells = matched_nnz_per_cell > 0
n_cells_dropped_zero_vocab = int((~keep_cells).sum())

adata = adata[keep_cells, :].copy()
adata.X = adata.X.tocsr()

gene_ids = np.asarray(adata.var["id_in_vocab"], dtype=np.int64)
n_cells_used = int(adata.n_obs)

with open(args_file, "r", encoding="utf-8") as fh:
    model_configs = json.load(fh)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_amp = torch.cuda.is_available()

model = TransformerModel(
    ntoken=len(vocab),
    d_model=model_configs["embsize"],
    nhead=model_configs["nheads"],
    d_hid=model_configs["d_hid"],
    nlayers=model_configs["nlayers"],
    nlayers_cls=model_configs["n_layers_cls"],
    n_cls=1,
    vocab=vocab,
    dropout=model_configs["dropout"],
    pad_token=model_configs["pad_token"],
    pad_value=model_configs["pad_value"],
    do_mvc=True,
    do_dab=False,
    use_batch_labels=False,
    domain_spec_batchnorm=False,
    explicit_zero_prob=False,
    use_fast_transformer=False,
    fast_transformer_backend="flash",
    pre_norm=False,
)

state = torch.load(model_file, map_location=device)
load_pretrained(model, state, verbose=False)
model.to(device)
model.eval()

class SparseRowsDataset(Dataset):
    def __init__(self, x_csr, gene_ids, cls_token_id, pad_value):
        self.x = x_csr
        self.gene_ids = np.asarray(gene_ids, dtype=np.int64)
        self.cls_token_id = int(cls_token_id)
        self.pad_value = float(pad_value)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        row = self.x.getrow(idx)
        nz = row.indices
        vals = row.data.astype(np.float32, copy=False)
        gids = self.gene_ids[nz]

        gids = np.insert(gids, 0, self.cls_token_id).astype(np.int64, copy=False)
        vals = np.insert(vals, 0, self.pad_value).astype(np.float32, copy=False)

        return {
            "id": idx,
            "genes": torch.from_numpy(gids),
            "expressions": torch.from_numpy(vals),
        }

dataset = SparseRowsDataset(
    adata.X,
    gene_ids=gene_ids,
    cls_token_id=vocab["<cls>"],
    pad_value=model_configs["pad_value"],
)

collator = DataCollator(
    do_padding=True,
    pad_token_id=vocab[model_configs["pad_token"]],
    pad_value=model_configs["pad_value"],
    do_mlm=False,
    do_binning=True,
    max_length=max_length,
    sampling=True,
    keep_first_n_tokens=1,
)

loader = DataLoader(
    dataset,
    batch_size=batch_size,
    sampler=SequentialSampler(dataset),
    collate_fn=collator,
    drop_last=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available(),
)

emb_dim = int(model_configs["embsize"])
embeddings = np.zeros((len(dataset), emb_dim), dtype=np.float32)

count = 0
with torch.no_grad():
    for batch in tqdm(loader, desc="Frozen scGPT embedding"):
        input_gene_ids = batch["gene"].to(device, non_blocking=True)
        input_expr = batch["expr"].to(device, non_blocking=True)
        src_key_padding_mask = input_gene_ids.eq(vocab[model_configs["pad_token"]])

        if use_amp:
            with torch.cuda.amp.autocast():
                out = model._encode(
                    input_gene_ids,
                    input_expr,
                    src_key_padding_mask=src_key_padding_mask,
                    batch_labels=None,
                )
        else:
            out = model._encode(
                input_gene_ids,
                input_expr,
                src_key_padding_mask=src_key_padding_mask,
                batch_labels=None,
            )

        batch_emb = out[:, 0, :].detach().cpu().numpy().astype(np.float32, copy=False)
        norms = np.linalg.norm(batch_emb, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        batch_emb = batch_emb / norms

        embeddings[count:count + batch_emb.shape[0], :] = batch_emb
        count += batch_emb.shape[0]

obs = adata.obs.copy()
obs["cell_id"] = obs.index.astype(str)

var_df = pd.DataFrame(index=[f"scgpt_{i:04d}" for i in range(emb_dim)])
var_df["embedding_dim"] = np.arange(emb_dim, dtype=int)

emb_adata = ad.AnnData(X=embeddings, obs=obs, var=var_df)
emb_adata.uns["scgpt_frozen_info"] = {
    "source_h5ad": str(h5ad_path),
    "checkpoint_dir": str(ckpt_dir),
    "device": str(device),
    "batch_size": int(batch_size),
    "max_length": int(max_length),
    "n_cells_input": int(n_cells_input),
    "n_cells_used": int(n_cells_used),
    "n_cells_dropped_zero_vocab": int(n_cells_dropped_zero_vocab),
    "n_genes_input": int(n_genes_input),
    "n_genes_in_vocab": int(n_genes_in_vocab),
    "n_genes_missing": int(n_genes_missing),
    "embedding_dim": int(emb_dim),
}

emb_h5ad = outdir / "embeddings" / "atlas_scgpt_frozen_embeddings_only.h5ad"
emb_adata.write_h5ad(emb_h5ad, compression="gzip")

np.save(outdir / "embeddings" / "atlas_scgpt_frozen_embeddings.npy", embeddings)

sample_col = "sample_unit"
if sample_col not in obs.columns:
    raise ValueError("sample_unit not found in obs")

sample_units = obs[sample_col].astype(str).to_numpy()
unique_samples = pd.unique(sample_units)

records = []
for s in unique_samples:
    idx = np.where(sample_units == s)[0]
    mean_vec = embeddings[idx].mean(axis=0)
    rec = {"sample_unit": s, "n_cells_used_for_sample": int(len(idx))}
    for j, val in enumerate(mean_vec):
        rec[f"emb_{j:04d}"] = float(val)
    records.append(rec)

sample_mean_df = pd.DataFrame.from_records(records)

sample_meta = pd.read_csv(sample_meta_path, sep="\t", compression="gzip")
for col in sample_meta.columns:
    if sample_meta[col].dtype == object:
        sample_meta[col] = sample_meta[col].fillna("").astype(str)

sample_mean_with_meta = sample_meta.merge(sample_mean_df, on="sample_unit", how="left")
sample_mean_path = outdir / "embeddings" / "sample_mean_scgpt_frozen_embeddings.tsv.gz"
sample_mean_with_meta.to_csv(sample_mean_path, sep="\t", index=False, compression="gzip")

cell_obs_keep = obs.copy()
cell_obs_keep.to_csv(outdir / "meta" / "cell_metadata_used_for_embeddings.tsv.gz", sep="\t", index=False, compression="gzip")

summary_lines = [
    f"h5ad\t{h5ad_path}",
    f"checkpoint_dir\t{ckpt_dir}",
    f"device\t{device}",
    f"batch_size\t{batch_size}",
    f"max_length\t{max_length}",
    f"n_cells_input\t{n_cells_input}",
    f"n_cells_used\t{n_cells_used}",
    f"n_cells_dropped_zero_vocab\t{n_cells_dropped_zero_vocab}",
    f"n_genes_input\t{n_genes_input}",
    f"n_genes_in_vocab\t{n_genes_in_vocab}",
    f"pct_genes_in_vocab\t{round(100.0 * n_genes_in_vocab / max(1, n_genes_input), 4)}",
    f"n_genes_missing\t{n_genes_missing}",
    f"embedding_dim\t{emb_dim}",
    f"n_samples_with_means\t{sample_mean_df.shape[0]}",
    f"embeddings_h5ad\t{emb_h5ad}",
    f"embeddings_npy\t{outdir / 'embeddings' / 'atlas_scgpt_frozen_embeddings.npy'}",
    f"sample_mean_tsv\t{sample_mean_path}",
]

(outdir / "meta" / "step4_scgpt_frozen_summary.txt").write_text(
    "\n".join(summary_lines) + "\n",
    encoding="utf-8",
)
