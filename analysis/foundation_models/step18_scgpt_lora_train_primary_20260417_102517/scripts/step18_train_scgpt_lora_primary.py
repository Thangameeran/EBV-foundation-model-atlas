import json
import math
import pathlib
import random
from collections import defaultdict

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
from peft import LoraConfig, TaskType, get_peft_model
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error
from torch.utils.data import DataLoader, Dataset

from scgpt.data_collator import DataCollator
from scgpt.model import TransformerModel
from scgpt.tokenizer import GeneVocab
from scgpt.utils import load_pretrained

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

root = pathlib.Path(__file__).resolve().parents[1]

ckpt_dir = root / "refs" / "scgpt_whole_human_checkpoint"
h5ad_path = root / "refs" / "scgpt_peft_locked_with_targets.h5ad"
cell_manifest_path = root / "refs" / "AI18_median_signed_low__cell_manifest.tsv.gz"
sample_manifest_path = root / "refs" / "AI18_median_signed_low__sample_manifest.tsv.gz"

target_col = "AI18_median_signed_low"
batch_size = 64
max_length = 1200
epochs = 8
lr = 1e-4
weight_decay = 1e-4
train_cap_per_sample = 4096
eval_cap_per_sample = None
lora_rank = 8
lora_alpha = 16
lora_dropout = 0.05

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def safe_corr(func, y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) < 2:
        return np.nan
    if np.allclose(y_true, y_true[0]) or np.allclose(y_pred, y_pred[0]):
        return np.nan
    try:
        return float(func(y_true, y_pred)[0])
    except Exception:
        return np.nan

adata = ad.read_h5ad(h5ad_path)
obs = adata.obs.copy()
for col in obs.columns:
    if obs[col].dtype == object:
        obs[col] = obs[col].fillna("").astype(str)
obs["cell_id"] = obs.index.astype(str)
adata.obs = obs

cell_manifest = pd.read_csv(cell_manifest_path, sep="\t", compression="gzip")
sample_manifest = pd.read_csv(sample_manifest_path, sep="\t", compression="gzip")

for df in (cell_manifest, sample_manifest):
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].fillna("").astype(str)

cell_manifest = cell_manifest.drop_duplicates(subset=["cell_id"]).copy()
keep_ids = set(cell_manifest["cell_id"].astype(str))
adata = adata[adata.obs["cell_id"].isin(keep_ids)].copy()
obs = adata.obs.copy()
obs["cell_id"] = obs.index.astype(str)
adata.obs = obs

if not sp.issparse(adata.X):
    adata.X = sp.csr_matrix(adata.X)
else:
    adata.X = adata.X.tocsr()

with open(ckpt_dir / "args.json", "r", encoding="utf-8") as fh:
    cfg = json.load(fh)

vocab = GeneVocab.from_file(ckpt_dir / "vocab.json")
for tok in ["<pad>", "<cls>", "<eoc>"]:
    if tok not in vocab:
        vocab.append_token(tok)

adata.var["id_in_vocab"] = [vocab[g] if g in vocab else -1 for g in adata.var_names.astype(str)]
keep_genes = np.asarray(adata.var["id_in_vocab"] >= 0)
adata = adata[:, keep_genes].copy()
adata.X = adata.X.tocsr()
adata.var["id_in_vocab"] = adata.var["id_in_vocab"].astype(int)
gene_ids = np.asarray(adata.var["id_in_vocab"], dtype=np.int64)

nnz_per_cell = np.asarray(adata.X.getnnz(axis=1)).ravel()
adata = adata[nnz_per_cell > 0].copy()
adata.X = adata.X.tocsr()
obs = adata.obs.copy()
obs["cell_id"] = obs.index.astype(str)
adata.obs = obs

train_df = obs.loc[obs["split"] == "train", ["cell_id", "sample_unit", target_col]].copy()
val_df = obs.loc[obs["split"] == "val", ["cell_id", "sample_unit", target_col]].copy()
test_df = obs.loc[obs["split"] == "test", ["cell_id", "sample_unit", target_col]].copy()

def sample_cap(df, cap=None):
    if cap is None:
        return df.copy()
    parts = []
    for _, sub in df.groupby("sample_unit", sort=True):
        if sub.shape[0] > cap:
            parts.append(sub.sample(n=cap, random_state=SEED))
        else:
            parts.append(sub)
    return pd.concat(parts, axis=0).reset_index(drop=True)

train_df = sample_cap(train_df, train_cap_per_sample)
val_df = sample_cap(val_df, eval_cap_per_sample)
test_df = sample_cap(test_df, eval_cap_per_sample)

cell_to_idx = {cid: i for i, cid in enumerate(adata.obs["cell_id"].astype(str).tolist())}

class SparseCellDataset(Dataset):
    def __init__(self, x_csr, gene_ids, frame, cls_token_id, pad_value):
        self.x = x_csr
        self.gene_ids = gene_ids
        self.frame = frame.reset_index(drop=True).copy()
        self.cls_token_id = int(cls_token_id)
        self.pad_value = float(pad_value)

        self.indices = [cell_to_idx[cid] for cid in self.frame["cell_id"].astype(str)]
        self.targets = self.frame[target_col].astype(float).to_numpy()
        self.sample_units = self.frame["sample_unit"].astype(str).tolist()
        self.cell_ids = self.frame["cell_id"].astype(str).tolist()

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        row = self.x.getrow(self.indices[i])
        nz = row.indices
        vals = row.data.astype(np.float32, copy=False)
        gids = self.gene_ids[nz]

        gids = np.insert(gids, 0, self.cls_token_id).astype(np.int64, copy=False)
        vals = np.insert(vals, 0, self.pad_value).astype(np.float32, copy=False)

        return {
            "id": i,
            "genes": torch.from_numpy(gids),
            "expressions": torch.from_numpy(vals),
            "y": torch.tensor(self.targets[i], dtype=torch.float32),
            "sample_unit": self.sample_units[i],
            "cell_id": self.cell_ids[i],
        }

def collate_with_meta(batch):
    collator = DataCollator(
        do_padding=True,
        pad_token_id=vocab[cfg["pad_token"]],
        pad_value=cfg["pad_value"],
        do_mlm=False,
        do_binning=True,
        max_length=max_length,
        sampling=True,
        keep_first_n_tokens=1,
    )
    core = collator([{"id": b["id"], "genes": b["genes"], "expressions": b["expressions"]} for b in batch])
    core["y"] = torch.stack([b["y"] for b in batch], dim=0)
    core["sample_unit"] = [b["sample_unit"] for b in batch]
    core["cell_id"] = [b["cell_id"] for b in batch]
    return core

train_ds = SparseCellDataset(adata.X, gene_ids, train_df, vocab["<cls>"], cfg["pad_value"])
val_ds = SparseCellDataset(adata.X, gene_ids, val_df, vocab["<cls>"], cfg["pad_value"])
test_ds = SparseCellDataset(adata.X, gene_ids, test_df, vocab["<cls>"], cfg["pad_value"])

train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=collate_with_meta)
val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_with_meta)
test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_with_meta)

y_train = train_df[target_col].astype(float).to_numpy()
y_mean = float(np.mean(y_train))
y_std = float(np.std(y_train))
if y_std == 0:
    y_std = 1.0

base_model = TransformerModel(
    ntoken=len(vocab),
    d_model=cfg["embsize"],
    nhead=cfg["nheads"],
    d_hid=cfg["d_hid"],
    nlayers=cfg["nlayers"],
    nlayers_cls=cfg["n_layers_cls"],
    n_cls=1,
    vocab=vocab,
    dropout=cfg["dropout"],
    pad_token=cfg["pad_token"],
    pad_value=cfg["pad_value"],
    do_mvc=True,
    do_dab=False,
    use_batch_labels=False,
    domain_spec_batchnorm=False,
    explicit_zero_prob=False,
    use_fast_transformer=False,
    fast_transformer_backend="flash",
    pre_norm=False,
)
state = torch.load(ckpt_dir / "best_model.pt", map_location="cpu")
load_pretrained(base_model, state, verbose=False)

lora_cfg = LoraConfig(
    task_type=TaskType.FEATURE_EXTRACTION,
    r=lora_rank,
    lora_alpha=lora_alpha,
    lora_dropout=lora_dropout,
    bias="none",
    target_modules=["out_proj", "linear1", "linear2"],
)

peft_model = get_peft_model(base_model, lora_cfg)

class ScGPTLoRARegressor(nn.Module):
    def __init__(self, peft_model, emb_dim):
        super().__init__()
        self.peft_model = peft_model
        self.head = nn.Linear(emb_dim, 1)

    def forward(self, gene_ids, expr, mask):
        base = self.peft_model.get_base_model()
        encoded = base._encode(
            gene_ids,
            expr,
            src_key_padding_mask=mask,
            batch_labels=None,
        )
        cls = encoded[:, 0, :]
        pred = self.head(cls).squeeze(-1)
        return pred

model = ScGPTLoRARegressor(peft_model, cfg["embsize"]).to(device)

trainable = [(n, p.numel()) for n, p in model.named_parameters() if p.requires_grad]
trainable_df = pd.DataFrame(trainable, columns=["parameter_name", "n_params"])
trainable_df.to_csv(root / "metrics" / "trainable_parameters.tsv", sep="\t", index=False)

optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
criterion = nn.MSELoss()

def run_eval(loader, split_name):
    model.eval()
    rows = []
    loss_vals = []
    with torch.no_grad():
        for batch in loader:
            gene = batch["gene"].to(device)
            expr = batch["expr"].to(device)
            y = batch["y"].to(device)
            mask = gene.eq(vocab[cfg["pad_token"]])

            y_z = (y - y_mean) / y_std
            pred_z = model(gene, expr, mask)
            loss = criterion(pred_z, y_z)
            loss_vals.append(float(loss.item()))

            pred = (pred_z.detach().cpu().numpy() * y_std) + y_mean
            truth = y.detach().cpu().numpy()

            for i in range(len(pred)):
                rows.append({
                    "split": split_name,
                    "cell_id": batch["cell_id"][i],
                    "sample_unit": batch["sample_unit"][i],
                    "y_true": float(truth[i]),
                    "y_pred": float(pred[i]),
                })

    cell_df = pd.DataFrame(rows)
    sample_df = (
        cell_df.groupby(["split", "sample_unit"], as_index=False)
        .agg(y_true=("y_true", "mean"), y_pred=("y_pred", "mean"))
    )

    metrics = {
        "cell_loss_mean": float(np.mean(loss_vals)) if loss_vals else np.nan,
        "n_cells": int(cell_df.shape[0]),
        "n_samples": int(sample_df.shape[0]),
        "sample_mae": float(mean_absolute_error(sample_df["y_true"], sample_df["y_pred"])) if sample_df.shape[0] > 0 else np.nan,
        "sample_rmse": float(np.sqrt(mean_squared_error(sample_df["y_true"], sample_df["y_pred"]))) if sample_df.shape[0] > 0 else np.nan,
        "sample_pearson": safe_corr(pearsonr, sample_df["y_true"], sample_df["y_pred"]) if sample_df.shape[0] > 1 else np.nan,
        "sample_spearman": safe_corr(spearmanr, sample_df["y_true"], sample_df["y_pred"]) if sample_df.shape[0] > 1 else np.nan,
    }
    return cell_df, sample_df, metrics

epoch_rows = []
best_val = math.inf
best_state_path = root / "checkpoints" / "best_primary_lora_model.pt"

for epoch in range(1, epochs + 1):
    model.train()
    batch_losses = []

    for batch in train_loader:
        gene = batch["gene"].to(device)
        expr = batch["expr"].to(device)
        y = batch["y"].to(device)
        mask = gene.eq(vocab[cfg["pad_token"]])

        y_z = (y - y_mean) / y_std
        pred_z = model(gene, expr, mask)
        loss = criterion(pred_z, y_z)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        batch_losses.append(float(loss.item()))

    train_cell, train_sample, train_metrics = run_eval(train_loader, "train")
    val_cell, val_sample, val_metrics = run_eval(val_loader, "val")

    row = {
        "epoch": epoch,
        "train_batch_loss_mean": float(np.mean(batch_losses)) if batch_losses else np.nan,
        "train_sample_mae": train_metrics["sample_mae"],
        "train_sample_rmse": train_metrics["sample_rmse"],
        "train_sample_pearson": train_metrics["sample_pearson"],
        "train_sample_spearman": train_metrics["sample_spearman"],
        "val_sample_mae": val_metrics["sample_mae"],
        "val_sample_rmse": val_metrics["sample_rmse"],
        "val_sample_pearson": val_metrics["sample_pearson"],
        "val_sample_spearman": val_metrics["sample_spearman"],
    }
    epoch_rows.append(row)

    if val_metrics["sample_mae"] < best_val:
        best_val = val_metrics["sample_mae"]
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "y_mean": y_mean,
                "y_std": y_std,
                "target_col": target_col,
                "lora_rank": lora_rank,
                "lora_alpha": lora_alpha,
                "lora_dropout": lora_dropout,
            },
            best_state_path,
        )

epoch_df = pd.DataFrame(epoch_rows)
epoch_df.to_csv(root / "metrics" / "epoch_metrics.tsv", sep="\t", index=False)

checkpoint = torch.load(best_state_path, map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])

train_cell, train_sample, train_metrics = run_eval(train_loader, "train")
val_cell, val_sample, val_metrics = run_eval(val_loader, "val")
test_cell, test_sample, test_metrics = run_eval(test_loader, "test")

train_cell.to_csv(root / "metrics" / "train_cell_predictions.tsv.gz", sep="\t", index=False, compression="gzip")
val_cell.to_csv(root / "metrics" / "val_cell_predictions.tsv.gz", sep="\t", index=False, compression="gzip")
test_cell.to_csv(root / "metrics" / "test_cell_predictions.tsv.gz", sep="\t", index=False, compression="gzip")

train_sample.to_csv(root / "metrics" / "train_sample_predictions.tsv", sep="\t", index=False)
val_sample.to_csv(root / "metrics" / "val_sample_predictions.tsv", sep="\t", index=False)
test_sample.to_csv(root / "metrics" / "test_sample_predictions.tsv", sep="\t", index=False)

summary = {
    "target": target_col,
    "n_train_cells": int(train_df.shape[0]),
    "n_val_cells": int(val_df.shape[0]),
    "n_test_cells": int(test_df.shape[0]),
    "n_train_samples": int(train_df["sample_unit"].nunique()),
    "n_val_samples": int(val_df["sample_unit"].nunique()),
    "n_test_samples": int(test_df["sample_unit"].nunique()),
    "lora_rank": lora_rank,
    "lora_alpha": lora_alpha,
    "lora_dropout": lora_dropout,
    "best_checkpoint": str(best_state_path),
    "best_val_sample_mae": float(val_metrics["sample_mae"]),
    "best_val_sample_rmse": float(val_metrics["sample_rmse"]),
    "test_sample_mae": float(test_metrics["sample_mae"]),
    "test_sample_rmse": float(test_metrics["sample_rmse"]),
    "test_sample_pearson": test_metrics["sample_pearson"],
    "test_sample_spearman": test_metrics["sample_spearman"],
    "trainable_params_total": int(trainable_df["n_params"].sum()),
}

(root / "meta" / "step18_scgpt_lora_primary_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

with open(root / "meta" / "step18_scgpt_lora_primary_summary.txt", "w", encoding="utf-8") as fh:
    for k, v in summary.items():
        fh.write(f"{k}\t{v}\n")
