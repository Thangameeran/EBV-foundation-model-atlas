import json
import math
import pathlib
import random
import re
import warnings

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

warnings.filterwarnings("ignore", category=FutureWarning)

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
frozen_summary_path = root / "refs" / "scgpt_loocv_regression_summary.tsv"

target_col = "AI18_median_signed_low"
batch_size = 64
max_length = 1200
epochs = 4
lr = 1e-4
weight_decay = 1e-4
train_cap_per_sample = 2048
val_cap_per_sample = 2048
test_cap_per_sample = None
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

def sample_cap(df, cap=None):
    if cap is None:
        return df.copy().reset_index(drop=True)
    parts = []
    for _, sub in df.groupby("sample_unit", sort=True, observed=False):
        if sub.shape[0] > cap:
            parts.append(sub.sample(n=cap, random_state=SEED))
        else:
            parts.append(sub)
    return pd.concat(parts, axis=0).reset_index(drop=True)

def build_base_model(cfg, vocab, ckpt_dir):
    model = TransformerModel(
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
    load_pretrained(model, state, verbose=False)
    return model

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

class SparseCellDataset(Dataset):
    def __init__(self, x_csr, gene_ids, frame, cell_to_idx, cls_token_id, pad_value, target_col):
        self.x = x_csr
        self.gene_ids = gene_ids
        self.frame = frame.reset_index(drop=True).copy()
        self.cls_token_id = int(cls_token_id)
        self.pad_value = float(pad_value)
        self.target_col = target_col

        self.indices = [cell_to_idx[cid] for cid in self.frame["cell_id"].astype(str)]
        self.targets = self.frame[self.target_col].astype(float).to_numpy()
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

def make_collate(vocab, cfg):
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
    return collate_with_meta

def run_eval(model, loader, vocab, cfg, y_mean, y_std, split_name):
    model.eval()
    rows = []
    loss_vals = []
    criterion = nn.MSELoss()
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

adata = ad.read_h5ad(h5ad_path)
obs = adata.obs.copy()
for col in obs.columns:
    if obs[col].dtype == object:
        obs[col] = obs[col].fillna("").astype(str)
obs["cell_id"] = obs.index.astype(str)
adata.obs = obs

cell_manifest = pd.read_csv(cell_manifest_path, sep="\t", compression="gzip", low_memory=False)
sample_manifest = pd.read_csv(sample_manifest_path, sep="\t", compression="gzip", low_memory=False)
frozen_summary = pd.read_csv(frozen_summary_path, sep="\t")

for df in (cell_manifest, sample_manifest, frozen_summary):
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].fillna("").astype(str)

cell_manifest = cell_manifest.drop_duplicates(subset=["cell_id"]).copy()
sample_manifest = sample_manifest.drop_duplicates(subset=["sample_unit"]).copy()

labeled_sample_order = sample_manifest["sample_unit"].astype(str).tolist()
labeled_sample_order = sorted(labeled_sample_order)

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

cell_to_idx = {cid: i for i, cid in enumerate(adata.obs["cell_id"].astype(str).tolist())}
collate_with_meta = make_collate(vocab, cfg)

fold_rows = []
all_test_sample_rows = []
all_epoch_rows = []
all_trainable_rows = []

for fold_idx, test_sample in enumerate(labeled_sample_order, start=1):
    test_pos = labeled_sample_order.index(test_sample)
    val_sample = labeled_sample_order[(test_pos + 1) % len(labeled_sample_order)]
    if val_sample == test_sample:
        raise RuntimeError("Validation sample equals test sample")

    train_samples = [s for s in labeled_sample_order if s not in {test_sample, val_sample}]

    fold_obs = adata.obs[["cell_id", "sample_unit", target_col]].copy()

    train_df = fold_obs.loc[fold_obs["sample_unit"].isin(train_samples)].copy()
    val_df = fold_obs.loc[fold_obs["sample_unit"] == val_sample].copy()
    test_df = fold_obs.loc[fold_obs["sample_unit"] == test_sample].copy()

    train_df = sample_cap(train_df, train_cap_per_sample)
    val_df = sample_cap(val_df, val_cap_per_sample)
    test_df = sample_cap(test_df, test_cap_per_sample)

    train_ds = SparseCellDataset(adata.X, gene_ids, train_df, cell_to_idx, vocab["<cls>"], cfg["pad_value"], target_col)
    val_ds = SparseCellDataset(adata.X, gene_ids, val_df, cell_to_idx, vocab["<cls>"], cfg["pad_value"], target_col)
    test_ds = SparseCellDataset(adata.X, gene_ids, test_df, cell_to_idx, vocab["<cls>"], cfg["pad_value"], target_col)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=collate_with_meta)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_with_meta)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_with_meta)

    y_train = train_df[target_col].astype(float).to_numpy()
    y_mean = float(np.mean(y_train))
    y_std = float(np.std(y_train))
    if y_std == 0:
        y_std = 1.0

    base_model = build_base_model(cfg, vocab, ckpt_dir)
    lora_cfg = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        target_modules=["out_proj", "linear1", "linear2"],
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    model = ScGPTLoRARegressor(peft_model, cfg["embsize"]).to(device)

    trainable_rows = []
    for n, p in model.named_parameters():
        if p.requires_grad:
            trainable_rows.append({
                "fold": fold_idx,
                "test_sample": test_sample,
                "parameter_name": n,
                "n_params": int(p.numel()),
            })
    all_trainable_rows.extend(trainable_rows)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()

    best_val = math.inf
    best_state = None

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

        train_cell, train_sample, train_metrics = run_eval(model, train_loader, vocab, cfg, y_mean, y_std, "train")
        val_cell, val_sample_df, val_metrics = run_eval(model, val_loader, vocab, cfg, y_mean, y_std, "val")

        all_epoch_rows.append({
            "fold": fold_idx,
            "epoch": epoch,
            "test_sample": test_sample,
            "val_sample": val_sample,
            "train_batch_loss_mean": float(np.mean(batch_losses)) if batch_losses else np.nan,
            "train_sample_mae": train_metrics["sample_mae"],
            "train_sample_rmse": train_metrics["sample_rmse"],
            "train_sample_pearson": train_metrics["sample_pearson"],
            "train_sample_spearman": train_metrics["sample_spearman"],
            "val_sample_mae": val_metrics["sample_mae"],
            "val_sample_rmse": val_metrics["sample_rmse"],
            "val_sample_pearson": val_metrics["sample_pearson"],
            "val_sample_spearman": val_metrics["sample_spearman"],
        })

        if val_metrics["sample_mae"] < best_val:
            best_val = val_metrics["sample_mae"]
            best_state = {
                "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "epoch": epoch,
                "y_mean": y_mean,
                "y_std": y_std,
            }

    if best_state is None:
        raise RuntimeError(f"No best state captured for fold {fold_idx}")

    model.load_state_dict(best_state["model_state_dict"])

    train_cell, train_sample, train_metrics = run_eval(model, train_loader, vocab, cfg, best_state["y_mean"], best_state["y_std"], "train")
    val_cell, val_sample_df, val_metrics = run_eval(model, val_loader, vocab, cfg, best_state["y_mean"], best_state["y_std"], "val")
    test_cell, test_sample_df, test_metrics = run_eval(model, test_loader, vocab, cfg, best_state["y_mean"], best_state["y_std"], "test")

    fold_dir = root / "folds" / f"fold_{fold_idx:02d}__{re.sub(r'[^A-Za-z0-9._-]+', '_', test_sample)}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    train_sample.to_csv(fold_dir / "train_sample_predictions.tsv", sep="\t", index=False)
    val_sample_df.to_csv(fold_dir / "val_sample_predictions.tsv", sep="\t", index=False)
    test_sample_df.to_csv(fold_dir / "test_sample_predictions.tsv", sep="\t", index=False)
    train_cell.to_csv(fold_dir / "train_cell_predictions.tsv.gz", sep="\t", index=False, compression="gzip")
    val_cell.to_csv(fold_dir / "val_cell_predictions.tsv.gz", sep="\t", index=False, compression="gzip")
    test_cell.to_csv(fold_dir / "test_cell_predictions.tsv.gz", sep="\t", index=False, compression="gzip")

    fold_row = {
        "fold": fold_idx,
        "test_sample": test_sample,
        "val_sample": val_sample,
        "best_epoch": int(best_state["epoch"]),
        "n_train_samples": len(train_samples),
        "n_val_samples": 1,
        "n_test_samples": 1,
        "n_train_cells": int(train_df.shape[0]),
        "n_val_cells": int(val_df.shape[0]),
        "n_test_cells": int(test_df.shape[0]),
        "val_sample_mae": val_metrics["sample_mae"],
        "val_sample_rmse": val_metrics["sample_rmse"],
        "test_sample_mae": test_metrics["sample_mae"],
        "test_sample_rmse": test_metrics["sample_rmse"],
        "test_sample_y_true": float(test_sample_df["y_true"].iloc[0]),
        "test_sample_y_pred": float(test_sample_df["y_pred"].iloc[0]),
        "test_sample_abs_error": float(abs(test_sample_df["y_true"].iloc[0] - test_sample_df["y_pred"].iloc[0])),
    }
    fold_rows.append(fold_row)
    all_test_sample_rows.append(test_sample_df.assign(fold=fold_idx, val_sample=val_sample))

    del model, peft_model, base_model, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

fold_df = pd.DataFrame(fold_rows).sort_values("fold").reset_index(drop=True)
fold_df.to_csv(root / "metrics" / "fold_metrics.tsv", sep="\t", index=False)

epoch_df = pd.DataFrame(all_epoch_rows).sort_values(["fold", "epoch"]).reset_index(drop=True)
epoch_df.to_csv(root / "metrics" / "epoch_metrics.tsv", sep="\t", index=False)

test_sample_all = pd.concat(all_test_sample_rows, axis=0, ignore_index=True)
test_sample_all.to_csv(root / "metrics" / "all_test_sample_predictions.tsv", sep="\t", index=False)

trainable_df = pd.DataFrame(all_trainable_rows)
trainable_df.to_csv(root / "metrics" / "trainable_parameters_by_fold.tsv", sep="\t", index=False)

overall = {
    "target": target_col,
    "n_folds": int(fold_df.shape[0]),
    "n_test_samples_total": int(test_sample_all.shape[0]),
    "loso_sample_mae": float(mean_absolute_error(test_sample_all["y_true"], test_sample_all["y_pred"])),
    "loso_sample_rmse": float(np.sqrt(mean_squared_error(test_sample_all["y_true"], test_sample_all["y_pred"]))),
    "loso_sample_pearson": safe_corr(pearsonr, test_sample_all["y_true"], test_sample_all["y_pred"]),
    "loso_sample_spearman": safe_corr(spearmanr, test_sample_all["y_true"], test_sample_all["y_pred"]),
    "mean_best_epoch": float(fold_df["best_epoch"].mean()),
    "median_best_epoch": float(fold_df["best_epoch"].median()),
    "mean_val_sample_mae": float(fold_df["val_sample_mae"].mean()),
    "median_val_sample_mae": float(fold_df["val_sample_mae"].median()),
    "mean_test_sample_mae": float(fold_df["test_sample_mae"].mean()),
    "median_test_sample_mae": float(fold_df["test_sample_mae"].median()),
    "lora_rank": lora_rank,
    "lora_alpha": lora_alpha,
    "lora_dropout": lora_dropout,
    "trainable_params_total_per_fold": int(trainable_df.groupby(["fold"])["n_params"].sum().iloc[0]),
}

frozen_row = frozen_summary.loc[frozen_summary["target"] == target_col]
if frozen_row.shape[0] == 1:
    fr = frozen_row.iloc[0]
    overall["frozen_scgpt_loocv_mae"] = float(fr["mae_loocv"])
    overall["frozen_scgpt_loocv_rmse"] = float(fr["rmse_loocv"])
    overall["frozen_scgpt_loocv_pearson"] = float(fr["pearson_loocv"])
    overall["frozen_scgpt_loocv_spearman"] = float(fr["spearman_loocv"])
    overall["delta_mae_lora_minus_frozen"] = overall["loso_sample_mae"] - overall["frozen_scgpt_loocv_mae"]
    overall["delta_rmse_lora_minus_frozen"] = overall["loso_sample_rmse"] - overall["frozen_scgpt_loocv_rmse"]

(root / "meta" / "step19_scgpt_lora_loso_primary_summary.json").write_text(
    json.dumps(overall, indent=2),
    encoding="utf-8"
)

with open(root / "meta" / "step19_scgpt_lora_loso_primary_summary.txt", "w", encoding="utf-8") as fh:
    for k, v in overall.items():
        fh.write(f"{k}\t{v}\n")
