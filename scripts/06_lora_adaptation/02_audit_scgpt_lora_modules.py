import json
import pathlib
import re

import pandas as pd
import torch
import torch.nn as nn

from scgpt.model import TransformerModel
from scgpt.tokenizer import GeneVocab
from scgpt.utils import load_pretrained

root = pathlib.Path(__file__).resolve().parents[1]
ckpt_dir = root / "refs" / "scgpt_whole_human_checkpoint"
plan_path = root / "refs" / "scgpt_peft_target_plan.tsv"
primary_path = root / "refs" / "recommended_primary_target.txt"
secondary_path = root / "refs" / "recommended_secondary_target.txt"

args_file = ckpt_dir / "args.json"
vocab_file = ckpt_dir / "vocab.json"
model_file = ckpt_dir / "best_model.pt"

plan = pd.read_csv(plan_path, sep="\t")
primary_target = primary_path.read_text(encoding="utf-8").strip()
secondary_target = secondary_path.read_text(encoding="utf-8").strip()

with open(args_file, "r", encoding="utf-8") as fh:
    cfg = json.load(fh)

vocab = GeneVocab.from_file(vocab_file)
for tok in ["<pad>", "<cls>", "<eoc>"]:
    if tok not in vocab:
        vocab.append_token(tok)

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

state = torch.load(model_file, map_location="cpu")
load_pretrained(model, state, verbose=False)
model.eval()

rows = []
for name, module in model.named_modules():
    if isinstance(module, nn.Linear):
        rows.append({
            "module_name": name,
            "module_type": type(module).__name__,
            "in_features": int(module.in_features),
            "out_features": int(module.out_features),
            "weight_params": int(module.weight.numel()),
            "bias_params": int(module.bias.numel()) if module.bias is not None else 0,
            "total_params": int(sum(p.numel() for p in module.parameters())),
        })

linear_df = pd.DataFrame(rows)
if linear_df.empty:
    raise RuntimeError("No nn.Linear modules found in scGPT model")

linear_df["module_family"] = linear_df["module_name"].str.replace(r"\.\d+\.", ".<L>.", regex=True)
linear_df["is_transformer_backbone"] = linear_df["module_name"].str.contains("transformer_encoder")
linear_df["is_attention_out_proj"] = linear_df["module_name"].str.contains(r"self_attn\.out_proj$")
linear_df["is_ffn_linear1"] = linear_df["module_name"].str.contains(r"\.linear1$")
linear_df["is_ffn_linear2"] = linear_df["module_name"].str.contains(r"\.linear2$")
linear_df["is_classifier_like"] = linear_df["module_name"].str.contains(r"cls|decoder|mvc|pred", case=False, regex=True)

linear_df.to_csv(root / "tables" / "scgpt_linear_modules.tsv", sep="\t", index=False)

family_df = (
    linear_df.groupby("module_family", as_index=False)
    .agg(
        n_modules=("module_name", "size"),
        total_params=("total_params", "sum"),
        mean_in_features=("in_features", "mean"),
        mean_out_features=("out_features", "mean"),
        any_transformer_backbone=("is_transformer_backbone", "max"),
        any_attention_out_proj=("is_attention_out_proj", "max"),
        any_ffn_linear1=("is_ffn_linear1", "max"),
        any_ffn_linear2=("is_ffn_linear2", "max"),
        any_classifier_like=("is_classifier_like", "max"),
    )
    .sort_values(["any_transformer_backbone", "total_params", "module_family"], ascending=[False, False, True])
    .reset_index(drop=True)
)
family_df.to_csv(root / "tables" / "scgpt_linear_module_families.tsv", sep="\t", index=False)

candidate_rows = []
candidate_priority = []

for family, label in [
    (r"self_attn\.out_proj$", "attention_out_proj"),
    (r"\.linear1$", "ffn_linear1"),
    (r"\.linear2$", "ffn_linear2"),
]:
    sub = family_df.loc[
        family_df["module_family"].str.contains(family, regex=True) &
        family_df["any_transformer_backbone"].astype(bool)
    ].copy()
    if not sub.empty:
        sub["recommended_role"] = label
        candidate_rows.append(sub)
        candidate_priority.append(label)

if candidate_rows:
    candidate_df = pd.concat(candidate_rows, axis=0, ignore_index=True)
else:
    candidate_df = family_df.loc[family_df["any_transformer_backbone"].astype(bool)].copy()
    candidate_df["recommended_role"] = "manual_review"

candidate_df = candidate_df.sort_values(
    ["recommended_role", "total_params", "module_family"],
    ascending=[True, False, True]
).reset_index(drop=True)

candidate_df.to_csv(root / "tables" / "scgpt_lora_candidate_families.tsv", sep="\t", index=False)

# Approximate extra trainable params for LoRA on candidate families
approx_rows = []
for rank in [4, 8, 16]:
    tmp = candidate_df.copy()
    tmp["approx_lora_params_per_module"] = rank * (tmp["mean_in_features"] + tmp["mean_out_features"])
    tmp["approx_lora_params_total_family"] = tmp["approx_lora_params_per_module"] * tmp["n_modules"]
    approx_total = int(tmp["approx_lora_params_total_family"].sum())
    approx_rows.append({"rank": rank, "approx_total_trainable_params": approx_total})
approx_df = pd.DataFrame(approx_rows)
approx_df.to_csv(root / "tables" / "scgpt_lora_param_budget.tsv", sep="\t", index=False)

summary = {
    "primary_target": primary_target,
    "secondary_target": secondary_target,
    "n_linear_modules_total": int(linear_df.shape[0]),
    "n_linear_families_total": int(family_df.shape[0]),
    "n_candidate_families": int(candidate_df.shape[0]),
    "recommended_candidate_roles_found": candidate_priority,
    "note": "PyTorch MultiheadAttention packs qkv into in_proj_weight, so direct q_proj/k_proj/v_proj LoRA targets are not exposed as separate nn.Linear modules here; start with transformer self_attn.out_proj and FFN linear1/linear2.",
}

(root / "meta" / "step17_scgpt_lora_module_audit_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

with open(root / "meta" / "step17_scgpt_lora_module_audit_summary.txt", "w", encoding="utf-8") as fh:
    for k, v in summary.items():
        fh.write(f"{k}\t{v}\n")
