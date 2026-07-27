import json
import pathlib
import sys

import anndata as ad

h5ad_path = pathlib.Path(sys.argv[1]).resolve()
ckpt_root = pathlib.Path(sys.argv[2]).resolve()
outdir = pathlib.Path(sys.argv[3]).resolve()

outdir.mkdir(parents=True, exist_ok=True)

if not h5ad_path.exists():
    raise FileNotFoundError(f"Missing h5ad: {h5ad_path}")
if not ckpt_root.exists():
    raise FileNotFoundError(f"Missing checkpoint root: {ckpt_root}")

adata = ad.read_h5ad(h5ad_path, backed="r")
genes = [str(x) for x in adata.var_names.tolist()]

vocab_candidates = sorted(
    list(ckpt_root.rglob("vocab.json")) +
    list(ckpt_root.rglob("*vocab*.json"))
)
if not vocab_candidates:
    raise FileNotFoundError("No vocab json found under checkpoint root")

vocab_path = vocab_candidates[0]
with open(vocab_path, "r", encoding="utf-8") as fh:
    vocab_obj = json.load(fh)

if isinstance(vocab_obj, dict):
    vocab_tokens = list(vocab_obj.keys())
elif isinstance(vocab_obj, list):
    vocab_tokens = [str(x) for x in vocab_obj]
else:
    raise ValueError(f"Unsupported vocab format in {vocab_path}")

vocab_tokens = [str(x) for x in vocab_tokens]
vocab_set = set(vocab_tokens)

genes_exact = genes
genes_upper = [g.upper() for g in genes]
vocab_upper = {v.upper() for v in vocab_tokens}

matched_exact = [g for g in genes_exact if g in vocab_set]
missing_exact = [g for g in genes_exact if g not in vocab_set]
matched_upper = [g for g in genes_exact if g.upper() in vocab_upper]

special_tokens = [v for v in vocab_tokens if v.startswith("<") or v.startswith("[")]

model_candidates = sorted(
    [str(p) for p in ckpt_root.rglob("*.pt")] +
    [str(p) for p in ckpt_root.rglob("*.ckpt")] +
    [str(p) for p in ckpt_root.rglob("*.bin")]
)

summary = {
    "h5ad": str(h5ad_path),
    "checkpoint_root": str(ckpt_root),
    "vocab_path": str(vocab_path),
    "n_h5ad_genes": len(genes_exact),
    "n_vocab_tokens": len(vocab_tokens),
    "n_special_tokens": len(special_tokens),
    "n_exact_overlap": len(matched_exact),
    "pct_exact_overlap": round(100.0 * len(matched_exact) / max(1, len(genes_exact)), 4),
    "n_casefold_overlap": len(matched_upper),
    "pct_casefold_overlap": round(100.0 * len(matched_upper) / max(1, len(genes_exact)), 4),
    "n_missing_exact": len(missing_exact),
    "n_model_files_found": len(model_candidates),
}

(outdir / "scgpt_checkpoint_audit_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8",
)

(outdir / "scgpt_vocab_path.txt").write_text(str(vocab_path) + "\n", encoding="utf-8")

(outdir / "matched_genes_exact.txt").write_text(
    "\n".join(matched_exact) + ("\n" if matched_exact else ""),
    encoding="utf-8",
)
(outdir / "missing_genes_exact.txt").write_text(
    "\n".join(missing_exact) + ("\n" if missing_exact else ""),
    encoding="utf-8",
)
(outdir / "matched_genes_casefold.txt").write_text(
    "\n".join(matched_upper) + ("\n" if matched_upper else ""),
    encoding="utf-8",
)
(outdir / "model_files_found.txt").write_text(
    "\n".join(model_candidates) + ("\n" if model_candidates else ""),
    encoding="utf-8",
)

with open(outdir / "scgpt_checkpoint_audit_summary.txt", "w", encoding="utf-8") as fh:
    for k, v in summary.items():
        fh.write(f"{k}\t{v}\n")
