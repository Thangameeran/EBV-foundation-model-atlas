required_pkgs <- c("Matrix", "dplyr", "readr", "tibble", "tidyr", "ggplot2", "stringr")
to_install <- required_pkgs[!vapply(required_pkgs, requireNamespace, logical(1), quietly = TRUE)]
if (length(to_install) > 0) {
  install.packages(to_install, repos = "https://cloud.r-project.org")
}

suppressPackageStartupMessages({
  library(Matrix)
  library(dplyr)
  library(readr)
  library(tibble)
  library(tidyr)
  library(ggplot2)
  library(stringr)
})

root <- "/media/user/新增磁碟區/EBV_virtualcell"

step1_dirs <- sort(list.files(file.path(root, "foundation_model_v2"),
                              pattern = "^step1_scgpt_data_prep_",
                              full.names = TRUE))
if (length(step1_dirs) == 0) stop("No step1_scgpt_data_prep directory found.")
step1_dir <- tail(step1_dirs, 1)

outdir <- file.path(root, "condition_time_benchmarking", "step10_gse189141_database_pathway_scoring")
dir.create(outdir, recursive = TRUE, showWarnings = FALSE)

counts_path <- file.path(step1_dir, "raw", "counts.mtx.gz")
genes_path <- file.path(step1_dir, "raw", "genes.tsv.gz")
cellmeta_path <- file.path(step1_dir, "meta", "cell_metadata.tsv.gz")

gene_membership_tsv <- file.path(root, "condition_time_benchmarking", "step9_database_gene_sets",
                                 "step9_database_gene_membership.tsv")
manifest_check_tsv <- file.path(root, "condition_time_benchmarking", "step9_database_gene_sets",
                                "step9_pathway_manifest_check.tsv")

for (f in c(counts_path, genes_path, cellmeta_path, gene_membership_tsv, manifest_check_tsv)) {
  if (!file.exists(f)) stop("Missing file: ", f)
}

# -----------------------------
# 1) Read official database gene sets first
# -----------------------------
gene_membership <- read_tsv(gene_membership_tsv, show_col_types = FALSE, progress = FALSE)
manifest_check <- read_tsv(manifest_check_tsv, show_col_types = FALSE, progress = FALSE)

official_symbols <- unique(gene_membership$gene_symbol)
official_symbols <- official_symbols[!is.na(official_symbols) & official_symbols != ""]

# -----------------------------
# 2) Read matrix + metadata
# -----------------------------
counts <- readMM(gzfile(counts_path))
counts <- as(counts, "CsparseMatrix")
if (!inherits(counts, "dgCMatrix")) {
  counts <- as(counts, "dgCMatrix")
}
if (!is.double(counts@x)) counts@x <- as.numeric(counts@x)

cellmeta_full <- read_tsv(cellmeta_path, show_col_types = FALSE, progress = FALSE) %>%
  mutate(cell_index = row_number())

if (ncol(counts) != nrow(cellmeta_full)) {
  stop("Column count of counts matrix (", ncol(counts), ") does not match cell metadata rows (", nrow(cellmeta_full), ").")
}

required_cols <- c("sample_unit", "dataset_std")
missing_cols <- setdiff(required_cols, colnames(cellmeta_full))
if (length(missing_cols) > 0) {
  stop("Missing required cell metadata columns: ", paste(missing_cols, collapse = ", "))
}

# -----------------------------
# 3) Read genes.tsv.gz and auto-detect the gene-symbol column
# -----------------------------
genes_tbl <- read_tsv(genes_path, col_names = FALSE, show_col_types = FALSE, progress = FALSE)

# remove fully empty rows
genes_tbl <- genes_tbl %>%
  filter(if_any(everything(), ~ !is.na(.) & trimws(as.character(.)) != ""))

# sometimes one extra header/line sneaks in; trim to matrix row count if off by one
if (nrow(genes_tbl) == (nrow(counts) + 1L)) {
  genes_tbl <- genes_tbl[-1, , drop = FALSE]
}

if (nrow(genes_tbl) != nrow(counts)) {
  stop("genes.tsv row count (", nrow(genes_tbl), ") does not match matrix row count (", nrow(counts), ").")
}

overlap_df <- tibble(
  column_index = integer(),
  n_overlap = integer()
)

for (j in seq_len(ncol(genes_tbl))) {
  vals <- as.character(genes_tbl[[j]])
  vals <- trimws(vals)
  vals <- vals[!is.na(vals) & vals != ""]
  n_overlap <- sum(unique(vals) %in% official_symbols)
  overlap_df <- bind_rows(overlap_df, tibble(column_index = j, n_overlap = n_overlap))
}

best_col <- overlap_df %>%
  arrange(desc(n_overlap), column_index) %>%
  slice(1) %>%
  pull(column_index)

best_overlap <- overlap_df %>%
  filter(column_index == best_col) %>%
  pull(n_overlap)

if (length(best_col) != 1 || best_overlap == 0) {
  stop("Could not identify a gene-symbol column in genes.tsv.gz with overlap to official database gene sets.")
}

gene_symbols <- as.character(genes_tbl[[best_col]])
gene_symbols <- trimws(gene_symbols)
gene_symbols <- make.unique(gene_symbols)

if (length(gene_symbols) != nrow(counts)) {
  stop("Selected gene-symbol vector length (", length(gene_symbols), ") does not match matrix row count (", nrow(counts), ").")
}

rownames(counts) <- gene_symbols

# -----------------------------
# 4) Restrict to GSE189141
# -----------------------------
get_dpi <- function(sample_unit, time_std) {
  if (!is.na(time_std) && !(time_std %in% c("", "NA", "nan", "None"))) {
    suppressWarnings(v <- as.numeric(time_std))
    if (!is.na(v)) return(as.integer(v))
  }
  m <- stringr::str_match(sample_unit, "_(\\d+)$")
  if (!is.na(m[1,2])) return(as.integer(m[1,2]))
  NA_integer_
}

get_donor <- function(sample_unit) {
  m <- stringr::str_match(sample_unit, "(TX\\d+)")
  if (!is.na(m[1,2])) return(m[1,2])
  "NA"
}

time_std_vec <- if ("time_std" %in% colnames(cellmeta_full)) cellmeta_full$time_std else rep(NA_character_, nrow(cellmeta_full))

cellmeta <- cellmeta_full %>%
  mutate(across(everything(), as.character)) %>%
  mutate(
    dpi = mapply(get_dpi, sample_unit, time_std_vec),
    donor = vapply(sample_unit, get_donor, character(1))
  ) %>%
  filter(dataset_std == "GSE189141", !is.na(dpi), donor %in% c("TX1241", "TX1242"))

if (nrow(cellmeta) == 0) stop("No usable GSE189141 cells found.")

counts_sub <- counts[, as.integer(cellmeta$cell_index), drop = FALSE]

# -----------------------------
# 5) Build sample-level mean log1p expression
# -----------------------------
sample_meta <- cellmeta %>%
  group_by(sample_unit, donor, dpi) %>%
  summarise(n_cells = n(), .groups = "drop") %>%
  arrange(donor, dpi, sample_unit)

sample_expr_list <- vector("list", nrow(sample_meta))
names(sample_expr_list) <- sample_meta$sample_unit

for (i in seq_len(nrow(sample_meta))) {
  s <- sample_meta$sample_unit[i]
  idx <- which(cellmeta$sample_unit == s)
  mat <- counts_sub[, idx, drop = FALSE]
  mat@x <- log1p(mat@x)
  sample_expr_list[[s]] <- Matrix::rowMeans(mat)
}

sample_expr_mat <- do.call(cbind, sample_expr_list)
colnames(sample_expr_mat) <- sample_meta$sample_unit
rownames(sample_expr_mat) <- rownames(counts_sub)

# -----------------------------
# 6) Build gene sets by concept_label
# -----------------------------
gene_sets <- gene_membership %>%
  distinct(concept_label, gene_symbol) %>%
  group_by(concept_label) %>%
  summarise(genes = list(unique(gene_symbol)), .groups = "drop")

# -----------------------------
# 7) Score pathways
# -----------------------------
score_one_set <- function(gene_vec, expr_mat) {
  keep <- intersect(gene_vec, rownames(expr_mat))
  if (length(keep) == 0) {
    return(list(score = rep(NA_real_, ncol(expr_mat)), n_present = 0L, genes_present = character(0)))
  }

  sub <- as.matrix(expr_mat[keep, , drop = FALSE])

  row_means <- rowMeans(sub, na.rm = TRUE)
  row_sds <- apply(sub, 1, sd, na.rm = TRUE)
  row_sds[row_sds == 0 | is.na(row_sds)] <- NA_real_

  z <- sweep(sub, 1, row_means, "-")
  z <- sweep(z, 1, row_sds, "/")

  score <- colMeans(z, na.rm = TRUE)

  list(
    score = score,
    n_present = length(keep),
    genes_present = keep
  )
}

score_tbl <- sample_meta
coverage_rows <- list()
corr_rows <- list()

for (i in seq_len(nrow(gene_sets))) {
  concept <- gene_sets$concept_label[i]
  genes <- gene_sets$genes[[i]]

  res <- score_one_set(genes, sample_expr_mat)
  score_tbl[[concept]] <- as.numeric(res$score)

  coverage_rows[[i]] <- tibble(
    concept_label = concept,
    n_genes_present_in_matrix = res$n_present,
    genes_present_in_matrix = paste(res$genes_present, collapse = ",")
  )

  if (res$n_present >= 5) {
    ct <- suppressWarnings(cor.test(score_tbl$dpi, score_tbl[[concept]], method = "spearman", exact = FALSE))
    corr_rows[[i]] <- tibble(
      concept_label = concept,
      n_genes_present_in_matrix = res$n_present,
      spearman_vs_dpi = unname(ct$estimate),
      pvalue_vs_dpi = ct$p.value
    )
  } else {
    corr_rows[[i]] <- tibble(
      concept_label = concept,
      n_genes_present_in_matrix = res$n_present,
      spearman_vs_dpi = NA_real_,
      pvalue_vs_dpi = NA_real_
    )
  }
}

coverage_tbl <- bind_rows(coverage_rows) %>%
  left_join(
    manifest_check %>% select(concept_label, gs_name, source_collection, n_genes_found),
    by = "concept_label"
  ) %>%
  arrange(desc(n_genes_present_in_matrix), concept_label)

corr_tbl <- bind_rows(corr_rows) %>%
  left_join(
    manifest_check %>% select(concept_label, gs_name, source_collection),
    by = "concept_label"
  ) %>%
  arrange(desc(spearman_vs_dpi), concept_label)

# -----------------------------
# 8) Write tables
# -----------------------------
write_tsv(score_tbl, file.path(outdir, "step10_gse189141_database_pathway_scores.tsv"))
write_tsv(coverage_tbl, file.path(outdir, "step10_gse189141_database_pathway_coverage.tsv"))
write_tsv(corr_tbl, file.path(outdir, "step10_gse189141_database_pathway_correlations.tsv"))
write_tsv(overlap_df, file.path(outdir, "step10_genes_tsv_column_overlap.tsv"))

# -----------------------------
# 9) Plot A: correlation barplot
# -----------------------------
corr_plot_df <- corr_tbl %>%
  mutate(concept_label = factor(concept_label, levels = rev(concept_label)))

p1 <- ggplot(corr_plot_df, aes(x = spearman_vs_dpi, y = concept_label)) +
  geom_vline(xintercept = 0, linetype = "dashed", linewidth = 0.4) +
  geom_col() +
  labs(
    title = "Step 10A. Database-derived pathway alignment with dpi in GSE189141",
    x = "Spearman correlation with dpi",
    y = "Pathway concept"
  ) +
  theme_bw(base_size = 11)

ggsave(file.path(outdir, "step10A_gse189141_database_pathway_correlations.png"),
       plot = p1, width = 9, height = 6, dpi = 300)
ggsave(file.path(outdir, "step10A_gse189141_database_pathway_correlations.pdf"),
       plot = p1, width = 9, height = 6)

# -----------------------------
# 10) Plot B: donor/time trajectories
# -----------------------------
long_scores <- score_tbl %>%
  select(sample_unit, donor, dpi, n_cells, all_of(gene_sets$concept_label)) %>%
  pivot_longer(
    cols = all_of(gene_sets$concept_label),
    names_to = "concept_label",
    values_to = "score"
  ) %>%
  left_join(
    corr_tbl %>% select(concept_label, spearman_vs_dpi, n_genes_present_in_matrix),
    by = "concept_label"
  ) %>%
  mutate(
    facet_label = paste0(
      concept_label,
      "\n",
      "rho=", sprintf("%.2f", spearman_vs_dpi),
      ", genes=", n_genes_present_in_matrix
    )
  )

p2 <- ggplot(long_scores, aes(x = dpi, y = score, color = donor, group = donor)) +
  geom_line(linewidth = 0.7) +
  geom_point(size = 2) +
  geom_text(aes(label = paste0(donor, "_", dpi)), size = 2.5, nudge_x = 0.08, show.legend = FALSE) +
  facet_wrap(~ facet_label, scales = "free_y") +
  labs(
    title = "Step 10B. Database-derived pathway trajectories across dpi in GSE189141",
    x = "dpi",
    y = "Sample-level pathway score"
  ) +
  theme_bw(base_size = 10)

ggsave(file.path(outdir, "step10B_gse189141_database_pathway_trajectories.png"),
       plot = p2, width = 13, height = 10, dpi = 300)
ggsave(file.path(outdir, "step10B_gse189141_database_pathway_trajectories.pdf"),
       plot = p2, width = 13, height = 10)

# -----------------------------
# 11) Print summary
# -----------------------------
cat("DONE\n")
cat("GENE_SYMBOL_COLUMN\t", best_col, "\n", sep = "")
cat("GENE_SYMBOL_OVERLAP\t", best_overlap, "\n", sep = "")
cat("SCORES\t", file.path(outdir, "step10_gse189141_database_pathway_scores.tsv"), "\n", sep = "")
cat("COVERAGE\t", file.path(outdir, "step10_gse189141_database_pathway_coverage.tsv"), "\n", sep = "")
cat("CORRELATIONS\t", file.path(outdir, "step10_gse189141_database_pathway_correlations.tsv"), "\n", sep = "")
cat("PLOT_A\t", file.path(outdir, "step10A_gse189141_database_pathway_correlations.png"), "\n", sep = "")
cat("PLOT_B\t", file.path(outdir, "step10B_gse189141_database_pathway_trajectories.png"), "\n", sep = "")

cat("\n=== GENE COLUMN OVERLAP ===\n")
print(overlap_df, n = Inf)

cat("\n=== PATHWAY COVERAGE ===\n")
print(coverage_tbl, n = Inf)

cat("\n=== PATHWAY CORRELATIONS ===\n")
print(corr_tbl, n = Inf)
