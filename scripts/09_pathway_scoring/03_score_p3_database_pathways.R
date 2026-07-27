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

outdir <- file.path(root, "condition_time_benchmarking", "step11_gse272763_P3_database_pathway_scoring")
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

gene_membership <- read_tsv(gene_membership_tsv, show_col_types = FALSE, progress = FALSE)
manifest_check <- read_tsv(manifest_check_tsv, show_col_types = FALSE, progress = FALSE)
official_symbols <- unique(gene_membership$gene_symbol)
official_symbols <- official_symbols[!is.na(official_symbols) & official_symbols != ""]

counts <- readMM(gzfile(counts_path))
counts <- as(counts, "CsparseMatrix")
if (!inherits(counts, "dgCMatrix")) counts <- as(counts, "dgCMatrix")
if (!is.double(counts@x)) counts@x <- as.numeric(counts@x)

cellmeta_full <- read_tsv(cellmeta_path, show_col_types = FALSE, progress = FALSE) %>%
  mutate(cell_index = row_number())

genes_tbl <- read_tsv(genes_path, col_names = FALSE, show_col_types = FALSE, progress = FALSE) %>%
  filter(if_any(everything(), ~ !is.na(.) & trimws(as.character(.)) != ""))

if (nrow(genes_tbl) == (nrow(counts) + 1L)) {
  genes_tbl <- genes_tbl[-1, , drop = FALSE]
}
if (nrow(genes_tbl) != nrow(counts)) {
  stop("genes.tsv row count (", nrow(genes_tbl), ") does not match matrix row count (", nrow(counts), ").")
}

overlap_df <- tibble(column_index = integer(), n_overlap = integer())
for (j in seq_len(ncol(genes_tbl))) {
  vals <- as.character(genes_tbl[[j]])
  vals <- trimws(vals)
  vals <- vals[!is.na(vals) & vals != ""]
  overlap_df <- bind_rows(
    overlap_df,
    tibble(column_index = j, n_overlap = sum(unique(vals) %in% official_symbols))
  )
}
best_col <- overlap_df %>% arrange(desc(n_overlap), column_index) %>% slice(1) %>% pull(column_index)
best_overlap <- overlap_df %>% filter(column_index == best_col) %>% pull(n_overlap)
if (length(best_col) != 1 || best_overlap == 0) {
  stop("Could not identify a gene-symbol column in genes.tsv.gz.")
}

gene_symbols <- as.character(genes_tbl[[best_col]])
gene_symbols <- trimws(gene_symbols)
gene_symbols <- make.unique(gene_symbols)
rownames(counts) <- gene_symbols

if (ncol(counts) != nrow(cellmeta_full)) {
  stop("Column count of counts matrix does not match cell metadata rows.")
}

# Restrict to GSE272763 P3 samples
cellmeta <- cellmeta_full %>%
  mutate(across(everything(), as.character)) %>%
  filter(dataset_std == "GSE272763")

if (nrow(cellmeta) == 0) stop("No GSE272763 cells found.")

keep_samples <- c(
  "GSE272763__GSM8410352_P3_UT",
  "GSE272763__GSM8410356_P3_MeOH_24h",
  "GSE272763__GSM8410353_P3_HT_24h",
  "GSE272763__GSM8410357_P3_HT_24h_rep2",
  "GSE272763__GSM8410354_P3_HT_48h",
  "GSE272763__GSM8410355_P3_HT_72h"
)

cellmeta <- cellmeta %>%
  filter(sample_unit %in% keep_samples)

if (nrow(cellmeta) == 0) stop("No P3 samples found after restriction.")

infer_group <- function(sample_unit, condition_std) {
  cond <- as.character(condition_std)
  if (!is.na(cond) && !(cond %in% c("", "NA", "nan", "None"))) return(cond)
  if (grepl("_HT_", sample_unit)) return("HT")
  if (grepl("_MeOH_", sample_unit)) return("MeOH")
  if (grepl("_UT$", sample_unit) || grepl("_UT_", sample_unit)) return("UT")
  "NA"
}

infer_time_h <- function(sample_unit) {
  if (grepl("24h", sample_unit)) return(24L)
  if (grepl("48h", sample_unit)) return(48L)
  if (grepl("72h", sample_unit)) return(72L)
  if (grepl("_UT$", sample_unit) || grepl("_UT_", sample_unit)) return(0L)
  NA_integer_
}

condition_std_vec <- if ("condition_std" %in% colnames(cellmeta)) cellmeta$condition_std else rep(NA_character_, nrow(cellmeta))

cellmeta <- cellmeta %>%
  mutate(
    group_clean = mapply(infer_group, sample_unit, condition_std_vec),
    time_h = vapply(sample_unit, infer_time_h, integer(1))
  )

counts_sub <- counts[, as.integer(cellmeta$cell_index), drop = FALSE]

sample_meta <- cellmeta %>%
  group_by(sample_unit, group_clean, time_h) %>%
  summarise(n_cells = n(), .groups = "drop") %>%
  arrange(time_h, sample_unit)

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

gene_sets <- gene_membership %>%
  distinct(concept_label, gene_symbol) %>%
  group_by(concept_label) %>%
  summarise(genes = list(unique(gene_symbol)), .groups = "drop")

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
  list(score = score, n_present = length(keep), genes_present = keep)
}

score_tbl <- sample_meta
coverage_rows <- list()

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
}

coverage_tbl <- bind_rows(coverage_rows) %>%
  left_join(
    manifest_check %>% select(concept_label, gs_name, source_collection, n_genes_found),
    by = "concept_label"
  ) %>%
  arrange(desc(n_genes_present_in_matrix), concept_label)

# UT-relative shift analysis
pathway_cols <- gene_sets$concept_label
ut_row <- score_tbl %>% filter(sample_unit == "GSE272763__GSM8410352_P3_UT")
if (nrow(ut_row) != 1) stop("Expected exactly one UT sample row.")

ut_vals <- ut_row %>% select(all_of(pathway_cols))

shift_tbl <- score_tbl %>%
  mutate(sample_label = case_when(
    grepl("P3_UT", sample_unit) ~ "P3_UT",
    grepl("P3_MeOH_24h", sample_unit) ~ "P3_MeOH_24h",
    grepl("P3_HT_24h_rep2", sample_unit) ~ "P3_HT_24h_rep2",
    grepl("P3_HT_24h", sample_unit) ~ "P3_HT_24h",
    grepl("P3_HT_48h", sample_unit) ~ "P3_HT_48h",
    grepl("P3_HT_72h", sample_unit) ~ "P3_HT_72h",
    TRUE ~ sample_unit
  ))

for (nm in pathway_cols) {
  shift_tbl[[paste0(nm, "_delta_from_UT")]] <- shift_tbl[[nm]] - ut_vals[[nm]][1]
}

# Long tables for plotting
long_scores <- shift_tbl %>%
  select(sample_label, group_clean, time_h, all_of(pathway_cols)) %>%
  pivot_longer(
    cols = all_of(pathway_cols),
    names_to = "concept_label",
    values_to = "score"
  )

long_delta <- shift_tbl %>%
  select(sample_label, group_clean, time_h, ends_with("_delta_from_UT")) %>%
  pivot_longer(
    cols = ends_with("_delta_from_UT"),
    names_to = "concept_label",
    values_to = "delta_from_UT"
  ) %>%
  mutate(concept_label = sub("_delta_from_UT$", "", concept_label))

# Write tables
write_tsv(score_tbl, file.path(outdir, "step11_gse272763_P3_database_pathway_scores.tsv"))
write_tsv(coverage_tbl, file.path(outdir, "step11_gse272763_P3_database_pathway_coverage.tsv"))
write_tsv(overlap_df, file.path(outdir, "step11_genes_tsv_column_overlap.tsv"))
write_tsv(long_delta, file.path(outdir, "step11_gse272763_P3_database_pathway_delta_from_UT.tsv"))

# Plot A: Heatmap-style tile plot of delta from UT
heat_df <- long_delta %>%
  mutate(
    sample_label = factor(sample_label, levels = c("P3_UT","P3_MeOH_24h","P3_HT_24h","P3_HT_24h_rep2","P3_HT_48h","P3_HT_72h")),
    concept_label = factor(concept_label, levels = unique(concept_label))
  )

p1 <- ggplot(heat_df, aes(x = sample_label, y = concept_label, fill = delta_from_UT)) +
  geom_tile() +
  labs(
    title = "Step 11A. Database-derived pathway shifts relative to UT in P3 treatment series",
    x = "P3 sample",
    y = "Pathway concept",
    fill = "Δ from UT"
  ) +
  theme_bw(base_size = 10) +
  theme(axis.text.x = element_text(angle = 35, hjust = 1))

ggsave(file.path(outdir, "step11A_gse272763_P3_database_pathway_delta_heatmap.png"),
       plot = p1, width = 10, height = 7, dpi = 300)
ggsave(file.path(outdir, "step11A_gse272763_P3_database_pathway_delta_heatmap.pdf"),
       plot = p1, width = 10, height = 7)

# Plot B: Trajectories across time
p2 <- ggplot(long_scores, aes(x = time_h, y = score, color = sample_label, group = sample_label)) +
  geom_line(linewidth = 0.7) +
  geom_point(size = 2) +
  facet_wrap(~ concept_label, scales = "free_y") +
  labs(
    title = "Step 11B. Database-derived pathway scores across the P3 treatment series",
    x = "Hours",
    y = "Sample-level pathway score"
  ) +
  theme_bw(base_size = 10)

ggsave(file.path(outdir, "step11B_gse272763_P3_database_pathway_trajectories.png"),
       plot = p2, width = 13, height = 10, dpi = 300)
ggsave(file.path(outdir, "step11B_gse272763_P3_database_pathway_trajectories.pdf"),
       plot = p2, width = 13, height = 10)

cat("DONE\n")
cat("GENE_SYMBOL_COLUMN\t", best_col, "\n", sep = "")
cat("GENE_SYMBOL_OVERLAP\t", best_overlap, "\n", sep = "")
cat("SCORES\t", file.path(outdir, "step11_gse272763_P3_database_pathway_scores.tsv"), "\n", sep = "")
cat("COVERAGE\t", file.path(outdir, "step11_gse272763_P3_database_pathway_coverage.tsv"), "\n", sep = "")
cat("DELTA_TABLE\t", file.path(outdir, "step11_gse272763_P3_database_pathway_delta_from_UT.tsv"), "\n", sep = "")
cat("PLOT_A\t", file.path(outdir, "step11A_gse272763_P3_database_pathway_delta_heatmap.png"), "\n", sep = "")
cat("PLOT_B\t", file.path(outdir, "step11B_gse272763_P3_database_pathway_trajectories.png"), "\n", sep = "")

cat("\n=== PATHWAY COVERAGE ===\n")
print(coverage_tbl, n = Inf)

cat("\n=== SCORE TABLE PREVIEW ===\n")
print(score_tbl, n = Inf)
