required_pkgs <- c("dplyr", "readr", "tidyr", "stringr", "ggplot2", "forcats")
to_install <- required_pkgs[!vapply(required_pkgs, requireNamespace, logical(1), quietly = TRUE)]
if (length(to_install) > 0) {
  install.packages(to_install, repos = "https://cloud.r-project.org")
}

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(tidyr)
  library(stringr)
  library(ggplot2)
  library(forcats)
})

root <- "/media/user/新增磁碟區/EBV_virtualcell"
base_dir <- file.path(root, "condition_time_benchmarking")
outdir <- file.path(base_dir, "redesigned_all_figures")
dir.create(outdir, recursive = TRUE, showWarnings = FALSE)

theme_set(
  theme_bw(base_size = 14) +
    theme(
      plot.title = element_text(face = "bold", hjust = 0.5),
      plot.subtitle = element_text(hjust = 0.5),
      panel.grid.minor = element_blank(),
      strip.background = element_rect(fill = "grey95", colour = "grey70"),
      strip.text = element_text(face = "bold", size = 9),
      legend.title = element_text(face = "bold"),
      axis.title = element_text(face = "bold"),
      plot.margin = margin(10, 14, 10, 14)
    )
)

save_plot <- function(p, stem, width = 10, height = 7) {
  ggsave(file.path(outdir, paste0(stem, ".png")), p, width = width, height = height, dpi = 300, bg = "white")
  ggsave(file.path(outdir, paste0(stem, ".pdf")), p, width = width, height = height, bg = "white")
}

wrap_label <- function(x, width = 26) {
  stringr::str_wrap(gsub("_", " ", x), width = width)
}

# =============================
# STEP 8 REDESIGN
# =============================
step8_dir <- file.path(base_dir, "step8_gse189141_pathway_alignment")
s8scores <- read_tsv(file.path(step8_dir, "step8_gse189141_program_scores.tsv"), show_col_types = FALSE)
s8corr   <- read_tsv(file.path(step8_dir, "step8_gse189141_program_correlations.tsv"), show_col_types = FALSE)

id_cols_8 <- c("sample_unit", "donor", "dpi", "n_cells")
program_cols_8 <- setdiff(colnames(s8scores), id_cols_8)

s8long <- s8scores %>%
  pivot_longer(
    cols = all_of(program_cols_8),
    names_to = "program",
    values_to = "score"
  ) %>%
  left_join(
    s8corr %>%
      select(program, spearman_vs_dpi, n_genes_used),
    by = "program"
  ) %>%
  mutate(
    facet_label = paste0(program, "\n", "rho=", sprintf("%.2f", spearman_vs_dpi), ", genes=", n_genes_used)
  )

p8 <- ggplot(s8long, aes(x = dpi, y = score, colour = donor, group = donor)) +
  geom_line(linewidth = 1) +
  geom_point(size = 2.8) +
  facet_wrap(~ facet_label, scales = "free_y", ncol = 2) +
  labs(
    title = "Step 8. GSE189141 pathway-response alignment in frozen scGPT framework",
    subtitle = "Redesigned to remove label overlap",
    x = "dpi",
    y = "Program score",
    colour = "Donor"
  ) +
  theme(legend.position = "bottom")

save_plot(p8, "step8_redesigned", width = 12, height = 16)

# =============================
# STEP 10B REDESIGN
# =============================
step10_dir <- file.path(base_dir, "step10_gse189141_database_pathway_scoring")
s10scores <- read_tsv(file.path(step10_dir, "step10_gse189141_database_pathway_scores.tsv"), show_col_types = FALSE)
s10corr   <- read_tsv(file.path(step10_dir, "step10_gse189141_database_pathway_correlations.tsv"), show_col_types = FALSE)

id_cols_10 <- c("sample_unit", "donor", "dpi", "n_cells")
concept_cols_10 <- setdiff(colnames(s10scores), id_cols_10)

s10long <- s10scores %>%
  pivot_longer(
    cols = all_of(concept_cols_10),
    names_to = "concept_label",
    values_to = "score"
  ) %>%
  left_join(
    s10corr %>%
      select(concept_label, spearman_vs_dpi, n_genes_present_in_matrix),
    by = "concept_label"
  ) %>%
  mutate(
    facet_label = paste0(
      concept_label, "\n",
      "rho=", sprintf("%.2f", spearman_vs_dpi),
      ", genes=", n_genes_present_in_matrix
    )
  )

p10b <- ggplot(s10long, aes(x = dpi, y = score, colour = donor, group = donor)) +
  geom_line(linewidth = 0.9) +
  geom_point(size = 2.4) +
  facet_wrap(~ facet_label, scales = "free_y", ncol = 4) +
  labs(
    title = "Step 10B. Database-derived pathway trajectories across dpi in GSE189141",
    subtitle = "Redesigned to remove label overlap",
    x = "dpi",
    y = "Sample-level pathway score",
    colour = "Donor"
  ) +
  theme(
    legend.position = "right",
    strip.text = element_text(size = 9)
  )

save_plot(p10b, "step10B_redesigned", width = 16, height = 13)

cat("DONE\n")
cat("Saved:\n")
cat(file.path(outdir, "step8_redesigned.png"), "\n")
cat(file.path(outdir, "step10B_redesigned.png"), "\n")
