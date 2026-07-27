required_pkgs <- c("dplyr", "readr", "tibble", "tidyr", "ggplot2", "stringr")
to_install <- required_pkgs[!vapply(required_pkgs, requireNamespace, logical(1), quietly = TRUE)]
if (length(to_install) > 0) {
  install.packages(to_install, repos = "https://cloud.r-project.org")
}

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(tibble)
  library(tidyr)
  library(ggplot2)
  library(stringr)
})

root <- "/media/user/新增磁碟區/EBV_virtualcell"
step11_dir <- file.path(root, "condition_time_benchmarking", "step11_gse272763_P3_database_pathway_scoring")
outdir <- file.path(root, "condition_time_benchmarking", "step12_gse272763_P3_pathway_priority_summary")
dir.create(outdir, recursive = TRUE, showWarnings = FALSE)

delta_tsv <- file.path(step11_dir, "step11_gse272763_P3_database_pathway_delta_from_UT.tsv")
coverage_tsv <- file.path(step11_dir, "step11_gse272763_P3_database_pathway_coverage.tsv")

if (!file.exists(delta_tsv)) stop("Missing delta table: ", delta_tsv)
if (!file.exists(coverage_tsv)) stop("Missing coverage table: ", coverage_tsv)

delta_df <- read_tsv(delta_tsv, show_col_types = FALSE)
coverage_df <- read_tsv(coverage_tsv, show_col_types = FALSE)

# Clean sample ordering
delta_df <- delta_df %>%
  mutate(
    sample_label = factor(
      sample_label,
      levels = c("P3_UT", "P3_MeOH_24h", "P3_HT_24h", "P3_HT_24h_rep2", "P3_HT_48h", "P3_HT_72h")
    )
  ) %>%
  arrange(concept_label, sample_label)

# Summaries per pathway
summary_df <- delta_df %>%
  group_by(concept_label) %>%
  summarise(
    meoh_delta = delta_from_UT[sample_label == "P3_MeOH_24h"][1],
    ht24_a_delta = delta_from_UT[sample_label == "P3_HT_24h"][1],
    ht24_b_delta = delta_from_UT[sample_label == "P3_HT_24h_rep2"][1],
    ht24_mean_delta = mean(c(ht24_a_delta, ht24_b_delta), na.rm = TRUE),
    ht48_delta = delta_from_UT[sample_label == "P3_HT_48h"][1],
    ht72_delta = delta_from_UT[sample_label == "P3_HT_72h"][1],
    mean_ht_delta = mean(c(ht24_a_delta, ht24_b_delta, ht48_delta, ht72_delta), na.rm = TRUE),
    mean_abs_ht_delta = mean(abs(c(ht24_a_delta, ht24_b_delta, ht48_delta, ht72_delta)), na.rm = TRUE),
    meoh_abs_delta = abs(meoh_delta),
    ht24_rep_discordance = abs(ht24_a_delta - ht24_b_delta),
    meoh_smaller_than_mean_ht = abs(meoh_delta) < mean(abs(c(ht24_a_delta, ht24_b_delta, ht48_delta, ht72_delta)), na.rm = TRUE),
    .groups = "drop"
  ) %>%
  left_join(
    coverage_df %>% select(concept_label, n_genes_present_in_matrix, gs_name, source_collection),
    by = "concept_label"
  ) %>%
  arrange(desc(mean_abs_ht_delta), ht24_rep_discordance)

write_tsv(summary_df, file.path(outdir, "step12_gse272763_P3_pathway_priority_summary.tsv"))

# Make a compact ranking figure
plot_df <- summary_df %>%
  mutate(concept_label = factor(concept_label, levels = rev(concept_label)))

p1 <- ggplot(plot_df, aes(x = mean_abs_ht_delta, y = concept_label, fill = meoh_smaller_than_mean_ht)) +
  geom_col() +
  labs(
    title = "Step 12A. P3 pathway ranking by mean absolute HT shift from UT",
    x = "Mean absolute HT shift from UT",
    y = "Pathway concept",
    fill = "MeOH smaller\nthan mean HT"
  ) +
  theme_bw(base_size = 11)

ggsave(
  filename = file.path(outdir, "step12A_gse272763_P3_pathway_priority_ranking.png"),
  plot = p1, width = 9, height = 6, dpi = 300
)
ggsave(
  filename = file.path(outdir, "step12A_gse272763_P3_pathway_priority_ranking.pdf"),
  plot = p1, width = 9, height = 6
)

# Replicate discordance plot
p2 <- ggplot(plot_df, aes(x = ht24_rep_discordance, y = concept_label)) +
  geom_col() +
  labs(
    title = "Step 12B. HT24 replicate discordance by pathway",
    x = "Absolute difference between HT24 replicates",
    y = "Pathway concept"
  ) +
  theme_bw(base_size = 11)

ggsave(
  filename = file.path(outdir, "step12B_gse272763_P3_HT24_replicate_discordance.png"),
  plot = p2, width = 9, height = 6, dpi = 300
)
ggsave(
  filename = file.path(outdir, "step12B_gse272763_P3_HT24_replicate_discordance.pdf"),
  plot = p2, width = 9, height = 6
)

cat("DONE\n")
cat("SUMMARY\t", file.path(outdir, "step12_gse272763_P3_pathway_priority_summary.tsv"), "\n", sep = "")
cat("PLOT_A\t", file.path(outdir, "step12A_gse272763_P3_pathway_priority_ranking.png"), "\n", sep = "")
cat("PLOT_B\t", file.path(outdir, "step12B_gse272763_P3_HT24_replicate_discordance.png"), "\n", sep = "")
cat("\n=== PATHWAY PRIORITY SUMMARY ===\n")
print(summary_df, n = Inf)
