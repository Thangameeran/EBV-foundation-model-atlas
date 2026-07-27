required_pkgs <- c("dplyr", "readr", "tibble", "ggplot2")
to_install <- required_pkgs[!vapply(required_pkgs, requireNamespace, logical(1), quietly = TRUE)]
if (length(to_install) > 0) {
  install.packages(to_install, repos = "https://cloud.r-project.org")
}

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(tibble)
  library(ggplot2)
})

root <- "/media/user/新增磁碟區/EBV_virtualcell"
step12_dir <- file.path(root, "condition_time_benchmarking", "step12_gse272763_P3_pathway_priority_summary")
outdir <- file.path(root, "condition_time_benchmarking", "step13_gse272763_P3_late_response_ranking")
dir.create(outdir, recursive = TRUE, showWarnings = FALSE)

summary_tsv <- file.path(step12_dir, "step12_gse272763_P3_pathway_priority_summary.tsv")
if (!file.exists(summary_tsv)) stop("Missing summary table: ", summary_tsv)

df <- read_tsv(summary_tsv, show_col_types = FALSE)

late_df <- df %>%
  mutate(
    late_mean_delta = rowMeans(cbind(ht48_delta, ht72_delta), na.rm = TRUE),
    late_mean_abs_delta = rowMeans(abs(cbind(ht48_delta, ht72_delta)), na.rm = TRUE),
    late_same_direction = sign(ht48_delta) == sign(ht72_delta),
    meoh_smaller_than_late = abs(meoh_delta) < late_mean_abs_delta,
    late_direction = case_when(
      late_mean_delta > 0 ~ "positive",
      late_mean_delta < 0 ~ "negative",
      TRUE ~ "zero"
    ),
    robust_late_score = late_mean_abs_delta - 0.5 * ht24_rep_discordance
  ) %>%
  arrange(desc(robust_late_score), desc(late_mean_abs_delta), ht24_rep_discordance)

write_tsv(late_df, file.path(outdir, "step13_gse272763_P3_late_response_ranking.tsv"))

# Plot A: robust late-response ranking
plot_df <- late_df %>%
  mutate(concept_label = factor(concept_label, levels = rev(concept_label)))

p1 <- ggplot(plot_df, aes(x = robust_late_score, y = concept_label, fill = meoh_smaller_than_late)) +
  geom_col() +
  labs(
    title = "Step 13A. Robust late-response ranking in the P3 treatment series",
    x = "Robust late-response score",
    y = "Pathway concept",
    fill = "MeOH smaller\nthan late HT"
  ) +
  theme_bw(base_size = 11)

ggsave(
  filename = file.path(outdir, "step13A_gse272763_P3_robust_late_response_ranking.png"),
  plot = p1, width = 9, height = 6, dpi = 300
)
ggsave(
  filename = file.path(outdir, "step13A_gse272763_P3_robust_late_response_ranking.pdf"),
  plot = p1, width = 9, height = 6
)

# Plot B: HT48 vs HT72 consistency
p2 <- ggplot(plot_df, aes(x = ht48_delta, y = ht72_delta, label = concept_label, color = meoh_smaller_than_late)) +
  geom_hline(yintercept = 0, linetype = "dashed", linewidth = 0.4) +
  geom_vline(xintercept = 0, linetype = "dashed", linewidth = 0.4) +
  geom_point(size = 3) +
  geom_text(size = 3, nudge_x = 0.03, show.legend = FALSE) +
  labs(
    title = "Step 13B. Late-response consistency across HT48 and HT72",
    x = "HT48 delta from UT",
    y = "HT72 delta from UT",
    color = "MeOH smaller\nthan late HT"
  ) +
  theme_bw(base_size = 11)

ggsave(
  filename = file.path(outdir, "step13B_gse272763_P3_HT48_vs_HT72_consistency.png"),
  plot = p2, width = 8, height = 7, dpi = 300
)
ggsave(
  filename = file.path(outdir, "step13B_gse272763_P3_HT48_vs_HT72_consistency.pdf"),
  plot = p2, width = 8, height = 7
)

cat("DONE\n")
cat("TABLE\t", file.path(outdir, "step13_gse272763_P3_late_response_ranking.tsv"), "\n", sep = "")
cat("PLOT_A\t", file.path(outdir, "step13A_gse272763_P3_robust_late_response_ranking.png"), "\n", sep = "")
cat("PLOT_B\t", file.path(outdir, "step13B_gse272763_P3_HT48_vs_HT72_consistency.png"), "\n", sep = "")

cat("\n=== LATE RESPONSE RANKING ===\n")
print(
  late_df %>%
    select(
      concept_label,
      meoh_delta,
      ht48_delta,
      ht72_delta,
      late_mean_delta,
      late_mean_abs_delta,
      late_same_direction,
      meoh_smaller_than_late,
      ht24_rep_discordance,
      robust_late_score
    ),
  n = Inf
)
