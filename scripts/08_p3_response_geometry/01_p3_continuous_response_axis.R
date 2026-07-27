required_pkgs <- c("dplyr", "readr", "tibble", "ggplot2", "stringr")
to_install <- required_pkgs[!vapply(required_pkgs, requireNamespace, logical(1), quietly = TRUE)]
if (length(to_install) > 0) {
  install.packages(to_install, repos = "https://cloud.r-project.org")
}

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(tibble)
  library(ggplot2)
  library(stringr)
})

root <- "/media/user/新增磁碟區/EBV_virtualcell"
step16_dir <- file.path(root, "condition_time_benchmarking", "step16_P3_only_heldout_state_classification")
outdir <- file.path(root, "condition_time_benchmarking", "step17_P3_continuous_response_axis")
dir.create(outdir, recursive = TRUE, showWarnings = FALSE)

centroid_tsv <- file.path(step16_dir, "step16_sample_centroids.tsv")
if (!file.exists(centroid_tsv)) stop("Missing sample centroid table: ", centroid_tsv)

df <- read_tsv(centroid_tsv, show_col_types = FALSE)

emb_cols <- grep("^EMB_", colnames(df), value = TRUE)
if (length(emb_cols) == 0) stop("No embedding columns found.")

# Keep order stable for plotting
sample_order <- c(
  "GSM8410352_P3_UT",
  "GSM8410356_P3_MeOH_24h",
  "GSM8410353_P3_HT_24h",
  "GSM8410357_P3_HT_24h_rep2",
  "GSM8410354_P3_HT_48h",
  "GSM8410355_P3_HT_72h"
)

df <- df %>%
  mutate(sample_label = factor(sample_label, levels = sample_order))

# Identify baseline UT and late reference (mean of HT48 and HT72)
ut_row <- df %>% filter(sample_label == "GSM8410352_P3_UT")
ht48_row <- df %>% filter(sample_label == "GSM8410354_P3_HT_48h")
ht72_row <- df %>% filter(sample_label == "GSM8410355_P3_HT_72h")

if (nrow(ut_row) != 1) stop("Expected exactly one P3_UT sample.")
if (nrow(ht48_row) != 1) stop("Expected exactly one P3_HT_48h sample.")
if (nrow(ht72_row) != 1) stop("Expected exactly one P3_HT_72h sample.")

ut_vec <- as.numeric(ut_row[, emb_cols])
late_vec <- (as.numeric(ht48_row[, emb_cols]) + as.numeric(ht72_row[, emb_cols])) / 2

axis_vec <- late_vec - ut_vec
axis_norm_sq <- sum(axis_vec^2)
axis_norm <- sqrt(axis_norm_sq)
if (axis_norm_sq == 0) stop("Axis norm is zero.")

project_to_axis <- function(x, origin, axis_vec) {
  sum((x - origin) * axis_vec) / sum(axis_vec^2)
}

orthogonal_distance <- function(x, origin, axis_vec) {
  proj <- sum((x - origin) * axis_vec) / sum(axis_vec^2)
  fitted <- origin + proj * axis_vec
  sqrt(sum((x - fitted)^2))
}

score_df <- df %>%
  rowwise() %>%
  mutate(
    response_axis_score = project_to_axis(as.numeric(c_across(all_of(emb_cols))), ut_vec, axis_vec),
    orthogonal_distance = orthogonal_distance(as.numeric(c_across(all_of(emb_cols))), ut_vec, axis_vec)
  ) %>%
  ungroup() %>%
  mutate(
    response_axis_score_clipped = pmax(pmin(response_axis_score, 1.2), -0.2),
    state_group = case_when(
      grepl("_UT$", sample_label) ~ "baseline_control",
      grepl("MeOH", sample_label) ~ "baseline_control",
      grepl("HT_24h", sample_label) ~ "early_perturbation",
      grepl("HT_48h|HT_72h", sample_label) ~ "late_perturbation",
      TRUE ~ "other"
    )
  )

write_tsv(score_df %>% select(sample_unit, sample_label, response_state, n_cells, response_axis_score, orthogonal_distance),
          file.path(outdir, "step17_P3_response_axis_scores.tsv"))

summary_df <- score_df %>%
  select(sample_label, response_state, response_axis_score, orthogonal_distance) %>%
  arrange(sample_label)

write_tsv(summary_df, file.path(outdir, "step17_P3_response_axis_summary.tsv"))

# Plot A: axis score
p1 <- ggplot(score_df, aes(x = sample_label, y = response_axis_score, fill = state_group)) +
  geom_col() +
  geom_hline(yintercept = 0, linetype = "dashed") +
  geom_hline(yintercept = 1, linetype = "dashed") +
  labs(
    title = "Step 17A. Continuous P3 response-axis score in frozen scGPT space",
    x = "Sample",
    y = "Response-axis score\n(UT = 0, late HT mean = 1)",
    fill = "State group"
  ) +
  theme_bw(base_size = 11) +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

ggsave(file.path(outdir, "step17A_P3_response_axis_score.png"), p1, width = 8.5, height = 5.5, dpi = 300)
ggsave(file.path(outdir, "step17A_P3_response_axis_score.pdf"), p1, width = 8.5, height = 5.5)

# Plot B: orthogonal distance
p2 <- ggplot(score_df, aes(x = sample_label, y = orthogonal_distance, fill = state_group)) +
  geom_col() +
  labs(
    title = "Step 17B. Off-axis deviation from the P3 response trajectory",
    x = "Sample",
    y = "Orthogonal distance to UT→late axis",
    fill = "State group"
  ) +
  theme_bw(base_size = 11) +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

ggsave(file.path(outdir, "step17B_P3_response_axis_offtrajectory.png"), p2, width = 8.5, height = 5.5, dpi = 300)
ggsave(file.path(outdir, "step17B_P3_response_axis_offtrajectory.pdf"), p2, width = 8.5, height = 5.5)

cat("DONE\n")
cat("SCORES\t", file.path(outdir, "step17_P3_response_axis_scores.tsv"), "\n", sep = "")
cat("SUMMARY\t", file.path(outdir, "step17_P3_response_axis_summary.tsv"), "\n", sep = "")
cat("PLOT_A\t", file.path(outdir, "step17A_P3_response_axis_score.png"), "\n", sep = "")
cat("PLOT_B\t", file.path(outdir, "step17B_P3_response_axis_offtrajectory.png"), "\n", sep = "")

cat("\n=== P3 RESPONSE AXIS SUMMARY ===\n")
print(summary_df, n = Inf)
