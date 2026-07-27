required_pkgs <- c("anndata", "dplyr", "readr", "tibble", "ggplot2", "stringr")
to_install <- required_pkgs[!vapply(required_pkgs, requireNamespace, logical(1), quietly = TRUE)]
if (length(to_install) > 0) {
  install.packages(to_install, repos = "https://cloud.r-project.org")
}

suppressPackageStartupMessages({
  library(anndata)
  library(dplyr)
  library(readr)
  library(tibble)
  library(ggplot2)
  library(stringr)
})

root <- "/media/user/新增磁碟區/EBV_virtualcell"
step4_dir <- file.path(root, "foundation_model_v2")
step4 <- sort(Sys.glob(file.path(step4_dir, "step4_scgpt_frozen_embeddings_*")))
if (length(step4) == 0) stop("No step4_scgpt_frozen_embeddings directory found.")
step4 <- tail(step4, 1)

h5ad_path <- file.path(step4, "embeddings", "atlas_scgpt_frozen_embeddings_only.h5ad")
if (!file.exists(h5ad_path)) stop("Missing h5ad: ", h5ad_path)

outdir <- file.path(root, "condition_time_benchmarking", "step16_P3_only_heldout_state_classification")
dir.create(outdir, recursive = TRUE, showWarnings = FALSE)

ad <- anndata::read_h5ad(h5ad_path)

obs <- ad$obs
obs$cell_id <- rownames(obs)

X <- ad$X
if (inherits(X, "dgRMatrix")) X <- as(X, "CsparseMatrix")
emb <- as.matrix(X)

if (nrow(obs) != nrow(emb)) stop("obs and embedding rows do not match")

get_state <- function(sample_unit, condition_std) {
  s <- as.character(sample_unit)
  cnd <- as.character(condition_std)

  if (grepl("_UT$", s) || cnd == "UT") return("baseline_control")
  if (grepl("_MeOH_", s) || cnd == "MeOH") return("baseline_control")

  if (grepl("HT_24h", s) || cnd == "HT") {
    if (grepl("48h", s) || grepl("72h", s)) return("late_perturbation")
    return("early_perturbation")
  }

  return(NA_character_)
}

get_sample_label <- function(sample_unit) {
  s <- as.character(sample_unit)
  s <- sub("^GSE272763__", "", s)
  s
}

obs2 <- obs %>%
  mutate(
    sample_unit = as.character(sample_unit),
    dataset_std = as.character(dataset_std),
    condition_std = as.character(condition_std),
    sample_label = vapply(sample_unit, get_sample_label, character(1)),
    response_state = mapply(get_state, sample_unit, condition_std)
  ) %>%
  filter(dataset_std == "GSE272763") %>%
  filter(grepl("P3", sample_unit)) %>%
  filter(!is.na(response_state))

emb_df <- as.data.frame(emb)
colnames(emb_df) <- paste0("EMB_", seq_len(ncol(emb_df)))
emb_df$cell_id <- rownames(obs)

df <- obs2 %>%
  left_join(emb_df, by = "cell_id")

emb_cols <- grep("^EMB_", colnames(df), value = TRUE)

sample_centroids <- df %>%
  group_by(sample_unit, sample_label, response_state) %>%
  summarise(
    n_cells = n(),
    across(all_of(emb_cols), mean),
    .groups = "drop"
  )

write_tsv(sample_centroids, file.path(outdir, "step16_sample_centroids.tsv"))

euclidean_dist <- function(a, b) {
  sqrt(sum((a - b)^2))
}

cosine_dist <- function(a, b) {
  denom <- sqrt(sum(a^2)) * sqrt(sum(b^2))
  if (denom == 0) return(NA_real_)
  1 - (sum(a * b) / denom)
}

pred_rows <- list()

for (i in seq_len(nrow(sample_centroids))) {
  test_row <- sample_centroids[i, ]
  train_rows <- sample_centroids[-i, ]

  train_centroids <- train_rows %>%
    group_by(response_state) %>%
    summarise(
      n_train_samples = n(),
      across(all_of(emb_cols), mean),
      .groups = "drop"
    )

  test_vec <- as.numeric(test_row[, emb_cols])

  d_euc <- apply(train_centroids[, emb_cols], 1, function(x) euclidean_dist(test_vec, as.numeric(x)))
  d_cos <- apply(train_centroids[, emb_cols], 1, function(x) cosine_dist(test_vec, as.numeric(x)))

  pred_euc <- train_centroids$response_state[which.min(d_euc)]
  pred_cos <- train_centroids$response_state[which.min(d_cos)]

  pred_rows[[i]] <- tibble(
    test_sample = test_row$sample_unit,
    sample_label = test_row$sample_label,
    actual_state = test_row$response_state,
    pred_state_euclidean = pred_euc,
    pred_state_cosine = pred_cos,
    correct_euclidean = test_row$response_state == pred_euc,
    correct_cosine = test_row$response_state == pred_cos
  )
}

pred_df <- bind_rows(pred_rows)
write_tsv(pred_df, file.path(outdir, "step16_predictions.tsv"))

summary_df <- bind_rows(
  pred_df %>%
    summarise(
      metric = "euclidean",
      n_test_samples = n(),
      n_correct = sum(correct_euclidean),
      accuracy = mean(correct_euclidean)
    ),
  pred_df %>%
    summarise(
      metric = "cosine",
      n_test_samples = n(),
      n_correct = sum(correct_cosine),
      accuracy = mean(correct_cosine)
    )
)

write_tsv(summary_df, file.path(outdir, "step16_accuracy_summary.tsv"))

# Confusion-style summaries
conf_euc <- pred_df %>%
  count(actual_state, pred_state_euclidean, name = "n") %>%
  arrange(actual_state, pred_state_euclidean)

conf_cos <- pred_df %>%
  count(actual_state, pred_state_cosine, name = "n") %>%
  arrange(actual_state, pred_state_cosine)

write_tsv(conf_euc, file.path(outdir, "step16_confusion_euclidean.tsv"))
write_tsv(conf_cos, file.path(outdir, "step16_confusion_cosine.tsv"))

# PCA plot
vec_mat <- as.matrix(sample_centroids[, emb_cols])
pca <- prcomp(vec_mat, center = TRUE, scale. = TRUE)
pca_df <- as.data.frame(pca$x[, 1:2])
pca_df <- bind_cols(
  sample_centroids %>% select(sample_unit, sample_label, response_state, n_cells),
  pca_df
)

write_tsv(pca_df, file.path(outdir, "step16_sample_pca.tsv"))

p <- ggplot(pca_df, aes(x = PC1, y = PC2, color = response_state, label = sample_label)) +
  geom_point(size = 3) +
  geom_text(nudge_x = 0.08, size = 3) +
  theme_bw(base_size = 11) +
  labs(
    title = "Step 16. P3-only held-out response-state classification",
    x = "PC1",
    y = "PC2",
    color = "Response state"
  )

ggsave(file.path(outdir, "step16_P3_only_heldout_state_classification.png"), p, width = 8, height = 6, dpi = 300)
ggsave(file.path(outdir, "step16_P3_only_heldout_state_classification.pdf"), p, width = 8, height = 6)

cat("DONE\n")
cat("PREDICTIONS\t", file.path(outdir, "step16_predictions.tsv"), "\n", sep = "")
cat("SUMMARY\t", file.path(outdir, "step16_accuracy_summary.tsv"), "\n", sep = "")
cat("CONF_EUC\t", file.path(outdir, "step16_confusion_euclidean.tsv"), "\n", sep = "")
cat("CONF_COS\t", file.path(outdir, "step16_confusion_cosine.tsv"), "\n", sep = "")
cat("PNG\t", file.path(outdir, "step16_P3_only_heldout_state_classification.png"), "\n", sep = "")
cat("PDF\t", file.path(outdir, "step16_P3_only_heldout_state_classification.pdf"), "\n", sep = "")

cat("\n=== P3-ONLY HELD-OUT CLASSIFICATION ===\n")
print(pred_df, n = Inf)

cat("\n=== P3-ONLY ACCURACY SUMMARY ===\n")
print(summary_df, n = Inf)
