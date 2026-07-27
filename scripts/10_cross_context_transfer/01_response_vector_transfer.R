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

outdir <- file.path(root, "condition_time_benchmarking", "step14_gse272763_response_vector_transfer")
dir.create(outdir, recursive = TRUE, showWarnings = FALSE)

ad <- anndata::read_h5ad(h5ad_path)

obs <- ad$obs
obs$cell_id <- rownames(obs)

X <- ad$X
if (inherits(X, "dgRMatrix")) X <- as(X, "CsparseMatrix")
emb <- as.matrix(X)

if (nrow(obs) != nrow(emb)) stop("obs and embedding rows do not match")

get_group_clean <- function(sample_unit, condition_std) {
  s <- as.character(sample_unit)
  cnd <- as.character(condition_std)

  if (!is.na(cnd) && cnd == "UT") return("UT")
  if (!is.na(cnd) && cnd == "HT") return("HT")
  if (!is.na(cnd) && cnd == "MeOH") return("MeOH")
  if (!is.na(cnd) && cnd == "Ig") return("Ig")

  if (grepl("_UT$", s)) return("UT")
  if (grepl("_HT_", s)) return("HT")
  if (grepl("_MeOH_", s)) return("MeOH")
  if (grepl("_Ig_", s)) return("Ig")
  return(NA_character_)
}

get_model <- function(sample_unit) {
  s <- as.character(sample_unit)
  if (grepl("P3", s)) return("P3")
  if (grepl("B958", s)) return("B958")
  if (grepl("Akata", s)) return("Akata")
  return(NA_character_)
}

get_time_clean <- function(sample_unit) {
  s <- as.character(sample_unit)
  if (grepl("_UT$", s)) return("0 h")
  if (grepl("24h", s)) return("24 h")
  if (grepl("48h", s)) return("48 h")
  if (grepl("72h", s)) return("72 h")
  return(NA_character_)
}

obs2 <- obs %>%
  mutate(
    sample_unit = as.character(sample_unit),
    dataset_std = as.character(dataset_std),
    condition_std = as.character(condition_std),
    model = vapply(sample_unit, get_model, character(1)),
    group_clean = mapply(get_group_clean, sample_unit, condition_std),
    time_clean = vapply(sample_unit, get_time_clean, character(1))
  ) %>%
  filter(dataset_std == "GSE272763") %>%
  filter(!is.na(model), !is.na(group_clean))

emb_df <- as.data.frame(emb)
colnames(emb_df) <- paste0("EMB_", seq_len(ncol(emb_df)))
emb_df$cell_id <- rownames(obs)

df <- obs2 %>%
  left_join(emb_df, by = "cell_id")

emb_cols <- grep("^EMB_", colnames(df), value = TRUE)

sample_centroids <- df %>%
  group_by(sample_unit, model, group_clean, time_clean) %>%
  summarise(
    n_cells = n(),
    across(all_of(emb_cols), mean),
    .groups = "drop"
  )

write_tsv(sample_centroids, file.path(outdir, "step14_sample_centroids.tsv"))

get_vec <- function(mat_from, mat_to) {
  as.numeric(mat_to - mat_from)
}

cos_sim <- function(a, b) {
  denom <- sqrt(sum(a^2)) * sqrt(sum(b^2))
  if (denom == 0) return(NA_real_)
  sum(a * b) / denom
}

# Build reference and transfer vectors
p3_ut <- sample_centroids %>% filter(model == "P3", group_clean == "UT")
p3_ht48 <- sample_centroids %>% filter(model == "P3", group_clean == "HT", time_clean == "48 h")
p3_ht72 <- sample_centroids %>% filter(model == "P3", group_clean == "HT", time_clean == "72 h")
p3_ht24 <- sample_centroids %>% filter(model == "P3", group_clean == "HT", time_clean == "24 h")
p3_meoh24 <- sample_centroids %>% filter(model == "P3", group_clean == "MeOH", time_clean == "24 h")

akata_ut <- sample_centroids %>% filter(model == "Akata", group_clean == "UT")
akata_ig24 <- sample_centroids %>% filter(model == "Akata", group_clean == "Ig", time_clean == "24 h")

b958_ut <- sample_centroids %>% filter(model == "B958", group_clean == "UT")
b958_ht24 <- sample_centroids %>% filter(model == "B958", group_clean == "HT", time_clean == "24 h")

if (nrow(p3_ut) != 1) stop("Expected exactly one P3 UT sample")
if (nrow(p3_ht48) != 1) stop("Expected exactly one P3 HT48 sample")
if (nrow(p3_ht72) != 1) stop("Expected exactly one P3 HT72 sample")
if (nrow(p3_meoh24) != 1) stop("Expected exactly one P3 MeOH24 sample")
if (nrow(akata_ut) != 1 || nrow(akata_ig24) != 1) stop("Expected one Akata UT and one Akata Ig24 sample")
if (nrow(b958_ut) != 1 || nrow(b958_ht24) != 1) stop("Expected one B958 UT and one B958 HT24 sample")

v_p3_ht48 <- get_vec(as.numeric(p3_ut[, emb_cols]), as.numeric(p3_ht48[, emb_cols]))
v_p3_ht72 <- get_vec(as.numeric(p3_ut[, emb_cols]), as.numeric(p3_ht72[, emb_cols]))
v_p3_late_mean <- (v_p3_ht48 + v_p3_ht72) / 2
v_p3_meoh24 <- get_vec(as.numeric(p3_ut[, emb_cols]), as.numeric(p3_meoh24[, emb_cols]))

v_b958_ht24 <- get_vec(as.numeric(b958_ut[, emb_cols]), as.numeric(b958_ht24[, emb_cols]))
v_akata_ig24 <- get_vec(as.numeric(akata_ut[, emb_cols]), as.numeric(akata_ig24[, emb_cols]))

results <- tibble(
  comparison = c(
    "P3_late_mean vs B958_HT24",
    "P3_late_mean vs Akata_Ig24",
    "P3_late_mean vs P3_MeOH24",
    "P3_HT48 vs P3_HT72",
    "B958_HT24 vs Akata_Ig24"
  ),
  cosine_similarity = c(
    cos_sim(v_p3_late_mean, v_b958_ht24),
    cos_sim(v_p3_late_mean, v_akata_ig24),
    cos_sim(v_p3_late_mean, v_p3_meoh24),
    cos_sim(v_p3_ht48, v_p3_ht72),
    cos_sim(v_b958_ht24, v_akata_ig24)
  ),
  reference_norm = c(
    sqrt(sum(v_p3_late_mean^2)),
    sqrt(sum(v_p3_late_mean^2)),
    sqrt(sum(v_p3_late_mean^2)),
    sqrt(sum(v_p3_ht48^2)),
    sqrt(sum(v_b958_ht24^2))
  ),
  query_norm = c(
    sqrt(sum(v_b958_ht24^2)),
    sqrt(sum(v_akata_ig24^2)),
    sqrt(sum(v_p3_meoh24^2)),
    sqrt(sum(v_p3_ht72^2)),
    sqrt(sum(v_akata_ig24^2))
  )
)

write_tsv(results, file.path(outdir, "step14_response_vector_transfer_summary.tsv"))

# 2D PCA of vectors for visualization
vec_mat <- rbind(
  P3_HT48 = v_p3_ht48,
  P3_HT72 = v_p3_ht72,
  P3_late_mean = v_p3_late_mean,
  P3_MeOH24 = v_p3_meoh24,
  B958_HT24 = v_b958_ht24,
  Akata_Ig24 = v_akata_ig24
)

pca <- prcomp(vec_mat, center = TRUE, scale. = TRUE)
pca_df <- as.data.frame(pca$x[, 1:2])
pca_df$vector_name <- rownames(pca_df)

write_tsv(pca_df, file.path(outdir, "step14_response_vector_transfer_pca.tsv"))

p <- ggplot(pca_df, aes(x = PC1, y = PC2, label = vector_name)) +
  geom_hline(yintercept = 0, linetype = "dashed", linewidth = 0.4) +
  geom_vline(xintercept = 0, linetype = "dashed", linewidth = 0.4) +
  geom_point(size = 3) +
  geom_text(nudge_x = 0.1, size = 3) +
  theme_bw(base_size = 11) +
  labs(
    title = "Step 14. Response-vector transfer across GSE272763 contexts",
    x = "PC1",
    y = "PC2"
  )

ggsave(file.path(outdir, "step14_response_vector_transfer.png"), p, width = 8, height = 6, dpi = 300)
ggsave(file.path(outdir, "step14_response_vector_transfer.pdf"), p, width = 8, height = 6)

cat("DONE\n")
cat("SUMMARY\t", file.path(outdir, "step14_response_vector_transfer_summary.tsv"), "\n", sep = "")
cat("PCA_TSV\t", file.path(outdir, "step14_response_vector_transfer_pca.tsv"), "\n", sep = "")
cat("PNG\t", file.path(outdir, "step14_response_vector_transfer.png"), "\n", sep = "")
cat("PDF\t", file.path(outdir, "step14_response_vector_transfer.pdf"), "\n", sep = "")

cat("\n=== RESPONSE VECTOR TRANSFER SUMMARY ===\n")
print(results, n = Inf)
