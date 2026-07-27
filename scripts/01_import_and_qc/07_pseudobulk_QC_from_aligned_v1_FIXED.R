suppressPackageStartupMessages({
  library(readr)
  library(dplyr)
  library(Matrix)
})

proj <- path.expand("~/EBV_virtualcell")

# load manifest + file index (to know datasets/samples)
manifest <- read_csv(file.path(proj, "sample_manifest_v1.csv"), show_col_types = FALSE) %>%
  distinct(dataset, sample)

# load universe metadata to define viral rows
fu <- read_tsv(file.path(proj, "feature_universe_v1.tsv"), show_col_types = FALSE)
viral_keys <- fu$gene_key[!grepl("^ENSG", fu$feature_id)]
host_keys  <- fu$gene_key[ grepl("^ENSG", fu$feature_id)]

get_paths <- function(dataset, sample) {
  mat_path <- file.path(proj, "aligned_v1", dataset, paste0(sample, "_mat_universe_v1.rds"))
  rows_path <- file.path(proj, "aligned_v1", dataset, "universe_rows_v1.txt")
  tibble(dataset=dataset, sample=sample, mat_path=mat_path, rows_path=rows_path)
}

paths <- manifest %>% rowwise() %>% do(get_paths(.$dataset, .$sample)) %>% ungroup()

qc_one <- function(dataset, sample, mat_path, rows_path) {
  if (!file.exists(mat_path) || !file.exists(rows_path)) {
    return(tibble(dataset=dataset, sample=sample, status="MISSING", n_cells=NA_integer_,
                  total_UMI=NA_real_, viral_UMI=NA_real_, viral_frac=NA_real_))
  }
  m <- readRDS(mat_path)
  u <- readLines(rows_path)
  stopifnot(length(u) == nrow(m))
  rownames(m) <- u

  rs <- Matrix::rowSums(m)
  is_viral <- rownames(m) %in% viral_keys

  tibble(
    dataset = dataset,
    sample = sample,
    status = "OK",
    n_cells = ncol(m),
    total_UMI = sum(rs),
    viral_UMI = sum(rs[is_viral]),
    viral_frac = ifelse(sum(rs) > 0, sum(rs[is_viral]) / sum(rs), NA_real_)
  )
}

qc <- paths %>%
  rowwise() %>%
  do(qc_one(.$dataset, .$sample, .$mat_path, .$rows_path)) %>%
  ungroup() %>%
  arrange(dataset, sample)

write_csv(qc, file.path(proj, "pseudobulk_v1", "pseudobulk_QC_v1_FIXED.csv"))
cat("Wrote: pseudobulk_v1/pseudobulk_QC_v1_FIXED.csv\n\n")
print(qc)
