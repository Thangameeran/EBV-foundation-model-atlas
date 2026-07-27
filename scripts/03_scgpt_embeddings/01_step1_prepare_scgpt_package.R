args <- commandArgs(trailingOnly = TRUE)
atlas_rds <- args[1]
bundle_dir <- args[2]
outdir <- args[3]

suppressPackageStartupMessages({
  library(Matrix)
})

if (!requireNamespace("SeuratObject", quietly = TRUE)) {
  stop("SeuratObject is required for Step 1.")
}

safe_chr <- function(x) {
  x <- as.character(x)
  x[is.na(x)] <- ""
  x
}

sanitize <- function(x) {
  x <- safe_chr(x)
  x[x == ""] <- "NA"
  x <- gsub("[^A-Za-z0-9._-]+", "_", x)
  x
}

pick_first <- function(df, candidates) {
  hit <- candidates[candidates %in% colnames(df)]
  if (length(hit) == 0) return(NA_character_)
  hit[1]
}

read_any_csv <- function(path) {
  read.csv(path, stringsAsFactors = FALSE, check.names = FALSE)
}

message("Reading atlas: ", atlas_rds)
obj <- readRDS(atlas_rds)

if (!inherits(obj, "Seurat")) {
  stop("Atlas RDS is not a Seurat object.")
}

meta <- obj@meta.data
for (nm in colnames(meta)) {
  if (is.factor(meta[[nm]])) meta[[nm]] <- as.character(meta[[nm]])
}

assay_used <- if ("RNA" %in% names(obj@assays)) "RNA" else SeuratObject::DefaultAssay(obj)

counts <- tryCatch(
  SeuratObject::LayerData(obj, assay = assay_used, layer = "counts"),
  error = function(e) NULL
)

if (is.null(counts)) {
  counts <- tryCatch(
    SeuratObject::GetAssayData(obj, assay = assay_used, slot = "counts"),
    error = function(e) NULL
  )
}

if (is.null(counts)) {
  stop("Could not extract counts layer/slot from atlas.")
}

if (!inherits(counts, "dgCMatrix")) {
  counts <- as(counts, "dgCMatrix")
}

cell_ids <- colnames(counts)
gene_ids <- rownames(counts)

meta$cell_id <- rownames(meta)
if (!all(cell_ids %in% meta$cell_id)) {
  stop("Some count-matrix cell IDs are not present in meta.data.")
}
meta <- meta[match(cell_ids, meta$cell_id), , drop = FALSE]

sample_col    <- pick_first(meta, c("sample_id","sample","sample_name","sample_label","orig.ident","orig_ident","library_id","library","donor_sample"))
dataset_col   <- pick_first(meta, c("dataset","dataset_id","study","study_id","source_dataset","geo_series","cohort"))
donor_col     <- pick_first(meta, c("donor","donor_id","patient","patient_id","replicate","rep","individual"))
time_col      <- pick_first(meta, c("dpi","timepoint","time_point","day","days_post_infection","days"))
condition_col <- pick_first(meta, c("condition","group","infection_state","state","status"))
celltype_col  <- pick_first(meta, c("celltype","cell_type","annotation","manual_annotation","predicted_celltype","broad_celltype","celltypes"))
cluster_col   <- pick_first(meta, c("seurat_clusters","cluster","cluster_id","cluster_label"))
batch_col     <- pick_first(meta, c("batch","batch_id","library","library_id","lane"))

meta$sample_std    <- if (!is.na(sample_col))    sanitize(meta[[sample_col]])    else rep("sampleNA", nrow(meta))
meta$dataset_std   <- if (!is.na(dataset_col))   sanitize(meta[[dataset_col]])   else rep("datasetNA", nrow(meta))
meta$donor_std     <- if (!is.na(donor_col))     sanitize(meta[[donor_col]])     else rep("donorNA", nrow(meta))
meta$time_std      <- if (!is.na(time_col))      sanitize(meta[[time_col]])      else rep("timeNA", nrow(meta))
meta$condition_std <- if (!is.na(condition_col)) sanitize(meta[[condition_col]]) else rep("conditionNA", nrow(meta))
meta$celltype_std  <- if (!is.na(celltype_col))  sanitize(meta[[celltype_col]])  else rep("celltypeNA", nrow(meta))
meta$cluster_std   <- if (!is.na(cluster_col))   sanitize(meta[[cluster_col]])   else rep("clusterNA", nrow(meta))
meta$batch_std     <- if (!is.na(batch_col))     sanitize(meta[[batch_col]])     else rep("batchNA", nrow(meta))

if (!is.na(sample_col)) {
  if (!is.na(dataset_col) && sample_col != dataset_col) {
    meta$sample_unit <- paste(meta$dataset_std, meta$sample_std, sep = "__")
  } else {
    meta$sample_unit <- meta$sample_std
  }
} else {
  parts <- data.frame(
    dataset = meta$dataset_std,
    donor = meta$donor_std,
    time = meta$time_std,
    condition = meta$condition_std,
    batch = meta$batch_std,
    stringsAsFactors = FALSE
  )
  meta$sample_unit <- apply(parts, 1, function(z) {
    z <- z[z != "NA"]
    if (length(z) == 0) return("sampleNA")
    paste(z, collapse = "__")
  })
}

cell_meta <- data.frame(
  cell_id = meta$cell_id,
  sample_unit = meta$sample_unit,
  sample_std = meta$sample_std,
  dataset_std = meta$dataset_std,
  donor_std = meta$donor_std,
  time_std = meta$time_std,
  condition_std = meta$condition_std,
  celltype_std = meta$celltype_std,
  cluster_std = meta$cluster_std,
  batch_std = meta$batch_std,
  stringsAsFactors = FALSE
)

sample_meta <- unique(cell_meta[, c(
  "sample_unit","sample_std","dataset_std","donor_std","time_std","condition_std","batch_std"
)])
rownames(sample_meta) <- NULL

ai18_by_sample <- file.path(bundle_dir, "artifacts", "ai18_frozen_signed_program_current_atlas_by_sample.csv")
if (file.exists(ai18_by_sample)) {
  ai18 <- read_any_csv(ai18_by_sample)
  for (nm in colnames(ai18)) if (is.factor(ai18[[nm]])) ai18[[nm]] <- as.character(ai18[[nm]])

  ai18_sample_col <- pick_first(ai18, c("sample_unit","sample_id","sample","sample_name","sample_label","orig.ident","orig_ident","library","Sample","sample_std"))
  if (!is.na(ai18_sample_col)) {
    ai18$join_key <- sanitize(ai18[[ai18_sample_col]])
    sample_meta$join_key1 <- sample_meta$sample_unit
    sample_meta$join_key2 <- sample_meta$sample_std

    idx1 <- match(sample_meta$join_key1, ai18$join_key)
    idx2 <- match(sample_meta$join_key2, ai18$join_key)
    take <- ifelse(!is.na(idx1), idx1, idx2)

    numeric_cols <- colnames(ai18)[vapply(ai18, is.numeric, logical(1))]
    numeric_cols <- unique(numeric_cols)
    if (length(numeric_cols) > 0) {
      for (nm in numeric_cols) {
        sample_meta[[paste0("AI18_", nm)]] <- ai18[[nm]][take]
      }
    }
    sample_meta$AI18_join_matched <- !is.na(take)
  } else {
    sample_meta$AI18_join_matched <- FALSE
  }
} else {
  sample_meta$AI18_join_matched <- FALSE
}

assign_splits <- function(df, strat_col = "dataset_std", seed = 42) {
  set.seed(seed)
  df$split <- NA_character_
  strata <- unique(df[[strat_col]])

  for (st in strata) {
    idx <- which(df[[strat_col]] == st)
    idx <- sample(idx)
    n <- length(idx)

    n_test <- if (n >= 2) 1 else 0
    n_val  <- if (n >= 4) 1 else if (n == 3) 1 else 0

    if (n >= 8) {
      n_test <- max(1, floor(0.15 * n))
      n_val  <- max(1, floor(0.15 * n))
    }

    while ((n - n_test - n_val) < 1 && n_val > 0) n_val <- n_val - 1
    while ((n - n_test - n_val) < 1 && n_test > 0) n_test <- n_test - 1

    if (n_test > 0) df$split[idx[seq_len(n_test)]] <- "test"
    if (n_val > 0)  df$split[idx[seq(from = n_test + 1, length.out = n_val)]] <- "val"
    rem <- setdiff(idx, idx[seq_len(min(length(idx), n_test + n_val))])
    if (length(rem) > 0) df$split[rem] <- "train"
    if (all(is.na(df$split[idx]))) df$split[idx] <- "train"
  }

  df$split[is.na(df$split)] <- "train"
  df
}

sample_meta <- assign_splits(sample_meta, strat_col = "dataset_std", seed = 42)

cell_meta <- merge(
  cell_meta,
  sample_meta[, c("sample_unit","split")],
  by = "sample_unit",
  all.x = TRUE,
  sort = FALSE
)
cell_meta <- cell_meta[match(cell_ids, cell_meta$cell_id), , drop = FALSE]

dir.create(file.path(outdir, "raw"), recursive = TRUE, showWarnings = FALSE)
dir.create(file.path(outdir, "meta"), recursive = TRUE, showWarnings = FALSE)
dir.create(file.path(outdir, "splits"), recursive = TRUE, showWarnings = FALSE)

mtx_path <- file.path(outdir, "raw", "counts.mtx")
genes_path <- file.path(outdir, "raw", "genes.tsv.gz")
cells_path <- file.path(outdir, "meta", "cell_metadata.tsv.gz")
samples_path <- file.path(outdir, "meta", "sample_metadata.tsv.gz")
sample_split_path <- file.path(outdir, "splits", "sample_splits.tsv")
cell_split_path <- file.path(outdir, "splits", "cell_splits.tsv")
summary_path <- file.path(outdir, "meta", "step1_scgpt_package_summary.txt")

message("Writing sparse matrix...")
Matrix::writeMM(counts, mtx_path)

message("Writing genes...")
write.table(
  data.frame(gene_id = gene_ids, gene_symbol = gene_ids, stringsAsFactors = FALSE),
  gzfile(genes_path),
  sep = "\t", quote = FALSE, row.names = FALSE, col.names = TRUE
)

message("Writing cell metadata...")
write.table(
  cell_meta,
  gzfile(cells_path),
  sep = "\t", quote = FALSE, row.names = FALSE, col.names = TRUE
)

message("Writing sample metadata...")
write.table(
  sample_meta,
  gzfile(samples_path),
  sep = "\t", quote = FALSE, row.names = FALSE, col.names = TRUE
)

message("Writing split tables...")
write.table(
  sample_meta[, c("sample_unit","dataset_std","sample_std","split")],
  sample_split_path,
  sep = "\t", quote = FALSE, row.names = FALSE, col.names = TRUE
)

write.table(
  cell_meta[, c("cell_id","sample_unit","split")],
  cell_split_path,
  sep = "\t", quote = FALSE, row.names = FALSE, col.names = TRUE
)

split_sample_counts <- as.data.frame(table(sample_meta$split), stringsAsFactors = FALSE)
colnames(split_sample_counts) <- c("split","n_samples")
split_cell_counts <- as.data.frame(table(cell_meta$split), stringsAsFactors = FALSE)
colnames(split_cell_counts) <- c("split","n_cells")

sink(summary_path)
cat("STEP 1: frozen scGPT baseline data package\n")
cat("atlas_rds\t", atlas_rds, "\n", sep = "")
cat("bundle_dir\t", bundle_dir, "\n", sep = "")
cat("assay_used\t", assay_used, "\n", sep = "")
cat("n_genes\t", nrow(counts), "\n", sep = "")
cat("n_cells\t", ncol(counts), "\n", sep = "")
cat("nnzero\t", Matrix::nnzero(counts), "\n", sep = "")
cat("sample_column_detected\t", ifelse(is.na(sample_col), "NA", sample_col), "\n", sep = "")
cat("dataset_column_detected\t", ifelse(is.na(dataset_col), "NA", dataset_col), "\n", sep = "")
cat("donor_column_detected\t", ifelse(is.na(donor_col), "NA", donor_col), "\n", sep = "")
cat("time_column_detected\t", ifelse(is.na(time_col), "NA", time_col), "\n", sep = "")
cat("condition_column_detected\t", ifelse(is.na(condition_col), "NA", condition_col), "\n", sep = "")
cat("celltype_column_detected\t", ifelse(is.na(celltype_col), "NA", celltype_col), "\n", sep = "")
cat("cluster_column_detected\t", ifelse(is.na(cluster_col), "NA", cluster_col), "\n", sep = "")
cat("batch_column_detected\t", ifelse(is.na(batch_col), "NA", batch_col), "\n", sep = "")
cat("n_unique_samples\t", nrow(sample_meta), "\n", sep = "")
cat("\n[SAMPLE SPLITS]\n")
print(split_sample_counts, row.names = FALSE)
cat("\n[CELL SPLITS]\n")
print(split_cell_counts, row.names = FALSE)
sink()

message("Done.")
