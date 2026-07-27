suppressPackageStartupMessages({
  library(Matrix)
  library(readr)
  library(dplyr)
  library(stringr)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) stop("Usage: Rscript step19_download_geo_raw_tar_v2.R <GSE_ACCESSION> [out_root]")

gse <- args[[1]]
out_root <- ifelse(length(args) >= 2, args[[2]], file.path("raw_v2", gse))
dir.create(out_root, recursive = TRUE, showWarnings = FALSE)

num <- gsub("^GSE", "", gse, ignore.case = TRUE)
if (!grepl("^[0-9]+$", num)) stop("Bad GSE accession: ", gse)
series_dir <- paste0("GSE", substr(num, 1, 3), "nnn")

base_url <- paste0("https://ftp.ncbi.nlm.nih.gov/geo/series/", series_dir, "/", gse, "/suppl/")
tar_name <- paste0(gse, "_RAW.tar")
tar_url  <- paste0(base_url, tar_name)

tar_path <- file.path(out_root, tar_name)
raw_dir  <- file.path(out_root, "RAW")
dir.create(raw_dir, showWarnings = FALSE)

cat("GSE:", gse, "\n")
cat("Downloading:", tar_url, "\n")
if (!file.exists(tar_path)) {
  download.file(tar_url, destfile = tar_path, mode = "wb", quiet = FALSE)
} else {
  cat("Already exists:", tar_path, "\n")
}

cat("Unpacking to:", raw_dir, "\n")
utils::untar(tar_path, exdir = raw_dir)

files <- list.files(raw_dir, recursive = TRUE, full.names = TRUE)
if (length(files) == 0) stop("No files extracted. Check tar format or URL.")

bn <- basename(files)
gsm <- str_match(bn, "^(GSM[0-9]+)")[,2]
keep <- !is.na(gsm)
files <- files[keep]
gsm   <- gsm[keep]

if (length(files) == 0) stop("No GSM-prefixed files found after extraction.")

df <- tibble(gsm = gsm, path = files, base = basename(files)) %>%
  group_by(gsm) %>%
  summarise(paths = list(path), bases = list(base), .groups="drop")

pick_one <- function(vec, patt) {
  hit <- vec[grepl(patt, basename(vec), ignore.case = TRUE)]
  if (length(hit) == 0) return(NA_character_)
  if (length(hit) == 1) return(hit)
  # prefer gz if multiple
  gz <- hit[grepl("\\.gz$", hit, ignore.case = TRUE)]
  if (length(gz) >= 1) return(gz[[1]])
  hit[[1]]
}

read_tsv_maybe_gz <- function(p, col_names = FALSE) {
  if (is.na(p)) stop("Missing file")
  read_tsv(p, col_names = col_names, show_col_types = FALSE, progress = FALSE)
}

read_lines_maybe_gz <- function(p) {
  if (is.na(p)) stop("Missing file")
  read_lines(p, progress = FALSE)
}

read_mtx_maybe_gz <- function(p) {
  if (is.na(p)) stop("Missing file")
  if (grepl("\\.gz$", p, ignore.case = TRUE)) {
    con <- gzfile(p, open="rt")
    on.exit(close(con), add=TRUE)
    Matrix::readMM(con)
  } else {
    Matrix::readMM(p)
  }
}

out_rows <- list()

for (i in seq_len(nrow(df))) {
  this_gsm <- df$gsm[[i]]
  paths <- df$paths[[i]]

  mtx <- pick_one(paths, "matrix.*\\.mtx(\\.gz)?$|\\.mtx(\\.gz)?$")
  bar <- pick_one(paths, "barcodes.*\\.tsv(\\.gz)?$")
  feat <- pick_one(paths, "features.*\\.tsv(\\.gz)?$|genes.*\\.tsv(\\.gz)?$")

  if (any(is.na(c(mtx, bar, feat)))) {
    cat("SKIP (missing 10x triplet):", this_gsm, "\n",
        "  mtx :", mtx, "\n",
        "  bar :", bar, "\n",
        "  feat:", feat, "\n", sep="")
    next
  }

  cat("[", i, "/", nrow(df), "]", "Reading", this_gsm, "\n")

  # barcodes
  barcodes <- read_lines_maybe_gz(bar)
  barcodes <- barcodes[barcodes != ""]
  # features/genes
  feat_tbl <- read_tsv_maybe_gz(feat, col_names = FALSE)
  if (ncol(feat_tbl) >= 2) {
    gene <- feat_tbl[[2]]
  } else {
    gene <- feat_tbl[[1]]
  }
  gene <- make.unique(as.character(gene))

  # matrix
  m <- read_mtx_maybe_gz(mtx)
  m <- as(m, "dgCMatrix")

  if (nrow(m) != length(gene)) {
    stop("Row mismatch for ", this_gsm, ": mtx rows=", nrow(m), " vs genes=", length(gene))
  }
  if (ncol(m) != length(barcodes)) {
    stop("Col mismatch for ", this_gsm, ": mtx cols=", ncol(m), " vs barcodes=", length(barcodes))
  }

  rownames(m) <- gene
  colnames(m) <- barcodes

  gsm_dir <- file.path(out_root, this_gsm)
  dir.create(gsm_dir, showWarnings = FALSE, recursive = TRUE)

  counts_rds <- file.path(gsm_dir, paste0(this_gsm, "_counts.rds"))
  meta_csv   <- file.path(gsm_dir, paste0(this_gsm, "_meta.csv"))
  writeLines(barcodes, file.path(gsm_dir, paste0(this_gsm, "_barcodes.txt")))
  writeLines(gene,     file.path(gsm_dir, paste0(this_gsm, "_genes.txt")))
  saveRDS(m, counts_rds)

  meta <- tibble(
    cell_barcode = barcodes,
    dataset = gse,
    sample  = this_gsm,
    cell_id = paste0(this_gsm, ":", barcodes)
  )
  write_csv(meta, meta_csv)

  out_rows[[length(out_rows)+1]] <- tibble(
    dataset = gse,
    sample  = this_gsm,
    source_type = "GEO_RAW_tar_10x",
    raw_counts_rds = counts_rds,
    raw_meta_csv   = meta_csv,
    notes = "Downloaded from GEO _RAW.tar (10x MTX/TSV triplet)"
  )
}

out_manifest <- bind_rows(out_rows)
man_path <- file.path(out_root, paste0("raw_manifest_", gse, ".csv"))
write_csv(out_manifest, man_path)

cat("\nDONE\nWrote manifest:", man_path, "\n")
print(out_manifest, n = nrow(out_manifest))
