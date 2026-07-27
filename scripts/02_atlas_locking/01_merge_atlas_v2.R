suppressPackageStartupMessages({
  library(Seurat)
  library(dplyr)
  library(readr)
  library(stringr)
  library(tibble)
})

# Use the scored real atlas (this contains GSE158275 already)
seu_path <- "virtual_cells_v2/sc_v2/step_v2_03/real_sc_atlas_seurat_v2_scored.rds"
if (!file.exists(seu_path)) stop("Missing: ", seu_path)

message("Reading scored Seurat: ", seu_path)
obj <- readRDS(seu_path)
if (!inherits(obj, "Seurat")) stop("Expected a Seurat object in: ", seu_path)
meta <- obj@meta.data

# ---- append external scored meta (optional) ----
extra_meta_paths <- c(
  "data/GSE165860/derived/GEX_ref/GSE165860_scored_meta_v2.csv",
  "data/GSE101561/derived/GEX_EBV/GSE101561_scored_meta_v2.csv"
,
  "data/GSE165860/derived/GEX_ref/GSE165860_scored_meta_v2.csv")
extra_meta_paths <- extra_meta_paths[file.exists(extra_meta_paths)]
extra_meta_paths <- unique(extra_meta_paths)
if (length(extra_meta_paths) > 0) {
  message("Appending external scored meta:\n  ", paste(extra_meta_paths, collapse="\n  "))
  extra <- bind_rows(lapply(extra_meta_paths, function(p) read_csv(p, show_col_types = FALSE)))
  if (!"dataset" %in% names(extra)) extra$dataset <- "GSE101561"
  if (!"sample"  %in% names(extra)) extra$sample  <- NA_character_
  if (!"barcode" %in% names(extra)) extra$barcode <- rownames(extra)
  # harmonize types to avoid bind_rows() failures
  if ("donor" %in% names(meta)) meta$donor <- as.character(meta$donor)
  if ("donor" %in% names(extra)) extra$donor <- as.character(extra$donor)
  if ("replicate" %in% names(meta)) meta$replicate <- as.character(meta$replicate)
  if ("replicate" %in% names(extra)) extra$replicate <- as.character(extra$replicate)
  meta <- bind_rows(meta, extra)
}

if (!("cell_id" %in% colnames(meta))) meta$cell_id <- rownames(meta)
meta <- meta %>% as.data.frame()
# Require dataset + sample in meta
need_cols <- c("dataset","sample")
miss <- setdiff(need_cols, colnames(meta))
if (length(miss)) stop("Missing meta columns: ", paste(miss, collapse=", "))

# Find viralFrac + lyticProxy columns (robust name matching)
pick_col <- function(df, pattern) {
  hits <- names(df)[str_detect(names(df), regex(pattern, ignore_case=TRUE))]
  if (length(hits) == 0) return(NA_character_)
  hits[1]
}
col_viral <- pick_col(meta, "viral.*frac|frac.*viral")
col_lytic <- pick_col(meta, "lytic.*proxy|proxy.*lytic|lytic.*score|lytic.*module")

if (is.na(col_viral) || is.na(col_lytic)) {
  stop("Could not detect viral/lytic columns in meta.\n",
       "Found viral col: ", col_viral, "\n",
       "Found lytic col: ", col_lytic, "\n",
       "Available meta columns:\n", paste(colnames(meta), collapse=", "))
}

# If EBV_state already exists, just use it; otherwise infer thresholds from the two reference state files
col_state <- pick_col(meta, "^EBV_state$|EBV.*state")

if (is.na(col_state)) {
  ref_paths <- c(
    "data/GSE189141/extracted/GEX_EBV/GSE189141_cell_states_v2.csv",
  "data/GSE272763/GSE272763_cell_states_v2.csv")
  ref_paths <- ref_paths[file.exists(ref_paths)]
  if (length(ref_paths) == 0) stop("No reference state CSVs found to infer thresholds.")

  message("Inferring thresholds from:\n  ", paste(ref_paths, collapse="\n  "))
  ref <- bind_rows(lapply(ref_paths, function(p) read_csv(p, show_col_types = FALSE)))

  ref_state <- pick_col(ref, "^EBV_state$|EBV.*state|state$")
  ref_viral <- pick_col(ref, "viral.*frac|frac.*viral")
  ref_lytic <- pick_col(ref, "lytic.*proxy|proxy.*lytic|lytic.*score|lytic.*module")

# Fallback: attach viral/lytic from scored Seurat (reference CSVs may only have EBV_state)
if (is.na(ref_viral) || is.na(ref_lytic)) {
    ref_bar  <- "cell"
    meta_bar <- "barcode"
  if (is.na(ref_bar) || is.na(meta_bar)) stop("Could not find barcode columns in ref/meta for threshold inference")
  ref$barcode_join  <- ref[[ref_bar]]
  meta$barcode_join <- meta[[meta_bar]]
  key <- character(0)
  if ("dataset" %in% names(ref) && "dataset" %in% names(meta)) key <- c(key, "dataset")
  if ("sample"  %in% names(ref) && "sample"  %in% names(meta)) key <- c(key, "sample")
  key <- c(key, "barcode_join")
  ref <- ref %>% dplyr::left_join(
    meta %>% dplyr::select(dplyr::all_of(c(key, col_viral, col_lytic))),
    by = key
  )
  ref_viral <- col_viral
  ref_lytic <- col_lytic
}


  if (any(is.na(c(ref_state, ref_viral, ref_lytic)))) {
    stop("Could not detect needed columns in reference CSVs.\n",
         "state=", ref_state, " viral=", ref_viral, " lytic=", ref_lytic)
  }

  # thresholds learned from labeled data
  neg <- ref %>% filter(.data[[ref_state]] == "EBV_negative")
  lat_thr <- if (nrow(neg) > 0) max(neg[[ref_viral]], na.rm=TRUE) else 0

  low_set <- ref %>% filter(str_detect(.data[[ref_state]], "LowLytic|lowLytic"))
  bg_thr <- if (nrow(neg) > 0) quantile(neg[[ref_lytic]], 0.95, na.rm=TRUE) else 0
  low_thr <- if (nrow(low_set) > 0) max(quantile(low_set[[ref_lytic]], 0.10, na.rm=TRUE), bg_thr) else
    max(quantile(ref[[ref_lytic]], 0.90, na.rm=TRUE), bg_thr)

  strict_set <- ref %>% filter(str_detect(.data[[ref_state]], "strictLytic|StrictLytic"))
  strict_thr <- if (nrow(strict_set) > 0) quantile(strict_set[[ref_lytic]], 0.01, na.rm=TRUE) else Inf

  message(sprintf("Thresholds: latent_thr=%.6g  lowLytic_thr=%.6g  strictLytic_thr=%.6g",
                  lat_thr, low_thr, strict_thr))

  v <- meta[[col_viral]]
  l <- meta[[col_lytic]]

  latent_flag <- v > lat_thr
  low_flag    <- l >= low_thr
  strict_flag <- l >= strict_thr

  EBV_state <- ifelse(!latent_flag & !low_flag, "EBV_negative",
                ifelse(latent_flag & !low_flag, "Latent_only",
                  ifelse(!latent_flag & low_flag, "LowLytic_only",
                    ifelse(latent_flag & strict_flag, "Mixed_strictLytic+Latent",
                      "Mixed_lowLytic+Latent"
                    )
                  )
                ))

  meta$EBV_state <- EBV_state
} else {
  meta$EBV_state <- meta[[col_state]]
}

atlas <- meta %>%
  transmute(
    cell_id,
    dataset,
    sample,
    EBV_state,
    viral_frac = .data[[col_viral]],
    lytic_proxy = .data[[col_lytic]]
  )

write.csv(atlas, "EBV_state_atlas_v2.csv", row.names=FALSE)

qc <- atlas %>%
  count(dataset, sample, EBV_state, name="n") %>%
  group_by(dataset, sample) %>%
  mutate(frac = n / sum(n)) %>%
  ungroup()

write.csv(qc, "EBV_state_atlas_v2_composition.csv", row.names=FALSE)

cat("Wrote:\n  EBV_state_atlas_v2.csv\n  EBV_state_atlas_v2_composition.csv\n\n")
print(as.data.frame(table(qc$dataset)))
