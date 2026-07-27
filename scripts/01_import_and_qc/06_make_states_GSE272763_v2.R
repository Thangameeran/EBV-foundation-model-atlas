suppressPackageStartupMessages({
  library(Matrix)
  library(dplyr)
})

# ---- find inputs (works whether files are in current dir or extracted/*) ----
barcodes <- list.files(".", pattern="_barcodes\\.tsv\\.gz$", recursive=TRUE, full.names=TRUE)
stopifnot(length(barcodes) > 0)

features <- sub("_barcodes\\.tsv\\.gz$", "_features.tsv.gz", barcodes)
matrices <- sub("_barcodes\\.tsv\\.gz$", "_matrix.mtx.gz", barcodes)

stopifnot(all(file.exists(features)))
stopifnot(all(file.exists(matrices)))

sample_name <- function(path) sub("_barcodes\\.tsv\\.gz$","", basename(path))

# ---- load host gene sets (reuse the same definitions as before) ----
gs_paths <- c(
  "genesets_v1.rds",
  "~/EBV_virtualcell/data/GSE189141/extracted/GEX_EBV/genesets_v1.rds"
)
gs_path <- gs_paths[file.exists(path.expand(gs_paths))][1]
stopifnot(!is.na(gs_path))
gene_sets <- readRDS(path.expand(gs_path))

# Helper: safe module score on log1p(CP10K)
score_module <- function(logX, genes) {
  genes <- intersect(genes, rownames(logX))
  if (length(genes) == 0) return(rep(NA_real_, ncol(logX)))
  Matrix::colMeans(logX[genes, , drop=FALSE])
}

# Viral sets from your saved v1 (literature-driven modules you already accepted)
EBV_IE    <- gene_sets$EBV_Lytic_IE
EBV_EARLY <- gene_sets$EBV_Lytic_Early
EBV_LATE  <- gene_sets$EBV_Lytic_Late

# Latent sets (pattern-based to catch hyphen variants used in these matrices)
grep_any <- function(patterns, vec_upper) {
  idx <- integer(0)
  for (p in patterns) idx <- union(idx, grep(p, vec_upper, perl=TRUE))
  idx
}
latentI_patterns   <- c("^EBNA-?1$", "^EBER", "BART")  # Latency I-ish markers
latentIII_patterns <- c("^EBNA-?2$", "^EBNA-?LP$", "^EBNA-?3A$", "^EBNA-?3B$", "^EBNA-?3C$",
                        "^LMP-?1$", "^LMP-?2A$", "^LMP-?2B$") # Latency III program

process_one <- function(bar, feat, mtx) {
  samp <- sample_name(bar)
  cat("Processing:", samp, "\n")

  bc <- read.delim(gzfile(bar), header=FALSE, stringsAsFactors=FALSE)
  ft <- read.delim(gzfile(feat), header=FALSE, stringsAsFactors=FALSE, sep="\t")

  mat <- readMM(gzfile(mtx))
  mat <- as(mat, "dgCMatrix")

  # features: prefer gene symbol column (V2), else V1; make unique
  feature_key <- ifelse(ncol(ft) >= 2 & ft$V2 != "", ft$V2, ft$V1)
  rownames(mat) <- make.unique(feature_key)
  colnames(mat) <- bc$V1

  # log1p(CP10K) for host program scoring
  lib <- Matrix::colSums(mat)
  lib[lib == 0] <- 1
  logX <- log1p(t(t(mat) / lib * 1e4))

  # ---- host programs (all from MSigDB via your genesets_v1 build) ----
  Host_NFKB <- score_module(logX, gene_sets$Inflam_TNFA_NFKB)

  # MYC: use hallmark MYC targets if you want; if not present in your genesets_v1, fall back to NA
  # (If you later want, we can add HALLMARK_MYC_TARGETS_V1/V2 properly.)
  Host_MYC  <- rep(NA_real_, ncol(logX))

  Host_IL6  <- rep(NA_real_, ncol(logX))
  Host_E2F  <- rep(NA_real_, ncol(logX))
  Host_G2M  <- rep(NA_real_, ncol(logX))

  # ---- inflam AP proxy (same as before): average of MHCII + IFNG + TNFA/NFKB ----
  MHCII <- score_module(logX, gene_sets$InflamAP_MHCII)
  IFNG  <- score_module(logX, gene_sets$Inflam_IFNG)
  TNFA  <- Host_NFKB
  InflamAP_v1 <- rowMeans(cbind(MHCII, IFNG, TNFA), na.rm=TRUE)

  # ---- viral UMIs (UMI-based, not arbitrary) ----
  rn_up <- toupper(rownames(mat))

  match_genes <- function(glist) {
    gl_up <- toupper(glist)
    which(rn_up %in% gl_up)
  }

  ie_idx    <- match_genes(EBV_IE)
  early_idx <- match_genes(EBV_EARLY)
  late_idx  <- match_genes(EBV_LATE)

  IE_UMI    <- if (length(ie_idx)>0)    Matrix::colSums(mat[ie_idx, , drop=FALSE])    else rep(0, ncol(mat))
  Early_UMI <- if (length(early_idx)>0) Matrix::colSums(mat[early_idx, , drop=FALSE]) else rep(0, ncol(mat))
  Late_UMI  <- if (length(late_idx)>0)  Matrix::colSums(mat[late_idx, , drop=FALSE])  else rep(0, ncol(mat))
  TotalLytic_UMI <- IE_UMI + Early_UMI + Late_UMI

  latI_idx   <- grep_any(latentI_patterns, rn_up)
  latIII_idx <- grep_any(latentIII_patterns, rn_up)

  LatencyI_UMI   <- if (length(latI_idx)>0)   Matrix::colSums(mat[latI_idx, , drop=FALSE])   else rep(0, ncol(mat))
  LatencyIII_UMI <- if (length(latIII_idx)>0) Matrix::colSums(mat[latIII_idx, , drop=FALSE]) else rep(0, ncol(mat))
  LatentTotal_UMI <- LatencyI_UMI + LatencyIII_UMI

  # strict lytic flags (same logic you used)
  strict1 <- (IE_UMI >= 1) & (TotalLytic_UMI >= 2)
  strict2 <- (IE_UMI >= 2) & (TotalLytic_UMI >= 4)

  out <- data.frame(
    sample = samp,
    cell = colnames(mat),
    IE_UMI = as.numeric(IE_UMI),
    Early_UMI = as.numeric(Early_UMI),
    Late_UMI = as.numeric(Late_UMI),
    TotalLytic_UMI = as.numeric(TotalLytic_UMI),
    LatencyI_UMI = as.numeric(LatencyI_UMI),
    LatencyIII_UMI = as.numeric(LatencyIII_UMI),
    LatentTotal_UMI = as.numeric(LatentTotal_UMI),
    strict1 = strict1,
    strict2 = strict2,
    Host_NFKB = as.numeric(Host_NFKB),
    Host_MYC = as.numeric(Host_MYC),
    Host_IL6JAKSTAT3 = as.numeric(Host_IL6),
    Host_E2F = as.numeric(Host_E2F),
    Host_G2M = as.numeric(Host_G2M),
    InflamAP_v1 = as.numeric(InflamAP_v1),
    stringsAsFactors = FALSE
  )

  out
}

all <- bind_rows(lapply(seq_along(barcodes), function(i) process_one(barcodes[i], features[i], matrices[i])))

write.csv(all, "GSE272763_state_axes_v2.csv", row.names=FALSE)

# State labels (same as GSE189141)
all2 <- all %>%
  mutate(
    latent_pos = (LatentTotal_UMI >= 1),
    lytic_pos  = (TotalLytic_UMI  >= 1),
    lytic_strict = (strict1 == TRUE),
    EBV_state = case_when(
      lytic_strict & latent_pos ~ "Mixed_strictLytic+Latent",
      lytic_strict & !latent_pos ~ "StrictLytic",
      !lytic_strict & lytic_pos & latent_pos ~ "Mixed_lowLytic+Latent",
      !lytic_strict & lytic_pos & !latent_pos ~ "LowLytic_only",
      !lytic_pos & latent_pos ~ "Latent_only",
      TRUE ~ "EBV_negative"
    )
  )

qc_states <- all2 %>%
  group_by(sample, EBV_state) %>%
  summarise(n = n(), .groups="drop") %>%
  group_by(sample) %>%
  mutate(frac = n / sum(n)) %>%
  arrange(sample, desc(n))

write.csv(qc_states, "GSE272763_state_composition_v2.csv", row.names=FALSE)

qc_axes <- all2 %>%
  group_by(sample) %>%
  summarise(
    n_cells = n(),
    frac_strict1 = mean(strict1, na.rm=TRUE),
    frac_strict2 = mean(strict2, na.rm=TRUE),
    IE_p99 = quantile(IE_UMI, 0.99, na.rm=TRUE),
    TotalLytic_p99 = quantile(TotalLytic_UMI, 0.99, na.rm=TRUE),
    frac_latent_ge1 = mean(LatentTotal_UMI >= 1, na.rm=TRUE),
    latentUMI_p99 = quantile(LatentTotal_UMI, 0.99, na.rm=TRUE),
    NFKB_median = median(Host_NFKB, na.rm=TRUE),
    inflam_median = median(InflamAP_v1, na.rm=TRUE)
  ) %>% arrange(sample)

write.csv(qc_axes, "GSE272763_axes_QC_v2.csv", row.names=FALSE)

write.csv(all2, "GSE272763_cell_states_v2.csv", row.names=FALSE)

cat("\nWrote:\n  GSE272763_state_axes_v2.csv\n  GSE272763_state_composition_v2.csv\n  GSE272763_axes_QC_v2.csv\n  GSE272763_cell_states_v2.csv\n\n")
cat("Top lines of state composition:\n")
print(head(qc_states, 30))
