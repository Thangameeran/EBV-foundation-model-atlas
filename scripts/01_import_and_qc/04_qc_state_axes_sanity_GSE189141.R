suppressPackageStartupMessages({
  library(dplyr)
})

state <- read.csv("GSE189141_state_axes_v1.csv")

cat("Columns present (check Host_NFKB vs Host_MYC):\n")
print(sort(intersect(names(state), c("Host_NFKB","Host_MYC","Host_E2F","Host_G2M","Host_IL6JAKSTAT3",
                                    "LatentTotal_UMI","LatencyIII_UMI","LatencyI_UMI",
                                    "IE_UMI","TotalLytic_UMI","strict1","strict2",
                                    "LatentScore_log1p","LatIIIScore_log1p","LatIScore_log1p"))))

# 1) Are Host_NFKB and Host_MYC identical?
if (all(c("Host_NFKB","Host_MYC") %in% names(state))) {
  diff_vec <- state$Host_NFKB - state$Host_MYC
  cat("\nHost_NFKB - Host_MYC summary:\n")
  print(summary(diff_vec))
  cat("Correlation(Host_NFKB, Host_MYC):\n")
  print(cor(state$Host_NFKB, state$Host_MYC, use="complete.obs"))
  cat("Fraction exactly equal:\n")
  print(mean(state$Host_NFKB == state$Host_MYC, na.rm=TRUE))
} else {
  cat("\nERROR: Host_NFKB or Host_MYC missing.\n")
}

# 2) Better latent summaries (avoid medians)
qc_latent <- state %>%
  group_by(sample) %>%
  summarise(
    n_cells = n(),
    frac_strict1 = mean(strict1, na.rm=TRUE),
    frac_latent_UMI_ge1 = mean(LatentTotal_UMI >= 1, na.rm=TRUE),
    frac_latIII_UMI_ge1 = mean(LatencyIII_UMI >= 1, na.rm=TRUE),
    frac_latI_UMI_ge1   = mean(LatencyI_UMI >= 1, na.rm=TRUE),
    latentUMI_p95 = quantile(LatentTotal_UMI, 0.95, na.rm=TRUE),
    latentUMI_p99 = quantile(LatentTotal_UMI, 0.99, na.rm=TRUE),
    latentScore_p95 = quantile(LatentScore_log1p, 0.95, na.rm=TRUE),
    latIII_score_p95 = quantile(LatIIIScore_log1p, 0.95, na.rm=TRUE),
    mean_latentUMI_pos = ifelse(sum(LatentTotal_UMI > 0, na.rm=TRUE) > 0,
                               mean(LatentTotal_UMI[LatentTotal_UMI > 0], na.rm=TRUE),
                               NA_real_),
    stringsAsFactors = FALSE
  ) %>% arrange(sample)

write.csv(qc_latent, "GSE189141_latent_QC_v2.csv", row.names=FALSE)

cat("\n=== Latent QC v2 (better summaries) ===\n")
print(qc_latent)
cat("\nWrote: GSE189141_latent_QC_v2.csv\n")

# 3) Per-gene detection for viral latent genes (so we can label latency programs)
latent_genes <- c("EBNA-1","EBNA-2","EBNA-LP","LMP-1","LMP-2A","LMP-2B")

# We did not store per-gene UMIs in the state table; so we approximate detection via UMI buckets:
# We'll instead report how many cells have LatentTotal_UMI>=1 and LatencyIII_UMI>=1 etc (already above).
# If you want per-gene detection, we can compute it from the MTX directly next.

