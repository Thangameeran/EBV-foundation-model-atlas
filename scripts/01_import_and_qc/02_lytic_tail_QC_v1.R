suppressPackageStartupMessages({ library(dplyr) })

df <- read.csv("GSE189141_all8_scores_v1.csv")

qc2 <- df %>%
  group_by(sample) %>%
  summarise(
    n_cells = n(),
    frac_lytic_nonzero = mean(LyticScore_v1 > 0, na.rm=TRUE),
    lytic_p95 = quantile(LyticScore_v1, 0.95, na.rm=TRUE),
    lytic_p99 = quantile(LyticScore_v1, 0.99, na.rm=TRUE),
    lytic_mean_nonzero = ifelse(sum(LyticScore_v1 > 0) > 0,
                               mean(LyticScore_v1[LyticScore_v1 > 0], na.rm=TRUE),
                               NA_real_),
    inflam_median = median(InflamAP_v1, na.rm=TRUE)
  ) %>% arrange(sample)

write.csv(qc2, "GSE189141_all8_QC_tail_v1.csv", row.names=FALSE)
print(qc2)

# Save “lytic-high” cells (top 0.5%) per sample for later inspection
top <- df %>%
  group_by(sample) %>%
  mutate(thr = quantile(LyticScore_v1, 0.995, na.rm=TRUE)) %>%
  filter(LyticScore_v1 >= thr & LyticScore_v1 > 0) %>%
  arrange(sample, desc(LyticScore_v1))

write.csv(top, "GSE189141_lytic_high_cells_top0.5pct.csv", row.names=FALSE)
cat("\nWrote: GSE189141_all8_QC_tail_v1.csv\n")
cat("Wrote: GSE189141_lytic_high_cells_top0.5pct.csv\n")
