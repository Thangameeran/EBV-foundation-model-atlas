suppressPackageStartupMessages(library(dplyr))

x <- read.csv("GSE189141_state_axes_v2.csv")

qc <- x %>%
  group_by(sample) %>%
  summarise(
    n_cells = n(),

    # lytic
    frac_strict1 = mean(strict1, na.rm=TRUE),
    frac_strict2 = mean(strict2, na.rm=TRUE),
    IE_p99 = quantile(IE_UMI, 0.99, na.rm=TRUE),
    TotalLytic_p99 = quantile(TotalLytic_UMI, 0.99, na.rm=TRUE),

    # latent
    frac_latent_ge1 = mean(LatentTotal_UMI >= 1, na.rm=TRUE),
    frac_latIII_ge1 = mean(LatencyIII_UMI >= 1, na.rm=TRUE),
    frac_latI_ge1   = mean(LatencyI_UMI >= 1, na.rm=TRUE),
    latentUMI_p99 = quantile(LatentTotal_UMI, 0.99, na.rm=TRUE),
    mean_latentUMI_pos = ifelse(sum(LatentTotal_UMI > 0, na.rm=TRUE) > 0,
                               mean(LatentTotal_UMI[LatentTotal_UMI > 0], na.rm=TRUE),
                               NA_real_),

    # host programs (now distinct)
    NFKB_median = median(Host_NFKB, na.rm=TRUE),
    MYC_median  = median(Host_MYC,  na.rm=TRUE),
    IL6_median  = median(Host_IL6JAKSTAT3, na.rm=TRUE),
    E2F_median  = median(Host_E2F, na.rm=TRUE),
    G2M_median  = median(Host_G2M, na.rm=TRUE)
  ) %>% arrange(sample)

write.csv(qc, "GSE189141_axes_QC_v2.csv", row.names=FALSE)
print(qc)
cat("\nWrote: GSE189141_axes_QC_v2.csv\n")
