suppressPackageStartupMessages(library(dplyr))

x <- read.csv("GSE189141_state_axes_v2.csv")

# Define simple, defensible state labels (UMI-based, not arbitrary scores)
x <- x %>%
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

# Per-sample state composition
qc_states <- x %>%
  group_by(sample, EBV_state) %>%
  summarise(n = n(), .groups="drop") %>%
  group_by(sample) %>%
  mutate(frac = n / sum(n)) %>%
  arrange(sample, desc(n))

write.csv(qc_states, "GSE189141_state_composition_v2.csv", row.names=FALSE)
write.csv(x %>% select(sample, cell, EBV_state, latent_pos, lytic_pos, lytic_strict,
                       IE_UMI, TotalLytic_UMI, LatentTotal_UMI, LatencyIII_UMI, LatencyI_UMI,
                       Host_NFKB, Host_MYC, Host_IL6JAKSTAT3, Host_E2F, Host_G2M,
                       InflamAP_v1),
          "GSE189141_cell_states_v2.csv", row.names=FALSE)

cat("Wrote:\n  GSE189141_state_composition_v2.csv\n  GSE189141_cell_states_v2.csv\n\n")
cat("Top lines of state composition:\n")
print(head(qc_states, 30))
