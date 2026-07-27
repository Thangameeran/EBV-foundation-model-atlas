required_pkgs <- c("msigdbr", "dplyr", "readr", "tibble", "stringr")
to_install <- required_pkgs[!vapply(required_pkgs, requireNamespace, logical(1), quietly = TRUE)]
if (length(to_install) > 0) {
  install.packages(to_install, repos = "https://cloud.r-project.org")
}

suppressPackageStartupMessages({
  library(msigdbr)
  library(dplyr)
  library(readr)
  library(tibble)
  library(stringr)
})

root <- "/media/user/新增磁碟區/EBV_virtualcell"
outdir <- file.path(root, "condition_time_benchmarking", "step9_database_gene_sets")
dir.create(outdir, recursive = TRUE, showWarnings = FALSE)

# Step 9A: define a scientifically defensible pathway manifest
manifest <- tribble(
  ~concept_label,                     ~source_collection, ~gs_name,
  "Interferon_antiviral",             "H",                "HALLMARK_INTERFERON_ALPHA_RESPONSE",
  "Inflammatory_NFkB",                "H",                "HALLMARK_TNFA_SIGNALING_VIA_NFKB",
  "Signaling_Survival_PI3K_AKT",      "H",                "HALLMARK_PI3K_AKT_MTOR_SIGNALING",
  "Stress_apoptosis",                 "H",                "HALLMARK_APOPTOSIS",
  "Metabolic_reprogramming_glycolysis","H",               "HALLMARK_GLYCOLYSIS",
  "Metabolic_reprogramming_OXPHOS",   "H",                "HALLMARK_OXIDATIVE_PHOSPHORYLATION",
  "Metabolic_reprogramming_hypoxia",  "H",                "HALLMARK_HYPOXIA",
  "Epigenetic_reprogramming",         "C2:CP:REACTOME",   "REACTOME_CHROMATIN_ORGANIZATION",
  "Immune_evasion_proxy_MHC_I",       "C2:CP:REACTOME",   "REACTOME_CLASS_I_MHC_MEDIATED_ANTIGEN_PROCESSING_PRESENTATION",
  "Immune_evasion_proxy_antigen_presentation","C5:GO:BP","GOBP_ANTIGEN_PROCESSING_AND_PRESENTATION",
  "RAB_protein_activation",           "C2:CP:REACTOME",   "REACTOME_RAB_REGULATION_OF_TRAFFICKING",
  "RAB_signal_transduction",          "C5:GO:BP",         "GOBP_REGULATION_OF_RAB_PROTEIN_SIGNAL_TRANSDUCTION"
)

# Pull official human gene sets from MSigDB via msigdbr
msig_all <- msigdbr(species = "Homo sapiens")

selected <- msig_all %>%
  filter(gs_name %in% manifest$gs_name) %>%
  mutate(
    source_collection = case_when(
      gs_collection == "H" ~ "H",
      gs_collection == "C2" & gs_subcollection == "CP:REACTOME" ~ "C2:CP:REACTOME",
      gs_collection == "C5" & gs_subcollection == "GO:BP" ~ "C5:GO:BP",
      TRUE ~ paste0(gs_collection, ifelse(is.na(gs_subcollection), "", paste0(":", gs_subcollection)))
    )
  ) %>%
  select(gs_name, gene_symbol, ncbi_gene, ensembl_gene, gs_collection, gs_subcollection, source_collection) %>%
  distinct()

manifest_check <- manifest %>%
  left_join(
    selected %>%
      count(gs_name, name = "n_genes_found"),
    by = "gs_name"
  ) %>%
  mutate(
    n_genes_found = ifelse(is.na(n_genes_found), 0L, n_genes_found),
    found = n_genes_found > 0
  )

if (any(!manifest_check$found)) {
  warning("Some requested gene sets were not found:\n",
          paste(manifest_check$gs_name[!manifest_check$found], collapse = "\n"))
}

gene_membership <- manifest %>%
  inner_join(selected, by = c("gs_name", "source_collection")) %>%
  arrange(concept_label, gs_name, gene_symbol)

gene_set_sizes <- gene_membership %>%
  count(concept_label, gs_name, source_collection, name = "n_genes") %>%
  arrange(concept_label, gs_name)

# write outputs
write_tsv(manifest, file.path(outdir, "step9_pathway_manifest.tsv"))
write_tsv(manifest_check, file.path(outdir, "step9_pathway_manifest_check.tsv"))
write_tsv(gene_membership, file.path(outdir, "step9_database_gene_membership.tsv"))
write_tsv(gene_set_sizes, file.path(outdir, "step9_database_gene_set_sizes.tsv"))

cat("DONE\n")
cat("MANIFEST\t", file.path(outdir, "step9_pathway_manifest.tsv"), "\n", sep = "")
cat("MANIFEST_CHECK\t", file.path(outdir, "step9_pathway_manifest_check.tsv"), "\n", sep = "")
cat("GENE_MEMBERSHIP\t", file.path(outdir, "step9_database_gene_membership.tsv"), "\n", sep = "")
cat("GENE_SET_SIZES\t", file.path(outdir, "step9_database_gene_set_sizes.tsv"), "\n", sep = "")
cat("\n=== MANIFEST CHECK ===\n")
print(manifest_check, n = Inf)
cat("\n=== GENE SET SIZES ===\n")
print(gene_set_sizes, n = Inf)
