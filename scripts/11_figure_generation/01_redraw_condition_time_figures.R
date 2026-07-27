required_pkgs <- c(
  "dplyr", "readr", "tibble", "tidyr", "stringr", "forcats",
  "ggplot2", "ggrepel", "patchwork", "purrr", "scales"
)

to_install <- required_pkgs[!vapply(required_pkgs, requireNamespace, logical(1), quietly = TRUE)]
if (length(to_install) > 0) {
  install.packages(to_install, repos = "https://cloud.r-project.org")
}

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(tibble)
  library(tidyr)
  library(stringr)
  library(forcats)
  library(ggplot2)
  library(ggrepel)
  library(patchwork)
  library(purrr)
  library(scales)
})

root <- "/media/user/新增磁碟區/EBV_virtualcell"
base_dir <- file.path(root, "condition_time_benchmarking")
outdir <- file.path(base_dir, "redesigned_all_figures")
dir.create(outdir, recursive = TRUE, showWarnings = FALSE)

# -----------------------------
# Global theme
# -----------------------------
theme_set(
  theme_bw(base_size = 14) +
    theme(
      plot.title = element_text(face = "bold", hjust = 0.5),
      plot.subtitle = element_text(hjust = 0.5),
      panel.grid.minor = element_blank(),
      strip.background = element_rect(fill = "grey95", colour = "grey70"),
      strip.text = element_text(face = "bold"),
      legend.title = element_text(face = "bold"),
      axis.title = element_text(face = "bold"),
      plot.margin = margin(10, 14, 10, 14)
    )
)

# -----------------------------
# Helper functions
# -----------------------------
save_plot <- function(p, stem, width = 10, height = 7) {
  ggsave(file.path(outdir, paste0(stem, ".png")), p, width = width, height = height, dpi = 300, bg = "white")
  ggsave(file.path(outdir, paste0(stem, ".pdf")), p, width = width, height = height, bg = "white")
}

safe_read <- function(path) {
  if (!file.exists(path)) return(NULL)
  readr::read_tsv(path, show_col_types = FALSE)
}

msg_skip <- function(step, reason = "") {
  message(sprintf("Skipping %s %s", step, reason))
}

short_sample <- function(x) {
  x %>%
    str_replace("^GSE\\d+__", "") %>%
    str_replace("^GSM\\d+_", "") %>%
    str_replace("_HT_24h_rep2$", "_HT24_rep2") %>%
    str_replace("_HT_24h$", "_HT24") %>%
    str_replace("_HT_48h$", "_HT48") %>%
    str_replace("_HT_72h$", "_HT72") %>%
    str_replace("_MeOH_24h$", "_MeOH24") %>%
    str_replace("_Ig_24h$", "_Ig24") %>%
    str_replace("_UT$", "_UT")
}

wrap_label <- function(x, width = 24) {
  stringr::str_wrap(str_replace_all(x, "_", " "), width = width)
}

first_match <- function(nms, patterns) {
  hits <- nms[Reduce(`|`, lapply(patterns, function(p) str_detect(tolower(nms), p)))]
  if (length(hits) == 0) return(NA_character_)
  hits[1]
}

make_context <- function(x) {
  case_when(
    str_detect(x, "P3") ~ "P3",
    str_detect(x, "Akata") ~ "Akata",
    str_detect(x, "B958") ~ "B958",
    TRUE ~ "Other"
  )
}

shape_map_dpi <- c("0" = 16, "2" = 15, "5" = 17, "8" = 18)
shape_map_time <- c("0 h" = 16, "24 h" = 15, "48 h" = 17, "72 h" = 18)

# =============================
# STEP 2
# =============================
{
  step_dir <- file.path(base_dir, "step2_gse189141_timecourse_ordering")
  s2 <- safe_read(file.path(step_dir, "step2_gse189141_sample_pca.tsv"))

  if (is.null(s2)) {
    msg_skip("Step 2", "- missing sample PCA table")
  } else {
    s2 <- s2 %>%
      mutate(
        dpi = factor(as.character(dpi), levels = c("0", "2", "5", "8")),
        label = paste0(donor, "_", dpi)
      ) %>%
      arrange(donor, dpi)

    seg2 <- s2 %>%
      group_by(donor) %>%
      arrange(dpi, .by_group = TRUE) %>%
      mutate(PC1_next = lead(PC1), PC2_next = lead(PC2)) %>%
      filter(!is.na(PC1_next))

    p2 <- ggplot(s2, aes(PC1, PC2, colour = donor)) +
      geom_segment(
        data = seg2,
        aes(x = PC1, y = PC2, xend = PC1_next, yend = PC2_next),
        linewidth = 1,
        arrow = arrow(length = unit(0.16, "cm"), type = "closed"),
        show.legend = FALSE
      ) +
      geom_point(aes(shape = dpi), size = 4) +
      geom_text_repel(aes(label = label), size = 4, max.overlaps = Inf, box.padding = 0.4, point.padding = 0.2, show.legend = FALSE) +
      facet_wrap(~ donor, nrow = 1) +
      scale_shape_manual(values = shape_map_dpi) +
      labs(
        title = "Step 2. GSE189141 sample-centroid ordering in frozen scGPT space",
        subtitle = "Redesigned to reduce label overlap",
        x = "PC1",
        y = "PC2",
        colour = "Donor",
        shape = "dpi"
      ) +
      theme(legend.position = "bottom")

    save_plot(p2, "step2_redesigned", width = 12, height = 6)
  }
}

# =============================
# STEP 3
# =============================
{
  step2_dir <- file.path(base_dir, "step2_gse189141_timecourse_ordering")
  step3_dir <- file.path(base_dir, "step3_gse189141_response_direction_consistency")

  s2 <- safe_read(file.path(step2_dir, "step2_gse189141_sample_pca.tsv"))
  s3sum <- safe_read(file.path(step3_dir, "step3_response_direction_cosine.tsv"))
  s3pca <- safe_read(file.path(step3_dir, "step3_response_direction_pca2d.tsv"))

  if (is.null(s2) || is.null(s3sum)) {
    msg_skip("Step 3", "- missing required tables")
  } else {
    s2 <- s2 %>%
      mutate(
        dpi = factor(as.character(dpi), levels = c("0", "2", "5", "8")),
        label = paste0(donor, "_", dpi)
      ) %>%
      arrange(donor, dpi)

    seg3 <- s2 %>%
      group_by(donor) %>%
      arrange(dpi, .by_group = TRUE) %>%
      mutate(
        PC1_next = lead(PC1),
        PC2_next = lead(PC2),
        step_lab = paste0(dpi, "→", lead(dpi))
      ) %>%
      filter(!is.na(PC1_next))

    p3a <- ggplot(s2, aes(PC1, PC2, colour = donor)) +
      geom_segment(
        data = seg3,
        aes(x = PC1, y = PC2, xend = PC1_next, yend = PC2_next),
        linewidth = 1.2,
        arrow = arrow(length = unit(0.18, "cm"), type = "closed"),
        show.legend = FALSE
      ) +
      geom_point(size = 4) +
      geom_text_repel(aes(label = label), size = 4, max.overlaps = Inf, box.padding = 0.45, point.padding = 0.2, show.legend = FALSE) +
      labs(
        title = "Step 3A. Donor trajectories in PCA space",
        x = "PC1", y = "PC2", colour = "Donor"
      ) +
      theme(legend.position = "bottom")

    cos_df <- s3sum %>%
      transmute(
        comparison = str_replace_all(comparison, "_", " "),
        full_embedding = cosine_similarity_TX1241_vs_TX1242
      )

    if (!is.null(s3pca) && "cosine_similarity_PCA2D_TX1241_vs_TX1242" %in% names(s3pca)) {
      cos_df <- cos_df %>%
        left_join(
          s3pca %>%
            transmute(
              comparison = str_replace_all(comparison, "_", " "),
              pca2d = cosine_similarity_PCA2D_TX1241_vs_TX1242
            ),
          by = "comparison"
        )
    } else {
      cos_df$pca2d <- NA_real_
    }

    p3b <- ggplot(cos_df, aes(x = fct_inorder(comparison), y = full_embedding)) +
      geom_col(fill = "#4C78A8", width = 0.7) +
      geom_point(aes(y = pca2d), colour = "#F58518", size = 3, na.rm = TRUE) +
      geom_text(aes(label = sprintf("%.2f", full_embedding)), vjust = -0.5, size = 4) +
      geom_text(aes(y = pca2d, label = sprintf("%.2f", pca2d)), vjust = -1.2, colour = "#F58518", size = 3.5, na.rm = TRUE) +
      scale_y_continuous(limits = c(0, 1.08)) +
      labs(
        title = "Step 3B. Response-direction consistency across donors",
        subtitle = "Bars = full embedding cosine similarity; orange points = PCA2D cosine similarity",
        x = "Comparison",
        y = "Cosine similarity"
      ) +
      theme(axis.text.x = element_text(angle = 25, hjust = 1))

    p3 <- p3a / p3b + plot_layout(heights = c(1.2, 1))
    save_plot(p3, "step3_redesigned", width = 11, height = 11)
  }
}

# =============================
# STEP 4
# =============================
{
  step_dir <- file.path(base_dir, "step4_gse272763_control_sanity")
  s4 <- safe_read(file.path(step_dir, "step4_gse272763_sample_centroids.tsv"))

  if (is.null(s4)) {
    msg_skip("Step 4", "- missing sample centroid table")
  } else {
    s4 <- s4 %>%
      mutate(
        context = make_context(sample_unit),
        label = short_sample(sample_unit),
        time_clean = factor(time_clean, levels = c("0 h", "24 h", "48 h", "72 h")),
        group_clean = factor(group_clean, levels = c("UT", "MeOH", "HT", "Ig"))
      )

    p4 <- ggplot(s4, aes(PC1, PC2, colour = group_clean, shape = time_clean)) +
      geom_point(size = 4) +
      geom_text_repel(aes(label = label), size = 3.7, max.overlaps = Inf, box.padding = 0.4, point.padding = 0.2, show.legend = FALSE) +
      facet_wrap(~ context, scales = "free", nrow = 1) +
      scale_shape_manual(values = shape_map_time) +
      labs(
        title = "Step 4. GSE272763 control/treatment sanity check in frozen scGPT space",
        subtitle = "Facetted by biological context to reduce clutter",
        x = "PC1",
        y = "PC2",
        colour = "Group",
        shape = "Time"
      ) +
      theme(legend.position = "bottom")

    save_plot(p4, "step4_redesigned", width = 15, height = 6)
  }
}

# =============================
# STEP 5
# =============================
{
  step_dir <- file.path(base_dir, "step5_gse272763_P3_ordering_and_control")
  s5 <- safe_read(file.path(step_dir, "step5_p3_sample_centroids.tsv"))

  if (is.null(s5)) {
    msg_skip("Step 5", "- missing P3 sample centroid table")
  } else {
    s5 <- s5 %>%
      mutate(
        sample_label = case_when(
          str_detect(sample_unit, "P3_UT") ~ "P3_UT",
          str_detect(sample_unit, "P3_MeOH_24h") ~ "P3_MeOH_24h",
          str_detect(sample_unit, "P3_HT_24h_rep2") ~ "P3_HT_24h_rep2",
          str_detect(sample_unit, "P3_HT_24h") ~ "P3_HT_24h",
          str_detect(sample_unit, "P3_HT_48h") ~ "P3_HT_48h",
          str_detect(sample_unit, "P3_HT_72h") ~ "P3_HT_72h",
          TRUE ~ short_sample(sample_unit)
        ),
        group_clean = factor(group_clean, levels = c("UT", "MeOH", "HT")),
        time_clean = factor(time_clean, levels = c("0 h", "24 h", "48 h", "72 h"))
      )

    main_path <- s5 %>%
      filter(sample_label %in% c("P3_UT", "P3_HT_24h", "P3_HT_48h", "P3_HT_72h")) %>%
      mutate(ord = factor(sample_label, levels = c("P3_UT", "P3_HT_24h", "P3_HT_48h", "P3_HT_72h"))) %>%
      arrange(ord)

    rep_path <- s5 %>%
      filter(sample_label %in% c("P3_UT", "P3_HT_24h_rep2")) %>%
      mutate(ord = factor(sample_label, levels = c("P3_UT", "P3_HT_24h_rep2"))) %>%
      arrange(ord)

    p5 <- ggplot(s5, aes(PC1, PC2)) +
      geom_path(data = main_path, aes(group = 1), colour = "grey45", linewidth = 1.1,
                arrow = arrow(length = unit(0.16, "cm"), type = "closed")) +
      geom_path(data = rep_path, aes(group = 1), colour = "grey55", linewidth = 1, linetype = "dashed",
                arrow = arrow(length = unit(0.14, "cm"), type = "closed")) +
      geom_point(aes(colour = group_clean, shape = time_clean), size = 4.5) +
      geom_text_repel(aes(label = sample_label), size = 4, max.overlaps = Inf, box.padding = 0.45, point.padding = 0.2, show.legend = FALSE) +
      scale_shape_manual(values = shape_map_time) +
      labs(
        title = "Step 5. P3-only control/treatment structure in frozen scGPT space",
        subtitle = "Solid path = main HT trajectory; dashed path = alternate HT24 replicate",
        x = "PC1",
        y = "PC2",
        colour = "Group",
        shape = "Time"
      ) +
      theme(legend.position = "bottom")

    save_plot(p5, "step5_redesigned", width = 10, height = 8)
  }
}

# =============================
# STEP 6
# =============================
{
  step_dir <- file.path(base_dir, "step6_p3_treatment_trajectory_quantification")
  s6 <- safe_read(file.path(step_dir, "step6_p3_distance_from_UT.tsv"))

  if (is.null(s6)) {
    msg_skip("Step 6", "- missing distance table")
  } else {
    s6_long <- s6 %>%
      pivot_longer(
        cols = c(euclidean_from_UT, cosine_distance_from_UT),
        names_to = "metric",
        values_to = "distance"
      ) %>%
      mutate(
        metric = recode(
          metric,
          euclidean_from_UT = "Euclidean distance from UT",
          cosine_distance_from_UT = "Cosine distance from UT"
        ),
        state = factor(state, levels = c("UT", "MeOH_24h", "HT24_mean", "HT48", "HT72"))
      )

    p6 <- ggplot(s6_long, aes(state, distance, group = 1)) +
      geom_line(linewidth = 1) +
      geom_point(size = 3) +
      geom_text(aes(label = sprintf("%.3f", distance)), vjust = -0.6, size = 4) +
      facet_wrap(~ metric, scales = "free_y", nrow = 1) +
      labs(
        title = "Step 6. P3 treatment trajectory relative to UT",
        subtitle = "Redesigned with direct values and more spacing",
        x = NULL,
        y = "Distance"
      ) +
      theme(axis.text.x = element_text(angle = 25, hjust = 1))

    save_plot(p6, "step6_redesigned", width = 14, height = 6)
  }
}

# =============================
# STEP 7
# =============================
{
  step_dir <- file.path(base_dir, "step7_gse189141_cross_donor_timepoint_classification")
  s7dist <- safe_read(file.path(step_dir, "step7_gse189141_cross_donor_distance_table.tsv"))

  if (is.null(s7dist)) {
    msg_skip("Step 7", "- missing distance table")
  } else {
    nms <- names(s7dist)
    train_col <- first_match(nms, c("train_donor"))
    test_col  <- first_match(nms, c("test_sample"))
    actual_col <- first_match(nms, c("actual_dpi"))
    ref_col   <- first_match(nms, c("ref.*dpi", "reference.*dpi"))
    dist_col  <- first_match(nms, c("euclidean"))

    if (any(is.na(c(train_col, test_col, ref_col, dist_col)))) {
      msg_skip("Step 7", "- could not detect required columns in distance table")
    } else {
      s7p <- s7dist %>%
        transmute(
          train_donor = .data[[train_col]],
          test_sample = .data[[test_col]],
          actual_dpi = if (!is.na(actual_col)) .data[[actual_col]] else NA,
          ref_dpi = .data[[ref_col]],
          distance = .data[[dist_col]]
        ) %>%
        mutate(
          test_label = ifelse(
            is.na(actual_dpi),
            short_sample(test_sample),
            paste0(short_sample(test_sample), " (", actual_dpi, " dpi)")
          ),
          ref_dpi = factor(ref_dpi, levels = c(0, 2, 5, 8))
        )

      p7 <- ggplot(s7p, aes(ref_dpi, fct_rev(test_label), fill = distance)) +
        geom_tile(colour = "white") +
        geom_text(aes(label = sprintf("%.3f", distance)), size = 4) +
        scale_fill_viridis_c(name = "Euclidean\ndistance") +
        facet_wrap(~ train_donor, nrow = 1) +
        labs(
          title = "Step 7. Cross-donor GSE189141 timepoint recognition",
          subtitle = "Heatmaps redesigned to remove legend overlap",
          x = "Reference dpi",
          y = "Test sample"
        ) +
        theme(legend.position = "right")

      save_plot(p7, "step7_redesigned", width = 16, height = 7)
    }
  }
}

# =============================
# STEP 8
# =============================
{
  step_dir <- file.path(base_dir, "step8_gse189141_pathway_alignment")
  s8scores <- safe_read(file.path(step_dir, "step8_gse189141_program_scores.tsv"))
  s8corr   <- safe_read(file.path(step_dir, "step8_gse189141_program_correlations.tsv"))

  if (is.null(s8scores) || is.null(s8corr)) {
    msg_skip("Step 8", "- missing scores or correlation table")
  } else {
    nms_sc <- names(s8scores)
    nms_co <- names(s8corr)

    program_col <- first_match(nms_sc, c("^program$", "concept"))
    donor_col   <- first_match(nms_sc, c("donor"))
    dpi_col     <- first_match(nms_sc, c("^dpi$"))
    score_col   <- first_match(nms_sc, c("program_score$", "^score$"))

    corr_program_col <- first_match(nms_co, c("^program$", "concept"))
    rho_col          <- first_match(nms_co, c("spearman"))
    gene_col         <- first_match(nms_co, c("n_genes"))

    if (any(is.na(c(program_col, donor_col, dpi_col, score_col, corr_program_col, rho_col, gene_col)))) {
      msg_skip("Step 8", "- could not detect expected columns")
    } else {
      score_df <- s8scores %>%
        transmute(
          program = .data[[program_col]],
          donor = .data[[donor_col]],
          dpi = .data[[dpi_col]],
          score = .data[[score_col]]
        )

      corr_df <- s8corr %>%
        transmute(
          program = .data[[corr_program_col]],
          rho = .data[[rho_col]],
          n_genes = .data[[gene_col]]
        )

      facet_df <- corr_df %>%
        mutate(facet_label = paste0(program, "\n", "rho=", sprintf("%.2f", rho), ", genes=", n_genes))

      score_df <- score_df %>%
        left_join(facet_df, by = "program")

      p8 <- ggplot(score_df, aes(dpi, score, colour = donor, group = donor)) +
        geom_line(linewidth = 1) +
        geom_point(size = 2.7) +
        facet_wrap(~ facet_label, scales = "free_y", ncol = 2) +
        labs(
          title = "Step 8. GSE189141 pathway-response alignment in frozen scGPT framework",
          subtitle = "Point labels removed to improve readability",
          x = "dpi",
          y = "Program score",
          colour = "Donor"
        ) +
        theme(legend.position = "bottom")

      save_plot(p8, "step8_redesigned", width = 12, height = 16)
    }
  }
}

# =============================
# STEP 9
# =============================
# Step 9 did not generate a figure; nothing to redraw.

# =============================
# STEP 10A and 10B
# =============================
{
  step_dir <- file.path(base_dir, "step10_gse189141_database_pathway_scoring")
  s10scores <- safe_read(file.path(step_dir, "step10_gse189141_database_pathway_scores.tsv"))
  s10corr   <- safe_read(file.path(step_dir, "step10_gse189141_database_pathway_correlations.tsv"))

  if (is.null(s10scores) || is.null(s10corr)) {
    msg_skip("Step 10", "- missing scores or correlation table")
  } else {
    # Correlation barplot
    corr_df <- s10corr %>%
      mutate(concept_wrap = wrap_label(concept_label, width = 26)) %>%
      arrange(spearman_vs_dpi)

    p10a <- ggplot(corr_df, aes(x = fct_reorder(concept_wrap, spearman_vs_dpi), y = spearman_vs_dpi)) +
      geom_col(fill = "grey40") +
      coord_flip() +
      labs(
        title = "Step 10A. Database-derived pathway alignment with dpi in GSE189141",
        x = "Pathway concept",
        y = "Spearman correlation with dpi"
      )

    save_plot(p10a, "step10A_redesigned", width = 11, height = 8.5)

    # Trajectory faceting
    nms <- names(s10scores)
    donor_col <- first_match(nms, c("donor"))
    dpi_col   <- first_match(nms, c("^dpi$"))
    concept_col <- first_match(nms, c("concept_label"))
    score_col <- first_match(nms, c("sample_level_pathway_score", "pathway_score", "^score$"))

    if (any(is.na(c(donor_col, dpi_col, concept_col, score_col)))) {
      msg_skip("Step 10B", "- could not detect expected columns")
    } else {
      s10plot <- s10scores %>%
        transmute(
          donor = .data[[donor_col]],
          dpi = .data[[dpi_col]],
          concept_label = .data[[concept_col]],
          score = .data[[score_col]]
        ) %>%
        left_join(
          s10corr %>%
            transmute(
              concept_label,
              rho = spearman_vs_dpi,
              n_genes = n_genes_present_in_matrix
            ),
          by = "concept_label"
        ) %>%
        mutate(
          facet_label = paste0(concept_label, "\n", "rho=", sprintf("%.2f", rho), ", genes=", n_genes)
        )

      p10b <- ggplot(s10plot, aes(dpi, score, colour = donor, group = donor)) +
        geom_line(linewidth = 0.9) +
        geom_point(size = 2.2) +
        facet_wrap(~ facet_label, scales = "free_y", ncol = 4) +
        labs(
          title = "Step 10B. Database-derived pathway trajectories across dpi in GSE189141",
          subtitle = "Labels simplified; pathways shown as clean facetted trajectories",
          x = "dpi",
          y = "Sample-level pathway score",
          colour = "Donor"
        ) +
        theme(
          legend.position = "right",
          strip.text = element_text(size = 9)
        )

      save_plot(p10b, "step10B_redesigned", width = 16, height = 13)
    }
  }
}

# =============================
# STEP 11
# =============================
{
  step_dir <- file.path(base_dir, "step11_gse272763_P3_database_pathway_scoring")
  s11delta <- safe_read(file.path(step_dir, "step11_gse272763_P3_database_pathway_delta_from_UT.tsv"))

  if (is.null(s11delta)) {
    msg_skip("Step 11", "- missing delta table")
  } else {
    s11delta <- s11delta %>%
      mutate(
        sample_label = factor(
          sample_label,
          levels = c("P3_UT", "P3_MeOH_24h", "P3_HT_24h", "P3_HT_24h_rep2", "P3_HT_48h", "P3_HT_72h")
        ),
        concept_wrap = wrap_label(concept_label, width = 28)
      )

    p11 <- ggplot(s11delta, aes(sample_label, delta_from_UT, group = 1)) +
      geom_hline(yintercept = 0, linetype = "dashed", colour = "grey50") +
      geom_line(linewidth = 0.9, colour = "#4C78A8") +
      geom_point(size = 2.5, colour = "#4C78A8") +
      facet_wrap(~ concept_wrap, scales = "free_y", ncol = 4) +
      labs(
        title = "Step 11. P3 database-derived pathway shifts from UT",
        subtitle = "Facetted by pathway concept",
        x = NULL,
        y = "Delta from UT"
      ) +
      theme(
        axis.text.x = element_text(angle = 35, hjust = 1),
        strip.text = element_text(size = 9)
      )

    save_plot(p11, "step11_redesigned", width = 16, height = 13)
  }
}

# =============================
# STEP 12
# =============================
{
  step_dir <- file.path(base_dir, "step12_gse272763_P3_pathway_priority_summary")
  s12 <- safe_read(file.path(step_dir, "step12_gse272763_P3_pathway_priority_summary.tsv"))

  if (is.null(s12)) {
    msg_skip("Step 12", "- missing summary table")
  } else {
    s12 <- s12 %>%
      mutate(concept_wrap = wrap_label(concept_label, width = 28))

    p12a <- ggplot(s12, aes(x = fct_reorder(concept_wrap, mean_abs_ht_delta), y = mean_abs_ht_delta, fill = meoh_smaller_than_mean_ht)) +
      geom_col() +
      coord_flip() +
      labs(
        title = "Step 12A. P3 pathway ranking by mean absolute HT shift from UT",
        x = "Pathway concept",
        y = "Mean absolute HT shift from UT",
        fill = "MeOH smaller\nthan mean HT"
      )

    p12b <- ggplot(s12, aes(x = fct_reorder(concept_wrap, ht24_rep_discordance), y = ht24_rep_discordance)) +
      geom_col(fill = "grey45") +
      coord_flip() +
      labs(
        title = "Step 12B. HT24 replicate discordance by pathway",
        x = "Pathway concept",
        y = "Absolute difference between HT24 replicates"
      )

    save_plot(p12a, "step12A_redesigned", width = 11, height = 8.5)
    save_plot(p12b, "step12B_redesigned", width = 11, height = 8.5)
  }
}

# =============================
# STEP 13
# =============================
{
  step_dir <- file.path(base_dir, "step13_gse272763_P3_late_response_ranking")
  s13 <- safe_read(file.path(step_dir, "step13_gse272763_P3_late_response_ranking.tsv"))

  if (is.null(s13)) {
    msg_skip("Step 13", "- missing late response table")
  } else {
    s13 <- s13 %>%
      mutate(concept_wrap = wrap_label(concept_label, width = 28))

    p13a <- ggplot(s13, aes(x = fct_reorder(concept_wrap, robust_late_score), y = robust_late_score, fill = meoh_smaller_than_late)) +
      geom_col() +
      coord_flip() +
      labs(
        title = "Step 13A. Robust late-response ranking in P3",
        x = "Pathway concept",
        y = "Robust late-response score",
        fill = "MeOH smaller\nthan late response"
      )

    p13b <- ggplot(s13, aes(ht48_delta, ht72_delta)) +
      geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = "grey50") +
      geom_point(aes(colour = meoh_smaller_than_late), size = 3.5) +
      geom_text_repel(aes(label = concept_wrap), size = 3.6, max.overlaps = Inf) +
      labs(
        title = "Step 13B. HT48 vs HT72 pathway consistency",
        x = "HT48 delta",
        y = "HT72 delta",
        colour = "MeOH smaller\nthan late response"
      )

    save_plot(p13a, "step13A_redesigned", width = 11, height = 8.5)
    save_plot(p13b, "step13B_redesigned", width = 10, height = 8)
  }
}

# =============================
# STEP 14
# =============================
{
  step_dir <- file.path(base_dir, "step14_gse272763_response_vector_transfer")
  s14 <- safe_read(file.path(step_dir, "step14_response_vector_transfer_summary.tsv"))

  if (is.null(s14)) {
    msg_skip("Step 14", "- missing response vector summary")
  } else {
    p14a <- ggplot(s14, aes(x = fct_reorder(comparison, cosine_similarity), y = cosine_similarity)) +
      geom_col(fill = "#4C78A8") +
      geom_hline(yintercept = 0, linetype = "dashed") +
      coord_flip() +
      labs(
        title = "Step 14A. Response-vector transfer summary",
        x = "Comparison",
        y = "Cosine similarity"
      )

    norms14 <- s14 %>%
      pivot_longer(cols = c(reference_norm, query_norm), names_to = "vector_type", values_to = "norm")

    p14b <- ggplot(norms14, aes(x = comparison, y = norm, colour = vector_type, group = vector_type)) +
      geom_line(linewidth = 0.8, position = position_dodge(width = 0.2)) +
      geom_point(size = 3, position = position_dodge(width = 0.2)) +
      labs(
        title = "Step 14B. Reference/query vector magnitudes",
        x = "Comparison",
        y = "Vector norm",
        colour = "Vector type"
      ) +
      theme(axis.text.x = element_text(angle = 30, hjust = 1))

    p14 <- p14a / p14b
    save_plot(p14, "step14_redesigned", width = 12, height = 10)
  }
}

# =============================
# STEP 15
# =============================
{
  step_dir <- file.path(base_dir, "step15_gse272763_heldout_response_state_classification")
  s15pred <- safe_read(file.path(step_dir, "step15_predictions.tsv"))
  s15sum  <- safe_read(file.path(step_dir, "step15_accuracy_summary.tsv"))

  if (is.null(s15pred) || is.null(s15sum)) {
    msg_skip("Step 15", "- missing prediction or summary table")
  } else {
    # Euclidean confusion
    levs <- sort(unique(c(s15pred$actual_state, s15pred$pred_state_euclidean, s15pred$pred_state_cosine)))

    conf_e <- s15pred %>%
      count(actual_state, pred_state_euclidean, name = "n") %>%
      rename(pred_state = pred_state_euclidean) %>%
      complete(actual_state = levs, pred_state = levs, fill = list(n = 0))

    conf_c <- s15pred %>%
      count(actual_state, pred_state_cosine, name = "n") %>%
      rename(pred_state = pred_state_cosine) %>%
      complete(actual_state = levs, pred_state = levs, fill = list(n = 0))

    p15a <- ggplot(conf_e, aes(pred_state, actual_state, fill = n)) +
      geom_tile(colour = "white") +
      geom_text(aes(label = n), size = 4) +
      scale_fill_viridis_c(name = "Count") +
      labs(title = "Step 15A. Held-out response-state classification (Euclidean)",
           x = "Predicted state", y = "Actual state") +
      theme(axis.text.x = element_text(angle = 25, hjust = 1))

    p15b <- ggplot(conf_c, aes(pred_state, actual_state, fill = n)) +
      geom_tile(colour = "white") +
      geom_text(aes(label = n), size = 4) +
      scale_fill_viridis_c(name = "Count") +
      labs(title = "Step 15B. Held-out response-state classification (Cosine)",
           x = "Predicted state", y = "Actual state") +
      theme(axis.text.x = element_text(angle = 25, hjust = 1))

    p15c <- ggplot(s15sum, aes(metric, accuracy, fill = metric)) +
      geom_col(width = 0.65, show.legend = FALSE) +
      geom_text(aes(label = sprintf("%.2f", accuracy)), vjust = -0.5, size = 4.5) +
      ylim(0, 1) +
      labs(title = "Step 15C. Overall held-out accuracy", x = NULL, y = "Accuracy")

    p15 <- (p15a | p15b) / p15c
    save_plot(p15, "step15_redesigned", width = 14, height = 11)
  }
}

# =============================
# STEP 16
# =============================
{
  step_dir <- file.path(base_dir, "step16_P3_only_heldout_state_classification")
  s16pred <- safe_read(file.path(step_dir, "step16_predictions.tsv"))
  s16sum  <- safe_read(file.path(step_dir, "step16_accuracy_summary.tsv"))

  if (is.null(s16pred) || is.null(s16sum)) {
    msg_skip("Step 16", "- missing prediction or summary table")
  } else {
    levs <- sort(unique(c(s16pred$actual_state, s16pred$pred_state_euclidean, s16pred$pred_state_cosine)))

    conf_e <- s16pred %>%
      count(actual_state, pred_state_euclidean, name = "n") %>%
      rename(pred_state = pred_state_euclidean) %>%
      complete(actual_state = levs, pred_state = levs, fill = list(n = 0))

    conf_c <- s16pred %>%
      count(actual_state, pred_state_cosine, name = "n") %>%
      rename(pred_state = pred_state_cosine) %>%
      complete(actual_state = levs, pred_state = levs, fill = list(n = 0))

    p16a <- ggplot(conf_e, aes(pred_state, actual_state, fill = n)) +
      geom_tile(colour = "white") +
      geom_text(aes(label = n), size = 4) +
      scale_fill_viridis_c(name = "Count") +
      labs(title = "Step 16A. P3-only held-out classification (Euclidean)",
           x = "Predicted state", y = "Actual state") +
      theme(axis.text.x = element_text(angle = 25, hjust = 1))

    p16b <- ggplot(conf_c, aes(pred_state, actual_state, fill = n)) +
      geom_tile(colour = "white") +
      geom_text(aes(label = n), size = 4) +
      scale_fill_viridis_c(name = "Count") +
      labs(title = "Step 16B. P3-only held-out classification (Cosine)",
           x = "Predicted state", y = "Actual state") +
      theme(axis.text.x = element_text(angle = 25, hjust = 1))

    p16c <- ggplot(s16sum, aes(metric, accuracy, fill = metric)) +
      geom_col(width = 0.65, show.legend = FALSE) +
      geom_text(aes(label = sprintf("%.2f", accuracy)), vjust = -0.5, size = 4.5) +
      ylim(0, 1) +
      labs(title = "Step 16C. P3-only held-out accuracy", x = NULL, y = "Accuracy")

    p16 <- (p16a | p16b) / p16c
    save_plot(p16, "step16_redesigned", width = 14, height = 11)
  }
}

# =============================
# STEP 17
# =============================
{
  step_dir <- file.path(base_dir, "step17_P3_continuous_response_axis")
  s17sum <- safe_read(file.path(step_dir, "step17_P3_response_axis_summary.tsv"))

  if (is.null(s17sum)) {
    msg_skip("Step 17", "- missing response axis summary")
  } else {
    s17sum <- s17sum %>%
      mutate(
        sample_label = factor(
          as.character(sample_label),
          levels = c(
            "GSM8410352_P3_UT",
            "GSM8410356_P3_MeOH_24h",
            "GSM8410353_P3_HT_24h",
            "GSM8410357_P3_HT_24h_rep2",
            "GSM8410354_P3_HT_48h",
            "GSM8410355_P3_HT_72h"
          )
        ),
        sample_short = as.character(sample_label) %>%
          str_replace("^GSM\\d+_", ""),
        response_state = factor(response_state, levels = c("baseline_control", "early_perturbation", "late_perturbation"))
      )

    p17a <- ggplot(s17sum, aes(sample_short, response_axis_score, fill = response_state)) +
      geom_col() +
      geom_text(aes(label = sprintf("%.3f", response_axis_score)), vjust = -0.5, size = 4) +
      labs(
        title = "Step 17A. Continuous response-axis score in P3",
        x = NULL,
        y = "Response-axis score",
        fill = "Response state"
      ) +
      theme(axis.text.x = element_text(angle = 30, hjust = 1))

    p17b <- ggplot(s17sum, aes(sample_short, orthogonal_distance, fill = response_state)) +
      geom_col() +
      geom_text(aes(label = sprintf("%.3f", orthogonal_distance)), vjust = -0.5, size = 4) +
      labs(
        title = "Step 17B. Orthogonal distance to UT-to-late axis",
        x = NULL,
        y = "Orthogonal distance",
        fill = "Response state"
      ) +
      theme(axis.text.x = element_text(angle = 30, hjust = 1))

    p17 <- p17a / p17b
    save_plot(p17, "step17_redesigned", width = 11, height = 10)
  }
}

cat("DONE\n")
cat("Redesigned figures saved in:\n")
cat(outdir, "\n")
