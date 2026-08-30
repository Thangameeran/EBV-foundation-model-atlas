from pathlib import Path
import hashlib
import json

import pandas as pd


ROOT = Path("/mnt/EBV_Data_2TB/EBV_virtualcell")
CE = ROOT / "cell_genomics_enhancement"

OUT = CE / "CG6B_PUBLICATION_FIGURE_PACKAGE"

AUDIT = OUT / "source_audit"
META = OUT / "meta"


# ======================================================================
# Frozen source selection
# ======================================================================

SOURCES = {

    # --------------------------------------------------------------
    # FIGURE 2 — conventional versus foundation-model benchmarking
    # --------------------------------------------------------------

    "F2_LOSO":
        CE
        / "CG1E_sample_aware_benchmark"
        / "CG1E_E_representation_summary.tsv",

    "F2_geometry":
        CE
        / "CG1E_sample_aware_benchmark"
        / "CG1E_F_B_PCA_geometry"
        / "CG1E_F_B_scGPT_vs_PCA_geometry_comparison.tsv",

    "F2_cross_context":
        CE
        / "CG1E_sample_aware_benchmark"
        / "CG1E_F_B_PCA_geometry"
        / "CG1E_F_B4_PCA_mixed_context_summary.tsv",

    "F2_P3_only":
        CE
        / "CG1E_sample_aware_benchmark"
        / "CG1E_F_B_PCA_geometry"
        / "CG1E_F_B5_PCA_P3_only_summary.tsv",


    # --------------------------------------------------------------
    # FIGURE 3 — GSE282400 external validation
    # --------------------------------------------------------------

    "F3_transfer_summary":
        CE
        / "CG2F_GSE189141_to_GSE282400_external_transfer"
        / "tables"
        / "CG2F_external_transfer_summary.tsv",

    "F3_transfer_by_day":
        CE
        / "CG2F_GSE189141_to_GSE282400_external_transfer"
        / "tables"
        / "CG2F_external_transfer_by_day.tsv",

    "F3_stepwise":
        CE
        / "CG2F_GSE189141_to_GSE282400_external_transfer"
        / "tables"
        / "CG2F_WT_stepwise_transfer.tsv",

    "F3_robustness_snapshot":
        CE
        / "CG2G_GSE282400_equal_cell_robustness_STAGE2_FINAL_LOCK"
        / "tables"
        / "CG2G_STAGE2_FINAL_SNAPSHOT.tsv",

    "F3_equal_cell":
        CE
        / "CG2G_GSE282400_equal_cell_robustness_STAGE2_FINAL_LOCK"
        / "tables"
        / "CG2G_equal_cell_robustness_summary.tsv",


    # --------------------------------------------------------------
    # FIGURE 4 — paired scATAC validation
    # --------------------------------------------------------------

    "F4_cross_donor":
        CE
        / "CG3B_GSE189141_ATAC_RNA_trajectory_geometry"
        / "tables"
        / "CG3B_ATAC_cross_donor_response_concordance.tsv",

    "F4_stepwise":
        CE
        / "CG3B_GSE189141_ATAC_RNA_trajectory_geometry"
        / "tables"
        / "CG3B_ATAC_cross_donor_stepwise_concordance.tsv",

    "F4_RSA":
        CE
        / "CG3B_GSE189141_ATAC_RNA_trajectory_geometry"
        / "tables"
        / "CG3B_ATAC_RNA_response_geometry_RSA.tsv",

    "F4_robustness":
        CE
        / "CG3C_GSE189141_ATAC_trajectory_robustness_STAGE3_FINAL_LOCK"
        / "tables"
        / "CG3C_equal_cell_robustness_summary.tsv",

    "F4_snapshot":
        CE
        / "CG3C_GSE189141_ATAC_trajectory_robustness_STAGE3_FINAL_LOCK"
        / "tables"
        / "CG3C_STAGE3_FINAL_SNAPSHOT.tsv",


    # --------------------------------------------------------------
    # FIGURE 5 — regulatory programs
    # --------------------------------------------------------------

    "F5_global_concordance":
        CE
        / "CG4A_GSE189141_regulatory_evidence_lock"
        / "tables"
        / "CG4A_global_RNA_ATAC_concordance.tsv",

    "F5_recurrent_TFs":
        CE
        / "CG4B_GSE189141_regulatory_program_prioritization_STAGE4_FINAL_LOCK"
        / "tables"
        / "CG4B_recurrent_multistate_trimodal_TFs.tsv",

    "F5_temporal":
        CE
        / "CG4B_GSE189141_regulatory_program_prioritization_STAGE4_FINAL_LOCK"
        / "tables"
        / "CG4B_trimodal_temporal_phase_summary.tsv",

    "F5_intersection":
        CE
        / "CG4B_GSE189141_regulatory_program_prioritization_STAGE4_FINAL_LOCK"
        / "tables"
        / "CG4B_trimodal_TF_and_RNA_ATAC_gene_intersection.tsv",

    "F5_top_genes":
        CE
        / "CG4B_GSE189141_regulatory_program_prioritization_STAGE4_FINAL_LOCK"
        / "tables"
        / "CG4B_top100_RNA_ATAC_concordant_genes.tsv",

    "F5_snapshot":
        CE
        / "CG4B_GSE189141_regulatory_program_prioritization_STAGE4_FINAL_LOCK"
        / "tables"
        / "CG4B_STAGE4_FINAL_SNAPSHOT.tsv",


    # --------------------------------------------------------------
    # FIGURE 6 — context constraint + robustness
    # --------------------------------------------------------------

    "F6_geometry":
        CE
        / "CG1E_sample_aware_benchmark"
        / "CG1E_F_B_PCA_geometry"
        / "CG1E_F_B_scGPT_vs_PCA_geometry_comparison.tsv",

    "F6_mixed_context":
        CE
        / "CG1E_sample_aware_benchmark"
        / "CG1E_F_B_PCA_geometry"
        / "CG1E_F_B4_PCA_mixed_context_summary.tsv",

    "F6_P3_only":
        CE
        / "CG1E_sample_aware_benchmark"
        / "CG1E_F_B_PCA_geometry"
        / "CG1E_F_B5_PCA_P3_only_summary.tsv",

    "F6_robustness":
        CE
        / "CG5B_STAGE5_robustness_consolidation_FINAL_LOCK"
        / "tables"
        / "CG5B_complete_robustness_evidence_table.tsv",

    "F6_conclusion_matrix":
        CE
        / "CG5B_STAGE5_robustness_consolidation_FINAL_LOCK"
        / "tables"
        / "CG5B_headline_conclusion_stability_matrix.tsv",
}


# ======================================================================
# Helpers
# ======================================================================

def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as fh:

        for block in iter(
            lambda: fh.read(1024 * 1024),
            b"",
        ):

            h.update(block)

    return h.hexdigest()


# ======================================================================
# Validate every selected source
# ======================================================================

missing = [
    (name, path)
    for name, path in SOURCES.items()
    if not path.exists()
]


if missing:

    print("MISSING SOURCES:")

    for name, path in missing:
        print(name, path)

    raise RuntimeError(
        f"{len(missing)} required publication sources are missing."
    )


print("=" * 100)
print("CG6B — EXACT PUBLICATION SOURCE RESOLUTION")
print("=" * 100)


manifest_rows = []
schema_rows = []


for name, path in SOURCES.items():

    df = pd.read_csv(
        path,
        sep="\t",
        low_memory=False,
    )


    manifest_rows.append(
        {
            "source_id":
                name,

            "path":
                str(path),

            "rows":
                len(df),

            "columns":
                len(df.columns),

            "size_bytes":
                path.stat().st_size,

            "sha256":
                sha256(path),
        }
    )


    for i, col in enumerate(df.columns):

        schema_rows.append(
            {
                "source_id":
                    name,

                "column_index":
                    i,

                "column_name":
                    str(col),

                "dtype":
                    str(
                        df[col].dtype
                    ),
            }
        )


    print()
    print("=" * 100)
    print(name)
    print("=" * 100)

    print("PATH:")
    print(path)

    print()
    print(
        f"SHAPE: {df.shape}"
    )

    print()
    print("COLUMNS:")
    print(
        list(df.columns)
    )

    print()
    print("HEAD:")
    print(
        df.head(12).to_string(
            index=False
        )
    )


MANIFEST = pd.DataFrame(
    manifest_rows
)


SCHEMA = pd.DataFrame(
    schema_rows
)


MANIFEST.to_csv(
    AUDIT
    / "CG6B_exact_publication_source_manifest.tsv",
    sep="\t",
    index=False,
)


SCHEMA.to_csv(
    AUDIT
    / "CG6B_exact_publication_source_schema.tsv",
    sep="\t",
    index=False,
)


# ======================================================================
# Figure source map
# ======================================================================

FIGURE_MAP = pd.DataFrame(
    [
        {
            "figure":
                "Figure 1",

            "panel_group":
                "A-D",

            "source_ids":
                "MANUAL_SCHEMATIC",

            "analysis_status":
                "NO_NEW_ANALYSIS",

            "message":
                (
                    "Study design, cohort/sample units, representations, "
                    "external validation and multimodal validation."
                ),
        },

        {
            "figure":
                "Figure 2",

            "panel_group":
                "A-D",

            "source_ids":
                (
                    "F2_LOSO;F2_geometry;"
                    "F2_cross_context;F2_P3_only"
                ),

            "analysis_status":
                "LOCKED_STAGE1",

            "message":
                (
                    "PCA is a strong conventional comparator; "
                    "representation performance is endpoint dependent."
                ),
        },

        {
            "figure":
                "Figure 3",

            "panel_group":
                "A-D",

            "source_ids":
                (
                    "F3_transfer_summary;F3_transfer_by_day;"
                    "F3_stepwise;F3_robustness_snapshot;"
                    "F3_equal_cell"
                ),

            "analysis_status":
                "LOCKED_STAGE2",

            "message":
                (
                    "PCA transfers the broad WT trajectory most strongly; "
                    "frozen foundation models show larger late LPKO departure."
                ),
        },

        {
            "figure":
                "Figure 4",

            "panel_group":
                "A-D",

            "source_ids":
                (
                    "F4_cross_donor;F4_stepwise;"
                    "F4_RSA;F4_robustness;F4_snapshot"
                ),

            "analysis_status":
                "LOCKED_STAGE3",

            "message":
                (
                    "Independent ATAC geometry validates reproducible "
                    "cross-donor temporal remodeling."
                ),
        },

        {
            "figure":
                "Figure 5",

            "panel_group":
                "A-E",

            "source_ids":
                (
                    "F5_global_concordance;F5_recurrent_TFs;"
                    "F5_temporal;F5_intersection;"
                    "F5_top_genes;F5_snapshot"
                ),

            "analysis_status":
                "LOCKED_STAGE4",

            "message":
                (
                    "Multiomic regulatory integration identifies a "
                    "recurrent AP-1-centered program plus state-selective "
                    "regulators."
                ),
        },

        {
            "figure":
                "Figure 6",

            "panel_group":
                "A-D",

            "source_ids":
                (
                    "F6_geometry;F6_mixed_context;"
                    "F6_P3_only;F6_robustness;"
                    "F6_conclusion_matrix"
                ),

            "analysis_status":
                "LOCKED_STAGE1_AND_STAGE5",

            "message":
                (
                    "Cross-context transfer remains constrained despite "
                    "robust within-system biology."
                ),
        },
    ]
)


FIGURE_MAP.to_csv(
    META
    / "CG6B_locked_figure_source_map.tsv",
    sep="\t",
    index=False,
)


# ======================================================================
# Main vs supplementary planning
# ======================================================================

PLAN = pd.DataFrame(
    [
        {
            "content":
                "Primary LOSO comparison",
            "placement":
                "MAIN_FIGURE_2",
        },

        {
            "content":
                "PCA host-all/HVG sensitivity",
            "placement":
                "SUPPLEMENT",
        },

        {
            "content":
                "GSE282400 WT transfer",
            "placement":
                "MAIN_FIGURE_3",
        },

        {
            "content":
                "GSE282400 equal-cell resampling distributions",
            "placement":
                "MAIN_FIGURE_3_OR_SUPPLEMENT_DETAIL",
        },

        {
            "content":
                "ATAC cross-donor trajectory",
            "placement":
                "MAIN_FIGURE_4",
        },

        {
            "content":
                "ATAC LSI2-30 sensitivity",
            "placement":
                "SUPPLEMENT_WITH_MAIN_SUMMARY",
        },

        {
            "content":
                "Global RNA-ATAC concordance",
            "placement":
                "MAIN_FIGURE_5",
        },

        {
            "content":
                "Recurrent tri-modal TF program",
            "placement":
                "MAIN_FIGURE_5",
        },

        {
            "content":
                "Top 100 concordant genes",
            "placement":
                "SUPPLEMENT_WITH_SELECTED_MAIN_GENES",
        },

        {
            "content":
                "Five-seed scGPT sensitivity",
            "placement":
                "SUPPLEMENT_WITH_MAIN_ROBUSTNESS_SUMMARY",
        },

        {
            "content":
                "Full Stage-5 robustness table",
            "placement":
                "SUPPLEMENT",
        },

        {
            "content":
                "Cross-context geometry",
            "placement":
                "MAIN_FIGURE_6",
        },
    ]
)


PLAN.to_csv(
    META
    / "CG6B_main_vs_supplement_plan.tsv",
    sep="\t",
    index=False,
)


# ======================================================================
# Guardrails
# ======================================================================

guardrails = {

    "new_model_fitting":
        False,

    "new_biological_analysis":
        False,

    "source_values_manually_retyped":
        False,

    "plots_must_derive_from_locked_tables":
        True,

    "PCA_hidden_when_stronger":
        False,

    "downsampling_quantiles_called_confidence_intervals":
        False,

    "cells_treated_as_biological_replicates":
        False,

    "motif_called_direct_binding":
        False,

    "nearest_gene_called_causal_target":
        False,

    "cross_modal_absolute_distance_compared":
        False,
}


with open(
    META
    / "CG6B_publication_guardrails.json",
    "w",
) as fh:

    json.dump(
        guardrails,
        fh,
        indent=2,
    )


# ======================================================================
# Resolver lock
# ======================================================================

LOCK = {

    "status":
        "PASS",

    "publication_sources":
        len(SOURCES),

    "figures":
        6,

    "locked_tables_only":
        True,

    "new_analysis":
        False,

    "next_action":
        (
            "Generate figure-ready derivative tables and publication "
            "graphics directly from these locked schemas."
        ),
}


with open(
    META
    / "CG6B_SOURCE_RESOLUTION_LOCK.json",
    "w",
) as fh:

    json.dump(
        LOCK,
        fh,
        indent=2,
    )


(
    OUT
    / "CG6B_SOURCE_RESOLUTION_PASS.txt"
).write_text(
    "CG6B_EXACT_PUBLICATION_SOURCE_RESOLUTION_PASS\n"
)


print()
print("=" * 100)
print("CG6B — FIGURE SOURCE MAP")
print("=" * 100)

print(
    FIGURE_MAP.to_string(
        index=False
    )
)


print()
print("=" * 100)
print("CG6B — MAIN VS SUPPLEMENT PLAN")
print("=" * 100)

print(
    PLAN.to_string(
        index=False
    )
)


print()
print(
    "CG6B_EXACT_PUBLICATION_SOURCE_RESOLUTION_PASS"
)
