from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd


ROOT = Path("/mnt/EBV_Data_2TB/EBV_virtualcell")
CE = ROOT / "cell_genomics_enhancement"

REGAL = Path(
    "/media/user/Seagate Hub1/EBV_REGAL/"
    "01_data_feasibility/GSE189141"
)

OUT = (
    CE
    / "CG4A_GSE189141_regulatory_evidence_lock"
)

TABLES = OUT / "tables"
META = OUT / "meta"


CP15A = (
    REGAL
    / "checkpoint_15A_temporal_ATAC_DA_and_EBV_accessibility"
)

CP15B = (
    REGAL
    / "checkpoint_15B_motif_TF_RNA_ATAC_synthesis"
)


FILES = {
    "15A_validation":
        CP15A
        / "qc"
        / "checkpoint_15A_validation.tsv",

    "15B_validation":
        CP15B
        / "qc"
        / "checkpoint_15B_validation.tsv",

    "RNA_ATAC_concordance":
        CP15B
        / "RNA_ATAC_integration"
        / "RNA_ATAC_concordance_by_contrast.tsv",

    "motif_set_summary":
        CP15B
        / "motif"
        / "directional_DA_motif_enrichment_set_summary.tsv",

    "chromVAR_summary":
        CP15B
        / "chromVAR"
        / "paired_temporal_chromVAR_change_summary.tsv",

    "multiomic_TF_summary":
        CP15B
        / "TF_programs"
        / "multiomic_TF_program_summary.tsv",

    "multiomic_TF_programs":
        CP15B
        / "TF_programs"
        / "high_confidence_multiomic_TF_programs.tsv",

    "motif_TF_RNA_chromVAR":
        CP15B
        / "TF_programs"
        / "motif_TF_RNA_chromVAR_support.tsv.gz",

    "ATAC_nearest_gene_RNA":
        CP15B
        / "RNA_ATAC_integration"
        / "ATAC_peak_nearest_gene_RNA_concordance.tsv.gz",

    "high_conf_ATAC_nearest_gene":
        CP15B
        / "RNA_ATAC_integration"
        / "high_confidence_ATAC_calls_with_nearest_gene.tsv.gz",
}


CG3C_PASS = (
    CE
    / "CG3C_GSE189141_ATAC_trajectory_robustness_STAGE3_FINAL_LOCK"
    / "CG3C_PASS.txt"
)


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as fh:

        for block in iter(
            lambda: fh.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


print("=" * 80)
print("CG4A — GSE189141 REGULATORY EVIDENCE LOCK")
print("=" * 80)


if not CG3C_PASS.exists():
    raise RuntimeError(
        "Stage-3 final lock is missing."
    )


for name, path in FILES.items():

    if not path.exists():
        raise FileNotFoundError(
            f"{name} missing: {path}"
        )

    print(
        f"{name}: {path}"
    )


print()
print("ALL_REQUIRED_REGULATORY_ASSETS_PRESENT_PASS")


# ======================================================================
# VALIDATION FILES
# ======================================================================

print()
print("=" * 80)
print("15A / 15B VALIDATION")
print("=" * 80)


for label in [
    "15A_validation",
    "15B_validation",
]:

    x = pd.read_csv(
        FILES[label],
        sep="\t",
    )

    print()
    print(label)
    print(
        x.to_string(
            index=False
        )
    )


# ======================================================================
# RNA–ATAC CONCORDANCE
# ======================================================================

R = pd.read_csv(
    FILES[
        "RNA_ATAC_concordance"
    ],
    sep="\t",
)


required_R = {
    "state_code",
    "contrast_id",
    "RNA_high_confidence_matched_pairs",
    "concordant_pairs",
    "discordant_pairs",
    "concordance_fraction_among_HC_RNA_matches",
    "promoter_HC_RNA_matched_pairs",
    "promoter_concordant_pairs",
    "promoter_discordant_pairs",
    "promoter_concordance_fraction",
}


missing = (
    required_R
    - set(R.columns)
)

if missing:
    raise RuntimeError(
        f"RNA-ATAC concordance columns missing: {sorted(missing)}"
    )


print()
print("=" * 80)
print("RNA–ATAC CONCORDANCE BY CONTRAST")
print("=" * 80)

print(
    R.to_string(
        index=False
    )
)


def weighted_fraction(
    numerator,
    denominator,
):

    den = denominator.sum()

    if den == 0:
        return np.nan

    return float(
        numerator.sum()
        / den
    )


rna_atac_global = pd.DataFrame(
    [
        {
            "scope":
                "all_nearest_gene_HC_RNA_matches",

            "matched_pairs":
                int(
                    R[
                        "RNA_high_confidence_matched_pairs"
                    ].sum()
                ),

            "concordant_pairs":
                int(
                    R[
                        "concordant_pairs"
                    ].sum()
                ),

            "weighted_concordance_fraction":
                weighted_fraction(
                    R[
                        "concordant_pairs"
                    ],
                    R[
                        "RNA_high_confidence_matched_pairs"
                    ],
                ),
        },

        {
            "scope":
                "promoter_HC_RNA_matches",

            "matched_pairs":
                int(
                    R[
                        "promoter_HC_RNA_matched_pairs"
                    ].sum()
                ),

            "concordant_pairs":
                int(
                    R[
                        "promoter_concordant_pairs"
                    ].sum()
                ),

            "weighted_concordance_fraction":
                weighted_fraction(
                    R[
                        "promoter_concordant_pairs"
                    ],
                    R[
                        "promoter_HC_RNA_matched_pairs"
                    ],
                ),
        },
    ]
)


rna_atac_global.to_csv(
    TABLES
    / "CG4A_global_RNA_ATAC_concordance.tsv",
    sep="\t",
    index=False,
)


print()
print("GLOBAL RNA–ATAC CONCORDANCE")

print(
    rna_atac_global.to_string(
        index=False
    )
)


# ======================================================================
# MOTIF ENRICHMENT SUMMARY
# ======================================================================

M = pd.read_csv(
    FILES[
        "motif_set_summary"
    ],
    sep="\t",
)


required_M = {
    "set_id",
    "contrast_id",
    "state_code",
    "DA_direction",
    "foreground_peaks",
    "motifs_tested",
    "significant_motifs",
    "minimum_FDR",
}


missing = (
    required_M
    - set(M.columns)
)

if missing:
    raise RuntimeError(
        f"Motif summary columns missing: {sorted(missing)}"
    )


motif_by_state = (
    M.groupby(
        "state_code",
        as_index=False,
    )
    .agg(
        motif_sets=(
            "set_id",
            "count",
        ),

        total_foreground_peaks=(
            "foreground_peaks",
            "sum",
        ),

        total_significant_motif_calls=(
            "significant_motifs",
            "sum",
        ),

        minimum_FDR=(
            "minimum_FDR",
            "min",
        ),
    )
)


motif_by_state.to_csv(
    TABLES
    / "CG4A_motif_summary_by_state.tsv",
    sep="\t",
    index=False,
)


print()
print("=" * 80)
print("MOTIF ENRICHMENT SUMMARY BY STATE")
print("=" * 80)

print(
    motif_by_state.to_string(
        index=False
    )
)


# ======================================================================
# chromVAR
# ======================================================================

C = pd.read_csv(
    FILES[
        "chromVAR_summary"
    ],
    sep="\t",
)


required_C = {
    "contrast_id",
    "state_code",
    "motifs",
    "donor_concordant_motifs",
    "median_absolute_mean_chromVAR_delta",
    "maximum_absolute_mean_chromVAR_delta",
}


missing = (
    required_C
    - set(C.columns)
)

if missing:
    raise RuntimeError(
        f"chromVAR summary columns missing: {sorted(missing)}"
    )


C[
    "donor_concordant_motif_fraction"
] = (
    C[
        "donor_concordant_motifs"
    ]
    /
    C[
        "motifs"
    ]
)


chromvar_by_state = (
    C.groupby(
        "state_code",
        as_index=False,
    )
    .agg(
        contrasts=(
            "contrast_id",
            "count",
        ),

        mean_donor_concordant_motif_fraction=(
            "donor_concordant_motif_fraction",
            "mean",
        ),

        median_chromVAR_change=(
            "median_absolute_mean_chromVAR_delta",
            "median",
        ),

        maximum_chromVAR_change=(
            "maximum_absolute_mean_chromVAR_delta",
            "max",
        ),
    )
)


chromvar_by_state.to_csv(
    TABLES
    / "CG4A_chromVAR_summary_by_state.tsv",
    sep="\t",
    index=False,
)


print()
print("=" * 80)
print("chromVAR TEMPORAL SUMMARY BY STATE")
print("=" * 80)

print(
    chromvar_by_state.to_string(
        index=False
    )
)


# ======================================================================
# MULTIOMIC TF SUPPORT CLASSES
# ======================================================================

TFS = pd.read_csv(
    FILES[
        "multiomic_TF_summary"
    ],
    sep="\t",
)


print()
print("=" * 80)
print("MULTIOMIC TF SUPPORT CLASS SUMMARY")
print("=" * 80)

print(
    TFS.to_string(
        index=False
    )
)


PROGRAMS = pd.read_csv(
    FILES[
        "multiomic_TF_programs"
    ],
    sep="\t",
)


print()
print(
    "High-confidence multiomic TF program rows:",
    len(PROGRAMS)
)

print(
    "Columns:",
    list(
        PROGRAMS.columns
    )
)


# Summarize categorical columns that are publication-relevant.
program_summary_records = []


for col in PROGRAMS.columns:

    lower = str(
        col
    ).lower()

    if any(
        token in lower
        for token in (
            "state",
            "contrast",
            "support_class",
            "direction",
        )
    ):

        if PROGRAMS[
            col
        ].nunique(
            dropna=True
        ) <= 100:

            counts = (
                PROGRAMS[
                    col
                ]
                .astype(str)
                .value_counts(
                    dropna=False
                )
            )

            for value, count in counts.items():

                program_summary_records.append(
                    {
                        "field":
                            col,

                        "value":
                            value,

                        "rows":
                            int(
                                count
                            ),
                    }
                )


PROGRAM_SUMMARY = pd.DataFrame(
    program_summary_records
)


PROGRAM_SUMMARY.to_csv(
    TABLES
    / "CG4A_high_confidence_TF_program_categorical_summary.tsv",
    sep="\t",
    index=False,
)


# Preserve a compact schema/example audit, not a duplicate of upstream.
PROGRAMS.head(
    25
).to_csv(
    TABLES
    / "CG4A_high_confidence_TF_program_examples.tsv",
    sep="\t",
    index=False,
)


print()
print("=" * 80)
print("HIGH-CONFIDENCE TF PROGRAM CATEGORICAL SUMMARY")
print("=" * 80)

if len(
    PROGRAM_SUMMARY
):
    print(
        PROGRAM_SUMMARY.to_string(
            index=False
        )
    )
else:
    print(
        "No small categorical program columns detected."
    )


# ======================================================================
# SOURCE TABLE SIZES / SHA256 LOCK
# ======================================================================

source_records = []


for name, path in FILES.items():

    source_records.append(
        {
            "asset":
                name,

            "path":
                str(path),

            "bytes":
                path.stat().st_size,

            "sha256":
                sha256(
                    path
                ),
        }
    )


SOURCE_LOCK = pd.DataFrame(
    source_records
)


SOURCE_LOCK.to_csv(
    TABLES
    / "CG4A_regulatory_source_lock.tsv",
    sep="\t",
    index=False,
)


# ======================================================================
# MASTER CG4A SUMMARY
# ======================================================================

summary = {
    "status":
        "PASS",

    "stage":
        "CG4A — regulatory evidence source lock and summary",

    "source_analysis_recomputed":
        False,

    "upstream_EBV_REGAL_products_reused":
        True,

    "RNA_ATAC_contrasts":
        int(
            len(R)
        ),

    "motif_enrichment_sets":
        int(
            len(M)
        ),

    "chromVAR_temporal_contrasts":
        int(
            len(C)
        ),

    "high_confidence_multiomic_TF_program_rows":
        int(
            len(PROGRAMS)
        ),

    "global_RNA_ATAC_concordance":
        {
            row[
                "scope"
            ]:
                float(
                    row[
                        "weighted_concordance_fraction"
                    ]
                )

            for _, row in
            rna_atac_global.iterrows()
        },

    "inferential_claim_from_cell_count":
        False,

    "Stage3_lock_present":
        True,
}


with open(
    META
    / "CG4A_final_summary.json",
    "w",
) as fh:

    json.dump(
        summary,
        fh,
        indent=2,
    )


with open(
    OUT
    / "CG4A_PASS.txt",
    "w",
) as fh:

    fh.write(
        "CG4A_GSE189141_REGULATORY_EVIDENCE_SOURCE_LOCK_PASS\n"
    )


print()
print("=" * 80)
print("CG4A FINAL SUMMARY")
print("=" * 80)

print(
    json.dumps(
        summary,
        indent=2,
    )
)


print()
print(
    "CG4A_GSE189141_REGULATORY_EVIDENCE_SOURCE_LOCK_PASS"
)
