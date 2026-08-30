from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


# ======================================================================
# PATHS
# ======================================================================

ROOT = Path("/mnt/EBV_Data_2TB/EBV_virtualcell")
CE = ROOT / "cell_genomics_enhancement"

REGAL = Path(
    "/media/user/Seagate Hub1/EBV_REGAL/"
    "01_data_feasibility/GSE189141"
)

OUT = (
    CE
    / "CG4B_GSE189141_regulatory_program_prioritization_STAGE4_FINAL_LOCK"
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


STATE_MAP = (
    CP15A
    / "design"
    / "Kcode_to_frozen_RNA_state.tsv"
)

TF_PROGRAMS = (
    CP15B
    / "TF_programs"
    / "high_confidence_multiomic_TF_programs.tsv"
)

ALL_TF_SUPPORT = (
    CP15B
    / "TF_programs"
    / "motif_TF_RNA_chromVAR_support.tsv.gz"
)

RNA_ATAC = (
    CP15B
    / "RNA_ATAC_integration"
    / "ATAC_peak_nearest_gene_RNA_concordance.tsv.gz"
)

CONCORDANCE_SUMMARY = (
    CP15B
    / "RNA_ATAC_integration"
    / "RNA_ATAC_concordance_by_contrast.tsv"
)

CG4A_PASS = (
    CE
    / "CG4A_GSE189141_regulatory_evidence_lock"
    / "CG4A_PASS.txt"
)

CG3C_PASS = (
    CE
    / "CG3C_GSE189141_ATAC_trajectory_robustness_STAGE3_FINAL_LOCK"
    / "CG3C_PASS.txt"
)


for p in [
    STATE_MAP,
    TF_PROGRAMS,
    ALL_TF_SUPPORT,
    RNA_ATAC,
    CONCORDANCE_SUMMARY,
    CG4A_PASS,
    CG3C_PASS,
]:
    if not p.exists():
        raise FileNotFoundError(
            f"Required CG4B input missing: {p}"
        )


# ======================================================================
# HELPERS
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


def yes_mask(series):

    return (
        series
        .astype(str)
        .str.strip()
        .str.upper()
        .isin(
            [
                "YES",
                "TRUE",
                "1",
            ]
        )
    )


def temporal_phase(contrast):

    s = str(
        contrast
    )

    if "day5_vs_day2" in s:
        return "EARLY_TO_INTERMEDIATE_day5_vs_day2"

    if "day8_vs_day2" in s:
        return "EARLY_TO_LATE_day8_vs_day2"

    if "day8_vs_day5" in s:
        return "INTERMEDIATE_TO_LATE_day8_vs_day5"

    return "OTHER"


def unique_join(series):

    vals = sorted(
        {
            str(x)
            for x in series
            if pd.notna(x)
            and str(x) not in {
                "",
                "nan",
                "None",
            }
        }
    )

    return ",".join(
        vals
    )


def unique_count(series):

    return len(
        {
            str(x)
            for x in series
            if pd.notna(x)
            and str(x) not in {
                "",
                "nan",
                "None",
            }
        }
    )


# ======================================================================
# STATE MAP
# ======================================================================

S = pd.read_csv(
    STATE_MAP,
    sep="\t",
)


required_state = {
    "state_code",
    "frozen_RNA_state",
}

missing = (
    required_state
    - set(S.columns)
)

if missing:
    raise RuntimeError(
        f"State-map columns missing: {sorted(missing)}"
    )


S = (
    S[
        [
            "state_code",
            "frozen_RNA_state",
        ]
    ]
    .drop_duplicates()
)


if S[
    "state_code"
].duplicated().any():
    raise RuntimeError(
        "Non-unique state-code mapping."
    )


print("=" * 80)
print("CG4B — FROZEN STATE MAP")
print("=" * 80)

print(
    S.to_string(
        index=False
    )
)


# ======================================================================
# LOAD HIGH-CONFIDENCE TF PROGRAMS
# ======================================================================

T = pd.read_csv(
    TF_PROGRAMS,
    sep="\t",
    low_memory=False,
)


required_T = {
    "set_id",
    "contrast_id",
    "state_code",
    "DA_direction",
    "motif_id",
    "motif_name",
    "candidate_TF_symbol",
    "foreground_peaks",
    "foreground_motif_hits",
    "odds_ratio_Haldane_corrected",
    "FDR",
    "mean_chromVAR_delta",
    "chromVAR_direction",
    "chromVAR_donor_direction_concordant",
    "chromVAR_direction_matches_DA_set",
    "RNA_gene_symbol",
    "RNA_log2FC",
    "RNA_FDR",
    "RNA_high_confidence",
    "RNA_direction",
    "RNA_direction_matches_DA_set",
    "multiomic_support_class",
}


missing = (
    required_T
    - set(T.columns)
)

if missing:
    raise RuntimeError(
        f"TF-program columns missing: {sorted(missing)}"
    )


if len(T) != 2535:
    raise RuntimeError(
        f"Expected 2535 high-confidence TF rows; found {len(T)}."
    )


T = T.merge(
    S,
    on="state_code",
    how="left",
    validate="many_to_one",
)


if T[
    "frozen_RNA_state"
].isna().any():
    raise RuntimeError(
        "Some TF-program rows lack state annotation."
    )


T[
    "temporal_phase"
] = T[
    "contrast_id"
].map(
    temporal_phase
)


# ======================================================================
# LOCK THE TRUE TRI-MODAL SET
# ======================================================================

TRI = T.loc[
    T[
        "multiomic_support_class"
    ]
    .astype(str)
    .eq(
        "TRI_MODAL_DIRECTION_CONCORDANT"
    )
].copy()


print()
print("=" * 80)
print("TRI-MODAL PROGRAM LOCK")
print("=" * 80)

print(
    "Rows:",
    len(TRI)
)


if len(TRI) != 204:
    raise RuntimeError(
        f"Expected 204 tri-modal direction-concordant rows; "
        f"found {len(TRI)}."
    )


# Explicit consistency checks.
checks = {
    "chromVAR_donor_direction_concordant":
        yes_mask(
            TRI[
                "chromVAR_donor_direction_concordant"
            ]
        ).all(),

    "chromVAR_direction_matches_DA_set":
        yes_mask(
            TRI[
                "chromVAR_direction_matches_DA_set"
            ]
        ).all(),

    "RNA_high_confidence":
        yes_mask(
            TRI[
                "RNA_high_confidence"
            ]
        ).all(),

    "RNA_direction_matches_DA_set":
        yes_mask(
            TRI[
                "RNA_direction_matches_DA_set"
            ]
        ).all(),
}


for name, passed in checks.items():

    print(
        name,
        passed
    )

    if not passed:
        raise RuntimeError(
            f"Tri-modal internal consistency failed: {name}"
        )


print(
    "CG4B_TRIMODAL_204_ROW_LOCK_PASS"
)


TRI.to_csv(
    TABLES
    / "CG4B_all_204_trimodal_direction_concordant_rows.tsv",
    sep="\t",
    index=False,
)


# ======================================================================
# TRI-MODAL TF RANKING
#
# No arbitrary composite score.
#
# Primary ordering:
#   1. number of independent state/contrast support rows
#   2. number of states represented
#   3. number of temporal contrasts represented
#   4. RNA effect magnitude
#
# Motif FDR / chromVAR are preserved as evidence descriptors.
# ======================================================================

TF = (
    TRI.groupby(
        "candidate_TF_symbol",
        as_index=False,
    )
    .agg(
        trimodal_rows=(
            "candidate_TF_symbol",
            "size",
        ),

        states_supported=(
            "state_code",
            unique_count,
        ),

        contrasts_supported=(
            "contrast_id",
            unique_count,
        ),

        temporal_phases_supported=(
            "temporal_phase",
            unique_count,
        ),

        state_codes=(
            "state_code",
            unique_join,
        ),

        state_names=(
            "frozen_RNA_state",
            unique_join,
        ),

        contrast_ids=(
            "contrast_id",
            unique_join,
        ),

        temporal_phases=(
            "temporal_phase",
            unique_join,
        ),

        motif_names=(
            "motif_name",
            unique_join,
        ),

        DA_directions=(
            "DA_direction",
            unique_join,
        ),

        RNA_directions=(
            "RNA_direction",
            unique_join,
        ),

        median_RNA_log2FC=(
            "RNA_log2FC",
            "median",
        ),

        median_abs_RNA_log2FC=(
            "RNA_log2FC",
            lambda x:
                float(
                    np.nanmedian(
                        np.abs(
                            pd.to_numeric(
                                x,
                                errors="coerce",
                            )
                        )
                    )
                ),
        ),

        minimum_RNA_FDR=(
            "RNA_FDR",
            "min",
        ),

        median_abs_chromVAR_delta=(
            "mean_chromVAR_delta",
            lambda x:
                float(
                    np.nanmedian(
                        np.abs(
                            pd.to_numeric(
                                x,
                                errors="coerce",
                            )
                        )
                    )
                ),
        ),

        maximum_abs_chromVAR_delta=(
            "mean_chromVAR_delta",
            lambda x:
                float(
                    np.nanmax(
                        np.abs(
                            pd.to_numeric(
                                x,
                                errors="coerce",
                            )
                        )
                    )
                ),
        ),

        median_motif_odds_ratio=(
            "odds_ratio_Haldane_corrected",
            "median",
        ),

        minimum_motif_FDR=(
            "FDR",
            "min",
        ),
    )
)


TF = TF.loc[
    TF[
        "candidate_TF_symbol"
    ]
    .notna()
].copy()


TF = TF.loc[
    ~TF[
        "candidate_TF_symbol"
    ]
    .astype(str)
    .isin(
        [
            "",
            "nan",
            "None",
        ]
    )
].copy()


TF = TF.sort_values(
    [
        "trimodal_rows",
        "states_supported",
        "contrasts_supported",
        "temporal_phases_supported",
        "median_abs_RNA_log2FC",
    ],
    ascending=[
        False,
        False,
        False,
        False,
        False,
    ],
).reset_index(
    drop=True
)


TF[
    "descriptive_rank"
] = np.arange(
    1,
    len(TF) + 1,
)


TF = TF[
    [
        "descriptive_rank",
    ]
    +
    [
        c
        for c in TF.columns
        if c != "descriptive_rank"
    ]
]


TF.to_csv(
    TABLES
    / "CG4B_ranked_trimodal_TF_programs.tsv",
    sep="\t",
    index=False,
)


print()
print("=" * 80)
print("TOP TRI-MODAL TF PROGRAMS")
print("=" * 80)

print(
    TF.head(
        40
    ).to_string(
        index=False
    )
)


# ======================================================================
# TF SUPPORT BY STATE
# ======================================================================

TF_STATE = (
    TRI.groupby(
        [
            "state_code",
            "frozen_RNA_state",
            "candidate_TF_symbol",
        ],
        as_index=False,
    )
    .agg(
        trimodal_rows=(
            "candidate_TF_symbol",
            "size",
        ),

        contrasts_supported=(
            "contrast_id",
            unique_count,
        ),

        temporal_phases_supported=(
            "temporal_phase",
            unique_count,
        ),

        contrast_ids=(
            "contrast_id",
            unique_join,
        ),

        DA_directions=(
            "DA_direction",
            unique_join,
        ),

        median_RNA_log2FC=(
            "RNA_log2FC",
            "median",
        ),

        median_abs_RNA_log2FC=(
            "RNA_log2FC",
            lambda x:
                float(
                    np.nanmedian(
                        np.abs(
                            pd.to_numeric(
                                x,
                                errors="coerce",
                            )
                        )
                    )
                ),
        ),

        median_abs_chromVAR_delta=(
            "mean_chromVAR_delta",
            lambda x:
                float(
                    np.nanmedian(
                        np.abs(
                            pd.to_numeric(
                                x,
                                errors="coerce",
                            )
                        )
                    )
                ),
        ),
    )
)


TF_STATE = TF_STATE.sort_values(
    [
        "state_code",
        "trimodal_rows",
        "contrasts_supported",
        "median_abs_RNA_log2FC",
    ],
    ascending=[
        True,
        False,
        False,
        False,
    ],
)


TF_STATE[
    "state_rank"
] = (
    TF_STATE.groupby(
        "state_code"
    )
    .cumcount()
    + 1
)


TF_STATE.to_csv(
    TABLES
    / "CG4B_trimodal_TFs_by_state.tsv",
    sep="\t",
    index=False,
)


TOP_STATE = TF_STATE.loc[
    TF_STATE[
        "state_rank"
    ]
    <= 10
].copy()


TOP_STATE.to_csv(
    TABLES
    / "CG4B_top10_trimodal_TFs_per_state.tsv",
    sep="\t",
    index=False,
)


# ======================================================================
# TF SUPPORT BY TEMPORAL PHASE
# ======================================================================

TF_PHASE = (
    TRI.groupby(
        [
            "temporal_phase",
            "candidate_TF_symbol",
        ],
        as_index=False,
    )
    .agg(
        trimodal_rows=(
            "candidate_TF_symbol",
            "size",
        ),

        states_supported=(
            "state_code",
            unique_count,
        ),

        state_codes=(
            "state_code",
            unique_join,
        ),

        state_names=(
            "frozen_RNA_state",
            unique_join,
        ),

        DA_directions=(
            "DA_direction",
            unique_join,
        ),

        median_RNA_log2FC=(
            "RNA_log2FC",
            "median",
        ),

        median_abs_RNA_log2FC=(
            "RNA_log2FC",
            lambda x:
                float(
                    np.nanmedian(
                        np.abs(
                            pd.to_numeric(
                                x,
                                errors="coerce",
                            )
                        )
                    )
                ),
        ),

        median_abs_chromVAR_delta=(
            "mean_chromVAR_delta",
            lambda x:
                float(
                    np.nanmedian(
                        np.abs(
                            pd.to_numeric(
                                x,
                                errors="coerce",
                            )
                        )
                    )
                ),
        ),
    )
)


TF_PHASE = TF_PHASE.sort_values(
    [
        "temporal_phase",
        "trimodal_rows",
        "states_supported",
        "median_abs_RNA_log2FC",
    ],
    ascending=[
        True,
        False,
        False,
        False,
    ],
)


TF_PHASE[
    "phase_rank"
] = (
    TF_PHASE.groupby(
        "temporal_phase"
    )
    .cumcount()
    + 1
)


TF_PHASE.to_csv(
    TABLES
    / "CG4B_trimodal_TFs_by_temporal_phase.tsv",
    sep="\t",
    index=False,
)


TF_PHASE.loc[
    TF_PHASE[
        "phase_rank"
    ]
    <= 15
].to_csv(
    TABLES
    / "CG4B_top15_trimodal_TFs_per_temporal_phase.tsv",
    sep="\t",
    index=False,
)


# ======================================================================
# RECURRENT / BROAD TF PROGRAMS
# ======================================================================

BROAD_TF = TF.loc[
    (
        TF[
            "states_supported"
        ]
        >= 3
    )
    &
    (
        TF[
            "contrasts_supported"
        ]
        >= 3
    )
].copy()


BROAD_TF.to_csv(
    TABLES
    / "CG4B_recurrent_multistate_trimodal_TFs.tsv",
    sep="\t",
    index=False,
)


print()
print("=" * 80)
print("RECURRENT MULTI-STATE TRI-MODAL TFs")
print("=" * 80)

if len(BROAD_TF):
    print(
        BROAD_TF.to_string(
            index=False
        )
    )
else:
    print(
        "No TF met the prespecified >=3 states and >=3 contrasts recurrence rule."
    )


# ======================================================================
# RNA–ATAC-CONCORDANT GENE PRIORITIZATION
# ======================================================================

print()
print("=" * 80)
print("LOAD PEAK↔GENE RNA–ATAC TABLE")
print("=" * 80)


R = pd.read_csv(
    RNA_ATAC,
    sep="\t",
    low_memory=False,
)


print(
    "Rows:",
    len(R)
)

print(
    "Columns:",
    list(R.columns)
)


# ======================================================================
# RESOLVE LOCKED 15B RNA-GENE SYMBOL SCHEMA
#
# checkpoint_15B ATAC_peak_nearest_gene_RNA_concordance.tsv.gz contains
# the matched RNA annotation as `gene_symbol`.
#
# Keep the CG4B internal name `RNA_gene_symbol`, but derive it
# transparently from the actual frozen source column.
# ======================================================================

if "RNA_gene_symbol" not in R.columns:

    if "gene_symbol" not in R.columns:
        raise RuntimeError(
            "Neither RNA_gene_symbol nor gene_symbol exists "
            "in the locked peak-gene RNA-ATAC table."
        )

    R["RNA_gene_symbol"] = R["gene_symbol"]

    print(
        "Resolved RNA_gene_symbol <- locked source gene_symbol"
    )


# The table is explicitly a nearest-gene RNA concordance product.
# Where both symbols are present, verify that the RNA-matched gene
# agrees with the frozen nearest-gene annotation.

if "nearest_gene_symbol" in R.columns:

    audit = R.loc[
        R["RNA_gene_symbol"].notna()
        &
        R["nearest_gene_symbol"].notna(),
        [
            "RNA_gene_symbol",
            "nearest_gene_symbol",
        ],
    ].copy()

    mismatch = (
        audit["RNA_gene_symbol"].astype(str)
        !=
        audit["nearest_gene_symbol"].astype(str)
    )

    print(
        "RNA/nearest-gene comparable rows:",
        len(audit)
    )

    print(
        "RNA/nearest-gene symbol mismatches:",
        int(mismatch.sum())
    )

    if mismatch.any():
        example = audit.loc[
            mismatch
        ].head(10)

        raise RuntimeError(
            "Locked gene_symbol and nearest_gene_symbol disagree. "
            "Examples:\n"
            + example.to_string(index=False)
        )


print(
    "CG4B_RNA_GENE_SYMBOL_SCHEMA_RESOLUTION_PASS"
)


required_R = {
    "state_code",
    "contrast_id",
    "DA_direction",
    "RNA_gene_symbol",
    "RNA_log2FC",
    "RNA_FDR",
    "RNA_high_confidence",
    "RNA_direction",
}


missing = (
    required_R
    - set(R.columns)
)

if missing:
    raise RuntimeError(
        "Required peak-gene RNA/ATAC columns absent: "
        f"{sorted(missing)}"
    )


if "frozen_RNA_state" in R.columns:

    if R[
        "frozen_RNA_state"
    ].isna().any():
        raise RuntimeError(
            "Locked RNA-ATAC table contains missing frozen_RNA_state values."
        )


    locked_state_map = (
        S
        .set_index(
            "state_code"
        )[
            "frozen_RNA_state"
        ]
        .astype(str)
        .to_dict()
    )


    expected_state = (
        R[
            "state_code"
        ]
        .astype(str)
        .map(
            locked_state_map
        )
    )


    if expected_state.isna().any():
        bad_codes = sorted(
            R.loc[
                expected_state.isna(),
                "state_code",
            ]
            .astype(str)
            .unique()
        )

        raise RuntimeError(
            "RNA-ATAC table contains state codes absent from "
            f"the locked state map: {bad_codes}"
        )


    observed_state = (
        R[
            "frozen_RNA_state"
        ]
        .astype(str)
    )


    mismatch = (
        observed_state
        !=
        expected_state
    )


    print(
        "Frozen-state annotation mismatches:",
        int(
            mismatch.sum()
        )
    )


    if mismatch.any():

        example = (
            R.loc[
                mismatch,
                [
                    "state_code",
                    "frozen_RNA_state",
                ],
            ]
            .assign(
                expected_frozen_RNA_state=
                    expected_state.loc[
                        mismatch
                    ].to_numpy()
            )
            .drop_duplicates()
            .head(20)
        )

        raise RuntimeError(
            "Existing frozen_RNA_state does not reproduce "
            "the locked K-code mapping. Examples:\n"
            + example.to_string(index=False)
        )


    print(
        "CG4B_EXISTING_FROZEN_STATE_ANNOTATION_VALIDATION_PASS"
    )


else:

    R = R.merge(
        S,
        on="state_code",
        how="left",
        validate="many_to_one",
    )


    if R[
        "frozen_RNA_state"
    ].isna().any():
        raise RuntimeError(
            "RNA-ATAC rows lack state mapping."
        )


    print(
        "CG4B_FROZEN_STATE_MAPPING_MERGE_PASS"
    )


R[
    "temporal_phase"
] = R[
    "contrast_id"
].map(
    temporal_phase
)


RNA_HC = yes_mask(
    R[
        "RNA_high_confidence"
    ]
)


direction_match = (
    R[
        "RNA_direction"
    ]
    .astype(str)
    .str.upper()
    ==
    R[
        "DA_direction"
    ]
    .astype(str)
    .str.upper()
)


G = R.loc[
    RNA_HC
    &
    direction_match
    &
    R[
        "RNA_gene_symbol"
    ].notna()
].copy()


G = G.loc[
    ~G[
        "RNA_gene_symbol"
    ]
    .astype(str)
    .isin(
        [
            "",
            "nan",
            "None",
        ]
    )
].copy()


print()
print(
    "High-confidence direction-concordant peak-gene rows:",
    len(G)
)


# ----------------------------------------------------------------------
# Gene recurrence ranking.
#
# A gene can have multiple concordant peaks. Therefore:
# - peak_gene_rows = number of supporting peak/contrast relationships
# - states_supported / contrasts_supported capture biological breadth.
# ----------------------------------------------------------------------

GENE = (
    G.groupby(
        "RNA_gene_symbol",
        as_index=False,
    )
    .agg(
        concordant_peak_gene_rows=(
            "RNA_gene_symbol",
            "size",
        ),

        states_supported=(
            "state_code",
            unique_count,
        ),

        contrasts_supported=(
            "contrast_id",
            unique_count,
        ),

        temporal_phases_supported=(
            "temporal_phase",
            unique_count,
        ),

        state_codes=(
            "state_code",
            unique_join,
        ),

        state_names=(
            "frozen_RNA_state",
            unique_join,
        ),

        contrast_ids=(
            "contrast_id",
            unique_join,
        ),

        temporal_phases=(
            "temporal_phase",
            unique_join,
        ),

        directions=(
            "RNA_direction",
            unique_join,
        ),

        median_RNA_log2FC=(
            "RNA_log2FC",
            "median",
        ),

        median_abs_RNA_log2FC=(
            "RNA_log2FC",
            lambda x:
                float(
                    np.nanmedian(
                        np.abs(
                            pd.to_numeric(
                                x,
                                errors="coerce",
                            )
                        )
                    )
                ),
        ),

        minimum_RNA_FDR=(
            "RNA_FDR",
            "min",
        ),
    )
)


GENE = GENE.sort_values(
    [
        "states_supported",
        "contrasts_supported",
        "temporal_phases_supported",
        "concordant_peak_gene_rows",
        "median_abs_RNA_log2FC",
    ],
    ascending=[
        False,
        False,
        False,
        False,
        False,
    ],
).reset_index(
    drop=True
)


GENE[
    "descriptive_rank"
] = np.arange(
    1,
    len(GENE) + 1,
)


GENE = GENE[
    [
        "descriptive_rank",
    ]
    +
    [
        c
        for c in GENE.columns
        if c != "descriptive_rank"
    ]
]


GENE.to_csv(
    TABLES
    / "CG4B_ranked_RNA_ATAC_concordant_genes.tsv",
    sep="\t",
    index=False,
)


GENE.head(
    100
).to_csv(
    TABLES
    / "CG4B_top100_RNA_ATAC_concordant_genes.tsv",
    sep="\t",
    index=False,
)


print()
print("=" * 80)
print("TOP RNA–ATAC DIRECTION-CONCORDANT GENES")
print("=" * 80)

print(
    GENE.head(
        50
    ).to_string(
        index=False
    )
)


# ======================================================================
# PROMOTER-SPECIFIC CONCORDANT GENES, IF ANNOTATION EXISTS
# ======================================================================

context_col = None

for candidate in [
    "peak_genomic_context",
    "genomic_context",
    "nearest_TSS_context",
    "peak_annotation",
    "annotation",
]:

    if candidate in G.columns:

        context_col = candidate
        break


PROMOTER_STATUS = (
    "NO_CONTEXT_COLUMN_AVAILABLE"
)


if context_col is not None:

    promoter_mask = (
        G[
            context_col
        ]
        .astype(str)
        .str.contains(
            "promoter",
            case=False,
            na=False,
        )
    )


    GP = G.loc[
        promoter_mask
    ].copy()


    if len(GP):

        PG = (
            GP.groupby(
                "RNA_gene_symbol",
                as_index=False,
            )
            .agg(
                promoter_concordant_rows=(
                    "RNA_gene_symbol",
                    "size",
                ),

                states_supported=(
                    "state_code",
                    unique_count,
                ),

                contrasts_supported=(
                    "contrast_id",
                    unique_count,
                ),

                state_codes=(
                    "state_code",
                    unique_join,
                ),

                contrast_ids=(
                    "contrast_id",
                    unique_join,
                ),

                directions=(
                    "RNA_direction",
                    unique_join,
                ),

                median_abs_RNA_log2FC=(
                    "RNA_log2FC",
                    lambda x:
                        float(
                            np.nanmedian(
                                np.abs(
                                    pd.to_numeric(
                                        x,
                                        errors="coerce",
                                    )
                                )
                            )
                        ),
                ),
            )
        )


        PG = PG.sort_values(
            [
                "states_supported",
                "contrasts_supported",
                "promoter_concordant_rows",
                "median_abs_RNA_log2FC",
            ],
            ascending=[
                False,
                False,
                False,
                False,
            ],
        )


        PG.to_csv(
            TABLES
            / "CG4B_promoter_RNA_ATAC_concordant_genes.tsv",
            sep="\t",
            index=False,
        )


        PROMOTER_STATUS = (
            f"PASS_{len(PG)}_UNIQUE_GENES"
        )


print()
print(
    "Promoter gene prioritization:",
    PROMOTER_STATUS
)


# ======================================================================
# INTERSECTION: TRI-MODAL TFs THAT ARE ALSO RECURRENT
# RNA–ATAC-CONCORDANT GENES
# ======================================================================

TF_SYMBOLS = set(
    TF[
        "candidate_TF_symbol"
    ]
    .astype(str)
)


GENE_SYMBOLS = set(
    GENE[
        "RNA_gene_symbol"
    ]
    .astype(str)
)


INTERSECTION = sorted(
    TF_SYMBOLS
    &
    GENE_SYMBOLS
)


TF_GENE = (
    TF.loc[
        TF[
            "candidate_TF_symbol"
        ]
        .astype(str)
        .isin(
            INTERSECTION
        )
    ]
    .merge(
        GENE,
        left_on="candidate_TF_symbol",
        right_on="RNA_gene_symbol",
        how="inner",
        suffixes=(
            "_TF",
            "_GENE",
        ),
    )
)


TF_GENE.to_csv(
    TABLES
    / "CG4B_trimodal_TF_and_RNA_ATAC_gene_intersection.tsv",
    sep="\t",
    index=False,
)


print()
print("=" * 80)
print("TRI-MODAL TF ∩ RNA–ATAC-CONCORDANT GENE")
print("=" * 80)

print(
    "TFs in intersection:",
    len(
        INTERSECTION
    )
)


if len(TF_GENE):

    show_cols = [
        c
        for c in [
            "candidate_TF_symbol",
            "trimodal_rows",
            "states_supported_TF",
            "contrasts_supported_TF",
            "concordant_peak_gene_rows",
            "states_supported_GENE",
            "contrasts_supported_GENE",
        ]
        if c in TF_GENE.columns
    ]


    print(
        TF_GENE[
            show_cols
        ]
        .head(
            50
        )
        .to_string(
            index=False
        )
    )


# ======================================================================
# TEMPORAL PHASE COUNTS
# ======================================================================

PHASE_SUMMARY = (
    TRI.groupby(
        [
            "temporal_phase",
            "DA_direction",
        ],
        as_index=False,
    )
    .agg(
        trimodal_rows=(
            "candidate_TF_symbol",
            "size",
        ),

        unique_candidate_TFs=(
            "candidate_TF_symbol",
            unique_count,
        ),

        states=(
            "state_code",
            unique_count,
        ),
    )
)


PHASE_SUMMARY.to_csv(
    TABLES
    / "CG4B_trimodal_temporal_phase_summary.tsv",
    sep="\t",
    index=False,
)


print()
print("=" * 80)
print("TRI-MODAL TEMPORAL PHASE SUMMARY")
print("=" * 80)

print(
    PHASE_SUMMARY.to_string(
        index=False
    )
)


# ======================================================================
# SUPPORT-CLASS CONTEXT
# ======================================================================

ALL = pd.read_csv(
    ALL_TF_SUPPORT,
    sep="\t",
    low_memory=False,
)


if "multiomic_support_class" not in ALL.columns:
    raise RuntimeError(
        "Support-class column missing from complete TF support table."
    )


SUPPORT_CLASSES = (
    ALL[
        "multiomic_support_class"
    ]
    .astype(str)
    .value_counts()
    .rename_axis(
        "multiomic_support_class"
    )
    .reset_index(
        name="rows"
    )
)


SUPPORT_CLASSES.to_csv(
    TABLES
    / "CG4B_all_multiomic_support_class_counts.tsv",
    sep="\t",
    index=False,
)


# ======================================================================
# FINAL SNAPSHOT
# ======================================================================

top_tf = (
    TF.iloc[0][
        "candidate_TF_symbol"
    ]
    if len(TF)
    else None
)


top_gene = (
    GENE.iloc[0][
        "RNA_gene_symbol"
    ]
    if len(GENE)
    else None
)


SNAPSHOT = pd.DataFrame(
    [
        {
            "metric":
                "tri_modal_direction_concordant_rows",
            "value":
                len(TRI),
        },

        {
            "metric":
                "unique_tri_modal_candidate_TFs",
            "value":
                TF[
                    "candidate_TF_symbol"
                ].nunique(),
        },

        {
            "metric":
                "recurrent_multistate_trimodal_TFs_ge3states_ge3contrasts",
            "value":
                len(BROAD_TF),
        },

        {
            "metric":
                "RNA_ATAC_HC_direction_concordant_peak_gene_rows",
            "value":
                len(G),
        },

        {
            "metric":
                "unique_RNA_ATAC_HC_direction_concordant_genes",
            "value":
                GENE[
                    "RNA_gene_symbol"
                ].nunique(),
        },

        {
            "metric":
                "trimodal_TF_RNA_ATAC_gene_intersection",
            "value":
                len(
                    INTERSECTION
                ),
        },

        {
            "metric":
                "top_descriptive_trimodal_TF",
            "value":
                top_tf,
        },

        {
            "metric":
                "top_descriptive_RNA_ATAC_gene",
            "value":
                top_gene,
        },

        {
            "metric":
                "promoter_gene_prioritization",
            "value":
                PROMOTER_STATUS,
        },
    ]
)


SNAPSHOT.to_csv(
    TABLES
    / "CG4B_STAGE4_FINAL_SNAPSHOT.tsv",
    sep="\t",
    index=False,
)


# ======================================================================
# INTERPRETATION GUARDRAILS
# ======================================================================

flags = {
    "tri_modal_rows_expected_204":
        (
            len(TRI)
            == 204
        ),

    "all_trimodal_chromVAR_donor_concordant":
        bool(
            checks[
                "chromVAR_donor_direction_concordant"
            ]
        ),

    "all_trimodal_chromVAR_match_DA_direction":
        bool(
            checks[
                "chromVAR_direction_matches_DA_set"
            ]
        ),

    "all_trimodal_RNA_high_confidence":
        bool(
            checks[
                "RNA_high_confidence"
            ]
        ),

    "all_trimodal_RNA_match_DA_direction":
        bool(
            checks[
                "RNA_direction_matches_DA_set"
            ]
        ),

    "motif_implies_causal_TF_binding":
        False,

    "nearest_gene_implies_direct_peak_gene_regulation":
        False,

    "chromVAR_p_values_generated":
        False,

    "new_cell_level_inference_performed":
        False,

    "ranking_uses_arbitrary_composite_score":
        False,

    "ranking_basis":
        (
            "descriptive recurrence/breadth first: rows, states, "
            "contrasts, temporal phases, then effect magnitude"
        ),
}


with open(
    META
    / "CG4B_interpretation_guardrails.json",
    "w",
) as fh:

    json.dump(
        flags,
        fh,
        indent=2,
    )


# ======================================================================
# FINAL LOCK
# ======================================================================

LOCK = {
    "status":
        "PASS",

    "stage":
        "Stage 4 — gene-level and regulatory interpretation",

    "CG4A_source_lock_present":
        True,

    "Stage3_multimodal_lock_present":
        True,

    "tri_modal_rows":
        int(
            len(TRI)
        ),

    "unique_tri_modal_candidate_TFs":
        int(
            TF[
                "candidate_TF_symbol"
            ].nunique()
        ),

    "recurrent_multistate_trimodal_TFs":
        int(
            len(BROAD_TF)
        ),

    "RNA_ATAC_direction_concordant_peak_gene_rows":
        int(
            len(G)
        ),

    "unique_RNA_ATAC_concordant_genes":
        int(
            GENE[
                "RNA_gene_symbol"
            ].nunique()
        ),

    "candidate_TF_gene_intersection":
        int(
            len(
                INTERSECTION
            )
        ),

    "top_trimodal_TF":
        top_tf,

    "top_RNA_ATAC_gene":
        top_gene,

    "promoter_gene_status":
        PROMOTER_STATUS,

    "guardrails":
        flags,

    "source_sha256":
        {
            "state_map":
                sha256(
                    STATE_MAP
                ),

            "TF_programs":
                sha256(
                    TF_PROGRAMS
                ),

            "RNA_ATAC":
                sha256(
                    RNA_ATAC
                ),

            "all_TF_support":
                sha256(
                    ALL_TF_SUPPORT
                ),
        },
}


with open(
    META
    / "CG4B_STAGE4_FINAL_LOCK.json",
    "w",
) as fh:

    json.dump(
        LOCK,
        fh,
        indent=2,
    )


with open(
    OUT
    / "CG4B_STAGE4_FINAL_LOCK.txt",
    "w",
) as fh:

    fh.write(
        "CG4B_STAGE4_GSE189141_REGULATORY_INTERPRETATION_FINAL_LOCK_PASS\n"
    )

    fh.write(
        "Stage 4 gene-level/regulatory interpretation complete.\n"
    )

    fh.write(
        "Tri-modal evidence = motif enrichment + donor-concordant "
        "chromVAR direction + high-confidence RNA direction concordant "
        "with ATAC DA direction.\n"
    )

    fh.write(
        "Motif support is candidate-TF evidence, not causal binding proof.\n"
    )

    fh.write(
        "Nearest-gene linkage is regulatory association, not direct "
        "enhancer-target proof.\n"
    )


print()
print("=" * 80)
print("CG4B — STAGE-4 FINAL SNAPSHOT")
print("=" * 80)

print(
    SNAPSHOT.to_string(
        index=False
    )
)


print()
print("=" * 80)
print("CG4B — INTERPRETATION GUARDRAILS")
print("=" * 80)

for key, value in flags.items():

    print(
        f"{key}: {value}"
    )


print()
print("=" * 80)
print("CG4B_STAGE4_REGULATORY_PRIORITIZATION_PASS")
print("CG4B_STAGE4_FINAL_LOCK_PASS")
print("STAGE4_GENE_LEVEL_REGULATORY_INTERPRETATION_COMPLETE")
print("=" * 80)
