from pathlib import Path
import hashlib
import json
import re

import pandas as pd


ROOT = Path("/mnt/EBV_Data_2TB/EBV_virtualcell")
CE = ROOT / "cell_genomics_enhancement"

OUT = CE / "CG6A_PUBLICATION_SOURCE_FREEZE_AND_FIGURE_STORYBOARD"
TABLES = OUT / "tables"
META = OUT / "meta"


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


def safe_text(path):

    try:

        if path.suffix == ".gz":
            return ""

        if path.stat().st_size > 5_000_000:
            return ""

        return path.read_text(
            errors="ignore"
        )

    except Exception:
        return ""


# ======================================================================
# STAGE DIRECTORY INVENTORY
# ======================================================================

stage_dirs = []

for p in sorted(
    CE.iterdir()
):

    if not p.is_dir():
        continue

    m = re.match(
        r"CG([1-5])[A-Z0-9_]*",
        p.name,
    )

    if not m:
        continue

    stage_dirs.append(
        {
            "stage":
                int(m.group(1)),

            "directory_name":
                p.name,

            "path":
                str(p),
        }
    )


D = pd.DataFrame(
    stage_dirs
)


if D.empty:
    raise RuntimeError(
        "No CG1–CG5 directories found."
    )


D.to_csv(
    TABLES
    / "CG6A_stage1_to_stage5_directory_inventory.tsv",
    sep="\t",
    index=False,
)


print("=" * 80)
print("CG6A — STAGE DIRECTORY INVENTORY")
print("=" * 80)

print(
    D.to_string(
        index=False
    )
)


# ======================================================================
# PASS / FINAL-LOCK MANIFEST
# ======================================================================

pass_rows = []

for row in stage_dirs:

    root = Path(
        row[
            "path"
        ]
    )

    for p in root.rglob(
        "*"
    ):

        if not p.is_file():
            continue

        name = p.name.lower()

        if not any(
            token in name
            for token in [
                "pass",
                "final_lock",
                "final-lock",
            ]
        ):
            continue

        text = safe_text(
            p
        )

        pass_rows.append(
            {
                "stage":
                    row[
                        "stage"
                    ],

                "checkpoint_directory":
                    row[
                        "directory_name"
                    ],

                "file":
                    p.name,

                "path":
                    str(p),

                "sha256":
                    sha256(
                        p
                    ),

                "text_preview":
                    text[:500]
                    .replace(
                        "\n",
                        " | ",
                    ),
            }
        )


P = pd.DataFrame(
    pass_rows
)


if P.empty:
    raise RuntimeError(
        "No PASS/final-lock artifacts detected."
    )


P.to_csv(
    TABLES
    / "CG6A_pass_and_final_lock_manifest.tsv",
    sep="\t",
    index=False,
)


print()
print("=" * 80)
print("CG6A — PASS / FINAL LOCK ARTIFACTS")
print("=" * 80)

print(
    P[
        [
            "stage",
            "checkpoint_directory",
            "file",
            "path",
        ]
    ].to_string(
        index=False
    )
)


# ======================================================================
# CANDIDATE PUBLICATION TABLES
# ======================================================================

keywords = [
    "summary",
    "snapshot",
    "metric",
    "metrics",
    "result",
    "results",
    "transfer",
    "cosine",
    "rsa",
    "robust",
    "sensitivity",
    "concordance",
    "trajectory",
    "loading",
    "pca",
    "gene",
    "tf",
    "motif",
    "chromvar",
    "program",
    "ranked",
    "intersection",
]


table_rows = []

for row in stage_dirs:

    root = Path(
        row[
            "path"
        ]
    )

    for p in root.rglob(
        "*"
    ):

        if not p.is_file():
            continue

        lower = p.name.lower()

        if not (
            lower.endswith(
                ".tsv"
            )
            or lower.endswith(
                ".tsv.gz"
            )
            or lower.endswith(
                ".csv"
            )
            or lower.endswith(
                ".json"
            )
        ):
            continue

        if not any(
            k in lower
            for k in keywords
        ):
            continue

        table_rows.append(
            {
                "stage":
                    row[
                        "stage"
                    ],

                "checkpoint_directory":
                    row[
                        "directory_name"
                    ],

                "file":
                    p.name,

                "size_bytes":
                    p.stat().st_size,

                "path":
                    str(p),

                "sha256":
                    sha256(
                        p
                    ),
            }
        )


T = pd.DataFrame(
    table_rows
)


if T.empty:
    raise RuntimeError(
        "No candidate publication tables found."
    )


T = T.sort_values(
    [
        "stage",
        "checkpoint_directory",
        "file",
    ]
)


T.to_csv(
    TABLES
    / "CG6A_candidate_publication_tables.tsv",
    sep="\t",
    index=False,
)


print()
print("=" * 80)
print("CG6A — CANDIDATE PUBLICATION TABLES")
print("=" * 80)

print(
    T[
        [
            "stage",
            "checkpoint_directory",
            "file",
            "size_bytes",
        ]
    ].to_string(
        index=False
    )
)


# ======================================================================
# LOCKED FIGURE STORYBOARD
#
# This is a scientific storyboard only.
# Exact panels will be generated in CG6B after source-file review.
# ======================================================================

storyboard = pd.DataFrame(
    [
        {
            "figure":
                "Figure 1",

            "purpose":
                "Study design and sample-aware multimodal framework",

            "primary_message":
                (
                    "Three EBV-related single-cell datasets are analyzed "
                    "with sample-aware representation benchmarking and "
                    "independent external/multimodal validation."
                ),

            "source_stage":
                "Original atlas + locked cohort metadata",

            "planned_panels":
                (
                    "dataset schematic; sample-unit overview; "
                    "representation workflow; validation design"
                ),
        },

        {
            "figure":
                "Figure 2",

            "purpose":
                "Foundation-model versus conventional-expression benchmarking",

            "primary_message":
                (
                    "Representation performance is endpoint-dependent; "
                    "PCA is a competitive baseline and foundation models "
                    "do not universally dominate."
                ),

            "source_stage":
                "Stage 1",

            "planned_panels":
                (
                    "LOSO benchmark; GSE189141 donor response geometry; "
                    "cross-context comparison"
                ),
        },

        {
            "figure":
                "Figure 3",

            "purpose":
                "Independent GSE282400 external validation",

            "primary_message":
                (
                    "PCA transfers the broad WT infection trajectory most "
                    "strongly, whereas frozen scGPT/Geneformer show larger "
                    "late EBNA-LP-knockout departure."
                ),

            "source_stage":
                "Stage 2",

            "planned_panels":
                (
                    "WT matched-day transfer; Day8 LPKO-WT departure; "
                    "equal-cell sensitivity"
                ),
        },

        {
            "figure":
                "Figure 4",

            "purpose":
                "Independent paired scATAC validation",

            "primary_message":
                (
                    "The transcriptional infection trajectory corresponds "
                    "to reproducible cross-donor chromatin remodeling."
                ),

            "source_stage":
                "Stage 3",

            "planned_panels":
                (
                    "ATAC temporal trajectory; cross-donor time recognition; "
                    "ATAC-RNA RSA; LSI/equal-cell sensitivity"
                ),
        },

        {
            "figure":
                "Figure 5",

            "purpose":
                "Integrated regulatory programs",

            "primary_message":
                (
                    "RNA and ATAC identify coordinated regulatory remodeling "
                    "with a recurrent AP-1-centered program and state-selective "
                    "immune/differentiation regulators."
                ),

            "source_stage":
                "Stage 4",

            "planned_panels":
                (
                    "RNA-ATAC concordance; recurrent tri-modal TFs; "
                    "temporal program structure; selected TF/gene examples"
                ),
        },

        {
            "figure":
                "Figure 6",

            "purpose":
                "Cross-system context constraint and robustness",

            "primary_message":
                (
                    "Shared representations preserve reproducible biology "
                    "within matched systems but transfer incompletely across "
                    "distinct EBV contexts; major conclusions are robust."
                ),

            "source_stage":
                "Original cross-context + Stage 5",

            "planned_panels":
                (
                    "cross-context response geometry; classification; "
                    "robustness summary; final conceptual model"
                ),
        },
    ]
)


storyboard.to_csv(
    TABLES
    / "CG6A_main_figure_storyboard.tsv",
    sep="\t",
    index=False,
)


print()
print("=" * 80)
print("CG6A — MAIN FIGURE STORYBOARD")
print("=" * 80)

print(
    storyboard.to_string(
        index=False
    )
)


# ======================================================================
# RESULTS-SECTION STORYBOARD
# ======================================================================

results = pd.DataFrame(
    [
        {
            "section":
                1,

            "working_heading":
                (
                    "Sample-aware benchmarking distinguishes broad "
                    "expression geometry from representation-specific signal"
                ),

            "source":
                "Stage 1",
        },

        {
            "section":
                2,

            "working_heading":
                (
                    "Independent EBNA-LP perturbation reveals differential "
                    "transfer of infection and perturbation geometry"
                ),

            "source":
                "Stage 2",
        },

        {
            "section":
                3,

            "working_heading":
                (
                    "Paired chromatin accessibility independently validates "
                    "the EBV infection trajectory"
                ),

            "source":
                "Stage 3",
        },

        {
            "section":
                4,

            "working_heading":
                (
                    "Integrated RNA-ATAC analysis identifies recurrent "
                    "and state-selective regulatory programs"
                ),

            "source":
                "Stage 4",
        },

        {
            "section":
                5,

            "working_heading":
                (
                    "Representation-level conclusions are robust to "
                    "sampling, dimensionality, and stochastic encoding"
                ),

            "source":
                "Stage 5",
        },

        {
            "section":
                6,

            "working_heading":
                (
                    "Cross-system transfer remains context-constrained "
                    "despite reproducible within-system trajectories"
                ),

            "source":
                "Original atlas + Stages 1–5 synthesis",
        },
    ]
)


results.to_csv(
    TABLES
    / "CG6A_results_section_storyboard.tsv",
    sep="\t",
    index=False,
)


# ======================================================================
# PUBLICATION GUARDRAILS
# ======================================================================

guardrails = {
    "new_analysis_in_CG6A":
        False,

    "locked_results_modified":
        False,

    "PCA_treated_as_serious_baseline":
        True,

    "foundation_model_universal_superiority_claim":
        False,

    "cells_treated_as_biological_replicates":
        False,

    "downsampling_ranges_called_confidence_intervals":
        False,

    "cross_modal_absolute_distance_comparison":
        False,

    "motif_called_direct_TF_binding":
        False,

    "nearest_gene_called_proven_regulatory_target":
        False,

    "GSE282400_cell_level_significance":
        False,

    "GSE189141_population_level_significance":
        False,
}


with open(
    META
    / "CG6A_publication_guardrails.json",
    "w",
) as fh:

    json.dump(
        guardrails,
        fh,
        indent=2,
    )


# ======================================================================
# FINAL LOCK
# ======================================================================

final = {
    "status":
        "PASS",

    "stage":
        "CG6A — publication-source freeze and figure storyboard",

    "locked_stage_directories_found":
        int(
            D[
                "stage"
            ].nunique()
        ),

    "candidate_publication_artifacts":
        int(
            len(
                T
            )
        ),

    "main_figures_planned":
        int(
            len(
                storyboard
            )
        ),

    "results_sections_planned":
        int(
            len(
                results
            )
        ),

    "new_analysis":
        False,

    "guardrails":
        guardrails,
}


with open(
    META
    / "CG6A_FINAL_LOCK.json",
    "w",
) as fh:

    json.dump(
        final,
        fh,
        indent=2,
    )


(
    OUT
    / "CG6A_PASS.txt"
).write_text(
    "CG6A_PUBLICATION_SOURCE_FREEZE_AND_FIGURE_STORYBOARD_PASS\n"
)


print()
print("=" * 80)
print("CG6A FINAL SUMMARY")
print("=" * 80)

print(
    json.dumps(
        final,
        indent=2,
    )
)

print()
print(
    "CG6A_PUBLICATION_SOURCE_FREEZE_AND_FIGURE_STORYBOARD_PASS"
)
