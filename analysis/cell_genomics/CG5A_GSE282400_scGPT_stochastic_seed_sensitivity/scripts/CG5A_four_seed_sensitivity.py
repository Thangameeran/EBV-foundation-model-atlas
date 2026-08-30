from pathlib import Path
import ast
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd


# ======================================================================
# PATHS
# ======================================================================

ROOT = Path(
    "/mnt/EBV_Data_2TB/EBV_virtualcell"
)

CE = (
    ROOT
    / "cell_genomics_enhancement"
)

FM = (
    ROOT
    / "foundation_model_v2"
)

OUT = (
    CE
    / "CG5A_GSE282400_scGPT_stochastic_seed_sensitivity"
)

SCRIPTS = OUT / "scripts"
LOGS = OUT / "logs"
TABLES = OUT / "tables"
META = OUT / "meta"
SEED_JOBS = OUT / "seed_jobs"


PRIMARY_ROOT = (
    CE
    / "CG2E_B_GSE282400_frozen_scGPT"
)

PRIMARY_JOB = (
    PRIMARY_ROOT
    / "CG2E_B_primary_job.py"
)

PRIMARY_INPUT = (
    PRIMARY_ROOT
    / "input"
    / "CG2E_B_GSE282400_scGPT_raw_input.h5ad"
)

PRIMARY_RUNOUT = (
    PRIMARY_ROOT
    / "primary_seed1701"
)

PRIMARY_EMB = (
    PRIMARY_RUNOUT
    / "embeddings"
    / "atlas_scgpt_frozen_embeddings.npy"
)

PRIMARY_CELL_META = (
    PRIMARY_RUNOUT
    / "meta"
    / "cell_metadata_used_for_embeddings.tsv.gz"
)

PRIMARY_SAMPLE_MEAN = (
    PRIMARY_RUNOUT
    / "embeddings"
    / "sample_mean_scgpt_frozen_embeddings.tsv.gz"
)

SOURCE_SAMPLE_MEAN = (
    FM
    / "step4_scgpt_frozen_embeddings_20260416_150841"
    / "embeddings"
    / "sample_mean_scgpt_frozen_embeddings.tsv.gz"
)


REQUIRED = [
    PRIMARY_JOB,
    PRIMARY_INPUT,
    PRIMARY_EMB,
    PRIMARY_CELL_META,
    PRIMARY_SAMPLE_MEAN,
    SOURCE_SAMPLE_MEAN,
]

for path in REQUIRED:

    if not path.exists():

        raise FileNotFoundError(
            f"Required input missing: {path}"
        )


PRIMARY_SEED = 1701

ALT_SEEDS = [
    2027,
    31415,
    271828,
    424242,
]

ALL_SEEDS = [
    PRIMARY_SEED,
] + ALT_SEEDS


# ======================================================================
# HELPERS
# ======================================================================

def sha256(path):

    h = hashlib.sha256()

    with open(
        path,
        "rb",
    ) as fh:

        for block in iter(
            lambda: fh.read(
                1024 * 1024
            ),
            b"",
        ):

            h.update(
                block
            )

    return h.hexdigest()


def cosine(a, b):

    a = np.asarray(
        a,
        dtype=np.float64,
    )

    b = np.asarray(
        b,
        dtype=np.float64,
    )

    na = np.linalg.norm(
        a
    )

    nb = np.linalg.norm(
        b
    )

    if (
        na == 0
        or nb == 0
    ):

        return np.nan

    return float(
        np.dot(
            a,
            b,
        )
        /
        (
            na
            * nb
        )
    )


def projection_fraction(
    vector,
    axis,
):

    vector = np.asarray(
        vector,
        dtype=np.float64,
    )

    axis = np.asarray(
        axis,
        dtype=np.float64,
    )

    den = float(
        np.dot(
            axis,
            axis,
        )
    )

    if den == 0:

        return np.nan

    return float(
        np.dot(
            vector,
            axis,
        )
        / den
    )


# ======================================================================
# PRIMARY INPUT LOCK
# ======================================================================

PRIMARY_INPUT_SHA = sha256(
    PRIMARY_INPUT
)


print(
    "=" * 80,
    flush=True,
)

print(
    "CG5A — CLEAN FROZEN-scGPT STOCHASTIC SEED SENSITIVITY",
    flush=True,
)

print(
    "=" * 80,
    flush=True,
)

print(
    f"Primary seed: {PRIMARY_SEED}",
    flush=True,
)

print(
    f"Alternate seeds: {ALT_SEEDS}",
    flush=True,
)

print(
    f"Primary input SHA256: {PRIMARY_INPUT_SHA}",
    flush=True,
)


# ======================================================================
# RESOLVE 512 EMBEDDING COLUMNS
# ======================================================================

PRIMARY_MEAN = pd.read_csv(
    PRIMARY_SAMPLE_MEAN,
    sep="\t",
)


def resolve_embedding_columns(df):

    # Most historical outputs use integer-string dimensions.
    numeric_names = [
        c
        for c in df.columns
        if re.fullmatch(
            r"\d+",
            str(c),
        )
    ]

    if len(
        numeric_names
    ) == 512:

        return sorted(
            numeric_names,
            key=lambda x: int(
                str(x)
            ),
        )


    patterns = [
        r"^emb(?:edding)?[_-]?\d+$",
        r"^scgpt[_-]?\d+$",
        r"^dim[_-]?\d+$",
        r"^x\d+$",
        r"^v\d+$",
    ]

    for pattern in patterns:

        cols = [
            c
            for c in df.columns
            if re.fullmatch(
                pattern,
                str(c),
                flags=re.I,
            )
        ]

        if len(
            cols
        ) == 512:

            return sorted(
                cols,
                key=lambda x: int(
                    re.search(
                        r"(\d+)$",
                        str(x),
                    ).group(
                        1
                    )
                ),
            )


    metadata_keywords = (
        "day",
        "time",
        "sample",
        "donor",
        "batch",
        "count",
        "cells",
        "seed",
        "index",
    )

    candidates = []

    for c in df.columns:

        if not pd.api.types.is_numeric_dtype(
            df[c]
        ):

            continue

        lower = str(
            c
        ).lower()

        if any(
            token in lower
            for token in metadata_keywords
        ):

            continue

        candidates.append(
            c
        )


    if len(
        candidates
    ) == 512:

        return candidates


    raise RuntimeError(
        "Could not resolve exactly 512 embedding dimensions. "
        f"Found {len(candidates)} numeric fallback columns."
    )


EMB_COLS = resolve_embedding_columns(
    PRIMARY_MEAN
)


print(
    f"Resolved embedding dimensions: {len(EMB_COLS)}",
    flush=True,
)


# ======================================================================
# RESOLVE CELL-METADATA SAMPLE COLUMN
# ======================================================================

PRIMARY_META = pd.read_csv(
    PRIMARY_CELL_META,
    sep="\t",
    low_memory=False,
)


def resolve_sample_column(df):

    preferred = [
        "sample_unit",
        "sample_std",
        "sample_id",
        "sample",
    ]

    for col in preferred:

        if (
            col in df.columns
            and df[
                col
            ].nunique(
                dropna=False
            )
            == 7
        ):

            return col


    for col in df.columns:

        if df[
            col
        ].nunique(
            dropna=False
        ) != 7:

            continue

        text = " ".join(
            df[
                col
            ]
            .astype(str)
            .drop_duplicates()
            .tolist()
        ).lower()

        if any(
            token in text
            for token in [
                "wt",
                "lpko",
                "uninfect",
                "day",
            ]
        ):

            return col


    raise RuntimeError(
        "Unable to resolve seven-level GSE282400 sample column."
    )


SAMPLE_COL = resolve_sample_column(
    PRIMARY_META
)


print(
    f"Cell-metadata sample column: {SAMPLE_COL}",
    flush=True,
)


# ======================================================================
# CENTROID DERIVATION
# ======================================================================

def derive_centroids(
    embedding_path,
    metadata_path,
):

    E = np.load(
        embedding_path
    )


    if E.shape != (
        40097,
        512,
    ):

        raise RuntimeError(
            f"Unexpected embedding shape: {E.shape}"
        )


    if not np.isfinite(
        E
    ).all():

        raise RuntimeError(
            "Non-finite embeddings encountered."
        )


    M = pd.read_csv(
        metadata_path,
        sep="\t",
        low_memory=False,
    )


    if len(
        M
    ) != len(
        E
    ):

        raise RuntimeError(
            "Embedding / cell metadata row mismatch."
        )


    if SAMPLE_COL not in M.columns:

        raise RuntimeError(
            f"Expected sample column {SAMPLE_COL} absent."
        )


    samples = (
        M[
            SAMPLE_COL
        ]
        .astype(str)
        .to_numpy()
    )


    unique_samples = pd.unique(
        samples
    )


    if len(
        unique_samples
    ) != 7:

        raise RuntimeError(
            f"Expected seven samples; found {len(unique_samples)}."
        )


    rows = []


    for sample in unique_samples:

        mask = (
            samples
            == sample
        )


        centroid = E[
            mask
        ].mean(
            axis=0,
            dtype=np.float64,
        )


        row = {
            "sample_unit":
                str(
                    sample
                ),

            "n_cells":
                int(
                    mask.sum()
                ),
        }


        for c, v in zip(
            EMB_COLS,
            centroid,
        ):

            row[
                c
            ] = float(
                v
            )


        rows.append(
            row
        )


    return pd.DataFrame(
        rows
    )


# ======================================================================
# VALIDATE CENTROID IMPLEMENTATION AGAINST PASSED SEED1701
# ======================================================================

PRIMARY_DERIVED = derive_centroids(
    PRIMARY_EMB,
    PRIMARY_CELL_META,
)


if "sample_unit" not in PRIMARY_MEAN.columns:

    raise RuntimeError(
        "Locked seed1701 sample-mean table lacks sample_unit."
    )


LOCKED = (
    PRIMARY_MEAN[
        [
            "sample_unit",
        ]
        + EMB_COLS
    ]
    .copy()
)


DERIVED = (
    PRIMARY_DERIVED[
        [
            "sample_unit",
        ]
        + EMB_COLS
    ]
    .copy()
)


COMPARE = LOCKED.merge(
    DERIVED,
    on="sample_unit",
    how="inner",
    validate="one_to_one",
    suffixes=(
        "_locked",
        "_derived",
    ),
)


if len(
    COMPARE
) != 7:

    raise RuntimeError(
        "Seed1701 centroid alignment failed."
    )


max_diff = 0.0


for col in EMB_COLS:

    d = np.abs(
        COMPARE[
            f"{col}_locked"
        ].to_numpy(
            dtype=float
        )
        -
        COMPARE[
            f"{col}_derived"
        ].to_numpy(
            dtype=float
        )
    )

    max_diff = max(
        max_diff,
        float(
            d.max()
        ),
    )


print(
    "Primary seed1701 centroid reconstruction max abs diff:",
    max_diff,
    flush=True,
)


if max_diff > 1e-5:

    raise RuntimeError(
        "Centroid reconstruction does not reproduce seed1701."
    )


print(
    "PRIMARY_SEED1701_CENTROID_RECONSTRUCTION_PASS",
    flush=True,
)


# ======================================================================
# PRIMARY SAMPLE-LEVEL METADATA
# ======================================================================

PRIMARY_SAMPLE_METADATA = (
    PRIMARY_MEAN.drop(
        columns=EMB_COLS
    )
    .copy()
)


if PRIMARY_SAMPLE_METADATA[
    "sample_unit"
].duplicated().any():

    raise RuntimeError(
        "Locked primary sample metadata is not unique."
    )


# ======================================================================
# ROBUST AST PATCHER FOR ORIGINAL CG2E-B WRAPPER
# ======================================================================

TEMPLATE = PRIMARY_JOB.read_text()


def replace_top_level_assignment(
    source,
    variable_name,
    replacement_line,
):

    tree = ast.parse(
        source
    )


    matches = []


    for node in tree.body:

        if isinstance(
            node,
            ast.Assign,
        ):

            targets = node.targets

        elif isinstance(
            node,
            ast.AnnAssign,
        ):

            targets = [
                node.target
            ]

        else:

            continue


        for target in targets:

            if (
                isinstance(
                    target,
                    ast.Name,
                )
                and target.id
                == variable_name
            ):

                matches.append(
                    node
                )


    if len(
        matches
    ) != 1:

        raise RuntimeError(
            f"Expected exactly one top-level {variable_name} assignment; "
            f"found {len(matches)}."
        )


    node = matches[
        0
    ]


    if (
        getattr(
            node,
            "lineno",
            None,
        )
        is None
        or getattr(
            node,
            "end_lineno",
            None,
        )
        is None
    ):

        raise RuntimeError(
            f"AST positions unavailable for {variable_name}."
        )


    lines = source.splitlines(
        keepends=True
    )


    start = (
        node.lineno
        - 1
    )

    end = (
        node.end_lineno
    )


    return "".join(
        lines[
            :start
        ]
        +
        [
            replacement_line
            + "\n"
        ]
        +
        lines[
            end:
        ]
    )


def make_seed_wrapper(
    seed,
    seed_root,
):

    # The only structural path change:
    # send this sensitivity run into its own output root.
    patched = replace_top_level_assignment(
        TEMPLATE,
        "OUT",
        f'OUT = Path(r"{seed_root}")',
    )


    # Replace all literal occurrences of the locked primary seed.
    #
    # This updates:
    # - SEED = 1701
    # - primary_seed1701
    # - printed seed
    # - seed recorded in summary / PASS labels
    #
    # No model/preprocessing/checkpoint argument is changed.
    occurrences = patched.count(
        "1701"
    )


    if occurrences < 4:

        raise RuntimeError(
            f"Unexpected primary-seed occurrence count: {occurrences}"
        )


    patched = patched.replace(
        "1701",
        str(
            seed
        ),
    )


    # Syntax must remain valid.
    ast.parse(
        patched
    )


    # Verify OUT and SEED from the newly generated source.
    tree = ast.parse(
        patched
    )


    seed_values = []


    for node in tree.body:

        if not isinstance(
            node,
            ast.Assign,
        ):

            continue


        if not any(
            isinstance(
                t,
                ast.Name,
            )
            and t.id
            == "SEED"
            for t in node.targets
        ):

            continue


        if isinstance(
            node.value,
            ast.Constant,
        ):

            seed_values.append(
                node.value.value
            )


    if seed_values != [
        seed
    ]:

        raise RuntimeError(
            f"Generated wrapper does not contain SEED={seed}; "
            f"observed {seed_values}"
        )


    return patched


# ======================================================================
# PREFLIGHT WRAPPER GENERATION BEFORE GPU WORK
# ======================================================================

print()
print(
    "=" * 80,
    flush=True,
)

print(
    "CG5A WRAPPER GENERATION PREFLIGHT",
    flush=True,
)

print(
    "=" * 80,
    flush=True,
)


for seed in ALT_SEEDS:

    test_root = (
        SEED_JOBS
        / f"seed{seed}"
    )

    test_source = make_seed_wrapper(
        seed,
        test_root,
    )

    if "1701" in test_source:

        raise RuntimeError(
            f"Seed {seed}: primary seed literal remained after patch."
        )

    print(
        f"Seed {seed}: AST wrapper generation PASS",
        flush=True,
    )


print(
    "ALL_FOUR_AST_WRAPPER_GENERATION_PREFLIGHT_PASS",
    flush=True,
)


# ======================================================================
# ALTERNATE-SEED INFERENCE
# ======================================================================

seed_paths = {
    PRIMARY_SEED: {
        "embedding":
            PRIMARY_EMB,

        "metadata":
            PRIMARY_CELL_META,

        "sample_mean":
            PRIMARY_SAMPLE_MEAN,
    }
}


audit_rows = []


for seed in ALT_SEEDS:

    print()
    print(
        "=" * 80,
        flush=True,
    )

    print(
        f"ALTERNATE SEED {seed}",
        flush=True,
    )

    print(
        "=" * 80,
        flush=True,
    )


    seed_root = (
        SEED_JOBS
        / f"seed{seed}"
    )


    # Preserve any abandoned partial directory rather than delete it.
    if seed_root.exists():

        preserved = (
            SEED_JOBS
            / (
                f"seed{seed}.ABANDONED_"
                + time.strftime(
                    "%Y%m%d_%H%M%S"
                )
            )
        )

        seed_root.rename(
            preserved
        )

        print(
            f"Preserved previous partial seed directory: {preserved}",
            flush=True,
        )


    # --------------------------------------------------------------
    # Recreate the directory skeleton expected by the original
    # passed CG2E-B wrapper.
    #
    # In the original primary run these directories already existed.
    # The sensitivity wrapper changes OUT to a fresh seed-specific root,
    # so they must be created before the historical wrapper starts.
    # --------------------------------------------------------------

    seed_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        seed_root
        / "meta"
    ).mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        seed_root
        / "input"
    ).mkdir(
        parents=True,
        exist_ok=True,
    )

    runout_precreate = (
        seed_root
        / f"primary_seed{seed}"
    )

    runout_precreate.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        runout_precreate
        / "meta"
    ).mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        runout_precreate
        / "embeddings"
    ).mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        f"Seed {seed}: expected CG2E-B directory skeleton created",
        flush=True,
    )


    source = make_seed_wrapper(
        seed,
        seed_root,
    )


    job_script = (
        SCRIPTS
        / f"CG5A_seed{seed}_job.py"
    )


    job_script.write_text(
        source
    )


    # Final syntax check.
    compile(
        source,
        str(
            job_script
        ),
        "exec",
    )


    print(
        f"Seed {seed}: AST OUT/SEED patch PASS",
        flush=True,
    )


    seed_log = (
        LOGS
        / f"seed{seed}_wrapper.log"
    )


    print(
        f"Seed {seed}: starting frozen scGPT inference...",
        flush=True,
    )


    with open(
        seed_log,
        "w",
    ) as log_fh:

        proc = subprocess.run(
            [
                sys.executable,
                str(
                    job_script
                ),
            ],
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            text=True,
        )


    wrapper_exit = int(
        proc.returncode
    )


    log_text = seed_log.read_text(
        errors="replace"
    )


    known_centroid_wrapper_error = (
        "Expected 7 sample means, found 40097"
        in log_text
    )


    runout = (
        seed_root
        / f"primary_seed{seed}"
    )


    emb_path = (
        runout
        / "embeddings"
        / "atlas_scgpt_frozen_embeddings.npy"
    )


    meta_path = (
        runout
        / "meta"
        / "cell_metadata_used_for_embeddings.tsv.gz"
    )


    mean_path = (
        runout
        / "embeddings"
        / "sample_mean_scgpt_frozen_embeddings.tsv.gz"
    )


    if wrapper_exit != 0:

        if not known_centroid_wrapper_error:

            tail = "\n".join(
                log_text.splitlines()[
                    -80:
                ]
            )

            raise RuntimeError(
                f"Seed {seed}: unexpected wrapper failure.\n"
                f"Log: {seed_log}\n\n{tail}"
            )


        print(
            f"Seed {seed}: known post-inference 40097-row "
            "metadata merge issue recognized.",
            flush=True,
        )


    if not emb_path.exists():

        raise RuntimeError(
            f"Seed {seed}: embedding file missing."
        )


    if not meta_path.exists():

        raise RuntimeError(
            f"Seed {seed}: embedding metadata missing."
        )


    shape = np.load(
        emb_path,
        mmap_mode="r",
    ).shape


    if shape != (
        40097,
        512,
    ):

        raise RuntimeError(
            f"Seed {seed}: wrong embedding shape {shape}."
        )


    print(
        f"Seed {seed}: embedding shape PASS {shape}",
        flush=True,
    )


    # --------------------------------------------------------------
    # Verify input identity.
    # --------------------------------------------------------------

    seed_input = (
        seed_root
        / "input"
        / "CG2E_B_GSE282400_scGPT_raw_input.h5ad"
    )


    if not seed_input.exists():

        raise RuntimeError(
            f"Seed {seed}: prepared input missing."
        )


    seed_input_sha = sha256(
        seed_input
    )


    if seed_input_sha != PRIMARY_INPUT_SHA:

        raise RuntimeError(
            f"Seed {seed}: prepared input SHA256 differs "
            "from locked primary input."
        )


    print(
        f"Seed {seed}: IDENTICAL_EXTERNAL_INPUT_SHA256_PASS",
        flush=True,
    )


    # --------------------------------------------------------------
    # Reconstruct exactly seven centroids.
    # --------------------------------------------------------------

    centroids = derive_centroids(
        emb_path,
        meta_path,
    )


    primary_samples = set(
        PRIMARY_SAMPLE_METADATA[
            "sample_unit"
        ].astype(str)
    )


    alternate_samples = set(
        centroids[
            "sample_unit"
        ].astype(str)
    )


    if (
        primary_samples
        != alternate_samples
    ):

        raise RuntimeError(
            f"Seed {seed}: target sample labels differ from seed1701."
        )


    corrected = (
        PRIMARY_SAMPLE_METADATA
        .merge(
            centroids[
                [
                    "sample_unit",
                ]
                + EMB_COLS
            ],
            on="sample_unit",
            how="inner",
            validate="one_to_one",
        )
    )


    if len(
        corrected
    ) != 7:

        raise RuntimeError(
            f"Seed {seed}: corrected centroid rows != 7."
        )


    # Preserve erroneous historical expanded TSV when present.
    if mean_path.exists():

        pre_repair = (
            mean_path.parent
            / (
                "sample_mean_scgpt_frozen_embeddings."
                "PRE_REPAIR_40097rows.tsv.gz"
            )
        )

        if not pre_repair.exists():

            mean_path.rename(
                pre_repair
            )


    corrected.to_csv(
        mean_path,
        sep="\t",
        index=False,
        compression="gzip",
    )


    print(
        f"Seed {seed}: corrected sample centroids = 7",
        flush=True,
    )

    print(
        f"Seed {seed}: ALTERNATE_SEED_SAMPLE_CENTROID_REPAIR_PASS",
        flush=True,
    )


    # Input was proved byte-identical; remove duplicate copy only.
    seed_input.unlink()

    try:

        seed_input.parent.rmdir()

    except OSError:

        pass


    seed_paths[
        seed
    ] = {
        "embedding":
            emb_path,

        "metadata":
            meta_path,

        "sample_mean":
            mean_path,
    }


    audit_rows.append(
        {
            "seed":
                seed,

            "wrapper_exit_code":
                wrapper_exit,

            "known_postinference_metadata_merge_issue":
                known_centroid_wrapper_error,

            "embedding_shape":
                "40097x512",

            "input_sha256_matches_primary":
                True,

            "sample_centroids":
                7,

            "training":
                False,

            "fine_tuning":
                False,

            "target_tuning":
                False,

            "embedding_sha256":
                sha256(
                    emb_path
                ),

            "sample_mean_sha256":
                sha256(
                    mean_path
                ),
        }
    )


pd.DataFrame(
    audit_rows
).to_csv(
    TABLES
    / "CG5A_alternate_seed_inference_audit.tsv",
    sep="\t",
    index=False,
)


print()
print(
    "ALL_FOUR_ALTERNATE_SEED_INFERENCES_PASS",
    flush=True,
)


# ======================================================================
# SAMPLE-CENTROID STABILITY
# ======================================================================

stability_rows = []


PRIMARY_TARGET = pd.read_csv(
    PRIMARY_SAMPLE_MEAN,
    sep="\t",
)


for seed in ALT_SEEDS:

    ALT = pd.read_csv(
        seed_paths[
            seed
        ][
            "sample_mean"
        ],
        sep="\t",
    )


    C = (
        PRIMARY_TARGET[
            [
                "sample_unit",
            ]
            + EMB_COLS
        ]
        .merge(
            ALT[
                [
                    "sample_unit",
                ]
                + EMB_COLS
            ],
            on="sample_unit",
            how="inner",
            validate="one_to_one",
            suffixes=(
                "_primary",
                "_alternate",
            ),
        )
    )


    if len(
        C
    ) != 7:

        raise RuntimeError(
            f"Seed {seed}: centroid stability join failed."
        )


    for _, row in C.iterrows():

        a = np.asarray(
            [
                row[
                    f"{c}_primary"
                ]
                for c in EMB_COLS
            ],
            dtype=np.float64,
        )

        b = np.asarray(
            [
                row[
                    f"{c}_alternate"
                ]
                for c in EMB_COLS
            ],
            dtype=np.float64,
        )


        stability_rows.append(
            {
                "seed":
                    seed,

                "sample_unit":
                    row[
                        "sample_unit"
                    ],

                "cosine_vs_seed1701":
                    cosine(
                        a,
                        b,
                    ),

                "euclidean_delta_within_scGPT_space":
                    float(
                        np.linalg.norm(
                            a
                            - b
                        )
                    ),
            }
        )


STABILITY = pd.DataFrame(
    stability_rows
)


STABILITY.to_csv(
    TABLES
    / "CG5A_sample_centroid_stability_vs_seed1701.tsv",
    sep="\t",
    index=False,
)


STABILITY_SUMMARY = (
    STABILITY.groupby(
        "seed",
        as_index=False,
    )
    .agg(
        minimum_centroid_cosine=(
            "cosine_vs_seed1701",
            "min",
        ),

        median_centroid_cosine=(
            "cosine_vs_seed1701",
            "median",
        ),

        maximum_centroid_euclidean_delta=(
            "euclidean_delta_within_scGPT_space",
            "max",
        ),
    )
)


STABILITY_SUMMARY.to_csv(
    TABLES
    / "CG5A_sample_centroid_stability_summary.tsv",
    sep="\t",
    index=False,
)


# ======================================================================
# SOURCE GSE189141 REFERENCE RESPONSE AXES
# ======================================================================

SOURCE = pd.read_csv(
    SOURCE_SAMPLE_MEAN,
    sep="\t",
)


if not all(
    c in SOURCE.columns
    for c in EMB_COLS
):

    raise RuntimeError(
        "Source GSE189141 embedding columns differ from "
        "GSE282400 scGPT coordinates."
    )


parsed = (
    SOURCE[
        "sample_unit"
    ]
    .astype(str)
    .str.extract(
        r"(TX1241|TX1242)_(0|2|5|8)$"
    )
)


SOURCE[
    "cg5_donor"
] = parsed[
    0
]

SOURCE[
    "cg5_day"
] = pd.to_numeric(
    parsed[
        1
    ],
    errors="coerce",
)


SOURCE = SOURCE.loc[
    SOURCE[
        "cg5_donor"
    ].notna()
    &
    SOURCE[
        "cg5_day"
    ].notna()
].copy()


SOURCE[
    "cg5_day"
] = (
    SOURCE[
        "cg5_day"
    ]
    .astype(int)
)


if len(
    SOURCE
) != 8:

    raise RuntimeError(
        f"Expected 8 source GSE189141 samples; found {len(SOURCE)}."
    )


SOURCE_DAY_MEAN = {}


for day in [
    0,
    2,
    5,
    8,
]:

    sub = SOURCE.loc[
        SOURCE[
            "cg5_day"
        ]
        == day,
        EMB_COLS,
    ]


    if len(
        sub
    ) != 2:

        raise RuntimeError(
            f"Expected 2 source donors at Day{day}."
        )


    SOURCE_DAY_MEAN[
        day
    ] = (
        sub.to_numpy(
            dtype=np.float64
        )
        .mean(
            axis=0
        )
    )


SOURCE_RESPONSE = {
    day:
        (
            SOURCE_DAY_MEAN[
                day
            ]
            -
            SOURCE_DAY_MEAN[
                0
            ]
        )
    for day in [
        2,
        5,
        8,
    ]
}


# ======================================================================
# RESOLVE GSE282400 SEVEN-SAMPLE PANEL
# ======================================================================

def classify_target(
    df,
):

    records = []


    metadata_cols = [
        c
        for c in df.columns
        if c not in EMB_COLS
    ]


    for idx, row in df.iterrows():

        text = " ".join(
            str(
                row[
                    c
                ]
            )
            for c in metadata_cols
        ).lower()


        if "uninfect" in text:

            genotype = "DAY0"
            day = 0

        else:

            genotype = None

            if any(
                token in text
                for token in [
                    "lpko",
                    "lp_ko",
                    "lp-ko",
                    "ebna-lp-ko",
                    "ebnalpko",
                ]
            ):

                genotype = "LPKO"

            elif re.search(
                r"(^|[^a-z])wt([^a-z]|$)",
                text,
            ):

                genotype = "WT"


            day = None


            for d in [
                2,
                5,
                8,
            ]:

                patterns = [
                    rf"day[\s_:-]*{d}(?:\D|$)",
                    rf"(^|\D)d[\s_:-]*{d}(?:\D|$)",
                    rf"(^|\D){d}[\s_-]*dpi(?:\D|$)",
                ]

                if any(
                    re.search(
                        p,
                        text,
                    )
                    for p in patterns
                ):

                    day = d
                    break


        records.append(
            {
                "row_index":
                    idx,

                "sample_unit":
                    row[
                        "sample_unit"
                    ],

                "genotype":
                    genotype,

                "day":
                    day,
            }
        )


    R = pd.DataFrame(
        records
    )


    expected = {
        ("DAY0", 0),
        ("WT", 2),
        ("WT", 5),
        ("WT", 8),
        ("LPKO", 2),
        ("LPKO", 5),
        ("LPKO", 8),
    }


    observed = set(
        zip(
            R[
                "genotype"
            ],
            R[
                "day"
            ],
        )
    )


    if observed != expected:

        raise RuntimeError(
            "Could not resolve GSE282400 seven-sample panel.\n"
            + R.to_string(
                index=False
            )
        )


    return R


PANEL = classify_target(
    PRIMARY_TARGET
)


print()
print(
    "=" * 80,
    flush=True,
)

print(
    "RESOLVED GSE282400 PANEL",
    flush=True,
)

print(
    "=" * 80,
    flush=True,
)

print(
    PANEL.to_string(
        index=False
    ),
    flush=True,
)


# ======================================================================
# KEY LOCKED STAGE-2 ENDPOINTS
# ======================================================================

def target_vectors(
    df,
):

    panel = classify_target(
        df
    )


    result = {}


    for _, rec in panel.iterrows():

        row = df.loc[
            rec[
                "row_index"
            ]
        ]


        result[
            (
                rec[
                    "genotype"
                ],
                int(
                    rec[
                        "day"
                    ]
                ),
            )
        ] = row[
            EMB_COLS
        ].to_numpy(
            dtype=np.float64
        )


    return result


def stage2_metrics(
    df,
):

    V = target_vectors(
        df
    )


    baseline = V[
        (
            "DAY0",
            0,
        )
    ]


    WT = {
        day:
            (
                V[
                    (
                        "WT",
                        day,
                    )
                ]
                - baseline
            )
        for day in [
            2,
            5,
            8,
        ]
    }


    KO = {
        day:
            (
                V[
                    (
                        "LPKO",
                        day,
                    )
                ]
                - baseline
            )
        for day in [
            2,
            5,
            8,
        ]
    }


    wt_cos = {
        day:
            cosine(
                WT[
                    day
                ],
                SOURCE_RESPONSE[
                    day
                ],
            )
        for day in [
            2,
            5,
            8,
        ]
    }


    ko_cos = {
        day:
            cosine(
                KO[
                    day
                ],
                SOURCE_RESPONSE[
                    day
                ],
            )
        for day in [
            2,
            5,
            8,
        ]
    }


    wt_fraction = {
        day:
            projection_fraction(
                WT[
                    day
                ],
                SOURCE_RESPONSE[
                    day
                ],
            )
        for day in [
            2,
            5,
            8,
        ]
    }


    ko_fraction = {
        day:
            projection_fraction(
                KO[
                    day
                ],
                SOURCE_RESPONSE[
                    day
                ],
            )
        for day in [
            2,
            5,
            8,
        ]
    }


    return {
        "WT_day2_matched_source_cosine":
            wt_cos[
                2
            ],

        "WT_day5_matched_source_cosine":
            wt_cos[
                5
            ],

        "WT_day8_matched_source_cosine":
            wt_cos[
                8
            ],

        "WT_mean_matched_source_cosine":
            float(
                np.mean(
                    list(
                        wt_cos.values()
                    )
                )
            ),

        "LPKO_day2_matched_source_cosine":
            ko_cos[
                2
            ],

        "LPKO_day5_matched_source_cosine":
            ko_cos[
                5
            ],

        "LPKO_day8_matched_source_cosine":
            ko_cos[
                8
            ],

        "LPKO_mean_matched_source_cosine":
            float(
                np.mean(
                    list(
                        ko_cos.values()
                    )
                )
            ),

        "WT_day2_source_axis_fraction":
            wt_fraction[
                2
            ],

        "WT_day5_source_axis_fraction":
            wt_fraction[
                5
            ],

        "WT_day8_source_axis_fraction":
            wt_fraction[
                8
            ],

        "LPKO_day2_source_axis_fraction":
            ko_fraction[
                2
            ],

        "LPKO_day5_source_axis_fraction":
            ko_fraction[
                5
            ],

        "LPKO_day8_source_axis_fraction":
            ko_fraction[
                8
            ],

        "LPKO_minus_WT_day2_source_axis_fraction":
            (
                ko_fraction[
                    2
                ]
                -
                wt_fraction[
                    2
                ]
            ),

        "LPKO_minus_WT_day5_source_axis_fraction":
            (
                ko_fraction[
                    5
                ]
                -
                wt_fraction[
                    5
                ]
            ),

        "LPKO_minus_WT_day8_source_axis_fraction":
            (
                ko_fraction[
                    8
                ]
                -
                wt_fraction[
                    8
                ]
            ),
    }


# ======================================================================
# VALIDATE METRIC IMPLEMENTATION AGAINST LOCKED STAGE-2 VALUES
#
# Only use values explicitly locked in Stage 2:
#   scGPT WT mean matched-day cosine = 0.652860
#   scGPT WT Day8 cosine             = 0.669189
#   scGPT Day8 LPKO-WT axis delta    = -0.433972
# ======================================================================

PRIMARY_METRICS = stage2_metrics(
    PRIMARY_TARGET
)


EXPECTED = {
    "WT_mean_matched_source_cosine":
        0.652860,

    "WT_day8_matched_source_cosine":
        0.669189,

    "LPKO_minus_WT_day8_source_axis_fraction":
        -0.433972,
}


print()
print(
    "=" * 80,
    flush=True,
)

print(
    "PRIMARY SEED1701 LOCKED STAGE-2 METRIC REPRODUCTION",
    flush=True,
)

print(
    "=" * 80,
    flush=True,
)


for metric, expected in EXPECTED.items():

    observed = float(
        PRIMARY_METRICS[
            metric
        ]
    )

    delta = (
        observed
        - expected
    )

    print(
        f"{metric}: observed={observed:.9f} "
        f"locked≈{expected:.6f} "
        f"delta={delta:.9f}",
        flush=True,
    )


    if abs(
        delta
    ) > 5e-4:

        raise RuntimeError(
            f"Primary Stage-2 metric reproduction failed: {metric}. "
            "Alternate-seed inference succeeded, but endpoint "
            "interpretation is intentionally stopped."
        )


print(
    "PRIMARY_CG2F_SCGPT_KEY_METRICS_REPRODUCTION_PASS",
    flush=True,
)


# ======================================================================
# ALL FIVE SEEDS
# ======================================================================

metric_rows = []


for seed in ALL_SEEDS:

    DF = pd.read_csv(
        seed_paths[
            seed
        ][
            "sample_mean"
        ],
        sep="\t",
    )


    metrics = stage2_metrics(
        DF
    )


    row = {
        "seed":
            seed,

        "primary":
            (
                seed
                == PRIMARY_SEED
            ),
    }

    row.update(
        metrics
    )

    metric_rows.append(
        row
    )


METRICS = pd.DataFrame(
    metric_rows
)


METRICS.to_csv(
    TABLES
    / "CG5A_scGPT_stage2_metrics_all_five_seeds.tsv",
    sep="\t",
    index=False,
)


# ======================================================================
# SEED-RANGE SUMMARY
# ======================================================================

summary_rows = []


for metric in [
    "WT_mean_matched_source_cosine",
    "WT_day8_matched_source_cosine",
    "LPKO_mean_matched_source_cosine",
    "LPKO_minus_WT_day2_source_axis_fraction",
    "LPKO_minus_WT_day5_source_axis_fraction",
    "LPKO_minus_WT_day8_source_axis_fraction",
]:

    primary_value = float(
        METRICS.loc[
            METRICS[
                "seed"
            ]
            == PRIMARY_SEED,
            metric,
        ].iloc[
            0
        ]
    )


    alt = METRICS.loc[
        METRICS[
            "seed"
        ]
        != PRIMARY_SEED,
        metric,
    ].to_numpy(
        dtype=float
    )


    summary_rows.append(
        {
            "metric":
                metric,

            "seed1701":
                primary_value,

            "alternate_seed_min":
                float(
                    alt.min()
                ),

            "alternate_seed_median":
                float(
                    np.median(
                        alt
                    )
                ),

            "alternate_seed_max":
                float(
                    alt.max()
                ),

            "maximum_absolute_delta_from_seed1701":
                float(
                    np.max(
                        np.abs(
                            alt
                            - primary_value
                        )
                    )
                ),
        }
    )


SEED_RANGE = pd.DataFrame(
    summary_rows
)


SEED_RANGE.to_csv(
    TABLES
    / "CG5A_stage2_metric_seed_range_summary.tsv",
    sep="\t",
    index=False,
)


# ======================================================================
# SCIENTIFIC STABILITY FLAGS
#
# Locked Stage-2 PCA comparator:
#   broad WT mean matched-day cosine = 0.876199
#   Day8 LPKO-WT source-axis delta   = -0.172173
# ======================================================================

PCA_WT_MEAN = 0.876199
PCA_DAY8_DELTA = -0.172173


flags = {
    "all_five_seeds_keep_PCA_stronger_for_broad_WT_transfer":
        bool(
            (
                METRICS[
                    "WT_mean_matched_source_cosine"
                ]
                <
                PCA_WT_MEAN
            ).all()
        ),

    "all_five_seeds_keep_day8_LPKO_minus_WT_delta_negative":
        bool(
            (
                METRICS[
                    "LPKO_minus_WT_day8_source_axis_fraction"
                ]
                < 0
            ).all()
        ),

    "all_five_seeds_keep_scGPT_day8_LPKO_departure_more_negative_than_PCA":
        bool(
            (
                METRICS[
                    "LPKO_minus_WT_day8_source_axis_fraction"
                ]
                <
                PCA_DAY8_DELTA
            ).all()
        ),

    "seed_ranges_are_confidence_intervals":
        False,

    "biological_replicate_inference":
        False,

    "training":
        False,

    "fine_tuning":
        False,

    "target_tuning":
        False,
}


with open(
    META
    / "CG5A_scientific_stability_flags.json",
    "w",
) as fh:

    json.dump(
        flags,
        fh,
        indent=2,
    )


# ======================================================================
# FINAL SNAPSHOT
# ======================================================================

SNAPSHOT = METRICS[
    [
        "seed",
        "primary",
        "WT_mean_matched_source_cosine",
        "WT_day8_matched_source_cosine",
        "LPKO_mean_matched_source_cosine",
        "LPKO_minus_WT_day2_source_axis_fraction",
        "LPKO_minus_WT_day5_source_axis_fraction",
        "LPKO_minus_WT_day8_source_axis_fraction",
    ]
].copy()


SNAPSHOT.to_csv(
    TABLES
    / "CG5A_FINAL_SEED_SENSITIVITY_SNAPSHOT.tsv",
    sep="\t",
    index=False,
)


LOCK = {
    "status":
        "PASS",

    "primary_seed":
        PRIMARY_SEED,

    "alternate_seeds":
        ALT_SEEDS,

    "same_external_input":
        True,

    "external_input_sha256":
        PRIMARY_INPUT_SHA,

    "same_frozen_scGPT_recipe":
        True,

    "same_max_length":
        1200,

    "only_intended_variable":
        "RNG seed controlling stochastic token sampling",

    "primary_stage2_key_metrics_reproduced":
        True,

    "scientific_stability_flags":
        flags,

    "outputs": {
        "metrics":
            str(
                TABLES
                / "CG5A_scGPT_stage2_metrics_all_five_seeds.tsv"
            ),

        "stability":
            str(
                TABLES
                / "CG5A_sample_centroid_stability_summary.tsv"
            ),

        "snapshot":
            str(
                TABLES
                / "CG5A_FINAL_SEED_SENSITIVITY_SNAPSHOT.tsv"
            ),
    },
}


with open(
    META
    / "CG5A_FINAL_LOCK.json",
    "w",
) as fh:

    json.dump(
        LOCK,
        fh,
        indent=2,
    )


with open(
    OUT
    / "CG5A_PASS.txt",
    "w",
) as fh:

    fh.write(
        "CG5A_GSE282400_SCGPT_STOCHASTIC_SEED_SENSITIVITY_PASS\n"
    )


print()
print(
    "=" * 80,
    flush=True,
)

print(
    "CG5A — SAMPLE CENTROID STABILITY",
    flush=True,
)

print(
    "=" * 80,
    flush=True,
)

print(
    STABILITY_SUMMARY.to_string(
        index=False
    ),
    flush=True,
)


print()
print(
    "=" * 80,
    flush=True,
)

print(
    "CG5A — FINAL SEED SENSITIVITY SNAPSHOT",
    flush=True,
)

print(
    "=" * 80,
    flush=True,
)

print(
    SNAPSHOT.to_string(
        index=False
    ),
    flush=True,
)


print()
print(
    "=" * 80,
    flush=True,
)

print(
    "CG5A — SCIENTIFIC STABILITY FLAGS",
    flush=True,
)

print(
    "=" * 80,
    flush=True,
)


for key, value in flags.items():

    print(
        f"{key}: {value}",
        flush=True,
    )


print()
print(
    "CG5A_SCGPT_STOCHASTIC_SEED_SENSITIVITY_PASS",
    flush=True,
)

print(
    "=" * 80,
    flush=True,
)
