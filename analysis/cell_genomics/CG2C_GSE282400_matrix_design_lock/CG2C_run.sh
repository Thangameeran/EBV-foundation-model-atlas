#!/usr/bin/env bash

set -euo pipefail

ROOT="/media/user/新增磁碟區1/EBV_virtualcell"

CG2B="$ROOT/cell_genomics_enhancement/CG2B_GSE282400_acquisition"
OUT="$ROOT/cell_genomics_enhancement/CG2C_GSE282400_matrix_design_lock"

TAR="$CG2B/raw_download/GSE282400_RAW.tar"
SOFT="$CG2B/metadata/GSE282400_family.soft.gz"

EXTRACT="$OUT/extracted"

PY="$ROOT/foundation_model_v2/.venv_scgpt_runtime_py311/bin/python"

if [ ! -x "$PY" ]; then
    PY="$ROOT/foundation_model_v2/.venv_scgpt_prep/bin/python"
fi


echo "========================================================================"
echo "CELL GENOMICS ENHANCEMENT — CG2C"
echo "CONTROLLED EXTRACTION + MATRIX / SAMPLE-DESIGN LOCK"
echo "========================================================================"
date


# ======================================================================
# 1. Input integrity gates
# ======================================================================

echo
echo "========================================================================"
echo "1. INPUT INTEGRITY"
echo "========================================================================"

test -s "$TAR"
test -s "$SOFT"

tar -tf "$TAR" >/dev/null
gzip -t "$SOFT"

N_ARCHIVE="$(tar -tf "$TAR" | wc -l)"

echo "Archive members: $N_ARCHIVE"

if [ "$N_ARCHIVE" -ne 21 ]; then
    echo "ERROR: expected 21 archive members."
    exit 21
fi

echo "CG2C_INPUT_INTEGRITY_PASS"


# ======================================================================
# 2. Refuse to overwrite a locked CG2C
# ======================================================================

if [ -f "$OUT/CG2C_PASS.txt" ]; then
    echo
    echo "ERROR: CG2C already locked."
    echo "Refusing to overwrite passed results."
    exit 22
fi


# ======================================================================
# 3. Controlled extraction
# ======================================================================

echo
echo "========================================================================"
echo "2. CONTROLLED EXTRACTION"
echo "========================================================================"

if [ -d "$EXTRACT" ]; then
    echo "Removing incomplete CG2C extraction only:"
    echo "$EXTRACT"
    rm -rf "$EXTRACT"
fi

mkdir -p "$EXTRACT"

tar \
    --extract \
    --file="$TAR" \
    --directory="$EXTRACT" \
    --no-same-owner \
    --no-same-permissions

N_EXTRACTED="$(find "$EXTRACT" -type f | wc -l)"

echo "Extracted files: $N_EXTRACTED"

if [ "$N_EXTRACTED" -ne 21 ]; then
    echo "ERROR: expected exactly 21 extracted files."
    exit 23
fi

echo "CONTROLLED_EXTRACTION_PASS"


# ======================================================================
# 4. Persistent file inventory + hashes
# ======================================================================

echo
echo "========================================================================"
echo "3. EXTRACTED FILE INVENTORY"
echo "========================================================================"

find "$EXTRACT" \
    -type f \
    -printf '%s\t%p\n' \
    | sort -k2 \
    | tee "$OUT/CG2C_extracted_file_inventory.tsv"

find "$EXTRACT" \
    -type f \
    -print0 \
    | sort -z \
    | xargs -0 sha256sum \
    > "$OUT/CG2C_extracted_files.sha256"

echo
echo "EXTRACTED_SHA256_MANIFEST_PASS"


# ======================================================================
# 5. Structured scientific audit
# ======================================================================

"$PY" - <<'PY'

import gzip
import hashlib
import json
import re
from pathlib import Path

import pandas as pd


ROOT = Path(
    "/media/user/新增磁碟區1/EBV_virtualcell"
)

CG2B = (
    ROOT
    / "cell_genomics_enhancement"
    / "CG2B_GSE282400_acquisition"
)

OUT = (
    ROOT
    / "cell_genomics_enhancement"
    / "CG2C_GSE282400_matrix_design_lock"
)

EXTRACT = OUT / "extracted"

SOFT = (
    CG2B
    / "metadata"
    / "GSE282400_family.soft.gz"
)


# ======================================================================
# Locked design from official GEO metadata
# ======================================================================

DESIGN = {
    "GSM8642542": {
        "title": "Day0_Uninfected",
        "day": 0,
        "genotype": "UNINFECTED",
        "infection_state": "uninfected",
    },

    "GSM8642543": {
        "title": "Day2_LPKO",
        "day": 2,
        "genotype": "LPKO",
        "infection_state": "infected",
    },

    "GSM8642544": {
        "title": "Day 2_WT",
        "day": 2,
        "genotype": "WT",
        "infection_state": "infected",
    },

    "GSM8642545": {
        "title": "Day5_LPKO",
        "day": 5,
        "genotype": "LPKO",
        "infection_state": "infected",
    },

    "GSM8642546": {
        "title": "Day5_WT",
        "day": 5,
        "genotype": "WT",
        "infection_state": "infected",
    },

    "GSM8642547": {
        "title": "Day8_LPKO",
        "day": 8,
        "genotype": "LPKO",
        "infection_state": "infected",
    },

    "GSM8642548": {
        "title": "Day8_WT",
        "day": 8,
        "genotype": "WT",
        "infection_state": "infected",
    },
}

EXPECTED = list(DESIGN)


# ======================================================================
# Helpers
# ======================================================================

def classify_file(path):

    name = path.name.lower()

    if name.endswith(".mtx.gz"):
        return "matrix"

    if (
        "barcode" in name
        and
        name.endswith(".tsv.gz")
    ):
        return "barcodes"

    if (
        (
            "feature" in name
            or
            "gene" in name
        )
        and
        name.endswith(".tsv.gz")
    ):
        return "features"

    return None


def count_gzip_lines(path):

    n = 0

    with gzip.open(
        path,
        "rt",
        errors="replace"
    ) as fh:

        for _ in fh:
            n += 1

    return n


def read_mtx_header(path):

    with gzip.open(
        path,
        "rt",
        errors="replace"
    ) as fh:

        header = fh.readline().strip()

        if not header.startswith(
            "%%MatrixMarket"
        ):
            raise RuntimeError(
                f"Invalid MatrixMarket header: {path}"
            )

        for line in fh:

            line = line.strip()

            if (
                not line
                or
                line.startswith("%")
            ):
                continue

            parts = line.split()

            if len(parts) != 3:
                raise RuntimeError(
                    f"Bad matrix dimension line in {path}: {line}"
                )

            return tuple(
                map(
                    int,
                    parts
                )
            )

    raise RuntimeError(
        f"No dimension line found: {path}"
    )


def decompressed_sha256(path):

    h = hashlib.sha256()

    with gzip.open(
        path,
        "rb"
    ) as fh:

        for block in iter(
            lambda: fh.read(
                1024 * 1024
            ),
            b""
        ):
            h.update(block)

    return h.hexdigest()


# ======================================================================
# 1. Discover 7 × 3 files
# ======================================================================

print()
print("=" * 78)
print("A. EXTRACTED SAMPLE FILE STRUCTURE")
print("=" * 78)

files = sorted(
    p
    for p in EXTRACT.rglob("*")
    if p.is_file()
)

if len(files) != 21:

    raise RuntimeError(
        f"Expected 21 extracted files; found {len(files)}"
    )


rows = []

for path in files:

    m = re.search(
        r"GSM\d+",
        path.name
    )

    if not m:

        raise RuntimeError(
            f"No GSM accession in filename: {path.name}"
        )

    gsm = m.group(0)

    kind = classify_file(
        path
    )

    if kind is None:

        raise RuntimeError(
            f"Could not classify: {path.name}"
        )

    rows.append({
        "gsm":
            gsm,

        "kind":
            kind,

        "filename":
            path.name,

        "size_bytes":
            path.stat().st_size,

        "path":
            str(path)
    })


inventory = pd.DataFrame(
    rows
)


if sorted(
    inventory["gsm"]
    .unique()
    .tolist()
) != sorted(EXPECTED):

    raise RuntimeError(
        "Observed GSM set does not equal expected seven samples."
    )


count_table = (
    inventory
    .groupby(
        [
            "gsm",
            "kind"
        ]
    )
    .size()
    .unstack(
        fill_value=0
    )
)


print(
    count_table.to_string()
)


for gsm in EXPECTED:

    for kind in [
        "matrix",
        "barcodes",
        "features"
    ]:

        if int(
            count_table.loc[
                gsm,
                kind
            ]
        ) != 1:

            raise RuntimeError(
                f"{gsm}: expected exactly one {kind} file."
            )


print()
print(
    "SEVEN_COMPLETE_10X_TRIPLETS_PASS"
)


# ======================================================================
# 2. Matrix dimension consistency
# ======================================================================

print()
print("=" * 78)
print("B. MATRIX DIMENSION / BARCODE / FEATURE CONSISTENCY")
print("=" * 78)


matrix_rows = []


for gsm in EXPECTED:

    sub = inventory.loc[
        inventory[
            "gsm"
        ].eq(
            gsm
        )
    ]


    mtx = Path(
        sub.loc[
            sub["kind"].eq(
                "matrix"
            ),
            "path"
        ].iloc[0]
    )

    barcodes = Path(
        sub.loc[
            sub["kind"].eq(
                "barcodes"
            ),
            "path"
        ].iloc[0]
    )

    features = Path(
        sub.loc[
            sub["kind"].eq(
                "features"
            ),
            "path"
        ].iloc[0]
    )


    n_features, n_cells, nnz = (
        read_mtx_header(
            mtx
        )
    )

    barcode_lines = (
        count_gzip_lines(
            barcodes
        )
    )

    feature_lines = (
        count_gzip_lines(
            features
        )
    )


    if n_cells != barcode_lines:

        raise RuntimeError(
            f"{gsm}: matrix cells={n_cells}; "
            f"barcodes={barcode_lines}"
        )


    if n_features != feature_lines:

        raise RuntimeError(
            f"{gsm}: matrix features={n_features}; "
            f"feature rows={feature_lines}"
        )


    matrix_rows.append({
        "gsm":
            gsm,

        "title":
            DESIGN[gsm][
                "title"
            ],

        "day":
            DESIGN[gsm][
                "day"
            ],

        "genotype":
            DESIGN[gsm][
                "genotype"
            ],

        "n_features":
            n_features,

        "n_cells":
            n_cells,

        "nnz":
            nnz,

        "matrix_file":
            mtx.name,

        "barcodes_file":
            barcodes.name,

        "features_file":
            features.name
    })


matrix_manifest = pd.DataFrame(
    matrix_rows
)


print(
    matrix_manifest[
        [
            "gsm",
            "title",
            "day",
            "genotype",
            "n_features",
            "n_cells",
            "nnz"
        ]
    ].to_string(
        index=False
    )
)


print()
print(
    "ALL_MATRIX_DIMENSIONS_MATCH_PASS"
)


# ======================================================================
# 3. Feature schema and cross-sample identity
# ======================================================================

print()
print("=" * 78)
print("C. FEATURE SCHEMA / GENE-UNIVERSE AUDIT")
print("=" * 78)


feature_hashes = {}
feature_tables = {}


for gsm in EXPECTED:

    feature_path = Path(
        inventory.loc[
            (
                inventory["gsm"].eq(
                    gsm
                )
            )
            &
            (
                inventory["kind"].eq(
                    "features"
                )
            ),
            "path"
        ].iloc[0]
    )


    df = pd.read_csv(
        feature_path,
        sep="\t",
        header=None,
        compression="gzip",
        dtype=str
    )


    feature_tables[
        gsm
    ] = df


    feature_hashes[
        gsm
    ] = decompressed_sha256(
        feature_path
    )


    print()
    print(
        f"{gsm}: feature table shape = {df.shape}"
    )

    print(
        df.head(
            8
        ).to_string(
            index=False,
            header=False
        )
    )


same_feature_table = (
    len(
        set(
            feature_hashes.values()
        )
    )
    ==
    1
)


print()
print(
    "Identical ordered feature table across all seven samples:",
    same_feature_table
)


# ======================================================================
# 4. Gene symbol properties
# ======================================================================

reference = feature_tables[
    EXPECTED[0]
]


if reference.shape[1] >= 2:

    gene_id = (
        reference.iloc[:, 0]
        .astype(str)
    )

    gene_symbol = (
        reference.iloc[:, 1]
        .astype(str)
    )

else:

    gene_id = (
        reference.iloc[:, 0]
        .astype(str)
    )

    gene_symbol = gene_id.copy()


print()
print(
    "Reference feature rows:",
    len(reference)
)

print(
    "Unique gene IDs:",
    gene_id.nunique()
)

print(
    "Unique gene symbols:",
    gene_symbol.nunique()
)

print(
    "Duplicated gene IDs:",
    int(
        gene_id.duplicated().sum()
    )
)

print(
    "Duplicated gene symbols:",
    int(
        gene_symbol.duplicated().sum()
    )
)


# ======================================================================
# 5. EBV-named feature inspection
# ======================================================================

viral_regex = re.compile(
    r"("
    r"EBNA|"
    r"LMP[-_ ]?[12]|"
    r"BZLF|BRLF|BMRF|BALF|BHRF|"
    r"BGLF|BKRF|BLLF|BXLF|BDLF|BOLF|"
    r"BARF|BFRF|BNRF|BTRF|"
    r"EBER|RPMS|A73"
    r")",
    re.IGNORECASE
)


candidate_viral = sorted(
    {
        symbol
        for symbol in gene_symbol
        if viral_regex.search(
            str(symbol)
        )
    }
)


print()
print(
    "Candidate EBV-named features:",
    len(
        candidate_viral
    )
)

for gene in candidate_viral[:200]:
    print(gene)


# ======================================================================
# 6. Official GEO metadata
# ======================================================================

print()
print("=" * 78)
print("D. OFFICIAL GEO SAMPLE METADATA")
print("=" * 78)


wanted = (
    "^SAMPLE",
    "!Sample_title",
    "!Sample_geo_accession",
    "!Sample_source_name_ch1",
    "!Sample_organism_ch1",
    "!Sample_characteristics_ch1",
    "!Sample_treatment_protocol_ch1",
)


soft_lines = []


with gzip.open(
    SOFT,
    "rt",
    errors="replace"
) as fh:

    for line in fh:

        line = line.rstrip()

        if line.startswith(
            wanted
        ):

            soft_lines.append(
                line
            )

            print(
                line
            )


# ======================================================================
# 7. Locked design
# ======================================================================

print()
print("=" * 78)
print("E. LOCKED EXTERNAL-VALIDATION DESIGN")
print("=" * 78)


design_rows = []


for gsm in EXPECTED:

    d = DESIGN[
        gsm
    ]

    if gsm == "GSM8642542":

        role = (
            "shared_uninfected_baseline"
        )

    elif d["genotype"] == "WT":

        role = (
            "WT_external_trajectory"
        )

    else:

        role = (
            "LPKO_external_perturbation"
        )


    design_rows.append({
        "dataset":
            "GSE282400",

        "gsm":
            gsm,

        "sample_unit":
            f"GSE282400__{gsm}",

        "title":
            d["title"],

        "day":
            d["day"],

        "genotype":
            d["genotype"],

        "infection_state":
            d["infection_state"],

        "primary_role":
            role
    })


design = pd.DataFrame(
    design_rows
)


print(
    design.to_string(
        index=False
    )
)


if int(
    design[
        "genotype"
    ].eq(
        "UNINFECTED"
    ).sum()
) != 1:

    raise RuntimeError(
        "Expected one Day0 uninfected sample."
    )


for day in [
    2,
    5,
    8
]:

    observed = set(
        design.loc[
            design[
                "day"
            ].eq(
                day
            ),
            "genotype"
        ]
    )

    if observed != {
        "WT",
        "LPKO"
    }:

        raise RuntimeError(
            f"Day {day}: expected WT + LPKO; "
            f"observed={observed}"
        )


print()
print(
    "DESIGN_STRUCTURE_PASS"
)


# ======================================================================
# 8. Write locked outputs
# ======================================================================

inventory_out = (
    OUT
    / "CG2C_extracted_structured_inventory.tsv"
)

matrix_out = (
    OUT
    / "CG2C_matrix_manifest.tsv"
)

design_out = (
    OUT
    / "CG2C_locked_sample_design.tsv"
)

feature_hash_out = (
    OUT
    / "CG2C_feature_table_hashes.tsv"
)

viral_out = (
    OUT
    / "CG2C_candidate_EBV_features.txt"
)

soft_out = (
    OUT
    / "CG2C_relevant_GEO_SOFT_metadata.txt"
)

summary_out = (
    OUT
    / "CG2C_matrix_design_summary.json"
)


inventory.to_csv(
    inventory_out,
    sep="\t",
    index=False
)

matrix_manifest.to_csv(
    matrix_out,
    sep="\t",
    index=False
)

design.to_csv(
    design_out,
    sep="\t",
    index=False
)

pd.DataFrame(
    [
        {
            "gsm":
                gsm,

            "decompressed_feature_sha256":
                h
        }
        for gsm, h in (
            feature_hashes.items()
        )
    ]
).to_csv(
    feature_hash_out,
    sep="\t",
    index=False
)


with open(
    viral_out,
    "w"
) as fh:

    for gene in candidate_viral:

        fh.write(
            gene
            +
            "\n"
        )


with open(
    soft_out,
    "w"
) as fh:

    for line in soft_lines:

        fh.write(
            line
            +
            "\n"
        )


summary = {
    "status":
        "PASS",

    "dataset":
        "GSE282400",

    "n_samples":
        7,

    "n_uninfected":
        1,

    "n_WT":
        3,

    "n_LPKO":
        3,

    "timepoints":
        [
            0,
            2,
            5,
            8
        ],

    "feature_tables_identical":
        bool(
            same_feature_table
        ),

    "reference_feature_count":
        int(
            len(
                reference
            )
        ),

    "unique_gene_ids":
        int(
            gene_id.nunique()
        ),

    "unique_gene_symbols":
        int(
            gene_symbol.nunique()
        ),

    "duplicated_gene_ids":
        int(
            gene_id.duplicated().sum()
        ),

    "duplicated_gene_symbols":
        int(
            gene_symbol.duplicated().sum()
        ),

    "candidate_EBV_named_features":
        int(
            len(
                candidate_viral
            )
        ),

    "critical_design_note":
        (
            "The seven GEO libraries are experimental sample units, "
            "not seven biological replicates. The study contains one "
            "shared Day0 uninfected library and one WT/LPKO library "
            "at each infected timepoint."
        ),

    "planned_external_validation":
        {
            "WT":
                (
                    "test whether the previously established "
                    "GSE189141 early-infection trajectory "
                    "generalizes to GSE282400"
                ),

            "LPKO":
                (
                    "test whether loss of EBNA-LP alters or "
                    "diverts that trajectory relative to WT"
                )
        }
}


with open(
    summary_out,
    "w"
) as fh:

    json.dump(
        summary,
        fh,
        indent=2
    )


print()
print("=" * 78)
print("F. FINAL CG2C SUMMARY")
print("=" * 78)

print(
    matrix_manifest[
        [
            "gsm",
            "title",
            "n_features",
            "n_cells",
            "nnz"
        ]
    ].to_string(
        index=False
    )
)

print()
print(
    "Identical feature tables:",
    same_feature_table
)

print(
    "Candidate EBV-named features:",
    len(
        candidate_viral
    )
)

print()
print(
    "CG2C_GSE282400_MATRIX_AND_DESIGN_LOCK_PASS"
)

PY


# ======================================================================
# 6. Final sentinel
# ======================================================================

printf '%s\n' \
    "CG2C_GSE282400_MATRIX_AND_DESIGN_LOCK_PASS" \
    > "$OUT/CG2C_PASS.txt"

echo
echo "========================================================================"
echo "CG2C_TMUX_RUN_PASS"
echo "========================================================================"
date
