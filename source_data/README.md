# Figure source data

This directory contains the numerical and derived source data associated with the 41 canonical figure panels.

## Selection strategy

Panels with an exact figure-matched table use a direct panel-to-table mapping.

Where several panels were generated from one analysis step, the complete derived-data bundle from that module is archived rather than assigning an arbitrary single file to each panel.

This approach is used for:

- atlas UMAP and supplementary atlas panels
- early-infection and P3 condition geometry
- cross-context transfer and classification
- P3 continuous response-axis analyses
- pathway trajectory panels

## Storage tiers

- Files no larger than the project release threshold are stored under `source_data/modules/`.
- Larger derived objects are stored under `zenodo_large_files/source_data/modules/` and are intended for the associated Zenodo Dataset record.

## Manifests

- `SOURCE_DATA_MANIFEST.tsv`: one row per archived physical file
- `PANEL_SOURCE_DATA_LINKS.tsv`: links every figure panel to one or more archived source-data files

Supplementary manuscript tables were explicitly excluded from this release.
