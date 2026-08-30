# Large-data exclusions

This GitHub repository intentionally excludes large primary and derived files.

Not deposited in GitHub:
- GEO raw archives
- FASTQ and SRA files
- H5/H5AD matrices
- RDS objects
- frozen cell-level embedding arrays
- pretrained scGPT/Geneformer model checkpoints
- scATAC fragment files and indexes
- whole-genome BigWig tracks
- temporary or intermediate checkpoint directories

Public raw datasets can be retrieved from their original GEO/ENCODE sources.

Large manuscript-associated derived objects, where required for reproducibility,
are intended for versioned archival through Zenodo rather than GitHub.
