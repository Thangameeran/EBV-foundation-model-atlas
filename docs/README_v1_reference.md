# A foundation-model atlas reveals context-constrained host-response geometry across EBV-associated B-cell states

[![Software DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21619106.svg)](https://doi.org/10.5281/zenodo.21619106)

Code, canonical figure panels and small derived source-data tables supporting a foundation-model atlas of EBV-associated B-cell states. The release contains frozen scGPT and Geneformer benchmarking workflows, scGPT LoRA evaluation, infection and response geometry analyses, pathway analyses, cross-context transfer analyses and source data linked to all 41 canonical figure panels.

## Release

- Version: `1.0.0`
- Release date: `2026-07-27`
- GitHub repository: https://github.com/Thangameeran/EBV-foundation-model-atlas
- Software archive: https://doi.org/10.5281/zenodo.21619106
- Large derived-data archive: https://doi.org/10.5281/zenodo.21619130

## Atlas composition

| Dataset | Final cells | Final sample units |
|---|---:|---:|
| GSE158275 | 5,704 | 2 |
| GSE189141 | 105,830 | 8 |
| GSE272763 | 82,619 | 10 |
| **Total** | **194,153** | **20** |

## Repository contents

```text
config/         Example path and analysis configuration
docs/           Reproducibility and availability documentation
environment/    R and Python environment snapshots
figures/        Verified canonical main and supplementary panels
metadata/       Dataset, model and release metadata
scripts/        Curated analysis and figure-generation scripts
source_data/    Small derived source data linked to figure panels
tests/          Lightweight test inputs and expected outputs
```

Large derived files are deliberately excluded from the GitHub
repository and deposited separately on Zenodo.

## Primary public datasets

- GSE158275
- GSE189141
- GSE272763

## Reproducibility

The release contains 40 curated scripts, 41 verified figure panels and source-data links for all 41 panels.

Several condition/time panels are reproduced from archived analysis-module output bundles because separate historical standalone scripts were not recovered for every intermediate panel.

Trustworthy final assembled figure composites were not recovered. The repository therefore archives the verified canonical constituent panels.

## Licences

- Software code: MIT License
- Derived data and figures: CC BY 4.0
- Third-party models and primary datasets remain subject to their
  original licences and terms.

## Citation

Software DOI: https://doi.org/10.5281/zenodo.21619106

Large derived-data DOI: https://doi.org/10.5281/zenodo.21619130

See `CITATION.cff` for software citation metadata.
