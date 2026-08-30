# Figure legends

## Figure 1. Sample-aware multimodal framework for EBV host-response representation benchmarking.
(A) EBV-associated single-cell contexts included in the atlas. (B) Conventional pseudobulk PCA and frozen foundation-model representations were evaluated as alternative representations of the same biological samples. (C) Primary benchmarking was performed at the sample level using sample-aware response vectors and leave-one-sample-out procedures rather than cell-level pseudoreplication. (D) Independent validation comprised the GSE282400 EBNA-LP perturbation dataset, paired GSE189141 scATAC-seq, regulatory RNA–ATAC integration, and prespecified sensitivity analyses.

## Figure 2. Conventional and foundation-model representations preserve different aspects of EBV response geometry.
(A) Number of locked LOSO endpoints won by each representation under Spearman, Pearson, RMSE, and MAE criteria. Win counts are descriptive and are not used as a significance test of representation superiority. (B) Cross-donor response-vector cosine similarity across the GSE189141 infection time course. (C) Response-vector similarity across P3, B95.8 and Akata contexts. (D) Mixed-context and P3-only response-state recognition. Together, these analyses show endpoint-dependent representation behavior rather than universal foundation-model superiority.

## Figure 3. Independent GSE282400 validation separates broad infection-trajectory transfer from perturbation-sensitive geometry.
(A) Matched-day cosine similarity between source GSE189141 and external GSE282400 WT response vectors. (B) Stepwise WT trajectory transfer. (C) Day-8 LPKO-minus-WT normalized source-axis departure. Circles show medians from 100 deterministic matched-cell resamples and bars show 2.5–97.5% sensitivity ranges; crosses indicate full-data values. These ranges are not confidence intervals. (D) Joint display of broad WT trajectory transfer and late LPKO departure. GSE282400 does not provide independent biological replicate libraries for each condition, and cells are not treated as biological replicates.

## Figure 4. Paired chromatin accessibility independently validates the EBV infection trajectory.
(A) Cross-donor ATAC response cosine at Days 2, 5 and 8. (B) Cross-donor stepwise ATAC temporal concordance. (C) Representation-similarity analysis between ATAC and RNA response geometries. RSA values summarize 15 dependent pairwise relationships and are interpreted descriptively without a biological-replicate p value. (D) Sensitivity to ATAC LSI dimensionality and equal-cell resampling. PCA retains the highest RNA–ATAC response-geometry alignment under both tested ATAC dimensional choices.

## Figure 5. Integrated RNA–ATAC analysis identifies recurrent and state-selective regulatory programs during EBV infection.
(A) Directional RNA–ATAC concordance globally and for promoter-linked high-confidence matches. (B) Breadth of recurrent tri-modal TF support across infected B-cell states and temporal contrasts. (C) Median RNA change versus absolute chromVAR change for the recurrent TF set; marker size reflects the number of locked tri-modal rows and marker orientation indicates RNA direction. (D) Temporal distribution of up- and down-associated tri-modal relationships. (E) Scale of the locked multiomic evidence. Motif enrichment and chromVAR support identify candidate TF/family activity and do not demonstrate direct TF binding; nearest-gene linkage is not interpreted as proof of causal enhancer–gene regulation.

## Figure 6. Reproducible within-system geometry remains constrained across EBV experimental contexts.
(A) Cross-system response-vector cosine similarities. (B) Response-state recognition in mixed-context versus P3-only comparisons. (C) Conceptual synthesis separating the broad, ATAC-supported infection trajectory from the stronger late LPKO departure observed in frozen foundation-model spaces. (D) Stability of the four principal conclusions across equal-cell resampling, multimodal validation, alternate ATAC dimensionality, and alternate scGPT token-sampling seeds. N/A indicates that a sensitivity analysis does not address that specific conclusion.

## Figure S1. Consolidated robustness and sensitivity evidence.
Locked Stage-5 robustness endpoints and their sensitivity ranges. Ranges reflect deterministic resampling, alternate dimensionality, or alternate stochastic encoding and are not confidence intervals.

## Figure S2. Frozen-scGPT stochastic token-sampling sensitivity.
(A) WT mean matched-day external transfer across seed 1701 and four prespecified alternate seeds. (B) Day-8 LPKO-minus-WT source-axis departure across the same five seeds.

## Figure S3. Top descriptive RNA–ATAC concordant genes.
The first 20 genes from the locked breadth-based descriptive ranking are shown by number of direction-concordant peak–gene rows. Rank is descriptive and does not represent causal or therapeutic priority.
