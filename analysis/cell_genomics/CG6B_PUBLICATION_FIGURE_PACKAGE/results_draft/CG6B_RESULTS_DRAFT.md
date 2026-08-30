# Results

## Sample-aware benchmarking distinguishes broad expression geometry from representation-specific signal

We first benchmarked the learned single-cell representations against a conventional pseudobulk PCA baseline using sample-aware evaluation rather than cell-level cross-validation. Across the locked LOSO endpoints, no representation dominated every criterion. PCA produced the largest number of endpoint-level wins for Spearman correlation (3), Pearson correlation (3), RMSE (3), and MAE (3), whereas frozen scGPT and Geneformer each led subsets of endpoints (Figure 2A). These results established PCA as a competitive conventional comparator rather than a nominal baseline.

Within the paired-donor GSE189141 infection time course, the representations also preserved different components of response geometry. Frozen scGPT showed particularly high cross-donor agreement for the initial 0-to-2-day displacement (cosine 0.985), whereas PCA better preserved later stepwise directions, including 2-to-5 days (0.869) and 5-to-8 days (0.530) (Figure 2B). Cross-donor nearest-time recognition was 0.750 for scGPT and 0.875 for PCA in this dataset. Thus, the conventional and learned representations retained overlapping but non-identical temporal information.

## Independent EBNA-LP perturbation reveals differential transfer of infection and perturbation geometry

We next tested external transfer in GSE282400 without fitting or tuning any representation on the target dataset. The mean matched-day WT response cosine was 0.653 for frozen scGPT, 0.640 for Geneformer, and 0.876 for PCA (Figure 3A). PCA likewise retained stronger WT stepwise transfer, with source-to-external cosine values of 0.875, 0.866, and 0.774 for the 0-to-2-, 2-to-5-, and 5-to-8-day intervals, respectively (Figure 3B). These findings indicate that the dominant transcriptional trajectory of wild-type EBV infection transfers most faithfully in conventional expression space.

The perturbation-associated result differed. At Day 8, the normalized LPKO-minus-WT departure from the source-defined infection axis was -0.434 in scGPT space, -0.687 in Geneformer space, and -0.172 in PCA space (Figure 3C). Thus, although PCA best preserved the broad WT trajectory, both frozen foundation-model representations showed a substantially larger late EBNA-LP-knockout-associated departure. Because GSE282400 contains a shared Day-0 sample and no independent biological replicate libraries for each condition, these comparisons are treated as external representation-level validation rather than population-level hypothesis tests.

## Paired chromatin accessibility independently validates the EBV infection trajectory

To determine whether the transcriptional response geometry corresponded to an independently measured biological modality, we analyzed the paired GSE189141 scATAC-seq data. Cross-donor ATAC response cosines were 0.822, 0.777, and 0.721 at Days 2, 5, and 8, respectively (Figure 4A). Stepwise chromatin-response cosines remained high across 0-to-2 (0.822), 2-to-5 (0.804), and 5-to-8 days (0.792) (Figure 4B), and cross-donor nearest-time recognition was 1.0.

We next compared the relational structure of the ATAC and RNA response geometries using representation-similarity analysis rather than directly comparing coordinates across unlike spaces. ATAC–RNA RSA was 0.814 for PCA, 0.736 for scGPT, and 0.632 for Geneformer (Figure 4C). The 15 pairwise similarity entries are dependent relationships among six donor-time response vectors and therefore were not treated as independent observations for significance testing. The strongest alignment with PCA independently supports the biological interpretation that the dominant expression-space infection trajectory reflects genuine chromatin remodeling rather than an embedding-specific artifact.

## Integrated RNA–ATAC analysis identifies recurrent and state-selective regulatory programs

Integration of donor-aware RNA and ATAC temporal contrasts identified broad directional concordance between transcriptional and accessibility changes. Among 15,422 high-confidence nearest-gene RNA–ATAC matches, 11,322 were directionally concordant (73.4%); promoter-linked matches showed 2,138 concordant relationships among 2,794 pairs (76.5%) (Figure 5A).

The locked tri-modal integration identified 204 direction-concordant motif–chromVAR–RNA relationships involving 41 candidate TFs, of which 11 satisfied the prespecified recurrent multi-state criterion (Figure 5B–E). JUN was supported across 8 states and 10 temporal contrasts, JUNB across 7 states and 9 contrasts, and FOS across 7 states and 9 contrasts. Together with FOSB, these results define a recurrent AP-1-centered regulatory signature, while RFX5, EGR1, JDP2, SRF, IRF4 and other regulators show more state-selective support.

These relationships represent multiomic regulatory evidence rather than proof of TF occupancy or direct enhancer-to-gene causality. Likewise, nearest-gene assignment is used as a prioritization framework and not interpreted as a demonstrated regulatory interaction.

## Representation-level conclusions are robust to sampling, dimensionality, and stochastic encoding

The principal findings remained stable across the prespecified sensitivity analyses. In 100 deterministic matched-cell GSE282400 resamples, the median Day-8 LPKO-minus-WT source-axis departure was -0.435 for scGPT (2.5–97.5% sensitivity range, -0.458 to -0.410), -0.688 for Geneformer (-0.711 to -0.667), and -0.173 for PCA (-0.178 to -0.166), with a negative departure in every resample for all three representations.

The paired ATAC trajectory was similarly insensitive to reasonable dimensional choices. Under the primary LSI2–50 representation, the equal-cell median mean matched-day cosine was 0.773; using LSI2–30 yielded 0.783. PCA remained the RNA representation with the highest ATAC–RNA RSA under both dimensional choices.

Finally, repeating frozen-scGPT inference with four prespecified alternate stochastic token-sampling seeds produced near-identical sample centroids. The minimum centroid cosine relative to seed 1701 was 0.999993, while WT mean transfer varied only from 0.652692 to 0.653019. The Day-8 LPKO-minus-WT departure remained negative for all five seeds, ranging from -0.437599 to -0.433972. These ranges are sensitivity summaries, not confidence intervals.

## Cross-system transfer remains context-constrained despite reproducible within-system trajectories

Despite reproducible geometry within matched experimental systems, transfer across distinct EBV contexts remained limited. In frozen scGPT space, the mean late P3 response showed near-zero similarity to the B95.8 HT24 response (cosine -0.063) and an opposing relationship to Akata Ig24 (-0.428), whereas the within-P3 HT48-versus-HT72 comparison remained strongly aligned (0.843) (Figure 6A).

Consistent with this context dependence, mixed-context response-state recognition reached only 40.0% for scGPT and 20.0% for PCA, whereas P3-only recognition was 66.7% for both representations (Figure 6B). The combined analyses therefore do not support a universal perturbation axis shared across P3, Akata, and B95.8 systems. Instead, they indicate that conventional and foundation-model representations capture distinct aspects of EBV biology: conventional PCA most faithfully preserves the broad infection trajectory and its multimodal correlate, while frozen foundation-model spaces emphasize specific perturbation-associated departures. Representation performance is consequently endpoint- and context-dependent.
