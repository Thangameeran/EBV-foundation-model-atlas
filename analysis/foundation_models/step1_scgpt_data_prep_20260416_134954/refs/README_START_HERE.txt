EBV virtual cell v1 -> deep-learning / LLM v2 handoff

What is already done:
- v1 predictive virtual-cell result is complete as a sample-centered residual host signature/scorer
- the frozen scorer is exported and reusable
- key validation already exists in GSE272763 and GSE158275
- GSE189141 is only partial validation because the current scored object contains LowLytic_only only there

What this is NOT:
- not a mechanistic EBV simulator
- not a deep-learning / single-cell foundation model yet

What the next chat should do:
1. Read AI18 report and AI17 dataset summary first
2. Treat AI18 frozen scorer as the baseline to beat
3. Start deep-learning v2 with frozen single-cell foundation-model embeddings
4. Compare against AI18 before doing any fine-tuning

Most important artifacts:
- ai16_pc1_program_positive_*.txt
- ai16_pc1_program_negative_*.txt
- ai17_signed_program_by_dataset_*.csv
- ai18_frozen_signed_program_current_atlas_global_summary.csv
- ai18_frozen_signed_program_current_atlas_by_dataset.csv
- ai_18_score_signed_program_v1.R
