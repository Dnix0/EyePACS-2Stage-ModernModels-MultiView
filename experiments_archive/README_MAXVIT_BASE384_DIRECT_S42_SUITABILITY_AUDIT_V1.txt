MaxViT Base 384 Direct Seed42 Validation Suitability Audit V1

Required local inputs:
outputs_maxvit_base384_direct_s42_b8w4_v1\RUN_COMPLETE.json
outputs_maxvit_base384_direct_s42_b8w4_v1\history.json
outputs_maxvit_base384_direct_s42_b8w4_v1\best_f1_validation_predictions.csv

Audit scope:
- Validation only. Internal and External remain untouched.
- Image metrics, prediction reload consistency, Grade 0-4 distributions, Grade 2 FN composition.
- Patient-max, unilateral-positive and bilateral-positive safety.
- ECE15, reliability bins, exact threshold curve and plateau.
- Optional aligned complementarity with locally available SwinV2, DenseNet121, and ConvNeXt Joint Ordinal Validation predictions.
- No threshold, weight, or subset search for ensembles.

Run:
RUN_MAXVIT_BASE384_DIRECT_S42_SUITABILITY_AUDIT_V1.bat

Outputs:
analysis_maxvit_base384_direct_s42_suitability_v1\MAXVIT_BASE384_DIRECT_S42_SUITABILITY_AUDIT.json
analysis_maxvit_base384_direct_s42_suitability_v1\grade_summary.csv
analysis_maxvit_base384_direct_s42_suitability_v1\threshold_curve.csv
analysis_maxvit_base384_direct_s42_suitability_v1\reliability_bins.csv
