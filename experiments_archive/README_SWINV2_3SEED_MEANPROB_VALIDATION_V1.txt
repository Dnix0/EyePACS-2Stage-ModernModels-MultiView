SwinV2 Base Direct 3-Seed Mean-Probability Validation V1

Inputs expected under the project root:
- outputs_swinv2_base_direct_s42_b16w2_v1\best_f1_validation_predictions.csv
- outputs_swinv2_base_direct_s1234_b16w2_v1\best_f1_validation_predictions.csv
- outputs_swinv2_base_direct_s2025_b16w2_v1\best_f1_validation_predictions.csv

The script aligns 7,026 Validation images by normalized patient_id + eye, verifies grade and label equality, calculates the arithmetic mean probability, selects one mean-probability Validation threshold using exact F1 then recall then lower-threshold tie-breaking, and reports image, grade, patient, unilateral/bilateral, calibration, and seed-correlation results.

Internal and External data are not accessed.

Run:
RUN_SWINV2_3SEED_MEANPROB_VALIDATION_V1.bat

Outputs:
analysis_swinv2_base_3seed_meanprob_validation_v1\SWINV2_BASE_3SEED_MEANPROB_VALIDATION_ANALYSIS.json
analysis_swinv2_base_3seed_meanprob_validation_v1\SWINV2_BASE_3SEED_MEANPROB_VALIDATION.csv
analysis_swinv2_base_3seed_meanprob_validation_v1\threshold_curve.csv
analysis_swinv2_base_3seed_meanprob_validation_v1\reliability_bins.csv
