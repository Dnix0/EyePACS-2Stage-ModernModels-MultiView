DeiT III Base Direct Seed42 Suitability Audit V1

This audit uses the completed Validation prediction only.
Internal and External splits are not accessed.
It calculates image, grade, patient-max, unilateral/bilateral, calibration, and threshold plateau results.
If the SwinV2 Validation prediction exists locally, it also performs an optional aligned pairwise complementarity summary without threshold, weight, or subset search.

Run:
RUN_DEIT3_BASE_DIRECT_S42_SUITABILITY_AUDIT_V1.bat

Output:
analysis_deit3_base_direct_s42_suitability_v1\DEIT3_BASE_DIRECT_S42_SUITABILITY_AUDIT.json
analysis_deit3_base_direct_s42_suitability_v1\threshold_curve.csv
analysis_deit3_base_direct_s42_suitability_v1\reliability_bins.csv
