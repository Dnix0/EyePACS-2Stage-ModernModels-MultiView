SwinV2 Base Direct Seed42 Suitability Audit V1

Required existing files in:
outputs_swinv2_base_direct_s42_b16w2_v1
- RUN_COMPLETE.json
- history.json
- best_f1_validation_predictions.csv

This audit calculates:
- image metrics and prediction lineage
- Grade 2/3/4 recall and score distribution
- patient-max metrics
- unilateral/bilateral positive recall
- ECE15 and reliability bins
- exact threshold plateau
- training trajectory summary
- conditional suitability decision

It does not access Internal or External holdouts.

Run:
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
RUN_SWINV2_BASE_DIRECT_S42_SUITABILITY_AUDIT_V1.bat

Output:
analysis_swinv2_base_direct_s42_suitability_v1\SWINV2_BASE_DIRECT_S42_SUITABILITY_AUDIT.json
