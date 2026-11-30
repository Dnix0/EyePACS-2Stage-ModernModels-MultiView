SwinV2 Base Seed42 Locked Internal Evaluation V1

Purpose
- Evaluate the already selected best_f1 checkpoint once on the Internal split.
- Use the exact Validation-locked threshold without Internal optimization.
- Produce image, grade, patient-max, unilateral and bilateral metrics.
- External holdout is not accessed.

Important
- This is a one-time locked comparison for the same Internal basis as prior Balanced Ensemble results.
- Do not change threshold, training recipe, checkpoint, or model after viewing this result.
- A completed PASS output is preserved on rerun.

Run
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
RUN_SWINV2_BASE_S42_LOCKED_INTERNAL_V1.bat

Output
evaluation_swinv2_base_s42_locked_internal_v1\RUN_COMPLETE_INTERNAL.json
evaluation_swinv2_base_s42_locked_internal_v1\swinv2_base_s42_locked_internal_predictions.csv
