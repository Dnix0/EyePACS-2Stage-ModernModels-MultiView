SwinV2 vs DenseNet121 Locked Internal Complementarity Analysis V2

V1 failed because image_name strings use different conventions across the two pipelines.
V2 aligns using normalized patient_id + eye, then verifies patient_id, eye, dr_grade, and y_true for all 3,514 images.
It never uses positional row alignment.

Copy these files to:
C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView

Run:
RUN_SWINV2_DENSENET_INTERNAL_COMPLEMENTARITY_V2.bat

Locked rules remain unchanged:
- SwinV2 threshold 0.27747300267219543
- DenseNet threshold 0.41
- No threshold, weight, or subset search
- Pre-specified 50:50 threshold-centered logit ensemble only
- Internal results must not be used to retrain or retune either model

Outputs:
analysis_swinv2_densenet_internal_complementarity_v2\SWINV2_DENSENET_INTERNAL_COMPLEMENTARITY_V2.json
analysis_swinv2_densenet_internal_complementarity_v2\aligned_predictions_and_equal_ensemble.csv
