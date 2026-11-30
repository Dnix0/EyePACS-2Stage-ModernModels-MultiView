SwinV2 vs DenseNet121 Locked Internal Complementarity Analysis V1

Copy/extract this package into:
C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView

Required existing files:
1) evaluation_swinv2_base_s42_locked_internal_v1\swinv2_base_s42_locked_internal_predictions.csv
2) exported_internal_npz_for_complementarity_v1\densenet121_best_f1_3seed_mean_internal_test.csv

Run:
RUN_SWINV2_DENSENET_INTERNAL_COMPLEMENTARITY_V1.bat

Analysis rules:
- One-to-one image_name alignment, never positional alignment.
- No Internal threshold search, weight search, or subset search.
- SwinV2 threshold fixed at 0.27747300267219543.
- DenseNet threshold fixed at 0.41 from its metadata.
- Equal ensemble is pre-specified as 50:50 mean of threshold-centered logit probabilities, threshold 0.5.
- Internal results are descriptive/confirmatory and must not be used to retrain or retune the models.

Outputs:
analysis_swinv2_densenet_internal_complementarity_v1\SWINV2_DENSENET_INTERNAL_COMPLEMENTARITY.json
analysis_swinv2_densenet_internal_complementarity_v1\aligned_predictions_and_equal_ensemble.csv
