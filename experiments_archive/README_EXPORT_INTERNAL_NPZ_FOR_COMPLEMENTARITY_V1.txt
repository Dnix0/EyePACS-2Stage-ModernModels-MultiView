DenseNet121 Internal NPZ export for SwinV2 complementarity analysis

The original NPZ files do not need to be uploaded.
This utility reads the two fixed local NPZ paths and exports uploadable CSV/JSON files.

Run from the EyePACS project root after copying these files there:
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
RUN_EXPORT_INTERNAL_NPZ_FOR_COMPLEMENTARITY_V1.bat

Output folder:
exported_internal_npz_for_complementarity_v1

Upload either:
1. DENSENET_INTERNAL_NPZ_EXPORT_FOR_UPLOAD.zip
or, if ZIP upload is unavailable:
2. densenet121_best_f1_3seed_mean_internal_test.csv
3. densenet121_focal_3seed_mean_internal_test.csv
4. NPZ_EXPORT_SUMMARY.json

The exporter preserves available IDs such as patient_id, image_name, image_path, manifest_row, eye and dr_grade. If identifiers are absent, the summary JSON records the available NPZ keys so alignment can be repaired safely.
