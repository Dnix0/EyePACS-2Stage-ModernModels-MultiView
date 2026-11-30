Copy the JSON, PY, and BAT files to the project root.
Run RUN_MODERN5_DIRECT_S42_V1.bat in fundus_gpu.
The orchestrator runs the five locked models sequentially, skips completed runs, and automatically resumes an interrupted model from last.pth.
Do not delete an incomplete output folder. Re-run the same BAT to resume.
Outputs are written to outputs_modern5_direct_s42_v1.
Internal test and external holdout are not accessed.
After completion, upload MODERN5_DIRECT_S42_ALL_COMPLETE.json and each model's RUN_COMPLETE.json, best_f1_metrics.json, history.json, and best_f1_validation_predictions.npz.
