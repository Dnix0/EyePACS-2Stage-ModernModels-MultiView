RETFound-MAE natureCFP Direct Seed42 B16W2 full fine-tuning package.

Run in retfound_audit from the project root:
RUN_RETFOUND_MAE_NATURECFP_DIRECT_S42_B16W2_V1.bat

Uses train and validation rows only. Internal and external holdout are not accessed. Re-running the same BAT resumes from outputs_retfound_mae_naturecfp_direct_s42_b16w2_v1\last.pth.

Important outputs:
RUN_COMPLETE.json
best_f1_metrics.json
best_f1_validation_predictions.csv
history.json
best_f1.pth
last.pth

The pretrained RETFound checkpoint SHA-256 and official Git commit are locked in the protocol JSON.
