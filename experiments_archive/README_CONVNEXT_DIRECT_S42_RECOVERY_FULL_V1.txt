Copy all package files to the project root.
Run RUN_CONVNEXT_DIRECT_S42_RECOVERY_FULL_V1.bat in fundus_gpu.
Do not run RUN_MODERN5_DIRECT_S42_V1.bat.
Epoch 0 is head-only warm-up. Epoch 1 onward uses backbone LR 5e-6 and head LR 5e-5.
The script saves last.pth every epoch and resumes automatically. Do not delete the output folder after interruption.
If epoch >=1 has AUROC <0.60, class gap <=0, or skipped optimizer steps, the run stops and records STOP_PRETRAINED_TRANSFORM_AUDIT.
Upload outputs_convnext_direct_s42_recovery_full_v1/RUN_COMPLETE.json, history.json, best_f1_metrics.json, and config_locked.json after completion.
Internal test and external holdout are not accessed.
