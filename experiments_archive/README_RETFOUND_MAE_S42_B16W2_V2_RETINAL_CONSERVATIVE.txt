RETFound-MAE natureCFP Direct Seed42 B16W2 V2 Retinal-Conservative

Purpose
- One-change sensitivity experiment after V1 implementation audit passed.
- Changes augmentation only: mild crop, horizontal flip, mild color jitter; removes RandAugment and Random Erasing.
- Label smoothing, LR, layer decay, optimizer, batch/workers, epochs, patience, threshold policy remain locked.
- Internal and External holdouts are not accessed.

Run
conda activate retfound_audit
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
RUN_BUILD_AND_TRAIN_RETFOUND_MAE_S42_B16W2_V2_RETINAL_CONSERVATIVE.bat

Resume
Run the same BAT again. The generated V2 runner uses its own output directory and last.pth lineage.

Outputs
outputs_retfound_mae_naturecfp_direct_s42_b16w2_v2_retinal_conservative

Decision after completion
- Compare V2 against V1 on F1, AUROC, Grade-2 recall, patient recall, unilateral recall, calibration, and runtime.
- Large recovery: reconsider suitability.
- Limited recovery: keep RETFound only as exploratory foundation comparator and stop tuning.
