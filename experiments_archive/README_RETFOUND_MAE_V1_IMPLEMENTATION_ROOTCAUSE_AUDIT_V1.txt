RETFound MAE V1 Implementation Root-Cause Audit V1

Purpose
- Audit the official global-pooling feature path versus the compatibility wrapper used by the Seed42 runner.
- Check norm to fc_norm compatibility, gradient flow, layer-wise LR source, prediction lineage, and grade summaries.
- Uses synthetic tensors plus existing Validation predictions only. It does not access Internal or External holdout.

Run
conda activate retfound_audit
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
RUN_RETFOUND_MAE_V1_IMPLEMENTATION_ROOTCAUSE_AUDIT_V1.bat

Output
analysis_retfound_mae_v1_implementation_rootcause_v1\RETFOUND_MAE_V1_IMPLEMENTATION_ROOTCAUSE_AUDIT.json

Interpretation
IMPLEMENTATION_RECOVERY_REQUIRED: repair the official feature path before any augmentation experiment.
IMPLEMENTATION_PATH_PASS_REVIEW_AUGMENTATION: implementation path is acceptable; review one retinal-conservative augmentation sensitivity run.
