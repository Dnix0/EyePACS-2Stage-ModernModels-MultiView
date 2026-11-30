MambaOut Fifth Modern Supervised Family Prerequisite Audit V1

Purpose
- Audit MambaOut as the fifth modern supervised architecture family.
- Prefer mambaout_base_plus_rw.sw_e150_r384_in12k_ft_in1k.
- Use only pretrained models registered in the installed timm version.
- Verify pretrained loading, model-specific input configuration, BF16 forward/backward, finite gradients, AdamW update, and GPU memory.
- No EyePACS Train, Validation, Internal, or External data are opened.

Install location
C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView

Run
conda activate retfound_audit
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
RUN_MAMBAOUT_FIFTH_MODERN_PREREQUISITE_AUDIT_V1.bat

Expected output
analysis_mambaout_fifth_modern_prerequisites_v1\MAMBAOUT_FIFTH_MODERN_PREREQUISITE_AUDIT.json

Expected decision
PASS_TO_MAMBAOUT_BATCH_WORKERS_AUDIT

Important
- Do not run this audit while another GPU training process is active.
- Do not substitute a randomly initialized model if pretrained loading fails.
- Upload the output JSON after completion.
