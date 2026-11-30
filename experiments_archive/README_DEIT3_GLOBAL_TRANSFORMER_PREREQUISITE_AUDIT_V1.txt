DeiT III Global Transformer Prerequisite Audit V1

Purpose
- Select an available pretrained DeiT III global Vision Transformer in the installed timm environment.
- Prefer DeiT III Base at 224 px with ImageNet-22K pretraining and ImageNet-1K fine-tuning.
- Run a synthetic BF16 forward, BCE backward, and AdamW step.
- Measure parameters and peak CUDA memory.
- No EyePACS train, validation, internal, or external images are accessed.

Run
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
RUN_DEIT3_GLOBAL_TRANSFORMER_PREREQUISITE_AUDIT_V1.bat

Output
analysis_deit3_global_transformer_prerequisites_v1\DEIT3_GLOBAL_TRANSFORMER_PREREQUISITE_AUDIT.json

Expected decision
PASS_TO_DEIT3_BATCH_WORKERS_AUDIT
