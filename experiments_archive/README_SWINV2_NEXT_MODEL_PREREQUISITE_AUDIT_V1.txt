SwinV2 next-model prerequisite audit

Purpose
- Enumerate pretrained SwinV2 variants available in the installed timm.
- Prefer a Base-class ImageNet-22K to ImageNet-1K fine-tuned checkpoint when available.
- Download/create the model, resolve its official transform config, and run one BF16 forward/backward/AdamW step on synthetic data.
- Does not access EyePACS train, validation, Internal, or External data.

Run in the environment intended for modern-model training:
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
RUN_SWINV2_NEXT_MODEL_PREREQUISITE_AUDIT_V1.bat

Output
analysis_swinv2_next_model_prerequisites_v1\SWINV2_NEXT_MODEL_PREREQUISITE_AUDIT.json
