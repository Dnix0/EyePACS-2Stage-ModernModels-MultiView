MaxViT Hybrid / Multi-Axis Prerequisite Audit V1

Purpose
- Discover pretrained MaxViT/MaxxViT models in the installed timm version.
- Prefer a Base-sized official TensorFlow-port checkpoint where available.
- Verify model-specific input configuration, binary head, BF16 forward/backward, AdamW update, gradients, and GPU memory.
- No EyePACS split is accessed.

Run
conda activate retfound_audit
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
RUN_MAXVIT_HYBRID_PREREQUISITE_AUDIT_V1.bat

Output
analysis_maxvit_hybrid_prerequisites_v1\MAXVIT_HYBRID_PREREQUISITE_AUDIT.json

Pass decision
PASS_TO_MAXVIT_BATCH_WORKERS_AUDIT
