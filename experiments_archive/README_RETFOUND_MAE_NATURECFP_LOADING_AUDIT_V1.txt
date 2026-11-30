RETFound-MAE natureCFP model-loading and BF16 training-step audit.

Prerequisites:
- retfound_audit environment active
- third_party\RETFound_official exists
- pretrained_weights\RETFound_mae_natureCFP\RETFound_mae_natureCFP.pth exists

Run:
RUN_RETFOUND_MAE_NATURECFP_LOADING_AUDIT_V1.bat

The script does not access EyePACS train/val/internal/external data. It only loads the official checkpoint, builds the official ViT-Large classifier, audits encoder loading, and runs synthetic BF16 training steps for batch sizes 1, 2, and 4.
