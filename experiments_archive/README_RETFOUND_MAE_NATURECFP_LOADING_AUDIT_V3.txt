RETFound-MAE natureCFP loading audit V3.

Fixes:
1. Uses official factory RETFound_mae.
2. Treats fc_norm missing and norm unexpected as the expected global-pool transition from MAE pretraining to classification.
3. Adds a local forward compatibility shim for current timm, whose base forward passes attn_mask/is_causal while RETFound's custom forward_features has the legacy signature.

No official repository file is modified. No EyePACS split is accessed. Synthetic images only.
Run: RUN_RETFOUND_MAE_NATURECFP_LOADING_AUDIT_V3.bat
