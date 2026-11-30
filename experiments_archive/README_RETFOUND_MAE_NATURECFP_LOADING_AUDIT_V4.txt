RETFound-MAE natureCFP loading audit V4.

V4 retains V3 fixes and additionally normalizes the singleton token dimension returned by the legacy RETFound custom ViT under current timm. It converts [B,1,D] features to [B,D] before the binary head, producing logits [B,1].

No official repository file is modified. No EyePACS split is accessed. Synthetic images only.
Run: RUN_RETFOUND_MAE_NATURECFP_LOADING_AUDIT_V4.bat
