# Stage 1 negative-target Grad-CAM

D/E six fixed cases only. Direct and Stage2 panels use positive logit; Stage1 panel uses -logit.

Run in Anaconda Prompt:

```cmd
set KMP_DUPLICATE_LIB_OK=TRUE
python run_convnext_s42_stage1_negative_gradcam.py --image-root "D:\diabetic-retinopathy-detection\preprocessed_384_exact_png" --direct-ckpt "C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView\outputs_convnext_direct_s42_recovery_full_v1\best_f1.pth" --stage1-ckpt "C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView\outputs_convnext_stage1_s42_recovery_full_v1\best_f1.pth" --stage2-ckpt "C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView\outputs_convnext_stage2_s42_recovery_full_v1\best_f1.pth" --cases "CONVNEXT_S42_STAGE1_NEGATIVE_GRADCAM_CASES.csv" --output "C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView\gradcam_convnext_s42_stage1_negative"
```
