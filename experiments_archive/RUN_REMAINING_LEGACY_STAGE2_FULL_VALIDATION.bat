@echo off
setlocal
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
echo ============================================================
echo Full-validation Stage 2 inference: resnet50, threshold=0.42
python infer_legacy_stage2_full_validation.py --model resnet50 --checkpoint "C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView\outputs_legacy3_seed42_bce_v1\resnet50_stage2_S42\best_f1.pth" --threshold 0.42 --batch-size 4 --workers 8 --output-dir "C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView\exports_resnet50_cascade_v1"
if errorlevel 1 exit /b 1
echo ============================================================
echo Full-validation Stage 2 inference: efficientnet_b3, threshold=0.44
python infer_legacy_stage2_full_validation.py --model efficientnet_b3 --checkpoint "C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView\outputs_legacy3_seed42_bce_v1\efficientnet_b3_stage2_S42\best_f1.pth" --threshold 0.44 --batch-size 4 --workers 8 --output-dir "C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView\exports_efficientnet_b3_cascade_v1"
if errorlevel 1 exit /b 1
echo Full-validation inference completed for ResNet50 and EfficientNetB3.
endlocal
