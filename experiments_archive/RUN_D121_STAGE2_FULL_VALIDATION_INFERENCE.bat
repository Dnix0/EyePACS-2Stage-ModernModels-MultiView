@echo off
setlocal
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
python infer_d121_stage2_full_validation.py --batch-size 4 --workers 8 --threshold 0.33
if errorlevel 1 exit /b 1
echo.
echo Full-validation Stage 2 inference completed.
echo Output: exports_d121_cascade_v2\D121_STAGE2_S42_FULL_VALIDATION_INFERENCE.csv
endlocal
