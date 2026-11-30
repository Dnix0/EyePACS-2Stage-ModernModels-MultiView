@echo off
setlocal
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
if errorlevel 1 exit /b 1
python export_convnext_stage2_full_validation_3seed.py
if errorlevel 1 exit /b 1
echo ConvNeXt Stage2 full-validation 3-seed export completed.
endlocal
