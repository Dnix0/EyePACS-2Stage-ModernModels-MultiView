@echo off
setlocal
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
python build_export_convnext_stage1_bestf1_metadata_v1.py
if errorlevel 1 exit /b 1
python export_convnext_stage1_bestf1_validation_metadata_v1.py
if errorlevel 1 exit /b 1
echo ConvNeXt Stage1 best-F1 metadata export completed.
endlocal
