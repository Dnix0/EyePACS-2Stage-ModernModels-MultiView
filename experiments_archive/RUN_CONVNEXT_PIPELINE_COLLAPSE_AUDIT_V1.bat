@echo off
setlocal
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
python audit_convnext_pipeline_collapse_v1.py
if errorlevel 1 exit /b 1
echo ConvNeXt pipeline collapse audit completed.
endlocal
