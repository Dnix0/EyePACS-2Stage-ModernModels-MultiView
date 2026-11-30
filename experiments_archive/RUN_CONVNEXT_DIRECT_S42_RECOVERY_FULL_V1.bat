@echo off
setlocal
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
python run_convnext_direct_s42_recovery_full_v1.py
if errorlevel 1 exit /b 1
echo ConvNeXt recovery full training completed.
endlocal
