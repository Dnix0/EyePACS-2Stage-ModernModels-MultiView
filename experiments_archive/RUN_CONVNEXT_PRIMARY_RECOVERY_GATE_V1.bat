@echo off
setlocal
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
python run_convnext_primary_recovery_gate_v1.py
if errorlevel 1 exit /b 1
echo ConvNeXt primary recovery gate completed.
endlocal
