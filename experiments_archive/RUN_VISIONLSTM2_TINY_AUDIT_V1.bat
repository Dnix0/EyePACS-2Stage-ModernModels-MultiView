@echo off
setlocal
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
python audit_visionlstm2_tiny_v1.py
if errorlevel 1 exit /b 1
echo VisionLSTM2 Tiny audit completed.
endlocal
