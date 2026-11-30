@echo off
setlocal
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
python audit_visionlstm2_tiny_v1_1.py --out visionlstm2_tiny_audit_v1_1
if errorlevel 1 exit /b 1
echo VisionLSTM2 Tiny audit V1.1 completed.
endlocal
