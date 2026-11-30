@echo off
setlocal
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
python audit_modern5_pretrained_v2.py
if errorlevel 1 exit /b 1
echo Modern-5 pretrained audit V2 completed.
endlocal
