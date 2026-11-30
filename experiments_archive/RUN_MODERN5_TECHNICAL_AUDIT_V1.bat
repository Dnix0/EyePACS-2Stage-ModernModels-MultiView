@echo off
setlocal
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
python audit_modern5_timm_environment.py --lock MODERN5_TECHNICAL_AUDIT_LOCK_V1.json
if errorlevel 1 exit /b 1
echo Modern-5 technical audit completed.
endlocal
