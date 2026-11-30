@echo off
setlocal
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
python audit_vmamba_native_prerequisites_v1.py
if errorlevel 1 exit /b 1
echo VMamba native prerequisite audit completed.
endlocal
