@echo off
setlocal EnableExtensions
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
python audit_modern5_numerical_stability_v1.py
if errorlevel 1 exit /b 1
echo Modern-5 numerical stability audit completed.
endlocal
