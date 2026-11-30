@echo off
setlocal
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
python apply_modern5_numerical_policy_v1.py
if errorlevel 1 exit /b 1
echo Modern-5 numerical policy patch applied.
endlocal
