@echo off
setlocal
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
python audit_deit_maxvit_postpolicy_v1.py
if errorlevel 1 exit /b 1
echo Modern-5 post-policy audit completed.
endlocal
