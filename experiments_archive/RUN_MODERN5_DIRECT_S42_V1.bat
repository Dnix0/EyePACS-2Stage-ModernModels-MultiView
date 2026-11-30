@echo off
setlocal
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
python run_modern5_direct_s42_v1.py
if errorlevel 1 exit /b 1
echo Modern-5 Direct Seed42 full training completed.
endlocal
