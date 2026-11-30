@echo off
setlocal
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
python repair_run_baseline_indentation_v1.py
if errorlevel 1 exit /b 1
python -m py_compile scripts\train\run_baseline.py
if errorlevel 1 exit /b 1
echo run_baseline.py indentation repair completed.
endlocal
