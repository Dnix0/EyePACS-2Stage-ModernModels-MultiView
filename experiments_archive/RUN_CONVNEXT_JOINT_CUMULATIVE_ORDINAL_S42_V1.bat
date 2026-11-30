@echo off
setlocal
cd /d "%~dp0"
python run_convnext_joint_cumulative_ordinal_s42_v1.py
if errorlevel 1 exit /b 1
echo Joint cumulative ordinal Seed42 completed.
endlocal
