@echo off
setlocal
cd /d "%~dp0"
python analyze_maxvit_3seed_mean_probability_validation_v1.py
if errorlevel 1 exit /b 1
pause
endlocal
