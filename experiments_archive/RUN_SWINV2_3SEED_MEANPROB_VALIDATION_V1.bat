@echo off
setlocal
cd /d "%~dp0"
python analyze_swinv2_3seed_meanprob_validation_v1.py
if errorlevel 1 exit /b 1
pause
endlocal
