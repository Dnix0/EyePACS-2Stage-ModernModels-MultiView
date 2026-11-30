@echo off
setlocal
cd /d "%~dp0"
python run_mambaout_baseplus384_direct_s42_b20w4_v1.py
if errorlevel 1 exit /b 1
pause
endlocal
