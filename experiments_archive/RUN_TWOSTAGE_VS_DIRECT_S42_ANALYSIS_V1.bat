@echo off
setlocal
cd /d "%~dp0"
python analyze_twostage_vs_direct_s42_v1.py
if errorlevel 1 exit /b 1
pause
endlocal
