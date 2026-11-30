@echo off
setlocal
cd /d "%~dp0"
python analyze_mambaout_modern_complementarity_v1.py
if errorlevel 1 exit /b 1
pause
endlocal
