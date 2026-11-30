@echo off
setlocal
cd /d "%~dp0"
python analyze_swinv2_densenet_internal_complementarity_v2.py
if errorlevel 1 exit /b 1
pause
endlocal
