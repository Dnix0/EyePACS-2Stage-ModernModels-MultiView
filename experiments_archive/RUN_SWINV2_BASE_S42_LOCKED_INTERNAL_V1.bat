@echo off
setlocal
cd /d "%~dp0"
python evaluate_swinv2_base_s42_locked_internal_v1.py
if errorlevel 1 exit /b 1
pause
endlocal
