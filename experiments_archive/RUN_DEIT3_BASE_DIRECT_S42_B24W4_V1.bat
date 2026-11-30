@echo off
setlocal
cd /d "%~dp0"
python run_deit3_base_direct_s42_b24w4_v1.py
if errorlevel 1 exit /b 1
pause
endlocal
