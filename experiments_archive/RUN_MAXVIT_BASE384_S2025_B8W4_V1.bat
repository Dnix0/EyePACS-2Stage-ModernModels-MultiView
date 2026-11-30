@echo off
setlocal
cd /d "%~dp0"
python run_maxvit_base384_direct_s2025_b8w4_v1.py
if errorlevel 1 exit /b 1
pause
endlocal
