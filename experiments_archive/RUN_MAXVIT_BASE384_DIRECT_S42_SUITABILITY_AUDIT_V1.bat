@echo off
setlocal
cd /d "%~dp0"
python audit_maxvit_base384_direct_s42_suitability_v1.py
if errorlevel 1 exit /b 1
pause
endlocal
