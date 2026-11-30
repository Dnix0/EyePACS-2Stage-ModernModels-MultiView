@echo off
setlocal
cd /d "%~dp0"
python audit_retfound_mae_v1_implementation_rootcause_v1.py
if errorlevel 1 exit /b 1
pause
endlocal
