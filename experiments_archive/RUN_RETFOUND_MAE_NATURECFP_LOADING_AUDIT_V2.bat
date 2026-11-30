@echo off
setlocal
cd /d "%~dp0"
python audit_retfound_mae_naturecfp_loading_v2.py
if errorlevel 1 exit /b 1
pause
endlocal
