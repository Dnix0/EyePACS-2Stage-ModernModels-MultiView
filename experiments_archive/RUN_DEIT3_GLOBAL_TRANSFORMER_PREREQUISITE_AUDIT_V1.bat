@echo off
setlocal
cd /d "%~dp0"
python audit_deit3_global_transformer_prerequisites_v1.py
if errorlevel 1 exit /b 1
pause
endlocal
