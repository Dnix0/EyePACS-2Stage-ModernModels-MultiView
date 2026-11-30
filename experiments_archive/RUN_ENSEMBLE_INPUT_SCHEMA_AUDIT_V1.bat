@echo off
setlocal
cd /d "%~dp0"
python audit_ensemble_comparison_input_schemas_v1.py
if errorlevel 1 exit /b 1
pause
endlocal
