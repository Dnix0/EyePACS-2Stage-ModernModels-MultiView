@echo off
setlocal
cd /d "%~dp0"
python audit_new3_lineage_and_validation_inputs_v1.py
if errorlevel 1 exit /b 1
pause
endlocal
