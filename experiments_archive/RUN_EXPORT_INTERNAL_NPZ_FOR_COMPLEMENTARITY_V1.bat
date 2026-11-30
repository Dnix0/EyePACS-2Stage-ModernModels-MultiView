@echo off
setlocal
cd /d "%~dp0"
python export_internal_npz_for_complementarity_v1.py
if errorlevel 1 exit /b 1
pause
endlocal
