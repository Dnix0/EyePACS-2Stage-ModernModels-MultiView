@echo off
setlocal
cd /d "%~dp0"
python prepare_new3_original3_hybrid3_lineage_lock_v1.py
if errorlevel 1 exit /b 1
pause
endlocal
