@echo off
setlocal
cd /d "%~dp0"
python audit_exact_new3_original3_lineages_v2.py
if errorlevel 1 exit /b 1
pause
endlocal
