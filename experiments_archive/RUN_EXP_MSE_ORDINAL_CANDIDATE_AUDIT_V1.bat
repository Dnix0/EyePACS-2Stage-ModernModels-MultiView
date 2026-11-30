@echo off
setlocal
cd /d "%~dp0"
python audit_exp_mse_ordinal_candidate_v1.py
if errorlevel 1 exit /b 1
pause
endlocal
