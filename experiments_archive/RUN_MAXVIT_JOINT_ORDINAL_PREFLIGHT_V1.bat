@echo off
setlocal
cd /d "%~dp0"
python audit_maxvit_joint_ordinal_preflight_v1.py
if errorlevel 1 exit /b 1
pause
endlocal
