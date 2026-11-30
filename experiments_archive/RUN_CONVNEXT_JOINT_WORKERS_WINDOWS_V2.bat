@echo off
setlocal
cd /d "%~dp0"
python audit_convnext_joint_workers_windows_v2.py
if errorlevel 1 exit /b 1
echo Windows worker audit V2 completed.
endlocal
