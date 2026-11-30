@echo off
setlocal
cd /d "%~dp0"
python audit_swinv2_batch_workers_protocol_v1.py
if errorlevel 1 exit /b 1
pause
endlocal
