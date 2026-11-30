@echo off
setlocal
cd /d "%~dp0"
python audit_convnext_joint_batch_workers_v1.py
if errorlevel 1 exit /b 1
echo Batch and worker systems audit completed.
endlocal
