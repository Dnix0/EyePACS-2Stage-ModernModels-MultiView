@echo off
setlocal
cd /d "%~dp0"
python run_maxvit_joint_3state_aux_s42_v1.py
if errorlevel 1 exit /b 1
pause
endlocal
