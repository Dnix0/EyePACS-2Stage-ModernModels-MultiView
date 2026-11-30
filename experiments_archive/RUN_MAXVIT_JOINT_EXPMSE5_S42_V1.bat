@echo off
setlocal
cd /d "%~dp0"
python run_maxvit_joint_expmse5_s42_v1.py
if errorlevel 1 (
  echo [FAILED] MAXVIT JOINT EXP-MSE5 S42 V1
  exit /b 1
)
echo [DONE] MAXVIT JOINT EXP-MSE5 S42 V1
endlocal
