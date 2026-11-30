@echo off
setlocal
cd /d "%~dp0"
python run_convnext_joint_cumulative_ordinal_s1234_b8w2_v3.py
if errorlevel 1 exit /b 1
echo Joint ordinal B8W2 Seed1234 completed.
endlocal
