@echo off
setlocal
cd /d "%~dp0"
python build_convnext_joint_b8w2_from_b4w4_v2.py
if errorlevel 1 exit /b 1
python run_convnext_joint_cumulative_ordinal_s42_b8w2_v2.py
if errorlevel 1 exit /b 1
echo Joint ordinal B8W2 Seed42 completed.
endlocal
