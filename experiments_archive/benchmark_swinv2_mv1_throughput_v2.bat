@echo off
cd /d %~dp0
set SCRIPT=run_swinv2_mv_equalmean_direct_s42_v2opt.py
echo === B2 W4 Batched ===
python %SCRIPT% --benchmark-steps 200 --batch-size 2 --accum-steps 8 --workers 4 --forward-mode batched
if errorlevel 1 echo B2W4 FAILED

echo === B2 W8 Batched ===
python %SCRIPT% --benchmark-steps 200 --batch-size 2 --accum-steps 8 --workers 8 --forward-mode batched
if errorlevel 1 echo B2W8 FAILED

echo === B4 W4 Batched ===
python %SCRIPT% --benchmark-steps 200 --batch-size 4 --accum-steps 4 --workers 4 --forward-mode batched
if errorlevel 1 echo B4W4 FAILED OR OOM
pause
