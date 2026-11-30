@echo off
setlocal
cd /d %~dp0\..\..
python scripts\train\run_baseline.py --model densenet121 --task direct --seed 42 --epochs 2 --batch-size 4 --workers 8 --smoke-train-rows 64 --smoke-val-rows 32 --stop-after-epoch 0
if errorlevel 1 exit /b 1
python scripts\train\run_baseline.py --model densenet121 --task direct --seed 42 --epochs 2 --batch-size 4 --workers 8 --smoke-train-rows 64 --smoke-val-rows 32 --resume outputs\densenet121_direct_S42\last.pth
if errorlevel 1 exit /b 1
python scripts\train\run_baseline.py --model densenet121 --task stage1 --seed 42 --epochs 1 --batch-size 4 --workers 8 --smoke-train-rows 64 --smoke-val-rows 64
if errorlevel 1 exit /b 1
python scripts\train\run_baseline.py --model densenet121 --task stage2 --seed 42 --epochs 1 --batch-size 4 --workers 8 --smoke-train-rows 64 --smoke-val-rows 64
endlocal
