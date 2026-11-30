@echo off
setlocal
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
set OUT=outputs_legacy3_seed42_bce_v1
set COMMON=--model densenet121 --seed 42 --epochs 25 --batch-size 4 --workers 8 --lr 5e-5 --patience 8 --output-root %OUT%
python scripts\train\run_baseline.py %COMMON% --task direct
if errorlevel 1 exit /b 1
python scripts\train\run_baseline.py %COMMON% --task stage1
if errorlevel 1 exit /b 1
python scripts\train\run_baseline.py %COMMON% --task stage2
if errorlevel 1 exit /b 1
echo DenseNet121 Direct, Stage1, Stage2 completed.
