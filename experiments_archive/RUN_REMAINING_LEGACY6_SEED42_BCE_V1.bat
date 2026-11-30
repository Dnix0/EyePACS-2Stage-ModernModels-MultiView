@echo off
setlocal EnableExtensions
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
set OUT=outputs_legacy3_seed42_bce_v1
set COMMON=--seed 42 --epochs 25 --batch-size 4 --workers 8 --lr 5e-5 --patience 8 --output-root %OUT%

echo ============================================================
echo [1/6] ResNet50 Direct
python scripts\train\run_baseline.py --model resnet50 --task direct %COMMON%
if errorlevel 1 goto :failed

echo ============================================================
echo [2/6] ResNet50 Stage 1
python scripts\train\run_baseline.py --model resnet50 --task stage1 %COMMON%
if errorlevel 1 goto :failed

echo ============================================================
echo [3/6] ResNet50 Stage 2
python scripts\train\run_baseline.py --model resnet50 --task stage2 %COMMON%
if errorlevel 1 goto :failed

echo ResNet50 Stage 2 threshold will be read from best_f1_metrics.json before full-validation inference.
echo Do not guess or reuse DenseNet121 threshold 0.33.

echo ============================================================
echo [4/6] EfficientNetB3 Direct
python scripts\train\run_baseline.py --model efficientnet_b3 --task direct %COMMON%
if errorlevel 1 goto :failed

echo ============================================================
echo [5/6] EfficientNetB3 Stage 1
python scripts\train\run_baseline.py --model efficientnet_b3 --task stage1 %COMMON%
if errorlevel 1 goto :failed

echo ============================================================
echo [6/6] EfficientNetB3 Stage 2
python scripts\train\run_baseline.py --model efficientnet_b3 --task stage2 %COMMON%
if errorlevel 1 goto :failed

echo ============================================================
echo Six training runs completed.
echo Next: read each Stage 2 threshold and run full-validation inference.
exit /b 0

:failed
echo Training stopped because the current run failed.
exit /b 1
