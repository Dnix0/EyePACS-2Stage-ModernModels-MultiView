@echo off
setlocal EnableExtensions
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView

set "RUNNER=scripts\train\run_baseline.py"
set "OUT=outputs_modern5_direct_s42_smoke_v1_1"

if not exist "%RUNNER%" (
  echo [ERROR] Runner not found: %CD%\%RUNNER%
  exit /b 1
)

for %%M in (convnextv2_base deit3_base_384 swinv2_base_384 maxvit_tiny_384 visionlstm2_tiny_384) do (
  echo.
  echo ===== SMOKE %%M =====
  python "%RUNNER%" --model %%M --task direct --seed 42 --epochs 1 --batch-size 4 --workers 0 --lr 5e-5 --patience 10 --smoke-train-rows 8 --smoke-val-rows 8 --output-root "%OUT%"
  if errorlevel 1 (
    echo [ERROR] Smoke test failed for %%M
    exit /b 1
  )
)

echo.
echo [PASS] Modern-5 Direct Seed42 smoke tests completed.
endlocal
