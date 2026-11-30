@echo off
setlocal
cd /d "%~dp0"
python -m py_compile benchmark_eyepacs_inference_cost_v1.py derive_real_cascade_cost_v1.py || exit /b 1
python benchmark_eyepacs_inference_cost_v1.py --warmup 30 --iters 100 || exit /b 1
python derive_real_cascade_cost_v1.py || exit /b 1
echo [PASS] Inference cost benchmark completed.
pause
