@echo off
setlocal EnableExtensions
cd /d "%~dp0"
python run_swinv2_mv_equalmean_direct_multiseed_locked.py --seed 1234 --task direct --batch-size 4 --accum-steps 4 --workers 4 --forward-mode batched --amp bf16 --cache-dir "D:\EyePACS_CACHE\mv_native_clahe_cache_v1" %*
if errorlevel 1 (echo [FAIL] S1234 MV Direct failed.& pause & exit /b 1)
echo [PASS] S1234 MV Direct completed.
pause
