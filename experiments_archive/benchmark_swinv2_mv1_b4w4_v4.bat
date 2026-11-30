@echo off
cd /d %~dp0
echo === SwinV2 MV1 Throughput Benchmark B4W4 ===
python run_swinv2_mv_equalmean_direct_s42_v4_benchmarkfix.py --benchmark-steps 200 --batch-size 4 --accum-steps 4 --workers 4 --forward-mode batched --amp bf16
if errorlevel 1 (
  echo [FAILED] B4W4 benchmark failed or ran out of memory.
) else (
  echo [PASS] B4W4 benchmark completed.
)
pause
