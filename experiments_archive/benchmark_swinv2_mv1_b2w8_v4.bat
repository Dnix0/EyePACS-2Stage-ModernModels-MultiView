@echo off
cd /d %~dp0
echo === SwinV2 MV1 Throughput Benchmark B2W8 ===
python run_swinv2_mv_equalmean_direct_s42_v4_benchmarkfix.py --benchmark-steps 200 --batch-size 2 --accum-steps 8 --workers 8 --forward-mode batched --amp bf16
if errorlevel 1 (
  echo [FAILED] B2W8 benchmark failed or ran out of memory.
) else (
  echo [PASS] B2W8 benchmark completed.
)
pause
