# MV-1 optimization V2

1. Build the one-time native CLAHE cache: `build_mv_native_clahe_cache_v1.bat`.
2. Run `benchmark_swinv2_mv1_throughput_v2.bat`. It evaluates B2W4, B2W8 and B4W4 with batched BxV encoder forward.
3. Compare each output history.json: seconds, peak_allocated_mb, and processed rows. Choose throughput/VRAM only, never Validation performance.
4. Recommended full-run syntax after benchmarking: `run_swinv2_mv_equalmean_direct_s42_v2opt.bat --batch-size 2 --accum-steps 8 --workers 4 --forward-mode batched`.

The optimized runner uses the same five views, labels, model, optimizer, loss, threshold rule and effective batch 16. Changes are operational only: cached CLAHE, batched view forward, and configurable DataLoader. Each setting has an isolated output directory.
