# Separate SwinV2 MV-1 throughput benchmarks

Each BAT runs exactly one benchmark epoch with 200 training steps and at most 50 validation steps. It does not continue to 50 epochs.

- B2W4: physical batch 2, accumulation 8, workers 4, effective batch 16.
- B2W8: physical batch 2, accumulation 8, workers 8, effective batch 16.
- B4W4: physical batch 4, accumulation 4, workers 4, effective batch 16.

All use batched BxV forward, BF16 AMP, and the CLAHE cache. Each setting writes to an isolated output folder ending in `_bench`. Compare `seconds`, `peak_allocated_mb`, and `peak_reserved_mb` only. Do not use validation metrics to choose the throughput setting.
