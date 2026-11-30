# SwinV2 MV Equal-Mean Two-Stage Seed42 + Cache Move

## Cache relocation first
Run `move_mv_native_cache_C_to_D_verified.bat` only after all current training Python processes are closed. It copies to `D:\EyePACS_CACHE\mv_native_clahe_cache_v1`, verifies PNG count, total bytes and CACHE_COMPLETE.json, then asks before deleting C and creating a junction. The C path remains valid after the junction.

## Training order
1. `run_swinv2_mv_equalmean_stage1_s42_v1.bat`
2. `run_swinv2_mv_equalmean_stage2_s42_v1.bat`

Both use batch 4, accumulation 4, workers 4, batched BxV forward, BF16, native CLAHE cache and robust resume. Stage 2 trains/evaluates checkpoint selection only on `stage2_eligible==1`.

## Important next step
After both trainings complete, a separate frozen evaluator must load the two best checkpoints and generate full-Validation Stage 1 and Stage 2 probabilities for all 7,026 rows before Hard Cascade and Soft Product are calculated. Do not combine the eligible-only Stage 2 CSV directly with Stage 1.
