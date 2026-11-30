# SwinV2 MV-1 Equal-Mean Direct, Seed 42

## Purpose
Implementation control for single-image-derived pseudo-views. This is not the proposed dynamic router yet.

## Locked design
- 5 views: preprocessed global plus four 65% overlapping corner crops from the original image.
- Shared SwinV2-Base encoder.
- Equal mean of five feature vectors.
- Direct endpoint only: Grade 0/1 vs Grade 2+.
- Train and Validation only. Internal test and external holdout are not materialized.
- Validation threshold policy matches the official SwinV2 runner.
- Batch 2 with gradient accumulation 8, effective batch 16.

## Important difference from single-view augmentation
The view set uses shared H/V flip, rotation and brightness/contrast parameters. RandomResizedCrop, RandAugment and RandomErasing are not used because independent geometric transforms would destroy pseudo-view correspondence. This change is explicitly logged in config.

## Run order
1. `run_swinv2_mv_equalmean_direct_s42_v1.bat --smoke-test`
2. Inspect `outputs_swinv2_mv_equalmean_direct_s42_v1/SMOKE_COMPLETE.json` and GPU memory.
3. Delete the smoke output folder before the full run, or rename it.
4. `run_swinv2_mv_equalmean_direct_s42_v1.bat`

## Expected files
- INPUT_AUDIT.json
- history.json
- best_f1.pth
- last.pth
- best_f1_metrics.json
- best_f1_validation_predictions.csv
- RUN_COMPLETE.json

## Gate
Only after MV-1 completes normally should Stage 1/2 and dynamic router variants be generated.
