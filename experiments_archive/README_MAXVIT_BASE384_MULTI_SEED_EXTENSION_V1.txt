MaxViT Base 384 Multi-Seed Extension V1

Purpose
- Preserve the completed Seed42 runner as the exact source lineage.
- Create Seed1234 and Seed2025 runners by changing only seed, protocol name, and output folder.
- Keep model, input, optimizer, augmentation, 50 epochs, warm-up 5, patience 10, B8W4, threshold policy, resume state, and split protection unchanged.
- Do not access Internal or External during these two training runs.

Step 1: Build the two runners
RUN_BUILD_MAXVIT_BASE384_MULTI_SEED_EXTENSION_V1.bat

Step 2: Train Seed1234
RUN_MAXVIT_BASE384_S1234_B8W4_V1.bat

Step 3: Train Seed2025
RUN_MAXVIT_BASE384_S2025_B8W4_V1.bat

The two seeds may be run sequentially. Do not run both simultaneously on the same GPU.
If interrupted, rerun the same seed BAT. The copied runner preserves the original automatic last.pth resume behavior.

Expected output folders
outputs_maxvit_base384_direct_s1234_b8w4_v1
outputs_maxvit_base384_direct_s2025_b8w4_v1

After both finish, upload from each folder:
RUN_COMPLETE.json
best_f1_metrics.json
best_f1_validation_predictions.csv
history.json

Next analysis, not included in this package
- Align Seed42, Seed1234, and Seed2025 Validation predictions.
- Compute arithmetic three-seed mean probability.
- Select the final threshold only from the three-seed mean Validation probability.
- Lock the complete system before opening Internal once.
