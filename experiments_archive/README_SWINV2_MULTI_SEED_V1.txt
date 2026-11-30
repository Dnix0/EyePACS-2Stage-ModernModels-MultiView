SwinV2 Base B16W2 multi-seed extension V1

Purpose
- Extend the official Seed42 Direct runner to seeds 1234 and 2025.
- Change only seed, protocol name, and output directory.
- Keep Internal and External unopened during training.

Order
1. RUN_BUILD_SWINV2_MULTI_SEED_V1.bat
2. RUN_SWINV2_BASE_S1234_B16W2_V1.bat
3. After seed1234 completes, RUN_SWINV2_BASE_S2025_B16W2_V1.bat

Do not run both GPU jobs simultaneously. Re-run the same seed BAT to resume from that seed's last.pth.

Expected outputs
outputs_swinv2_base_direct_s1234_b16w2_v1
outputs_swinv2_base_direct_s2025_b16w2_v1

After both complete, create 3-seed mean-probability Validation, select its Validation threshold, then run one locked 3-seed mean-probability Internal evaluation. Only after that may SwinV2 enter the final New-3 comparison.
