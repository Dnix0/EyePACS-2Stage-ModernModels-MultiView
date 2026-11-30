SwinV2 multi-seed extension V3

V3 is based on the inspected official Seed42 runner. Its seed is declared inline:
SEED=42; BATCH=16; WORKERS=2; INPUT=256; ...

V3 changes only:
1. inline SEED value
2. protocol name
3. output directory
4. completion message

Run order:
1. RUN_BUILD_SWINV2_MULTI_SEED_V3.bat
2. RUN_SWINV2_BASE_S1234_B16W2_V3.bat
3. after completion, RUN_SWINV2_BASE_S2025_B16W2_V3.bat

Do not run both GPU jobs simultaneously. Re-run the same seed BAT to resume.
