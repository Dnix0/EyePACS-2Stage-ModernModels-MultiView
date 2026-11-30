Purpose: audit exact MaxViT and SwinV2 Direct Seed42 runners, the locked master manifest, and any existing Stage1/Stage2/cascade scripts before generating one-click sequential training.

This audit does not train, evaluate Internal, or access External.

Run:
RUN_TWOSTAGE_ONECLICK_PREFLIGHT_V1.bat

Upload:
analysis_twostage_oneclick_prerequisites_v1\TWOSTAGE_ONECLICK_PREREQUISITES_V1.json

After PASS, the one-click package will run sequentially on one GPU:
MaxViT Stage1 S42 -> MaxViT Stage2 S42 -> SwinV2 Stage1 S42 -> SwinV2 Stage2 S42 -> Validation Hard/Soft/Oracle analysis.
