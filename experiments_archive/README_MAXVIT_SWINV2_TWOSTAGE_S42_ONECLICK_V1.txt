One-click sequential Seed42 two-stage pilot for MaxViT and SwinV2.

Order on one GPU:
1 MaxViT Stage1
2 MaxViT Stage2
3 SwinV2 Stage1
4 SwinV2 Stage2
5 Validation Hard Cascade, pre-fixed Soft Product, Oracle Stage2, and error-propagation analysis

Each training has an independent folder and resume state. If interrupted, run the same BAT again. Completed jobs are skipped.
No Internal or External data are accessed.

Run:
RUN_MAXVIT_SWINV2_TWOSTAGE_S42_ONECLICK_V1.bat

Final outputs:
analysis_twostage_oneclick_s42_validation_v1\TWOSTAGE_ONECLICK_S42_VALIDATION_ANALYSIS.json
analysis_twostage_oneclick_s42_validation_v1\MAXVIT_S42_TWOSTAGE_VALIDATION.csv
analysis_twostage_oneclick_s42_validation_v1\SWINV2_S42_TWOSTAGE_VALIDATION.csv
