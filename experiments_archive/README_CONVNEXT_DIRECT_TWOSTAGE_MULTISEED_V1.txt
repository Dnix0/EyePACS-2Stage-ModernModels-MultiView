ConvNeXt V2 Direct + Independent Two-Stage Multi-Seed V1

Purpose:
- Repeat the locked seed42 Recovery Full V1 protocol for seeds 1234 and 2025.
- Tasks: Direct, Stage 1, Stage 2. Total: 6 training jobs.

Locked conditions preserved from seed42:
- convnextv2_base, input 384, batch 4, workers 4
- max epochs 25, patience 10
- epoch 0 head-only warm-up
- head LR 5e-5, backbone LR 5e-6
- AdamW, weight decay 1e-4, no decay for norm/GRN/bias/1D
- BF16, BCEWithLogitsLoss, gradient clip 5.0
- Validation-only threshold grid 0.01 to 0.99
- protected test access false
- original optimizer recreation behavior preserved for strict seed42 comparability

Run audit:
python audit_convnext_direct_twostage_multiseed_v1.py

Run all jobs:
python run_convnext_direct_twostage_multiseed_v1.py

Or double-click / run:
run_convnext_direct_twostage_multiseed_v1.bat

Job order:
1 Direct seed1234
2 Stage1 seed1234
3 Stage2 seed1234
4 Direct seed2025
5 Stage1 seed2025
6 Stage2 seed2025

Resume behavior:
- PASS jobs are skipped automatically.
- Incomplete jobs use their own last.pth automatically.
- If interrupted mid-epoch, that epoch restarts from the previous completed epoch.
- Do not modify runner settings, manifest, or output folder names during the experiment.
