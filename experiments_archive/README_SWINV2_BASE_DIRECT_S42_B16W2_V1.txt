SwinV2 Base Direct Seed42 B16W2 V1

Model
swinv2_base_window12to16_192to256.ms_in22k_ft_in1k

Task
EyePACS Grade 0-1 vs Grade 2-4 direct binary classification.

Locked conditions
Input 256; physical batch 16; workers 2; BF16; AdamW LR 5e-5; weight decay 0.05; 5 warm-up epochs; cosine decay; 50 maximum epochs; patience 10; DropPath 0.2; BCEWithLogitsLoss with raw binary targets.

Protected split policy
Train and Validation only. Internal and External holdouts are not read.

Run
conda activate retfound_audit
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
RUN_SWINV2_BASE_DIRECT_S42_B16W2_V1.bat

Resume
Run the same BAT again. The runner resumes from its own last.pth with optimizer, history, early stopping, RNG, CUDA RNG, and DataLoader generator states.

Outputs
outputs_swinv2_base_direct_s42_b16w2_v1
- RUN_COMPLETE.json
- best_f1_metrics.json
- best_f1_validation_predictions.csv
- history.json
- best_f1.pth
- last.pth
