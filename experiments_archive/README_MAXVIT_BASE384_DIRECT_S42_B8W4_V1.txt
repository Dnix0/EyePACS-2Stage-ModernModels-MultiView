MaxViT Base 384 Direct Seed42 B8W4 V1

Locked from audits
- Model: maxvit_base_tf_384.in21k_ft_in1k
- Input: 384 x 384
- Batch / workers: 8 / 4
- BF16, AdamW, LR 5e-5, weight decay 0.05
- Maximum 50 epochs, warm-up 5, patience 10
- Train and Validation only; Internal and External remain protected

Run
conda activate retfound_audit
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
RUN_MAXVIT_BASE384_DIRECT_S42_B8W4_V1.bat

Automatic resume
- First run starts from pretrained weights.
- Re-running the same BAT resumes from last.pth only when the full config matches.
- Model, optimizer, best result, early stopping, history, RNG, CUDA RNG, and DataLoader generator states are restored.

Outputs
outputs_maxvit_base384_direct_s42_b8w4_v1\RUN_COMPLETE.json
outputs_maxvit_base384_direct_s42_b8w4_v1\best_f1_metrics.json
outputs_maxvit_base384_direct_s42_b8w4_v1\best_f1_validation_predictions.csv
outputs_maxvit_base384_direct_s42_b8w4_v1\history.json
outputs_maxvit_base384_direct_s42_b8w4_v1\best_f1.pth
outputs_maxvit_base384_direct_s42_b8w4_v1\last.pth
