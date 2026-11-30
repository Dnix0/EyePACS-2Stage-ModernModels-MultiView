MAXVIT JOINT EXP-MSE5 S42 V1

Purpose
- Single locked seed42 validation experiment only.
- Shared MaxViT backbone with three equal-weight objectives:
  1) BCE P(Grade >= 1)
  2) BCE P(Grade >= 2), monotonic by l2 = l1 - softplus(gap)
  3) exp-MSE on one 5-grade distribution (Grade 0..4)
- exp-MSE lambda is fixed at 0.0465538229994773.
- No lambda search, threshold grid, loss-weight search, or alternative method search.

Locked settings preserved from the supplied runner
- Model: maxvit_base_tf_384.in21k_ft_in1k
- Seed 42, image size 384, batch 8, workers 4
- AdamW, LR 5e-5, min LR 1e-6, weight decay 0.05
- 5 warmup epochs, max 50 epochs, patience 10, drop path 0.2
- bfloat16 autocast, same transforms, same manifest/splits
- Primary checkpoint: Validation Grade>=2 F1, with recall then lower-threshold tie-break
- Full resume state: model, optimizer, epoch, best, counter, history, Python/NumPy/CPU/CUDA/DataLoader RNG
- Protected Internal and External sets remain inaccessible.

exp-MSE formula implemented
- p = softmax(logits)
- E = sum_k p_k * k
- Var = sum_k p_k * (k - E)^2
- loss = (E - y)^2 + lambda * Var

Validation outputs
- Grade>=1 and Grade>=2 metrics and exact F1-optimal thresholds
- 5-grade probabilities, argmax grade prediction, macro-F1, QWK, ordinal MAE, 5x5 confusion matrix
- Derived 3-state prediction: Grade 0 / Grade 1 / Grade 2+ from the same 5-grade argmax
- Best predictions CSV, metrics JSON, history JSON, best_f1.pth, last.pth, RUN_COMPLETE.json

Execution
1. Put the BAT and PY files in the project root where data/manifests exists.
2. Double-click RUN_MAXVIT_JOINT_EXPMSE5_S42_V1.bat.
3. Re-running the same BAT resumes automatically from last.pth if configuration matches exactly.

Important
- This package runs no additional seed and opens no protected test split.
- RUN_COMPLETE.json is produced after normal completion or early stopping.
