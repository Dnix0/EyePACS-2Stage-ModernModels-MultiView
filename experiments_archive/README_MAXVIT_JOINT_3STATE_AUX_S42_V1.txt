MaxViT Joint Cumulative Ordinal + Explicit 3-State Auxiliary Head, Seed42.

One planned change from the completed Joint Ordinal experiment:
- Add one 3-class head for Grade 0 / Grade 1 / Grade 2+.
- Total loss = BCE(ge1) + BCE(ge2) + CE(3-state), fixed weights 1:1:1.

Unchanged: MaxViT Base 384 pretrained model, data/split, augmentation, batch 8, workers 4, BF16, AdamW, LR 5e-5, warmup 5, max 50, patience 10, monotonic ordinal parameterization, exact-F1 rule, and ge2 F1 checkpoint selection.
No Internal or External access. No lambda/threshold/weight search.

Run: RUN_MAXVIT_JOINT_3STATE_AUX_S42_V1.bat
Output: outputs_maxvit_joint_3state_aux_s42_b8w4_v1
Upload after completion: RUN_COMPLETE.json, best_f1_metrics.json, best_f1_validation_predictions.csv, history.json
