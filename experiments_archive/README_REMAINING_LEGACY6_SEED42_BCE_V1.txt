LEGACY REMAINING SIX RUNS V1

Run order
1. ResNet50 Direct
2. ResNet50 Stage 1
3. ResNet50 Stage 2
4. EfficientNetB3 Direct
5. EfficientNetB3 Stage 1
6. EfficientNetB3 Stage 2

Locked protocol
- Seed 42
- exactPNG384
- Standard BCEWithLogitsLoss
- AdamW, lr 5e-5, weight decay 1e-4
- CosineAnnealingLR
- 25 maximum epochs
- patience 8
- batch size 4
- workers 8
- AMP enabled
- Best Validation F1 checkpoint
- Protected splits remain locked

Important
- Do not use DenseNet121 Stage 2 threshold 0.33 for the other models.
- Every model uses its own Validation-selected Stage 2 threshold.
- After all six tasks finish, run build_remaining_stage2_inference_batch.py.
- Then run RUN_REMAINING_LEGACY_STAGE2_FULL_VALIDATION.bat.
- Full-validation Stage 2 inference is mandatory for unbiased Real Cascade specificity and F1.

Resume
- Resume each interrupted run with exactly the same immutable options and add --resume <run_dir>\last.pth.
