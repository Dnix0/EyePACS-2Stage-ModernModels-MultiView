ConvNeXt V2-Base Joint Cumulative Ordinal B8W2 multi-seed V3

1. Copy all files to the EyePACS project root.
2. Activate the fundus_gpu environment.
3. Run Seed1234 first:
   RUN_CONVNEXT_JOINT_S1234_B8W2_V3.bat
4. After Seed1234 audit, run Seed2025:
   RUN_CONVNEXT_JOINT_S2025_B8W2_V3.bat

Resume:
- Re-run the same BAT.
- Each seed uses an isolated output directory and its own last.pth.
- V3 checkpoints include model, optimizer, epoch, phase, history, best metrics,
  early-stopping counter, Python/NumPy/PyTorch CPU/CUDA RNG, and DataLoader generator state.

Threshold:
- Exact unique-score search.
- Maximize F1; tie -> higher Recall; tie -> lower threshold.
- Seed thresholds are diagnostic only.
- Final primary threshold will be computed once from 3-seed Validation mean raw probability.

No LR scheduler is used. BF16 does not use GradScaler. Protected test remains locked.
