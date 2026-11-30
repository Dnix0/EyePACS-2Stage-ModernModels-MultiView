# MV-1 Optimization V3: AMP and robust resume

- Default AMP is BF16, matching the official SwinV2 lineage. BF16 does not require loss scaling.
- Optional `--amp fp16` enables `torch.amp.GradScaler`; its state is saved and restored.
- `last.pth` contains model, optimizer, scaler, epoch, best state, early-stopping counter, history, Python/NumPy/Torch/CUDA RNG, DataLoader generator state, config, manifest hash and protocol.
- Checkpoints are written atomically through `.tmp`; the previous valid file is kept as `last_prev.pth`.
- Resume is automatic when the exact output directory contains `last.pth`; config mismatch stops execution.
- Use BF16 unless a reproducible reason requires FP16.

Recommended full run after throughput selection:
`run_swinv2_mv_equalmean_direct_s42_v3opt_amp_resume.bat --batch-size 2 --accum-steps 8 --workers 4 --forward-mode batched --amp bf16`
