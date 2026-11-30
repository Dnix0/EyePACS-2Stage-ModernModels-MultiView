EyePACS inference-cost benchmark v1

Run:
  run_inference_cost_benchmark_v1.bat

Measures on the current CUDA GPU:
- MaxViT SV: batch 1 and official batch 8, input 384
- SwinV2 SV: batch 1 and official batch 16, input 256
- SwinV2 MV: batch 1 and official batch 4, 5 views, input 256
- BF16 GPU forward latency: mean, SD, median, p95, per-image latency, throughput
- Parameters, peak allocated/reserved VRAM
- Best-effort torch.profiler FLOPs
- Worst-case Two-Stage/New-2/Proposed derived costs
- Dataset-specific real-cascade costs when Proposed prediction CSV files are present

Important:
- Run with no other GPU job active.
- First close browsers or programs using CUDA if possible.
- Results describe the exact local GPU/software stack and must report GPU name, PyTorch, timm, warmup and iterations.
- MODEL_FORWARD_COST.csv is GPU forward only. It excludes image decoding, resize, CLAHE cache reads, host-to-device transfer, and DataLoader workers.
- Multi-View uses B x 5 images through one shared SwinV2 backbone and equal mean.
- Worst-case cost runs Stage 1 and Stage 2 for every image.
- Real-cascade cost = C(Stage1) + Stage1 pass rate x C(Stage2).
- If all three seed checkpoints are run online, checkpoint-ensemble inference cost is approximately 3x the listed one-checkpoint stage cost. Keep this distinction explicit.
