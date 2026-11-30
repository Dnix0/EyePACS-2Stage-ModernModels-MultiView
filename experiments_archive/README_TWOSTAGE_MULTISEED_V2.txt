EyePACS Independent Two-Stage Multi-Seed V2

1. Copy these files to the project root.
2. Run prerequisite audit:
   python audit_twostage_multiseed_v2.py --models maxvit swinv2 --seeds 1234 2025
3. Run eight verified jobs for MaxViT and SwinV2:
   python run_twostage_multiseed_v2.py --models maxvit swinv2 --seeds 1234 2025
4. Analyze completed predictions:
   python analyze_twostage_multiseed_v2.py --models maxvit swinv2 --seeds 1234 2025

ConvNeXt V2 is intentionally blocked until its actual seed42 runner/config is supplied. Do not guess the timm model ID, input size, normalization, batch size, or pretrained checkpoint. Add it via --model-config after auditing the original runner.

Example external model-config JSON shape:
{
  "convnextv2": {
    "model": "EXACT_TIMM_MODEL_ID_FROM_LOCKED_RUNNER",
    "size": 384,
    "batch": 8,
    "workers": 4,
    "norm": "EXACT_NORM_FROM_LOCKED_RUNNER",
    "resize": 424,
    "tag": "CONVNEXTV2_LOCKED"
  }
}

The runner stores LOCKED_CONFIG.json, checkpoint SHA-256, prediction SHA-256, optimizer state, history, early stopping state, and RNG state. Existing PASS runs are skipped; incomplete matching runs resume from last.pth.
