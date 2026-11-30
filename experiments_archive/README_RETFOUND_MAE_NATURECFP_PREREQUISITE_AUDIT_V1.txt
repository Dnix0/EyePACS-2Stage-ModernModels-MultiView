RETFound-MAE natureCFP prerequisite audit V1

Purpose
- Clone the official rmaphoh/RETFound repository into third_party/RETFound_official.
- Record the exact Git commit and SHA-256 hashes of official files.
- Inspect the repository license text, Python/PyTorch/CUDA/GPU, BF16 support, and required packages.
- Verify Hugging Face access to YukunZhou/RETFound_mae_natureCFP without downloading the large checkpoint.
- Confirm that the official code exposes RETFound-MAE and newer model families.

Run
1. Use a separate environment if possible. The official repository currently recommends Python 3.11, PyTorch 2.5.1 and torchvision 0.20.1 with CUDA 12.1.
2. If the Hugging Face model is gated, request access and login first:
   huggingface-cli login
3. Copy these files to the project root and run the BAT.

Output
analysis_retfound_mae_naturecfp_prerequisite_audit_v1/RETFOUND_MAE_NATURECFP_PREREQUISITE_AUDIT.json

This audit does not download weights, train, evaluate Internal, or access External holdout.
