1. Copy JSON, PY, and BAT to the EyePACS project root.
2. Activate fundus_gpu and run RUN_VISIONLSTM2_TINY_AUDIT_V1.bat.
3. The script downloads the official NX-AI repository snapshot and official ViL2-Tiny ImageNet-1K checkpoint.
4. It creates a 384x384 binary model, excludes only the original 1000-class head, and interpolates only positional embeddings if required.
5. It audits AMP forward/backward at batch 4, 2, then 1 and checks checkpoint save/load equality.
6. Upload visionlstm2_tiny_audit_v1/VISIONLSTM2_TINY_AUDIT.json.
7. PASS means ViL2-Tiny becomes the fifth Modern-5 candidate. FAIL means no further substitute search and return to VMamba WSL2/Linux audit.
