1. Copy the JSON, PY, and BAT files to the EyePACS project root.
2. Activate the same conda environment used for Legacy-3 training.
3. Run RUN_MODERN5_TECHNICAL_AUDIT_V1.bat.
4. This first audit uses pretrained=False and does not inspect model performance.
5. It tests 384x384 AMP forward/backward/optimizer steps at batch 4, then 2, then 1.
6. VMamba is intentionally deferred to a separate official-repository audit.
7. Upload MODERN5_TECHNICAL_AUDIT.json and MODERN5_TECHNICAL_AUDIT_SUMMARY.csv.
8. Do not start full training until exact model IDs and selected batches are locked.
