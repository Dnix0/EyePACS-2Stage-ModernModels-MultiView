MaxViT Batch / Workers Audit V1

Input prerequisite result:
analysis_maxvit_hybrid_prerequisites_v1\MAXVIT_HYBRID_PREREQUISITE_AUDIT.json

This audit uses the EyePACS Train split only. Validation, Internal, and External are not accessed.
Candidates: B2/B4/B6/B8 with W2/W4.
Each candidate performs 3 warm-up and 10 measured full BF16 training steps with AdamW.
Selection: highest throughput among successful candidates with peak reserved VRAM <= 14.5 GB.

Run:
RUN_MAXVIT_BATCH_WORKERS_AUDIT_V1.bat

Output:
analysis_maxvit_batch_workers_v1\MAXVIT_BATCH_WORKERS_AUDIT.json
