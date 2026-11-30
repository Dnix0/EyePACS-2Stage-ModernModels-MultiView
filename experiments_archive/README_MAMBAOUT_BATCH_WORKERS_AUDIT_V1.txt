MambaOut Batch/Workers Audit V1

Place all files in the EyePACS_2Stage_ModernModels_MultiView project root.
Run only when no other GPU training process is active.

Run:
RUN_MAMBAOUT_BATCH_WORKERS_AUDIT_V1.bat

Candidates:
B8W2, B8W4, B12W2, B12W4, B16W2, B16W4, B20W2, B20W4

The audit uses Train images only. Validation, Internal, and External are not accessed.
Each candidate runs in an independent subprocess with pretrained MambaOut Base Plus 384, BF16, BCE backward, and AdamW update.
Selection: highest measured throughput among finite candidates with peak reserved VRAM <= 14.5 GB.

Output:
analysis_mambaout_batch_workers_v1\MAMBAOUT_BATCH_WORKERS_AUDIT.json
