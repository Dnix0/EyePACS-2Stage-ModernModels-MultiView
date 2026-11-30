DeiT III Base Batch/Workers Audit V1

Purpose
- Benchmark full training steps on Train split only.
- Validation, Internal and External splits are not accessed.
- Test B16/B24/B32 with workers 2 and 4 using BF16, AdamW and 224 px input.
- Select the fastest stable setting with a reserved-memory safety margin.

This benchmark performs short optimizer updates on a newly loaded pretrained model for each candidate. It does not save checkpoints or alter the planned Seed42 experiment.

Run
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
RUN_DEIT3_BATCH_WORKERS_AUDIT_V1.bat

Output
analysis_deit3_batch_workers_v1\DEIT3_BATCH_WORKERS_AUDIT.json

Expected decision
PASS_TO_DEIT3_DIRECT_S42_BUILD
