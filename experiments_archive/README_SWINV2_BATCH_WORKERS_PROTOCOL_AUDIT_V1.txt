SwinV2 Base batch/workers protocol audit

Model: swinv2_base_window12to16_192to256.ms_in22k_ft_in1k
Input: 256x256
GPU batch candidates: 8, 16, 24, 32
Worker candidates: 0, 2, 4, 8

GPU tests use synthetic tensors. Worker tests use EyePACS train split cached images only. Validation, Internal, and External are not accessed.

Run:
conda activate retfound_audit
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
RUN_SWINV2_BATCH_WORKERS_PROTOCOL_AUDIT_V1.bat

Output:
analysis_swinv2_batch_workers_protocol_v1\SWINV2_BATCH_WORKERS_PROTOCOL_AUDIT.json
