Purpose
- Determine whether batch=4 and workers=4 are justified or merely inherited defaults.
- Separate physical batch feasibility/GPU throughput from DataLoader worker throughput.

Candidates
- Physical batch: 4, 8, 12, 16
- DataLoader workers: 0, 2, 4, 8

Rules
- Same ConvNeXt V2-Base joint cumulative ordinal structure and BF16.
- No LR scaling during the audit.
- Batch benchmark uses real forward/backward/optimizer steps at 384x384.
- Worker benchmark uses the real EyePACS cached PNG dataset and augmentation pipeline.
- The audit recommends a systems candidate only. The recommended batch/worker pair must complete one full Seed42 run before final adoption.

Run
  conda activate fundus_gpu
  cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
  RUN_CONVNEXT_JOINT_BATCH_WORKERS_AUDIT_V1.bat

Upload
- analysis_convnext_joint_batch_workers_v1\batch_workers_audit.json
- analysis_convnext_joint_batch_workers_v1\batch_benchmark.csv
- analysis_convnext_joint_batch_workers_v1\worker_benchmark.csv
