RETFound-MAE natureCFP system audit for physical batch and DataLoader workers.

Run in retfound_audit from the EyePACS project root:
RUN_RETFOUND_MAE_BATCH_WORKERS_PROTOCOL_AUDIT_V1.bat

It uses synthetic tensors for GPU training-step measurements and real TRAIN cached images only for loader throughput. Validation, internal_test, and external_holdout are not accessed. Candidate batches: 4,8,12,16. Workers: 0,2,4,8. The final recommendation is a systems candidate only and must still pass a full Seed42 Validation run.
