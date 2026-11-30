RETFound-MAE B16 Windows-compatible DataLoader worker audit.

This V2 fixes the prior Windows spawn error by defining the Dataset and worker_init_fn at module scope. It benchmarks B16 with workers 0, 2, 4, and 8, three repeats each, using only the TRAIN split cached images.

Validation, internal_test, and external_holdout are not accessed.

Run from the project root in the retfound_audit environment:
RUN_RETFOUND_MAE_B16_WORKERS_WINDOWS_AUDIT_V2.bat

The selection rule is the smallest worker count with loader throughput at least 2x the measured B16 GPU training throughput of 94.8183 images/sec. The result is a systems candidate and still requires a full Seed42 Validation run.
