SwinV2 Base 3-Seed Mean-Probability Locked Internal V1

Inputs
- Three official best_f1 checkpoints from seeds 42, 1234, 2025
- Validation analysis JSON containing the locked 3-seed mean threshold
- Official patient-level manifest

Rules
- Internal threshold search: prohibited
- Internal calibration fitting: prohibited
- TTA: not used
- External holdout: not accessed
- Seed probabilities: arithmetic mean

Run
RUN_SWINV2_3SEED_LOCKED_INTERNAL_V1.bat

Outputs
evaluation_swinv2_base_3seed_meanprob_locked_internal_v1\SWINV2_BASE_3SEED_MEANPROB_INTERNAL_LOCKED.csv
evaluation_swinv2_base_3seed_meanprob_locked_internal_v1\SWINV2_BASE_3SEED_MEANPROB_INTERNAL_LOCKED_METRICS.json
