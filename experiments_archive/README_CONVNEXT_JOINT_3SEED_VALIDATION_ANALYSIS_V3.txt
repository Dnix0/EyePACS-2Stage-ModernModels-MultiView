ConvNeXt Joint B8W2 3-seed Validation Analysis V3

This version uses the three confirmed file paths directly and the confirmed columns y_ge1, y_ge2, p_ge1, p_ge2.
It audits manifest-row alignment, identity/labels, finite probabilities, cumulative monotonicity, and file SHA-256.
It selects Grade>=2 and Grade>=1 thresholds independently using Validation only: exact unique F1, then recall, then lower threshold.
Internal Test is not accessed.

Run RUN_CONVNEXT_JOINT_3SEED_VALIDATION_ANALYSIS_V3.bat.
Upload the two CSV files and one JSON from analysis_convnext_joint_b8w2_3seed_validation_v3.
