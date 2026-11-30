# Frozen full-Validation cascade evaluator

This loads the locked Stage 1 and Stage 2 best checkpoints and runs both models on all 7,026 Validation rows. It uses the locked Stage thresholds, computes Hard Cascade, computes Soft Product and selects only the Soft Product final threshold on Validation for the final Grade 2+ endpoint. No training, Internal test or external holdout is accessed.

Run: `evaluate_swinv2_mv_equalmean_twostage_fullval_s42_v1.bat`
