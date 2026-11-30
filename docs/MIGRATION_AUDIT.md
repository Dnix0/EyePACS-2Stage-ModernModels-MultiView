# Legacy Code Migration Audit

## Uploaded `train.py`

Reusable ideas:
- deterministic seed setup
- AMP training entrypoint
- history CSV logging
- prediction NPZ metadata fields
- last and emergency checkpoint concept

Must be redesigned before active use:
- automatically evaluates the configured test loader after training
- does not save and restore RNG state
- does not save AMP scaler state
- does not save early-stopping state
- best-model files contain only `state_dict`, while resume checkpoint has a different schema
- threshold is fixed inside training/evaluation configuration rather than selected by a locked validation-only procedure
- task labels are inferred around legacy `label_geq1` and `label_geq2` naming
- protected split guard is absent

## Uploaded `experiment_runner.py`

Reusable ideas:
- isolated experiment output names
- central experiment configuration
- AMP, early stopping, and resume options

Must not be copied into active code unchanged:
- hardcoded project path points to the old early weighted-ensemble folder
- manifest path points to the old manifest
- valid models are limited to legacy architectures and ensemble tokens
- valid label columns exclude the new Stage 1, Stage 2, and Direct column names
- default `test_split="internal_test"` conflicts with the protected split policy
- focal-loss defaults and fixed threshold 0.45 must not be inherited automatically
- ensemble weights are hardcoded from the old study

## Migration decision

Both files are preserved only under `legacy_reference/early_weighted_ensemble/`.
The redesigned runner will be written task-first, with explicit `direct`, `stage1`, and `stage2` modes and validation-only outputs.
