# EyePACS 2-Stage Modern Models and Multi-View

This repository is the clean workspace for the redesigned EyePACS study.
It is intentionally separated from:

- `EffB0+DenseNet121+MobileNetV2`: early weighted-ensemble experiments
- `Diabetic_Retinopathy_Ensemble_PatientDefB`: balanced ensemble and pre-redesign feedback experiments

## Primary endpoint

- Non-referable: Grade 0-1
- Referable: Grade 2-4

## Tasks

- Direct: Grade 0-1 vs Grade 2-4
- Stage 1: Grade 0 vs Grade 1-4
- Stage 2: Grade 1 vs Grade 2-4

## Repository rule

Only code that is audited for the redesigned protocol belongs in active `src/` and `scripts/`.
Old files are copied to `legacy_reference/` for traceability and must not be imported by active code.

## Protected split policy

- Model development and threshold selection: `train`, `val` only
- `internal_test` and `external_holdout`: locked until professor approval
- Active training code must not automatically evaluate protected splits after training

## Source of truth

`data/manifests/manifest_patient_splits_cached384_exact_png_2stage_v1.csv`
