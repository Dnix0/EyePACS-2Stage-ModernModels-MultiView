# External Validation of a Validation-Locked Independent Two-Stage and Single-Image-Derived Multi-View Ensemble for Referable Diabetic Retinopathy

**Authors:** Hee-Won Yang, Eunji Lee, Ju-Hyuck Han*  
**Affiliation:** Department of Medical IT Engineering, Konyang University, Daejeon 35365, Republic of Korea  
**Corresponding Author:** Ju-Hyuck Han (`juhyuckhan@konyang.ac.kr` | ORCID: `0000-0002-6987-2793`)  
**Co-Author ORCIDs:** Hee-Won Yang (`0009-0009-8363-8061`), Eunji Lee (`0009-0006-9027-636X`)

---

## 1. Overview

This repository provides the complete training, validation-locking, external evaluation, and post-hoc auditing codebase, together with de-identified patient-split manifests, timestamped validation-lock JSON records (with full 64-character SHA-256 digests), locked per-cohort prediction CSVs, and empirical latency benchmarks for our study on zero-adaptation referable diabetic retinopathy (**referable DR: Grades 0-1 vs. Grades 2-4**) screening.

![Study Design and Zero-Adaptation Validation-Lock Protocol](figures/Fig1_Study_Design_Validation_Lock.png)

### Core Study Design & Protocol
- **Patient-Disjoint 6:2:1:1 Source Partition (`EyePACS`):** 35,126 fundus photographs from 17,563 patients partitioned without patient overlap into Training (`21,072` images; `10,536` patients), Validation (`7,026` images; `3,513` patients), Protected Internal Test (`3,514` images; `1,757` patients), and Independent Holdout (`3,514` images; `1,757` patients).
- **Strict Zero-Adaptation Validation Lock:** All checkpoints, 3-seed probability aggregation (`seeds: 42, 1234, 2025`), equal-weight (`0.50:0.50`) stage-wise fusion formulas, and operating thresholds were frozen exclusively on the exploratory EyePACS validation split (`N = 7,026`) prior to protected internal and external cohort evaluations (`Messidor-2`, `IDRiD` official test set, and `APTOS 2019`).
- **Heterogeneous Independent Two-Stage Architecture (`Proposed`):**
  - **Branch 1 (`MaxViT SV`):** Single-view `MaxViT-Base` (`maxvit_base_tf_384.in21k_ft_in1k`, `384×384` Ben Graham + LAB-L CLAHE).
  - **Branch 2 (`SwinV2 MV`):** Weight-shared single-image-derived five-pseudo-view `SwinV2-Base` (`swinv2_base_window12to16_192to256.ms_in22k_ft_in1k`, `5×256×256`: 1 global view + 4 corner `0.65` crops after native-resolution LAB-L CLAHE, equal-weight embedding average).
  - **Stage 1 (Any-DR):** `Grade 0` vs. `Grades 1-4` (`tau_1 = 0.4220639542`).
  - **Stage 2 (Conditional Severity Split on Grade 1+):** `Grade 1` vs. `Grades 2-4` (`tau_2 = 0.4869550144`).
  - **Decision Rules:** Primary safety-oriented **Hard Cascade** (`p_1,ens >= tau_1` and `p_2,ens >= tau_2`, supporting Stage 1 early exit) and secondary continuous **Soft Product** (`p_1,ens * p_2,ens`, `tau_soft = 0.4382280641`), alongside matched `2×2` single-stage Direct baselines (`tau_direct = 0.3404223360`).

![Single-Image-Derived Five-View Generation and Ensemble Architecture](figures/Fig2_Pseudo_MultiView_TwoStage_Architecture.png)

---

## 2. Key Empirical Results & Clinical Error Trade-Offs

### 2.1 Protected Same-Source Confirmatory Splits (`EyePACS`, `N = 3,514` / `1,757` Patients Each)

| Split | Rule | Configuration | Image F1 | Image Recall | Image Spec | Patient F1 | Patient Recall | Patient FN | Paired Exact McNemar p |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Internal Test** | Hard | New-2 (SV+SV) | 0.7943 | 0.8265 | 0.9390 | 0.7856 | 0.8539 | 58 | - |
| **Internal Test** | Hard | **Proposed (SV+MV)** | **0.8169** | **0.8368** | **0.9492** | **0.8038** | **0.8564** | **57** | 0.0448 (patient) / 0.0017 (image) |
| **Independent Holdout** | Hard | New-2 (SV+SV) | 0.8069 | 0.8360 | 0.9418 | 0.7953 | 0.8615 | 55 | - |
| **Independent Holdout** | Hard | **Proposed (SV+MV)** | **0.8314** | **0.8446** | **0.9539** | **0.8260** | **0.8791** | **48** | **0.0022 (patient)** / 0.00046 (image) |

*Note:* On same-source splits where baseline recall was already high, patient-level F1 improvement was driven primarily by non-referable false-positive reduction (`121 -> 99` patients on Holdout; positive-only sensitivity difference `p = 0.2100`).

### 2.2 Zero-Adaptation External Validation (`F1 / Recall / AUROC`)

*Note on task denominators:* `Direct`, `Hard Cascade`, and `Soft Product` evaluate binary referable DR (`Grade 2+`) on full `N`. `Stage 1` evaluates Any-DR (`Grade 1+`) on full `N`. `Stage 2 Oracle` evaluates `Grade 2+` strictly within the true `Grade 1+` subset. Full 4-decimal operating metrics are archived in `results/tables/EyePACS_External_Model_Table_FINAL_MASTER_20261202.csv`.

| Cohort | Model Lineage | Direct (`G2+`) | Stage 1 (`G1+`) | Stage 2 Oracle (`G1+` subset) | Hard Cascade (`G2+`) | Soft Product (`G2+`) |
|---|---|---|---|---|---|---|
| **Messidor-2** (`N=1,744`; `874` pts) | MaxViT SV | 0.450 / 0.291 / 0.917 | 0.560 / 0.389 / 0.847 | 0.820 / 0.884 / 0.858 | 0.749 / 0.604 / N/A | 0.664 / 0.499 / 0.955 |
| **Messidor-2** (`N=1,744`; `874` pts) | SwinV2 SV | 0.629 / 0.462 / 0.895 | 0.472 / 0.311 / 0.825 | 0.841 / 0.849 / 0.877 | 0.644 / 0.484 / N/A | 0.597 / 0.431 / 0.921 |
| **Messidor-2** (`N=1,744`; `874` pts) | New-2 SV Ensemble | 0.526 / 0.359 / 0.922 | 0.560 / 0.391 / 0.855 | 0.842 / 0.899 / 0.884 | 0.744 / 0.604 / N/A | 0.615 / 0.446 / 0.953 |
| **Messidor-2** (`N=1,744`; `874` pts) | SwinV2 MV | 0.860 / 0.882 / 0.971 | 0.812 / 0.791 / 0.900 | 0.803 / 0.974 / 0.887 | 0.785 / 0.950 / N/A | 0.844 / 0.910 / 0.972 |
| **Messidor-2** (`N=1,744`; `874` pts) | **Proposed SV+MV** | **0.855 / 0.777 / 0.971** | **0.783 / 0.664 / 0.897** | **0.821 / 0.963 / 0.891** | **0.874 / 0.899 / N/A** | **0.850 / 0.759 / 0.975** |
| **IDRiD Test** (`N=103`) | New-2 SV Ensemble | 0.804 / 0.672 / 0.902 | 0.860 / 0.754 / 0.935 | 0.913 / 0.906 / 0.859 | 0.870 / 0.781 / N/A | 0.836 / 0.719 / 0.922 |
| **IDRiD Test** (`N=103`) | **Proposed SV+MV** | **0.887 / 0.922 / 0.946** | **0.913 / 0.913 / 0.942** | **0.961 / 0.969 / 0.928** | **0.902 / 0.938 / N/A** | **0.905 / 0.891 / 0.944** |
| **APTOS 2019** (`N=3,662`) | New-2 SV Ensemble | 0.875 / 0.865 / 0.963 | 0.961 / 0.929 / 0.997 | 0.894 / 1.000 / 0.753 | 0.890 / 0.962 / N/A | 0.887 / 0.920 / 0.962 |
| **APTOS 2019** (`N=3,662`) | **Proposed SV+MV** | **0.891 / 0.997 / 0.964** | **0.990 / 0.992 / 0.999** | **0.892 / 1.000 / 0.741** | **0.889 / 0.999 / N/A** | **0.895 / 0.995 / 0.954** |

- **Messidor-2 (Primary Bilateral Patient-Level Evidence, `874` patients; `268` positive):** `Proposed Hard` improved patient F1 from `0.7903` to `0.8761` (`p = 0.0148`) and reduced missed referable patients from `89` to `24` (post-hoc positive-subset paired `DeltaRecall +0.2425`, `95% CI 0.1903-0.2948`), traded against increased false referrals per 100 patients (`0.69 -> 5.15`).
- **IDRiD Official Test (`N = 103`, image-level only):** Higher recall (`0.7812 -> 0.9375`) and F1 (`0.8696 -> 0.9023`), but overall paired McNemar difference was inconclusive in this small sample (`p = 0.8145`).
- **APTOS 2019 (`N = 3,662`, image-level only):** Near-ceiling referable sensitivity (`0.9987`; missed severe Grades 3-4 reduced from `22` to `1`), accompanied by upward miscalibration (`CITL -0.640`, Grade 1 median score `0.807`) concentrating false positives in Grade 1 (`353/370`; Hard F1 `0.8896 -> 0.8890`).
- **Computational Latency (`NVIDIA GeForce RTX 5070 Ti`, BF16):**
  - *Single-seed isolated GPU forward (official batch sizes):* `24.44 -> 49.80 ms/image` worst-case (`32.14 ms` on Messidor-2, `41.58 ms` on IDRiD, `37.58 ms` on APTOS with Stage 1 early-exit routing).
  - *Full 3-seed (12 resident checkpoints) single-image (`batch=1`) end-to-end latency (raw JPEG disk decode + CPU preprocessing + GPU inference):* `New-2` worst-case mean `435.73 +/- 32.32 ms` (`p50 432.91 ms`, `p95 495.08 ms`; peak VRAM `6,193.6 MiB`) vs. `Proposed` worst-case mean `568.62 +/- 58.13 ms` (`p50 565.50 ms`, `p95 674.50 ms`; `+30.5%` latency, peak VRAM `6,285.3 MiB` [`+1.5%`]); routed `Proposed Hard` averaged `417.40 ms` (Holdout), `428.08 ms` (Messidor-2), `471.39 ms` (APTOS), and `503.21 ms` (IDRiD) (`results/inference_cost/END2END_3SEED_LATENCY_RESULTS.json`).

---

## 3. Repository Structure & Cryptographic Provenance (`SHA-256`)

```text
EyePACS-2Stage-ModernModels-MultiView/
├── configs/                                  # Locked YAML & pre-registered protocol lock JSONs
├── src/eyepacs2stage/                        # Dataset, preprocessing, weight-shared 5-view model, trainer, metrics
├── scripts/                                  # Baseline training, resume-equivalence, and view-audit utilities
├── manifests/
│   ├── manifest_patient_splits_cached384_exact_png_2stage_v1.csv  # Patient-disjoint 6:2:1:1 split (SHA-256: d0371f55...)
│   ├── MESSIDOR2_EXTERNAL_MANIFEST_STEM_ALIGNED.csv
│   ├── IDRID_OFFICIAL_TEST_MANIFEST.csv
│   ├── APTOS_LOCKED_EXTERNAL_MANIFEST.csv
│   └── checkpoint_sha256_registry.json       # Cryptographic SHA-256 registry for all trained .pth checkpoints
├── locked_proposed_equal_50_50_validation_v1/                     # Primary two-stage lock JSON & aligned val predictions
├── locked_swinv2_mv_direct_3seed_and_proposed_direct_validation_v1/ # Matched 2x2 Direct lock JSON & val predictions
├── results/
│   ├── tables/                               # Final master external comparison tables (.csv, .xlsx)
│   ├── validation/                           # Validation lock JSONs & 3-seed validation CSVs (Table S1 digests)
│   ├── protected_eyepacs/                    # Internal Test & Independent Holdout locked audit summaries
│   ├── external_validation/                  # Messidor-2, IDRiD, and APTOS locked audit summaries
│   ├── locked_predictions/                   # Frozen per-cohort image/patient probability & decision CSVs
│   ├── inference_cost/                       # Single-seed GPU & full 3-seed end-to-end batch=1 latency benchmarks
│   └── posthoc_audits/                       # Positive-subset DeltaRecall, gate rejection, CITL, and DCA JSONs
├── reproducibility/                          # Post-hoc calibration/gate audit, Fig. S1 DCA plot, and 3-seed latency scripts
└── figures/                                  # Final high-resolution (600 DPI) manuscript Figures 1-4 and ESM Fig. S1
```

### Key SHA-256 Verification Digests (Code Availability & Online Resource 1, Table S1)

| Artifact | Repository Path | SHA-256 Digest |
|---|---|---|
| EyePACS 6:2:1:1 Patient-Split Manifest | `manifests/manifest_patient_splits_cached384_exact_png_2stage_v1.csv` | `d0371f553a75517033d13d672888fb778602496cba4110894932b2d3b4f40433` |
| MaxViT SV 3-Seed Validation Lock JSON | `results/validation/MAXVIT_BASE384_3SEED_MEANPROB_VALIDATION_ANALYSIS.json` | `79dd6acdfd36e8ba9550e52ff7985e436dff6eb3fde645d5dcbf48213ae077c8` |
| MaxViT SV 3-Seed Validation CSV | `results/validation/MAXVIT_BASE384_3SEED_MEANPROB_VALIDATION.csv` | `9d9676c8533a2339d7fac9f809e10ff5229834a0afe63001c703398b00bc035e` |
| SwinV2 SV 3-Seed Validation Lock JSON | `results/validation/SWINV2_BASE_3SEED_MEANPROB_VALIDATION_ANALYSIS.json` | `8474c024bbc9ff05c261314150606013da2a6a0c9efba658b748774d631551ea` |
| SwinV2 SV 3-Seed Validation CSV | `results/validation/SWINV2_BASE_3SEED_MEANPROB_VALIDATION.csv` | `7f5925d26a4fa04b7ba32723203064fc5925194c3b21925ba8a6853eb771416a` |
| New-2 SV Ensemble Lock JSON | `results/validation/ENSEMBLE2_AUDIT_AND_LOCK.json` | `e27c8b8811e7c9e4ee25e308f3892a9df5d098465f62a8aa8eefe64df9e49361` |
| New-2 Equal-Weight Validation Summary | `results/validation/NEW2_VS_PROPOSED_EQUAL_WEIGHTED_VALIDATION_SUMMARY.json` | `d109028bd0667767a9b43f0a2de642299189772967b97da765b496edba22aaf7` |
| Proposed 0.50:0.50 Two-Stage Lock JSON | `locked_proposed_equal_50_50_validation_v1/PROPOSED_EQUAL_50_50_VALIDATION_LOCK.json` | `f21acc69b98a857029ec89118b8a42e7b6bad9a3a6a254e8bfdc990051132620` |
| Proposed Aligned Validation Predictions | `locked_proposed_equal_50_50_validation_v1/PROPOSED_EQUAL_50_50_VALIDATION_ALIGNED_PREDICTIONS.csv` | `1a2ac3a00d1a0b696bc901df0160c25953ebf76cf06e272eaf4c4310be6e8907` |
| Proposed Validation Metrics CSV | `results/validation/NEW2_VS_PROPOSED_EQUAL_WEIGHTED_VALIDATION_METRICS.csv` | `b95d9c1173d80ec3171ce840c09b41796703b7c5cafe57dbf628c5ca3acb1938` |
| Matched 2x2 Direct Multi-View Lock JSON | `locked_swinv2_mv_direct_3seed_and_proposed_direct_validation_v1/MV_DIRECT_AND_PROPOSED_DIRECT_VALIDATION_LOCK.json` | `c4e0399392d41d4ad86117b589721e7dd482f73f90adeded121faf30917da7aa` |

### Data & Weight Redistribution Policy
In compliance with third-party public dataset terms (`EyePACS` on Kaggle, `Messidor-2`, `IDRiD`, and `APTOS 2019`), raw fundus photographs are not redistributed in this repository and should be obtained from their official providers. Multi-hundred-MB `.pth` checkpoint binaries are tracked via their exact SHA-256 digests in `manifests/checkpoint_sha256_registry.json`; all de-identified split manifests, locked validation JSONs, and frozen per-cohort prediction CSVs required to audit and regenerate every manuscript table and statistical test are archived directly in `manifests/` and `results/`.

---

## 4. Reproducing Training, Validation Locking, and Post-Hoc Audits

```bash
# 1) Install dependencies
pip install -r requirements.txt

# 2) Train SwinV2 Multi-View Two-Stage 3-seed branches & aggregate validation predictions
RUN_MV_TWOSTAGE_S1234_STAGE1.bat
RUN_MV_TWOSTAGE_S1234_STAGE2.bat
RUN_MV_TWOSTAGE_S2025_STAGE1.bat
RUN_MV_TWOSTAGE_S2025_STAGE2.bat
python finalize_swinv2_mv_3seed_validation.py

# 3) Lock Proposed 0.50:0.50 thresholds on EyePACS Validation & run zero-adaptation evaluations
python lock_proposed_equal_validation_v1.py
python evaluate_proposed_equal_locked_protected_v1_resume.py
python evaluate_messidor2_proposed_locked_v2_manifestfix.py
python evaluate_idrid_proposed_locked_v1.py
python evaluate_aptos_proposed_locked_v1_redownload.py

# 4) Lock & evaluate matched 2x2 Direct Multi-View baselines
RUN_MV_DIRECT_S1234.bat
RUN_MV_DIRECT_S2025.bat
RUN_LOCK_MV_DIRECT_PROPOSED_DIRECT_VALIDATION_V1.bat
RUN_EVALUATE_MV_DIRECT_PROPOSED_DIRECT_EXTERNAL_V1.bat

# 5) Run post-hoc calibration/gate-rejection/DCA audits & 3-seed end-to-end latency benchmark
python reproducibility/compute_posthoc_calibration_gate_audit.py
python reproducibility/generate_supp_fig_s1_calib_dca.py
python reproducibility/benchmark_end2end_3seed_v1.py
```

---

## 5. Funding

This work was supported by the Konyang University Research Fund in 2026.
