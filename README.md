# Direct vs. Independent Two-Stage Referable Diabetic Retinopathy Screening with Single-View MaxViT and Multi-View SwinV2 Ensembles

[한국어 문서](#한국어-문서) | [English Documentation](#english-documentation)

---

## 한국어 문서

> **연구 상태 안내 (2026-12-02 기준 — 전 실험 100% 완료 및 동결):**  
> - **모든 비교군(`MaxViT SV`, `SwinV2 SV`, `New-2 SV Ensemble`, `SwinV2 MV`, `Proposed SV+MV`)** 의 **Direct · Stage 1 · Stage 2 · Hard Cascade · Soft Product** 전체 3-Seed(`42, 1234, 2025`) 학습, EyePACS Validation 임계값 잠금(Lock), EyePACS 보호 분할(`Internal Test N=3,514`, `Independent Holdout N=3,514`), 3대 외부 검증(`Messidor-2`, `IDRiD`, `APTOS 2019`), 추론 비용 벤치마크가 **100% 완료 및 동결**되었습니다.  
> - 전체 15행×5열 최종 마스터 비교표는 `results/tables/EyePACS_External_Model_Table_FINAL_MASTER_20261202.csv` (`.xlsx`)에서 확인할 수 있습니다.

### 1. 연구 개요

본 저장소는 의뢰 필요 당뇨망막병증(**Referable DR: Grade 0–1 vs. Grade 2–4**) 선별에서 **단일 이진분류(Direct)** 와 **독립 2단계 분해(Independent Two-Stage Cascade)** 의 도메인 내·외부 일반화 특성을 규명하고, 외부 도메인 시프트에서의 민감도 붕괴를 복구하기 위해 **단일 뷰(Single-View) MaxViT-Base-384**와 **5-뷰(Multi-View) SwinV2-Base-256**의 동등 가중 결합(**Proposed Equal `0.50:0.50`**)을 제안하는 연구 코드 및 확정 결과 패키지입니다.

![Overall Framework](figures/LabCorp_Simplified_Overall_Framework.png)

### 2. 핵심 파이프라인 및 모델 구성

- **전처리 동결:** Ben Graham 로컬 대비 정규화 + LAB L-채널 CLAHE (`clipLimit=2.0, tileGridSize=8×8`)
- **3-Seed 반복 검증:** 모든 백본 및 단계별(`Direct`, `Stage 1`, `Stage 2`) 모델을 `seed ∈ {42, 1234, 2025}`로 학습 후 확률 평균(`mean3`) 적용
- **임계값 잠금(Strict Validation Lock):** 모든 결정 임계값(`t_direct`, `t_stage1`, `t_stage2`, `t_soft`)은 오직 **EyePACS Validation(`N=7,026`)** 에서만 결정·잠금하며, Internal Test, Independent Holdout, 외부 데이터셋 라벨은 일절 임계값·가중치 선택에 사용하지 않음
- **독립 Two-Stage 분해:**
  - **Stage 1 (Any-DR Screening):** `Grade 0` vs. `Grade 1–4`
  - **Stage 2 (Mild vs. Referable Refinement):** `Grade 1` vs. `Grade 2–4`
  - **Hard Cascade (Primary Safety Path):** $\mathbb{I}(p_1 \ge t_1) \land \mathbb{I}(p_2 \ge t_2)$
  - **Soft Product (Secondary Continuous Path):** $p_{\text{soft}} = p_1 \times p_2$
- **Proposed Ensemble (`0.50 : 0.50`):**
  - **Model 1 (`MaxViT SV`):** `maxvit_base_tf_384.in21k_ft_in1k` (`384×384`, 1-view, 118.9M params)
  - **Model 2 (`SwinV2 MV`):** `swinv2_base_window12to16_192to256.ms_in22k_ft_in1k` (`256×256` × 5 views [전역 1 + 65% 코너 크롭 4] equal-mean aggregation, 86.9M params)
  - **결합 규칙:** $p_s^{\text{ens}} = 0.50\,p_s^{\text{MaxViT-SV}} + 0.50\,p_s^{\text{SwinV2-MV}} \quad (s \in \{\text{direct}, 1, 2\})$
  - **잠금 임계값:** Two-Stage `t_stage1 = 0.422064`, `t_stage2 = 0.486955`, `t_soft = 0.438228` | Direct `t_mv_direct = 0.337924`, `t_proposed_direct = 0.340422`

### 3. 확정 주요 실험 결과

#### 3.1 EyePACS 내부 분할 평가 (Validation & 보호 분할)

| 평가 분할 | 모델 / 경로 | F1 | Recall (Sens.) | Specificity | AUROC | Patient Recall |
|---|---|---:|---:|---:|---:|---:|
| **Validation (`N=7,026`)** | SwinV2 MV Direct (`mean3`) | 0.8165 | 0.7735 | 0.9709 | 0.9494 | 0.7970 |
| **Validation (`N=7,026`)** | Proposed SV+MV Direct | 0.8400 | 0.8206 | 0.9681 | 0.9572 | 0.8323 |
| **Validation (`N=7,026`)** | Proposed SV+MV Hard Cascade | 0.8183 | 0.8360 | 0.9502 | — | 0.8474 |
| **Validation (`N=7,026`)** | Proposed SV+MV Soft Product | 0.8281 | 0.8022 | 0.9675 | 0.9567 | 0.8184 |
| **Internal Test (`N=3,514`, 동결)** | Proposed SV+MV Hard Cascade | 0.8169 | 0.8368 | 0.9492 | — | 0.8564 |
| **Internal Test (`N=3,514`, 동결)** | Proposed SV+MV Soft Product | 0.8218 | 0.8000 | 0.9647 | 0.9594 | 0.8413 |
| **External Holdout (`N=3,514`, 동결)** | Proposed SV+MV Hard Cascade | 0.8314 | 0.8446 | 0.9539 | — | 0.8791 |
| **External Holdout (`N=3,514`, 동결)** | Proposed SV+MV Soft Product | 0.8383 | 0.8058 | 0.9713 | 0.9623 | 0.8312 |

#### 3.2 3대 외부 검증 데이터셋 최종 마스터 비교표 (`F1 / Recall / AUROC`)

| 데이터셋 | 모델 | Direct | Stage 1 | Stage 2 (Oracle G1+) | Hard Cascade | Soft Product |
|---|---|---|---|---|---|---|
| **Messidor-2** (`N=1,744`) | MaxViT SV | 0.450 / 0.291 / 0.917 | 0.560 / 0.389 / 0.847 | 0.820 / 0.884 / 0.858 | 0.749 / 0.604 / N/A | 0.664 / 0.499 / 0.955 |
| **Messidor-2** (`N=1,744`) | SwinV2 SV | 0.629 / 0.462 / 0.895 | 0.472 / 0.311 / 0.825 | 0.841 / 0.849 / 0.877 | 0.644 / 0.484 / N/A | 0.597 / 0.431 / 0.921 |
| **Messidor-2** (`N=1,744`) | New-2 SV Ensemble | 0.526 / 0.359 / 0.922 | 0.560 / 0.391 / 0.855 | 0.842 / 0.899 / 0.884 | 0.744 / 0.604 / N/A | 0.615 / 0.446 / 0.953 |
| **Messidor-2** (`N=1,744`) | SwinV2 MV | 0.860 / 0.882 / 0.971 | 0.812 / 0.791 / 0.900 | 0.803 / 0.974 / 0.887 | 0.785 / 0.950 / N/A | 0.844 / 0.910 / 0.972 |
| **Messidor-2** (`N=1,744`) | **Proposed SV+MV** | **0.855 / 0.777 / 0.971** | **0.783 / 0.664 / 0.897** | **0.821 / 0.963 / 0.891** | **0.874 / 0.899 / N/A** | **0.850 / 0.759 / 0.975** |
| **IDRiD** (`N=103`) | MaxViT SV | 0.694 / 0.531 / 0.913 | 0.840 / 0.725 / 0.933 | 0.911 / 0.875 / 0.878 | 0.847 / 0.734 / N/A | 0.815 / 0.688 / 0.935 |
| **IDRiD** (`N=103`) | SwinV2 SV | 0.847 / 0.734 / 0.883 | 0.800 / 0.667 / 0.906 | 0.905 / 0.891 / 0.844 | 0.836 / 0.719 / N/A | 0.804 / 0.672 / 0.902 |
| **IDRiD** (`N=103`) | New-2 SV Ensemble | 0.804 / 0.672 / 0.902 | 0.860 / 0.754 / 0.935 | 0.913 / 0.906 / 0.859 | 0.870 / 0.781 / N/A | 0.836 / 0.719 / 0.922 |
| **IDRiD** (`N=103`) | SwinV2 MV | 0.863 / 0.938 / 0.943 | 0.867 / 0.942 / 0.940 | 0.962 / 0.984 / 0.931 | 0.841 / 0.953 / N/A | 0.863 / 0.938 / 0.940 |
| **IDRiD** (`N=103`) | **Proposed SV+MV** | **0.887 / 0.922 / 0.946** | **0.913 / 0.913 / 0.942** | **0.961 / 0.969 / 0.928** | **0.902 / 0.938 / N/A** | **0.905 / 0.891 / 0.944** |
| **APTOS 2019** (`N=3,662`) | MaxViT SV | 0.838 / 0.780 / 0.961 | 0.944 / 0.897 / 0.997 | 0.892 / 0.997 / 0.731 | 0.881 / 0.933 / N/A | 0.867 / 0.896 / 0.953 |
| **APTOS 2019** (`N=3,662`) | SwinV2 SV | 0.870 / 0.882 / 0.956 | 0.936 / 0.883 / 0.993 | 0.897 / 0.998 / 0.777 | 0.891 / 0.939 / N/A | 0.884 / 0.905 / 0.964 |
| **APTOS 2019** (`N=3,662`) | New-2 SV Ensemble | 0.875 / 0.865 / 0.963 | 0.961 / 0.929 / 0.997 | 0.894 / 1.000 / 0.753 | 0.890 / 0.962 / N/A | 0.887 / 0.920 / 0.962 |
| **APTOS 2019** (`N=3,662`) | SwinV2 MV | 0.885 / 0.999 / 0.968 | 0.979 / 0.996 / 0.999 | 0.891 / 1.000 / 0.842 | 0.876 / 1.000 / N/A | 0.886 / 0.998 / 0.972 |
| **APTOS 2019** (`N=3,662`) | **Proposed SV+MV** | **0.891 / 0.997 / 0.964** | **0.990 / 0.992 / 0.999** | **0.892 / 1.000 / 0.741** | **0.889 / 0.999 / N/A** | **0.895 / 0.995 / 0.954** |

- **다중 뷰(5-View) + 2단계 분해의 상보적 기여 규명:** `Messidor-2`에서 5-View 표현(`Proposed Direct`: F1 `0.8554`, Recall `0.7768`)만으로도 단일 뷰 Direct 붕괴(`New-2 SV Direct`: F1 `0.5265`, Recall `0.3589`)를 크게 완화하며, 여기에 독립 2단계 분해를 결합한 **`Proposed Hard Cascade`는 F1 `0.8745`, Recall `0.8993` (`FN 102 → 46`, 환자 단위 Recall `0.7761 → 0.9104`)** 으로 최고 균형 F1과 민감도를 동시에 달성합니다.
- **추론 비용 절감 (Real-Cascade Gating):** Stage 1 음성 조기 종료를 통해 `Proposed`의 실제 평균 추론 시간은 최악 조건(`49.80 ms/img`) 대비 Messidor-2에서 **`32.14 ms/img` (`35.5%` 절감)**, APTOS에서 **`37.58 ms/img` (`24.5%` 절감)** 를 달성했습니다.

### 4. 저장소 구조

```text
EyePACS-2Stage-ModernModels-MultiView/
├── configs/
│   ├── protocol_locked_v1.yaml          # 환자 단위 분할 및 보호 평가 공식 설정
│   └── protocol_locks/                  # 모델별 사전 등록 프로토콜 잠금 JSON 모음
├── src/eyepacs2stage/                   # 핵심 데이터셋·전처리·모델·트레이너·지표 모듈
├── scripts/                             # 기본 학습·재개 동치성·뷰 감사 스크립트
├── results/
│   ├── tables/                          # 최종 외부 검증 마스터 비교표 (.csv, .xlsx)
│   ├── validation/                      # 3-Seed Validation 지표 및 잠금 JSON (Two-Stage & Direct)
│   ├── protected_eyepacs/               # Internal Test (3,514) & External Holdout (3,514) 결과
│   ├── external_validation/             # Messidor-2, IDRiD, APTOS 2019 전체 평가 및 Paired Audit
│   └── inference_cost/                  # 백본별 FLOPs·VRAM·실제 Cascade 지연시간 벤치마크
├── figures/                             # 논문용 전체 프레임워크 및 모델 아키텍처 다이어그램
├── manifests/
│   └── checkpoint_sha256_registry.json  # 전 체크포인트 SHA-256 암호학적 해시 레지스트리
├── locked_proposed_equal_50_50_validation_v1/                 # Two-Stage 공식 임계값 잠금
├── locked_swinv2_mv_direct_3seed_and_proposed_direct_validation_v1/ # Direct 5-View 공식 임계값 잠금
├── experiments_archive/                 # 탐색·비교군(ConvNeXt, DeiT3, RETFound, MambaOut 등) 보관소
└── [루트 실행 스크립트 (.py / .bat)]    # 학습, 임계값 잠금, 외부평가, 추론비용 실행기
```

### 5. 재현 실행 순서 요약

```bash
# 1) 환경 설치
pip install -r requirements.txt

# 2) SwinV2 Multi-View Two-Stage 3-Seed 학습 및 Validation 통합
RUN_MV_TWOSTAGE_S1234_STAGE1.bat
RUN_MV_TWOSTAGE_S1234_STAGE2.bat
RUN_MV_TWOSTAGE_S2025_STAGE1.bat
RUN_MV_TWOSTAGE_S2025_STAGE2.bat
python finalize_swinv2_mv_3seed_validation.py

# 3) Proposed Equal (0.50:0.50) Two-Stage Validation 잠금 및 보호/외부 평가
python lock_proposed_equal_validation_v1.py
python evaluate_proposed_equal_locked_protected_v1_resume.py
python evaluate_messidor2_proposed_locked_v2_manifestfix.py
python evaluate_idrid_proposed_locked_v1.py
python evaluate_aptos_proposed_locked_v1_redownload.py

# 4) SwinV2 MV Direct 3-Seed 학습, Validation 잠금 및 외부평가
RUN_MV_DIRECT_S1234.bat
RUN_MV_DIRECT_S2025.bat
RUN_LOCK_MV_DIRECT_PROPOSED_DIRECT_VALIDATION_V1.bat
RUN_EVALUATE_MV_DIRECT_PROPOSED_DIRECT_EXTERNAL_V1.bat
```

---

## English Documentation

### Overview

This repository contains the complete codebase, locked protocol configurations, manuscript architecture figures, and finalized evaluation summaries (100% completed as of December 2, 2026) for our study on **Referable Diabetic Retinopathy (Grade 0–1 vs. Grade 2–4)** screening across internal and external fundus cohorts.

- **In-distribution anchor (`MaxViT-Base-384 Single-View Direct`):** Achieves strong balanced performance on EyePACS Internal Test (`F1 = 0.8346`, `AUROC = 0.9568`) and Independent Holdout (`F1 = 0.8333`, `AUROC = 0.9607`), but suffers severe sensitivity collapse under external domain shift (`Messidor-2 Recall = 0.2910`).
- **Multi-View Direct vs. Proposed Multi-View Two-Stage Ensemble (`0.50 MaxViT SV + 0.50 SwinV2 MV`):** While 5-view aggregation substantially mitigates Direct domain shift (`Proposed Direct` on `Messidor-2`: `F1 = 0.8554`, `Recall = 0.7768`, `AUROC = 0.9707`), decomposing screening into Stage 1 (`Grade 0 vs. 1–4`) and Stage 2 (`Grade 1 vs. 2–4`) under **Proposed Hard Cascade** achieves the best overall external screening balance on `Messidor-2` (**`F1 = 0.8745`**, **`Recall = 0.8993`**, `FN 102 -> 46` vs. `Proposed Direct`, patient-level recall **`0.9104`**) while cutting worst-case two-stage latency by **`35.5%`** via Stage 1 early exit (`32.14 ms/img`).
- **Data & Checkpoint Policy:** Raw fundus images, per-patient prediction dumps, and multi-hundred-MB `.pth` weights are excluded from Git tracking; exact cryptographic `SHA-256` digests for all locked checkpoints are preserved in `manifests/checkpoint_sha256_registry.json`.
