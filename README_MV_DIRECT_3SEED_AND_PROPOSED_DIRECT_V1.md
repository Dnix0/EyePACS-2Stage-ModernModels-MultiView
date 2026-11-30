# SwinV2 MV Direct 3-seed + Proposed Direct (외부 테이블 Direct 칸 채우기)

## 목적
외부 테이블에서 Direct가 N/A인 칸(SwinV2 MV, Proposed SV+MV)을 기존 계보와 같은 규칙으로 채웁니다.
New-2 Direct는 기존 예측 파일로 이미 계산해 두었습니다.

## 고정 규칙 (사전 지정, 탐색 없음)
- SwinV2 MV Direct: seed 42, 1234, 2025 확률의 단순 평균(mean3)
  - seed 42는 기존 `outputs_swinv2_mv_equalmean_direct_s42_v2opt_b4w4a4_batched`를 그대로 사용합니다(F1 0.7961, thr 0.4957).
  - seed 1234와 2025는 s42와 같은 레시피로 새로 학습합니다. batch 4, accum 4, workers 4, batched, BF16, D드라이브 CLAHE cache를 씁니다.
- Proposed Direct: 0.5 × MaxViT SV Direct mean3 + 0.5 × SwinV2 MV Direct mean3. 가중치는 잠근 Proposed Two-Stage와 같습니다.
- 임계값: Validation에서 exact unique F1 → recall → 낮은 threshold 순으로 고릅니다. 기존 runner와 같은 규칙입니다.
- Internal test, holdout, 외부 라벨은 임계값 선택에 쓰지 않습니다.

## 실행 순서 (프로젝트 루트에서)
1. `RUN_MV_DIRECT_S1234.bat`: seed 1234 학습입니다. 출력 폴더는 `outputs_swinv2_mv_equalmean_direct_s1234_v1_b4w4a4_batched`이고, `last.pth`가 있으면 중단된 지점부터 이어서 학습합니다.
2. `RUN_MV_DIRECT_S2025.bat`: seed 2025 학습입니다.
   - 처음 돌릴 때는 `RUN_MV_DIRECT_S1234.bat --smoke-test`로 먼저 확인하면 좋습니다. smoke 출력은 `_smoke` 폴더로 따로 저장돼서 본 학습과 섞이지 않습니다.
3. `RUN_LOCK_MV_DIRECT_PROPOSED_DIRECT_VALIDATION_V1.bat`: 3-seed 정렬을 검사한 뒤 MV Direct와 Proposed Direct 임계값을 잠급니다.
   - 출력 폴더: `locked_swinv2_mv_direct_3seed_and_proposed_direct_validation_v1/`
   - MaxViT SV Direct Validation F1 0.83340이 재현되지 않으면 멈춥니다.
4. `RUN_EVALUATE_MV_DIRECT_PROPOSED_DIRECT_EXTERNAL_V1.bat`: Messidor-2, IDRiD, APTOS 순서로 외부 추론을 하고 지표를 계산합니다.
   - 데이터셋별 출력 폴더: `evaluation_external_{messidor2,idrid,aptos}_mv_direct_proposed_direct_locked_v1/`
   - 통합 요약 파일: 루트의 `MV_DIRECT_PROPOSED_DIRECT_EXTERNAL_SUMMARY.csv`
   - 요약에 들어 있는 MaxViT SV 참조 행이 기존 테이블 값과 같은지 확인하면 계보 점검이 됩니다(Messidor-2 0.450 / 0.291 / 0.917).
   - 추론 확률은 `intermediate/mv_direct_{seed}.npz`에 캐시되므로, 다시 돌리면 이미 계산한 seed는 건너뜁니다.

## 결과 전달
다음 파일들을 보내주시면 테이블 사본(xlsx, csv)에 기입하겠습니다.
- `MV_DIRECT_PROPOSED_DIRECT_EXTERNAL_SUMMARY.csv`
- `locked_.../MV_DIRECT_AND_PROPOSED_DIRECT_VALIDATION_METRICS.csv`
- `locked_.../MV_DIRECT_AND_PROPOSED_DIRECT_VALIDATION_LOCK.json`
