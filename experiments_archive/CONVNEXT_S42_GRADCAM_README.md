# ConvNeXt S42 Grad-CAM 실행 패키지

## 1. 같은 폴더에 둘 파일
- `run_convnext_s42_gradcam.py`
- `CONVNEXT_S42_GRADCAM_FIXED_CASES.csv`

체크포인트는 이동하지 않아도 됩니다. 실행 명령에서 기존 경로를 지정합니다.

## 2. 필요한 패키지
```bash
pip install torch torchvision timm pandas pillow matplotlib
```

## 3. 실행 예시 (Windows PowerShell)
```powershell
python run_convnext_s42_gradcam.py `
  --image-root "D:\diabetic-retinopathy-detection\preprocessed_384_exact_png" `
  --direct-ckpt "D:\프로젝트경로\outputs_convnext_direct_s42_recovery_full_v1est_f1.pth" `
  --stage1-ckpt "D:\프로젝트경로\outputs_convnext_stage1_s42_recovery_full_v1est_f1.pth" `
  --stage2-ckpt "D:\프로젝트경로\outputs_convnext_stage2_s42_recovery_full_v1est_f1.pth" `
  --output "D:\프로젝트경로\gradcam_convnext_s42"
```

## 4. 결과
- 18개 사례의 `원본 | Direct | Stage1 | Stage2` 비교 PNG
- `gradcam_manifest.csv`: 재계산 확률과 기존 CSV 확률 비교
- `audit.json`: 체크포인트 SHA256, epoch, 실행 device

## 5. 필수 확인
재계산 확률이 기존 CSV 확률과 크게 다르면 결과를 해석하지 말고 중단합니다. 체크포인트 또는 전처리 불일치 가능성이 있습니다.

## 6. 업로드
완료 후 `gradcam_convnext_s42` 폴더를 ZIP으로 압축하여 올리면 됩니다. 이미지가 많아 업로드 제한이 있으면 `gradcam_manifest.csv`, `audit.json`, 비교 PNG를 3개씩 나누어 올려도 됩니다.
