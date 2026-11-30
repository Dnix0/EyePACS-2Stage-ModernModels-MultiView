ConvNeXt Joint Ordinal B8W2 3-seed Validation 분석

1. 세 seed 출력 폴더가 프로젝트 아래에 있어야 합니다.
2. analyze_convnext_joint_3seed_validation_v1.py와 BAT를 같은 폴더에 둡니다.
3. BAT를 실행합니다.
4. 생성 폴더: analysis_convnext_joint_b8w2_3seed_validation_v1
5. 생성된 CSV 2개와 JSON 1개를 업로드합니다.

중요: 개별 seed threshold의 평균을 사용하지 않습니다. 이미지별 raw probability 평균에서 exact F1 threshold를 새로 선택합니다.
