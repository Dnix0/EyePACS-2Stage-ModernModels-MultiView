@echo off
setlocal
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
if not exist CONVNEXT_STAGE1_STAGE2_S42_PROTOCOL_LOCK_V1.json (
  echo Missing protocol lock. Run RUN_BUILD_CONVNEXT_STAGE1_STAGE2_S42_V1.bat first.
  exit /b 1
)
python run_convnext_stage1_s42_recovery_full_v1.py
if errorlevel 1 exit /b 1
python run_convnext_stage2_s42_recovery_full_v1.py
if errorlevel 1 exit /b 1
echo ConvNeXt Stage1 and Stage2 Seed42 training completed.
endlocal
