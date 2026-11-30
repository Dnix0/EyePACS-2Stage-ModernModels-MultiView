@echo off
setlocal
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
python build_convnext_stage1_stage2_from_locked_direct_v1.py
if errorlevel 1 exit /b 1
echo ConvNeXt Stage1 and Stage2 runners built and locked.
endlocal
