@echo off
setlocal
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
python compare_convnext_vs_densenet121_direct_v1.py
if errorlevel 1 exit /b 1
echo ConvNeXt vs DenseNet121 paired comparison completed.
endlocal
