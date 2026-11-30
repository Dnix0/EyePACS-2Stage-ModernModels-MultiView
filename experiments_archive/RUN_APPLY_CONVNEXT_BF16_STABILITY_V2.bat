@echo off
setlocal
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
python apply_convnext_bf16_stability_v2.py
if errorlevel 1 exit /b 1
python -m py_compile src\eyepacs2stage\trainer.py
if errorlevel 1 exit /b 1
echo ConvNeXt BF16 stability patch applied.
endlocal
