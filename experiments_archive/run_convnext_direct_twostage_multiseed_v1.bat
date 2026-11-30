@echo off
setlocal
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
python audit_convnext_direct_twostage_multiseed_v1.py
if errorlevel 1 exit /b 1
python run_convnext_direct_twostage_multiseed_v1.py
if errorlevel 1 exit /b 1
echo All ConvNeXt Direct and independent two-stage multi-seed jobs completed.
endlocal
