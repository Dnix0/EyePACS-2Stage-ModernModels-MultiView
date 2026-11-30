@echo off
setlocal
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
python export_convnext_npz_for_upload_v1.py
if errorlevel 1 exit /b 1
echo NPZ upload export completed.
endlocal
