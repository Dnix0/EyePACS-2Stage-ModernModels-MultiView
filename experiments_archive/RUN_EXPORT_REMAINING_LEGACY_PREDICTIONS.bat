@echo off
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
python export_remaining_legacy_predictions.py
if errorlevel 1 exit /b 1
echo Export and alignment audit completed.
