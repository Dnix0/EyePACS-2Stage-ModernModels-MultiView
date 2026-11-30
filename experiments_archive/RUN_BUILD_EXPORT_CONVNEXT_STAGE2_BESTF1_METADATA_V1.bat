@echo off
setlocal
cd /d "%~dp0"
python build_export_convnext_stage2_bestf1_metadata_v1.py
if errorlevel 1 exit /b 1
python export_convnext_stage2_bestf1_metadata_v1.py
if errorlevel 1 exit /b 1
echo ConvNeXt Stage2 Best-F1 metadata export completed.
endlocal
