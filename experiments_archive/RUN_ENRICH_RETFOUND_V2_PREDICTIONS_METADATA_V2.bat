@echo off
setlocal
cd /d "%~dp0"
python enrich_retfound_v2_predictions_metadata_v2.py
if errorlevel 1 exit /b 1
pause
endlocal
