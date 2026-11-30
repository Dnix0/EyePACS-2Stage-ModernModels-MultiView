@echo off
setlocal
cd /d "%~dp0"
python build_retfound_mae_naturecfp_direct_s42_b16w2_v2_retinal_conservative.py
if errorlevel 1 exit /b 1
python run_retfound_mae_naturecfp_direct_s42_b16w2_v2_retinal_conservative.py
if errorlevel 1 exit /b 1
python enrich_retfound_v2_predictions_metadata.py
if errorlevel 1 exit /b 1
echo RETFound MAE retinal-conservative Seed42 completed.
pause
endlocal
