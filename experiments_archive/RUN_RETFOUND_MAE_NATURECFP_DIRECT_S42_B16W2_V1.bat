@echo off
setlocal
cd /d "%~dp0"
python run_retfound_mae_naturecfp_direct_s42_b16w2_v1.py
if errorlevel 1 exit /b 1
echo RETFound MAE natureCFP Direct Seed42 B16W2 completed.
pause
endlocal
