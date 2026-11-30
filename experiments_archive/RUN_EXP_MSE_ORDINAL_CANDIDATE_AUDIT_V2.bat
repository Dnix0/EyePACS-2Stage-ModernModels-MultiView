@echo off
setlocal
cd /d "%~dp0"
python audit_exp_mse_ordinal_candidate_v2.py
if errorlevel 1 (
  echo.
  echo Audit failed. Check analysis_exp_mse_ordinal_candidate_v2\EXP_MSE_ORDINAL_CANDIDATE_AUDIT_V2.json
  pause
  exit /b 1
)
pause
endlocal
