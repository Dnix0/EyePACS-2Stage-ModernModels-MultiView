@echo off
setlocal
cd /d "%~dp0"
python analyze_maxvit_direct_vs_expmse5_paired_v1.py
if errorlevel 1 (
  echo [FAIL] Paired analysis failed.
  pause
  exit /b 1
)
echo [DONE] See analysis_maxvit_direct_vs_expmse5_paired_v1
pause
