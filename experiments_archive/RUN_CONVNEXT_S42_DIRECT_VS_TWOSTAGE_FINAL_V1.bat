@echo off
setlocal
cd /d "%~dp0"
python analyze_convnext_direct_two_stage_final_v1.py
if errorlevel 1 exit /b 1
echo.
echo Analysis completed: analysis_convnext_s42_direct_vs_twostage_final_v1
endlocal
