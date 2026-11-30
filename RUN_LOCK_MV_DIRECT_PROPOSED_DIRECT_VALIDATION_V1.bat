@echo off
setlocal EnableExtensions
cd /d "%~dp0"
python lock_swinv2_mv_direct_3seed_and_proposed_direct_validation_v1.py
if errorlevel 1 (echo [FAIL] Validation lock failed.& pause & exit /b 1)
echo [PASS] MV Direct and Proposed Direct thresholds locked on Validation.
pause
