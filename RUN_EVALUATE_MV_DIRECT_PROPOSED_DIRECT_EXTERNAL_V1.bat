@echo off
setlocal EnableExtensions
cd /d "%~dp0"
python evaluate_mv_direct_proposed_direct_external_locked_v1.py --dataset all %*
if errorlevel 1 (echo [FAIL] External Direct evaluation failed.& pause & exit /b 1)
echo [PASS] External MV Direct and Proposed Direct evaluation completed.
pause
