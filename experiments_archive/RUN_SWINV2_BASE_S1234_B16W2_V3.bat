@echo off
setlocal
cd /d "%~dp0"
python run_swinv2_base_direct_s1234_b16w2_v1.py
if errorlevel 1 exit /b 1
pause
endlocal
