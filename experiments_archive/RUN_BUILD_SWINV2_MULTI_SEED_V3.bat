@echo off
setlocal
cd /d "%~dp0"
python build_swinv2_base_multiseed_from_s42_v3.py
if errorlevel 1 exit /b 1
pause
endlocal
