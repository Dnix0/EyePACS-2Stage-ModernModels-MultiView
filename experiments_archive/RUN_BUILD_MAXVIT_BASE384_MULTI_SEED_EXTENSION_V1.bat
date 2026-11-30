@echo off
setlocal
cd /d "%~dp0"
python build_maxvit_base384_multiseed_from_s42_v1.py
if errorlevel 1 exit /b 1
echo [PASS] MaxViT seed1234 and seed2025 runners were created.
pause
endlocal
