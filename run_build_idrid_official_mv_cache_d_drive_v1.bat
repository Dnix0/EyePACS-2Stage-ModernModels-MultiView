@echo off
setlocal EnableExtensions
cd /d "%~dp0"
set "CACHE_ROOT=D:\EyePACS_CACHE\external\idrid_official_test_mv_native_clahe_cache_v1"
set "MANIFEST=%~dp0IDRID_OFFICIAL_TEST_MANIFEST.csv"
if /I not "%CACHE_ROOT:~0,3%"=="D:\" (echo [STOP] CACHE_ROOT must be D drive & exit /b 10)
if not exist "D:\" (echo [STOP] D drive not found & exit /b 11)
if not exist "%MANIFEST%" (echo [STOP] Manifest missing: %MANIFEST% & exit /b 12)
python build_idrid_official_mv_cache_d_drive_v1.py --manifest "%MANIFEST%" --output "%CACHE_ROOT%" --workers 8
if errorlevel 1 (echo [FAIL] cache build failed & exit /b 1)
echo [PASS] IDRiD official-test MV cache completed on D drive.
pause
