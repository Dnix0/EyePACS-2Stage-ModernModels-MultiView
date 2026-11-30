@echo off
setlocal EnableExtensions
cd /d "%~dp0"

set "CACHE_ROOT=D:\EyePACS_CACHE\mv_native_clahe_cache_v1"
set "MANIFEST=%~dp0data\manifests\manifest_patient_splits_cached384_exact_png_2stage_v1.csv"

if /I not "%CACHE_ROOT:~0,3%"=="D:\" (
  echo [STOP] CACHE_ROOT must be on D drive: %CACHE_ROOT%
  pause
  exit /b 10
)
if not exist "D:\" (
  echo [STOP] D drive not found.
  pause
  exit /b 11
)
if not exist "%MANIFEST%" (
  echo [STOP] Manifest not found: %MANIFEST%
  pause
  exit /b 12
)

python build_mv_native_clahe_cache_d_drive_v2.py ^
  --manifest "%MANIFEST%" ^
  --output "%CACHE_ROOT%" ^
  --splits internal_test external_holdout ^
  --workers 8 ^
  --min-free-gb 10

if errorlevel 1 (
  echo [FAIL] Protected-split cache build failed.
  pause
  exit /b 1
)

echo [PASS] Internal test and external holdout cache completed on D drive.
echo Expected total PNG count after completion: 35126
python -c "from pathlib import Path; p=Path(r'%CACHE_ROOT%'); n=len(list(p.glob('*.png'))); print('Actual total PNG count:',n); assert n==35126, n; print('[PASS] Total cache count is 35126')"
if errorlevel 1 (
  echo [FAIL] Final total-count audit failed.
  pause
  exit /b 2
)
pause
