@echo off
setlocal EnableExtensions EnableDelayedExpansion
set "SRC=C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView\mv_native_clahe_cache_v1"
set "DST=D:\EyePACS_CACHE\mv_native_clahe_cache_v1"

echo [1/5] Checking active training Python processes with PowerShell...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$p=Get-CimInstance Win32_Process -Filter "Name='python.exe'" ^| Where-Object { $_.CommandLine -match 'swinv2_mv_equalmean' }; if($p){$p ^| Select-Object ProcessId,CommandLine ^| Format-Table -AutoSize; exit 2}else{exit 0}"
if errorlevel 2 (
  echo [STOP] A Multi-View training process appears active. Close it before moving the cache.
  pause
  exit /b 2
)

if not exist "%SRC%\CACHE_COMPLETE.json" (
  echo [STOP] Source CACHE_COMPLETE.json not found: %SRC%
  pause
  exit /b 3
)
if not exist "D:\" (
  echo [STOP] D drive not found.
  pause
  exit /b 4
)

mkdir "D:\EyePACS_CACHE" 2>nul

echo [2/5] Copying with robocopy. Source is NOT deleted in this step.
robocopy "%SRC%" "%DST%" /E /COPY:DAT /DCOPY:T /R:2 /W:2 /MT:16 /J /XJ /FFT /NP /LOG:"%~dp0MOVE_MV_CACHE_ROBOCOPY.log"
set RC=%ERRORLEVEL%
if %RC% GEQ 8 (
  echo [STOP] Robocopy failed with code %RC%. See MOVE_MV_CACHE_ROBOCOPY.log
  pause
  exit /b %RC%
)

echo [3/5] Comparing PNG counts and total byte sizes...
for /f %%A in ('powershell -NoProfile -Command "(Get-ChildItem -LiteralPath ''%SRC%'' -Filter *.png -File).Count"') do set SRC_COUNT=%%A
for /f %%A in ('powershell -NoProfile -Command "(Get-ChildItem -LiteralPath ''%DST%'' -Filter *.png -File).Count"') do set DST_COUNT=%%A
for /f %%A in ('powershell -NoProfile -Command "(Get-ChildItem -LiteralPath ''%SRC%'' -Filter *.png -File | Measure-Object Length -Sum).Sum"') do set SRC_BYTES=%%A
for /f %%A in ('powershell -NoProfile -Command "(Get-ChildItem -LiteralPath ''%DST%'' -Filter *.png -File | Measure-Object Length -Sum).Sum"') do set DST_BYTES=%%A
echo Source: !SRC_COUNT! PNG, !SRC_BYTES! bytes
echo Target: !DST_COUNT! PNG, !DST_BYTES! bytes
if not "!SRC_COUNT!"=="!DST_COUNT!" goto VERIFY_FAIL
if not "!SRC_BYTES!"=="!DST_BYTES!" goto VERIFY_FAIL

certutil -hashfile "%SRC%\CACHE_COMPLETE.json" SHA256 > "%~dp0SRC_CACHE_COMPLETE_SHA256.txt"
certutil -hashfile "%DST%\CACHE_COMPLETE.json" SHA256 > "%~dp0DST_CACHE_COMPLETE_SHA256.txt"
fc /b "%SRC%\CACHE_COMPLETE.json" "%DST%\CACHE_COMPLETE.json" >nul
if errorlevel 1 goto VERIFY_FAIL

echo [4/5] Copy verification PASS.
echo The source has NOT been deleted yet.
echo.
choice /C YN /M "Delete C cache and create a junction to D now"
if errorlevel 2 goto KEEP_BOTH

rmdir /s /q "%SRC%"
mklink /J "%SRC%" "%DST%"
if errorlevel 1 (
  echo [STOP] Junction creation failed. D copy is intact; recreate the junction manually.
  pause
  exit /b 5
)

echo [5/5] Junction created successfully.
dir "%SRC%\CACHE_COMPLETE.json"
echo PASS: Code may continue using the original C path while data resides on D.
pause
exit /b 0

:KEEP_BOTH
echo C and D copies are both retained. Run this BAT again later to complete deletion and junction.
pause
exit /b 0

:VERIFY_FAIL
echo [STOP] Verification failed. C source was NOT deleted.
pause
exit /b 6
