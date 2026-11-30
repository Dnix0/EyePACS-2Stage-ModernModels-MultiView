@echo off
setlocal EnableExtensions EnableDelayedExpansion

cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
if errorlevel 1 exit /b 1

set "CONVERTER=convert_convnext_npz_to_csv.py"
if not exist "%CONVERTER%" (
  echo [ERROR] Missing %CONVERTER%
  exit /b 1
)

set "FOUND=0"
set "FAILED=0"

for %%S in (42 1234 2025) do (
  for %%T in (direct stage1 stage2) do (
    set "DIR=outputs_convnext_%%T_s%%S_recovery_full_v1"
    set "NPZ=!DIR!\best_f1_validation_predictions.npz"
    set "CSV=CONVNEXT_%%T_S%%S_VALIDATION.csv"

    if exist "!NPZ!" (
      set /a FOUND+=1
      echo.
      echo [CONVERT] !NPZ!
      python "%CONVERTER%" "!NPZ!" "!CSV!"
      if errorlevel 1 (
        echo [FAILED] !NPZ!
        set /a FAILED+=1
      ) else (
        echo [DONE] !CSV!
      )
    ) else (
      echo [SKIP MISSING] !NPZ!
    )
  )
)

echo.
echo Found NPZ files: !FOUND!
echo Failed conversions: !FAILED!

if !FOUND! EQU 0 (
  echo [ERROR] No prediction NPZ files were found.
  echo Run: dir /s /b outputs_convnext_*_recovery_full_v1\*.npz
  exit /b 2
)

if !FAILED! GTR 0 exit /b 1

echo All available ConvNeXt prediction NPZ files were converted.
endlocal
