@echo off
setlocal
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
if errorlevel 1 exit /b 1

python audit_messidor2_search_and_mismatches.py
if errorlevel 1 exit /b 1

echo.
echo Messidor-2 search and mismatch audit completed.
echo Review: messidor2_search_and_mismatch_audit.txt
endlocal
