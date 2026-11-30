@echo off
setlocal
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
if errorlevel 1 exit /b 1
python audit_messidor2_stem_alignment_v2.py > messidor2_stem_alignment_audit_v2.txt
if errorlevel 1 exit /b 1
type messidor2_stem_alignment_audit_v2.txt
echo.
echo Messidor-2 stem alignment audit V2 completed.
endlocal
