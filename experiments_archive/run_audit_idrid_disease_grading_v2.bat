@echo off
setlocal
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
python audit_idrid_disease_grading_v2.py
if errorlevel 1 exit /b 1
type idrid_disease_grading_audit_v2.txt
endlocal
