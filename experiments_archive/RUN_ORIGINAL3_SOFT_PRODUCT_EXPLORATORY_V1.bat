@echo off
setlocal
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
python analyze_original3_soft_product_exploratory.py --root C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
if errorlevel 1 exit /b 1
echo Original-3 soft-product exploratory analysis completed.
endlocal
