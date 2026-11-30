@echo off
call conda activate fundus_gpu
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
python "%~dp0analyze_convnext_joint_3seed_validation_v2.py" --root "C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView"
pause
