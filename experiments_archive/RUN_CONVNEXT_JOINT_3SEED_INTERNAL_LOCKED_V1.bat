@echo off
call conda activate fundus_gpu
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
python "%~dp0infer_convnext_joint_3seed_internal_locked_v1.py"
pause
