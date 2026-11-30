@echo off
cd /d C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView
python evaluate_maxvit_swinv2_locked_v2.py --split external_holdout
pause
